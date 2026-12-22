"""由 DBA Agent 驱动的 Inspection Plan 配置用例。"""

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar
from urllib.parse import urlparse
from uuid import UUID

from loguru import logger
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError

from aiops_agent.application.configuration.common import (
    ConfigurationScope,
    IdempotencyGuard,
    SignedCursorCodec,
    add_configuration_event,
    canonical_json,
    sha256_json,
)
from aiops_agent.application.configuration.schedule import next_cron_run
from aiops_agent.application.inspections.check_catalog import (
    inspection_template_steps,
    load_check_catalog,
)
from aiops_agent.application.errors import (
    AIOpsApplicationError,
    resource_not_found,
    row_version_changed,
    state_conflict,
    validation_failed,
)
from aiops_agent.config import AIOpsManagementConfig
from aiops_agent.entities import (
    InspectionPlanEntity,
    DiagnosticSourceEntity,
    PolicyEntity,
    TargetBindingEntity,
    TargetEntity,
    ResourceSourceBindingEntity,
)
from aiops_agent.persistence import AIOpsUnitOfWork
from aiops_agent.ports.secret_store import SecretStorePort
from platform_core.contracts import AuthContext
from platform_core.contracts.aiops import (
    AgentBindingCreate,
    AgentBindingPatch,
    AgentBindingView,
    InspectionCheckCatalogView,
    InspectionPlanCreate,
    InspectionPlanDetail,
    InspectionPlanPage,
    InspectionPlanPatch,
    InspectionPlanSummary,
    SourceBindingCreate,
    SourceBindingPatch,
    SourceBindingView,
    DiagnosticSourceCreate,
    DiagnosticSourceDetail,
    DiagnosticSourcePage,
    DiagnosticSourcePatch,
    DiagnosticSourceSummary,
    PolicyCreate,
    PolicyDetail,
    PolicyPage,
    PolicySummary,
    SecretRefStatus,
    TargetCreate,
    TargetDetail,
    TargetPage,
    TargetPatch,
    TargetSummary,
    WebhookKeyRotation,
)
from platform_core.identity import uuid7

from .projections import (
    _target_detail,
    _target_summary,
    _agent_binding_view,
    _diagnostic_source_detail,
    _diagnostic_source_summary,
    _source_binding_view,
    _policy_detail,
    _policy_summary,
    _inspection_detail,
    _inspection_summary,
)


from aiops_agent.application.inspections.scope import (
    inspection_system_scope, require_inspection_agent_scope, scope_error,
)


class InspectionConfigurationMixin:
    async def _active_inspection_agent(self, *, uow, domain_id: int, agent_id: UUID):
        """确认计划引用的是已启用 DBA Agent，不解析其执行资源。"""
        assert uow.agents is not None
        binding = await uow.agents.get_active(
            domain_id=domain_id,
            agent_id=agent_id,
        )
        if binding is None:
            raise validation_failed("巡检计划必须选择一个已启用的 Agent")
        return binding

    async def _inspection_system_target_count(self, *, uow, business_system_id) -> int:
        """预览系统纳管范围，不因 Agent 授权改变计数，也不阻止暂停/删除坏计划。"""
        rows = await uow.business_systems.list_system_resource_rows(business_system_id)
        return len({
            database.target_id if database is not None and database.target_id else resource.resource_id
            for membership, resource, database, target in rows
            if resource.resource_type_key == "DATABASE"
            and membership.status == "ACTIVE" and resource.lifecycle_status == "ACTIVE"
        })

    async def _validate_inspection_target_coverage(
        self,
        *,
        uow,
        domain_id: int,
        binding,
        business_system_id,
        template_version,
        schedule_type: str,
    ) -> int:
        """系统定义完整范围；校验 Agent 门禁及每个数据库的模板覆盖。"""
        await require_inspection_agent_scope(
            uow=uow, agent_version_id=binding.binding_id, business_system_id=business_system_id,
        )
        _, targets = await inspection_system_scope(
            uow=uow, domain_id=domain_id, business_system_id=business_system_id,
        )
        definition = dict(template_version.definition_json or {})
        uncovered: list[str] = []
        for target in targets:
            if not inspection_template_steps(
                definition,
                schedule_type=schedule_type,
                database_type=str(target.db_type),
            ):
                uncovered.append(
                    f"{target.display_name}（{target.db_type}）"
                )
        if uncovered:
            raise AIOpsApplicationError(
                code="AIOPS_INSPECTION_TARGET_COVERAGE_REQUIRED",
                message=(
                    "巡检模板没有覆盖业务系统中的数据库："
                    + "、".join(uncovered)
                ),
                status_code=422,
            )
        return len(targets)

    def _validate_plan_definition(
        self,
        *,
        cron_expression: str,
        timezone: str,
    ) -> datetime:
        return next_cron_run(
            expression=cron_expression,
            timezone_name=timezone,
        )

    def get_inspection_check_catalog(self) -> InspectionCheckCatalogView:
        return load_check_catalog()

    async def _inspection_template_version(
        self, *, uow, domain_id: int, template_id: UUID,
    ):
        template = await uow.inspections.get_inspection_template(
            domain_id=domain_id,
            inspection_template_id=template_id,
            lock=True,
        )
        if template is None or template.status != "ACTIVE" or template.current_version_id is None:
            raise validation_failed("巡检计划必须选择一个已启用的巡检模板")
        version = await uow.inspections.get_inspection_template_version(
            inspection_template_version_id=template.current_version_id
        )
        if version is None:
            raise state_conflict("巡检模板当前版本不存在")
        return template, version

    async def create_inspection_plan(
        self,
        *,
        scope: ConfigurationScope,
        request: InspectionPlanCreate,
        idempotency_key: str,
    ) -> InspectionPlanDetail:
        next_run_at = self._validate_plan_definition(
            cron_expression=request.cron_expression,
            timezone=request.timezone,
        )

        async def handler(
            uow: AIOpsUnitOfWork, now: datetime
        ) -> InspectionPlanDetail:
            assert uow.inspections is not None
            # 新计划与下线串行，避免下线扫描计划后才插入一个 ACTIVE 计划。
            system = await uow.business_systems.get_scoped(
                business_system_id=request.business_system_id, domain_id=scope.domain_id,
                lock=True,
            )
            if system is None or system.status != "ENABLED":
                raise scope_error("AIOPS_INSPECTION_SYSTEM_UNAVAILABLE", "巡检业务系统不存在、跨租户/域或未启用")
            binding = await self._active_inspection_agent(
                uow=uow,
                domain_id=scope.domain_id,
                agent_id=request.agent_id,
            )
            template, template_version = await self._inspection_template_version(
                uow=uow,
                domain_id=scope.domain_id,
                template_id=request.inspection_template_id,
            )
            target_count = await self._validate_inspection_target_coverage(
                uow=uow,
                domain_id=scope.domain_id,
                binding=binding,
                business_system_id=request.business_system_id,
                template_version=template_version,
                schedule_type=request.schedule_type,
            )
            entity = InspectionPlanEntity(
                inspection_plan_id=uuid7(),
                domain_id=scope.domain_id,
                display_name=request.display_name,
                agent_id=request.agent_id,
                business_system_id=request.business_system_id,
                schedule_type=request.schedule_type,
                cron_expression=request.cron_expression,
                timezone=request.timezone,
                inspection_template_id=template.inspection_template_id,
                inspection_template_version_id=(
                    template_version.inspection_template_version_id
                ),
                timeout_seconds=request.timeout_seconds,
                overlap_policy=request.overlap_policy,
                misfire_policy=request.misfire_policy,
                status="ACTIVE",
                next_run_at=next_run_at,
                row_version=1,
                created_by=scope.actor_id,
                updated_by=scope.actor_id,
                created_at=now,
                updated_at=now,
            )
            await uow.inspections.add_plan(entity)
            await add_configuration_event(
                uow=uow,
                scope=scope,
                aggregate_type="INSPECTION_PLAN",
                aggregate_id=entity.inspection_plan_id,
                event_type="INSPECTION_PLAN_CREATED",
                row_version=1,
            )
            return _inspection_detail(
                entity,
                system_target_count=target_count,
                template=template,
                template_version=template_version,
            )

        return await self._idempotent(
            scope=scope,
            operation="INSPECTION_PLAN_CREATE",
            parent_resource="inspection-plans",
            idempotency_key=idempotency_key,
            payload=request.model_dump(mode="json"),
            response_type=InspectionPlanDetail,
            handler=handler,
        )

    async def get_inspection_plan(
        self, *, scope: ConfigurationScope, plan_id: UUID
    ) -> InspectionPlanDetail:
        async with self._uow_factory() as uow:
            assert uow.inspections is not None
            entity = await uow.inspections.get_plan_scoped(
                inspection_plan_id=plan_id,
                domain_id=scope.domain_id,
            )
            if entity is None:
                raise resource_not_found("Inspection Plan")
            target_count = await self._inspection_system_target_count(
                uow=uow,
                business_system_id=entity.business_system_id,
            )
            template = await uow.inspections.get_inspection_template(
                domain_id=scope.domain_id,
                inspection_template_id=entity.inspection_template_id,
            )
            template_version = await uow.inspections.get_inspection_template_version(
                inspection_template_version_id=(
                    entity.inspection_template_version_id
                )
            )
            if template is None or template_version is None:
                raise state_conflict("巡检计划引用的模板版本不存在")
            return _inspection_detail(
                entity,
                system_target_count=target_count,
                template=template,
                template_version=template_version,
            )

    async def list_inspection_plans(
        self,
        *,
        scope: ConfigurationScope,
        status: str | None,
        cursor: str | None,
        limit: int,
    ) -> InspectionPlanPage:
        if status is not None and status not in {
            "ACTIVE",
            "PAUSED",
            "DISABLED",
        }:
            raise validation_failed("Inspection Plan status 过滤条件无效")
        filters = {"status": status}
        before_at = before_id = None
        if cursor:
            before_at, before_id = self._cursor_codec.decode(
                token=cursor, scope=scope, filters=filters
            )
        async with self._uow_factory() as uow:
            assert uow.inspections is not None
            entities = await uow.inspections.page_plans(
                domain_id=scope.domain_id,
                statuses=(status,) if status else None,
                before_updated_at=before_at,
                before_id=before_id,
                limit=limit + 1,
            )
            page_entities = entities[:limit]
            next_cursor = None
            if len(entities) > limit and page_entities:
                last = page_entities[-1]
                next_cursor = self._cursor_codec.encode(
                    scope=scope,
                    sort_at=last.updated_at,
                    resource_id=last.inspection_plan_id,
                    filters=filters,
                )
            return InspectionPlanPage(
                items=tuple(_inspection_summary(item) for item in page_entities),
                next_cursor=next_cursor,
                has_more=len(entities) > limit,
            )

    async def patch_inspection_plan(
        self,
        *,
        scope: ConfigurationScope,
        plan_id: UUID,
        request: InspectionPlanPatch,
        expected_version: int,
    ) -> InspectionPlanDetail:
        async with self._uow_factory() as uow:
            assert uow.inspections is not None
            entity = await uow.inspections.get_plan_scoped(
                inspection_plan_id=plan_id,
                domain_id=scope.domain_id,
                lock=True,
            )
            if entity is None:
                raise resource_not_found("Inspection Plan")
            self._check_version(entity.row_version, expected_version)
            fields = request.model_dump(exclude_unset=True, mode="python")
            fields.pop("schema_version", None)
            if not fields:
                raise validation_failed("PATCH 至少需要一个可修改字段")
            next_run_at = self._validate_plan_definition(
                cron_expression=fields.get(
                    "cron_expression", entity.cron_expression
                ),
                timezone=fields.get("timezone", entity.timezone),
            )
            requested_template_id = fields.pop(
                "inspection_template_id", None
            )
            if requested_template_id is not None:
                template, template_version = (
                    await self._inspection_template_version(
                        uow=uow,
                        domain_id=scope.domain_id,
                        template_id=requested_template_id,
                    )
                )
                entity.inspection_template_id = (
                    template.inspection_template_id
                )
                entity.inspection_template_version_id = (
                    template_version.inspection_template_version_id
                )
            else:
                template = await uow.inspections.get_inspection_template(
                    domain_id=scope.domain_id,
                    inspection_template_id=entity.inspection_template_id,
                )
                template_version = (
                    await uow.inspections.get_inspection_template_version(
                        inspection_template_version_id=(
                            entity.inspection_template_version_id
                        )
                    )
                )
                if template is None or template_version is None:
                    raise state_conflict("巡检计划引用的模板版本不存在")
            for name, value in fields.items():
                setattr(entity, name, value)
            entity.updated_by = scope.actor_id
            entity.updated_at = datetime.now(UTC)
            binding = await self._active_inspection_agent(
                uow=uow,
                domain_id=scope.domain_id,
                agent_id=entity.agent_id,
            )
            target_count = await self._validate_inspection_target_coverage(
                uow=uow,
                domain_id=scope.domain_id,
                binding=binding,
                business_system_id=entity.business_system_id,
                template_version=template_version,
                schedule_type=entity.schedule_type,
            )
            if entity.status == "ACTIVE":
                entity.next_run_at = next_run_at
            else:
                entity.next_run_at = None
            await uow.session.flush()  # type: ignore[union-attr]
            await add_configuration_event(
                uow=uow,
                scope=scope,
                aggregate_type="INSPECTION_PLAN",
                aggregate_id=plan_id,
                event_type="INSPECTION_PLAN_UPDATED",
                row_version=int(entity.row_version),
            )
            response = _inspection_detail(
                entity,
                system_target_count=target_count,
                template=template,
                template_version=template_version,
            )
            await uow.commit()
            return response

    async def delete_inspection_plan(
        self,
        *,
        scope: ConfigurationScope,
        plan_id: UUID,
        expected_version: int,
        idempotency_key: str,
    ) -> InspectionPlanDetail:
        async def handler(
            uow: AIOpsUnitOfWork, now: datetime
        ) -> InspectionPlanDetail:
            del now
            assert uow.inspections is not None
            entity = await uow.inspections.get_plan_scoped(
                inspection_plan_id=plan_id,
                domain_id=scope.domain_id,
                lock=True,
            )
            if entity is None:
                raise resource_not_found("Inspection Plan")
            self._check_version(entity.row_version, expected_version)
            if entity.status != "DISABLED":
                raise state_conflict("仅允许删除已停用的巡检计划")
            if await uow.inspections.plan_has_fires(
                inspection_plan_id=plan_id
            ):
                raise state_conflict(
                    "巡检计划已经产生执行记录，必须保留作为审计依据"
                )
            target_count = await self._inspection_system_target_count(
                uow=uow,
                business_system_id=entity.business_system_id,
            )
            template = await uow.inspections.get_inspection_template(
                domain_id=scope.domain_id,
                inspection_template_id=entity.inspection_template_id,
            )
            template_version = await uow.inspections.get_inspection_template_version(
                inspection_template_version_id=(
                    entity.inspection_template_version_id
                )
            )
            if template is None or template_version is None:
                raise state_conflict("巡检计划引用的模板版本不存在")
            result = _inspection_detail(
                entity,
                system_target_count=target_count,
                template=template,
                template_version=template_version,
            )
            try:
                await uow.inspections.delete_plan(entity)
            except IntegrityError as exc:
                raise state_conflict(
                    "巡检计划仍有关联的运行或报告，不能删除"
                ) from exc
            return result

        return await self._idempotent(
            scope=scope,
            operation="INSPECTION_PLAN_DELETE",
            parent_resource=str(plan_id),
            idempotency_key=idempotency_key,
            payload={"row_version": expected_version},
            response_type=InspectionPlanDetail,
            handler=handler,
        )

    async def command_inspection_plan(
        self,
        *,
        scope: ConfigurationScope,
        plan_id: UUID,
        command: str,
        expected_version: int,
        idempotency_key: str,
    ) -> InspectionPlanDetail:
        transitions = {
            "activate": ({"PAUSED", "DISABLED"}, "ACTIVE"),
            "pause": ({"ACTIVE"}, "PAUSED"),
            "disable": ({"ACTIVE", "PAUSED"}, "DISABLED"),
        }
        if command not in transitions:
            raise validation_failed("未知 Inspection Plan 命令")
        allowed, destination = transitions[command]

        async def handler(
            uow: AIOpsUnitOfWork, now: datetime
        ) -> InspectionPlanDetail:
            assert uow.inspections is not None
            entity = await uow.inspections.get_plan_scoped(
                inspection_plan_id=plan_id,
                domain_id=scope.domain_id,
                lock=True,
            )
            if entity is None:
                raise resource_not_found("Inspection Plan")
            self._check_version(entity.row_version, expected_version)
            if entity.status not in allowed:
                raise state_conflict(
                    f"Inspection Plan 不能从 {entity.status} 执行 {command}"
                )
            template = await uow.inspections.get_inspection_template(
                domain_id=scope.domain_id,
                inspection_template_id=entity.inspection_template_id,
            )
            template_version = await uow.inspections.get_inspection_template_version(
                inspection_template_version_id=(
                    entity.inspection_template_version_id
                )
            )
            if template is None or template_version is None:
                raise state_conflict("巡检计划引用的模板版本不存在")
            if destination == "ACTIVE":
                binding = await self._active_inspection_agent(
                    uow=uow,
                    domain_id=scope.domain_id,
                    agent_id=entity.agent_id,
                )
                target_count = await self._validate_inspection_target_coverage(
                    uow=uow,
                    domain_id=scope.domain_id,
                    binding=binding,
                    business_system_id=entity.business_system_id,
                    template_version=template_version,
                    schedule_type=entity.schedule_type,
                )
                entity.next_run_at = self._validate_plan_definition(
                    cron_expression=entity.cron_expression,
                    timezone=entity.timezone,
                )
            else:
                target_count = await self._inspection_system_target_count(
                    uow=uow,
                    business_system_id=entity.business_system_id,
                )
                entity.next_run_at = None
            entity.status = destination
            entity.updated_by = scope.actor_id
            entity.updated_at = now
            await uow.session.flush()  # type: ignore[union-attr]
            await add_configuration_event(
                uow=uow,
                scope=scope,
                aggregate_type="INSPECTION_PLAN",
                aggregate_id=plan_id,
                event_type=f"INSPECTION_PLAN_{destination}",
                row_version=int(entity.row_version),
            )
            return _inspection_detail(
                entity,
                system_target_count=target_count,
                template=template,
                template_version=template_version,
            )

        return await self._idempotent(
            scope=scope,
            operation=f"INSPECTION_PLAN_{command.upper()}",
            parent_resource=str(plan_id),
            idempotency_key=idempotency_key,
            payload={"row_version": expected_version},
            response_type=InspectionPlanDetail,
            handler=handler,
        )
