"""AIOps 步骤 3 配置契约与基础设施测试。"""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from pydantic import ValidationError
from sqlalchemy.dialects import oracle

from aiops_agent.adapters.secret_store import ConfiguredSecretStore
from aiops_agent.adapters.agent_catalog import AIOpsAgentValidator
from aiops_agent.adapters.diagnostic_sources import (
    DiagnosticSourceAdapterCatalog,
)
from aiops_agent.application.configuration.common import (
    ConfigurationScope,
    SignedCursorCodec,
    format_etag,
    parse_etag,
)
from aiops_agent.application.configuration.base import ConfigurationServiceBase
from aiops_agent.application.configuration.schedule import next_cron_run
from aiops_agent.application.configuration.policy_service import (
    PolicyConfigurationMixin,
)
from aiops_agent.application.configuration.projections import (
    _diagnostic_source_summary,
)
from aiops_agent.application.configuration.inspection_service import (
    InspectionConfigurationMixin,
)
from aiops_agent.application.inspections import (
    compile_selected_check_steps,
    default_selected_check_ids,
)
from aiops_agent.application.configuration.service import (
    AIOpsConfigurationService,
)
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.entities import DiagnosticSourceEntity, TargetEntity
from aiops_agent.repositories.monitoring import (
    DiagnosticSourceRepository,
    SituationRepository,
)
from aiops_agent.repositories.target import TargetRepository
from platform_core.contracts.aiops import (
    DiagnosticSourceCreate,
    DiagnosticSourceConnectionTestResult,
    DiagnosticSourcePatch,
    InspectionPlanCreate,
    InspectionPlanPatch,
    TargetConnectionTestResult,
    TargetCreate,
    TargetPatch,
)
from platform_core.identity import uuid7
from tests.support.inspection_system import configure_inspection_system

SYSTEM_ID = uuid7()


class _CapturedRows:
    def scalars(self):
        return ()


class _CapturingSession:
    statement = None

    async def execute(self, statement):
        self.statement = statement
        return _CapturedRows()


class _DeletionSession:
    def __init__(self) -> None:
        self.statements = []
        self.deleted = []
        self.flush_count = 0

    async def execute(self, statement):
        self.statements.append(statement)
        statement.compile(dialect=oracle.dialect())
        return _CapturedRows()

    async def flush(self):
        self.flush_count += 1

    async def delete(self, entity):
        self.deleted.append(entity)


class StableResourceOrderingTest(unittest.IsolatedAsyncioTestCase):
    async def test_situation_page_filters_by_related_agent_run(self) -> None:
        session = _CapturingSession()
        agent_id = uuid7()

        await SituationRepository(session).page_situations(
            domain_id=100,
            agent_id=agent_id,
            before_created_at=None,
            before_id=None,
            limit=51,
        )

        sql = str(session.statement.compile(dialect=oracle.dialect()))
        normalized = sql.replace('"', "").lower()
        self.assertIn("kbot_ops_run.agent_id", normalized)
        self.assertIn("kbot_ops_run.situation_id", normalized)

    async def test_target_page_uses_immutable_stable_order(self) -> None:
        session = _CapturingSession()
        await TargetRepository(session).page_scoped(
            domain_id=100,
            statuses=None,
            before_created_at=None,
            before_id=None,
            limit=51,
        )
        sql = str(session.statement.compile(dialect=oracle.dialect()))
        normalized = sql.replace('"', "").lower()
        self.assertIn(
            "order by kbot_ops_target.created_at desc, "
            "kbot_ops_target.target_id desc",
            normalized,
        )

    async def test_diagnostic_source_page_uses_immutable_stable_order(self) -> None:
        session = _CapturingSession()
        await DiagnosticSourceRepository(session).page_scoped(
            domain_id=100,
            statuses=None,
            before_created_at=None,
            before_id=None,
            limit=51,
        )
        sql = str(session.statement.compile(dialect=oracle.dialect()))
        normalized = sql.replace('"', "").lower()
        self.assertIn(
            "order by kbot_ops_diagnostic_source.created_at desc, "
            "kbot_ops_diagnostic_source.diagnostic_source_id desc",
            normalized,
        )

    async def test_target_delete_cleans_owned_history_without_commit(self) -> None:
        session = _DeletionSession()
        target_id = uuid7()

        await TargetRepository(session).delete_target_with_history(
            SimpleNamespace(target_id=target_id)
        )

        sql = [
            str(statement.compile(dialect=oracle.dialect()))
            .replace('"', "")
            .lower()
            for statement in session.statements
        ]
        self.assertTrue(any("delete from kbot_ops_run" in item for item in sql))
        self.assertFalse(any("delete from kbot_ops_conversation" in item for item in sql))
        self.assertFalse(any("delete from kbot_ops_conversation_turn" in item for item in sql))
        self.assertTrue(
            any(
                "update kbot_ops_conversation_turn" in item
                and "focused_target_id" in item
                for item in sql
            )
        )
        self.assertTrue(
            any(
                "delete from kbot_ops_turn_run" in item
                and "ops_run_id" in item
                for item in sql
            )
        )
        self.assertTrue(any("delete from kbot_ops_resource_source_binding" in item for item in sql))
        self.assertTrue(any("delete from kbot_ops_work_item" in item for item in sql))
        self.assertTrue(any("delete from kbot_ops_target" in item for item in sql))
        self.assertIn("delete from kbot_ops_target", sql[-1])
        self.assertEqual(1, session.flush_count)

    async def test_source_binding_delete_keeps_signal_history(self) -> None:
        session = _DeletionSession()
        binding = SimpleNamespace(resource_source_binding_id=uuid7())

        await TargetRepository(session).delete_source_binding_with_history(
            binding
        )

        sql = [
            str(statement.compile(dialect=oracle.dialect()))
            .replace('"', "")
            .lower()
            for statement in session.statements
        ]
        self.assertTrue(
            any(
                "update kbot_ops_signal_event" in item
                and "source_binding_id" in item
                for item in sql
            )
        )
        self.assertEqual([binding], session.deleted)
        self.assertEqual(1, session.flush_count)


class ETagAndCursorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scope = ConfigurationScope(
            domain_id=100,
            principal_id="PORTAL:km_portal",
            actor_id="portal-user-1",
            request_id="request-1",
            trace_id="trace-1",
        )
        self.codec = SignedCursorCodec(
            secret="cursor-test-secret-that-is-long-enough",
            ttl_seconds=300,
        )

    def test_strong_etag_roundtrip_and_missing_precondition(self) -> None:
        self.assertEqual(7, parse_etag(format_etag(7)))
        with self.assertRaises(AIOpsApplicationError) as caught:
            parse_etag(None)
        self.assertEqual(428, caught.exception.status_code)

    def test_version_guard_supports_instance_invocation(self) -> None:
        service = object.__new__(ConfigurationServiceBase)
        service._check_version(2, 2)
        with self.assertRaises(AIOpsApplicationError) as caught:
            service._check_version(2, 1)
        self.assertEqual(412, caught.exception.status_code)

    def test_cursor_is_bound_to_domain_principal_and_filters(self) -> None:
        resource_id = uuid7()
        sort_at = datetime.now(UTC)
        token = self.codec.encode(
            scope=self.scope,
            sort_at=sort_at,
            resource_id=resource_id,
            filters={"status": "ACTIVE"},
        )
        decoded_at, decoded_id = self.codec.decode(
            token=token,
            scope=self.scope,
            filters={"status": "ACTIVE"},
        )
        self.assertEqual(resource_id, decoded_id)
        self.assertEqual(sort_at, decoded_at)
        with self.assertRaises(AIOpsApplicationError):
            self.codec.decode(
                token=token,
                scope=self.scope,
                filters={"status": "DISABLED"},
            )


class AgentDiagnosisModelTest(unittest.IsolatedAsyncioTestCase):
    async def test_resolves_agent_planner_model_to_served_name(self) -> None:
        agent_id = uuid7()
        model_id = uuid7()
        agent_service = AsyncMock()
        agent_service.get.return_value = {
            "agent_id": str(agent_id),
            "domain_id": 100,
            "status": "ACTIVE",
            "models": {"planner_llm": str(model_id)},
        }
        model_client = AsyncMock()
        model_client.get_model.return_value = {
            "model_id": str(model_id),
            "provider_model_name": "qwen-planner",
        }
        resolver = AIOpsAgentValidator(
            agent_service,
            model_client=model_client,
        )

        result = await resolver.resolve_planner_model(
            agent_id=agent_id,
            domain_id=100,
            trace_id="trace-planner",
        )

        self.assertEqual("qwen-planner", result["technical_name"])
        self.assertEqual(str(model_id), result["revision"])

    async def test_resolves_agent_diagnosis_model_to_served_name(self) -> None:
        agent_id = uuid7()
        model_id = uuid7()
        agent_service = AsyncMock()
        agent_service.get.return_value = {
            "agent_id": str(agent_id),
            "domain_id": 100,
            "status": "ACTIVE",
            "enabled_capabilities": ["aiops"],
            "models": {"diagnosis_llm": str(model_id)},
        }
        model_client = AsyncMock()
        model_client.get_model.return_value = {
            "model_id": str(model_id),
            "provider_model_name": "qwen-diagnosis",
        }
        resolver = AIOpsAgentValidator(
            agent_service,
            model_client=model_client,
        )

        result = await resolver.resolve_diagnosis_model(
            agent_id=agent_id,
            domain_id=100,
            trace_id="trace-1",
        )

        self.assertEqual("qwen-diagnosis", result["technical_name"])
        self.assertEqual(str(model_id), result["revision"])

    async def test_missing_diagnosis_model_is_rejected(self) -> None:
        agent_id = uuid7()
        agent_service = AsyncMock()
        agent_service.get.return_value = {
            "agent_id": str(agent_id),
            "domain_id": 100,
            "status": "ACTIVE",
            "enabled_capabilities": ["aiops"],
            "models": {},
        }
        resolver = AIOpsAgentValidator(
            agent_service,
            model_client=AsyncMock(),
        )

        with self.assertRaises(AIOpsApplicationError) as caught:
            await resolver.resolve_diagnosis_model(
                agent_id=agent_id,
                domain_id=100,
                trace_id="trace-1",
            )
        self.assertEqual(422, caught.exception.status_code)

    async def test_runtime_binding_comes_from_private_agent_version(self) -> None:
        agent_id = uuid7()
        version_id = uuid7()
        target_id = uuid7()
        resource_id = uuid7()
        policy_id = uuid7()
        agent_service = AsyncMock()
        agent_service.get.return_value = {
            "agent_id": str(agent_id),
            "agent_version_id": str(version_id),
            "domain_id": 100,
            "status": "ACTIVE",
            "capabilities": ["ACTIVE_DIAGNOSIS", "CONTROLLED_CHANGE"],
            "target_candidates": [
                {
                    "target_id": str(target_id),
                    "resource_id": str(resource_id),
                    "controlled_change_enabled": True,
                }
            ],
            "policy_id": str(policy_id),
            "row_version": 3,
            "controlled_action_execution": [
                {
                    "resource_id": str(resource_id),
                    "enabled": True,
                    "allowed_action_ids": ["db.session.terminate"],
                    "object_scopes": {
                        "schemas": [],
                        "exclude_system_objects": True,
                    },
                    "max_daily_executions": 10,
                }
            ],
        }
        resolver = AIOpsAgentValidator(agent_service)

        binding = await resolver.resolve_runtime_binding(
            agent_id=agent_id, domain_id=100, target_id=target_id
        )

        self.assertEqual(version_id, binding.binding_id)
        self.assertEqual(target_id, binding.target_id)
        self.assertEqual(policy_id, binding.policy_id)
        self.assertTrue(binding.allow_mutation)
        self.assertEqual(
            ("db.session.terminate",), binding.allowed_actions_json
        )


    async def test_change_capability_alone_never_grants_runtime_mutation(self) -> None:
        for boundary in ("missing", "empty", "disabled", "other_resource", "target_disabled", "capability_missing"):
            with self.subTest(boundary=boundary):
                agent_id, version_id, target_id, resource_id, policy_id = (uuid7() for _ in range(5))
                agent = {
                    "agent_id": str(agent_id),
                    "agent_version_id": str(version_id),
                    "status": "ACTIVE",
                    "capabilities": ["ACTIVE_DIAGNOSIS", "CONTROLLED_CHANGE"],
                    "policy_id": str(policy_id),
                    "target_candidates": [{
                        "target_id": str(target_id),
                        "resource_id": str(resource_id),
                        "controlled_change_enabled": True,
                    }],
                }
                if boundary != "missing":
                    agent["controlled_action_execution"] = [] if boundary == "empty" else [{
                        "resource_id": str(uuid7() if boundary == "other_resource" else resource_id),
                        "enabled": boundary != "disabled",
                        "allowed_action_ids": ["db.session.terminate"],
                    }]
                if boundary == "target_disabled":
                    agent["target_candidates"][0]["controlled_change_enabled"] = False
                if boundary == "capability_missing":
                    agent["capabilities"] = ["ACTIVE_DIAGNOSIS"]
                service = AsyncMock()
                service.get.return_value = agent
                binding = await AIOpsAgentValidator(service).resolve_runtime_binding(
                    agent_id=agent_id, domain_id=100, target_id=target_id
                )
                self.assertFalse(binding.allow_mutation)
                if boundary in ("missing", "empty", "other_resource"):
                    self.assertEqual((), binding.allowed_actions_json)


class ScheduleAndSecretTest(unittest.IsolatedAsyncioTestCase):
    def test_cron_uses_iana_timezone_and_returns_utc(self) -> None:
        next_run = next_cron_run(
            expression="0 9 * * 1-5",
            timezone_name="Asia/Shanghai",
            after=datetime(2026, 7, 23, 0, 0, tzinfo=UTC),
        )
        self.assertEqual(UTC, next_run.tzinfo)
        self.assertEqual(1, next_run.hour)

    async def test_managed_secret_adapter_never_returns_value(self) -> None:
        managed = AsyncMock()
        managed.resolve_reference.return_value = {"token": "plain-secret-value"}
        adapter = ConfiguredSecretStore(
            managed_credentials=managed,
        )
        metadata = await adapter.validate_ref("managed://credential-id")
        self.assertEqual("managed-credential", metadata.provider)
        self.assertNotIn("plain-secret-value", repr(metadata))


class SystemDrivenInspectionPlanTest(unittest.IsolatedAsyncioTestCase):
    def _template(self):
        template_id = uuid7()
        version_id = uuid7()
        selected_check_ids = default_selected_check_ids("DAILY")
        template = SimpleNamespace(
            inspection_template_id=template_id,
            domain_id=100,
            display_name="数据库每日巡检",
            status="ACTIVE",
            current_version_id=version_id,
        )
        version = SimpleNamespace(
            inspection_template_version_id=version_id,
            inspection_template_id=template_id,
            version_no=1,
            definition_json={
                "schema_version": "INSPECTION_TEMPLATE.v1",
                "selected_check_ids": list(selected_check_ids),
                "evidence_steps": list(
                    compile_selected_check_steps(selected_check_ids)
                ),
            },
        )
        return template, version

    def _plan(self, *, status: str) -> SimpleNamespace:
        now = datetime.now(UTC)
        template, version = self._template()
        return SimpleNamespace(
            inspection_plan_id=uuid7(),
            business_system_id=SYSTEM_ID,
            domain_id=100,
            display_name="每日巡检",
            agent_id=uuid7(),
            schedule_type="DAILY",
            cron_expression="0 13 * * *",
            timezone="Asia/Shanghai",
            inspection_template_id=template.inspection_template_id,
            inspection_template_version_id=(
                version.inspection_template_version_id
            ),
            timeout_seconds=1800,
            overlap_policy="SKIP",
            misfire_policy="SKIP",
            status=status,
            next_run_at=None,
            row_version=3,
            created_at=now,
            updated_at=now,
            created_by="operator-1",
            updated_by="operator-1",
        )

    def _command_service(self, entity: SimpleNamespace):
        service = object.__new__(AIOpsConfigurationService)
        template, version = self._template()
        template.inspection_template_id = entity.inspection_template_id
        version.inspection_template_version_id = (
            entity.inspection_template_version_id
        )
        target_id = uuid7()
        agent_version_id = uuid7()
        uow = SimpleNamespace(
            inspections=SimpleNamespace(
                get_plan_scoped=AsyncMock(return_value=entity),
                get_inspection_template=AsyncMock(return_value=template),
                get_inspection_template_version=AsyncMock(
                    return_value=version
                ),
            ),
            agents=SimpleNamespace(
                get_active=AsyncMock(
                    return_value=SimpleNamespace(binding_id=agent_version_id)
                ),
                active_version_target_ids=AsyncMock(
                    return_value=[target_id]
                ),
            ),
            targets=SimpleNamespace(
                get_scoped=AsyncMock(
                    return_value=SimpleNamespace(
                        target_id=target_id,
                        display_name="Oracle 生产库",
                        db_type="ORACLE",
                    )
                )
            ),
            outbox=SimpleNamespace(add=AsyncMock()),
            session=SimpleNamespace(flush=AsyncMock()),
        )

        configure_inspection_system(uow, [uow.targets.get_scoped.return_value], domain_id=100, business_system_id=SYSTEM_ID)

        async def execute_idempotently(**kwargs):
            return await kwargs["handler"](uow, datetime.now(UTC))

        service._idempotent = execute_idempotently
        return service, uow

    def _scope(self) -> ConfigurationScope:
        return ConfigurationScope(
            domain_id=100,
            principal_id="PORTAL:aiops",
            actor_id="operator-1",
            request_id="request-1",
            trace_id="trace-1",
        )

    async def test_changing_executor_preserves_system_and_complete_database_scope(self) -> None:
        plan = self._plan(status="ACTIVE")
        service, uow = self._command_service(plan)
        replacement_agent_id, replacement_version_id = uuid7(), uuid7()
        uow.agents.get_active.return_value = SimpleNamespace(binding_id=replacement_version_id)
        uow.agents.active_version_target_ids = AsyncMock(return_value=[uuid7() for _ in range(7)])
        configure_inspection_system(
            uow, [SimpleNamespace(target_id=uuid7(), display_name="ERP 主库", db_type="ORACLE"),
                  SimpleNamespace(target_id=uuid7(), display_name="ERP 报表库", db_type="POSTGRESQL")],
            domain_id=100, business_system_id=SYSTEM_ID,
        )
        uow.commit = AsyncMock()
        context = AsyncMock()
        context.__aenter__.return_value = uow
        service._uow_factory = lambda: context

        result = await service.patch_inspection_plan(
            scope=self._scope(),
            plan_id=plan.inspection_plan_id,
            request=InspectionPlanPatch(agent_id=replacement_agent_id),
            expected_version=plan.row_version,
        )

        self.assertEqual(SYSTEM_ID, result.business_system_id)
        self.assertEqual(replacement_agent_id, result.agent_id)
        self.assertEqual(2, result.system_target_count)
        uow.agents.version_has_business_system.assert_awaited_once_with(
            agent_version_id=replacement_version_id, business_system_id=SYSTEM_ID,
        )
        uow.agents.active_version_target_ids.assert_not_awaited()
        uow.commit.assert_awaited_once()

    async def test_create_plan_selects_agent_and_is_active_immediately(self) -> None:
        service = object.__new__(InspectionConfigurationMixin)
        template, template_version = self._template()
        agent_id = uuid7()
        agent_version_id = uuid7()
        target_ids = [uuid7(), uuid7()]
        targets = {
            target_ids[0]: SimpleNamespace(
                target_id=target_ids[0],
                display_name="Oracle 生产库",
                db_type="ORACLE",
            ),
            target_ids[1]: SimpleNamespace(
                target_id=target_ids[1],
                display_name="PostgreSQL 报表库",
                db_type="POSTGRESQL",
            ),
        }
        added = []
        uow = SimpleNamespace(
            inspections=SimpleNamespace(
                add_plan=AsyncMock(side_effect=lambda entity: added.append(entity)),
                get_inspection_template=AsyncMock(return_value=template),
                get_inspection_template_version=AsyncMock(
                    return_value=template_version
                ),
            ),
            agents=SimpleNamespace(
                get_active=AsyncMock(
                    return_value=SimpleNamespace(
                        binding_id=agent_version_id,
                        target_ids=tuple(target_ids),
                    )
                ),
                active_version_target_ids=AsyncMock(return_value=target_ids),
            ),
            targets=SimpleNamespace(
                get_scoped=AsyncMock(
                    side_effect=lambda *, target_id, domain_id: (
                        targets.get(target_id) if domain_id == 100 else None
                    )
                )
            ),
            outbox=SimpleNamespace(add=AsyncMock()),
        )

        configure_inspection_system(uow, targets.values(), domain_id=100, business_system_id=SYSTEM_ID)

        async def execute_idempotently(**kwargs):
            return await kwargs["handler"](uow, datetime.now(UTC))

        service._idempotent = execute_idempotently
        result = await service.create_inspection_plan(
            scope=ConfigurationScope(
                domain_id=100,
                principal_id="PORTAL:aiops",
                actor_id="operator-1",
                request_id="request-1",
                trace_id="trace-1",
            ),
            request=InspectionPlanCreate(
                business_system_id=SYSTEM_ID,
                display_name="每日巡检",
                agent_id=agent_id,
                schedule_type="DAILY",
                cron_expression="0 13 * * *",
                timezone="Asia/Shanghai",
                inspection_template_id=template.inspection_template_id,
                timeout_seconds=1800,
            ),
            idempotency_key="inspection-create-1",
        )

        self.assertEqual(uow.business_systems.get_scoped.await_args_list[0].kwargs,
                         dict(business_system_id=SYSTEM_ID, domain_id=100, lock=True))
        self.assertEqual(1, len(added))
        self.assertEqual(agent_id, added[0].agent_id)
        self.assertEqual("ACTIVE", added[0].status)
        self.assertIsNotNone(added[0].next_run_at)
        self.assertEqual(
            template.inspection_template_id,
            added[0].inspection_template_id,
        )
        self.assertEqual(
            template_version.inspection_template_version_id,
            added[0].inspection_template_version_id,
        )
        self.assertEqual(
            default_selected_check_ids("DAILY"),
            result.selected_check_ids,
        )
        self.assertEqual(2, result.system_target_count)
        uow.business_systems.list_system_resource_rows.assert_awaited_once_with(SYSTEM_ID)
        uow.agents.active_version_target_ids.assert_not_awaited()

    async def test_create_plan_includes_baseline_for_mixed_system(
        self,
    ) -> None:
        service = object.__new__(InspectionConfigurationMixin)
        template, template_version = self._template()
        template_version.definition_json = {
            **template_version.definition_json,
            "selected_check_ids": ["oracle.session.count"],
            "evidence_steps": [
                step
                for step in template_version.definition_json["evidence_steps"]
                if "ORACLE" in step.get("supported_db_types", ())
            ],
        }
        agent_version_id = uuid7()
        oracle_target_id = uuid7()
        mysql_target_id = uuid7()
        targets = {
            oracle_target_id: SimpleNamespace(
                target_id=oracle_target_id,
                display_name="Oracle 生产库",
                db_type="ORACLE",
            ),
            mysql_target_id: SimpleNamespace(
                target_id=mysql_target_id,
                display_name="MySQL 订单库",
                db_type="MYSQL",
            ),
        }
        uow = SimpleNamespace(
            inspections=SimpleNamespace(
                add_plan=AsyncMock(),
                get_inspection_template=AsyncMock(return_value=template),
                get_inspection_template_version=AsyncMock(
                    return_value=template_version
                ),
            ),
            agents=SimpleNamespace(
                get_active=AsyncMock(
                    return_value=SimpleNamespace(binding_id=agent_version_id)
                ),
                active_version_target_ids=AsyncMock(
                    return_value=[oracle_target_id, mysql_target_id]
                ),
            ),
            targets=SimpleNamespace(
                get_scoped=AsyncMock(
                    side_effect=lambda *, target_id, domain_id: (
                        targets.get(target_id) if domain_id == 100 else None
                    )
                )
            ),
            outbox=SimpleNamespace(add=AsyncMock()),
        )

        configure_inspection_system(uow, targets.values(), domain_id=100, business_system_id=SYSTEM_ID)

        async def execute_idempotently(**kwargs):
            return await kwargs["handler"](uow, datetime.now(UTC))

        service._idempotent = execute_idempotently
        with self.subTest(database_types="ORACLE,MYSQL"):
            await service.create_inspection_plan(
                scope=self._scope(),
                request=InspectionPlanCreate(
                business_system_id=SYSTEM_ID,
                    display_name="仅 Oracle 的巡检模板",
                    agent_id=uuid7(),
                    schedule_type="DAILY",
                    cron_expression="0 13 * * *",
                    timezone="Asia/Shanghai",
                    inspection_template_id=template.inspection_template_id,
                    timeout_seconds=1800,
                ),
                idempotency_key="inspection-create-mixed-database",
            )

        uow.inspections.add_plan.assert_awaited_once()

    async def test_delete_plan_requires_disabled_plan_without_execution_history(self) -> None:
        service = object.__new__(AIOpsConfigurationService)
        plan = self._plan(status="DISABLED")
        template, template_version = self._template()
        template.inspection_template_id = plan.inspection_template_id
        template_version.inspection_template_version_id = (
            plan.inspection_template_version_id
        )
        inspections = SimpleNamespace(
            get_plan_scoped=AsyncMock(return_value=plan),
            plan_has_fires=AsyncMock(return_value=False),
            get_inspection_template=AsyncMock(return_value=template),
            get_inspection_template_version=AsyncMock(
                return_value=template_version
            ),
            delete_plan=AsyncMock(),
        )
        uow = SimpleNamespace(
            inspections=inspections,
            agents=SimpleNamespace(
                get=AsyncMock(return_value=None),
                version_target_ids=AsyncMock(return_value=[]),
            ),
        )

        configure_inspection_system(uow, [], domain_id=100, business_system_id=SYSTEM_ID)

        async def execute_idempotently(**kwargs):
            return await kwargs["handler"](uow, datetime.now(UTC))

        service._idempotent = execute_idempotently
        result = await service.delete_inspection_plan(
            scope=self._scope(),
            plan_id=plan.inspection_plan_id,
            expected_version=3,
            idempotency_key="inspection-delete-1",
        )

        self.assertEqual(plan.inspection_plan_id, result.plan_id)
        inspections.delete_plan.assert_awaited_once_with(plan)

        inspections.plan_has_fires.return_value = True
        inspections.delete_plan.reset_mock()
        with self.assertRaises(AIOpsApplicationError) as raised:
            await service.delete_inspection_plan(
                scope=self._scope(),
                plan_id=plan.inspection_plan_id,
                expected_version=3,
                idempotency_key="inspection-delete-2",
            )
        self.assertEqual("OPS_STATE_CONFLICT", raised.exception.code)
        inspections.delete_plan.assert_not_awaited()

    async def test_activate_restores_disabled_plan(self) -> None:
        entity = self._plan(status="DISABLED")
        service, uow = self._command_service(entity)

        result = await service.command_inspection_plan(
            scope=self._scope(),
            plan_id=entity.inspection_plan_id,
            command="activate",
            expected_version=3,
            idempotency_key="inspection-activate-1",
        )

        self.assertEqual("ACTIVE", result.status)
        self.assertEqual("ACTIVE", entity.status)
        self.assertIsNotNone(entity.next_run_at)
        uow.agents.get_active.assert_awaited_once()
        uow.outbox.add.assert_awaited_once()

    async def test_pause_rejects_disabled_plan(self) -> None:
        entity = self._plan(status="DISABLED")
        service, _ = self._command_service(entity)

        with self.assertRaises(AIOpsApplicationError) as raised:
            await service.command_inspection_plan(
                scope=self._scope(),
                plan_id=entity.inspection_plan_id,
                command="pause",
                expected_version=3,
                idempotency_key="inspection-pause-1",
            )

        self.assertEqual("OPS_STATE_CONFLICT", raised.exception.code)


class DiagnosticSourceCreationTest(unittest.IsolatedAsyncioTestCase):
    def test_list_projection_includes_configured_endpoint(self) -> None:
        now = datetime.now(UTC)
        summary = _diagnostic_source_summary(
            SimpleNamespace(
                diagnostic_source_id=uuid7(),
                display_name="Dev Prometheus",
                source_type="PROMETHEUS",
                endpoint="http://127.0.0.1:9090",
                adapter_id="prometheus",
                adapter_version="1.0.0",
                status="ENABLED",
                connectivity_status="CONNECTED",
                connectivity_check_request_id=None,
                connectivity_check_requested_at=None,
                last_connectivity_check_at=now,
                row_version=1,
                updated_at=now,
            )
        )

        self.assertEqual("http://127.0.0.1:9090", summary.endpoint)
        self.assertIn("endpoint", summary.model_dump())

    async def test_create_queues_connectivity_check_without_network(self) -> None:
        scope = ConfigurationScope(
            domain_id=100,
            principal_id="PORTAL:km_portal",
            actor_id="portal-user-1",
            request_id="request-1",
            trace_id="trace-1",
        )
        repository = AsyncMock()
        outbox = AsyncMock()
        uow = SimpleNamespace(
            diagnostic_sources=repository,
            managed_credentials=object(),
            outbox=outbox,
        )
        service = object.__new__(AIOpsConfigurationService)
        service._diagnostic_source_catalog = (
            DiagnosticSourceAdapterCatalog()
        )
        service._diagnostic_source_registry = AsyncMock()

        async def execute_handler(**kwargs):
            return await kwargs["handler"](uow, datetime.now(UTC))

        service._idempotent = AsyncMock(side_effect=execute_handler)
        with patch(
            "aiops_agent.application.configuration."
            "source_connection_test.run_diagnostic_source_health_check",
            new=AsyncMock(
                return_value=DiagnosticSourceConnectionTestResult(
                    ok=True,
                    discovered_capabilities=("health.check",),
                )
            ),
        ) as health_check:
            result = await service.create_diagnostic_source(
                scope=scope,
                request=DiagnosticSourceCreate(
                    display_name="Dev Prometheus",
                    source_type="PROMETHEUS",
                    endpoint="http://127.0.0.1:9090",
                ),
                idempotency_key="create-source-1",
            )

        self.assertTrue(result.connectivity_check_pending)
        self.assertEqual("CHECKING", result.connectivity_status)
        self.assertEqual("DISABLED", result.status)
        self.assertIsNone(result.last_connectivity_check_at)
        self.assertIsNone(result.last_connectivity_success_at)
        health_check.assert_not_awaited()
        repository.add.assert_awaited_once()
        self.assertEqual(2, outbox.add.await_count)
        event_types = [
            call.args[0].event_type for call in outbox.add.await_args_list
        ]
        self.assertEqual(
            ["DIAGNOSTIC_SOURCE_CREATED", "SOURCE_CONNECTIVITY_CHECK_REQUESTED"],
            event_types,
        )


    async def test_saved_source_connectivity_check_returns_pending_state(self) -> None:
        now = datetime.now(UTC)
        source_id = uuid7()
        credential_id = uuid7()
        entity = DiagnosticSourceEntity(
            diagnostic_source_id=source_id,
            domain_id=100,
            display_name="Dev Prometheus",
            source_type="PROMETHEUS",
            adapter_id="prometheus",
            adapter_version="1.0.0",
            endpoint="http://127.0.0.1:9090",
            auth_credential_id=credential_id,
            webhook_credential_id=None,
            tls_profile_ref=None,
            webhook_key_hash=None,
            previous_webhook_key_hash=None,
            previous_webhook_key_expires_at=None,
            declared_capabilities_json={"metric.query_range": {}},
            discovered_capabilities_json=None,
            config_json={},
            status="DISABLED",
            connectivity_status="UNKNOWN",
            connectivity_check_request_id=None,
            connectivity_check_requested_at=None,
            last_connectivity_check_at=None,
            last_connectivity_success_at=None,
            last_error_code=None,
            row_version=1,
            connectivity_version=1,
            created_by="portal-user-1",
            updated_by="portal-user-1",
            created_at=now,
            updated_at=now,
        )
        repository = AsyncMock()
        repository.get_scoped.return_value = entity
        uow = SimpleNamespace(
            diagnostic_sources=repository,
            outbox=AsyncMock(),
            managed_credentials=object(),
            session=AsyncMock(),
        )
        service = object.__new__(AIOpsConfigurationService)
        service._diagnostic_source_catalog = DiagnosticSourceAdapterCatalog()
        service._diagnostic_source_registry = AsyncMock()
        service._managed_credentials = AsyncMock()
        service._managed_credentials.read.return_value = {"token": "secret"}

        async def execute_handler(**kwargs):
            return await kwargs["handler"](uow, now)

        service._idempotent = AsyncMock(side_effect=execute_handler)
        scope = ConfigurationScope(
            domain_id=100,
            principal_id="PORTAL:km_portal",
            actor_id="portal-user-1",
            request_id="request-2",
            trace_id="trace-2",
        )
        with patch(
            "aiops_agent.application.configuration."
            "source_connection_test.run_diagnostic_source_health_check",
            new=AsyncMock(
                return_value=DiagnosticSourceConnectionTestResult(
                    ok=False,
                    error_code="SOURCE_UNREACHABLE",
                )
            ),
        ) as health_check:
            result = await service.check_diagnostic_source_connectivity(
                scope=scope,
                source_id=source_id,
                expected_version=1,
                idempotency_key="check-source-1",
            )

        self.assertEqual("CHECKING", result.connectivity_status)
        self.assertIsNone(result.last_error_code)
        self.assertTrue(result.connectivity_check_pending)
        self.assertEqual(2, result.connectivity_version)
        health_check.assert_not_awaited()
        service._managed_credentials.read.assert_not_awaited()

        uow.outbox.add.assert_awaited_once()
        self.assertEqual("SOURCE_CONNECTIVITY_CHECK_REQUESTED", uow.outbox.add.await_args.args[0].event_type)



class TargetCreationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scope = ConfigurationScope(
            domain_id=100,
            principal_id="PORTAL:km_portal",
            actor_id="portal-user-1",
            request_id="request-1",
            trace_id="trace-1",
        )
        self.now = datetime.now(UTC)
        self.targets = AsyncMock()
        self.work_items = AsyncMock()
        self.outbox = AsyncMock()
        self.uow = SimpleNamespace(
            targets=self.targets,
            managed_credentials=object(),
            work_items=self.work_items,
            outbox=self.outbox,
            session=AsyncMock(),
            commit=AsyncMock(),
        )
        self.service = object.__new__(AIOpsConfigurationService)
        self.service._managed_credentials = AsyncMock()
        self.service._managed_credentials.put.return_value = SimpleNamespace(
            credential_id=uuid7()
        )
        self.service._managed_credentials.read.return_value = {
            "username": "kbot_monitor",
            "password": "secret",
        }
        self.service._target_connection_tester = AsyncMock()

        async def execute_handler(**kwargs):
            return await kwargs["handler"](self.uow, self.now)

        self.service._idempotent = AsyncMock(side_effect=execute_handler)

        class UowContext:
            async def __aenter__(inner_self):
                return self.uow

            async def __aexit__(inner_self, exc_type, exc, traceback):
                return False

        self.service._uow_factory = UowContext
        self.create_request = TargetCreate(
            display_name="Oracle Dev",
            db_type="ORACLE",
            version_code="19c",
            environment="DEV",
            importance_level=4,
            readonly_connection_enabled=True,
            oracle_container_scope="PDB",
            oracle_pdb_name="PDB01",
            endpoint={
                "host": "10.0.0.190",
                "port": 1521,
                "service": "PDB01",
                "tls_enabled": False,
            },
            diagnostic_credential={
                "username": "kbot_monitor",
                "password": "secret",
            },
        )

    def _connected_result(self) -> TargetConnectionTestResult:
        return TargetConnectionTestResult(
            ok=True,
            database_version="19.0.0.0.0",
            oracle_container_scope="PDB",
            oracle_container_name="PDB01",
            oracle_container_number=3,
            oracle_database_name="ORCL",
        )

    async def test_create_disables_target_and_checks_connectivity(self) -> None:
        self.service._target_connection_tester.return_value = self._connected_result()
        result = await self.service.create_target(
            scope=self.scope,
            request=self.create_request,
            idempotency_key="create-target-1",
        )

        self.assertEqual("DISABLED", result.status)
        self.assertEqual(4, result.importance_level)
        self.assertEqual("CONNECTED", result.connectivity_status)
        self.assertEqual("UNKNOWN", result.observed_status)
        self.assertEqual("PDB", result.oracle_container_scope)
        self.assertEqual("PDB01", result.oracle_pdb_name)
        self.assertEqual("PDB", result.observed_oracle_container_scope)
        self.assertEqual("PDB01", result.observed_oracle_container_name)
        self.assertFalse(result.connectivity_check_pending)
        self.assertIsNotNone(result.last_connectivity_check_at)
        self.assertIsNotNone(result.last_connectivity_success_at)
        self.service._target_connection_tester.assert_awaited_once()
        self.assertEqual(
            ["TARGET_CREATED"],
            [call.args[0].event_type for call in self.outbox.add.await_args_list],
        )

    async def test_create_records_unreachable_connectivity(self) -> None:
        self.service._target_connection_tester.return_value = (
            TargetConnectionTestResult(
                ok=False,
                error_code="ORACLE_AUTH_FAILED",
            )
        )
        result = await self.service.create_target(
            scope=self.scope,
            request=self.create_request,
            idempotency_key="create-target-2",
        )

        self.assertEqual("DISABLED", result.status)
        self.assertEqual("UNREACHABLE", result.connectivity_status)
        self.assertEqual("ORACLE_AUTH_FAILED", result.last_error_code)
        self.assertFalse(result.connectivity_check_pending)
        self.assertIsNone(result.last_connectivity_success_at)
        self.assertEqual(
            ["TARGET_CREATED"],
            [call.args[0].event_type for call in self.outbox.add.await_args_list],
        )

    async def test_patch_checks_connectivity_without_outbox_request(self) -> None:
        target_id = uuid7()
        entity = TargetEntity(
            target_id=target_id,
            domain_id=self.scope.domain_id,
            display_name="Oracle Dev",
            db_type="ORACLE",
            version_code="19c",
            environment="DEV",
            db_role="UNKNOWN",
            deployment_type="SINGLE_INSTANCE",
            rac_node_number=None,
            oracle_container_scope="PDB",
            oracle_pdb_name="PDB01",
            observed_oracle_container_scope=None,
            observed_oracle_container_name=None,
            observed_oracle_container_number=None,
            observed_oracle_database_name=None,
            endpoint_json={
                "host": "10.0.0.190",
                "port": 1521,
                "service": "PDB01",
                "tls_enabled": False,
            },
            readonly_connection_enabled=True,
            controlled_change_enabled=False,
            diagnostic_credential_id=uuid7(),
            execution_credential_id=None,
            importance_level=3,
            capabilities_json={},
            status="ENABLED",
            connectivity_status="CONNECTED",
            observed_status="UNKNOWN",
            connectivity_check_request_id=None,
            connectivity_check_requested_at=None,
            last_connectivity_check_at=self.now,
            last_connectivity_success_at=self.now,
            last_error_code=None,
            row_version=3,
            connectivity_version=1,
            created_by=self.scope.actor_id,
            updated_by=self.scope.actor_id,
            created_at=self.now,
            updated_at=self.now,
        )
        self.targets.get_scoped.return_value = entity
        self.service._target_connection_tester.return_value = self._connected_result()
        result = await self.service.patch_target(
            scope=self.scope,
            target_id=target_id,
            request=TargetPatch(oracle_pdb_name="PDB02"),
            expected_version=3,
        )

        self.assertEqual("DISABLED", result.status)
        self.assertEqual("CONNECTED", result.connectivity_status)
        self.assertEqual("PDB02", result.oracle_pdb_name)
        self.assertFalse(result.connectivity_check_pending)
        self.service._target_connection_tester.assert_awaited_once()
        self.assertEqual(
            ["TARGET_UPDATED"],
            [call.args[0].event_type for call in self.outbox.add.await_args_list],
        )

    async def test_saved_target_connectivity_check_returns_final_state(self) -> None:
        target_id = uuid7()
        entity = TargetEntity(
            target_id=target_id,
            domain_id=self.scope.domain_id,
            display_name="Oracle Dev",
            db_type="ORACLE",
            version_code="19c",
            environment="DEV",
            db_role="UNKNOWN",
            oracle_container_scope="PDB",
            oracle_pdb_name="PDB01",
            observed_oracle_container_scope=None,
            observed_oracle_container_name=None,
            observed_oracle_container_number=None,
            observed_oracle_database_name=None,
            endpoint_json={
                "host": "10.0.0.190",
                "port": 1521,
                "service": "PDB01",
                "tls_enabled": False,
            },
            readonly_connection_enabled=True,
            controlled_change_enabled=False,
            diagnostic_credential_id=uuid7(),
            execution_credential_id=None,
            importance_level=3,
            capabilities_json={},
            status="DISABLED",
            connectivity_status="UNKNOWN",
            observed_status="UNKNOWN",
            connectivity_check_request_id=None,
            connectivity_check_requested_at=None,
            last_connectivity_check_at=None,
            last_connectivity_success_at=None,
            last_error_code=None,
            row_version=1,
            connectivity_version=1,
            created_by=self.scope.actor_id,
            updated_by=self.scope.actor_id,
            created_at=self.now,
            updated_at=self.now,
        )
        self.targets.get_scoped.return_value = entity
        self.service._target_connection_tester.return_value = (
            TargetConnectionTestResult(
                ok=False,
                error_code="ORACLE_CONTAINER_MISMATCH",
                oracle_container_scope="CDB_ROOT",
                oracle_container_name="CDB$ROOT",
                oracle_container_number=1,
                oracle_database_name="ORCL",
            )
        )
        result = await self.service.request_target_connectivity_check(
            scope=self.scope,
            target_id=target_id,
            expected_version=1,
            idempotency_key="check-target-1",
        )

        self.assertEqual("MISCONFIGURED", result.connectivity_status)
        self.assertEqual("ORACLE_CONTAINER_MISMATCH", result.last_error_code)
        self.assertEqual("CDB_ROOT", result.observed_oracle_container_scope)
        self.assertFalse(result.connectivity_check_pending)
        self.assertEqual(2, result.connectivity_version)
        self.service._target_connection_tester.assert_awaited_once()
        self.service._managed_credentials.read.assert_awaited_once()


class DiagnosticSourceDeletionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scope = ConfigurationScope(
            domain_id=100,
            principal_id="PORTAL:km_portal",
            actor_id="portal-user-1",
            request_id="request-1",
            trace_id="trace-1",
        )
        self.source_id = uuid7()
        self.source_credential_id = uuid7()
        self.webhook_credential_id = uuid7()
        now = datetime.now(UTC)
        self.entity = DiagnosticSourceEntity(
            diagnostic_source_id=self.source_id,
            domain_id=self.scope.domain_id,
            display_name="OEM",
            source_type="OEM",
            adapter_id="oem",
            adapter_version="1.0.0",
            endpoint="https://oem.example.com/em",
            auth_credential_id=self.source_credential_id,
            webhook_credential_id=self.webhook_credential_id,
            tls_profile_ref=None,
            webhook_key_hash=None,
            previous_webhook_key_hash=None,
            previous_webhook_key_expires_at=None,
            declared_capabilities_json={"metric.query_range": {}},
            discovered_capabilities_json=None,
            config_json={},
            status="DISABLED",
            connectivity_status="UNKNOWN",
            connectivity_check_request_id=None,
            connectivity_check_requested_at=None,
            last_connectivity_check_at=None,
            last_connectivity_success_at=None,
            last_error_code=None,
            row_version=3,
            connectivity_version=1,
            created_by=self.scope.actor_id,
            updated_by=self.scope.actor_id,
            created_at=now,
            updated_at=now,
        )
        self.repository = AsyncMock()
        self.repository.get_scoped.return_value = self.entity
        self.uow = SimpleNamespace(
            diagnostic_sources=self.repository,
            managed_credentials=object(),
            session=AsyncMock(),
            commit=AsyncMock(),
        )
        self.managed_credentials = SimpleNamespace(revoke=AsyncMock())
        self.service = object.__new__(AIOpsConfigurationService)
        self.service._managed_credentials = self.managed_credentials
        self.service._diagnostic_source_catalog = None

        async def execute_handler(**kwargs):
            return await kwargs["handler"](self.uow, datetime.now(UTC))

        self.service._idempotent = AsyncMock(side_effect=execute_handler)

    async def test_patch_rejects_removing_the_last_access_route(self) -> None:
        self.entity.endpoint = None

        class UowContext:
            async def __aenter__(inner_self):
                return self.uow

            async def __aexit__(inner_self, exc_type, exc, traceback):
                return False

        self.service._uow_factory = UowContext
        with self.assertRaises(AIOpsApplicationError) as caught:
            await self.service.patch_diagnostic_source(
                scope=self.scope,
                source_id=self.source_id,
                request=DiagnosticSourcePatch(webhook_credentials=None),
                expected_version=3,
            )
        self.assertEqual("OPS_VALIDATION_FAILED", caught.exception.code)

    async def test_deletes_disabled_source_and_revokes_credentials(self) -> None:
        result = await self.service.delete_diagnostic_source(
            scope=self.scope,
            source_id=self.source_id,
            expected_version=3,
            idempotency_key="delete-monitor-source-1",
        )

        self.assertEqual(self.source_id, result.source_id)
        self.repository.get_scoped.assert_awaited_once_with(
            diagnostic_source_id=self.source_id,
            domain_id=self.scope.domain_id,
            lock=True,
        )
        self.repository.delete_source.assert_awaited_once_with(self.entity)
        self.assertEqual(2, self.managed_credentials.revoke.await_count)

    async def test_rejects_deleting_active_source(self) -> None:
        self.entity.status = "ENABLED"

        with self.assertRaises(AIOpsApplicationError) as caught:
            await self.service.delete_diagnostic_source(
                scope=self.scope,
                source_id=self.source_id,
                expected_version=3,
                idempotency_key="delete-monitor-source-2",
            )

        self.assertEqual(409, caught.exception.status_code)
        self.repository.delete_source.assert_not_awaited()
        self.managed_credentials.revoke.assert_not_awaited()


class ConfigurationContractTest(unittest.TestCase):
    def test_target_version_must_match_verified_database_profile(self) -> None:
        with self.assertRaisesRegex(ValidationError, "ORACLE仅支持登记版本"):
            TargetCreate(
                display_name="错误版本",
                db_type="ORACLE",
                version_code="8.4",
                environment="DEV",
            )

    def test_target_importance_level_is_application_validated(self) -> None:
        target = TargetCreate(
            display_name="低重要程度测试库",
            db_type="ORACLE",
            version_code="19c",
            environment="DEV",
            importance_level=1,
        )
        self.assertEqual(1, target.importance_level)
        with self.assertRaises(ValidationError):
            TargetCreate(
                display_name="非法重要程度测试库",
                db_type="ORACLE",
                version_code="19c",
                environment="DEV",
                importance_level=6,
            )

    def test_policy_rules_validator_supports_instance_invocation(self) -> None:
        PolicyConfigurationMixin()._validate_policy_rules(
            {
                "schema_version": "ops.policy.v1",
                "readonly_database_enabled": False,
                "auto_alert_enabled": True,
                "auto_observe_min_severity": "CRITICAL",
                "auto_observe_min_target_level": 1,
                "alert_cooldown_seconds": 900,
            }
        )

    def test_target_contract_rejects_identity_and_plain_password(self) -> None:
        payload = {
            "display_name": "ERP 生产库",
            "db_type": "ORACLE",
            "version_code": "19c",
            "environment": "PROD",
            "oracle_container_scope": "PDB",
            "oracle_pdb_name": "ERP",
            "readonly_connection_enabled": True,
            "endpoint": {
                "host": "erp-db.internal",
                "port": 1521,
                "service": "ERP",
            },
            "diagnostic_credential": {
                "username": "readonly",
                "password": "secret",
            },
        }
        TargetCreate.model_validate(payload)
        with self.assertRaises(ValidationError):
            TargetCreate.model_validate(
                {**payload, "domain_id": 100, "password": "secret"}
            )

    def test_target_contract_supports_monitor_only_logical_database(self) -> None:
        target = TargetCreate.model_validate(
            {
                "display_name": "仅监控 Oracle",
                "db_type": "ORACLE",
                "version_code": "19c",
                "environment": "PROD",
            }
        )

        self.assertFalse(target.readonly_connection_enabled)
        self.assertIsNone(target.endpoint)
        self.assertIsNone(target.diagnostic_credential)

    def test_target_contract_requires_credentials_for_selected_access(self) -> None:
        with self.assertRaises(ValidationError):
            TargetCreate.model_validate(
                {
                    "display_name": "缺少凭据的 Oracle",
                    "db_type": "ORACLE",
                    "version_code": "19c",
                    "environment": "PROD",
                    "readonly_connection_enabled": True,
                    "endpoint": {
                        "host": "db.internal",
                        "port": 1521,
                        "service": "PDB01",
                    },
                }
            )
        with self.assertRaises(ValidationError):
            TargetCreate.model_validate(
                {
                    "display_name": "缺少执行凭据的 Oracle",
                    "db_type": "ORACLE",
                    "version_code": "19c",
                    "environment": "PROD",
                    "readonly_connection_enabled": True,
                    "controlled_change_enabled": True,
                    "endpoint": {
                        "host": "db.internal",
                        "port": 1521,
                        "service": "PDB01",
                    },
                    "diagnostic_credential": {
                        "username": "readonly",
                        "password": "secret",
                    },
                }
            )

    def test_diagnostic_source_endpoint_rejects_embedded_credentials(self) -> None:
        with self.assertRaises(ValidationError):
            DiagnosticSourceCreate.model_validate(
                {
                    "display_name": "Prometheus",
                    "source_type": "PROMETHEUS",
                    "endpoint": "https://user:pass@prom.example.com",
                }
            )

    def test_diagnostic_source_accepts_structured_adapter_config(self) -> None:
        source = DiagnosticSourceCreate.model_validate(
            {
                "display_name": "Loki",
                "source_type": "LOKI",
                "endpoint": "https://loki.example.com",
                "config": {"tenant_id": "ops"},
            }
        )
        self.assertEqual("ops", source.config["tenant_id"])

    def test_diagnostic_source_rejects_internal_adapter_protocol(self) -> None:
        with self.assertRaises(ValidationError):
            DiagnosticSourceCreate.model_validate(
                {
                    "display_name": "Prometheus",
                    "source_type": "PROMETHEUS",
                    "adapter_id": "prometheus",
                    "adapter_version": "1.0.0",
                    "endpoint": "https://prom.example.com",
                    "declared_capabilities": {
                        "metric.query_range": {}
                    },
                }
            )

    def test_application_rejects_adapter_capability_mismatch(self) -> None:
        service = object.__new__(AIOpsConfigurationService)
        service._diagnostic_source_catalog = (
            DiagnosticSourceAdapterCatalog()
        )

        service._validate_diagnostic_source_adapter(
            source_type="PROMETHEUS",
            adapter_id="prometheus",
            adapter_version="1.0.0",
            declared_capabilities={"metric.query_range": {}},
        )
        with self.assertRaises(AIOpsApplicationError) as caught:
            service._validate_diagnostic_source_adapter(
                source_type="PROMETHEUS",
                adapter_id="prometheus",
                adapter_version="1.0.0",
                declared_capabilities={"log.query": {}},
            )
        self.assertEqual("OPS_VALIDATION_FAILED", caught.exception.code)

    def test_application_derives_adapter_from_source_type(self) -> None:
        descriptor = DiagnosticSourceAdapterCatalog().describe_source_type(
            source_type="PROMETHEUS"
        )

        self.assertEqual("prometheus", descriptor.adapter_id)
        self.assertEqual("1.0.0", descriptor.adapter_version)
        self.assertIn("metric.query_range", descriptor.capabilities)

    def test_application_normalizes_only_supported_source_config(self) -> None:
        service = object.__new__(AIOpsConfigurationService)
        service._diagnostic_source_catalog = (
            DiagnosticSourceAdapterCatalog()
        )

        self.assertEqual(
            {"target_label": "target_key"},
            service._normalize_source_config(
                source_type="ALERTMANAGER", config={}
            ),
        )
        with self.assertRaises(AIOpsApplicationError):
            service._normalize_source_config(
                source_type="ALERTMANAGER",
                config={"target_label": "instance"},
            )
        self.assertEqual(
            {"tenant_id": "ops"},
            service._normalize_source_config(
                source_type="LOKI", config={"tenant_id": " ops "}
            ),
        )
        with self.assertRaises(AIOpsApplicationError):
            service._normalize_source_config(
                source_type="PROMETHEUS",
                config={"custom_query": "up"},
            )

    def test_alertmanager_accepts_webhook_only_configuration(self) -> None:
        source = DiagnosticSourceCreate.model_validate(
            {
                "display_name": "Alertmanager",
                "source_type": "ALERTMANAGER",
                "webhook_credentials": {"webhook_secret": "secret"},
            }
        )

        self.assertIsNone(source.endpoint)

    def test_diagnostic_source_requires_endpoint_or_webhook_credential(self) -> None:
        with self.assertRaises(ValidationError):
            DiagnosticSourceCreate.model_validate(
                {
                    "display_name": "Prometheus",
                    "source_type": "LOKI",
                }
            )
