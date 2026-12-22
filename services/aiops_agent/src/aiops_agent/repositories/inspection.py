"""巡检 Plan、Fire 和版本化 Report 聚合 Repository。"""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import (
    Select,
    and_,
    case,
    column,
    delete,
    func,
    or_,
    select,
    table,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession

from aiops_agent.application.errors import StateConflictError
from aiops_agent.entities import (
    InspectionFireEntity,
    InspectionPlanEntity,
    InspectionTemplateEntity,
    InspectionTemplateVersionEntity,
    OpsConversationEntity,
    OpsConversationTurnEntity,
    OpsRunEntity,
    OutboxEntity,
    ReportEntity,
    ReportSourceEntity,
    SessionReportTemplateEntity,
    SessionReportTemplateVersionEntity,
    TargetEntity,
)
from aiops_agent.repositories._base import AIOpsRepository


@dataclass(frozen=True)
class InspectionTurnState:
    """Scheduler 收敛巡检所需的最小 Turn 状态投影。"""

    turn_id: UUID
    status: str


class InspectionRepository(AIOpsRepository):
    def __init__(
        self,
        session: AsyncSession,
        assert_active: Callable[[], None] | None = None,
    ):
        super().__init__(session, assert_active)

    async def add_plan(
        self, entity: InspectionPlanEntity
    ) -> InspectionPlanEntity:
        return await self._add(entity)

    async def lock_system_plans(self, *, business_system_id, domain_id):
        self._check_active()
        statement = select(InspectionPlanEntity).where(
            InspectionPlanEntity.business_system_id == business_system_id,
            InspectionPlanEntity.domain_id == domain_id,
        ).order_by(InspectionPlanEntity.inspection_plan_id).with_for_update().execution_options(populate_existing=True)
        return list((await self._session.execute(statement)).scalars())

    async def skip_queued_for_offline(self, *, inspection_plan_id, now):
        self._check_active()
        result = await self._session.execute(update(InspectionFireEntity).where(
            InspectionFireEntity.inspection_plan_id == inspection_plan_id,
            InspectionFireEntity.status == "QUEUED",
        ).values(status="SKIPPED", skip_reason="BUSINESS_SYSTEM_OFFLINE", completed_at=now, updated_at=now))
        return result.rowcount

    async def lock_plan_for_dispatch(self, *, inspection_plan_id):
        self._check_active()
        statement = select(InspectionPlanEntity.inspection_plan_id).where(
            InspectionPlanEntity.inspection_plan_id == inspection_plan_id,
        ).with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def list_system_period_sources(
        self, *, domain_id, business_system_id: UUID,
        period_start: datetime, period_end: datetime,
    ):
        """读取系统期内批次及运行，外连接保留未生成运行的批次。"""
        self._check_active()
        statement = (
            select(InspectionFireEntity, OpsRunEntity)
            .join(InspectionPlanEntity,
                  InspectionPlanEntity.inspection_plan_id == InspectionFireEntity.inspection_plan_id)
            .outerjoin(OpsRunEntity, and_(
                OpsRunEntity.inspection_fire_id == InspectionFireEntity.inspection_fire_id,
                OpsRunEntity.domain_id == domain_id,
                OpsRunEntity.workflow_kind == "INSPECTION",
            ))
            .where(
                InspectionPlanEntity.domain_id == domain_id,
                InspectionPlanEntity.business_system_id == business_system_id,
                InspectionFireEntity.scheduled_for >= period_start,
                InspectionFireEntity.scheduled_for < period_end,
            )
            .order_by(InspectionFireEntity.scheduled_for, OpsRunEntity.ops_run_id)
        )
        return list((await self._session.execute(statement)).all())

    async def delete_plan(self, entity: InspectionPlanEntity) -> None:
        """删除用例层已经确认可安全移除的未执行巡检计划。"""
        self._check_active()
        await self._session.delete(entity)
        await self._session.flush()

    async def plan_has_fires(self, *, inspection_plan_id: UUID) -> bool:
        """计划一旦产生执行批次就必须保留，作为运行与报告审计依据。"""
        self._check_active()
        return bool(
            await self._session.scalar(
                select(
                    select(InspectionFireEntity.inspection_fire_id)
                    .where(
                        InspectionFireEntity.inspection_plan_id
                        == inspection_plan_id
                    )
                    .exists()
                )
            )
        )

    async def add_fire(
        self, entity: InspectionFireEntity
    ) -> InspectionFireEntity:
        return await self._add(entity)

    async def add_report(self, entity: ReportEntity) -> ReportEntity:
        return await self._add(entity)

    async def add_report_sources(
        self, entities: list[ReportSourceEntity]
    ) -> list[ReportSourceEntity]:
        return await self._add_all(entities)

    async def list_report_sources(
        self, *, report_id: UUID
    ) -> list[ReportSourceEntity]:
        """读取一个冻结报告的来源链，供版本化编辑时原样继承。"""
        self._check_active()
        statement = select(ReportSourceEntity).where(
            ReportSourceEntity.report_id == report_id
        )
        return list((await self._session.execute(statement)).scalars())

    async def add_session_report_template(self, entity):
        return await self._add(entity)

    async def add_session_report_template_version(self, entity):
        return await self._add(entity)

    async def list_session_report_templates(self, *, domain_id: int):
        self._check_active()
        rows = await self._session.scalars(
            select(SessionReportTemplateEntity)
            .where(SessionReportTemplateEntity.domain_id == domain_id)
            .order_by(
                SessionReportTemplateEntity.created_at.desc(),
                SessionReportTemplateEntity.template_id.desc(),
            )
        )
        return list(rows)

    async def get_session_report_template(
        self, *, domain_id: int, template_id: UUID, lock: bool = False
    ):
        statement = select(SessionReportTemplateEntity).where(
            SessionReportTemplateEntity.domain_id == domain_id,
            SessionReportTemplateEntity.template_id == template_id,
        )
        if lock: statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def get_session_report_template_version(
        self, *, template_version_id: UUID
    ):
        self._check_active()
        return await self._session.get(
            SessionReportTemplateVersionEntity, template_version_id
        )

    async def list_session_report_template_versions(
        self, *, template_id: UUID
    ):
        self._check_active()
        rows = await self._session.scalars(
            select(SessionReportTemplateVersionEntity)
            .where(SessionReportTemplateVersionEntity.template_id == template_id)
            .order_by(
                SessionReportTemplateVersionEntity.version_no.desc(),
                SessionReportTemplateVersionEntity.created_at.desc(),
            )
        )
        return list(rows)

    async def lock_domain(self, *, domain_id: int) -> bool:
        """锁定父 Domain 行，串行化默认模板切换。"""
        self._check_active()
        domain = table("KBOT_PLATFORM_DOMAIN", column("DOMAIN_ID"))
        value = await self._session.scalar(
            select(domain.c.DOMAIN_ID)
            .where(domain.c.DOMAIN_ID == domain_id)
            .with_for_update()
        )
        return value is not None

    async def clear_default_session_report_template(
        self, *, domain_id: int, keep_template_id: UUID | None = None
    ) -> None:
        self._check_active()
        statement = update(SessionReportTemplateEntity).where(
            SessionReportTemplateEntity.domain_id == domain_id,
            SessionReportTemplateEntity.is_default == 1,
        )
        if keep_template_id is not None:
            statement = statement.where(
                SessionReportTemplateEntity.template_id != keep_template_id
            )
        await self._session.execute(
            statement
            .values(
                is_default=0,
                row_version=SessionReportTemplateEntity.row_version + 1,
                updated_at=datetime.now(UTC),
            )
            .execution_options(synchronize_session=False)
        )

    async def count_reports_by_template_refs(
        self, *, domain_id: int, template_refs: Collection[str]
    ) -> dict[str, int]:
        self._check_active()
        if not template_refs:
            return {}
        rows = await self._session.execute(
            select(
                ReportEntity.template_id,
                func.count(ReportEntity.report_id),
            )
            .join(
                OpsRunEntity,
                OpsRunEntity.ops_run_id == ReportEntity.ops_run_id,
            )
            .where(
                OpsRunEntity.domain_id == domain_id,
                ReportEntity.template_id.in_(tuple(template_refs)),
                ReportEntity.is_current == 1,
                ReportEntity.source_conversation_id.is_not(None),
            )
            .group_by(ReportEntity.template_id)
        )
        return {
            str(template_ref): int(count)
            for template_ref, count in rows
        }

    async def next_session_report_template_version(self, *, template_id: UUID) -> int:
        value = await self._session.scalar(select(func.coalesce(func.max(
            SessionReportTemplateVersionEntity.version_no), 0)).where(
                SessionReportTemplateVersionEntity.template_id == template_id
            ))
        return int(value) + 1

    async def delete_inspection_template(self, entity):
        """仅由生命周期服务删除无发布、无引用的草稿根。"""
        await self._session.delete(entity)

    async def delete_inspection_template_with_versions(self, entity):
        """先解除当前版本指针，再删除本模板的版本和根；事务由 UoW 统一提交。"""
        entity.current_version_id = None
        await self._session.flush()
        await self._session.execute(delete(InspectionTemplateVersionEntity).where(
            InspectionTemplateVersionEntity.domain_id == entity.domain_id,
            InspectionTemplateVersionEntity.inspection_template_id == entity.inspection_template_id,
        ))
        await self._session.delete(entity)

    async def list_plans_by_inspection_template(self, *, domain_id, template_id):
        """引用计划保持业务空间隔离，包含停用计划。"""
        return list(await self._session.scalars(select(InspectionPlanEntity).where(
            InspectionPlanEntity.domain_id == domain_id,
            InspectionPlanEntity.inspection_template_id == template_id,
        ).order_by(InspectionPlanEntity.created_at.desc())))

    async def lock_inspection_template_defaults(self, *, domain_id):
        """所有默认切换、种子和停用遵循先空间后模板的锁顺序。"""
        if not await self.lock_domain(domain_id=domain_id):
            raise ValueError("业务空间不存在")

    async def add_inspection_template(self, entity):
        return await self._add(entity)

    async def add_inspection_template_version(self, entity):
        return await self._add(entity)

    async def list_inspection_templates(self, *, domain_id, lock: bool = False):
        """默认切换在空间锁内锁定根记录，避免覆盖并行保存的草稿。"""
        statement = select(InspectionTemplateEntity).where(
            InspectionTemplateEntity.domain_id == domain_id,
        ).order_by(InspectionTemplateEntity.created_at.desc(), InspectionTemplateEntity.inspection_template_id.desc())
        if lock:
            statement = statement.with_for_update()
        return list(await self._session.scalars(statement))

    async def count_plans_by_inspection_templates(self, *, domain_id, template_ids):
        """包含停用计划，同时保护根或任一发布版本的引用。"""
        return await self._count_inspection_template_references(domain_id, template_ids, InspectionPlanEntity)

    async def count_fires_by_inspection_templates(self, *, domain_id, template_ids):
        """历史批次仍是引用，不允许删除其冻结模板版本。"""
        return await self._count_inspection_template_references(domain_id, template_ids, InspectionFireEntity)

    async def _count_inspection_template_references(self, domain_id, template_ids, reference):
        """根记录限定业务空间；异常跨空间引用也不能被忽略而误删。"""
        if not template_ids:
            return {}
        root, version = InspectionTemplateEntity, InspectionTemplateVersionEntity
        versions = select(version.inspection_template_version_id).where(
            version.inspection_template_id == root.inspection_template_id,
        ).correlate(root)
        statement = select(root.inspection_template_id, func.count()).select_from(root).join(
            reference, or_(reference.inspection_template_id == root.inspection_template_id,
                           reference.inspection_template_version_id.in_(versions)),
        ).where(root.domain_id == domain_id, root.inspection_template_id.in_(template_ids)).group_by(root.inspection_template_id)
        return {key: int(count) for key, count in (await self._session.execute(statement)).all()}

    async def get_inspection_template(
        self, *, domain_id: int, inspection_template_id: UUID,
        lock: bool = False,
    ):
        statement = select(InspectionTemplateEntity).where(
            InspectionTemplateEntity.domain_id == domain_id,
            InspectionTemplateEntity.inspection_template_id
            == inspection_template_id,
        )
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def get_inspection_template_version(
        self, *, inspection_template_version_id: UUID,
    ):
        return await self._session.get(
            InspectionTemplateVersionEntity,
            inspection_template_version_id,
        )

    async def list_inspection_template_versions(self, *, inspection_template_id: UUID):
        rows = await self._session.scalars(select(InspectionTemplateVersionEntity).where(
            InspectionTemplateVersionEntity.inspection_template_id == inspection_template_id,
        ).order_by(InspectionTemplateVersionEntity.version_no.desc()))
        return list(rows)

    async def next_inspection_template_version(
        self, *, inspection_template_id: UUID,
    ) -> int:
        value = await self._session.scalar(
            select(
                func.coalesce(func.max(InspectionTemplateVersionEntity.version_no), 0)
            ).where(
                InspectionTemplateVersionEntity.inspection_template_id
                == inspection_template_id
            )
        )
        return int(value) + 1

    async def get_plan_scoped(
        self,
        *,
        inspection_plan_id: UUID,
        domain_id: int,
        lock: bool = False,
    ) -> InspectionPlanEntity | None:
        self._check_active()
        statement: Select = select(InspectionPlanEntity).where(
            InspectionPlanEntity.inspection_plan_id == inspection_plan_id,
            InspectionPlanEntity.domain_id == domain_id,
        )
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def page_plans(
        self,
        *,
        domain_id: int,
        statuses: Collection[str] | None,
        before_updated_at: datetime | None,
        before_id: UUID | None,
        limit: int,
    ) -> list[InspectionPlanEntity]:
        self._check_active()
        statement = select(InspectionPlanEntity).where(
            InspectionPlanEntity.domain_id == domain_id,
        )
        if statuses:
            statement = statement.where(
                InspectionPlanEntity.status.in_(statuses)
            )
        if before_updated_at is not None and before_id is not None:
            statement = statement.where(
                or_(
                    InspectionPlanEntity.updated_at < before_updated_at,
                    and_(
                        InspectionPlanEntity.updated_at == before_updated_at,
                        InspectionPlanEntity.inspection_plan_id < before_id,
                    ),
                )
            )
        statement = statement.order_by(
            InspectionPlanEntity.updated_at.desc(),
            InspectionPlanEntity.inspection_plan_id.desc(),
        ).limit(limit)
        return list((await self._session.execute(statement)).scalars())

    async def update_plan(
        self,
        *,
        inspection_plan_id: UUID,
        domain_id: int,
        expected_version: int,
        values: dict,
    ) -> bool:
        self._check_active()
        update_values = dict(values)
        update_values.update(
            {
                "row_version": InspectionPlanEntity.row_version + 1,
                "updated_at": datetime.now(UTC),
            }
        )
        statement = (
            update(InspectionPlanEntity)
            .where(
                InspectionPlanEntity.inspection_plan_id
                == inspection_plan_id,
                InspectionPlanEntity.domain_id == domain_id,
                InspectionPlanEntity.row_version == expected_version,
            )
            .values(**update_values)
            .execution_options(synchronize_session=False)
        )
        result = await self._session.execute(statement)
        return result.rowcount == 1

    async def claim_due_plan(
        self,
        *,
        now: datetime,
        lease_owner: str,
        lease_token: UUID,
        lease_until: datetime,
    ) -> InspectionPlanEntity | None:
        claimed_id = await self._claim_oracle_uuid(
            plsql="""
                DECLARE
                    CURSOR c_claim IS
                        SELECT INSPECTION_PLAN_ID
                        FROM KBOT_OPS_INSPECTION_PLAN
                        WHERE STATUS = 'ACTIVE'
                          AND NEXT_RUN_AT IS NOT NULL
                          AND NEXT_RUN_AT <= SYSTIMESTAMP
                          AND (
                              LEASE_UNTIL IS NULL
                              OR LEASE_UNTIL <= SYSTIMESTAMP
                          )
                        ORDER BY NEXT_RUN_AT, INSPECTION_PLAN_ID
                        FOR UPDATE OF INSPECTION_PLAN_ID SKIP LOCKED;
                BEGIN
                    :claimed_id := NULL;
                    OPEN c_claim;
                    FETCH c_claim INTO :claimed_id;
                    CLOSE c_claim;
                END;
            """,
            parameters={},
        )
        if claimed_id is None:
            return None
        entity = (
            await self._session.execute(
                select(InspectionPlanEntity).where(
                    InspectionPlanEntity.inspection_plan_id == claimed_id
                )
            )
        ).scalar_one_or_none()
        if entity is None:
            raise StateConflictError(
                f"领取后的巡检计划不存在：{claimed_id}"
            )
        entity.lease_owner = lease_owner
        entity.lease_token = lease_token
        entity.lease_until = lease_until
        await self._session.flush()
        return entity

    async def advance_claimed_plan(
        self,
        *,
        inspection_plan_id: UUID,
        lease_owner: str,
        lease_token: UUID,
        now: datetime,
        expected_version: int,
        scheduled_for: datetime,
        next_run_at: datetime | None,
        updated_by: str,
    ) -> bool:
        self._check_active()
        statement = (
            update(InspectionPlanEntity)
            .where(
                InspectionPlanEntity.inspection_plan_id
                == inspection_plan_id,
                InspectionPlanEntity.status == "ACTIVE",
                InspectionPlanEntity.lease_owner == lease_owner,
                InspectionPlanEntity.lease_token == lease_token,
                InspectionPlanEntity.lease_until > now,
                InspectionPlanEntity.row_version == expected_version,
            )
            .values(
                next_run_at=next_run_at,
                last_run_at=now,
                last_scheduled_for=scheduled_for,
                lease_owner=None,
                lease_token=None,
                lease_until=None,
                updated_by=updated_by,
                row_version=InspectionPlanEntity.row_version + 1,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        result = await self._session.execute(statement)
        return result.rowcount == 1

    async def get_fire(
        self,
        *,
        inspection_fire_id: UUID,
        lock: bool = False,
    ) -> InspectionFireEntity | None:
        self._check_active()
        statement: Select = select(InspectionFireEntity).where(
            InspectionFireEntity.inspection_fire_id == inspection_fire_id
        )
        if lock:
            statement = statement.with_for_update().execution_options(populate_existing=True)
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def get_fire_scoped(
        self,
        *,
        inspection_fire_id: UUID,
        domain_id: int,
    ) -> InspectionFireEntity | None:
        self._check_active()
        statement = (
            select(InspectionFireEntity)
            .join(
                InspectionPlanEntity,
                InspectionPlanEntity.inspection_plan_id
                == InspectionFireEntity.inspection_plan_id,
            )
            .where(
                InspectionFireEntity.inspection_fire_id
                == inspection_fire_id,
                InspectionPlanEntity.domain_id == domain_id,
            )
        )
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def page_fires(
        self,
        *,
        domain_id: int,
        plan_id: UUID | None,
        statuses: Collection[str] | None,
        before_created_at: datetime | None,
        before_id: UUID | None,
        limit: int,
    ) -> list[InspectionFireEntity]:
        self._check_active()
        statement = (
            select(InspectionFireEntity)
            .join(
                InspectionPlanEntity,
                InspectionPlanEntity.inspection_plan_id
                == InspectionFireEntity.inspection_plan_id,
            )
            .where(
                InspectionPlanEntity.domain_id == domain_id,
            )
        )
        if plan_id is not None:
            statement = statement.where(
                InspectionFireEntity.inspection_plan_id == plan_id
            )
        if statuses:
            statement = statement.where(
                InspectionFireEntity.status.in_(statuses)
            )
        if before_created_at is not None and before_id is not None:
            statement = statement.where(
                or_(
                    InspectionFireEntity.created_at < before_created_at,
                    and_(
                        InspectionFireEntity.created_at
                        == before_created_at,
                        InspectionFireEntity.inspection_fire_id < before_id,
                    ),
                )
            )
        statement = statement.order_by(
            InspectionFireEntity.created_at.desc(),
            InspectionFireEntity.inspection_fire_id.desc(),
        ).limit(limit)
        return list((await self._session.execute(statement)).scalars())

    async def count_fire_statuses_since(
        self,
        *,
        domain_id: int,
        since: datetime,
    ) -> dict[str, int]:
        """按状态聚合 Dashboard 最近 24 小时巡检 Fire。"""
        self._check_active()
        statement = (
            select(InspectionFireEntity.status, func.count())
            .join(
                InspectionPlanEntity,
                InspectionPlanEntity.inspection_plan_id
                == InspectionFireEntity.inspection_plan_id,
            )
            .where(
                InspectionPlanEntity.domain_id == domain_id,
                InspectionFireEntity.created_at >= since,
            )
            .group_by(InspectionFireEntity.status)
        )
        rows = (await self._session.execute(statement)).all()
        return {str(status): int(count) for status, count in rows}

    async def list_open_fires(
        self, *, inspection_plan_id: UUID, lock: bool = False
    ) -> list[InspectionFireEntity]:
        self._check_active()
        statement: Select = (
            select(InspectionFireEntity)
            .where(
                InspectionFireEntity.inspection_plan_id
                == inspection_plan_id,
                InspectionFireEntity.status.in_(("QUEUED", "RUNNING")),
            )
            .order_by(
                InspectionFireEntity.scheduled_for,
                InspectionFireEntity.inspection_fire_id,
            )
        )
        if lock:
            statement = statement.with_for_update()
        return list((await self._session.execute(statement)).scalars())

    async def find_reconcilable_fire(
        self,
    ) -> InspectionFireEntity | None:
        self._check_active()
        statement = (
            select(InspectionFireEntity)
            .where(
                InspectionFireEntity.status.in_(("RUNNING", "QUEUED"))
            )
            .order_by(
                case(
                    (InspectionFireEntity.status == "RUNNING", 0),
                    else_=1,
                ),
                InspectionFireEntity.updated_at,
                InspectionFireEntity.inspection_fire_id,
            )
            .limit(1)
        )
        return (await self._session.execute(statement)).scalars().first()

    async def list_runs_for_fire(
        self, *, inspection_fire_id: UUID
    ) -> list[OpsRunEntity]:
        self._check_active()
        statement = (
            select(OpsRunEntity)
            .where(
                OpsRunEntity.inspection_fire_id == inspection_fire_id
            )
            .order_by(OpsRunEntity.ops_run_id)
        )
        return list((await self._session.execute(statement)).scalars())

    async def list_agent_request_events_for_fire(
        self, *, inspection_fire_id: UUID
    ) -> list[OutboxEntity]:
        self._check_active()
        statement = (
            select(OutboxEntity)
            .where(
                OutboxEntity.aggregate_type == "OPS_INSPECTION_FIRE",
                OutboxEntity.aggregate_id == inspection_fire_id,
                OutboxEntity.event_type
                == "OPS_INSPECTION_AGENT_REQUESTED",
            )
            .order_by(OutboxEntity.outbox_id)
        )
        return list((await self._session.execute(statement)).scalars())

    async def list_turns_for_fire(
        self, *, inspection_fire_id: UUID
    ) -> list[InspectionTurnState]:
        """返回巡检 Fire 的最小 Turn 状态，避免加载无关 JSON 元数据。"""
        self._check_active()
        statement = (
            select(
                OpsConversationTurnEntity.turn_id,
                OpsConversationTurnEntity.status,
            )
            .join(
                OpsConversationEntity,
                OpsConversationEntity.conversation_id
                == OpsConversationTurnEntity.conversation_id,
            )
            .where(
                OpsConversationEntity.source_inspection_fire_id
                == inspection_fire_id
            )
            .order_by(OpsConversationTurnEntity.turn_id)
        )
        rows = (await self._session.execute(statement)).all()
        return [
            InspectionTurnState(
                turn_id=row.turn_id,
                status=row.status,
            )
            for row in rows
        ]

    async def transition_fire(
        self,
        *,
        inspection_fire_id: UUID,
        expected_version: int,
        allowed_statuses: Collection[str],
        new_status: str,
        now: datetime,
        values: dict | None = None,
    ) -> bool:
        self._check_active()
        update_values = dict(values or {})
        update_values.update(
            {
                "status": new_status,
                "row_version": InspectionFireEntity.row_version + 1,
                "updated_at": now,
            }
        )
        statement = (
            update(InspectionFireEntity)
            .where(
                InspectionFireEntity.inspection_fire_id
                == inspection_fire_id,
                InspectionFireEntity.row_version == expected_version,
                InspectionFireEntity.status.in_(allowed_statuses),
            )
            .values(**update_values)
            .execution_options(synchronize_session=False)
        )
        result = await self._session.execute(statement)
        return result.rowcount == 1

    async def publish_report(self, entity: ReportEntity) -> ReportEntity:
        """串行切换同一逻辑 Report 的当前版本。"""
        self._check_active()
        scope_filters = (
            (
                ReportEntity.source_conversation_id
                == entity.source_conversation_id,
                ReportEntity.template_id == entity.template_id,
            )
            if entity.source_conversation_id is not None
            else (
                ReportEntity.ops_run_id == entity.ops_run_id,
                ReportEntity.report_key == entity.report_key,
            )
        )
        current = (
            await self._session.execute(
                select(ReportEntity)
                .where(
                    *scope_filters,
                    ReportEntity.is_current == 1,
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if current is not None:
            current.is_current = 0
        entity.is_current = 1
        return await self._add(entity)

    async def list_report_successors_scoped(self, *, report_id, domain_id):
        """返回确切父版本的后继；有分叉时交由来源门禁拒绝，不任取最新版。"""
        self._check_active()
        statement = select(ReportEntity).join(
            TargetEntity, TargetEntity.target_id == ReportEntity.target_id,
        ).where(
            ReportEntity.supersedes_report_id == report_id,
            TargetEntity.domain_id == domain_id,
        ).order_by(ReportEntity.report_version).limit(2)
        return list((await self._session.execute(statement)).scalars())

    async def get_current_effect_report(self, *, ops_run_id, report_key):
        """由所属 Run 锁串行化同一效果计划的报告修订。"""
        self._check_active()
        statement = select(ReportEntity).where(
            ReportEntity.ops_run_id == ops_run_id,
            ReportEntity.report_key == report_key,
            ReportEntity.is_current == 1,
        )
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def get_current_report_scoped(
        self,
        *,
        report_id: UUID,
        domain_id: int,
    ) -> ReportEntity | None:
        self._check_active()
        statement = (
            select(ReportEntity)
            .join(
                TargetEntity,
                TargetEntity.target_id == ReportEntity.target_id,
            )
            .where(
                ReportEntity.report_id == report_id,
                ReportEntity.is_current == 1,
                TargetEntity.domain_id == domain_id,
            )
        )
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def get_current_report_for_run(
        self, *, ops_run_id: UUID
    ) -> ReportEntity | None:
        """读取一个 Run 当前发布的报告版本。"""
        self._check_active()
        statement = (
            select(ReportEntity)
            .where(
                ReportEntity.ops_run_id == ops_run_id,
                ReportEntity.is_current == 1,
            )
            .order_by(ReportEntity.report_version.desc())
        )
        return (await self._session.execute(statement)).scalars().first()

    async def get_current_inspection_report_for_run(
        self, *, ops_run_id: UUID
    ) -> ReportEntity | None:
        """批次入口仅关联本 Run 的正式巡检报告，不串到其他模板报告。"""
        self._check_active()
        statement = (
            select(ReportEntity)
            .where(
                ReportEntity.ops_run_id == ops_run_id,
                ReportEntity.report_key.startswith("inspection.", autoescape=True),
                ReportEntity.is_current == 1,
            )
            .order_by(ReportEntity.report_version.desc())
        )
        return (await self._session.execute(statement)).scalars().first()

    async def get_current_report_for_run_template(
        self, *, ops_run_id: UUID, template_id: str, lock: bool = False
    ) -> ReportEntity | None:
        """按 Run 和冻结模板精确读取当前报告，保证重复请求可重放。"""
        self._check_active()
        statement = (
            select(ReportEntity)
            .where(
                ReportEntity.ops_run_id == ops_run_id,
                ReportEntity.template_id == template_id,
                ReportEntity.is_current == 1,
            )
            .order_by(ReportEntity.report_version.desc())
        )
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalars().first()

    async def get_current_report_for_conversation_template(
        self,
        *,
        conversation_id: UUID,
        template_id: str,
        lock: bool = False,
    ) -> ReportEntity | None:
        """按会话和模板引用读取当前报告版本。"""
        self._check_active()
        statement = (
            select(ReportEntity)
            .where(
                ReportEntity.source_conversation_id == conversation_id,
                ReportEntity.template_id == template_id,
                ReportEntity.is_current == 1,
            )
            .order_by(ReportEntity.report_version.desc())
        )
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalars().first()

    async def get_previous_current_period_report(
        self, *, target_id: UUID, report_type: str,
        before_period_start: datetime,
    ) -> ReportEntity | None:
        """读取同一 Target 在当前周期之前最近一份有效周期报告。"""
        self._check_active()
        statement = (
            select(ReportEntity)
            .where(
                ReportEntity.target_id == target_id,
                ReportEntity.report_type == report_type,
                ReportEntity.is_current == 1,
                ReportEntity.period_end.is_not(None),
                ReportEntity.period_end <= before_period_start,
            )
            .order_by(
                ReportEntity.period_end.desc(),
                ReportEntity.created_at.desc(),
            )
        )
        return (await self._session.execute(statement)).scalars().first()

    async def get_report_by_content_scoped(self, *, domain_id, content_artifact_id: UUID):
        """按确切正文原件核验源报告，不按最新版本或报告标题猜测。"""
        self._check_active()
        return (await self._session.execute(select(ReportEntity).join(
            TargetEntity, TargetEntity.target_id == ReportEntity.target_id,
        ).where(ReportEntity.content_artifact_id == content_artifact_id,
            TargetEntity.domain_id == domain_id))).scalar_one_or_none()

    async def get_report_scoped(
        self,
        *,
        report_id: UUID,
        domain_id: int,
        lock: bool = False,
    ) -> ReportEntity | None:
        self._check_active()
        statement = (
            select(ReportEntity)
            .join(
                TargetEntity,
                TargetEntity.target_id == ReportEntity.target_id,
            )
            .where(
                ReportEntity.report_id == report_id,
                TargetEntity.domain_id == domain_id,
            )
        )
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def page_current_reports(
        self,
        *,
        domain_id: int,
        target_id: UUID | None,
        report_type: str | None,
        before_created_at: datetime | None,
        before_id: UUID | None,
        limit: int,
        report_types: tuple[str, ...] | None = None,
        template_ref: str | None = None,
    ) -> list[ReportEntity]:
        self._check_active()
        statement = (
            select(ReportEntity)
            .join(
                TargetEntity,
                TargetEntity.target_id == ReportEntity.target_id,
            )
            .where(
                ReportEntity.is_current == 1,
                TargetEntity.domain_id == domain_id,
            )
        )
        if target_id is not None:
            statement = statement.where(
                ReportEntity.target_id == target_id
            )
        if report_type is not None:
            statement = statement.where(
                ReportEntity.report_type == report_type
            )
        if report_types is not None:
            statement = statement.where(ReportEntity.report_type.in_(report_types))
        if template_ref is not None:
            statement = statement.where(ReportEntity.template_id == template_ref)
        if before_created_at is not None and before_id is not None:
            statement = statement.where(
                or_(
                    ReportEntity.created_at < before_created_at,
                    and_(
                        ReportEntity.created_at == before_created_at,
                        ReportEntity.report_id < before_id,
                    ),
                )
            )
        statement = statement.order_by(
            ReportEntity.created_at.desc(),
            ReportEntity.report_id.desc(),
        ).limit(limit)
        return list((await self._session.execute(statement)).scalars())

    async def page_report_versions(
        self,
        *,
        ops_run_id: UUID,
        source_conversation_id: UUID | None,
        report_key: str,
        before_created_at: datetime | None,
        before_id: UUID | None,
        limit: int,
    ) -> list[ReportEntity]:
        self._check_active()
        scope_filter = (
            ReportEntity.source_conversation_id == source_conversation_id
            if source_conversation_id is not None
            else ReportEntity.ops_run_id == ops_run_id
        )
        statement = select(ReportEntity).where(
            scope_filter,
            ReportEntity.report_key == report_key,
        )
        if before_created_at is not None and before_id is not None:
            statement = statement.where(
                or_(
                    ReportEntity.created_at < before_created_at,
                    and_(
                        ReportEntity.created_at == before_created_at,
                        ReportEntity.report_id < before_id,
                    ),
                )
            )
        statement = statement.order_by(
            ReportEntity.created_at.desc(),
            ReportEntity.report_id.desc(),
        ).limit(limit)
        return list((await self._session.execute(statement)).scalars())
