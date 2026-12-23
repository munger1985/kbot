"""独立数据保护配置仓储。"""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, literal_column, or_, select, text

from aiops_agent.entities.data_protection import BackupWorkerEntity, ProtectionPlanEntity, ProtectionRunEntity
from aiops_agent.repositories._base import AIOpsRepository


class ProtectionPlanRepository(AIOpsRepository):
    async def registered_plan(self, resource_id):
        """仅供已登记的本机演练 Worker 解析资源作用域。"""
        return (await self._session.execute(select(ProtectionPlanEntity).where(
            ProtectionPlanEntity.resource_id == resource_id,
        ))).scalar_one_or_none()

    async def get_worker_registration(self, digest: str, *, lock: bool = False) -> BackupWorkerEntity | None:
        statement = select(BackupWorkerEntity).where(BackupWorkerEntity.registration_digest == digest)
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def add_worker_registration(self, row: BackupWorkerEntity) -> BackupWorkerEntity:
        return await self._add(row)

    async def list_backup_workers(self, *, domain_id, worker_id: UUID | None = None):
        statement = select(BackupWorkerEntity).where(BackupWorkerEntity.domain_id == domain_id)
        if worker_id is not None:
            statement = statement.where(BackupWorkerEntity.worker_id == worker_id)
        return (await self._session.scalars(statement.order_by(BackupWorkerEntity.display_name, BackupWorkerEntity.worker_id))).all()

    @staticmethod
    def _assigned_to(worker_id):
        return func.json_value(ProtectionPlanEntity.settings_json, literal_column("\'$.backup_execution.worker_id\'")) == worker_id

    async def get(self, *, resource_id: UUID, domain_id: int, lock: bool = False):
        statement = select(ProtectionPlanEntity).where(
            ProtectionPlanEntity.resource_id == resource_id,
            ProtectionPlanEntity.domain_id == domain_id,
        )
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def oracle_ssh_plans(self, *, domain_id, ssh_host_ids: set[str], lock: bool = False):
        self._check_active()
        if not ssh_host_ids:
            return []
        host_id = func.json_value(ProtectionPlanEntity.settings_json, literal_column("'$.backup_execution.ssh_host_id'"))
        ids = sorted(ssh_host_ids)
        statement = select(ProtectionPlanEntity).where(
            ProtectionPlanEntity.domain_id == domain_id,
            or_(*(host_id.in_(ids[i:i + 500]) for i in range(0, len(ids), 500))),
        ).order_by(ProtectionPlanEntity.resource_id)
        if lock:
            statement = statement.with_for_update()
        return list((await self._session.scalars(statement)).all())

    async def has_running_backup(self, resource_ids: set[UUID]) -> bool:
        self._check_active()
        if not resource_ids:
            return False
        ids = sorted(resource_ids)
        statement = select(ProtectionRunEntity.run_id).where(
            ProtectionRunEntity.operation == "BACKUP",
            ProtectionRunEntity.status == "RUNNING",
            or_(*(ProtectionRunEntity.resource_id.in_(ids[i:i + 500]) for i in range(0, len(ids), 500))),
        ).limit(1)
        return (await self._session.execute(statement)).scalar_one_or_none() is not None

    async def add(self, row: ProtectionPlanEntity) -> ProtectionPlanEntity:
        return await self._add(row)

    async def due_plan(
        self, *, operation: str, now: datetime, resource_ids: frozenset[UUID] | None = None,
        worker_id: str | None = None, worker_scope: dict | None = None,
    ) -> ProtectionPlanEntity | None:
        due = (ProtectionPlanEntity.next_backup_at if operation == "BACKUP"
               else ProtectionPlanEntity.next_drill_at)
        statement = select(ProtectionPlanEntity).where(due <= now).order_by(due, ProtectionPlanEntity.resource_id)
        if resource_ids is not None:
            statement = statement.where(ProtectionPlanEntity.resource_id.in_(resource_ids))
        if worker_id is not None:
            statement = statement.where(self._assigned_to(worker_id))
        if worker_scope is not None:
            statement = statement.where(ProtectionPlanEntity.domain_id == worker_scope["domain_id"])

        # Oracle 不支持 FETCH FIRST 与 FOR UPDATE 同用；先找候选，再锁定并检查时点。
        candidate = (await self._session.execute(
            statement.with_only_columns(ProtectionPlanEntity.resource_id).limit(1),
        )).scalar_one_or_none()
        if candidate is None:
            return None
        return (await self._session.execute(statement.where(
            ProtectionPlanEntity.resource_id == candidate,
        ).with_for_update(skip_locked=True))).scalar_one_or_none()

    async def pending_drill(self, resource_ids: frozenset[UUID]) -> ProtectionPlanEntity | None:
        return await self._pending_preflight(resource_ids, "DRILL", ProtectionPlanEntity.next_drill_at)

    async def pending_backup(self, resource_ids: frozenset[UUID] | None, *, worker_id: str, worker_scope=None) -> ProtectionPlanEntity | None:
        return await self._pending_preflight(
            resource_ids, "BACKUP", ProtectionPlanEntity.next_backup_at, worker_id=worker_id, worker_scope=worker_scope,
        )

    async def _pending_preflight(self, resource_ids, operation, next_due, *, worker_id=None, worker_scope=None) -> ProtectionPlanEntity | None:
        statement = select(ProtectionPlanEntity).where(
            next_due.is_(None),
            ProtectionPlanEntity.approval_json.is_not(None),
        ).order_by(ProtectionPlanEntity.resource_id)
        if resource_ids is not None:
            statement = statement.where(ProtectionPlanEntity.resource_id.in_(resource_ids))
        elif worker_id is not None:
            statement = statement.where(self._assigned_to(worker_id))
        if worker_scope is not None:
            statement = statement.where(ProtectionPlanEntity.domain_id == worker_scope["domain_id"])

        plans = (await self._session.scalars(statement)).all()
        for plan in plans:
            request = (plan.approval_json or {}).get(f"{operation}_REQUEST", {})
            if request.get("status") == "PENDING" and (worker_id is None or request.get("worker_id") == worker_id):
                return plan
        return None

    async def add_run(self, row: ProtectionRunEntity) -> ProtectionRunEntity:
        existing = await self._locked_conflict(row, include_active=False)
        return existing if existing is not None else await self._add(row)

    async def plan_for_run(self, run: ProtectionRunEntity) -> ProtectionPlanEntity:
        return (await self._session.execute(select(ProtectionPlanEntity).where(
            ProtectionPlanEntity.resource_id == run.resource_id,
        ))).scalar_one()

    async def reserve(self, row: ProtectionRunEntity) -> bool:
        """在同一认领事务内检查触发和共用目的地，不跨外部工具执行持锁。"""
        if await self._locked_conflict(row, include_active=True) is not None:
            return False
        await self._add(row)
        return True

    async def _locked_conflict(self, row: ProtectionRunEntity, *, include_active: bool):
        # 首次占用没有可锁定的运行行；锁定现有运行表直到本次短事务提交。
        # 也检查 UNKNOWN 记录尚未释放的活跃键，不能以失败状态自动重跑。
        self._check_active()
        await self._session.execute(text("LOCK TABLE KBOT_OPS_PROTECTION_RUN IN SHARE ROW EXCLUSIVE MODE WAIT 5"))
        fire = (ProtectionRunEntity.run_id == row.run_id) | (
            (ProtectionRunEntity.resource_id == row.resource_id)
            & (ProtectionRunEntity.operation == row.operation)
            & (ProtectionRunEntity.scheduled_at == row.scheduled_at)
        )
        if include_active and row.active_key is not None:
            fire = or_(fire, ProtectionRunEntity.active_key == row.active_key)
        return (await self._session.execute(
            select(ProtectionRunEntity).where(fire).limit(1),
        )).scalar_one_or_none()

    async def get_run(self, run_id: UUID, *, lock: bool = False) -> ProtectionRunEntity | None:
        statement = select(ProtectionRunEntity).where(ProtectionRunEntity.run_id == run_id)
        if lock:
            statement = statement.with_for_update()
        return (await self._session.execute(statement)).scalar_one_or_none()

    async def queued_network_backup(self):
        # 仅平台网络执行端消费单次任务；先选候选再锁定，兼容 Oracle。
        row = ProtectionRunEntity
        pending = select(row).where(row.operation == "BACKUP", row.status == "QUEUED")
        candidate = (await self._session.execute(
            pending.with_only_columns(row.run_id).order_by(row.scheduled_at, row.run_id).limit(1)
        )).scalar_one_or_none()
        if candidate is None:
            return None
        return (await self._session.execute(
            pending.where(row.run_id == candidate).with_for_update(skip_locked=True)
        )).scalar_one_or_none()

    async def expiring_run(self, *, now: datetime) -> ProtectionRunEntity | None:
        candidate = (await self._session.execute(select(ProtectionRunEntity.run_id).where(
            ProtectionRunEntity.status.in_(("QUEUED", "RUNNING")), ProtectionRunEntity.deadline_at <= now,
        ).order_by(ProtectionRunEntity.deadline_at).limit(1))).scalar_one_or_none()
        run = await self.get_run(candidate, lock=True) if candidate else None
        return run if run and run.status in ("QUEUED", "RUNNING") and run.deadline_at <= now else None

    async def report_pending(self) -> ProtectionRunEntity | None:
        candidate = (await self._session.execute(select(ProtectionRunEntity.run_id).where(
            ProtectionRunEntity.operation == "DRILL", ProtectionRunEntity.completed_at.is_not(None),
            ProtectionRunEntity.report_id.is_(None),
        ).order_by(ProtectionRunEntity.completed_at, ProtectionRunEntity.run_id).limit(1))).scalar_one_or_none()
        run = await self.get_run(candidate, lock=True) if candidate else None
        return run if run and not run.report_id else None

    async def latest_backup(self, resource_id: UUID, *, at: datetime) -> ProtectionRunEntity | None:
        return (await self._session.execute(select(ProtectionRunEntity).where(
            ProtectionRunEntity.resource_id == resource_id, ProtectionRunEntity.operation == "BACKUP",
            ProtectionRunEntity.status == "SUCCEEDED", ProtectionRunEntity.completed_at <= at,
            func.json_value(ProtectionRunEntity.result_json, literal_column("'$.artifact.reference'")).is_not(None),
        ).order_by(ProtectionRunEntity.completed_at.desc(), ProtectionRunEntity.run_id.desc()).limit(1))).scalar_one_or_none()

    async def backup_sets(self, resource_id: UUID) -> list[ProtectionRunEntity]:
        """产物与成功运行一对一，按产物查询，不受任务历史窗口影响。"""
        row = ProtectionRunEntity
        query = select(row).where(
            row.resource_id == resource_id, row.operation == "BACKUP", row.status == "SUCCEEDED",
            row.completed_at.is_not(None),
            func.json_value(row.result_json, literal_column("'$.artifact.reference'")).is_not(None),
        ).order_by(row.completed_at.desc(), row.run_id.desc())
        return list((await self._session.scalars(query)).all())

    async def drill_history(self, resource_id, *, offset, limit, reports, issues):
        row = ProtectionRunEntity
        query = select(row).where(row.resource_id == resource_id, row.operation == "DRILL")
        if reports:
            query = query.where(row.report_id.is_not(None))
        if issues:
            query = query.where(row.status.in_(("UNKNOWN", "REJECTED", "FAILED", "SKIPPED")))
        total = (await self._session.execute(query.with_only_columns(func.count(row.run_id)))).scalar_one()
        page = query.order_by(row.scheduled_at.desc(), row.run_id.desc()).offset(offset).limit(limit)
        return total, (await self._session.scalars(page)).all()

    async def history(self, resource_id: UUID, *, operation: str) -> list[ProtectionRunEntity]:
        row = ProtectionRunEntity
        query = select(row).where(row.resource_id == resource_id, row.operation == operation)
        recent = list((await self._session.scalars(
            query.order_by(row.scheduled_at.desc(), row.run_id.desc()).limit(20)
        )).all())
        if operation == "BACKUP":
            # 反复跳过不能把阻塞任务或最近一份有效备份挤出视图。
            known = {item.run_id for item in recent}
            occupied = (await self._session.scalars(query.where(row.active_key.is_not(None)))).all()
            for item in occupied:
                if item.run_id not in known:
                    recent.append(item)
            latest = await self.latest_backup(resource_id, at=datetime.now(UTC))
            if latest and latest.run_id not in known:
                recent.append(latest)
        return recent
