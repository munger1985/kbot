"""数据保护在既有 Worker 中的持久化触发、认领和执行。"""

from asyncio import timeout
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import PurePosixPath
from re import fullmatch
from typing import Literal, Protocol
from uuid import UUID

from aiops_agent.application.drill_registry import require_site
from aiops_agent.application.backup_workers import assert_worker_lease
from aiops_agent.application.data_protection_backup import (
    ORACLE_BACKUP_REJECTIONS, BackupInvocation, backup_storage_key, backup_template, render_work_backup,
    validate_backup_parameters,
)
from aiops_agent.application.data_protection_execution import (
    BackupArtifact, DrillDestination, DrillRejected, DrillRequest, DrillRunner,
    execute_isolated_drill, valid_backup_chain,
)
from aiops_agent.application.data_protection_preflight import (
    BACKUP_PREFLIGHT_WAIT_EXPIRED, backup_preflight_state, new_backup_preflight,
    describe_backup_issues,
)
from aiops_agent.application.data_protection_schedule import next_backup_at, required_full_at, scheduled_backup_kind
from aiops_agent.entities.data_protection import ProtectionRunEntity
from platform_core.contracts.aiops.data_protection import NETWORK_BACKUP_TOOLS, MySQLPitrSourceScope, ProtectionPlanSettings
from platform_core.contracts.aiops.data_protection import MANAGED_BACKUP_WORKER
from platform_core.identity import uuid7


Operation = Literal["BACKUP", "DRILL"]
_REJECTION = {
    BACKUP_PREFLIGHT_WAIT_EXPIRED: "未在规定时间收到备份预检结果，请检查登记的 Worker 是否在线及配置是否一致",
    "BACKUP_PREFLIGHT_TIMEOUT": "执行端预检超时，请检查数据库、工具和仓库响应",
    "FIRST_FULL_REQUIRED": "请先按当前来源、工具和仓库立即全备并通过校验，再启用周期",
    "BACKUP_SOURCE_MISMATCH": "执行端核验到的数据库或主库角色与登记不符",
    "BACKUP_SOURCE_UNAVAILABLE": "执行端无法连接源库或核验专用备份身份",
    "BACKUP_STORAGE_UNAVAILABLE": "登记的备份目录或仓库不可用，请检查挂载和读写权限",
    "BACKUP_TOOL_UNAVAILABLE": "执行端缺少可用的原生工具或工具配置",
    "BACKUP_PARAMETERS_MISSING": "没有可用的备份仓库、目录或内置模板参数",
    "BACKUP_PRESET_UNSUPPORTED": "当前数据库版本没有内置备份预设",
    "BACKUP_VERSION_MISMATCH": "实际数据库版本与登记版本不符",
    **ORACLE_BACKUP_REJECTIONS,
    "DESTINATION_CHANGED": "演练端实例身份或规范路径未核验，或与登记记录不符",
    "BACKUP_UNAVAILABLE": "没有可用且符合故障时点的备份证据",
    "INCREMENTAL_BASE_UNAVAILABLE": "本次增量所需的计划全量未成功、未通过校验或备份链不可用；未自动改跑全量",
    "ISOLATION_UNVERIFIED": "未证实演练环境与生产主库和备库隔离",
    "AUXILIARY_UNCONFIRMED": "请 DBA 核对 RMAN 作业和辅助实例关停状态",
    "NOT_EMPTY": "目标非空、已占用或空状态未验证",
    "BINDING_CHANGED": "来源、数据库版本、批准模板、仓库、演练实例或计划已变化",
}


def drill_preflight_state(request, now):
    if request.get("status") in {"PENDING", "READY"}:
        try:
            if datetime.fromisoformat(request["expires_at"]) > now:
                return request["status"], None
        except (ValueError, KeyError, TypeError):
            pass
        return "REJECTED", "DRILL_WAIT_EXPIRED"
    return request.get("status"), request.get("reason")


def backup_preflight_message(reason: str | None) -> str:
    return _REJECTION.get(reason, "执行端未通过备份预检，请检查工具、备份身份和仓库")


@dataclass(frozen=True)
class ApprovedProtection:
    """由受控执行位置核验的结果。不能由页面、模型或自由命令生成。"""

    target_id: UUID
    target_revision: int
    tool: str
    template_key: str
    template_revision: str
    storage_key: str
    db_version: str
    destination: DrillDestination | None = None
    execution_identity: str | None = None
    oracle_pdb_name: str | None = None
    oracle_pdb_guid: str | None = None
    backup_worker_id: str | None = None
    source_identity: dict[str, str] | None = None
    mysql_pitr_source_scope: MySQLPitrSourceScope | None = None


@dataclass(frozen=True)
class BackupResult:
    exit_code: int
    artifact: BackupArtifact | None
    # None 表示未证明连续，不等于可任意时间点恢复。
    continuous_logs_verified: bool | None = None
    message: str | None = None


@dataclass(frozen=True)
class ProtectionWork:
    run_id: UUID
    resource_id: UUID
    scope: dict
    operation: Operation
    scheduled_at: datetime
    deadline_at: datetime
    snapshot: dict
    backup: BackupArtifact | None = None


class ProtectionBackend(Protocol):
    """既有执行位置的固定入口。部署未确认时不装配。"""

    async def preflight(
        self, *, scope: dict, actor_id: str, resource_id: UUID, settings: ProtectionPlanSettings, operation: Operation,
    ) -> ApprovedProtection:
        """在实际执行位置只读核验授权、源/目标、专用凭据、工具和仓库。

        db_version 来自当前登记的 Target，并须与现场版本核对。BACKUP 还须核验
        与该预设匹配的原生工具及最终的可写目录或 stanza/repo1。
        任一项未证实，不返回批准绑定。
        """

    async def backup(self, work: ProtectionWork, invocation: BackupInvocation) -> BackupResult:
        """执行内置模板生成的内容；不接收演练端身份，不执行用户命令。"""

    async def drill_runner(self, work: ProtectionWork) -> DrillRunner:
        """目标专用脚本；不加载源库备份身份，不从生产补拉数据。"""


def _snapshot_binding(binding: ApprovedProtection) -> dict:
    data = {**asdict(binding), "target_id": str(binding.target_id)}
    # 这是此次预检的附加观测，不参与现有单库全备的冻结绑定。
    del data["mysql_pitr_source_scope"]
    for field in ("oracle_pdb_name", "oracle_pdb_guid", "backup_worker_id", "source_identity"):
        if data[field] is None:
            del data[field]
    return data


def _next(schedule, now):
    if schedule is None:
        return None
    if schedule.once_at is not None:
        return schedule.once_at if schedule.once_at >= now else None
    # 配置服务本身依赖任务用例，避免加载模块时反向初始化该包。
    from aiops_agent.application.configuration.schedule import next_cron_run

    return next_cron_run(expression=schedule.cron, timezone_name=schedule.timezone, after=now)


def _scope(plan):
    return {key: getattr(plan, key) for key in ("tenant_id", "domain_id") if hasattr(plan, key)}


def _destination_lock(destination: DrillDestination) -> str:
    # identity 是现场核验后的唯一实例键，不是用户可填的目的地名称。实例别名共用锁。
    return sha256(f"drill:{destination.instance_identity}".encode()).hexdigest()


def _artifact_data(artifact: BackupArtifact) -> dict:
    return {**asdict(artifact), "dependencies": list(artifact.dependencies),
            "available_at": artifact.available_at.astimezone(UTC).isoformat()}


def _artifact_from_run(run, *, at):
    try:
        data = run.result_json["artifact"]
        artifact = BackupArtifact(
            data["storage_key"], data["reference"], datetime.fromisoformat(data["available_at"]),
            data["checksum_verified"], kind=data.get("kind", "FULL"),
            dependencies=tuple(data.get("dependencies", ())), fingerprint=data.get("fingerprint"),
            baseline_fingerprint=data.get("baseline_fingerprint"),
            size_bytes=data.get("size_bytes"), media=data.get("media"),
            minimum_scn=data.get("minimum_scn"),
            end_lsn=data.get("end_lsn"), start_lsn=data.get("start_lsn"),
            wal_timeline=data.get("wal_timeline"),
        )
        if artifact.checksum_verified is True and artifact.available_at <= at and artifact.kind in ("FULL", "INCREMENTAL"):
            return artifact
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return None


def _media_revision(row):
    """固定备份时的完整清单，避免预检后同一引用下的介质元数据被替换。"""
    encoded = json.dumps(row.result_json["artifact"], sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def drill_blocker(row):
    artifact = (row.result_json or {}).get("artifact") or {}
    media = artifact.get("media") or {}
    if row.snapshot_json.get("source") == "ORACLE_SCRIPT_IMPORT":
        return "手工回执不能用于整库恢复"
    if row.snapshot_json.get("settings", {}).get("oracle_backup_scope") == "PDB":
        return "仅 PDB，无法重建整库"
    if artifact.get("kind") != "FULL" or artifact.get("dependencies"):
        return "仅支持独立全量备份"
    if media.get("format") == "RMAN_REMOTE":
        if not media.get("digests"):
            return "缺少逐片摘要，请配置只读介质挂载后重新整库全备"
        if not artifact.get("minimum_scn") or not media.get("pieces") or not media.get("identity", {}).get("dbid"):
            return "缺少恢复 SCN、数据库身份或备份片清单"
    if not media or not artifact.get("size_bytes") or not fullmatch("[0-9a-f]{64}", artifact.get("fingerprint") or ""):
        return "缺少完整介质清单或校验指纹"
    return None


def selected_backup_available(row, settings, resource_id, target_id, target_revision, version):
    if (not row or row.run_id != settings.drill_backup_id or row.resource_id != resource_id
        or row.operation != "BACKUP" or row.status != "SUCCEEDED" or not row.completed_at or drill_blocker(row)):
        return False
    artifact = (row.result_json or {}).get("artifact") or {}
    media = artifact.get("media") or {}
    binding = row.snapshot_json.get("approval", {}).get("binding", {})
    return bool(
        artifact.get("checksum_verified") is True and artifact.get("kind") == "FULL"
        and artifact.get("reference") == f"aiops-{row.run_id}"
        and settings.tool in {"RMAN_REMOTE", "PG_BASEBACKUP", "MYSQLDUMP"}
        and binding.get("tool") == settings.tool == media.get("format")
        and binding.get("storage_key") == backup_storage_key(settings) == artifact.get("storage_key")
        and binding.get("target_id") == str(target_id) and binding.get("target_revision") == target_revision
        and binding.get("db_version") == version
        and (settings.tool != "RMAN_REMOTE" or (media.get("digests") and artifact.get("minimum_scn")))
        and (settings.tool != "PG_BASEBACKUP" or artifact.get("end_lsn"))
        and (settings.tool != "MYSQLDUMP" or media.get("objects"))
        and row.snapshot_json.get("settings", {}).get("oracle_backup_scope") != "PDB"
        and settings.oracle_backup_scope != "PDB" and not binding.get("oracle_pdb_name")
    )


async def _incremental_base(repo, plan, settings, binding, scheduled_at):
    full_at = required_full_at(settings, scheduled_at)
    if full_at is None:
        return None, None

    def usable(run):
        if (run is None or run.resource_id != plan.resource_id or run.operation != "BACKUP"
            or run.status != "SUCCEEDED" or not run.completed_at or run.completed_at > scheduled_at
            or not full_at <= run.scheduled_at <= scheduled_at
            or run.snapshot_json["approval"]["binding"] != binding):
            return None
        artifact = _artifact_from_run(run, at=scheduled_at)
        return artifact if artifact and valid_backup_chain(settings.tool, artifact) else None

    recent = await repo.latest_backup(plan.resource_id, at=scheduled_at)
    artifact = usable(recent)
    if artifact is None:
        return None, None
    if artifact.kind == "FULL":
        return (recent.run_id, artifact) if recent.scheduled_at == full_at else (None, None)
    try:
        base_run = await repo.get_run(UUID(recent.snapshot_json["baseline_run_id"]))
    except (KeyError, ValueError, TypeError):
        return None, None
    base = usable(base_run)
    if (not base or base.kind != "FULL" or base.reference != artifact.dependencies[0]
        or base_run.scheduled_at != full_at):
        return None, None
    return base_run.run_id, artifact if settings.tool == "PGBACKREST" else base


async def cancel_reservation(repo, plan, now):
    """仅取消尚未认领的预留。运行中或状态未确认时绝不释放环境。"""
    approval = (plan.approval_json or {}).get("DRILL", {})
    if not approval.get("reservation"):
        return
    row = await repo.get_run(UUID(approval["reservation"]), lock=True)
    if row and row.resource_id == plan.resource_id and row.operation == "DRILL" and row.status == "QUEUED":
        row.status, row.completed_at, row.active_key = "SKIPPED", now, None
        row.result_json = {"message": "预留已取消，未启动恢复"}


class ProtectionJobs:
    def __init__(self, *, uow_factory, backend: ProtectionBackend | None, clock=lambda: datetime.now(UTC)):
        self._uow_factory = uow_factory
        self._backend = backend
        self._clock = clock

    def _resource_ids(self, operation: Operation):
        backup_ids = getattr(self._backend, "backup_resource_ids", None)
        if operation == "BACKUP":
            return backup_ids
        return getattr(self._backend, "drill_resource_ids", frozenset() if backup_ids is not None else None)

    async def confirm(
        self, *, scope: dict, resource_id: UUID, revision: int, actor_id, operation: Operation,
        expected_db_version: str | None = None, preflight_request_id: str | None = None,
    ):
        """应用层启用用例。没有获准适配时拒绝；预检期间不持有事务。"""
        if self._backend is None:
            raise DrillRejected("未配置批准的执行适配", code="NO_EXECUTION_BACKEND")
        if operation not in ("BACKUP", "DRILL"):
            raise DrillRejected("未知操作类型")
        resource_ids = self._resource_ids(operation)
        if resource_ids is not None and resource_id not in resource_ids:
            raise DrillRejected("此资源没有获准的执行位置", code="NO_EXECUTION_BACKEND")
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=resource_id, **scope)
            if plan is None or (not preflight_request_id and plan.revision != revision):
                raise DrillRejected("保护配置已变化", code="BINDING_CHANGED")
            prior_approval = (plan.approval_json or {}).get(operation)
            if preflight_request_id and not self._is_pending(plan, operation, preflight_request_id):
                raise DrillRejected("保护预检请求已变化", code="BINDING_CHANGED")
            if preflight_request_id and operation == "DRILL" and drill_preflight_state(
                plan.approval_json["DRILL_REQUEST"], self._clock(),
            )[0] != "PENDING":
                raise DrillRejected("演练预检已失效", code="DRILL_WAIT_EXPIRED")
            if preflight_request_id and operation == "BACKUP":
                self._assert_backup_destination(plan)
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            if operation == "DRILL" and settings.tool in NETWORK_BACKUP_TOOLS:
                if not preflight_request_id:
                    raise DrillRejected("指定备份集须先由演练端预检")
                site = require_site(plan, settings, self._clock())
                if site["identity"] != plan.approval_json["DRILL_REQUEST"]["site_identity"]:
                    raise DrillRejected("演练环境已变化", code="DESTINATION_CHANGED")
                selected = await uow.protection_plans.get_run(settings.drill_backup_id)
                if not selected or selected.resource_id != resource_id:
                    raise DrillRejected("指定备份不可用", code="BACKUP_UNAVAILABLE")
                artifact = _artifact_from_run(selected, at=self._clock())
                selected_binding = selected.snapshot_json.get("approval", {}).get("binding", {})
                checked_media = _media_revision(selected) if artifact else None
        schedule_configured = settings.backup_scheduled if operation == "BACKUP" else settings.drill_schedule is not None
        if operation == "DRILL" and settings.oracle_backup_scope == "PDB":
            raise DrillRejected(ORACLE_BACKUP_REJECTIONS["ORACLE_PDB_DRILL_UNSUPPORTED"],
                                code="ORACLE_PDB_DRILL_UNSUPPORTED")
        storage = backup_storage_key(settings)
        managed_network = operation == "BACKUP" and settings.tool in NETWORK_BACKUP_TOOLS
        if operation == "BACKUP" and not managed_network:
            try:
                validate_backup_parameters(settings)
            except ValueError as exc:
                raise DrillRejected(str(exc), code="BACKUP_PARAMETERS_MISSING") from None
        if not schedule_configured or (not storage and not managed_network) or (operation == "DRILL" and not settings.restore_template_key):
            raise DrillRejected("计划、模板和备份仓库必须齐全")
        if operation == "DRILL" and not settings.drill_destination_key:
            raise DrillRejected("没有登记专用演练目的地")
        async with timeout(15 if settings.tool in NETWORK_BACKUP_TOOLS else 10):
            enrollment = ({"enrollment_request_id": preflight_request_id}
                          if operation == "BACKUP" and settings.tool == "RMAN_SSH" and preflight_request_id else {})
            binding = await self._backend.preflight(
                scope=scope, actor_id=str(actor_id), resource_id=resource_id, settings=settings, operation=operation, **enrollment,
            )
        destination = binding.destination
        if expected_db_version is not None and binding.db_version != expected_db_version:
            raise DrillRejected("业务系统的数据库登记版本已变化", code="BINDING_CHANGED")
        if operation == "BACKUP":
            preset = backup_template(settings.tool, binding.db_version)
            if preset is None:
                raise DrillRejected("当前数据库版本没有内置备份预设", code="BACKUP_PRESET_UNSUPPORTED")
            has_pdb = bool(binding.oracle_pdb_name and binding.oracle_pdb_guid)
            if (settings.oracle_backup_scope == "PDB" and not has_pdb
                or settings.oracle_backup_scope != "PDB" and (binding.oracle_pdb_name or binding.oracle_pdb_guid)):
                raise DrillRejected("批准的来源与 Oracle 备份范围不符", code="BINDING_CHANGED")
            template, required_version = preset.key, preset.revision
        else:
            template, required_version = settings.restore_template_key, None
        if (not storage or binding.tool != settings.tool or binding.template_key != template or not binding.template_revision
            or binding.storage_key != storage or binding.target_revision < 1 or not binding.db_version
            or (required_version and binding.template_revision != required_version)
            or (operation == "BACKUP" and destination is not None)):
            raise DrillRejected("工具、模板、源或仓库与配置不符")
        if operation == "DRILL" and (
            destination is None or destination.key != settings.drill_destination_key
            or not destination.instance_identity or not destination.data_path.startswith("/")
            or not PurePosixPath(destination.data_path).name or ".." in PurePosixPath(destination.data_path).parts
        ):
            raise DrillRejected("未核验专用空演练实例及规范路径")
        if operation == "DRILL" and settings.tool in NETWORK_BACKUP_TOOLS:
            if (not artifact or not checked_media or selected_binding.get("target_id") != str(binding.target_id)
                or selected_binding.get("target_revision") != binding.target_revision):
                raise DrillRejected("备份集已失效", code="BACKUP_UNAVAILABLE")
            async with timeout(120):
                await self._backend.validate_media(scope, resource_id, settings, str(actor_id), artifact, preflight_request_id)
        now = self._clock()
        next_at = next_backup_at(settings, now) if operation == "BACKUP" else _next(settings.drill_schedule, now)
        if operation == "DRILL" and settings.drill_immediate and settings.tool in NETWORK_BACKUP_TOOLS:
            next_at = now
        if next_at is None:
            raise DrillRejected("计划没有可用的下次执行时间")
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **scope)
            if plan is None or (not preflight_request_id and plan.revision != revision):
                raise DrillRejected("保护配置已变化，请重新预检", code="BINDING_CHANGED")
            approved = dict(plan.approval_json or {})
            if approved.get(operation) != prior_approval:
                raise DrillRejected("保护计划的确认状态已变化", code="BINDING_CHANGED")
            if preflight_request_id and not self._is_pending(plan, operation, preflight_request_id):
                raise DrillRejected("保护预检请求已变化", code="BINDING_CHANGED")
            if preflight_request_id and operation == "DRILL" and drill_preflight_state(
                plan.approval_json["DRILL_REQUEST"], self._clock(),
            )[0] != "PENDING":
                raise DrillRejected("演练预检已失效", code="DRILL_WAIT_EXPIRED")
            if preflight_request_id and operation == "BACKUP":
                self._assert_backup_destination(plan)
                if (binding.backup_worker_id != self._backend.backup_worker_id
                    or str(binding.target_id) != plan.approval_json["BACKUP_REQUEST"].get("target_id")):
                    raise DrillRejected("备份执行位置与请求不符", code="BINDING_CHANGED")
            snapshot = _snapshot_binding(binding)
            if operation == "DRILL" and binding.tool in NETWORK_BACKUP_TOOLS:
                final_source = await uow.protection_plans.get_run(settings.drill_backup_id)
                if (not settings.drill_backup_id or not settings.drill_schedule.once_at or not selected_backup_available(
                    final_source, settings, resource_id, binding.target_id, binding.target_revision, binding.db_version,
                ) or _media_revision(final_source) != checked_media):
                    raise DrillRejected("指定备份集不匹配", code="BACKUP_UNAVAILABLE")
            if operation == "BACKUP" and binding.tool in {"RMAN_REMOTE", "MYSQLDUMP", "PG_BASEBACKUP"}:
                sets = await uow.protection_plans.backup_sets(resource_id)
                if not any(
                    row.snapshot_json.get("approval", {}).get("binding") == snapshot
                    and (row.result_json.get("artifact") or {}).get("checksum_verified") is True
                    and row.result_json["artifact"].get("kind") == "FULL" for row in sets
                ):
                    raise DrillRejected("首次全备尚未通过校验", code="FIRST_FULL_REQUIRED")
            if (operation == "BACKUP" and plan.next_backup_at is not None and prior_approval
                and prior_approval.get("binding") == snapshot):
                return
            if operation == "DRILL" and settings.tool in NETWORK_BACKUP_TOOLS:
                pending = approved["DRILL_REQUEST"]
                if require_site(plan, settings, now)["identity"] != pending["site_identity"] or revision != plan.revision:
                    raise DrillRejected("预检期间配置发生变化", code="BINDING_CHANGED")
                approved["DRILL_REQUEST"] = {
                    **pending, "status": "READY", "binding": snapshot, "media_revision": checked_media,
                    "expires_at": (now + timedelta(minutes=5)).isoformat(),
                }
                plan.approval_json = approved
                await uow.commit()
                return
            approved[operation] = {
                "id": str(uuid7()), "binding": snapshot, "actor_id": str(actor_id),
                "confirmed_at": now.isoformat(),
            }
            if operation == "BACKUP" and binding.tool == "MYSQLDUMP":
                approved[operation]["mysql_pitr_source_scope"] = binding.mysql_pitr_source_scope or "UNVERIFIED"
            approved.pop(f"{operation}_REQUEST", None)
            plan.approval_json = approved
            if operation == "BACKUP":
                plan.next_backup_at = next_at
            else:
                plan.next_drill_at = next_at
            await uow.commit()

    @staticmethod
    def _is_pending(plan, operation, request_id):
        pending = (plan.approval_json or {}).get(f"{operation}_REQUEST", {})
        return pending.get("status") == "PENDING" and pending.get("id") == request_id

    def _assert_backup_destination(self, plan):
        request = plan.approval_json["BACKUP_REQUEST"]
        if request.get("worker_id") != getattr(self._backend, "backup_worker_id", None):
            raise DrillRejected("备份预检不属于当前 Worker", code="BINDING_CHANGED")
        status, reason = backup_preflight_state(request, self._clock())
        if status != "PENDING":
            raise DrillRejected("备份预检不再有效", code=reason or "BINDING_CHANGED")

    async def request_backup(self, *, scope, resource_id, revision, actor_id, db_version, worker_id, target_id):
        """只登记预检：请求提交时不访问数据库工具或备份目录。"""
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **scope)
            if plan is None or plan.revision != revision:
                raise DrillRejected("保护配置已变化", code="BINDING_CHANGED")
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            if getattr(settings.backup_execution, "worker_id", None) != worker_id:
                raise DrillRejected("备份执行位置已变化", code="BINDING_CHANGED")
            if settings.tool not in NETWORK_BACKUP_TOOLS:
                try:
                    validate_backup_parameters(settings)
                except ValueError as exc:
                    raise DrillRejected(str(exc), code="BACKUP_PARAMETERS_MISSING") from None
            now = self._clock()
            if not settings.backup_scheduled or next_backup_at(settings, now) is None:
                raise DrillRejected("请先保存有效的备份周期", code="BACKUP_PARAMETERS_MISSING")
            approved = dict(plan.approval_json or {})
            binding = approved.get("BACKUP", {}).get("binding", {})
            if (plan.next_backup_at is not None and binding.get("backup_worker_id") == worker_id
                and binding.get("target_id") == str(target_id)):
                return
            pending = approved.get("BACKUP_REQUEST", {})
            if (pending.get("worker_id") == worker_id and pending.get("target_id") == str(target_id)
                and backup_preflight_state(pending, now)[0] == "PENDING"):
                return
            plan.next_backup_at = None
            approved.pop("BACKUP", None)
            approved["BACKUP_REQUEST"] = new_backup_preflight(
                worker_id=worker_id, actor_id=actor_id, db_version=db_version, now=now, target_id=target_id,
            )
            plan.approval_json = approved
            await uow.commit()

    async def request_drill(self, *, scope, resource_id, revision, actor_id, db_version, confirmation_id=None):
        """API 只登记请求；实际演练位置由独立主机上的 Worker 决定。"""
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **scope)
            if not plan or plan.revision != revision:
                raise DrillRejected("保护配置已变化", code="BINDING_CHANGED")
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            if settings.tool in NETWORK_BACKUP_TOOLS and not (
                settings.drill_backup_id and settings.drill_schedule and settings.drill_schedule.once_at
            ):
                raise DrillRejected("请选择已校验的备份集并指定一次性演练时间")
            if not (settings.drill_schedule and settings.drill_destination_key and settings.restore_template_key
                    and backup_storage_key(settings) and db_version):
                raise DrillRejected("演练计划、目标、版本、仓库或模板未配置")
            if plan.next_drill_at is not None:
                if confirmation_id:
                    raise DrillRejected("不能重复确认", code="BINDING_CHANGED")
                return
            approved = dict(plan.approval_json or {})
            if drill_preflight_state(approved.get("DRILL_REQUEST", {}), self._clock())[0] == "PENDING":
                if confirmation_id:
                    raise DrillRejected("尚未通过预检", code="BINDING_CHANGED")
                return
            extra = {}
            if settings.tool in NETWORK_BACKUP_TOOLS:
                now = self._clock()
                site = require_site(plan, settings, now)
                extra = {"site_identity": site["identity"], "destination": site["key"]}
                if confirmation_id:
                    pending = approved.get("DRILL_REQUEST", {})
                    if (drill_preflight_state(pending, now)[0] != "READY"
                        or pending["id"] != str(confirmation_id) or pending["actor_id"] != str(actor_id)
                        or pending["site_identity"] != site["identity"]):
                        raise DrillRejected("确认已失效，请重新预检", code="BINDING_CHANGED")
                    when = now if settings.drill_immediate else _next(settings.drill_schedule, now)
                    if when is None:
                        raise DrillRejected("执行时间已过，请重新预检")
                    approved["DRILL"] = {
                        "id": pending["id"], "actor_id": str(actor_id), "binding": pending["binding"],
                        "confirmed_at": now.isoformat(), "media_revision": pending["media_revision"], **extra,
                    }
                    reservation = uuid7()
                    approved["DRILL"]["reservation"] = str(reservation)
                    locked = ProtectionRunEntity(
                        run_id=reservation, resource_id=resource_id, operation="DRILL", scheduled_at=when,
                        deadline_at=when + timedelta(seconds=settings.schedule_window_seconds),
                        active_key=_destination_lock(DrillDestination(**pending["binding"]["destination"])),
                        status="QUEUED", result_json={"stage": "环境已预留"},
                        snapshot_json={"settings": settings.model_dump(mode="json"), "revision": revision,
                                       "approval": approved["DRILL"], "queued_at": now.isoformat(),
                                       "backup": {"run_id": str(settings.drill_backup_id)}},
                    )
                    if not await uow.protection_plans.reserve(locked):
                        raise DrillRejected("环境已被占用或时刻重复", code="NOT_EMPTY")
                    approved.pop("DRILL_REQUEST")
                    plan.next_drill_at = when
                    plan.approval_json = approved
                    await uow.commit()
                    return
            approved["DRILL_REQUEST"] = {
                **extra,
                "expires_at": (self._clock() + timedelta(minutes=2)).isoformat(),
                "id": str(uuid7()), "status": "PENDING", "actor_id": str(actor_id), "db_version": db_version,
            }
            plan.approval_json = approved
            await uow.commit()

    async def confirm_pending_drill(self):
        await self._confirm_pending("DRILL", getattr(self._backend, "drill_resource_ids", ()))

    async def confirm_pending_backup(self):
        worker_id = getattr(self._backend, "backup_worker_id", None)
        if worker_id:
            await self._confirm_pending("BACKUP", self._resource_ids("BACKUP"), worker_id=worker_id)

    async def _confirm_pending(self, operation, ids, *, worker_id=None):
        if ids is not None and not ids:
            return
        key = f"{operation}_REQUEST"
        async with self._uow_factory() as uow:
            fetch = uow.protection_plans.pending_backup if operation == "BACKUP" else uow.protection_plans.pending_drill
            if operation == "BACKUP":
                lease = getattr(self._backend, "lease", None)
                if lease and not await assert_worker_lease(uow, lease=lease):
                    return
                filters = {"worker_scope": lease.scope} if lease else {}
                plan = await fetch(ids, worker_id=worker_id, **filters)
            else:
                plan = await fetch(frozenset(ids))
            if plan is None:
                return
            request = dict(plan.approval_json[key])
            if operation == "DRILL" and request.get("destination") and not self._backend.handles(
                plan.resource_id, request["destination"], request.get("site_identity"),
            ):
                return
            scope, resource_id, revision = _scope(plan), plan.resource_id, plan.revision
        try:
            await self.confirm(
                scope=scope, resource_id=resource_id, revision=revision, actor_id=request["actor_id"],
                operation=operation, expected_db_version=request["db_version"], preflight_request_id=request["id"],
            )
        except (DrillRejected, TimeoutError) as exc:
            reason = "BACKUP_PREFLIGHT_TIMEOUT" if isinstance(exc, TimeoutError) else exc.code
            async with self._uow_factory() as uow:
                plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **scope)
                if plan and self._is_pending(plan, operation, request["id"]):
                    issues = getattr(exc, "issues", ())
                    plan.approval_json = {
                        **plan.approval_json, key: {"id": request["id"], "status": "REJECTED",
                                                  "reason": reason,
                                                  **({"issues": list(issues)} if operation == "BACKUP" and issues else {})},
                    }
                    await uow.commit()

    async def pause_backup(self, *, scope: dict, resource_id: UUID, revision: int) -> None:
        await self._pause(scope=scope, resource_id=resource_id, revision=revision, operation="BACKUP")

    async def pause_drill(self, *, scope: dict, resource_id: UUID, revision: int) -> None:
        await self._pause(scope=scope, resource_id=resource_id, revision=revision, operation="DRILL")

    async def _pause(self, *, scope: dict, resource_id: UUID, revision: int, operation: Operation) -> None:
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **scope)
            if plan is None or plan.revision != revision:
                raise DrillRejected("保护配置已变化", code="BINDING_CHANGED")
            approved = dict(plan.approval_json or {})
            if operation == "DRILL":
                await cancel_reservation(uow.protection_plans, plan, self._clock())
            approved.pop(operation, None)
            approved.pop(f"{operation}_REQUEST", None)
            plan.approval_json = approved or None
            setattr(plan, "next_backup_at" if operation == "BACKUP" else "next_drill_at", None)
            await uow.commit()

    async def enqueue_once(self, *, scope, resource_id, revision, actor_id, target_id, target_revision,
                           db_version, trigger, run_id):
        """冻结本次授权，不启用、暂停或替换已有周期计划。"""
        async with self._uow_factory() as uow:
            repo = uow.protection_plans
            plan = await repo.get(resource_id=resource_id, lock=True, **scope)
            if not plan or plan.revision != revision or trigger not in ("CHECK", "FULL"):
                raise DrillRejected("操作或版本已变化", code="BINDING_CHANGED")
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            if (settings.tool not in ("PG_BASEBACKUP", "MYSQLDUMP", "RMAN_REMOTE")
                    or getattr(settings.backup_execution, "worker_id", None) != MANAGED_BACKUP_WORKER):
                raise DrillRejected("请先保存平台远程备份配置", code="BACKUP_PARAMETERS_MISSING")
            prior = await repo.get_run(run_id)
            if prior:
                if (prior.resource_id == resource_id and prior.snapshot_json.get("trigger") == trigger
                        and prior.snapshot_json.get("revision") == revision
                        and prior.snapshot_json["approval"]["actor_id"] == str(actor_id)):
                    return
                raise DrillRejected("请求标识冲突", code="BINDING_CHANGED")
            now = self._clock()
            binding = {"target_id": str(target_id), "target_revision": target_revision, "db_version": db_version}
            snapshot = {
                "trigger": trigger, "revision": revision, "queued_at": now.isoformat(),
                "settings": settings.model_dump(mode="json"), "backup_kind": "FULL",
                "approval": {"id": str(run_id), "actor_id": str(actor_id), "binding": binding},
            }
            row = ProtectionRunEntity(
                run_id=run_id, resource_id=resource_id, operation="BACKUP", scheduled_at=now,
                deadline_at=now + timedelta(seconds=settings.effective_backup_window),
                status="QUEUED", snapshot_json=snapshot,
                active_key=sha256(f"backup:{resource_id}".encode()).hexdigest(),
            )
            if not await repo.reserve(row):
                raise DrillRejected("已有任务占用该资源，请先核实运行状态", code="BACKUP_PARAMETERS_MISSING")
            await uow.commit()

    async def claim_once(self):
        async with self._uow_factory() as uow:
            repo = uow.protection_plans
            row = await repo.queued_network_backup()
            if not row:
                return None
            plan = await repo.plan_for_run(row)
            now = self._clock()
            if now >= row.deadline_at or plan.revision != row.snapshot_json["revision"]:
                row.status, row.completed_at, row.active_key = "SKIPPED", now, None
                row.result_json = {"message": "等待超时或配置已变化，请检查平台 Worker 和当前配置后重新提交"}
                await uow.commit()
                return None
            settings = ProtectionPlanSettings.from_record(row.snapshot_json["settings"])
            row.status = "RUNNING"
            row.snapshot_json = {**row.snapshot_json, "claimed_at": now.isoformat()}
            row.result_json = {"stage": "环境核验"}
            row.deadline_at = now + timedelta(seconds=settings.effective_backup_timeout)
            work = ProtectionWork(row.run_id, row.resource_id, _scope(plan), "BACKUP", row.scheduled_at,
                                  row.deadline_at, row.snapshot_json)
            await uow.commit()
            return work

    async def _bind_once(self, work, current):
        expected = work.snapshot["approval"]["binding"]
        actual = _snapshot_binding(current)
        settings = ProtectionPlanSettings.from_record(work.snapshot["settings"])
        if (any(actual.get(key) != value for key, value in expected.items())
                or current.backup_worker_id != MANAGED_BACKUP_WORKER or current.tool != settings.tool
                or current.storage_key != backup_storage_key(settings)
                or (settings.oracle_backup_scope == "PDB") != bool(current.oracle_pdb_name and current.oracle_pdb_guid)):
            raise DrillRejected("数据库或范围变化", code="BINDING_CHANGED")
        async with self._uow_factory() as uow:
            row = await uow.protection_plans.get_run(work.run_id, lock=True)
            if not row or row.status != "RUNNING":
                raise DrillRejected("任务已失效", code="BINDING_CHANGED")
            work.snapshot["approval"] = {**work.snapshot["approval"], "binding": actual}
            row.snapshot_json = dict(work.snapshot)
            await uow.commit()
        return actual

    async def claim(self, operation: Operation) -> ProtectionWork | None:
        if self._backend is None:
            return None
        if operation == "BACKUP" and getattr(self._backend, "backup_worker_id", None) == MANAGED_BACKUP_WORKER:
            once = await self.claim_once()
            if once:
                return once
        resource_ids = self._resource_ids(operation)
        if resource_ids is not None and not resource_ids:
            return None
        now = self._clock()
        async with self._uow_factory() as uow:
            repo = uow.protection_plans
            filters = {} if resource_ids is None else {"resource_ids": resource_ids}
            worker_id = getattr(self._backend, "backup_worker_id", None)
            if operation == "BACKUP" and resource_ids is None and worker_id:
                filters["worker_id"] = worker_id
                lease = getattr(self._backend, "lease", None)
                if lease:
                    if not await assert_worker_lease(uow, lease=lease):
                        return None
                    filters["worker_scope"] = lease.scope
            plan = await repo.due_plan(operation=operation, now=now, **filters)
            if not plan:
                return None
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            approval = (plan.approval_json or {}).get(operation)
            if (operation == "BACKUP" and resource_ids is None and worker_id
                and getattr(settings.backup_execution, "worker_id", None) != worker_id):
                return None
            if operation == "DRILL" and approval and approval.get("destination") and not self._backend.handles(
                plan.resource_id, approval["destination"], approval.get("site_identity"),
            ):
                return None
            if operation == "DRILL" and settings.tool in NETWORK_BACKUP_TOOLS:
                grant = (plan.approval_json or {}).get("DRILL_GRANTS", {}).get(settings.drill_destination_key)
                if (not approval or not grant or grant != approval.get("site_identity")
                    or approval.get("destination") != settings.drill_destination_key):
                    plan.next_drill_at = None
                    plan.approval_json = {**(plan.approval_json or {}),
                                          "DRILL_REQUEST": {"status": "REJECTED", "reason": "BINDING_CHANGED"}}
                    await uow.commit()
                    return None
            due_field = "next_backup_at" if operation == "BACKUP" else "next_drill_at"
            scheduled_at = getattr(plan, due_field).astimezone(UTC)
            if operation == "BACKUP" and approval and worker_id and approval["binding"].get("backup_worker_id") != worker_id:
                # 不沿用另一执行位置或未登记执行位置的旧授权。
                plan.next_backup_at = None
                approved = dict(plan.approval_json)
                approved.pop("BACKUP", None)
                approved["BACKUP_REQUEST"] = {"status": "REJECTED", "reason": "BINDING_CHANGED"}
                plan.approval_json = approved
                await uow.commit()
                return None
            schedule = settings.drill_schedule
            schedule_configured = settings.backup_scheduled if operation == "BACKUP" else schedule is not None
            next_at = None
            if approval and schedule_configured:
                if operation == "BACKUP":
                    next_at = next_backup_at(settings, now)
                elif schedule.cron:
                    next_at = _next(schedule, now)
            setattr(plan, due_field, next_at)
            if not (approval and schedule_configured):
                await uow.commit()
                return None

            scope = _scope(plan)
            binding = approval["binding"]
            snapshot = {
                "settings": settings.model_dump(mode="json"), "revision": int(plan.revision), "approval": approval,
                "queued_at": scheduled_at.isoformat(), "claimed_at": now.isoformat(),
            }
            if operation == "BACKUP":
                snapshot["backup_kind"] = scheduled_backup_kind(settings, scheduled_at)
            else:
                systems = await uow.business_systems.recovery_objectives_for_resource(resource_id=plan.resource_id, **scope)
                snapshot["system_objectives"] = [{
                    "business_system_id": str(system.business_system_id),
                    "display_name": system.display_name,
                    "rto_seconds": int(system.rto_seconds) if system.rto_seconds is not None else None,
                    "rpo_seconds": int(system.rpo_seconds) if system.rpo_seconds is not None else None,
                } for system in systems]
            run_id = uuid7()
            # 备份可以独立设置超时和迟到窗口，不改变演练的执行参数。
            timeout_seconds = settings.effective_backup_timeout if operation == "BACKUP" else settings.timeout_seconds
            late_window = settings.effective_backup_window if operation == "BACKUP" else settings.schedule_window_seconds
            run = ProtectionRunEntity(
                run_id=run_id, resource_id=plan.resource_id, operation=operation, scheduled_at=scheduled_at,
                status="RUNNING", snapshot_json=snapshot, deadline_at=now + timedelta(seconds=timeout_seconds),
                result_json={"stage": "环境核验"} if operation == "BACKUP" else None,
            )
            work = None
            if now - scheduled_at > timedelta(seconds=late_window):
                result = ("SKIPPED", "已错过计划执行窗口")
            elif operation == "BACKUP":
                run.active_key = sha256(f"backup:{plan.resource_id}".encode()).hexdigest()
                result = None
                backup = None
                if snapshot["backup_kind"] is None:
                    result = ("REJECTED", "认领时点与保存的备份计划不匹配")
                elif snapshot["backup_kind"] == "INCREMENTAL":
                    base_run_id, backup = await _incremental_base(repo, plan, settings, binding, scheduled_at)
                    if backup is None:
                        result = ("REJECTED", _REJECTION["INCREMENTAL_BASE_UNAVAILABLE"])
                    else:
                        snapshot["baseline_run_id"] = str(base_run_id)
                        snapshot["baseline"] = _artifact_data(backup)
            else:
                destination = DrillDestination(**binding["destination"])
                run.active_key = _destination_lock(destination)
                selected = settings.drill_backup_id
                if selected:
                    candidate = await repo.get_run(selected)
                    if (not selected_backup_available(
                        candidate, settings, plan.resource_id, binding["target_id"], binding["target_revision"],
                        binding["db_version"],
                    ) or candidate.completed_at > scheduled_at or _media_revision(candidate) != approval.get("media_revision")):
                        candidate = None
                elif settings.tool in NETWORK_BACKUP_TOOLS:
                    candidate = None
                else:
                    candidate = await repo.latest_backup(plan.resource_id, at=scheduled_at)
                backup = None
                if candidate and candidate.result_json and candidate.result_json.get("artifact"):
                    original = candidate.snapshot_json["approval"]["binding"]
                    if (binding.get("db_version")
                        and not original.get("oracle_pdb_name")
                        and candidate.snapshot_json["settings"].get("oracle_backup_scope") != "PDB"
                        and settings.oracle_backup_scope != "PDB"
                        and all(original.get(key) == binding.get(key) for key in
                                ("target_id", "target_revision", "db_version", "tool", "storage_key"))
                        and candidate.snapshot_json["settings"].get("backup_directory") == settings.backup_directory):
                        artifact = candidate.result_json["artifact"]
                        backup = _artifact_from_run(candidate, at=scheduled_at)
                        if backup and backup.kind == "INCREMENTAL" and not valid_backup_chain(settings.tool, backup):
                            backup = None
                        if backup:
                            snapshot["backup"] = {"run_id": str(candidate.run_id), **artifact,
                                                  "continuous_logs_verified": candidate.result_json.get("continuous_logs_verified")}
                result = None if backup else ("REJECTED", "没有 T0 时已存在且与当前来源一致的有效备份")
            if operation == "DRILL" and approval.get("reservation"):
                reserved = await repo.get_run(UUID(approval["reservation"]), lock=True)
                if (not reserved or reserved.resource_id != plan.resource_id or reserved.operation != operation
                    or reserved.status != "QUEUED" or reserved.snapshot_json["approval"] != approval):
                    await uow.commit()
                    return None
                run_id = reserved.run_id
                snapshot["queued_at"] = reserved.snapshot_json["queued_at"]
                snapshot.setdefault("backup", reserved.snapshot_json["backup"])
                reserved.snapshot_json = snapshot
                if result is not None or reserved.active_key != run.active_key:
                    status, message = result or ("REJECTED", "预留环境发生变化")
                    reserved.status, reserved.completed_at, reserved.active_key = status, now, None
                    reserved.result_json = {"message": message}
                else:
                    reserved.status, reserved.deadline_at = "RUNNING", run.deadline_at
                    reserved.result_json = {"stage": "环境核验"}
                    work = ProtectionWork(run_id, plan.resource_id, scope, operation, scheduled_at,
                                          run.deadline_at, snapshot, backup)
                await uow.commit()
                return work
            if result is None:
                if await repo.reserve(run):
                    work = ProtectionWork(run_id, plan.resource_id, scope, operation, scheduled_at,
                                          run.deadline_at, snapshot, backup)
                else:
                    result = ("SKIPPED", "已有运行占用资源，或上次执行状态未确认")
            if result is not None:
                status, message = result
                await repo.add_run(ProtectionRunEntity(
                    run_id=run_id, resource_id=plan.resource_id, operation=operation, scheduled_at=scheduled_at,
                    deadline_at=run.deadline_at, completed_at=now, status=status,
                    snapshot_json=snapshot, result_json={"message": message},
                ))
            await uow.commit()
            return work

    async def _assert_current(self, work: ProtectionWork) -> None:
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=work.resource_id, **work.scope)
            run = await uow.protection_plans.get_run(work.run_id)
            # 执行授权由操作级审批控制，另一类计划的保存不会撤销本次认领。
            if (not plan
                or (plan.revision != work.snapshot["revision"] if work.snapshot.get("trigger") else
                    (plan.approval_json or {}).get(work.operation) != work.snapshot["approval"])
                or not run or run.status != "RUNNING" or self._clock() >= work.deadline_at):
                raise DrillRejected("保护配置、授权或认领状态已变化", code="BINDING_CHANGED")

    async def _progress(self, work, stage):
        await self._assert_current(work)
        async with self._uow_factory() as uow:
            run = await uow.protection_plans.get_run(work.run_id, lock=True)
            result = dict(run.result_json or {}) if run else {}
            if not run or run.status != "RUNNING" or result.get("stop_requested"):
                raise DrillRejected("任务已停止或失去授权", code="BINDING_CHANGED")
            result["drill_stages"] = [*result.get("drill_stages", []), {"name": stage, "at": self._clock().isoformat()}]
            result["stage"] = stage
            run.result_json = result
            await uow.commit()

    async def execute(self, work: ProtectionWork) -> None:
        backend = self._backend
        if backend is None:
            return
        settings = ProtectionPlanSettings.from_record(work.snapshot["settings"])
        binding = work.snapshot["approval"]["binding"]
        write_requested = False

        async def before_write():
            nonlocal write_requested
            await self._assert_current(work)
            if work.operation == "BACKUP":
                async with self._uow_factory() as uow:
                    row = await uow.protection_plans.get_run(work.run_id, lock=True)
                    if not row or row.status != "RUNNING" or self._clock() >= work.deadline_at:
                        raise DrillRejected("本次备份已失效", code="BINDING_CHANGED")
                    row.result_json = {"stage": "执行备份与校验"}
                    await uow.commit()
            write_requested = True

        try:
            remaining = (work.deadline_at - self._clock()).total_seconds()
            if remaining <= 0:
                raise TimeoutError
            async with timeout(remaining):
                await self._assert_current(work)
                current = await backend.preflight(
                    scope=work.scope, actor_id=work.snapshot["approval"]["actor_id"], resource_id=work.resource_id,
                    settings=settings, operation=work.operation,
                )
                if work.snapshot.get("trigger") in ("CHECK", "FULL"):
                    binding = await self._bind_once(work, current)
                    if work.snapshot["trigger"] == "CHECK":
                        await self._finish(work.run_id, "SUCCEEDED", {"message": "环境检查通过，尚未执行备份"})
                        return
                if _snapshot_binding(current) != binding:
                    raise DrillRejected("来源、批准脚本、仓库或演练实例已变化", code="BINDING_CHANGED")
                if work.operation == "BACKUP":
                    preset = backup_template(settings.tool, current.db_version)
                    if preset is None or (binding["template_key"], binding["template_revision"]) != (preset.key, preset.revision):
                        raise DrillRejected("内置模板已变化，需重新确认计划", code="BINDING_CHANGED")
                    try:
                        invocation = render_work_backup(settings, work, db_version=current.db_version)
                    except ValueError:
                        raise DrillRejected("备份参数不完整", code="BACKUP_PARAMETERS_MISSING") from None
                    prepared = getattr(backend, "backup_after_prepare", None)
                    if prepared is not None:
                        result = await prepared(work, invocation, before_write=before_write)
                    else:
                        await before_write()
                        result = await backend.backup(work, invocation)
                    artifact = result.artifact
                    expected_deps = ()
                    if invocation.kind == "INCREMENTAL":
                        expected_deps = (*work.backup.dependencies, work.backup.reference)
                    if (result.exit_code != 0 or artifact is None or artifact.checksum_verified is not True
                        or artifact.kind != invocation.kind or artifact.dependencies != expected_deps
                        or (settings.incremental_enabled and not valid_backup_chain(settings.tool, artifact))
                        or not fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", artifact.reference)
                        or artifact.storage_key != backup_storage_key(settings)
                        or artifact.available_at.utcoffset() is None or artifact.available_at > self._clock()):
                        await self._finish(work.run_id, "FAILED", {
                            "exit_code": result.exit_code,
                            "message": result.message or "工具失败或未返回已校验、可读取的备份产物",
                        })
                        return
                    payload = {"exit_code": 0, "artifact": _artifact_data(artifact),
                               "continuous_logs_verified": result.continuous_logs_verified}
                    succeeded = True
                else:
                    request = DrillRequest(settings.tool, DrillDestination(**binding["destination"]),
                                           binding["storage_key"], work.backup, work.scheduled_at)
                    runner = await backend.drill_runner(work)
                    if settings.drill_backup_id:
                        runner.progress = lambda stage: self._progress(work, stage)
                        await self._progress(work, "环境与介质复核")
                    verification = await execute_isolated_drill(request, runner, before_write=before_write)
                    payload = verification.evidence(settings.tool, not_before=work.scheduled_at, not_after=self._clock())
                    if settings.drill_backup_id:
                        payload.update(
                            isolation_verified=True, media_verified=True, verification_count=getattr(runner, "verification_count", 0),
                            verified_objects=getattr(runner, "verified_objects", []),
                            shutdown_verified=payload["database_verified"],
                        )
                    succeeded = payload["database_verified"]
        except DrillRejected as exc:
            if settings.tool == "RMAN_SSH" and work.operation == "BACKUP" and exc.code in {
                "ORACLE_CLIENT_REQUIRED", "ORACLE_SSH_HOST_KEY_CHANGED", "ORACLE_SSH_HOST_KEY_UNREGISTERED",
            }:
                # 原绑定不可执行，保留周期定义但停止后续触发。
                await self._pause_retired_ssh_plan(work, exc.code)
            elif write_requested:
                detail = ""
                if work.operation == "DRILL":
                    detail = _REJECTION.get(exc.code, "演练未完成") + "。"
                    if fullmatch(r"(?:ORA|RMAN)-[0-9]{5}", exc.code):
                        detail = f"{exc.code}，请 DBA 核对辅助实例诊断日志。"
                await self._finish(work.run_id, "UNKNOWN", {"message": detail + "写入状态未确认，保留现场，禁止自动重试"})
            else:
                message = _REJECTION.get(exc.code, "配置、权限、仓库或空库安全检查未通过")
                issues = describe_backup_issues(exc.code, getattr(exc, "issues", ()), tool=settings.tool)
                if issues and work.operation == "BACKUP":
                    message = "；".join(f"{item.title}：{item.action}" for item in issues)
                await self._finish(work.run_id, "REJECTED", {"code": exc.code, "message": message})
        except Exception:
            # 不能从异常/超时判断外部进程已退出。不要存储可能含认证信息的异常全文。
            if not write_requested:
                await self._finish(work.run_id, "FAILED", {"message": "执行前核验失败或超时，尚未启动写入"})
            else:
                await self._finish(work.run_id, "UNKNOWN", {"message": "外部执行状态未确认，保留现场，禁止自动重试"})
        else:
            await self._finish(work.run_id, "SUCCEEDED" if succeeded else "FAILED", payload)

    async def _pause_retired_ssh_plan(self, work, reason):
        async with self._uow_factory() as uow:
            plan = await uow.protection_plans.get(resource_id=work.resource_id, lock=True, **work.scope)
            run = await uow.protection_plans.get_run(work.run_id, lock=True)
            if run is None or run.status != "RUNNING":
                return
            issue, = describe_backup_issues(reason)
            run.completed_at, run.status, run.active_key = self._clock(), "REJECTED", None
            run.result_json = {"code": reason, "message": f"{issue.title}：{issue.action}"}
            approvals = dict(plan.approval_json or {}) if plan else {}
            if plan and approvals.get("BACKUP") == work.snapshot["approval"]:
                plan.next_backup_at = None
                approvals.pop("BACKUP", None)
                approvals["BACKUP_REQUEST"] = {"status": "REJECTED", "reason": reason, "issues": [reason]}
                plan.approval_json = approvals
                if reason == "ORACLE_SSH_HOST_KEY_CHANGED":
                    await self._notify_backup_ssh_host_changed(uow, work, run.completed_at)
            await uow.commit()

    async def _notify_backup_ssh_host_changed(self, uow, work, now):
        target = await uow.targets.get_scoped(
            target_id=UUID(work.snapshot["approval"]["binding"]["target_id"]), domain_id=work.scope["domain_id"],
        )
        if not target or ("tenant_id" in work.scope and target.tenant_id != work.scope["tenant_id"]):
            return
        group_id = target.responsibility_group_id
        group = await uow.work_items.get_group(group_id=group_id, **work.scope) if group_id else None
        if not group or group.status != "ACTIVE":
            return
        members = await uow.work_items.list_group_members(group_id=group_id)
        recipients = {str(member.user_id) for member in members if member.status == "ACTIVE"}
        if not recipients:
            return
        for system in await uow.business_systems.recovery_objectives_for_resource(resource_id=work.resource_id, **work.scope):
            await uow.platform_notifications.emit_backup_ssh_host_changed(
                system=system, scope=work.scope, run_id=work.run_id, recipients=recipients, now=now,
            )

    async def _finish(self, run_id: UUID, status: str, result: dict) -> None:
        async with self._uow_factory() as uow:
            run = await uow.protection_plans.get_run(run_id, lock=True)
            if run is None or run.status != "RUNNING":
                return
            if run.operation == "DRILL" and (run.result_json or {}).get("drill_stages"):
                previous = run.result_json
                final = "已关停并保留现场" if result.get("shutdown_verified") else "结束，需核实现场"
                result = {**previous, **result, "stage": final, "drill_stages": [
                    *previous["drill_stages"], {"name": final, "at": self._clock().isoformat()},
                ]}
            run.completed_at, run.status, run.result_json = self._clock(), status, result
            if status != "UNKNOWN":
                run.active_key = None
            await uow.commit()

    async def reconcile(self) -> None:
        async with self._uow_factory() as uow:
            now = self._clock()
            run = await uow.protection_plans.expiring_run(now=now)
            if run is not None:
                if run.status == "QUEUED":
                    run.completed_at, run.status, run.active_key = now, "SKIPPED", None
                    run.result_json = {"message": "等待认领超时，未启动任务，请检查执行端"}
                elif run.operation == "BACKUP" and (run.result_json or {}).get("stage") == "环境核验":
                    run.completed_at, run.status, run.active_key = now, "FAILED", None
                    run.result_json = {"message": "执行端在派发前超时，未启动备份工具"}
                else:
                    run.completed_at, run.status = now, "UNKNOWN"
                    run.result_json = {**(run.result_json or {}), "message": "认领已过期，外部进程状态未确认，禁止自动重试"}
                await uow.commit()

