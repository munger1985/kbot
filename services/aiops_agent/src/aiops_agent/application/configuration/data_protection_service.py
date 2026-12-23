"""数据保护配置：单独保存计划与凭据，不修改业务系统。"""

from datetime import UTC, datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiops_agent.application.backup_workers import compatible_worker, live
from aiops_agent.application.configuration.business_system_service import _scope_args
from aiops_agent.application.configuration.common import ConfigurationScope
from aiops_agent.application.configuration.schedule import next_cron_run
from aiops_agent.application.data_protection_backup import (
    ORACLE_BACKUP_REJECTIONS, backup_storage_key, backup_template, network_backup_tool,
)
from aiops_agent.application.drill_registry import inventory
from aiops_agent.application.data_protection_jobs import cancel_reservation, drill_blocker
from aiops_agent.application.data_protection_execution import DrillRejected
from aiops_agent.application.data_protection_jobs import (
    ProtectionJobs, backup_preflight_message, drill_preflight_state, selected_backup_available,
)
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected, backup_preflight_state, describe_backup_issues
from aiops_agent.application.data_protection_schedule import protection_schedule_preview
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError
from aiops_agent.application.oracle_ssh_catalog import bind_ssh_profile, list_ssh_catalog, require_topology_ssh_binding
from aiops_agent.application.oracle_source_backup import (
    ORACLE_SSH_CREDENTIAL_KIND, matching_oracle_source, oracle_manual_profile, oracle_source_available,
    oracle_source_backup, render_oracle_source_script, validate_oracle_source_settings,
)
from aiops_agent.application.errors import AIOpsApplicationError, state_conflict, validation_failed
from aiops_agent.application.configuration.data_protection_help import TOOLS, configuration_checks
from aiops_agent.entities.data_protection import ProtectionPlanEntity, ProtectionRunEntity
from platform_core.contracts.aiops.data_protection import (
    NETWORK_BACKUP_TOOLS, ORACLE_BACKUP_TOOLS, ORACLE_SOURCE_BACKUP_TOOLS, BackupWorkerOption,
    NetworkBackupExecution, NetworkOracleBackupExecution, OracleBackupScript, OracleBackupScriptRequest,
    OracleBackupSourceIdentity, OracleScriptBackupReport,
    ProtectionBackupSave, ProtectionBackupScheduleChange, ProtectionBackupSettings, ProtectionDrillScheduleChange, ProtectionPlanSave,
    ProtectionPlanSettings, ProtectionPlanView, ProtectionRunSummary,
)
from platform_core.identity import uuid7
from platform_core.contracts.aiops.host_ssh import OracleSshProfileBind


_IDENTITY_KINDS = {"backup": "protection_backup", "restore": "protection_restore", "ssh": ORACLE_SSH_CREDENTIAL_KIND}


def _network_tool(target):
    if target.db_type == "ORACLE" and not oracle_source_available(target):
        return None
    return network_backup_tool(target.db_type, getattr(target, "version_code", None))


def _default_settings(target):
    if oracle_source_available(target):
        return ProtectionPlanSettings(
            tool="RMAN_REMOTE", backup_execution=NetworkOracleBackupExecution(tool="RMAN_REMOTE"),
            oracle_backup_scope="PDB" if target.oracle_container_scope == "PDB" else None,
        )
    tool = _network_tool(target) if target.db_type != "ORACLE" else None
    if tool:
        return ProtectionPlanSettings(tool=tool, backup_execution=NetworkBackupExecution(tool=tool))
    return ProtectionPlanSettings(tool=TOOLS[target.db_type])


def _is_network(execution):
    return getattr(execution, "tool", None) in NETWORK_BACKUP_TOOLS


def _is_local_worker(execution):
    return execution is not None and not _is_network(execution) and execution.tool != "RMAN_SCRIPT"


def _validate_schedules(settings, drill_schedule=None):
    schedules = (settings.backup_schedule, settings.backup_incremental_schedule, drill_schedule)
    try:
        if settings.backup_rotation:
            ZoneInfo(settings.backup_rotation.timezone)
        for schedule in schedules:
            if schedule:
                ZoneInfo(schedule.timezone)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise validation_failed("需要有效的 IANA 时区") from exc
    for schedule in schedules:
        if schedule and schedule.cron is not None:
            next_cron_run(expression=schedule.cron, timezone_name=schedule.timezone)


def _backup_parameters(settings):
    # 关联仅用于拓扑，不参与实际备份参数或审批。
    fields = settings.model_dump(include=(set(ProtectionBackupSettings.model_fields) | {"tool"}) - {"backup_storage_resource_id"})
    return {**fields, "backup_timeout_seconds": settings.effective_backup_timeout,
            "backup_schedule_window_seconds": settings.effective_backup_window}


async def _validate_backup_storage_change(uow, scope, resource_id, previous, settings):
    storage_id = settings.backup_storage_resource_id
    changed = storage_id != previous.backup_storage_resource_id
    if changed and storage_id is not None and not await uow.business_systems.backup_storage_is_in_system(
        resource_id=resource_id, storage_resource_id=storage_id, **_scope_args(scope),
    ):
        raise validation_failed("备份存储须选用源数据库所在业务系统中已接入的存储资产")
    return changed


def _validate_oracle_scope(target, settings, *, saving=False):
    selected = settings.oracle_backup_scope
    if target.db_type == "ORACLE" and getattr(target, "oracle_container_scope", None) == "PDB":
        if selected is None and not saving:
            raise validation_failed(ORACLE_BACKUP_REJECTIONS["ORACLE_PDB_SCOPE_REQUIRED"])
        selected = selected or "PDB"
        if selected == "PDB" and settings.incremental_enabled:
            raise validation_failed("仅备份 PDB 目前只支持全量，不支持增量或轮转")
    elif selected is not None:
        raise validation_failed("仅绑定 PDB 的 Oracle 资源可以选择备份范围")
    return selected


def _validate_backup_execution(target, tool, settings, scope):
    if tool == "RMAN_SSH":
        raise validation_failed("Oracle 已停用 SSH 备份，请改用客户端 RMAN 并配置专用数据库身份")
    execution = settings.backup_execution
    if execution is None:
        if tool in ORACLE_SOURCE_BACKUP_TOOLS and settings.backup_scheduled:
            raise validation_failed("请先配置 Oracle 备份执行方式")
        return
    if execution.tool != tool:
        raise validation_failed("备份执行位置与数据库类型不匹配")
    if tool in ORACLE_SOURCE_BACKUP_TOOLS:
        if settings.storage_key:
            raise validation_failed("Oracle 服务端备份直接使用服务端目录")
        # 草稿只校验备份选项；身份必须由 Target 和源端核验，不能从请求取得。
        try:
            validate_oracle_source_settings(
                target,
                ProtectionPlanSettings.model_validate({**settings.model_dump(), "tool": tool, "oracle_backup_scope": scope}),
            )
        except ValueError as exc:
            raise validation_failed(str(exc)) from None
        return
    if tool in NETWORK_BACKUP_TOOLS:
        if tool != _network_tool(target):
            raise validation_failed("远程备份工具与目标类型或版本不匹配")
        if settings.incremental_enabled:
            raise validation_failed("远程备份只支持全量，不支持增量或轮转")
        if isinstance(execution, NetworkOracleBackupExecution):
            pdb = getattr(target, "oracle_container_scope", None) == "PDB"
            if execution.allow_cdb_backup and not pdb:
                raise validation_failed("只有绑定 PDB 的备份需要确认整库授权")
            if scope == "DATABASE" and not execution.allow_cdb_backup:
                raise validation_failed(ORACLE_BACKUP_REJECTIONS["ORACLE_CDB_BACKUP_NOT_AUTHORIZED"])
    if tool == "RMAN":
        pdb = getattr(target, "oracle_container_scope", None) == "PDB"
        if pdb != bool(execution.pdb_guid):
            raise validation_failed("只有绑定 PDB 的备份需要填写 PDB GUID")
        if execution.allow_cdb_backup and not pdb:
            raise validation_failed("只有绑定 PDB 的备份需要确认整库授权")
        if scope == "DATABASE" and not execution.allow_cdb_backup:
            raise validation_failed(ORACLE_BACKUP_REJECTIONS["ORACLE_CDB_BACKUP_NOT_AUTHORIZED"])


async def _identity_present(uow, scope, resource_id, purpose):
    row = await uow.managed_credentials.find(
        **_scope_args(scope), namespace="aiops", credential_kind=_IDENTITY_KINDS[purpose],
        external_key=str(resource_id),
    )
    return row is not None and row.status == "ACTIVE"


def _validate_backup_identity(tool, identity):
    if tool == "RMAN_SCRIPT":
        raise validation_failed("手动脚本使用 Oracle 服务端 OS SYSBACKUP，不在计划登记私钥或密码")
    if tool == "RMAN_REMOTE" and identity.auth_mode != "DATABASE_PASSWORD":
        raise validation_failed("客户端 RMAN 只允许使用数据库密码认证的 SYSBACKUP 身份")
    if tool == "RMAN_SSH" or identity.auth_mode == "SSH_PRIVATE_KEY":
        raise validation_failed("请从 SSH 目录选择主机和登录身份，不要在计划中填写私钥")


async def _validate_ssh_save(uow, credentials, scope, resource_id, target, execution, identity):
    if identity is not None or not getattr(execution, "ssh_host_id", None):
        raise validation_failed("请从 SSH 目录选择主机和登录身份，不要在计划中填写私钥")
    try:
        await require_topology_ssh_binding(uow, credentials, _scope_args(scope), target.responsibility_group_id, resource_id, execution)
    except AIOpsManagedCredentialError as exc:
        raise validation_failed(str(exc)) from None


async def _can_edit_backup(uow, scope, target, *, lock=False):
    group_id = target.responsibility_group_id
    if not group_id:
        return False
    group = await uow.work_items.get_group(group_id=group_id, lock=lock, **_scope_args(scope))
    if not group or group.status != "ACTIVE":
        return False
    member = await uow.work_items.get_group_member(group_id=group_id, user_id=scope.actor_id)
    return member is not None and member.status == "ACTIVE"


async def _require_backup_editor(uow, scope, target):
    if not await _can_edit_backup(uow, scope, target, lock=True):
        raise AIOpsApplicationError(
            code="OPS_BACKUP_GROUP_REQUIRED", message="只有该 Target 责任组的有效成员可以保存备份计划", status_code=403,
        )


def _oracle_manual_binding(plan):
    return (plan.approval_json or {}).get("ORACLE_SOURCE", {})


def _oracle_identity_view(plan, target, tool):
    if not plan or tool not in ORACLE_SOURCE_BACKUP_TOOLS:
        return None
    binding = (_oracle_manual_binding(plan) if tool == "RMAN_SCRIPT" else
               (plan.approval_json or {}).get("BACKUP", {}).get("binding", {}))
    if binding.get("target_id") != str(target.target_id) or binding.get("target_revision") != target.row_version:
        return None
    try:
        facts = dict(binding.get("source_identity") or {})
        facts.pop("profile", None)
        for key in ("dbid", "pdb_dbid"):
            if facts.get(key) is not None:
                facts[key] = int(facts[key])
        return OracleBackupSourceIdentity.model_validate(facts)
    except (ValueError, TypeError):
        return None


async def _view(uow, scope, resource_id, target, plan, credentials, drill_query=None):
    tool = TOOLS.get(target.db_type)
    if not tool:
        raise validation_failed("不支持此数据库类型的数据保护")
    settings = (ProtectionPlanSettings.from_record(plan.settings_json)
                if plan else _default_settings(target))
    has_backup = (await _identity_present(uow, scope, resource_id, "backup")
                  if plan and settings.tool not in ("RMAN_SCRIPT", "RMAN_SSH") else False)
    has_restore = await _identity_present(uow, scope, resource_id, "restore") if plan else False
    next_drill = plan.next_drill_at if plan else None
    preset = backup_template(settings.tool, target.version_code)
    now = datetime.now(UTC)
    worker_rows = await uow.protection_plans.list_backup_workers(**_scope_args(scope))
    worker_time = await uow.runs.database_now() if worker_rows else now
    workers = tuple(
        BackupWorkerOption(worker_id=row.worker_id, display_name=row.display_name, online=live(row, worker_time))
        for row in worker_rows if tool in row.tools_json
    )
    assigned = _is_network(settings.backup_execution) or bool(_is_local_worker(settings.backup_execution) and any(
        str(worker.worker_id) == settings.backup_execution.worker_id for worker in workers
    ))
    next_backup = plan.next_backup_at if plan and assigned else None
    pending = (plan.approval_json or {}).get("BACKUP_REQUEST", {}) if plan and assigned else {}
    mysql_pitr_source_scope = ((plan.approval_json or {}).get("BACKUP", {}).get("mysql_pitr_source_scope")
                               if next_backup and settings.tool == "MYSQLDUMP" else None)
    backup_status, backup_reason = backup_preflight_state(pending, now)
    drill_status, drill_reason = drill_preflight_state((plan.approval_json or {}).get("DRILL_REQUEST", {}) if plan else {}, now)
    history = []
    if plan:
        # 两类任务各取最近 20 条，演练频率不会挤掉备份的运行记录。
        for operation in ("BACKUP", "DRILL"):
            history.extend(await uow.protection_plans.history(resource_id, operation=operation))
        history.sort(key=lambda row: (row.scheduled_at, row.run_id), reverse=True)
    catalog = await uow.protection_plans.backup_sets(resource_id) if plan else ()

    def summary(row):
        artifact = (row.result_json or {}).get("artifact") or {}
        days = row.snapshot_json.get("settings", {}).get("retention_days")
        result = row.result_json or {}
        candidate = bool(artifact.get("media")) and selected_backup_available(
                row, settings.model_copy(update={"drill_backup_id": row.run_id}), resource_id,
                target.target_id, target.row_version, target.version_code,
        )
        return ProtectionRunSummary(
            drill_candidate=candidate,
            drill_reason=(drill_blocker(row) or "当前资源、版本或仓库绑定已变化") if artifact and not candidate else None,
            drill_environment=row.snapshot_json.get("settings", {}).get("drill_destination_key") if row.operation == "DRILL" else None,
            drill_coordinate=result.get("recovery_coordinate"),
            drill_stages=tuple(result.get("drill_stages", ())),
            drill_verified_objects=tuple(result.get("verified_objects", ())),
            drill_isolated=result.get("isolation_verified") is True,
            drill_media_verified=result.get("media_verified") is True,
            drill_shutdown=result.get("shutdown_verified") is True,
            drill_restore_seconds=result.get("restore_seconds"),
            stop_evidence_ref=((row.result_json or {}).get("stop_review") or {}).get("evidence_ref"),
            artifact_digest=artifact.get("fingerprint"),
            expires_at=row.completed_at + timedelta(days=days) if days and artifact and row.completed_at else None,
            source_backup_id=(row.snapshot_json.get("backup") or {}).get("run_id"),
            run_id=row.run_id, operation=row.operation, status=row.status,
            trigger=row.snapshot_json.get("trigger", "IMPORT" if row.snapshot_json.get("source") == "ORACLE_SCRIPT_IMPORT" else "SCHEDULE"),
            stage=(row.result_json or {}).get("stage"),
            artifact_tool=row.snapshot_json.get("settings", {}).get("tool"),
            artifact_reference=((row.result_json or {}).get("artifact") or {}).get("reference"),
            artifact_bytes=((row.result_json or {}).get("artifact") or {}).get("size_bytes"),
            backup_kind=row.snapshot_json.get("backup_kind", "FULL") if row.operation == "BACKUP" else None,
            oracle_backup_scope=(row.snapshot_json["settings"].get("oracle_backup_scope") or "DATABASE"
                                 if row.operation == "BACKUP"
                                 and row.snapshot_json.get("settings", {}).get("tool") in ORACLE_BACKUP_TOOLS else None),
            message=(row.result_json or {}).get("message"),
            result_source="ORACLE_SCRIPT_IMPORT" if row.snapshot_json.get("source") == "ORACLE_SCRIPT_IMPORT" else None,
            scheduled_at=row.scheduled_at.astimezone(UTC),
            completed_at=row.completed_at.astimezone(UTC) if row.completed_at else None,
            claimed_at=row.snapshot_json.get("claimed_at"),
            backup_verified=(True if row.operation == "BACKUP" and row.status == "SUCCEEDED"
                             and ((row.result_json or {}).get("artifact") or {}).get("checksum_verified") is True
                             else None),
            report_id=row.report_id,
        )

    total, page = None, ()
    if drill_query and plan:
        total, page = await uow.protection_plans.drill_history(resource_id, **drill_query)
    can_edit = await _can_edit_backup(uow, scope, target)
    sites = list(inventory(plan, now)) if plan and can_edit else []
    for site in sites:
        occupied = next((row for row in history if row.operation == "DRILL"
                         and row.status in {"QUEUED", "RUNNING", "UNKNOWN"}
                         and row.snapshot_json.get("settings", {}).get("drill_destination_key") == site["key"]), None)
        if occupied:
            site["status"] = {"QUEUED": "RESERVED", "RUNNING": "RUNNING", "UNKNOWN": "UNKNOWN"}[occupied.status]
    return ProtectionPlanView(
        oracle_backup_source_identity=_oracle_identity_view(plan, target, settings.tool),
        can_edit_backup=can_edit,
        available_network_backup_tool=_network_tool(target),
        oracle_source_backup_available=oracle_source_available(target),
        resource_id=resource_id, db_type=target.db_type, db_version=target.version_code,
        oracle_container_scope=getattr(target, "oracle_container_scope", None),
        oracle_pdb_name=getattr(target, "oracle_pdb_name", None),
        db_role=target.db_role, status="SCHEDULED" if next_backup or next_drill else "DRAFT" if plan else "NOT_ENROLLED",
        revision=plan.revision if plan else 0, settings=settings,
        has_backup_identity=has_backup, has_restore_identity=has_restore,
        readiness=configuration_checks(settings, has_backup_identity=has_backup,
                                       has_restore_identity=has_restore, db_version=target.version_code),
        backup_template_key=preset.key if preset else None,
        backup_template_version=preset.revision if preset else None,
        backup_tool_requirement=preset.tool_requirement if preset else None,
        next_backup_at=next_backup.astimezone(UTC) if next_backup else None,
        next_drill_at=next_drill.astimezone(UTC) if next_drill else None,
        schedule_preview=protection_schedule_preview(settings, now),
        backup_preflight_status=backup_status,
        backup_preflight_message=backup_preflight_message(backup_reason) if backup_status == "REJECTED" else None,
        backup_preflight_issues=(describe_backup_issues(backup_reason, pending.get("issues", ()), tool=settings.tool)
                                if backup_status == "REJECTED" else ()),
        mysql_pitr_source_scope=(mysql_pitr_source_scope
                                 if mysql_pitr_source_scope in ("UNVERIFIED", "SHARED", "EXCLUSIVE") else None),
        backup_workers=workers,
        drill_preflight_reason=(
            "未在两分钟内收到独立演练执行端响应，请检查登记和进程" if drill_reason == "DRILL_WAIT_EXPIRED"
            else "预检未通过，请核对工具、实例状态、身份和空间" if drill_reason == "UNVERIFIED"
            else backup_preflight_message(drill_reason) if drill_reason else None
        ),
        drill_preflight_status=drill_status,
        drill_confirmation_id=(plan.approval_json["DRILL_REQUEST"]["id"] if drill_status == "READY"
                               and plan.approval_json["DRILL_REQUEST"]["actor_id"] == str(scope.actor_id) else None),
        drill_environments=tuple(sites),
        drill_history=tuple(summary(row) for row in page), drill_total=total,
        recent_runs=tuple(summary(row) for row in history),
        backup_sets=tuple(summary(row) for row in catalog
                          if ((row.result_json or {}).get("artifact") or {}).get("checksum_verified") is True),
    )


def _review_stopped_run(row, request, resource_id, actor_id, now):
    if (not row or row.resource_id != resource_id or row.operation != "BACKUP"
        or row.status != "UNKNOWN" or not row.active_key):
        raise state_conflict("该任务未占用当前资源或已结案")
    result = dict(row.result_json or {})
    previous = result.get("stop_review")
    actor = str(actor_id)
    if request.action == "STOP_EVIDENCE":
        if previous:
            raise state_conflict("已提交停止证据，请由其他责任组成员复核")
        result["stop_review"] = {
            "evidence_ref": request.evidence_ref, "submitted_by": actor, "submitted_at": now.isoformat(),
            "submission_id": str(request.request_id),
        }
        result["message"] = "已提交停止证据，等待另一名责任组成员独立复核；现场仍被锁定"
    else:
        if (not previous or previous["submitted_by"] == actor or previous["evidence_ref"] != request.evidence_ref
            or previous["submission_id"] == str(request.request_id)):
            raise state_conflict("复核须由不同成员核对同一份停止证据")
        result["stop_review"] = {**previous, "reviewed_by": actor, "reviewed_at": now.isoformat(),
                                 "review_id": str(request.request_id)}
        result["message"] = "两人核实外部作业已停止，按失败结案；未认定备份成功"
        row.status, row.active_key, row.completed_at = "FAILED", None, now
    row.result_json = result


class DataProtectionConfigurationMixin:
    async def _oracle_ssh_catalog_group(self, uow, scope, resource_id, *, lock=False):
        resource, target = await self._get_database_resource_and_target(
            uow=uow, scope=scope, resource_id=resource_id, lock=lock,
        )
        if not oracle_source_available(target) or resource.lifecycle_status != "ACTIVE":
            raise validation_failed("仅启用的 Oracle 备份资源可以管理 SSH 登记")
        if not await _can_edit_backup(uow, scope, target, lock=lock):
            raise AIOpsApplicationError(
                code="OPS_BACKUP_GROUP_REQUIRED", message="只有该 Target 责任组的有效成员可以访问 SSH 登记", status_code=403,
            )
        return target.responsibility_group_id

    async def get_oracle_ssh_catalog(self, *, scope: ConfigurationScope, resource_id: UUID):
        async with self._uow_factory() as uow:
            group_id = await self._oracle_ssh_catalog_group(uow, scope, resource_id)
            return await list_ssh_catalog(
                uow, self._managed_credentials, _scope_args(scope), group_id, resource_id, actor_id=scope.actor_id,
            )

    async def bind_oracle_ssh_profile(self, *, scope: ConfigurationScope, resource_id: UUID, request: OracleSshProfileBind):
        async with self._uow_factory() as uow:
            group_id = await self._oracle_ssh_catalog_group(uow, scope, resource_id, lock=True)
            try:
                result = await bind_ssh_profile(
                    uow, self._managed_credentials, _scope_args(scope), group_id, scope.actor_id, resource_id, request,
                )
            except AIOpsManagedCredentialError as exc:
                raise validation_failed(str(exc)) from None
            await uow.commit()
            return result

    async def get_data_protection(self, *, scope: ConfigurationScope, resource_id: UUID, drill_query=None):
        async with self._uow_factory() as uow:
            _, target = await self._get_database_resource_and_target(uow=uow, scope=scope, resource_id=resource_id)
            plan = await uow.protection_plans.get(resource_id=resource_id, **_scope_args(scope))
            return await _view(uow, scope, resource_id, target, plan, self._managed_credentials, drill_query)

    async def prepare_oracle_backup_script(
        self, *, scope: ConfigurationScope, resource_id: UUID, request: OracleBackupScriptRequest,
    ):
        def blocked(code, issues=()):
            return OracleBackupScript(kind="BLOCKED", issues=describe_backup_issues(code, issues, tool=settings.tool))

        async with self._uow_factory() as uow:
            resource, target = await self._get_database_resource_and_target(
                uow=uow, scope=scope, resource_id=resource_id, lock=True,
            )
            if resource.lifecycle_status != "ACTIVE":
                raise state_conflict("数据库资源未启用")
            await _require_backup_editor(uow, scope, target)
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **_scope_args(scope))
            if not plan or plan.revision != request.expected_revision:
                raise state_conflict("保护配置已变化，请刷新后重新确认")
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            if settings.tool == "RMAN_SSH":
                return blocked("ORACLE_CLIENT_REQUIRED")
            try:
                validate_oracle_source_settings(target, settings)
                if self._oracle_backup_target_observer is None:
                    return blocked("ORACLE_TARGET_CONNECTION_REQUIRED")
                anchor = await self._oracle_backup_target_observer(
                    uow=uow, credentials=self._managed_credentials, scope=_scope_args(scope), target=target,
                )
                source = oracle_source_backup(target, resource_id, settings, anchor)
            except BackupPreflightRejected as exc:
                return blocked(exc.code, exc.issues)
            except ValueError as exc:
                raise validation_failed(str(exc)) from None
            prior = _oracle_manual_binding(plan)
            identity = None
            if prior.get("profile") == source.profile:
                identity = OracleBackupSourceIdentity.model_validate(prior["source_identity"])
            if request.discovery is not None:
                observed = request.discovery
                if observed.profile != source.profile or not matching_oracle_source(source, settings, observed):
                    return blocked("ORACLE_SOURCE_DISCOVERY_MISMATCH")
                discovered = OracleBackupSourceIdentity.model_validate(observed.model_dump(exclude={"profile"}))
                if identity is not None and identity != discovered:
                    return blocked("ORACLE_SOURCE_DISCOVERY_MISMATCH")
                identity = discovered
            if not identity and anchor.dbid is not None:
                identity = anchor.model_copy(update={"oracle_sid": settings.backup_execution.oracle_sid})
            run_id = uuid7()
            if not identity:
                return OracleBackupScript(kind="DISCOVERY", filename="aiops-oracle-discover.sh",
                                          script=render_oracle_source_script(source, settings, manual_id=run_id))
            plan.approval_json = {**(plan.approval_json or {}), "ORACLE_SOURCE": {
                "profile": source.profile,
                "target_id": str(source.target_id),
                "target_revision": source.revision,
                "anchor": anchor.model_dump(mode="json"),
                "source_identity": identity.model_dump(mode="json"),
            }}
            await uow.commit()
            return OracleBackupScript(
                kind="BACKUP", filename=f"aiops-oracle-backup-{run_id}.sh",
                script=render_oracle_source_script(source, settings, manual_id=run_id, identity=identity),
                source_identity=identity,
            )

    async def import_oracle_backup_report(
        self, *, scope: ConfigurationScope, resource_id: UUID, report: OracleScriptBackupReport,
    ):
        async with self._uow_factory() as uow:
            _, target = await self._get_database_resource_and_target(
                uow=uow, scope=scope, resource_id=resource_id, lock=True,
            )
            await _require_backup_editor(uow, scope, target)
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **_scope_args(scope))
            if not plan:
                raise validation_failed("请先保存手动脚本备份计划")
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            if settings.tool != "RMAN_SCRIPT":
                raise validation_failed("仅手动脚本备份可导入结果")
            binding = _oracle_manual_binding(plan)
            try:
                anchor = OracleBackupSourceIdentity.model_validate(binding["anchor"])
                identity = OracleBackupSourceIdentity.model_validate(binding["source_identity"])
                source = oracle_source_backup(target, resource_id, settings, anchor)
            except (KeyError, ValueError):
                raise state_conflict("缺少当前脚本的源库身份，请重新生成脚本") from None
            if binding.get("profile") != source.profile or report.profile != oracle_manual_profile(source, identity):
                raise state_conflict("结果不属于当前 Oracle 备份配置，请核对资源和脚本版本")
            if not report.started_at <= report.completed_at <= datetime.now(UTC):
                raise validation_failed("执行结果的 UTC 时间无效，请核对 Oracle 服务端时钟")
            message = ("手动导入 · 脚本报告 RMAN 校验通过；AIOps 未独立验证"
                       if report.outcome == "VERIFIED" else "手动导入 · 脚本报告失败，请检查执行端提示")
            if not await uow.protection_plans.reserve(ProtectionRunEntity(
                run_id=report.run_id, resource_id=resource_id, operation="BACKUP", scheduled_at=report.started_at,
                deadline_at=report.completed_at, completed_at=report.completed_at,
                status="SUCCEEDED" if report.outcome == "VERIFIED" else "FAILED",
                snapshot_json={"settings": plan.settings_json, "backup_kind": "FULL",
                               "claimed_at": report.started_at.isoformat(), "source": "ORACLE_SCRIPT_IMPORT"},
                result_json={"message": message, "source": "ORACLE_SCRIPT_IMPORT"},
            )):
                raise state_conflict("此备份结果已导入，或已有同一时间的运行记录")
            result = await _view(uow, scope, resource_id, target, plan, self._managed_credentials)
            await uow.commit()
            return result

    async def save_data_protection_backup(self, *, scope: ConfigurationScope, resource_id: UUID, request: ProtectionBackupSave):
        backup = request.settings
        _validate_schedules(backup)
        async with self._uow_factory() as uow:
            _, target = await self._get_database_resource_and_target(
                uow=uow, scope=scope, resource_id=resource_id, lock=True,
            )
            await _require_backup_editor(uow, scope, target)
            tool = (backup.backup_execution.tool
                    if _is_network(backup.backup_execution) or getattr(backup.backup_execution, "tool", None) == "RMAN_SCRIPT"
                    else TOOLS.get(target.db_type))
            if not tool:
                raise validation_failed("不支持此数据库类型的备份")
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **_scope_args(scope))
            if (plan.revision if plan else 0) != request.expected_revision:
                raise state_conflict("保护配置已变化，请刷新后重新确认")
            previous = (ProtectionPlanSettings.from_record(plan.settings_json)
                        if plan else _default_settings(target))
            changes = backup.model_dump()
            changes["oracle_backup_scope"] = _validate_oracle_scope(target, backup, saving=True)
            _validate_backup_execution(target, tool, backup, changes["oracle_backup_scope"])
            if previous.tool == "RMAN_SSH" and tool == "RMAN_REMOTE" and request.backup_identity is None:
                raise validation_failed("切换客户端 RMAN 时必须重新提供专用数据库身份")
            if _is_local_worker(backup.backup_execution) and not await compatible_worker(
                uow, scope=_scope_args(scope), worker_id=backup.backup_execution.worker_id, tool=tool,
            ):
                raise validation_failed("此执行位置未注册到当前资源域，或不支持此备份工具")
            changes["storage_key" if tool != "PGBACKREST" else "backup_directory"] = None
            settings = ProtectionPlanSettings.model_validate({**previous.model_dump(), **changes, "tool": tool})
            identity = request.backup_identity
            storage_changed = await _validate_backup_storage_change(uow, scope, resource_id, previous, settings)
            execution_changed = _backup_parameters(settings) != _backup_parameters(previous) or identity is not None
            binding_changed = (
                previous.tool != settings.tool or backup_storage_key(previous) != backup_storage_key(settings)
                or previous.backup_directory != settings.backup_directory
                or previous.oracle_backup_scope != settings.oracle_backup_scope
            )
            if binding_changed and previous.drill_backup_id:
                settings = settings.model_copy(update={"drill_backup_id": None, "drill_schedule": None,
                                                       "restore_template_key": None})
            if identity is not None:
                _validate_backup_identity(tool, identity)
                if identity.auth_mode == "ORACLE_OS" and tool != "RMAN":
                    raise validation_failed("OS SYSBACKUP 只适用于本机 Oracle")
                await self._managed_credentials.put(
                    uow=uow, **_scope_args(scope), actor_id=scope.actor_id,
                    external_key=resource_id, credential_kind=_IDENTITY_KINDS["backup"],
                    values=identity.model_dump(exclude_none=True),
                )
            settings_json = settings.model_dump(mode="json")
            if plan is None:
                plan = await uow.protection_plans.add(ProtectionPlanEntity(
                    resource_id=resource_id, **_scope_args(scope), revision=1, settings_json=settings_json,
                ))
            elif execution_changed or storage_changed:
                plan.settings_json = settings_json
                plan.revision += 1
                if execution_changed:
                    approved = dict(plan.approval_json or {})
                    approved.pop("BACKUP", None)
                    approved.pop("BACKUP_REQUEST", None)
                    approved.pop("ORACLE_SOURCE", None)
                    plan.next_backup_at = None
                    if binding_changed:
                        await cancel_reservation(uow.protection_plans, plan, datetime.now(UTC))
                        approved.pop("DRILL", None)
                        approved.pop("DRILL_REQUEST", None)
                        plan.next_drill_at = None
                    plan.approval_json = approved or None
            result = await _view(uow, scope, resource_id, target, plan, self._managed_credentials)
            await uow.commit()
            return result

    async def save_data_protection(self, *, scope: ConfigurationScope, resource_id: UUID, request: ProtectionPlanSave):
        settings = request.settings
        _validate_schedules(settings, settings.drill_schedule)

        async with self._uow_factory() as uow:
            # 数据库资源行负责串行化首次保存，配置版本防止覆盖已更新的身份。
            _, target = await self._get_database_resource_and_target(
                uow=uow, scope=scope, resource_id=resource_id, lock=True,
            )
            if settings.drill_backup_id and settings.tool in NETWORK_BACKUP_TOOLS:
                await _require_backup_editor(uow, scope, target)
            if settings.drill_backup_id and settings.tool in {"RMAN_REMOTE", "PG_BASEBACKUP", "MYSQLDUMP"}:
                from aiops_agent.application.data_protection_restore import restore_preset
                preset = restore_preset(settings.tool, target.version_code, target.version_code)
                if not preset or not settings.drill_schedule or not settings.drill_schedule.once_at:
                    raise validation_failed("指定备份集只允许使用匹配版本的一次性演练")
                settings = settings.model_copy(update={"restore_template_key": preset.key})
            if (settings.tool not in (TOOLS.get(target.db_type), _network_tool(target))
                and not (settings.tool in ORACLE_SOURCE_BACKUP_TOOLS and oracle_source_available(target))):
                raise validation_failed("工具与源数据库类型不匹配")
            if settings.tool in NETWORK_BACKUP_TOOLS - {"RMAN_SSH"} and not _is_network(settings.backup_execution):
                raise validation_failed("远程备份须使用平台执行方式")
            if settings.tool in NETWORK_BACKUP_TOOLS and settings.storage_key:
                raise validation_failed("远程备份使用平台备份目录，不使用 pgBackRest stanza")
            settings = settings.model_copy(update={"oracle_backup_scope": _validate_oracle_scope(target, settings, saving=True)})
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **_scope_args(scope))
            revision = plan.revision if plan else 0
            if revision != request.expected_revision:
                raise state_conflict("保护配置已变化，请刷新后重新确认")
            previous = ProtectionPlanSettings.from_record(plan.settings_json) if plan else None
            backup_changed = (previous is None or request.backup_identity is not None
                              or _backup_parameters(previous) != _backup_parameters(settings))
            baseline = previous or _default_settings(target)
            if settings.oracle_backup_scope == "PDB" and baseline.oracle_backup_scope is None:
                baseline = baseline.model_copy(update={"oracle_backup_scope": "PDB"})
            storage_changed = baseline.backup_storage_resource_id != settings.backup_storage_resource_id
            if request.backup_identity is not None or storage_changed or _backup_parameters(baseline) != _backup_parameters(settings):
                await _require_backup_editor(uow, scope, target)
            if storage_changed:
                await _validate_backup_storage_change(uow, scope, resource_id, baseline, settings)
            if backup_changed:
                _validate_backup_execution(target, settings.tool, settings, settings.oracle_backup_scope)
                if previous and previous.tool == "RMAN_SSH" and settings.tool == "RMAN_REMOTE" and request.backup_identity is None:
                    raise validation_failed("切换客户端 RMAN 时必须重新提供专用数据库身份")
                if _is_local_worker(settings.backup_execution) and not await compatible_worker(
                    uow, scope=_scope_args(scope), worker_id=settings.backup_execution.worker_id, tool=settings.tool,
                ):
                    raise validation_failed("此执行位置未注册到当前资源域，或不支持此备份工具")
            for purpose, identity in (("backup", request.backup_identity), ("restore", request.restore_identity)):
                if identity is not None:
                    if purpose == "backup":
                        _validate_backup_identity(settings.tool, identity)
                    if purpose == "backup" and identity.auth_mode == "ORACLE_OS" and settings.tool != "RMAN":
                        raise validation_failed("OS SYSBACKUP 只适用于本机 Oracle")
                    await self._managed_credentials.put(
                        uow=uow, **_scope_args(scope), actor_id=scope.actor_id,
                        external_key=resource_id, credential_kind=_IDENTITY_KINDS[purpose],
                        values=identity.model_dump(exclude_none=True),
                    )
            settings_json = settings.model_dump(mode="json")
            if plan is None:
                plan = await uow.protection_plans.add(ProtectionPlanEntity(
                    resource_id=resource_id, **_scope_args(scope), revision=1, settings_json=settings_json,
                ))
            else:
                plan.settings_json = settings_json
                plan.revision += 1
                approved = dict(plan.approval_json or {})
                metadata_only = storage_changed and not backup_changed and request.restore_identity is None and (
                    previous.model_dump(exclude={"backup_storage_resource_id"})
                    == settings.model_dump(exclude={"backup_storage_resource_id"})
                )
                if not metadata_only:
                    await cancel_reservation(uow.protection_plans, plan, datetime.now(UTC))
                    approved.pop("DRILL", None)
                    approved.pop("DRILL_REQUEST", None)
                    plan.next_drill_at = None
                if backup_changed:
                    approved.pop("BACKUP", None)
                    approved.pop("BACKUP_REQUEST", None)
                    approved.pop("ORACLE_SOURCE", None)
                    plan.next_backup_at = None
                plan.approval_json = approved or None
            result = await _view(uow, scope, resource_id, target, plan, self._managed_credentials)
            await uow.commit()
            return result

    async def change_data_protection_backup_schedule(
        self, *, scope: ConfigurationScope, resource_id: UUID, request: ProtectionBackupScheduleChange,
    ) -> ProtectionPlanView:
        if request.action in {"STOP_EVIDENCE", "REVIEW_STOP"}:
            async with self._uow_factory() as uow:
                _, target = await self._get_database_resource_and_target(uow=uow, scope=scope, resource_id=resource_id)
                await _require_backup_editor(uow, scope, target)
                plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **_scope_args(scope))
                if not plan or plan.revision != request.expected_revision:
                    raise state_conflict("请刷新备份计划")
                row = await uow.protection_plans.get_run(request.blocked_run_id, lock=True)
                _review_stopped_run(row, request, resource_id, scope.actor_id, datetime.now(UTC))
                await uow.commit()
            return await self.get_data_protection(scope=scope, resource_id=resource_id)
        async with self._uow_factory() as uow:
            _, target = await self._get_database_resource_and_target(uow=uow, scope=scope, resource_id=resource_id)
            if request.enabled and target.status != "ENABLED":
                raise state_conflict("数据库目标未启用，不能开启保护调度")
            plan = await uow.protection_plans.get(resource_id=resource_id, **_scope_args(scope))
            if plan is None or plan.revision != request.expected_revision:
                raise state_conflict("保护配置已变化，请刷新后重新确认")
            settings = ProtectionPlanSettings.from_record(plan.settings_json)
            tool, db_version = settings.tool, target.version_code
            if request.enabled and tool == "RMAN_SCRIPT":
                raise validation_failed("手动脚本由 DBA 在 Oracle 服务端执行，不使用 AIOps 调度")
            if request.enabled and (tool is None or backup_template(tool, db_version) is None):
                raise validation_failed("业务系统登记的数据库版本没有内置备份预设")
            if request.enabled:
                _validate_backup_execution(target, tool, settings, _validate_oracle_scope(target, settings))
            execution = settings.backup_execution
            if request.enabled and not _is_network(execution) and not await _identity_present(uow, scope, resource_id, "backup"):
                raise validation_failed("请先配置专用备份身份")
            if request.enabled and execution is None:
                raise validation_failed("请先在备份计划中选择执行位置并保存源库信息")
            if request.enabled and not _is_network(execution) and not await compatible_worker(
                uow, scope=_scope_args(scope), worker_id=execution.worker_id, tool=tool, require_online=True,
            ):
                raise validation_failed("所选备份 Worker 不在线或不支持此备份工具")
            if request.enabled:
                # 预检在另一个 UoW 入队，只传目标 ID，不在会话关闭后读取 ORM 对象。
                target_id = target.target_id
                target_revision = target.row_version if request.action != "SCHEDULE" else None
        jobs = ProtectionJobs(uow_factory=self._uow_factory, backend=None)
        try:
            if request.action != "SCHEDULE":
                await jobs.enqueue_once(
                    scope=_scope_args(scope), resource_id=resource_id, revision=request.expected_revision,
                    actor_id=scope.actor_id, target_id=target_id, target_revision=target_revision,
                    db_version=db_version, trigger=request.action, run_id=request.request_id,
                )
            elif request.enabled:
                await jobs.request_backup(
                    scope=_scope_args(scope), resource_id=resource_id, revision=request.expected_revision,
                    actor_id=scope.actor_id, db_version=db_version, worker_id=execution.worker_id,
                    target_id=target_id,
                )
            else:
                await jobs.pause_backup(
                    scope=_scope_args(scope), resource_id=resource_id, revision=request.expected_revision,
                )
        except DrillRejected as exc:
            if exc.code == "BINDING_CHANGED":
                raise state_conflict("保护配置已变化，请刷新后重新确认") from None
            if exc.code == "BACKUP_PARAMETERS_MISSING":
                raise validation_failed(str(exc)) from None
            raise
        return await self.get_data_protection(scope=scope, resource_id=resource_id)

    async def change_data_protection_drill_schedule(
        self, *, scope: ConfigurationScope, resource_id: UUID, request: ProtectionDrillScheduleChange,
    ) -> ProtectionPlanView:
        async with self._uow_factory() as uow:
            _, target = await self._get_database_resource_and_target(uow=uow, scope=scope, resource_id=resource_id)
            if request.enabled and target.status != "ENABLED":
                raise state_conflict("数据库目标未启用，不能开启保护调度")
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **_scope_args(scope))
            if plan is None or plan.revision != request.expected_revision:
                raise state_conflict("保护配置已变化，请刷新后重新确认")
            selected = ProtectionPlanSettings.from_record(plan.settings_json)
            remote = selected.tool in {"RMAN_REMOTE", "PG_BASEBACKUP", "MYSQLDUMP"}
            if request.environment_action or request.stop_run_id:
                await _require_backup_editor(uow, scope, target)
                if not remote:
                    raise validation_failed("仅支持网络全备的独立演练环境")
                if request.stop_run_id:
                    run = await uow.protection_plans.get_run(request.stop_run_id, lock=True)
                    if not run or run.resource_id != resource_id or run.operation != "DRILL" or run.status != "RUNNING":
                        raise state_conflict("当前任务不允许请求停止")
                    run.result_json = {**(run.result_json or {}), "stop_requested": str(scope.actor_id),
                                       "message": "已申请停止，等待安全检查点"}
                else:
                    approved = dict(plan.approval_json or {})
                    key = request.environment_key
                    site = approved.get("DRILL_SITES", {}).get(key)
                    if not site or site["target_id"] != str(target.target_id) or site["tool"] != selected.tool:
                        raise validation_failed("环境与当前数据库不匹配")
                    grants = dict(approved.get("DRILL_GRANTS", {}))
                    if request.environment_action == "AUTHORIZE":
                        if not any(item["key"] == key and item["status"] in {"READY", "PENDING"}
                                   for item in inventory(plan, datetime.now(UTC))):
                            raise validation_failed("只能授权在线且已通过隔离检查的空环境")
                        grants[key] = site["identity"]
                    else:
                        grants.pop(key, None)
                    approved["DRILL_GRANTS"] = grants
                    if selected.drill_destination_key == key:
                        await cancel_reservation(uow.protection_plans, plan, datetime.now(UTC))
                        approved.pop("DRILL_REQUEST", None)
                        approved.pop("DRILL", None)
                        plan.next_drill_at = None
                    plan.approval_json = approved
                    plan.revision += 1
                result = await _view(uow, scope, resource_id, target, plan, self._managed_credentials)
                await uow.commit()
                return result
            if remote and not request.enabled:
                await _require_backup_editor(uow, scope, target)
            if request.enabled and selected.tool in ORACLE_SOURCE_BACKUP_TOOLS:
                raise validation_failed("手工回执和 SSH 产物不可用于自动恢复演练")
            if request.enabled and remote:
                await _require_backup_editor(uow, scope, target)
                if not selected.drill_backup_id or not selected.drill_schedule or not selected.drill_schedule.once_at:
                    raise validation_failed("远程备份产物须选择指定备份集和一次性演练时间")
                source = await uow.protection_plans.get_run(selected.drill_backup_id)
                if not selected_backup_available(
                    source, selected, resource_id, target.target_id, target.row_version, target.version_code,
                ):
                    raise validation_failed("没有指定资源的可核验备份集")
            if (request.enabled and target.db_type == "ORACLE"
                and getattr(target, "oracle_container_scope", None) == "PDB"
                and ProtectionPlanSettings.from_record(plan.settings_json).oracle_backup_scope != "DATABASE"):
                raise validation_failed(ORACLE_BACKUP_REJECTIONS["ORACLE_PDB_DRILL_UNSUPPORTED"])
            if request.enabled and not await _identity_present(uow, scope, resource_id, "restore"):
                raise validation_failed("请先配置演练专用身份")
            db_version = target.version_code
        jobs = ProtectionJobs(uow_factory=self._uow_factory, backend=getattr(self, "_protection_backend", None))
        try:
            if request.enabled and (remote or resource_id in getattr(self, "_local_drill_resource_ids", ())):
                await jobs.request_drill(
                    scope=_scope_args(scope), resource_id=resource_id, revision=request.expected_revision,
                    actor_id=scope.actor_id, db_version=db_version, confirmation_id=request.confirmation_id,
                )
            elif request.enabled:
                await jobs.confirm(
                    scope=_scope_args(scope), resource_id=resource_id, revision=request.expected_revision,
                    actor_id=scope.actor_id, operation="DRILL", expected_db_version=db_version,
                )
            else:
                await jobs.pause_drill(scope=_scope_args(scope), resource_id=resource_id, revision=request.expected_revision)
        except DrillRejected as exc:
            if exc.code == "BINDING_CHANGED":
                raise state_conflict("保护配置已变化，请刷新后重新确认") from None
            raise validation_failed("演练计划或隔离空环境预检未通过，计划未启用") from None
        except TimeoutError:
            raise validation_failed("演练预检超时，计划未启用") from None
        return await self.get_data_protection(scope=scope, resource_id=resource_id)
