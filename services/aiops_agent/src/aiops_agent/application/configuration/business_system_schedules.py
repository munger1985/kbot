"""业务系统上下线联动巡检、备份与恢复演练；所有状态变更由调用方统一提交。"""

from zoneinfo import ZoneInfoNotFoundError

from aiops_agent.application.configuration.schedule import next_cron_run
from aiops_agent.application.data_protection_jobs import _next
from aiops_agent.application.data_protection_preflight import (
    backup_preflight_state, new_backup_preflight,
)
from aiops_agent.application.backup_workers import compatible_worker
from aiops_agent.application.data_protection_schedule import next_backup_at
from aiops_agent.application.errors import AIOpsApplicationError
from platform_core.contracts.aiops.data_protection import NETWORK_BACKUP_TOOLS, ProtectionPlanSettings
from platform_core.identity import uuid7


def _scope(scope):
    return {key: getattr(scope, key) for key in ("tenant_id", "domain_id") if hasattr(scope, key)}


async def _databases(uow, system_id):
    rows = await uow.business_systems.list_system_resource_rows(system_id)
    return sorted(((resource, database) for link, resource, database, _ in rows
        if link.status == "ACTIVE" and resource.lifecycle_status == "ACTIVE" and database is not None),
        key=lambda item: str(item[0].resource_id))


async def pause_system_schedules(*, uow, scope, system_id, now):
    """排队的巡检跳过；已发起的作业保留正常收敛与报告。"""
    owned = _scope(scope)
    protection = []
    plans = await uow.inspections.lock_system_plans(business_system_id=system_id, **owned)
    paused_plans = []
    skipped = 0
    for plan in plans:
        if plan.status == "ACTIVE":
            plan.status, plan.next_run_at = "PAUSED", None
            plan.lease_owner = plan.lease_token = plan.lease_until = None
            plan.updated_by, plan.updated_at = scope.actor_id, now
            paused_plans.append(plan)
        skipped += await uow.inspections.skip_queued_for_offline(
            inspection_plan_id=plan.inspection_plan_id, now=now,
        )
    await uow.flush()
    inspection = [{"id": str(plan.inspection_plan_id), "revision": int(plan.row_version)}
                  for plan in paused_plans]
    for resource, database in await _databases(uow, system_id):
        # 上下线已按稳定顺序锁定本系统全部数据库 Target；共享判断在锁内。
        if await uow.business_systems.has_enabled_system_for_target(target_id=database.target_id, **owned):
            continue
        plan = await uow.protection_plans.get(resource_id=resource.resource_id, lock=True, **owned)
        if plan is None:
            continue
        approved = dict(plan.approval_json or {})
        operations = []
        for operation, due_field in (("BACKUP", "next_backup_at"), ("DRILL", "next_drill_at")):
            pending = approved.pop(f"{operation}_REQUEST", {})
            approval = approved.pop(operation, None)
            state = backup_preflight_state(pending, now)[0] if operation == "BACKUP" else pending.get("status")
            if (getattr(plan, due_field) is not None and approval) or state == "PENDING":
                operations.append(operation)
            setattr(plan, due_field, None)
        # 使下线前已经开始但尚未提交的启用预检失效。
        plan.revision += 1
        plan.approval_json = approved or None
        if operations:
            protection.append({"id": str(resource.resource_id), "revision": int(plan.revision),
                               "operations": operations})
    return {"inspection": inspection, "protection": protection, "queued_inspections_skipped": skipped}


async def resume_system_schedules(*, service, uow, scope, system_id, snapshot, now):
    """只恢复刚才下线暂停且仍未改动的计划；写入型作业先走现有预检。"""
    owned = _scope(scope)
    result = {"inspection_resumed": 0, "protection_preflight": 0, "manual_review": 0}
    inspections = {item["id"]: item for item in snapshot.get("inspection", ())}
    if inspections:
        for plan in await uow.inspections.lock_system_plans(business_system_id=system_id, **owned):
            item = inspections.pop(str(plan.inspection_plan_id), None)
            if item is None:
                continue
            if plan.status != "PAUSED" or int(plan.row_version) != item["revision"]:
                result["manual_review"] += 1
                continue
            try:
                binding = await service._active_inspection_agent(
                    uow=uow, domain_id=scope.domain_id, agent_id=plan.agent_id,
                )
                version = await uow.inspections.get_inspection_template_version(
                    inspection_template_version_id=plan.inspection_template_version_id,
                )
                if version is None:
                    result["manual_review"] += 1
                    continue
                await service._validate_inspection_target_coverage(
                    uow=uow, **owned, binding=binding, business_system_id=system_id,
                    template_version=version, schedule_type=plan.schedule_type,
                )
                next_at = next_cron_run(expression=plan.cron_expression, timezone_name=plan.timezone, after=now)
            except (AIOpsApplicationError, ValueError):
                result["manual_review"] += 1
                continue
            plan.status, plan.next_run_at = "ACTIVE", next_at
            plan.updated_by, plan.updated_at = scope.actor_id, now
            result["inspection_resumed"] += 1
    result["manual_review"] += len(inspections)
    protections = {item["id"]: item for item in snapshot.get("protection", ())}
    if protections:
        for resource, database in await _databases(uow, system_id):
            item = protections.pop(str(resource.resource_id), None)
            if item is None:
                continue
            plan = await uow.protection_plans.get(resource_id=resource.resource_id, lock=True, **owned)
            if plan is None or int(plan.revision) != item["revision"]:
                result["manual_review"] += len(item["operations"])
                continue
            target = await uow.targets.get_scoped(target_id=database.target_id, domain_id=scope.domain_id)
            try:
                settings = ProtectionPlanSettings.from_record(plan.settings_json)
            except ValueError:
                result["manual_review"] += len(item["operations"])
                continue
            approved = dict(plan.approval_json or {})
            for operation in item["operations"]:
                due = plan.next_backup_at if operation == "BACKUP" else plan.next_drill_at
                key = f"{operation}_REQUEST"
                pending = approved.get(key, {})
                state = backup_preflight_state(pending, now)[0] if operation == "BACKUP" else pending.get("status")
                if due is not None or state == "PENDING":
                    continue
                # 一次性演练已过期则不补跑。每种作业均按冻结时区重新计算未来时点。
                try:
                    next_at = next_backup_at(settings, now) if operation == "BACKUP" else _next(settings.drill_schedule, now)
                except (AIOpsApplicationError, ValueError, ZoneInfoNotFoundError):
                    next_at = None
                if next_at is None or not target or target.status != "ENABLED":
                    result["manual_review"] += 1
                    continue
                if operation == "BACKUP":
                    execution = settings.backup_execution
                    if (not execution or execution.tool != settings.tool or execution.tool == "RMAN_SCRIPT" or
                        (execution.tool not in NETWORK_BACKUP_TOOLS and not await compatible_worker(
                            uow, scope=owned, worker_id=execution.worker_id, tool=settings.tool, require_online=True,
                        ))):
                        result["manual_review"] += 1
                        continue
                    approved[key] = new_backup_preflight(
                        worker_id=execution.worker_id, actor_id=scope.actor_id, db_version=target.version_code,
                        now=now, target_id=database.target_id,
                    )
                else:
                    approved[key] = {"id": str(uuid7()), "status": "PENDING",
                        "actor_id": str(scope.actor_id), "db_version": target.version_code}
                result["protection_preflight"] += 1
            plan.approval_json = approved or None
    result["manual_review"] += sum(len(item["operations"]) for item in protections.values())
    return result


def lifecycle_summary(*, offline, snapshot, restored):
    counts = {"BACKUP": 0, "DRILL": 0}
    for item in snapshot.get("protection", ()):
        for operation in item["operations"]:
            counts[operation] += 1
    inspections = len(snapshot.get("inspection", ()))
    if offline:
        return (f"已暂停巡检 {inspections} 项、备份 {counts['BACKUP']} 项、恢复演练 {counts['DRILL']} 项，"
                f"已跳过排队巡检 {snapshot['queued_inspections_skipped']} 项。共享库保护和已有记录保留。")
    if restored is None:
        return "计划未自动恢复。如需继续，请在数据库巡检和数据保护中手动启用。"
    return (f"已恢复巡检 {restored['inspection_resumed']} 项、已提交备份或演练预检 "
            f"{restored['protection_preflight']} 项（通过后才启用）。"
            f"{restored['manual_review']} 项未自动恢复；请在数据库巡检和数据保护中核对未通过项并手动恢复。")
