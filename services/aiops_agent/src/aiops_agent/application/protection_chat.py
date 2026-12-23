"""数据保护只读问答：只投影范围内的计划和运行事实，不向模型提供执行参数。"""

from datetime import UTC, datetime, timedelta, timezone

from aiops_agent.application.data_protection_preflight import describe_backup_issues
from platform_core.contracts.aiops.orchestration import AIOpsCapability


PROTECTION_CONTRACT = {
    "policy": "查询平台数据备份状态、计划、保留、历史、失败原因、大小或恢复演练记录，使用 MONITORING_QUERY，"
              "在 requested_evidence_kinds 指定以下对应证据，可多选。不要查询实时指标或发起操作。"
              "指定时间范围用 time_range，按任务计划时间筛选。仅问备份情况时使用 backup_status。",
    "evidence_kinds": ["backup_status", "backup_plan", "backup_history", "backup_failures", "drill_history"],
}
_STATUS = {"QUEUED": "排队中", "RUNNING": "执行中", "SUCCEEDED": "成功", "FAILED": "失败",
           "REJECTED": "已拒绝", "SKIPPED": "已跳过", "UNKNOWN": "结果未知"}
_CHINA = timezone(timedelta(hours=8))


def protection_kinds(plan):
    return {kind.casefold().strip() for step in plan.steps
            if step.capability == AIOpsCapability.MONITORING_QUERY
            for kind in step.requested_evidence_kinds} & set(PROTECTION_CONTRACT["evidence_kinds"])


def _time(value):
    return value.astimezone(_CHINA).strftime("%Y-%m-%d %H:%M:%S") if value else "未安排"


def _schedule(settings, next_at):
    parts = [settings.get("tool") or "未指定工具"]
    if days := settings.get("retention_days"):
        parts.append(f"保留 {days} 天")
    if rotation := settings.get("backup_rotation"):
        parts.append(f"每 {rotation['cycle_days']} 天轮转，全量 {rotation['full_time']}，"
                     f"增量 {rotation['incremental_time']}（{rotation['timezone']}）")
    elif not settings.get("backup_schedule"):
        parts.append("未配置定时备份")
    for key, label in (("backup_schedule", "全量"), ("backup_incremental_schedule", "增量")):
        if schedule := settings.get(key):
            parts.append(f"{label} `{schedule['cron']}`（{schedule['timezone']}）")
    if next_at:
        parts.append("下次备份 " + _time(next_at))
    return "；".join(parts)


def _is_check(run):
    return run.snapshot_json.get("trigger") == "CHECK"


def _describe(run):
    result = run.result_json or {}
    artifact = result.get("artifact") or {}
    if run.operation == "DRILL":
        label = "恢复演练"
    elif _is_check(run):
        label = "环境检查（非备份）"
    else:
        kind = artifact.get("kind") or run.snapshot_json.get("backup_kind") or run.snapshot_json.get("trigger")
        label = {"FULL": "全量备份", "INCREMENTAL": "增量备份"}.get(kind, "备份")
    stamp = "完成于 " + _time(run.completed_at) if run.completed_at else "计划于 " + _time(run.scheduled_at)
    detail = f"{label}：{_STATUS.get(run.status, '结果未知')}，{stamp}"
    if not _is_check(run) and run.operation == "BACKUP" and run.status == "SUCCEEDED":
        size = artifact.get("size_bytes")
        if isinstance(size, int) and size >= 0:
            detail += f"，{size / 2**30:.2f} GiB" if size >= 2**30 else f"，{size:,} 字节"
        if not artifact:
            detail += "（无产物信息）"
    if run.status in {"FAILED", "REJECTED", "SKIPPED", "UNKNOWN"}:
        code = result.get("code")
        issues = describe_backup_issues(code, tool=(run.snapshot_json.get("settings") or {}).get("tool"))
        if issues:
            detail += "，" + issues[0].title
        elif isinstance(code, str) and code.isascii() and code.isupper() and code.replace("_", "").isalnum():
            detail += "，错误码：" + code[:64]
        elif isinstance(result.get("exit_code"), int) and result["exit_code"] != 0:
            detail += f"，工具退出码 {result['exit_code']}"
        elif run.status == "UNKNOWN":
            detail += "，执行状态未确认，请核实后再决定是否重试"
        else:
            detail += "，请查看任务详情确认原因"
    return detail


def _in_range(run, window, now):
    if not window:
        return True
    if window.relative_window_seconds:
        return now - timedelta(seconds=window.relative_window_seconds) <= run.scheduled_at <= now
    return window.start_at <= run.scheduled_at <= window.end_at


async def _records(repo, resource_id, kinds, window, now):
    if kinds & {"backup_status", "backup_history", "backup_failures"}:
        rows = await repo.history(resource_id, operation="BACKUP")
        checks = [r for r in rows if _is_check(r) and _in_range(r, window, now)]
        backups = [r for r in rows if not _is_check(r) and _in_range(r, window, now)]
        if "backup_failures" in kinds and not kinds & {"backup_status", "backup_history"}:
            backups = [r for r in backups if r.status in {"FAILED", "REJECTED", "UNKNOWN", "SKIPPED"}]
            if not backups:
                yield "近期记录中未找到失败、拒绝、跳过或结果未知的备份。", None
        elif not backups:
            yield "近期记录中未找到实际备份任务。", None
        limit = 20 if kinds & {"backup_history", "backup_failures"} else 1
        for row in backups[:limit]:
            yield _describe(row), row
        if "backup_status" in kinds:
            latest = await repo.latest_backup(resource_id, at=now)
            if latest and not _is_check(latest) and _in_range(latest, window, now):
                if all(r.run_id != latest.run_id for r in backups[:limit]):
                    yield "最近成功的" + _describe(latest), latest
            if checks:
                yield _describe(checks[0]), checks[0]
    if "drill_history" in kinds:
        rows = await repo.history(resource_id, operation="DRILL")
        drills = [r for r in rows if _in_range(r, window, now)]
        if not drills:
            yield "近期记录中未找到恢复演练。", None
        for row in drills[:20]:
            yield _describe(row), row


async def protection_answer(factory, access, scope, internal, kinds, window):
    catalog = {(str(r["business_system_id"]), str(r["resource_id"]))
               for r in internal.get("resource_catalog", ()) if r.get("resource_type_key") == "DATABASE"}
    resources = {r.resource_id: r for r in scope.resources if r.resource_type_key == "DATABASE"
                 and (str(r.business_system_id), str(r.resource_id)) in catalog}
    if not resources:
        return "当前授权范围内没有可查询的数据库资源。", (), "PROTECTION_SCOPE_EMPTY"
    if len(resources) > 12:
        return "数据库超过 12 个，请指定要查询的业务系统或数据库。", (), "PROTECTION_SCOPE_TOO_LARGE"
    lines = ["### 数据保护（北京时间）"]
    if kinds - {"backup_plan"}:
        if window:
            lines.append("时间范围仅筛选各类最近 20 条任务的计划时间，不代表全部历史。")
        elif kinds & {"backup_history", "backup_failures", "drill_history"}:
            lines.append("历史展示每类最近 20 条任务中的匹配记录。")
    evidence = []
    now = datetime.now(UTC)
    async with factory() as uow:
        repo = uow.protection_plans
        for rid, resource in resources.items():
            plan = await repo.get(resource_id=rid, **access)
            lines.append(f"\n**{resource.display_name}**")
            if not plan:
                lines.append("- 未配置数据保护计划。")
                continue
            if kinds - {"drill_history"}:
                lines.append("- " + _schedule(plan.settings_json, plan.next_backup_at))
            if "drill_history" in kinds:
                lines.append("- 下次恢复演练：" + _time(plan.next_drill_at))
            run_ids = []
            async for detail, row in _records(repo, rid, kinds, window, now):
                lines.append("- " + detail)
                if row:
                    run_ids.append(str(row.run_id))
            evidence.append({
                "source_kind": "MONITORING", "record_type": "PROTECTION_PLAN",
                "record_id": str(rid), "source_id": str(rid), "label": "数据保护",
                "summary": f"{resource.display_name} 数据保护计划及运行记录",
                "observed_at": now.isoformat(),
                "locator": {"resource_id": str(rid), "business_system_id": str(resource.business_system_id)},
                "snapshot": {"revision": int(plan.revision), "run_ids": run_ids},
            })
    return "\n".join(lines), tuple(evidence), None
