"""把恢复目标与演练记录冻结为可诊断、可追溯的证据快照。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from aiops_agent.application.configuration.recovery_service import (
    recovery_drill_view,
    recovery_profile_view,
)


_ASSURANCE_RANK = {
    "BACKUP_METADATA": 1,
    "RESTORE_VALIDATE": 2,
    "DATABASE_OPEN": 3,
    "APPLICATION_VALIDATED": 4,
}


async def build_recovery_assurance_snapshot(
    *, recovery_repository, target, business_system_repository=None, now: datetime | None = None
) -> dict:
    """保留最新尝试与合格成功；较早成功不能遮蔽最新失败。"""
    captured_at = now or datetime.now(UTC)
    scope = {"domain_id": int(target.domain_id)}
    resource = await business_system_repository.get_resource_for_target(target_id=target.target_id, **scope) if business_system_repository is not None else None
    resource_id = resource.resource_id if resource is not None else target.target_id
    profile = await recovery_repository.get_active_profile(resource_id=resource_id, **scope)
    drills = await recovery_repository.list_recent_drills(resource_id=resource_id, limit=100, **scope)
    systems = (
        await business_system_repository.recovery_objectives_for_resource(resource_id=resource_id, **scope)
        if resource is not None else []
    )
    objectives = [
        {"business_system_id": str(row.business_system_id), "display_name": row.display_name,
         "rto_seconds": int(row.rto_seconds) if row.rto_seconds is not None else None,
         "rpo_seconds": int(row.rpo_seconds) if row.rpo_seconds is not None else None}
        for row in systems
    ]
    latest_attempt = drills[0] if drills else None
    drill_required = bool(profile and profile.drill_required)
    required_rank = _ASSURANCE_RANK.get(
        getattr(profile, "required_assurance_level", ""), 0
    )
    verified_passes = [
        row for row in drills if row.status == "VERIFIED" and row.result == "PASS"
    ]
    latest_success = next(
        (
            row
            for row in verified_passes
            if _ASSURANCE_RANK.get(row.assurance_level, 0) >= required_rank
        ),
        None,
    )
    restore_demonstrated = bool(
        latest_success
        and _ASSURANCE_RANK.get(latest_success.assurance_level, 0)
        >= _ASSURANCE_RANK["DATABASE_OPEN"]
    )
    stale = bool(
        drill_required
        and latest_success
        and latest_success.simulated_failure_at
        < captured_at - timedelta(days=int(profile.required_drill_interval_days))
    )
    profile_changed = bool(
        drill_required
        and latest_success
        and (
            latest_success.recovery_profile_id != profile.recovery_profile_id
            or int(latest_success.recovery_profile_version or 0)
            != int(profile.version_no)
        )
    )
    covered_sources = sorted({row.backup_source_type for row in verified_passes})
    required_sources = (
        list(profile.required_backup_source_types_json) if drill_required else []
    )
    uncovered_sources = sorted(set(required_sources) - set(covered_sources))
    gaps: list[dict[str, object]] = []
    for metric in ("rpo", "rto"):
        missing = [obj["business_system_id"] for obj in objectives if obj[f"{metric}_seconds"] is None]
        if not objectives or missing:
            gaps.append({"code": f"{metric.upper()}_NOT_CONFIGURED", "detail": f"关联业务系统未设置 {metric.upper()}",
                         "business_system_ids": missing})
    if profile is None or (drill_required and not restore_demonstrated):
        gaps.append(
            {
                "code": "RESTORE_NOT_DEMONSTRATED",
                "detail": "没有已审核且至少达到 DATABASE_OPEN 的成功恢复演练",
            }
        )
    if stale:
        gaps.append({"code": "DRILL_STALE", "detail": "最近合格成功演练已超过要求周期"})
    if profile_changed:
        gaps.append(
            {
                "code": "POLICY_CHANGED_SINCE_DRILL",
                "detail": "人工演练策略在最近合格成功演练后已变更",
            }
        )
    if drill_required and latest_attempt and latest_attempt.result == "FAIL":
        gaps.append({"code": "LATEST_DRILL_FAILED", "detail": "最近一次恢复演练失败"})
    if drill_required and latest_success:
        for metric in ("rpo", "rto"):
            achieved = getattr(latest_success, f"achieved_{metric}_seconds")
            if achieved is None:
                gaps.append({"code": f"{metric.upper()}_MEASUREMENT_MISSING", "detail": f"合格演练缺少实测 {metric.upper()}"})
                continue
            for obj in objectives:
                expected = obj[f"{metric}_seconds"]
                if expected is not None and achieved > expected:
                    gaps.append({
                        "code": f"{metric.upper()}_TARGET_BREACHED",
                        "detail": f"实测 {metric.upper()} 超过 {obj['display_name']} 的恢复目标",
                        "business_system_id": obj["business_system_id"],
                        "target_seconds": expected, "achieved_seconds": int(achieved),
                    })
    if uncovered_sources:
        gaps.append({
            "code": "BACKUP_SOURCE_NOT_VERIFIED",
            "detail": "必需备份来源尚无已审核成功演练覆盖",
            "backup_source_types": uncovered_sources,
        })
    gap_codes = {str(item["code"]) for item in gaps}
    assurance_status = (
        "TARGET_NOT_CONFIGURED"
        if profile is None
        else "DRILL_NOT_REQUIRED"
        if not drill_required
        else "NOT_DEMONSTRATED"
        if "RESTORE_NOT_DEMONSTRATED" in gap_codes
        else "LATEST_DRILL_FAILED"
        if "LATEST_DRILL_FAILED" in gap_codes
        else "STALE_DRILL"
        if "DRILL_STALE" in gap_codes
        else "POLICY_CHANGED"
        if "POLICY_CHANGED_SINCE_DRILL" in gap_codes
        else "OBJECTIVE_BREACHED"
        if {"RPO_TARGET_BREACHED", "RTO_TARGET_BREACHED"} & gap_codes
        else "MEASUREMENT_INCOMPLETE"
        if {"RPO_MEASUREMENT_MISSING", "RTO_MEASUREMENT_MISSING"} & gap_codes
        else "BACKUP_SOURCE_UNVERIFIED"
        if "BACKUP_SOURCE_NOT_VERIFIED" in gap_codes
        else "TARGET_NOT_CONFIGURED"
        if {"RPO_NOT_CONFIGURED", "RTO_NOT_CONFIGURED"} & gap_codes
        else "DEMONSTRATED_COMPLIANT"
    )
    return {
        "schema_version": "TARGET_RECOVERY_ASSURANCE.v1",
        "target_id": str(target.target_id),
        "resource_id": str(resource_id),
        "db_type": str(target.db_type),
        "captured_at": captured_at.isoformat(),
        "assurance_status": assurance_status,
        "profile": recovery_profile_view(profile).model_dump(mode="json") if profile else None,
        "system_objectives": objectives,
        "latest_attempt": (
            recovery_drill_view(latest_attempt).model_dump(mode="json")
            if latest_attempt
            else None
        ),
        "latest_verified_success": (
            recovery_drill_view(latest_success).model_dump(mode="json")
            if latest_success
            else None
        ),
        "restore_demonstrated": restore_demonstrated,
        "drill_stale": stale,
        "profile_changed_since_success": profile_changed,
        "covered_backup_source_types": covered_sources,
        "uncovered_backup_source_types": uncovered_sources,
        "gaps": gaps,
    }
