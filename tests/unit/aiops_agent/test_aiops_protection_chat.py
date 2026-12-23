"""只读数据保护分派与授权范围回归。"""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import uuid4

from aiops_agent.application.turn_planner import TurnPlannerService
from platform_core.contracts.aiops.orchestration import AIOpsCapability


def run_query(kinds, *, history=(), drills=(), latest=None, window=None, denied=False, missing=False):
    rid, system = uuid4(), uuid4()
    resource = NS(resource_id=rid, business_system_id=system, display_name="示例", resource_type_key="DATABASE")
    catalog = dict(vars(resource), business_system_id=uuid4() if denied else system)
    repo = NS(
        get=AsyncMock(return_value=None if missing else NS(
            revision=2, settings_json={"tool": "MYSQLDUMP", "retention_days": 7, "backup_directory": "PRIVATE"},
            next_backup_at=None, next_drill_at=None)),
        latest_backup=AsyncMock(return_value=latest),
        history=AsyncMock(side_effect=lambda _, operation: history if operation == "BACKUP" else drills),
    )

    @asynccontextmanager
    async def factory():
        yield NS(protection_plans=repo)

    cap = AIOpsCapability.MONITORING_QUERY
    planner = NS(_uow_factory=factory, _capability_adapters={}, _unsupported_adapter=None)
    plan = NS(requested_capabilities=[cap], time_range=window,
              steps=[NS(capability=cap, requested_evidence_kinds=kinds)])
    scope = NS(resources=[resource])
    internal = {"resource_catalog": [catalog], "runtime_context": {"domain_id": 42}}
    access = {"domain_id": 42}
    result, = asyncio.run(TurnPlannerService._execute_specialists(planner, plan, scope, internal))
    if denied:
        repo.get.assert_not_awaited()
    else:
        repo.get.assert_awaited_once_with(resource_id=rid, **access)
    assert "PRIVATE" not in repr(result)
    return result


def row(trigger="FULL", status="SUCCEEDED", operation="BACKUP", age=0):
    stamp = datetime.now(UTC) - timedelta(hours=age)
    return NS(run_id=uuid4(), operation=operation, scheduled_at=stamp, completed_at=stamp,
              snapshot_json={"trigger": trigger}, status=status,
              result_json={"message": "PRIVATE", "artifact": {"size_bytes": 1611631447}})


def test_status_distinguishes_checks_from_artifacts():
    check = row("CHECK")
    full = row(age=1)
    result = run_query(["backup_status"], history=[check, full], latest=full)
    assert "全量备份：成功" in result.markdown and "1.50 GiB" in result.markdown
    assert "保留 7 天" in result.markdown and "未配置定时备份" in result.markdown
    assert str(full.run_id) in result.evidence[0]["snapshot"]["run_ids"]
    assert "未找到实际备份" in run_query(["backup_status"], history=[check]).markdown


def test_scope_and_missing_plan():
    assert run_query(["backup_plan"], denied=True).gap_code == "PROTECTION_SCOPE_EMPTY"
    assert "未配置数据保护计划" in run_query(["backup_plan"], missing=True).markdown


def test_history_and_drill_filter():
    failed = row(status="REJECTED")
    failed.result_json["code"] = "ORACLE_ARCHIVELOG_REQUIRED"
    result = run_query(["backup_failures", "drill_history"], history=[failed, row(), row(age=3)],
                       drills=[row(operation="DRILL")], window=NS(relative_window_seconds=3600))
    assert "ARCHIVELOG" in result.markdown and "恢复演练：成功" in result.markdown
    assert "全量备份：成功" not in result.markdown
    result = run_query(["backup_history"], history=[row(age=3)], window=NS(relative_window_seconds=3600))
    assert "未找到实际备份" in result.markdown
