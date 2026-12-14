"""告警继续诊断必须穿透 Agent 绑定与原始数据库两个边界。"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aiops_agent.adapters.model_serving import AIOpsModelError
from aiops_agent.application.agents import AIOpsAgentService
from aiops_agent.application.investigation.errors import TurnPlanningStageError
from aiops_agent.application.investigation.reasoner import _planning_source_evidence
from aiops_agent.application.investigation.service import TurnPlanningService
from aiops_agent.application.turn_planner import TurnPlannerService
from platform_core.identity import uuid7


class _Uow(SimpleNamespace):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


def test_agent_picker_excludes_unbound_disabled_and_monitor_only_agents():
    async def run():
        target_id = uuid7()
        agents = [
            SimpleNamespace(agent_id=uuid7(), current_version_id=uuid7(), status=status)
            for status in ("ACTIVE", "ACTIVE", "ACTIVE", "DRAFT")
        ]
        good, foreign, monitor, _ = agents
        capabilities = {
            agent.current_version_id: ["MONITORING_QUERY"] if agent is monitor else ["ACTIVE_DIAGNOSIS"]
            for agent in agents
        }
        uow = _Uow(
            targets=SimpleNamespace(get_scoped=AsyncMock(return_value=SimpleNamespace(status="ENABLED"))),
            agents=SimpleNamespace(
                list=AsyncMock(return_value=agents),
                version=AsyncMock(side_effect=lambda *, agent_id, agent_version_id: SimpleNamespace(
                    agent_version_id=agent_version_id, capabilities_json=capabilities[agent_version_id],
                )),
                version_capabilities=AsyncMock(side_effect=lambda *, agent_version_id: capabilities[agent_version_id]),
                version_has_target=AsyncMock(side_effect=lambda *, agent_version_id, target_id:
                    agent_version_id != foreign.current_version_id),
            ),
        )
        service = AIOpsAgentService(uow_factory=lambda: uow)
        service._view = AsyncMock(side_effect=lambda _uow, row, _version: {"agent_id": row.agent_id})
        assert await service.list(domain_id=uuid7(), target_id=target_id) == [{"agent_id": good.agent_id}]
        uow.targets.get_scoped.return_value = None
        assert await service.list(domain_id=uuid7(), target_id=target_id) == []
    asyncio.run(run())


def _system(name, target_id):
    return {
        "business_system_id": str(uuid7()), "display_name": name, "system_code": name,
        "environment": "PROD", "relations": [],
        "resources": [{
            "resource_id": str(uuid7()), "system_resource_id": str(uuid7()),
            "resource_code": name + "_db", "display_name": name + "数据库",
            "resource_type_key": "DATABASE", "target_id": target_id, "target_ready": True,
            "database": {"db_type": "ORACLE"}, "attributes": {}, "topology_roles": [],
        }],
    }


@pytest.mark.parametrize("authorized", [True, False])
def test_alert_source_overrides_other_system_and_never_asks_to_pick(authorized):
    async def run():
        source_target, other_target = str(uuid7()), str(uuid7())
        correct, other = _system("ERP", source_target), _system("MES", other_target)
        planner = TurnPlannerService(uow_factory=None)
        model = AsyncMock(side_effect=AssertionError("明确的告警入口不应再次推断目标"))
        planner._structured_model = SimpleNamespace(generate_structured=model)
        context = {
            "turn_id": str(uuid7()), "plan_revision": 1, "policy_snapshot_hash": "e" * 64,
            "first_turn": True, "capabilities": ["ACTIVE_DIAGNOSIS"],
            "question": "继续核验状态差异", "systems": [other, correct] if authorized else [other],
            "context_hint": {"business_system_id": other["business_system_id"]},
            "source_scope": {"target_id": source_target, "alert": True,
                             "preferred_system_ids": [correct["business_system_id"]]},
        }
        plan, _ = await planner._plan(context)
        assert plan.requires_active_diagnosis
        scope, internal, clarification = planner._resolve_scope(context, plan)
        assert clarification is None
        if authorized:
            assert scope.status == "RESOLVED" and scope.scope_type == "RESOURCE"
            assert [item["target_id"] for item in internal["execution_targets"]] == [source_target]
        else:
            assert scope.status == "DENIED"
            assert not internal["execution_targets"]
        model.assert_not_awaited()
    asyncio.run(run())


def test_exhausted_planning_budget_is_not_retried_or_exposed_as_internal_error():
    error = TurnPlanningStageError(AIOpsModelError("MODEL_DEADLINE_EXCEEDED"))
    assert not error.retryable
    assert error.code == "AIOPS_INVESTIGATION_PLAN_TIMEOUT"
    assert "调查计划超时" in TurnPlanningService._terminal_failure_summary(error.code)


def test_stored_alert_run_without_matching_situation_target_cannot_select_another_database():
    async def run():
        target_id = uuid7()
        situation_id = uuid7()
        run = SimpleNamespace(target_id=target_id, situation_id=situation_id, plan_snapshot_json={})
        uow = _Uow(
            runs=SimpleNamespace(get_run_scoped=AsyncMock(return_value=run)),
            situations=SimpleNamespace(
                get_situation_scoped=AsyncMock(return_value=SimpleNamespace(target_id=uuid7())),
            ),
        )
        conversation = SimpleNamespace(source_type="RUN", source_run_id=uuid7(), context_hint_json=None)
        assert (await TurnPlannerService._source_scope(uow, uuid7(), conversation))["target_id"] is None
        uow.situations.get_situation_scoped.return_value.target_id = target_id
        assert (await TurnPlannerService._source_scope(uow, uuid7(), conversation))["target_id"] == str(target_id)
    asyncio.run(run())


def test_alert_planner_receives_bounded_index_without_discarding_original_evidence():
    source = {
        "source_run_id": str(uuid7()), "source_situation_id": str(uuid7()),
        "situation_context": {"title": "数据库告警", "status": "OPEN"},
        "payload": {"status": "COMPLETED", "evidence": [
            {"evidence_ref": "old-evidence", "tool_id": "db.instance.identity", "rows": ["detail"] * 4000},
        ], "blocks": [{"block_type": "MARKDOWN", "payload": {"markdown": "状态差异" * 800}}]},
    }
    compact = _planning_source_evidence(source)
    assert compact["situation_context"] == source["situation_context"]
    assert compact["payload"]["evidence"] == [{"evidence_ref": "old-evidence", "tool_id": "db.instance.identity"}]
    assert len(compact["payload"]["blocks"][0]["summary"]) == 900
    assert len(source["payload"]["evidence"][0]["rows"]) == 4000
