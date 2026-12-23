"""自然语言功能路由不得把模型猜测当作用户明确选择。"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aiops_agent.application.conversation_starters import ConversationStarterCatalog
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.application.turn_planner import TurnPlannerService
from platform_core.contracts.aiops import AIOpsCapability, ScopeType, TurnPlanStepV1, TurnPlanV1
from platform_core.identity import uuid7


class _Prompt:
    content = "test"

    def ref(self):
        return {"prompt_id": "test", "prompt_version": "1.0.0", "prompt_sha256": "0" * 64}


class _Model:
    def __init__(self, capability_id, parameters):
        self.capability_id = capability_id
        self.parameters = parameters
        self.calls = []

    async def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        payload = kwargs["input_payload"]
        receipt = SimpleNamespace(model_dump=lambda **_: {"purpose": kwargs["purpose"]})
        if kwargs["purpose"] == "aiops_capability_resolver":
            return SimpleNamespace(output={"status": "MATCHED", "capability_id": self.capability_id,
                                           "parameters": self.parameters, "confidence": 0.99, "reason": "test"},
                                   receipt=receipt)
        return SimpleNamespace(output=TurnPlanV1(
            turn_id=payload["turn_id"], revision_no=payload["revision_no"],
            requested_capabilities=(AIOpsCapability.ACTIVE_DIAGNOSIS,), requires_active_diagnosis=True,
            steps=(TurnPlanStepV1(step_id="s1", capability=AIOpsCapability.ACTIVE_DIAGNOSIS,
                                  objective="继续只读诊断", scope_type=ScopeType.RESOURCE),),
            policy_snapshot_hash=payload["policy_snapshot_hash"],
        ), receipt=receipt)


def _system(name, db_type):
    return {"business_system_id": str(uuid7()), "system_code": name, "display_name": name,
            "environment": "PROD", "resources": [{"resource_id": str(uuid7()), "resource_code": name + "_db",
                "display_name": name + "_db", "resource_type_key": "DATABASE", "topology_roles": [],
                "attributes": {}, "database": {"db_type": db_type}}]}


def _context(systems, *, question="继续深入分析上一轮 SQL", hint=None):
    return {"turn_id": str(uuid7()), "tenant_id": str(uuid7()), "planner_model_id": str(uuid7()),
            "plan_revision": 1, "policy_snapshot_hash": "a" * 64, "question": question,
            "capabilities": ["ACTIVE_DIAGNOSIS"], "systems": systems, "context_hint": hint or {},
            "recent_conversation_context": [], "conversation_starter": {}}


def _planner(model):
    return TurnPlannerService(uow_factory=None, structured_model=model,
                              prompt_registry=SimpleNamespace(resolve=AsyncMock(return_value=_Prompt())),
                              model_resolver=AsyncMock(return_value={"technical_name": "test"}))


def test_compound_awr_request_preserves_analysis_and_uses_turn_reference_time():
    ctx = _context([_system("ERP", "ORACLE")],
        question="生成今天8点到9点的awr报告，然后和昨天同期对比并分析")
    ctx["reference_time"] = "2026-11-10T01:55:40+00:00"
    class Model(_Model):
        async def generate_structured(self, **kwargs):
            value = await super().generate_structured(**kwargs)
            value.output["include_analysis"] = True
            return value
    model = Model("oracle.report.awr-diff", {
        "first_begin_time": "2026-11-09T08:00:00+08:00", "first_end_time": "2026-11-09T09:00:00+08:00",
        "second_begin_time": "2026-11-08T08:00:00+08:00", "second_end_time": "2026-11-08T09:00:00+08:00",
    })
    asyncio.run(_planner(model)._plan(ctx))
    frozen = ctx["conversation_starter"]
    assert frozen["include_analysis"] is True
    assert frozen["parameters"]["first_begin_time"] == "2026-11-09T08:00:00+08:00"
    assert frozen["parameters"]["second_begin_time"] == "2026-11-10T08:00:00+08:00"
    assert model.calls[0]["input_payload"]["reference_time"] == ctx["reference_time"]


@pytest.mark.parametrize("db_type", ["POSTGRESQL", "MYSQL"])
def test_wrong_database_capability_falls_back_and_never_executes_oracle_entry(db_type):
    context = _context([_system("MES", db_type), _system("ERP", "ORACLE")])
    model = _Model("database.sql.performance", {"sql_id": "1285382359565720997"})
    plan, _ = asyncio.run(_planner(model)._plan(context))
    assert plan.requires_active_diagnosis
    assert [call["purpose"] for call in model.calls] == ["aiops_capability_resolver", "aiops_turn_router"]
    assert model.calls[1]["input_payload"]["question"] == context["question"]
    assert "database.sql.performance" in {item["capability_id"] for item in model.calls[0]["input_payload"]["eligible_capabilities"]}
    assert not context["conversation_starter"]


def test_invalid_model_parameters_fall_back_but_explicit_ui_remains_strict():
    context = _context([_system("OracleDB", "ORACLE")])
    model = _Model("database.sql.performance", {"sql_id": "1285382359565720997"})
    plan, _ = asyncio.run(_planner(model)._plan(context))
    assert plan.requires_active_diagnosis and len(model.calls) == 2
    target = SimpleNamespace(db_type="ORACLE", status="ENABLED", readonly_connection_enabled=True,
                             connectivity_status="CONNECTED")
    catalog = ConversationStarterCatalog()
    selection = SimpleNamespace(starter_id="database.sql.performance", catalog_version=catalog.version,
                                parameters={"sql_id": "1285382359565720997"})
    with pytest.raises(AIOpsApplicationError) as caught:
        catalog.freeze(selection=selection, target=target, capabilities={"ACTIVE_DIAGNOSIS"})
    assert caught.value.code == "OPS_VALIDATION_FAILED"


def test_valid_oracle_and_cross_database_top_sql_keep_deterministic_entry():
    oracle = _context([_system("OracleDB", "ORACLE")])
    model = _Model("database.sql.performance", {"sql_id": "6tjx7su0q5ttj"})
    plan, receipt = asyncio.run(_planner(model)._plan(oracle))
    assert plan.requires_active_diagnosis and len(model.calls) == 1
    assert oracle["conversation_starter"]["starter_id"] == "database.sql.performance"
    assert receipt.starter_id == "database.sql.performance"
    mixed = _context([_system("MES", "POSTGRESQL"), _system("ERP", "MYSQL")])
    model = _Model("database.sql.top-current", {"limit": 10})
    asyncio.run(_planner(model)._plan(mixed))
    assert mixed["conversation_starter"]["starter_id"] == "database.sql.top-current"
    assert len(model.calls) == 1


def test_resolver_candidates_follow_explicit_system_before_trusted_hint():
    pg = _system("MES", "POSTGRESQL")
    oracle = _system("ERP", "ORACLE")
    context = _context([pg, oracle], question="检查 MES 数据库", hint={"business_system_id": oracle["business_system_id"]})
    model = _Model("database.sql.top-current", {"limit": 10})
    asyncio.run(_planner(model)._plan(context))
    ids = {item["capability_id"] for item in model.calls[0]["input_payload"]["eligible_capabilities"]}
    assert "database.sql.performance" in ids


def test_resolver_candidates_follow_trusted_postgresql_context_for_followup():
    pg = _system("MES", "POSTGRESQL")
    oracle = _system("ERP", "ORACLE")
    question = "继续深入分析 SQL 1285382359565720997，沿用上一轮数据库资源和证据。"
    context = _context([pg, oracle], question=question, hint={"business_system_id": pg["business_system_id"]})
    model = _Model("database.sql.performance", {"sql_id": "1285382359565720997"})
    asyncio.run(_planner(model)._plan(context))
    ids = {item["capability_id"] for item in model.calls[0]["input_payload"]["eligible_capabilities"]}
    assert "database.sql.performance" in ids
    assert model.calls[1]["input_payload"]["question"] == question


class _MonitoringFallbackModel(_Model):
    def __init__(self, *, kinds=("top_sql",), parameters=None, time_range=None, extra_step=False,
                 capability=AIOpsCapability.MONITORING_QUERY, output_mode="TABLE"):
        super().__init__(None, {})
        self.kinds = kinds
        self.step_parameters = parameters or {}
        self.time_range = time_range
        self.extra_step = extra_step
        self.capability = capability
        self.output_mode = output_mode

    async def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        purpose = kwargs["purpose"]
        receipt = SimpleNamespace(model_dump=lambda **_: {"purpose": purpose})
        if purpose == "aiops_capability_resolver":
            return SimpleNamespace(
                output={"status": "NO_MATCH", "confidence": 0.9, "reason": "test fallback"},
                receipt=receipt,
            )
        payload = kwargs["input_payload"]
        step = TurnPlanStepV1(
            step_id="s1", capability=self.capability,
            objective="查询所需证据", scope_type=ScopeType.SYSTEM,
            requested_evidence_kinds=self.kinds, parameters=self.step_parameters,
        )
        steps = (step,)
        if self.extra_step:
            steps += (step.model_copy(update={"step_id": "s2", "requested_evidence_kinds": ("overview",)}),)
        return SimpleNamespace(
            output=TurnPlanV1(
                turn_id=payload["turn_id"], revision_no=payload["revision_no"],
                requested_capabilities=(self.capability,),
                steps=steps, time_range=self.time_range, output_mode=self.output_mode,
                requires_active_diagnosis=self.capability == AIOpsCapability.ACTIVE_DIAGNOSIS,
                budget={"max_diagnosis_runs": int(self.capability == AIOpsCapability.ACTIVE_DIAGNOSIS), "max_delegations": len(steps),
                        "max_parallel_delegations": 1, "max_live_queries": 1, "timeout_seconds": 60},
                requested_facts=(payload["question"],),
                policy_snapshot_hash=payload["policy_snapshot_hash"],
            ),
            receipt=receipt,
        )


def _monitoring_context(db_type="ORACLE", *, question="列出ERP系统的TOP SQL"):
    erp = _system("ERP", db_type)
    erp["resources"].append({
        "resource_id": str(uuid7()), "resource_code": "aiops-db-host-88",
        "display_name": "aiops-db-host-88", "resource_type_key": "VIRTUAL_MACHINE",
    })
    context = _context([erp], question=question)
    context["capabilities"].append("MONITORING_QUERY")
    context["reference_time"] = "2026-12-14T05:40:35+00:00"
    return context


def test_monitoring_fallback_routes_structured_top_sql_to_database_starter():
    context = _monitoring_context()
    model = _MonitoringFallbackModel()
    plan, receipt = asyncio.run(_planner(model)._plan(context))
    assert plan.requested_capabilities == (AIOpsCapability.ACTIVE_DIAGNOSIS,)
    assert plan.requires_active_diagnosis
    assert plan.steps[0].requested_evidence_kinds == ("top_sql",)
    assert plan.output_mode == "TABLE"
    assert plan.budget.model_dump() == {
        "max_diagnosis_runs": 1, "max_delegations": 1, "max_parallel_delegations": 1,
        "max_live_queries": 1, "timeout_seconds": 60,
    }
    assert context["conversation_starter"]["starter_id"] == "database.sql.top-current"
    assert context["conversation_starter"]["parameters"] == {
        "window": "15m", "limit": 10, "rank_metric": "TOTAL_DURATION", "sort_direction": "DESC",
    }
    audit = receipt.model_dump(mode="json")
    assert audit["resolution_receipt"]["purpose"] == "aiops_capability_resolver"
    assert audit["fallback_router_receipt"]["purpose"] == "aiops_turn_router"
    routes = model.calls[1]["input_payload"]["specialized_evidence_routes"]["routes"]
    assert "top_sql" in routes[0]["evidence_kinds"]


@pytest.mark.parametrize(("time_range", "begin_time", "end_time"), [
    ({"relative_window_seconds": 1800}, "2026-12-14T05:10:35+00:00", "2026-12-14T05:40:35+00:00"),
    ({"start_at": "2026-12-13T04:05:00Z", "end_at": "2026-12-13T04:15:00Z"},
     "2026-12-13T04:05:00+00:00", "2026-12-13T04:15:00+00:00"),
])
def test_specialized_fallback_preserves_time_filters_and_order(time_range, begin_time, end_time):
    context = _monitoring_context(question="查看 ERP 的数据库语句耗时排行")
    model = _MonitoringFallbackModel(
        kinds=("TOP_SQL_LIST",), time_range=time_range,
        parameters={"limit": 7, "min_executions": 2, "rank_metric": "CPU_TIME", "sort_direction": "ASC"},
    )
    asyncio.run(_planner(model)._plan(context))
    assert context["conversation_starter"]["parameters"] == {
        "limit": 7, "min_executions": 2, "rank_metric": "CPU_TIME", "sort_direction": "ASC",
        "window": "custom", "begin_time": begin_time, "end_time": end_time,
    }


@pytest.mark.parametrize(("db_type", "active", "model", "message"), [
    ("ORACLE", False, _MonitoringFallbackModel(), "未授权"),
    ("SQLSERVER", True, _MonitoringFallbackModel(), "不支持"),
    ("ORACLE", True, _MonitoringFallbackModel(kinds=("top_sql", "overview")), "分开提问"),
    ("ORACLE", True, _MonitoringFallbackModel(extra_step=True), "分开提问"),
    ("ORACLE", True, _MonitoringFallbackModel(parameters={"limit": 51}), "超出允许范围"),
    ("ORACLE", True, _MonitoringFallbackModel(
        parameters={"window": "15m"}, time_range={"relative_window_seconds": 1800}), "不一致"),
])
def test_specialized_fallback_rejects_unauthorized_or_unrepresentable_plans(db_type, active, model, message):
    context = _monitoring_context(db_type)
    if not active:
        context["capabilities"].remove("ACTIVE_DIAGNOSIS")
    with pytest.raises(AIOpsApplicationError, match=message) as caught:
        asyncio.run(_planner(model)._plan(context))
    assert caught.value.code == "OPS_VALIDATION_FAILED"
    assert not context["conversation_starter"]


def test_regular_monitoring_plan_is_not_redirected():
    context = _monitoring_context(question="查看 ERP 监控现状")
    model = _MonitoringFallbackModel(kinds=("overview",))
    plan, receipt = asyncio.run(_planner(model)._plan(context))
    assert plan.requested_capabilities == (AIOpsCapability.MONITORING_QUERY,)
    assert not context["conversation_starter"]
    assert receipt.model_dump(mode="json") == {"purpose": "aiops_turn_router"}


def test_generic_diagnosis_table_uses_the_same_specialized_list_route():
    context = _monitoring_context()
    model = _MonitoringFallbackModel(
        capability=AIOpsCapability.ACTIVE_DIAGNOSIS, kinds=("top_sql", "top_sql_list"),
        parameters={"window": "15m", "limit": 10, "rank_metric": "TOTAL_DURATION"},
    )
    plan, receipt = asyncio.run(_planner(model)._plan(context))
    assert plan.requires_active_diagnosis
    assert receipt.starter_id == context["conversation_starter"]["starter_id"] == "database.sql.top-current"


@pytest.mark.parametrize(("output_mode", "extra_step"), [("SUMMARY", False), ("TABLE", True)])
def test_generic_diagnosis_analysis_is_not_replaced_with_listing(output_mode, extra_step):
    context = _monitoring_context()
    model = _MonitoringFallbackModel(
        capability=AIOpsCapability.ACTIVE_DIAGNOSIS, output_mode=output_mode, extra_step=extra_step,
    )
    plan, receipt = asyncio.run(_planner(model)._plan(context))
    assert plan.requires_active_diagnosis
    assert not context["conversation_starter"]
    assert receipt.model_dump(mode="json") == {"purpose": "aiops_turn_router"}
