"""统一助手只读 specialist 的授权、模型与证据合同测试。"""

from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

from loguru import logger

from aiops_agent.application.turn_capabilities import (
    KnowledgeQuestionAdapter,
    MonitoringQueryAdapter,
    RuntimeQueryAdapter,
)
from platform_core.contracts.aiops import AIOpsCapability
from platform_core.identity import uuid7


def _internal(*target_ids, **overrides):
    runtime = {
        "turn_id": str(uuid7()),
        "domain_id": 7,
        "agent_id": str(uuid7()),
        "agent_version_id": str(uuid7()),
        "actor_id": "dba@example.com",
        "question": "MES 数据库连接数为什么升高？",
        "models": {"composer_llm": str(uuid7())},
        "knowledge_policy": {
            "enabled": True,
            "source_kinds": ["MANUAL", "DIAGNOSIS_CASE"],
            "knowledge_base_ids": [str(uuid7())],
            "tag_ids": [],
            "max_security_level": 2,
            "maximum_references": 4,
        },
        "agent_instruction": "回答应简洁",
        "caller_service": "aiops-worker",
        "request_id": "request-1",
        "trace_id": "trace-1",
    }
    runtime.update(overrides)
    return {
        "runtime_context": runtime,
        "execution_targets": [
            {"target_id": str(target_id), "readiness": "READY"}
            for target_id in target_ids
        ],
    }


class TurnCapabilityTest(unittest.IsolatedAsyncioTestCase):
    async def test_knowledge_delegates_frozen_policy_and_identity_to_runtime_child(self):
        knowledge = SimpleNamespace(search=AsyncMock())
        model = SimpleNamespace(generate_structured=AsyncMock())
        prompts = SimpleNamespace(resolve=AsyncMock())
        resolver = AsyncMock()
        evidence = ({"label": "K1", "quote": "已交付证据"},)
        child = SimpleNamespace(answer=AsyncMock(return_value=("有依据回答。[K1]", evidence,
            {"retrieval_conclusion": "EVIDENCE_FOUND", "coverage": {"scope": "COMPLETE"}})))
        internal = _internal(uuid7())
        runtime = internal["runtime_context"]
        result = await KnowledgeQuestionAdapter(knowledge_service=knowledge, structured_model=model,
            prompt_registry=prompts, model_resolver=resolver, caller_service="aiops-worker",
            runtime_child=child).execute(capability=AIOpsCapability.KNOWLEDGE_QA,
                plan=SimpleNamespace(), scope=SimpleNamespace(), internal_scope=internal)
        self.assertTrue(result.supported)
        self.assertEqual("有依据回答。[K1]", result.markdown)
        self.assertEqual(evidence, result.evidence)
        kwargs = child.answer.await_args.kwargs
        self.assertEqual(runtime["turn_id"], str(kwargs["turn_id"]))
        self.assertEqual(runtime["agent_version_id"], str(kwargs["agent_version_id"]))
        self.assertEqual(runtime["agent_id"], str(kwargs["agent_id"]))
        self.assertEqual(2, kwargs["request"].max_security_level)
        self.assertEqual(4, kwargs["request"].max_results)
        self.assertEqual(tuple(runtime["knowledge_policy"]["knowledge_base_ids"]),
            tuple(str(item) for item in kwargs["request"].knowledge_base_ids))
        knowledge.search.assert_not_awaited()
        model.generate_structured.assert_not_awaited()
        prompts.resolve.assert_not_awaited()
        resolver.assert_not_awaited()

    async def test_knowledge_child_failure_does_not_fall_back_to_local_generation(self):
        knowledge = SimpleNamespace(search=AsyncMock())
        model = SimpleNamespace(generate_structured=AsyncMock())
        child = SimpleNamespace(answer=AsyncMock(side_effect=RuntimeError("不应记录的异常详情")))
        internal = _internal(uuid7())
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            result = await KnowledgeQuestionAdapter(knowledge_service=knowledge, structured_model=model,
                prompt_registry=SimpleNamespace(resolve=AsyncMock()), model_resolver=AsyncMock(),
                caller_service="aiops-worker", runtime_child=child).execute(
                    capability=AIOpsCapability.KNOWLEDGE_QA, plan=SimpleNamespace(),
                    scope=SimpleNamespace(), internal_scope=internal)
        finally:
            logger.remove(sink)
        self.assertFalse(result.supported)
        self.assertEqual("OPERATIONS_KNOWLEDGE_UNAVAILABLE", result.gap_code)
        logged = "".join(messages)
        self.assertIn(internal["runtime_context"]["turn_id"], logged)
        self.assertIn("error_type=RuntimeError", logged)
        self.assertIn("error_site=", logged)
        self.assertNotIn("不应记录的异常详情", logged)
        knowledge.search.assert_not_awaited()
        model.generate_structured.assert_not_awaited()

    async def test_knowledge_catalog_lists_topics_without_composer(self):
        asset_id, version_id = uuid7(), uuid7()
        knowledge = SimpleNamespace(search=AsyncMock(return_value={
            "status": "READY",
            "results": [{
                "asset_id": str(asset_id),
                "asset_version_id": str(version_id),
                "asset_kind": "MANUAL",
                "title": "Oracle 运维手册",
                "version": 2,
                "topics": ["连接管理", "备份恢复"],
                "citation_pack": [],
            }],
        }))
        model = SimpleNamespace(generate_structured=AsyncMock())
        plan = SimpleNamespace(steps=(SimpleNamespace(
            capability=AIOpsCapability.KNOWLEDGE_QA,
            parameters={"query_mode": "CATALOG"},
        ),))

        result = await KnowledgeQuestionAdapter(
            knowledge_service=knowledge,
            structured_model=model,
            prompt_registry=SimpleNamespace(resolve=AsyncMock()),
            model_resolver=AsyncMock(),
            caller_service="aiops-worker",
        ).execute(
            capability=AIOpsCapability.KNOWLEDGE_QA,
            plan=plan,
            scope=SimpleNamespace(),
            internal_scope=_internal(
                uuid7(),
                question="列出已发布运维知识",
                models={},
            ),
        )

        self.assertTrue(result.supported)
        self.assertIn("连接管理、备份恢复", result.markdown)
        request = knowledge.search.await_args.kwargs["request"]
        self.assertEqual("CATALOG", request.purpose)
        self.assertEqual(("MANUAL", "DIAGNOSIS_CASE"), request.source_kinds)
        model.generate_structured.assert_not_awaited()

    async def test_alert_query_only_reads_resolved_targets(self):
        targets = (uuid7(), uuid7())
        calls = []

        async def list_situations(**kwargs):
            calls.append(kwargs["target_id"])
            target_id = kwargs["target_id"]
            row = SimpleNamespace(
                situation_id=uuid7(),
                target_id=target_id,
                severity="HIGH",
                title="连接数偏高",
                status="OPEN",
                last_observed_at=datetime.now(UTC),
                model_dump=lambda **_: {
                    "situation_id": str(uuid7()),
                    "target_id": str(target_id),
                },
            )
            return SimpleNamespace(items=(row,))

        result = await RuntimeQueryAdapter(
            runtime_service=SimpleNamespace(list_situations=list_situations)
        ).execute(
            capability=AIOpsCapability.ALERT_QUERY,
            plan=SimpleNamespace(steps=(), time_range=None),
            scope=SimpleNamespace(),
            internal_scope=_internal(*targets),
        )

        self.assertTrue(result.supported)
        self.assertEqual(set(targets), set(calls))
        self.assertEqual({str(item) for item in targets}, {
            item["target_id"] for item in result.evidence
        })

    async def test_monitoring_uses_fixed_profile_view_contract(self):
        target_id = uuid7()
        source_id = uuid7()
        calls = []
        source = SimpleNamespace(source_id=source_id)
        profile = SimpleNamespace(profile_id="oracle-overview", is_default=True)
        instance = SimpleNamespace(
            instance_id=target_id, display_name="MES RAC 1"
        )
        now = datetime.now(UTC)

        async def get_target_view(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                instances=(instance,),
                profile=SimpleNamespace(display_name="Oracle 概览"),
                window=SimpleNamespace(
                    start=now - timedelta(hours=1), end=now
                ),
                panels=(
                    SimpleNamespace(
                        title="会话使用率",
                        summary={"latest": 72.0},
                        quality="GOOD",
                    ),
                ),
                model_dump=lambda **_: {"profile_id": "oracle-overview"},
            )

        service = SimpleNamespace(
            list_sources=lambda **_: _async_value((source,)),
            list_instances=lambda **_: _async_value((instance,)),
            list_target_profiles=lambda **_: _async_value((profile,)),
            get_target_view=get_target_view,
        )
        result = await MonitoringQueryAdapter(
            monitoring_service=service
        ).execute(
            capability=AIOpsCapability.MONITORING_QUERY,
            plan=SimpleNamespace(steps=()),
            scope=SimpleNamespace(),
            internal_scope=_internal(target_id),
        )

        self.assertTrue(result.supported)
        self.assertEqual(target_id, calls[0]["target_id"])
        self.assertEqual("oracle-overview", calls[0]["profile_id"])
        self.assertEqual("1h", calls[0]["window"])
        self.assertEqual("MONITORING", result.evidence[0]["source_kind"])

    async def test_report_case_search_is_repeated_with_each_allowed_target(self):
        targets = (uuid7(), uuid7())
        knowledge = SimpleNamespace(search=AsyncMock(return_value={"status": "READY",
            "retrieval_conclusion": "EVIDENCE_FOUND", "coverage": {"scope": "COMPLETE", "ranking": "GLOBAL"},
            "results": [{"asset_version_id": str(uuid7()), "title": "合成案例",
                "citation_pack": [{"quote": "已交付证据", "locator": {}}]}]}))
        list_reports = AsyncMock(return_value=SimpleNamespace(items=()))

        result = await RuntimeQueryAdapter(
            runtime_service=SimpleNamespace(list_reports=list_reports),
            knowledge_service=knowledge,
            caller_service="aiops-worker",
        ).execute(
            capability=AIOpsCapability.REPORT_CASE_QUERY,
            plan=SimpleNamespace(steps=()),
            scope=SimpleNamespace(),
            internal_scope=_internal(*targets),
        )

        self.assertTrue(result.supported)
        self.assertEqual(set(targets), {
            call["target_id"] for call in (entry.kwargs for entry in knowledge.search.await_args_list)
        })
        self.assertTrue(all(
            call["request"].source_kinds == ("DIAGNOSIS_CASE",)
            for call in (entry.kwargs for entry in knowledge.search.await_args_list)
        ))
        self.assertEqual(
            {"DIAGNOSIS_CASE"},
            {item["source_kind"] for item in result.evidence},
        )
        list_reports.assert_not_awaited()

    async def test_report_case_catalog_lists_case_topics(self):
        target_id = uuid7()
        asset_id, version_id = uuid7(), uuid7()
        knowledge = SimpleNamespace(search=AsyncMock(return_value={
            "status": "READY",
            "results": [{
                "asset_id": str(asset_id),
                "asset_version_id": str(version_id),
                "asset_kind": "DIAGNOSIS_CASE",
                "title": "连接池耗尽案例",
                "authority": "VERIFIED_RESOLUTION",
                "topics": ["连接池", "会话耗尽"],
                "citation_pack": [],
            }],
        }))
        list_reports = AsyncMock()
        plan = SimpleNamespace(steps=(SimpleNamespace(
            capability=AIOpsCapability.REPORT_CASE_QUERY,
            parameters={"query_mode": "CATALOG"},
        ),))

        result = await RuntimeQueryAdapter(
            runtime_service=SimpleNamespace(list_reports=list_reports),
            knowledge_service=knowledge,
            caller_service="aiops-worker",
        ).execute(
            capability=AIOpsCapability.REPORT_CASE_QUERY,
            plan=plan,
            scope=SimpleNamespace(),
            internal_scope=_internal(target_id, question="列出历史诊断案例"),
        )

        self.assertTrue(result.supported)
        self.assertIn("连接池、会话耗尽", result.markdown)
        self.assertEqual("CATALOG", knowledge.search.await_args.kwargs["request"].purpose)
        list_reports.assert_not_awaited()


async def _async_value(value):
    return value


if __name__ == "__main__":
    unittest.main()
