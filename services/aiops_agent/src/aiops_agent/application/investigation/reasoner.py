"""先理解用户材料，再形成任务框架和调查计划。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from aiops_agent.orchestration.diagnosis import (
    TURN_PROMPT_IDS,
    AIOpsPromptRegistry,
)
from aiops_agent.ports.model import AIOpsModelPort, StructuredModelResult
from aiops_agent.application.diagnosis.sql_diagnosis import build_sql_evidence_bundle
from aiops_agent.contracts.turn_answer import TurnEvidenceFact
from aiops_agent.domain.evidence.physical_identity import physical_identity_model_context
from platform_core.contracts.aiops import InvestigationPlanningOutput
from platform_core.contracts.aiops import CompactPlanningOutput


MODEL_GENERATED_PLAN_ACTION_LIMIT = 12


def _planning_source_evidence(source: dict[str, Any] | None) -> dict[str, Any] | None:
    """告警接续仅把上一轮证据索引送入规划，完整证据仍保留给取证评估和回答。"""
    if not source or not source.get("situation_context") or not source.get("source_run_id"):
        return source
    raw = source.get("payload")
    if not isinstance(raw, dict):
        return source

    def records(value, limit):
        return value[:limit] if isinstance(value, (list, tuple)) else ()

    def fields(items, names, count):
        return [
            {key: (item[key][:600] if isinstance(item[key], str) else item[key])
             for key in names if key in item and isinstance(item[key], (str, bool, int, float))}
            for item in records(items, count) if isinstance(item, dict)
        ]

    return {
        **source,
        "payload": {
            "status": raw.get("status"),
            "sufficiency_status": raw.get("sufficiency_status"),
            "summary": str(raw.get("summary") or raw.get("executive_summary") or "")[:1200],
            "evidence": fields(raw.get("evidence") or raw.get("facts"),
                               ("evidence_ref", "tool_id", "title", "captured_at", "summary"), 12),
            "evidence_gaps": fields(raw.get("evidence_gaps"), ("code", "detail", "source_id"), 8),
            "blocks": [
                {"block_type": item.get("block_type"),
                 "summary": str(item["payload"].get("summary") or item["payload"].get("markdown") or item["payload"].get("text") or "")[:900]}
                for item in records(raw.get("blocks"), 5)
                if isinstance(item, dict) and isinstance(item.get("payload"), dict)
            ],
        },
        "planning_view": "上一轮告警诊断的证据索引；请针对当前数据库核验差异，历史结论不代表当前状态。",
    }


class InvestigationPlanValidationError(ValueError):
    """模型计划引用未知或越界能力。"""

    code = "AIOPS_INVESTIGATION_PLAN_INVALID"


class InvestigationReasoner:
    """使用结构化模型完成材料理解、任务建模和首轮调查规划。"""

    def __init__(
        self,
        model: AIOpsModelPort,
        prompts: AIOpsPromptRegistry,
    ) -> None:
        self._model = model
        self._prompts = prompts

    async def freeze_prompts(
        self,
        frozen_prompts: dict[str, dict[str, str]] | None = None,
    ) -> dict[str, dict[str, str]]:
        """冻结本 Turn 使用的全部数据库 Prompt 版本。"""
        return await self._prompts.snapshot(
            TURN_PROMPT_IDS,
            frozen_prompts=frozen_prompts,
        )

    async def plan_compact(
        self,
        *,
        question: str,
        conversation_context: tuple[str, ...],
        target_context: dict[str, Any],
        prompt_snapshot: dict[str, dict[str, str]],
        tool_cards: tuple[dict[str, Any], ...],
        available_playbooks: tuple[dict[str, Any], ...],
        model_snapshot: dict[str, Any],
        deadline: datetime | None,
        idempotency_key: str,
    ) -> StructuredModelResult:
        """用精简契约完成明确只读查询，或筛选完整规划上下文。"""
        prompt = await self._prompts.resolve(
            "compact_planner",
            frozen_prompts=prompt_snapshot,
        )
        result = await self._model.generate_structured(
            purpose="aiops.compact-planning",
            output_model=CompactPlanningOutput,
            model_snapshot=model_snapshot,
            prompt_ref={**prompt.ref(), "content": prompt.content},
            input_payload={
                "question": question,
                "recent_context": list(conversation_context[-8:]),
                "target_context": dict(target_context),
                "available_tools": list(tool_cards),
                "available_playbooks": list(available_playbooks),
            },
            deadline=deadline,
            idempotency_key=idempotency_key,
        )
        output = CompactPlanningOutput.model_validate(result.output)
        known_tools = {str(item["tool_id"]) for item in tool_cards}
        known_playbooks = {
            str(item["playbook_id"])
            for item in available_playbooks
        }
        referenced_tools = set(output.selected_tool_ids) | {
            action.tool_id for action in output.actions
        }
        unknown_tools = referenced_tools - known_tools
        unknown_playbooks = (
            set(output.selected_playbook_ids) - known_playbooks
        )
        if unknown_tools:
            raise InvestigationPlanValidationError(
                "精简规划引用了未注册工具："
                f"{', '.join(sorted(unknown_tools))}"
            )
        if unknown_playbooks:
            raise InvestigationPlanValidationError(
                "精简规划引用了未注册 Playbook："
                f"{', '.join(sorted(unknown_playbooks))}"
            )
        return StructuredModelResult(output=output, receipt=result.receipt)

    async def plan(
        self,
        *,
        content: tuple[dict[str, Any], ...],
        conversation_context: tuple[str, ...],
        target_context: dict[str, Any],
        prompt_snapshot: dict[str, dict[str, str]],
        available_tools: tuple[dict[str, Any], ...],
        available_playbooks: tuple[dict[str, Any], ...],
        model_snapshot: dict[str, Any],
        deadline: datetime | None,
        idempotency_key: str,
        source_run_evidence: dict[str, Any] | None = None,
    ) -> StructuredModelResult:
        prompt = await self._prompts.resolve(
            "investigation_planner",
            frozen_prompts=prompt_snapshot,
        )
        result = await self._model.generate_structured(
            purpose="aiops.investigation-plan",
            output_model=InvestigationPlanningOutput,
            model_snapshot=model_snapshot,
            prompt_ref={**prompt.ref(), "content": prompt.content},
            input_payload={
                "content": list(content),
                "recent_context": list(conversation_context[-8:]),
                "target_context": dict(target_context),
                "source_run_evidence": _planning_source_evidence(source_run_evidence),
                "planning_constraints": {
                    "max_actions": MODEL_GENERATED_PLAN_ACTION_LIMIT,
                },
                "available_tools": list(available_tools),
                "available_playbooks": list(available_playbooks),
            },
            deadline=deadline,
            idempotency_key=idempotency_key,
        )
        output = InvestigationPlanningOutput.model_validate(result.output)
        try:
            validate_model_plan_action_limit(output, planning_kind="调查规划")
        except InvestigationPlanValidationError as exc:
            return await self.repair_policy_invalid_plan(
                content=content,
                conversation_context=conversation_context,
                target_context=target_context,
                prompt_snapshot=prompt_snapshot,
                source_run_evidence=source_run_evidence,
                invalid_output=output,
                validation_error=str(exc),
                available_tools=available_tools,
                available_playbooks=available_playbooks,
                model_snapshot=model_snapshot,
                deadline=deadline,
                idempotency_key=f"{idempotency_key}:action-limit-repair",
            )
        known_tools = {str(item["tool_id"]) for item in available_tools}
        unknown = tuple(
            action.tool_id
            for action in output.plan.actions
            if action.tool_id not in known_tools
        )
        if unknown:
            raise InvestigationPlanValidationError(
                f"调查计划引用了未注册工具：{', '.join(unknown)}"
            )
        return StructuredModelResult(output=output, receipt=result.receipt)

    async def repair_policy_invalid_plan(
        self,
        *,
        content: tuple[dict[str, Any], ...],
        conversation_context: tuple[str, ...],
        target_context: dict[str, Any],
        prompt_snapshot: dict[str, dict[str, str]],
        source_run_evidence: dict[str, Any] | None,
        invalid_output: InvestigationPlanningOutput,
        validation_error: str,
        available_tools: tuple[dict[str, Any], ...],
        available_playbooks: tuple[dict[str, Any], ...],
        model_snapshot: dict[str, Any],
        deadline: datetime | None,
        idempotency_key: str,
    ) -> StructuredModelResult:
        """携带确定性策略反馈，修正尚未执行的调查计划。"""
        prompt = await self._prompts.resolve(
            "investigation_policy_repair",
            frozen_prompts=prompt_snapshot,
        )
        result = await self._model.generate_structured(
            purpose="aiops.investigation-policy-repair",
            output_model=InvestigationPlanningOutput,
            model_snapshot=model_snapshot,
            prompt_ref={**prompt.ref(), "content": prompt.content},
            input_payload={
                "content": list(content),
                "recent_context": list(conversation_context[-8:]),
                "target_context": dict(target_context),
                "source_run_evidence": _planning_source_evidence(source_run_evidence),
                "validation_error": validation_error,
                "rejected_output": invalid_output.model_dump(mode="json"),
                "planning_constraints": {
                    "max_actions": MODEL_GENERATED_PLAN_ACTION_LIMIT,
                },
                "available_tools": list(available_tools),
                "available_playbooks": list(available_playbooks),
            },
            deadline=deadline,
            idempotency_key=idempotency_key,
        )
        proposed = InvestigationPlanningOutput.model_validate(result.output)
        validate_model_plan_action_limit(
            proposed,
            planning_kind="策略修正规划",
        )
        # 策略修正模型只负责提出替换动作。输入理解、任务框架、Playbook 和
        # Plan 元数据全部由服务端沿用原计划，避免模型无意改写不可变字段后
        # 把本可恢复的参数错误升级为整轮失败。
        output = invalid_output.model_copy(
            update={
                "plan": invalid_output.plan.model_copy(
                    update={"actions": proposed.plan.actions}
                )
            }
        )
        known_tools = {str(item["tool_id"]) for item in available_tools}
        unknown = tuple(
            action.tool_id
            for action in output.plan.actions
            if action.tool_id not in known_tools
        )
        if unknown:
            raise InvestigationPlanValidationError(
                f"策略修正规划引用了未注册工具：{', '.join(unknown)}"
            )
        return StructuredModelResult(output=output, receipt=result.receipt)

    async def replan(
        self,
        *,
        content: tuple[dict[str, Any], ...],
        conversation_context: tuple[str, ...],
        target_context: dict[str, Any],
        prompt_snapshot: dict[str, dict[str, str]],
        source_run_evidence: dict[str, Any] | None,
        task_frame: dict[str, Any],
        prior_plan: dict[str, Any],
        assessment: dict[str, Any],
        available_tools: tuple[dict[str, Any], ...],
        available_playbooks: tuple[dict[str, Any], ...],
        model_snapshot: dict[str, Any],
        deadline: datetime | None,
        idempotency_key: str,
        revision_no: int,
    ) -> StructuredModelResult:
        """根据真实Evidence Assessment生成下一轮最小调查计划。"""
        prompt = await self._prompts.resolve(
            "investigation_replanner",
            frozen_prompts=prompt_snapshot,
        )
        evidence = tuple(TurnEvidenceFact.model_validate(item) for item in assessment.get("evidence", ()))
        sql_bundle = build_sql_evidence_bundle(
            task_frame=task_frame,
            database_type=str(target_context.get("database_type") or target_context.get("db_type") or "").upper(),
            evidence=evidence,
        )
        # SQL Bundle 已保留原行号、字段、来源、截断及口径；不要把同批大表再发送一份。
        model_assessment = ({**{key: value for key, value in assessment.items() if key != "evidence"},
                             "evidence_location": "sql_evidence_bundle.observations"}
                            if sql_bundle is not None else assessment)
        result = await self._model.generate_structured(
            purpose="aiops.investigation-replan",
            output_model=InvestigationPlanningOutput,
            model_snapshot=model_snapshot,
            prompt_ref={**prompt.ref(), "content": prompt.content},
            input_payload={
                "content": list(content),
                "recent_context": list(conversation_context[-8:]),
                "target_context": dict(target_context),
                "source_run_evidence": source_run_evidence,
                "task_frame": task_frame,
                "prior_plan": prior_plan,
                "assessment": model_assessment,
                **physical_identity_model_context(evidence),
                "sql_evidence_bundle": sql_bundle,
                "available_tools": list(available_tools),
                "available_playbooks": list(available_playbooks),
                "planning_constraints": {
                    "max_actions": MODEL_GENERATED_PLAN_ACTION_LIMIT,
                },
                "required_revision_no": revision_no,
            },
            deadline=deadline,
            idempotency_key=idempotency_key,
        )
        output = InvestigationPlanningOutput.model_validate(result.output)
        validate_model_plan_action_limit(output, planning_kind="重规划")
        if output.plan.revision_no != revision_no:
            raise InvestigationPlanValidationError(
                f"重规划版本必须为 {revision_no}"
            )
        known_tools = {str(item["tool_id"]) for item in available_tools}
        unknown = tuple(
            action.tool_id
            for action in output.plan.actions
            if action.tool_id not in known_tools
        )
        if unknown:
            raise InvestigationPlanValidationError(
                f"重规划引用了未注册工具：{', '.join(unknown)}"
            )
        prior_calls = {
            (
                str(action.get("tool_id")),
                canonical_input(dict(action.get("input") or {})),
                action.get("sampling") is not None,
                action.get("observation_schedule") is not None,
                action.get("pagination") is not None,
            )
            for action in prior_plan.get("actions", ())
        }
        repeated = tuple(
            action.action_id
            for action in output.plan.actions
            if (action.tool_id, canonical_input(dict(action.input)), action.sampling is not None, action.observation_schedule is not None, action.pagination is not None)
            in prior_calls
        )
        if repeated:
            raise InvestigationPlanValidationError(
                "重规划不得原样重复已执行动作："
                + ", ".join(repeated)
            )
        return StructuredModelResult(output=output, receipt=result.receipt)


def validate_model_plan_action_limit(
    output: InvestigationPlanningOutput,
    *,
    planning_kind: str,
) -> None:
    """限制模型单轮动作数量，固定模板巡检不受该边界影响。"""
    action_count = len(output.plan.actions)
    if action_count <= MODEL_GENERATED_PLAN_ACTION_LIMIT:
        return
    raise InvestigationPlanValidationError(
        f"{planning_kind}最多允许生成 "
        f"{MODEL_GENERATED_PLAN_ACTION_LIMIT} 个调查动作，实际为 {action_count} 个"
    )


def canonical_input(value: dict[str, Any]) -> str:
    """稳定比较Tool输入，避免无进展重复调用。"""
    import json

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
