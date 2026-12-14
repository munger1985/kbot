"""Turn 证据充分性判断与自然回答组合 Handler。"""

from __future__ import annotations

from aiops_agent.domain.evidence.physical_identity import physical_identity_model_context
from aiops_agent.domain.operations.model_budget import work_deadline
from aiops_agent.config import AIOpsDiagnosisConfig
from aiops_agent.application.diagnosis.model_evidence import (
    HTML_REPORT_TOOLS as _HTML_REPORT_TOOLS,
    evidence_model_payload,
    compact_native_values,
)
from aiops_agent.application.diagnosis.storage_scope import (
    STORAGE_ANALYSIS_POLICY, storage_metric_scope, storage_trend_ready, supporting_storage_gap,
)
from aiops_agent.application.diagnosis.number_presentation import NUMBER_PRESENTATION_POLICY, monitoring_display_values
from aiops_agent.application.target_identity import target_answer_presentation
from aiops_agent.application.top_sql_collection import collection_failure_reason, collection_runtime_note

import hashlib
import asyncio
import json
import re
import time
from decimal import Decimal
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger
from pydantic import ValidationError

from aiops_agent.adapters.model_serving import AIOpsModelError
from aiops_agent.contracts.change import ProposalOutcome
from aiops_agent.application.changes.proposal_snapshot import (
    proposal_summary_payload,
)
from aiops_agent.contracts.evidence import LogEvidenceSet, ObservationSet
from aiops_agent.application.diagnosis.event_evidence import source_event_fact
from aiops_agent.domain.evidence.source_history import CATALOG_COLUMNS, metric_catalog_rows, NATIVE_COLUMNS, native_history_rows, native_history_warnings, log_pagination_warnings
from aiops_agent.workers.attachment_handlers import AttachmentEvidenceSet
from aiops_agent.contracts.tool_execution import (
    DbaToolResult,
    is_turn_evidence_outcome,
)
from aiops_agent.application.diagnosis import (
    compile_findings,
    decide_capacity_actions,
    has_capacity_placement_evidence,
    is_automatic_entry,
    is_diagnosis_turn,
    summarize_awr_facts,
)
from aiops_agent.application.display_dictionary import (
    dictionary_for_payload,
    display_field_name,
    display_name,
    display_text,
)
from aiops_agent.application.native_reports import awr_snapshot_binding_gap, complete_report_fact, native_report_spec
from aiops_agent.application.investigation.projection import direct_list_result_kind
from aiops_agent.application.diagnosis.sql_evidence_answer import build_sql_evidence_answer, rebind_prior_sql_facts
from aiops_agent.application.diagnosis.sql_diagnosis import build_sql_evidence_bundle, exact_wire, validate_sql_diagnosis
from aiops_agent.application.diagnosis.sql_review import generate_sql_review, reusable_checkpoint
from aiops_agent.application.sql_selection import selection_ref
from aiops_agent.application.diagnosis.sql_plans import sql_plan_upload_fact, controlled_estimate_fact
from aiops_agent.application.diagnosis.evidence_projection import database_evidence_fact, top_sql_window_evidence_fact
from aiops_agent.contracts.sql_diagnosis import SqlDiagnosisDraft, SqlDiagnosticCheckpoint
from aiops_agent.contracts.investigation import DiagnosisStreamResponse
from aiops_agent.application.diagnosis.investigation_record import (
    freeze_investigation, render_investigation, sql_investigation_draft,
)
from aiops_agent.application.diagnosis.provenance import monitoring_provenance, native_metric_provenance
from aiops_agent.application.exacheck_report import (
    EXACHECK_FACT_COLUMNS,
    EXACHECK_FACT_TOOL_ID,
    EXACHECK_REPORT_KIND,
)
from aiops_agent.application.implementation import (
    compile_implementation_runbook,
)
from aiops_agent.application.implementation.artifacts import (
    generated_artifact_payloads,
)
from aiops_agent.application.sqlhc_report import (
    SQLHC_FACT_COLUMNS,
    SQLHC_FACT_TOOL_ID,
    SQLHC_REPORT_KIND,
)
from aiops_agent.application.visualization import AIOpsChartSelectionPolicy
from aiops_agent.application.visualization.selection import ChartSelectionPolicy
from aiops_agent.contracts.turn_answer import (
    AIOpsTurnResult,
    DbaAnswerDraft,
    DbaAnswerProgress,
    DbaSufficiencyAssessment,
    DiagnosisAnswerDraft,
    TurnAnswerBlock,
    TurnEvidenceFact,
    TurnEvidenceGap,
)
from aiops_agent.domain.evidence import (
    METRIC_ROLE_STORAGE_MAX,
    METRIC_ROLE_STORAGE_USED,
    METRIC_ROLE_STORAGE_UTILIZATION,
    extract_metric_trend_rows,
    summarize_numeric_trend,
)
from platform_core.contracts.aiops import (
    AnswerBlockType,
    ImplementationProfile,
    InvestigationAssessment,
    MeasurementSemantics,
    SufficiencyStatus,
)
from platform_core.contracts.visualization import ChartSpec
from platform_core.visualization import ChartSkill

from .handlers import TaskExecutionContext


_TOP_SQL_TEXT_DISPLAY_LIMIT = 160
_TOP_SQL_TEXT_COLUMNS = frozenset({
    "sql_text", "digest_text", "query_text", "query_sample_text",
    "normalized_statement",
})


_PRIMARY_RESULT_SPECS = {
    "CURRENT_SQL_LIST": {
        "tool_ids": ("db.sql.active_current",),
        "title": "当前活跃 SQL",
        "identifier_columns": ("sql_id",),
        "follow_up_label": "深入分析",
    },
    "TOP_SQL_LIST": {
        "tool_ids": (
            "db.sql.top_current", "db.mysql.statement.digest.top",
            "db.postgresql.statement.top", "workload.sql.top_window",
        ),
        "title": "Top SQL",
        "identifier_columns": ("sql_id", "digest", "query_id"),
        "follow_up_label": "深入分析",
    },
    "ALERT_LOG_LIST": {
        "tool_ids": ("db.oracle.alert_log.list",),
        "title": "Alert 日志",
        "identifier_columns": ("record_id", "observed_at", "problem_key"),
        "follow_up_label": "围绕此日志诊断",
    },
}

_PRIMARY_COLUMN_LABELS = {
    "dbid": "DBID", "database_oid": "数据库 OID", "user_oid": "用户 OID",
    "top_level": "顶层语句", "inst_id": "实例", "container_id": "容器", "child_number": "子游标",
    "sql_id": "SQL_ID", "sql_text": "SQL 文本",
    "digest": "Digest", "query_id": "Query ID",
    "plan_hash_value": "计划哈希", "session_id": "会话", "username": "用户",
    "database_name": "数据库", "schema_name": "数据库",
    "table_name": "对象名称", "relation_kind": "对象类型", "native_object_id": "原生对象标识",
    "executions": "执行次数", "execution_count": "执行次数",
    "session_count": "会话数", "elapsed_seconds": "总耗时（秒）",
    "maximum_query_seconds": "最长执行（秒）", "cpu_seconds": "CPU（秒）",
    "buffer_gets": "逻辑读", "disk_reads": "物理读",
    "rows_processed": "处理行数", "rows_examined": "扫描行数",
    "rows_sent": "返回行数", "last_active_time": "最近活跃时间",
    "sample_window_seconds": "采样时长（秒）",
    "oldest_query_started_at": "最早开始时间", "wait_event_type": "等待类型",
    "wait_event": "等待事件", "digest_text": "SQL 摘要",
    "query_text": "SQL 文本", "query_sample_text": "SQL 样本",
    "normalized_statement": "规范化 SQL", "observed_at": "发生时间",
    "total_latency_picoseconds": "总耗时（皮秒）",
    "average_latency_picoseconds": "平均耗时（皮秒）",
    "maximum_latency_picoseconds": "最长耗时（皮秒）",
    "total_exec_time_ms": "总耗时（毫秒）",
    "mean_exec_time_ms": "平均耗时（毫秒）",
    "total_duration_seconds": "总耗时（秒）",
    "mean_duration_seconds": "平均耗时（秒）",
    "max_exec_time_ms": "最长耗时（毫秒）",
    "record_id": "记录 ID",
    "message_type": "消息类型", "message_level": "消息级别",
    "problem_key": "Problem Key", "message_text": "日志正文",
}


def _primary_result_metadata(
    result_kind: str | None, fact: TurnEvidenceFact,
) -> dict[str, Any] | None:
    if (
        not result_kind
        and fact.tool_id in _PRIMARY_RESULT_SPECS["TOP_SQL_LIST"]["tool_ids"]
    ):
        result_kind = "TOP_SQL_LIST"
    spec = _PRIMARY_RESULT_SPECS.get(str(result_kind or ""))
    if spec is None or fact.tool_id not in spec["tool_ids"]:
        return None
    semantics = str(fact.measurement_semantics)
    note = {
        "CUMULATIVE_SINCE_LOAD": (
            "共享池游标自装载以来的累计统计"
            if fact.tool_id == "db.sql.top_current"
            else "数据库统计累计值，不代表指定时间区间的增量"
        ),
        "CURRENT_ACTIVITY": "当前活动快照",
        "HISTORICAL_SAMPLES": "所选时间窗口内的日志记录",
    }.get(semantics, semantics)
    if fact.tool_id == "workload.sql.top_window":
        note = "；".join(fact.warnings)
    if semantics == "SNAPSHOT_DELTA" and any(
        str(column.get("name", "")).lower() == "sample_window_seconds"
        for column in fact.columns
    ):
        note = (
            "两次采样间已完成语句的增量；排除事务控制及系统目录查询。"
            "摘要不区分执行账号，可能包含其他诊断查询；SQL 文本为样本，"
            "无样本时显示摘要。结果依赖数据库采集配置；采样截断、摘要溢出"
            "或统计重置时可能不完整。"
        )
    title = spec["title"]
    if result_kind == "TOP_SQL_LIST":
        title = (
            "Top SQL（已跟踪热点的窗口增量）" if fact.tool_id == "workload.sql.top_window"
            else "Top SQL（采样增量）" if semantics == "SNAPSHOT_DELTA"
            else "Top SQL（累计统计）" if semantics == "CUMULATIVE_SINCE_LOAD"
            else "当前活跃 SQL 快照" if semantics == "CURRENT_ACTIVITY"
            else title
        )
    return {
        "presentation_role": "PRIMARY",
        "result_kind": result_kind,
        "title": title,
        "measurement_note": ("后台观察（保留原采集时间，非当前值）：" + note) if fact.followup_run_id is not None else note,
        "identifier_columns": list(spec["identifier_columns"]),
        "follow_up_label": spec["follow_up_label"],
    }


def _top_sql_primary_fact(
    evidence: tuple[TurnEvidenceFact, ...],
    result_kind: str | None,
) -> TurnEvidenceFact | None:
    """同一轮仅选择一个 SQL 主结果，优先真正的窗口证据。"""
    if result_kind not in (None, "TOP_SQL_LIST"):
        return None
    candidates = [
        fact for fact in evidence
        if fact.tool_id in _PRIMARY_RESULT_SPECS["TOP_SQL_LIST"]["tool_ids"]
        and fact.presentation_kind in {"TABLE", "TABLE_AND_CHART"}
        and fact.followup_run_id is None
    ]

    def priority(fact: TurnEvidenceFact) -> int:
        if fact.tool_id == "workload.sql.top_window":
            return 0
        return {
            MeasurementSemantics.SNAPSHOT_DELTA: 1,
            MeasurementSemantics.CUMULATIVE_SINCE_LOAD: 2,
            MeasurementSemantics.CURRENT_ACTIVITY: 3,
        }.get(fact.measurement_semantics, 4)

    return min(candidates, key=priority, default=None)


def _measurement_boundaries(assessment: DbaSufficiencyAssessment) -> list[str]:
    boundaries: list[str] = []
    if any(fact.followup_run_id is not None for fact in assessment.evidence):
        boundaries.append("后台观察保留原始采集时间，仅代表实际时点；不能用来断言当前状态或补造过去请求窗口，差分仍须身份、重置及口径可比性核验。")
    if any(fact.tool_id in {"db.postgresql.statement.details", "db.postgresql.statement.subjects"} for fact in assessment.evidence):
        boundaries.append(
            "pg_stat_statements_info 的 stats_reset 是全局重置时间，并非单条 SQL 的统计起点；"
            "单条重置或淘汰仍可能发生。plan_count 为零不能证明执行计划不存在，"
            "需结合 pg_stat_statements.track_planning 及真实计划证据判断。"
        )
    if any(fact.tool_id in {
        "db.postgresql.statement.details", "db.postgresql.statement.subjects", "db.sql.cursor_details",
        "db.mysql.statement.history", "db.sql.execution_plan", "db.sql.display_cursor",
    } for fact in assessment.evidence):
        boundaries.append(
            "没有业务 SLO 或基线时不能仅凭平均耗时宣称正常或异常；"
            "估算或示例计划不能当成历史实际执行计划，索引存在也不证明曾被使用。"
        )
    if any(
        fact.tool_id in _PRIMARY_RESULT_SPECS["TOP_SQL_LIST"]["tool_ids"]
        and fact.measurement_semantics == MeasurementSemantics.CUMULATIVE_SINCE_LOAD
        for fact in assessment.evidence
    ):
        boundaries.append(
            "SQL 累计统计不能代表指定窗口增量；累计起点依数据源、统计重置和淘汰情况而定，"
            "未经证实不能称为自实例启动以来。"
        )
    if any(gap.source_id == "workload.sql.top_window" for gap in assessment.gaps):
        boundaries.append(
            "历史 SQL 窗口存在确定性证据缺口，累计统计和当前活动快照不能补齐该缺口；"
            "仅能说明实际覆盖区间内的事实，不能将结果称为完整窗口排名。"
        )
    return boundaries


def _fact_trust_level(value: object) -> str:
    normalized = str(value or "MODEL_INFERENCE")
    return (
        normalized
        if normalized
        in {"SOURCE_VERIFIED", "USER_PROVIDED", "MODEL_INFERENCE"}
        else "MODEL_INFERENCE"
    )


async def _model_answer_stream(context, execute):
    """转发当前任务的原生正文，取消时回收生成任务，不人为制造打字延迟。"""
    queue = asyncio.Queue()
    sequence = 0

    async def on_delta(chunk):
        nonlocal sequence
        sequence += 1
        queue.put_nowait(DbaAnswerProgress(
            event_type="answer.delta", event_key=f"model-answer:{context.attempt}:{sequence}",
            payload={"delta": chunk.delta, "reset": chunk.reset, "validation_status": "PENDING"},
        ))

    execution = asyncio.create_task(execute(context, on_text_delta=on_delta))
    execution.add_done_callback(lambda _task: queue.put_nowait(None))
    try:
        while (item := await queue.get()) is not None:
            yield item
        yield await execution
    finally:
        if not execution.done():
            execution.cancel()
            try:
                await execution
            except asyncio.CancelledError:
                pass


class DbaEvidenceAssessmentHandler:
    """归一真实Evidence，并让模型评估假设、证据需求和下一步。"""

    def __init__(self, *, model_client=None, prompts=None, diagnosis_config=None) -> None:
        self._model = model_client
        self._prompts = prompts
        self._diagnosis_config = diagnosis_config or AIOpsDiagnosisConfig()

    async def execute_stream(self, context: TaskExecutionContext):
        """同一次 SQL 推理中转发原文，最终校验仍由 execute 负责。"""
        async for item in _model_answer_stream(context, self.execute):
            yield item

    async def execute(
        self, context: TaskExecutionContext, *, on_text_delta=None
    ) -> DbaSufficiencyAssessment:
        facts: list[TurnEvidenceFact] = []
        gaps: list[TurnEvidenceGap] = []
        reasons: list[str] = []
        database_gap_found = False
        monitoring_gap_found = False
        answer_context = dict(context.plan_snapshot.get("answer_context", {}))
        task_frame = dict(answer_context.get("task_frame", {}))
        visualization_profile_id = str(
            task_frame.get("visualization_profile_id") or ""
        ).strip() or None
        forecast_horizon_seconds = task_frame.get(
            "forecast_horizon_seconds"
        )
        forecast_horizon_days = (
            float(forecast_horizon_seconds) / 86_400
            if isinstance(forecast_horizon_seconds, int)
            and forecast_horizon_seconds > 0
            else None
        )
        user_input_is_evidence = any(
            artifact.get("schema_version") == "aiops.input-envelope.v1"
            and any(
                bool(item.get("contains_user_evidence"))
                for item in dict(artifact.get("payload") or {}).get(
                    "materials", ()
                )
                if isinstance(item, dict)
            )
            for artifact in context.input_artifacts
        )
        for artifact in context.input_artifacts:
            schema_version = artifact.get("schema_version")
            if schema_version == "FUTURE_OBSERVATION_UNAVAILABLE.v1":
                database_gap_found = True
                gaps.append(TurnEvidenceGap(source_id="evidence.future_observation", step_id="future.observation", code="FOLLOWUP_SOURCE_UNAVAILABLE",
                    detail="后台观察的当前授权或原始来源已变化，未沿用旧结果；需要在当前权限下重新取证。", retryable=False))
                continue
            if schema_version == "PRIOR_SQL_UNAVAILABLE.v1":
                database_gap_found = True
                gaps.append(TurnEvidenceGap(source_id="prior_turn.sql_observation", step_id="prior.sql", code="PRIOR_SQL_SOURCE_UNAVAILABLE",
                    detail="历史 SQL 的当前授权或原始来源已变化，未沿用旧观测与判断；需要重新取证。", retryable=False))
                continue
            if schema_version == "TOP_SQL_WINDOW_RESULT.v1":
                result = dict(dict(artifact.get("payload") or {}).get("result") or {})
                artifact_id = str(artifact["artifact_id"])
                intervals = list(result.get("covered_intervals") or ())
                requested = (
                    f"请求窗口：{result.get('requested_start')} 至 "
                    f"{result.get('requested_end')}"
                )
                merged = []
                for interval in intervals:
                    start, end = str(interval["start"]), str(interval["end"])
                    if merged and merged[-1][1] == start:
                        merged[-1] = (merged[-1][0], end)
                    else:
                        merged.append((start, end))
                covered = "、".join(f"{start} 至 {end}" for start, end in merged[:5]) or "无"
                if len(merged) > 5:
                    covered += f"（另有 {len(merged) - 5} 段）"
                gap_counts = dict(result.get("gaps") or {})
                if not result.get("collection_enabled"):
                    gap_counts["COLLECTION_DISABLED"] = 1
                failure_reason = collection_failure_reason(result)
                runtime_note = collection_runtime_note(result)
                if failure_reason:
                    gap_counts["COLLECTION_FAILED"] = 1
                gap_labels = {
                    "COLLECTION_FAILED": failure_reason,
                    "COLLECTION_DISABLED": "周期快照未启用",
                    "INSUFFICIENT_SNAPSHOTS": "有效快照不足两次",
                    "WINDOW_NOT_FULLY_COVERED": "未覆盖完整窗口",
                    "STATEMENT_SOURCE_UNAVAILABLE": "SQL 统计来源不可用",
                    "DATABASE_OID_UNAVAILABLE": "无法核实数据库身份",
                    "DATABASE_OID_CHANGED": "数据库身份发生变化",
                    "DISCONTINUITY": "实例身份或启动时间不连续",
                    "MISSED_SNAPSHOTS": "采样间断",
                    "COUNTER_RESET": "统计计数器重置",
                    "PARTIAL_SOURCE": "采集来源不完整",
                    "LIMITED_CANDIDATE_SET": "仅跟踪有界热点池，不能视为全库完整排名",
                    "STATEMENT_APPEARED_OR_EVICTED": "语句新增或淘汰",
                    "STATEMENT_UNAVAILABLE": "部分语句统计不可用",
                }
                warnings = (
                    requested,
                    f"实际覆盖区间：{covered}",
                    *(str(item) for item in result.get("warnings") or ()),
                    *(f"数据缺口：{gap_labels.get(str(code), str(code))}（缺口次数：{count}）"
                      for code, count in gap_counts.items()),
                )
                fact = top_sql_window_evidence_fact(result=result, artifact_id=artifact_id)
                if fact is not None:
                    facts.append(fact)
                for code, count in gap_counts.items():
                    database_gap_found = True
                    gaps.append(
                        TurnEvidenceGap(
                            source_id="workload.sql.top_window",
                            step_id="top-sql-window",
                            code=str(code),
                            detail=(
                                f"{failure_reason}；{runtime_note}" if code == "COLLECTION_FAILED" else
                                f"历史 SQL 快照存在数据缺口：{gap_labels.get(str(code), str(code))}（缺口次数：{count}）；{requested}；实际覆盖区间：{covered}"
                                + (f"；{runtime_note}" if runtime_note else "")
                            ),
                            retryable=False,
                        )
                    )
                continue
            if schema_version in {
                "SOURCE_RUN_EVIDENCE.v1",
                "SITUATION_EVIDENCE.v1",
            }:
                payload = dict(artifact.get("payload") or {})
                artifact_id = str(artifact["artifact_id"])
                source_payload = payload.get("payload")
                from_situation = schema_version == "SITUATION_EVIDENCE.v1"
                facts.append(
                    TurnEvidenceFact(
                        evidence_ref=(
                            f"artifact:{artifact_id}#source-situation"
                            if from_situation
                            else f"artifact:{artifact_id}#source-run"
                        ),
                        artifact_id=artifact_id,
                        source_id=(
                            "source.situation-evidence"
                            if from_situation
                            else "source.run-evidence"
                        ),
                        step_id="inherit",
                        tool_id=(
                            "source.situation.signal-events"
                            if from_situation
                            else "source.run.final-artifact"
                        ),
                        trust_level=_fact_trust_level(
                            payload.get("source_trust_level")
                        ),
                        measurement_semantics=(
                            MeasurementSemantics.NOT_APPLICABLE
                        ),
                        presentation_kind="MARKDOWN",
                        captured_at=str(
                            payload.get("captured_at")
                            or datetime.now().isoformat()
                        ),
                        columns=(
                            {"name": "source_schema", "logical_type": "STRING"},
                            {"name": "result", "logical_type": "JSON"},
                        ),
                        rows=((payload.get("source_schema_version"), source_payload),),
                        row_count=1,
                    )
                )
                continue
            if schema_version == "USER_PROVIDED_INPUT.v1":
                payload = dict(artifact.get("payload") or {})
                text = str(payload.get("text", "")).strip()
                if text and (
                    bool(payload.get("contains_evidence"))
                    or user_input_is_evidence
                ):
                    artifact_id = str(artifact["artifact_id"])
                    facts.append(
                        TurnEvidenceFact(
                            evidence_ref=f"artifact:{artifact_id}#user-input",
                            artifact_id=artifact_id,
                            source_id="user.provided-evidence",
                            step_id="input",
                            tool_id="user.input",
                            trust_level="USER_PROVIDED",
                            measurement_semantics=(
                                MeasurementSemantics.NOT_APPLICABLE
                            ),
                            presentation_kind="MARKDOWN",
                            captured_at=str(
                                payload.get("received_at")
                                or datetime.now().isoformat()
                            ),
                            columns=(
                                {"name": "content", "logical_type": "STRING"},
                            ),
                            rows=((text,),),
                            row_count=1,
                        )
                    )
                continue
            if schema_version == "SQL_PLAN_CAPTURE_EVIDENCE.v1":
                facts.append(controlled_estimate_fact(artifact))
                continue
            if schema_version == "SQL_PLAN_CAPTURE_UNAVAILABLE.v1":
                gaps.append(TurnEvidenceGap(source_id="sql.plan_capture", step_id="controlled-estimate",
                    code="PLAN_CAPTURE_SOURCE_UNAVAILABLE", detail="估算计划来源或当前访问权已变化，未沿用旧结果；其他可核验证据仍可继续诊断。", retryable=False))
                continue
            if schema_version == "SQL_PLAN_CAPTURE_SEARCH.v1":
                gaps.append(TurnEvidenceGap(source_id="sql.plan_capture", step_id="controlled-estimate",
                    code="PLAN_CAPTURE_SEARCH_INCOMPLETE", detail="历史计划搜索触及轮次或共享证据预算，未判定是否存在其他可复用计划；不能视为没有计划或要求重复采集同一材料。", retryable=False))
                continue
            if schema_version == "USER_UPLOAD_EXTRACT.v1":
                if (artifact.get("payload") or {}).get("extraction_error") == "SQL_PLAN_IMPORT_INVALID":
                    gaps.append(TurnEvidenceGap(source_id="user.uploaded-sql-plan", step_id="upload",
                        code="SQL_PLAN_IMPORT_INVALID", detail="计划 JSON 格式无效或超出解析边界，未向模型开放原文；其他证据仍可继续诊断。", retryable=False))
                    continue
                fact = sql_plan_upload_fact(artifact)
                if fact is None:
                    fact = self._sqlhc_upload_fact(artifact)
                if fact is None:
                    fact = self._exacheck_upload_fact(artifact)
                if fact is not None:
                    facts.append(fact)
                continue
            if schema_version == "OBSERVATION_SET.v1":
                result = ObservationSet.model_validate(artifact["payload"])
                event_fact = source_event_fact(artifact_id=artifact["artifact_id"], result=result)
                if event_fact is not None:
                    facts.append(event_fact)
                for index, catalog in enumerate(result.metric_catalogs):
                    facts.append(TurnEvidenceFact(
                        evidence_ref=f"artifact:{artifact['artifact_id']}#metric-catalog/{index}",
                        artifact_id=str(artifact["artifact_id"]), source_id=str(catalog.source_id),
                        step_id=catalog.action_id, tool_id="monitor.discover_metrics",
                        trust_level="SOURCE_VERIFIED", measurement_semantics="NOT_APPLICABLE",
                        presentation_kind="TABLE", captured_at=catalog.captured_at.isoformat(),
                        columns=tuple({"name": name} for name in CATALOG_COLUMNS),
                        rows=metric_catalog_rows(catalog),
                        row_count=len(catalog.entries), truncated=catalog.truncated,
                        warnings=catalog.warnings,
                    ))
                for index, samples in enumerate(result.native_metrics):
                    facts.append(TurnEvidenceFact(
                        evidence_ref=f"artifact:{artifact['artifact_id']}#native-metric/{index}",
                        artifact_id=str(artifact["artifact_id"]), source_id=str(samples.source_id),
                        step_id=samples.action_id, tool_id="monitor.query_native_metric",
                        trust_level="SOURCE_VERIFIED", measurement_semantics="HISTORICAL_SAMPLES",
                        presentation_kind="TABLE", captured_at=samples.captured_at.isoformat(),
                        columns=tuple({"name": name} for name in NATIVE_COLUMNS),
                        rows=native_history_rows(samples),
                        row_count=len(samples.points), truncated=samples.truncated,
                        provenance=native_metric_provenance(samples),
                        source_pagination=samples.pagination,
                        warnings=native_history_warnings(samples),
                    ))
                fact = self._monitoring_fact(
                    artifact_id=str(artifact["artifact_id"]),
                    result=result,
                    forecast_horizon_days=forecast_horizon_days,
                    visualization_profile_id=visualization_profile_id,
                )
                if fact is not None:
                    facts.append(fact)
                for gap_index, gap in enumerate(result.gaps):
                    monitoring_gap_found = True
                    gaps.append(
                        TurnEvidenceGap(
                            source_id="monitoring.overview",
                            step_id=gap.metric_code,
                            diagnostic_source_id=gap.source_id,
                            binding_id=gap.binding_id or result.binding_id,
                            code=gap.code,
                            detail=gap.detail,
                            retryable=gap.retryable,
                            evidence_ref=f"artifact:{artifact['artifact_id']}#/gaps/{gap_index}",
                        )
                    )
                continue
            if schema_version == "LOG_EVIDENCE_SET.v1":
                result = LogEvidenceSet.model_validate(artifact["payload"])
                artifact_id = str(artifact["artifact_id"])
                if result.entries:
                    facts.append(
                        TurnEvidenceFact(
                            evidence_ref=f"artifact:{artifact_id}#loki",
                            artifact_id=artifact_id,
                            source_id="logging.range",
                            step_id="loki",
                            tool_id="loki.query_range",
                            measurement_semantics=(
                                MeasurementSemantics.HISTORICAL_SAMPLES
                            ),
                            presentation_kind="TABLE",
                            captured_at=result.collected_at.isoformat(),
                            columns=(
                                {"name": "observed_at", "logical_type": "DATETIME"},
                                {"name": "line", "logical_type": "STRING"},
                                {"name": "labels", "logical_type": "JSON"},
                            ),
                            rows=tuple(
                                (
                                    entry.observed_at.isoformat(),
                                    entry.line,
                                    dict(entry.labels),
                                )
                                for entry in result.entries
                            ),
                            row_count=len(result.entries),
                            truncated=result.truncated,
                            warnings=log_pagination_warnings(result),
                        )
                    )
                for gap in result.gaps:
                    monitoring_gap_found = True
                    gaps.append(
                        TurnEvidenceGap(
                            source_id="logging.range",
                            step_id="loki",
                            code=gap.code,
                            detail=gap.detail,
                            retryable=gap.retryable,
                        )
                    )
                continue
            if schema_version == "ATTACHMENT_EVIDENCE_SET.v1":
                result = AttachmentEvidenceSet.model_validate(artifact["payload"])
                if result.matches:
                    artifact_id = str(artifact["artifact_id"])
                    facts.append(
                        TurnEvidenceFact(
                            evidence_ref=f"artifact:{artifact_id}#attachment-search",
                            artifact_id=artifact_id,
                            source_id="user.uploaded-diagnostic-material",
                            step_id="attachment-search",
                            tool_id="artifact.search",
                            trust_level="USER_PROVIDED",
                            measurement_semantics=(
                                MeasurementSemantics.NOT_APPLICABLE
                            ),
                            presentation_kind="TABLE",
                            captured_at=datetime.now().isoformat(),
                            columns=(
                                {"name": "line_start", "logical_type": "INTEGER"},
                                {"name": "line_end", "logical_type": "INTEGER"},
                                {"name": "text", "logical_type": "STRING"},
                                {"name": "match_terms", "logical_type": "JSON"},
                            ),
                            rows=tuple(
                                (
                                    item.line_start,
                                    item.line_end,
                                    item.text,
                                    list(item.match_terms),
                                )
                                for item in result.matches
                            ),
                            row_count=len(result.matches),
                            truncated=result.truncated,
                        )
                    )
                continue
            if schema_version != "DBA_TOOL_RESULT.v1":
                continue
            result = DbaToolResult.model_validate(artifact["payload"])
            artifact_id = str(artifact["artifact_id"])
            for outcome in result.tool_outcomes:
                if is_turn_evidence_outcome(result, outcome):
                    observation = outcome.observation
                    assert observation is not None
                    facts.append(database_evidence_fact(
                        result=result, outcome=outcome, artifact_id=artifact_id,
                        provenance=artifact.get("provenance"),
                    ))
                if outcome.gap is not None:
                    database_gap_found = True
                    gaps.append(
                        TurnEvidenceGap(
                            source_id=result.source_id,
                            step_id=outcome.step_id,
                            code=outcome.gap.code,
                            detail=outcome.gap.detail,
                            retryable=outcome.gap.retryable,
                            evidence_ref=f"artifact:{artifact_id}#{outcome.step_id}",
                            object_access=outcome.gap.object_access,
                        )
                    )

        for gap in dict(
            context.plan_snapshot.get("monitoring", {})
        ).get("initial_gaps", ()):
            monitoring_gap_found = True
            gaps.append(
                TurnEvidenceGap(
                    source_id="monitoring.overview",
                    step_id=gap.get("metric_code") or None,
                    diagnostic_source_id=gap.get("source_id") or None,
                    binding_id=gap.get("binding_id") or None,
                    code=str(gap.get("code", "MONITORING_UNAVAILABLE")),
                    detail=str(gap.get("detail", "监控源不可用")),
                )
            )

        monitoring_snapshot = dict(context.plan_snapshot.get("monitoring") or {})
        storage_ready = storage_trend_ready(task_frame, monitoring_snapshot, facts)
        storage_primary, storage_supporting = storage_metric_scope(task_frame, monitoring_snapshot)
        if storage_ready:
            monitoring_gap_found = any(
                gap.source_id in {"monitoring.overview", "logging.range"}
                and not supporting_storage_gap(gap, storage_supporting)
                for gap in gaps
            )

        monitoring_facts = tuple(
            fact for fact in facts if fact.source_id == "monitoring.overview"
        )
        low_coverage = False
        observed_window_seconds = 0.0
        forecast_available = False
        low_confidence_forecast = False
        for fact in monitoring_facts:
            column_indexes = {
                str(column.get("name")): index
                for index, column in enumerate(fact.columns)
            }
            coverage_index = column_indexes.get("coverage_ratio")
            start_index = column_indexes.get("window_start")
            end_index = column_indexes.get("window_end")
            forecast_index = column_indexes.get("forecast_value")
            forecast_confidence_index = column_indexes.get(
                "forecast_confidence"
            )
            for row in fact.rows:
                metric_index = column_indexes.get("metric_code")
                if storage_ready and metric_index is not None and row[metric_index] in storage_supporting:
                    continue
                if (
                    forecast_index is not None
                    and isinstance(row[forecast_index], (int, float))
                ):
                    forecast_available = True
                if (
                    forecast_confidence_index is not None
                    and row[forecast_confidence_index] == "LOW"
                ):
                    low_confidence_forecast = True
                if coverage_index is not None and isinstance(
                    row[coverage_index], (int, float)
                ):
                    low_coverage = low_coverage or float(
                        row[coverage_index]
                    ) < 0.8
                if start_index is None or end_index is None:
                    continue
                try:
                    start = datetime.fromisoformat(
                        str(row[start_index]).replace("Z", "+00:00")
                    )
                    end = datetime.fromisoformat(
                        str(row[end_index]).replace("Z", "+00:00")
                    )
                except ValueError:
                    continue
                observed_window_seconds = max(
                    observed_window_seconds,
                    (end - start).total_seconds(),
                )
        if (
            monitoring_facts
            and task_frame.get("temporal_analysis_mode")
            == "HISTORICAL_AND_FORECAST"
            and not forecast_available
        ):
            monitoring_gap_found = True
            gaps.append(
                TurnEvidenceGap(
                    source_id="monitoring.overview",
                    step_id="forecast",
                    code="MONITORING_FORECAST_INSUFFICIENT",
                    detail=(
                        "历史采样不足以形成可靠未来预测，需要补充更完整的时序数据"
                    ),
                    retryable=True,
                )
            )
            reasons.append("历史监控证据不足以形成未来趋势预测")
        if (
            low_confidence_forecast
            and task_frame.get("temporal_analysis_mode")
            == "HISTORICAL_AND_FORECAST"
        ):
            monitoring_gap_found = True
            gaps.append(
                TurnEvidenceGap(
                    source_id="monitoring.overview",
                    step_id="forecast-confidence",
                    code="MONITORING_FORECAST_LOW_CONFIDENCE",
                    detail=(
                        "已生成低置信度未来预测，但历史覆盖或历史长度不足，"
                        "需要补充更完整的时序数据复核"
                    ),
                    retryable=True,
                )
            )
            reasons.append("未来预测已形成，但因历史证据较短而置信度较低")
        if low_coverage:
            monitoring_gap_found = True
            gaps.append(
                TurnEvidenceGap(
                    source_id="monitoring.overview",
                    step_id="coverage",
                    code="MONITORING_COVERAGE_INSUFFICIENT",
                    detail="监控时间序列有效采样覆盖率低于0.8",
                    retryable=True,
                )
            )
            reasons.append("监控时间序列采样覆盖不足")
        requested_window_seconds = task_frame.get(
            "requested_window_seconds"
        )
        if (
            monitoring_facts
            and isinstance(requested_window_seconds, int)
            and observed_window_seconds
            < float(requested_window_seconds) * 0.95
        ):
            monitoring_gap_found = True
            gaps.append(
                TurnEvidenceGap(
                    source_id="monitoring.overview",
                    step_id="window",
                    code="MONITORING_WINDOW_INSUFFICIENT",
                    detail=(
                        "监控时间序列未覆盖用户要求的完整时间窗口"
                    ),
                    retryable=True,
                )
            )
            reasons.append("监控时间序列窗口短于用户要求")
        if (
            task_frame.get("evidence_source_strategy")
            == "MONITORING_FIRST"
            and monitoring_gap_found
            and not any(
                gap.source_id == "monitoring.overview" and gap.retryable
                for gap in gaps
            )
        ):
            gaps.append(
                TurnEvidenceGap(
                    source_id="monitoring.overview",
                    step_id="database-fallback",
                    code="MONITORING_EVIDENCE_INSUFFICIENT",
                    detail="监控证据不足，允许下一轮改用数据库只读工具补证",
                    retryable=True,
                )
            )
        inspection = dict(
            dict(context.plan_snapshot.get("client_metadata", {})).get(
                "inspection", {}
            )
        )
        if context.trigger_type == "SCHEDULE":
            template_gaps = tuple(
                TurnEvidenceGap.model_validate(item)
                for item in dict(
                    context.plan_snapshot.get("planning_route") or {}
                ).get("evidence_gaps", ())
            )
            gaps.extend(template_gaps)
            invalid_tool_ids = {item.step_id for item in template_gaps}
            planned_tool_ids = {
                str(item.get("tool_id") or "")
                for item in dict(
                    answer_context.get("investigation_plan", {})
                ).get("actions", ())
                if isinstance(item, dict)
            }
            for step in inspection.get("evidence_steps", ()):
                if not isinstance(step, dict):
                    continue
                tool_id = str(step.get("tool_id") or "")
                if not tool_id or tool_id in planned_tool_ids or tool_id in invalid_tool_ids:
                    continue
                gaps.append(
                    TurnEvidenceGap(
                        source_id="inspection.template",
                        step_id=tool_id,
                        code="INSPECTION_FIXED_TOOL_UNAVAILABLE",
                        detail=(
                            "当前 Target 不满足模板固定工具的版本、能力、"
                            f"授权或目录要求：{step.get('title') or tool_id}"
                        ),
                        retryable=False,
                    )
                )
            if any(
                item.code == "INSPECTION_FIXED_TOOL_UNAVAILABLE"
                for item in gaps
            ):
                reasons.append("部分模板固定取证工具当前不可用")
        # 证据义务来自用户目标；不再按诊断档案强制凑齐统计、计划与对象三件套。
        snapshot_gap = awr_snapshot_binding_gap(
            task_frame, dict(answer_context.get("investigation_plan") or {}), context.input_artifacts,
        )
        if snapshot_gap is not None:
            gaps.append(snapshot_gap)
        completion_gaps: list[TurnEvidenceGap] = []
        plan_actions = {
            str(item.get("action_id") or ""): item
            for item in dict(
                answer_context.get("investigation_plan", {})
            ).get("actions", ())
            if isinstance(item, dict) and item.get("action_id")
        }
        for requirement in task_frame.get("completion_requirements", ()):
            if not isinstance(requirement, dict):
                continue
            accepted_tools = {
                str(value)
                for value in requirement.get("accepted_tool_ids", ())
                if value
            }
            accepted_kinds = {
                str(value)
                for value in requirement.get(
                    "accepted_evidence_kinds", ()
                )
                if value
            }
            matching = {
                fact.evidence_ref
                for fact in facts
                if (fact.tool_id not in _HTML_REPORT_TOOLS or complete_report_fact(fact))
                and (fact.tool_id in accepted_tools
                or str(
                    plan_actions.get(fact.step_id, {}).get(
                        "expected_evidence_kind", ""
                    )
                )
                in accepted_kinds)
            }
            minimum = int(
                requirement.get("minimum_successful_results") or 1
            )
            if len(matching) >= minimum:
                continue
            requirement_id = str(
                requirement.get("requirement_id") or "required-evidence"
            )
            completion_gaps.append(
                TurnEvidenceGap(
                    source_id="task.completion-requirement",
                    step_id=requirement_id,
                    code="COMPLETION_REQUIREMENT_UNSATISFIED",
                    detail=(
                        "尚未取得用户要求的交付证据："
                        f"{requirement.get('description') or requirement_id}"
                    ),
                    retryable=True,
                )
            )
        if completion_gaps:
            gaps.extend(completion_gaps)
            reasons.append("用户明确要求的结构化完成义务尚未全部满足")
        requested_window = bool(task_frame.get("time_scope"))
        cumulative_only = bool(facts) and all(
            fact.measurement_semantics
            == MeasurementSemantics.CUMULATIVE_SINCE_LOAD
            for fact in facts
        )
        if requested_window and cumulative_only:
            reasons.append(
                "请求的是时间窗口数据，但当前证据只有统计累计口径"
            )
        if database_gap_found:
            reasons.append("部分受控取证步骤未能返回可验证结果")
        if monitoring_gap_found:
            reasons.append("部分监控指标查询失败、无采样或监控源不可用")

        objectives = {str(item) for item in task_frame.get("objectives", ())}
        can_answer_from_expertise = bool(objectives) and objectives <= {
            "UNDERSTAND", "EXPLAIN", "PLAN"
        }
        if not facts and can_answer_from_expertise and not gaps:
            status = SufficiencyStatus.ANSWERABLE
            reasons.append("该问题可以依据 DBA 专业知识回答，无需伪造外部证据")
        elif not facts:
            status = SufficiencyStatus.NEEDS_EVIDENCE
            reasons.append("当前没有取得能够回答问题的主题证据")
        elif reasons:
            status = SufficiencyStatus.PARTIAL
        else:
            status = SufficiencyStatus.ANSWERABLE
        direct_kind = direct_list_result_kind(task_frame)
        if direct_kind:
            required_tool_ids = (
                ("workload.sql.top_window",)
                if direct_kind == "TOP_SQL_LIST"
                else _PRIMARY_RESULT_SPECS[direct_kind]["tool_ids"]
            )
            if not any(fact.tool_id in required_tool_ids and fact.followup_run_id is None for fact in facts):
                reasons.append("未取得本次功能入口所要求的主结果")
                if status == SufficiencyStatus.ANSWERABLE:
                    status = SufficiencyStatus.PARTIAL if facts else SufficiencyStatus.NEEDS_EVIDENCE
        deterministic = DbaSufficiencyAssessment(
            status=status,
            evidence=tuple(facts),
            gaps=tuple(gaps),
            reasons=tuple(reasons),
        )
        def with_prior(value: DbaSufficiencyAssessment) -> DbaSufficiencyAssessment:
            prior_facts = tuple(
                fact
                for artifact in context.input_artifacts
                if artifact.get("schema_version") == "PRIOR_TURN_SQL_EVIDENCE.v1"
                for fact in rebind_prior_sql_facts(
                    payload=dict(artifact.get("payload") or {}), artifact_id=str(artifact["artifact_id"]),
                    task_frame=task_frame,
                    database_type=str(dict(context.plan_snapshot.get("capability_snapshot") or {}).get("database_type") or "").upper(),
                )
            )
            bounded_search = any(
                dict(dict(artifact.get("payload") or {}).get("search") or {}).get("truncated")
                for artifact in context.input_artifacts if artifact.get("schema_version") == "PRIOR_TURN_SQL_EVIDENCE.v1"
            )
            search_gaps = (TurnEvidenceGap(source_id="sql.history", step_id="sql.history", code="SQL_HISTORY_SEARCH_BOUNDED",
                detail="历史 SQL 证据搜索达到轮次、行数或字节上限，未覆盖完整会话；缺失不能解释为历史不存在。", retryable=False),) if bounded_search else ()
            combined = value.model_copy(update={"evidence": (*value.evidence, *prior_facts), "gaps": (*value.gaps, *search_gaps)})
            bundle = build_sql_evidence_bundle(
                task_frame=task_frame,
                database_type=str(dict(context.plan_snapshot.get("capability_snapshot") or {}).get("database_type") or "").upper(),
                evidence=combined.evidence,
            )
            if bundle and bundle["subject_resolution"]["status"] == "AMBIGUOUS" and value.status != SufficiencyStatus.UNSAFE:
                question = "同一 SQL 标识对应多个统计主体，不能合并为一个诊断对象。请从下表选择库、用户、顶层语句或游标/计划，再继续诊断。"
                if bundle["subject_resolution"].get("identity_conflict"):
                    question = "同一完整统计身份返回不同 SQL 文本，尚不能排除身份冲突或来源不一致；应先核对原始来源和完整文本，不能任选一条继续归因。"
                return combined.model_copy(update={
                    "status": SufficiencyStatus.NEEDS_CLARIFICATION,
                    "clarification_question": question,
                    "gaps": (*combined.gaps, TurnEvidenceGap(
                        source_id="sql.subject", step_id="sql.subject", code="SQL_SUBJECT_AMBIGUOUS",
                        detail=question, retryable=False,
                    )),
                })
            if bundle and bundle.get("requests") and not bundle["subject_resolution"]["requests_complete"]:
                incomplete = [request for request in bundle["requests"] if request["status"] not in {"RESOLVED", "COMPARISON"} or request["truncated"] or not request["subject_ids"]]
                gap = TurnEvidenceGap(
                    source_id="sql.comparison", step_id="sql.comparison", code="SQL_COMPARISON_INCOMPLETE",
                    detail="请求的 SQL 尚未全部取得完整且无歧义的主体证据；已取得的 SQL 仍可分别诊断，不能声明整体比较完成。"
                        + "；".join(str(request["subject_ref"]) + "：" + request["status"] for request in incomplete),
                    retryable=False,
                )
                return combined.model_copy(update={
                    "status": SufficiencyStatus.PARTIAL if value.status == SufficiencyStatus.ANSWERABLE else value.status,
                    "gaps": (*combined.gaps, gap),
                })
            if task_frame.get("diagnostic_profile") in {"SINGLE_SQL_PERFORMANCE", "SQL_COMPARISON"} and (not bundle or not any(
                observation["trust_level"] == "SOURCE_VERIFIED" and row["role"] == "SUBJECT"
                for observation in bundle["observations"] for row in observation["records"]
            )):
                gap = TurnEvidenceGap(
                    source_id="sql.subject", step_id="sql.subject", code="SQL_SUBJECT_EVIDENCE_UNMATCHED",
                    detail="未取得与指定 SQL 身份匹配的观测；其他 SQL 或全库背景不能替代。",
                    retryable=False,
                )
                return combined.model_copy(update={
                    "status": (SufficiencyStatus.PARTIAL if value.evidence else SufficiencyStatus.NEEDS_EVIDENCE)
                    if value.status == SufficiencyStatus.ANSWERABLE else value.status,
                    "gaps": (*combined.gaps, gap),
                })
            return combined
        if (
            context.trigger_type == "SCHEDULE"
            and str(answer_context.get("workflow_kind") or "")
            == "INSPECTION"
        ):
            # 巡检按冻结模板和确定性规则评估覆盖率。通用问题评估模型会
            # 把补证设想追加成新的巡检缺口，导致报告重复并偏离模板范围。
            return with_prior(deterministic)
        scoped = with_prior(deterministic)
        if native_report_spec(task_frame):
            # 原生报告完成与否由真实正文和执行回执决定，不进入诊断模型。
            return scoped
        if (
            storage_ready
            and scoped.status == SufficiencyStatus.ANSWERABLE
            and task_frame.get("temporal_analysis_mode") == "HISTORICAL"
            and set(task_frame.get("objectives", ())) <= {"ASSESS", "UNDERSTAND", "EXPLAIN"}
            and not task_frame.get("completion_requirements")
        ):
            # 确定性目标已满足，不为辅助容量缺口再生成补证义务或实施目标。
            return scoped
        if scoped.status == SufficiencyStatus.NEEDS_CLARIFICATION:
            return scoped
        assessment_deadline = work_deadline(
            datetime.fromisoformat(context.deadline_at) if getattr(context, "deadline_at", None) else None,
            answer_reserve_seconds=self._diagnosis_config.answer_reserve_seconds,
        )
        from aiops_agent.application.investigation.sql_plan_priority import pending_sql_plan_actions, authorized_plan_tools
        capability = dict(context.plan_snapshot.get("capability_snapshot") or {})
        pending_plans = pending_sql_plan_actions(
            task_frame=task_frame, database_type=str(capability.get("database_type") or ""),
            evidence=scoped.evidence, gaps=scoped.gaps,
            prior_actions=tuple(dict(answer_context.get("investigation_plan") or {}).get("actions") or ()),
            available_tool_ids=authorized_plan_tools(capability),
        )
        from aiops_agent.application.diagnosis.oracle_sql_evidence import (
            authorized_oracle_sql_tools, pending_oracle_sql_actions,
        )
        pending_plans += pending_oracle_sql_actions(
            task_frame=task_frame, database_type=str(capability.get("database_type") or ""),
            evidence=scoped.evidence, gaps=scoped.gaps,
            prior_actions=tuple(dict(answer_context.get("investigation_plan") or {}).get("actions") or ()),
            available_tool_ids=authorized_oracle_sql_tools(capability),
            remaining_seconds=(assessment_deadline - datetime.now(UTC)).total_seconds() if assessment_deadline else None,
        )
        if pending_plans and scoped.status != SufficiencyStatus.UNSAFE and (
            assessment_deadline is None or assessment_deadline > datetime.now(UTC)
        ):
            return scoped.model_copy(update={
                "status": SufficiencyStatus.PARTIAL,
                "investigation": InvestigationAssessment(
                    round_no=int(context.plan_snapshot.get("revision_no") or 1), sufficiency_status="PARTIAL",
                    next_action="REPLAN", progress_made=True,
                    clarification_question=None,
                    reason="已取得完整 SQL 主体，先尝试可用的只读计划与运行证据采集，再形成诊断正文。",
                ),
            })
        async def finish_assessment(value):
            if task_frame.get("diagnostic_profile") not in {"SINGLE_SQL_PERFORMANCE", "SQL_COMPARISON"} or value.status in {
                SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION,
            } or value.investigation is not None and value.investigation.next_action == "REPLAN":
                return value
            if getattr(context, "deadline_at", None) and (datetime.fromisoformat(context.deadline_at) - datetime.now(UTC)).total_seconds() <= 3:
                return value
            return await self._review_sql(context, value, task_frame, on_text_delta=on_text_delta)
        if (assessment_deadline is not None and assessment_deadline <= datetime.now(UTC)) or direct_list_result_kind(task_frame) or self._model is None or self._prompts is None:
            return await finish_assessment(scoped)
        model_snapshot = dict(answer_context.get("model") or {})
        if not model_snapshot:
            return await finish_assessment(scoped)
        from aiops_agent.application.investigation.sql_plan_priority import authorized_evidence_tools
        acquisition_tools = authorized_evidence_tools(capability)
        attempted_tools = {fact.tool_id for fact in scoped.evidence if fact.source_id != "prior_turn.sql_observation"
            and fact.followup_run_id is None} | {gap.source_id for gap in scoped.gaps}
        attempted_tools.update(action["tool_id"] for action in dict(answer_context.get("investigation_plan") or {}).get("actions", ()) if action.get("tool_id"))
        unattempted_tools = tuple(item for item in acquisition_tools if item["tool_id"] not in attempted_tools)
        prompt = await self._prompts.resolve(
            "investigation_assessor",
            frozen_prompts=dict(answer_context["prompts"]),
        )
        sql_bundle = build_sql_evidence_bundle(
            task_frame=task_frame,
            database_type=str(dict(context.plan_snapshot.get("capability_snapshot") or {}).get("database_type") or "").upper(),
            evidence=scoped.evidence,
        )
        model_sufficiency = deterministic.model_dump(mode="json", exclude={"evidence"})
        model_sufficiency["evidence"] = [evidence_model_payload(fact) for fact in deterministic.evidence]
        if sql_bundle is not None:
            model_sufficiency.pop("evidence", None)
            model_sufficiency["evidence_location"] = "sql_evidence_bundle.observations"
        model_deadline = datetime.now(UTC) + timedelta(seconds=self._diagnosis_config.evidence_assessment_budget_seconds)
        if assessment_deadline is not None:
            model_deadline = min(assessment_deadline, model_deadline)
        try:
            result = await self._model.generate_structured(
                purpose="aiops.investigation-assessment",
                output_model=InvestigationAssessment,
                model_snapshot=model_snapshot,
                prompt_ref={**prompt.ref(), "content": prompt.content},
                input_payload={
                    "task_frame": task_frame,
                    "storage_analysis_policy": STORAGE_ANALYSIS_POLICY if storage_primary else None,
                    "investigation_plan": dict(
                        answer_context.get("investigation_plan") or {}
                    ),
                    "deterministic_sufficiency": model_sufficiency,
                    "measurement_boundaries": _measurement_boundaries(deterministic),
                    "available_tools": acquisition_tools,
                    "evidence_acquisition": {
                        "stage": "BEFORE_FINAL_ANSWER", "attempted_tool_ids": sorted(attempted_tools),
                        "unattempted_tools": unattempted_tools,
                        "policy": "每轮按当前目标主动补证。上下文没有不等于来源没有；关键证据尚未采集且有可用只读来源时必须REPLAN。只有实际采集失败、完整零行、权限/能力受限或无法安全绑定参数，才按具体回执说明不可得。不得虚构原始参数或提权。成功完整零行是完成检查；不为可选历史基线扩大健康检查目标。最终正文开始后不再重规划或重写。",
                    },
                    **physical_identity_model_context(scoped.evidence),
                    "sql_evidence_bundle": sql_bundle,
                },
                deadline=model_deadline,
                idempotency_key=(
                    f"turn:{context.run_id}:assessment:{context.attempt}"
                ),
            )
        except AIOpsModelError as exc:
            logger.warning(
                "调查证据模型评估降级为确定性结果：task_id={} code={}",
                context.task_id,
                exc.code,
            )
            return await finish_assessment(scoped)
        try:
            # 不能直接校验已构造的 Pydantic 实例：model_copy(update=...)
            # 会绕过其校验器。先转成原始数据，确保每次都重跑完整契约校验。
            investigation = InvestigationAssessment.model_validate(
                result.output.model_dump(mode="python")
            )
        except (AttributeError, TypeError, ValidationError) as exc:
            logger.warning(
                "调查证据模型评估结果不完整，降级为不可安全回答："
                "task_id={} error={}",
                context.task_id,
                str(exc),
            )
            return await finish_assessment(with_prior(self._incomplete_model_assessment(deterministic)))
        assessed_status = SufficiencyStatus(investigation.sufficiency_status)
        if (assessed_status in {SufficiencyStatus.PARTIAL, SufficiencyStatus.NEEDS_EVIDENCE}
            and investigation.evidence_gaps and investigation.next_action == "ANSWER" and unattempted_tools):
            investigation = investigation.model_copy(update={"next_action": "REPLAN",
                "reason": "关键证据仍有尚未尝试的可用采集路径，先按实际工具与参数边界补证，再形成最终回答。"})
        if facts and assessed_status == SufficiencyStatus.NEEDS_EVIDENCE:
            assessed_status = SufficiencyStatus.PARTIAL
        window_gaps = tuple(
            gap for gap in gaps if gap.source_id == "workload.sql.top_window"
        )
        if window_gaps and task_frame.get("diagnostic_profile") not in {"SINGLE_SQL_PERFORMANCE", "SQL_COMPARISON"} and assessed_status in {
            SufficiencyStatus.ANSWERABLE,
            SufficiencyStatus.PARTIAL,
            SufficiencyStatus.NEEDS_EVIDENCE,
        }:
            if assessed_status == SufficiencyStatus.ANSWERABLE:
                assessed_status = (
                    SufficiencyStatus.PARTIAL
                    if facts else SufficiencyStatus.NEEDS_EVIDENCE
                )
            # 模型不能用累计值消除窗口缺口；丢弃与确定性缺口矛盾的推断。
            investigation = investigation.model_copy(update={
                "sufficiency_status": assessed_status,
                "verified_facts": (),
                "remaining_unknowns": tuple(dict.fromkeys(
                    (*investigation.remaining_unknowns, *(gap.detail for gap in window_gaps))
                )),
                "hypothesis_updates": {},
                "reason": "历史 SQL 窗口仍有数据缺口，累计统计不能替代窗口增量",
            })
        if completion_gaps and assessed_status == SufficiencyStatus.ANSWERABLE:
            assessed_status = (
                SufficiencyStatus.PARTIAL
                if facts
                else SufficiencyStatus.NEEDS_EVIDENCE
            )
        monitoring_fallback_required = (
            task_frame.get("evidence_source_strategy")
            == "MONITORING_FIRST"
            and any(
                gap.source_id == "monitoring.overview" and gap.retryable
                for gap in gaps
            )
        )
        if (
            monitoring_fallback_required
            and assessed_status == SufficiencyStatus.ANSWERABLE
        ):
            assessed_status = (
                SufficiencyStatus.PARTIAL
                if facts
                else SufficiencyStatus.NEEDS_EVIDENCE
            )
        can_auto_collect_more = (
            assessed_status
            in {SufficiencyStatus.PARTIAL, SufficiencyStatus.NEEDS_EVIDENCE}
            and investigation.next_action not in {"ASK_USER", "STOP_UNSAFE"}
        )
        semantic_gaps = tuple(
            TurnEvidenceGap(
                source_id="investigation.assessment",
                step_id=f"remaining-evidence-{index}",
                code="INVESTIGATION_EVIDENCE_GAP",
                detail=detail,
                retryable=can_auto_collect_more,
            )
            for index, detail in enumerate(
                investigation.evidence_gaps,
                start=1,
            )
            if detail
        )
        return await finish_assessment(with_prior(DbaSufficiencyAssessment.model_validate(
            {
                **deterministic.model_dump(mode="python"),
                "status": assessed_status,
                "gaps": tuple((*deterministic.gaps, *semantic_gaps)),
                "reasons": tuple(
                    dict.fromkeys(
                        (*deterministic.reasons, investigation.reason)
                    )
                ),
                "clarification_question": (
                    investigation.clarification_question
                    if assessed_status
                    == SufficiencyStatus.NEEDS_CLARIFICATION
                    else None
                ),
                "investigation": investigation.model_dump(mode="python"),
            }
        )))

    async def _review_sql(self, context, assessment, task_frame, *, on_text_delta=None):
        """一次推理同时完成诊断和补证决策，已校验结果持久化后直接交付。"""
        answer_context = dict(context.plan_snapshot.get("answer_context") or {})
        database_type = str(dict(context.plan_snapshot.get("capability_snapshot") or {}).get("database_type") or "").upper()
        if build_sql_evidence_bundle(task_frame=task_frame, database_type=database_type, evidence=assessment.evidence) is None:
            return assessment
        previous = None
        try:
            raw = answer_context.get("sql_checkpoint")
            previous = SqlDiagnosticCheckpoint.model_validate(raw) if raw else None
            if previous and reusable_checkpoint(previous, task_frame=task_frame, database_type=database_type,
                                                evidence=assessment.evidence, current_only=False) is None:
                previous = None
        except (ValueError, TypeError):
            previous = None
        checkpoint = previous
        error = None
        record = None
        from aiops_agent.application.diagnosis.answer_stream import AnswerStreamCapture
        capture = AnswerStreamCapture(run_id=context.run_id, callback=on_text_delta)
        narrative = None
        try:
            if self._model is None or self._prompts is None:
                error = "SQL_DIAGNOSIS_MODEL_UNAVAILABLE"
            elif reusable_checkpoint(previous, task_frame=task_frame, database_type=database_type, evidence=assessment.evidence) is None:
                checkpoint = await generate_sql_review(context=context, task_frame=task_frame, database_type=database_type,
                    evidence=assessment.evidence, gaps=assessment.gaps, model=self._model, prompts=self._prompts, previous=previous,
                    on_text_delta=capture.on_delta if on_text_delta is not None else None)
            if checkpoint is not None and error is None:
                bundle = build_sql_evidence_bundle(task_frame=task_frame, database_type=database_type, evidence=assessment.evidence)
                record = freeze_investigation(draft=sql_investigation_draft(checkpoint.draft, "当前选定 SQL", bundle["subjects"]),
                    evidence=assessment.evidence, context=context, gaps=assessment.gaps)
        except (AIOpsModelError, ValueError, TypeError, LookupError) as exc:
            narrative = capture.snapshot(complete=checkpoint is not previous or getattr(exc, "answer_complete", False),
                notice="模型原文已保留；SQL 诊断核验未完成，不作为已核验结论或执行授权。")
            checkpoint = previous
            error = getattr(exc, "code", "SQL_DIAGNOSIS_VALIDATION_FAILED")
            if isinstance(exc, ValidationError):
                validation_detail = exc.errors(include_input=False, include_context=False)
            elif isinstance(exc, AIOpsModelError):
                validation_detail = []
            else:
                # 未结构化异常可能携带上游原文，只记录类型，不展开敏感输入。
                validation_detail = [{"type": type(exc).__name__}]
            logger.warning(
                "SQL 阶段诊断未完成，保留可核验检查点：task_id={} code={} validation={}",
                context.task_id, error, json.dumps(validation_detail, ensure_ascii=False),
            )
        current = checkpoint is not None and error is None
        draft = checkpoint.draft if current else None
        requests = draft.next_evidence if draft else ()
        if draft and draft.oracle_evidence_requests:
            from aiops_agent.application.diagnosis.oracle_sql_evidence import (
                authorized_oracle_sql_tools, pending_oracle_sql_actions,
            )
            capability = dict(context.plan_snapshot.get("capability_snapshot") or {})
            pending = pending_oracle_sql_actions(
                task_frame=task_frame, database_type=database_type, evidence=assessment.evidence, gaps=assessment.gaps,
                available_tool_ids=authorized_oracle_sql_tools(capability), requests=draft.oracle_evidence_requests,
                prior_actions=tuple(dict(answer_context.get("investigation_plan") or {}).get("actions") or ()),
                remaining_seconds=(work_deadline(datetime.fromisoformat(context.deadline_at),
                    answer_reserve_seconds=self._diagnosis_config.answer_reserve_seconds) - datetime.now(UTC)).total_seconds()
                    if getattr(context, "deadline_at", None) else None,
            )
            if pending:
                requests = (*requests, *(request.reason for request in draft.oracle_evidence_requests))
        complete = bool(record and record.stop_reason == "GOAL_ANSWERED") and not any(gap.code in {
            "COMPLETION_REQUIREMENT_UNSATISFIED", "SQL_COMPARISON_INCOMPLETE", "SQL_SUBJECT_EVIDENCE_UNMATCHED",
        } for gap in assessment.gaps)
        status = SufficiencyStatus.ANSWERABLE if complete else (
            assessment.status if not current and assessment.status != SufficiencyStatus.ANSWERABLE else SufficiencyStatus.PARTIAL
        )
        # 正文是本轮交付终点；缺口保留为后续建议，不在用户阅读后再次调用模型。
        delivered = bool(narrative and narrative.markdown or checkpoint and checkpoint.answer_markdown)
        return assessment.model_copy(update={
            "status": status, "sql_checkpoint": checkpoint, "sql_diagnosis_error": error,
            "answer_narrative": narrative,
            "gaps": (*assessment.gaps, *(TurnEvidenceGap(source_id="sql.diagnosis", step_id=f"next-{index}",
                code="SQL_DIAGNOSIS_KEY_EVIDENCE", detail=request, retryable=True) for index, request in enumerate(requests, 1))),
            "investigation": InvestigationAssessment(
                round_no=int(context.plan_snapshot.get("revision_no") or 1), sufficiency_status=status,
                next_action="REPLAN" if requests and not delivered else "ANSWER", progress_made=current,
                remaining_unknowns=draft.unresolved_questions if draft else (), evidence_gaps=requests,
                clarification_question=None, reason=draft.summary if draft else "诊断阶段未完成，交付已取得的局部结果，不重复调用失败阶段。",
            ),
        })

    @staticmethod
    def _incomplete_model_assessment(
        deterministic: DbaSufficiencyAssessment,
    ) -> DbaSufficiencyAssessment:
        """把不能安全展示的模型评估转为可恢复的证据不足结果。"""
        return DbaSufficiencyAssessment(
            status=SufficiencyStatus.NEEDS_EVIDENCE,
            evidence=deterministic.evidence,
            gaps=(
                *deterministic.gaps,
                TurnEvidenceGap(
                    source_id="investigation.assessment",
                    step_id="model-output",
                    code="INVESTIGATION_ASSESSMENT_INCOMPLETE",
                    detail="调查评估未生成符合契约的澄清问题",
                    retryable=False,
                ),
            ),
            reasons=tuple(
                dict.fromkeys(
                    (*deterministic.reasons, "调查评估结果不完整，无法安全形成结论")
                )
            ),
        )

    @staticmethod
    def _exacheck_upload_fact(artifact: dict) -> TurnEvidenceFact | None:
        """把用户上传的 ExaCheck HTML 抽成检查事实，不执行官方脚本。"""
        payload = dict(artifact.get("payload") or {})
        if str(payload.get("report_kind") or "") != EXACHECK_REPORT_KIND:
            return None
        facts = dict(payload.get("structured_facts") or {})
        columns = tuple(
            str(name)
            for name in (facts.get("columns") or EXACHECK_FACT_COLUMNS)
            if str(name)
        )
        rows = tuple(
            tuple(row)
            for row in (facts.get("rows") or ())
            if isinstance(row, (list, tuple))
        )
        artifact_id = str(artifact["artifact_id"])
        return TurnEvidenceFact(
            evidence_ref=f"artifact:{artifact_id}#exacheck-report",
            artifact_id=artifact_id,
            source_id="user.uploaded-exacheck-report",
            step_id="upload",
            tool_id=EXACHECK_FACT_TOOL_ID,
            trust_level="USER_PROVIDED",
            measurement_semantics=MeasurementSemantics.NOT_APPLICABLE,
            presentation_kind="TABLE",
            captured_at=datetime.now().isoformat(),
            columns=tuple(
                {"name": name, "logical_type": "STRING"}
                for name in columns
            ),
            rows=rows,
            row_count=len(rows),
        )

    @staticmethod
    def _sqlhc_upload_fact(artifact: dict) -> TurnEvidenceFact | None:
        """把用户上传的 SQLHC HTML 抽成补证事实，不替代在线取证。"""
        payload = dict(artifact.get("payload") or {})
        if str(payload.get("report_kind") or "") != SQLHC_REPORT_KIND:
            return None
        facts = dict(payload.get("structured_facts") or {})
        columns = tuple(
            str(name)
            for name in (facts.get("columns") or SQLHC_FACT_COLUMNS)
            if str(name)
        )
        rows = tuple(
            tuple(row)
            for row in (facts.get("rows") or ())
            if isinstance(row, (list, tuple))
        )
        artifact_id = str(artifact["artifact_id"])
        return TurnEvidenceFact(
            evidence_ref=f"artifact:{artifact_id}#sqlhc-report",
            artifact_id=artifact_id,
            source_id="user.uploaded-sqlhc-report",
            step_id="upload",
            tool_id=SQLHC_FACT_TOOL_ID,
            trust_level="USER_PROVIDED",
            measurement_semantics=MeasurementSemantics.NOT_APPLICABLE,
            presentation_kind="TABLE",
            captured_at=datetime.now().isoformat(),
            columns=tuple(
                {"name": name, "logical_type": "STRING"}
                for name in columns
            ),
            rows=rows,
            row_count=len(rows),
        )

    @staticmethod
    def _monitoring_fact(
        *,
        artifact_id: str,
        result: ObservationSet,
        forecast_horizon_days: float | None = None,
        visualization_profile_id: str | None = None,
    ) -> TurnEvidenceFact | None:
        """把同一监控源的多指标时间序列压缩为一个可折叠事实。"""
        from aiops_agent.application.diagnosis.monitoring_calculations import build_monitoring_rows
        from aiops_agent.application.diagnosis.physical_identity import source_identity_witnesses
        rows, warnings, series_computations = build_monitoring_rows(
            artifact_id=artifact_id, result=result, forecast_horizon_days=forecast_horizon_days,
        )
        if not rows:
            return None
        columns = (
            {"name": "metric_code", "logical_type": "STRING"},
            {"name": "dimensions", "logical_type": "STRING"},
            {"name": "latest", "logical_type": "DECIMAL"},
            {"name": "average", "logical_type": "DECIMAL"},
            {"name": "maximum", "logical_type": "DECIMAL"},
            {"name": "unit", "logical_type": "STRING"},
            {"name": "window_start", "logical_type": "DATETIME"},
            {"name": "window_end", "logical_type": "DATETIME"},
            {"name": "coverage_ratio", "logical_type": "DECIMAL"},
            {"name": "first", "logical_type": "DECIMAL"},
            {"name": "minimum", "logical_type": "DECIMAL"},
            {"name": "change", "logical_type": "DECIMAL"},
            {"name": "change_per_day", "logical_type": "DECIMAL"},
            {
                "name": "trend_slope_per_day",
                "logical_type": "DECIMAL",
            },
            {
                "name": "positive_change_ratio",
                "logical_type": "DECIMAL",
            },
            {"name": "sample_count", "logical_type": "INTEGER"},
            {
                "name": "representative_sample_count",
                "logical_type": "INTEGER",
            },
            {"name": "history_elapsed_days", "logical_type": "DECIMAL"},
            {"name": "forecast_confidence", "logical_type": "STRING"},
            {
                "name": "forecast_horizon_days",
                "logical_type": "DECIMAL",
            },
            {"name": "forecast_change", "logical_type": "DECIMAL"},
            {"name": "forecast_value", "logical_type": "DECIMAL"},
            {
                "name": "forecast_utilization_percent",
                "logical_type": "DECIMAL",
            },
            {
                "name": "estimated_days_to_limit",
                "logical_type": "DECIMAL",
            },
            {"name": "semantic_role", "logical_type": "STRING"},
            {"name": "value_kind", "logical_type": "STRING"},
            {"name": "daily_points", "logical_type": "STRING"},
            {"name": "sample_p95", "logical_type": "DECIMAL"},
        )
        visualizations = AIOpsChartSelectionPolicy.compile(
            profile_id=visualization_profile_id,
            artifact_id=artifact_id,
            result=result,
            apply_policy=False,
        )
        return TurnEvidenceFact(
            evidence_ref=f"artifact:{artifact_id}#prometheus",
            artifact_id=artifact_id,
            source_id="monitoring.overview",
            step_id="prometheus",
            tool_id="metric.query_range",
            measurement_semantics=MeasurementSemantics.HISTORICAL_SAMPLES,
            presentation_kind=(
                "TABLE_AND_CHART" if visualizations else "TABLE"
            ),
            captured_at=result.collected_at.isoformat(),
            columns=columns,
            rows=tuple(rows),
            row_count=len(rows),
            truncated=any(item.truncated for item in result.observations) or any("BUDGET_EXCEEDED" in item for item in warnings),
            warnings=tuple(dict.fromkeys(warnings)),
            visualizations=visualizations,
            provenance=monitoring_provenance(result),
            series_computations=series_computations,
            source_identity_witnesses=source_identity_witnesses(artifact_id=artifact_id, result=result),
        )

_INHERITED_EVIDENCE_TOOLS = {
    "source.run.final-artifact",
    "source.situation.signal-events",
}
_HTML_REPORT_LABELS = {
    "db.oracle.awr.report": "下载原生 AWR 报告",
    "db.oracle.awr.diff_report": "下载原生 AWR 对比报告",
    "db.oracle.ash.report": "下载原生 ASH 报告",
    "db.oracle.sql_monitor.report": "下载原生 SQL Monitor 报告",
}
_ACTION_ID_RE = re.compile(r"^a[0-9]+$")


class DbaAnswerComposeHandler:
    """模型写自然语言，表格和图表由服务端从已验证证据生成。"""

    def __init__(self, *, model_client, prompts, diagnosis_config=None) -> None:
        self._model = model_client
        self._prompts = prompts
        self._diagnosis_config = diagnosis_config or AIOpsDiagnosisConfig()

    async def execute(self, context: TaskExecutionContext, *, on_text_delta=None) -> AIOpsTurnResult:
        from aiops_agent.application.inspections.sql_reviews import review_inspection_sql
        inspection = dict(dict(context.plan_snapshot.get("client_metadata") or {}).get("inspection") or {})
        if context.trigger_type != "SCHEDULE" or not any(
            step.get("tool_id") == "db.sql.problem_candidates" for step in inspection.get("evidence_steps") or ()
        ):
            return await self._execute(context, on_text_delta=on_text_delta)
        assessment = self._assessment(context.input_artifacts)
        if assessment.status in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION}:
            return self._waiting_result(assessment, context)
        reviews = await review_inspection_sql(
            context=context, result=assessment, model=self._model, prompts=self._prompts,
            concurrency=self._diagnosis_config.inspection_sql_review_concurrency,
        )
        blocks = self._assemble_blocks(context=context, assessment=assessment,
            markdown="巡检事实按冻结规则形成结论，问题 SQL 的逐条初步分析与建议见正式巡检报告。")
        return AIOpsTurnResult(
            status="COMPLETED" if assessment.status == SufficiencyStatus.ANSWERABLE else "PARTIAL",
            sufficiency_status=assessment.status, blocks=tuple(blocks),
            evidence=assessment.evidence, evidence_gaps=assessment.gaps,
            assessment_reasons=assessment.reasons, inspection_sql_reviews=reviews,
        )

    async def _execute(self, context: TaskExecutionContext, *, on_text_delta=None) -> AIOpsTurnResult:
        assessment = self._assessment(context.input_artifacts)
        proposal_summary = self._proposal_summary(context.input_artifacts)
        task_frame = dict(dict(context.plan_snapshot.get("answer_context") or {}).get("task_frame") or {})
        if native_report_spec(task_frame) and assessment.status not in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION}:
            return await self._native_report_answer(assessment, context, on_text_delta=on_text_delta)
        kind = direct_list_result_kind(task_frame)
        if kind and assessment.status not in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION}:
            return self._direct_list_result(kind, assessment, context)
        if assessment.status not in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION, SufficiencyStatus.CAPABILITY_UNAVAILABLE}:
            sql_result = await self._single_sql_evidence_result(context, assessment)
            if sql_result is not None:
                return sql_result
        waiting_status = assessment.status in {
            SufficiencyStatus.NEEDS_CLARIFICATION,
            SufficiencyStatus.NEEDS_EVIDENCE,
            SufficiencyStatus.CAPABILITY_UNAVAILABLE,
        }
        if assessment.status == SufficiencyStatus.UNSAFE or (
            waiting_status and not self._is_implementation_runbook(context)
        ):
            return self._waiting_result(assessment, context)

        answer_context = dict(context.plan_snapshot.get("answer_context", {}))
        if self._is_implementation_runbook(context):
            markdown = self._implementation_runbook_summary(assessment)
            blocks = self._assemble_blocks(
                context=context,
                assessment=assessment,
                markdown=markdown,
            )
            return AIOpsTurnResult(
                status=(
                    "COMPLETED"
                    if assessment.status == SufficiencyStatus.ANSWERABLE
                    else "PARTIAL"
                ),
                sufficiency_status=assessment.status,
                blocks=tuple(blocks),
                evidence=assessment.evidence,
                evidence_gaps=assessment.gaps,
                assessment_reasons=assessment.reasons,
            )
        diagnosis = self._is_diagnosis_turn(context)
        if diagnosis:
            compilation = compile_findings(
                assessment.evidence,
                database_type=str(
                    dict(context.plan_snapshot.get("target") or {}).get(
                        "db_type",
                        dict(
                            context.plan_snapshot.get("capability_snapshot") or {}
                        ).get("database_type", "ORACLE"),
                    )
                ),
                target_id=str(context.target_id or "") or None,
            )
            receipt = None
            native_markdown = None
            diagnosis_failed = False
            from aiops_agent.application.diagnosis.answer_stream import AnswerStreamCapture, narrative_payload
            capture = AnswerStreamCapture(run_id=context.run_id, callback=on_text_delta)
            narrative = None
            result = None
            try:
                if self._model is None or self._prompts is None:
                    raise AIOpsModelError("MODEL_CONFIGURATION_REQUIRED")
                prompt = await self._prompts.resolve(
                    "diagnosis_answer_compose",
                    frozen_prompts=dict(answer_context["prompts"]),
                )
                result = await self._model.generate_structured(
                    **({"text_field": "answer_markdown", "on_text_delta": capture.on_delta} if on_text_delta is not None else {}),
                    purpose="aiops.dba-diagnosis-answer-compose",
                    output_model=DiagnosisStreamResponse if on_text_delta is not None else DiagnosisAnswerDraft,
                    model_snapshot=dict(answer_context["model"]),
                    prompt_ref={**prompt.ref(), "content": prompt.content},
                    input_payload=self._diagnosis_model_input(
                        context=context,
                        assessment=assessment,
                        compilation=compilation,
                        proposal_summary=proposal_summary,
                    ),
                    deadline=self._answer_deadline(context.deadline_at),
                    idempotency_key=(
                        f"turn:{context.run_id}:diagnosis-answer:{context.attempt}"
                    ),
                )
                native_markdown = getattr(result.output, "answer_markdown", None)
                receipt = result.receipt.model_dump(mode="json")
                draft = DiagnosisAnswerDraft.model_validate(result.output.model_dump(exclude={"answer_markdown"}))
                record = freeze_investigation(
                    draft=draft, evidence=assessment.evidence, context=context, gaps=assessment.gaps,
                )
                narrative = capture.snapshot(complete=True, verified=True)
            except (AIOpsModelError, ValidationError, ValueError, LookupError) as exc:
                diagnosis_failed = True
                native_markdown = native_markdown or capture.text or None
                narrative = capture.snapshot(complete=result is not None or getattr(exc, "answer_complete", False),
                    notice="模型原文已保留；结构化证据核验未完成，不作为已核验结论或执行授权。")
                logger.warning("诊断回答未完成，保留已采集证据：task_id={} error_type={} error_code={}",
                               context.task_id, type(exc).__name__, getattr(exc, "code", "DIAGNOSIS_VALIDATION_FAILED"))
                code = getattr(exc, "code", "DIAGNOSIS_VALIDATION_FAILED")
                if code == "MODEL_DEADLINE_EXCEEDED":
                    failure_reason = "诊断模型未能在本轮执行预算内完成回答；已采集的证据仍保留，这不是证据校验失败。"
                elif code == "MODEL_CONFIGURATION_REQUIRED":
                    failure_reason = "尚未配置诊断模型或 Prompt，无法形成诊断回答；已采集的证据仍保留。"
                elif code in {"MODEL_SERVICE_UNAVAILABLE", "MODEL_STREAM_INTERRUPTED"}:
                    failure_reason = "诊断模型服务暂不可用或响应中断，尚未形成完整可核验的回答。"
                elif code == "MODEL_OUTPUT_INVALID":
                    failure_reason = "诊断模型返回内容不符合结构化回答合同，未作为正式结论发布。"
                else:
                    failure_reason = "诊断回答未通过结构或证据引用校验，未核验内容未作为正式结论发布。"
                assessment = assessment.model_copy(update={"gaps": (*assessment.gaps, TurnEvidenceGap(
                    source_id="diagnosis.answer", code=code, detail=failure_reason,
                    retryable=code in {"MODEL_DEADLINE_EXCEEDED", "MODEL_SERVICE_UNAVAILABLE", "MODEL_STREAM_INTERRUPTED"},
                ))})
                draft = DiagnosisAnswerDraft(
                    claims=({
                        "claim_id": "c1", "kind": "INTERPRETATION", "subject": "当前调查",
                        "statement": "本次已采集的证据仍可查看，但原因判断与处置方案尚未完成。",
                        "level": "UNKNOWN", "applicable_time": "本轮采集范围",
                        "reasoning": failure_reason,
                        "limitations": ("不能据此确认根因或声称问题已解决。",),
                    },),
                    unresolved_questions=("需基于已有证据重新形成可核验判断；无需因此重跑数据库取证。",),
                    goal_satisfied=False,
                )
                record = freeze_investigation(
                    draft=draft, evidence=assessment.evidence, context=context, gaps=assessment.gaps,
                )
            analysis_markdown, solution_markdown, evidence_refs = render_investigation(record)
            if diagnosis_failed:
                from aiops_agent.application.diagnosis.observed_result import observed_facts_markdown
                analysis_markdown += "\n\n" + observed_facts_markdown(assessment.evidence, assessment.gaps)
                evidence_refs = tuple(fact.evidence_ref for fact in assessment.evidence if fact.trust_level == "SOURCE_VERIFIED")
            blocks = self._assemble_blocks(
                context=context,
                assessment=assessment,
                compilation=compilation,
                analysis_markdown=analysis_markdown,
                solution_markdown=solution_markdown,
                evidence_refs=evidence_refs,
            )
            if native_markdown:
                blocks = [block for block in blocks if block.block_type not in {AnswerBlockType.ANALYSIS_MARKDOWN, AnswerBlockType.SOLUTION_MARKDOWN}]
                blocks.insert(0, TurnAnswerBlock(
                    block_type=AnswerBlockType.MARKDOWN, schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                    payload=narrative_payload(narrative) if narrative else {"markdown": native_markdown, "raw_model_output": True},
                    evidence_refs=() if diagnosis_failed else evidence_refs,
                ))
            status = (
                "COMPLETED"
                if record.stop_reason == "GOAL_ANSWERED" and assessment.status == SufficiencyStatus.ANSWERABLE
                else "PARTIAL"
            )
            if record.runbook is not None:
                index = next((index for index, block in enumerate(blocks) if block.block_type == AnswerBlockType.EVIDENCE_REQUEST), len(blocks))
                blocks.insert(index, self._record_runbook_block(record))
            return AIOpsTurnResult(
                status=status,
                sufficiency_status=assessment.status,
                blocks=tuple(blocks),
                evidence=assessment.evidence,
                evidence_gaps=assessment.gaps,
                assessment_reasons=assessment.reasons,
                model_receipt=receipt,
                investigation_record=record,
                answer_streamed=bool(native_markdown and on_text_delta is not None),
            )

        prompt = await self._prompts.resolve(
            "answer_compose",
            frozen_prompts=dict(answer_context["prompts"]),
        )
        model_input = {
            "question": str(answer_context.get("question", "")),
            "target_presentation": target_answer_presentation(context),
            "number_presentation": NUMBER_PRESENTATION_POLICY,
            "input_envelope": dict(
                answer_context.get("input_envelope", {})
            ),
            "task_frame": dict(answer_context.get("task_frame", {})),
            "sufficiency": self._model_assessment_payload(assessment),
            "proposal_summary": proposal_summary,
        }
        model_input["user_facing_dictionary"] = dictionary_for_payload(
            model_input
        )
        result = await self._model.generate_structured(
            purpose="aiops.dba-answer-compose",
            output_model=DbaAnswerDraft,
            model_snapshot=dict(answer_context["model"]),
            prompt_ref={**prompt.ref(), "content": prompt.content},
            input_payload=model_input,
            deadline=self._deadline(context.deadline_at),
            idempotency_key=f"turn:{context.run_id}:answer:{context.attempt}",
        )
        draft = DbaAnswerDraft.model_validate(result.output)
        self._validate_evidence_refs(draft.evidence_refs, assessment)
        blocks = self._assemble_blocks(
            context=context,
            assessment=assessment,
            markdown=draft.markdown,
            evidence_refs=draft.evidence_refs,
        )
        status = (
            "COMPLETED"
            if assessment.status == SufficiencyStatus.ANSWERABLE
            else "PARTIAL"
        )
        return AIOpsTurnResult(
            status=status,
            sufficiency_status=assessment.status,
            blocks=tuple(blocks),
            evidence=assessment.evidence,
            evidence_gaps=assessment.gaps,
            assessment_reasons=assessment.reasons,
            model_receipt=result.receipt.model_dump(mode="json"),
        )

    async def _native_report_answer(self, assessment, context, *, on_text_delta=None):
        """文件与分析分开交付；模型仅流式生成一次正文，不再重新规划或重写。"""
        result = self._native_report_result(assessment, context)
        answer = dict(context.plan_snapshot.get("answer_context") or {})
        frame = dict(answer.get("task_frame") or {})
        if not dict(frame.get("subject_ref") or {}).get("report_analysis_requested"):
            return result
        from aiops_agent.application.diagnosis.awr_facts import AWR_FACT_TOOL_IDS, summarize_awr_facts
        from aiops_agent.ports.model import ModelTextDelta
        from aiops_agent.application.diagnosis.answer_stream import AnswerStreamCapture
        facts = tuple(fact for fact in assessment.evidence if fact.tool_id in AWR_FACT_TOOL_IDS
            and fact.trust_level == "SOURCE_VERIFIED" and fact.followup_run_id is None)
        prefix = result.blocks[0].payload["markdown"]
        capture = AnswerStreamCapture(run_id=context.run_id, callback=on_text_delta)
        labels = {f"E{index}": fact.evidence_ref for index, fact in enumerate(facts, start=1)}
        pending = ""
        prefix_streamed = False
        notice = None
        complete = False
        try:
            if result.status != "COMPLETED" or any(gap.code == "COMPLETION_REQUIREMENT_UNSATISFIED" for gap in assessment.gaps) or not facts:
                raise AIOpsModelError("REPORT_ANALYSIS_EVIDENCE_MISSING")
            if self._model is None or self._prompts is None:
                raise AIOpsModelError("MODEL_CONFIGURATION_REQUIRED")
            prompt = await self._prompts.resolve("answer_stream", frozen_prompts=dict(answer.get("prompts") or {}))
            if on_text_delta:
                await on_text_delta(ModelTextDelta(delta=prefix + "\n\n"))
                prefix_streamed = True
            async for delta in self._model.stream_text(
                purpose="aiops.native-report-analysis", model_snapshot=dict(answer["model"]),
                prompt_ref={**prompt.ref(), "content": prompt.content},
                input_payload={
                    "question": answer.get("question"), "target_presentation": target_answer_presentation(context),
                    "task_frame": frame, "number_presentation": NUMBER_PRESENTATION_POLICY,
                    "awr_fact_summary": summarize_awr_facts(facts).as_dict(),
                    "report_windows": [{"tool_id": action.get("tool_id"), "input": action.get("input")}
                        for action in dict(answer.get("investigation_plan") or {}).get("actions", ())
                        if action.get("tool_id") in AWR_FACT_TOOL_IDS],
                    "evidence": [{"label": label, **fact.model_dump(mode="json")} for label, fact in zip(labels, facts)],
                    "allowed_citation_labels": list(labels),
                    "evidence_gaps": [gap.model_dump(mode="json") for gap in assessment.gaps],
                    "report_delivery": prefix,
                    "output_policy": "正式报告文件已由服务端交付。仅根据结构化事实，用 DBA 专业口吻直接回答用户要求的窗口分析与对比；明确基准和比较时间，给出负载、等待、热点 SQL 的变化及判断。不得解析 HTML，不生成实施文档，不索取已经采集的证据，不改写交付状态。不输出内部 UUID 或原始长小数。",
                }, deadline=self._answer_deadline(context.deadline_at),
                idempotency_key=f"turn:{context.run_id}:report-analysis:{context.attempt}",
            ):
                if delta:
                    visible, pending, _ = self._filter_citation_delta(pending + delta, labels=labels)
                    await capture.on_delta(ModelTextDelta(delta=visible))
            visible, pending, _ = self._filter_citation_delta(pending, labels=labels, final=True)
            await capture.on_delta(ModelTextDelta(delta=visible))
            if not capture.text.strip():
                raise AIOpsModelError("MODEL_OUTPUT_EMPTY")
            complete = True
        except (AIOpsModelError, ValueError, LookupError, TimeoutError) as exc:
            code = getattr(exc, "code", "MODEL_STREAM_INTERRUPTED")
            notice = "报告文件保留；分析所需的窗口事实未采集完整。" if code == "REPORT_ANALYSIS_EVIDENCE_MISSING" else "报告文件及已输出的分析正文保留；本轮分析未完整完成。"
        markdown = prefix + ("\n\n" + capture.text if capture.text or prefix_streamed else "")
        block = result.blocks[0].model_copy(update={
            "payload": {"markdown": markdown, "generation_status": "COMPLETED" if complete else "INTERRUPTED", "answer_notice": notice},
            "evidence_refs": tuple(dict.fromkeys((*result.blocks[0].evidence_refs, *(fact.evidence_ref for fact in facts)))),
        })
        return result.model_copy(update={
            "status": "COMPLETED" if complete else "PARTIAL",
            "blocks": (block, *result.blocks[1:]), "answer_streamed": bool(on_text_delta),
            "assessment_reasons": (*result.assessment_reasons, *((notice,) if notice else ())),
        })

    @staticmethod
    def _native_report_result(assessment: DbaSufficiencyAssessment, context: TaskExecutionContext) -> AIOpsTurnResult:
        """原生报告直接交付，不生成根因分析、解决方案或实施命令。"""
        from collections import Counter
        answer = dict(context.plan_snapshot.get("answer_context") or {})
        _, primary_tool, title = native_report_spec(dict(answer.get("task_frame") or {}))
        from aiops_agent.application.native_reports import NATIVE_REPORT_TOOLS
        actions = tuple(dict(answer.get("investigation_plan") or {}).get("actions") or ())
        expected = Counter(action["tool_id"] for action in actions
            if action.get("tool_id") in NATIVE_REPORT_TOOLS and not action.get("optional"))
        expected[primary_tool] = max(1, expected[primary_tool])
        valid = tuple({fact.evidence_ref: fact for fact in assessment.evidence
            if fact.tool_id in NATIVE_REPORT_TOOLS and complete_report_fact(fact)}.values())
        obtained = Counter(fact.tool_id for fact in valid)
        report_steps = {action["action_id"] for action in actions if action.get("action_id") and action.get("tool_id") in expected}
        failures = tuple(gap for gap in assessment.gaps
            if gap.source_id in expected or gap.step_id in report_steps)
        completed = not failures and all(obtained[tool] >= count for tool, count in expected.items())
        if completed:
            markdown = f"{title}已生成，可下载原生 HTML 文件。"
        else:
            markdown = f"{title}未生成完整交付文件。"
            if obtained[primary_tool]:
                markdown = f"{title}已生成，但配套报告尚未全部完成。"
            snapshot_gaps = tuple(gap for gap in assessment.gaps if gap.source_id == "db.oracle.awr.snapshots")
            if snapshot_gaps:
                markdown += "原因：" + "；".join(dict.fromkeys(display_text(gap.detail) for gap in snapshot_gaps)) + "。"
            elif any(gap.code == "PRIVILEGE_MISSING" for gap in failures):
                markdown += ("当前目标库诊断账号缺少 SYS.DBMS_WORKLOAD_REPOSITORY 包的 EXECUTE 权限。"
                    "请 DBA 在所连接的目标容器核实并授予该账号所需的报告包执行权限后重试。")
            elif failures:
                markdown += "原因：" + "；".join(dict.fromkeys(display_text(gap.detail) for gap in failures)) + "。"
            elif any(fact.tool_id in expected and not complete_report_fact(fact) for fact in assessment.evidence):
                markdown += "数据库返回的报告正文为空、已截断或不完整，不能作为可下载的正式报告。"
            else:
                relevant = tuple(gap for gap in assessment.gaps
                    if gap.source_id != "investigation.assessment")
                markdown += ("原因：" + "；".join(dict.fromkeys(display_text(gap.detail) for gap in relevant)) + "。"
                    if relevant else "尚未取得数据库返回的完整原生报告，请检查快照选择及报告执行回执。")
            if valid:
                markdown += "已成功生成的报告仍保留在下方下载区。"
        blocks = [TurnAnswerBlock(block_type=AnswerBlockType.MARKDOWN,
            schema_version="AIOPS_MARKDOWN_BLOCK.v1", payload={"markdown": markdown},
            evidence_refs=tuple(fact.evidence_ref for fact in valid))]
        links = DbaAnswerComposeHandler._report_artifact_links_block(valid, context)
        if links:
            blocks.append(links)
        return AIOpsTurnResult(status="COMPLETED" if completed else "PARTIAL",
            sufficiency_status=SufficiencyStatus.ANSWERABLE if completed else SufficiencyStatus.PARTIAL if valid else SufficiencyStatus.NEEDS_EVIDENCE,
            blocks=tuple(blocks), evidence=assessment.evidence, evidence_gaps=assessment.gaps,
            assessment_reasons=assessment.reasons)

    @staticmethod
    def _direct_list_result(kind: str, assessment: DbaSufficiencyAssessment, context: TaskExecutionContext | None = None) -> AIOpsTurnResult:
        """列表事实和口径由服务端直接生成，模型不能改写排名或时间。"""
        if kind == "TOP_SQL_LIST":
            fact = _top_sql_primary_fact(assessment.evidence, kind)
        else:
            tool_ids = _PRIMARY_RESULT_SPECS[kind]["tool_ids"]
            fact = next(
                (item for item in assessment.evidence
                 if item.tool_id in tool_ids and item.presentation_kind in {"TABLE", "TABLE_AND_CHART"}),
                None,
            )
        if kind == "TOP_SQL_LIST":
            if fact is None:
                message = "请求窗口内的 Top SQL 排名暂不可用；未取得可用的窗口证据，不能推断窗口内没有 SQL。"
                codes = {gap.code for gap in assessment.gaps if gap.source_id == "workload.sql.top_window"}
                if "COLLECTION_DISABLED" in codes:
                    message += "周期 SQL 快照未启用；请在 Target 采集配置中启用并发布，积累覆盖所需窗口的快照后重试。"
                elif "COLLECTION_FAILED" in codes:
                    failure = next(gap for gap in assessment.gaps if gap.source_id == "workload.sql.top_window" and gap.code == "COLLECTION_FAILED")
                    message += f"周期采集存在运行错误：{failure.detail}。请先恢复采集，不能仅靠等待快照恢复。"
                elif "INSUFFICIENT_SNAPSHOTS" in codes:
                    message += "可比较快照不足；请确认采集正常，待快照覆盖所需窗口后重试。"
                else:
                    message += "请查看证据缺口。"
            elif fact.tool_id == "workload.sql.top_window":
                message = (
                    "下表是已跟踪热点 SQL 的窗口增量排名；实际覆盖范围和采集限制见表格说明，不能保证覆盖全部窗口热点。"
                    if fact.row_count else
                    "可比较快照中没有返回可排名的 SQL；这不证明窗口内没有 SQL 执行。实际覆盖范围和采集限制见表格说明。"
                )
            elif fact.measurement_semantics == MeasurementSemantics.CUMULATIVE_SINCE_LOAD:
                message = "请求窗口的排名不可用；下表仅为数据库累计统计参考，不能代表指定窗口增量，统计起点受重置和淘汰影响。"
            else:
                message = "请求窗口的排名不可用；下表仅为其他采样或当前活动参考，不能代表指定窗口排名。"
        elif kind == "CURRENT_SQL_LIST":
            message = (
                "下表是采集时点的当前活跃 SQL 快照。"
                if fact and fact.row_count else
                "采集时点，所选数据库未发现正在执行的 SQL。"
                if fact else "当前活跃 SQL 暂不可用，请查看证据缺口。"
            )
        else:
            message = (
                "下表是所选范围内返回的日志记录。"
                if fact and fact.row_count else
                "所选范围未返回匹配的日志记录；这不能证明不存在其他异常。"
                if fact else "日志查询结果暂不可用，请查看证据缺口。"
            )
        refs = (fact.evidence_ref,) if fact else ()
        blocks = [
            TurnAnswerBlock(
                block_type=AnswerBlockType.MARKDOWN,
                schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                payload={"markdown": message},
                evidence_refs=refs,
            )
        ]
        if fact is not None:
            blocks.extend(DbaAnswerComposeHandler._data_blocks((fact,), primary_result_kind=kind, selection_artifact_id=next((str(item["artifact_id"]) for item in context.input_artifacts if item.get("schema_version") == "DBA_SUFFICIENCY.v1" and item.get("artifact_id")), None) if context else None))
        return AIOpsTurnResult(
            status=(
                "COMPLETED"
                if fact is not None and assessment.status == SufficiencyStatus.ANSWERABLE
                and (kind != "TOP_SQL_LIST" or fact.tool_id == "workload.sql.top_window")
                else "PARTIAL"
            ),
            sufficiency_status=assessment.status,
            blocks=tuple(blocks),
            evidence=assessment.evidence,
            evidence_gaps=assessment.gaps,
            assessment_reasons=assessment.reasons,
        )

    @staticmethod
    def _database_type(context: TaskExecutionContext) -> str:
        return str(dict(context.plan_snapshot.get("capability_snapshot") or {}).get("database_type") or "").upper()

    async def _single_sql_evidence_result(
        self, context: TaskExecutionContext, assessment: DbaSufficiencyAssessment,
        *, on_text_delta=None,
    ) -> AIOpsTurnResult | None:
        task_frame = dict(self._answer_context(context).get("task_frame") or {})
        if task_frame.get("diagnostic_profile") not in {"SINGLE_SQL_PERFORMANCE", "SQL_COMPARISON"}:
            return None
        bundle = build_sql_evidence_bundle(
            task_frame=task_frame, database_type=self._database_type(context),
            evidence=assessment.evidence,
        )
        if bundle is None:
            return None
        from aiops_agent.application.diagnosis.sql_plan_presentation import plan_availability_block, matching_plan_refs, missing_plan_table_block
        matched_plans = matching_plan_refs(bundle)
        draft = None
        receipt = None
        fallback_reason = None
        record = None
        checkpoint = assessment.sql_checkpoint
        from aiops_agent.application.diagnosis.answer_stream import AnswerStreamCapture, narrative_payload
        capture = AnswerStreamCapture(run_id=context.run_id, callback=on_text_delta)
        narrative = assessment.answer_narrative
        generated = False
        try:
            draft = reusable_checkpoint(checkpoint, task_frame=task_frame, database_type=self._database_type(context), evidence=assessment.evidence)
            if (draft is None or assessment.sql_diagnosis_error) and checkpoint is not None:
                draft = reusable_checkpoint(checkpoint, task_frame=task_frame, database_type=self._database_type(context),
                                            evidence=assessment.evidence, current_only=False)
                if draft is not None:
                    draft = draft.model_copy(update={"goal_satisfied": False, "goal_assessments": (), "next_evidence": ()})
                    fallback_reason = "本轮后续取证或诊断未完成，以下保留上一阶段已核验判断及原适用时点；不将其冒充对新增证据的完整结论。"
            if draft is None and assessment.sql_diagnosis_error:
                fallback_reason = f"诊断阶段未完成（{assessment.sql_diagnosis_error}）；已停止重复生成，保留已核验观测。"
            elif (
                draft is None and narrative is None
                and not (checkpoint and checkpoint.answer_markdown)
                and self._model is not None and self._prompts is not None
            ):
                checkpoint = await generate_sql_review(context=context, task_frame=task_frame, database_type=self._database_type(context),
                    evidence=assessment.evidence, gaps=assessment.gaps, model=self._model, prompts=self._prompts,
                    on_text_delta=capture.on_delta if on_text_delta is not None else None)
                generated = True
                draft = checkpoint.draft
            if draft is not None:
                record = freeze_investigation(
                    draft=sql_investigation_draft(draft, "SQL " + str(bundle["subject"].get("query_id") or bundle["subject"].get("sql_id") or bundle["subject"].get("digest") or "当前选定语句"), bundle["subjects"]),
                    evidence=assessment.evidence, context=context, gaps=assessment.gaps,
                )
                receipt = checkpoint.model_receipt if checkpoint else None
            elif fallback_reason is None:
                fallback_reason = "诊断模型未配置；保留已核验观测，不能视为已完成根因分析。"
        except (AIOpsModelError, ValidationError, ValueError, LookupError) as exc:
            narrative = capture.snapshot(complete=generated or getattr(exc, "answer_complete", False),
                notice="模型原文已保留；SQL 诊断核验未完成，不作为已核验结论或执行授权。") or narrative
            logger.warning("SQL 诊断降级为证据摘要：task_id={} error_type={} code={}", context.task_id, type(exc).__name__, getattr(exc, "code", "EVIDENCE_VALIDATION_FAILED"))
            draft, record = None, None
            cause = f"诊断生成未完成（{exc.code}）" if isinstance(exc, AIOpsModelError) else "诊断生成未通过证据校验"
            fallback_reason = cause + "；保留已核验观测，不将生成失败解释为 SQL 故障或正常。"
        if draft is not None:
            from aiops_agent.application.diagnosis.sql_review import render_sql_review
            analysis, solution, refs = render_sql_review(draft, record)
            if fallback_reason:
                analysis = fallback_reason + "\n\n" + analysis
        else:
            record = None
            answer = build_sql_evidence_answer(
                task_frame=task_frame, database_type=self._database_type(context), evidence=assessment.evidence,
                gaps=assessment.gaps, fallback_reason=fallback_reason, matched_plan_refs=tuple(matched_plans),
            )
            if answer is None:
                return None
            analysis, solution, refs = answer.analysis, answer.solution, answer.evidence_refs
        if bundle["subject_resolution"]["status"] == "COMPARISON":
            analysis = f"已核验 {len(bundle['subjects'])} 个独立统计主体，以下分别诊断与比较，不合并其计数、计划或原因。\n\n" + analysis
        data_blocks = self._data_blocks(assessment.evidence, primary_result_kind="SINGLE_SQL_DETAIL")
        plan_blocks = [block for block in data_blocks if block.payload.get("result_kind") == "SQL_EXECUTION_PLAN"
                       and any(ref in matched_plans for ref in block.evidence_refs)]
        availability = plan_availability_block(database_type=self._database_type(context), bundle=bundle, gaps=assessment.gaps)
        if not plan_blocks:
            plan_blocks = [missing_plan_table_block(availability)]
        completed = bool(record and record.stop_reason == "GOAL_ANSWERED" and assessment.status == SufficiencyStatus.ANSWERABLE)
        if narrative is None and draft is None and checkpoint and checkpoint.answer_markdown:
            from aiops_agent.contracts.turn_answer import AnswerNarrative
            narrative = AnswerNarrative(markdown=checkpoint.answer_markdown, generation_status="COMPLETED",
                validation_status="UNVERIFIED", streamed_run_id=checkpoint.streamed_run_id,
                notice="模型正文已保留；当前证据核验未完成，不作为已核验结论或执行授权。")
        native_markdown = narrative.markdown if narrative else checkpoint.answer_markdown if draft is not None and checkpoint is not None else None
        markdown = native_markdown or f"## 分析\n\n{analysis}\n\n## 解决方案\n\n{solution}"
        blocks = [
            TurnAnswerBlock(
                block_type=AnswerBlockType.MARKDOWN,
                schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                payload={**(narrative_payload(narrative) if narrative else {"markdown": markdown, "raw_model_output": bool(native_markdown),
                         "answer_notice": fallback_reason if native_markdown else None}),
                         "sql_plan_acquisition": availability.payload["sql_plan_acquisition"],
                         "diagnosis_status": "COMPLETED" if completed else "PARTIAL" if draft else "INCOMPLETE",
                         "sql_diagnosis": draft.model_dump(mode="json") if draft else None,
                         "subject": bundle["subject"], "subject_resolution": bundle["subject_resolution"]},
                evidence_refs=() if narrative and narrative.validation_status == "UNVERIFIED" else refs,
            ),
            *plan_blocks,
        ]
        comparison_blocks = self._sql_candidate_blocks(assessment, context, comparison=True)
        blocks.extend(comparison_blocks)
        for block in data_blocks:
            if block.payload.get("result_kind") == "SQL_EXECUTION_PLAN":
                continue
            if comparison_blocks and set(block.evidence_refs) <= set(comparison_blocks[0].evidence_refs):
                continue
            if str(block.block_type) == "TABLE" and any(
                fact.source_id == "prior_turn.sql_observation" and fact.evidence_ref in block.evidence_refs
                for fact in assessment.evidence
            ):
                block = block.model_copy(update={"payload": {**block.payload, "title": f"历史观测 · {block.payload['title']}"}})
            blocks.append(block)
        reasons = tuple(dict.fromkeys((*assessment.reasons, *((fallback_reason,) if fallback_reason else ()))))
        if record is not None and record.runbook is not None:
            blocks.append(self._record_runbook_block(record))
        return AIOpsTurnResult(
            status="COMPLETED" if completed else "PARTIAL",
            sufficiency_status=assessment.status, blocks=tuple(blocks),
            evidence=assessment.evidence, evidence_gaps=assessment.gaps,
            assessment_reasons=reasons, model_receipt=receipt,
            investigation_record=record,
            answer_streamed=bool(native_markdown and (
                narrative.streamed_run_id == str(context.run_id) if narrative else checkpoint.streamed_run_id == str(context.run_id))),
        )

    async def execute_stream(self, context: TaskExecutionContext):
        """诊断 Turn 先生成结构化草稿再切块；非诊断仍走带引用的正文流。"""
        assessment = self._assessment(context.input_artifacts)
        proposal_summary = self._proposal_summary(context.input_artifacts)
        task_frame = dict(dict(context.plan_snapshot.get("answer_context") or {}).get("task_frame") or {})
        if native_report_spec(task_frame) and assessment.status not in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION}:
            if dict(task_frame.get("subject_ref") or {}).get("report_analysis_requested"):
                async for item in _model_answer_stream(context, self._execute):
                    yield item
                return
            result = self._native_report_result(assessment, context).model_copy(update={"answer_streamed": True})
            yield DbaAnswerProgress(event_type="answer.delta", event_key="answer-delta:1",
                payload={"chunk_index": 1, "delta": result.blocks[0].payload["markdown"]})
            yield result
            return
        kind = direct_list_result_kind(task_frame)
        if kind and assessment.status not in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION}:
            result = self._direct_list_result(kind, assessment, context).model_copy(update={"answer_streamed": True})
            yield DbaAnswerProgress(
                event_type="answer.delta", event_key="answer-delta:1",
                payload={"chunk_index": 1, "delta": result.blocks[0].payload["markdown"]},
            )
            yield result
            return
        if assessment.status not in {SufficiencyStatus.UNSAFE, SufficiencyStatus.NEEDS_CLARIFICATION, SufficiencyStatus.CAPABILITY_UNAVAILABLE}:
            async def compose_sql(ctx, *, on_text_delta):
                return await self._single_sql_evidence_result(ctx, assessment, on_text_delta=on_text_delta)

            sql_result = None
            async for item in _model_answer_stream(context, compose_sql):
                if isinstance(item, DbaAnswerProgress):
                    yield item
                else:
                    sql_result = item
            if sql_result is not None:
                if not sql_result.answer_streamed:
                    markdown = "\n\n".join(str(block.payload.get("markdown") or "") for block in sql_result.blocks if block.block_type == AnswerBlockType.MARKDOWN)
                    for index, delta in enumerate(self._answer_deltas(markdown), start=1):
                        yield DbaAnswerProgress(event_type="answer.delta", event_key=f"answer-delta:{index}", payload={"chunk_index": index, "delta": delta})
                yield sql_result.model_copy(update={"answer_streamed": True})
                return
        waiting_status = assessment.status in {
            SufficiencyStatus.NEEDS_CLARIFICATION,
            SufficiencyStatus.NEEDS_EVIDENCE,
            SufficiencyStatus.CAPABILITY_UNAVAILABLE,
        }
        if assessment.status == SufficiencyStatus.UNSAFE or (
            waiting_status and not self._is_implementation_runbook(context)
        ):
            result = self._waiting_result(assessment, context).model_copy(
                update={"answer_streamed": True}
            )
            markdown = str(result.blocks[0].payload.get("markdown", ""))
            for index, delta in enumerate(self._answer_deltas(markdown), start=1):
                yield DbaAnswerProgress(
                    event_type="answer.delta",
                    event_key=f"answer-delta:{index}",
                    payload={"chunk_index": index, "delta": delta},
                )
            yield result
            return

        answer_context = dict(context.plan_snapshot.get("answer_context", {}))
        if self._is_implementation_runbook(context):
            markdown = self._implementation_runbook_summary(assessment)
            yield DbaAnswerProgress(
                event_type="answer.delta",
                event_key="answer-delta:1",
                payload={"chunk_index": 1, "delta": markdown},
            )
            blocks = self._assemble_blocks(
                context=context,
                assessment=assessment,
                markdown=markdown,
            )
            yield AIOpsTurnResult(
                status=(
                    "COMPLETED"
                    if assessment.status == SufficiencyStatus.ANSWERABLE
                    else "PARTIAL"
                ),
                sufficiency_status=assessment.status,
                blocks=tuple(blocks),
                evidence=assessment.evidence,
                evidence_gaps=assessment.gaps,
                assessment_reasons=assessment.reasons,
                answer_streamed=True,
            )
            return
        if self._is_diagnosis_turn(context):
            # 正文仅生成一次；核验状态单独交付，不能把未核验正文升级为正式判断。
            yield DbaAnswerProgress(
                event_type="thinking.delta", event_key="answer-thinking:validate",
                payload={"delta": "正在校验证据判断并生成分析与方案"},
            )
            result = None
            async for item in _model_answer_stream(context, self.execute):
                if isinstance(item, DbaAnswerProgress):
                    yield item
                else:
                    result = item
            if result.answer_streamed:
                yield result
                return
            markdown = "\n\n".join(
                ({"ANALYSIS_MARKDOWN": "## 分析结论\n", "SOLUTION_MARKDOWN": "## 处理建议\n"}.get(str(block.block_type), "") + str(block.payload.get("markdown") or ""))
                for block in result.blocks
                if str(block.block_type) in {"MARKDOWN", "ANALYSIS_MARKDOWN", "SOLUTION_MARKDOWN"}
            )
            for index, delta in enumerate(self._answer_deltas(markdown), start=1):
                yield DbaAnswerProgress(
                    event_type="answer.delta", event_key=f"answer-delta:{index}",
                    payload={"chunk_index": index, "delta": delta},
                )
            yield result.model_copy(update={"answer_streamed": True})
            return

        prompt = await self._prompts.resolve(
            "answer_stream",
            frozen_prompts=dict(answer_context["prompts"]),
        )
        labels = {
            f"E{index}": fact.evidence_ref
            for index, fact in enumerate(assessment.evidence, start=1)
        }
        evidence_payload = []
        for label, fact in zip(
            labels,
            assessment.evidence,
            strict=True,
        ):
            evidence_payload.append(
                {
                    "label": label,
                    **self._compose_evidence_payload(fact),
                }
            )
        yield DbaAnswerProgress(
            event_type="thinking.delta",
            event_key="answer-thinking:compose",
            payload={
                "delta": "正在基于本轮已验证证据组织回答",
                "public_summary": "正在组织带引用的诊断回答",
            },
        )
        started = time.monotonic()
        answer = ""
        used_labels: tuple[str, ...] = ()
        validation_error = ""
        last_input_payload: dict[str, Any] = {}
        for attempt in range(1, 3):
            parts: list[str] = []
            last_input_payload = {
                "question": str(answer_context.get("question", "")),
                "target_presentation": target_answer_presentation(context),
                "number_presentation": NUMBER_PRESENTATION_POLICY,
                "input_envelope": dict(
                    answer_context.get("input_envelope", {})
                ),
                "task_frame": dict(answer_context.get("task_frame", {})),
                "sufficiency_status": str(assessment.status),
                "measurement_boundaries": _measurement_boundaries(assessment),
                "limitations": list(assessment.reasons),
                "evidence_gaps": [
                    item.model_dump(mode="json")
                    for item in assessment.gaps
                ],
                "evidence": evidence_payload,
                "proposal_summary": proposal_summary,
                "allowed_citation_labels": list(labels),
                "previous_invalid_answer": answer or None,
                "validation_error": validation_error or None,
            }
            last_input_payload["user_facing_dictionary"] = (
                dictionary_for_payload(last_input_payload)
            )
            async for chunk in self._model.stream_text(
                purpose="aiops.dba-answer-stream",
                model_snapshot=dict(answer_context["model"]),
                prompt_ref={**prompt.ref(), "content": prompt.content},
                input_payload=last_input_payload,
                deadline=self._deadline(context.deadline_at),
                idempotency_key=(
                    f"turn:{context.run_id}:answer-stream:{attempt}"
                ),
            ):
                parts.append(chunk)
            answer = "".join(parts).strip()
            try:
                used_labels = self._validate_streamed_answer(answer, labels)
                break
            except ValueError as exc:
                validation_error = str(exc)
                if attempt == 1:
                    yield DbaAnswerProgress(
                        event_type="thinking.delta",
                        event_key="answer-thinking:retry",
                        payload={
                            "delta": "回答引用未通过校验，正在重新生成",
                            "public_summary": "正在修正证据引用",
                        },
                    )
        else:
            raise ValueError("模型连续两次未生成可验证的诊断回答")

        markdown = display_text(self._strip_citation_labels(answer))
        evidence_refs = tuple(labels[label] for label in used_labels)
        for index, delta in enumerate(self._answer_deltas(markdown), start=1):
            yield DbaAnswerProgress(
                event_type="answer.delta",
                event_key=f"answer-delta:{index}",
                payload={"chunk_index": index, "delta": delta},
            )
        blocks = self._assemble_blocks(
            context=context,
            assessment=assessment,
            markdown=markdown,
            evidence_refs=evidence_refs,
        )
        yield AIOpsTurnResult(
            status=(
                "COMPLETED"
                if assessment.status == SufficiencyStatus.ANSWERABLE
                else "PARTIAL"
            ),
            sufficiency_status=assessment.status,
            blocks=tuple(blocks),
            evidence=assessment.evidence,
            evidence_gaps=assessment.gaps,
            assessment_reasons=assessment.reasons,
            answer_streamed=True,
            model_receipt={
                "purpose": "aiops.dba-answer-stream",
                "model_technical_name": answer_context["model"][
                    "technical_name"
                ],
                "model_revision": answer_context["model"]["revision"],
                **prompt.ref(),
                "input_sha256": self._hash(last_input_payload),
                "output_sha256": self._hash(answer),
                "duration_ms": int((time.monotonic() - started) * 1000),
            },
        )

    def _assemble_blocks(
        self,
        *,
        context: TaskExecutionContext,
        assessment: DbaSufficiencyAssessment,
        compilation=None,
        analysis_markdown: str | None = None,
        solution_markdown: str | None = None,
        markdown: str | None = None,
        evidence_refs: tuple[str, ...] = (),
    ) -> list[TurnAnswerBlock]:
        blocks: list[TurnAnswerBlock] = []
        diagnosis = compilation is not None
        if diagnosis:
            blocks.append(
                TurnAnswerBlock(
                    block_type=AnswerBlockType.FINDING_CARDS,
                    schema_version="AIOPS_FINDING_CARDS_BLOCK.v1",
                    payload=compilation.model_dump(mode="json"),
                    evidence_refs=tuple(
                        dict.fromkeys(
                            ref
                            for card in compilation.findings
                            for ref in card.evidence_refs
                        )
                    ),
                )
            )
            blocks.append(
                TurnAnswerBlock(
                    block_type=AnswerBlockType.ANALYSIS_MARKDOWN,
                    schema_version="AIOPS_ANALYSIS_BLOCK.v1",
                    payload={"markdown": display_text(analysis_markdown)},
                    evidence_refs=evidence_refs,
                )
            )
            blocks.append(
                TurnAnswerBlock(
                    block_type=AnswerBlockType.SOLUTION_MARKDOWN,
                    schema_version="AIOPS_SOLUTION_BLOCK.v1",
                    payload={"markdown": display_text(solution_markdown)},
                    evidence_refs=evidence_refs,
                )
            )
            fact_confirmation = self._fact_confirmation_block(
                context=context,
                compilation=compilation,
            )
            if fact_confirmation is not None:
                blocks.append(fact_confirmation)
        else:
            blocks.append(
                TurnAnswerBlock(
                    block_type=AnswerBlockType.MARKDOWN,
                    schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                    payload={"markdown": display_text(markdown)},
                    evidence_refs=evidence_refs,
                )
            )
        runbook_block = self._implementation_runbook_block(
            context=context,
            assessment=assessment,
        )
        if runbook_block is not None:
            blocks.append(runbook_block)
        if self._include_proposal(context):
            proposal_block = self._proposal_block(context.input_artifacts)
            if proposal_block is not None:
                blocks.append(proposal_block)
        html_block = self._report_artifact_links_block(
            assessment.evidence, context
        )
        if html_block is not None:
            blocks.append(html_block)
        task_frame = dict(
            self._answer_context(context).get("task_frame", {})
        )
        subject_ref = dict(task_frame.get("subject_ref") or {})
        data_blocks = list(self._data_blocks(
            assessment.evidence,
            visualization_profile_id=task_frame.get("visualization_profile_id"),
            finding_types=tuple(str(card.finding_type) for card in compilation.findings) if compilation else (),
            primary_result_kind=(
                str(subject_ref.get("primary_result_kind"))
                if subject_ref.get("primary_result_kind") else None
            ),
        ))
        if diagnosis:
            chart_blocks = [
                item
                for item in data_blocks
                if item.block_type == AnswerBlockType.CHART
            ]
            table_blocks = [
                item
                for item in data_blocks
                if item.block_type == AnswerBlockType.TABLE
            ]
            primary_tables = [
                item for item in table_blocks
                if item.payload.get("presentation_role") == "PRIMARY"
            ]
            supporting_tables = [
                item for item in table_blocks if item not in primary_tables
            ]
            blocks[1:1] = primary_tables
            blocks[2:2] = chart_blocks
            blocks.extend(supporting_tables)
        else:
            blocks.extend(data_blocks)
        evidence_request = (
            None
            if self._is_implementation_runbook(context)
            else self._evidence_request_block(assessment, context)
        )
        if evidence_request is not None:
            blocks.append(evidence_request)
        return blocks

    @staticmethod
    def _goal_catalog(task_frame):
        criteria = task_frame.get("success_criteria") or ()
        return [{"goal_id": f"g{index}", "description": value} for index, value in enumerate(criteria, start=1)] or [{"goal_id": "answer", "description": "回答当前问题"}]

    @staticmethod
    def _record_runbook_block(record):
        return TurnAnswerBlock(
            block_type=AnswerBlockType.IMPLEMENTATION_RUNBOOK,
            schema_version="AIOPS_IMPLEMENTATION_RUNBOOK_BLOCK.v3",
            payload=record.runbook.model_dump(mode="json"),
            evidence_refs=record.runbook.evidence_refs,
        )

    def _diagnosis_model_input(
        self,
        *,
        context: TaskExecutionContext,
        assessment: DbaSufficiencyAssessment,
        compilation,
        proposal_summary: dict[str, Any] | None,
    ) -> dict[str, Any]:
        answer_context = dict(context.plan_snapshot.get("answer_context", {}))
        sufficiency = self._model_assessment_payload(assessment)
        task_frame = dict(answer_context.get("task_frame", {}))
        from aiops_agent.application.diagnosis.storage_capacity import storage_capacity_resolution
        payload = {
            "storage_capacity_resolution": storage_capacity_resolution(
                task_frame=task_frame, monitoring=dict(context.plan_snapshot.get("monitoring") or {}),
                evidence=assessment.evidence,
            ),
            "question": str(answer_context.get("question", "")),
            "input_envelope": dict(answer_context.get("input_envelope", {})),
            "task_frame": task_frame,
            "storage_analysis_policy": STORAGE_ANALYSIS_POLICY if task_frame.get("visualization_profile_id") == "storage.trend" else None,
            "parent_investigation": answer_context.get("parent_investigation"),
            "goal_catalog": self._goal_catalog(task_frame),
            "workflow_kind": str(answer_context.get("workflow_kind") or ""),
            "findings": compilation.model_dump(mode="json"),
            "response_presentation": "先在 answer_markdown 中用自然 Markdown 直接回答用户问题，包含有依据的分析与针对性建议；保留模型原文，不用固定卡片模板，不重复追加通用免责声明。正文与 claims/recommendations 一致，其余结构化字段随后供正式证据核验。没有相关发现卡片时，只说明证据支持的结论及关键缺口，不解释内部卡片状态。",
            "diagnostic_completion_policy": {
                "basis": "FROZEN_TASK_SCOPE",
                "successful_empty_result": "查询成功且未截断的零行结果表示检查已完成、该查询范围内无匹配记录；没有慢SQL、阻塞、长事务或当前告警不是取证缺口。",
                "actual_gaps": "查询失败、权限不足、监控无有效采样、请求窗口未覆盖、结果截断或模型未完成仍是实际缺口，不得改写为正常。",
                "goal_assessment": "完成状态表示冻结目标是否已检查并回答，不表示必须发现故障、证明所有时段健康或实施处置；按goal_catalog逐项评估，不新增目标。",
                "historical_baseline": "仅在用户目标要求同库历史对比、性能劣化判断或SLO验证时需要相应基线。普通健康诊断缺少额外历史基线不新增完成缺口；也不能据此编造改善或劣化。",
                "empty_result_citation": "可按empty_result_reference引用$result.row_count或$result.captured_at；row_index=0仅为结果回执定位，不存在第零条业务数据。",
            },
            "number_presentation": NUMBER_PRESENTATION_POLICY,
            "target_presentation": target_answer_presentation(context),
            "sufficiency": sufficiency,
            "capacity_plan": decide_capacity_actions(
                findings=compilation.findings,
                target_facts=list(
                    context.plan_snapshot.get("target_facts") or []
                ),
            ).as_dict(),
            "awr_facts": summarize_awr_facts(assessment.evidence).as_dict(),
            "proposal_summary": (
                proposal_summary if self._include_proposal(context) else None
            ),
        }
        subject_ref = dict(task_frame.get("subject_ref") or {})
        if str(subject_ref.get("schedule_type") or "") == "WEEKLY":
            payload["metric_trends"] = [
                dict(item) for item in extract_metric_trend_rows(assessment.evidence)
            ]
            payload["trend_computation_policy"] = "USE_SERVER_FIELDS"
        payload["user_facing_dictionary"] = dictionary_for_payload(payload)
        from aiops_agent.domain.measurements import independent_origin_groups
        payload["evidence_origin_groups"] = independent_origin_groups(assessment.evidence)
        return payload

    @classmethod
    def _compose_evidence_payload(cls, fact: TurnEvidenceFact) -> dict[str, Any]:
        payload = evidence_model_payload(fact)
        display_values = monitoring_display_values(fact)
        if display_values:
            payload["display_values"] = display_values
        from aiops_agent.application.diagnosis.native_measurements import native_table_projection
        native_values = native_table_projection(fact.provenance, columns=fact.columns, rows=fact.rows)
        if native_values is not None:
            payload["native_measurements"] = compact_native_values(native_values)
        if fact.tool_id in _INHERITED_EVIDENCE_TOOLS:
            payload = cls._canonicalize_inherited_evidence_refs(
                payload,
                canonical_ref=fact.evidence_ref,
            )
        if fact.tool_id in _HTML_REPORT_TOOLS:
            payload["rows"] = []
            payload["columns"] = []
        return payload

    @classmethod
    def _canonicalize_inherited_evidence_refs(
        cls,
        value: Any,
        *,
        canonical_ref: str,
    ) -> Any:
        if isinstance(value, dict):
            normalized = {}
            for key, item in value.items():
                if key.endswith("evidence_ref") and item:
                    normalized[key] = canonical_ref
                elif key.endswith("evidence_refs") and item:
                    normalized[key] = [canonical_ref]
                else:
                    normalized[key] = cls._canonicalize_inherited_evidence_refs(
                        item,
                        canonical_ref=canonical_ref,
                    )
            return normalized
        if isinstance(value, list):
            return [
                cls._canonicalize_inherited_evidence_refs(
                    item,
                    canonical_ref=canonical_ref,
                )
                for item in value
            ]
        if (
            isinstance(value, str)
            and value.startswith("artifact:")
            and "#" in value
        ):
            return canonical_ref
        return value

    @classmethod
    def _model_assessment_payload(
        cls, assessment: DbaSufficiencyAssessment
    ) -> dict[str, Any]:
        payload = assessment.model_dump(mode="json", exclude={"evidence"})
        payload["evidence"] = [
            cls._compose_evidence_payload(fact)
            for fact in assessment.evidence
        ]
        for fact, projected in zip(assessment.evidence, payload["evidence"], strict=True):
            if any(gap.evidence_ref == fact.evidence_ref
                   or gap.source_id == fact.source_id and gap.step_id == fact.step_id
                   for gap in assessment.gaps):
                projected.pop("empty_result_reference", None)
        payload["allowed_evidence_refs"] = [
            fact.evidence_ref for fact in assessment.evidence
        ]
        payload["measurement_boundaries"] = _measurement_boundaries(assessment)
        payload.update(physical_identity_model_context(assessment.evidence))
        return payload

    @staticmethod
    def _report_artifact_links_block(
        evidence: tuple[TurnEvidenceFact, ...],
        context: TaskExecutionContext,
    ) -> TurnAnswerBlock | None:
        report_facts = tuple(
            fact for fact in evidence if fact.tool_id in _HTML_REPORT_TOOLS and complete_report_fact(fact)
        )
        if not report_facts:
            return None
        conversation_id = context.plan_snapshot.get("conversation_id")
        turn_id = context.plan_snapshot.get("turn_id")
        if not conversation_id or not turn_id:
            raise ValueError("报告 Artifact 链接缺少 Conversation/Turn 上下文")
        reports = []
        for fact in report_facts:
            action_id = (
                fact.step_id if _ACTION_ID_RE.fullmatch(fact.step_id) else None
            )
            reports.append(
                {
                    "artifact_id": str(fact.artifact_id),
                    "report_type": fact.tool_id,
                    "report_origin": "ORACLE_NATIVE",
                    "title": _HTML_REPORT_LABELS[fact.tool_id],
                    "format": "HTML",
                    "content_type": "text/html",
                    "file_name": f"{fact.tool_id.replace('.', '-')}-{action_id or 'report'}.html",
                    "download_url": (
                        f"/conversations/{conversation_id}/turns/"
                        f"{turn_id}/artifacts/{fact.artifact_id}/content"
                    ),
                    "evidence_ref": fact.evidence_ref,
                    "captured_at": fact.captured_at,
                }
            )
        return TurnAnswerBlock(
            block_type=AnswerBlockType.REPORT_ARTIFACT_LINKS,
            schema_version="AIOPS_REPORT_ARTIFACT_LINKS_BLOCK.v1",
            payload={"reports": reports},
            evidence_refs=tuple(item["evidence_ref"] for item in reports),
        )

    @staticmethod
    def _answer_context(context: TaskExecutionContext) -> dict[str, Any]:
        return dict(context.plan_snapshot.get("answer_context", {}))

    @staticmethod
    def _implementation_runbook_summary(
        assessment: DbaSufficiencyAssessment,
    ) -> str:
        """实施文档直接进入操作步骤，不再让模型扩写背景说明。"""
        if assessment.evidence:
            return "已按当前主库参数生成 ADG 实施操作文档；本轮仅生成文档，不执行命令。"
        return "当前主库参数证据不完整；已生成可确认的操作框架，缺失事实对应步骤已标记为阻断。"

    @staticmethod
    def _is_diagnosis_turn(context: TaskExecutionContext) -> bool:
        answer_context = DbaAnswerComposeHandler._answer_context(context)
        task_frame = dict(answer_context.get("task_frame", {}))
        return is_diagnosis_turn(
            objectives=task_frame.get("objectives"),
            workflow_kind=str(answer_context.get("workflow_kind") or ""),
            trigger_type=context.trigger_type,
        )

    @staticmethod
    def _is_implementation_runbook(context: TaskExecutionContext) -> bool:
        task_frame = dict(
            DbaAnswerComposeHandler._answer_context(context).get(
                "task_frame", {}
            )
        )
        return str(task_frame.get("implementation_profile") or "NONE") != "NONE"

    @staticmethod
    def _fact_confirmation_block(
        *,
        context: TaskExecutionContext,
        compilation,
    ) -> TurnAnswerBlock | None:
        """容量动作缺少磁盘组和路径事实时，在方案后插入确认卡。"""
        task_frame = dict(
            DbaAnswerComposeHandler._answer_context(context).get(
                "task_frame", {}
            )
        )
        if str(task_frame.get("action_intent") or "NONE") == "NONE":
            return None
        has_tablespace = any(
            str(card.finding_type) == "TABLESPACE"
            for card in compilation.findings
        )
        if not has_tablespace:
            return None
        if has_capacity_placement_evidence(
            findings=compilation.findings,
            target_facts=list(context.plan_snapshot.get("target_facts") or []),
        ):
            return None
        return TurnAnswerBlock(
            block_type=AnswerBlockType.FACT_CONFIRMATION,
            schema_version="AIOPS_FACT_CONFIRMATION_BLOCK.v1",
            payload={
                "target_id": context.target_id,
                "missing_fact_types": ["ASM_DISKGROUP", "DATAFILE_PATH"],
                "candidates": [
                    {
                        "fact_type": "ASM_DISKGROUP",
                        "label": "ASM 磁盘组",
                        "key_field": "diskgroup_name",
                        "fields": [
                            {
                                "name": "diskgroup_name",
                                "label": "磁盘组名称",
                                "required": True,
                            }
                        ],
                    },
                    {
                        "fact_type": "DATAFILE_PATH",
                        "label": "数据文件目录",
                        "key_field": "directory",
                        "fields": [
                            {
                                "name": "directory",
                                "label": "文件系统目录",
                                "required": True,
                            }
                        ],
                    },
                ],
                "instruction": (
                    "容量方案需要磁盘组或数据文件路径事实。"
                    "确认后才会写入 Target 运维记忆，不会执行 SQL。"
                ),
            },
        )

    @staticmethod
    def _include_proposal(context: TaskExecutionContext) -> bool:
        answer_context = DbaAnswerComposeHandler._answer_context(context)
        task_frame = dict(answer_context.get("task_frame", {}))
        if str(task_frame.get("implementation_profile") or "NONE") != "NONE":
            return False
        if is_automatic_entry(
            workflow_kind=str(answer_context.get("workflow_kind") or ""),
            trigger_type=context.trigger_type,
        ):
            return False
        if DbaAnswerComposeHandler._is_diagnosis_turn(context):
            intent = str(task_frame.get("action_intent") or "")
            return intent in {"ADVISORY", "EXECUTE"}
        return True

    @staticmethod
    def _implementation_runbook_block(
        *,
        context: TaskExecutionContext,
        assessment: DbaSufficiencyAssessment,
    ) -> TurnAnswerBlock | None:
        """从已验证证据编译权威 Runbook，模型正文只承担摘要。"""
        task_frame = dict(
            DbaAnswerComposeHandler._answer_context(context).get(
                "task_frame", {}
            )
        )
        profile = ImplementationProfile(
            str(task_frame.get("implementation_profile") or "NONE")
        )
        if profile == ImplementationProfile.NONE:
            return None
        database_snapshot = dict(
            context.plan_snapshot.get("investigation_execution", {})
        ).get("database", {})
        database_snapshot = dict(database_snapshot or {})
        subject_ref = dict(task_frame.get("subject_ref") or {})
        registered_facts: dict[str, Any] = {}
        for item_value in list(
            context.plan_snapshot.get("target_facts") or []
        ):
            item = dict(item_value or {})
            if str(item.get("status") or "ACTIVE") != "ACTIVE":
                continue
            fact_value = dict(item.get("fact_value") or {})
            for key, fact_item in fact_value.items():
                if fact_item not in (None, "", [], {}):
                    registered_facts[str(key).upper()] = fact_item
            fact_key = str(item.get("fact_key") or "").upper()
            scalar = fact_value.get("value")
            if fact_key and scalar not in (None, ""):
                registered_facts[fact_key] = scalar
        database_context = dict(task_frame.get("database_context") or {})
        if database_context.get("observed_oracle_database_name"):
            registered_facts.setdefault(
                "DATABASE_NAME",
                database_context["observed_oracle_database_name"],
            )
        explicit_parameters = dict(
            subject_ref.get("implementation_parameters") or {}
        )
        configured_version = str(
            database_snapshot.get("configured_version") or ""
        ).strip()
        if configured_version:
            explicit_parameters.setdefault("VERSION", configured_version)
        for key, subject_key in (
            ("DESTINATION_REF", "destination_ref"),
            ("RECOVERY_SCENARIO", "scenario"),
            ("RECOVERY_TARGET_TIME", "recovery_target_time"),
            ("RECOVERY_TARGET_SCN", "recovery_target_scn"),
            ("TARGET_VERSION", "requested_target_version"),
        ):
            if subject_ref.get(subject_key) not in (None, ""):
                explicit_parameters[key] = subject_ref[subject_key]
        implementation_context = {
            "configured_version": configured_version,
            "connection_profile": dict(
                database_snapshot.get("connection_profile") or {}
            ),
            "implementation_parameters": dict(
                explicit_parameters
            ),
            "deployment_topology": dict(
                registered_facts
                | dict(subject_ref.get("deployment_topology") or {})
            ),
            "policy_parameters": dict(
                subject_ref.get("policy_parameters") or {}
            ),
            "destination_ref": subject_ref.get("destination_ref"),
            "scenario": subject_ref.get("scenario"),
            "recovery_target_time": subject_ref.get("recovery_target_time"),
            "recovery_target_scn": subject_ref.get("recovery_target_scn"),
            "implementation_generation": dict(
                subject_ref.get("implementation_generation") or {}
            ),
        }
        runbook = compile_implementation_runbook(
            profile=profile,
            evidence=assessment.evidence,
            context=implementation_context,
        )
        payload = runbook.model_dump(mode="json")
        generated_artifacts = generated_artifact_payloads(runbook)
        if generated_artifacts:
            payload["_generated_artifacts"] = generated_artifacts
        return TurnAnswerBlock(
            block_type=AnswerBlockType.IMPLEMENTATION_RUNBOOK,
            schema_version="AIOPS_IMPLEMENTATION_RUNBOOK_BLOCK.v3",
            payload=payload,
            evidence_refs=runbook.evidence_refs,
        )

    @staticmethod
    def _validate_evidence_refs(
        evidence_refs: tuple[str, ...],
        assessment: DbaSufficiencyAssessment,
    ) -> None:
        allowed_refs = {item.evidence_ref for item in assessment.evidence}
        if not set(evidence_refs) <= allowed_refs:
            raise ValueError("回答引用了本轮批准证据之外的内容")

    @staticmethod
    def _assessment(
        artifacts: tuple[dict[str, Any], ...]
    ) -> DbaSufficiencyAssessment:
        matches = [
            item["payload"]
            for item in artifacts
            if item.get("schema_version") == "DBA_SUFFICIENCY.v1"
        ]
        if len(matches) != 1:
            raise ValueError("回答任务必须且只能接收一个充分性 Artifact")
        return DbaSufficiencyAssessment.model_validate(matches[0])

    @staticmethod
    def _proposal_block(
        artifacts: tuple[dict[str, Any], ...]
    ) -> TurnAnswerBlock | None:
        summary = DbaAnswerComposeHandler._proposal_summary(artifacts)
        if summary is None:
            return None
        outcome = ProposalOutcome.model_validate(
            next(
                item["payload"]
                for item in artifacts
                if item.get("schema_version") == "PROPOSAL_OUTCOME.v1"
            )
        )
        if outcome.status != "CREATED" or outcome.proposal is None:
            return None
        return TurnAnswerBlock(
            block_type=AnswerBlockType.PROPOSAL_SUMMARY,
            schema_version="AIOPS_PROPOSAL_SUMMARY_BLOCK.v1",
            payload=summary,
            evidence_refs=outcome.proposal.evidence_refs,
        )

    @staticmethod
    def _proposal_summary(
        artifacts: tuple[dict[str, Any], ...]
    ) -> dict[str, Any] | None:
        payload = next(
            (
                item["payload"]
                for item in artifacts
                if item.get("schema_version") == "PROPOSAL_OUTCOME.v1"
            ),
            None,
        )
        if payload is None:
            return None
        outcome = ProposalOutcome.model_validate(payload)
        if outcome.status != "CREATED" or outcome.proposal is None:
            return None
        return proposal_summary_payload(outcome.proposal)

    @staticmethod
    def _waiting_result(
        assessment: DbaSufficiencyAssessment,
        context: TaskExecutionContext,
    ) -> AIOpsTurnResult:
        proposal_block = DbaAnswerComposeHandler._proposal_block(
            context.input_artifacts
        )
        task_frame = dict(
            dict(context.plan_snapshot.get("answer_context", {})).get(
                "task_frame", {}
            )
        )
        action_intent = str(task_frame.get("action_intent") or "")
        if not action_intent and task_frame.get("requires_change"):
            action_intent = "EXECUTE"
        if proposal_block is not None:
            advisory_requested = action_intent == "ADVISORY"
            message = (
                "已根据本轮核验事实和登记动作模板生成可执行语句；"
                "本轮仅生成语句，不会申请审批或自动执行。"
                if advisory_requested
                else "已生成登记模板语句，但当前条件不支持自动执行；"
                "你仍可查看并复制语句，由人工确认后执行。"
            )
            return AIOpsTurnResult(
                status="COMPLETED" if advisory_requested else "PARTIAL",
                sufficiency_status=(
                    SufficiencyStatus.ANSWERABLE
                    if advisory_requested
                    else assessment.status
                ),
                blocks=(
                    TurnAnswerBlock(
                        block_type=AnswerBlockType.MARKDOWN,
                        schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                        payload={"markdown": display_text(message)},
                    ),
                    proposal_block,
                ),
                evidence=assessment.evidence,
                evidence_gaps=assessment.gaps,
                assessment_reasons=assessment.reasons,
            )
        if assessment.clarification_question:
            message = assessment.clarification_question
        else:
            detail = "；".join(assessment.reasons) or "当前证据不足"
            message = (
                f"我暂时还不能可靠回答这个问题：{detail}。"
                "系统已经使用该 Agent 绑定的 Target 只读凭据自动取证，"
                "但没有取得足够结果。"
            )
        blocks = [
            TurnAnswerBlock(
                block_type=AnswerBlockType.MARKDOWN,
                schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                payload={"markdown": display_text(message)},
            )
        ]
        evidence_request = DbaAnswerComposeHandler._evidence_request_block(
            assessment, context
        )
        if evidence_request is not None:
            blocks.append(evidence_request)
        blocks.extend(DbaAnswerComposeHandler._sql_candidate_blocks(assessment, context))
        waiting_for_user = context.trigger_type != "SCHEDULE" and bool(
            assessment.clarification_question or evidence_request is not None
        )
        return AIOpsTurnResult(
            status="WAITING_USER" if waiting_for_user else "PARTIAL",
            sufficiency_status=assessment.status,
            blocks=tuple(blocks),
            evidence=assessment.evidence,
            evidence_gaps=assessment.gaps,
            assessment_reasons=assessment.reasons,
        )

    @staticmethod
    def _sql_candidate_blocks(assessment, context, *, comparison=False):
        frame = dict(dict(context.plan_snapshot.get("answer_context") or {}).get("task_frame") or {})
        if frame.get("diagnostic_profile") not in {"SINGLE_SQL_PERFORMANCE", "SQL_COMPARISON"} or not comparison and assessment.status != SufficiencyStatus.NEEDS_CLARIFICATION:
            return ()
        bundle = build_sql_evidence_bundle(
            task_frame=frame, database_type=DbaAnswerComposeHandler._database_type(context),
            evidence=assessment.evidence,
        )
        if not bundle or bundle["subject_resolution"]["status"] != ("COMPARISON" if comparison else "AMBIGUOUS"):
            return ()
        resolution = bundle["subject_resolution"]
        source_ref = next((str(item["artifact_id"]) for item in context.input_artifacts if item.get("schema_version") == "DBA_SUFFICIENCY.v1" and item.get("artifact_id")), None)
        facts = {item.evidence_ref: item for item in assessment.evidence}
        entries = [(facts[item["evidence_ref"]], item["row_index"]) for item in resolution["candidates"]]
        wanted = {"query_id", "sql_id", "digest", "database_oid", "database_name", "user_oid", "username", "top_level", "schema_name", "dbid", "inst_id", "container_id", "child_number", "plan_hash_value", "normalized_statement", "sql_text", "digest_text"}
        if comparison:
            wanted |= {"execution_count", "executions", "total_exec_time_ms", "mean_exec_time_ms",
                       "total_latency_picoseconds", "average_latency_picoseconds", "elapsed_seconds", "cpu_seconds",
                       "shared_blks_hit", "shared_blks_read", "buffer_gets", "disk_reads"}
        columns = {}
        for fact, _ in entries:
            for column in fact.columns:
                name = str(column.get("name") or "").lower()
                if name in wanted:
                    columns.setdefault(name, {**column, "name": name, "label": _PRIMARY_COLUMN_LABELS.get(name, name)})
        for name, label in (("observation_captured_at", "采集时间"), ("observation_semantics", "统计口径")):
            columns[name] = {"name": name, "label": label, "logical_type": "STRING"}
        rows = []
        for fact, index in entries:
            mapped = {str(column.get("name") or "").lower(): value for column, value in zip(fact.columns, fact.rows[index], strict=True)}
            mapped.update(observation_captured_at=fact.captured_at, observation_semantics={
                "CUMULATIVE_SINCE_LOAD": "统计累计值", "SNAPSHOT_DELTA": "窗口增量", "CURRENT_ACTIVITY": "当前活动快照",
            }.get(str(fact.measurement_semantics), str(fact.measurement_semantics)))
            rows.append(exact_wire([mapped.get(name) for name in columns]))
        return (TurnAnswerBlock(
            block_type=AnswerBlockType.TABLE, schema_version="AIOPS_TABLE_BLOCK.v1",
            payload={
                "title": "SQL 独立主体对比" if comparison else "选择 SQL 统计主体", "presentation_role": "PRIMARY",
                "result_kind": "SQL_SUBJECT_COMPARISON" if comparison else "SQL_SUBJECT_CANDIDATES",
                "follow_up_label": "仅诊断此主体" if comparison else "选择并诊断",
                "columns": list(columns.values()), "rows": rows,
                "row_selections": [selection_ref(artifact_id=source_ref, fact=fact, row_index=index) for fact, index in entries] if source_ref else [],
                "row_count": len(entries), "truncated": resolution["truncated"],
                "captured_at": max((fact.captured_at for fact, _ in entries), default=None),
                "measurement_semantics": str(entries[0][0].measurement_semantics) if entries and len({str(fact.measurement_semantics) for fact, _ in entries}) == 1 else "NOT_APPLICABLE",
                "measurement_note": resolution["limitation"],
            }, evidence_refs=tuple(dict.fromkeys(fact.evidence_ref for fact, _ in entries)),
        ),)

    @staticmethod
    def _evidence_request_block(
        assessment: DbaSufficiencyAssessment,
        context: TaskExecutionContext,
    ) -> TurnAnswerBlock | None:
        task_frame = dict(dict(context.plan_snapshot.get("answer_context") or {}).get("task_frame") or {})
        monitoring = dict(context.plan_snapshot.get("monitoring") or {})
        _, supporting = storage_metric_scope(task_frame, monitoring)
        ready = storage_trend_ready(task_frame, monitoring, assessment.evidence)
        # 非阻断的容量辅助缺口保留在证据中，不向用户追加必填任务。
        actionable_gaps = tuple(
            gap for gap in assessment.gaps
            if not (ready and supporting_storage_gap(gap, supporting))
        )
        execution = dict(
            context.plan_snapshot.get("investigation_execution", {})
        )
        invocations = dict(execution.get("invocations", {}))
        tools_by_step: dict[tuple[str, str], dict[str, Any]] = {}
        for invocation in invocations.values():
            source_id = str(invocation.get("playbook_id", ""))
            for tool in invocation.get("tools", ()):
                tools_by_step[(source_id, str(tool.get("step_id", "")))] = tool
        for invocation in dict(
            execution.get("dynamic_invocations", {})
        ).values():
            action_id = str(invocation.get("action_id", ""))
            validated = dict(invocation.get("validated_query") or {})
            sql = str(validated.get("normalized_sql") or "").strip()
            if not action_id or not sql:
                continue
            tool_id = str(
                invocation.get("tool_id") or "db.oracle.readonly_query"
            )
            tools_by_step[(tool_id, action_id)] = {
                "step_id": action_id,
                "tool_id": tool_id,
                "manual_sql": sql,
                "parameters": dict(validated.get("parameters") or {}),
                "required_privileges": list(
                    invocation.get("required_privileges") or ()
                ),
            }
        requests: list[tuple[TurnEvidenceGap, dict[str, Any]]] = []
        monitoring_gaps = [
            gap
            for gap in actionable_gaps
            if gap.source_id == "monitoring.overview"
        ]
        seen_tools: set[str] = set()
        for gap in actionable_gaps:
            tool = tools_by_step.get((gap.source_id, gap.step_id))
            tool_id = str((tool or {}).get("tool_id", ""))
            if tool is None or not tool_id or tool_id in seen_tools:
                continue
            seen_tools.add(tool_id)
            requests.append((gap, tool))
        query_error_codes = {
            "QUERY_INCOMPATIBLE",
            "QUERY_OBJECT_UNAVAILABLE",
            "QUERY_COLUMN_INVALID",
            "QUERY_COLUMN_AMBIGUOUS",
            "QUERY_SYNTAX_INVALID",
            "QUERY_VALUE_FORMAT_INVALID",
        }
        manual_requests = [
            (gap, tool)
            for gap, tool in requests
            if gap.code not in query_error_codes
        ]
        if not manual_requests and not monitoring_gaps:
            return None
        lines = [
            "\n### 要继续完成这次诊断",
            "",
        ]
        if manual_requests:
            for gap, tool in manual_requests:
                tool_id = str(tool["tool_id"])
                lines.append(
                    f"- `{tool_id}`：{display_text(gap.detail)}"
                    f"（{display_name(gap.code)}）"
                )
            request_codes = {gap.code for gap, _ in manual_requests}
            permission_codes = {"AUTH_FAILED", "PRIVILEGE_MISSING", "PRIVILEGE_PROBE_CACHED_DENIAL"}
            output_codes = {
                "OUTPUT_COLUMNS_MISMATCH",
                "OUTPUT_COLUMN_LIMIT_EXCEEDED",
                "OUTPUT_VALUE_TYPE_UNSUPPORTED",
                "OUTPUT_COLUMN_TYPE_MISMATCH",
                "OUTPUT_SCHEMA_INVALID",
                "RESULT_LIMIT_EXCEEDED",
            }
            lines.append("")
            if request_codes & permission_codes:
                lines.append(
                    "请检查 Target 只读凭据；只有上述认证或权限错误需要调整账号授权。"
                )
            if request_codes & output_codes:
                lines.append(
                    "查询已经执行并进入结果校验阶段，该错误不表示 Target 缺少查询权限。"
                )
            if not request_codes & (permission_codes | output_codes):
                lines.append("请按上述错误码检查对应的只读诊断链路。")
            lines.extend(
                [
                    "如果暂时不能调整，可以执行下面的只读 SQL，",
                    "再把结果以文字或截图粘贴到对话中：",
                ]
            )
            for gap, tool in manual_requests:
                sql = DbaAnswerComposeHandler._manual_sql(tool)
                if not sql:
                    continue
                privileges = tuple(tool.get("required_privileges", ()))
                lines.extend(["", f"#### {tool['tool_id']}"])
                if gap.code in {"PRIVILEGE_MISSING", "PRIVILEGE_PROBE_CACHED_DENIAL"}:
                    lines.append(
                        f"所需对象权限：`{', '.join(privileges)}`"
                        if privileges
                        else "需要补充该查询对应的对象权限"
                    )
                lines.extend(["```sql", sql, "```"])
        if monitoring_gaps:
            queries = DbaAnswerComposeHandler._monitoring_queries(
                context
            )
            lines.extend(
                [
                    "",
                    "#### Prometheus 未返回的指标",
                ]
            )
            for gap in monitoring_gaps:
                lines.append(
                    f"- `{gap.step_id}`：{display_text(gap.detail)}"
                    f"（{display_name(gap.code)}）"
                )
                query = queries.get(gap.step_id)
                if query:
                    lines.extend(["```promql", query, "```"])
            lines.extend(
                [
                    "",
                    "请在 Prometheus 中执行上述 PromQL，并检查 Target 映射、Exporter 自定义指标和记录规则。",
                    "修复后直接回复“监控已补齐”，我会在下一轮重新自动取证；",
                    "如果暂时无法修改监控，请把查询结果粘贴到对话中继续分析。",
                ]
            )
        return TurnAnswerBlock(
            block_type=AnswerBlockType.EVIDENCE_REQUEST,
            schema_version="AIOPS_EVIDENCE_REQUEST_BLOCK.v1",
            payload={"markdown": "\n".join(lines)},
        )

    @staticmethod
    def _monitoring_queries(
        context: TaskExecutionContext,
    ) -> dict[str, str]:
        """生成与本轮冻结配置一致的可重放 PromQL。"""
        result: dict[str, str] = {}
        monitoring = dict(context.plan_snapshot.get("monitoring", {}))
        for binding in monitoring.get("bindings", ()):
            source = dict(binding.get("source", {}))
            if source.get("source_type") != "PROMETHEUS":
                continue
            overrides = dict(
                binding.get("mapping_overrides") or {}
            ).get("prometheus_queries") or {}
            source_key = str(binding.get("source_locator_key", ""))
            locator = dict(binding.get("source_locator") or {})
            host_key = str(locator.get("host_target_key") or source_key)
            escaped_source = source_key.replace("\\", "\\\\").replace(
                '"', '\\"'
            )
            escaped_host = host_key.replace("\\", "\\\\").replace(
                '"', '\\"'
            )
            for metric in binding.get("metrics", ()):
                metric_code = str(metric.get("metric_code", ""))
                provider = dict(metric.get("providers", {})).get(
                    "PROMETHEUS"
                ) or {}
                template = overrides.get(metric_code) or provider.get(
                    "query_template"
                )
                if not metric_code or not isinstance(template, str):
                    continue
                result.setdefault(
                    metric_code,
                    template.replace(
                        "${external_target}", escaped_source
                    ).replace("${host_target}", escaped_host),
                )
        return result

    @staticmethod
    def _manual_sql(tool: dict[str, Any]) -> str:
        """把冻结且已校验的参数写入仅供人工补证的目录 SQL。"""
        sql = str(tool.get("manual_sql", "")).strip()
        for name, value in dict(tool.get("parameters", {})).items():
            if value is None:
                literal = "NULL"
            elif isinstance(value, bool):
                literal = "1" if value else "0"
            elif isinstance(value, (int, float)):
                literal = str(value)
            else:
                literal = "'" + str(value).replace("'", "''") + "'"
            sql = re.sub(rf":{re.escape(str(name))}\b", literal, sql)
        return sql

    @staticmethod
    def _data_blocks(
        evidence: tuple[TurnEvidenceFact, ...],
        *,
        primary_result_kind: str | None = None,
        selection_artifact_id: str | None = None,
        visualization_profile_id: str | None = None,
        finding_types: tuple[str, ...] = (),
    ) -> tuple[TurnAnswerBlock, ...]:
        blocks: list[TurnAnswerBlock] = []
        top_sql_primary = _top_sql_primary_fact(evidence, primary_result_kind)
        from aiops_agent.application.diagnosis.sql_plan_presentation import plan_table_block
        plan_outputs = {fact.evidence_ref: plan_table_block(fact, native_evidence=evidence)
                        for fact in evidence if fact.sql_plan is not None}
        native_refs = {block.payload["native_plan"]["evidence_ref"] for block in plan_outputs.values()
                       if block.payload.get("native_plan")}
        for fact in evidence:
            if fact.sql_plan is not None:
                blocks.append(plan_outputs[fact.evidence_ref])
                continue
            if fact.evidence_ref in native_refs:
                continue
            probe = next((item for item in fact.object_access if not item.reused and item.state == "READABLE"), None)
            if probe is not None:
                blocks.append(TurnAnswerBlock(
                    block_type=AnswerBlockType.MARKDOWN, schema_version="AIOPS_MARKDOWN_BLOCK.v1",
                    payload={"markdown": f"已完成诊断对象的显式列读取探测（{probe.checked_at.isoformat()}）。本次按设计不读取数据行，不代表没有活动 SQL 或业务数据为空。"},
                    evidence_refs=(fact.evidence_ref,),
                ))
                continue
            if fact.tool_id in _HTML_REPORT_TOOLS:
                continue
            columns = list(fact.columns)
            if fact.presentation_kind in {"TABLE", "TABLE_AND_CHART"}:
                primary = _primary_result_metadata(primary_result_kind, fact)
                if (
                    primary and primary["result_kind"] == "TOP_SQL_LIST"
                    and fact is not top_sql_primary
                ):
                    primary["presentation_role"] = "SUPPORTING"
                if primary is not None or fact.tool_id in {"db.oracle.statement.plan", "db.oracle.statement.bind_metadata"}:
                    columns = [
                        {
                            **column,
                            "label": "已执行（秒）"
                            if primary and primary["result_kind"] == "CURRENT_SQL_LIST"
                            and str(column.get("name") or "").lower() == "elapsed_seconds"
                            else str(column["label"]) if fact.tool_id == "workload.sql.top_window" and column.get("label")
                            else _PRIMARY_COLUMN_LABELS.get(
                                str(column.get("name") or "").lower(),
                                display_field_name(column.get("name") or "") if fact.tool_id in {"db.oracle.statement.plan", "db.oracle.statement.bind_metadata"} else str(column.get("name") or ""),
                            ),
                        }
                        for column in columns
                    ]
                rows = [exact_wire(list(row)) for row in fact.rows]
                if primary and primary["result_kind"] in {"TOP_SQL_LIST", "CURRENT_SQL_LIST"}:
                    text_indexes = {
                        index for index, column in enumerate(columns)
                        if str(column.get("name") or "").lower()
                        in _TOP_SQL_TEXT_COLUMNS
                    }
                    for row in rows:
                        for index in text_indexes:
                            if index < len(row) and isinstance(row[index], str):
                                value = row[index]
                                if len(value) > _TOP_SQL_TEXT_DISPLAY_LIMIT:
                                    row[index] = (
                                        value[:_TOP_SQL_TEXT_DISPLAY_LIMIT - 3]
                                        + "..."
                                    )
                blocks.append(
                    TurnAnswerBlock(
                        block_type=AnswerBlockType.TABLE,
                        schema_version="AIOPS_TABLE_BLOCK.v1",
                        payload={
                            "title": (
                                primary["title"] if primary else (
                                    display_name(fact.tool_id) if fact.tool_id == "evidence.sql_plan.controlled_estimate" else fact.tool_id)
                            ),
                            "columns": columns,
                            "rows": rows,
                            "row_selections": [selection_ref(artifact_id=selection_artifact_id, fact=fact, row_index=index) for index in range(len(rows))] if selection_artifact_id and primary and primary["result_kind"] in {"TOP_SQL_LIST", "CURRENT_SQL_LIST"} else [],
                            "row_count": fact.row_count,
                            "truncated": fact.truncated,
                            "captured_at": fact.captured_at,
                            "measurement_semantics": (
                                fact.measurement_semantics
                            ),
                            **(primary or {}),
                        },
                        evidence_refs=(fact.evidence_ref,),
                    )
                )
            charts = list(fact.visualizations)
            if fact.source_id == "monitoring.overview" and visualization_profile_id != "inspection.weekly":
                charts = list(ChartSelectionPolicy().select(
                    profile_id=visualization_profile_id, charts=charts, finding_types=finding_types,
                ))
            if not charts:
                chart = None if fact.source_id == "monitoring.overview" else DbaAnswerComposeHandler._chart_payload(fact)
                if chart is not None:
                    charts.append(chart)
            if fact.presentation_kind not in {"CHART", "TABLE_AND_CHART"}:
                charts = []
            for chart in charts:
                blocks.append(
                    TurnAnswerBlock(
                        block_type=AnswerBlockType.CHART,
                        schema_version="AIOPS_CHART_BLOCK.v1",
                        payload=chart.model_dump(mode="json"),
                        evidence_refs=(fact.evidence_ref,),
                    )
                )
        return tuple(blocks)

    @staticmethod
    def _chart_payload(fact: TurnEvidenceFact) -> ChartSpec | None:
        column_names = [str(item.get("name") or "") for item in fact.columns]
        rows = [
            {
                name: row[index]
                for index, name in enumerate(column_names)
                if name and index < len(row)
            }
            for row in fact.rows
        ]
        if fact.tool_id == "db.storage.capacity":
            try:
                return ChartSkill.capacity(
                    title="表空间当前容量与最大扩展余量",
                    rows=rows,
                    source_ids=(fact.evidence_ref,),
                    metadata={"captured_at": fact.captured_at},
                )
            except ValueError:
                return None
        dimension = next(
            (
                index
                for index, column in enumerate(fact.columns)
                if column.get("logical_type") in {"STRING", "DATETIME"}
            ),
            None,
        )
        metric = next(
            (
                index
                for index, column in enumerate(fact.columns)
                if column.get("logical_type") in {"INTEGER", "DECIMAL"}
            ),
            None,
        )
        if dimension is None or metric is None or not fact.rows:
            return None
        try:
            return ChartSkill.tabular(
                title=fact.tool_id,
                columns=fact.columns,
                rows=rows[:50],
                source_ids=(fact.evidence_ref,),
            )
        except ValueError:
            return None

    @staticmethod
    def _deadline(value: str | None) -> datetime | None:
        return datetime.fromisoformat(value) if value else None

    def _answer_deadline(self, value: str | None) -> datetime | None:
        """模型必须先于 Worker 截止，给原文保留、核验状态与持久化留出时间。"""
        deadline = self._deadline(value)
        return deadline - timedelta(seconds=self._diagnosis_config.answer_finalize_reserve_seconds) if deadline else None

    @staticmethod
    def _validate_streamed_answer(
        answer: str, labels: dict[str, str]
    ) -> tuple[str, ...]:
        if not answer:
            raise ValueError("模型返回的回答为空")
        used = tuple(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))
        unknown = set(used) - labels.keys()
        if unknown:
            raise ValueError(f"回答使用了未知证据引用：{sorted(unknown)}")
        if labels and not used:
            raise ValueError("有验证证据的回答必须实际引用证据")
        return used

    @staticmethod
    def _strip_citation_labels(answer: str) -> str:
        return re.sub(r"\s*\[E\d+\]", "", answer).strip()

    @staticmethod
    def _filter_citation_delta(value: str, *, labels: dict[str, str], final: bool = False) -> tuple[str, str, tuple[str, ...]]:
        """按完整标签核对引用；跨分片的半个标签延后，不撤回已交付正文。"""
        output: list[str] = []
        used_labels: list[str] = []
        pending = value
        while pending:
            marker_index = pending.find("[")
            if marker_index < 0:
                output.append(pending)
                pending = ""
                break
            if marker_index > 0:
                output.append(pending[:marker_index])
                pending = pending[marker_index:]
                continue
            match = re.match(r"^\[(E\d+)\]", pending)
            if match is not None:
                label = match.group(1)
                if label not in labels:
                    raise ValueError(f"回答使用了未知证据引用：{label}")
                used_labels.append(label)
                pending = pending[match.end():]
                continue
            if not final and (pending in {"[", "[E"} or re.fullmatch(r"\[E\d+", pending) is not None):
                break
            output.append(pending[0])
            pending = pending[1:]
        return "".join(output), pending, tuple(used_labels)

    @staticmethod
    def _answer_deltas(answer: str) -> tuple[str, ...]:
        return tuple(
            answer[index:index + 120]
            for index in range(0, len(answer), 120)
        ) or ("",)

    @staticmethod
    def _hash(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode()
        ).hexdigest()
