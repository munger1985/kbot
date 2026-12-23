"""Turn 调查上下文冻结、计划编译和持久化应用服务。"""

from __future__ import annotations

from aiops_agent.application.conversation_starters.common import (
    COMMON_BASELINES, COMMON_CONSTRAINTS, OUTPUT_SECTIONS, starter_measurement_semantics,
)
from aiops_agent.application.conversation_starters.sql_input import sql_starter_subject

import json
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from loguru import logger

from aiops_agent.adapters.model_serving import AIOpsModelError
from aiops_agent.application.conversation_inputs import ConversationInputResolver
from aiops_agent.application.top_sql_window import TOP_SQL_WINDOW_TOOL, freeze_top_sql_window
from aiops_agent.application.diagnosis import freeze_automatic_entry_intent
from aiops_agent.application.errors import resource_not_found, state_conflict
from aiops_agent.application.conversation_starters.admission import (
    StarterAdmissionError,
    require_starter_candidates,
)
from aiops_agent.application.investigation.context import (
    PlanningAlreadyApplied,
    TurnPlanningContext,
)
from aiops_agent.application.investigation.selected_sql import selected_sql_investigation
from aiops_agent.domain.operations.model_budget import work_deadline
from aiops_agent.config import AIOpsDiagnosisConfig
from aiops_agent.application.investigation.discovery import (
    available_playbooks,
    available_tools,
    build_playbook_plan,
    catalog_direct_actions,
    compact_tool_cards,
    executable_plan_actions,
    reset_model_deferred_flags,
    rewrite_incomplete_discovery_actions,
    select_planning_candidates,
)
from aiops_agent.application.investigation.discovery_binding import (
    decide_discovery_continuation,
    merge_prior_deferred_catalog_actions,
    prior_plan_has_deferred,
)
from aiops_agent.application.investigation.errors import TurnPlanningStageError
from aiops_agent.application.investigation.direct_list import add_top_sql_reference
from aiops_agent.application.investigation.prior_sql_evidence import load_prior_sql_evidence
from aiops_agent.application.investigation.future_observation_evidence import (
    ARTIFACT_TYPE as FUTURE_EVIDENCE_TYPE,
    load_future_observation_evidence,
    validate_reused_future_observation,
)
from aiops_agent.application.investigation.prior_investigation import load_parent_investigation
from aiops_agent.application.investigation.query_freezing import (
    prepare_attachment_searches,
    prepare_dynamic_queries,
    prepare_source_queries,
)
from aiops_agent.application.investigation.projection import (
    direct_list_result_kind,
    safe_plan_projection,
    tool_class_for,
)
from aiops_agent.application.investigation.progress import (
    drop_repeated_plan_actions,
    execution_action_fingerprints,
    plan_action_fingerprints,
)
from aiops_agent.application.implementation.inputs import (
    normalize_implementation_parameters,
)
from aiops_agent.application.investigation.reasoner import (
    InvestigationPlanValidationError,
    InvestigationReasoner,
)
from aiops_agent.application.visualization import (
    chart_profile_metric_codes,
    chart_profile_window_seconds,
)
from aiops_agent.application.recovery_assurance import (
    build_recovery_assurance_snapshot,
)
from aiops_agent.entities import (
    OpsArtifactEntity,
    OpsInvestigationRevisionEntity,
    OpsPlaybookInvocationEntity,
    OpsTaskEntity,
    OpsToolInvocationEntity,
    OpsTurnEventEntity,
    OpsTurnEvidenceEntity,
)
from aiops_agent.monitoring import PromQueryPolicySnapshot
from aiops_agent.ports.model import StructuredModelResult
from aiops_agent.ports.diagnostic_source import CAPABILITY_METRIC_QUERY_RANGE
from aiops_agent.playbooks import PlaybookRegistry, canonical_hash
from aiops_agent.tools import (
    InvestigationTaskCompiler,
    ToolExecutionSnapshotBuilder,
    build_capability_snapshot,
)
from platform_core.contracts.aiops import (
    ActionIntent,
    CompactPlanningMode,
    CompactPlanningOutput,
    CompletionRequirement,
    DiagnosticProfile,
    EvidenceSourceStrategy,
    ImplementationProfile,
    InputMaterial,
    InvestigationAction,
    InvestigationPlan,
    InvestigationPlanningOutput,
    MaterialKind,
    MeasurementSemantics,
    TaskFrame,
    TaskObjective,
    TemporalAnalysisMode,
    TurnInputEnvelope,
)
from platform_core.identity import uuid7


DEFAULT_MONITORING_LOOKBACK_SECONDS = (
    PromQueryPolicySnapshot().max_window_seconds
)
DEFAULT_MONITORING_LOOKBACK_LABEL = (
    f"最近{DEFAULT_MONITORING_LOOKBACK_SECONDS // 86_400}天"
    "（Prometheus最大保留范围）"
)
DEFAULT_FORECAST_HORIZON_SECONDS = 30 * 86_400
DAILY_INSPECTION_WINDOW_SECONDS = 86_400
WEEKLY_INSPECTION_WINDOW_SECONDS = 7 * 86_400


@dataclass(frozen=True)
class _ReplanInputSnapshot:
    """冻结重规划所需的持久化数据，禁止把 ORM 实体带出 UoW。"""

    prior_plan: dict
    task_frame: dict
    assessment: dict
    prior_artifacts: tuple[tuple[str, str], ...]
    tool_results: tuple[dict, ...] = ()
    input_envelope: dict | None = None
    executed_action_fingerprints: tuple[str, ...] = ()


class TurnPlanningService:
    """在外部模型调用两侧使用短事务冻结并持久化计划。"""

    SINGLE_SQL_HEALTHCHECK_PLAYBOOK_IDS = {
        "ORACLE_SQL_ID": "oracle.sql.healthcheck",
        "MYSQL_DIGEST": "mysql.sql.healthcheck",
        "POSTGRESQL_QUERY_ID": "postgresql.sql.healthcheck",
    }
    ORACLE_ADG_BUILD_PLAYBOOK_ID = "oracle.ha.adg_build"
    IMPLEMENTATION_PROFILE_CATALOG = {
        ImplementationProfile.ORACLE_ADG_BUILD: (
            "db.ha.adg_precheck", "oracle.ha.adg_build", "ADG 建设前置事实",
        ),
        ImplementationProfile.ORACLE_RAC_BUILD: (
            "db.ha.rac_precheck", "oracle.ha.rac_build", "RAC/ASM 建设与迁移前置事实",
        ),
        ImplementationProfile.ORACLE_RMAN_BACKUP_BUILD: (
            "db.backup.rman_configuration", "oracle.backup.rman_build", "RMAN 配置、容量与恢复能力事实",
        ),
        ImplementationProfile.ORACLE_RMAN_RECOVERY: (
            "db.recovery.capabilities", "oracle.backup.rman_recovery", "恢复能力、备份链与归档覆盖事实",
        ),
        ImplementationProfile.ORACLE_RU_PATCH: (
            "db.maintenance.patch_precheck", "oracle.maintenance.ru_patch", "补丁范围、组件与版本前置事实",
        ),
        ImplementationProfile.ORACLE_DATABASE_UPGRADE: (
            "db.maintenance.upgrade_precheck", "oracle.maintenance.database_upgrade", "升级组件、参数和兼容性事实",
        ),
        ImplementationProfile.ORACLE_DATABASE_MIGRATION: (
            "db.migration.precheck", "oracle.migration.database", "迁移规模、平台和兼容性事实",
        ),
        ImplementationProfile.ORACLE_CLONE_REFRESH: (
            "db.clone.precheck", "oracle.clone.refresh", "克隆源库、服务和隔离前置事实",
        ),
        ImplementationProfile.ORACLE_DATAPUMP_MIGRATION: (
            "db.datapump.precheck", "oracle.migration.datapump", "Data Pump 对象、字符集和容量事实",
        ),
        ImplementationProfile.ORACLE_ADG_DRILL: (
            "db.ha.adg_drill_precheck", "oracle.ha.adg_drill", "Broker、角色、延迟和日志缺口事实",
        ),
    }

    def __init__(
        self,
        *,
        uow_factory,
        investigation_reasoner: InvestigationReasoner,
        playbook_registry: PlaybookRegistry,
        task_compiler: InvestigationTaskCompiler,
        tool_snapshot_builder: ToolExecutionSnapshotBuilder,
        agent_catalog,
        monitoring_snapshot_builder=None,
        monitoring_profile_catalog=None,
        conversation_input_resolver: ConversationInputResolver | None = None,
        plan_capture_reader=None,
        diagnosis_config=None,
    ) -> None:
        self._uow_factory = uow_factory
        self._investigation_reasoner = investigation_reasoner
        self._playbook_registry = playbook_registry
        self._task_compiler = task_compiler
        self._tool_snapshot_builder = tool_snapshot_builder
        self._agent_catalog = agent_catalog
        self._monitoring_snapshot_builder = monitoring_snapshot_builder
        self._monitoring_profile_catalog = monitoring_profile_catalog
        self._conversation_input_resolver = conversation_input_resolver
        self._plan_capture_reader = plan_capture_reader
        self._diagnosis_config = diagnosis_config or AIOpsDiagnosisConfig()

    def _work_deadline(self, context):
        config = getattr(self, "_diagnosis_config", None) or AIOpsDiagnosisConfig()
        return work_deadline(context.deadline, answer_reserve_seconds=config.answer_reserve_seconds)

    async def execute(self, payload: dict) -> dict:
        """执行首轮规划，并把未预期异常转换为可审计的阶段错误。"""
        try:
            return await self._execute_once(payload)
        except (
            InvestigationPlanValidationError,
            TurnPlanningStageError,
            StarterAdmissionError,
        ):
            raise
        except Exception as exc:
            raise TurnPlanningStageError(exc) from exc

    def _log_image_input_resolution_gate(
        self, context: TurnPlanningContext
    ) -> bool:
        """记录图片输入解析的入口判定，不暴露用户上传内容或标识。"""
        content = tuple(context.content)
        upload_items = tuple(
            item for item in content if item.get("upload_id")
        )
        image_items = tuple(
            item
            for item in content
            if str(item.get("content_type") or "").upper() == "IMAGE"
        )
        image_upload_items = tuple(
            item for item in image_items if item.get("upload_id")
        )
        resolver_bound = self._conversation_input_resolver is not None
        has_upload_reference = bool(upload_items)
        logger.info(
            "图片输入解析入口判定 | turn_id={} | run_id={} | agent_id={} | trace_id={} | resolver_bound={} | content_count={} | image_item_count={} | upload_reference_count={} | image_upload_reference_count={} | image_capability_keys={} | resolution_enabled={}",
            context.turn_id,
            context.ops_run_id,
            context.agent_id,
            context.trace_id,
            resolver_bound,
            len(content),
            len(image_items),
            len(upload_items),
            len(image_upload_items),
            ",".join(sorted(context.image_capabilities)),
            resolver_bound and has_upload_reference,
        )
        return has_upload_reference

    async def _execute_once(self, payload: dict) -> dict:
        try:
            context = await self._prepare(payload)
        except PlanningAlreadyApplied as applied:
            return applied.result
        has_upload_reference = self._log_image_input_resolution_gate(context)
        if self._conversation_input_resolver is not None:
            context = replace(
                context,
                raw_uploads=self._conversation_input_resolver.describe_sources(
                    domain_id=context.domain_id,
                    actor_id=context.actor_id,
                    content=context.content,
                ),
            )
        context = await self._persist_raw_input(context)
        if self._conversation_input_resolver is not None and has_upload_reference:
            content, uploads = await self._conversation_input_resolver.resolve(
                domain_id=context.domain_id,
                actor_id=context.actor_id,
                content=context.content,
                image_capabilities=context.image_capabilities,
                run_id=str(context.ops_run_id),
                agent_id=str(context.agent_id),
                trace_id=context.trace_id,
            )
            context = replace(
                context, content=content, resolved_uploads=uploads
            )
            context = await self._persist_input_extractions(context)
        planner_model_snapshot = await self._agent_catalog.resolve_planner_model(
            agent_id=context.agent_id,
            domain_id=context.domain_id,
            trace_id=context.trace_id,
        )
        diagnosis_model_snapshot = (
            await self._agent_catalog.resolve_diagnosis_model(
                agent_id=context.agent_id,
                domain_id=context.domain_id,
                trace_id=context.trace_id,
            )
        )
        fixed_tools = self._tool_snapshot_builder.discover_tools(
            context.capabilities
        )
        discovered_tools = available_tools(
            self._tool_snapshot_builder,
            context.capabilities,
            searchable_uploads=tuple(
                item
                for item in context.resolved_uploads
                if item.searchable_payload_uri is not None
            ),
        )
        discovered_playbooks = available_playbooks(
            self._playbook_registry, context.capabilities
        )
        if context.workflow_kind == "INSPECTION":
            investigation, planning_tools, planning_route = (
                await self._plan_template_inspection(
                    context=context,
                    fixed_tools=fixed_tools,
                )
            )
            investigation = self._bind_target_to_plan(
                investigation=investigation,
                target_context=context.target_context,
                available_tools=planning_tools,
            )
            investigation, dynamic_queries, source_queries, attachment_searches = (
                self._prepare_query_inputs(
                    investigation=investigation,
                    context=context,
                )
            )
            planning_receipt = None
        elif context.conversation_starter:
            investigation, planning_tools, planning_playbooks, planning_route = (
                await self._plan_conversation_starter(
                    context=context,
                    available_tools=discovered_tools,
                    available_playbooks=discovered_playbooks,
                )
            )
            investigation = self._bind_target_to_plan(
                    investigation=self._apply_default_temporal_windows(
                        reset_model_deferred_flags(investigation)
                    ),
                    target_context=context.target_context,
                    available_tools=planning_tools,
                )
            rewritten = rewrite_incomplete_discovery_actions(
                investigation=investigation,
                available_tools=planning_tools,
            )
            if rewritten is not None:
                investigation = rewritten
            investigation, dynamic_queries, source_queries, attachment_searches = (
                self._prepare_query_inputs(
                    investigation=investigation,
                    context=context,
                )
            )
            planning_receipt = None
        elif context.target_context.get("sql_selection") and self._compact_question(context) is not None:
            investigation = selected_sql_investigation(
                question=context.question, target_context=context.target_context, tools=discovered_tools,
            )
            planning_tools, planning_playbooks = discovered_tools, discovered_playbooks
            investigation = self._bind_target_to_plan(
                investigation=investigation, target_context=context.target_context, available_tools=planning_tools,
            )
            investigation, dynamic_queries, source_queries, attachment_searches = self._prepare_query_inputs(
                investigation=investigation, context=context,
            )
            planning_receipt = None
            planning_route = {
                "mode": "SELECTED_SQL_EVIDENCE_FIRST",
                "public_summary": "已定位所选 SQL，先读取主体事实，再按证据决定后续调查",
            }
        else:
            planned, planning_tools, planning_playbooks, planning_route = (
                await self._plan_initial(
                    context=context,
                    available_tools=discovered_tools,
                    available_playbooks=discovered_playbooks,
                    planner_model_snapshot=planner_model_snapshot,
                )
            )
            planned, investigation, dynamic_queries, source_queries = (
                await self._prepare_queries_with_repair(
                    context=context,
                    planned=planned,
                    available_tools=planning_tools,
                    available_playbooks=planning_playbooks,
                    model_snapshot=planner_model_snapshot,
                    revision_no=1,
                )
            )
            attachment_searches = tuple(
                source_queries.get("attachment_search", ())
            )
            source_queries = {
                key: value
                for key, value in source_queries.items()
                if key != "attachment_search"
            }
            planning_receipt = planned.receipt
        playbook_plan = build_playbook_plan(self._playbook_registry)
        alert_diagnosis = bool(
            context.source_run_evidence
            and context.source_run_evidence.get("source_kind") == "SITUATION"
        )
        monitoring_requested = self._requires_monitoring_snapshot(
            investigation=investigation,
            inspection=bool(context.inspection),
            alert_diagnosis=alert_diagnosis,
        )
        monitoring_execution = (
            await self._prepare_monitoring(
                context,
                requested_window_seconds=(
                    investigation.task_frame.visualization_window_seconds
                    or investigation.task_frame.requested_window_seconds
                ),
                visualization_profile_id=investigation.task_frame.visualization_profile_id,
                requested_metric_codes=(
                    chart_profile_metric_codes(
                        investigation.task_frame.visualization_profile_id
                    )
                    or None
                ),
                align_with_realtime_profile=(
                    bool(context.inspection)
                    or alert_diagnosis
                    or investigation.task_frame.visualization_profile_id
                    in {"health.overview", "performance.current"}
                ),
            )
            if monitoring_requested
            else {}
        )
        if monitoring_requested:
            monitoring_execution = {
                **monitoring_execution,
                **source_queries,
            }
        monitoring_binding_ids = (
            tuple(monitoring_execution.get("observation_binding_ids", ()))
            if monitoring_requested
            else ()
        )
        log_binding_ids = (
            tuple(monitoring_execution.get("log_binding_ids", ()))
            if monitoring_requested
            else ()
        )
        investigation = freeze_automatic_entry_intent(
            investigation,
            workflow_kind=str(context.workflow_kind or ""),
        )
        if investigation.task_frame.diagnostic_profile in {DiagnosticProfile.SINGLE_SQL_PERFORMANCE, DiagnosticProfile.SQL_COMPARISON}:
            context = replace(context, prior_sql_evidence=await self._load_prior_sql_evidence(
                context, task_frame=investigation.task_frame.model_dump(mode="json"),
            ))
        context = replace(context, future_observation_evidence=await self._load_future_observation_evidence(context))
        context = replace(context, sql_plan_capture_evidence=await self._load_sql_plan_capture_evidence(
            context, task_frame=investigation.task_frame.model_dump(mode="json"),
        ))
        compiled = self._task_compiler.compile(
            playbook_plan,
            monitoring_binding_ids=monitoring_binding_ids,
            log_binding_ids=log_binding_ids,
            user_evidence_artifact_keys=self._initial_user_evidence_keys(
                context, include_prior_sql=(investigation.task_frame.diagnostic_profile in {DiagnosticProfile.SINGLE_SQL_PERFORMANCE, DiagnosticProfile.SQL_COMPARISON})
            ),
            include_change=(
                investigation.task_frame.action_intent != ActionIntent.NONE
            ),
            investigation_actions=executable_plan_actions(
                investigation.plan.actions
            ),
        )
        execution_snapshot = self._tool_snapshot_builder.build(
            plan=playbook_plan,
            compiled=compiled,
            capabilities=context.capabilities,
            database_execution=context.database_execution,
            dynamic_queries=dynamic_queries,
            direct_actions=catalog_direct_actions(investigation.plan.actions),
        )
        return await self._persist(
            context=context,
            investigation=investigation,
            planning_receipt=planning_receipt,
            playbook_plan=playbook_plan,
            compiled=compiled,
            execution_snapshot=execution_snapshot,
            diagnosis_model_snapshot=diagnosis_model_snapshot,
            planner_model_snapshot=planner_model_snapshot,
            planning_route=planning_route,
            monitoring_requested=monitoring_requested,
            monitoring_execution=monitoring_execution,
            attachment_searches=attachment_searches,
        )

    async def _plan_conversation_starter(
        self,
        *,
        context: TurnPlanningContext,
        available_tools: tuple[dict, ...],
        available_playbooks: tuple[dict, ...],
    ) -> tuple[
        InvestigationPlanningOutput,
        tuple[dict, ...],
        tuple[dict, ...],
        dict,
    ]:
        """把已验证功能入口编译成固定调查计划，不调用模型分类。"""
        starter = dict(context.conversation_starter)
        planning = dict(starter.get("planning") or {})
        kind = str(planning.get("kind") or "")
        parameters = dict(starter.get("parameters") or {})
        title = str(
            starter.get("title")
            or starter.get("starter_id")
            or "功能入口"
        )
        if kind == "IMPLEMENTATION":
            profile = ImplementationProfile(
                str(planning["implementation_profile"])
            )
            compact = CompactPlanningOutput(
                planning_mode=CompactPlanningMode.IMPLEMENTATION_RUNBOOK,
                objectives=(TaskObjective.PLAN,),
                action_intent=ActionIntent.NONE,
                diagnostic_profile=DiagnosticProfile.GENERAL,
                implementation_profile=profile,
                evidence_source_strategy=EvidenceSourceStrategy.DATABASE_FIRST,
                subject_ref={
                    "implementation_parameters": parameters,
                    "implementation_generation": {
                        "starter_id": starter.get("starter_id"),
                        "catalog_version": starter.get("catalog_version"),
                        "supplied_parameters": parameters,
                    },
                },
                problem_statement=f"生成{title}",
                success_criteria=("生成完整、可下载、可执行的实施操作文档",),
                public_reasoning_summary=f"已按功能入口固定为 {profile.value} 实施档案",
            )
            investigation = self._implementation_runbook_output(
                question=context.question,
                compact=compact,
                target_context=context.target_context,
            )
            requested_tool_ids = self._profile_tool_ids(compact, context.target_context)
            requested_playbook_ids = self._profile_playbook_ids(
                compact, context.target_context, available_playbooks
            )
        elif kind == "SINGLE_SQL":
            subject = sql_starter_subject(parameters, str(context.target_context.get("db_type") or ""))
            sql_id = self._single_sql_subject_value(subject)
            compact = CompactPlanningOutput(
                planning_mode=CompactPlanningMode.READ_ONLY_LOOKUP,
                objectives=(TaskObjective.DIAGNOSE,),
                action_intent=ActionIntent.NONE,
                diagnostic_profile=DiagnosticProfile.SINGLE_SQL_PERFORMANCE,
                implementation_profile=ImplementationProfile.NONE,
                evidence_source_strategy=EvidenceSourceStrategy.DATABASE_FIRST,
                subject_ref=subject,
                problem_statement=f"深度分析 SQL {sql_id}",
                success_criteria=("形成单 SQL 性能证据基线和优化结论",),
                public_reasoning_summary="已按单 SQL 固定诊断档案建立计划",
            )
            investigation = self._single_sql_investigation_output(
                question=context.question,
                compact=compact,
                target_context=context.target_context,
                subject=subject,
            )
            requested_tool_ids = self._profile_tool_ids(compact, context.target_context)
            requested_playbook_ids = self._profile_playbook_ids(
                compact, context.target_context, available_playbooks
            )
        else:
            investigation, requested_tool_ids = self._starter_diagnostic_output(
                context=context,
                kind=kind,
                planning=planning,
                parameters=parameters,
                title=title,
            )
            requested_playbook_ids = ()
            if kind == "TOP_SQL_LIST":
                investigation, reference_tool = add_top_sql_reference(
                    investigation, db_type=str(context.target_context.get("db_type") or ""),
                    available_tools=available_tools,
                )
                if reference_tool:
                    requested_tool_ids = (*requested_tool_ids, reference_tool)
        require_starter_candidates(
            tools=available_tools,
            playbooks=available_playbooks,
            tool_ids=tuple(requested_tool_ids),
            playbook_ids=tuple(requested_playbook_ids),
        )
        planning_tools, planning_playbooks = select_planning_candidates(
            tools=available_tools,
            playbooks=available_playbooks,
            tool_ids=tuple(requested_tool_ids),
            playbook_ids=tuple(requested_playbook_ids),
        )
        planning_tools = self._include_identity_tool(
            planning_tools, available_tools
        )
        route = {
            "mode": "CONVERSATION_STARTER",
            "starter_id": starter.get("starter_id"),
            "catalog_version": starter.get("catalog_version"),
            "public_summary": f"已按功能入口“{title}”建立确定性执行计划",
            "selected_tool_ids": [item["tool_id"] for item in planning_tools],
            "selected_playbook_ids": [
                item["playbook_id"] for item in planning_playbooks
            ],
        }
        await self._record_planning_route(
            context=context,
            mode=route["mode"],
            public_summary=route["public_summary"],
            public_sections=[
                {"title": "已选择功能", "items": [title]},
                {
                    "title": "执行方式",
                    "items": ["使用版本化功能目录直接编译计划，不进行模型意图分类"],
                },
            ],
        )
        return investigation, planning_tools, planning_playbooks, route

    def _starter_diagnostic_output(
        self,
        *,
        context: TurnPlanningContext,
        kind: str,
        planning: dict,
        parameters: dict,
        title: str,
    ) -> tuple[InvestigationPlanningOutput, tuple[str, ...]]:
        """编译报告和通用诊断入口的固定 Tool DAG。"""
        db_type = str(context.target_context.get("db_type") or "")
        tool_ids = tuple(str(value) for value in planning.get("tool_ids", ()))
        inputs: dict[str, dict] = {}
        objectives = (TaskObjective.DIAGNOSE,)
        completion_requirements: tuple[CompletionRequirement, ...] = ()
        strategy = EvidenceSourceStrategy.DATABASE_FIRST
        requested_window_seconds = None
        visualization_profile_id = str(
            planning.get("visualization_profile_id") or ""
        ).strip() or None
        visualization_window_seconds = chart_profile_window_seconds(
            visualization_profile_id
        )
        temporal_mode = TemporalAnalysisMode.CURRENT
        if kind == "TOP_SQL_LIST":
            from aiops_agent.application.top_sql_metrics import OPTION_FIELDS, TopSqlOptions
            try:
                TopSqlOptions.model_validate({key: value for key, value in parameters.items() if key in OPTION_FIELDS}).validate_database(db_type)
            except ValueError as exc:
                raise validation_failed(str(exc)) from exc
            tool_ids = ("db.instance.identity", TOP_SQL_WINDOW_TOOL)
            inputs[TOP_SQL_WINDOW_TOOL] = freeze_top_sql_window(
                parameters, now=datetime.now(UTC)
            )
            start = datetime.fromisoformat(inputs[TOP_SQL_WINDOW_TOOL]["period_start"])
            end = datetime.fromisoformat(inputs[TOP_SQL_WINDOW_TOOL]["period_end"])
            requested_window_seconds = int((end - start).total_seconds())
            temporal_mode = TemporalAnalysisMode.HISTORICAL
        elif kind == "CURRENT_SQL_LIST":
            tool_ids = ("db.instance.identity", "db.sql.active_current")
            inputs["db.sql.active_current"] = {"limit": int(parameters.get("limit") or 10)}
        elif kind == "ALERT_LOG_LIST":
            tool_ids = (
                "db.instance.identity", "db.oracle.alert_log.list",
            )
            inputs["db.oracle.alert_log.list"] = {
                "hours": int(parameters.get("hours") or 24),
                "scope": str(parameters.get("scope") or "IMPORTANT"),
                "keyword": str(parameters.get("keyword") or ""),
                "limit": int(parameters.get("limit") or 50),
            }
            requested_window_seconds = inputs[
                "db.oracle.alert_log.list"
            ]["hours"] * 3_600
            temporal_mode = TemporalAnalysisMode.HISTORICAL
        elif kind == "CURRENT_PERFORMANCE":
            tool_ids = COMMON_BASELINES[kind][db_type]
        elif kind == "REPLICATION":
            tool_ids = COMMON_BASELINES[kind][db_type]
        elif kind == "BACKUP_RECOVERY":
            tool_ids = {
                "ORACLE": (
                    "db.instance.identity",
                    "db.backup.recent_jobs",
                    "db.backup.rman_configuration",
                    "db.recovery.capabilities",
                ),
                "POSTGRESQL": (
                    "db.instance.identity",
                    "db.postgresql.archiver.status",
                    "db.postgresql.wal.statistics",
                    "db.postgresql.wal.receiver",
                ),
                "MYSQL": (
                    "db.instance.identity",
                    "db.mysql.binlog.status",
                    "db.mysql.replication.channel_status",
                ),
            }.get(db_type, ("db.instance.identity",))
        elif kind == "STORAGE_TREND":
            if db_type == "MYSQL":
                tool_ids = tuple(dict.fromkeys((*tool_ids, "db.storage.locations")))
            days = int(parameters.get("days") or 7)
            requested_window_seconds = days * 86_400
            visualization_window_seconds = requested_window_seconds
            temporal_mode = TemporalAnalysisMode.HISTORICAL
            strategy = EvidenceSourceStrategy.MONITORING_FIRST
        elif kind == "AWR_REPORT":
            tool_ids = (
                "db.instance.identity",
                "db.oracle.awr.snapshots",
                "db.oracle.awr.report",
            )
            inputs["db.oracle.awr.report"] = {
                "begin_snapshot_id": parameters["begin_time"],
                "end_snapshot_id": parameters["end_time"],
            }
            objectives = (TaskObjective.DIAGNOSE,)
            completion_requirements = (
                CompletionRequirement(
                    requirement_id="r1",
                    description="生成正式 AWR 报告",
                    accepted_tool_ids=("db.oracle.awr.report",),
                    accepted_evidence_kinds=("AWR_REPORT",),
                    minimum_successful_results=1,
                ),
            )
        elif kind == "AWR_DIFF":
            tool_ids = (
                "db.instance.identity",
                "db.oracle.awr.snapshots",
                "db.oracle.awr.report",
                "db.oracle.awr.diff_report",
            )
            objectives = (TaskObjective.DIAGNOSE, TaskObjective.COMPARE)
            completion_requirements = (
                CompletionRequirement(
                    requirement_id="r1",
                    description="生成正式 AWR 对比报告",
                    accepted_tool_ids=("db.oracle.awr.diff_report",),
                    accepted_evidence_kinds=("AWR_DIFF_REPORT",),
                    minimum_successful_results=1,
                ),
            )
        elif kind == "ASH_REPORT":
            inputs["db.oracle.ash.report"] = {
                "begin_time": parameters["begin_time"],
                "end_time": parameters["end_time"],
            }
            completion_requirements = (
                CompletionRequirement(
                    requirement_id="r1",
                    description="生成正式 ASH 报告",
                    accepted_tool_ids=("db.oracle.ash.report",),
                    accepted_evidence_kinds=("ASH_REPORT",),
                    minimum_successful_results=1,
                ),
            )
        if (
            visualization_profile_id
            and strategy == EvidenceSourceStrategy.DATABASE_FIRST
        ):
            strategy = EvidenceSourceStrategy.COMBINED
        actions: list[InvestigationAction] = []
        if kind == "AWR_DIFF":
            from aiops_agent.application.native_reports import report_time_parameters
            parameters = report_time_parameters("oracle.report.awr-diff", parameters, "", reference_time=datetime.now(UTC))
            actions = [
                InvestigationAction(
                    action_id="a1",
                    question="核对数据库实例身份",
                    tool_id="db.instance.identity",
                    input={},
                    expected_evidence_kind="DATABASE_IDENTITY",
                    measurement_semantics=(
                        MeasurementSemantics.CURRENT_ACTIVITY
                    ),
                ),
                InvestigationAction(
                    action_id="a2",
                    question="列出可用 AWR 快照",
                    tool_id="db.oracle.awr.snapshots",
                    input={},
                    expected_evidence_kind="AWR_SNAPSHOTS",
                    measurement_semantics=(
                        MeasurementSemantics.SNAPSHOT_DELTA
                    ),
                    depends_on=("a1",),
                ),
                InvestigationAction(
                    action_id="a3",
                    question="生成第一个时间区间的 AWR",
                    tool_id="db.oracle.awr.report",
                    input={
                        "begin_snapshot_id": parameters["first_begin_time"],
                        "end_snapshot_id": parameters["first_end_time"],
                    },
                    expected_evidence_kind="AWR_REPORT",
                    measurement_semantics=(
                        MeasurementSemantics.SNAPSHOT_DELTA
                    ),
                    depends_on=("a2",),
                    deferred=True,
                ),
                InvestigationAction(
                    action_id="a4",
                    question="生成第二个时间区间的 AWR",
                    tool_id="db.oracle.awr.report",
                    input={
                        "begin_snapshot_id": parameters["second_begin_time"],
                        "end_snapshot_id": parameters["second_end_time"],
                    },
                    expected_evidence_kind="AWR_REPORT",
                    measurement_semantics=(
                        MeasurementSemantics.SNAPSHOT_DELTA
                    ),
                    depends_on=("a2",),
                    deferred=True,
                ),
                InvestigationAction(
                    action_id="a5",
                    question="生成两个等长区间的 AWR 对比报告",
                    tool_id="db.oracle.awr.diff_report",
                    input={
                        "baseline_begin_snapshot_id": parameters["first_begin_time"],
                        "baseline_end_snapshot_id": parameters["first_end_time"],
                        "after_begin_snapshot_id": parameters["second_begin_time"],
                        "after_end_snapshot_id": parameters["second_end_time"],
                    },
                    expected_evidence_kind="AWR_DIFF_REPORT",
                    measurement_semantics=(
                        MeasurementSemantics.SNAPSHOT_DELTA
                    ),
                    depends_on=("a3", "a4"),
                    deferred=True,
                ),
            ]
        else:
            for index, tool_id in enumerate(tool_ids, start=1):
                actions.append(
                    InvestigationAction(
                        action_id=f"a{index}",
                        question=f"为“{title}”采集 {tool_id} 事实",
                        tool_id=tool_id,
                        input=dict(inputs.get(tool_id) or {}),
                        expected_evidence_kind=(
                            "AWR_REPORT"
                            if tool_id == "db.oracle.awr.report"
                            else "ASH_REPORT"
                            if tool_id == "db.oracle.ash.report"
                            else "TOP_SQL_LIST"
                            if tool_id == TOP_SQL_WINDOW_TOOL
                            else "CURRENT_SQL_LIST"
                            if tool_id == "db.sql.active_current"
                            else "ALERT_LOG_LIST"
                            if tool_id == "db.oracle.alert_log.list"
                            else "DATABASE_OBSERVATION"
                        ),
                        measurement_semantics=(
                            MeasurementSemantics.SNAPSHOT_DELTA
                            if ".awr." in tool_id or tool_id == TOP_SQL_WINDOW_TOOL
                            else MeasurementSemantics.HISTORICAL_SAMPLES
                            if tool_id == "db.oracle.alert_log.list"
                            else MeasurementSemantics.SNAPSHOT_DELTA
                            if (
                                tool_id == "db.sql.top_current"
                                and db_type == "MYSQL"
                            )
                            else MeasurementSemantics.CUMULATIVE_SINCE_LOAD
                            if (
                                tool_id == "db.sql.top_current"
                                and db_type == "ORACLE"
                            )
                            else MeasurementSemantics(starter_measurement_semantics(tool_id, db_type))
                        ),
                        depends_on=(("a1",) if index > 1 else ()),
                        deferred=(tool_id == "db.oracle.awr.report"),
                    )
                )
        include_analysis = bool(context.conversation_starter.get("include_analysis")) and kind in {"AWR_REPORT", "AWR_DIFF"}
        if include_analysis:
            from aiops_agent.application.diagnosis.awr_facts import AWR_FACT_TOOL_IDS
            windows = tuple(dict(action.input) for action in actions if action.tool_id == "db.oracle.awr.report")
            for tool_id in sorted(AWR_FACT_TOOL_IDS):
                for window in windows:
                    actions.append(InvestigationAction(
                        action_id=f"a{len(actions) + 1}", question="采集报告窗口内的负载、等待及 SQL 统计，用于用户要求的分析",
                        tool_id=tool_id, input=window, expected_evidence_kind="AWR_WINDOW_FACTS",
                        measurement_semantics=MeasurementSemantics.SNAPSHOT_DELTA,
                        depends_on=("a2",), deferred=True,
                    ))
                completion_requirements = (*completion_requirements, CompletionRequirement(
                    requirement_id=f"r{len(completion_requirements) + 1}", description="取得各报告窗口的 AWR 结构化分析事实",
                    accepted_tool_ids=(tool_id,), minimum_successful_results=len(windows),
                ))
            tool_ids = (*tool_ids, *sorted(AWR_FACT_TOOL_IDS))
        output = InvestigationPlanningOutput(
            input_envelope=TurnInputEnvelope(
                materials=(
                    InputMaterial(
                        item_no=1,
                        material_kind=MaterialKind.QUESTION,
                        summary=context.question[:2000],
                        key_facts=(f"功能入口：{title}",),
                        confidence=1,
                        contains_user_evidence=False,
                    ),
                ),
                explicit_question=context.question,
            ),
            task_frame=TaskFrame(
                objectives=objectives,
                problem_statement=f"执行功能入口“{title}”并给出直接结论",
                database_context=dict(context.target_context),
                requested_window_seconds=requested_window_seconds,
                visualization_profile_id=visualization_profile_id,
                visualization_window_seconds=visualization_window_seconds,
                temporal_analysis_mode=temporal_mode,
                known_facts=(f"用户明确选择功能入口：{title}",),
                unknowns=(),
                constraints=(
                    "只执行当前 Target 的只读取证，不执行变更", *COMMON_CONSTRAINTS,
                    *(("按共同业务章节输出：" + "、".join(OUTPUT_SECTIONS[kind]),) if kind in OUTPUT_SECTIONS else ()),
                ),
                success_criteria=(f"完成{title}并正面回答用户问题",),
                completion_requirements=completion_requirements,
                action_intent=ActionIntent.NONE,
                diagnostic_profile=DiagnosticProfile.GENERAL,
                evidence_source_strategy=strategy,
                subject_ref={
                    "conversation_starter": (
                        context.conversation_starter.get("starter_id")
                    ),
                    "primary_result_kind": (
                        kind if kind in {"TOP_SQL_LIST", "CURRENT_SQL_LIST", "ALERT_LOG_LIST", "AWR_REPORT", "ASH_REPORT", "AWR_DIFF"}
                        else None
                    ),
                    **({"report_analysis_requested": True} if include_analysis else {}),
                },
                requires_change=False,
            ),
            plan=InvestigationPlan(revision_no=1, actions=tuple(actions)),
        )
        return output, tool_ids

    async def _plan_template_inspection(
        self,
        *,
        context: TurnPlanningContext,
        fixed_tools: tuple[dict, ...],
    ) -> tuple[InvestigationPlanningOutput, tuple[dict, ...], dict]:
        """按冻结模板建立巡检计划，不把临时查询能力交给模型。"""
        inspection = dict(context.inspection)
        template_id = str(inspection.get("template_id") or "")
        template_version = str(inspection.get("template_version") or "")
        schedule_type = str(inspection.get("schedule_type") or "")
        configured_steps = tuple(inspection.get("evidence_steps") or ())
        selected_check_ids = tuple(
            item
            for item in (inspection.get("selected_check_ids") or ())
            if isinstance(item, str) and item
        )
        if not template_id or not template_version or not configured_steps:
            raise InvestigationPlanValidationError(
                "巡检执行上下文缺少已冻结的固定取证模板"
            )
        tool_index = {
            str(item["tool_id"]): item for item in fixed_tools
        }
        actions: list[InvestigationAction] = []
        unavailable: list[str] = []
        planning_gaps: list[dict] = []
        weekly = schedule_type == "WEEKLY"
        weekly_trend = False
        for step in configured_steps:
            if not isinstance(step, dict):
                raise InvestigationPlanValidationError("巡检模板步骤格式无效")
            tool_id = str(step.get("tool_id") or "")
            title = str(step.get("title") or tool_id)
            supported_db_types = tuple(
                str(value) for value in step.get("supported_db_types", ("ORACLE",))
            )
            if str(context.target_context.get("db_type") or "") not in supported_db_types:
                continue
            if tool_id not in tool_index:
                unavailable.append(title)
                continue
            trend_required = bool(step.get("trend_required")) or (
                str(step.get("measurement_semantics") or "")
                == MeasurementSemantics.HISTORICAL_SAMPLES
            )
            if weekly and trend_required:
                weekly_trend = True
            question = (
                f"巡检{title}，确认本期变化趋势和异常信号。"
                if weekly and trend_required
                else f"巡检{title}，确认当前状态和异常信号。"
            )
            action = InvestigationAction(
                action_id=f"a{len(actions) + 1}",
                question=question,
                tool_id=tool_id,
                input=dict(step.get("input") or {}),
                expected_evidence_kind=str(
                    step.get("expected_evidence_kind") or "INSPECTION"
                ),
                measurement_semantics=MeasurementSemantics(
                    str(
                        step.get("measurement_semantics")
                        or MeasurementSemantics.CURRENT_ACTIVITY
                    )
                ),
                optional=bool(step.get("optional", False)),
            )
            try:
                normalized = self._tool_snapshot_builder.validate_direct_actions(
                    actions=(action,),
                    capabilities=context.capabilities,
                )
            except (LookupError, ValueError) as exc:
                # 冻结模板不能猜测对象参数；隔离坏步骤并保留其余巡检证据。
                unavailable.append(title)
                planning_gaps.append({
                    "source_id": "inspection.template",
                    "step_id": tool_id,
                    "code": "INSPECTION_FIXED_TOOL_INPUT_INVALID",
                    "detail": (
                        f"模板 {template_id}@{template_version} 的检查项"
                        f"“{title}”未执行：{exc}。请在模板中心核对检查项，"
                        "不能猜测 schema 或对象名称。"
                    ),
                    "retryable": False,
                })
                continue
            actions.append(action.model_copy(update={
                "input": normalized[action.action_id],
            }))
        if not actions:
            raise InvestigationPlanValidationError(
                "巡检模板没有可执行的固定取证步骤："
                + (
                    planning_gaps[0]["detail"]
                    if planning_gaps else "、".join(unavailable)
                )
            )
        display_name = str(
            context.target_context.get("display_name")
            or context.target_context.get("target_id")
            or "当前 Target"
        )
        known_facts = [
            f"当前逻辑 Target 为 {display_name}",
            "本轮只执行已勾选检查项对应的固定目录只读工具",
        ]
        success_criteria = [
            "完成全部可用的勾选取证步骤",
            "明确展示已验证发现、处置建议和数据缺口",
        ]
        monitoring_window_seconds = (
            WEEKLY_INSPECTION_WINDOW_SECONDS
            if weekly
            else DAILY_INSPECTION_WINDOW_SECONDS
        )
        if weekly_trend:
            known_facts.append("本期为周检，已勾选需要趋势窗口的检查项")
            success_criteria.append(
                "周趋势必须引用监控证据中的 first、latest、change_per_day 等服务端字段，禁止自行重算"
            )
            success_criteria.append(
                "对有历史证据的容量指标评估未来30天风险，低置信度预测只能作为提示"
            )
        task_frame = TaskFrame(
            objectives=(TaskObjective.DIAGNOSE, TaskObjective.ASSESS),
            problem_statement=(
                f"按巡检模板 {template_id}@{template_version} "
                f"评估 {display_name} 的数据库健康状态"
            ),
            database_context=dict(context.target_context),
            time_scope=(
                "最近7天（周巡检周期）"
                if weekly
                else "当前状态与过去7日基线（日巡检）"
            ),
            requested_window_seconds=monitoring_window_seconds,
            temporal_analysis_mode=(
                TemporalAnalysisMode.HISTORICAL_AND_FORECAST
                if weekly
                else TemporalAnalysisMode.HISTORICAL
            ),
            forecast_scope="未来30天" if weekly else None,
            forecast_horizon_seconds=(
                DEFAULT_FORECAST_HORIZON_SECONDS if weekly else None
            ),
            visualization_profile_id=(
                "inspection.weekly" if weekly_trend else None
            ),
            visualization_window_seconds=(
                monitoring_window_seconds if weekly_trend else None
            ),
            known_facts=tuple(known_facts),
            unknowns=tuple(
                ["勾选检查项的健康证据是否存在异常"]
                + [f"固定工具当前不可用：{item}" for item in unavailable]
            ),
            constraints=(
                "数据库现状仅执行当前Target的固定目录只读工具；历史趋势使用已绑定监控源的确定性指标目录，不生成动态SQL、PromQL或LogQL",
            ),
            success_criteria=tuple(success_criteria),
            action_intent=ActionIntent.NONE,
            evidence_source_strategy=EvidenceSourceStrategy.COMBINED,
            subject_ref={
                "inspection_template_id": template_id,
                "inspection_template_version": template_version,
                "selected_check_ids": list(selected_check_ids),
                "schedule_type": schedule_type,
            },
        )
        output = InvestigationPlanningOutput(
            input_envelope=TurnInputEnvelope(
                materials=(
                    InputMaterial(
                        item_no=1,
                        material_kind=MaterialKind.QUESTION,
                        summary=context.question[:2000],
                        key_facts=(
                            f"巡检模板：{template_id}@{template_version}",
                            f"勾选检查项：{len(selected_check_ids) or len(configured_steps)} 项",
                            f"固定取证步骤：{len(configured_steps)} 项",
                        ),
                        confidence=1,
                        contains_user_evidence=False,
                    ),
                ),
                explicit_question=context.question,
            ),
            task_frame=task_frame,
            plan=InvestigationPlan(revision_no=1, actions=tuple(actions)),
        )
        route = {
            "mode": "TEMPLATE_FIXED_INSPECTION",
            "evidence_gaps": planning_gaps,
            "public_summary": (
                f"已按勾选检查项建立固定只读取证计划（模板 {template_id}@{template_version}）"
            ),
        }
        await self._record_planning_route(
            context=context,
            mode=route["mode"],
            public_summary=route["public_summary"],
            public_sections=[
                {
                    "title": "巡检执行方式",
                    "items": [
                        "仅执行已登记的固定目录工具，不进行模型生成的临时查询"
                    ],
                },
                {
                    "title": "模板覆盖",
                    "items": [
                        f"已配置 {len(configured_steps)} 项，当前可执行 {len(actions)} 项"
                    ],
                },
            ],
        )
        return output, fixed_tools, route

    async def _plan_initial(
        self,
        *,
        context: TurnPlanningContext,
        available_tools: tuple[dict, ...],
        available_playbooks: tuple[dict, ...],
        planner_model_snapshot: dict,
    ):
        """对纯文本问题先做精简语义规划，复杂材料直接进入完整规划。"""
        compact_question = self._compact_question(context)
        if compact_question is None or context.target_context.get("sql_selection"):
            await self._record_planning_route(
                context=context,
                mode="FULL_INVESTIGATION",
                public_summary="输入包含诊断材料，将进行完整调查规划",
                public_sections=[
                    {
                        "title": "为什么进入完整调查",
                        "items": [
                            "需要同时理解用户材料、问题上下文和可用证据，不能直接套用单一查询"
                        ],
                    },
                    {
                        "title": "接下来会做什么",
                        "items": [
                            "识别已知事实与证据缺口",
                            "形成候选假设并选择能够区分假设的只读工具",
                        ],
                    },
                ],
            )
            planned = await self._investigation_reasoner.plan(
                content=context.content,
                conversation_context=context.recent_context,
                target_context=context.target_context,
                prompt_snapshot=context.prompt_snapshot,
                source_run_evidence=context.source_run_evidence,
                available_tools=available_tools,
                available_playbooks=available_playbooks,
                model_snapshot=planner_model_snapshot,
                deadline=self._work_deadline(context),
                idempotency_key=f"turn:{context.turn_id}:investigation:1",
            )
            return planned, available_tools, available_playbooks, {
                "mode": "FULL_INVESTIGATION",
                "public_summary": "输入包含诊断材料，正在进行完整调查规划",
            }

        routed = await self._investigation_reasoner.plan_compact(
            question=compact_question,
            conversation_context=context.recent_context,
            target_context=context.target_context,
            prompt_snapshot=context.prompt_snapshot,
            tool_cards=compact_tool_cards(available_tools),
            available_playbooks=available_playbooks,
            model_snapshot=planner_model_snapshot,
            deadline=self._work_deadline(context),
            idempotency_key=f"turn:{context.turn_id}:compact-planning:1",
        )
        compact = routed.output
        profile_tool_ids = (
            () if compact.diagnostic_profile in {DiagnosticProfile.SINGLE_SQL_PERFORMANCE, DiagnosticProfile.SQL_COMPARISON}
            else self._profile_tool_ids(compact, context.target_context)
        )
        available_tool_ids = {
            str(item["tool_id"]) for item in available_tools
        }
        profile_candidate_ids = tuple(
            tool_id
            for tool_id in profile_tool_ids
            if tool_id in available_tool_ids
        )
        candidate_tool_ids = tuple(
            dict.fromkeys(
                (
                    *compact.selected_tool_ids,
                    *(("db.storage.locations",) if str(context.target_context.get("db_type") or "") == "MYSQL"
                      and compact.temporal_analysis_mode != TemporalAnalysisMode.CURRENT
                      and "db.storage.locations" in available_tool_ids else ()),
                    *(action.tool_id for action in compact.actions),
                    *profile_candidate_ids,
                )
            )
        )
        profile_playbook_ids = self._profile_playbook_ids(
            compact,
            context.target_context,
            available_playbooks,
            source_run_evidence=context.source_run_evidence,
        )
        selected_tools, selected_playbooks = select_planning_candidates(
            tools=available_tools,
            playbooks=available_playbooks,
            tool_ids=candidate_tool_ids,
            playbook_ids=tuple(
                dict.fromkeys(
                    (*compact.selected_playbook_ids, *profile_playbook_ids)
                )
            ),
        )
        compact_actions_missing = (
            compact.planning_mode
            in {
                CompactPlanningMode.READ_ONLY_LOOKUP,
                CompactPlanningMode.CONTROLLED_ACTION,
            }
            and not compact.actions
            and compact.diagnostic_profile == DiagnosticProfile.GENERAL
        )
        compact_route_mismatch = (
            (
                compact.planning_mode
                == CompactPlanningMode.CONTROLLED_ACTION
            )
            != (compact.action_intent != ActionIntent.NONE)
        )
        single_sql_subject = self._single_sql_subject(
            compact, context.target_context
        )
        comparison_sql_subjects = self._comparison_sql_subjects(compact, context.target_context)
        profile_incomplete = (
            (compact.diagnostic_profile == DiagnosticProfile.SQL_COMPARISON and comparison_sql_subjects is None)
            or (
                compact.diagnostic_profile
                == DiagnosticProfile.SINGLE_SQL_PERFORMANCE
                and single_sql_subject is None
            )
            or (
                bool(profile_tool_ids)
                and not set(profile_tool_ids)
                <= {str(item["tool_id"]) for item in selected_tools}
            )
        )
        compact_route_incomplete = (
            compact_actions_missing
            or compact_route_mismatch
            or profile_incomplete
        )
        if compact_route_incomplete:
            # 精简模型已经完成语义选路，但可能因“该表”“按前述方案”等
            # 对话指代而无法安全生成参数。统一升级到携带完整上下文的 Planner；
            # 若精简模型连候选能力也未选出，则恢复完整能力集，避免二次空计划。
            if not selected_tools:
                selected_tools = available_tools
            if not selected_playbooks:
                selected_playbooks = available_playbooks
        selected_tools = self._include_identity_tool(
            selected_tools, available_tools
        )
        effective_mode = (
            CompactPlanningMode.FULL_INVESTIGATION
            if compact_route_incomplete
            else CompactPlanningMode.FULL_INVESTIGATION
            if single_sql_subject is not None or comparison_sql_subjects is not None
            else compact.planning_mode
        )
        public_summary = compact.public_reasoning_summary
        if single_sql_subject is not None or comparison_sql_subjects is not None:
            normalized = single_sql_subject if single_sql_subject is not None else {"subjects": list(comparison_sql_subjects)}
            compact = compact.model_copy(update={"subject_ref": normalized})
            public_summary = "已确定 SQL 诊断对象，将按各自完整主体形成独立取证与比较计划"
            # 不用固定基线替代诊断；目录外受控观察也必须可被规划器选择。
            selected_tools = available_tools
            selected_playbooks = available_playbooks
        if compact_route_incomplete:
            public_summary = (
                "精简路由已识别任务方向，但尚未形成可执行的前置核验，"
                "正在结合对话上下文生成完整调查计划"
                if compact_actions_missing
                else "精简路由信息不完整，正在由完整 Planner 重新确认调查对象和用户诉求"
            )
        route_snapshot = {
            "mode": str(effective_mode),
            "public_summary": public_summary,
            "selected_tool_ids": [
                str(item["tool_id"]) for item in selected_tools
            ],
            "selected_playbook_ids": [
                str(item["playbook_id"]) for item in selected_playbooks
            ],
            "model_receipt": routed.receipt.model_dump(mode="json"),
            "diagnostic_profile": str(compact.diagnostic_profile),
            "implementation_profile": str(compact.implementation_profile),
            "subject_ref": dict(compact.subject_ref),
        }
        if compact_route_incomplete:
            route_snapshot.update(
                {
                    "compact_mode": str(compact.planning_mode),
                    "fallback_reason": (
                        "COMPACT_ACTIONS_MISSING"
                        if compact_actions_missing
                        else "COMPACT_ACTION_INTENT_MISMATCH"
                        if compact_route_mismatch
                        else "COMPACT_DIAGNOSTIC_PROFILE_INCOMPLETE"
                    ),
                }
            )
        await self._record_planning_route(
            context=context,
            mode=str(effective_mode),
            public_summary=public_summary,
            public_sections=[
                {
                    "title": "问题判断",
                    "items": [compact.problem_statement],
                },
                {
                    "title": "规划选择",
                    "items": [public_summary],
                },
                {
                    "title": "完成标准",
                    "items": list(compact.success_criteria),
                },
            ],
        )
        if (
            not compact_route_incomplete
            and compact.planning_mode
            == CompactPlanningMode.IMPLEMENTATION_RUNBOOK
        ):
            output = self._implementation_runbook_output(
                question=compact_question,
                compact=compact,
                target_context=context.target_context,
            )
            return (
                StructuredModelResult(output=output, receipt=routed.receipt),
                selected_tools,
                selected_playbooks,
                route_snapshot,
            )
        if single_sql_subject is None and comparison_sql_subjects is None and not compact_route_incomplete and compact.planning_mode in {
            CompactPlanningMode.READ_ONLY_LOOKUP,
            CompactPlanningMode.CONTROLLED_ACTION,
        }:
            output = self._compact_investigation_output(
                question=compact_question,
                compact=compact,
                target_context=context.target_context,
            )
            return (
                StructuredModelResult(output=output, receipt=routed.receipt),
                selected_tools,
                selected_playbooks,
                route_snapshot,
            )
        planned = await self._investigation_reasoner.plan(
            content=context.content,
            conversation_context=context.recent_context,
            target_context=context.target_context,
            prompt_snapshot=context.prompt_snapshot,
            source_run_evidence=context.source_run_evidence,
            available_tools=selected_tools,
            available_playbooks=selected_playbooks,
            model_snapshot=planner_model_snapshot,
            deadline=self._work_deadline(context),
            idempotency_key=f"turn:{context.turn_id}:investigation:1",
        )
        planned = StructuredModelResult(
            output=self._align_full_plan_with_compact(
                investigation=planned.output,
                compact=compact,
            ),
            receipt=planned.receipt,
        )
        return planned, selected_tools, selected_playbooks, route_snapshot

    @staticmethod
    def _align_full_plan_with_compact(
        *,
        investigation: InvestigationPlanningOutput,
        compact,
    ) -> InvestigationPlanningOutput:
        """保持精简语义路由，完整 Planner 只补充假设和调查动作。"""
        task_frame = investigation.task_frame.model_copy(
            update={
                "objectives": compact.objectives,
                "problem_statement": compact.problem_statement,
                "time_scope": compact.time_scope,
                "requested_window_seconds": (
                    compact.requested_window_seconds
                ),
                "temporal_analysis_mode": compact.temporal_analysis_mode,
                "forecast_scope": compact.forecast_scope,
                "forecast_horizon_seconds": (
                    compact.forecast_horizon_seconds
                ),
                "success_criteria": compact.success_criteria,
                "completion_requirements": (
                    compact.completion_requirements
                ),
                "action_intent": compact.action_intent,
                "diagnostic_profile": compact.diagnostic_profile,
                "implementation_profile": compact.implementation_profile,
                "evidence_source_strategy": (
                    compact.evidence_source_strategy
                ),
                "subject_ref": dict(compact.subject_ref),
                "requires_change": (
                    compact.action_intent == ActionIntent.EXECUTE
                ),
            }
        )
        return investigation.model_copy(update={"task_frame": task_frame})

    @classmethod
    def _profile_tool_ids(
        cls, compact, target_context: dict | None = None
    ) -> tuple[str, ...]:
        """把模型选择的诊断或实施档案展开为确定性 Tool 集合。"""
        implementation = cls.IMPLEMENTATION_PROFILE_CATALOG.get(
            compact.implementation_profile
        )
        if implementation is not None:
            return ("db.instance.identity", implementation[0])
        subject = cls._single_sql_subject(compact, target_context or {})
        if subject is None:
            return ()
        if subject["subject_type"] == "ORACLE_SQL_ID":
            return (
                "db.sql.cursor_details",
                "db.oracle.statement.plan",
                "db.oracle.statement.bind_metadata",
                "db.sql.object_statistics",
                "db.sql.object_indexes",
                "db.sql.object_dependencies",
                "db.sql.object_candidates",
            )
        if subject["subject_type"] == "MYSQL_DIGEST":
            return (
                "db.sql.cursor_details",
                "db.mysql.statement.history",
                "db.mysql.statement.plan",
                "db.sql.object_statistics",
                "db.table.statistics",
                "db.index.health",
                "db.mysql.statistics.health",
                "db.mysql.lock.current",
                "db.instance.parameters",
                "db.sql.object_indexes",
                "db.sql.object_dependencies",
                "db.sql.object_candidates",
            )
        return (
            "db.postgresql.statement.subjects",
            "db.postgresql.statement.details",
            "db.postgresql.statement.plan",
            "db.sql.object_statistics",
            "db.postgresql.table.statistics",
            "db.postgresql.index.statistics",
            "db.session.current_sql",
            "db.postgresql.lock.tree",
            "db.transaction.long_running",
            "db.instance.parameters",
            "db.sql.object_indexes",
            "db.sql.object_dependencies",
            "db.sql.object_candidates",
        )

    @classmethod
    def _profile_playbook_ids(
        cls,
        compact,
        target_context: dict,
        available_playbooks: tuple[dict, ...],
        *,
        source_run_evidence: dict | None = None,
    ) -> tuple[str, ...]:
        """确定性加入实施档案、单 SQL 或告警推荐 Playbook。"""
        available_ids = {
            str(item["playbook_id"]) for item in available_playbooks
        }
        implementation = cls.IMPLEMENTATION_PROFILE_CATALOG.get(
            getattr(compact, "implementation_profile", ImplementationProfile.NONE)
        )
        if implementation is not None:
            playbook_id = implementation[1]
            return (playbook_id,) if playbook_id in available_ids else ()
        selected: list[str] = []
        if (
            compact.diagnostic_profile
            == DiagnosticProfile.SINGLE_SQL_PERFORMANCE
        ):
            subject = cls._single_sql_subject(compact, target_context)
            if subject is not None:
                selected.append(
                    cls.SINGLE_SQL_HEALTHCHECK_PLAYBOOK_IDS[
                        str(subject["subject_type"])
                    ]
                )
        payload = dict((source_run_evidence or {}).get("payload") or {})
        for event in payload.get("signal_events") or ():
            attributes = dict(event.get("provider_attributes") or {})
            database_type = str(attributes.get("database_type") or "")
            if database_type and database_type != str(
                target_context.get("db_type") or ""
            ):
                continue
            playbook_id = str(
                attributes.get("recommended_playbook_id") or ""
            )
            if playbook_id:
                selected.append(playbook_id)
        return tuple(
            item
            for item in dict.fromkeys(selected)
            if item in available_ids
        )

    @classmethod
    def _suggested_single_sql_playbook_ids(
        cls, compact, subject: dict[str, str]
    ) -> tuple[str, ...]:
        """单 SQL 调查始终建议 SQLHC 语义 Playbook，不依赖模型临场选择。"""
        return tuple(
            dict.fromkeys(
                (
                    *compact.selected_playbook_ids,
                    cls.SINGLE_SQL_HEALTHCHECK_PLAYBOOK_IDS[
                        subject["subject_type"]
                    ],
                )
            )
        )

    @staticmethod
    def _single_sql_subject(compact, target_context: dict) -> dict[str, Any] | None:
        if compact.diagnostic_profile != DiagnosticProfile.SINGLE_SQL_PERFORMANCE:
            return None
        from aiops_agent.domain.sql_subjects import normalize_sql_subject
        return normalize_sql_subject(compact.subject_ref, str(target_context.get("db_type") or "").strip().upper())

    @staticmethod
    def _comparison_sql_subjects(compact, target_context: dict) -> tuple[dict, ...] | None:
        if compact.diagnostic_profile != DiagnosticProfile.SQL_COMPARISON:
            return None
        from aiops_agent.domain.sql_subjects import normalize_sql_comparison
        return normalize_sql_comparison(compact.subject_ref, str(target_context.get("db_type") or "").strip().upper())

    @staticmethod
    def _single_sql_subject_value(subject: dict[str, Any]) -> str:
        return str(
            subject.get("sql_id")
            or subject.get("digest")
            or subject.get("query_id")
            or ""
        )

    @classmethod
    def _single_sql_investigation_output(
        cls,
        *,
        question: str,
        compact,
        target_context: dict,
        subject: dict[str, Any],
    ) -> InvestigationPlanningOutput:
        """为单 SQL 调优建立不依赖模型临场发挥的核心证据基线。"""
        display_name = str(
            target_context.get("display_name")
            or target_context.get("target_id")
            or "当前 Target"
        )
        subject_value = cls._single_sql_subject_value(subject)
        if subject["subject_type"] == "ORACLE_SQL_ID":
            action_specs = (
            (
                "游标指标",
                "db.sql.cursor_details",
                {"sql_id": subject_value, "limit": 50},
                MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                False,
            ),
            )
            cursor_keys = ("sql_id", "dbid", "inst_id", "container_id", "child_number", "plan_hash_value")
            if all(key in subject for key in cursor_keys):
                cursor_input = {key: subject[key] for key in cursor_keys}
                action_specs += (
                    ("精确游标的缓存计划和 LAST 行源统计", "db.oracle.statement.plan", cursor_input,
                        MeasurementSemantics.CURRENT_ACTIVITY, True),
                    ("精确游标的绑定位置和类型元数据（不读取值）", "db.oracle.statement.bind_metadata", cursor_input,
                        MeasurementSemantics.CURRENT_ACTIVITY, True),
                )
        elif subject["subject_type"] == "MYSQL_DIGEST":
            schema_name = str(subject.get("schema_name") or "")
            action_specs = (
                (
                    "Digest累计性能指标和脱敏样例",
                    "db.sql.cursor_details",
                    {"digest": subject_value, "limit": 50},
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    False,
                ),
                (
                    "近期语句活动与运行时指标",
                    "db.mysql.statement.history",
                    {"limit": 100},
                    MeasurementSemantics.HISTORICAL_SAMPLES,
                    True,
                ),
                (
                    "相关Schema对象I/O统计",
                    "db.sql.object_statistics",
                    {"schema_name": schema_name, "limit": 100},
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    True,
                ),
                (
                    "相关Schema表容量与统计时间",
                    "db.table.statistics",
                    {"schema_name": schema_name, "limit": 100},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    True,
                ),
                (
                    "索引使用与冗余候选证据",
                    "db.index.health",
                    {"limit": 100},
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    True,
                ),
                (
                    "表统计信息健康状态",
                    "db.mysql.statistics.health",
                    {"limit": 100},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    True,
                ),
                (
                    "当前行锁等待事实",
                    "db.mysql.lock.current",
                    {"limit": 100},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    True,
                ),
                (
                    "影响优化器行为的受控参数基线",
                    "db.instance.parameters",
                    {},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    False,
                ),
            )
        else:
            statement_input: dict[str, Any] = {
                "query_id": subject_value,
                "database_oid": int(subject.get("database_oid") or 0),
                "user_oid": int(subject.get("user_oid") or 0),
                "limit": 20,
            }
            exact_subject = all(key in subject for key in ("database_oid", "user_oid", "top_level"))
            if exact_subject:
                statement_input["top_level"] = subject["top_level"]
            action_specs = (
                (
                    "pg_stat_statements累计性能指标和脱敏语句",
                    "db.postgresql.statement.details" if exact_subject else "db.postgresql.statement.subjects",
                    statement_input,
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    False,
                ),
                (
                    "数据库对象容量、扫描和统计信息",
                    "db.sql.object_statistics",
                    {"schema_name": "", "limit": 100},
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    True,
                ),
                (
                    "表级扫描、元组变化和分析时间",
                    "db.postgresql.table.statistics",
                    {"limit": 100},
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    True,
                ),
                (
                    "索引扫描、有效性和容量",
                    "db.postgresql.index.statistics",
                    {"limit": 100},
                    MeasurementSemantics.CUMULATIVE_SINCE_LOAD,
                    True,
                ),
                (
                    "当前执行、等待和会话关联",
                    "db.session.current_sql",
                    {"limit": 100},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    True,
                ),
                (
                    "当前阻塞树和锁对象",
                    "db.postgresql.lock.tree",
                    {"limit": 100},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    True,
                ),
                (
                    "长事务和xmin风险",
                    "db.transaction.long_running",
                    {"min_seconds": 60},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    True,
                ),
                (
                    "优化器、work_mem、parallel和JIT参数基线",
                    "db.instance.parameters",
                    {},
                    MeasurementSemantics.CURRENT_ACTIVITY,
                    False,
                ),
            )
        actions = tuple(
            InvestigationAction(
                action_id=f"a{index}",
                question=f"{subject_value} 的{title}是什么？",
                tool_id=tool_id,
                input=parameters,
                expected_evidence_kind="SINGLE_SQL_PERFORMANCE",
                measurement_semantics=semantics,
                optional=optional,
            )
            for index, (
                title,
                tool_id,
                parameters,
                semantics,
                optional,
            ) in enumerate(action_specs, start=1)
        )
        return InvestigationPlanningOutput(
            input_envelope=TurnInputEnvelope(
                materials=(
                    InputMaterial(
                        item_no=1,
                        material_kind=MaterialKind.QUESTION,
                        summary=question[:2000],
                        key_facts=(
                            f"用户已选择逻辑 Target：{display_name}",
                            "调查对象类型："
                            f"{subject['subject_type']}",
                            f"调查对象：{subject_value}",
                        ),
                        confidence=1,
                        contains_user_evidence=False,
                    ),
                ),
                explicit_question=question,
            ),
            task_frame=TaskFrame(
                objectives=(TaskObjective.DIAGNOSE, TaskObjective.ASSESS),
                problem_statement=compact.problem_statement,
                database_context=dict(target_context),
                time_scope=compact.time_scope,
                requested_window_seconds=(
                    compact.requested_window_seconds
                ),
                temporal_analysis_mode=compact.temporal_analysis_mode,
                forecast_scope=compact.forecast_scope,
                forecast_horizon_seconds=compact.forecast_horizon_seconds,
                known_facts=(
                    f"当前逻辑 Target 为 {display_name}",
                    "待分析对象类型为"
                    f" {subject['subject_type']}，标识为 {subject_value}",
                ),
                unknowns=(
                    "语句资源消耗和执行分布",
                    "执行计划、访问对象与估算偏差",
                    "对象统计信息、直方图和索引状态",
                    "可用的运行时活动、等待与锁证据",
                ),
                constraints=(
                    "只执行当前 Target 的固定只读单 SQL 诊断基线",
                ),
                success_criteria=tuple(
                    dict.fromkeys(
                        (
                            *compact.success_criteria,
                            "取得游标、执行计划和计划对象统计信息证据",
                            "明确区分已验证根因与尚缺的运行时证据",
                        )
                    )
                ),
                action_intent=ActionIntent.NONE,
                diagnostic_profile=(
                    DiagnosticProfile.SINGLE_SQL_PERFORMANCE
                ),
                evidence_source_strategy=(
                    EvidenceSourceStrategy.DATABASE_FIRST
                ),
                subject_ref=dict(subject),
            ),
            plan=InvestigationPlan(revision_no=1, actions=actions),
            suggested_playbook_ids=cls._suggested_single_sql_playbook_ids(
                compact, subject
            ),
        )

    @classmethod
    def _implementation_runbook_output(
        cls,
        *,
        question: str,
        compact,
        target_context: dict,
    ) -> InvestigationPlanningOutput:
        """为实施方案建立固定只读取证计划，不进入受控动作。"""
        profile_config = cls.IMPLEMENTATION_PROFILE_CATALOG.get(
            compact.implementation_profile
        )
        if profile_config is None:
            raise ValueError("实施方案模式缺少受支持的 implementation_profile")
        tool_id, playbook_id, fact_description = profile_config
        implementation_profile = ImplementationProfile(
            str(compact.implementation_profile)
        )
        subject_ref = dict(compact.subject_ref)
        try:
            supplied_parameters = normalize_implementation_parameters(
                implementation_profile,
                dict(subject_ref.get("implementation_parameters") or {}),
            )
        except ValueError as exc:
            raise InvestigationPlanValidationError(
                f"实施文档参数不符合 {implementation_profile.value} 白名单：{exc}"
            ) from exc
        subject_ref["implementation_parameters"] = supplied_parameters
        generation = dict(subject_ref.get("implementation_generation") or {})
        if generation or supplied_parameters:
            generation["supplied_parameters"] = supplied_parameters
            subject_ref["implementation_generation"] = generation
        display_name = str(
            target_context.get("display_name")
            or target_context.get("target_id")
            or "当前 Target"
        )
        actions = (
            InvestigationAction(
                action_id="a1",
                question="核对当前连接的 Oracle 实例身份和数据库角色",
                tool_id="db.instance.identity",
                input={},
                expected_evidence_kind="DATABASE_IDENTITY",
                measurement_semantics=MeasurementSemantics.CURRENT_ACTIVITY,
            ),
            InvestigationAction(
                action_id="a2",
                question=f"取得{fact_description}",
                tool_id=tool_id,
                input={},
                expected_evidence_kind=(
                    implementation_profile.value + "_PRECHECK"
                ),
                measurement_semantics=MeasurementSemantics.CURRENT_ACTIVITY,
                depends_on=("a1",),
            ),
        )
        return InvestigationPlanningOutput(
            input_envelope=TurnInputEnvelope(
                materials=(
                    InputMaterial(
                        item_no=1,
                        material_kind=MaterialKind.QUESTION,
                        summary=question[:2000],
                        key_facts=(f"用户已选择逻辑 Target：{display_name}",),
                        confidence=1,
                        contains_user_evidence=False,
                    ),
                ),
                explicit_question=question,
            ),
            task_frame=TaskFrame(
                objectives=(TaskObjective.PLAN,),
                problem_statement=(
                    "结合当前数据库和已登记运维事实，生成从前置整改到验收回退的完整数据库实施操作文档"
                ),
                database_context=dict(target_context),
                known_facts=(f"当前逻辑 Target 为 {display_name}",),
                unknowns=(
                    "目标主机、网络、存储和软件介质事实",
                    "实施策略、窗口和业务决策事实",
                ),
                constraints=(
                    "本轮只执行固定只读前置核验并生成 Runbook，不执行任何变更命令",
                    "数据库可验证或可安全派生的参数必须直接代入；缺少外部基础设施事实时阻断相关步骤，不生成占位符命令",
                    "用户选择执行具体步骤后才进入受控 Action 和审批",
                ),
                success_criteria=(
                    "覆盖前置检查、整改、实施、验证、停止条件和回退边界",
                    "SQL、RMAN、Shell 和专用工具命令按真实执行器、身份和节点呈现",
                    "所有可复制命令均已代入本轮解析值，不包含未解析占位符",
                    "缺失基础设施事实时保留完整阶段并阻断相关步骤，不伪造值",
                ),
                action_intent=ActionIntent.NONE,
                diagnostic_profile=DiagnosticProfile.GENERAL,
                implementation_profile=implementation_profile,
                evidence_source_strategy=EvidenceSourceStrategy.DATABASE_FIRST,
                subject_ref=subject_ref,
                requires_change=False,
            ),
            plan=InvestigationPlan(revision_no=1, actions=actions),
            suggested_playbook_ids=(playbook_id,),
        )

    async def _record_planning_route(
        self,
        *,
        context: TurnPlanningContext,
        mode: str,
        public_summary: str,
        public_sections: list[dict[str, object]],
    ) -> None:
        """提交模型可公开的规划决策摘要，不记录隐藏推理。"""
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=context.domain_id,
                turn_id=context.turn_id,
                lock=True,
            )
            if turn is None:
                raise resource_not_found("Conversation Turn")
            await self._append_event(
                uow,
                turn,
                event_type="planning.route.selected",
                payload={
                    "planning_mode": mode,
                    "public_summary": public_summary,
                    "public_sections": public_sections,
                },
            )
            await uow.commit()

    async def _load_prior_sql_evidence(self, context: TurnPlanningContext, *, task_frame: dict) -> dict | None:
        """为指定 SQL 有界搜索同会话内隔离校验后的原始证据。"""
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(domain_id=context.domain_id, turn_id=context.turn_id)
            if turn is None or int(turn.turn_no) <= 1:
                return None
            link = await uow.turns.get_run_link(turn_id=context.turn_id, purpose="PRIMARY")
            if link is None or str(link.ops_run_id) != str(context.ops_run_id):
                return None
            run = await uow.runs.get_run(ops_run_id=context.ops_run_id)
            if run is None or run.status != "RUNNING" or any(
                str(getattr(run, key)) != str(getattr(context, key))
                for key in ("domain_id", "target_id", "agent_id", "actor_id")
            ):
                return None
            frozen_target = dict(dict(run.plan_snapshot_json or {}).get("target") or {})
            active_version = context.database_execution.get("target_row_version")
            if (
                frozen_target.get("row_version") is None
                or active_version is None
                or str(frozen_target["row_version"]) != str(active_version)
            ):
                return None
            return await load_prior_sql_evidence(uow=uow, turn=turn, run=run, task_frame=task_frame)

    async def _load_future_observation_evidence(self, context: TurnPlanningContext) -> tuple[dict, ...]:
        """后台采样不触发无人授权的新调查；在后续用户 Turn 中有界复用。"""
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(domain_id=context.domain_id, turn_id=context.turn_id)
            run = await uow.runs.get_run(ops_run_id=context.ops_run_id)
            if turn is None or run is None or run.status != "RUNNING":
                return ()
            return await load_future_observation_evidence(
                uow=uow, turn=turn, run=run, prior_sql=context.prior_sql_evidence,
            )

    async def _load_sql_plan_capture_evidence(self, context, *, task_frame):
        from aiops_agent.application.investigation.sql_plan_evidence import load_sql_plan_capture_evidence
        reader = getattr(self, "_plan_capture_reader", None)
        if reader is None:
            return ()
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(domain_id=context.domain_id, turn_id=context.turn_id)
            run = await uow.runs.get_run(ops_run_id=context.ops_run_id)
            if turn is None or run is None or run.status != "RUNNING":
                return ()
            return await load_sql_plan_capture_evidence(uow=uow, turn=turn, run=run, reader=reader,
                task_frame=task_frame, prior_sql=context.prior_sql_evidence, future=context.future_observation_evidence)

    async def _persist_sql_plan_capture_evidence(self, *, uow, run, turn, entries):
        from aiops_agent.application.investigation.sql_plan_evidence import ARTIFACT_TYPE, SCHEMA, validate_reused_plan_capture
        artifacts = []
        for entry in entries:
            if entry.get("schema_version") == "SQL_PLAN_CAPTURE_SEARCH.v1":
                artifact = self._artifact(ops_run_id=run.ops_run_id, artifact_key=entry["artifact_key"],
                    artifact_type="SQL_PLAN_CAPTURE_SEARCH", schema_version=entry["schema_version"],
                    payload=entry["payload"], producer="aiops.sql-plan-capture-linker", trust_level="SOURCE_VERIFIED")
                await uow.runs.add_artifact(artifact)
                artifacts.append(artifact)
                continue
            artifact = self._artifact(ops_run_id=run.ops_run_id, artifact_key=entry["artifact_key"],
                artifact_type=ARTIFACT_TYPE, schema_version=SCHEMA, payload=entry["payload"],
                producer="aiops.sql-plan-capture-linker", trust_level="SOURCE_VERIFIED")
            artifact.security_level = entry["security_level"]
            if not await validate_reused_plan_capture(uow=uow, run=run, artifact=artifact, turn=turn,
                reader=getattr(self, "_plan_capture_reader", None)):
                artifact.schema_version = "SQL_PLAN_CAPTURE_UNAVAILABLE.v1"
                artifact.payload_json = {"code": "PLAN_CAPTURE_SOURCE_UNAVAILABLE"}
                artifact.content_hash = canonical_hash(artifact.payload_json)
                artifact.byte_size = len(json.dumps(artifact.payload_json).encode())
            await uow.runs.add_artifact(artifact)
            artifacts.append(artifact)
            if artifact.schema_version == SCHEMA:
                await uow.turns.add_evidence(OpsTurnEvidenceEntity(
                    turn_evidence_id=uuid7(), turn_id=turn.turn_id, artifact_id=artifact.artifact_id,
                    source_kind="RUN", evidence_kind="SQL_PLAN_ESTIMATE", confidence=1,
                    evidence_role="CONTEXT", measurement_semantics="NOT_APPLICABLE",
                    observed_at=datetime.fromisoformat(entry["payload"]["document"]["observed_at"]),
                    freshness_status="UNKNOWN", usage_reason="受控估算计划；不证明业务实际执行、原解析环境或参数代表性",
                    linked_by=run.actor_id))
        return tuple(artifacts)

    async def _persist_future_observation_evidence(self, *, uow, run, turn, entries):
        """与本轮计划同事务冻结可重放来源，并登记真实采集时间。"""
        artifacts = []
        for entry in entries:
            artifact = self._artifact(
                ops_run_id=run.ops_run_id, artifact_key=entry["artifact_key"],
                artifact_type=FUTURE_EVIDENCE_TYPE, schema_version="DBA_TOOL_RESULT.v1",
                payload=entry["payload"], producer="aiops.future-observation-linker",
                trust_level="SOURCE_VERIFIED",
            )
            artifact.provenance_json = entry["provenance"]
            artifact.security_level = entry["security_level"]
            if not await validate_reused_future_observation(uow=uow, run=run, artifact=artifact, turn=turn):
                artifact.schema_version = "FUTURE_OBSERVATION_UNAVAILABLE.v1"
                artifact.payload_json = {"code": "FOLLOWUP_SOURCE_UNAVAILABLE"}
                artifact.content_hash = canonical_hash(artifact.payload_json)
                artifact.byte_size = len(json.dumps(artifact.payload_json).encode())
            await uow.runs.add_artifact(artifact)
            artifacts.append(artifact)
            if artifact.schema_version == "DBA_TOOL_RESULT.v1":
                from aiops_agent.contracts.tool_execution import DbaToolResult
                result = DbaToolResult.model_validate(artifact.payload_json)
                await uow.turns.add_evidence(OpsTurnEvidenceEntity(
                    turn_evidence_id=uuid7(), turn_id=turn.turn_id, artifact_id=artifact.artifact_id,
                    source_kind="RUN", evidence_kind="FUTURE_OBSERVATION", confidence=1,
                    evidence_role="CONTEXT", measurement_semantics=str(result.measurement_semantics),
                    observed_at=result.observation_series.finished_at,
                    window_start_at=result.observation_series.started_at,
                    window_end_at=result.observation_series.finished_at,
                    freshness_status="UNKNOWN", usage_reason="同会话后台观察的实际时点，不代表当前值或过去请求窗口",
                    linked_by=run.actor_id,
                ))
        return tuple(artifacts)

    @staticmethod
    def _initial_user_evidence_keys(
        context: TurnPlanningContext,
        *, include_prior_sql: bool = False,
    ) -> tuple[str, ...]:
        """首轮评估必须看到用户输入、上传抽取和继承的来源证据。"""
        return (
            "turn-user-input:1",
            "turn-input-analysis:1",
            *(item["artifact_key"] for item in context.future_observation_evidence),
            *(item["artifact_key"] for item in getattr(context, "sql_plan_capture_evidence", ())),
            *(
                f"turn-upload-extract:{upload.item_no}"
                for upload in context.resolved_uploads
            ),
            *(
                ("turn-source-run-evidence:1",)
                if context.source_run_evidence is not None
                else ()
            ),
            *(("turn-prior-sql-evidence:1",) if include_prior_sql and getattr(context, "prior_sql_evidence", None) else ()),
            *(("target-recovery-assurance:1",) if getattr(context, "recovery_assurance", {}) else ()),
        )

    @staticmethod
    def _compact_question(context: TurnPlanningContext) -> str | None:
        """只按输入结构决定是否启用精简语义路由，不匹配领域关键词。"""
        if context.source_run_evidence is not None or context.resolved_uploads:
            return None
        if len(context.content) != 1:
            return None
        item = context.content[0]
        if str(item.get("content_type")) != "TEXT":
            return None
        question = str(item.get("text") or "").strip()
        if question != str(context.question or "").strip():
            return None
        return question if 0 < len(question) <= 4000 else None

    @staticmethod
    def _include_identity_tool(
        selected_tools: tuple[dict, ...],
        all_tools: tuple[dict, ...],
    ) -> tuple[dict, ...]:
        """数据库动作的实例身份前置工具由服务端补入，不占模型筛选名额。"""
        if not any(
            str(item.get("tool_id", "")).startswith("db.")
            for item in selected_tools
        ):
            return selected_tools
        identity = next(
            (
                item
                for item in all_tools
                if str(item.get("tool_id")) == "db.instance.identity"
            ),
            None,
        )
        if identity is None or any(
            str(item.get("tool_id")) == "db.instance.identity"
            for item in selected_tools
        ):
            return selected_tools
        return (identity, *selected_tools)

    @staticmethod
    def _compact_investigation_output(
        *,
        question: str,
        compact,
        target_context: dict,
    ) -> InvestigationPlanningOutput:
        """把精简查询或受控动作提升为统一调查契约。"""
        display_name = str(
            target_context.get("display_name")
            or target_context.get("target_id")
            or "当前 Target"
        )
        action_intent = compact.action_intent
        controlled_action = action_intent != ActionIntent.NONE
        intent_objective = (
            TaskObjective.CHANGE
            if action_intent == ActionIntent.EXECUTE
            else TaskObjective.PLAN
            if action_intent == ActionIntent.ADVISORY
            else None
        )
        objectives = tuple(
            dict.fromkeys(
                (
                    *compact.objectives,
                    *((intent_objective,) if intent_objective else ()),
                )
            )
        )
        return InvestigationPlanningOutput(
            input_envelope=TurnInputEnvelope(
                materials=(
                    InputMaterial(
                        item_no=1,
                        material_kind=MaterialKind.QUESTION,
                        summary=question[:2000],
                        key_facts=(f"用户已选择逻辑 Target：{display_name}",),
                        confidence=1,
                        contains_user_evidence=False,
                    ),
                ),
                explicit_question=question,
            ),
            task_frame=TaskFrame(
                objectives=objectives,
                problem_statement=compact.problem_statement,
                database_context=dict(target_context),
                time_scope=compact.time_scope,
                requested_window_seconds=(
                    compact.requested_window_seconds
                ),
                temporal_analysis_mode=compact.temporal_analysis_mode,
                forecast_scope=compact.forecast_scope,
                forecast_horizon_seconds=compact.forecast_horizon_seconds,
                known_facts=(f"当前逻辑 Target 为 {display_name}",),
                unknowns=(),
                constraints=(
                    (
                        "仅自动执行当前 Target 的只读前置核验；"
                        + (
                            "只生成登记模板语句，不申请执行"
                            if action_intent == ActionIntent.ADVISORY
                            else "已登记动作必须等待人工审批"
                        )
                        if controlled_action
                        else "仅执行当前 Target 的只读诊断查询"
                    ),
                ),
                success_criteria=compact.success_criteria,
                completion_requirements=compact.completion_requirements,
                action_intent=action_intent,
                diagnostic_profile=compact.diagnostic_profile,
                evidence_source_strategy=(
                    compact.evidence_source_strategy
                ),
                subject_ref=dict(compact.subject_ref),
                requires_change=(action_intent == ActionIntent.EXECUTE),
            ),
            plan=InvestigationPlan(
                revision_no=1,
                actions=compact.actions,
            ),
            suggested_playbook_ids=compact.selected_playbook_ids,
        )

    async def execute_replan(self, payload: dict) -> dict:
        """根据上一轮Evidence Assessment生成并持久化下一轮调查DAG。"""
        revision_no = int(payload["revision_no"])
        if revision_no < 2:
            raise state_conflict("重规划版本号必须大于首轮")
        context = await self._prepare(payload, revision_no=revision_no)
        deadline = self._work_deadline(context)
        if deadline is not None and (deadline - datetime.now(UTC)).total_seconds() <= 1:
            return await self.fall_back_from_replan(
                payload, error_code="MODEL_DEADLINE_EXCEEDED",
            )
        try:
            return await self._execute_replan_once(payload, context=context, revision_no=revision_no)
        except AIOpsModelError:
            if deadline is None or (deadline - datetime.now(UTC)).total_seconds() > 1:
                raise
            return await self.fall_back_from_replan(
                payload, error_code="MODEL_DEADLINE_EXCEEDED",
            )

    async def _execute_replan_once(self, payload: dict, *, context: TurnPlanningContext, revision_no: int) -> dict:
        """工作期限内执行一次补充规划，所有模型阶段共享同一截止时间。"""
        if context.workflow_kind == "INSPECTION":
            return await self.fall_back_from_replan(
                payload,
                error_code="AIOPS_INSPECTION_TEMPLATE_REPLAN_BLOCKED",
            )
        inputs = await self._load_replan_inputs(
            context=context,
            assessment_artifact_id=UUID(
                str(payload["assessment_artifact_id"])
            ),
        )
        planner_model_snapshot = await self._agent_catalog.resolve_planner_model(
            agent_id=context.agent_id,
            domain_id=context.domain_id,
            trace_id=context.trace_id,
        )
        diagnosis_model_snapshot = (
            await self._agent_catalog.resolve_diagnosis_model(
                agent_id=context.agent_id,
                domain_id=context.domain_id,
                trace_id=context.trace_id,
            )
        )
        discovered_tools = available_tools(
            self._tool_snapshot_builder, context.capabilities
        )
        discovered_playbooks = available_playbooks(
            self._playbook_registry, context.capabilities
        )
        from aiops_agent.application.investigation.sql_plan_priority import pending_sql_plan_actions
        from aiops_agent.contracts.turn_answer import TurnEvidenceFact
        plan_actions = pending_sql_plan_actions(
            task_frame=inputs.task_frame, database_type=str(context.capabilities.database_type),
            evidence=tuple(TurnEvidenceFact.model_validate(item) for item in inputs.assessment.get("evidence", ())),
            gaps=inputs.assessment.get("gaps", ()),
            prior_actions=inputs.prior_plan.get("actions", ()),
            available_tool_ids=tuple(item["tool_id"] for item in discovered_tools),
        )
        from aiops_agent.application.diagnosis.oracle_sql_evidence import pending_oracle_sql_actions
        checkpoint = dict(inputs.assessment.get("sql_checkpoint") or {})
        plan_actions += pending_oracle_sql_actions(
            task_frame=inputs.task_frame, database_type=str(context.capabilities.database_type),
            evidence=tuple(TurnEvidenceFact.model_validate(item) for item in inputs.assessment.get("evidence", ())),
            gaps=inputs.assessment.get("gaps", ()), prior_actions=inputs.prior_plan.get("actions", ()),
            available_tool_ids=tuple(item["tool_id"] for item in discovered_tools),
            requests=dict(checkpoint.get("draft") or {}).get("oracle_evidence_requests", ()),
            remaining_seconds=(self._work_deadline(context) - datetime.now(UTC)).total_seconds()
                if getattr(context, "deadline", None) is not None and self._work_deadline(context) else None,
        )
        plan_actions = tuple(action.model_copy(update={"action_id": f"a{index}"})
                             for index, action in enumerate(plan_actions, 1))
        if plan_actions:
            investigation = self._investigation_from_continuation(
                context=context, inputs=inputs, actions=plan_actions, revision_no=revision_no,
            )
            investigation, dynamic_queries, source_queries, _ = self._prepare_query_inputs(
                investigation=investigation, context=context,
            )
            return await self._compile_and_persist_replan(
                context=context, revision_no=revision_no, inputs=inputs, investigation=investigation,
                planning_receipt=None, dynamic_queries=dynamic_queries, source_queries=source_queries,
                diagnosis_model_snapshot=diagnosis_model_snapshot, planner_model_snapshot=planner_model_snapshot,
                public_summary="按已核验 SQL 主体直接补齐只读计划及可用运行证据，不经过模型重规划",
            )
        decision = decide_discovery_continuation(
            plan=inputs.prior_plan,
            tool_results=inputs.tool_results,
            available_tools=discovered_tools,
            question=context.question,
        )
        if decision.action == "ASK_USER":
            logger.info(
                "发现结果无法唯一绑定目录工具，回退依据现有证据回答："
                "turn_id={} unbound={}",
                context.turn_id,
                decision.binding.unbound_action_ids if decision.binding else (),
            )
            return await self.fall_back_from_replan(
                payload,
                error_code="AIOPS_DISCOVERY_BINDING_AMBIGUOUS",
            )
        if decision.action == "CONTINUE":
            investigation = self._investigation_from_continuation(
                context=context,
                inputs=inputs,
                actions=decision.continuation_actions,
                revision_no=revision_no,
            )
            try:
                investigation, dynamic_queries, source_queries, attachment_searches = (
                    self._prepare_query_inputs(
                        investigation=investigation,
                        context=context,
                    )
                )
            except InvestigationPlanValidationError as exc:
                logger.warning(
                    "发现结果绑定后仍未通过目录约束，回退依据现有证据回答："
                    "turn_id={} reason={}",
                    context.turn_id,
                    str(exc),
                )
                return await self.fall_back_from_replan(
                    payload,
                    error_code="AIOPS_DISCOVERY_BINDING_AMBIGUOUS",
                )
            else:
                (
                    investigation,
                    dynamic_queries,
                    source_queries,
                    removed_action_ids,
                ) = self._drop_repeated_replan_actions(
                    investigation=investigation,
                    dynamic_queries=dynamic_queries,
                    source_queries={
                        **source_queries,
                        "attachment_search": attachment_searches,
                    },
                    inputs=inputs,
                )
                if not executable_plan_actions(investigation.plan.actions):
                    logger.info(
                        "重规划未产生新的可执行动作，依据现有证据收敛回答："
                        "turn_id={} removed={}",
                        context.turn_id,
                        removed_action_ids,
                    )
                    return await self.fall_back_from_replan(
                        payload,
                        error_code="AIOPS_REPLAN_NO_NEW_ACTION",
                    )
                logger.info(
                    "发现结果已绑定原诊断工具，跳过模型重规划继续取证："
                    "turn_id={} tools={}",
                    context.turn_id,
                    [action.tool_id for action in investigation.plan.actions],
                )
                return await self._compile_and_persist_replan(
                    context=context,
                    revision_no=revision_no,
                    inputs=inputs,
                    investigation=investigation,
                    planning_receipt=None,
                    dynamic_queries=dynamic_queries,
                    source_queries=source_queries,
                    diagnosis_model_snapshot=diagnosis_model_snapshot,
                    planner_model_snapshot=planner_model_snapshot,
                    public_summary="发现结果已绑定到原诊断工具，正在继续取证",
                )
        if prior_plan_has_deferred(inputs.prior_plan):
            logger.info(
                "发现结果未能绑定延期目录工具，跳过模型重规划并回退回答："
                "turn_id={} status={}",
                context.turn_id,
                decision.binding.status if decision.binding else "NONE",
            )
            return await self.fall_back_from_replan(
                payload,
                error_code="AIOPS_DISCOVERY_BINDING_AMBIGUOUS",
            )
        planned = await self._investigation_reasoner.replan(
            content=context.content,
            conversation_context=context.recent_context,
            target_context=context.target_context,
            prompt_snapshot=context.prompt_snapshot,
            source_run_evidence=context.source_run_evidence,
            task_frame=inputs.task_frame,
            prior_plan=inputs.prior_plan,
            assessment=inputs.assessment,
            available_tools=discovered_tools,
            available_playbooks=discovered_playbooks,
            model_snapshot=planner_model_snapshot,
            deadline=self._work_deadline(context),
            idempotency_key=(
                f"turn:{context.turn_id}:investigation:{revision_no}"
            ),
            revision_no=revision_no,
        )
        merged_plan = merge_prior_deferred_catalog_actions(
            plan=reset_model_deferred_flags(planned.output).plan,
            prior_plan=inputs.prior_plan,
            available_tools=discovered_tools,
        )
        planned = StructuredModelResult(
            output=planned.output.model_copy(update={"plan": merged_plan}),
            receipt=planned.receipt,
        )
        planned, investigation, dynamic_queries, source_queries = (
            await self._prepare_queries_with_repair(
                context=context,
                planned=planned,
                available_tools=discovered_tools,
                available_playbooks=discovered_playbooks,
                model_snapshot=planner_model_snapshot,
                revision_no=revision_no,
            )
        )
        (
            investigation,
            dynamic_queries,
            source_queries,
            removed_action_ids,
        ) = self._drop_repeated_replan_actions(
            investigation=investigation,
            dynamic_queries=dynamic_queries,
            source_queries=source_queries,
            inputs=inputs,
        )
        if not executable_plan_actions(investigation.plan.actions):
            logger.info(
                "模型重规划只生成了已执行动作，依据现有证据收敛回答："
                "turn_id={} removed={}",
                context.turn_id,
                removed_action_ids,
            )
            return await self.fall_back_from_replan(
                payload,
                error_code="AIOPS_REPLAN_NO_NEW_ACTION",
            )
        return await self._compile_and_persist_replan(
            context=context,
            revision_no=revision_no,
            inputs=inputs,
            investigation=investigation,
            planning_receipt=planned.receipt,
            dynamic_queries=dynamic_queries,
            source_queries=source_queries,
            diagnosis_model_snapshot=diagnosis_model_snapshot,
            planner_model_snapshot=planner_model_snapshot,
        )

    @staticmethod
    def _drop_repeated_replan_actions(
        *,
        investigation: InvestigationPlanningOutput,
        dynamic_queries,
        source_queries: dict,
        inputs: _ReplanInputSnapshot,
    ):
        """删除跨轮重复动作，并同步删除对应的冻结查询。"""
        plan, removed = drop_repeated_plan_actions(
            investigation.plan,
            executed_fingerprints=inputs.executed_action_fingerprints,
        )
        if not removed:
            return investigation, dynamic_queries, source_queries, ()
        kept_ids = {action.action_id for action in plan.actions}
        filtered_dynamic = tuple(
            item
            for item in dynamic_queries
            if str(item.get("action_id") or "") in kept_ids
        )
        filtered_sources = {}
        for key, value in source_queries.items():
            if not isinstance(value, (list, tuple)):
                filtered_sources[key] = value
                continue
            filtered_sources[key] = tuple(
                item
                for item in value
                if not isinstance(item, dict)
                or not item.get("action_id")
                or str(item.get("action_id")) in kept_ids
            )
        return (
            investigation.model_copy(update={"plan": plan}),
            filtered_dynamic,
            filtered_sources,
            removed,
        )

    def _investigation_from_continuation(
        self,
        *,
        context: TurnPlanningContext,
        inputs: _ReplanInputSnapshot,
        actions: tuple[InvestigationAction, ...],
        revision_no: int,
    ) -> InvestigationPlanningOutput:
        """用已绑定的延期目录工具构造下一轮调查计划，不再问模型。"""
        envelope = (
            TurnInputEnvelope.model_validate(inputs.input_envelope)
            if inputs.input_envelope
            else TurnInputEnvelope(
                materials=(
                    InputMaterial(
                        item_no=1,
                        material_kind=MaterialKind.QUESTION,
                        summary=context.question[:2000],
                        confidence=1,
                        contains_user_evidence=False,
                    ),
                ),
                explicit_question=context.question,
            )
        )
        return InvestigationPlanningOutput(
            input_envelope=envelope,
            task_frame=TaskFrame.model_validate(inputs.task_frame),
            plan=InvestigationPlan(revision_no=revision_no, actions=actions),
        )

    async def _compile_and_persist_replan(
        self,
        *,
        context: TurnPlanningContext,
        revision_no: int,
        inputs: _ReplanInputSnapshot,
        investigation,
        planning_receipt,
        dynamic_queries,
        source_queries,
        diagnosis_model_snapshot: dict,
        planner_model_snapshot: dict,
        public_summary: str | None = None,
    ) -> dict:
        attachment_searches = tuple(
            source_queries.get("attachment_search", ())
        )
        source_queries = {
            key: value
            for key, value in source_queries.items()
            if key != "attachment_search"
        }
        playbook_plan = build_playbook_plan(self._playbook_registry)
        alert_diagnosis = bool(
            context.source_run_evidence
            and context.source_run_evidence.get("source_kind") == "SITUATION"
        )
        monitoring_requested = self._requires_monitoring_snapshot(
            investigation=investigation,
            inspection=bool(context.inspection),
            alert_diagnosis=alert_diagnosis,
        )
        monitoring_execution = (
            await self._prepare_monitoring(
                context,
                requested_window_seconds=(
                    investigation.task_frame.visualization_window_seconds
                    or investigation.task_frame.requested_window_seconds
                ),
                visualization_profile_id=investigation.task_frame.visualization_profile_id,
                requested_metric_codes=(
                    chart_profile_metric_codes(
                        investigation.task_frame.visualization_profile_id
                    )
                    or None
                ),
                align_with_realtime_profile=(
                    bool(context.inspection)
                    or alert_diagnosis
                    or investigation.task_frame.visualization_profile_id
                    in {"health.overview", "performance.current"}
                ),
            )
            if monitoring_requested
            else {}
        )
        if monitoring_requested:
            monitoring_execution = {
                **monitoring_execution,
                **source_queries,
            }
        monitoring_binding_ids = tuple(
            monitoring_execution.get("observation_binding_ids", ())
        )
        log_binding_ids = tuple(
            monitoring_execution.get("log_binding_ids", ())
        )
        evidence_keys = tuple(
            artifact_key
            for artifact_key, schema_version in inputs.prior_artifacts
            if schema_version
            in {
                "USER_PROVIDED_INPUT.v1",
                "USER_UPLOAD_EXTRACT.v1",
                "SOURCE_RUN_EVIDENCE.v1",
                "SITUATION_EVIDENCE.v1",
                "PRIOR_TURN_SQL_EVIDENCE.v1",
                "DBA_TOOL_RESULT.v1",
                "TOP_SQL_WINDOW_RESULT.v1",
                "OBSERVATION_SET.v1",
                "LOG_EVIDENCE_SET.v1",
                "ATTACHMENT_EVIDENCE_SET.v1",
            }
        )
        investigation = freeze_automatic_entry_intent(
            investigation,
            workflow_kind=str(context.workflow_kind or ""),
        )
        compiled = self._task_compiler.compile(
            playbook_plan,
            monitoring_binding_ids=monitoring_binding_ids,
            log_binding_ids=log_binding_ids,
            user_evidence_artifact_keys=evidence_keys,
            revision_no=revision_no,
            include_answer=False,
            investigation_actions=executable_plan_actions(
                investigation.plan.actions
            ),
        )
        execution_snapshot = self._tool_snapshot_builder.build(
            plan=playbook_plan,
            compiled=compiled,
            capabilities=context.capabilities,
            database_execution=context.database_execution,
            dynamic_queries=dynamic_queries,
            direct_actions=catalog_direct_actions(investigation.plan.actions),
        )
        return await self._persist_replan(
            context=context,
            revision_no=revision_no,
            sql_checkpoint=inputs.assessment.get("sql_checkpoint"),
            investigation=investigation,
            planning_receipt=planning_receipt,
            playbook_plan=playbook_plan,
            compiled=compiled,
            execution_snapshot=execution_snapshot,
            diagnosis_model_snapshot=diagnosis_model_snapshot,
            planner_model_snapshot=planner_model_snapshot,
            monitoring_execution=monitoring_execution,
            attachment_searches=attachment_searches,
            public_summary=public_summary,
        )

    async def _load_replan_inputs(
        self,
        *,
        context: TurnPlanningContext,
        assessment_artifact_id: UUID,
    ) -> _ReplanInputSnapshot:
        """在同一只读 UoW 内验证并冻结重规划输入。"""
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=context.domain_id,
                turn_id=context.turn_id,
            )
            assessment_artifact = await uow.runs.get_artifact(
                artifact_id=assessment_artifact_id
            )
            plan_artifact = (
                await uow.runs.get_artifact(
                    artifact_id=turn.current_plan_artifact_id
                )
                if turn is not None
                and turn.current_plan_artifact_id is not None
                else None
            )
            task_frame_artifact = (
                await uow.runs.get_artifact(
                    artifact_id=turn.task_frame_artifact_id
                )
                if turn is not None
                and turn.task_frame_artifact_id is not None
                else None
            )
            prior_artifacts = await uow.runs.list_artifacts(
                ops_run_id=context.ops_run_id
            )
            run = await uow.runs.get_run(ops_run_id=context.ops_run_id)
            if (
                assessment_artifact is None
                or assessment_artifact.schema_version
                != "DBA_SUFFICIENCY.v1"
                or plan_artifact is None
                or task_frame_artifact is None
            ):
                raise state_conflict("重规划缺少上一轮评估或调查计划")
            answer_context = dict(
                dict(getattr(run, "plan_snapshot_json", None) or {}).get(
                    "answer_context"
                )
                or {}
            ) if run is not None else {}
            envelope = answer_context.get("input_envelope")
            execution = dict(
                dict(getattr(run, "plan_snapshot_json", None) or {}).get(
                    "investigation_execution"
                )
                or {}
            ) if run is not None else {}
            scheduled_fingerprints = tuple(
                fingerprint
                for item in prior_artifacts
                if str(item.schema_version)
                == "aiops.investigation-plan.v1"
                for fingerprint in plan_action_fingerprints(
                    item.payload_json
                    if isinstance(item.payload_json, dict)
                    else None
                )
            )
            return _ReplanInputSnapshot(
                prior_plan=dict(plan_artifact.payload_json or {}),
                task_frame=dict(task_frame_artifact.payload_json or {}),
                assessment=dict(assessment_artifact.payload_json or {}),
                prior_artifacts=tuple(
                    (str(item.artifact_key), str(item.schema_version))
                    for item in prior_artifacts
                ),
                tool_results=tuple(
                    dict(item.payload_json or {})
                    for item in prior_artifacts
                    if str(item.schema_version) == "DBA_TOOL_RESULT.v1"
                    and isinstance(item.payload_json, dict)
                ),
                input_envelope=(
                    dict(envelope) if isinstance(envelope, dict) else None
                ),
                executed_action_fingerprints=(
                    tuple(
                        dict.fromkeys(
                            (
                                *execution_action_fingerprints(execution),
                                *scheduled_fingerprints,
                            )
                        )
                    )
                ),
            )

    async def _prepare_queries_with_repair(
        self,
        *,
        context: TurnPlanningContext,
        planned,
        available_tools: tuple[dict, ...],
        available_playbooks: tuple[dict, ...],
        model_snapshot: dict,
        revision_no: int,
    ):
        """先按发现目录确定性补全计划，再对仍越界的 Tool 输入做一次受控修正。"""
        planned = StructuredModelResult(
            output=self._bind_target_to_plan(
                    investigation=self._apply_default_temporal_windows(
                        reset_model_deferred_flags(planned.output)
                    ),
                    target_context=context.target_context,
                    available_tools=available_tools,
                ),
            receipt=planned.receipt,
        )
        rewritten = rewrite_incomplete_discovery_actions(
            investigation=planned.output,
            available_tools=available_tools,
        )
        if rewritten is not None:
            logger.info(
                "已按发现目录补全调查动作："
                "turn_id={} revision_no={} tools={}",
                context.turn_id,
                revision_no,
                [action.tool_id for action in rewritten.plan.actions],
            )
            planned = StructuredModelResult(
                output=rewritten,
                receipt=planned.receipt,
            )
        try:
            investigation, dynamic_queries, source_queries, attachment_searches = (
                self._prepare_query_inputs(
                    investigation=planned.output,
                    context=context,
                )
            )
            return (
                planned,
                investigation,
                dynamic_queries,
                (
                    {**source_queries, "attachment_search": attachment_searches}
                    if attachment_searches
                    else source_queries
                ),
            )
        except InvestigationPlanValidationError as exc:
            rewritten = rewrite_incomplete_discovery_actions(
                investigation=planned.output,
                available_tools=available_tools,
            )
            if rewritten is not None:
                logger.info(
                    "固定诊断工具缺少必填参数或参数类型不合法，已补发现工具并保留原动作待绑定："
                    "turn_id={} revision_no={} tools={}",
                    context.turn_id,
                    revision_no,
                    [action.tool_id for action in rewritten.plan.actions],
                )
                try:
                    investigation, dynamic_queries, source_queries, attachment_searches = (
                        self._prepare_query_inputs(
                            investigation=rewritten,
                            context=context,
                        )
                    )
                except InvestigationPlanValidationError:
                    rewritten = None
                else:
                    return (
                        StructuredModelResult(
                            output=rewritten,
                            receipt=planned.receipt,
                        ),
                        investigation,
                        dynamic_queries,
                        (
                            {
                                **source_queries,
                                "attachment_search": attachment_searches,
                            }
                            if attachment_searches
                            else source_queries
                        ),
                    )
            # 已合规的独立主题动作先执行，不能因一条越界 SQL 再串行重做整份规划。
            try:
                subset = self._prepare_valid_query_subset(
                    investigation=planned.output, context=context, revision_no=revision_no,
                )
            except InvestigationPlanValidationError:
                subset = None
            if subset is not None and any(
                action.tool_id != "db.instance.identity" for action in subset[0].plan.actions
            ):
                investigation, dynamic_queries, source_queries, attachment_searches = subset
                return (
                    StructuredModelResult(output=investigation, receipt=planned.receipt),
                    investigation, dynamic_queries,
                    {**source_queries, **({"attachment_search": attachment_searches} if attachment_searches else {})},
                )
            logger.warning(
                "AIOps Tool 输入未通过策略，正在请求模型修正："
                "turn_id={} revision_no={} reason={}",
                context.turn_id,
                revision_no,
                str(exc),
            )
            repaired = (
                await self._investigation_reasoner.repair_policy_invalid_plan(
                    content=context.content,
                    conversation_context=context.recent_context,
                    target_context=context.target_context,
                    prompt_snapshot=context.prompt_snapshot,
                    source_run_evidence=context.source_run_evidence,
                    invalid_output=planned.output,
                    validation_error=str(exc),
                    available_tools=available_tools,
                    available_playbooks=available_playbooks,
                    model_snapshot=model_snapshot,
                    deadline=self._work_deadline(context),
                    idempotency_key=(
                        f"turn:{context.turn_id}:investigation:"
                        f"{revision_no}:policy-repair"
                    ),
                )
            )
            repaired = StructuredModelResult(
                output=self._bind_target_to_plan(
                        investigation=self._apply_default_temporal_windows(
                            repaired.output
                        ),
                        target_context=context.target_context,
                        available_tools=available_tools,
                    ),
                receipt=repaired.receipt,
            )
            try:
                investigation, dynamic_queries, source_queries, attachment_searches = (
                    self._prepare_query_inputs(
                        investigation=repaired.output,
                        context=context,
                    )
                )
            except InvestigationPlanValidationError:
                investigation, dynamic_queries, source_queries, attachment_searches = (
                    self._prepare_valid_query_subset(
                        investigation=repaired.output,
                        context=context,
                        revision_no=revision_no,
                    )
                )
            return (
                repaired,
                investigation,
                dynamic_queries,
                (
                    {**source_queries, "attachment_search": attachment_searches}
                    if attachment_searches
                    else source_queries
                ),
            )

    @staticmethod
    def _requires_monitoring_snapshot(
        *,
        investigation: InvestigationPlanningOutput,
        inspection: bool,
        alert_diagnosis: bool,
    ) -> bool:
        """只读列表入口不因历史时间口径自动采集无关监控。"""
        explicit_monitoring = any(
            action.tool_id.startswith(("monitor.", "prometheus.", "loki."))
            for action in investigation.plan.actions
        )
        if (
            direct_list_result_kind(investigation.task_frame.model_dump(mode="python"))
            and not inspection
            and not alert_diagnosis
            and not explicit_monitoring
            and not investigation.task_frame.visualization_profile_id
        ):
            return False
        return (
            alert_diagnosis
            or inspection
            or bool(investigation.task_frame.visualization_profile_id)
            or any(
                action.tool_id.startswith("monitor.")
                or action.tool_id.startswith("prometheus.")
                or action.tool_id.startswith("loki.")
                for action in investigation.plan.actions
            )
        )

    @staticmethod
    def _apply_default_temporal_windows(
        investigation: InvestigationPlanningOutput,
    ) -> InvestigationPlanningOutput:
        """分离历史观察窗口与未来预测窗口并补齐默认值。"""
        task_frame = investigation.task_frame
        if task_frame.temporal_analysis_mode == TemporalAnalysisMode.CURRENT:
            return investigation
        requested_window_seconds = (
            task_frame.requested_window_seconds
            or DEFAULT_MONITORING_LOOKBACK_SECONDS
        )
        normalized_task_frame = task_frame.model_copy(
            update={
                "time_scope": (
                    task_frame.time_scope
                    or DEFAULT_MONITORING_LOOKBACK_LABEL
                ),
                "requested_window_seconds": requested_window_seconds,
                "forecast_scope": (
                    task_frame.forecast_scope
                    or (
                        "未来30天"
                        if task_frame.temporal_analysis_mode
                        == TemporalAnalysisMode.HISTORICAL_AND_FORECAST
                        else None
                    )
                ),
                "forecast_horizon_seconds": (
                    task_frame.forecast_horizon_seconds
                    or DEFAULT_FORECAST_HORIZON_SECONDS
                    if task_frame.temporal_analysis_mode
                    == TemporalAnalysisMode.HISTORICAL_AND_FORECAST
                    else None
                ),
            }
        )
        effective_monitoring_window = min(
            requested_window_seconds,
            DEFAULT_MONITORING_LOOKBACK_SECONDS,
        )
        normalized_actions = tuple(
            action.model_copy(
                update={
                    "input": {
                        **dict(action.input),
                        "window_seconds": effective_monitoring_window,
                    }
                }
            )
            if action.tool_id == "monitor.query_range"
            else action
            for action in investigation.plan.actions
        )
        normalized_plan = investigation.plan.model_copy(
            update={"actions": normalized_actions}
        )
        return investigation.model_copy(
            update={
                "task_frame": normalized_task_frame,
                "plan": normalized_plan,
            }
        )

    def _prepare_valid_query_subset(
        self,
        *,
        investigation: InvestigationPlanningOutput,
        context: TurnPlanningContext,
        revision_no: int,
    ):
        """修正计划仍越界时，保留独立且合规的只读调查动作。"""
        normalized_actions: dict[str, InvestigationAction] = {}
        rejected_reasons: dict[str, str] = {}
        source_actions = tuple(investigation.plan.actions)

        for action in source_actions:
            isolated_action = action.model_copy(update={"depends_on": ()})
            isolated_plan = investigation.plan.model_copy(
                update={"actions": (isolated_action,)}
            )
            isolated = investigation.model_copy(
                update={"plan": isolated_plan}
            )
            try:
                prepared, _, _, _ = self._prepare_query_inputs(
                    investigation=isolated,
                    context=context,
                )
            except InvestigationPlanValidationError as exc:
                rejected_reasons[action.action_id] = str(exc)
                continue
            normalized_actions[action.action_id] = (
                prepared.plan.actions[0].model_copy(
                    update={"depends_on": action.depends_on}
                )
            )

        for tool_id in ("monitor.query_range", "loki.query_range", "monitor.discover_metrics", "monitor.query_native_metric"):
            action_ids = [
                action.action_id
                for action in source_actions
                if action.tool_id == tool_id
                and action.action_id in normalized_actions
            ]
            for action_id in action_ids[(1 if tool_id == "monitor.discover_metrics" else 4):]:
                normalized_actions.pop(action_id, None)
                rejected_reasons[action_id] = (
                    "指标目录发现超过单轮 1 次限制" if tool_id == "monitor.discover_metrics"
                    else "同类临时监控查询超过单轮 4 条限制"
                )

        rejected_ids = set(rejected_reasons)
        changed = True
        while changed:
            changed = False
            for action in source_actions:
                if action.action_id in rejected_ids:
                    continue
                unavailable = sorted(set(action.depends_on) & rejected_ids)
                if not unavailable:
                    continue
                rejected_ids.add(action.action_id)
                normalized_actions.pop(action.action_id, None)
                rejected_reasons[action.action_id] = (
                    "依赖的调查动作不可执行：" + ", ".join(unavailable)
                )
                changed = True

        retained_actions = tuple(
            normalized_actions[action.action_id]
            for action in source_actions
            if action.action_id in normalized_actions
            and action.action_id not in rejected_ids
        )
        if not retained_actions:
            details = "；".join(
                f"{action_id}={reason}"
                for action_id, reason in rejected_reasons.items()
            )
            raise InvestigationPlanValidationError(
                "修正后的调查计划没有可执行动作"
                + (f"：{details}" if details else "")
            )

        logger.warning(
            "AIOps 修正计划仍有越界动作，已保留独立合规动作："
            "turn_id={} revision_no={} retained={} rejected={}",
            context.turn_id,
            revision_no,
            [action.action_id for action in retained_actions],
            rejected_reasons,
        )
        retained_plan = investigation.plan.model_copy(
            update={"actions": retained_actions}
        )
        retained = investigation.model_copy(update={
            "plan": retained_plan,
            "task_frame": investigation.task_frame.model_copy(update={
                "constraints": (*investigation.task_frame.constraints, *(
                    f"调查动作 {action_id} 未执行：{reason}" for action_id, reason in rejected_reasons.items()
                )),
            }),
        })
        return self._prepare_query_inputs(
            investigation=retained,
            context=context,
        )

    @staticmethod
    def _bind_target_to_plan(
        *,
        investigation: InvestigationPlanningOutput,
        target_context: dict[str, object],
        available_tools: tuple[dict, ...],
    ) -> InvestigationPlanningOutput:
        """冻结目标语义，并为数据库调查补充可审计的实例身份前置步骤。"""
        selection = dict(target_context.get("sql_selection") or {})
        selected_subject = {}
        if selection:
            from aiops_agent.domain.sql_subjects import normalize_sql_subject
            # 证据保留精确的字符串表示，工具输入按引擎身份合同恢复原生类型。
            selected_subject = normalize_sql_subject(
                selection.get("subject_ref"),
                str(target_context.get("db_type") or "").strip().upper(),
            )
            if selected_subject is None:
                raise InvestigationPlanValidationError(
                    "已选 SQL 的主体与当前 Target 不匹配或参数类型无效"
                )
        task_frame = investigation.task_frame.model_copy(
            update={
                "database_context": dict(target_context),
                **({
                    "diagnostic_profile": DiagnosticProfile.SINGLE_SQL_PERFORMANCE,
                    "subject_ref": dict(selection["subject_ref"]),
                    "action_intent": ActionIntent.NONE,
                    "requires_change": False,
                } if selection else {}),
            }
        )
        if task_frame.action_intent == ActionIntent.ADVISORY:
            return investigation.model_copy(update={"task_frame": task_frame})
        actions = [
            action.model_copy(update={"input": {
                **dict(action.input),
                **{key: value for key, value in selected_subject.items() if key in action.input},
            }}) if selection else action
            for action in investigation.plan.actions
        ]
        if (task_frame.visualization_profile_id == "storage.trend"
            and str(target_context.get("db_type") or "").upper() == "MYSQL"
            and any(tool.get("tool_id") == "db.storage.locations" for tool in available_tools)
            and not any(action.tool_id == "db.storage.locations" for action in actions)):
            used_ids = {action.action_id for action in actions}
            ordinal = 1
            while f"a{ordinal}" in used_ids:
                ordinal += 1
            actions.append(InvestigationAction(
                action_id=f"a{ordinal}", question="采集数据目录和外部表空间路径以定位承载文件系统",
                tool_id="db.storage.locations", input={"limit": 200},
                expected_evidence_kind="STORAGE_LOCATIONS",
                measurement_semantics=MeasurementSemantics.CURRENT_ACTIVITY,
                optional=True,
            ))
        database_actions = [
            action for action in actions if action.tool_id.startswith("db.")
        ]
        identity_available = any(
            str(tool.get("tool_id")) == "db.instance.identity"
            for tool in available_tools
        )
        if not database_actions or not identity_available:
            return investigation.model_copy(update={"task_frame": task_frame})

        identity_actions = [
            action
            for action in actions
            if action.tool_id == "db.instance.identity"
        ]
        retained = [
            action
            for action in actions
            if action.tool_id != "db.instance.identity"
        ]
        display_name = str(
            target_context.get("display_name")
            or target_context.get("target_id")
            or "当前 Target"
        )
        database_type = str(target_context.get("db_type") or "数据库")
        identity_question = (
            f"核验已绑定 Target“{display_name}”当前实际连接的"
            f"{database_type}实例、数据库容器、版本及启动上下文。"
        )
        identity = (
            identity_actions[0].model_copy(
                update={
                    "question": identity_question,
                    "input": {},
                    "depends_on": (),
                    "optional": False,
                }
            )
            if identity_actions
            else InvestigationAction(
                action_id="a1",
                question=identity_question,
                tool_id="db.instance.identity",
                input={},
                expected_evidence_kind="DATABASE_IDENTITY",
                measurement_semantics=MeasurementSemantics.CURRENT_ACTIVITY,
                depends_on=(),
                optional=False,
            )
        )
        ordered = [identity, *retained]
        action_id_map = {
            action.action_id: f"a{index}"
            for index, action in enumerate(ordered, start=1)
        }
        action_id_map.update(
            {action.action_id: "a1" for action in identity_actions}
        )
        normalized = []
        for index, action in enumerate(ordered, start=1):
            dependencies = tuple(
                dict.fromkeys(
                    action_id_map[value]
                    for value in action.depends_on
                    if value in action_id_map
                )
            )
            if action.tool_id.startswith("db.") and index != 1:
                dependencies = tuple(dict.fromkeys(("a1", *dependencies)))
            normalized.append(
                action.model_copy(
                    update={
                        "action_id": f"a{index}",
                        "depends_on": dependencies,
                    }
                )
            )
        plan = investigation.plan.model_copy(
            update={"actions": tuple(normalized)}
        )
        return investigation.model_copy(
            update={"task_frame": task_frame, "plan": plan}
        )

    def _prepare_query_inputs(
        self,
        *,
        investigation,
        context: TurnPlanningContext,
    ):
        """在任务编译前冻结所有模型生成的 Tool 输入。"""
        target_context = getattr(context, "target_context", {}) or {}
        from aiops_agent.tools.sampling import validate_sampling_plan
        try:
            validate_sampling_plan(investigation.plan.actions)
        except ValueError as exc:
            raise InvestigationPlanValidationError(str(exc)) from exc
        investigation, dynamic_queries = prepare_dynamic_queries(
            investigation,
            database_type=str(
                getattr(
                    getattr(context, "capabilities", None),
                    "database_type",
                    target_context.get("database_type")
                    or target_context.get("db_type", ""),
                )
            ),
        )
        investigation, source_queries = prepare_source_queries(investigation)
        investigation, attachment_searches = prepare_attachment_searches(
            investigation,
            getattr(context, "resolved_uploads", ()),
        )
        direct_actions = catalog_direct_actions(investigation.plan.actions)
        if not direct_actions:
            return investigation, dynamic_queries, source_queries, attachment_searches
        try:
            normalized = self._tool_snapshot_builder.validate_direct_actions(
                actions=direct_actions,
                capabilities=context.capabilities,
            )
        except (LookupError, ValueError) as exc:
            raise InvestigationPlanValidationError(
                f"固定诊断工具输入未通过目录约束：{exc}"
            ) from exc
        actions = tuple(
            action.model_copy(update={"input": normalized[action.action_id]})
            if action.action_id in normalized
            else action
            for action in investigation.plan.actions
        )
        plan = investigation.plan.model_copy(update={"actions": actions})
        return (
            investigation.model_copy(update={"plan": plan}),
            dynamic_queries,
            source_queries,
            attachment_searches,
        )

    async def _persist_replan(
        self,
        *,
        context: TurnPlanningContext,
        revision_no: int,
        investigation,
        planning_receipt,
        playbook_plan,
        compiled,
        execution_snapshot: dict,
        diagnosis_model_snapshot: dict,
        planner_model_snapshot: dict,
        monitoring_execution: dict,
        attachment_searches: tuple[dict, ...],
        sql_checkpoint: dict | None = None,
        public_summary: str | None = None,
    ) -> dict:
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=context.domain_id,
                turn_id=context.turn_id,
                lock=True,
            )
            run = await uow.runs.get_run(
                ops_run_id=context.ops_run_id,
                lock=True,
            )
            if turn is None or run is None:
                raise resource_not_found("Turn Primary Run")
            if int(turn.current_plan_revision or 1) >= revision_no:
                return {
                    "turn_id": str(turn.turn_id),
                    "ops_run_id": str(run.ops_run_id),
                    "status": turn.status,
                }
            if turn.status != "REPLANNING" or run.status != "RUNNING":
                raise state_conflict("Turn重规划提交时状态已变化")
            task_frame_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key=f"turn-task-frame:{revision_no}",
                artifact_type="DBA_TASK_FRAME",
                schema_version=investigation.task_frame.schema_version,
                payload=investigation.task_frame.model_dump(mode="json"),
                producer="aiops.task-reframer",
            )
            plan_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key=f"turn-investigation-plan:{revision_no}",
                artifact_type="DBA_INVESTIGATION_PLAN",
                schema_version=investigation.plan.schema_version,
                payload=investigation.plan.model_dump(mode="json"),
                producer="aiops.investigation-replanner",
            )
            playbook_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key=f"turn-playbook-plan:{revision_no}",
                artifact_type="DBA_PLAYBOOK_PLAN",
                schema_version=playbook_plan.schema_version,
                payload=playbook_plan.model_dump(mode="json"),
                producer="aiops.playbook-selector",
            )
            for artifact in (
                task_frame_artifact,
                plan_artifact,
                playbook_artifact,
            ):
                await uow.runs.add_artifact(artifact)
            revision = OpsInvestigationRevisionEntity(
                revision_id=uuid7(),
                turn_id=turn.turn_id,
                revision_no=revision_no,
                revision_type="EVIDENCE_DRIVEN",
                trigger_reason="上一轮评估仍有可由系统自动补齐的关键证据缺口",
                task_frame_artifact_id=task_frame_artifact.artifact_id,
                plan_artifact_id=plan_artifact.artifact_id,
                created_by="aiops.investigation-replanner",
            )
            await uow.turns.add_investigation_revision(revision)
            task_ids = {
                spec.task_key: uuid7() for spec in compiled.tasks
            }
            task_specs = {spec.task_key: spec for spec in compiled.tasks}
            tasks = [
                OpsTaskEntity(
                    ops_task_id=task_ids[spec.task_key],
                    ops_run_id=run.ops_run_id,
                    parent_task_id=(
                        task_ids[spec.depends_on[0]]
                        if spec.depends_on
                        else None
                    ),
                    task_key=spec.task_key,
                    task_type=spec.task_type,
                    handler_id=spec.handler_id,
                    handler_version=spec.handler_version,
                    input_schema_version=spec.input_schema_version,
                    output_schema_version=spec.output_schema_version,
                    depends_on_json=list(spec.depends_on),
                    input_artifacts_json=list(spec.input_artifact_keys),
                    status="READY" if not spec.depends_on else "PENDING",
                    priority=spec.priority,
                    max_attempts=spec.max_attempts,
                    timeout_seconds=spec.timeout_seconds,
                )
                for spec in compiled.tasks
            ]
            await uow.runs.add_tasks(tasks)
            invocation_by_action = {}
            for item, task_key in zip(
                playbook_plan.items,
                compiled.invocation_task_keys,
                strict=True,
            ):
                invocation_id = uuid7()
                await uow.turns.add_playbook_invocation(
                    OpsPlaybookInvocationEntity(
                        playbook_invocation_id=invocation_id,
                        turn_id=turn.turn_id,
                        revision_id=revision.revision_id,
                        ops_run_id=run.ops_run_id,
                        ops_task_id=task_ids[task_key],
                        ordinal=item.ordinal,
                        playbook_id=item.playbook_id,
                        playbook_version=item.playbook_version,
                        manifest_hash=item.manifest_hash,
                        status="PLANNED",
                        input_schema_version=task_specs[
                            task_key
                        ].input_schema_version,
                        input_json=dict(item.input),
                    )
                )
                if item.action_id is not None:
                    invocation_by_action[item.action_id] = (
                        task_ids[task_key],
                        invocation_id,
                    )
            monitoring_task_id = (
                task_ids[compiled.monitoring_task_keys[0]]
                if compiled.monitoring_task_keys
                else None
            )
            log_task_id = (
                task_ids[compiled.log_task_keys[0]]
                if compiled.log_task_keys
                else None
            )
            dynamic_task_by_action = {
                action.action_id: task_ids[task_key]
                for action, task_key in zip(
                    (
                        item
                        for item in executable_plan_actions(
                            investigation.plan.actions
                        )
                        if item.tool_id in {
                            "db.oracle.readonly_query",
                            "db.postgresql.readonly_query",
                            "db.mysql.readonly_query",
                        }
                    ),
                    compiled.dynamic_task_keys,
                    strict=True,
                )
            }
            attachment_task_by_action = {
                action.action_id: task_ids[task_key]
                for action, task_key in zip(
                    (
                        item
                        for item in executable_plan_actions(
                            investigation.plan.actions
                        )
                        if item.tool_id == "artifact.search"
                    ),
                    compiled.attachment_search_task_keys,
                    strict=True,
                )
            }
            diagnostic_task_by_action = {
                action.action_id: task_ids[task_key]
                for action, task_key in zip(
                    catalog_direct_actions(investigation.plan.actions),
                    compiled.diagnostic_task_keys,
                    strict=True,
                )
            }
            for ordinal, action in enumerate(
                investigation.plan.actions,
                start=1,
            ):
                if action.deferred:
                    continue
                task_id, invocation_id = invocation_by_action.get(
                    action.action_id,
                    (None, None),
                )
                if action.tool_id in {"monitor.query_range", "monitor.discover_metrics", "monitor.query_native_metric"}:
                    task_id = monitoring_task_id
                elif action.tool_id == "loki.query_range":
                    task_id = log_task_id
                elif action.tool_id in {
                    "db.oracle.readonly_query",
                    "db.postgresql.readonly_query",
                    "db.mysql.readonly_query",
                }:
                    task_id = dynamic_task_by_action[action.action_id]
                elif action.tool_id == "artifact.search":
                    task_id = attachment_task_by_action[action.action_id]
                else:
                    task_id = diagnostic_task_by_action[action.action_id]
                await uow.turns.add_tool_invocation(
                    OpsToolInvocationEntity(
                        tool_invocation_id=uuid7(),
                        turn_id=turn.turn_id,
                        revision_id=revision.revision_id,
                        playbook_invocation_id=invocation_id,
                        ops_run_id=run.ops_run_id,
                        ops_task_id=task_id,
                        ordinal=ordinal,
                        action_id=action.action_id,
                        tool_id=action.tool_id,
                        tool_version="1.0.0",
                        tool_class=tool_class_for(action.tool_id),
                        status="PLANNED",
                        input_json=dict(action.input),
                        policy_hash=canonical_hash(
                            {
                                "capabilities": context.capabilities.model_dump(
                                    mode="json"
                                ),
                                "readonly": True,
                                "tool_id": action.tool_id,
                            }
                        ),
                    )
                )
            existing_tasks = await uow.runs.list_tasks(
                ops_run_id=run.ops_run_id,
                lock=True,
            )
            answer = next(
                (
                    item
                    for item in existing_tasks
                    if item.task_key == "answer:compose"
                ),
                None,
            )
            if answer is None or answer.status != "PENDING":
                raise state_conflict("重规划缺少待执行回答Task")
            action_plan = next(
                (
                    item
                    for item in existing_tasks
                    if item.task_key == "change:action-plan"
                ),
                None,
            )
            if action_plan is not None:
                if action_plan.status != "PENDING":
                    raise state_conflict("重规划缺少待执行动作计划Task")
                action_plan.depends_on_json = [compiled.assessment_task_key]
                action_plan.input_artifacts_json = [
                    compiled.assessment_task_key
                ]
                answer.input_artifacts_json = [
                    compiled.assessment_task_key,
                    "change:proposal",
                ]
            else:
                answer.depends_on_json = [compiled.assessment_task_key]
                answer.input_artifacts_json = [
                    compiled.assessment_task_key
                ]
            old_execution = dict(
                dict(run.plan_snapshot_json or {}).get(
                    "investigation_execution", {}
                )
            )
            execution_snapshot["invocations"] = {
                **dict(old_execution.get("invocations", {})),
                **dict(execution_snapshot.get("invocations", {})),
            }
            execution_snapshot["direct_invocations"] = {
                **dict(old_execution.get("direct_invocations", {})),
                **dict(execution_snapshot.get("direct_invocations", {})),
            }
            execution_snapshot["dynamic_invocations"] = {
                **dict(old_execution.get("dynamic_invocations", {})),
                **dict(execution_snapshot.get("dynamic_invocations", {})),
            }
            run.plan_snapshot_json = {
                **dict(run.plan_snapshot_json or {}),
                "investigation_execution": execution_snapshot,
                "monitoring": monitoring_execution,
                "attachment_search": list(attachment_searches),
                "answer_context": {
                    "question": context.question,
                    "sql_checkpoint": sql_checkpoint,
                    "parent_investigation": context.parent_investigation,
                    "workflow_kind": str(context.workflow_kind or ""),
                    "input_envelope": investigation.input_envelope.model_dump(
                        mode="json"
                    ),
                    "task_frame": investigation.task_frame.model_dump(
                        mode="json"
                    ),
                    "investigation_plan": investigation.plan.model_dump(
                        mode="json"
                    ),
                    "model": dict(diagnosis_model_snapshot),
                    "planner_model": dict(planner_model_snapshot),
                    "prompts": dict(context.prompt_snapshot),
                },
                **(
                    {
                        "investigation_model_receipt": (
                            planning_receipt.model_dump(mode="json")
                        )
                    }
                    if planning_receipt is not None
                    else {}
                ),
            }
            turn.task_frame_artifact_id = task_frame_artifact.artifact_id
            turn.current_plan_artifact_id = plan_artifact.artifact_id
            turn.current_plan_revision = revision_no
            turn.investigation_round = revision_no
            turn.tool_call_count = int(turn.tool_call_count or 0) + len(
                executable_plan_actions(investigation.plan.actions)
            )
            turn.status = "COLLECTING"
            await self._append_event(
                uow,
                turn,
                event_type="investigation.replanned",
                payload={
                    "revision_no": revision_no,
                    "action_count": len(investigation.plan.actions),
                    "plan": safe_plan_projection(
                        investigation.plan.model_dump(mode="json"),
                        execution_snapshot=execution_snapshot,
                    ),
                    "public_summary": (
                        public_summary
                        or "已根据证据缺口调整调查计划，正在补充取证"
                    ),
                },
            )
            await self._append_event(
                uow,
                turn,
                event_type="turn.status",
                payload={
                    "status": "COLLECTING",
                    "public_summary": "正在执行第二轮补充调查",
                },
            )
            await uow.commit()
            return {
                "turn_id": str(turn.turn_id),
                "ops_run_id": str(run.ops_run_id),
                "status": turn.status,
            }

    async def fail_terminal(
        self,
        payload: dict,
        *,
        error_code: str,
        error_message: str,
    ) -> dict:
        """把不可重试的规划错误收敛为用户可见终态。"""
        domain_id = int(payload["domain_id"])
        turn_id = UUID(str(payload["turn_id"]))
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=domain_id,
                turn_id=turn_id,
                lock=True,
            )
            if turn is None:
                raise resource_not_found("Conversation Turn")
            if turn.status in {
                "COMPLETED",
                "PARTIAL",
                "FAILED",
                "CANCELLED",
            }:
                return {"turn_id": str(turn.turn_id), "status": turn.status}
            link = await uow.turns.get_run_link(
                turn_id=turn_id,
                purpose="PRIMARY",
            )
            run = (
                await uow.runs.get_run(
                    ops_run_id=link.ops_run_id,
                    lock=True,
                )
                if link is not None
                else None
            )
            now = datetime.now(UTC)
            public_summary = self._terminal_failure_summary(error_code)
            turn.status = "FAILED"
            turn.error_domain = "PLANNING"
            turn.error_code = error_code
            turn.error_message = public_summary
            turn.completed_at = now
            if run is not None and run.status not in {
                "COMPLETED",
                "PARTIAL",
                "FAILED",
                "CANCELLED",
                "EXPIRED",
            }:
                run.status = "FAILED"
                run.error_code = error_code
                # Run 详情属于用户可见合同，只保存稳定的安全摘要；原始异常已写日志。
                run.error_message = public_summary[:2000]
                run.completed_at = now
            await self._append_event(
                uow,
                turn,
                event_type="turn.status",
                payload={
                    "status": "FAILED",
                    "error_domain": "PLANNING",
                    "error_code": error_code,
                    "public_summary": public_summary,
                },
            )
            await uow.commit()
            return {"turn_id": str(turn.turn_id), "status": turn.status}

    async def fall_back_from_replan(
        self,
        payload: dict,
        *,
        error_code: str,
    ) -> dict:
        """重规划不可用时使用首轮真实证据回答，避免Turn永久卡住。"""
        domain_id = int(payload["domain_id"])
        turn_id = UUID(str(payload["turn_id"]))
        run_id = UUID(str(payload["ops_run_id"]))
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=domain_id,
                turn_id=turn_id,
                lock=True,
            )
            run = await uow.runs.get_run(
                ops_run_id=run_id,
                lock=True,
            )
            if turn is None or run is None:
                raise resource_not_found("Turn Primary Run")
            if turn.status != "REPLANNING":
                return {"turn_id": str(turn.turn_id), "status": turn.status}
            tasks = await uow.runs.list_tasks(
                ops_run_id=run.ops_run_id,
                lock=True,
            )
            assessment = next(
                (
                    item
                    for item in tasks
                    if item.output_artifact_id
                    == UUID(str(payload["assessment_artifact_id"]))
                ),
                None,
            )
            answer = next(
                (item for item in tasks if item.task_key == "answer:compose"),
                None,
            )
            if assessment is None or answer is None:
                raise state_conflict("重规划回退缺少评估或回答Task")
            action_plan = next(
                (
                    item
                    for item in tasks
                    if item.task_key == "change:action-plan"
                ),
                None,
            )
            ready_task = action_plan or answer
            if action_plan is not None:
                action_plan.depends_on_json = [assessment.task_key]
                action_plan.input_artifacts_json = [assessment.task_key]
                answer.input_artifacts_json = [
                    assessment.task_key,
                    "change:proposal",
                ]
            else:
                answer.depends_on_json = [assessment.task_key]
                answer.input_artifacts_json = [assessment.task_key]
            ready_task.status = "READY"
            ready_task.available_at = await uow.runs.database_now()
            turn.status = "ANSWERING"
            await self._append_event(
                uow,
                turn,
                event_type="investigation.replanned",
                payload={
                    "revision_no": int(payload["revision_no"]),
                    "action_count": 0,
                    "error_code": error_code,
                    "public_summary": "没有形成安全且有进展的补充计划，将依据现有证据回答",
                },
            )
            await self._append_event(
                uow,
                turn,
                event_type="turn.status",
                payload={
                    "status": "ANSWERING",
                    "public_summary": "正在依据已取得的证据形成回答",
                },
            )
            await uow.commit()
            return {"turn_id": str(turn.turn_id), "status": turn.status}

    @staticmethod
    def _terminal_failure_summary(error_code: str) -> str:
        if error_code == "AIOPS_STARTER_TOOLS_UNAVAILABLE":
            return (
                "当前目标缺少执行所选功能的可用诊断工具，本轮没有执行诊断工具。"
                "请管理员核对数据库版本、只读连接和诊断工具目录。"
            )
        if error_code == "AIOPS_PROMPT_NOT_FOUND":
            return (
                "诊断所需的 Prompt 尚未发布，本轮没有执行诊断工具。"
                "请管理员同步缺失的内置 Prompt 后重新提问。"
            )
        if error_code == "AIOPS_PROMPT_INTEGRITY_ERROR":
            return (
                "诊断所需的 Prompt 版本完整性校验失败，本轮没有执行诊断工具。"
                "请管理员核对已发布 Prompt 的版本与内容后重新提问。"
            )
        if error_code == "AIOPS_INVESTIGATION_PLAN_INVALID":
            return (
                "本轮输入未能形成通过安全校验的调查计划。"
                "系统没有执行越界工具，请重试或补充问题范围。"
            )
        if error_code == "AIOPS_SCHEMA_INTEGRITY_ERROR":
            return (
                "AIOps数据库结构与当前服务合同不一致，本轮没有执行诊断工具。"
                "请管理员检查Schema版本和完整性后重试。"
            )
        if error_code == "AIOPS_INVESTIGATION_CATALOG_CHANGED":
            return (
                "调查能力目录在规划期间发生变化，本轮没有执行诊断工具。"
                "请刷新后重试。"
            )
        if error_code == "AIOPS_MODEL_SERVICE_UNAVAILABLE":
            return (
                "诊断模型服务暂时不可用，本轮没有执行诊断工具。"
                "请稍后重新发送问题。"
            )
        if error_code == "AIOPS_INVESTIGATION_PLAN_TIMEOUT":
            return "调查计划超时，本轮没有执行诊断工具。请重试，或缩小需要核验的范围。"
        if error_code == "AIOPS_INVESTIGATION_PLAN_INTERNAL_ERROR":
            return (
                "调查计划处理发生内部错误，本轮没有执行诊断工具。"
                "请重试；若仍然失败，请将错误编号提供给管理员。"
            )
        return (
            "调查计划处理发生内部错误，本轮没有执行诊断工具。"
            "请重试；若仍然失败，请将错误编号提供给管理员。"
        )

    async def _prepare(
        self,
        payload: dict,
        *,
        revision_no: int = 1,
    ) -> TurnPlanningContext:
        domain_id = int(payload["domain_id"])
        turn_id = UUID(str(payload["turn_id"]))
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=domain_id,
                turn_id=turn_id,
            )
            if turn is None:
                raise resource_not_found("Conversation Turn")
            if revision_no == 1 and turn.current_plan_artifact_id is not None:
                link = await uow.turns.get_run_link(
                    turn_id=turn_id,
                    purpose="PRIMARY",
                )
                raise PlanningAlreadyApplied(
                    {
                        "turn_id": str(turn.turn_id),
                        "ops_run_id": (
                            str(link.ops_run_id) if link is not None else None
                        ),
                        "status": turn.status,
                    }
                )
            allowed_statuses = (
                {"UNDERSTANDING", "PLANNING"}
                if revision_no == 1
                else {"REPLANNING"}
            )
            if turn.status not in allowed_statuses:
                raise state_conflict(
                    f"Turn当前状态不能生成第{revision_no}版计划：{turn.status}"
                )
            link = await uow.turns.get_run_link(
                turn_id=turn_id,
                purpose="PRIMARY",
            )
            run = (
                await uow.runs.get_run(ops_run_id=link.ops_run_id)
                if link is not None
                else None
            )
            if run is None or run.status != "RUNNING":
                raise state_conflict("Turn Primary Run 不可规划")
            messages = await uow.turns.list_messages(turn_id=turn_id)
            user_message = next(
                (
                    row
                    for row in messages
                    if row.message_type == "USER_MESSAGE"
                ),
                None,
            )
            if user_message is None:
                raise state_conflict("Turn 缺少唯一用户问题")
            recent = await uow.turns.list_recent_conversation_messages(
                conversation_id=turn.conversation_id,
                before_sequence_no=int(user_message.sequence_no),
            )
            agent_version = await uow.agents.version(
                agent_id=run.agent_id,
                agent_version_id=run.agent_version_id,
            )
            target = await uow.targets.get_scoped(
                target_id=run.target_id,
                domain_id=domain_id,
            )
            if agent_version is None or target is None:
                raise resource_not_found("Turn 规划配置")
            policy = await uow.policies.get_scoped(
                policy_id=agent_version.policy_id,
                domain_id=domain_id,
            )
            policy_rules = dict(policy.rules_json or {}) if policy else {}
            target_action_policies = await uow.agents.version_target_policies(
                agent_version_id=agent_version.agent_version_id
            )
            controlled_action_execution = dict(
                target_action_policies.get(target.target_id, {})
            )
            readonly_allowed = bool(
                policy_rules.get("readonly_database_enabled", False)
            )
            target_enabled = str(target.status) == "ENABLED"
            target_reachable = str(target.connectivity_status) in {
                "CONNECTED",
                "DEGRADED",
            }
            access_gaps = []
            readonly_configured = bool(
                getattr(target, "readonly_connection_enabled", False)
            )
            if not readonly_configured:
                access_gaps.append(
                    {
                        "code": "DB_DIRECT_NOT_CONFIGURED",
                        "detail": "该逻辑 Target 采用仅监控模式，未配置数据库直连",
                        "retryable": False,
                    }
                )
            if not readonly_allowed:
                access_gaps.append(
                    {
                        "code": "DIAGNOSTIC_POLICY_DENIED",
                        "detail": "当前 Agent 策略禁止数据库直连诊断",
                        "retryable": False,
                    }
                )
            if not target_enabled:
                access_gaps.append(
                    {
                        "code": "TARGET_INACTIVE",
                        "detail": "Target 当前未启用，禁止数据库直连诊断",
                        "retryable": False,
                    }
                )
            if readonly_configured and not target_reachable:
                access_gaps.append(
                    {
                        "code": "TARGET_CONNECTIVITY_UNAVAILABLE",
                        "detail": "Target 当前不可连接，数据库直连取证可能失败",
                        "retryable": True,
                    }
                )
            if readonly_configured and target.diagnostic_credential_id is None:
                access_gaps.append(
                    {
                        "code": "DIAGNOSTIC_SECRET_MISSING",
                        "detail": "Target 未配置只读诊断凭据",
                        "retryable": False,
                    }
                )
            if readonly_configured and not target.endpoint_json:
                access_gaps.append(
                    {
                        "code": "TARGET_ENDPOINT_MISSING",
                        "detail": "Target 未配置数据库地址",
                        "retryable": False,
                    }
                )
            source_ids = await uow.agents.version_source_ids(
                agent_version_id=agent_version.agent_version_id,
                target_id=target.target_id,
            )
            sources = []
            for source_id in source_ids:
                source = await uow.diagnostic_sources.get_scoped(
                    diagnostic_source_id=source_id,
                    domain_id=domain_id,
                )
                if source is not None:
                    sources.append(source)
            source_run_evidence = None
            source_situation_id = dict(run.plan_snapshot_json or {}).get("source_situation_id")
            source_run_id = dict(run.plan_snapshot_json or {}).get(
                "source_run_id"
            )
            if source_run_id:
                source_run = await uow.runs.get_run(
                    ops_run_id=UUID(str(source_run_id))
                )
                if source_run is None or int(source_run.domain_id) != domain_id or source_run.target_id != target.target_id:
                    raise InvestigationPlanValidationError("来源诊断与当前授权数据库不一致，已停止取证")
                source_situation_id = source_situation_id or getattr(source_run, "situation_id", None)
                source_artifact = (
                    await uow.runs.get_artifact(
                        artifact_id=source_run.final_artifact_id
                    )
                    if source_run is not None
                    and source_run.final_artifact_id is not None
                    and int(source_run.domain_id) == domain_id
                    else None
                )
                if source_artifact is not None:
                    source_run_evidence = {
                        "source_run_id": str(source_run.ops_run_id),
                        "source_artifact_id": str(source_artifact.artifact_id),
                        "source_schema_version": source_artifact.schema_version,
                        "source_trust_level": source_artifact.trust_level,
                        "captured_at": source_artifact.created_at.isoformat(),
                        "payload": source_artifact.payload_json,
                    }
            if source_situation_id:
                situation = await uow.situations.get_situation_scoped(
                    situation_id=UUID(str(source_situation_id)),
                    domain_id=domain_id,
                )
                if situation is None or situation.target_id != target.target_id:
                    raise InvestigationPlanValidationError("告警与当前授权数据库不一致，已停止取证")
                if source_run_evidence is not None:
                    source_run_evidence["source_situation_id"] = str(situation.situation_id)
                    source_run_evidence["situation_context"] = {
                        "title": situation.title, "severity": situation.severity, "status": situation.status,
                        "observed_at": situation.last_observed_at.isoformat(),
                    }
                else:
                    signal_events = await uow.situations.list_events_for_situation(
                        situation_id=situation.situation_id,
                        limit=32,
                    )
                    source_run_evidence = {
                        "source_kind": "SITUATION",
                        "source_situation_id": str(situation.situation_id),
                        "source_schema_version": "SITUATION_EVIDENCE.v1",
                        "inheritance_schema_version": "SITUATION_EVIDENCE.v1",
                        "source_artifact_type": "SITUATION_EVIDENCE",
                        "source_trust_level": "SOURCE_VERIFIED",
                        "captured_at": situation.last_observed_at.isoformat(),
                        "payload": {
                            "title": situation.title,
                            "summary": situation.summary,
                            "status": situation.status,
                            "severity": situation.severity,
                            "first_observed_at": (
                                situation.first_observed_at.isoformat()
                            ),
                            "last_observed_at": (
                                situation.last_observed_at.isoformat()
                            ),
                            "signal_events": [
                                {
                                    "signal_event_id": str(item.signal_event_id),
                                    "diagnostic_source_id": str(
                                        item.diagnostic_source_id
                                    ),
                                    "source_event_key": item.source_event_key,
                                    "event_class": item.event_class,
                                    "severity": item.severity,
                                    "normalized_status": item.normalized_status,
                                    "summary": item.summary,
                                    "occurred_at": item.occurred_at.isoformat(),
                                    "evidence_locator": dict(
                                        item.evidence_locator_json or {}
                                    ),
                                    "provider_attributes": dict(
                                        dict(item.payload_json or {}).get(
                                            "provider_attributes"
                                        )
                                        or {}
                                    ),
                                }
                                for item in signal_events
                            ],
                        },
                    }
            existing_prompt_snapshot = dict(
                dict(
                    dict(run.plan_snapshot_json or {}).get(
                        "answer_context", {}
                    )
                ).get("prompts", {})
            )
            prompt_snapshot = (
                await self._investigation_reasoner.freeze_prompts(
                    existing_prompt_snapshot or None
                )
            )
            assert uow.recovery is not None and uow.business_systems is not None
            recovery_assurance = await build_recovery_assurance_snapshot(
                recovery_repository=uow.recovery,
                business_system_repository=uow.business_systems,
                target=target,
            )
            return TurnPlanningContext(
                domain_id=domain_id,
                turn_id=turn_id,
                conversation_id=turn.conversation_id,
                ops_run_id=run.ops_run_id,
                agent_id=run.agent_id,
                target_id=target.target_id,
                source_ids=tuple(source_ids),
                actor_id=str(
                    getattr(turn, "created_by", None)
                    or getattr(user_message, "created_by", None)
                    or ""
                ),
                question=str(user_message.payload_json["text"]),
                content=tuple(user_message.payload_json["content"]),
                image_capabilities=dict(
                    getattr(agent_version, "image_capabilities_json", None)
                    or {}
                ),
                recent_context=tuple(
                    str(row.payload_json.get("text", ""))
                    for row in recent
                    if row.payload_json.get("text")
                ),
                trace_id=run.trace_id,
                deadline=run.deadline_at,
                target_context={
                    "target_id": str(target.target_id),
                    "display_name": str(target.display_name),
                    "db_type": str(target.db_type),
                    "configured_version": target.version_code,
                    "environment": str(target.environment),
                    "db_role": str(target.db_role),
                    "oracle_container_scope": target.oracle_container_scope,
                    "oracle_pdb_name": target.oracle_pdb_name,
                    "observed_oracle_container_scope": (
                        target.observed_oracle_container_scope
                    ),
                    "observed_oracle_container_name": (
                        target.observed_oracle_container_name
                    ),
                    "observed_oracle_container_number": (
                        int(target.observed_oracle_container_number)
                        if target.observed_oracle_container_number is not None
                        else None
                    ),
                    "observed_oracle_database_name": (
                        target.observed_oracle_database_name
                    ),
                    "status": str(target.status),
                    "connectivity_status": str(target.connectivity_status),
                    "selection_status": "BOUND",
                    "sql_selection": dict(user_message.payload_json.get("sql_selection") or {}),
                },
                prompt_snapshot=prompt_snapshot,
                capabilities=build_capability_snapshot(
                    agent_id=run.agent_id,
                    agent_version=agent_version,
                    target=target,
                    sources=sources,
                ),
                database_execution={
                    "domain_id": int(target.domain_id),
                    "target_row_version": int(target.row_version),
                    "db_type": str(target.db_type),
                    "configured_version": target.version_code,
                    "connection_profile": dict(target.endpoint_json or {}),
                    "diagnostic_credential_id": str(
                        target.diagnostic_credential_id
                    ),
                    "automatic_access_enabled": (
                        readonly_allowed
                        and readonly_configured
                        and target_enabled
                        and target.diagnostic_credential_id is not None
                        and bool(target.endpoint_json)
                    ),
                    "initial_gaps": access_gaps,
                },
                change_context={
                    "target": {
                        "target_id": str(target.target_id),
                        "row_version": int(target.row_version),
                        "db_type": str(target.db_type),
                        "version_code": target.version_code,
                        "environment": str(
                            getattr(target, "environment", "PROD")
                        ),
                        "status": str(
                            getattr(target, "status", "DISABLED")
                        ),
                        "connectivity_status": str(
                            target.connectivity_status
                        ),
                        "execution_secret_configured": bool(
                            getattr(target, "controlled_change_enabled", False)
                            and
                            getattr(
                                target, "execution_credential_id", None
                            )
                        ),
                        "capabilities": dict(
                            getattr(target, "capabilities_json", None) or {}
                        ),
                    },
                    "policy": {
                        "policy_id": (
                            str(getattr(policy, "policy_id"))
                            if policy is not None
                            and getattr(policy, "policy_id", None) is not None
                            else None
                        ),
                        "policy_hash": (
                            getattr(policy, "policy_hash", None)
                            if policy is not None
                            else None
                        ),
                        "rules": policy_rules,
                    },
                    "controlled_action_execution": (
                        controlled_action_execution
                    ),
                },
                workflow_kind=str(run.workflow_kind),
                inspection=dict(
                    dict(run.plan_snapshot_json or {}).get(
                        "client_metadata", {}
                    ).get("inspection", {})
                ),
                conversation_starter=dict(
                    dict(run.plan_snapshot_json or {}).get(
                        "client_metadata", {}
                    ).get("conversation_starter", {})
                ),
                recovery_assurance=recovery_assurance,
                source_run_evidence=source_run_evidence,
                parent_investigation=await load_parent_investigation(
                    uow=uow, turn=turn, run=run, target=target,
                    capabilities=build_capability_snapshot(
                        agent_id=run.agent_id, agent_version=agent_version,
                        target=target, sources=sources,
                    ),
                    sources=sources,
                ),
            )

    async def _prepare_monitoring(
        self,
        context: TurnPlanningContext,
        *,
        requested_window_seconds: int | None = None,
        requested_metric_codes: tuple[str, ...] | None = None,
        visualization_profile_id: str | None = None,
        align_with_realtime_profile: bool = False,
    ) -> dict:
        if self._monitoring_snapshot_builder is None:
            return {}
        async with self._uow_factory() as uow:
            target = await uow.targets.get_scoped(
                target_id=context.target_id,
                domain_id=context.domain_id,
            )
            if target is None:
                raise resource_not_found("Turn Target")
            now = await uow.runs.database_now()
            realtime_profile = None
            if (
                align_with_realtime_profile
                and self._monitoring_profile_catalog is not None
            ):
                realtime_profile = (
                    self._monitoring_profile_catalog.overview_for_database(
                        str(target.db_type), str(target.version_code or "")
                    )
                )
                requested_metric_codes = realtime_profile.metric_codes
            monitor_window_seconds = (
                min(
                    int(requested_window_seconds),
                    DEFAULT_MONITORING_LOOKBACK_SECONDS,
                )
                if requested_window_seconds is not None
                else None
            )
            from aiops_agent.application.inspections.daily_baseline import inspection_reference_window
            reference_window = inspection_reference_window(
                context.inspection, maximum_seconds=DEFAULT_MONITORING_LOOKBACK_SECONDS,
            )
            from aiops_agent.application.inspections.monitoring_observations import (
                current_monitoring_policy,
            )
            current_inspection = context.inspection.get("schedule_type") == "DAILY"
            snapshot_seconds, sample_max_age = current_monitoring_policy(context.inspection) if current_inspection else (0, 0)
            if current_inspection and requested_metric_codes is not None and dict(context.inspection.get("backup_policy") or {}).get("enabled"):
                requested_metric_codes = (*requested_metric_codes, "backup.last_success.timestamp", "backup.last_run.status")
            snapshot = await self._monitoring_snapshot_builder.build(
                uow=uow,
                domain_id=context.domain_id,
                target=target,
                now=now,
                allowed_source_ids=context.source_ids,
                window_start=(
                    now - timedelta(seconds=snapshot_seconds) if current_inspection
                    else now - timedelta(seconds=monitor_window_seconds) if monitor_window_seconds is not None else None
                ),
                window_end=(
                    now if current_inspection or monitor_window_seconds is not None else None
                ),
                requested_metric_codes=requested_metric_codes,
            )
            if visualization_profile_id == "storage.trend" and str(target.db_type) == "MYSQL":
                from aiops_agent.application.diagnosis.storage_hosts import attach_storage_hosts
                run = await uow.runs.get_run(ops_run_id=context.ops_run_id)
                if run is not None:
                    await attach_storage_hosts(
                        uow=uow, snapshot=snapshot, target=target, run=run,
                        allowed_source_ids=context.source_ids, metric_catalog=self._monitoring_snapshot_builder.metric_catalog,
                    )
            if context.inspection and self._monitoring_profile_catalog is not None:
                from aiops_agent.application.inspections.monitoring_hosts import attach_inspection_hosts
                run = await uow.runs.get_run(ops_run_id=context.ops_run_id)
                if run is None:
                    raise resource_not_found("巡检运行")
                await attach_inspection_hosts(
                    uow=uow, snapshot=snapshot, target=target, run=run,
                    inspection=context.inspection, allowed_source_ids=context.source_ids,
                    metric_catalog=self._monitoring_snapshot_builder.metric_catalog,
                    profile_catalog=self._monitoring_profile_catalog,
                )
            if current_inspection:
                snapshot["current_window"] = dict(snapshot["window"])
                snapshot["snapshot_max_age_seconds"] = sample_max_age
                if reference_window:
                    from aiops_agent.domain.evidence.metric_time import canonical_metric_window
                    reference_window = canonical_metric_window(*reference_window)
                    snapshot["reference_window"] = {
                        "start": reference_window[0].isoformat(),
                        "end": reference_window[1].isoformat(),
                    }
            if realtime_profile is not None:
                snapshot["monitoring_profile"] = realtime_profile.model_dump(
                    mode="json"
                )
            if not any(
                CAPABILITY_METRIC_QUERY_RANGE
                in item.get("effective_capabilities", ())
                for item in snapshot.get("bindings", ())
            ):
                snapshot["initial_gaps"].append(
                    {
                        "binding_id": "monitoring",
                        "source_id": "",
                        "code": "METRIC_SOURCE_UNAVAILABLE",
                        "detail": (
                            "当前 Agent 与 Target 没有可用的时序指标监控绑定"
                        ),
                    }
                )
            return snapshot

    async def _persist_raw_input(
        self, context: TurnPlanningContext
    ) -> TurnPlanningContext:
        """在任何模型调用前保存原始输入和上传文件定位。"""
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=context.domain_id,
                turn_id=context.turn_id,
                lock=True,
            )
            run = await uow.runs.get_run(
                ops_run_id=context.ops_run_id,
                lock=True,
            )
            if turn is None or run is None:
                raise resource_not_found("Turn Primary Run")
            input_artifact = await uow.runs.get_artifact_by_key(
                ops_run_id=run.ops_run_id,
                artifact_key="turn-user-input:1",
            )
            created = input_artifact is None
            if input_artifact is None:
                input_artifact = self._artifact(
                    ops_run_id=run.ops_run_id,
                    artifact_key="turn-user-input:1",
                    artifact_type="USER_PROVIDED_INPUT",
                    schema_version="USER_PROVIDED_INPUT.v1",
                    payload={
                        "text": context.question,
                        "content": list(context.content),
                        "received_at": datetime.now(UTC).isoformat(),
                    },
                    producer="aiops.turn-intake",
                    trust_level="USER_PROVIDED",
                )
                await uow.runs.add_artifact(input_artifact)

            upload_ids = []
            input_rows = {
                int(item.item_no): item
                for item in await uow.turns.list_input_items(
                    turn_id=turn.turn_id
                )
            }
            for upload in context.raw_uploads:
                artifact_key = f"turn-upload-source:{upload.item_no}"
                source_artifact = await uow.runs.get_artifact_by_key(
                    ops_run_id=run.ops_run_id,
                    artifact_key=artifact_key,
                )
                if source_artifact is None:
                    source_artifact = self._uri_artifact(
                        ops_run_id=run.ops_run_id,
                        artifact_key=artifact_key,
                        artifact_type="USER_UPLOAD_SOURCE",
                        schema_version="USER_UPLOAD_SOURCE.v1",
                        payload_uri=upload.payload_uri,
                        content_hash=upload.content_hash,
                        byte_size=upload.byte_size,
                        provenance={
                            "producer": "aiops.conversation-upload",
                            "upload_id": upload.upload_id,
                            "file_name": upload.file_name,
                            "media_type": upload.media_type,
                        },
                        trust_level="USER_PROVIDED",
                    )
                    await uow.runs.add_artifact(source_artifact)
                row = input_rows.get(upload.item_no)
                if row is not None:
                    row.source_artifact_id = source_artifact.artifact_id
                upload_ids.append(
                    (upload.item_no, source_artifact.artifact_id, None)
                )
            if created:
                await self._append_event(
                    uow,
                    turn,
                    event_type="input.analysis.started",
                    payload={
                        "content_count": len(context.content),
                        "upload_count": len(context.raw_uploads),
                        "public_sections": [
                            {
                                "title": "当前目标",
                                "items": [
                                    (
                                        f"{context.target_context['display_name']} · "
                                        f"{context.target_context['db_type']} · "
                                        f"{context.target_context['environment']}"
                                    )
                                ],
                            },
                            {
                                "title": "当前动作",
                                "items": [
                                    f"核对 {len(context.content)} 项输入内容"
                                    + (
                                        f"和 {len(context.raw_uploads)} 个上传文件"
                                        if context.raw_uploads
                                        else ""
                                    ),
                                    "冻结本轮 Prompt、Target 能力和只读执行边界",
                                    "下一步将判断直接查询还是进入完整调查",
                                ],
                            },
                        ],
                        "public_summary": "输入材料已安全保存，正在识别内容",
                    },
                )
            await uow.commit()
            return replace(
                context,
                input_artifact_id=input_artifact.artifact_id,
                upload_artifact_ids=tuple(upload_ids),
            )

    async def _persist_input_extractions(
        self, context: TurnPlanningContext
    ) -> TurnPlanningContext:
        """在调查规划前保存文件解析结果，原始Artifact保持不变。"""
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=context.domain_id,
                turn_id=context.turn_id,
                lock=True,
            )
            run = await uow.runs.get_run(
                ops_run_id=context.ops_run_id,
                lock=True,
            )
            if turn is None or run is None:
                raise resource_not_found("Turn Primary Run")
            source_ids = {
                item_no: source_id
                for item_no, source_id, _ in context.upload_artifact_ids
            }
            input_rows = {
                int(item.item_no): item
                for item in await uow.turns.list_input_items(
                    turn_id=turn.turn_id
                )
            }
            persisted = []
            for upload in context.resolved_uploads:
                artifact_key = f"turn-upload-extract:{upload.item_no}"
                extracted = await uow.runs.get_artifact_by_key(
                    ops_run_id=run.ops_run_id,
                    artifact_key=artifact_key,
                )
                if extracted is None:
                    extracted = self._artifact(
                        ops_run_id=run.ops_run_id,
                        artifact_key=artifact_key,
                        artifact_type="USER_UPLOAD_EXTRACT",
                        schema_version="USER_UPLOAD_EXTRACT.v1",
                        payload={
                            "item_no": upload.item_no,
                            "file_name": upload.file_name,
                            "media_type": upload.media_type,
                            "text": upload.extracted_text,
                            "extraction_mode": upload.extraction_mode,
                            "report_kind": upload.report_kind,
                            "structured_facts": upload.structured_facts,
                            "extracted_at": upload.extracted_at,
                            "searchable": {
                                "content_hash": upload.searchable_content_hash,
                                "byte_size": upload.searchable_byte_size,
                                "char_count": upload.extracted_char_count,
                                "line_count": upload.line_count,
                            }
                            if upload.searchable_payload_uri is not None
                            else None,
                            "model_id": (
                                str(upload.model_id)
                                if upload.model_id
                                else None
                            ),
                            "model_revision": upload.model_revision,
                            "prompt": upload.prompt_ref,
                            "extraction_error": upload.extraction_error,
                        },
                        producer="aiops.input-extraction",
                        trust_level="USER_PROVIDED",
                    )
                    await uow.runs.add_artifact(extracted)
                row = input_rows.get(upload.item_no)
                if row is not None:
                    row.extracted_artifact_id = extracted.artifact_id
                existing = await uow.turns.get_evidence_by_artifact(
                    turn_id=turn.turn_id,
                    artifact_id=extracted.artifact_id,
                )
                if existing is None:
                    await uow.turns.add_evidence(
                        OpsTurnEvidenceEntity(
                            turn_evidence_id=uuid7(),
                            turn_id=turn.turn_id,
                            artifact_id=extracted.artifact_id,
                            source_kind="USER",
                            evidence_kind=(
                                "SCREENSHOT"
                                if upload.media_type.startswith("image/")
                                else "USER_FILE"
                            ),
                            confidence=(
                                0.8
                                if upload.extraction_mode in {"OCR", "VLM"}
                                else 1
                            ),
                            extraction_artifact_id=extracted.artifact_id,
                            evidence_role="USER_PROVIDED",
                            measurement_semantics="NOT_APPLICABLE",
                            freshness_status="UNKNOWN",
                            usage_reason=(
                                f"用户上传的 {upload.file_name} 已作为本轮诊断材料"
                            ),
                            linked_by="aiops.input-extraction",
                        )
                    )
                persisted.append(
                    (
                        upload.item_no,
                        source_ids[upload.item_no],
                        extracted.artifact_id,
                    )
                )
            await uow.commit()
            return replace(context, upload_artifact_ids=tuple(persisted))

    @classmethod
    async def _build_prior_sql_artifact(cls, *, uow, run, turn, payload):
        from aiops_agent.application.investigation.prior_sql_replay import (
            ARTIFACT_TYPE, KEY, SCHEMA, prior_sql_security_level, validate_prior_sql_payload,
        )

        level = None
        if await validate_prior_sql_payload(uow=uow, run=run, turn=turn, payload=payload):
            level = await prior_sql_security_level(uow=uow, payload=payload)
        common = {
            "ops_run_id": run.ops_run_id, "artifact_key": KEY,
            "producer": "aiops.prior-turn-linker", "trust_level": "SOURCE_VERIFIED",
        }
        if level is None:
            return cls._artifact(
                **common, artifact_type="PRIOR_SQL_UNAVAILABLE",
                schema_version="PRIOR_SQL_UNAVAILABLE.v1", payload={"code": "PRIOR_SQL_SOURCE_UNAVAILABLE"},
            )
        artifact = cls._artifact(**common, artifact_type=ARTIFACT_TYPE, schema_version=SCHEMA, payload=payload)
        artifact.security_level = level
        return artifact

    async def _persist(
        self,
        *,
        context: TurnPlanningContext,
        investigation,
        planning_receipt,
        playbook_plan,
        compiled,
        execution_snapshot: dict,
        diagnosis_model_snapshot: dict,
        planner_model_snapshot: dict,
        planning_route: dict,
        monitoring_requested: bool,
        monitoring_execution: dict,
        attachment_searches: tuple[dict, ...],
    ) -> dict:
        async with self._uow_factory() as uow:
            turn = await uow.turns.get_turn(
                domain_id=context.domain_id,
                turn_id=context.turn_id,
                lock=True,
            )
            run = await uow.runs.get_run(
                ops_run_id=context.ops_run_id,
                lock=True,
            )
            if turn is None or run is None:
                raise resource_not_found("Turn Primary Run")
            if turn.current_plan_artifact_id is not None:
                return {
                    "turn_id": str(turn.turn_id),
                    "ops_run_id": str(run.ops_run_id),
                    "status": turn.status,
                }
            if turn.status not in {"UNDERSTANDING", "PLANNING"} or run.status != "RUNNING":
                raise state_conflict("Turn 计划提交时状态已变化")

            contains_user_evidence = any(
                item.contains_user_evidence
                for item in investigation.input_envelope.materials
            )
            input_artifact = await uow.runs.get_artifact(
                artifact_id=context.input_artifact_id
            )
            if input_artifact is None:
                raise state_conflict("Turn 原始输入Artifact尚未持久化")
            input_analysis_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key="turn-input-analysis:1",
                artifact_type="TURN_INPUT_ENVELOPE",
                schema_version=investigation.input_envelope.schema_version,
                payload=investigation.input_envelope.model_dump(mode="json"),
                producer="aiops.input-understanding",
            )
            task_frame_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key="turn-task-frame:1",
                artifact_type="DBA_TASK_FRAME",
                schema_version=investigation.task_frame.schema_version,
                payload=investigation.task_frame.model_dump(mode="json"),
                producer="aiops.task-framer",
            )
            plan_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key="turn-investigation-plan:1",
                artifact_type="DBA_INVESTIGATION_PLAN",
                schema_version=investigation.plan.schema_version,
                payload=investigation.plan.model_dump(mode="json"),
                producer="aiops.investigation-planner",
            )
            playbook_artifact = self._artifact(
                ops_run_id=run.ops_run_id,
                artifact_key="turn-playbook-plan:1",
                artifact_type="DBA_PLAYBOOK_PLAN",
                schema_version=playbook_plan.schema_version,
                payload=playbook_plan.model_dump(mode="json"),
                producer="aiops.playbook-selector",
            )
            source_run_artifact = (
                self._artifact(
                    ops_run_id=run.ops_run_id,
                    artifact_key="turn-source-run-evidence:1",
                    artifact_type=str(
                        context.source_run_evidence.get(
                            "source_artifact_type", "SOURCE_RUN_EVIDENCE"
                        )
                    ),
                    schema_version=str(
                        context.source_run_evidence.get(
                            "inheritance_schema_version",
                            "SOURCE_RUN_EVIDENCE.v1",
                        )
                    ),
                    payload=context.source_run_evidence,
                    producer="aiops.source-run-linker",
                    trust_level=str(
                        context.source_run_evidence.get(
                            "source_trust_level", "MODEL_INFERENCE"
                        )
                    ),
                )
                if context.source_run_evidence is not None
                else None
            )
            prior_sql_artifact = None
            if context.prior_sql_evidence and investigation.task_frame.diagnostic_profile in {
                DiagnosticProfile.SINGLE_SQL_PERFORMANCE, DiagnosticProfile.SQL_COMPARISON,
            }:
                prior_sql_artifact = await self._build_prior_sql_artifact(
                    uow=uow, run=run, turn=turn, payload=context.prior_sql_evidence,
                )
            recovery_assurance_artifact = (
                self._artifact(
                    ops_run_id=run.ops_run_id,
                    artifact_key="target-recovery-assurance:1",
                    artifact_type="TARGET_RECOVERY_ASSURANCE",
                    schema_version="TARGET_RECOVERY_ASSURANCE.v1",
                    payload=context.recovery_assurance,
                    producer="aiops.recovery-assurance",
                    trust_level="USER_PROVIDED",
                )
                if context.recovery_assurance
                else None
            )
            for artifact in (
                input_analysis_artifact,
                task_frame_artifact,
                plan_artifact,
                playbook_artifact,
                source_run_artifact,
                prior_sql_artifact,
                recovery_assurance_artifact,
            ):
                if artifact is not None:
                    await uow.runs.add_artifact(artifact)

            await self._persist_future_observation_evidence(
                uow=uow, run=run, turn=turn, entries=context.future_observation_evidence,
            )
            await self._persist_sql_plan_capture_evidence(
                uow=uow, run=run, turn=turn, entries=getattr(context, "sql_plan_capture_evidence", ()),
            )

            revision = OpsInvestigationRevisionEntity(
                revision_id=uuid7(),
                turn_id=turn.turn_id,
                revision_no=1,
                revision_type="INITIAL",
                trigger_reason="完成用户输入理解并形成首轮调查计划",
                task_frame_artifact_id=task_frame_artifact.artifact_id,
                plan_artifact_id=plan_artifact.artifact_id,
                created_by="aiops.investigation-planner",
            )
            await uow.turns.add_investigation_revision(revision)
            input_rows = await uow.turns.list_input_items(
                turn_id=turn.turn_id
            )
            materials_by_no = {
                item.item_no: item
                for item in investigation.input_envelope.materials
            }
            for input_row in input_rows:
                material = materials_by_no.get(int(input_row.item_no))
                if material is None:
                    continue
                input_row.detected_kind = str(material.material_kind)
                input_row.detection_confidence = material.confidence
            if contains_user_evidence:
                existing = await uow.turns.get_evidence_by_artifact(
                    turn_id=turn.turn_id,
                    artifact_id=input_artifact.artifact_id,
                )
                if existing is None:
                    await uow.turns.add_evidence(OpsTurnEvidenceEntity(
                        turn_evidence_id=uuid7(),
                        turn_id=turn.turn_id,
                        artifact_id=input_artifact.artifact_id,
                        source_kind="USER",
                        evidence_kind="USER_PROVIDED",
                        confidence=1,
                        evidence_role="USER_PROVIDED",
                        measurement_semantics="NOT_APPLICABLE",
                        freshness_status="UNKNOWN",
                        usage_reason="用户在本轮对话中直接提供的日志、查询或命令结果",
                        linked_by="aiops.input-understanding",
                    ))
            if prior_sql_artifact is not None and prior_sql_artifact.schema_version == "PRIOR_TURN_SQL_EVIDENCE.v1":
                await uow.turns.add_evidence(OpsTurnEvidenceEntity(
                    turn_evidence_id=uuid7(), turn_id=turn.turn_id,
                    artifact_id=prior_sql_artifact.artifact_id, source_kind="RUN",
                    evidence_kind="INHERITED_DIAGNOSIS", confidence=1,
                    evidence_role="CONTEXT", measurement_semantics="NOT_APPLICABLE",
                    freshness_status="UNKNOWN", usage_reason="同一会话及 Target 上一轮的 SQL 原始观测；保留原采集时间",
                    linked_by=str(context.actor_id),
                ))
            if source_run_artifact is not None:
                inherited_from_situation = (
                    context.source_run_evidence.get("source_kind")
                    == "SITUATION"
                )
                await uow.turns.add_evidence(
                    OpsTurnEvidenceEntity(
                        turn_evidence_id=uuid7(),
                        turn_id=turn.turn_id,
                        artifact_id=source_run_artifact.artifact_id,
                        source_kind=(
                            "SITUATION" if inherited_from_situation else "RUN"
                        ),
                        evidence_kind=(
                            "MONITORING_SIGNAL"
                            if inherited_from_situation
                            else "INHERITED_DIAGNOSIS"
                        ),
                        confidence=0.9,
                        evidence_role="CONTEXT",
                        measurement_semantics="NOT_APPLICABLE",
                        freshness_status="UNKNOWN",
                        usage_reason="从告警或巡检来源Run继承的已持久化诊断结果",
                        linked_by="aiops.source-run-linker",
                    )
                )
            if recovery_assurance_artifact is not None:
                await uow.turns.add_evidence(
                    OpsTurnEvidenceEntity(
                        turn_evidence_id=uuid7(),
                        turn_id=turn.turn_id,
                        artifact_id=recovery_assurance_artifact.artifact_id,
                        source_kind="TARGET_CONFIGURATION",
                        evidence_kind="RECOVERY_ASSURANCE",
                        confidence=1,
                        evidence_role="CONTEXT",
                        measurement_semantics="NOT_APPLICABLE",
                        freshness_status="CURRENT",
                        usage_reason="Target恢复目标及人工恢复演练冻结快照",
                        linked_by="aiops.recovery-assurance",
                    )
                )

            task_ids = {
                task.task_key: uuid7() for task in compiled.tasks
            }
            task_specs = {
                task.task_key: task for task in compiled.tasks
            }
            tasks = [
                OpsTaskEntity(
                    ops_task_id=task_ids[spec.task_key],
                    ops_run_id=run.ops_run_id,
                    parent_task_id=(
                        task_ids[spec.depends_on[0]]
                        if spec.depends_on
                        else None
                    ),
                    task_key=spec.task_key,
                    task_type=spec.task_type,
                    handler_id=spec.handler_id,
                    handler_version=spec.handler_version,
                    input_schema_version=spec.input_schema_version,
                    output_schema_version=spec.output_schema_version,
                    depends_on_json=list(spec.depends_on),
                    input_artifacts_json=list(spec.input_artifact_keys),
                    status="READY" if not spec.depends_on else "PENDING",
                    priority=spec.priority,
                    max_attempts=spec.max_attempts,
                    timeout_seconds=spec.timeout_seconds,
                )
                for spec in compiled.tasks
            ]
            await uow.runs.add_tasks(tasks)
            playbook_invocation_ids: dict[int, UUID] = {}
            for item, task_key in zip(
                playbook_plan.items,
                compiled.invocation_task_keys,
                strict=True,
            ):
                playbook_invocation_id = uuid7()
                playbook_invocation_ids[item.ordinal] = playbook_invocation_id
                await uow.turns.add_playbook_invocation(
                    OpsPlaybookInvocationEntity(
                        playbook_invocation_id=playbook_invocation_id,
                        turn_id=turn.turn_id,
                        revision_id=revision.revision_id,
                        ops_run_id=run.ops_run_id,
                        ops_task_id=task_ids[task_key],
                        ordinal=item.ordinal,
                        playbook_id=item.playbook_id,
                        playbook_version=item.playbook_version,
                        manifest_hash=item.manifest_hash,
                        status="PLANNED",
                        input_schema_version=task_specs[
                            task_key
                        ].input_schema_version,
                        input_json=dict(item.input),
                    )
                )

            playbook_context_by_action = {
                item.action_id: (
                    task_ids[task_key],
                    playbook_invocation_ids[item.ordinal],
                )
                for item, task_key in zip(
                    playbook_plan.items,
                    compiled.invocation_task_keys,
                    strict=True,
                )
                if item.action_id is not None
            }
            monitoring_task_id = (
                task_ids[compiled.monitoring_task_keys[0]]
                if compiled.monitoring_task_keys
                else None
            )
            log_task_id = (
                task_ids[compiled.log_task_keys[0]]
                if compiled.log_task_keys
                else None
            )
            dynamic_task_by_action = {
                action.action_id: task_ids[task_key]
                for action, task_key in zip(
                    (
                        item
                        for item in executable_plan_actions(
                            investigation.plan.actions
                        )
                        if item.tool_id in {
                            "db.oracle.readonly_query",
                            "db.postgresql.readonly_query",
                            "db.mysql.readonly_query",
                        }
                    ),
                    compiled.dynamic_task_keys,
                    strict=True,
                )
            }
            attachment_task_by_action = {
                action.action_id: task_ids[task_key]
                for action, task_key in zip(
                    (
                        item
                        for item in executable_plan_actions(
                            investigation.plan.actions
                        )
                        if item.tool_id == "artifact.search"
                    ),
                    compiled.attachment_search_task_keys,
                    strict=True,
                )
            }
            for ordinal, action in enumerate(
                investigation.plan.actions, start=1
            ):
                if action.deferred:
                    continue
                playbook_context = playbook_context_by_action.get(
                    action.action_id
                )
                task_id = playbook_context[0] if playbook_context else None
                playbook_invocation_id = (
                    playbook_context[1] if playbook_context else None
                )
                if action.tool_id in {"monitor.query_range", "monitor.discover_metrics", "monitor.query_native_metric"}:
                    task_id = monitoring_task_id
                elif action.tool_id == "loki.query_range":
                    task_id = log_task_id
                elif action.tool_id in {
                    "db.oracle.readonly_query",
                    "db.postgresql.readonly_query",
                    "db.mysql.readonly_query",
                }:
                    task_id = dynamic_task_by_action[action.action_id]
                elif action.tool_id == "artifact.search":
                    task_id = attachment_task_by_action[action.action_id]
                else:
                    task_id = next(
                        task_ids[task_key]
                        for candidate, task_key in zip(
                            catalog_direct_actions(investigation.plan.actions),
                            compiled.diagnostic_task_keys,
                            strict=True,
                        )
                        if candidate.action_id == action.action_id
                    )
                await uow.turns.add_tool_invocation(
                    OpsToolInvocationEntity(
                        tool_invocation_id=uuid7(),
                        turn_id=turn.turn_id,
                        revision_id=revision.revision_id,
                        playbook_invocation_id=playbook_invocation_id,
                        ops_run_id=run.ops_run_id,
                        ops_task_id=task_id,
                        ordinal=ordinal,
                        action_id=action.action_id,
                        tool_id=action.tool_id,
                        tool_version="1.0.0",
                        tool_class=tool_class_for(action.tool_id),
                        status="PLANNED",
                        input_json=dict(action.input),
                        policy_hash=canonical_hash(
                            {
                                "capabilities": context.capabilities.model_dump(
                                    mode="json"
                                ),
                                "readonly": True,
                                "tool_id": action.tool_id,
                            }
                        ),
                    )
                )

            turn.input_analysis_artifact_id = input_analysis_artifact.artifact_id
            turn.task_frame_artifact_id = task_frame_artifact.artifact_id
            turn.current_plan_artifact_id = plan_artifact.artifact_id
            turn.current_plan_revision = 1
            turn.investigation_round = 1
            turn.tool_call_count = len(
                executable_plan_actions(investigation.plan.actions)
            )
            turn.status = "COLLECTING"
            run.plan_snapshot_json = {
                **dict(run.plan_snapshot_json or {}),
                "capability_snapshot": context.capabilities.model_dump(
                    mode="json"
                ),
                "input_analysis_artifact_id": str(input_analysis_artifact.artifact_id),
                "task_frame_artifact_id": str(task_frame_artifact.artifact_id),
                "investigation_plan_artifact_id": str(plan_artifact.artifact_id),
                "playbook_plan_artifact_id": str(playbook_artifact.artifact_id),
                "playbook_catalog_hash": playbook_plan.catalog_hash,
                **(
                    {
                        "investigation_model_receipt": (
                            planning_receipt.model_dump(mode="json")
                        )
                    }
                    if planning_receipt is not None
                    else {}
                ),
                "planning_route": dict(planning_route),
                "investigation_execution": execution_snapshot,
                **(
                    {"monitoring": monitoring_execution}
                    if monitoring_requested
                    else {}
                ),
                "attachment_search": list(attachment_searches),
                "answer_context": {
                    "question": context.question,
                    "parent_investigation": context.parent_investigation,
                    "workflow_kind": str(context.workflow_kind or ""),
                    "input_envelope": investigation.input_envelope.model_dump(
                        mode="json"
                    ),
                    "task_frame": investigation.task_frame.model_dump(mode="json"),
                    "investigation_plan": investigation.plan.model_dump(
                        mode="json"
                    ),
                    "model": dict(diagnosis_model_snapshot),
                    "planner_model": dict(planner_model_snapshot),
                    "prompts": dict(context.prompt_snapshot),
                },
                "change_context": dict(context.change_context),
            }
            run.policy_snapshot_json = dict(
                context.change_context.get("policy", {})
            )
            public_plan = safe_plan_projection(
                investigation.plan.model_dump(mode="json"),
                task_frame=investigation.task_frame.model_dump(mode="json"),
                execution_snapshot=execution_snapshot,
            )
            await self._append_event(
                uow,
                turn,
                event_type="input.analysis.completed",
                payload={
                    "material_count": len(investigation.input_envelope.materials),
                    "contains_user_evidence": contains_user_evidence,
                    "materials": [
                        {
                            "item_no": item.item_no,
                            "material_kind": str(item.material_kind),
                            "summary": item.summary,
                            "confidence": item.confidence,
                            "contains_user_evidence": (
                                item.contains_user_evidence
                            ),
                        }
                        for item in investigation.input_envelope.materials
                    ],
                    "explicit_question": (
                        investigation.input_envelope.explicit_question
                    ),
                    "inferred_question": (
                        investigation.input_envelope.inferred_question
                    ),
                    "ambiguities": list(
                        investigation.input_envelope.ambiguities
                    ),
                    "public_sections": [
                        {
                            "title": "识别到的材料",
                            "items": [
                                f"{item.material_kind}: {item.summary}"
                                for item in investigation.input_envelope.materials
                            ],
                        },
                        {
                            "title": "问题理解",
                            "items": [
                                str(
                                    investigation.input_envelope.explicit_question
                                    or investigation.input_envelope.inferred_question
                                    or investigation.task_frame.problem_statement
                                )
                            ],
                        },
                    ],
                    "public_summary": "已识别输入材料，正在形成调查任务",
                },
            )
            await self._append_event(
                uow,
                turn,
                event_type="task.frame.completed",
                payload={
                    "objectives": [
                        str(item)
                        for item in investigation.task_frame.objectives
                    ],
                    "task_frame": public_plan["task_frame"],
                    "public_sections": [
                        {
                            "title": "本轮要解决的问题",
                            "items": [
                                investigation.task_frame.problem_statement
                            ],
                        },
                        {
                            "title": "当前已知",
                            "items": list(
                                investigation.task_frame.known_facts
                            )
                            or ["尚无经过验证的事实，需先取证"],
                        },
                        {
                            "title": "待验证",
                            "items": list(investigation.task_frame.unknowns)
                            or ["没有额外待验证项"],
                        },
                        {
                            "title": "完成标准",
                            "items": list(
                                investigation.task_frame.success_criteria
                            ),
                        },
                    ],
                    "public_summary": "已明确本轮问题、已知事实和待验证项",
                },
            )
            await self._append_event(
                uow,
                turn,
                event_type="investigation.planned",
                payload={
                    "revision_no": 1,
                    "action_count": len(investigation.plan.actions),
                    "playbook_count": len(playbook_plan.items),
                    "planning_mode": planning_route.get("mode"),
                    "plan": public_plan,
                    "public_sections": [
                        {
                            "title": "规划方式",
                            "items": [
                                str(
                                    planning_route.get("public_summary")
                                    or "已生成最小充分调查计划"
                                )
                            ],
                        },
                        {
                            "title": "准备执行的步骤",
                            "items": [
                                str(item.get("question") or "执行诊断步骤")
                                for item in public_plan["actions"]
                            ]
                            or ["现有材料已经足够，不需要调用诊断工具"],
                        },
                    ],
                    "public_summary": str(
                        planning_route.get("public_summary")
                        or "调查计划已建立，正在调用只读工具取证"
                    ),
                },
            )
            await self._append_event(
                uow,
                turn,
                event_type="turn.status",
                payload={
                    "status": "COLLECTING",
                    "public_summary": "已理解输入材料，正在执行首轮调查",
                },
            )
            await uow.commit()
            return {
                "turn_id": str(turn.turn_id),
                "ops_run_id": str(run.ops_run_id),
                "status": turn.status,
            }

    @staticmethod
    def _artifact(
        *,
        ops_run_id: UUID,
        artifact_key: str,
        artifact_type: str,
        schema_version: str,
        payload: dict,
        producer: str,
        trust_level: str = "MODEL_INFERENCE",
    ) -> OpsArtifactEntity:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return OpsArtifactEntity(
            artifact_id=uuid7(),
            ops_run_id=ops_run_id,
            artifact_key=artifact_key,
            artifact_type=artifact_type,
            schema_version=schema_version,
            payload_json=payload,
            content_hash=canonical_hash(payload),
            byte_size=len(encoded),
            provenance_json={"producer": producer},
            trust_level=trust_level,
            security_level=1,
        )

    @staticmethod
    def _uri_artifact(
        *,
        ops_run_id: UUID,
        artifact_key: str,
        artifact_type: str,
        schema_version: str,
        payload_uri: str,
        content_hash: str,
        byte_size: int,
        provenance: dict,
        trust_level: str,
    ) -> OpsArtifactEntity:
        return OpsArtifactEntity(
            artifact_id=uuid7(),
            ops_run_id=ops_run_id,
            artifact_key=artifact_key,
            artifact_type=artifact_type,
            schema_version=schema_version,
            payload_uri=payload_uri,
            content_hash=content_hash,
            byte_size=byte_size,
            provenance_json=provenance,
            trust_level=trust_level,
            security_level=1,
        )

    @staticmethod
    async def _append_event(uow, turn, *, event_type: str, payload: dict) -> None:
        turn.event_cursor = int(turn.event_cursor) + 1
        await uow.turns.add_event(
            OpsTurnEventEntity(
                turn_id=turn.turn_id,
                sequence_no=turn.event_cursor,
                event_type=event_type,
                event_key=f"{event_type}:{turn.turn_id}:{turn.event_cursor}",
                visibility="USER",
                payload_json=payload,
            )
        )
