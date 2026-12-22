"""Main API 对外发布的 AIOps 请求与响应契约。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .readonly_lifecycle import ReadonlyLifecyclePage

from .configuration import (
    AgentBindingCreate,
    AgentBindingPatch,
    AgentBindingView,
    InspectionCheckCatalogGroup,
    InspectionCheckCatalogItem,
    InspectionCheckCatalogView,
    InspectionTemplateCreate,
    InspectionTemplateSummary,
    InspectionTemplateDraftSave,
    InspectionTemplateRevision,
    InspectionPlanCreate,
    InspectionPlanDetail,
    InspectionPlanPage,
    InspectionPlanPatch,
    InspectionPlanSummary,
    NotificationSubscriptionList,
    NotificationSubscriptionUpsert,
    NotificationSubscriptionView,
    HostDiscoveryCandidate,
    ContainerDiscoveryCandidate,
    InstanceDiscoveryCandidate,
    InstanceDiscoveryPage,
    InstanceDiscoveryRequest,
    InstanceMappingItem,
    InstanceMappingRequest,
    InstanceMappingResult,
    InstanceMappingView,
    SourceBindingCreate,
    SourceBindingPatch,
    SourceBindingView,
    DiagnosticSourceCreate,
    DiagnosticSourceConnectionTestResult,
    DiagnosticSourceDetail,
    DiagnosticSourcePage,
    DiagnosticSourcePatch,
    DiagnosticSourceSummary,
    PolicyCreate,
    PolicyDetail,
    PolicyPage,
    PolicySummary,
    SecretRefStatus,
    DatabaseCredentialInput,
    DatabaseCredentialStatus,
    OracleContainerScope,
    TargetCreate,
    TargetConnectionTest,
    TargetConnectionTestResult,
    TargetDetail,
    TargetEndpoint,
    TargetFactCreate,
    TargetFactPage,
    TargetFactView,
    ResourceProtectionProfileUpsert,
    ResourceProtectionProfileView,
    RecoveryAssuranceLevel,
    RecoveryBackupSourceType,
    RecoveryDrillCreate,
    RecoveryDrillEvidence,
    RecoveryDrillReview,
    RecoveryDrillResult,
    RecoveryDrillStatus,
    RecoveryDrillView,
    RecoveryDrillPage,
    RecoveryMarker,
    OracleRecoveryMarker,
    PostgreSQLRecoveryMarker,
    MySQLRecoveryMarker,
    TargetPage,
    TargetPatch,
    TargetSummary,
    WebhookKeyRotation,
)
from .resource_graph import (
    ArchitectureLayerKey,
    BusinessSystemInfoInput,
    BusinessSystemInfoPatch,
    BusinessSystemLifecycleCommand,
    BusinessSystemDraftCreate,
    BusinessSystemDraftPage,
    BusinessSystemDraftSave,
    BusinessSystemDraftSummary,
    BusinessSystemDraftView,
    BusinessSystemResourcePatch,
    BusinessSystemResourceCommit,
    BusinessSystemResourceGraphCommit,
    BusinessSystemResourceGraphDetail,
    BusinessSystemResourceGraphPage,
    BusinessSystemResourceGraphSummary,
    BusinessSystemResourceView,
    DatabaseResourceCommit,
    DatabaseResourcePatch,
    DatabaseResourceView,
    ManagedResourceView,
    ManagedResourcePatch,
    RelationParticipantCommit,
    RelationParticipantInput,
    RelationParticipantView,
    ResourceGraphValidationIssue,
    ResourceIdentityKind,
    ResourceLifecycleStatus,
    ResourceMonitoringInput,
    ResourceDiscoveryJobView,
    ResourceDiscoveryRequest,
    ResourceRelationCommit,
    ResourceRelationInputV2,
    ResourceRelationPatchV2,
    ResourceRelationViewV2,
    ResourceTypeSummary,
    TopologyParticipantEdge,
    TopologyRelationNode,
    TopologyResourceNode,
    TopologySubgraph,
)

from .types import (
    AIOpsContract,
    ArtifactRef,
    CursorPage,
    HitlStatus,
    HitlType,
    JsonObject,
    OpsRunStatus,
    ProposalStatus,
    PUBLIC_SCHEMA_VERSION,
    ReportStatus,
    ReportType,
    ResultStatus,
    RootCauseGrade,
    Sha256Digest,
    TriggerType,
    UUIDv7,
    UtcDatetime,
    WorkflowKind,
)



class InspectionRunSummary(AIOpsContract):
    """一次巡检批次中单个运维目标的执行摘要。"""

    schema_version: str = PUBLIC_SCHEMA_VERSION
    run_id: UUIDv7
    target_id: UUIDv7
    status: OpsRunStatus
    report_id: UUIDv7 | None = None
    report_status: ReportStatus | None = None
    evidence_coverage_percent: float | None = Field(
        default=None, ge=0, le=100
    )
    evidence_covered_count: int | None = Field(default=None, ge=0)
    evidence_total_count: int | None = Field(default=None, ge=0)
    tool_execution_coverage_percent: float | None = Field(
        default=None, ge=0, le=100
    )
    tool_execution_covered_count: int | None = Field(default=None, ge=0)
    tool_execution_total_count: int | None = Field(default=None, ge=0)
    monitoring_sample_coverage_percent: float | None = Field(
        default=None, ge=0, le=100
    )
    monitoring_metric_count: int | None = Field(default=None, ge=0)
    monitoring_low_coverage_metric_count: int | None = Field(
        default=None, ge=0
    )
    evidence_gap_count: int | None = Field(default=None, ge=0)
    error_code: str | None = None
    error_message: str | None = None
    completed_at: UtcDatetime | None = None


class InspectionFireSummary(AIOpsContract):
    business_system_id: UUIDv7 | None = None
    business_system_name: str | None = None
    schema_version: str = PUBLIC_SCHEMA_VERSION
    fire_id: UUIDv7
    plan_id: UUIDv7
    plan_display_name: str = Field(min_length=1, max_length=256)
    scheduled_at: UtcDatetime
    status: str
    target_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    error_code: str | None = None
    error_message: str | None = None
    completed_at: UtcDatetime | None = None


class InspectionFireView(InspectionFireSummary):
    system_scope: JsonObject | None = None
    runs: tuple[InspectionRunSummary, ...] = ()
    created_at: UtcDatetime


class InspectionFirePage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[InspectionFireSummary, ...] = ()


class OpsRunCreate(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    agent_id: UUIDv7
    target_id: UUIDv7
    input: str = Field(min_length=1, max_length=32000)
    session_id: str | None = Field(default=None, max_length=256)
    observation_start: UtcDatetime | None = None
    observation_end: UtcDatetime | None = None
    client_metadata: JsonObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_observation_window(self) -> "OpsRunCreate":
        if (self.observation_start is None) != (
            self.observation_end is None
        ):
            raise ValueError("观测窗口起止时间必须同时提供")
        if (
            self.observation_start is not None
            and self.observation_end is not None
            and self.observation_start >= self.observation_end
        ):
            raise ValueError("观测窗口结束时间必须晚于开始时间")
        return self


class OpsRunReceipt(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    ops_run_id: UUIDv7
    status: OpsRunStatus
    row_version: int = Field(ge=1)
    event_cursor: int = Field(ge=0)
    events_url: str


class OpsRunSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    ops_run_id: UUIDv7
    agent_id: UUIDv7 | None
    target_id: UUIDv7
    trigger_type: TriggerType
    interaction_mode: Literal["INTERACTIVE", "AUTONOMOUS"]
    workflow_kind: WorkflowKind
    status: OpsRunStatus
    source_proposal_id: UUIDv7 | None = None
    source_result_artifact_id: UUIDv7 | None = None
    final_artifact: ArtifactRef | None = None
    error_code: str | None = None
    error_message: str | None = None
    row_version: int = Field(ge=1)
    created_at: UtcDatetime
    completed_at: UtcDatetime | None = None
    readonly_lifecycle: ReadonlyLifecyclePage | None = None


class OpsRunPage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[OpsRunSummary, ...] = ()


class SignalEventSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    signal_event_id: UUIDv7
    diagnostic_source_id: UUIDv7
    source_event_key: str
    signal_kind: str
    event_class: str
    severity: str
    normalized_status: str
    summary: str | None = None
    occurred_at: UtcDatetime


class SituationMonitoringSourceSummary(AIOpsContract):
    """告警情境中同一监控来源的聚合摘要。"""

    schema_version: str = PUBLIC_SCHEMA_VERSION
    diagnostic_source_id: UUIDv7
    display_name: str
    source_type: str
    event_count: int = Field(ge=1)
    latest_event_class: str
    latest_severity: str
    latest_status: str
    latest_summary: str | None = None
    first_observed_at: UtcDatetime
    last_observed_at: UtcDatetime


class SituationSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    situation_id: UUIDv7
    target_id: UUIDv7
    situation_type: str
    title: str
    summary: str | None = None
    status: str
    severity: str
    event_count: int = Field(ge=0)
    row_version: int = Field(ge=1)
    first_observed_at: UtcDatetime
    last_observed_at: UtcDatetime
    resolved_at: UtcDatetime | None = None


class SituationView(SituationSummary):
    monitoring_sources: tuple[SituationMonitoringSourceSummary, ...] = ()
    signal_events: tuple[SignalEventSummary, ...] = ()
    run_ids: tuple[UUIDv7, ...] = ()


class SituationPage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[SituationSummary, ...] = ()


class OpsRunResult(AIOpsContract):
    """对外返回 Run 的最终 Artifact 内容。"""

    schema_version: str = PUBLIC_SCHEMA_VERSION
    ops_run_id: UUIDv7
    status: OpsRunStatus
    root_cause_grade: RootCauseGrade | None = None
    final_artifact: ArtifactRef | None = None
    payload: Any | None = None
    completed_at: UtcDatetime | None = None


class SignalEventReceipt(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    receipt_id: UUIDv7
    accepted: bool
    duplicate: bool = False
    event_count: int = Field(ge=0)


class PendingInputView(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    hitl_id: UUIDv7
    ops_run_id: UUIDv7
    hitl_type: HitlType
    status: HitlStatus
    request_artifact: ArtifactRef
    request: JsonObject | None = None
    expires_at: UtcDatetime
    row_version: int = Field(ge=1)


class HitlResponseItem(AIOpsContract):
    query_id: str = Field(min_length=1, max_length=256)
    status: ResultStatus
    raw_output: str | None = Field(default=None, max_length=65536)
    error: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_content(self) -> "HitlResponseItem":
        if self.status == ResultStatus.SUCCEEDED and not self.raw_output:
            raise ValueError("成功的 HITL 结果必须包含原始数据库输出")
        if self.status != ResultStatus.SUCCEEDED and self.raw_output:
            raise ValueError("失败或跳过的 HITL 结果不能包含数据库输出")
        return self


class HitlResponse(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    expected_row_version: int = Field(ge=1)
    responses: tuple[HitlResponseItem, ...] = Field(min_length=1)
    note: str | None = Field(default=None, max_length=2000)


class HitlSkipCommand(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    expected_row_version: int = Field(ge=1)


class DiagnosticQueryApprovalDecision(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    expected_row_version: int = Field(ge=1)
    decision: Literal["APPROVE", "REJECT"]
    note: str | None = Field(default=None, max_length=2000)


class HitlResult(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    hitl_id: UUIDv7
    status: HitlStatus
    row_version: int = Field(ge=1)
    accepted_artifact: ArtifactRef | None = None


class ProposalView(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    proposal_id: UUIDv7
    ops_run_id: UUIDv7
    target_id: UUIDv7
    target_version: int = Field(ge=1)
    mode: str
    action_family: str
    effect_class: str
    execution_mode: Literal[
        "EXECUTABLE_AFTER_APPROVAL", "MANUAL_ONLY"
    ]
    executor_kind: Literal["DATABASE", "EXTERNAL", "NONE"]
    canonical_object_ref: JsonObject | None = None
    action_template_id: str
    action_template_version: str
    action_template_hash: Sha256Digest
    parameters: JsonObject
    parameter_fact_refs: dict[str, str]
    command_preview: str
    command_hash: Sha256Digest
    impact: str
    risk: str
    lock_impact: str
    estimated_duration_seconds: int = Field(ge=0)
    prerequisites: tuple[str, ...]
    rollback_plan: str
    verification_plan: str
    evidence_refs: tuple[str, ...] = ()
    proposal_hash: Sha256Digest
    status: ProposalStatus
    expires_at: UtcDatetime | None = None
    row_version: int = Field(ge=1)


class ProposalPage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[ProposalView, ...] = ()


class ApprovalCommand(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    expected_row_version: int = Field(ge=1)
    expected_proposal_hash: Sha256Digest
    note: str | None = Field(default=None, max_length=2000)


class ApprovalReceipt(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    proposal_id: UUIDv7
    proposal_status: Literal["APPROVED"]
    approval_token_id: UUIDv7
    execution_id: UUIDv7
    execution_status: Literal["CREATED"]
    authorization_expires_at: UtcDatetime


class RejectionCommand(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    expected_row_version: int = Field(ge=1)
    reason: str = Field(min_length=1, max_length=2000)


class ManualResultCommand(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    expected_row_version: int = Field(ge=1)
    status: Literal["EXECUTED", "FAILED", "CANCELLED"]
    occurred_at: UtcDatetime
    note: str | None = Field(default=None, max_length=4000)
    bounded_output: str | None = Field(default=None, max_length=16000)


class ManualResultReceipt(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    proposal_id: UUIDv7
    status: str
    result_artifact: ArtifactRef


class ReportSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    report_id: UUIDv7
    report_key: str
    report_type: ReportType
    report_version: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=512)
    status: ReportStatus
    target_id: UUIDv7
    template_ref: str
    template_version: str
    source_conversation_id: UUIDv7 | None = None
    period_start: UtcDatetime
    period_end: UtcDatetime
    summary: str
    published_at: UtcDatetime | None = None


class ReportView(ReportSummary):
    content_artifact: ArtifactRef
    corrected_from_report_id: UUIDv7 | None = None


class ReportPage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[ReportSummary, ...] = ()


class ReportVersionSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    report_id: UUIDv7
    report_version: int = Field(ge=1)
    status: ReportStatus
    published_at: UtcDatetime | None = None


class ReportVersionPage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[ReportVersionSummary, ...] = ()


class ReportSectionEdit(AIOpsContract):
    """人工维护的报告展示章节；不接收或修改冻结证据。"""

    kind: str = Field(min_length=1, max_length=64)
    items: tuple[str, ...] = Field(min_length=1, max_length=100)


class ReportEdit(AIOpsContract):
    """创建一个带人工展示编辑的新报告版本。"""

    title: str = Field(min_length=1, max_length=512)
    sections: tuple[ReportSectionEdit, ...] = Field(default=(), max_length=32)


class LeadershipBriefing(AIOpsContract):
    """正式报告的领导简报投影；不展开 SID/SQL 明细。"""

    schema_version: str = "LEADERSHIP_BRIEFING.v1"
    risk_level: str = Field(min_length=1, max_length=32)
    risk_level_display: str | None = Field(default=None, min_length=1, max_length=64)
    business_impact: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()


class DailyInspectionHeader(BaseModel):
    """日常巡检正式报告头。"""

    model_config = ConfigDict(extra="forbid")
    title: str
    report_time: str | None = None
    observation_start: str | None = None
    observation_end: str | None = None
    timezone: str
    business_system_name: str
    target_name: str
    target_id: str
    environment: str
    database_type: str
    database_version: str
    report_version: int = Field(ge=1)
    report_number: str
    responsibility_domain: str


class DailyInspectionMetric(BaseModel):
    """当期指标及可复现参考统计，健康结论来自冻结规则。"""

    model_config = ConfigDict(extra="allow")
    metric_code: str
    semantic_role: str
    display_name: str
    dimension_label: str
    unit: str
    current: float | None = None
    current_display: str
    baseline_average: float | None = None
    baseline_display: str
    deviation: float | None = None
    deviation_display: str
    deviation_percent: float | None = None
    baseline_status: Literal["AVAILABLE", "INSUFFICIENT"]
    baseline_applicable: bool = True
    baseline_reason: str = ""
    baseline_window_label: str = ""
    comparison_basis: Literal["OBSERVATION_MEAN", "LATEST_SAMPLE"] = "LATEST_SAMPLE"
    comparison_label: str = "最新样本"
    comparison_value: float | None = None
    comparison_display: str = ""
    change_display: str = ""
    coverage_ratio: float | None = None
    coverage_percent: float | None = None
    trend_points: tuple[dict[str, Any], ...] = ()


class InspectionSqlStatement(BaseModel):
    """巡检问题 SQL 明细：正文安全展示，耗时自适应单位，逐条保留 Agent 研判。"""

    model_config = ConfigDict(extra="forbid")
    ordinal: int
    schema_name: str
    text_label: str
    statement_text: str
    statement_preview: str
    statement_truncated: bool
    digest: str
    execution_count_display: str
    total_latency_display: str
    average_latency_display: str
    maximum_latency_display: str
    problem_id: str = ""
    severity: str = ""
    basis: str = ""
    problem_summary: str = ""
    rule_recommendations: tuple[str, ...] = ()
    agent_review: dict[str, Any] = Field(default_factory=dict)


class InspectionSqlDetail(BaseModel):
    """与检查表对应的独立 SQL 阅读区域，数值只来自冻结观测。"""

    model_config = ConfigDict(extra="forbid")
    title: str
    tool_id: str
    observed_count: int
    shown_count: int
    note: str
    statements: tuple[InspectionSqlStatement, ...]
    status: str = "UNAVAILABLE"
    summary: str = ""


class DailyInspectionSection(BaseModel):
    """不包含数据库类型分支的共享日报区域。"""
    model_config = ConfigDict(extra="forbid")
    section_id: str
    title: str
    description: str
    semantic_roles: tuple[str, ...] = ()
    ordinal: int
    anchor: str
    status: str
    status_display: str
    summary: str
    visibility: str
    normal_detail: str
    show_statistics: bool
    show_trend: bool
    expanded: bool
    checks: tuple[dict[str, Any], ...] = ()
    metrics: tuple[DailyInspectionMetric, ...] = ()
    findings: tuple[dict[str, Any], ...] = ()
    sql_details: tuple[InspectionSqlDetail, ...] = ()
    comparisons: tuple[DailyInspectionMetric, ...] = ()
    actions: tuple[dict[str, Any], ...] = ()


class DailyInspectionPresentation(BaseModel):
    """日常巡检报告的冻结结构化展示投影。"""

    model_config = ConfigDict(extra="allow")
    schema_version: Literal["DAILY_INSPECTION_PRESENTATION.v1"]
    sections: tuple[DailyInspectionSection, ...] = ()
    layout: dict[str, Any] = Field(default_factory=dict)
    section_catalog_version: str = ""
    finding_index: tuple[dict[str, Any], ...] = ()
    actions: tuple[dict[str, Any], ...] = ()
    header: DailyInspectionHeader
    conclusion: dict[str, Any]
    checks: tuple[dict[str, Any], ...] = ()
    sql_details: tuple[InspectionSqlDetail, ...] = ()
    metrics: tuple[DailyInspectionMetric, ...] = ()
    capacity_rows: tuple[DailyInspectionMetric, ...] = ()
    findings: tuple[dict[str, Any], ...] = ()
    limitations: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    evidence_boundary: dict[str, Any]


class MonthlyInspectionHeader(BaseModel):
    """月度巡检正式报告头，明确数据库或业务系统范围。"""

    model_config = ConfigDict(extra="forbid")
    title: str
    report_time: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    timezone: str
    scope_type: Literal["TARGET", "BUSINESS_SYSTEM"]
    scope_name: str
    target_count: int = Field(ge=1)
    database_types: tuple[str, ...] = ()
    environment: str
    report_version: int = Field(ge=1)
    report_number: str
    responsibility_domain: str


class MonthlyInspectionMetric(BaseModel):
    """自然月日点聚合后的指标统计。"""

    model_config = ConfigDict(extra="allow")
    metric_key: str
    metric_code: str
    semantic_role: str
    display_name: str
    dimension_label: str
    unit: str
    monthly_average: float
    monthly_average_display: str
    p95: float
    p95_display: str
    minimum: float
    maximum: float
    first: float
    last: float
    net_change: float
    change_percent: float | None = None
    effective_days: int = Field(ge=0)
    expected_days: int = Field(ge=0)
    coverage_percent: float | None = None
    daily_points: tuple[dict[str, Any], ...] = ()


class MonthlyInspectionPresentation(BaseModel):
    """月报冻结结构化展示投影。"""

    model_config = ConfigDict(extra="allow")
    schema_version: Literal["MONTHLY_INSPECTION_PRESENTATION.v1"]
    header: MonthlyInspectionHeader
    conclusion: dict[str, Any]
    period_comparison: dict[str, Any]
    coverage: dict[str, Any]
    metrics: tuple[MonthlyInspectionMetric, ...] = ()
    capacity_rows: tuple[MonthlyInspectionMetric, ...] = ()
    issues: tuple[dict[str, Any], ...] = ()
    target_results: tuple[dict[str, Any], ...] = ()
    limitations: tuple[str, ...] = ()
    database_checks: dict[str, Any]
    recommendations: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    evidence_boundary: dict[str, Any]


class ReportPresentation(BaseModel):
    """报告预览投影；日常巡检使用专用结构化展示合同。"""

    model_config = ConfigDict(extra="allow")
    leadership_briefing: LeadershipBriefing
    daily_inspection: DailyInspectionPresentation | None = None
    monthly_inspection: MonthlyInspectionPresentation | None = None


DashboardHealth = Literal[
    "CRITICAL",
    "UNREACHABLE",
    "WARNING",
    "STALE",
    "UNKNOWN",
    "HEALTHY",
    "DISABLED",
]
DashboardDataFreshness = Literal["CURRENT", "STALE", "UNKNOWN"]


class DashboardSummary(AIOpsContract):
    """DBA 首屏只展示需要立即判断的库群态势。"""

    schema_version: str = PUBLIC_SCHEMA_VERSION
    target_count: int = Field(ge=0)
    attention_target_count: int = Field(ge=0)
    critical_alert_count: int = Field(ge=0)
    high_alert_count: int = Field(ge=0)
    open_alert_count: int = Field(ge=0)
    unreachable_count: int = Field(ge=0)
    stale_or_unknown_count: int = Field(ge=0)
    failed_automation_count: int = Field(ge=0)
    healthy_count: int = Field(ge=0)
    disabled_count: int = Field(ge=0)


class DashboardHealthCount(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    health: DashboardHealth
    count: int = Field(ge=0)


class DashboardAttentionItem(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    target_id: UUIDv7
    target_name: str = Field(min_length=1, max_length=256)
    environment: str = Field(min_length=1, max_length=16)
    importance_level: int = Field(ge=1, le=5)
    health: DashboardHealth
    category: str = Field(min_length=1, max_length=32)
    severity: str = Field(min_length=1, max_length=16)
    title: str = Field(min_length=1, max_length=512)
    status: str = Field(min_length=1, max_length=32)
    started_at: UtcDatetime | None = None
    observed_at: UtcDatetime | None = None
    situation_id: UUIDv7 | None = None
    run_id: UUIDv7 | None = None


class DashboardRiskItem(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    target_id: UUIDv7
    target_name: str = Field(min_length=1, max_length=256)
    importance_level: int = Field(ge=1, le=5)
    category: Literal["CAPACITY", "REPLICATION", "BACKUP", "SESSION"]
    finding_type: str = Field(min_length=1, max_length=64)
    severity: str = Field(min_length=1, max_length=16)
    label: str = Field(min_length=1, max_length=256)
    value_text: str = Field(min_length=1, max_length=128)
    observed_at: UtcDatetime | None = None
    run_id: UUIDv7


class DashboardAutomationSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    window_start: UtcDatetime
    window_end: UtcDatetime
    run_total: int = Field(ge=0)
    run_succeeded: int = Field(ge=0)
    run_partial: int = Field(ge=0)
    run_failed: int = Field(ge=0)
    inspection_total: int = Field(ge=0)
    inspection_succeeded: int = Field(ge=0)
    inspection_partial: int = Field(ge=0)
    inspection_failed: int = Field(ge=0)


class DashboardActivityItem(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    kind: Literal["ALERT", "DIAGNOSIS"]
    status: str = Field(min_length=1, max_length=32)
    title: str = Field(min_length=1, max_length=512)
    occurred_at: UtcDatetime
    target_id: UUIDv7 | None = None
    target_name: str | None = Field(default=None, max_length=256)
    situation_id: UUIDv7 | None = None
    run_id: UUIDv7 | None = None


class DashboardTargetRow(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    target_id: UUIDv7
    display_name: str = Field(min_length=1, max_length=256)
    db_type: str = Field(min_length=1, max_length=32)
    environment: str = Field(min_length=1, max_length=16)
    db_role: str = Field(min_length=1, max_length=16)
    importance_level: int = Field(ge=1, le=5)
    health: DashboardHealth
    attention_reason: str | None = Field(default=None, max_length=512)
    open_alert_count: int = Field(ge=0)
    critical_alert_count: int = Field(ge=0)
    high_alert_count: int = Field(ge=0)
    capacity_percent: float | None = None
    capacity_label: str | None = Field(default=None, max_length=128)
    lag_seconds: float | None = None
    data_freshness: DashboardDataFreshness
    evidence_observed_at: UtcDatetime | None = None
    last_diagnosed_at: UtcDatetime | None = None
    latest_run_id: UUIDv7 | None = None


class OpsDashboard(AIOpsContract):
    """面向 DBA 的异常优先 Dashboard，不展开 SID 或 SQL 明细。"""

    schema_version: str = PUBLIC_SCHEMA_VERSION
    generated_at: UtcDatetime
    stale_after_seconds: int = Field(gt=0)
    summary: DashboardSummary
    health_distribution: tuple[DashboardHealthCount, ...] = ()
    attention_items: tuple[DashboardAttentionItem, ...] = ()
    risk_items: tuple[DashboardRiskItem, ...] = ()
    automation: DashboardAutomationSummary
    recent_activities: tuple[DashboardActivityItem, ...] = ()
    targets: tuple[DashboardTargetRow, ...] = ()


class UploadSession(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    upload_id: str = Field(min_length=1, max_length=256)
    upload_url: str
    required_headers: dict[str, str] = Field(default_factory=dict)
    max_bytes: int = Field(gt=0)
    expires_at: UtcDatetime
    expected_content_types: tuple[str, ...] = ()
    content_hash: Sha256Digest | None = None
