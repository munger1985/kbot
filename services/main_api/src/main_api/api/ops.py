"""Portal 可见的 AIOps 配置管理接口。"""

from __future__ import annotations

from platform_core.http_cache import NoStoreAPIRoute
from platform_core.contracts.aiops.exadata import ExadataDiscovery, ExadataDiscoveryRequest, ExadataQuery, ExadataView, ExadataReport, ExadataBaselineQuery, ExadataBaseline
from platform_core.contracts.aiops.report_filters import ReportCategory
from platform_core.contracts.aiops.types import ReportType
from platform_core.contracts.aiops.monitoring_native import (
    MonitoringNativeCatalog, MonitoringNativeQuery, MonitoringNativeSamples,
)

from platform_core.contracts.aiops.sql_plan_material import (
    SqlPlanMaterialPage, SqlPlanMaterialView,
)

import json
from datetime import datetime
from typing import Annotated, Any, Literal, TypeVar, cast
from uuid import UUID
from platform_core.contracts.aiops.output_jobs import OutputJobReceipt

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from pydantic import BaseModel, model_validator
from starlette.responses import StreamingResponse
from main_api.api.aiops_events import stream_aiops_event_pages

from platform_clients.aiops import AIOpsManagementClient
from platform_core.contracts import PUBLIC_API_V1
from platform_core.contracts.aiops.host_topology import HostTopologyView
from platform_core.contracts.aiops.effect import (
    EffectEvaluationCommand,
    EffectPlanCommand,
    EffectVerificationView,
)
from platform_core.contracts.aiops.host_ssh import (
    HostSshConnectionResult, HostSshConnectionTest, HostSshKeyPreview, HostSshKeyReplacement,
    HostSshProfileCatalog, HostSshProfileInput, OracleSshProfileBind,
)
from platform_core.contracts.aiops.data_protection import (
    OracleBackupScript, OracleBackupScriptRequest, OracleScriptBackupReport, ProtectionBackupSave, ProtectionBackupScheduleChange,
    OracleSshCatalog, OracleSshProfileBinding,
    ProtectionDrillScheduleChange, ProtectionPlanSave, ProtectionPlanView,
)
from platform_core.contracts.aiops import (
    ResponsibilityGroupCreate,
    ResponsibilityGroupMemberUpsert,
    ResponsibilityGroupPage,
    ResponsibilityGroupPatch,
    ResponsibilityGroupView,
    ApprovalCommand,
    ApprovalReceipt,
    CancelRunCommand,
    DiagnosticQueryApprovalDecision,
    OpsDashboard,
    HitlResponse,
    HitlResult,
    HitlSkipCommand,
    InspectionFirePage,
    InspectionFireView,
    InspectionCheckCatalogView,
    InspectionPlanCreate,
    InspectionPlanDetail,
    InspectionPlanPage,
    InspectionPlanPatch,
    ManualResultCommand,
    ManualResultReceipt,
    NotificationSubscriptionList,
    NotificationSubscriptionUpsert,
    NotificationSubscriptionView,
    InstanceDiscoveryPage,
    InstanceDiscoveryRequest,
    InstanceMappingRequest,
    InstanceMappingResult,
    InstanceMappingView,
    SourceBindingCreate,
    SourceBindingPatch,
    DiagnosticSourceCreate,
    DiagnosticSourceConnectionTestResult,
    DiagnosticSourceDetail,
    DiagnosticSourcePage,
    DiagnosticSourcePatch,
    OpsCommand,
    OpsRunCreate,
    OpsRunReceipt,
    OpsRunResult,
    OpsRunPage,
    OpsRunSummary,
    PendingInputView,
    PolicyCreate,
    PolicyDetail,
    PolicyPage,
    ProposalView,
    ProposalPage,
    SituationPage,
    SituationView,
    RejectionCommand,
    ReportEdit,
    ReportPage,
    ReportPresentation,
    ReportVersionPage,
    ReportView,
    TargetCreate,
    TargetConnectionTest,
    TargetConnectionTestResult,
    DatabaseCredentialInput,
    TargetDetail,
    TargetFactCreate,
    TargetFactPage,
    TargetFactView,
    ResourceProtectionProfileUpsert,
    ResourceProtectionProfileView,
    BusinessSystemDraftCreate,
    BusinessSystemDraftPage,
    BusinessSystemDraftSave,
    BusinessSystemDraftView,
    BusinessSystemInfoPatch,
    BusinessSystemLifecycleCommand,
    BusinessSystemResourceCommit,
    BusinessSystemResourceGraphCommit,
    BusinessSystemResourceGraphDetail,
    BusinessSystemResourceGraphPage,
    BusinessSystemResourcePatch,
    ManagedResourcePatch,
    ManagedResourceView,
    ResourceRelationInputV2,
    ResourceRelationPatchV2,
    TopologySubgraph,
    RecoveryDrillCreate,
    RecoveryDrillReview,
    RecoveryDrillView,
    RecoveryDrillPage,
    TargetPage,
    TargetPatch,
    WebhookKeyRotation,
    WorkItemAssignment,
    WorkItemCompletion,
    WorkItemCreate,
    WorkItemPage,
    WorkItemRouteRun,
    WorkItemSummary,
    WorkItemTransition,
    WorkItemVerification,
    WorkItemVersionCommand,
    WorkItemView,
)
from platform_core.contracts.aiops.internal import CreateOpsRunCommand
from platform_core.contracts.aiops.monitoring import (
    MonitoringBusinessSystemSummary,
    MonitoringInstanceSummary,
    MonitoringProfileSummary,
    MonitoringSourceSummary,
    MonitoringView,
    MonitoringViewRequest,
    MonitoringBaselinePeriod,
    MonitoringWindowName,
)
from platform_core.identity import uuid7
from main_api.application import (
    authorize_app_request,
    require_app_api_agent,
)


def _route_permissions() -> dict[str, str]:
    """显式登记本模块每个公开端点的核心权限。"""

    permissions: dict[str, str] = {}
    groups = {
        "aiops:use": {
            "get_exadata_view", "diagnose_exadata", "get_exadata_report", "get_exadata_baseline",
            "list_sql_plan_materials", "revoke_sql_plan_material",
            "list_notification_subscriptions", "upsert_notification_subscription",
            "disable_notification_subscription", "get_report", "generate_report",
            "edit_report", "get_report_presentation", "download_report_pdf",
            "list_reports", "list_report_versions", "list_inspection_fires",
            "get_inspection_fire", "create_ops_run", "list_ops_runs",
            "get_dashboard",
            "list_monitoring_business_systems", "list_monitoring_sources", "list_monitoring_instances",
            "list_monitoring_profiles", "get_monitoring_view",
            "list_monitoring_native_metrics", "query_monitoring_native_metric",
            "list_target_monitoring_profiles", "get_target_monitoring_view",
            "list_situations", "get_situation", "get_ops_run",
            "list_work_items", "get_work_item", "route_run_to_work_items",
            "list_responsibility_groups", "get_responsibility_group",
            "responsibility_group_member_candidates",
            "get_ops_run_result", "get_pending_input", "get_hitl_input",
            "respond_hitl", "skip_hitl", "decide_diagnostic_query",
            "list_proposals", "get_proposal", "cancel_ops_run",
            "stream_ops_run_events", "list_targets",
            "get_recovery_profile", "list_recovery_drills",
            "get_data_protection", "save_data_protection_backup", "prepare_oracle_backup_script", "import_oracle_backup_report",
            "get_oracle_ssh_catalog", "bind_oracle_ssh_profile",
            "get_managed_resource_ssh", "save_managed_resource_ssh", "test_managed_resource_ssh",
            "preview_managed_resource_ssh_key", "replace_managed_resource_ssh_key",
            "list_business_systems", "get_business_system",
            "list_managed_resources", "get_business_system_topology", "get_host_topology",
        },
        "aiops:work_item_handle": {
            "claim_work_item", "return_work_item", "complete_work_item",
            "create_recovery_drill",
        },
        "aiops:work_item_manage": {
            "assign_work_item", "create_work_item", "verify_work_item",
            "transition_work_item",
            "create_responsibility_group", "patch_responsibility_group",
            "put_responsibility_group_member", "remove_responsibility_group_member",
            "review_recovery_drill",
        },
        "aiops:proposal:approve": {
            "reject_proposal", "approve_proposal", "record_manual_result",
            "get_effect_verification", "freeze_effect_plan", "evaluate_effect_plan",
        },
        "aiops:target_manage": {
            "create_target", "test_target_connection", "get_target",
            "patch_target", "rotate_diagnostic_credential",
            "rotate_execution_credential", "remove_execution_credential",
            "remove_diagnostic_credential", "delete_target", "enable_target",
            "disable_target", "request_target_connectivity_check",
            "list_target_facts", "create_target_fact", "retire_target_fact",
            "upsert_recovery_profile",
            "save_data_protection",
            "change_data_protection_backup_schedule",
            "change_data_protection_drill_schedule",
            "commit_business_system", "patch_business_system",
            "patch_managed_resource", "add_system_resource",
            "patch_system_resource", "remove_system_resource",
            "create_resource_relation", "patch_resource_relation",
            "delete_resource_relation", "create_business_system_draft",
            "list_business_system_drafts", "get_business_system_draft",
            "save_business_system_draft", "commit_business_system_draft",
            "abandon_business_system_draft", "enable_business_system",
            "disable_business_system", "delete_business_system",
        },
        "aiops:diagnostic_source_manage": {
            "discover_exadata",
            "create_diagnostic_source", "test_diagnostic_source_connection",
            "list_diagnostic_sources", "get_diagnostic_source",
            "patch_diagnostic_source", "delete_diagnostic_source",
            "check_diagnostic_source_connectivity",
            "rotate_diagnostic_source_webhook_key", "enable_diagnostic_source",
            "disable_diagnostic_source",
            "list_source_target_bindings", "discover_source_instances",
            "map_source_instances",
            "list_source_bindings", "create_source_binding",
            "patch_source_binding", "delete_source_binding",
            "command_source_binding",
        },
        "aiops:policy_manage": {
            "create_policy", "list_policies", "get_policy", "command_policy",
        },
        "aiops:plan_manage": {
            "get_inspection_check_catalog", "create_inspection_plan",
            "list_inspection_plans", "get_inspection_plan",
            "patch_inspection_plan", "activate_inspection_plan",
            "pause_inspection_plan", "disable_inspection_plan",
            "delete_inspection_plan",
        },
    }
    for permission, endpoint_names in groups.items():
        for endpoint_name in endpoint_names:
            if endpoint_name in permissions:
                raise RuntimeError(f"AIOps 端点重复登记权限：{endpoint_name}")
            permissions[endpoint_name] = permission
    return permissions


AIOPS_ROUTE_PERMISSIONS = _route_permissions()


async def _require_route_access(request: Request) -> None:
    endpoint = request.scope.get("endpoint")
    endpoint_name = getattr(endpoint, "__name__", "")
    try:
        permission = AIOPS_ROUTE_PERMISSIONS[endpoint_name]
    except KeyError as exc:
        raise RuntimeError(
            f"AIOps 公开端点未登记核心权限：{endpoint_name or 'unknown'}"
        ) from exc
    _, _, snapshot = await authorize_app_request(
        request, app_id="aiops", permission=permission
    )
    request.state.aiops_access_snapshot = snapshot


router = APIRouter(
    route_class=NoStoreAPIRoute,
    prefix=f"{PUBLIC_API_V1}/apps/aiops",
    tags=["AIOps"],
    dependencies=[Depends(_require_route_access)],
)
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key")]
ModelT = TypeVar("ModelT", bound=BaseModel)


def _resolve_work_item_visibility(request: Request, visibility: str) -> str:
    """仅工作项管理员可越过本人责任范围查看全部或异常归属。"""
    if visibility == "SCOPE":
        return visibility
    snapshot = request.state.aiops_access_snapshot
    if "aiops:work_item_manage" not in snapshot.permissions:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "WORK_ITEM_VISIBILITY_FORBIDDEN",
                "message": "只有工作项管理员可以查看全部工作项或异常归属",
            },
        )
    return visibility


def require_if_match(
    value: str | None = Header(default=None, alias="If-Match"),
) -> str:
    if value is None:
        raise HTTPException(
            status_code=428,
            detail={
                "code": "PRECONDITION_REQUIRED",
                "message": "该操作必须提供 If-Match",
            },
        )
    return value


IfMatch = Annotated[str, Depends(require_if_match)]


class ReportGenerationPayload(BaseModel):
    """业务用户从完整会话或终态自动诊断显式生成正式报告。"""

    conversation_id: UUID | None = None
    ops_run_id: UUID | None = None
    template_ref: str = "system:diagnosis.standard"
    template_version_id: UUID | None = None
    period_kind: str = "AD_HOC"

    @model_validator(mode="after")
    def validate_source(self) -> "ReportGenerationPayload":
        if (self.conversation_id is None) == (self.ops_run_id is None):
            raise ValueError("必须且只能选择一个报告来源")
        if self.conversation_id is not None and self.period_kind != "AD_HOC":
            raise ValueError("会话诊断报告仅支持 AD_HOC 周期")
        if self.ops_run_id is not None and self.template_version_id is not None:
            raise ValueError("系统报告版式不接受模板版本标识")
        return self


def _expected_etag_version(value: str) -> int:
    try:
        if not value.startswith('"rv-') or not value.endswith('"'):
            raise ValueError
        version = int(value[4:-1])
        if version < 1:
            raise ValueError
        return version
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "OPS_ETAG_INVALID",
                "message": "If-Match 格式必须为 \"rv-<version>\"",
            },
        ) from exc


def _client(request: Request) -> AIOpsManagementClient:
    return cast(AIOpsManagementClient, request.app.state.aiops_client)


def _validated(
    model_type: type[ModelT],
    payload: dict,
    response: Response | None = None,
) -> ModelT:
    result = model_type.model_validate(payload)
    row_version = getattr(result, "row_version", None)
    if response is not None and row_version is not None:
        response.headers["ETag"] = f'"rv-{int(row_version)}"'
    return result


def _safe_source_binding(
    payload: dict,
    response: Response | None = None,
) -> InstanceMappingView:
    locator_key = str(payload.get("source_locator_key") or "")
    locator_hint = (
        "*" * len(locator_key)
        if len(locator_key) <= 4
        else f"{locator_key[:2]}***{locator_key[-2:]}"
    )
    return _validated(
        InstanceMappingView,
        {
            "binding_id": payload.get("binding_id"),
            "target_id": payload.get("target_id"),
            "source_id": payload.get("source_id"),
            "locator_hint": locator_hint,
            "status": payload.get("status"),
            "health_status": payload.get("health_status"),
            "row_version": payload.get("row_version"),
        },
        response,
    )


@router.get(
    "/notification-subscriptions",
    response_model=NotificationSubscriptionList,
)
async def list_notification_subscriptions(
    request: Request,
) -> NotificationSubscriptionList:
    payload = await _client(request).list_notification_subscriptions(
        auth_context=request.state.auth_context
    )
    return NotificationSubscriptionList.model_validate(payload)


@router.put(
    "/notification-subscriptions/targets/{target_id}",
    response_model=NotificationSubscriptionView,
)
async def upsert_notification_subscription(
    target_id: UUID,
    body: NotificationSubscriptionUpsert,
    request: Request,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> NotificationSubscriptionView:
    payload = await _client(request).upsert_notification_subscription(
        target_id,
        body.model_dump(mode="json"),
        if_match=if_match,
        auth_context=request.state.auth_context,
    )
    return _validated(NotificationSubscriptionView, payload, response)


@router.delete(
    "/notification-subscriptions/targets/{target_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def disable_notification_subscription(
    target_id: UUID,
    request: Request,
    if_match: IfMatch,
) -> Response:
    await _client(request).disable_notification_subscription(
        target_id,
        if_match=if_match,
        auth_context=request.state.auth_context,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/reports/{report_id}", response_model=ReportView)
async def get_report(
    report_id: UUID,
    request: Request,
) -> ReportView:
    payload = await _client(request).get_report(
        report_id,
        auth_context=request.state.auth_context,
    )
    return ReportView.model_validate(payload)


@router.post("/reports:generate", status_code=status.HTTP_202_ACCEPTED, response_model=OutputJobReceipt)
async def generate_report(
    payload: ReportGenerationPayload,
    request: Request,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
):
    """提交独立报告任务；返回回执不表示报告已生成。"""
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(428, {"code": "AIOPS_OUTPUT_IDEMPOTENCY_REQUIRED",
            "message": "请提供 Idempotency-Key 后重新提交"})
    return await _client(request).generate_user_report(
        conversation_id=payload.conversation_id,
        ops_run_id=payload.ops_run_id,
        template_ref=payload.template_ref,
        template_version_id=payload.template_version_id,
        period_kind=payload.period_kind,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )


@router.patch("/reports/{report_id}", response_model=ReportView)
async def edit_report(
    report_id: UUID,
    payload: ReportEdit,
    request: Request,
    if_match: IfMatch,
) -> ReportView:
    """保存人工展示编辑，并创建可追溯的新报告版本。"""
    result = await _client(request).edit_report(
        report_id,
        payload.model_dump(mode="json"),
        expected_report_version=_expected_etag_version(if_match),
        auth_context=request.state.auth_context,
    )
    return ReportView.model_validate(result)


@router.get("/reports/{report_id}/presentation", response_model=ReportPresentation)
async def get_report_presentation(report_id: UUID, request: Request) -> ReportPresentation:
    """取得报告预览所需的冻结展示投影。"""
    return ReportPresentation.model_validate(
        await _client(request).get_report_presentation(
            report_id, auth_context=request.state.auth_context
        )
    )


@router.get("/reports/{report_id}/pdf")
async def download_report_pdf(report_id: UUID, request: Request) -> Response:
    """下载服务端生成的只读 PDF 报告。"""
    result = await _client(request).download_report_pdf(
        report_id, auth_context=request.state.auth_context
    )
    return Response(
        content=result.body,
        media_type=result.media_type,
        headers=result.headers,
    )


@router.get("/reports", response_model=ReportPage)
async def list_reports(
    request: Request,
    target_id: UUID | None = None,
    report_type: ReportType | None = None,
    category: ReportCategory | None = None,
    template_ref: str | None = Query(default=None, min_length=1, max_length=128),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> ReportPage:
    payload = await _client(request).list_reports(
        target_id=target_id,
        report_type=report_type,
        category=category,
        template_ref=template_ref,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return ReportPage.model_validate(payload)


@router.get(
    "/reports/{report_id}/versions",
    response_model=ReportVersionPage,
)
async def list_report_versions(
    report_id: UUID,
    request: Request,
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> ReportVersionPage:
    payload = await _client(request).list_report_versions(
        report_id,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return ReportVersionPage.model_validate(payload)


@router.get("/inspection-fires", response_model=InspectionFirePage)
async def list_inspection_fires(
    request: Request,
    plan_id: UUID | None = None,
    status: str | None = None,
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> InspectionFirePage:
    payload = await _client(request).list_inspection_fires(
        plan_id=plan_id,
        status=status,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return InspectionFirePage.model_validate(payload)


@router.get(
    "/inspection-fires/{fire_id}",
    response_model=InspectionFireView,
)
async def get_inspection_fire(
    fire_id: UUID,
    request: Request,
) -> InspectionFireView:
    payload = await _client(request).get_inspection_fire(
        fire_id,
        auth_context=request.state.auth_context,
    )
    return InspectionFireView.model_validate(payload)


@router.post("/runs", response_model=OpsRunReceipt, status_code=201)
async def create_ops_run(
    body: OpsRunCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> OpsRunReceipt:
    context = request.state.auth_context
    actor_id = context.asserted_user_id or context.client_id
    require_app_api_agent(request, body.agent_id)
    command = CreateOpsRunCommand(
        command_id=uuid7(),
        idempotency_key=idempotency_key,
        domain_id=int(context.domain_id),
        actor_id=actor_id,
        agent_id=body.agent_id,
        target_id=body.target_id,
        trigger_type="CHAT",
        input=body.input,
        session_id=body.session_id,
        blueprint_id="diagnosis.root-cause",
        blueprint_version="1",
        observation_start=body.observation_start,
        observation_end=body.observation_end,
        client_metadata={
            **body.client_metadata,
            "trace_id": context.trace_id,
        },
    )
    payload = await _client(request).create_run(
        command, auth_context=context
    )
    result = OpsRunReceipt(
        **payload,
        events_url=(
            f"{PUBLIC_API_V1}/apps/aiops/runs/{payload['ops_run_id']}/events"
        ),
    )
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.get("/dashboard", response_model=OpsDashboard)
async def get_dashboard(request: Request) -> OpsDashboard:
    payload = await _client(request).get_dashboard(
        auth_context=request.state.auth_context,
    )
    return OpsDashboard.model_validate(payload)


@router.get("/monitoring/business-systems", response_model=tuple[MonitoringBusinessSystemSummary, ...])
async def list_monitoring_business_systems(request: Request):
    return await _client(request).list_monitoring_business_systems(
        auth_context=request.state.auth_context
    )


@router.get("/monitoring/sources/{source_id}/resources/{instance_id}/metrics", response_model=MonitoringNativeCatalog)
async def list_monitoring_native_metrics(
    source_id: UUID, instance_id: UUID, request: Request,
    search: str = Query(default="", max_length=128),
    offset: int = Query(default=0, ge=0, le=100000),
    limit: int = Query(default=100, ge=1, le=100),
):
    return await _client(request).list_monitoring_native_metrics(source_id, instance_id,
        search=search, offset=offset, limit=limit, auth_context=request.state.auth_context)


@router.post("/monitoring/sources/{source_id}/resources/{instance_id}/metric-samples", response_model=MonitoringNativeSamples)
async def query_monitoring_native_metric(
    source_id: UUID, instance_id: UUID, body: MonitoringNativeQuery, request: Request,
):
    return await _client(request).query_monitoring_native_metric(source_id, instance_id,
        body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.get(
    "/monitoring/sources",
    response_model=tuple[MonitoringSourceSummary, ...],
)
async def list_monitoring_sources(request: Request):
    return await _client(request).list_monitoring_sources(
        auth_context=request.state.auth_context
    )


@router.get(
    "/monitoring/sources/{source_id}/instances",
    response_model=tuple[MonitoringInstanceSummary, ...],
)
async def list_monitoring_instances(source_id: UUID, request: Request):
    return await _client(request).list_monitoring_instances(
        source_id, auth_context=request.state.auth_context
    )


@router.get(
    "/monitoring/sources/{source_id}/profiles",
    response_model=tuple[MonitoringProfileSummary, ...],
)
async def list_monitoring_profiles(source_id: UUID, request: Request):
    return await _client(request).list_monitoring_profiles(
        source_id, auth_context=request.state.auth_context
    )


async def _eligible_aiops_group_members(request: Request) -> list[dict[str, Any]]:
    context = request.state.auth_context
    members = await request.app.state.access_control_service.list_members_with_permission(
        app_id="aiops",
        domain_id=int(context.domain_id),
        permission_code="aiops:use",
    )
    return [{
        "user_id": str(row["user_id"]),
        "display_name": row.get("display_name") or str(row["user_id"]),
    } for row in members]


async def _require_eligible_aiops_group_member(
    request: Request,
    user_id: str,
) -> None:
    if not any(
        str(row["user_id"]) == str(user_id)
        for row in await _eligible_aiops_group_members(request)
    ):
        raise HTTPException(
            409,
            {
                "code": "AIOPS_GROUP_MEMBER_INELIGIBLE",
                "message": "用户在当前空间没有有效的 AIOps 使用权限",
            },
        )


@router.post(
    "/monitoring/sources/{source_id}/views",
    response_model=MonitoringView,
)
async def get_monitoring_view(
    source_id: UUID, body: MonitoringViewRequest, request: Request
):
    return await _client(request).get_monitoring_view(
        source_id,
        body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.get(
    "/targets/{target_id}/monitoring/profiles",
    response_model=tuple[MonitoringProfileSummary, ...],
)
async def list_target_monitoring_profiles(target_id: UUID, request: Request):
    return await _client(request).list_target_monitoring_profiles(
        target_id, auth_context=request.state.auth_context
    )


@router.get(
    "/targets/{target_id}/monitoring/view",
    response_model=MonitoringView,
)
async def get_target_monitoring_view(
    target_id: UUID,
    source_id: UUID,
    profile_id: str,
    request: Request,
    compare_source_id: UUID | None = Query(default=None),
    window: MonitoringWindowName = Query(default="1h"),
    window_start: datetime | None = Query(default=None),
    window_end: datetime | None = Query(default=None),
    baseline: MonitoringBaselinePeriod = Query(default="1w"),
):
    return await _client(request).get_target_monitoring_view(
        target_id,
        source_id=source_id,
        compare_source_id=compare_source_id,
        profile_id=profile_id,
        window=window,
        window_start=window_start.isoformat() if window_start else None,
        window_end=window_end.isoformat() if window_end else None,
        baseline=baseline,
        auth_context=request.state.auth_context,
    )


@router.get("/runs", response_model=OpsRunPage)
async def list_ops_runs(
    request: Request, target_id: UUID | None = None,
    status: str | None = None,
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> OpsRunPage:
    payload = await _client(request).list_runs(
        target_id=target_id, status=status, cursor=cursor, limit=limit,
        auth_context=request.state.auth_context,
    )
    return OpsRunPage.model_validate(payload)


@router.get("/situations", response_model=SituationPage)
async def list_situations(
    request: Request, target_id: UUID | None = None,
    agent_id: UUID | None = None, status: str | None = None,
    severity: str | None = None,
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> SituationPage:
    payload = await _client(request).list_situations(
        target_id=target_id, agent_id=agent_id,
        status=status, severity=severity,
        cursor=cursor, limit=limit, auth_context=request.state.auth_context,
    )
    return SituationPage.model_validate(payload)


@router.get("/situations/{situation_id}", response_model=SituationView)
async def get_situation(situation_id: UUID, request: Request) -> SituationView:
    payload = await _client(request).get_situation(
        situation_id, auth_context=request.state.auth_context
    )
    return SituationView.model_validate(payload)


@router.get("/work-items", response_model=WorkItemPage)
async def list_work_items(
    request: Request,
    status: str | None = None,
    priority: str | None = None,
    agent_id: UUID | None = None,
    target_id: UUID | None = None,
    assignee_user_id: str | None = None,
    unassigned: bool = False,
    overdue: bool = False,
    visibility: Literal["SCOPE", "ALL", "EXCEPTIONS"] = "SCOPE",
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> WorkItemPage:
    payload = await _client(request).list_work_items(
        status=status, priority=priority, agent_id=agent_id,
        target_id=target_id,
        assignee_user_id=assignee_user_id, unassigned=unassigned,
        overdue=overdue,
        visibility=_resolve_work_item_visibility(request, visibility),
        cursor=cursor, limit=limit,
        auth_context=request.state.auth_context,
    )
    return WorkItemPage.model_validate(payload)


@router.post("/work-items", response_model=WorkItemView, status_code=201)
async def create_work_item(
    body: WorkItemCreate, request: Request, response: Response,
) -> WorkItemView:
    if body.assignee_user_id is not None:
        await _require_eligible_aiops_group_member(
            request, body.assignee_user_id
        )
    payload = await _client(request).create_work_item(
        body.model_dump(mode="json"), auth_context=request.state.auth_context
    )
    result = WorkItemView.model_validate(payload)
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.post(
    "/work-items:route-run",
    response_model=tuple[WorkItemSummary, ...],
)
async def route_run_to_work_items(
    body: WorkItemRouteRun, request: Request,
) -> tuple[WorkItemSummary, ...]:
    payload = await _client(request).route_run_to_work_items(
        body.model_dump(mode="json"), auth_context=request.state.auth_context
    )
    return tuple(WorkItemSummary.model_validate(item) for item in payload)


@router.get("/work-items/{work_item_id}", response_model=WorkItemView)
async def get_work_item(
    work_item_id: UUID, request: Request, response: Response,
    visibility: Literal["SCOPE", "ALL", "EXCEPTIONS"] = "SCOPE",
) -> WorkItemView:
    payload = await _client(request).get_work_item(
        work_item_id,
        visibility=_resolve_work_item_visibility(request, visibility),
        auth_context=request.state.auth_context,
    )
    result = WorkItemView.model_validate(payload)
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.patch(
    "/work-items/{work_item_id}/assignment", response_model=WorkItemView
)
async def assign_work_item(
    work_item_id: UUID, body: WorkItemAssignment,
    request: Request, response: Response,
) -> WorkItemView:
    if body.assignee_user_id is not None:
        await _require_eligible_aiops_group_member(
            request, body.assignee_user_id
        )
    payload = await _client(request).assign_work_item(
        work_item_id, body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    result = WorkItemView.model_validate(payload)
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.post(
    "/work-items/{work_item_id}/transitions", response_model=WorkItemView
)
async def transition_work_item(
    work_item_id: UUID, body: WorkItemTransition,
    request: Request, response: Response,
) -> WorkItemView:
    payload = await _client(request).transition_work_item(
        work_item_id, body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    result = WorkItemView.model_validate(payload)
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


async def _work_item_action(work_item_id: UUID, action: str, body: BaseModel, request: Request, response: Response) -> WorkItemView:
    payload = await _client(request).work_item_action(work_item_id, action, body.model_dump(mode="json"), auth_context=request.state.auth_context)
    result = WorkItemView.model_validate(payload)
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.post("/work-items/{work_item_id}:claim", response_model=WorkItemView)
async def claim_work_item(work_item_id: UUID, body: WorkItemVersionCommand, request: Request, response: Response) -> WorkItemView:
    user_id = request.state.auth_context.asserted_user_id
    if not user_id:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            {
                "code": "AIOPS_USER_CONTEXT_REQUIRED",
                "message": "领取工作项必须包含可信用户身份",
            },
        )
    await _require_eligible_aiops_group_member(
        request,
        user_id,
    )
    return await _work_item_action(work_item_id, "claim", body, request, response)


@router.post("/work-items/{work_item_id}:return-to-group", response_model=WorkItemView)
async def return_work_item(work_item_id: UUID, body: WorkItemVersionCommand, request: Request, response: Response) -> WorkItemView:
    return await _work_item_action(work_item_id, "return-to-group", body, request, response)


@router.post("/work-items/{work_item_id}:complete", response_model=WorkItemView)
async def complete_work_item(work_item_id: UUID, body: WorkItemCompletion, request: Request, response: Response) -> WorkItemView:
    return await _work_item_action(work_item_id, "complete", body, request, response)


@router.post("/work-items/{work_item_id}:verify", response_model=WorkItemView)
async def verify_work_item(work_item_id: UUID, body: WorkItemVerification, request: Request, response: Response) -> WorkItemView:
    return await _work_item_action(work_item_id, "verify", body, request, response)


@router.get("/responsibility-groups", response_model=ResponsibilityGroupPage)
async def list_responsibility_groups(request: Request) -> ResponsibilityGroupPage:
    return ResponsibilityGroupPage.model_validate(await _client(request).list_responsibility_groups(auth_context=request.state.auth_context))


@router.post("/responsibility-groups", response_model=ResponsibilityGroupView, status_code=201)
async def create_responsibility_group(body: ResponsibilityGroupCreate, request: Request) -> ResponsibilityGroupView:
    if body.lead_user_id is not None:
        await _require_eligible_aiops_group_member(request, body.lead_user_id)
    return ResponsibilityGroupView.model_validate(await _client(request).create_responsibility_group(body.model_dump(mode="json"), auth_context=request.state.auth_context))


@router.get("/responsibility-groups/{group_id}", response_model=ResponsibilityGroupView)
async def get_responsibility_group(group_id: UUID, request: Request) -> ResponsibilityGroupView:
    return ResponsibilityGroupView.model_validate(await _client(request).get_responsibility_group(group_id, auth_context=request.state.auth_context))


@router.get("/responsibility-groups/{group_id}/member-candidates")
async def responsibility_group_member_candidates(group_id: UUID, request: Request) -> dict[str, Any]:
    await _client(request).get_responsibility_group(group_id, auth_context=request.state.auth_context)
    return {"items": await _eligible_aiops_group_members(request)}


@router.patch("/responsibility-groups/{group_id}", response_model=ResponsibilityGroupView)
async def patch_responsibility_group(group_id: UUID, body: ResponsibilityGroupPatch, request: Request) -> ResponsibilityGroupView:
    if "lead_user_id" in body.model_fields_set and body.lead_user_id is not None:
        await _require_eligible_aiops_group_member(request, body.lead_user_id)
    return ResponsibilityGroupView.model_validate(await _client(request).patch_responsibility_group(group_id, body.model_dump(mode="json", exclude_unset=True), auth_context=request.state.auth_context))


@router.put("/responsibility-groups/{group_id}/members/{user_id}", response_model=ResponsibilityGroupView)
async def put_responsibility_group_member(group_id: UUID, user_id: str, body: ResponsibilityGroupMemberUpsert, request: Request) -> ResponsibilityGroupView:
    await _require_eligible_aiops_group_member(request, user_id)
    return ResponsibilityGroupView.model_validate(await _client(request).put_responsibility_group_member(group_id, user_id, body.model_dump(mode="json"), auth_context=request.state.auth_context))


@router.delete("/responsibility-groups/{group_id}/members/{user_id}", response_model=ResponsibilityGroupView)
async def remove_responsibility_group_member(group_id: UUID, user_id: str, request: Request) -> ResponsibilityGroupView:
    return ResponsibilityGroupView.model_validate(await _client(request).remove_responsibility_group_member(group_id, user_id, auth_context=request.state.auth_context))


@router.get("/runs/{run_id}", response_model=OpsRunSummary)
async def get_ops_run(
    run_id: UUID, request: Request, response: Response
) -> OpsRunSummary:
    payload = await _client(request).get_run(
        run_id, auth_context=request.state.auth_context
    )
    result = OpsRunSummary.model_validate(payload)
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.get("/runs/{run_id}/sql-plan-materials", response_model=SqlPlanMaterialPage)
async def list_sql_plan_materials(run_id: UUID, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return await _client(request).list_sql_plan_materials(run_id, auth_context=request.state.auth_context)


@router.delete("/runs/{run_id}/sql-plan-materials/{material_id}", response_model=SqlPlanMaterialView)
async def revoke_sql_plan_material(run_id: UUID, material_id: UUID, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return await _client(request).revoke_sql_plan_material(run_id, material_id, auth_context=request.state.auth_context)

@router.get("/runs/{run_id}/result", response_model=OpsRunResult)
async def get_ops_run_result(
    run_id: UUID,
    request: Request,
) -> OpsRunResult:
    payload = await _client(request).get_run_result(
        run_id,
        auth_context=request.state.auth_context,
    )
    return OpsRunResult.model_validate(payload)


@router.get(
    "/runs/{run_id}/pending-input",
    response_model=PendingInputView,
)
async def get_pending_input(
    run_id: UUID,
    request: Request,
    response: Response,
) -> PendingInputView:
    payload = await _client(request).get_pending_input(
        run_id, auth_context=request.state.auth_context
    )
    return _validated(PendingInputView, payload, response)


@router.get("/hitl/{hitl_id}", response_model=PendingInputView)
async def get_hitl_input(
    hitl_id: UUID,
    request: Request,
    response: Response,
) -> PendingInputView:
    payload = await _client(request).get_hitl_input(
        hitl_id, auth_context=request.state.auth_context
    )
    return _validated(PendingInputView, payload, response)


@router.post("/hitl/{hitl_id}/response", response_model=HitlResult)
async def respond_hitl(
    hitl_id: UUID,
    body: HitlResponse,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> HitlResult:
    payload = await _client(request).respond_hitl(
        hitl_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(HitlResult, payload, response)


@router.post("/hitl/{hitl_id}/skip", response_model=HitlResult)
async def skip_hitl(
    hitl_id: UUID,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch,
) -> HitlResult:
    try:
        expected = int(
            if_match.removeprefix('"rv-').removesuffix('"')
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "OPS_ETAG_INVALID",
                "message": "If-Match 格式必须为 \"rv-<version>\"",
            },
        ) from exc
    body = HitlSkipCommand(expected_row_version=expected)
    payload = await _client(request).skip_hitl(
        hitl_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(HitlResult, payload, response)


@router.post("/hitl/{hitl_id}/decision", response_model=HitlResult)
async def decide_diagnostic_query(
    hitl_id: UUID,
    body: DiagnosticQueryApprovalDecision,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> HitlResult:
    payload = await _client(request).decide_diagnostic_query(
        hitl_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(HitlResult, payload, response)


@router.get("/proposals", response_model=ProposalPage)
async def list_proposals(
    request: Request, target_id: UUID | None = None,
    status: str | None = None,
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> ProposalPage:
    payload = await _client(request).list_proposals(
        target_id=target_id, status=status, cursor=cursor, limit=limit,
        auth_context=request.state.auth_context,
    )
    return ProposalPage.model_validate(payload)


@router.get("/proposals/{proposal_id}/effect", response_model=EffectVerificationView)
async def get_effect_verification(proposal_id: UUID, request: Request, control_target_id: UUID | None = None):
    payload = await _client(request).effect_verification_request(
        proposal_id, auth_context=request.state.auth_context, control_target_id=control_target_id,
    )
    return EffectVerificationView.model_validate(payload)


@router.post("/proposals/{proposal_id}/effect-plan", response_model=EffectVerificationView)
async def freeze_effect_plan(proposal_id: UUID, body: EffectPlanCommand, request: Request):
    payload = await _client(request).effect_verification_request(
        proposal_id, operation="effect-plan", payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return EffectVerificationView.model_validate(payload)


@router.post("/proposals/{proposal_id}/effect-evaluation", response_model=EffectVerificationView)
async def evaluate_effect_plan(proposal_id: UUID, body: EffectEvaluationCommand, request: Request):
    payload = await _client(request).effect_verification_request(
        proposal_id, operation="effect-evaluation", payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return EffectVerificationView.model_validate(payload)


@router.get("/proposals/{proposal_id}", response_model=ProposalView)
async def get_proposal(
    proposal_id: UUID,
    request: Request,
    response: Response,
) -> ProposalView:
    payload = await _client(request).get_proposal(
        proposal_id, auth_context=request.state.auth_context
    )
    return _validated(ProposalView, payload, response)


@router.post("/proposals/{proposal_id}/reject", response_model=ProposalView)
async def reject_proposal(
    proposal_id: UUID,
    body: RejectionCommand,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> ProposalView:
    payload = await _client(request).reject_proposal(
        proposal_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(ProposalView, payload, response)


@router.post(
    "/proposals/{proposal_id}/approve",
    response_model=ApprovalReceipt,
)
async def approve_proposal(
    proposal_id: UUID,
    body: ApprovalCommand,
    request: Request,
    idempotency_key: IdempotencyKey,
) -> ApprovalReceipt:
    payload = await _client(request).approve_proposal(
        proposal_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return ApprovalReceipt.model_validate(payload)


@router.post(
    "/proposals/{proposal_id}/manual-result",
    response_model=ManualResultReceipt,
)
async def record_manual_result(
    proposal_id: UUID,
    body: ManualResultCommand,
    request: Request,
    idempotency_key: IdempotencyKey,
) -> ManualResultReceipt:
    payload = await _client(request).record_manual_result(
        proposal_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return ManualResultReceipt.model_validate(payload)


@router.post("/runs/{run_id}/cancel", response_model=OpsRunReceipt)
async def cancel_ops_run(
    run_id: UUID,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch,
) -> OpsRunReceipt:
    try:
        expected = int(
            if_match.removeprefix('"rv-').removesuffix('"')
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "OPS_ETAG_INVALID",
                "message": "If-Match 格式必须为 \"rv-<version>\"",
            },
        ) from exc
    command = OpsCommand(
        command_id=uuid7(),
        idempotency_key=idempotency_key,
        ops_run_id=run_id,
        command=CancelRunCommand(expected_row_version=expected),
    )
    payload = await _client(request).command(
        command, auth_context=request.state.auth_context
    )
    result = OpsRunReceipt(
        **payload,
        events_url=f"{PUBLIC_API_V1}/apps/aiops/runs/{run_id}/events",
    )
    response.headers["ETag"] = f'"rv-{result.row_version}"'
    return result


@router.get("/runs/{run_id}/events")
async def stream_ops_run_events(
    run_id: UUID,
    request: Request,
    last_event_id: str | None = Header(
        default=None, alias="Last-Event-ID"
    ),
) -> StreamingResponse:
    try:
        cursor = int(last_event_id or "0")
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "OPS_EVENT_CURSOR_INVALID",
                "message": "Last-Event-ID 必须是非负整数",
            },
        ) from exc
    if cursor < 0:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "OPS_EVENT_CURSOR_INVALID",
                "message": "Last-Event-ID 不能为负数",
            },
        )
    context = request.state.auth_context
    client = _client(request)

    async def fetch_page(after_sequence: int, limit: int):
        return await client.list_run_events(
            run_id,
            after_sequence=after_sequence,
            limit=limit,
            auth_context=context,
        )

    return StreamingResponse(
        stream_aiops_event_pages(
            request=request, fetch_page=fetch_page, cursor=cursor,
            settings=request.app.state.main_api_settings.api,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/business-systems", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def commit_business_system(body: BusinessSystemResourceGraphCommit, request: Request, response: Response, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).commit_business_system(body.model_dump(mode="json"), idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.get("/business-systems", response_model=BusinessSystemResourceGraphPage)
async def list_business_systems(request: Request, resource_status: str | None = Query(default=None, alias="status"), limit: int = Query(default=50, ge=1, le=200)) -> BusinessSystemResourceGraphPage:
    payload = await _client(request).list_business_systems(status=resource_status, limit=limit, auth_context=request.state.auth_context)
    return BusinessSystemResourceGraphPage.model_validate(payload)


@router.get("/business-systems/{business_system_id}", response_model=BusinessSystemResourceGraphDetail)
async def get_business_system(business_system_id: UUID, request: Request, response: Response) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).get_business_system(business_system_id, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.patch("/business-systems/{business_system_id}", response_model=BusinessSystemResourceGraphDetail)
async def patch_business_system(business_system_id: UUID, body: BusinessSystemInfoPatch, request: Request, response: Response, if_match: IfMatch) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).patch_business_system(business_system_id, body.model_dump(mode="json", exclude_unset=True), if_match=if_match, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.get("/managed-resources/{resource_id}/ssh", response_model=HostSshProfileCatalog)
async def get_managed_resource_ssh(resource_id: UUID, request: Request, response: Response) -> HostSshProfileCatalog:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).get_managed_resource_ssh(resource_id, auth_context=request.state.auth_context)
    return HostSshProfileCatalog.model_validate(payload)


@router.put(
    "/managed-resources/{resource_id}/ssh", response_model=HostSshProfileCatalog, openapi_extra={"x-sensitive-input": True},
)
async def save_managed_resource_ssh(resource_id: UUID, body: HostSshProfileInput, request: Request, response: Response) -> HostSshProfileCatalog:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).save_managed_resource_ssh(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return HostSshProfileCatalog.model_validate(payload)


@router.post("/managed-resources/{resource_id}/ssh/test-connection", response_model=HostSshConnectionResult)
async def test_managed_resource_ssh(
    resource_id: UUID, body: HostSshConnectionTest, request: Request, response: Response,
) -> HostSshConnectionResult:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).test_managed_resource_ssh(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return HostSshConnectionResult.model_validate(payload)


@router.post("/managed-resources/{resource_id}/ssh/host-key-preview", response_model=HostSshKeyPreview)
async def preview_managed_resource_ssh_key(
    resource_id: UUID, body: HostSshConnectionTest, request: Request, response: Response,
) -> HostSshKeyPreview:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).preview_managed_resource_ssh_key(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return HostSshKeyPreview.model_validate(payload)


@router.post("/managed-resources/{resource_id}/ssh/host-key-replacement", response_model=HostSshConnectionResult)
async def replace_managed_resource_ssh_key(
    resource_id: UUID, body: HostSshKeyReplacement, request: Request, response: Response,
) -> HostSshConnectionResult:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).replace_managed_resource_ssh_key(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return HostSshConnectionResult.model_validate(payload)


@router.get("/managed-resources", response_model=tuple[ManagedResourceView, ...])
async def list_managed_resources(request: Request, resource_type_key: str | None = Query(default=None), limit: int = Query(default=50, ge=1, le=200)) -> tuple[ManagedResourceView, ...]:
    payload = await _client(request).list_managed_resources(resource_type_key=resource_type_key, limit=limit, auth_context=request.state.auth_context)
    return tuple(ManagedResourceView.model_validate(item) for item in payload)


@router.patch("/managed-resources/{resource_id}", response_model=ManagedResourceView)
async def patch_managed_resource(resource_id: UUID, body: ManagedResourcePatch, request: Request, response: Response, if_match: IfMatch) -> ManagedResourceView:
    payload = await _client(request).patch_managed_resource(resource_id, body.model_dump(mode="json", exclude_unset=True), if_match=if_match, auth_context=request.state.auth_context)
    return _validated(ManagedResourceView, payload, response)


@router.post("/business-systems/{business_system_id}/resources", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def add_system_resource(business_system_id: UUID, body: BusinessSystemResourceCommit, request: Request, response: Response, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).add_system_resource(business_system_id, body.model_dump(mode="json"), idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.patch("/business-systems/{business_system_id}/resources/{system_resource_id}", response_model=BusinessSystemResourceGraphDetail)
async def patch_system_resource(business_system_id: UUID, system_resource_id: UUID, body: BusinessSystemResourcePatch, request: Request, response: Response, if_match: IfMatch) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).patch_system_resource(business_system_id, system_resource_id, body.model_dump(mode="json", exclude_unset=True), if_match=if_match, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.delete("/business-systems/{business_system_id}/resources/{system_resource_id}", status_code=204)
async def remove_system_resource(business_system_id: UUID, system_resource_id: UUID, request: Request, if_match: IfMatch) -> Response:
    await _client(request).remove_system_resource(business_system_id, system_resource_id, if_match=if_match, auth_context=request.state.auth_context)
    return Response(status_code=204)


@router.post("/business-systems/{business_system_id}/relations", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def create_resource_relation(business_system_id: UUID, body: ResourceRelationInputV2, request: Request, response: Response, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).create_resource_relation(business_system_id, body.model_dump(mode="json"), idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.patch("/business-systems/{business_system_id}/relations/{relation_id}", response_model=BusinessSystemResourceGraphDetail)
async def patch_resource_relation(business_system_id: UUID, relation_id: UUID, body: ResourceRelationPatchV2, request: Request, response: Response, if_match: IfMatch) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).patch_resource_relation(business_system_id, relation_id, body.model_dump(mode="json", exclude_unset=True), if_match=if_match, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.delete("/business-systems/{business_system_id}/relations/{relation_id}", status_code=204)
async def delete_resource_relation(business_system_id: UUID, relation_id: UUID, request: Request, if_match: IfMatch) -> Response:
    await _client(request).delete_resource_relation(business_system_id, relation_id, if_match=if_match, auth_context=request.state.auth_context)
    return Response(status_code=204)


@router.get("/business-systems/{business_system_id}/hosts/{resource_id}/topology", response_model=HostTopologyView)
async def get_host_topology(business_system_id: UUID, resource_id: UUID, request: Request, max_nodes: int = Query(default=200, ge=1, le=500), max_depth: int = Query(default=4, ge=1, le=6)) -> HostTopologyView:
    payload = await _client(request).get_host_topology(business_system_id, resource_id, max_nodes=max_nodes, max_depth=max_depth, auth_context=request.state.auth_context)
    return HostTopologyView.model_validate(payload)


@router.get("/business-systems/{business_system_id}/topology", response_model=TopologySubgraph)
async def get_business_system_topology(business_system_id: UUID, request: Request, focus_resource_id: UUID | None = Query(default=None), max_depth: int = Query(default=2, ge=0, le=6), max_nodes: int = Query(default=200, ge=1, le=500)) -> TopologySubgraph:
    payload = await _client(request).get_business_system_topology(business_system_id, focus_resource_id=focus_resource_id, max_depth=max_depth, max_nodes=max_nodes, auth_context=request.state.auth_context)
    return TopologySubgraph.model_validate(payload)


@router.post("/business-system-drafts", response_model=BusinessSystemDraftView, status_code=201)
async def create_business_system_draft(body: BusinessSystemDraftCreate, request: Request, response: Response) -> BusinessSystemDraftView:
    payload = await _client(request).create_business_system_draft(body.model_dump(mode="json"), auth_context=request.state.auth_context)
    return _validated(BusinessSystemDraftView, payload, response)


@router.get("/business-system-drafts", response_model=BusinessSystemDraftPage)
async def list_business_system_drafts(request: Request, limit: int = Query(default=200, ge=1, le=500)) -> BusinessSystemDraftPage:
    payload = await _client(request).list_business_system_drafts(limit=limit, auth_context=request.state.auth_context)
    return BusinessSystemDraftPage.model_validate(payload)


@router.get("/business-system-drafts/{draft_id}", response_model=BusinessSystemDraftView)
async def get_business_system_draft(draft_id: UUID, request: Request, response: Response) -> BusinessSystemDraftView:
    payload = await _client(request).get_business_system_draft(draft_id, auth_context=request.state.auth_context)
    return _validated(BusinessSystemDraftView, payload, response)


@router.put("/business-system-drafts/{draft_id}", response_model=BusinessSystemDraftView)
async def save_business_system_draft(draft_id: UUID, body: BusinessSystemDraftSave, request: Request, response: Response) -> BusinessSystemDraftView:
    payload = await _client(request).save_business_system_draft(draft_id, body.model_dump(mode="json"), auth_context=request.state.auth_context)
    return _validated(BusinessSystemDraftView, payload, response)


@router.post("/business-system-drafts/{draft_id}:commit", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def commit_business_system_draft(draft_id: UUID, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    payload = await _client(request).commit_business_system_draft(draft_id, if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.delete("/business-system-drafts/{draft_id}", status_code=204)
async def abandon_business_system_draft(draft_id: UUID, request: Request, if_match: IfMatch) -> Response:
    await _client(request).abandon_business_system_draft(draft_id, if_match=if_match, auth_context=request.state.auth_context)
    return Response(status_code=204)


async def _command_business_system(business_system_id: UUID, command: str, body: BusinessSystemLifecycleCommand, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    if body.restore_schedules and "aiops:plan_manage" not in request.state.aiops_access_snapshot.permissions:
        raise HTTPException(status_code=403, detail={
            "code": "APP_PERMISSION_DENIED", "message": "恢复计划需要巡检计划管理权限",
        })
    payload = await _client(request).command_business_system(business_system_id, command, body.model_dump(mode="json", exclude_unset=True), if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(BusinessSystemResourceGraphDetail, payload, response)


@router.post("/business-systems/{business_system_id}/enable", response_model=BusinessSystemResourceGraphDetail)
async def enable_business_system(business_system_id: UUID, body: BusinessSystemLifecycleCommand, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    return await _command_business_system(business_system_id, "enable", body, request, response, if_match, idempotency_key)


@router.post("/business-systems/{business_system_id}/disable", response_model=BusinessSystemResourceGraphDetail)
async def disable_business_system(business_system_id: UUID, body: BusinessSystemLifecycleCommand, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    return await _command_business_system(business_system_id, "disable", body, request, response, if_match, idempotency_key)


@router.delete("/business-systems/{business_system_id}", status_code=204)
async def delete_business_system(business_system_id: UUID, request: Request, if_match: IfMatch) -> Response:
    await _client(request).delete_business_system(business_system_id, if_match=if_match, auth_context=request.state.auth_context)
    return Response(status_code=204)


@router.post("/targets", response_model=TargetDetail, status_code=201)
async def create_target(
    body: TargetCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> TargetDetail:
    payload = await _client(request).create_target(
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(TargetDetail, payload, response)


@router.post(
    "/targets/test-connection",
    response_model=TargetConnectionTestResult,
)
async def test_target_connection(
    body: TargetConnectionTest,
    request: Request,
) -> TargetConnectionTestResult:
    payload = await _client(request).test_target_connection(
        body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return TargetConnectionTestResult.model_validate(payload)


@router.get("/targets", response_model=TargetPage)
async def list_targets(
    request: Request,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> TargetPage:
    snapshot = request.state.aiops_access_snapshot
    if "aiops:target_manage" not in snapshot.permissions:
        if resource_status == "DISABLED":
            raise HTTPException(
                403,
                {
                    "code": "APP_PERMISSION_DENIED",
                    "permission": "aiops:target_manage",
                },
            )
        resource_status = "ENABLED"
    payload = await _client(request).list_targets(
        status=resource_status,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return TargetPage.model_validate(payload)


@router.get("/targets/{target_id}", response_model=TargetDetail)
async def get_target(
    target_id: UUID, request: Request, response: Response
) -> TargetDetail:
    payload = await _client(request).get_target(
        target_id, auth_context=request.state.auth_context
    )
    return _validated(TargetDetail, payload, response)


@router.patch("/targets/{target_id}", response_model=TargetDetail)
async def patch_target(
    target_id: UUID,
    body: TargetPatch,
    request: Request,
    response: Response,
    if_match: IfMatch,
) -> TargetDetail:
    payload = await _client(request).patch_target(
        target_id,
        body.model_dump(mode="json", exclude_unset=True),
        if_match=if_match,
        auth_context=request.state.auth_context,
    )
    return _validated(TargetDetail, payload, response)


@router.post("/targets/{target_id}/diagnostic-credential:rotate", response_model=TargetDetail)
async def rotate_diagnostic_credential(target_id: UUID, body: DatabaseCredentialInput, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> TargetDetail:
    payload = await _client(request).rotate_target_credential(target_id, "diagnostic", body.model_dump(mode="json"), if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(TargetDetail, payload, response)


@router.post("/targets/{target_id}/execution-credential:rotate", response_model=TargetDetail)
async def rotate_execution_credential(target_id: UUID, body: DatabaseCredentialInput, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> TargetDetail:
    payload = await _client(request).rotate_target_credential(target_id, "execution", body.model_dump(mode="json"), if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(TargetDetail, payload, response)


@router.post("/targets/{target_id}/execution-credential:remove", response_model=TargetDetail)
async def remove_execution_credential(target_id: UUID, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> TargetDetail:
    payload = await _client(request).remove_execution_credential(target_id, if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(TargetDetail, payload, response)


@router.post("/targets/{target_id}/diagnostic-credential:remove", response_model=TargetDetail)
async def remove_diagnostic_credential(target_id: UUID, request: Request, response: Response, if_match: IfMatch, idempotency_key: IdempotencyKey) -> TargetDetail:
    payload = await _client(request).remove_diagnostic_credential(target_id, if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return _validated(TargetDetail, payload, response)


@router.delete("/targets/{target_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_target(target_id: UUID, request: Request, if_match: IfMatch, idempotency_key: IdempotencyKey) -> Response:
    await _client(request).delete_target(target_id, if_match=if_match, idempotency_key=idempotency_key, auth_context=request.state.auth_context)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _target_command(
    *,
    target_id: UUID,
    command: str,
    request: Request,
    response: Response,
    if_match: str,
    idempotency_key: str,
) -> TargetDetail:
    payload = await _client(request).command_target(
        target_id,
        command,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(TargetDetail, payload, response)


@router.post("/targets/{target_id}/enable", response_model=TargetDetail)
async def enable_target(
    target_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> TargetDetail:
    return await _target_command(
        target_id=target_id,
        command="enable",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )

@router.post("/targets/{target_id}/disable", response_model=TargetDetail)
async def disable_target(
    target_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> TargetDetail:
    return await _target_command(
        target_id=target_id,
        command="disable",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )


@router.post(
    "/targets/{target_id}/connectivity-checks",
    response_model=TargetDetail,
)
async def request_target_connectivity_check(
    target_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> TargetDetail:
    payload = await _client(request).request_target_connectivity_check(
        target_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(TargetDetail, payload, response)


@router.get(
    "/targets/{target_id}/facts",
    response_model=TargetFactPage,
)
async def list_target_facts(
    target_id: UUID, request: Request
) -> TargetFactPage:
    payload = await _client(request).list_target_facts(
        target_id, auth_context=request.state.auth_context
    )
    return TargetFactPage.model_validate(payload)


@router.post(
    "/targets/{target_id}/facts",
    response_model=TargetFactView,
    status_code=201,
)
async def create_target_fact(
    target_id: UUID,
    body: TargetFactCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> TargetFactView:
    payload = await _client(request).create_target_fact(
        target_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(TargetFactView, payload, response)


@router.post(
    "/targets/{target_id}/facts/{fact_id}/retire",
    response_model=TargetFactView,
)
async def retire_target_fact(
    target_id: UUID,
    fact_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> TargetFactView:
    payload = await _client(request).retire_target_fact(
        target_id,
        fact_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(TargetFactView, payload, response)


@router.get("/data-protection/resources/{resource_id}", response_model=ProtectionPlanView)
async def get_data_protection(
    resource_id: UUID, request: Request,
    offset: int = Query(0, ge=0, le=10000000), limit: int | None = Query(None, ge=1, le=100),
    reports: bool = False, issues: bool = False,
) -> ProtectionPlanView:
    filters = {"offset": offset, "limit": limit, "reports": reports, "issues": issues}
    options = {"drill_query": filters} if limit is not None else {}
    payload = await _client(request).get_data_protection(resource_id, auth_context=request.state.auth_context, **options)
    return ProtectionPlanView.model_validate(payload)


@router.get(
    "/data-protection/resources/{resource_id}/oracle-ssh", response_model=OracleSshCatalog,
)
async def get_oracle_ssh_catalog(
    resource_id: UUID, request: Request, response: Response,
) -> OracleSshCatalog:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).get_oracle_ssh_catalog(
        resource_id, auth_context=request.state.auth_context,
    )
    return OracleSshCatalog.model_validate(payload)


@router.post(
    "/data-protection/resources/{resource_id}/oracle-ssh/bindings", response_model=OracleSshProfileBinding, status_code=201,
)
async def bind_oracle_ssh_profile(
    resource_id: UUID, body: OracleSshProfileBind, request: Request, response: Response,
) -> OracleSshProfileBinding:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).bind_oracle_ssh_profile(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return OracleSshProfileBinding.model_validate(payload)


@router.put(
    "/data-protection/resources/{resource_id}", response_model=ProtectionPlanView,
    openapi_extra={"x-sensitive-input": True},
)
async def save_data_protection(
    resource_id: UUID, body: ProtectionPlanSave, request: Request,
) -> ProtectionPlanView:
    payload = await _client(request).save_data_protection(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return ProtectionPlanView.model_validate(payload)


@router.put(
    "/data-protection/resources/{resource_id}/backup", response_model=ProtectionPlanView,
    openapi_extra={"x-sensitive-input": True},
)
async def save_data_protection_backup(
    resource_id: UUID, body: ProtectionBackupSave, request: Request,
) -> ProtectionPlanView:
    payload = await _client(request).save_data_protection_backup(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return ProtectionPlanView.model_validate(payload)


@router.put("/data-protection/resources/{resource_id}/backup-schedule", response_model=ProtectionPlanView)
async def change_data_protection_backup_schedule(
    resource_id: UUID, body: ProtectionBackupScheduleChange, request: Request,
) -> ProtectionPlanView:
    payload = await _client(request).change_data_protection_backup_schedule(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return ProtectionPlanView.model_validate(payload)


@router.post("/data-protection/resources/{resource_id}/oracle-backup-script", response_model=OracleBackupScript)
async def prepare_oracle_backup_script(
    resource_id: UUID, body: OracleBackupScriptRequest, request: Request, response: Response,
) -> OracleBackupScript:
    response.headers["Cache-Control"] = "private, no-store"
    payload = await _client(request).prepare_oracle_backup_script(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return OracleBackupScript.model_validate(payload)


@router.post("/data-protection/resources/{resource_id}/oracle-backup-report", response_model=ProtectionPlanView)
async def import_oracle_backup_report(
    resource_id: UUID, body: OracleScriptBackupReport, request: Request,
) -> ProtectionPlanView:
    payload = await _client(request).import_oracle_backup_report(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return ProtectionPlanView.model_validate(payload)


@router.put("/data-protection/resources/{resource_id}/drill-schedule", response_model=ProtectionPlanView)
async def change_data_protection_drill_schedule(
    resource_id: UUID, body: ProtectionDrillScheduleChange, request: Request,
) -> ProtectionPlanView:
    payload = await _client(request).change_data_protection_drill_schedule(
        resource_id, body.model_dump(mode="json"), auth_context=request.state.auth_context,
    )
    return ProtectionPlanView.model_validate(payload)


@router.get(
    "/managed-resources/{resource_id}/protection-profile",
    response_model=ResourceProtectionProfileView | None,
)
async def get_recovery_profile(
    resource_id: UUID, request: Request
) -> ResourceProtectionProfileView | None:
    payload = await _client(request).get_recovery_profile(
        resource_id, auth_context=request.state.auth_context
    )
    return (
        ResourceProtectionProfileView.model_validate(payload)
        if payload is not None
        else None
    )


@router.put(
    "/managed-resources/{resource_id}/protection-profile",
    response_model=ResourceProtectionProfileView,
)
async def upsert_recovery_profile(
    resource_id: UUID,
    body: ResourceProtectionProfileUpsert,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> ResourceProtectionProfileView:
    payload = await _client(request).upsert_recovery_profile(
        resource_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(ResourceProtectionProfileView, payload, response)


@router.get(
    "/managed-resources/{resource_id}/recovery-drills",
    response_model=RecoveryDrillPage,
)
async def list_recovery_drills(
    resource_id: UUID, request: Request
) -> RecoveryDrillPage:
    payload = await _client(request).list_recovery_drills(
        resource_id, auth_context=request.state.auth_context
    )
    return RecoveryDrillPage.model_validate(payload)


@router.post(
    "/managed-resources/{resource_id}/recovery-drills",
    response_model=RecoveryDrillView,
    status_code=201,
)
async def create_recovery_drill(
    resource_id: UUID,
    body: RecoveryDrillCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> RecoveryDrillView:
    payload = await _client(request).create_recovery_drill(
        resource_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(RecoveryDrillView, payload, response)


@router.post(
    "/managed-resources/{resource_id}/recovery-drills/{drill_id}:review",
    response_model=RecoveryDrillView,
)
async def review_recovery_drill(
    resource_id: UUID,
    drill_id: UUID,
    body: RecoveryDrillReview,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> RecoveryDrillView:
    payload = await _client(request).review_recovery_drill(
        resource_id,
        drill_id,
        body.model_dump(mode="json"),
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(RecoveryDrillView, payload, response)


@router.post(
    "/diagnostic-sources",
    response_model=DiagnosticSourceDetail,
    status_code=201,
)
async def create_diagnostic_source(
    body: DiagnosticSourceCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> DiagnosticSourceDetail:
    payload = await _client(request).create_diagnostic_source(
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(DiagnosticSourceDetail, payload, response)


@router.post(
    "/diagnostic-sources/test-connection",
    response_model=DiagnosticSourceConnectionTestResult,
)
async def test_diagnostic_source_connection(
    body: DiagnosticSourceCreate,
    request: Request,
) -> DiagnosticSourceConnectionTestResult:
    payload = await _client(request).test_diagnostic_source_connection(
        body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return DiagnosticSourceConnectionTestResult.model_validate(payload)


@router.get("/diagnostic-sources", response_model=DiagnosticSourcePage)
async def list_diagnostic_sources(
    request: Request,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> DiagnosticSourcePage:
    payload = await _client(request).list_diagnostic_sources(
        status=resource_status,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return DiagnosticSourcePage.model_validate(payload)


@router.get("/diagnostic-sources/{source_id}", response_model=DiagnosticSourceDetail)
async def get_diagnostic_source(
    source_id: UUID, request: Request, response: Response
) -> DiagnosticSourceDetail:
    payload = await _client(request).get_diagnostic_source(
        source_id, auth_context=request.state.auth_context
    )
    return _validated(DiagnosticSourceDetail, payload, response)


@router.patch(
    "/diagnostic-sources/{source_id}", response_model=DiagnosticSourceDetail
)
async def patch_diagnostic_source(
    source_id: UUID,
    body: DiagnosticSourcePatch,
    request: Request,
    response: Response,
    if_match: IfMatch,
) -> DiagnosticSourceDetail:
    payload = await _client(request).patch_diagnostic_source(
        source_id,
        body.model_dump(mode="json", exclude_unset=True),
        if_match=if_match,
        auth_context=request.state.auth_context,
    )
    return _validated(DiagnosticSourceDetail, payload, response)


@router.delete(
    "/diagnostic-sources/{source_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_diagnostic_source(
    source_id: UUID,
    request: Request,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> Response:
    await _client(request).delete_diagnostic_source(
        source_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/diagnostic-sources/{source_id}/connectivity-checks",
    response_model=DiagnosticSourceDetail,
    status_code=status.HTTP_202_ACCEPTED,
)
async def check_diagnostic_source_connectivity(
    source_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> DiagnosticSourceDetail:
    payload = await _client(request).check_diagnostic_source_connectivity(
        source_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(DiagnosticSourceDetail, payload, response)


@router.post(
    "/diagnostic-sources/{source_id}/webhook-key:rotate",
    response_model=WebhookKeyRotation,
)
async def rotate_diagnostic_source_webhook_key(
    source_id: UUID,
    request: Request,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> WebhookKeyRotation:
    payload = await _client(request).rotate_diagnostic_source_webhook_key(
        source_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return WebhookKeyRotation.model_validate(payload)


async def _command_diagnostic_source(
    *,
    source_id: UUID,
    command: str,
    request: Request,
    response: Response,
    if_match: str,
    idempotency_key: str,
) -> DiagnosticSourceDetail:
    payload = await _client(request).command_diagnostic_source(
        source_id,
        command,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(DiagnosticSourceDetail, payload, response)


@router.post(
    "/diagnostic-sources/{source_id}/enable",
    response_model=DiagnosticSourceDetail,
)
async def enable_diagnostic_source(
    source_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> DiagnosticSourceDetail:
    return await _command_diagnostic_source(
        source_id=source_id,
        command="enable",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )


@router.post(
    "/diagnostic-sources/{source_id}/disable",
    response_model=DiagnosticSourceDetail,
)
async def disable_diagnostic_source(
    source_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> DiagnosticSourceDetail:
    return await _command_diagnostic_source(
        source_id=source_id,
        command="disable",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )


@router.get(
    "/diagnostic-sources/{source_id}/target-bindings",
    response_model=tuple[InstanceMappingView, ...],
)
async def list_source_target_bindings(
    source_id: UUID, request: Request
) -> tuple[InstanceMappingView, ...]:
    payload = await _client(request).list_source_target_bindings(
        source_id, auth_context=request.state.auth_context
    )
    return tuple(InstanceMappingView.model_validate(item) for item in payload)


@router.post(
    "/diagnostic-sources/{source_id}/instance-discoveries",
    response_model=InstanceDiscoveryPage,
)
async def discover_source_instances(
    source_id: UUID,
    body: InstanceDiscoveryRequest,
    request: Request,
) -> InstanceDiscoveryPage:
    payload = await _client(request).discover_source_instances(
        source_id,
        body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return InstanceDiscoveryPage.model_validate(payload)


@router.post(
    "/diagnostic-sources/{source_id}/instance-mappings",
    response_model=InstanceMappingResult,
    status_code=201,
)
async def map_source_instances(
    source_id: UUID,
    body: InstanceMappingRequest,
    request: Request,
    idempotency_key: IdempotencyKey,
) -> InstanceMappingResult:
    payload = await _client(request).map_source_instances(
        source_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return InstanceMappingResult.model_validate(payload)


@router.get(
    "/targets/{target_id}/source-bindings",
    response_model=tuple[InstanceMappingView, ...],
)
async def list_source_bindings(
    target_id: UUID, request: Request
) -> tuple[InstanceMappingView, ...]:
    payload = await _client(request).list_source_bindings(
        target_id, auth_context=request.state.auth_context
    )
    return tuple(_safe_source_binding(item) for item in payload)


@router.post(
    "/targets/{target_id}/source-bindings",
    response_model=InstanceMappingView,
    status_code=201,
)
async def create_source_binding(
    target_id: UUID,
    body: SourceBindingCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> InstanceMappingView:
    payload = await _client(request).create_source_binding(
        target_id,
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _safe_source_binding(payload, response)


@router.patch(
    "/targets/{target_id}/source-bindings/{binding_id}",
    response_model=InstanceMappingView,
)
async def patch_source_binding(
    target_id: UUID,
    binding_id: UUID,
    body: SourceBindingPatch,
    request: Request,
    response: Response,
    if_match: IfMatch,
) -> InstanceMappingView:
    payload = await _client(request).patch_source_binding(
        target_id,
        binding_id,
        body.model_dump(mode="json", exclude_unset=True),
        if_match=if_match,
        auth_context=request.state.auth_context,
    )
    return _safe_source_binding(payload, response)


@router.delete(
    "/targets/{target_id}/source-bindings/{binding_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_source_binding(
    target_id: UUID,
    binding_id: UUID,
    request: Request,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> Response:
    await _client(request).delete_source_binding(
        target_id,
        binding_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/targets/{target_id}/source-bindings/{binding_id}/{command}",
    response_model=InstanceMappingView,
)
async def command_source_binding(
    target_id: UUID,
    binding_id: UUID,
    command: Literal["enable", "disable"],
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> InstanceMappingView:
    payload = await _client(request).command_source_binding(
        target_id,
        binding_id,
        command,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _safe_source_binding(payload, response)


@router.post("/policies", response_model=PolicyDetail, status_code=201)
async def create_policy(
    body: PolicyCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> PolicyDetail:
    payload = await _client(request).create_policy(
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(PolicyDetail, payload, response)


@router.get("/policies", response_model=PolicyPage)
async def list_policies(
    request: Request,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> PolicyPage:
    payload = await _client(request).list_policies(
        status=resource_status,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return PolicyPage.model_validate(payload)


@router.get("/policies/{policy_id}", response_model=PolicyDetail)
async def get_policy(
    policy_id: UUID, request: Request, response: Response
) -> PolicyDetail:
    payload = await _client(request).get_policy(
        policy_id, auth_context=request.state.auth_context
    )
    return _validated(PolicyDetail, payload, response)


@router.post("/policies/{policy_id}/{command}", response_model=PolicyDetail)
async def command_policy(
    policy_id: UUID,
    command: Literal["activate", "retire"],
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> PolicyDetail:
    payload = await _client(request).command_policy(
        policy_id,
        command,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(PolicyDetail, payload, response)


@router.get(
    "/inspection-check-catalog",
    response_model=InspectionCheckCatalogView,
)
async def get_inspection_check_catalog(
    request: Request,
) -> InspectionCheckCatalogView:
    payload = await _client(request).get_inspection_check_catalog(
        auth_context=request.state.auth_context,
    )
    return _validated(InspectionCheckCatalogView, payload)


@router.post(
    "/inspection-plans",
    response_model=InspectionPlanDetail,
    status_code=201,
)
async def create_inspection_plan(
    body: InspectionPlanCreate,
    request: Request,
    response: Response,
    idempotency_key: IdempotencyKey,
) -> InspectionPlanDetail:
    payload = await _client(request).create_inspection_plan(
        body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(InspectionPlanDetail, payload, response)


@router.get("/inspection-plans", response_model=InspectionPlanPage)
async def list_inspection_plans(
    request: Request,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> InspectionPlanPage:
    payload = await _client(request).list_inspection_plans(
        status=resource_status,
        cursor=cursor,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    return InspectionPlanPage.model_validate(payload)


@router.get(
    "/inspection-plans/{plan_id}", response_model=InspectionPlanDetail
)
async def get_inspection_plan(
    plan_id: UUID, request: Request, response: Response
) -> InspectionPlanDetail:
    payload = await _client(request).get_inspection_plan(
        plan_id, auth_context=request.state.auth_context
    )
    return _validated(InspectionPlanDetail, payload, response)


@router.patch(
    "/inspection-plans/{plan_id}", response_model=InspectionPlanDetail
)
async def patch_inspection_plan(
    plan_id: UUID,
    body: InspectionPlanPatch,
    request: Request,
    response: Response,
    if_match: IfMatch,
) -> InspectionPlanDetail:
    payload = await _client(request).patch_inspection_plan(
        plan_id,
        body.model_dump(mode="json", exclude_unset=True),
        if_match=if_match,
        auth_context=request.state.auth_context,
    )
    return _validated(InspectionPlanDetail, payload, response)


@router.delete(
    "/inspection-plans/{plan_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_inspection_plan(
    plan_id: UUID,
    request: Request,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> Response:
    await _client(request).delete_inspection_plan(
        plan_id,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _inspection_plan_command(
    *,
    plan_id: UUID,
    command: str,
    request: Request,
    response: Response,
    if_match: str,
    idempotency_key: str,
) -> InspectionPlanDetail:
    payload = await _client(request).command_inspection_plan(
        plan_id,
        command,
        if_match=if_match,
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _validated(InspectionPlanDetail, payload, response)


@router.post(
    "/inspection-plans/{plan_id}/activate",
    response_model=InspectionPlanDetail,
)
async def activate_inspection_plan(
    plan_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> InspectionPlanDetail:
    return await _inspection_plan_command(
        plan_id=plan_id,
        command="activate",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )


@router.post(
    "/inspection-plans/{plan_id}/pause",
    response_model=InspectionPlanDetail,
)
async def pause_inspection_plan(
    plan_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> InspectionPlanDetail:
    return await _inspection_plan_command(
        plan_id=plan_id,
        command="pause",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )


@router.post(
    "/inspection-plans/{plan_id}/disable",
    response_model=InspectionPlanDetail,
)
async def disable_inspection_plan(
    plan_id: UUID,
    request: Request,
    response: Response,
    if_match: IfMatch,
    idempotency_key: IdempotencyKey,
) -> InspectionPlanDetail:
    return await _inspection_plan_command(
        plan_id=plan_id,
        command="disable",
        request=request,
        response=response,
        if_match=if_match,
        idempotency_key=idempotency_key,
    )

@router.post("/diagnostic-sources/{source_id}/exadata-discoveries", response_model=ExadataDiscovery)
async def discover_exadata(source_id: UUID, request: Request, body: ExadataDiscoveryRequest = ExadataDiscoveryRequest()):
    return await _client(request).discover_exadata(source_id, payload=body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.post("/business-systems/{system_id}/exadata/{resource_id}/sources/{source_id}/view", response_model=ExadataView)
async def get_exadata_view(system_id: UUID, resource_id: UUID, source_id: UUID, body: ExadataQuery, request: Request):
    return await _client(request).exadata_view(system_id, resource_id, source_id,
        body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.post("/business-systems/{system_id}/exadata/{resource_id}/sources/{source_id}/diagnoses", response_model=ExadataReport)
async def diagnose_exadata(system_id: UUID, resource_id: UUID, source_id: UUID, body: ExadataQuery,
                           request: Request, idempotency_key: IdempotencyKey):
    return await _client(request).diagnose_exadata(system_id, resource_id, source_id,
        body.model_dump(mode="json"), idempotency_key=idempotency_key, auth_context=request.state.auth_context)


@router.post("/business-systems/{system_id}/exadata/{resource_id}/sources/{source_id}/baselines", response_model=ExadataBaseline)
async def get_exadata_baseline(system_id: UUID, resource_id: UUID, source_id: UUID, body: ExadataBaselineQuery, request: Request):
    return await _client(request).exadata_baseline(system_id, resource_id, source_id,
        body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.get("/business-systems/{system_id}/exadata/{resource_id}/sources/{source_id}/reports/{report_id}", response_model=ExadataReport)
async def get_exadata_report(system_id: UUID, resource_id: UUID, source_id: UUID, report_id: UUID, request: Request):
    return await _client(request).get_exadata_report(system_id, resource_id, source_id, report_id,
        auth_context=request.state.auth_context)
