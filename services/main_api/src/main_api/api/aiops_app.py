"""AIOps App 的成员、私有 Agent、连续对话和报告模板 BFF。"""

import json
from datetime import datetime
from typing import Annotated, Any, Literal, cast
from urllib.parse import unquote
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from main_api.api.aiops_events import stream_aiops_event_pages
from main_api.api.knowledge_parse_models import validate_parse_models
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from main_api.application import (
    AccessControlService,
    UserAuthService,
    authorize_app_request,
    require_app_api_agent,
)
from platform_core.authorization import can_read_agent, filter_readable_agents
from platform_clients.aiops import AIOpsManagementClient
from platform_core.contracts import (
    PUBLIC_API_V1,
    PrincipalKind,
)
from platform_core.contracts.aiops import (
    ClarificationResponseV1,
    ConversationUploadReceipt,
    ConversationStarterSelection,
    ConversationStarterCatalogView,
    ConversationSummary,
    InputContent,
    ReportArtifactView,
    ReportWindow,
    TargetFactConfirmCommand,
    TargetFactView,
    TurnReceipt,
    TurnSummary,
    TurnView,
    TrustedContextHint,
    WorkloadDiffRequest,
)
from platform_core.contracts.aiops.workload import PGBADGER_MAX_UPLOAD_BYTES
from platform_core.contracts.aiops.knowledge_base import KnowledgeBaseList, KnowledgeBaseView, KnowledgeBaseWrite, parse_delete_version
from platform_core.contracts.aiops.knowledge_search import (
    KNOWLEDGE_MANAGEMENT_SEARCH_SCOPE,
    KnowledgeManagementSearchRequest,
    KnowledgeManagementSearchResponse,
    KnowledgeSearchResponse,
)
from platform_core.contracts.aiops.knowledge import KnowledgeReuseFeedback
from platform_core.contracts.aiops.case_collection import CaseCollectionModels
from platform_core.contracts.aiops.output_jobs import (
    OutputJobList, OutputJobReceipt, OutputJobRetry, OutputJobStatus, OutputJobType,
)
from platform_core.contracts.aiops.conversation import SqlDiagnosisSelection


router = APIRouter(
    prefix=f"{PUBLIC_API_V1}/apps/aiops",
    tags=["AIOps App"],
)
AIOPS_PORTAL_DOMAIN_NAME = "aiops_portal"
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key")]


def _expected_row_version(if_match: str | None) -> int:
    if if_match is None:
        raise HTTPException(
            428,
            {"code": "PRECONDITION_REQUIRED", "message": "该操作必须提供 If-Match"},
        )
    normalized = if_match.strip()
    if not normalized.startswith('"rv-') or not normalized.endswith('"'):
        raise HTTPException(
            422,
            {"code": "AIOPS_AGENT_ETAG_INVALID", "message": 'If-Match 必须使用 "rv-N" 格式'},
        )
    try:
        return int(normalized[4:-1])
    except ValueError as exc:
        raise HTTPException(
            422,
            {"code": "AIOPS_AGENT_ETAG_INVALID", "message": 'If-Match 必须使用 "rv-N" 格式'},
        ) from exc


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AIOpsLoginPayload(_Payload):
    user_id: str = Field(min_length=1, max_length=256)
    password: str = Field(min_length=1, max_length=256)


class AIOpsAccessView(BaseModel):
    app_id: str
    domain_id: int
    domain_name: str | None
    user_id: str
    roles: tuple[str, ...]
    permissions: list[str]


class AIOpsPasswordChangePayload(_Payload):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=12, max_length=256)

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, value: str) -> str:
        if not (
            any(char.islower() for char in value)
            and any(char.isupper() for char in value)
            and any(char.isdigit() for char in value)
            and any(not char.isalnum() for char in value)
        ):
            raise ValueError("新密码必须同时包含大小写字母、数字和特殊字符")
        return value


class OperationsKnowledgeReviewPayload(_Payload):
    expected_row_version: int = Field(ge=1)
    comment: str | None = Field(default=None, max_length=2000)


class OperationsKnowledgeApprovePayload(OperationsKnowledgeReviewPayload):
    parse_strategy: Literal["TEXT", "AUTO", "VISUAL"]


class OperationsDiagnosisCaseDraftPayload(_Payload):
    expected_asset_row_version: int = Field(ge=1)
    base_version_id: UUID
    display_name: str = Field(min_length=1, max_length=256)
    profile: dict[str, Any]


class DiagnosisClosurePayload(_Payload):
    included_turn_ids: tuple[UUID, ...] = Field(min_length=1, max_length=200)
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    display_name: str = Field(min_length=1, max_length=256)
    symptoms: tuple[str, ...] = Field(min_length=1, max_length=64)
    root_cause_summary: str = Field(min_length=1, max_length=4000)
    actions: tuple[str, ...] = Field(default=(), max_length=16)
    action_evidence_ids: tuple[UUID, ...] = Field(default=(), max_length=64)
    verification_result: Literal[
        "NOT_VERIFIED", "RESOLVED", "IMPROVED", "NOT_ACHIEVED",
        "ADVERSE", "INCONCLUSIVE",
    ] = "NOT_VERIFIED"
    before_evidence_ids: tuple[UUID, ...] = Field(default=(), max_length=64)
    after_evidence_ids: tuple[UUID, ...] = Field(default=(), max_length=64)
    applicability: tuple[str, ...] = Field(default=(), max_length=32)
    contraindications: tuple[str, ...] = Field(default=(), max_length=32)





class OperationsKnowledgeBaseStatusPayload(_Payload):
    expected_row_version: int = Field(ge=1)


class OperationsKnowledgeTagPayload(_Payload):
    category: Literal["RESOURCE_CATEGORY", "TECHNOLOGY_STACK", "VENDOR"]
    display_name: str = Field(min_length=1, max_length=128)
    description: str | None = Field(default=None, max_length=1000)
    sort_order: int = Field(default=0, ge=0, le=1_000_000)
    expected_row_version: int | None = Field(default=None, ge=1)


class OperationsKnowledgeTagStatusPayload(_Payload):
    expected_row_version: int = Field(ge=1)


class OperationsKnowledgeSearchPayload(_Payload):
    agent_id: UUID
    target_id: UUID | None = None
    knowledge_base_ids: tuple[UUID, ...] = Field(default=(), max_length=32)
    query: str = Field(min_length=1, max_length=4000)
    purpose: Literal["DIAGNOSE", "EXPLAIN", "PLAN", "CHANGE", "VERIFY"] = "DIAGNOSE"
    problem_class: str | None = Field(default=None, max_length=128)
    components: tuple[str, ...] = Field(default=(), max_length=16)
    error_codes: tuple[str, ...] = Field(default=(), max_length=16)
    signal_names: tuple[str, ...] = Field(default=(), max_length=16)
    database_type: str | None = Field(default=None, max_length=32)
    database_major_version: str | None = Field(default=None, max_length=32)
    topology: str | None = Field(default=None, max_length=64)
    tag_ids: tuple[str, ...] = Field(default=(), max_length=64)
    source_kinds: tuple[Literal["MANUAL", "DIAGNOSIS_CASE"], ...] = (
        "MANUAL", "DIAGNOSIS_CASE"
    )
    max_results: int = Field(default=8, ge=1, le=20)
    max_security_level: int = Field(default=3, ge=1, le=5)


class AIOpsControlledDynamicParameterRule(_Payload):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    allowed_values: tuple[str, ...] = Field(min_length=1, max_length=32)


class AIOpsControlledActionObjectScopes(_Payload):
    schemas: tuple[str, ...] = ()
    exclude_system_objects: bool = True
    dynamic_parameters: tuple[AIOpsControlledDynamicParameterRule, ...] = ()
    resource_manager_plans: tuple[str, ...] = ()
    privilege_grantees: tuple[str, ...] = ()
    system_privileges: tuple[str, ...] = ()
    object_privileges: tuple[str, ...] = ()


class AIOpsResourceControlledActionExecution(_Payload):
    resource_id: UUID
    enabled: bool = False
    allowed_action_ids: tuple[str, ...] = ()
    object_scopes: AIOpsControlledActionObjectScopes = Field(
        default_factory=AIOpsControlledActionObjectScopes
    )
    max_daily_executions: int | None = Field(default=None, ge=1, le=10000)

    @model_validator(mode="after")
    def validate_selection(self):
        if self.enabled != bool(self.allowed_action_ids):
            raise ValueError("启用受控动作时必须明确选择至少一个动作")
        if len(set(self.allowed_action_ids)) != len(self.allowed_action_ids):
            raise ValueError("受控动作不能重复")
        return self


class AIOpsAgentCreatePayload(_Payload):
    readonly_database_enabled: bool = False
    allow_agent_execution: bool = False
    alert_cooldown_seconds: int | None = Field(default=None, ge=0, le=86400)
    display_name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=1000)
    allowed_business_system_ids: tuple[UUID, ...] = Field(
        min_length=1, max_length=32
    )
    capabilities: tuple[str, ...] = Field(min_length=1, max_length=8)
    knowledge_policy: dict[str, Any] = Field(default_factory=dict)
    controlled_action_execution: tuple[
        AIOpsResourceControlledActionExecution, ...
    ] = ()
    auto_alert_enabled: bool = True
    auto_observe_min_severity: Literal[
        "INFO", "WARNING", "HIGH", "CRITICAL"
    ] = "CRITICAL"
    auto_observe_min_target_level: int = Field(default=1, ge=1, le=5)
    alert_cooldown_minutes: int = Field(default=15, ge=0, le=1440)
    models: dict[str, UUID] = Field(default_factory=dict)
    image_capabilities: dict[str, Any] = Field(default_factory=dict)
    instruction: str | None = Field(default=None, max_length=32000)
    config: dict[str, Any] = Field(default_factory=dict)
    status: Literal["DRAFT", "ACTIVE"] = "DRAFT"


class AIOpsAgentUpdatePayload(_Payload):
    readonly_database_enabled: bool | None = None
    allow_agent_execution: bool | None = None
    alert_cooldown_seconds: int | None = Field(default=None, ge=0, le=86400)
    expected_row_version: int = Field(ge=1)
    display_name: str | None = Field(default=None, min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=1000)
    allowed_business_system_ids: tuple[UUID, ...] | None = Field(
        default=None, min_length=1, max_length=32
    )
    capabilities: tuple[str, ...] | None = Field(
        default=None, min_length=1, max_length=8
    )
    knowledge_policy: dict[str, Any] | None = None
    controlled_action_execution: tuple[
        AIOpsResourceControlledActionExecution, ...
    ] | None = None
    auto_alert_enabled: bool | None = None
    auto_observe_min_severity: Literal[
        "INFO", "WARNING", "HIGH", "CRITICAL"
    ] | None = None
    auto_observe_min_target_level: int | None = Field(
        default=None, ge=1, le=5
    )
    alert_cooldown_minutes: int | None = Field(default=None, ge=0, le=1440)
    models: dict[str, UUID] | None = None
    image_capabilities: dict[str, Any] | None = None
    instruction: str | None = Field(default=None, max_length=32000)
    config: dict[str, Any] | None = None
    status: Literal["DRAFT", "ACTIVE", "DISABLED", "ARCHIVED"] | None = None


class ConversationStartPayload(_Payload):
    agent_id: UUID
    context_hint: TrustedContextHint | None = None
    content: list[InputContent] = Field(default_factory=list, max_length=16)
    starter: ConversationStarterSelection | None = None
    sql_diagnosis: SqlDiagnosisSelection | None = None
    title: str | None = Field(default=None, min_length=1, max_length=256)
    source_situation_id: UUID | None = None
    source_run_id: UUID | None = None

    @model_validator(mode="after")
    def validate_source(self) -> "ConversationStartPayload":
        if self.source_situation_id is not None and self.source_run_id is not None:
            raise ValueError("会话来源只能选择 Situation 或 Run 其中之一")
        if not self.content and self.starter is None:
            raise ValueError("会话必须包含内容或功能入口选择")
        return self


class AIOpsConversationTurnPayload(_Payload):
    content: list[InputContent] = Field(default_factory=list, max_length=16)
    source_run_id: UUID | None = None
    starter: ConversationStarterSelection | None = None
    sql_diagnosis: SqlDiagnosisSelection | None = None

    @model_validator(mode="after")
    def validate_input(self) -> "AIOpsConversationTurnPayload":
        if not self.content and self.starter is None:
            raise ValueError("Turn 必须包含内容或功能入口选择")
        return self


from platform_core.contracts.aiops.daily_report import DailyReportLayout
from platform_core.contracts.aiops.public import ReportPresentation


class InspectionTemplateCreatePayload(_Payload):
    daily_report_layout: DailyReportLayout | None = None
    display_name: str = Field(min_length=1, max_length=256)
    selected_check_ids: tuple[str, ...] = Field(min_length=1)


class InspectionTemplateDraftPayload(InspectionTemplateCreatePayload):
    expected_row_version: int = Field(ge=1)


class InspectionTemplateRevisionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_row_version: int = Field(ge=1)


class SessionReportTemplateCreatePayload(_Payload):
    display_name: str = Field(min_length=1, max_length=256)
    definition: dict[str, Any]


class SessionReportTemplateVersionPayload(_Payload):
    expected_row_version: int = Field(ge=1)
    definition: dict[str, Any]


class SessionReportTemplateUpdatePayload(_Payload):
    expected_row_version: int = Field(ge=1)
    status: Literal["ACTIVE", "INACTIVE"]


class SessionReportTemplateDefaultPayload(_Payload):
    template_ref: str = Field(min_length=1, max_length=128)


def _client(request: Request) -> AIOpsManagementClient:
    return cast(AIOpsManagementClient, request.app.state.aiops_client)


async def _require(request: Request, permission: str):
    return await authorize_app_request(
        request,
        app_id="aiops",
        permission=permission,
    )


_AIOPS_AGENT_USE_FIELDS = (
    "agent_id",
    "domain_id",
    "display_name",
    "description",
    "status",
    "agent_version_id",
    "version_no",
    "allowed_business_system_ids",
    "business_system_candidates",
    "capabilities",
    "target_candidates",
    "image_capabilities",
)
_AIOPS_PUBLIC_TARGET_CANDIDATE_FIELDS = (
    "resource_id",
    "display_name",
    "db_type",
    "importance_level",
)
_AIOPS_PUBLIC_ACTION_POLICY_FIELDS = (
    "resource_id",
    "enabled",
    "allowed_action_ids",
    "object_scopes",
    "max_daily_executions",
)


def _aiops_agent_public_view(agent: dict[str, Any]) -> dict[str, Any]:
    """把内部执行绑定投影为不包含 Target 与连接状态的业务资源视图。"""

    projected = dict(agent)
    projected["target_candidates"] = [
        {
            field: candidate[field]
            for field in _AIOPS_PUBLIC_TARGET_CANDIDATE_FIELDS
            if field in candidate
        }
        for candidate in agent.get("target_candidates") or ()
        if candidate.get("resource_id") is not None
    ]
    if "controlled_action_execution" in agent:
        projected["controlled_action_execution"] = [
            {
                field: policy[field]
                for field in _AIOPS_PUBLIC_ACTION_POLICY_FIELDS
                if field in policy
            }
            for policy in agent.get("controlled_action_execution") or ()
            if policy.get("resource_id") is not None
        ]
    return projected


def _aiops_agent_use_view(agent: dict[str, Any]) -> dict[str, Any]:
    """仅返回聊天选择和输入能力所需的 Agent 字段。"""

    public = _aiops_agent_public_view(agent)
    return {
        field: public[field]
        for field in _AIOPS_AGENT_USE_FIELDS
        if field in public
    }


@router.post("/auth/login")
async def login(payload: AIOpsLoginPayload, request: Request):
    """使用平台用户凭据进入固定的 AIOps Portal Domain。"""
    service = cast(UserAuthService, request.app.state.user_auth_service)
    return await service.login_for_domain_name(
        user_id=payload.user_id.strip(), password=payload.password,
        domain_name=AIOPS_PORTAL_DOMAIN_NAME, app_id="aiops",
    )


@router.post("/auth/password")
async def change_password(payload: AIOpsPasswordChangePayload, request: Request):
    """修改 AIOps 本地用户密码。"""
    service = cast(UserAuthService, request.app.state.user_auth_service)
    return await service.change_password(
        claims=request.state.user_token_claims,
        current_password=payload.current_password,
        new_password=payload.new_password,
    )


@router.get("/operations-knowledge/overview")
async def operations_knowledge_overview(request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).get_operations_knowledge_overview(
        auth_context=request.state.auth_context
    )


@router.post("/operations-knowledge/cases/{asset_id}/feedback", status_code=201)
async def record_operations_case_feedback(
    asset_id: UUID, payload: KnowledgeReuseFeedback, request: Request,
):
    await _require(request, "aiops:use")
    return await _client(request).record_operations_case_feedback(
        asset_id, payload=payload.model_dump(mode="json"), auth_context=request.state.auth_context,
    )

@router.get("/operations-knowledge/cases/overview")
async def operations_diagnosis_cases_overview(request: Request):
    await _require(request, "aiops:use")
    return await _client(request).get_operations_diagnosis_case_overview(
        auth_context=request.state.auth_context
    )


@router.get("/operations-knowledge/cases")
async def list_operations_diagnosis_cases(
    request: Request,
    status_filter: str | None = Query(None, alias="status"),
    limit: int = Query(100, ge=1, le=500),
):
    await _require(request, "aiops:use")
    return await _client(request).list_operations_diagnosis_cases(
        status=status_filter, limit=limit,
        auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/cases/{asset_id}")
async def get_operations_diagnosis_case(asset_id: UUID, request: Request,
    asset_version_id: UUID | None = None):
    await _require(request, "aiops:use")
    return await _client(request).get_operations_diagnosis_case(
        asset_id, auth_context=request.state.auth_context, asset_version_id=asset_version_id,
    )


@router.post("/operations-knowledge/cases/{asset_id}/versions", status_code=202)
async def create_operations_diagnosis_case_version(
    asset_id: UUID,
    payload: OperationsDiagnosisCaseDraftPayload,
    request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).create_operations_diagnosis_case_version(
        asset_id,
        payload=payload.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/knowledge-bases", response_model=KnowledgeBaseList)
async def list_operations_knowledge_bases(
    request: Request, include_archived: bool = False,
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).list_operations_knowledge_bases(
        include_archived=include_archived,
        auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/knowledge-bases", status_code=201, response_model=KnowledgeBaseView)
async def create_operations_knowledge_base(
    payload: KnowledgeBaseWrite, request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    await validate_parse_models(request, payload.parse_models)
    await validate_parse_models(request, payload.index_models)
    return await _client(request).create_operations_knowledge_base(
        payload=payload.model_dump(mode="json", exclude_unset=True),
        auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/knowledge-bases/{knowledge_base_id}:enable", response_model=KnowledgeBaseView)
async def enable_operations_knowledge_base(
    knowledge_base_id: UUID, payload: OperationsKnowledgeBaseStatusPayload, request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).set_operations_knowledge_base_status(
        knowledge_base_id, action="enable", expected_row_version=payload.expected_row_version,
        auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/knowledge-bases/{knowledge_base_id}:disable", response_model=KnowledgeBaseView)
async def disable_operations_knowledge_base(
    knowledge_base_id: UUID, payload: OperationsKnowledgeBaseStatusPayload, request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).set_operations_knowledge_base_status(
        knowledge_base_id, action="disable", expected_row_version=payload.expected_row_version,
        auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/knowledge-bases/{knowledge_base_id}", response_model=KnowledgeBaseView)
async def get_operations_knowledge_base(
    knowledge_base_id: UUID, request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).get_operations_knowledge_base(
        knowledge_base_id=knowledge_base_id,
        auth_context=request.state.auth_context,
    )


@router.put("/operations-knowledge/knowledge-bases/{knowledge_base_id}", response_model=KnowledgeBaseView)
async def update_operations_knowledge_base(
    knowledge_base_id: UUID,
    payload: KnowledgeBaseWrite,
    request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    if payload.parse_models is not None or payload.index_models is not None:
        current = await _client(request).get_operations_knowledge_base(
            knowledge_base_id=knowledge_base_id, auth_context=request.state.auth_context)
        await validate_parse_models(request, payload.parse_models, current=current.get("parse_models"))
        await validate_parse_models(request, payload.index_models, current=current.get("index_models"))
    return await _client(request).update_operations_knowledge_base(
        knowledge_base_id=knowledge_base_id,
        payload=payload.model_dump(mode="json", exclude_unset=True),
        auth_context=request.state.auth_context,
    )


@router.delete(
    "/operations-knowledge/knowledge-bases/{knowledge_base_id}",
    status_code=204,
    summary="归档运维知识库",
    responses={400: {"description": "Malformed If-Match"}, 404: {"description": "Library not found or archived"},
               412: {"description": "Library version changed"}, 428: {"description": "If-Match required"}},
)
async def delete_operations_knowledge_base(
    knowledge_base_id: UUID,
    request: Request,
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
):
    await _require(request, "aiops:knowledge_manage")
    if if_match is None:
        raise HTTPException(428, {"code": "PRECONDITION_REQUIRED", "message": "归档知识库必须提供 If-Match"})
    try:
        version = parse_delete_version(if_match)
    except ValueError as exc:
        raise HTTPException(400, {"code": "OPS_ETAG_INVALID", "message": str(exc)}) from exc
    await _client(request).delete_operations_knowledge_base(
        knowledge_base_id=knowledge_base_id,
        expected_row_version=version,
        auth_context=request.state.auth_context,
    )
    return Response(status_code=204)



@router.get("/operations-knowledge/tags")
async def list_operations_knowledge_tags(request: Request, include_disabled: bool = True):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).list_operations_knowledge_tags(
        include_disabled=include_disabled, auth_context=request.state.auth_context
    )


@router.post("/operations-knowledge/tags", status_code=201)
async def create_operations_knowledge_tag(payload: OperationsKnowledgeTagPayload, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).create_operations_knowledge_tag(
        payload.model_dump(mode="json"), auth_context=request.state.auth_context
    )


@router.put("/operations-knowledge/tags/{tag_id}")
async def update_operations_knowledge_tag(tag_id: UUID, payload: OperationsKnowledgeTagPayload, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).update_operations_knowledge_tag(
        tag_id, payload.model_dump(mode="json"), auth_context=request.state.auth_context
    )


@router.post("/operations-knowledge/tags/{tag_id}:enable")
async def enable_operations_knowledge_tag(tag_id: UUID, payload: OperationsKnowledgeTagStatusPayload, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).set_operations_knowledge_tag_status(
        tag_id, action="enable", expected_row_version=payload.expected_row_version,
        auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/tags/{tag_id}:disable")
async def disable_operations_knowledge_tag(tag_id: UUID, payload: OperationsKnowledgeTagStatusPayload, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).set_operations_knowledge_tag_status(
        tag_id, action="disable", expected_row_version=payload.expected_row_version,
        auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/assets")
async def list_operations_knowledge_assets(
    request: Request,
    asset_kind: str | None = None,
    status_filter: str | None = Query(None, alias="status"),
    knowledge_base_id: UUID | None = None,
    limit: int = Query(100, ge=1, le=500),
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).list_operations_knowledge_assets(
        asset_kind=asset_kind, status=status_filter, limit=limit,
        knowledge_base_id=knowledge_base_id,
        auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/assets/{asset_id}")
async def get_operations_knowledge_asset(asset_id: UUID, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).get_operations_knowledge_asset(
        asset_id, auth_context=request.state.auth_context
    )


@router.delete(
    "/operations-knowledge/assets/{asset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_operations_knowledge_asset(
    asset_id: UUID,
    request: Request,
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    purge_source_objects: bool = False,
):
    await _require(request, "aiops:knowledge_manage")
    await _client(request).delete_operations_knowledge_asset(
        asset_id,
        expected_row_version=_expected_row_version(if_match),
        purge_source_objects=purge_source_objects,
        auth_context=request.state.auth_context,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/operations-knowledge/versions/{asset_version_id}")
async def get_operations_knowledge_version(asset_version_id: UUID, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).get_operations_knowledge_version(
        asset_version_id, auth_context=request.state.auth_context
    )


@router.get("/operations-knowledge/versions/{asset_version_id}/preview")
async def preview_operations_knowledge_version(asset_version_id: UUID, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).preview_operations_knowledge_version(
        asset_version_id, auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/versions/{asset_version_id}/source")
async def download_operations_knowledge_source(asset_version_id: UUID, request: Request, document_version_id: UUID | None = None):
    await _require(request, "aiops:knowledge_manage")
    result = await _client(request).download_operations_knowledge_source(
        asset_version_id, auth_context=request.state.auth_context, document_version_id=document_version_id
    )
    return Response(
        content=result.body,
        media_type=result.media_type,
        headers=result.headers,
    )


@router.post("/operations-knowledge/uploads", status_code=status.HTTP_202_ACCEPTED)
async def upload_operations_knowledge(
    request: Request,
    idempotency_key: str = Header(alias="Idempotency-Key"),
):
    """转发包含一个或多个独立文件的 multipart；每个文件登记为一份资料。"""
    await _require(request, "aiops:knowledge_manage")
    content_type = request.headers.get("Content-Type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            {"code": "UNSUPPORTED_MEDIA_TYPE", "message": "运维资料上传只接受 multipart/form-data"},
        )
    if not idempotency_key.strip():
        raise HTTPException(
            status.HTTP_428_PRECONDITION_REQUIRED,
            {"code": "IDEMPOTENCY_KEY_REQUIRED", "message": "缺少 Idempotency-Key Header"},
        )
    return await _client(request).upload_operations_knowledge(
        content_type=content_type,
        body=request.stream(),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )


@router.post(
    "/operations-knowledge/assets/{asset_id}/versions",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_operations_manual_version(asset_id: UUID, request: Request):
    """给既有手册资产登记新版本，发布前保留上一版本继续检索。"""
    await _require(request, "aiops:knowledge_manage")
    required = {
        "file_name": request.headers.get("X-File-Name", "").strip(),
        "metadata": request.headers.get("X-Upload-Metadata", "").strip(),
        "sha256": request.headers.get("X-Content-SHA256", "").strip(),
        "idempotency": request.headers.get("Idempotency-Key", "").strip(),
        "row_version": request.headers.get(
            "X-Expected-Asset-Row-Version", ""
        ).strip(),
    }
    if not all(required.values()):
        raise HTTPException(
            status.HTTP_428_PRECONDITION_REQUIRED,
            {"code": "AIOPS_KNOWLEDGE_UPLOAD_HEADERS_REQUIRED", "message": "缺少手册版本上传头"},
        )
    try:
        expected_row_version = int(required["row_version"])
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            {"code": "AIOPS_KNOWLEDGE_VERSION_CONFLICT", "message": "资产版本号无效"},
        ) from exc
    metadata = json.loads(unquote(required["metadata"]))
    return await _client(request).upload_operations_manual_version(
        asset_id=asset_id,
        expected_asset_row_version=expected_row_version,
        file_name=unquote(required["file_name"]),
        media_type=request.headers.get("Content-Type", "application/octet-stream"),
        body=request.stream(),
        metadata=metadata,
        content_sha256=required["sha256"],
        idempotency_key=required["idempotency"],
        auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/reports/{report_id}:extract-case", status_code=202, response_model=OutputJobReceipt)
async def extract_operations_diagnosis_case(report_id: UUID, request: Request,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None):
    await _require(request, "aiops:knowledge_manage")
    idempotency_key = (idempotency_key or request.headers.get("Idempotency-Key", "")).strip()
    if not idempotency_key:
        raise HTTPException(428, {"code": "IDEMPOTENCY_KEY_REQUIRED",
            "message": "缺少 Idempotency-Key Header"})
    return await _client(request).extract_operations_diagnosis_case(
        report_id, auth_context=request.state.auth_context, idempotency_key=idempotency_key
    )


@router.get("/operations-knowledge/conversations/{conversation_id}/case-candidate")
async def get_conversation_case_candidate(
    conversation_id: UUID, request: Request,
    turn_ids: list[UUID] | None = Query(default=None, max_length=200),
):
    await _conversation_with_access(request, conversation_id)
    return await _client(request).get_conversation_case_candidate(
        conversation_id, auth_context=request.state.auth_context, turn_ids=turn_ids,
    )


@router.post(
    "/operations-knowledge/conversations/{conversation_id}:close-diagnosis",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=OutputJobReceipt,
)
async def close_conversation_diagnosis(
    conversation_id: UUID,
    payload: DiagnosisClosurePayload,
    request: Request,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
):
    await _conversation_with_access(request, conversation_id)
    idempotency_key = (idempotency_key or request.headers.get("Idempotency-Key", "")).strip()
    if not idempotency_key:
        raise HTTPException(428, {"code": "IDEMPOTENCY_KEY_REQUIRED",
            "message": "缺少 Idempotency-Key Header"})
    return await _client(request).close_conversation_diagnosis(
        conversation_id,
        payload=payload.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )


@router.get("/operations-knowledge/reports/{report_id}/case-eligibility")
async def get_operations_diagnosis_case_eligibility(report_id: UUID, request: Request):
    await _require(request, "aiops:use")
    return await _client(request).get_operations_diagnosis_case_eligibility(
        report_id, auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/versions/{asset_version_id}:reconcile")
async def reconcile_operations_knowledge_version(asset_version_id: UUID, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).reconcile_operations_knowledge_version(
        asset_version_id, auth_context=request.state.auth_context
    )


async def _review_operations_knowledge(
    *, asset_version_id: UUID, decision: str,
    payload: OperationsKnowledgeReviewPayload, request: Request,
):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).review_operations_knowledge_version(
        asset_version_id, decision=decision,
        expected_row_version=payload.expected_row_version,
        comment=payload.comment,
        **({"parse_strategy": payload.parse_strategy} if isinstance(payload, OperationsKnowledgeApprovePayload) else {}),
        auth_context=request.state.auth_context,
    )


@router.post("/operations-knowledge/versions/{asset_version_id}:publish")
async def publish_operations_knowledge_version(asset_version_id: UUID, payload: OperationsKnowledgeReviewPayload, request: Request):
    return await _review_operations_knowledge(asset_version_id=asset_version_id, decision="publish", payload=payload, request=request)


@router.post("/operations-knowledge/versions/{asset_version_id}:submit-review")
async def submit_operations_diagnosis_case_review(asset_version_id: UUID, payload: OperationsKnowledgeReviewPayload, request: Request):
    return await _review_operations_knowledge(asset_version_id=asset_version_id, decision="submit-review", payload=payload, request=request)


@router.post("/operations-knowledge/versions/{asset_version_id}:approve")
async def approve_operations_knowledge_version(asset_version_id: UUID, payload: OperationsKnowledgeApprovePayload, request: Request):
    return await _review_operations_knowledge(asset_version_id=asset_version_id, decision="approve", payload=payload, request=request)


@router.post("/operations-knowledge/versions/{asset_version_id}:reject")
async def reject_operations_knowledge_version(asset_version_id: UUID, payload: OperationsKnowledgeReviewPayload, request: Request):
    return await _review_operations_knowledge(asset_version_id=asset_version_id, decision="reject", payload=payload, request=request)


@router.post("/operations-knowledge/versions/{asset_version_id}:retire")
async def retire_operations_knowledge_version(asset_version_id: UUID, payload: OperationsKnowledgeReviewPayload, request: Request):
    return await _review_operations_knowledge(asset_version_id=asset_version_id, decision="retire", payload=payload, request=request)


@router.post("/operations-knowledge/versions/{asset_version_id}:retry")
async def retry_operations_knowledge_version(asset_version_id: UUID, payload: OperationsKnowledgeReviewPayload, request: Request):
    return await _review_operations_knowledge(asset_version_id=asset_version_id, decision="retry", payload=payload, request=request)


@router.get("/operations-knowledge/reviews")
async def list_operations_knowledge_reviews(request: Request, limit: int = Query(100, ge=1, le=500)):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).list_operations_knowledge_reviews(
        limit=limit, auth_context=request.state.auth_context
    )


@router.post("/operations-knowledge/search", response_model=KnowledgeManagementSearchResponse)
async def search_managed_operations_knowledge(payload: KnowledgeManagementSearchRequest, request: Request, response: Response):
    context = request.state.auth_context
    if context.principal_kind != PrincipalKind.PORTAL:
        raise HTTPException(403, {"code": "APP_PRINCIPAL_UNSUPPORTED", "message": "资料检索仅供知识管理人员使用"})
    await _require(request, KNOWLEDGE_MANAGEMENT_SEARCH_SCOPE)
    result = await _client(request).search_managed_operations_knowledge(
        payload.model_dump(mode="json"),
        auth_context=context.model_copy(update={"app_id": "aiops", "scopes": (KNOWLEDGE_MANAGEMENT_SEARCH_SCOPE,)}),
    )
    response.headers["Cache-Control"] = "no-store"
    return result


@router.post("/operations-knowledge/search-preview", response_model=KnowledgeSearchResponse)
async def preview_operations_knowledge_search(payload: OperationsKnowledgeSearchPayload, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).search_operations_knowledge(
        payload.model_dump(mode="json"), auth_context=request.state.auth_context
    )


@router.get("/access", response_model=AIOpsAccessView)
async def get_access(request: Request):
    _, _, snapshot = await authorize_app_request(
        request, app_id="aiops", permission="aiops:use"
    )
    service = cast(AccessControlService, request.app.state.access_control_service)
    return {
        "app_id": snapshot.app_id,
        "domain_id": snapshot.domain_id,
        "domain_name": await service.domain_name(domain_id=snapshot.domain_id),
        "user_id": snapshot.user_id,
        "roles": snapshot.roles,
        "permissions": sorted(snapshot.permissions),
    }


@router.get("/agents")
async def list_agents(request: Request, target_id: UUID | None = None):
    domain_id, _, snapshot = await _require(request, "aiops:use")
    agents = await _client(request).list_private_agents(
        auth_context=request.state.auth_context,
        **({"target_id": target_id} if target_id is not None else {}),
    )
    visible = filter_readable_agents(
        app_id="aiops",
        domain_id=domain_id,
        principal_kind=request.state.auth_context.principal_kind,
        permissions=snapshot.permissions,
        authorized_agent_ids=request.state.auth_context.authorized_agent_ids,
        agents=agents,
    )
    if (
        request.state.auth_context.principal_kind != PrincipalKind.APP_API_CLIENT
        and "aiops:agent_manage" in snapshot.permissions
    ):
        return [_aiops_agent_public_view(dict(item)) for item in visible]
    return [_aiops_agent_use_view(dict(item)) for item in visible]


@router.get("/action-catalog/{resource_id}")
async def action_catalog(resource_id: UUID, request: Request):
    await _require(request, "aiops:agent_manage")
    return await _client(request).get_private_action_catalog(
        resource_id, auth_context=request.state.auth_context
    )


@router.get("/agents/boundary-resources")
async def agent_boundary_resources(
    request: Request,
    business_system_ids: list[UUID] = Query(default=[], max_length=32),
):
    await _require(request, "aiops:agent_manage")
    return await _client(request).agent_boundary_resources(
        business_system_ids, auth_context=request.state.auth_context,
    )


@router.post("/agents", status_code=status.HTTP_201_CREATED)
async def create_agent(payload: AIOpsAgentCreatePayload, request: Request):
    await _require(request, "aiops:agent_manage")
    agent = await _client(request).create_private_agent(
        payload.model_dump(mode="json"), auth_context=request.state.auth_context
    )
    return _aiops_agent_public_view(agent)


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: UUID, request: Request):
    domain_id, _, snapshot = await _require(request, "aiops:use")
    require_app_api_agent(request, agent_id)
    agent = await _client(request).get_private_agent(
        agent_id, auth_context=request.state.auth_context
    )
    if not can_read_agent(
        app_id="aiops",
        domain_id=domain_id,
        principal_kind=request.state.auth_context.principal_kind,
        permissions=snapshot.permissions,
        authorized_agent_ids=request.state.auth_context.authorized_agent_ids,
        agent=agent,
    ):
        raise HTTPException(404, {"code": "AGENT_NOT_FOUND"})
    if (
        request.state.auth_context.principal_kind != PrincipalKind.APP_API_CLIENT
        and "aiops:agent_manage" in snapshot.permissions
    ):
        return _aiops_agent_public_view(agent)
    return _aiops_agent_use_view(agent)


@router.patch("/agents/{agent_id}")
async def update_agent(
    agent_id: UUID, payload: AIOpsAgentUpdatePayload, request: Request
):
    await _require(request, "aiops:agent_manage")
    agent = await _client(request).update_private_agent(
        agent_id,
        payload.model_dump(mode="json", exclude_unset=True),
        auth_context=request.state.auth_context,
    )
    return _aiops_agent_public_view(agent)


@router.delete("/agents/{agent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_agent(
    agent_id: UUID,
    request: Request,
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> Response:
    await _require(request, "aiops:agent_manage")
    await _client(request).delete_private_agent(
        agent_id,
        expected_row_version=_expected_row_version(if_match),
        auth_context=request.state.auth_context,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/conversation-uploads",
    status_code=status.HTTP_201_CREATED,
    response_model=ConversationUploadReceipt,
)
async def upload_conversation_input(request: Request):
    """把浏览器原始文件流转发给 AIOps，不在 Main API 落盘。"""
    await _require(request, "aiops:use")
    file_name = unquote(request.headers.get("X-File-Name", "").strip())
    media_type = request.headers.get("Content-Type", "").strip()
    if not file_name or not media_type:
        raise HTTPException(
            422,
            {
                "code": "AIOPS_UPLOAD_METADATA_REQUIRED",
                "message": "上传必须提供 X-File-Name 和 Content-Type",
            },
        )
    return await _client(request).upload_conversation_input(
        file_name=file_name,
        media_type=media_type,
        body=request.stream(),
        auth_context=request.state.auth_context,
    )


def _workload_report_view(payload: dict[str, Any]) -> ReportArtifactView:
    view = ReportArtifactView.model_validate(payload)
    return view.model_copy(
        update={
            "download_url": (
                f"{PUBLIC_API_V1}/apps/aiops/artifacts/"
                f"{view.artifact_id}/content"
            )
        }
    )


async def _bounded_pgbadger_body(request: Request) -> bytes:
    declared = request.headers.get("content-length")
    if declared:
        try:
            declared_size = int(declared)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="pgBadger上传Content-Length无效",
            ) from exc
        if declared_size < 0:
            raise HTTPException(400, "pgBadger上传Content-Length无效")
        if declared_size > PGBADGER_MAX_UPLOAD_BYTES:
            raise HTTPException(413, "pgBadger上传文件超过20MiB")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > PGBADGER_MAX_UPLOAD_BYTES:
            raise HTTPException(413, "pgBadger上传文件超过20MiB")
    return bytes(body)


@router.post(
    "/reports/workload",
    response_model=ReportArtifactView,
    status_code=status.HTTP_201_CREATED,
)
async def create_workload_report(
    payload: ReportWindow,
    request: Request,
    idempotency_key: IdempotencyKey,
) -> ReportArtifactView:
    await _require(request, "aiops:use")
    result = await _client(request).create_workload_report(
        payload.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _workload_report_view(result)


@router.post(
    "/reports/workload-diff",
    response_model=ReportArtifactView,
    status_code=status.HTTP_201_CREATED,
)
async def create_workload_diff_report(
    payload: WorkloadDiffRequest,
    request: Request,
    idempotency_key: IdempotencyKey,
) -> ReportArtifactView:
    await _require(request, "aiops:use")
    result = await _client(request).create_workload_diff_report(
        payload.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _workload_report_view(result)


@router.post(
    "/reports/activity",
    response_model=ReportArtifactView,
    status_code=status.HTTP_201_CREATED,
)
async def create_activity_report(
    payload: ReportWindow,
    request: Request,
    idempotency_key: IdempotencyKey,
) -> ReportArtifactView:
    await _require(request, "aiops:use")
    result = await _client(request).create_activity_report(
        payload.model_dump(mode="json"),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _workload_report_view(result)


@router.post(
    "/postgresql/pgbadger-artifacts",
    response_model=ReportArtifactView,
    status_code=status.HTTP_201_CREATED,
)
async def import_postgresql_pgbadger_artifact(
    request: Request,
    idempotency_key: IdempotencyKey,
    target_id: UUID = Query(),
    period_start: datetime = Query(),
    period_end: datetime = Query(),
    file_name: str = Header(alias="X-File-Name"),
) -> ReportArtifactView:
    await _require(request, "aiops:use")
    result = await _client(request).import_postgresql_pgbadger_artifact(
        target_id=target_id,
        period_start=period_start.isoformat(),
        period_end=period_end.isoformat(),
        file_name=unquote(file_name)[:256],
        media_type=request.headers.get(
            "content-type", "application/octet-stream"
        ).split(";", 1)[0],
        body=await _bounded_pgbadger_body(request),
        idempotency_key=idempotency_key,
        auth_context=request.state.auth_context,
    )
    return _workload_report_view(result)


@router.get("/artifacts/{artifact_id}/content")
async def download_report_artifact(
    artifact_id: UUID,
    request: Request,
) -> Response:
    await _require(request, "aiops:use")
    result = await _client(request).download_report_artifact(
        artifact_id,
        auth_context=request.state.auth_context,
    )
    return Response(
        content=result.body,
        media_type=result.media_type,
        headers=result.headers,
    )


@router.post(
    "/conversations",
    status_code=status.HTTP_201_CREATED,
    response_model=TurnReceipt,
)
async def start_conversation(
    payload: ConversationStartPayload,
    request: Request,
    idempotency_key: IdempotencyKey,
):
    await _require(request, "aiops:use")
    require_app_api_agent(request, payload.agent_id)
    if payload.source_run_id is not None:
        source = {
            "source_type": "RUN",
            "run_id": str(payload.source_run_id),
        }
    elif payload.source_situation_id is not None:
        source = {
            "source_type": "SITUATION",
            "situation_id": str(payload.source_situation_id),
        }
    else:
        source = {"source_type": "CHAT"}
    return await _client(request).start_conversation(
        {
            "conversation": {
                "agent_id": str(payload.agent_id),
                "title": payload.title,
                "source": source,
                "context_hint": (
                    payload.context_hint.model_dump(mode="json")
                    if payload.context_hint is not None
                    else None
                ),
            },
            "first_turn": {
                "content": [
                    item.model_dump(mode="json") for item in payload.content
                ],
                "idempotency_key": idempotency_key,
                "source_run_id": (
                    str(payload.source_run_id)
                    if payload.source_run_id
                    else None
                ),
                "sql_diagnosis": payload.sql_diagnosis.model_dump(mode="json") if payload.sql_diagnosis else None,
                "starter": (
                    payload.starter.model_dump(mode="json")
                    if payload.starter is not None
                    else None
                ),
            },
        },
        auth_context=request.state.auth_context,
    )


@router.get(
    "/conversation-starters",
    response_model=ConversationStarterCatalogView,
)
async def list_conversation_starters(
    request: Request,
    agent_id: UUID,
    context_hint: str | None = None,
):
    """返回当前 Agent 在可选可信业务上下文中可用的功能入口。"""
    await _require(request, "aiops:use")
    require_app_api_agent(request, agent_id)
    try:
        parsed_hint = (
            TrustedContextHint.model_validate_json(context_hint)
            if context_hint
            else None
        )
    except ValueError as exc:
        raise HTTPException(
            422,
            {"code": "AIOPS_CONTEXT_HINT_INVALID", "message": str(exc)},
        ) from exc
    return await _client(request).list_conversation_starters(
        agent_id=agent_id,
        context_hint=(
            parsed_hint.model_dump(mode="json")
            if parsed_hint is not None
            else None
        ),
        auth_context=request.state.auth_context,
    )


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    request: Request,
    agent_id: UUID | None = None,
    situation_id: UUID | None = None,
    run_id: UUID | None = None,
    limit: int = Query(50, ge=1, le=50),
):
    await _require(request, "aiops:use")
    if agent_id is not None:
        require_app_api_agent(request, agent_id)
    rows = await _client(request).list_conversations(
        agent_id=agent_id,
        situation_id=situation_id,
        run_id=run_id,
        limit=limit,
        auth_context=request.state.auth_context,
    )
    if request.state.auth_context.principal_kind == PrincipalKind.APP_API_CLIENT:
        allowed = {
            str(value)
            for value in request.state.auth_context.authorized_agent_ids
        }
        return [
            item for item in rows
            if str(item.get("agent_id")) in allowed
        ]
    return rows


@router.get("/output-jobs", response_model=OutputJobList)
async def list_output_jobs(request: Request,
    job_type: OutputJobType | None = None, status: OutputJobStatus | None = None,
    conversation_id: UUID | None = None, before_id: UUID | None = None,
    limit: int = Query(50, ge=1, le=100)):
    await _require(request, "aiops:use")
    return await _client(request).list_output_jobs(
        auth_context=request.state.auth_context, job_type=job_type, status=status,
        conversation_id=conversation_id, before_id=before_id, limit=limit)


@router.get("/output-jobs/{job_id}", response_model=OutputJobReceipt)
async def get_output_job(job_id: UUID, request: Request):
    await _require(request, "aiops:use")
    return await _client(request).get_output_job(job_id, auth_context=request.state.auth_context)


@router.post("/output-jobs/{job_id}:retry", status_code=202, response_model=OutputJobReceipt)
async def retry_output_job(job_id: UUID, body: OutputJobRetry, request: Request):
    await _require(request, "aiops:use")
    job = OutputJobReceipt.model_validate(await _client(request).get_output_job(
        job_id, auth_context=request.state.auth_context))
    if job.job_type == "CASE_EXTRACTION" and job.source.kind == "REPORT":
        await _require(request, "aiops:knowledge_manage")
    return await _client(request).retry_output_job(job_id,
        payload=body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.get("/operations-knowledge/case-collection/resource")
async def get_case_collection_resource(request: Request):
    await _require(request, "aiops:use")
    return await _client(request).get_case_collection_models(auth_context=request.state.auth_context)


@router.get("/operations-knowledge/case-collection/models")
async def get_case_collection_models(request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).get_case_collection_models(auth_context=request.state.auth_context)


@router.put("/operations-knowledge/case-collection/models")
async def configure_case_collection_models(payload: CaseCollectionModels, request: Request):
    await _require(request, "aiops:knowledge_manage")
    return await _client(request).configure_case_collection_models(
        models=payload.models, auth_context=request.state.auth_context)


async def _conversation_with_access(
    request: Request, conversation_id: UUID
) -> tuple[dict[str, Any], Any, str]:
    _, actor_id, snapshot = await _require(request, "aiops:use")
    conversation = await _client(request).get_conversation(
        conversation_id,
        auth_context=request.state.auth_context,
    )
    require_app_api_agent(request, UUID(str(conversation["agent_id"])))
    return conversation, snapshot, actor_id


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationSummary,
)
async def get_conversation(conversation_id: UUID, request: Request):
    conversation, _, _ = await _conversation_with_access(request, conversation_id)
    return conversation


@router.delete(
    "/conversations/{conversation_id}",
    response_model=ConversationSummary,
)
async def archive_conversation(conversation_id: UUID, request: Request):
    await _conversation_with_access(request, conversation_id)
    return await _client(request).archive_conversation(
        conversation_id,
        auth_context=request.state.auth_context,
    )


@router.post(
    "/conversations/{conversation_id}/turns",
    status_code=202,
    response_model=TurnReceipt,
)
async def create_conversation_turn(
    conversation_id: UUID,
    payload: AIOpsConversationTurnPayload,
    request: Request,
    idempotency_key: IdempotencyKey,
):
    await _conversation_with_access(request, conversation_id)
    return await _client(request).create_conversation_turn(
        conversation_id,
        {
            "content": [
                item.model_dump(mode="json") for item in payload.content
            ],
            "idempotency_key": idempotency_key,
            "source_run_id": (
                str(payload.source_run_id) if payload.source_run_id else None
            ),
            "sql_diagnosis": payload.sql_diagnosis.model_dump(mode="json") if payload.sql_diagnosis else None,
            "starter": (
                payload.starter.model_dump(mode="json")
                if payload.starter is not None
                else None
            ),
        },
        auth_context=request.state.auth_context,
    )


@router.get(
    "/conversations/{conversation_id}/turns",
    response_model=list[TurnSummary],
)
async def list_conversation_turns(
    conversation_id: UUID,
    request: Request,
    after_turn_no: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    await _conversation_with_access(request, conversation_id)
    return await _client(request).list_conversation_turns(
        conversation_id,
        after_turn_no=after_turn_no,
        limit=limit,
        auth_context=request.state.auth_context,
    )


@router.get(
    "/conversations/{conversation_id}/turns/{turn_id}",
    response_model=TurnView,
)
async def get_conversation_turn(
    conversation_id: UUID,
    turn_id: UUID,
    request: Request,
):
    await _conversation_with_access(request, conversation_id)
    return await _client(request).get_conversation_turn(
        conversation_id,
        turn_id,
        auth_context=request.state.auth_context,
    )


@router.post(
    "/conversations/{conversation_id}/turns/{turn_id}/clarification-responses",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=TurnReceipt,
)
async def respond_to_conversation_turn_clarification(
    conversation_id: UUID,
    turn_id: UUID,
    body: ClarificationResponseV1,
    request: Request,
) -> TurnReceipt:
    # _conversation_with_access 同时执行 aiops:use 权限校验与 App API
    # Agent 授权校验，不能只依赖上游会话所有权。
    await _conversation_with_access(request, conversation_id)
    payload = await _client(
        request
    ).respond_to_conversation_turn_clarification(
        conversation_id,
        turn_id,
        body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return TurnReceipt.model_validate(payload)


@router.get("/conversations/{conversation_id}/turns/{turn_id}/inputs/{item_no}/content")
async def download_conversation_input_image(
    conversation_id: UUID,
    turn_id: UUID,
    item_no: int,
    request: Request,
):
    """代理已固化的会话图片，不向浏览器公开 AIOps 本地存储地址。"""
    if item_no < 1:
        raise HTTPException(
            422,
            {"code": "AIOPS_INPUT_ITEM_INVALID", "message": "输入序号必须大于零"},
        )
    await _conversation_with_access(request, conversation_id)
    upstream = await _client(request).download_conversation_input_image(
        conversation_id,
        turn_id,
        item_no,
        auth_context=request.state.auth_context,
    )
    return Response(
        content=upstream.body,
        media_type=upstream.media_type,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/conversations/{conversation_id}/turns/{turn_id}/artifacts/{artifact_id}/content"
)
async def download_conversation_artifact(
    conversation_id: UUID,
    turn_id: UUID,
    artifact_id: UUID,
    request: Request,
):
    """按会话授权边界代理不可变Artifact。"""
    await _conversation_with_access(request, conversation_id)
    upstream = await _client(request).download_conversation_artifact(
        conversation_id,
        turn_id,
        artifact_id,
        auth_context=request.state.auth_context,
    )
    return Response(
        content=upstream.body,
        media_type=upstream.media_type,
        headers={
            "Content-Disposition": upstream.headers.get(
                "Content-Disposition",
                'attachment; filename="aiops-artifact.bin"',
            ),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/conversations/{conversation_id}/turns/{turn_id}/implementation-runbook.pdf",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
async def download_implementation_runbook_pdf(
    conversation_id: UUID,
    turn_id: UUID,
    request: Request,
):
    """代理数据库实施操作文档 PDF，不向浏览器暴露 Agent 内部接口。"""
    await _conversation_with_access(request, conversation_id)
    upstream = await _client(request).download_implementation_runbook_pdf(
        conversation_id,
        turn_id,
        auth_context=request.state.auth_context,
    )
    return Response(
        content=upstream.body,
        media_type="application/pdf",
        headers={
            "Content-Disposition": upstream.headers.get(
                "Content-Disposition",
                f'attachment; filename="database-implementation-{turn_id}.pdf"',
            ),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/conversations/{conversation_id}/turns/{turn_id}/implementation-runbook.md",
    response_class=Response,
    responses={200: {"content": {"text/markdown": {}}}},
)
async def download_implementation_runbook_markdown(
    conversation_id: UUID,
    turn_id: UUID,
    request: Request,
):
    """代理数据库实施操作文档 Markdown，不暴露 Agent 内部接口。"""
    await _conversation_with_access(request, conversation_id)
    upstream = await _client(request).download_implementation_runbook_markdown(
        conversation_id,
        turn_id,
        auth_context=request.state.auth_context,
    )
    return Response(
        content=upstream.body,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": upstream.headers.get(
                "Content-Disposition",
                f'attachment; filename="database-implementation-{turn_id}.md"',
            ),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/conversations/{conversation_id}/turns/{turn_id}/implementation-runbook.zip",
    response_class=Response,
    responses={200: {"content": {"application/zip": {}}}},
)
async def download_implementation_runbook_zip(
    conversation_id: UUID,
    turn_id: UUID,
    request: Request,
):
    """代理数据库实施脚本包。"""
    await _conversation_with_access(request, conversation_id)
    upstream = await _client(request).download_implementation_runbook_zip(
        conversation_id, turn_id, auth_context=request.state.auth_context,
    )
    return Response(
        content=upstream.body,
        media_type="application/zip",
        headers={
            "Content-Disposition": upstream.headers.get(
                "Content-Disposition",
                f'attachment; filename="database-implementation-{turn_id}.zip"',
            ),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/conversations/{conversation_id}/turns/{turn_id}/cancel",
    response_model=TurnSummary,
)
async def cancel_conversation_turn(
    conversation_id: UUID,
    turn_id: UUID,
    request: Request,
):
    await _conversation_with_access(request, conversation_id)
    return await _client(request).cancel_conversation_turn(
        conversation_id,
        turn_id,
        auth_context=request.state.auth_context,
    )


@router.post(
    "/conversations/{conversation_id}/turns/{turn_id}/target-facts:confirm",
    response_model=TargetFactView,
)
async def confirm_conversation_target_fact(
    conversation_id: UUID,
    turn_id: UUID,
    body: TargetFactConfirmCommand,
    request: Request,
):
    await _conversation_with_access(request, conversation_id)
    payload = await _client(request).confirm_conversation_target_fact(
        conversation_id,
        turn_id,
        body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )
    return TargetFactView.model_validate(payload)


@router.get("/conversations/{conversation_id}/turns/{turn_id}/events")
async def stream_conversation_turn_events(
    conversation_id: UUID,
    turn_id: UUID,
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    await _conversation_with_access(request, conversation_id)
    try:
        cursor = int(last_event_id or "0")
    except ValueError as exc:
        raise HTTPException(
            400,
            {
                "code": "AIOPS_TURN_EVENT_CURSOR_INVALID",
                "message": "Last-Event-ID 必须是非负整数",
            },
        ) from exc
    if cursor < 0:
        raise HTTPException(
            400,
            {
                "code": "AIOPS_TURN_EVENT_CURSOR_INVALID",
                "message": "Last-Event-ID 不能为负数",
            },
        )
    client = _client(request)
    context = request.state.auth_context

    async def fetch_page(after_sequence: int, limit: int):
        return await client.list_conversation_turn_events(
            conversation_id,
            turn_id,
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
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/inspection-templates")
async def list_inspection_templates(request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "GET", "", auth_context=request.state.auth_context
    )


@router.get("/inspection-templates/{template_id}")
async def get_inspection_template(template_id: UUID, request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "GET", f"/{template_id}", auth_context=request.state.auth_context
    )


@router.post("/inspection-templates", status_code=201)
async def create_inspection_template(
    payload: InspectionTemplateCreatePayload, request: Request
):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "POST", "", payload=payload.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.put("/inspection-templates/{template_id}/draft")
async def draft_inspection_template(template_id: UUID, request: Request, body: InspectionTemplateDraftPayload):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "PUT", f"/{template_id}/draft",
        payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.post("/inspection-templates/{template_id}:publish", status_code=201)
async def publish_inspection_template(template_id: UUID, request: Request, body: InspectionTemplateRevisionPayload):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "POST", f"/{template_id}:publish",
        payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.post("/inspection-templates/{template_id}:default")
async def default_inspection_template(template_id: UUID, request: Request, body: InspectionTemplateRevisionPayload):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "POST", f"/{template_id}:default",
        payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.delete("/inspection-templates/{template_id}/draft")
async def discard_inspection_template(template_id: UUID, request: Request, body: InspectionTemplateRevisionPayload):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "DELETE", f"/{template_id}/draft",
        payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.delete("/inspection-templates/{template_id}")
async def delete_inspection_template(template_id: UUID, request: Request, body: InspectionTemplateRevisionPayload):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "DELETE", f"/{template_id}",
        payload=body.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.get("/inspection-templates/{template_id}/plans")
async def plans_inspection_template(template_id: UUID, request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request(
        "GET", f"/{template_id}/plans",
        auth_context=request.state.auth_context,
    )

class DailyTemplatePreviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    daily_report_layout: DailyReportLayout = Field(default_factory=DailyReportLayout)
    selected_check_ids: tuple[str, ...] = ()
    database_type: str = Field(default="ORACLE", pattern=r"^[A-Z][A-Z0-9_]{0,31}$")
    scenario: str = Field(default="NORMAL", pattern="^(NORMAL|ATTENTION|INCOMPLETE)$")


class InspectionTemplateStatusPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_row_version: int = Field(ge=1)
    status: str = Field(pattern="^(ACTIVE|INACTIVE)$")


@router.post("/inspection-templates:preview", response_model=ReportPresentation)
async def preview_daily_template(body: DailyTemplatePreviewPayload, request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request("POST", ":preview",
        payload=body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.get("/inspection-templates/{template_id}/versions")
async def inspection_template_versions(template_id: UUID, request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request("GET", f"/{template_id}/versions",
        auth_context=request.state.auth_context)


@router.patch("/inspection-templates/{template_id}")
async def update_inspection_template(template_id: UUID, body: InspectionTemplateStatusPayload, request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).inspection_template_request("PATCH", f"/{template_id}",
        payload=body.model_dump(mode="json"), auth_context=request.state.auth_context)


@router.get("/session-report-templates")
async def list_session_report_templates(request: Request):
    await _require(request, "aiops:use")
    return await _client(request).session_report_template_request(
        "GET", "", auth_context=request.state.auth_context
    )


@router.get("/session-report-templates/{template_id}")
async def get_session_report_template(template_id: UUID, request: Request):
    await _require(request, "aiops:plan_manage")
    return await _client(request).session_report_template_request(
        "GET", f"/{template_id}", auth_context=request.state.auth_context
    )


@router.get("/session-report-templates/{template_id}/versions")
async def list_session_report_template_versions(
    template_id: UUID, request: Request
):
    await _require(request, "aiops:plan_manage")
    return await _client(request).session_report_template_request(
        "GET", f"/{template_id}/versions",
        auth_context=request.state.auth_context,
    )


@router.post("/session-report-templates", status_code=201)
async def create_session_report_template(
    payload: SessionReportTemplateCreatePayload, request: Request
):
    await _require(request, "aiops:plan_manage")
    return await _client(request).session_report_template_request(
        "POST", "", payload=payload.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.post("/session-report-templates/{template_id}/versions", status_code=201)
async def create_session_report_template_version(
    template_id: UUID,
    payload: SessionReportTemplateVersionPayload,
    request: Request,
):
    await _require(request, "aiops:plan_manage")
    return await _client(request).session_report_template_request(
        "POST", f"/{template_id}/versions",
        payload=payload.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.patch("/session-report-templates/{template_id}")
async def update_session_report_template(
    template_id: UUID,
    payload: SessionReportTemplateUpdatePayload,
    request: Request,
):
    await _require(request, "aiops:plan_manage")
    return await _client(request).session_report_template_request(
        "PATCH", f"/{template_id}",
        payload=payload.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.put("/session-report-templates/default")
async def set_default_session_report_template(
    payload: SessionReportTemplateDefaultPayload,
    request: Request,
):
    await _require(request, "aiops:plan_manage")
    return await _client(request).session_report_template_request(
        "PUT", "/default",
        payload=payload.model_dump(mode="json"),
        auth_context=request.state.auth_context,
    )


@router.get("/report-layouts")
async def list_report_layouts(request: Request):
    await _require(request, "aiops:use")
    return await _client(request).list_report_layouts(
        auth_context=request.state.auth_context
    )


__all__ = ["router"]
