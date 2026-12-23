"""AIOps 配置管理 Internal API。"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status

from aiops_agent.api.dependencies import (
    get_aiops_auth_context,
    require_service_scope,
)
from aiops_agent.application.configuration import (
    AIOpsConfigurationService,
    ConfigurationScope,
)
from aiops_agent.application.configuration.common import (
    format_etag,
    parse_etag,
)
from aiops_agent.application.configuration.source_connection_test import (
    test_diagnostic_source_connection as run_source_connection_test,
)
from platform_core.contracts import AuthContext
from platform_core.contracts.aiops.host_topology import HostTopologyView
from aiops_agent.application.configuration.host_topology import read_host_topology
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
    AgentBindingCreate,
    AgentBindingPatch,
    AgentBindingView,
    InspectionCheckCatalogView,
    InspectionPlanCreate,
    InspectionPlanDetail,
    InspectionPlanPage,
    InspectionPlanPatch,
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
    SourceBindingView,
    DiagnosticSourceCreate,
    DiagnosticSourceConnectionTestResult,
    DiagnosticSourceDetail,
    DiagnosticSourcePage,
    DiagnosticSourcePatch,
    PolicyCreate,
    PolicyDetail,
    PolicyPage,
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
)


router = APIRouter(prefix="/internal/v1/aiops/config", tags=["AIOps Config"])
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key")]
IfMatch = Annotated[str | None, Header(alias="If-Match")]


def get_service(request: Request) -> AIOpsConfigurationService:
    return request.app.state.configuration_service


def get_scope(
    request: Request,
    auth_context: AuthContext = Depends(get_aiops_auth_context),
) -> ConfigurationScope:
    require_service_scope(request, "aiops.manage")
    return ConfigurationScope.from_auth(
        auth_context=auth_context,
    )


Service = Annotated[AIOpsConfigurationService, Depends(get_service)]
Scope = Annotated[ConfigurationScope, Depends(get_scope)]
Auth = Annotated[AuthContext, Depends(get_aiops_auth_context)]


def _etag(response: Response, row_version: int) -> None:
    response.headers["ETag"] = format_etag(row_version)


@router.post("/business-systems", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def commit_business_system(body: BusinessSystemResourceGraphCommit, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    result = await service.commit_business_system(scope=scope, request=body, idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.get("/business-systems", response_model=BusinessSystemResourceGraphPage)
async def list_business_systems(service: Service, scope: Scope, resource_status: str | None = Query(default=None, alias="status"), limit: int = Query(default=50, ge=1, le=200)) -> BusinessSystemResourceGraphPage:
    return await service.list_business_systems(scope=scope, status=resource_status, limit=limit)


@router.get("/business-systems/{business_system_id}", response_model=BusinessSystemResourceGraphDetail)
async def get_business_system(business_system_id: UUID, response: Response, service: Service, scope: Scope) -> BusinessSystemResourceGraphDetail:
    result = await service.get_business_system(scope=scope, business_system_id=business_system_id)
    _etag(response, result.row_version)
    return result


@router.patch("/business-systems/{business_system_id}", response_model=BusinessSystemResourceGraphDetail)
async def patch_business_system(business_system_id: UUID, body: BusinessSystemInfoPatch, response: Response, service: Service, scope: Scope, if_match: IfMatch = None) -> BusinessSystemResourceGraphDetail:
    result = await service.patch_business_system(scope=scope, business_system_id=business_system_id, request=body, expected_version=parse_etag(if_match))
    _etag(response, result.row_version)
    return result


@router.get("/managed-resources/{resource_id}/ssh", response_model=HostSshProfileCatalog)
async def get_managed_resource_ssh(resource_id: UUID, service: Service, scope: Scope) -> HostSshProfileCatalog:
    return await service.get_managed_resource_ssh(scope=scope, resource_id=resource_id)


@router.put(
    "/managed-resources/{resource_id}/ssh", response_model=HostSshProfileCatalog, openapi_extra={"x-sensitive-input": True},
)
async def save_managed_resource_ssh(
    resource_id: UUID, body: HostSshProfileInput, service: Service, scope: Scope,
) -> HostSshProfileCatalog:
    return await service.save_managed_resource_ssh(scope=scope, resource_id=resource_id, request=body)


@router.post("/managed-resources/{resource_id}/ssh/test-connection", response_model=HostSshConnectionResult)
async def test_managed_resource_ssh(
    resource_id: UUID, body: HostSshConnectionTest, service: Service, scope: Scope,
) -> HostSshConnectionResult:
    return await service.test_managed_resource_ssh(scope=scope, resource_id=resource_id, request=body)


@router.post("/managed-resources/{resource_id}/ssh/host-key-preview", response_model=HostSshKeyPreview)
async def preview_managed_resource_ssh_key(
    resource_id: UUID, body: HostSshConnectionTest, service: Service, scope: Scope,
) -> HostSshKeyPreview:
    return await service.preview_managed_resource_ssh_key(scope=scope, resource_id=resource_id, request=body)


@router.post("/managed-resources/{resource_id}/ssh/host-key-replacement", response_model=HostSshConnectionResult)
async def replace_managed_resource_ssh_key(
    resource_id: UUID, body: HostSshKeyReplacement, service: Service, scope: Scope,
) -> HostSshConnectionResult:
    return await service.replace_managed_resource_ssh_key(scope=scope, resource_id=resource_id, request=body)


@router.get("/managed-resources", response_model=tuple[ManagedResourceView, ...])
async def list_managed_resources(service: Service, scope: Scope, resource_type_key: str | None = Query(default=None), limit: int = Query(default=50, ge=1, le=200)) -> tuple[ManagedResourceView, ...]:
    return await service.list_managed_resources(scope=scope, resource_type_key=resource_type_key, limit=limit)


@router.patch("/managed-resources/{resource_id}", response_model=ManagedResourceView)
async def patch_managed_resource(resource_id: UUID, body: ManagedResourcePatch, response: Response, service: Service, scope: Scope, if_match: IfMatch = None) -> ManagedResourceView:
    result = await service.patch_managed_resource(scope=scope, resource_id=resource_id, request=body, expected_version=parse_etag(if_match))
    _etag(response, result.row_version)
    return result


@router.post("/business-systems/{business_system_id}/resources", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def add_system_resource(business_system_id: UUID, body: BusinessSystemResourceCommit, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    result = await service.add_system_resource(scope=scope, business_system_id=business_system_id, request=body, idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.patch("/business-systems/{business_system_id}/resources/{system_resource_id}", response_model=BusinessSystemResourceGraphDetail)
async def patch_system_resource(business_system_id: UUID, system_resource_id: UUID, body: BusinessSystemResourcePatch, response: Response, service: Service, scope: Scope, if_match: IfMatch = None) -> BusinessSystemResourceGraphDetail:
    result = await service.patch_system_resource(scope=scope, business_system_id=business_system_id, system_resource_id=system_resource_id, request=body, expected_version=parse_etag(if_match))
    _etag(response, result.row_version)
    return result


@router.delete("/business-systems/{business_system_id}/resources/{system_resource_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_system_resource(business_system_id: UUID, system_resource_id: UUID, service: Service, scope: Scope, if_match: IfMatch = None) -> Response:
    await service.remove_system_resource(scope=scope, business_system_id=business_system_id, system_resource_id=system_resource_id, expected_version=parse_etag(if_match))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/business-systems/{business_system_id}/relations", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def create_resource_relation(business_system_id: UUID, body: ResourceRelationInputV2, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey) -> BusinessSystemResourceGraphDetail:
    result = await service.create_resource_relation(scope=scope, business_system_id=business_system_id, request=body, idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.patch("/business-systems/{business_system_id}/relations/{relation_id}", response_model=BusinessSystemResourceGraphDetail)
async def patch_resource_relation(business_system_id: UUID, relation_id: UUID, body: ResourceRelationPatchV2, response: Response, service: Service, scope: Scope, if_match: IfMatch = None) -> BusinessSystemResourceGraphDetail:
    result = await service.patch_resource_relation(scope=scope, business_system_id=business_system_id, relation_id=relation_id, request=body, expected_version=parse_etag(if_match))
    _etag(response, result.row_version)
    return result


@router.delete("/business-systems/{business_system_id}/relations/{relation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_resource_relation(business_system_id: UUID, relation_id: UUID, service: Service, scope: Scope, if_match: IfMatch = None) -> Response:
    await service.delete_resource_relation(scope=scope, business_system_id=business_system_id, relation_id=relation_id, expected_version=parse_etag(if_match))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/business-systems/{business_system_id}/hosts/{resource_id}/topology", response_model=HostTopologyView)
async def get_host_topology(business_system_id: UUID, resource_id: UUID, service: Service, scope: Scope, max_nodes: int = Query(default=200, ge=1, le=500), max_depth: int = Query(default=4, ge=1, le=6)) -> HostTopologyView:
    return await read_host_topology(service, scope=scope, business_system_id=business_system_id, resource_id=resource_id, max_nodes=max_nodes, max_depth=max_depth)


@router.get("/business-systems/{business_system_id}/topology", response_model=TopologySubgraph)
async def get_business_system_topology(business_system_id: UUID, service: Service, scope: Scope, focus_resource_id: UUID | None = Query(default=None), max_depth: int = Query(default=2, ge=0, le=6), max_nodes: int = Query(default=200, ge=1, le=500)) -> TopologySubgraph:
    return await service.get_topology_subgraph(scope=scope, business_system_id=business_system_id, focus_resource_id=focus_resource_id, max_depth=max_depth, max_nodes=max_nodes)


@router.post("/business-system-drafts", response_model=BusinessSystemDraftView, status_code=201)
async def create_business_system_draft(body: BusinessSystemDraftCreate, response: Response, service: Service, scope: Scope) -> BusinessSystemDraftView:
    result = await service.create_business_system_draft(scope=scope, request=body)
    _etag(response, result.revision)
    return result


@router.get("/business-system-drafts", response_model=BusinessSystemDraftPage)
async def list_business_system_drafts(service: Service, scope: Scope, limit: int = Query(default=200, ge=1, le=500)) -> BusinessSystemDraftPage:
    return await service.list_business_system_drafts(scope=scope, limit=limit)


@router.get("/business-system-drafts/{draft_id}", response_model=BusinessSystemDraftView)
async def get_business_system_draft(draft_id: UUID, response: Response, service: Service, scope: Scope) -> BusinessSystemDraftView:
    result = await service.get_business_system_draft(scope=scope, draft_id=draft_id)
    _etag(response, result.revision)
    return result


@router.put("/business-system-drafts/{draft_id}", response_model=BusinessSystemDraftView)
async def save_business_system_draft(draft_id: UUID, body: BusinessSystemDraftSave, response: Response, service: Service, scope: Scope) -> BusinessSystemDraftView:
    result = await service.save_business_system_draft(scope=scope, draft_id=draft_id, request=body)
    _etag(response, result.revision)
    return result


@router.post("/business-system-drafts/{draft_id}:commit", response_model=BusinessSystemResourceGraphDetail, status_code=201)
async def commit_business_system_draft(draft_id: UUID, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> BusinessSystemResourceGraphDetail:
    result = await service.commit_business_system_draft(scope=scope, draft_id=draft_id, expected_revision=parse_etag(if_match), idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.delete("/business-system-drafts/{draft_id}", status_code=status.HTTP_204_NO_CONTENT)
async def abandon_business_system_draft(draft_id: UUID, service: Service, scope: Scope, if_match: IfMatch = None) -> Response:
    await service.abandon_business_system_draft(scope=scope, draft_id=draft_id, expected_revision=parse_etag(if_match))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _command_business_system(business_system_id: UUID, command: str, body: BusinessSystemLifecycleCommand, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch) -> BusinessSystemResourceGraphDetail:
    result = await service.command_business_system(scope=scope, business_system_id=business_system_id, command=command, request=body, expected_version=parse_etag(if_match), idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.post("/business-systems/{business_system_id}/enable", response_model=BusinessSystemResourceGraphDetail)
async def enable_business_system(business_system_id: UUID, body: BusinessSystemLifecycleCommand, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> BusinessSystemResourceGraphDetail:
    return await _command_business_system(business_system_id, "enable", body, response, service, scope, idempotency_key, if_match)


@router.post("/business-systems/{business_system_id}/disable", response_model=BusinessSystemResourceGraphDetail)
async def disable_business_system(business_system_id: UUID, body: BusinessSystemLifecycleCommand, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> BusinessSystemResourceGraphDetail:
    return await _command_business_system(business_system_id, "disable", body, response, service, scope, idempotency_key, if_match)


@router.delete("/business-systems/{business_system_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_business_system(business_system_id: UUID, service: Service, scope: Scope, if_match: IfMatch = None) -> Response:
    await service.delete_business_system(scope=scope, business_system_id=business_system_id, expected_version=parse_etag(if_match))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/notification-subscriptions",
    response_model=NotificationSubscriptionList,
)
async def list_notification_subscriptions(
    service: Service,
    scope: Scope,
) -> NotificationSubscriptionList:
    return await service.list_notification_subscriptions(scope=scope)


@router.put(
    "/notification-subscriptions/targets/{target_id}",
    response_model=NotificationSubscriptionView,
)
async def upsert_notification_subscription(
    target_id: UUID,
    body: NotificationSubscriptionUpsert,
    response: Response,
    service: Service,
    scope: Scope,
    if_match: IfMatch = None,
) -> NotificationSubscriptionView:
    result = await service.upsert_notification_subscription(
        scope=scope,
        target_id=target_id,
        request=body,
        expected_version=(parse_etag(if_match) if if_match else None),
    )
    _etag(response, result.row_version)
    return result


@router.delete(
    "/notification-subscriptions/targets/{target_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def disable_notification_subscription(
    target_id: UUID,
    service: Service,
    scope: Scope,
    if_match: IfMatch = None,
) -> Response:
    await service.disable_notification_subscription(
        scope=scope,
        target_id=target_id,
        expected_version=parse_etag(if_match),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/targets", response_model=TargetDetail, status_code=201)
async def create_target(
    body: TargetCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> TargetDetail:
    result = await service.create_target(
        scope=scope,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/targets/test-connection",
    response_model=TargetConnectionTestResult,
)
async def test_target_connection(
    body: TargetConnectionTest,
    service: Service,
    scope: Scope,
) -> TargetConnectionTestResult:
    return await service.test_target_connection(scope=scope, request=body)


@router.get("/targets", response_model=TargetPage)
async def list_targets(
    service: Service,
    scope: Scope,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> TargetPage:
    return await service.list_targets(
        scope=scope,
        status=resource_status,
        cursor=cursor,
        limit=limit,
    )


@router.get("/targets/{target_id}", response_model=TargetDetail)
async def get_target(
    target_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
) -> TargetDetail:
    result = await service.get_target(scope=scope, target_id=target_id)
    _etag(response, result.row_version)
    return result


@router.patch("/targets/{target_id}", response_model=TargetDetail)
async def patch_target(
    target_id: UUID,
    body: TargetPatch,
    response: Response,
    service: Service,
    scope: Scope,
    if_match: IfMatch = None,
) -> TargetDetail:
    result = await service.patch_target(
        scope=scope,
        target_id=target_id,
        request=body,
        expected_version=parse_etag(if_match),
    )
    _etag(response, result.row_version)
    return result


@router.post("/targets/{target_id}/diagnostic-credential:rotate", response_model=TargetDetail)
async def rotate_diagnostic_credential(target_id: UUID, body: DatabaseCredentialInput, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> TargetDetail:
    result = await service.rotate_target_credential(scope=scope, target_id=target_id, credential_kind="DIAGNOSTIC", username=body.username, password=body.password, expected_version=parse_etag(if_match), idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.post("/targets/{target_id}/execution-credential:rotate", response_model=TargetDetail)
async def rotate_execution_credential(target_id: UUID, body: DatabaseCredentialInput, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> TargetDetail:
    result = await service.rotate_target_credential(scope=scope, target_id=target_id, credential_kind="EXECUTION", username=body.username, password=body.password, expected_version=parse_etag(if_match), idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.post("/targets/{target_id}/execution-credential:remove", response_model=TargetDetail)
async def remove_execution_credential(target_id: UUID, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> TargetDetail:
    result = await service.remove_execution_credential(scope=scope, target_id=target_id, expected_version=parse_etag(if_match), idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.post("/targets/{target_id}/diagnostic-credential:remove", response_model=TargetDetail)
async def remove_diagnostic_credential(target_id: UUID, response: Response, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> TargetDetail:
    result = await service.remove_diagnostic_credential(scope=scope, target_id=target_id, expected_version=parse_etag(if_match), idempotency_key=idempotency_key)
    _etag(response, result.row_version)
    return result


@router.delete("/targets/{target_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_target(target_id: UUID, service: Service, scope: Scope, idempotency_key: IdempotencyKey, if_match: IfMatch = None) -> Response:
    await service.delete_target(scope=scope, target_id=target_id, expected_version=parse_etag(if_match), idempotency_key=idempotency_key)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


async def _command_target(
    target_id: UUID,
    command: str,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> TargetDetail:
    result = await service.command_target(
        scope=scope,
        target_id=target_id,
        command=command,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post("/targets/{target_id}/enable", response_model=TargetDetail)
async def enable_target(
    target_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> TargetDetail:
    return await _command_target(
        target_id, "enable", response, service, scope, idempotency_key, if_match
    )


@router.post("/targets/{target_id}/disable", response_model=TargetDetail)
async def disable_target(
    target_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> TargetDetail:
    return await _command_target(
        target_id, "disable", response, service, scope, idempotency_key, if_match
    )


@router.post(
    "/targets/{target_id}/connectivity-checks",
    response_model=TargetDetail,
)
async def request_target_connectivity_check(
    target_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> TargetDetail:
    result = await service.request_target_connectivity_check(
        scope=scope,
        target_id=target_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result



@router.get(
    "/targets/{target_id}/facts",
    response_model=TargetFactPage,
)
async def list_target_facts(
    target_id: UUID, service: Service, scope: Scope
) -> TargetFactPage:
    return await service.list_target_facts(scope=scope, target_id=target_id)


@router.post(
    "/targets/{target_id}/facts",
    response_model=TargetFactView,
    status_code=201,
)
async def create_target_fact(
    target_id: UUID,
    body: TargetFactCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> TargetFactView:
    result = await service.create_target_fact(
        scope=scope,
        target_id=target_id,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/targets/{target_id}/facts/{fact_id}/retire",
    response_model=TargetFactView,
)
async def retire_target_fact(
    target_id: UUID,
    fact_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> TargetFactView:
    result = await service.retire_target_fact(
        scope=scope,
        target_id=target_id,
        fact_id=fact_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.get("/data-protection/resources/{resource_id}", response_model=ProtectionPlanView)
async def get_data_protection(
    resource_id: UUID, service: Service, scope: Scope,
    offset: int = Query(0, ge=0, le=10000000), limit: int | None = Query(None, ge=1, le=100),
    reports: bool = False, issues: bool = False,
) -> ProtectionPlanView:
    filters = {"offset": offset, "limit": limit, "reports": reports, "issues": issues}
    options = {"drill_query": filters} if limit is not None else {}
    return await service.get_data_protection(scope=scope, resource_id=resource_id, **options)


@router.get(
    "/data-protection/resources/{resource_id}/oracle-ssh", response_model=OracleSshCatalog,
)
async def get_oracle_ssh_catalog(
    resource_id: UUID, service: Service, scope: Scope,
) -> OracleSshCatalog:
    return await service.get_oracle_ssh_catalog(scope=scope, resource_id=resource_id)


@router.post(
    "/data-protection/resources/{resource_id}/oracle-ssh/bindings", response_model=OracleSshProfileBinding, status_code=201,
)
async def bind_oracle_ssh_profile(
    resource_id: UUID, body: OracleSshProfileBind, service: Service, scope: Scope,
) -> OracleSshProfileBinding:
    return await service.bind_oracle_ssh_profile(scope=scope, resource_id=resource_id, request=body)


@router.put(
    "/data-protection/resources/{resource_id}", response_model=ProtectionPlanView,
    openapi_extra={"x-sensitive-input": True},
)
async def save_data_protection(
    resource_id: UUID, body: ProtectionPlanSave, service: Service, scope: Scope,
) -> ProtectionPlanView:
    return await service.save_data_protection(scope=scope, resource_id=resource_id, request=body)


@router.put(
    "/data-protection/resources/{resource_id}/backup", response_model=ProtectionPlanView,
    openapi_extra={"x-sensitive-input": True},
)
async def save_data_protection_backup(
    resource_id: UUID, body: ProtectionBackupSave, service: Service, scope: Scope,
) -> ProtectionPlanView:
    return await service.save_data_protection_backup(scope=scope, resource_id=resource_id, request=body)


@router.put("/data-protection/resources/{resource_id}/backup-schedule", response_model=ProtectionPlanView)
async def change_data_protection_backup_schedule(
    resource_id: UUID, body: ProtectionBackupScheduleChange, service: Service, scope: Scope,
) -> ProtectionPlanView:
    return await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=body)


@router.post("/data-protection/resources/{resource_id}/oracle-backup-script", response_model=OracleBackupScript)
async def prepare_oracle_backup_script(
    resource_id: UUID, body: OracleBackupScriptRequest, service: Service, scope: Scope,
) -> OracleBackupScript:
    return await service.prepare_oracle_backup_script(scope=scope, resource_id=resource_id, request=body)


@router.post("/data-protection/resources/{resource_id}/oracle-backup-report", response_model=ProtectionPlanView)
async def import_oracle_backup_report(
    resource_id: UUID, body: OracleScriptBackupReport, service: Service, scope: Scope,
) -> ProtectionPlanView:
    return await service.import_oracle_backup_report(scope=scope, resource_id=resource_id, report=body)


@router.put("/data-protection/resources/{resource_id}/drill-schedule", response_model=ProtectionPlanView)
async def change_data_protection_drill_schedule(
    resource_id: UUID, body: ProtectionDrillScheduleChange, service: Service, scope: Scope,
) -> ProtectionPlanView:
    return await service.change_data_protection_drill_schedule(scope=scope, resource_id=resource_id, request=body)


@router.get(
    "/managed-resources/{resource_id}/protection-profile",
    response_model=ResourceProtectionProfileView | None,
)
async def get_recovery_profile(
    resource_id: UUID, service: Service, scope: Scope
) -> ResourceProtectionProfileView | None:
    return await service.get_recovery_profile(scope=scope, resource_id=resource_id)


@router.put(
    "/managed-resources/{resource_id}/protection-profile",
    response_model=ResourceProtectionProfileView,
)
async def upsert_recovery_profile(
    resource_id: UUID,
    body: ResourceProtectionProfileUpsert,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> ResourceProtectionProfileView:
    result = await service.upsert_recovery_profile(
        scope=scope,
        resource_id=resource_id,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.get(
    "/managed-resources/{resource_id}/recovery-drills",
    response_model=RecoveryDrillPage,
)
async def list_recovery_drills(
    resource_id: UUID, service: Service, scope: Scope
) -> RecoveryDrillPage:
    return await service.list_recovery_drills(scope=scope, resource_id=resource_id)


@router.post(
    "/managed-resources/{resource_id}/recovery-drills",
    response_model=RecoveryDrillView,
    status_code=201,
)
async def create_recovery_drill(
    resource_id: UUID,
    body: RecoveryDrillCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> RecoveryDrillView:
    result = await service.create_recovery_drill(
        scope=scope,
        resource_id=resource_id,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/managed-resources/{resource_id}/recovery-drills/{drill_id}:review",
    response_model=RecoveryDrillView,
)
async def review_recovery_drill(
    resource_id: UUID,
    drill_id: UUID,
    body: RecoveryDrillReview,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> RecoveryDrillView:
    result = await service.review_recovery_drill(
        scope=scope,
        resource_id=resource_id,
        drill_id=drill_id,
        request=body,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.get(
    "/targets/{target_id}/agent-bindings",
    response_model=tuple[AgentBindingView, ...],
)
async def list_agent_bindings(
    target_id: UUID, service: Service, scope: Scope
) -> tuple[AgentBindingView, ...]:
    return await service.list_agent_bindings(scope=scope, target_id=target_id)


@router.post(
    "/targets/{target_id}/agent-bindings",
    response_model=AgentBindingView,
    status_code=201,
)
async def create_agent_binding(
    target_id: UUID,
    body: AgentBindingCreate,
    response: Response,
    service: Service,
    scope: Scope,
    auth_context: Auth,
    idempotency_key: IdempotencyKey,
) -> AgentBindingView:
    result = await service.create_agent_binding(
        scope=scope,
        auth_context=auth_context,
        target_id=target_id,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.patch(
    "/targets/{target_id}/agent-bindings/{binding_id}",
    response_model=AgentBindingView,
)
async def patch_agent_binding(
    target_id: UUID,
    binding_id: UUID,
    body: AgentBindingPatch,
    response: Response,
    service: Service,
    scope: Scope,
    auth_context: Auth,
    if_match: IfMatch = None,
) -> AgentBindingView:
    result = await service.patch_agent_binding(
        scope=scope,
        auth_context=auth_context,
        target_id=target_id,
        binding_id=binding_id,
        request=body,
        expected_version=parse_etag(if_match),
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/targets/{target_id}/agent-bindings/{binding_id}/{command}",
    response_model=AgentBindingView,
)
async def command_agent_binding(
    target_id: UUID,
    binding_id: UUID,
    command: str,
    response: Response,
    service: Service,
    scope: Scope,
    auth_context: Auth,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> AgentBindingView:
    result = await service.command_agent_binding(
        scope=scope,
        auth_context=auth_context,
        target_id=target_id,
        binding_id=binding_id,
        command=command,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/diagnostic-sources",
    response_model=DiagnosticSourceDetail,
    status_code=201,
)
async def create_diagnostic_source(
    body: DiagnosticSourceCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> DiagnosticSourceDetail:
    result = await service.create_diagnostic_source(
        scope=scope,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/diagnostic-sources/test-connection",
    response_model=DiagnosticSourceConnectionTestResult,
)
async def test_diagnostic_source_connection(
    body: DiagnosticSourceCreate,
    request: Request,
    scope: Scope,
) -> DiagnosticSourceConnectionTestResult:
    del scope
    return await run_source_connection_test(
        body,
        diagnostic_source_registry=(
            request.app.state.diagnostic_source_registry
        ),
    )


@router.get("/diagnostic-sources", response_model=DiagnosticSourcePage)
async def list_diagnostic_sources(
    service: Service,
    scope: Scope,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> DiagnosticSourcePage:
    return await service.list_diagnostic_sources(
        scope=scope,
        status=resource_status,
        cursor=cursor,
        limit=limit,
    )


@router.get(
    "/diagnostic-sources/{source_id}", response_model=DiagnosticSourceDetail
)
async def get_diagnostic_source(
    source_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
) -> DiagnosticSourceDetail:
    result = await service.get_diagnostic_source(
        scope=scope, source_id=source_id
    )
    _etag(response, result.row_version)
    return result


@router.patch(
    "/diagnostic-sources/{source_id}", response_model=DiagnosticSourceDetail
)
async def patch_diagnostic_source(
    source_id: UUID,
    body: DiagnosticSourcePatch,
    response: Response,
    service: Service,
    scope: Scope,
    if_match: IfMatch = None,
) -> DiagnosticSourceDetail:
    result = await service.patch_diagnostic_source(
        scope=scope,
        source_id=source_id,
        request=body,
        expected_version=parse_etag(if_match),
    )
    _etag(response, result.row_version)
    return result


@router.delete(
    "/diagnostic-sources/{source_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_diagnostic_source(
    source_id: UUID,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> Response:
    await service.delete_diagnostic_source(
        scope=scope,
        source_id=source_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/diagnostic-sources/{source_id}/connectivity-checks",
    response_model=DiagnosticSourceDetail,
    status_code=status.HTTP_202_ACCEPTED,
)
async def check_diagnostic_source_connectivity(
    source_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> DiagnosticSourceDetail:
    result = await service.check_diagnostic_source_connectivity(
        scope=scope,
        source_id=source_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/diagnostic-sources/{source_id}/webhook-key:rotate",
    response_model=WebhookKeyRotation,
)
async def rotate_webhook_key(
    source_id: UUID,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> WebhookKeyRotation:
    return await service.rotate_webhook_key(
        scope=scope,
        source_id=source_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )


async def _command_diagnostic_source(
    source_id: UUID,
    command: str,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> DiagnosticSourceDetail:
    result = await service.command_diagnostic_source(
        scope=scope,
        source_id=source_id,
        command=command,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/diagnostic-sources/{source_id}/enable",
    response_model=DiagnosticSourceDetail,
)
async def enable_diagnostic_source(
    source_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> DiagnosticSourceDetail:
    return await _command_diagnostic_source(
        source_id, "enable", response, service, scope, idempotency_key, if_match
    )


@router.post(
    "/diagnostic-sources/{source_id}/disable",
    response_model=DiagnosticSourceDetail,
)
async def disable_diagnostic_source(
    source_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> DiagnosticSourceDetail:
    return await _command_diagnostic_source(
        source_id, "disable", response, service, scope, idempotency_key, if_match
    )


@router.get(
    "/diagnostic-sources/{source_id}/target-bindings",
    response_model=tuple[InstanceMappingView, ...],
)
async def list_source_target_bindings(
    source_id: UUID, service: Service, scope: Scope
) -> tuple[InstanceMappingView, ...]:
    return await service.list_source_target_bindings(
        scope=scope, source_id=source_id
    )


@router.post(
    "/diagnostic-sources/{source_id}/instance-discoveries",
    response_model=InstanceDiscoveryPage,
)
async def discover_source_instances(
    source_id: UUID,
    body: InstanceDiscoveryRequest,
    service: Service,
    scope: Scope,
) -> InstanceDiscoveryPage:
    return await service.discover_source_instances(
        scope=scope, source_id=source_id, request=body
    )


@router.post(
    "/diagnostic-sources/{source_id}/instance-mappings",
    response_model=InstanceMappingResult,
    status_code=201,
)
async def map_source_instances(
    source_id: UUID,
    body: InstanceMappingRequest,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> InstanceMappingResult:
    return await service.map_source_instances(
        scope=scope,
        source_id=source_id,
        request=body,
        idempotency_key=idempotency_key,
    )


@router.get(
    "/targets/{target_id}/source-bindings",
    response_model=tuple[SourceBindingView, ...],
)
async def list_source_bindings(
    target_id: UUID, service: Service, scope: Scope
) -> tuple[SourceBindingView, ...]:
    return await service.list_source_bindings(scope=scope, target_id=target_id)


@router.post(
    "/targets/{target_id}/source-bindings",
    response_model=SourceBindingView,
    status_code=201,
)
async def create_source_binding(
    target_id: UUID,
    body: SourceBindingCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> SourceBindingView:
    result = await service.create_source_binding(
        scope=scope,
        target_id=target_id,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.patch(
    "/targets/{target_id}/source-bindings/{binding_id}",
    response_model=SourceBindingView,
)
async def patch_source_binding(
    target_id: UUID,
    binding_id: UUID,
    body: SourceBindingPatch,
    response: Response,
    service: Service,
    scope: Scope,
    if_match: IfMatch = None,
) -> SourceBindingView:
    result = await service.patch_source_binding(
        scope=scope,
        target_id=target_id,
        binding_id=binding_id,
        request=body,
        expected_version=parse_etag(if_match),
    )
    _etag(response, result.row_version)
    return result


@router.delete(
    "/targets/{target_id}/source-bindings/{binding_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_source_binding(
    target_id: UUID,
    binding_id: UUID,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> Response:
    await service.delete_source_binding(
        scope=scope,
        target_id=target_id,
        binding_id=binding_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/targets/{target_id}/source-bindings/{binding_id}/{command}",
    response_model=SourceBindingView,
)
async def command_source_binding(
    target_id: UUID,
    binding_id: UUID,
    command: str,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> SourceBindingView:
    result = await service.command_source_binding(
        scope=scope,
        target_id=target_id,
        binding_id=binding_id,
        command=command,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post("/policies", response_model=PolicyDetail, status_code=201)
async def create_policy(
    body: PolicyCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> PolicyDetail:
    result = await service.create_policy(
        scope=scope,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.get("/policies", response_model=PolicyPage)
async def list_policies(
    service: Service,
    scope: Scope,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> PolicyPage:
    return await service.list_policies(
        scope=scope,
        status=resource_status,
        cursor=cursor,
        limit=limit,
    )


@router.get("/policies/{policy_id}", response_model=PolicyDetail)
async def get_policy(
    policy_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
) -> PolicyDetail:
    result = await service.get_policy(scope=scope, policy_id=policy_id)
    _etag(response, result.row_version)
    return result


@router.post("/policies/{policy_id}/{command}", response_model=PolicyDetail)
async def command_policy(
    policy_id: UUID,
    command: str,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> PolicyDetail:
    result = await service.command_policy(
        scope=scope,
        policy_id=policy_id,
        command=command,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.get(
    "/inspection-check-catalog",
    response_model=InspectionCheckCatalogView,
)
async def get_inspection_check_catalog(
    service: Service,
    _scope: Scope,
) -> InspectionCheckCatalogView:
    return service.get_inspection_check_catalog()


@router.post(
    "/inspection-plans",
    response_model=InspectionPlanDetail,
    status_code=201,
)
async def create_inspection_plan(
    body: InspectionPlanCreate,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
) -> InspectionPlanDetail:
    result = await service.create_inspection_plan(
        scope=scope,
        request=body,
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.get("/inspection-plans", response_model=InspectionPlanPage)
async def list_inspection_plans(
    service: Service,
    scope: Scope,
    resource_status: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None, max_length=2048),
    limit: int = Query(default=50, ge=1, le=200),
) -> InspectionPlanPage:
    return await service.list_inspection_plans(
        scope=scope,
        status=resource_status,
        cursor=cursor,
        limit=limit,
    )


@router.get(
    "/inspection-plans/{plan_id}", response_model=InspectionPlanDetail
)
async def get_inspection_plan(
    plan_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
) -> InspectionPlanDetail:
    result = await service.get_inspection_plan(scope=scope, plan_id=plan_id)
    _etag(response, result.row_version)
    return result


@router.patch(
    "/inspection-plans/{plan_id}", response_model=InspectionPlanDetail
)
async def patch_inspection_plan(
    plan_id: UUID,
    body: InspectionPlanPatch,
    response: Response,
    service: Service,
    scope: Scope,
    if_match: IfMatch = None,
) -> InspectionPlanDetail:
    result = await service.patch_inspection_plan(
        scope=scope,
        plan_id=plan_id,
        request=body,
        expected_version=parse_etag(if_match),
    )
    _etag(response, result.row_version)
    return result


@router.delete(
    "/inspection-plans/{plan_id}",
    status_code=204,
)
async def delete_inspection_plan(
    plan_id: UUID,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> Response:
    await service.delete_inspection_plan(
        scope=scope,
        plan_id=plan_id,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    return Response(status_code=204)


async def _command_inspection_plan(
    plan_id: UUID,
    command: str,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> InspectionPlanDetail:
    result = await service.command_inspection_plan(
        scope=scope,
        plan_id=plan_id,
        command=command,
        expected_version=parse_etag(if_match),
        idempotency_key=idempotency_key,
    )
    _etag(response, result.row_version)
    return result


@router.post(
    "/inspection-plans/{plan_id}/activate",
    response_model=InspectionPlanDetail,
)
async def activate_inspection_plan(
    plan_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> InspectionPlanDetail:
    return await _command_inspection_plan(
        plan_id, "activate", response, service, scope, idempotency_key, if_match
    )


@router.post(
    "/inspection-plans/{plan_id}/pause",
    response_model=InspectionPlanDetail,
)
async def pause_inspection_plan(
    plan_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> InspectionPlanDetail:
    return await _command_inspection_plan(
        plan_id, "pause", response, service, scope, idempotency_key, if_match
    )


@router.post(
    "/inspection-plans/{plan_id}/disable",
    response_model=InspectionPlanDetail,
)
async def disable_inspection_plan(
    plan_id: UUID,
    response: Response,
    service: Service,
    scope: Scope,
    idempotency_key: IdempotencyKey,
    if_match: IfMatch = None,
) -> InspectionPlanDetail:
    return await _command_inspection_plan(
        plan_id, "disable", response, service, scope, idempotency_key, if_match
    )
