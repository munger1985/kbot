"""业务系统资源图谱的共享 Wire 契约。"""

from __future__ import annotations

from ipaddress import IPv6Address
from re import fullmatch
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .configuration import SourceBindingCreate, SourceBindingView, TargetCreate, TargetEndpoint
from .workload import WorkloadPolicy
from .exadata import ExadataComponentImport
from .types import AIOpsContract, CursorPage, DatabaseType, JsonObject, PUBLIC_SCHEMA_VERSION, UUIDv7, UtcDatetime


ArchitectureLayerKey = Literal["ACCESS", "APPLICATION", "MIDDLEWARE", "DATA", "INFRASTRUCTURE"]
ResourceIdentityKind = Literal["STABLE", "DISCOVERED", "EPHEMERAL"]
ResourceLifecycleStatus = Literal["DISCOVERED", "ACTIVE", "INACTIVE", "RETIRED"]
SystemResourceStatus = Literal["ACTIVE", "REMOVED"]
RelationOrigin = Literal["MANUAL", "DISCOVERY", "IMPORT"]
RelationConfirmationStatus = Literal["SUGGESTED", "CONFIRMED", "REJECTED"]
RelationVerificationStatus = Literal["UNKNOWN", "MATCHED", "DRIFTED", "UNREACHABLE"]
ResourceCommitMode = Literal["NEW"]
DraftMode = Literal["CREATE", "EDIT"]
DraftStep = Literal["BUSINESS_INFO", "SYSTEM_COMPOSITION", "TOPOLOGY_CONFIRMATION"]
DraftStatus = Literal["ACTIVE", "COMMITTED", "ABANDONED", "EXPIRED"]
SSH_HOST_RESOURCE_TYPES = frozenset({"PHYSICAL_SERVER", "VIRTUAL_MACHINE"})
SshHostAddress = Annotated[str, Field(pattern=r"^(?:[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}|[a-fA-F0-9:]{2,45})$")]
SshHostPort = Annotated[int, Field(strict=True, ge=1, le=65535)]


class ComputeSshEndpoint(AIOpsContract):
    ssh_host: SshHostAddress
    ssh_port: SshHostPort = 22


def compute_ssh_endpoint(resource_type: str, attributes: JsonObject | None) -> ComputeSshEndpoint | None:
    attributes = attributes or {}
    address, port = attributes.get("ssh_address"), attributes.get("ssh_port")
    if address in (None, "") and port in (None, ""):
        return None
    if resource_type not in SSH_HOST_RESOURCE_TYPES:
        raise ValueError("SSH 入口只能配置在物理服务器或虚拟机资源上")
    if not isinstance(address, str) or not address.strip():
        raise ValueError("请填写 SSH 地址")
    if port in (None, ""):
        port = 22
    elif isinstance(port, str) and fullmatch(r"[0-9]{1,5}", port.strip()):
        port = int(port)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("SSH 端口须为 1 至 65535 的整数")
    address = address.strip()
    try:
        if ":" in address:
            IPv6Address(address)
        return ComputeSshEndpoint(ssh_host=address, ssh_port=port)
    except ValueError:
        raise ValueError("SSH 地址须为主机名或 IP，不包含端口或协议") from None


class BusinessSystemInfoInput(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    display_name: str = Field(min_length=1, max_length=256)
    environment: Literal["PROD", "STG", "DEV"]
    importance_level: int = Field(default=3, ge=1, le=5)
    responsibility_group_id: UUIDv7
    description: str | None = Field(default=None, max_length=1000)
    rto_seconds: int | None = Field(default=None, gt=0, le=31536000, strict=True)
    rpo_seconds: int | None = Field(default=None, ge=0, le=31536000, strict=True)


class BusinessSystemInfoPatch(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    display_name: str | None = Field(default=None, min_length=1, max_length=256)
    environment: Literal["PROD", "STG", "DEV"] | None = None
    importance_level: int | None = Field(default=None, ge=1, le=5)
    responsibility_group_id: UUIDv7 | None = None
    description: str | None = Field(default=None, max_length=1000)
    rto_seconds: int | None = Field(default=None, gt=0, le=31536000, strict=True)
    rpo_seconds: int | None = Field(default=None, ge=0, le=31536000, strict=True)


class BusinessSystemLifecycleCommand(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    reason: str | None = Field(default=None, max_length=1000)
    restore_schedules: bool = False


class ResourceTypeSummary(AIOpsContract):
    resource_type_key: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=128)
    count: int = Field(ge=0)


class ResourceMonitoringInput(AIOpsContract):
    """资源的监控映射；候选引用必须由服务端签发。"""

    source_id: UUIDv7
    candidate_ref: str | None = Field(default=None, min_length=1, max_length=8192)
    component_manifest: tuple["ExadataComponentImport", ...] = Field(default=(), max_length=64)
    source_binding: SourceBindingCreate | None = None

    @model_validator(mode="after")
    def validate_mapping_mode(self) -> "ResourceMonitoringInput":
        if (self.candidate_ref is None) == (self.source_binding is None):
            raise ValueError("监控映射必须且只能使用发现候选或稳定定位配置之一")
        if self.source_binding is not None and self.source_binding.source_id != self.source_id:
            raise ValueError("监控映射的 Source ID 不一致")
        return self


class DatabaseResourceCommit(AIOpsContract):
    target: TargetCreate
    monitoring: ResourceMonitoringInput


class BusinessSystemResourceCommit(AIOpsContract):
    """Wizard 草稿中的资源；draft_resource_id 由客户端生成但不向用户展示。"""

    draft_resource_id: UUIDv7
    mode: ResourceCommitMode = "NEW"
    resource_type_key: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$")
    display_name: str = Field(min_length=1, max_length=256)
    identity_kind: ResourceIdentityKind = "STABLE"
    owner_group_id: UUIDv7
    architecture_layer_key: ArchitectureLayerKey
    responsibility_group_id: UUIDv7 | None = None
    location_name: str | None = Field(default=None, max_length=256)
    display_order: int = Field(default=0, ge=0, le=1_000_000)
    attributes: JsonObject = Field(default_factory=dict)
    database: DatabaseResourceCommit | None = None
    monitoring: ResourceMonitoringInput | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> "BusinessSystemResourceCommit":
        if self.resource_type_key == "EXADATA" and self.architecture_layer_key != "INFRASTRUCTURE":
            raise ValueError("Exadata 一体机必须位于基础设施层")
        if self.resource_type_key == "DATABASE" and self.database is None:
            raise ValueError("新数据库资源必须提交数据库连接配置")
        if self.resource_type_key != "DATABASE" and self.database is not None:
            raise ValueError("非数据库资源不能提交数据库连接配置")
        if self.resource_type_key == "DATABASE" and self.monitoring is not None:
            raise ValueError("数据库监控映射应提交在 database.monitoring 中")
        compute_ssh_endpoint(self.resource_type_key, self.attributes)
        return self


class RelationParticipantCommit(AIOpsContract):
    draft_resource_id: UUIDv7
    participant_role: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$")
    display_order: int = Field(default=0, ge=0, le=1_000_000)


class ResourceRelationCommit(AIOpsContract):
    draft_relation_id: UUIDv7
    relation_type_key: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$")
    display_name: str | None = Field(default=None, max_length=256)
    responsibility_group_id: UUIDv7 | None = None
    origin: RelationOrigin = "MANUAL"
    confirmation_status: RelationConfirmationStatus = "CONFIRMED"
    attributes: JsonObject = Field(default_factory=dict)
    participants: tuple[RelationParticipantCommit, ...] = Field(min_length=2, max_length=10_000)

    @model_validator(mode="after")
    def validate_participants(self) -> "ResourceRelationCommit":
        resource_ids = [item.draft_resource_id for item in self.participants]
        if len(resource_ids) != len(set(resource_ids)):
            raise ValueError("同一资源不能在一个关系中重复出现")
        return self


class ResourceMonitoringPatch(ResourceMonitoringInput):
    """更新选定映射；未指定原绑定时只允许新增。"""

    binding_id: UUIDv7 | None = None
    binding_row_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_binding_version(self) -> "ResourceMonitoringPatch":
        if (self.binding_id is None) != (self.binding_row_version is None):
            raise ValueError("修改监控映射必须同时提交绑定 ID 和版本")
        return self


class DatabaseResourcePatch(AIOpsContract):
    version_code: str | None = Field(default=None, min_length=1, max_length=64)
    environment: Literal["PROD", "STG", "DEV"] | None = None
    deployment_type: Literal["SINGLE_INSTANCE", "RAC"] | None = None
    rac_node_number: int | None = Field(default=None, ge=1, le=1024)
    db_role: Literal["PRIMARY", "STANDBY", "UNKNOWN"] | None = None
    endpoint: TargetEndpoint | None = None
    oracle_container_scope: Literal["CDB_ROOT", "PDB", "NON_CDB"] | None = None
    oracle_pdb_name: str | None = Field(default=None, min_length=1, max_length=128)
    diagnostic_username: str | None = Field(default=None, min_length=1, max_length=256)
    diagnostic_password: str | None = Field(default=None, min_length=1, max_length=4096, repr=False)
    monitoring: ResourceMonitoringPatch | None = None
    workload_snapshot_policy: WorkloadPolicy | None = None
    target_row_version: int | None = Field(default=None, ge=1)
    business_system_id: UUIDv7 | None = None
    system_resource_id: UUIDv7 | None = None

    @model_validator(mode="after")
    def validate_workload_version(self) -> "DatabaseResourcePatch":
        fields = (self.target_row_version, self.business_system_id, self.system_resource_id)
        scoped_change = self.workload_snapshot_policy is not None or bool(
            self.model_fields_set & {"endpoint", "oracle_container_scope", "oracle_pdb_name", "diagnostic_username", "diagnostic_password", "monitoring"}
        )
        if (not scoped_change and any(value is not None for value in fields)) or (scoped_change and any(value is None for value in fields)):
            raise ValueError("修改数据库连接、监控映射或采集策略必须同时提交 Target 版本和业务系统资源")
        for name in ("endpoint", "diagnostic_username", "diagnostic_password", "monitoring"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} 不能显式清空")
        return self


class ManagedResourcePatch(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    display_name: str | None = Field(default=None, min_length=1, max_length=256)
    owner_group_id: UUIDv7 | None = None
    location_name: str | None = Field(default=None, max_length=256)
    lifecycle_status: ResourceLifecycleStatus | None = None
    attributes: JsonObject | None = None
    database: DatabaseResourcePatch | None = None
    monitoring: ResourceMonitoringPatch | None = None
    business_system_id: UUIDv7 | None = None
    system_resource_id: UUIDv7 | None = None


class BusinessSystemResourcePatch(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    architecture_layer_key: ArchitectureLayerKey | None = None
    responsibility_group_id: UUIDv7 | None = None
    display_order: int | None = Field(default=None, ge=0, le=1_000_000)


class RelationParticipantInput(AIOpsContract):
    system_resource_id: UUIDv7
    participant_role: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$")
    display_order: int = Field(default=0, ge=0, le=1_000_000)


class ResourceRelationInputV2(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    relation_type_key: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$")
    display_name: str | None = Field(default=None, max_length=256)
    responsibility_group_id: UUIDv7 | None = None
    origin: RelationOrigin = "MANUAL"
    confirmation_status: RelationConfirmationStatus = "CONFIRMED"
    attributes: JsonObject = Field(default_factory=dict)
    participants: tuple[RelationParticipantInput, ...] = Field(min_length=2, max_length=10_000)

    @model_validator(mode="after")
    def validate_participants(self) -> "ResourceRelationInputV2":
        ids = [item.system_resource_id for item in self.participants]
        if len(ids) != len(set(ids)):
            raise ValueError("同一资源不能在一个关系中重复出现")
        return self


class ResourceRelationPatchV2(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    display_name: str | None = Field(default=None, max_length=256)
    responsibility_group_id: UUIDv7 | None = None
    confirmation_status: RelationConfirmationStatus | None = None
    attributes: JsonObject | None = None
    participants: tuple[RelationParticipantInput, ...] | None = Field(default=None, min_length=2, max_length=10_000)

    @model_validator(mode="after")
    def validate_participants(self) -> "ResourceRelationPatchV2":
        if self.participants is not None:
            ids = [item.system_resource_id for item in self.participants]
            if len(ids) != len(set(ids)):
                raise ValueError("同一资源不能在一个关系中重复出现")
        return self


class BusinessSystemResourceGraphCommit(AIOpsContract):
    """原子创建业务系统、资源、内部 Target、监控映射和多参与者关系。"""

    schema_version: str = PUBLIC_SCHEMA_VERSION
    system: BusinessSystemInfoInput
    resources: tuple[BusinessSystemResourceCommit, ...] = Field(min_length=1, max_length=10_000)
    relations: tuple[ResourceRelationCommit, ...] = Field(default=(), max_length=20_000)

    @model_validator(mode="after")
    def validate_references(self) -> "BusinessSystemResourceGraphCommit":
        draft_ids = [item.draft_resource_id for item in self.resources]
        if len(draft_ids) != len(set(draft_ids)):
            raise ValueError("草稿资源引用不能重复")
        relation_ids = [item.draft_relation_id for item in self.relations]
        if len(relation_ids) != len(set(relation_ids)):
            raise ValueError("草稿关系引用不能重复")
        known = set(draft_ids)
        resource_types = {item.draft_resource_id: item.resource_type_key for item in self.resources}
        for relation in self.relations:
            if relation.relation_type_key == "USES_EXADATA":
                if sorted(item.participant_role for item in relation.participants) != ["DATABASE", "EXADATA"]:
                    raise ValueError("USES_EXADATA 需要一个数据库和一个 Exadata 整机")
                if any(resource_types.get(item.draft_resource_id) != item.participant_role for item in relation.participants):
                    raise ValueError("USES_EXADATA 参与者类型与角色不一致")
        if any(participant.draft_resource_id not in known for relation in self.relations for participant in relation.participants):
            raise ValueError("资源关系引用了不在当前业务系统草稿中的资源")
        return self


class BusinessSystemDraftCreate(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    mode: DraftMode = "CREATE"
    business_system_id: UUIDv7 | None = None
    current_step: DraftStep = "BUSINESS_INFO"
    payload: JsonObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_mode(self) -> "BusinessSystemDraftCreate":
        if (self.mode == "EDIT") != (self.business_system_id is not None):
            raise ValueError("编辑草稿必须且只能指定业务系统")
        return self


class BusinessSystemDraftSave(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    revision: int = Field(ge=1)
    current_step: DraftStep
    payload: JsonObject = Field(default_factory=dict)


class BusinessSystemDraftView(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    draft_id: UUIDv7
    mode: DraftMode
    business_system_id: UUIDv7 | None = None
    current_step: DraftStep
    revision: int = Field(ge=1)
    status: DraftStatus
    payload: JsonObject = Field(default_factory=dict)
    expires_at: UtcDatetime
    created_at: UtcDatetime
    updated_at: UtcDatetime


class BusinessSystemDraftSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    draft_id: UUIDv7
    mode: DraftMode
    business_system_id: UUIDv7 | None = None
    current_step: DraftStep
    revision: int = Field(ge=1)
    status: DraftStatus
    display_name: str
    environment: str | None = None
    importance_level: int | None = None
    responsibility_group_id: UUIDv7 | None = None
    resource_count: int = Field(default=0, ge=0)
    updated_at: UtcDatetime


class BusinessSystemDraftPage(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[BusinessSystemDraftSummary, ...] = ()
    total: int = Field(ge=0)


class ResourceDiscoveryRequest(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    connector_type: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z][A-Z0-9_]*$")
    credential_id: UUIDv7 | None = None
    request: JsonObject = Field(default_factory=dict)


class ResourceDiscoveryJobView(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    discovery_job_id: UUIDv7
    draft_id: UUIDv7
    connector_type: str
    status: Literal["PENDING", "RUNNING", "SUCCEEDED", "PARTIAL", "FAILED"]
    result: JsonObject | None = None
    error_code: str | None = None
    started_at: UtcDatetime | None = None
    completed_at: UtcDatetime | None = None
    created_at: UtcDatetime


class DatabaseResourceView(AIOpsContract):
    target_id: UUIDv7
    target_row_version: int | None = Field(default=None, ge=1)
    monitoring_bindings: tuple[SourceBindingView, ...] = ()
    db_type: DatabaseType
    version_code: str
    environment: str
    deployment_type: Literal["SINGLE_INSTANCE", "RAC"]
    rac_node_number: int | None = Field(default=None, ge=1, le=1024)
    db_role: str
    connectivity_status: str
    monitoring_ready: bool
    endpoint: TargetEndpoint | None = None
    oracle_container_scope: str | None = None
    oracle_pdb_name: str | None = None
    diagnostic_username: str | None = Field(default=None, max_length=256)


class ManagedResourceView(AIOpsContract):
    resource_id: UUIDv7
    resource_code: str | None = None
    resource_type_key: str
    display_name: str
    identity_kind: ResourceIdentityKind
    lifecycle_status: ResourceLifecycleStatus
    owner_group_id: UUIDv7
    location_name: str | None = None
    row_version: int = Field(ge=1)
    database: DatabaseResourceView | None = None
    monitoring_bindings: tuple[SourceBindingView, ...] = ()
    attributes: JsonObject = Field(default_factory=dict)


class BusinessSystemResourceView(AIOpsContract):
    system_resource_id: UUIDv7
    business_system_id: UUIDv7
    architecture_layer_key: ArchitectureLayerKey
    responsibility_group_id: UUIDv7 | None = None
    effective_responsibility_group_id: UUIDv7
    display_order: int = Field(ge=0)
    status: SystemResourceStatus
    row_version: int = Field(ge=1)
    resource: ManagedResourceView


class RelationParticipantView(AIOpsContract):
    participant_id: UUIDv7
    system_resource_id: UUIDv7
    resource_id: UUIDv7
    participant_role: str
    display_order: int = Field(ge=0)


class ResourceRelationViewV2(AIOpsContract):
    relation_id: UUIDv7
    business_system_id: UUIDv7
    relation_type_key: str
    display_name: str | None = None
    responsibility_group_id: UUIDv7 | None = None
    origin: RelationOrigin
    confirmation_status: RelationConfirmationStatus
    verification_status: RelationVerificationStatus
    attributes: JsonObject = Field(default_factory=dict)
    participants: tuple[RelationParticipantView, ...]
    row_version: int = Field(ge=1)


class ResourceGraphValidationIssue(AIOpsContract):
    severity: Literal["BLOCKING", "WARNING"]
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=1000)
    resource_id: UUIDv7 | None = None
    relation_id: UUIDv7 | None = None


class BusinessSystemResourceGraphDetail(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    business_system_id: UUIDv7
    system_code: str
    display_name: str
    environment: str
    importance_level: int = Field(ge=1, le=5)
    responsibility_group_id: UUIDv7
    description: str | None = None
    rto_seconds: int | None = Field(default=None, gt=0, le=31536000, strict=True)
    rpo_seconds: int | None = Field(default=None, ge=0, le=31536000, strict=True)
    status: Literal["DRAFT", "ENABLED", "DISABLED"]
    protection_status: Literal["UNCONFIGURED", "PARTIAL", "CONFIGURED"]
    resource_count: int = Field(ge=0)
    resource_type_summary: tuple[ResourceTypeSummary, ...] = ()
    architecture_labels: tuple[str, ...] = ()
    resources: tuple[BusinessSystemResourceView, ...] = ()
    relations: tuple[ResourceRelationViewV2, ...] = ()
    validation_issues: tuple[ResourceGraphValidationIssue, ...] = ()
    row_version: int = Field(ge=1)
    created_at: UtcDatetime
    updated_at: UtcDatetime


class BusinessSystemResourceGraphSummary(AIOpsContract):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    business_system_id: UUIDv7
    system_code: str
    display_name: str
    environment: str
    importance_level: int = Field(ge=1, le=5)
    responsibility_group_id: UUIDv7
    status: Literal["DRAFT", "ENABLED", "DISABLED"]
    protection_status: Literal["UNCONFIGURED", "PARTIAL", "CONFIGURED"]
    resource_count: int = Field(ge=0)
    resource_type_summary: tuple[ResourceTypeSummary, ...] = ()
    architecture_labels: tuple[str, ...] = ()
    row_version: int = Field(ge=1)
    updated_at: UtcDatetime


class BusinessSystemResourceGraphPage(CursorPage):
    schema_version: str = PUBLIC_SCHEMA_VERSION
    items: tuple[BusinessSystemResourceGraphSummary, ...] = ()


class TopologyResourceNode(AIOpsContract):
    system_resource_id: UUIDv7
    resource_id: UUIDv7
    resource_code: str | None = None
    display_name: str
    resource_type_key: str
    architecture_layer_key: ArchitectureLayerKey
    lifecycle_status: ResourceLifecycleStatus


class TopologyRelationNode(AIOpsContract):
    relation_id: UUIDv7
    relation_type_key: str
    display_name: str | None = None
    verification_status: RelationVerificationStatus


class TopologyParticipantEdge(AIOpsContract):
    participant_id: UUIDv7
    relation_id: UUIDv7
    system_resource_id: UUIDv7
    participant_role: str


class TopologySubgraph(AIOpsContract):
    business_system_id: UUIDv7
    resources: tuple[TopologyResourceNode, ...] = ()
    relations: tuple[TopologyRelationNode, ...] = ()
    participants: tuple[TopologyParticipantEdge, ...] = ()
    truncated: bool = False
    next_cursor: str | None = None
