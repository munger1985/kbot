"""数据保护配置公共契约；不复用诊断身份或人工演练记录。"""

from datetime import date
from re import fullmatch
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_serializer, model_validator

from .host_ssh import HostSshProfileSummary, SshHostKey
from .resource_graph import SshHostAddress, SshHostPort
from .types import AIOpsContract, DatabaseType, UUIDv7, UtcDatetime

ProtectionTool = Literal["RMAN", "RMAN_REMOTE", "RMAN_SCRIPT", "RMAN_SSH", "PGBACKREST", "XTRABACKUP", "PG_BASEBACKUP", "MYSQLDUMP"]
MANAGED_BACKUP_WORKER = "platform-network-backup"
NETWORK_BACKUP_TOOLS = frozenset({"RMAN_REMOTE", "RMAN_SSH", "PG_BASEBACKUP", "MYSQLDUMP"})
ORACLE_SOURCE_BACKUP_TOOLS = frozenset({"RMAN_SCRIPT", "RMAN_SSH"})
ORACLE_BACKUP_TOOLS = ORACLE_SOURCE_BACKUP_TOOLS | {"RMAN", "RMAN_REMOTE"}
ProtectionBackupKind = Literal["FULL", "INCREMENTAL"]
OracleBackupScope = Literal["DATABASE", "PDB"]
ProtectionKey = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")]


class ProtectionSchedule(AIOpsContract):
    timezone: str = Field(min_length=1, max_length=96)
    cron: str | None = Field(default=None, max_length=128)
    once_at: UtcDatetime | None = None

    @model_validator(mode="after")
    def validate_trigger(self):
        if (self.cron is None) == (self.once_at is None):
            raise ValueError("必须选择一次性时间或 Cron，不能同时设置")
        return self


class ProtectionBackupRotation(AIOpsContract):
    timezone: str = Field(min_length=1, max_length=96)
    start_date: date
    cycle_days: int = Field(strict=True, ge=2, le=365)
    full_time: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    incremental_time: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")


BackupLocalPath = Annotated[str, Field(max_length=512, pattern=r"^(/[a-zA-Z0-9_.-]+)+$")]


class _BackupExecution(AIOpsContract):
    worker_id: ProtectionKey


class OracleBackupExecution(_BackupExecution):
    tool: Literal["RMAN"]
    oracle_sid: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    dbid: int = Field(strict=True, gt=0, le=4294967295)
    db_unique_name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_$#]{0,63}$")
    pdb_guid: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{32}$")
    allow_cdb_backup: bool = Field(default=False, strict=True)


class PostgreSQLBackupExecution(_BackupExecution):
    tool: Literal["PGBACKREST"]
    data_directory: BackupLocalPath
    socket_directory: BackupLocalPath
    port: int = Field(default=5432, strict=True, ge=1, le=65535)
    system_identifier: str = Field(pattern=r"^[1-9][0-9]{0,19}$")


class MySQLBackupExecution(_BackupExecution):
    tool: Literal["XTRABACKUP"]
    data_directory: BackupLocalPath
    socket: BackupLocalPath
    server_uuid: Annotated[str, Field(pattern=r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")]


class NetworkBackupExecution(AIOpsContract):
    tool: Literal["PG_BASEBACKUP", "MYSQLDUMP"]
    worker_id: Literal["platform-network-backup"] = MANAGED_BACKUP_WORKER


class NetworkOracleBackupExecution(AIOpsContract):
    tool: Literal["RMAN_REMOTE"]
    worker_id: Literal["platform-network-backup"] = MANAGED_BACKUP_WORKER
    oracle_home: str | None = Field(default=None, max_length=512, pattern=r"^(/opt/oracle)(/[a-zA-Z0-9_.-]+)+/*$")
    root_connect_kind: Literal["SERVICE", "SID"] = "SERVICE"
    root_connect_name: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
    allow_cdb_backup: bool = Field(default=False, strict=True)

    @field_validator("oracle_home")
    @classmethod
    def normalize_oracle_home(cls, value: str | None) -> str | None:
        if value is not None:
            if any(part in (".", "..") for part in value.split("/")):
                raise ValueError("Oracle Home 不允许路径跳转")
            return value.rstrip("/")
        return None


class _OracleSourceBackupExecution(AIOpsContract):
    oracle_sid: str | None = Field(default=None, pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    allow_cdb_backup: bool = Field(default=False, strict=True)


class OracleScriptBackupExecution(_OracleSourceBackupExecution):
    tool: Literal["RMAN_SCRIPT"]


OracleSshDisplayName = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^\S(?:[^\r\n]*\S)?$")]


class OracleSshBackupExecution(_OracleSourceBackupExecution):
    tool: Literal["RMAN_SSH"]
    worker_id: Literal["platform-network-backup"] = MANAGED_BACKUP_WORKER
    ssh_host_id: UUIDv7 | None = None
    ssh_identity_id: UUIDv7 | None = None
    # 仅用于读取和运行原有计划。新备份草稿只接收上面的登记引用。
    ssh_host: SshHostAddress | None = None
    ssh_port: SshHostPort | None = None
    ssh_host_key: SshHostKey | None = None

    @model_validator(mode="after")
    def check_ssh_binding(self):
        if self.ssh_host_id or self.ssh_identity_id:
            if not (self.ssh_host_id and self.ssh_identity_id) or any(
                item is not None for item in (self.ssh_host, self.ssh_port, self.ssh_host_key)
            ):
                raise ValueError("请选择已登记的 SSH 主机及其登录身份")
        elif self.ssh_host and self.ssh_host_key:
            if self.ssh_port is None:
                object.__setattr__(self, "ssh_port", 22)
        else:
            raise ValueError("请选择已登记的 SSH 主机及其登录身份")
        return self

    @model_serializer(mode="wrap")
    def serialize_binding(self, handler):
        data = handler(self)
        unused = ("ssh_host", "ssh_port", "ssh_host_key") if self.ssh_host_id else ("ssh_host_id", "ssh_identity_id")
        for field in unused:
            data.pop(field, None)
        return data


class OracleSshHostCandidate(AIOpsContract):
    host_resource_id: UUIDv7
    display_name: str
    ssh_host: SshHostAddress | None = None
    ssh_port: SshHostPort | None = None
    endpoint_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    ssh_profiles: tuple[HostSshProfileSummary, ...] = ()


class OracleSshHostOption(AIOpsContract):
    host_id: UUIDv7
    host_resource_id: UUIDv7
    display_name: str
    ssh_host: SshHostAddress
    ssh_port: SshHostPort
    fingerprint: str | None = None
    profile_id: UUIDv7 | None = None
    profile_revision: str | None = None


class OracleSshIdentityOption(AIOpsContract):
    identity_id: UUIDv7
    host_id: UUIDv7
    display_name: OracleSshDisplayName
    username: str


class OracleSshCatalog(AIOpsContract):
    candidates: tuple[OracleSshHostCandidate, ...]
    topology_truncated: bool = False
    hosts: tuple[OracleSshHostOption, ...]
    identities: tuple[OracleSshIdentityOption, ...]


class OracleSshProfileBinding(AIOpsContract):
    host: OracleSshHostOption
    identity: OracleSshIdentityOption


class ProtectionBackupSettings(AIOpsContract):
    backup_execution: Annotated[
        OracleBackupExecution | PostgreSQLBackupExecution | MySQLBackupExecution | NetworkBackupExecution |
        NetworkOracleBackupExecution | OracleScriptBackupExecution | OracleSshBackupExecution, Field(discriminator="tool"),
    ] | None = None
    oracle_backup_scope: OracleBackupScope | None = None
    storage_key: ProtectionKey | None = None
    backup_storage_resource_id: UUIDv7 | None = None
    backup_directory: str | None = Field(default=None, max_length=512, pattern=r"^(/[a-zA-Z0-9_.-]+)+/*$")
    retention_days: int | None = Field(default=None, ge=1, le=3650, strict=True)
    backup_parallelism: int = Field(default=1, strict=True, ge=1, le=32)
    backup_schedule: ProtectionSchedule | None = None
    backup_incremental_schedule: ProtectionSchedule | None = None
    backup_rotation: ProtectionBackupRotation | None = None
    backup_timeout_seconds: int | None = Field(default=None, ge=60, le=172800)
    backup_schedule_window_seconds: int | None = Field(default=None, ge=60, le=86400)

    @field_validator("backup_directory")
    @classmethod
    def validate_backup_directory(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.rstrip("/")
        if (
            not fullmatch(r"(/[a-zA-Z0-9_.-]+)+", value) or any(part in {".", ".."} for part in value.split("/"))
        ):
            raise ValueError("备份目录必须是规范绝对路径，不允许路径跳转或命令字符")
        return value

    @model_validator(mode="after")
    def validate_backup_schedule(self):
        full, incremental = self.backup_schedule, self.backup_incremental_schedule
        if self.backup_rotation and (full or incremental):
            raise ValueError("按天轮转不能与备份 Cron 同时设置")
        if any(schedule and schedule.once_at for schedule in (full, incremental)):
            raise ValueError("备份计划须为周期任务")
        if incremental and (full is None or full.timezone != incremental.timezone):
            raise ValueError("混合备份须在同一时区配置全量和增量 Cron")
        return self

    @property
    def backup_scheduled(self) -> bool:
        return self.backup_schedule is not None or self.backup_rotation is not None

    @property
    def incremental_enabled(self) -> bool:
        return self.backup_incremental_schedule is not None or self.backup_rotation is not None


class DrillObjectRule(AIOpsContract):
    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}\.[a-zA-Z_][a-zA-Z0-9_]{0,62}$")
    minimum_rows: int = Field(default=1, strict=True, ge=0, le=1000000)


class DrillEnvironment(AIOpsContract):
    key: ProtectionKey
    tool: ProtectionTool
    instance: str
    path: str
    hostname: str
    available_bytes: int
    required_bytes: int
    objects: tuple[str, ...]
    checked_at: UtcDatetime
    status: str
    authorized: bool = False


class ProtectionPlanSettings(ProtectionBackupSettings):
    drill_rules: tuple[DrillObjectRule, ...] = Field(default=(), max_length=16)
    drill_immediate: bool = False

    @field_validator("drill_rules")
    @classmethod
    def distinct_objects(cls, rules):
        if len({rule.name for rule in rules}) != len(rules):
            raise ValueError("验证对象不可重复")
        return rules

    tool: ProtectionTool
    drill_backup_id: UUIDv7 | None = None
    restore_template_key: ProtectionKey | None = None
    drill_destination_key: ProtectionKey | None = None
    drill_schedule: ProtectionSchedule | None = None
    timeout_seconds: int = Field(default=7200, ge=60, le=172800)
    schedule_window_seconds: int = Field(default=900, ge=60, le=86400)

    @classmethod
    def from_record(cls, record: dict) -> "ProtectionPlanSettings":
        """只读取执行参数；业务恢复目标不从计划存储或运行快照回填。"""
        settings = {key: record[key] for key in cls.model_fields if key in record}
        execution = settings.get("backup_execution")
        if isinstance(execution, dict) and execution.get("tool") in ORACLE_SOURCE_BACKUP_TOOLS:
            # 旧草稿手填的身份不是探测证据，不能用于新脚本或审批。
            settings["backup_execution"] = {key: value for key, value in execution.items()
                                            if key not in {"dbid", "db_unique_name", "pdb_guid"}}
        return cls.model_validate(settings)

    @property
    def effective_backup_timeout(self) -> int:
        return self.backup_timeout_seconds or self.timeout_seconds

    @property
    def effective_backup_window(self) -> int:
        return self.backup_schedule_window_seconds or self.schedule_window_seconds


class ProtectionIdentityInput(AIOpsContract):
    model_config = ConfigDict(hide_input_in_errors=True)
    username: str = Field(min_length=1, max_length=256, repr=False)
    password: str = Field(min_length=1, max_length=4096, repr=False)


class ProtectionBackupIdentityInput(AIOpsContract):
    model_config = ConfigDict(hide_input_in_errors=True)
    auth_mode: Literal["DATABASE_PASSWORD", "ORACLE_OS", "SSH_PRIVATE_KEY"] = "DATABASE_PASSWORD"
    username: str = Field(min_length=1, max_length=256, repr=False)
    password: str | None = Field(default=None, min_length=1, max_length=4096, repr=False)
    private_key: str | None = Field(default=None, min_length=1, max_length=16384, repr=False)

    @model_validator(mode="after")
    def check_auth_mode(self):
        if self.auth_mode == "SSH_PRIVATE_KEY":
            if (self.password is not None or not self.private_key
                or not fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]{0,63}", self.username) or self.username == "root"
                or not fullmatch(r"-----BEGIN OPENSSH PRIVATE KEY-----\r?\n[A-Za-z0-9+/=\r\n]+"
                                 r"-----END OPENSSH PRIVATE KEY-----\s*", self.private_key)):
                raise ValueError("请输入非 root SSH 专用账号及 OpenSSH 私钥")
        elif self.private_key is not None:
            raise ValueError("SSH 私钥只适用于 SSH 备份")
        elif self.auth_mode == "ORACLE_OS":
            if self.password is not None or not fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]{0,63}", self.username):
                raise ValueError("本机 Oracle OS 认证只填写现有的操作系统用户名")
        elif self.password is None:
            raise ValueError("数据库专用身份需要密码")
        return self


class ProtectionPlanSave(AIOpsContract):
    expected_revision: int = Field(ge=0)
    settings: ProtectionPlanSettings
    backup_identity: ProtectionBackupIdentityInput | None = Field(default=None, repr=False)
    restore_identity: ProtectionIdentityInput | None = Field(default=None, repr=False)


class ProtectionBackupSave(AIOpsContract):
    expected_revision: int = Field(ge=0, strict=True)
    settings: ProtectionBackupSettings
    backup_identity: ProtectionBackupIdentityInput | None = Field(default=None, repr=False)


_BACKUP_SAVE_FIELD_HINTS = {
    ("expected_revision",): "计划版本无效，请刷新后重试。",
    ("resource_id",): "数据库资源标识无效，请重新选择数据库。",
    ("settings",): "备份设置无效：请检查备份策略和执行周期是否匹配。",
    ("settings", "backup_directory"): "备份目录须填写绝对路径，不能包含空格、空路径段或路径跳转。",
    ("settings", "backup_storage_resource_id"): "请选择业务系统中已接入的备份存储资产。",
    ("settings", "storage_key"): "pgBackRest stanza 须填写登记的名称，不能填写目录路径。",
    ("settings", "backup_execution"): "备份执行方式无效：检查 Service Name 或 SID；本机方式还须检查执行位置。",
    ("settings", "backup_execution", "RMAN_REMOTE", "oracle_home"): "Oracle Home 须填写 /opt/oracle/ 下的绝对安装路径，不能包含路径跳转。",
    ("settings", "backup_execution", "RMAN_SCRIPT"): "请检查可选的 Oracle SID 覆盖值。",
    ("settings", "backup_execution", "RMAN_SSH"): "请选择已登记的 SSH 主机和该主机的登录身份，并检查可选的 SID。",
    ("settings", "backup_parallelism"): "备份并行度须为 1 至 32 的整数。",
    ("settings", "backup_timeout_seconds"): "执行超时须为 60 至 172800 秒。",
    ("settings", "backup_schedule_window_seconds"): "允许迟到窗口须为 60 至 86400 秒。",
    ("settings", "backup_schedule"): "全量备份周期无效，请检查执行频率、日期、时间和时区。",
    ("settings", "backup_incremental_schedule"): "增量备份周期无效，请检查执行频率、日期、时间和时区。",
    ("settings", "backup_rotation"): "按天轮转设置无效：请检查起始日期、执行时间和 2 至 365 天的轮转周期。",
    ("backup_identity",): "备份身份无效：数据库账号须同时填写用户名和密码；SSH 须填写非 root 账号和 OpenSSH 私钥。",
}


def safe_backup_save_validation_detail(errors) -> str | None:
    """只从已知字段选择固定提示，不回显请求内容、未知字段名或底层校验消息。"""
    messages: list[str] = []
    for item in errors:
        if item.get("type") == "extra_forbidden":
            continue
        location = tuple(item.get("loc", ()))
        if not location or location[0] not in {"body", "path"}:
            continue
        fields = location[1:]
        while fields:
            message = _BACKUP_SAVE_FIELD_HINTS.get(fields)
            if message:
                if message not in messages:
                    messages.append(message)
                break
            fields = fields[:-1]
    return " ".join(messages) or None


class ProtectionBackupScheduleChange(AIOpsContract):
    expected_revision: int = Field(ge=1, strict=True)
    enabled: bool = Field(strict=True)
    action: Literal["SCHEDULE", "CHECK", "FULL", "STOP_EVIDENCE", "REVIEW_STOP"] = "SCHEDULE"
    blocked_run_id: UUIDv7 | None = None
    evidence_ref: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,95}$")
    request_id: UUIDv7 | None = None

    @model_validator(mode="after")
    def check_action(self):
        review = self.action in {"STOP_EVIDENCE", "REVIEW_STOP"}
        if review != bool(self.blocked_run_id) or review != bool(self.evidence_ref):
            raise ValueError("核实占用须同时提供阻塞任务和停止证据单号")
        if self.action == "SCHEDULE":
            if self.request_id is not None:
                raise ValueError("周期操作不能指定运行 ID")
        elif not self.enabled or self.request_id is None:
            raise ValueError("单次操作需要请求 ID 且不能停用")
        return self


class OracleBackupSourceIdentity(AIOpsContract):
    oracle_sid: str | None = Field(default=None, pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    dbid: int | None = Field(default=None, strict=True, gt=0, le=4294967295)
    db_unique_name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_$#]{0,63}$")
    pdb_dbid: int | None = Field(default=None, strict=True, gt=0, le=4294967295)
    pdb_guid: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{32}$")

    @model_validator(mode="after")
    def check_container(self):
        if (self.pdb_guid is None) != (self.pdb_dbid is None) or (self.dbid is None and self.pdb_guid is None):
            raise ValueError("缺少 Oracle 数据库或 PDB 身份")
        return self


class OracleBackupDiscovery(OracleBackupSourceIdentity):
    oracle_sid: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    dbid: int = Field(strict=True, gt=0, le=4294967295)
    profile: str = Field(pattern=r"^[0-9a-f]{64}$")


class OracleBackupScriptRequest(AIOpsContract):
    expected_revision: int = Field(ge=1, strict=True)
    discovery: OracleBackupDiscovery | None = None


class OracleScriptBackupReport(AIOpsContract):
    model_config = ConfigDict(hide_input_in_errors=True)
    format_version: Literal[1]
    profile: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: UUIDv7
    started_at: UtcDatetime
    completed_at: UtcDatetime
    outcome: Literal["VERIFIED", "FAILED"]


class ProtectionDrillScheduleChange(AIOpsContract):
    confirmation_id: UUIDv7 | None = None
    environment_action: Literal["AUTHORIZE", "DISABLE"] | None = None
    environment_key: ProtectionKey | None = None
    stop_run_id: UUIDv7 | None = None

    @model_validator(mode="after")
    def validate_action(self):
        if (bool(self.environment_action) != bool(self.environment_key)
            or (self.confirmation_id and not self.enabled)
            or (self.enabled and (self.stop_run_id or self.environment_action))
            or (self.stop_run_id and self.environment_action)):
            raise ValueError("请单独提交环境管理、演练确认或停止请求")
        return self

    expected_revision: int = Field(ge=1, strict=True)
    enabled: bool = Field(strict=True)


class ProtectionCheck(AIOpsContract):
    area: Literal["DATABASE", "HOST", "STORAGE", "NETWORK_TOOL", "VERIFY"]
    operation: Literal["BACKUP", "DRILL"]
    status: Literal["MISSING", "UNVERIFIED", "PASS"]
    guidance: str


class BackupPreflightIssue(AIOpsContract):
    code: str
    area: Literal["DATABASE", "HOST", "STORAGE", "NETWORK_TOOL", "VERIFY"]
    title: str
    action: str


class OracleBackupScript(AIOpsContract):
    kind: Literal["BACKUP", "SSH_ENTRY", "DISCOVERY", "BLOCKED"]
    filename: str | None = None
    script: str | None = None
    issues: tuple[BackupPreflightIssue, ...] = ()
    source_identity: OracleBackupSourceIdentity | None = None


class ProtectionRunSummary(AIOpsContract):
    trigger: Literal["SCHEDULE", "CHECK", "FULL", "IMPORT"] = "SCHEDULE"
    artifact_reference: str | None = None
    stop_evidence_ref: str | None = None
    drill_candidate: bool = False
    drill_reason: str | None = None
    drill_environment: str | None = None
    drill_coordinate: str | None = None
    drill_stages: tuple[dict[str, str], ...] = ()
    drill_verified_objects: tuple[str, ...] = ()
    drill_isolated: bool = False
    drill_media_verified: bool = False
    drill_shutdown: bool = False
    drill_restore_seconds: int | None = None
    artifact_digest: str | None = None
    expires_at: UtcDatetime | None = None
    source_backup_id: UUIDv7 | None = None
    artifact_bytes: int | None = None
    artifact_tool: ProtectionTool | None = None
    stage: str | None = None
    oracle_backup_scope: OracleBackupScope | None = None
    result_source: Literal["ORACLE_SCRIPT_IMPORT"] | None = None
    run_id: UUIDv7
    operation: Literal["BACKUP", "DRILL"]
    backup_kind: ProtectionBackupKind | None = None
    message: str | None = None
    scheduled_at: UtcDatetime
    completed_at: UtcDatetime | None = None
    claimed_at: UtcDatetime | None = None
    backup_verified: bool | None = None
    status: Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "REJECTED", "SKIPPED", "UNKNOWN"]
    report_id: UUIDv7 | None = None


class ProtectionPreviewDay(AIOpsContract):
    date: date
    backup_at: UtcDatetime | None = None
    backup_kind: ProtectionBackupKind | None = None
    backup_count: int = Field(default=0, ge=0)
    drill_at: UtcDatetime | None = None
    drill_count: int = Field(default=0, ge=0)


class ProtectionSchedulePreview(AIOpsContract):
    timezone: str
    days: tuple[ProtectionPreviewDay, ...]


class BackupWorkerOption(AIOpsContract):
    worker_id: UUIDv7
    display_name: str
    online: bool


MySQLPitrSourceScope = Literal["UNVERIFIED", "SHARED", "EXCLUSIVE"]


class ProtectionPlanView(AIOpsContract):
    oracle_backup_source_identity: OracleBackupSourceIdentity | None = None
    can_edit_backup: bool = False
    available_network_backup_tool: Literal["PG_BASEBACKUP", "MYSQLDUMP", "RMAN_REMOTE"] | None = None
    oracle_source_backup_available: bool = False
    oracle_container_scope: Literal["CDB_ROOT", "PDB", "NON_CDB"] | None = None
    oracle_pdb_name: str | None = None
    resource_id: UUIDv7
    db_type: DatabaseType
    db_version: str | None = None
    db_role: str
    status: Literal["NOT_ENROLLED", "DRAFT", "SCHEDULED"]
    revision: int = Field(ge=0)
    settings: ProtectionPlanSettings
    has_backup_identity: bool = False
    has_restore_identity: bool = False
    readiness: tuple[ProtectionCheck, ...]
    backup_template_key: str | None = None
    backup_template_version: str | None = None
    backup_tool_requirement: str | None = None
    next_backup_at: UtcDatetime | None = None
    next_drill_at: UtcDatetime | None = None
    schedule_preview: ProtectionSchedulePreview | None = None
    backup_preflight_status: Literal["PENDING", "REJECTED"] | None = None
    backup_preflight_message: str | None = None
    backup_preflight_issues: tuple[BackupPreflightIssue, ...] = ()
    mysql_pitr_source_scope: MySQLPitrSourceScope | None = None
    backup_workers: tuple[BackupWorkerOption, ...] = ()
    drill_preflight_reason: str | None = None
    drill_preflight_status: Literal["PENDING", "REJECTED", "READY"] | None = None
    drill_confirmation_id: UUIDv7 | None = None
    drill_environments: tuple[DrillEnvironment, ...] = ()
    backup_sets: tuple[ProtectionRunSummary, ...] = ()
    drill_history: tuple[ProtectionRunSummary, ...] = ()
    drill_total: int | None = None
    recent_runs: tuple[ProtectionRunSummary, ...] = ()
