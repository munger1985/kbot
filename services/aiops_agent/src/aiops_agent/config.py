"""AIOps API、Worker、Scheduler 与 DB Executor 的组合配置。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from platform_core.config import (
    ServiceConfig,
    ServiceDependencyConfig,
    Settings,
    load_settings,
)
from platform_core.dictionary import ModelCategory


class AIOpsApiConfig(ServiceConfig):
    service_name: str = "kbot-aiops-api"
    service_port: int = 18110


class AIOpsRuntimeConfig(BaseModel):
    system_aiops_agent_id: UUID = UUID(
        "019c03b5-4b88-7ab2-8c19-7b6ea34f2a11"
    )

    @model_validator(mode="after")
    def validate_agent_id(self) -> "AIOpsRuntimeConfig":
        for field_name in ("system_aiops_agent_id",):
            if getattr(self, field_name).version != 7:
                raise ValueError(f"{field_name} 必须是 UUIDv7")
        return self


class AIOpsWorkerConfig(ServiceConfig):
    service_name: str = "kbot-aiops-worker"
    service_port: int = 18112
    worker_id: str = Field(
        default="aiops-worker-local", min_length=1, max_length=256
    )
    network_backup_only: bool = Field(default=False, strict=True)
    network_backup_enabled: bool = Field(default=True, strict=True)
    protection_backup_only: bool = Field(default=False, strict=True)
    concurrency: int = Field(default=4, ge=1, le=64)
    claim_interval_seconds: float = Field(default=2.0, ge=0.1, le=60)
    lease_seconds: int = Field(default=120, ge=30, le=3600)
    heartbeat_seconds: int = Field(default=30, ge=1, le=600)


class AIOpsSchedulerConfig(ServiceConfig):
    service_name: str = "kbot-aiops-scheduler"
    service_port: int = 18113
    scheduler_id: str = Field(
        default="aiops-scheduler-local", min_length=1, max_length=256
    )
    scan_interval_seconds: float = Field(default=30, ge=1, le=3600)
    lease_seconds: int = Field(default=120, ge=30, le=3600)
    misfire_grace_seconds: int = Field(default=60, ge=0, le=3600)
    connectivity_check_interval_seconds: int = Field(
        default=3600, ge=300, le=86400
    )
    connectivity_check_jitter_seconds: int = Field(
        default=600, ge=0, le=1800
    )


class AIOpsExecutorConfig(ServiceConfig):
    service_name: str = "kbot-aiops-db-executor"
    service_port: int = 18111
    executor_instance_id: str = Field(
        default="aiops-executor-local", min_length=1, max_length=256
    )
    mutation_enabled: bool = False
    readonly_concurrency: int = Field(default=8, ge=1, le=64)
    mutation_concurrency: int = Field(default=1, ge=1, le=1)
    # 原生 AWR/ASH HTML 报告是受目录和 Grant 双重约束的长查询，硬上限必须覆盖其目录额度。
    statement_timeout_seconds: int = Field(default=180, ge=1, le=3600)
    max_result_rows: int = Field(default=10000, ge=1, le=100000)
    max_result_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1024,
        le=100 * 1024 * 1024,
    )
    max_result_columns: int = Field(default=128, ge=1, le=1024)
    max_cell_chars: int = Field(default=32768, ge=1, le=1_000_000)
    tls_profile_root: str = "/run/secrets/aiops-tls"
    diagnostic_catalog_path: str | None = None
    grant_secret_env: str = "KBOT_AIOPS_DIAGNOSTIC_GRANT_SECRET"
    grant_issuer: str = "kbot-aiops-worker"
    grant_ttl_seconds: int = Field(default=45, ge=5, le=300)
    mutation_grant_secret_env: str = "KBOT_AIOPS_MUTATION_GRANT_SECRET"
    mutation_grant_issuer: str = "kbot-aiops-api"
    mutation_grant_ttl_seconds: int = Field(default=30, ge=5, le=120)


class AIOpsDependencyEndpoints(BaseModel):
    agent_runtime: ServiceDependencyConfig = Field(default_factory=lambda: ServiceDependencyConfig(
        base_url="http://127.0.0.1:18100", audience="kbot-agent-runtime-api", timeout_seconds=120,
    ))
    main_api: ServiceDependencyConfig = Field(default_factory=lambda: ServiceDependencyConfig(
        base_url="http://127.0.0.1:18099", audience="kbot-main-api", timeout_seconds=10,
    ))
    model_embedding: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18091",
            audience="kbot-model-embedding",
            timeout_seconds=300,
        )
    )
    model_serving: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18092",
            audience="kbot-model-llm",
            timeout_seconds=300,
        )
    )
    model_vlm: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18094",
            audience="kbot-model-vlm",
            timeout_seconds=600,
        )
    )
    model_ocr: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18096",
            audience="kbot-model-ocr",
            timeout_seconds=300,
        )
    )
    model_visual: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18093",
            audience="kbot-model-visual",
            timeout_seconds=300,
        )
    )
    knowledge_core: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18090",
            audience="kbot-knowledge-core-api",
            timeout_seconds=120,
        )
    )
    aiops_api: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18110",
            audience="kbot-aiops-api",
            timeout_seconds=120,
        )
    )
    db_executor: ServiceDependencyConfig = Field(
        default_factory=lambda: ServiceDependencyConfig(
            base_url="http://127.0.0.1:18111",
            audience="kbot-aiops-db-executor",
            timeout_seconds=120,
        )
    )

    def model_catalog_dependencies(self) -> dict[int, ServiceDependencyConfig]:
        """按模型类别返回唯一目录归属服务。"""
        return {
            int(ModelCategory.LLM): self.model_serving,
            int(ModelCategory.TXT_EMBEDDING): self.model_embedding,
            int(ModelCategory.IMG_EMBEDDING): self.model_visual,
            int(ModelCategory.VLM): self.model_vlm,
            int(ModelCategory.OCR): self.model_ocr,
        }


class AIOpsLimitsConfig(BaseModel):
    max_input_chars: int = Field(default=32000, ge=1, le=200000)
    max_artifact_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1024,
        le=200 * 1024 * 1024,
    )
    max_tasks_per_run: int = Field(default=64, ge=1, le=512)
    run_timeout_seconds: int = Field(default=3600, ge=60, le=86400)
    conversation_upload_ttl_seconds: int = Field(
        default=86_400, ge=300, le=604_800
    )
    conversation_upload_store_root: str = "/tmp/kbot-aiops-conversation-uploads"


class AIOpsMonitoringConfig(BaseModel):
    catalog_path: str | None = None
    default_window_seconds: int = Field(default=3600, ge=60, le=604800)
    provider_timeout_seconds: float = Field(default=30, ge=1, le=300)
    webhook_replay_seconds: int = Field(default=300, ge=30, le=3600)
    max_webhook_bytes: int = Field(
        default=1024 * 1024, ge=1024, le=20 * 1024 * 1024
    )
    max_response_bytes: int = Field(
        default=5 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024
    )
    payload_store_root: str = "/tmp/kbot-aiops-monitor-payloads"


class AIOpsDiagnosisConfig(BaseModel):
    inspection_sql_review_concurrency: int = Field(default=2, ge=1, le=8)
    interactive_turn_budget_seconds: int = Field(default=90, ge=30, le=600)
    diagnostic_turn_budget_seconds: int = Field(default=240, ge=30, le=600)
    answer_reserve_seconds: int = Field(default=20, ge=5, le=60)
    evidence_assessment_budget_seconds: int = Field(default=15, ge=1, le=60)
    answer_finalize_reserve_seconds: int = Field(default=3, ge=2, le=10)
    sql_selection_ttl_seconds: int = Field(default=86400, ge=60, le=604800)
    max_rounds: int = Field(default=3, ge=1, le=3)
    max_tool_calls: int = Field(default=12, ge=0, le=64)
    max_investigation_replans: int = Field(default=2, ge=0, le=12)
    max_investigation_replan_seconds: int = Field(default=180, ge=1, le=3600)
    max_evidence_facts: int = Field(default=256, ge=1, le=2000)

    @model_validator(mode="after")
    def validate_answer_reserve(self) -> "AIOpsDiagnosisConfig":
        if self.answer_reserve_seconds >= self.interactive_turn_budget_seconds:
            raise ValueError("回答预留时间必须小于交互总预算")
        if self.answer_reserve_seconds >= self.diagnostic_turn_budget_seconds:
            raise ValueError("回答预留时间必须小于诊断总预算")
        if self.answer_finalize_reserve_seconds >= self.answer_reserve_seconds:
            raise ValueError("回答落盘预留时间必须小于回答预留时间")
        return self


class AIOpsManagementConfig(BaseModel):
    cursor_secret_env: str = "KBOT_AIOPS_CURSOR_SECRET"
    webhook_key_secret_env: str = "KBOT_AIOPS_WEBHOOK_KEY_SECRET"
    cursor_ttl_seconds: int = Field(default=900, ge=60, le=86400)
    webhook_key_overlap_seconds: int = Field(
        default=3600, ge=0, le=86400
    )
    agent_execution_enabled: bool = False


from aiops_agent.composition.knowledge_profiles import KnowledgeFoundationConfig


class AIOpsOracleLocalBackupConfig(BaseModel):
    """Worker 合成的 Oracle 运行参数；不从部署 TOML 读取。"""

    target_id: UUID
    worker_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    oracle_home: str = Field(pattern=r"^(/[a-zA-Z0-9_.-]+)+$")
    oracle_sid: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    dbid: int = Field(gt=0, le=4294967295)
    db_unique_name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_$#]{0,63}$")
    backup_root: str = Field(pattern=r"^(/[a-zA-Z0-9_.-]+)+$")
    pdb_guid: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{32}$")
    allow_cdb_backup: bool = Field(default=False, strict=True)


_LocalBackupPath = Annotated[str, Field(pattern=r"^(/[a-zA-Z0-9_.-]+)+$")]


class _AIOpsLocalFileBackupConfig(BaseModel):
    target_id: UUID
    worker_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    executable: _LocalBackupPath
    data_directory: _LocalBackupPath
    backup_root: _LocalBackupPath


class AIOpsPgBackRestConfig(_AIOpsLocalFileBackupConfig):
    tool: Literal["PGBACKREST"]
    config_file: _LocalBackupPath
    stanza: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    socket_directory: _LocalBackupPath
    port: int = Field(default=5432, ge=1, le=65535)
    system_identifier: str = Field(pattern=r"^[1-9][0-9]{0,19}$")


class AIOpsXtraBackupConfig(_AIOpsLocalFileBackupConfig):
    tool: Literal["XTRABACKUP"]
    checksum_executable: _LocalBackupPath
    socket: _LocalBackupPath
    server_uuid: UUID


class _BackupToolEnvironment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backup_root: _LocalBackupPath


class OracleBackupEnvironment(_BackupToolEnvironment):
    oracle_home: _LocalBackupPath
    permit_cdb_from_pdb: bool = Field(default=False, strict=True)


class _FileBackupEnvironment(_BackupToolEnvironment):
    executable: _LocalBackupPath
    data_root: _LocalBackupPath
    socket_root: _LocalBackupPath


class PostgreSQLBackupEnvironment(_FileBackupEnvironment):
    config_file: _LocalBackupPath


class MySQLBackupEnvironment(_FileBackupEnvironment):
    checksum_executable: _LocalBackupPath


class NativeBackupEnvironment(BaseModel):
    """Worker 自己的工具路径与本地权限边界，不包含源库业务信息。"""

    model_config = ConfigDict(extra="forbid")
    oracle: OracleBackupEnvironment | None = None
    postgresql: PostgreSQLBackupEnvironment | None = None
    mysql: MySQLBackupEnvironment | None = None


class NetworkBackupEnvironment(BaseModel):
    """平台执行端共享的工具与本地仓库权限边界，不包含任何目标信息。"""

    model_config = ConfigDict(extra="forbid")
    backup_root: _LocalBackupPath | None = "/var/lib/kbot/aiops-backups"
    postgresql_bin: _LocalBackupPath | None = "/usr/lib/postgresql/16/bin"
    postgresql17_bin: _LocalBackupPath | None = "/usr/lib/postgresql/17/bin"
    postgresql18_bin: _LocalBackupPath | None = "/usr/lib/postgresql/18/bin"
    mysql_bin: _LocalBackupPath | None = "/opt/mysql57/bin"
    mysql84_bin: _LocalBackupPath | None = "/opt/mysql84/bin"
    oracle19_home: _LocalBackupPath = "/opt/oracle/client19"
    oracle26_home: _LocalBackupPath = "/opt/oracle/client26"
    minimum_free_bytes: int = Field(default=1, ge=1)
    oracle_media_root: _LocalBackupPath | None = None
    oracle_tns_admin: _LocalBackupPath | None = None
    oracle_allow_dev_user_home: bool = Field(default=False, strict=True)
    oracle_permit_cdb_from_pdb: bool = Field(default=False, strict=True)

    def client_bin(self, tool: str, version: str) -> str | None:
        return {
            ("PG_BASEBACKUP", "16"): self.postgresql_bin,
            ("PG_BASEBACKUP", "17"): self.postgresql17_bin,
            ("PG_BASEBACKUP", "18"): self.postgresql18_bin,
            ("MYSQLDUMP", "5.7"): self.mysql_bin,
            ("MYSQLDUMP", "8.4"): self.mysql84_bin,
        }.get((tool, version))


class _AIOpsLocalDrillConfig(BaseModel):
    """DBA 已准备的独立本机演练位置；不是普通诊断 Target。"""

    source_target_id: UUID
    machine_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    os_user: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_.-]{0,63}$")
    destination_key: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
    drill_root: _LocalBackupPath
    backup_root: _LocalBackupPath
    required_free_bytes: int = Field(gt=0)
    verification_objects: tuple[
        Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}\.[a-zA-Z_][a-zA-Z0-9_]{0,62}$")], ...
    ] = Field(default=(), max_length=16)


class AIOpsLocalOracleDrillConfig(_AIOpsLocalDrillConfig):
    tool: Literal["RMAN", "RMAN_REMOTE"]
    oracle_home: _LocalBackupPath
    oracle_sid: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    auxiliary_database: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,7}$")


class AIOpsLocalPostgreSQLDrillConfig(_AIOpsLocalDrillConfig):
    tool: Literal["PGBACKREST", "PG_BASEBACKUP"]
    executable: _LocalBackupPath
    postgres_bin: _LocalBackupPath
    system_identifier: str = Field(pattern=r"^[1-9][0-9]{0,19}$")
    verification_database: str = Field(default="postgres", pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


class AIOpsLocalMySQLDrillConfig(_AIOpsLocalDrillConfig):
    tool: Literal["XTRABACKUP", "MYSQLDUMP"]
    executable: _LocalBackupPath
    mysqld_executable: _LocalBackupPath
    server_id: int = Field(gt=0, le=4294967295)
    verification_database: str = Field(default="mysql", pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")


class AIOpsSettings(Settings):
    knowledge: KnowledgeFoundationConfig = Field(default_factory=KnowledgeFoundationConfig)
    native_backup: NativeBackupEnvironment = Field(default_factory=NativeBackupEnvironment)
    network_backup: NetworkBackupEnvironment = Field(default_factory=NetworkBackupEnvironment)
    local_drills: dict[
        UUID, Annotated[
            AIOpsLocalOracleDrillConfig | AIOpsLocalPostgreSQLDrillConfig | AIOpsLocalMySQLDrillConfig,
            Field(discriminator="tool"),
        ]
    ] = Field(default_factory=dict)
    api: AIOpsApiConfig = Field(default_factory=AIOpsApiConfig)
    runtime: AIOpsRuntimeConfig = Field(default_factory=AIOpsRuntimeConfig)
    worker: AIOpsWorkerConfig = Field(default_factory=AIOpsWorkerConfig)
    scheduler: AIOpsSchedulerConfig = Field(
        default_factory=AIOpsSchedulerConfig
    )
    executor: AIOpsExecutorConfig = Field(default_factory=AIOpsExecutorConfig)
    clients: AIOpsDependencyEndpoints = Field(
        default_factory=AIOpsDependencyEndpoints
    )
    limits: AIOpsLimitsConfig = Field(default_factory=AIOpsLimitsConfig)
    monitoring: AIOpsMonitoringConfig = Field(
        default_factory=AIOpsMonitoringConfig
    )
    diagnosis: AIOpsDiagnosisConfig = Field(
        default_factory=AIOpsDiagnosisConfig
    )
    management: AIOpsManagementConfig = Field(
        default_factory=AIOpsManagementConfig
    )

    @model_validator(mode="after")
    def validate_aiops_safety(self) -> "AIOpsSettings":
        if self.network_backup.oracle_allow_dev_user_home and not self.is_development():
            raise ValueError("oracle_allow_dev_user_home 仅限开发环境")
        if self.worker.heartbeat_seconds * 2 >= self.worker.lease_seconds:
            raise ValueError("AIOps Worker heartbeat 必须小于 lease 的一半")
        if self.api.service_name == self.executor.service_name:
            raise ValueError("AIOps API 与 DB Executor 必须使用不同服务身份")
        if self.is_production() and not self.management.cursor_secret_env:
            raise ValueError("生产环境必须配置 AIOps Cursor Secret 环境变量名")
        if self.is_production() and Path(
            self.monitoring.payload_store_root
        ).resolve().is_relative_to(Path("/tmp")):
            raise ValueError("生产环境监控正文存储不能位于 /tmp")
        if self.is_production() and Path(
            self.limits.conversation_upload_store_root
        ).resolve().is_relative_to(Path("/tmp")):
            raise ValueError("生产环境对话上传存储不能位于 /tmp")
        for dependency in (
            self.clients.model_serving,
            self.clients.knowledge_core,
            self.clients.aiops_api,
            self.clients.db_executor,
        ):
            parsed = urlparse(dependency.base_url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    f"AIOps 依赖地址不安全或格式无效：{dependency.base_url}"
                )
        return self


@lru_cache(maxsize=1)
def get_aiops_settings() -> AIOpsSettings:
    return load_settings(AIOpsSettings, service="aiops_agent")
