"""代码内置的源端备份模板。只生成命令，不读取凭据、不执行工具。"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from re import fullmatch
from uuid import UUID

from aiops_agent.application.data_protection_execution import BackupArtifact, FILE_BACKUP_REFERENCE
from platform_core.contracts.aiops.data_protection import (
    NETWORK_BACKUP_TOOLS, ORACLE_BACKUP_TOOLS, ORACLE_SOURCE_BACKUP_TOOLS,
    ProtectionBackupKind, ProtectionPlanSettings, ProtectionTool,
)


ORACLE_PDB_NAME = r"[A-Z][A-Z0-9_$#]{0,127}"
ORACLE_PDB_GUID = r"[0-9A-F]{32}"
ORACLE_BACKUP_REJECTIONS = {
    "ORACLE_ARCHIVELOG_REQUIRED": "Oracle 未启用 ARCHIVELOG，不能执行在线备份",
    "ORACLE_PDB_SCOPE_REQUIRED": "请重新保存备份计划，确认 Oracle 备份范围",
    "ORACLE_PDB_IDENTITY_UNVERIFIED": "未能核验绑定 PDB 的名称、GUID 和打开状态，请 DBA 核对登记",
    "ORACLE_PDB_LOCAL_UNDO_REQUIRED": "仅备份 PDB 需要启用本地 Undo",
    "ORACLE_CDB_BACKUP_NOT_AUTHORIZED": "DBA 尚未为该 PDB 资源授权整库备份",
    "ORACLE_PDB_DRILL_UNSUPPORTED": "仅 PDB 的备份不能用于当前整库恢复演练",
}


def valid_oracle_pdb_name(name: str) -> bool:
    return bool(fullmatch(ORACLE_PDB_NAME, name) and name not in ("PDB$SEED", "CDB$ROOT"))


@dataclass(frozen=True)
class BackupPreset:
    key: str
    revision: str
    tool_requirement: str


# 只按业务系统登记的精确版本选预设。命令相同可共用生成逻辑，工具版本不能互换。
_NETWORK_ENGINE = {"PG_BASEBACKUP": "POSTGRESQL", "MYSQLDUMP": "MYSQL", "RMAN_REMOTE": "ORACLE"}
_PRESETS = {
    ("RMAN_REMOTE", "19c"): BackupPreset("rman.oracle19c.network-backup", "1", "Oracle 19c SQL*Plus 和 RMAN"),
    ("RMAN_REMOTE", "26ai"): BackupPreset("rman.oracle26ai.network-backup", "1", "Oracle 26ai SQL*Plus 和 RMAN"),
    **{
        (tool, version): BackupPreset(
            f"rman.oracle{version}.{mode}-backup", "1", f"Oracle 服务端 {version} SQL*Plus 和 RMAN",
        )
        for tool, mode in (("RMAN_SCRIPT", "script"), ("RMAN_SSH", "ssh"))
        for version in ("19c", "26ai")
    },
    **{
        ("PG_BASEBACKUP", version): BackupPreset(
            f"pg-basebackup.postgresql{version}.backup", "1", f"PostgreSQL {version} pg_basebackup + pg_verifybackup",
        )
        for version in ("16", "17", "18")
    },
    **{
        ("MYSQLDUMP", version): BackupPreset(
            f"mysqldump.mysql{version.replace('.', '')}.backup", "1", f"MySQL {version} mysqldump",
        )
        for version in ("5.7", "8.4")
    },
    ("RMAN", "19c"): BackupPreset("rman.oracle19c.backup", "1", "Oracle RMAN 19c"),
    ("RMAN", "26ai"): BackupPreset("rman.oracle26ai.backup", "1", "Oracle RMAN 26ai"),
    ("XTRABACKUP", "5.7"): BackupPreset("xtrabackup.mysql57.backup", "1", "Percona XtraBackup 2.4"),
    ("XTRABACKUP", "8.0"): BackupPreset("xtrabackup.mysql80.backup", "1", "Percona XtraBackup 8.0"),
    ("XTRABACKUP", "8.4"): BackupPreset("xtrabackup.mysql84.backup", "1", "Percona XtraBackup 8.4"),
    **{
        ("PGBACKREST", version): BackupPreset(
            "pgbackrest.postgresql.backup", "1", f"支持 PostgreSQL {version} 的 pgBackRest",
        )
        for version in ("16", "17", "18")
    },
}


def network_backup_tool(db_type: str, db_version: str | None) -> str | None:
    return next((tool for tool, engine in _NETWORK_ENGINE.items()
                 if engine == db_type and (tool, db_version) in _PRESETS), None)


def network_backup_versions(tool: str) -> frozenset[str]:
    return frozenset(version for (name, version) in _PRESETS if name == tool and name in _NETWORK_ENGINE)


@dataclass(frozen=True)
class BackupInvocation:
    tool: ProtectionTool
    preset: BackupPreset
    arguments: tuple[str, ...]
    # RMAN 连接由受控适配负责，命令文件中不包含认证材料。
    command_file: str | None
    # 对 RMAN 和 XtraBackup 必须使用每次运行的专属目录。
    output_directory: str | None
    kind: ProtectionBackupKind = "FULL"


def backup_template(tool: ProtectionTool, db_version: str | None) -> BackupPreset | None:
    return _PRESETS.get((tool, db_version))


def backup_storage_key(settings: ProtectionPlanSettings) -> str | None:
    if settings.storage_key:
        return settings.storage_key
    if settings.backup_directory:
        return "directory-" + sha256(settings.backup_directory.encode()).hexdigest()
    if settings.tool in ("PG_BASEBACKUP", "MYSQLDUMP"):
        return "platform-managed"
    return None


def validate_backup_parameters(settings: ProtectionPlanSettings) -> None:
    if settings.tool in (NETWORK_BACKUP_TOOLS | ORACLE_SOURCE_BACKUP_TOOLS) and settings.incremental_enabled:
        raise ValueError("远程备份目前仅支持全量，不支持增量或轮转")
    if settings.oracle_backup_scope is not None and settings.tool not in ORACLE_BACKUP_TOOLS:
        raise ValueError("Oracle 备份范围只适用于 RMAN")
    if settings.oracle_backup_scope == "PDB" and settings.incremental_enabled:
        raise ValueError("仅备份 PDB 目前只支持全量，不支持增量或轮转")
    if settings.tool == "PGBACKREST":
        if not settings.storage_key:
            raise ValueError("pgBackRest 需要已配置的 stanza（使用其 repo1）")
        if settings.backup_directory:
            raise ValueError("pgBackRest 的目录由 stanza 的 repo1 配置管理，不能由备份计划覆盖")
    elif settings.tool not in ("PG_BASEBACKUP", "MYSQLDUMP") and not settings.backup_directory:
        raise ValueError("请填写备份目录")


def render_work_backup(settings, work, *, db_version):
    return render_backup(
        settings, work.run_id, db_version=db_version, kind=work.snapshot.get("backup_kind", "FULL"),
        baseline=work.backup if work.operation == "BACKUP" else None,
        oracle_pdb_name=work.snapshot["approval"]["binding"].get("oracle_pdb_name"),
    )


def render_backup(
    settings: ProtectionPlanSettings, run_id: UUID, *, db_version: str | None,
    kind: ProtectionBackupKind = "FULL", baseline: BackupArtifact | None = None,
    oracle_pdb_name: str | None = None,
) -> BackupInvocation:
    """输入仅为验证后的字段。程序／身份／实际仓库绑定由预检确定。"""
    preset = backup_template(settings.tool, db_version)
    if preset is None:
        raise ValueError("当前数据库版本没有内置备份预设")
    validate_backup_parameters(settings)
    if settings.oracle_backup_scope == "PDB":
        if not oracle_pdb_name or not valid_oracle_pdb_name(oracle_pdb_name):
            raise ValueError("没有已核验的 Oracle PDB 名称")
    elif oracle_pdb_name is not None:
        raise ValueError("Oracle 备份范围与批准的 PDB 不符")
    incremental = kind == "INCREMENTAL"
    if incremental and (
        not settings.incremental_enabled or baseline is None or not baseline.checksum_verified
        or baseline.storage_key != backup_storage_key(settings)
        or (settings.tool != "PGBACKREST" and (
            baseline.kind != "FULL" or not fullmatch(FILE_BACKUP_REFERENCE, baseline.reference)
        ))
    ):
        raise ValueError("缺少已核验的增量基线")
    parallelism = settings.backup_parallelism
    if settings.tool == "PGBACKREST":
        # 首版取已登记的 stanza/repo1。不得临时覆盖仓库路径，否则可能脱离归档链。
        return BackupInvocation(
            settings.tool, preset,
            (f"--stanza={settings.storage_key}", "--repo=1", f"--process-max={parallelism}",
             "--type=incr" if incremental else "--type=full", "backup"),
            None, None, kind,
        )

    reference = f"aiops-{run_id}"
    if settings.tool in NETWORK_BACKUP_TOOLS - {"RMAN_REMOTE", "RMAN_SSH"}:
        if incremental:
            raise ValueError("远程备份只支持全量")
        # 物理默认仓库路径只由 Worker 解析，不进入用户计划或原生命令模板。
        directory = str(PurePosixPath(settings.backup_directory) / reference) if settings.backup_directory else reference
        return BackupInvocation(settings.tool, preset, (), None, directory, kind)
    directory = str(PurePosixPath(settings.backup_directory) / reference)
    if settings.tool == "XTRABACKUP":
        extra = (f"--incremental-basedir={PurePosixPath(settings.backup_directory) / baseline.reference}",) if incremental else ()
        return BackupInvocation(
            settings.tool, preset, ("--backup", f"--target-dir={directory}", f"--parallel={parallelism}", *extra),
            None, directory, kind,
        )

    separator = "-" if settings.tool == "RMAN_REMOTE" else "/"
    channels = [f"  ALLOCATE CHANNEL dp{i} DEVICE TYPE DISK FORMAT '{directory}{separator}%U.bkp';"
                for i in range(1, parallelism + 1)]
    tag = "AIOPS_" + run_id.hex[-24:].upper()
    level = ""
    if settings.incremental_enabled:
        level = " INCREMENTAL LEVEL 1 CUMULATIVE" if incremental else " INCREMENTAL LEVEL 0"
    backup_command = (f"  BACKUP AS BACKUPSET PLUGGABLE DATABASE {oracle_pdb_name} PLUS ARCHIVELOG TAG '{tag}';"
                      if oracle_pdb_name else f"  BACKUP AS BACKUPSET{level} DATABASE TAG '{tag}' PLUS ARCHIVELOG;")
    command_file = "\n".join((
        "RUN {",
        f"  SET CONTROLFILE AUTOBACKUP FORMAT FOR DEVICE TYPE DISK TO '{directory}{separator}%F';",
        *channels,
        backup_command,
        f"  BACKUP CURRENT CONTROLFILE TAG '{tag}';",
        f"  BACKUP SPFILE TAG '{tag}';",
        "}",
        "EXIT;",
        "",
    ))
    return BackupInvocation(settings.tool, preset, (), command_file, directory, kind)

