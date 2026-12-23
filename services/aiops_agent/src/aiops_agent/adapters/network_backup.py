"""通过已登记的 Target 使用固定原生客户端备份，不访问源库文件或 Docker。"""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import signal
import tarfile
from tempfile import TemporaryDirectory
from uuid import UUID

from aiops_agent.adapters.file_local_backup import TOOL_ENV, _local_path
from aiops_agent.adapters.oracle_network_backup import OracleNetworkBackup

from aiops_agent.application.data_protection_backup import (
    backup_storage_key, backup_template, network_backup_versions, render_work_backup, validate_backup_parameters,
)
from aiops_agent.application.data_protection_execution import BackupArtifact, DrillRejected
from aiops_agent.application.data_protection_jobs import ApprovedProtection, BackupResult, _snapshot_binding
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError
from aiops_agent.config import NetworkBackupEnvironment
from platform_core.contracts.aiops.configuration import TargetEndpoint
from platform_core.contracts.aiops.data_protection import (
    MANAGED_BACKUP_WORKER, MySQLPitrSourceScope, NetworkBackupExecution, ProtectionPlanSettings,
)

_PG_QUERY = """
SELECT current_setting('server_version_num'), pg_is_in_recovery(), rolreplication, rolsuper,
       current_setting('wal_level'), current_setting('max_wal_senders'),
       current_setting('max_replication_slots'),
       (SELECT count(*) FROM pg_tablespace WHERE spcname NOT IN ('pg_default', 'pg_global'))
FROM pg_roles WHERE rolname=current_user
"""
_DUMP_OPTIONS = (
    "--single-transaction", "--quick", "--skip-lock-tables", "--no-tablespaces",
    "--set-gtid-purged=OFF", "--hex-blob", "--routines", "--events", "--triggers",
)
_MYSQL_PRIVILEGES = {"SELECT": "MYSQL_BACKUP_SELECT", "SHOW VIEW": "MYSQL_BACKUP_SHOW_VIEW",
                     "TRIGGER": "MYSQL_BACKUP_TRIGGER", "EVENT": "MYSQL_BACKUP_EVENT"}
_ENGINES = {"PG_BASEBACKUP": ("POSTGRESQL", ("psql", "pg_basebackup", "pg_verifybackup", "pg_waldump", "pg_controldata")),
            "MYSQLDUMP": ("MYSQL", ("mysql", "mysqldump"))}
_MYSQL_SYSTEM_DATABASES = ("mysql", "information_schema", "performance_schema", "sys")
_MYSQL_GRANT = re.compile(r"^GRANT ([A-Z_, ]+) ON (.+?) TO ")
_MYSQL_SCOPE_REVOKE = re.compile(r"^REVOKE ([A-Z_, ]+) ON (.+?) FROM ")


@dataclass(frozen=True)
class _Source:
    target_id: object
    revision: int
    profile: TargetEndpoint | None
    credential_revision: str | None
    username: str | None = field(repr=False)
    password: str | None = field(repr=False)
    container_scope: str | None = None
    pdb_name: str | None = None
    version: str | None = None


async def _run(executable, args, *, env=None, output=None, script=None, cwd=None):
    process = await asyncio.create_subprocess_exec(
        executable, *args, env=TOOL_ENV | (env or {}), cwd=cwd,
        start_new_session=True,
        stdin=asyncio.subprocess.PIPE if script is not None else asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        stdout=output if output is not None else asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await process.communicate(script.encode() if script is not None else None)
    except asyncio.CancelledError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
        raise
    return process.returncode, (stdout or b"").decode(errors="replace"), stderr.decode(errors="replace")


@contextmanager
def _authentication(source: _Source, tool: str):
    """私有临时文件；诊断或作业结束后清理，不继承其他认证环境。"""
    profile = source.profile
    with TemporaryDirectory(prefix="aiops-backup-auth-") as directory:
        path = Path(directory) / "client"
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            if tool == "PG_BASEBACKUP":
                def escape(value):
                    return value.replace("\\", "\\\\").replace(":", "\\:")
                file.write(":".join(escape(s) for s in (
                    profile.host, str(profile.port), "*", source.username, source.password,
                )) + "\n")
            else:
                def quote(value):
                    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
                file.write(f"[client]\nuser={quote(source.username)}\npassword={quote(source.password)}\n")
        if tool == "PG_BASEBACKUP":
            env = {"PGPASSFILE": str(path), "PGHOST": profile.host, "PGPORT": str(profile.port),
                   "PGUSER": source.username, "PGCONNECT_TIMEOUT": "4",
                   "PGSSLMODE": "verify-full" if profile.tls_enabled else "disable"}
            if profile.tls_enabled:
                env["PGSSLROOTCERT"] = "/etc/ssl/certs/ca-certificates.crt"
            yield (), env
        else:
            args = (f"--defaults-file={path}", "--protocol=TCP", f"--host={profile.host}", f"--port={profile.port}",
                    "--ssl-mode=VERIFY_IDENTITY" if profile.tls_enabled else "--ssl-mode=DISABLED")
            if profile.tls_enabled:
                args += ("--ssl-ca=/etc/ssl/certs/ca-certificates.crt",)
            yield args, {}


def _mysql_grants(lines, database, *, version):
    """全库范围授权检查，防止有对象不可见却以空导出通过。"""
    result, routines = set(), False
    revoked = set()
    schema_scope = f"{database}.*"
    for line in lines:
        match = _MYSQL_GRANT.match(line)
        if not match:
            if version == "8.4" and (restriction := _MYSQL_SCOPE_REVOKE.match(line)):
                scope = restriction[2].replace("`", "").replace("\\_", "_")
                if scope == schema_scope:
                    revoked.update(item.strip() for item in restriction[1].split(","))
            continue
        privileges = {part.strip() for part in match[1].split(",")}
        scope = match[2].replace("`", "").replace("\\_", "_")
        if "ALL PRIVILEGES" in privileges:
            privileges.update(_MYSQL_PRIVILEGES)
        if scope in ("*.*", schema_scope):
            result.update(privileges)
        if version == "5.7":
            routines |= scope in ("*.*", "mysql.*", "mysql.proc") and "SELECT" in privileges
        else:
            routines |= scope == "*.*" and bool({"SHOW_ROUTINE", "SELECT"} & privileges)
    return tuple(code for name, code in _MYSQL_PRIVILEGES.items() if name not in result or name in revoked) + (
        () if routines else ("MYSQL_BACKUP_ROUTINES" if version == "5.7" else "MYSQL_BACKUP_SHOW_ROUTINE",)
    )


def _mysql_pitr_scope(lines, has_other_database) -> MySQLPitrSourceScope:
    """没有显式全局目录可见性时，不能从一个可见业务库推断实例独占。"""
    if has_other_database == "1":
        return "SHARED"
    visible = any(
        match[2] == "*.*" and "SHOW DATABASES" in {item.strip() for item in match[1].split(",")}
        for line in lines if (match := _MYSQL_GRANT.match(line))
    )
    return "EXCLUSIVE" if visible and has_other_database == "0" else "UNVERIFIED"


def _safe_database(profile, tool):
    if profile is not None:
        name = "postgres" if tool == "PG_BASEBACKUP" else profile.database or ""
        if re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,62}", name):
            if tool != "MYSQLDUMP" or name.casefold() not in _MYSQL_SYSTEM_DATABASES:
                return name
    return None


def _matches_client_version(tool, version, out, err):
    if tool == "PG_BASEBACKUP":
        return bool(re.search(rf"\(PostgreSQL\)\s+{re.escape(version)}(?:\.|\s|$)", out))
    marker = "Distrib" if version == "5.7" else "Ver"
    return ("mariadb" not in (out + err).lower()
            and bool(re.search(rf"\b{marker}\s+{re.escape(version)}\.\d+\b", out)))


async def _mysql_inventory(run, mysql, args, env, database):
    from aiops_agent.adapters.backup_media import mysql_inventory, mysql_inventory_query

    code, output, _ = await run(mysql, (*args, "-NB", "-e", mysql_inventory_query(database)), env=env)
    if code:
        raise ValueError("无法核验业务对象清单")
    return mysql_inventory(line.split("\t") for line in output.splitlines())


class NetworkBackupBackend:
    """现有平台 Worker 认领远程作业；按资源隔离读取目标和托管凭据。"""

    backup_worker_id = MANAGED_BACKUP_WORKER
    drill_resource_ids = frozenset()

    def __init__(self, *, environment, uow_factory, credentials, run=_run):
        self._environment = environment
        self._uow_factory = uow_factory
        self._credentials = credentials
        self._run = run
        self._oracle = OracleNetworkBackup(environment=environment, source=self._source, run=run, probe=self._probe)


    async def _source(self, scope, resource_id, engine, expected_versions):
        async with self._uow_factory() as uow:
            resource = await uow.business_systems.get_resource_scoped(resource_id=resource_id, **scope)
            if not resource or resource.resource_type_key != "DATABASE" or resource.lifecycle_status != "ACTIVE":
                raise BackupPreflightRejected(("BACKUP_SOURCE_MISMATCH",))
            profile = await uow.business_systems.get_database_profile(resource_id)
            target = await uow.targets.get_scoped(target_id=profile.target_id, domain_id=scope["domain_id"]) if profile else None
            if (not target or target.status != "ENABLED" or target.db_type != engine or target.db_role != "PRIMARY"
                or target.deployment_type != "SINGLE_INSTANCE"
                or ("tenant_id" in scope and target.tenant_id != scope["tenant_id"])):
                raise BackupPreflightRejected(("BACKUP_SOURCE_MISMATCH",))
            versions = (expected_versions,) if isinstance(expected_versions, str) else expected_versions
            if target.version_code not in versions:
                raise BackupPreflightRejected(("BACKUP_VERSION_MISMATCH",))
            row = await uow.managed_credentials.find(
                **scope, namespace="aiops", credential_kind="protection_backup", external_key=str(resource_id),
            )
            identity = {}
            if row is not None and row.status == "ACTIVE":
                try:
                    identity = await self._credentials.read(
                        **scope, uow=uow, credential_id=row.credential_id, credential_kind="protection_backup",
                        external_key=resource_id,
                    )
                except AIOpsManagedCredentialError:
                    pass
            username, password = identity.get("username"), identity.get("password")
            if identity.get("auth_mode") != "DATABASE_PASSWORD" or not all(
                isinstance(value, str) and value and not any(char in value for char in "\r\n\0")
                for value in (username, password)
            ):
                username = password = None
            try:
                endpoint = TargetEndpoint.model_validate(target.endpoint_json) if target.endpoint_json else None
            except ValueError:
                endpoint = None
            return _Source(target.target_id, target.row_version, endpoint, row.nonce.hex() if username else None,
                           username, password, getattr(target, "oracle_container_scope", None),
                           getattr(target, "oracle_pdb_name", None), target.version_code)

    async def _tools(self, paths, names, tool, version):
        if not paths:
            return {}, False
        binaries = {}
        for name in names:
            try:
                binaries[name] = _local_path(f"{paths}/{name}", predicate="is_file", mode=os.X_OK).as_posix()
            except (OSError, ValueError):
                continue

        async def compatible(name):
            try:
                rc, out, err = await self._probe(binaries[name], ("--version",))
            except KeyError:
                return False
            return rc == 0 and _matches_client_version(tool, version, out, err)

        checks = await asyncio.gather(*(compatible(name) for name in names))
        # 将不兼容客户端从只读检查中排除，不能拿其他版本替代。
        return {name: binaries[name] for name, passed in zip(names, checks) if passed}, all(checks)

    async def _probe(self, *args, **kwargs):
        try:
            async with asyncio.timeout(4):
                return await self._run(*args, **kwargs)
        except (OSError, TimeoutError):
            return 1, "", ""

    def _storage(self, raw, *, resource_id):
        configured = self._environment.backup_root
        if configured is None:
            return None
        managed_repository = raw is None
        try:
            if managed_repository:
                root_path = Path(configured)
                if configured == NetworkBackupEnvironment.model_fields["backup_root"].default:
                    base = _local_path(str(root_path.parent), predicate="is_dir", mode=os.W_OK | os.X_OK)
                    if not _safe_storage_dir(base):
                        return None
                    root_path.mkdir(mode=0o700, exist_ok=True)
                root = _local_path(configured, predicate="is_dir", mode=os.W_OK | os.X_OK)
                if not _safe_storage_dir(root):
                    return None
                # 平台保留命名空间按资源隔离；表单路径不能指向其他资源的目录。
                managed_root = root / ".managed"
                managed_root.mkdir(mode=0o700, exist_ok=True)
                managed_root = _local_path(str(managed_root), predicate="is_dir", mode=os.W_OK | os.X_OK)
                if not _safe_storage_dir(managed_root) or managed_root.stat().st_mode & 0o077:
                    return None
                managed = managed_root / str(UUID(str(resource_id)))
                managed.mkdir(mode=0o700, exist_ok=True)
                raw = str(managed)
            else:
                root = _local_path(configured, predicate="is_dir")
            path = _local_path(raw, predicate="is_dir", mode=os.R_OK | os.W_OK | os.X_OK)
            if not path.is_relative_to(root):
                return None
            if not managed_repository and path.is_relative_to(root / ".managed"):
                return None
            # 目录在管理员许可范围内，且中间层不能被其他身份替换。
            for item in (path, *path.parents):
                if not item.is_relative_to(root):
                    break
                if not _safe_storage_dir(item):
                    return None
            if managed_repository and path.stat().st_mode & 0o077:
                return None
            capacity = os.statvfs(path)
            return path if capacity.f_bavail * capacity.f_frsize >= self._environment.minimum_free_bytes else None
        except (OSError, ValueError):
            return None

    async def _pg_checks(self, tools, database, env, *, expected_version):
        if "psql" not in tools:
            return (), None
        psql = tools["psql"]
        ordinary = ("-XwqAt", "-v", "ON_ERROR_STOP=1")
        facts, replication = await asyncio.gather(
            self._probe(psql, (*ordinary, "-d", database, "-c", _PG_QUERY), env=env),
            self._probe(psql, (*ordinary, "-d", "dbname=replication replication=true", "-c", "IDENTIFY_SYSTEM"), env=env),
        )
        issues = []
        rc, output, _ = facts
        fields = output.strip().split("|")
        if rc or len(fields) != 8:
            issues.append("PG_BACKUP_METADATA_CONNECTION")
        else:
            version, recovery, privilege, superuser, wal, senders, slots, tablespaces = fields
            for missing, code in (
                (not re.fullmatch(rf"{re.escape(expected_version)}[0-9]{{4}}", version), "BACKUP_VERSION_MISMATCH"),
                (recovery != "f", "BACKUP_SOURCE_MISMATCH"),
                (privilege != "t", "PG_BACKUP_REPLICATION_ROLE"),
                (superuser != "f", "PG_BACKUP_SUPERUSER"),
                (wal not in ("replica", "logical"), "PG_BACKUP_WAL_LEVEL"),
                (not senders.isdecimal() or int(senders) < 2, "PG_BACKUP_WAL_SENDERS"),
                (not slots.isdecimal() or int(slots) < 1, "PG_BACKUP_REPLICATION_SLOTS"),
                (tablespaces != "0", "PG_BACKUP_TABLESPACES"),
            ):
                if missing:
                    issues.append(code)
        rc, output, stderr = replication
        values = output.strip().split("|")
        if rc or len(values) != 4 or not re.fullmatch(r"[1-9][0-9]{0,19}", values[0]):
            if "pg_hba.conf" in stderr:
                issues.append("PG_BACKUP_HBA")
            elif "PG_BACKUP_REPLICATION_ROLE" not in issues:
                issues.append("PG_BACKUP_REPLICATION_UNVERIFIED")
            return issues, None
        return issues, {"system_identifier": values[0], "version": fields[0]}

    async def _mysql_checks(self, tools, args, env, database, *, expected_version):
        if "mysql" not in tools:
            return (), None, "UNVERIFIED"
        # 只取目录存在性，不枚举或记录其他数据库名。按字节比较，避免把大小写不同的库误合并。
        exclusive_schemas = ", ".join(f"'{name}'" for name in (*_MYSQL_SYSTEM_DATABASES, database))
        query = ("SELECT VERSION(), @@server_uuid, @@global.read_only, "
                 "EXISTS (SELECT 1 FROM information_schema.tables "
                 f"WHERE table_schema='{database}' AND table_type='BASE TABLE' AND engine<>'InnoDB'), "
                 "EXISTS (SELECT 1 FROM information_schema.schemata "
                 f"WHERE schema_name='{database}'), "
                 "EXISTS (SELECT 1 FROM information_schema.schemata "
                 f"WHERE BINARY schema_name NOT IN ({exclusive_schemas})); SHOW GRANTS;")
        # 保留 SHOW GRANTS 中授权范围的原始反斜杠，避免批处理输出重复转义库名中的下划线。
        rc, output, err = await self._probe(tools["mysql"], (*args, "-NB", "--raw", "-e", query), env=env)
        rows = output.splitlines()
        facts = rows[0].split("\t") if rows else []
        if rc or len(facts) != 6:
            return (("MYSQL_BACKUP_REMOTE_ACCOUNT" if re.search(r"\bERROR (1045|1130)\b", err)
                     else "BACKUP_SOURCE_UNAVAILABLE"),), None, "UNVERIFIED"
        version, server_uuid, read_only, other_engines, schema_visible, has_other_database = facts
        issues = list(_mysql_grants(rows[1:], database, version=expected_version))
        if (not re.fullmatch(rf"{re.escape(expected_version)}\.\d+[-._a-zA-Z0-9]*", version)
                or "mariadb" in version.lower() or not re.fullmatch(r"[a-fA-F0-9-]{36}", server_uuid)):
            issues.append("BACKUP_VERSION_MISMATCH")
        if read_only != "0":
            issues.append("BACKUP_SOURCE_MISMATCH")
        if other_engines != "0":
            issues.append("MYSQL_BACKUP_ENGINE")
        if schema_visible != "1":
            issues.append("MYSQL_BACKUP_DATABASE_UNAVAILABLE")
        if not issues and "mysqldump" in tools:
            # 只读检查，不把 SQL、对象名称或错误内容写入报告。
            rc, _, _ = await self._probe(tools["mysqldump"], (*args, *_DUMP_OPTIONS, "--no-data",
                                                             "--databases", database), env=env)
            if rc:
                issues.append("MYSQL_BACKUP_DUMP_UNVERIFIED")
        return issues, {"server_uuid": server_uuid, "database": database, "version": version}, _mysql_pitr_scope(
            rows[1:], has_other_database,
        )

    async def _prepare(self, scope, resource_id, settings, operation):
        method = settings.backup_execution
        if operation != "BACKUP" or not isinstance(method, NetworkBackupExecution) or method.tool != settings.tool:
            raise DrillRejected("不属于平台远程备份计划", code="BINDING_CHANGED")
        tool = settings.tool
        engine, names = _ENGINES[tool]
        directory = self._storage(settings.backup_directory, resource_id=resource_id)
        issues = []
        if directory is None:
            issues.append("BACKUP_STORAGE_UNAVAILABLE")
        versions = network_backup_versions(tool)
        try:
            source = await self._source(scope, resource_id, engine, versions)
        except BackupPreflightRejected as exc:
            raise BackupPreflightRejected((*exc.issues, *issues)) from None
        version = source.version
        if version not in versions:
            raise BackupPreflightRejected(("BACKUP_VERSION_MISMATCH", *issues))
        tools, compatible = await self._tools(self._environment.client_bin(tool, version), names, tool, version)
        if not compatible:
            issues.insert(0, "BACKUP_TOOL_UNAVAILABLE")
        database = _safe_database(source.profile, tool)
        tls_blocked = source.profile is not None and bool(source.profile.tls_profile_ref)
        if not database:
            issues.append("BACKUP_ENDPOINT_REQUIRED")
        if tls_blocked:
            issues.append("BACKUP_TLS_PROFILE_UNSUPPORTED")
        if not source.username:
            issues.append("BACKUP_CREDENTIAL_REQUIRED")
        mysql_pitr_source_scope = None
        if database and source.username and not tls_blocked:
            with _authentication(source, tool) as (args, env):
                if tool == "PG_BASEBACKUP":
                    checked, identity = await self._pg_checks(tools, database, env, expected_version=version)
                else:
                    checked, identity, mysql_pitr_source_scope = await self._mysql_checks(
                        tools, args, env, database, expected_version=version,
                    )
            issues.extend(checked)
        else:
            identity = None
        if issues or identity is None:
            raise BackupPreflightRejected(issues or ("BACKUP_SOURCE_UNAVAILABLE",))
        validate_backup_parameters(settings)
        preset = backup_template(tool, version)
        frozen = sha256(repr((source.profile.model_dump(), source.credential_revision, identity, directory,
                              sorted(tools.items()))).encode()).hexdigest()
        approved = ApprovedProtection(
            source.target_id, source.revision, tool, preset.key, preset.revision, backup_storage_key(settings),
            version, execution_identity=frozen, backup_worker_id=self.backup_worker_id, source_identity=identity,
            mysql_pitr_source_scope=mysql_pitr_source_scope,
        )
        return approved, source, tools, directory, database

    async def preflight(self, *, scope, actor_id, resource_id, settings, operation, enrollment_request_id=None):
        if settings.tool == "RMAN_SSH" and operation == "BACKUP":
            raise BackupPreflightRejected(("ORACLE_CLIENT_REQUIRED",))
        if settings.tool == "RMAN_REMOTE" and operation == "BACKUP":
            approved, *_ = await self._oracle.prepare(scope, resource_id, settings)
            return approved
        approved, *_ = await self._prepare(scope, resource_id, settings, operation)
        return approved

    async def backup(self, work, invocation):
        return await self.backup_after_prepare(work, invocation, before_write=None)

    async def backup_after_prepare(self, work, invocation, *, before_write):
        settings = ProtectionPlanSettings.from_record(work.snapshot["settings"])
        if settings.tool == "RMAN_SSH" and work.operation == "BACKUP":
            raise BackupPreflightRejected(("ORACLE_CLIENT_REQUIRED",))
        if settings.tool == "RMAN_REMOTE" and work.operation == "BACKUP":
            return await self._oracle.backup(work, invocation, settings, before_write=before_write)
        approved, source, tools, parent, database = await self._prepare(
            work.scope, work.resource_id, settings, work.operation,
        )
        if (_snapshot_binding(approved) != work.snapshot["approval"]["binding"]
            or render_work_backup(settings, work, db_version=approved.db_version) != invocation):
            raise DrillRejected("备份绑定或内置模板发生变化", code="BINDING_CHANGED")
        directory = parent / f"aiops-{work.run_id}"
        expected_directory = directory.as_posix() if settings.backup_directory else directory.name
        if expected_directory != invocation.output_directory:
            raise DrillRejected("仓库与冻结计划不符", code="BINDING_CHANGED")
        if before_write:
            await before_write()
        wal = {}
        objects = None
        try:
            directory.mkdir(mode=0o700, exist_ok=False)
            with _authentication(source, settings.tool) as (args, env):
                if settings.tool == "PG_BASEBACKUP":
                    artifact = directory / "base"
                    # TAR 避免工具按源库绝对表空间路径写到平台仓库之外。
                    with TemporaryDirectory(dir=directory, prefix="native-") as staging:
                        rc, _, error = await self._run(tools["pg_basebackup"], (
                            "-w", "--wal-method=stream", "--format=tar", "-D", staging,
                        ), env=env)
                        if rc:
                            return _tool_failure("pg_basebackup", rc, error)
                        expanding = asyncio.create_task(asyncio.to_thread(_expand_pg_archives, Path(staging), artifact))
                        try:
                            await asyncio.shield(expanding)
                        except asyncio.CancelledError:
                            await asyncio.gather(expanding, return_exceptions=True)
                            raise
                    rc, _, error = await self._run(tools["pg_verifybackup"], (artifact.as_posix(),))
                    if rc:
                        return _tool_failure("pg_verifybackup", rc, error)
                    rc, control, _ = await self._run(tools["pg_controldata"], (artifact.as_posix(),))
                    system_ids = re.findall(r"(?m)^Database system identifier:\s*([0-9]+)\s*$", control)
                    if rc or system_ids != [approved.source_identity["system_identifier"]]:
                        return BackupResult(1, None, message="备份产物实例标识与预检不符")
                    wal = await asyncio.to_thread(_pg_wal_anchor, artifact / "backup_manifest")
                    digest = await asyncio.to_thread(_digest, artifact / "backup_manifest")
                else:
                    objects = await _mysql_inventory(self._run, tools["mysql"], args, env, database)
                    artifact = directory / "database.sql"
                    descriptor = os.open(artifact, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    with os.fdopen(descriptor, "wb") as file:
                        rc, _, error = await self._run(tools["mysqldump"], (*args, *_DUMP_OPTIONS, "--databases", database),
                                                  env=env, output=file)
                    if rc:
                        return _tool_failure("mysqldump", rc, error)
                    if objects != await _mysql_inventory(self._run, tools["mysql"], args, env, database):
                        return BackupResult(1, None, message="导出期间业务对象清单发生变化，请避开 DDL 后重试")
                    digest = await asyncio.to_thread(_digest, artifact, require_mysql_footer=True)
                size = await asyncio.to_thread(_artifact_bytes, artifact)
        except (OSError, ValueError, tarfile.TarError):
            return BackupResult(1, None, message="备份产物读回或完整性检查失败")
        return BackupResult(0, BackupArtifact(
            approved.storage_key, directory.name, datetime.now(UTC), True, fingerprint=digest, size_bytes=size,
            media={"format": settings.tool, "database": database, "identity": approved.source_identity,
                   "objects": objects}, **wal,
        ))

    async def drill_runner(self, work):
        raise DrillRejected("远程备份未接入自动恢复演练")


def _artifact_bytes(path):
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _tool_failure(tool, rc, error):
    # 只输出固定分类，不保存客户端返回的库名、账号、连接串或 SQL。
    hint = "请检查数据库服务、工具版本和仓库权限"
    for pattern, advice in (
        (r"no space left|disk quota|errno: 28", "请检查备份卷可用空间和配额"),
        (r"permission denied|access denied|password authentication failed", "请核对专用身份及读写权限"),
        (r"connection refused|timed out|could not connect|can't connect", "请核对执行端可达地址、防火墙及容器端口映射"),
        (r"max_wal_senders|replication slots?", "请核对 WAL 发送进程和复制槽余量"),
    ):
        if re.search(pattern, error, re.I):
            hint = advice
            break
    return BackupResult(rc, None, message=f"{tool} 失败（退出码 {rc}）：{hint}")


def _safe_storage_dir(path):
    info = path.stat()
    return info.st_uid == os.geteuid() and not info.st_mode & 0o022


def _pg_wal_anchor(path):
    """从已通过 pg_verifybackup 的清单读取同一时间线的 WAL 边界，不推断恢复时间。"""
    def lsn(value):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9A-Fa-f]{1,8}/[0-9A-Fa-f]{1,8}", value):
            raise ValueError("WAL LSN 无效")
        high, low = value.split("/")
        return (int(high, 16) << 32) | int(low, 16)

    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    ranges = manifest.get("WAL-Ranges") if isinstance(manifest, dict) else None
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("清单缺少 WAL 范围")
    if len(ranges) != 1:
        # 保留已核验全备，不能把跨时间线的清单当单一连续采集锚点。
        return {}
    row = ranges[0]
    if not isinstance(row, dict):
        raise ValueError("WAL 范围无效")
    timeline = row.get("Timeline")
    start, end = lsn(row.get("Start-LSN")), lsn(row.get("End-LSN"))
    if type(timeline) is not int or not 1 <= timeline <= 0xFFFFFFFF or not 0 < start < end:
        raise ValueError("WAL 时间线或范围无效")
    return {"wal_timeline": timeline, "start_lsn": start, "end_lsn": end}


def _digest(path, *, require_mysql_footer=False):
    with path.open("rb") as file:
        if require_mysql_footer:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - 512))
            last = file.read().rstrip().splitlines()[-1:]
            if not last or not last[0].startswith(b"-- Dump completed on "):
                raise ValueError("导出未完整结束")
            file.seek(0)
        return file_digest(file, "sha256").hexdigest()


def _expand_pg_archives(source, destination):
    """只展开主数据包与 WAL 包；禁止表空间、链接和越界成员。"""
    expected = {"base.tar", "pg_wal.tar", "backup_manifest"}
    if {path.name for path in source.iterdir()} != expected or any(
        not path.is_file() or path.is_symlink() for path in source.iterdir()
    ):
        raise ValueError("远程备份归档布局不受支持")
    # 归档尚未删除，按实际暂存体积检查解包所需的额外空间。
    space = os.statvfs(source)
    if space.f_bavail * space.f_frsize < _artifact_bytes(source):
        raise OSError("备份卷空间不足以同时存放归档和解包数据")
    destination.mkdir(mode=0o700)
    wal = destination / "pg_wal"
    for package, output in (("base.tar", destination), ("pg_wal.tar", wal)):
        output.mkdir(mode=0o700, exist_ok=True)
        with tarfile.open(source / package, "r:") as archive:
            for member in archive:
                # data filter 之外还禁止所有链接；不可从基础备份解包到其他路径。
                if (not (member.isfile() or member.isdir()) or member.name.startswith("/")
                    or ".." in Path(member.name).parts):
                    raise ValueError("远程备份归档包含不安全的条目")
                archive.extract(member, output, filter="data")
    manifest = destination / "backup_manifest"
    if manifest.exists():
        raise ValueError("备份清单与归档条目重复")
    (source / "backup_manifest").rename(manifest)
