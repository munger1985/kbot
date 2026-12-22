"""通过已登记的 Oracle Net 目标运行固定 RMAN 模板，仓库留在 Oracle 端。"""

import asyncio
from datetime import UTC, datetime
from hashlib import sha256
import os
from pathlib import Path
import re
import stat

from aiops_agent.adapters.file_local_backup import _local_path
from aiops_agent.adapters.oracle_local_backup import (
    ORACLE_BACKUP_PROBE, _ORACLE_ERROR, _SQL_PREFIX, _VALIDATION_COMPLETE, _backupsets, oracle_backup_inventory,
)
from aiops_agent.application.data_protection_backup import (
    backup_storage_key, backup_template, render_work_backup, valid_oracle_pdb_name,
)
from aiops_agent.application.data_protection_execution import BackupArtifact, DrillRejected
from aiops_agent.application.data_protection_jobs import ApprovedProtection, BackupResult, _snapshot_binding
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected
from platform_core.contracts.aiops.data_protection import MANAGED_BACKUP_WORKER, NetworkOracleBackupExecution


def _descriptor(endpoint, kind, name):
    if not name or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name):
        return None
    if kind not in ("SERVICE", "SID"):
        return None
    key = "SERVICE_NAME" if kind == "SERVICE" else "SID"
    security = "(SECURITY=(SSL_SERVER_DN_MATCH=YES))" if endpoint.tls_enabled else ""
    protocol = "TCPS" if endpoint.tls_enabled else "TCP"
    return (f"(DESCRIPTION=(ADDRESS=(PROTOCOL={protocol})(HOST={endpoint.host})(PORT={endpoint.port}))"
            f"(CONNECT_DATA=({key}={name})){security})")


def _rows(output, prefix):
    return [line.strip().split("|")[1:] for line in output.splitlines() if line.strip().startswith(prefix + "|")]


def _pdb_sql(name, *, bound=False):
    own_con = " and con_id=to_number(sys_context('USERENV','CON_ID'))" if bound else ""
    return (f"select 'AIOPS_PDB|'||name||'|'||dbid||'|'||rawtohex(guid)||'|'||open_mode||'|'||local_undo||'|'||"
            f"(select db_unique_name from v$database) from v$pdbs where name='{name}' and con_id>2{own_con};")


def _repository_sql(path):
    return (f"select count(*) from dba_directories d where rtrim(d.directory_path, '/')='{path}'"
            " and (select count(distinct p.privilege)"
            " from dba_tab_privs p where p.owner=d.owner and p.table_name=d.directory_name and p.type='DIRECTORY'"
            " and p.grantee=sys_context('USERENV','AUTHENTICATED_IDENTITY') and p.privilege in ('READ','WRITE'))=2")


def _guard(approved, path, auth):
    """再次检查实际 RMAN 会话，以免两次连接解析到不同实例或仓库授权发生变化。"""
    source = approved.source_identity
    query = _repository_sql(path)
    checks = [
        f"actual_id <> {source['dbid']}",
        f"actual_name <> '{source['db_unique_name']}'",
        f"nvl(sys_context('USERENV','CON_NAME'),'#') <> '{source['container'] or '#'}'",
        f"nvl(sys_context('USERENV','AUTHENTICATED_IDENTITY'),'#') <> '{auth.upper()}'",
        "actual_role <> 'PRIMARY'", "actual_mode <> 'READ WRITE'", "actual_log <> 'ARCHIVELOG'",
        "approved_dir <> 1", "ready_parameters <> 2",
    ]
    extra = ""
    if source.get("pdb_guid"):
        checks.append("pdb_count <> 1")
        undo = " and local_undo=1" if approved.oracle_pdb_name else ""
        extra = (f" select count(*) into pdb_count from v$pdbs where con_id>2 and dbid={source['pdb_dbid']}"
                 f" and name='{source['pdb_name']}' and guid=hextoraw('{source['pdb_guid']}')"
                 f" and open_mode in ('READ WRITE','READ ONLY'){undo};")
    block = (
        "declare actual_id number; actual_name varchar2(128); approved_dir number; pdb_count number;"
        " ready_parameters number; actual_role varchar2(32); actual_mode varchar2(32); actual_log varchar2(32); begin"
        " select dbid, db_unique_name, database_role, open_mode, log_mode"
        " into actual_id, actual_name, actual_role, actual_mode, actual_log from v$database;"
        f" select count(*) into approved_dir from dual where ({query})>0;"
        " select count(*) into ready_parameters from v$parameter"
        " where (name='spfile' and value is not null) or (name='cluster_database' and upper(value)='FALSE');"
        f"{extra} if {' or '.join(checks)} then raise_application_error(-20041, 'AIOps backup binding changed');"
        " end if; end;"
    )
    return 'SQL "' + block + '";\n'


def _guarded_rman_script(connect, guard, script):
    # 交互式 RMAN 可能在顶层命令报错后继续。把校验和实际操作放入同一个 RUN 块。
    start = "RUN {\n"
    if not script.startswith(start):
        raise DrillRejected("RMAN 内置模板缺少受保护的执行块", code="BINDING_CHANGED")
    return connect + start + "  " + guard + script[len(start):]


def _trusted_oracle_home(raw):
    """计划只能引用平台已安装的目录，不能执行普通用户可替换的程序或依赖。"""
    try:
        home = _local_path(raw, predicate="is_dir", mode=os.R_OK | os.X_OK)
        if not home.is_relative_to("/opt/oracle") or home == Path("/opt/oracle"):
            return None

        def verify(path):
            st = path.lstat()
            if stat.S_ISLNK(st.st_mode):
                return st.st_uid == 0 and path.resolve(strict=True).is_relative_to(home)
            return (st.st_uid == 0 and not st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                    and (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)))

        def fail_walk(exc):
            raise exc

        if not all(verify(path) for path in (home, *home.parents)):
            return None
        for folder, directories, files in os.walk(home, onerror=fail_walk):
            if not all(verify(Path(folder) / name) for name in (*directories, *files)):
                return None
        return str(home)
    except (OSError, RuntimeError, ValueError):
        return None


class OracleNetworkBackup:
    def __init__(self, *, environment, source, run, probe):
        self._environment = environment
        self._source = source
        self._run = run
        self._probe = probe

    async def _tools(self, oracle_home):
        home = await asyncio.to_thread(_trusted_oracle_home, oracle_home) if oracle_home else None
        if not home:
            return {}, {}
        try:
            _local_path(f"{home}/lib", predicate="is_dir", mode=os.R_OK | os.X_OK)
        except (OSError, ValueError):
            return {}, {}
        env = {"ORACLE_HOME": home, "LD_LIBRARY_PATH": f"{home}/lib"}
        if self._environment.oracle_tns_admin:
            try:
                env["TNS_ADMIN"] = str(_local_path(self._environment.oracle_tns_admin, predicate="is_dir"))
            except (OSError, ValueError):
                return {}, env
        tools = {}
        for name in ("sqlplus", "rman"):
            try:
                tool = _local_path(f"{home}/bin/{name}", predicate="is_file", mode=os.X_OK)
                if not tool.stat().st_mode & (stat.S_ISUID | stat.S_ISGID):
                    tools[name] = str(tool)
            except (OSError, ValueError):
                continue

        async def version(name):
            if name not in tools:
                return False
            args = ("-V",) if name == "sqlplus" else ("nocatalog",)
            rc, out, err = await self._probe(tools[name], args, env=env, cwd=home, script=None if args == ("-V",) else "EXIT;\n")
            return rc == 0 and bool(re.search(r"\bRelease 19\.", out + err))

        sqlplus, rman = await asyncio.gather(version("sqlplus"), version("rman"))
        return {name: tools[name] for name, valid in (("sqlplus", sqlplus), ("rman", rman)) if valid}, env

    async def _sql(self, tool, env, source, descriptor, query, *, readonly=True):
        runner = self._probe if readonly else self._run
        # 只走标准输入；define off 保证口令中的标点不会成为替换变量。
        script = (_SQL_PREFIX + "set echo off\n"
                  f'connect {source.username}/"{source.password}"@{descriptor} as sysbackup\n'
                  + query + "\nexit success\n")
        rc, output, err = await runner(tool, ("-L", "-S", "/nolog"), env=env, cwd=env["ORACLE_HOME"], script=script)
        return None if rc or _ORACLE_ERROR.search(output + "\n" + err) else output

    async def prepare(self, scope, resource_id, settings):
        method = settings.backup_execution
        if not isinstance(method, NetworkOracleBackupExecution) or settings.incremental_enabled:
            raise DrillRejected("远程 RMAN 只允许明确登记的全量备份", code="BINDING_CHANGED")
        tools, env = await self._tools(method.oracle_home)
        issues = [] if len(tools) == 2 else ["BACKUP_TOOL_UNAVAILABLE" if method.oracle_home else "ORACLE_HOME_REQUIRED"]
        directory = settings.backup_directory
        if not directory:
            issues.append("ORACLE_BACKUP_DIRECTORY_REQUIRED")
        try:
            source = await self._source(scope, resource_id, "ORACLE", "19c")
        except BackupPreflightRejected as exc:
            raise BackupPreflightRejected((*exc.issues, *issues)) from None
        endpoint = source.profile
        pdb = source.container_scope == "PDB"
        scope_name = settings.oracle_backup_scope
        if source.container_scope not in ("PDB", "CDB_ROOT", "NON_CDB") or (scope_name and not pdb):
            issues.append("BACKUP_SOURCE_MISMATCH")
        if pdb and scope_name is None:
            issues.append("ORACLE_PDB_SCOPE_REQUIRED")
        if pdb and scope_name == "DATABASE" and not (
            method.allow_cdb_backup and self._environment.oracle_permit_cdb_from_pdb
        ):
            issues.append("ORACLE_CDB_BACKUP_NOT_AUTHORIZED")
        pdb_name = (source.pdb_name or "").upper() if pdb else None
        bound = _descriptor(endpoint, "SERVICE", endpoint.service) if endpoint else None
        if not pdb and method.root_connect_name is None:
            root = bound
        else:
            root = _descriptor(endpoint, method.root_connect_kind, method.root_connect_name) if endpoint else None
        if not root or (pdb and not bound):
            issues.append("ORACLE_ROOT_ENDPOINT_REQUIRED")
        if pdb and not valid_oracle_pdb_name(pdb_name):
            issues.append("ORACLE_PDB_IDENTITY_UNVERIFIED")
        tls_ok = not endpoint or (not endpoint.tls_profile_ref and (not endpoint.tls_enabled or bool(env.get("TNS_ADMIN"))))
        if not tls_ok:
            issues.append("BACKUP_TLS_PROFILE_UNSUPPORTED")
        safe_identity = (source.username and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_$#]{0,127}", source.username)
                         and source.username.upper() not in ("SYS", "SYSTEM") and source.password
                         and not any(ch in source.password for ch in "\"'"))
        if not safe_identity:
            issues.append("BACKUP_CREDENTIAL_REQUIRED")
        if not ("sqlplus" in tools and root and safe_identity and tls_ok):
            raise BackupPreflightRejected(issues or ("ORACLE_ROOT_AUTH_UNVERIFIED",))

        query = (ORACLE_BACKUP_PROBE + "\nselect 'AIOPS_AUTH|'||sys_context('USERENV','AUTHENTICATED_IDENTITY')"
                 "||'|'||sys_context('USERENV','SESSION_USER') from dual;")
        check_pdb = bool(pdb and bound and pdb_name and valid_oracle_pdb_name(pdb_name))
        queries = [self._sql(tools["sqlplus"], env, source, root, query + ("\n" + _pdb_sql(pdb_name) if check_pdb else ""))]
        if check_pdb:
            queries.append(self._sql(tools["sqlplus"], env, source, bound, _pdb_sql(pdb_name, bound=True)))
        if directory:
            query_directory = ("select 'AIOPS_REPOSITORY|'||case when (" + _repository_sql(directory)
                               + ")>0 then '1' else '0' end from dual;")
            queries.append(self._sql(tools["sqlplus"], env, source, root, query_directory))
        results = await asyncio.gather(*queries)
        output = results[0] or ""
        root_rows = _rows(output, "AIOPS_FACTS")
        auth = _rows(output, "AIOPS_AUTH")
        if (len(root_rows) != 1 or len(root_rows[0]) != 10 or len(auth) != 1 or len(auth[0]) != 2
            or auth[0][0] != source.username.upper() or auth[0][1] not in ("SYSBACKUP", source.username.upper())):
            raise BackupPreflightRejected((*issues, "ORACLE_ROOT_AUTH_UNVERIFIED"))
        dbid, unique_name, archive, role, open_mode, version, cdb, container, spfile, clustered = root_rows[0]
        if (not re.fullmatch(r"[1-9][0-9]{0,9}", dbid)
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_$#]{0,63}", unique_name)
            or role != "PRIMARY" or open_mode != "READ WRITE" or clustered != "FALSE"
            or (source.container_scope == "NON_CDB" and (cdb != "NO" or
                (container and not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_$#]{0,127}", container))))
            or (source.container_scope in ("PDB", "CDB_ROOT") and (cdb, container) != ("YES", "CDB$ROOT"))):
            issues.append("BACKUP_SOURCE_MISMATCH")
        if not re.fullmatch(r"19\.[0-9.]+", version):
            issues.append("BACKUP_VERSION_MISMATCH")
        if archive != "ARCHIVELOG":
            issues.append("ORACLE_ARCHIVELOG_REQUIRED")
        if spfile != "YES":
            issues.append("ORACLE_SPFILE_REQUIRED")
        if directory and _rows(results[-1] or "", "AIOPS_REPOSITORY") != [["1"]]:
            issues.append("ORACLE_BACKUP_DIRECTORY_UNAPPROVED")
        identity = {"dbid": dbid, "db_unique_name": unique_name, "container": container}
        if check_pdb:
            root_pdb, bound_pdb = _rows(output, "AIOPS_PDB"), _rows(results[1] or "", "AIOPS_PDB")
            if (len(root_pdb) != 1 or len(root_pdb[0]) != 6 or len(bound_pdb) != 1 or len(bound_pdb[0]) != 6
                or root_pdb[0][:3] != bound_pdb[0][:3] or root_pdb[0][0] != pdb_name
                or not re.fullmatch(r"[1-9][0-9]{0,9}", root_pdb[0][1])
                or not re.fullmatch(r"[A-F0-9]{32}", root_pdb[0][2])
                or root_pdb[0][3] not in ("READ WRITE", "READ ONLY")
                or root_pdb[0][-1] != unique_name or bound_pdb[0][-1] != unique_name):
                issues.append("ORACLE_PDB_IDENTITY_UNVERIFIED")
            else:
                identity.update({"pdb_name": pdb_name, "pdb_dbid": root_pdb[0][1], "pdb_guid": root_pdb[0][2]})
                if scope_name == "PDB" and root_pdb[0][4] != "1":
                    issues.append("ORACLE_PDB_LOCAL_UNDO_REQUIRED")
        if issues:
            raise BackupPreflightRejected(issues)
        preset = backup_template("RMAN_REMOTE", "19c")
        fingerprint = sha256(repr((root, bound, directory, version, identity, source.credential_revision,
                                   sorted(tools.items()), sorted(env.items()))).encode()).hexdigest()
        approved = ApprovedProtection(
            source.target_id, source.revision, "RMAN_REMOTE", preset.key, preset.revision, backup_storage_key(settings),
            "19c", execution_identity=fingerprint, oracle_pdb_name=pdb_name if scope_name == "PDB" else None,
            oracle_pdb_guid=identity.get("pdb_guid") if scope_name == "PDB" else None,
            backup_worker_id=MANAGED_BACKUP_WORKER, source_identity=identity,
        )
        return approved, source, tools, env, root

    async def backup(self, work, invocation, settings):
        approved, source, tools, env, root = await self.prepare(work.scope, work.resource_id, settings)
        if (_snapshot_binding(approved) != work.snapshot["approval"]["binding"]
            or render_work_backup(settings, work, db_version=approved.db_version) != invocation
            or not invocation.command_file):
            raise DrillRejected("Oracle 备份绑定或内置模板发生变化", code="BINDING_CHANGED")
        prefix = Path(invocation.output_directory)
        # 认证脚本和 RMAN 输出不落盘；只返回固定提示。
        connect = f"CONNECT TARGET '{source.username}/\"{source.password}\"@{root} AS SYSBACKUP';\n"
        guard = _guard(approved, settings.backup_directory, source.username)
        command = _guarded_rman_script(connect, guard, invocation.command_file)
        rc, output, err = await self._run(tools["rman"], ("nocatalog",), env=env, cwd=env["ORACLE_HOME"], script=command)
        if rc or _ORACLE_ERROR.search(output + "\n" + err):
            return BackupResult(rc or 1, None, message="RMAN 执行失败，请核对服务端仓库路径、写权限和空间")
        inventory_sql = oracle_backup_inventory(prefix, pdb_name=approved.oracle_pdb_name, pdb_guid=approved.oracle_pdb_guid,
                                                remote_prefix=True)
        inventory_sql += ("\nselect distinct 'AIOPS_PIECE|'||handle||'|'||bytes from v$backup_piece"
                          f" where substr(handle,1,length('{prefix}-'))='{prefix}-' and bytes>0 and status='A' and deleted='NO';")
        inventory = await self._sql(tools["sqlplus"], env, source, root, inventory_sql, readonly=False)
        if not inventory:
            return BackupResult(1, None, message="RMAN 产物未通过目录核对")
        keys = _backupsets(inventory)
        pieces = _rows(inventory, "AIOPS_PIECE")
        if not keys or not pieces or not all(
            len(piece) == 2 and re.fullmatch(re.escape(str(prefix)) + r"-[a-zA-Z0-9_.-]+", piece[0])
            and re.fullmatch(r"[1-9][0-9]*", piece[1]) for piece in pieces
        ):
            return BackupResult(1, None, message="RMAN 缺少有效备份片或未覆盖批准范围")
        validate = _guarded_rman_script(
            connect, guard, f"RUN {{\n  VALIDATE BACKUPSET {', '.join(map(str, keys))};\n}}\nEXIT;\n",
        )
        rc, output, err = await self._run(tools["rman"], ("nocatalog",), env=env, cwd=env["ORACLE_HOME"], script=validate)
        if rc or _ORACLE_ERROR.search(output + "\n" + err) or output.count(_VALIDATION_COMPLETE) < len(keys):
            return BackupResult(rc or 1, None, message="RMAN 原生备份片读回未通过")
        fingerprint = sha256(repr(sorted(pieces)).encode()).hexdigest()
        return BackupResult(0, BackupArtifact(
            approved.storage_key, prefix.name, datetime.now(UTC), True, fingerprint=fingerprint,
        ))
