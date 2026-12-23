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
from platform_core.contracts.aiops.configuration import DATABASE_VERSION_PREFIXES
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


def _guard(approved, auth):
    """再次检查实际 RMAN 会话，以免两次连接解析到不同实例或身份发生变化。"""
    source = approved.source_identity
    checks = [
        f"actual_id <> {source['dbid']}",
        f"actual_name <> '{source['db_unique_name']}'",
        f"nvl(sys_context('USERENV','CON_NAME'),'#') <> '{source['container'] or '#'}'",
        f"nvl(sys_context('USERENV','AUTHENTICATED_IDENTITY'),'#') <> '{auth.upper()}'",
        "actual_role <> 'PRIMARY'", "actual_mode <> 'READ WRITE'", "actual_log <> 'ARCHIVELOG'",
        "ready_parameters <> 2",
    ]
    extra = ""
    if source.get("pdb_guid"):
        checks.append("pdb_count <> 1")
        undo = " and local_undo=1" if approved.oracle_pdb_name else ""
        extra = (f" select count(*) into pdb_count from v$pdbs where con_id>2 and dbid={source['pdb_dbid']}"
                 f" and name='{source['pdb_name']}' and guid=hextoraw('{source['pdb_guid']}')"
                 f" and open_mode in ('READ WRITE','READ ONLY'){undo};")
    block = (
        "declare actual_id number; actual_name varchar2(128); pdb_count number;"
        " ready_parameters number; actual_role varchar2(32); actual_mode varchar2(32); actual_log varchar2(32); begin"
        " select dbid, db_unique_name, database_role, open_mode, log_mode"
        " into actual_id, actual_name, actual_role, actual_mode, actual_log from v$database;"
        " select count(*) into ready_parameters from v$parameter"
        " where (name='spfile' and value is not null) or (name='cluster_database' and upper(value)='FALSE');"
        f"{extra} if {' or '.join(checks)} then raise_application_error(-20041, 'AIOps backup binding changed');"
        " end if; end;"
    )
    # RMAN 会再解析 SQL 字符串；只转义内嵌 PL/SQL，不改连接串或备份模板。
    return 'SQL "' + block.replace("'", "''") + '";\n'


def _guarded_rman_script(connect, guard, script):
    # 交互式 RMAN 可能在顶层命令报错后继续。把校验和实际操作放入同一个 RUN 块。
    start = "RUN {\n"
    if not script.startswith(start):
        raise DrillRejected("RMAN 内置模板缺少受保护的执行块", code="BINDING_CHANGED")
    return connect + start + "  " + guard + script[len(start):]


_RMAN_ERROR_CODE = re.compile(r"(?m)^[ \t]*((?:RMAN|ORA)-[0-9]{5}|PLS-[0-9]{5}):")


def _rman_failure(stage: str, output: str, err: str) -> str:
    """只回传固定说明和错误码；原始输出可能回显连接串、凭据和 SQL。"""
    codes = dict.fromkeys(_RMAN_ERROR_CODE.findall(output + "\n" + err))
    for wrapper in ("RMAN-00571", "RMAN-00569"):
        codes.pop(wrapper, None)
    reason = ""
    if "RMAN-10015" in codes or any(code.startswith("PLS-") for code in codes):
        reason = "：PL/SQL 编译失败"
    elif "ORA-20041" in codes:
        reason = "：执行会话与已批准的数据库绑定或状态不符，请重新预检"
    elif "ORA-19504" in codes:
        reason = "：无法创建备份文件，请核对服务端路径、写权限和空间"
    detail = "、".join(list(codes)[-5:])
    return f"RMAN {stage}失败{reason}" + (f"（{detail}）" if detail else "")


class _InventoryQueryError(Exception):
    """核对查询失败，只携带允许展示的错误码。"""


def _recovery_window(output):
    """单实例同一 incarnation：归档须连续覆盖最早检查点至模糊写入上界。"""
    bounds = _rows(output, "AIOPS_BOUNDS")
    logs = _rows(output, "AIOPS_REDO")
    if len(bounds) != 1 or len(bounds[0]) != 2 or not logs or any(
        len(row) != 2 or any(not re.fullmatch(r"[1-9][0-9]{0,19}", value) for value in row)
        for row in bounds + logs
    ):
        return None
    start, required = map(int, bounds[0])
    cursor = start
    for first, following in sorted(tuple(map(int, row)) for row in logs):
        if first >= following or first > cursor:
            break
        cursor = max(cursor, following)
    return (start, required, cursor - 1) if cursor > required >= start else None


def _trusted_dev_runtime(home: Path, uid: int) -> bool:
    """开发机只核对客户端运行依赖，不要求安装器、补丁和文档由 root 管理。"""
    def verify(path: Path, *, directory: bool = False) -> bool:
        info = path.lstat()
        owners = (0, uid) if path.is_relative_to("/opt/oracle") else (0,)
        if info.st_uid not in owners or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            return False
        if directory:
            return stat.S_ISDIR(info.st_mode)
        return stat.S_ISREG(info.st_mode) and not info.st_mode & (stat.S_ISUID | stat.S_ISGID)

    if not all(verify(path, directory=True) for path in (home, *home.parents, home / "bin")):
        return False
    if not all(verify(home / "bin" / name) for name in ("sqlplus", "rman")):
        return False
    login = home / "login.sql"
    if os.path.lexists(login) and not verify(login):
        return False

    def fail_walk(exc):
        raise exc

    for relative in ("lib", "network/admin", "network/mesg", "sqlplus/admin", "sqlplus/mesg",
                     "rdbms/mesg", "ldap/admin", "nls/data", "oracore/zoneinfo"):
        base = home / relative
        if relative != "lib" and not os.path.lexists(base):
            continue
        if not verify(base.parent, directory=True) or not verify(base, directory=True):
            return False
        for folder, directories, files in os.walk(base, onerror=fail_walk):
            if not all(verify(Path(folder) / name, directory=True) for name in directories):
                return False
            for name in files:
                path = Path(folder) / name
                if relative == "lib" and path.is_symlink():
                    # 仅允许同目录库别名；逐个检查链上条目，禁止指向未检查的静态归档。
                    target = os.readlink(path)
                    if (path.lstat().st_uid not in (0, uid) or Path(target).name != target
                            or target.endswith(".a") or not path.resolve(strict=True).is_file()):
                        return False
                elif relative != "lib" or not name.endswith(".a"):
                    if not verify(path):
                        return False
    return True


def _trusted_oracle_home(raw, *, allow_dev_user=False):
    """默认要求整棵软件树受 root 保护；仅显式授权的开发机可使用当前用户安装。"""
    try:
        home = _local_path(raw, predicate="is_dir", mode=os.R_OK | os.X_OK)
        if not home.is_relative_to("/opt/oracle") or home == Path("/opt/oracle"):
            return None

        if allow_dev_user and os.geteuid() != 0:
            return str(home) if _trusted_dev_runtime(home, os.geteuid()) else None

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


def _matches_oracle_client(version_code: str, banner: str) -> bool:
    """26ai 可能显示 Release 23.0，须查完整 Version，不能把普通 23ai 当作 26ai。"""
    release = re.search(r"\bRelease\s+(\d+\.\d+\.\d+(?:\.\d+)*)", banner)
    if not release:
        return False
    full = re.search(r"(?m)^\s*Version\s+(\d+\.\d+\.\d+(?:\.\d+)*)", banner)
    version = (full or release).group(1)
    if version_code == "19c":
        return release.group(1).startswith("19.") and version.startswith("19.")
    if version_code == "26ai":
        return release.group(1).startswith(("23.", "26.")) and version.startswith(("23.26.", "26."))
    return False


class OracleNetworkBackup:
    def __init__(self, *, environment, source, run, probe):
        self._environment = environment
        self._source = source
        self._run = run
        self._probe = probe

    async def _tools(self, oracle_home, version_code):
        configured = self._environment.oracle19_home if version_code == "19c" else self._environment.oracle26_home
        allow_dev_user = self._environment.oracle_allow_dev_user_home and oracle_home == configured
        home = await asyncio.to_thread(_trusted_oracle_home, oracle_home, allow_dev_user=allow_dev_user) if oracle_home else None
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
            return rc == 0 and _matches_oracle_client(version_code, out + "\n" + err)

        sqlplus, rman = await asyncio.gather(version("sqlplus"), version("rman"))
        return {name: tools[name] for name, valid in (("sqlplus", sqlplus), ("rman", rman)) if valid}, env

    async def _sql(self, tool, env, source, descriptor, query, *, readonly=True):
        runner = self._probe if readonly else self._run
        # 只走标准输入；define off 保证口令中的标点不会成为替换变量。
        script = (_SQL_PREFIX + "set echo off\n"
                  f'connect {source.username}/"{source.password}"@{descriptor} as sysbackup\n'
                  + query + "\nexit success\n")
        rc, output, err = await runner(tool, ("-L", "-S", "/nolog"), env=env, cwd=env["ORACLE_HOME"], script=script)
        combined = output + "\n" + err
        if rc or _ORACLE_ERROR.search(combined):
            if readonly:
                return None
            codes = dict.fromkeys(re.findall(r"(?m)^[ \t]*(ORA-[0-9]{5}|SP2-[0-9]{4}|PLS-[0-9]{5}):", combined))
            detail = "、".join(list(codes)[:5]) or f"SQL*Plus 退出码 {rc}"
            raise _InventoryQueryError(f"RMAN 备份清单查询失败（{detail}）")
        return output

    async def prepare(self, scope, resource_id, settings):
        method = settings.backup_execution
        if not isinstance(method, NetworkOracleBackupExecution) or settings.incremental_enabled:
            raise DrillRejected("远程 RMAN 只允许明确登记的全量备份", code="BINDING_CHANGED")
        source = await self._source(scope, resource_id, "ORACLE", ("19c", "26ai"))
        version_code = source.version
        home = self._environment.oracle19_home if version_code == "19c" else self._environment.oracle26_home
        tools, env = await self._tools(method.oracle_home or home, version_code)
        issues = [] if len(tools) == 2 else ["BACKUP_TOOL_UNAVAILABLE"]
        directory = settings.backup_directory
        if not directory:
            issues.append("ORACLE_BACKUP_DIRECTORY_REQUIRED")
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
        if not version.startswith(DATABASE_VERSION_PREFIXES[("ORACLE", version_code)]):
            issues.append("BACKUP_VERSION_MISMATCH")
        if archive != "ARCHIVELOG":
            issues.append("ORACLE_ARCHIVELOG_REQUIRED")
        if spfile != "YES":
            issues.append("ORACLE_SPFILE_REQUIRED")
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
        if self._environment.oracle_media_root:
            from aiops_agent.adapters.backup_media import checked
            try:
                mount = checked(Path(self._environment.oracle_media_root), directory=True)
                usage = os.statvfs(mount)
                if usage.f_bavail * usage.f_frsize < self._environment.minimum_free_bytes:
                    issues.append("BACKUP_STORAGE_UNAVAILABLE")
            except (OSError, ValueError):
                issues.append("BACKUP_STORAGE_UNAVAILABLE")
        if issues:
            raise BackupPreflightRejected(issues)
        preset = backup_template("RMAN_REMOTE", version_code)
        fingerprint = sha256(repr((root, bound, directory, version, identity, source.credential_revision,
                                   sorted(tools.items()), sorted(env.items()))).encode()).hexdigest()
        approved = ApprovedProtection(
            source.target_id, source.revision, "RMAN_REMOTE", preset.key, preset.revision, backup_storage_key(settings),
            version_code, execution_identity=fingerprint, oracle_pdb_name=pdb_name if scope_name == "PDB" else None,
            oracle_pdb_guid=identity.get("pdb_guid") if scope_name == "PDB" else None,
            backup_worker_id=MANAGED_BACKUP_WORKER, source_identity=identity,
        )
        return approved, source, tools, env, root

    async def backup(self, work, invocation, settings, *, before_write=None):
        approved, source, tools, env, root = await self.prepare(work.scope, work.resource_id, settings)
        if (_snapshot_binding(approved) != work.snapshot["approval"]["binding"]
            or render_work_backup(settings, work, db_version=approved.db_version) != invocation
            or not invocation.command_file):
            raise DrillRejected("Oracle 备份绑定或内置模板发生变化", code="BINDING_CHANGED")
        prefix = Path(invocation.output_directory)
        # 认证脚本和 RMAN 输出不落盘；只返回固定提示。
        connect = f"CONNECT TARGET '{source.username}/\"{source.password}\"@{root} AS SYSBACKUP';\n"
        guard = _guard(approved, source.username)
        command = _guarded_rman_script(connect, guard, invocation.command_file)
        if before_write:
            await before_write()
        rc, output, err = await self._run(tools["rman"], ("nocatalog",), env=env, cwd=env["ORACLE_HOME"], script=command)
        if rc or _ORACLE_ERROR.search(output + "\n" + err):
            return BackupResult(rc or 1, None, message=_rman_failure("备份", output, err))
        inventory_sql = oracle_backup_inventory(prefix, pdb_name=approved.oracle_pdb_name, pdb_guid=approved.oracle_pdb_guid,
                                                remote_prefix=True)
        inventory_sql += ("\nselect distinct 'AIOPS_PIECE|'||handle||'|'||bytes from v$backup_piece"
                          f" where substr(handle,1,length('{prefix}-'))='{prefix}-' and bytes>0 and status='A' and deleted='NO';")
        if not approved.oracle_pdb_name:
            scope = (f"p.status='A' and p.deleted='NO' and substr(p.handle,1,length('{prefix}-'))='{prefix}-' "
                     "and d.resetlogs_change#=(select resetlogs_change# from v$database)")
            # 仅已核实、检查点未变且无模糊写入的只读种子库文件不参与归档起点计算。
            # 仍对全部文件核对覆盖、恢复上界和备份集读回，普通只读 PDB 不豁免。
            inventory_sql += f"""
select 'AIOPS_BOUNDS|'||
       min(case when d.con_id=2 and d.absolute_fuzzy_change#=0 and exists (
           select 1 from v$datafile f join v$pdbs c on c.con_id=f.con_id
           where c.con_id=d.con_id and c.name='PDB$SEED' and c.open_mode='READ ONLY'
             and c.guid=d.guid and f.file#=d.file# and f.creation_change#=d.creation_change#
             and f.checkpoint_change#=d.checkpoint_change#
       ) then null else d.checkpoint_change# end)||'|'||
       max(greatest(d.checkpoint_change#,nvl(d.absolute_fuzzy_change#,0)))
from v$backup_datafile d join v$backup_piece p using(set_stamp,set_count)
where d.file#>0 and {scope};
select distinct 'AIOPS_REDO|'||d.first_change#||'|'||d.next_change#
from v$backup_redolog d join v$backup_piece p using(set_stamp,set_count)
where d.thread#=(select thread# from v$instance) and {scope};"""
        try:
            inventory = await self._sql(tools["sqlplus"], env, source, root, inventory_sql, readonly=False)
        except _InventoryQueryError as exc:
            return BackupResult(1, None, message=str(exc))
        if not inventory or not inventory.strip():
            return BackupResult(1, None, message="RMAN 备份清单查询未返回结果")
        if _rows(inventory, "AIOPS_DATAFILES") != [["YES"]]:
            return BackupResult(1, None, message="RMAN 备份清单未确认全部目标数据文件已覆盖")
        window = _recovery_window(inventory)
        if not approved.oracle_pdb_name and not window:
            return BackupResult(1, None, message="归档未连续覆盖数据文件的一致性检查点，不能确认整库恢复范围")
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
            return BackupResult(rc or 1, None, message=_rman_failure("备份片读回校验", output, err))
        fingerprint = sha256(repr(sorted(pieces)).encode()).hexdigest()
        manifest = [[Path(name).name, int(size)] for name, size in sorted(pieces)]
        digests = None
        if self._environment.oracle_media_root:
            from aiops_agent.adapters.backup_media import piece_digests
            try:
                digests = await asyncio.to_thread(
                    piece_digests, Path(self._environment.oracle_media_root), prefix.name, manifest,
                )
            except (OSError, ValueError):
                return BackupResult(1, None, message="备份片与执行端只读介质不一致，请核对挂载和文件大小")
        return BackupResult(0, BackupArtifact(
            approved.storage_key, prefix.name, datetime.now(UTC), True, fingerprint=fingerprint,
            minimum_scn=window[1] if window else None,
            media={"format": "RMAN_REMOTE", "scn_window": list(window) if window else None,
                   "identity": approved.source_identity, "pieces": manifest, "digests": digests},
            size_bytes=sum(int(piece[1]) for piece in pieces),
        ))
