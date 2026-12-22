"""从现有只读 Target 连接采集独立的 Oracle 备份身份锚点。"""

import asyncio
from re import fullmatch

import oracledb
from pydantic import ValidationError

from aiops_agent.application.data_protection_preflight import BackupPreflightRejected
from platform_core.contracts.aiops.configuration import DATABASE_VERSION_PREFIXES, TargetEndpoint
from platform_core.contracts.aiops.data_protection import OracleBackupSourceIdentity


_DATABASE = """
select to_number(sys_context('USERENV','CON_ID')), sys_context('USERENV','CON_NAME'),
       cdb, dbid, upper(db_unique_name), database_role
from v$database
"""
_PDB = """
select name, dbid, rawtohex(guid) from v$pdbs
where con_id = to_number(sys_context('USERENV','CON_ID')) and con_id > 2
"""
_CDB_ID = "select dbid from v$containers where con_id = 1 and name = 'CDB$ROOT'"


def _missing_privilege(exc):
    detail = exc.args[0] if exc.args else None
    return getattr(detail, "code", None) in (942, 1031)


def _identity(**facts):
    try:
        return OracleBackupSourceIdentity(**facts)
    except ValidationError:
        raise BackupPreflightRejected(("ORACLE_TARGET_IDENTITY_UNAVAILABLE",)) from None


async def _observe(connection, target):
    if not str(connection.version).startswith(DATABASE_VERSION_PREFIXES[("ORACLE", target.version_code)]):
        raise BackupPreflightRejected(("BACKUP_VERSION_MISMATCH",))
    with connection.cursor() as cursor:
        await cursor.execute(_DATABASE)
        row = await cursor.fetchone()
        if not row:
            raise BackupPreflightRejected(("ORACLE_TARGET_IDENTITY_UNAVAILABLE",))
        con_id, name, cdb, dbid, unique_name, role = row
        scope = target.oracle_container_scope
        if role != "PRIMARY" or (
            (scope == "NON_CDB" and cdb != "NO")
            or (scope == "CDB_ROOT" and (cdb != "YES" or con_id != 1 or name != "CDB$ROOT"))
            or (scope == "PDB" and (cdb != "YES" or not con_id or con_id <= 2
                                    or name != (target.oracle_pdb_name or "").upper()))
        ):
            raise BackupPreflightRejected(("BACKUP_SOURCE_MISMATCH",))
        if scope == "PDB":
            await cursor.execute(_PDB)
            pdb = await cursor.fetchone()
            if not pdb or pdb[0] != name:
                raise BackupPreflightRejected(("ORACLE_TARGET_IDENTITY_UNAVAILABLE",))
            # 不假定 PDB 会话看到的 V$DATABASE.DBID 是 CDB DBID。读不到明确的 CDB 记录时交给源端核验。
            root = None
            try:
                await cursor.execute(_CDB_ID)
                root = await cursor.fetchone()
            except oracledb.DatabaseError as exc:
                if not _missing_privilege(exc):
                    raise
            return _identity(
                dbid=root[0] if root else None, db_unique_name=unique_name, pdb_dbid=pdb[1], pdb_guid=pdb[2],
            )
        return _identity(dbid=dbid, db_unique_name=unique_name)


async def oracle_backup_target_identity(*, uow, credentials, scope, target):
    if not target.readonly_connection_enabled or not target.endpoint_json or not target.diagnostic_credential_id:
        raise BackupPreflightRejected(("ORACLE_TARGET_CONNECTION_REQUIRED",))
    try:
        endpoint = TargetEndpoint.model_validate(target.endpoint_json)
        if not fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,255}", endpoint.service or ""):
            raise BackupPreflightRejected(("ORACLE_TARGET_CONNECTION_REQUIRED",))
        if endpoint.tls_profile_ref:
            raise BackupPreflightRejected(("BACKUP_TLS_PROFILE_UNSUPPORTED",))
        credential = await credentials.read(
            **scope, uow=uow, credential_id=target.diagnostic_credential_id,
            credential_kind="target_diagnostic", external_key=target.target_id,
        )
        params = oracledb.ConnectParams(
            host=endpoint.host, port=endpoint.port, service_name=endpoint.service,
            protocol="tcps" if endpoint.tls_enabled else "tcp",
            ssl_server_dn_match=True, tcp_connect_timeout=5, retry_count=0,
        )
        async with asyncio.timeout(8):
            async with oracledb.connect_async(user=credential["username"], password=credential["password"],
                                              params=params) as connection:
                connection.call_timeout = 4_000
                return await _observe(connection, target)
    except BackupPreflightRejected:
        raise
    except oracledb.DatabaseError as exc:
        if _missing_privilege(exc):
            raise BackupPreflightRejected(("ORACLE_TARGET_IDENTITY_UNAVAILABLE",)) from None
        raise BackupPreflightRejected(("ORACLE_TARGET_CONNECTION_REQUIRED",)) from None
    except (TimeoutError, KeyError, ValueError, oracledb.Error):
        raise BackupPreflightRejected(("ORACLE_TARGET_CONNECTION_REQUIRED",)) from None
