"""Oracle 远程执行的绑定、预检缺项与固定命令，不连接真实目标。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from pathlib import Path
import stat

import pytest
from pydantic import ValidationError

from aiops_agent.adapters.oracle_network_backup import OracleNetworkBackup, _descriptor, _guard, _guarded_rman_script, _matches_oracle_client, _trusted_oracle_home
from aiops_agent.application.data_protection_backup import render_backup
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected, describe_backup_issues
from aiops_agent.config import AIOpsSettings, NetworkBackupEnvironment
from platform_core.contracts.aiops.configuration import TargetEndpoint
from platform_core.contracts.aiops.data_protection import MANAGED_BACKUP_WORKER, NetworkOracleBackupExecution, ProtectionPlanSettings
from platform_core.identity import uuid7


GUID = "0123456789ABCDEF0123456789ABCDEF"
ROOT = "AIOPS_FACTS|1234|EXAMPLE|ARCHIVELOG|PRIMARY|READ WRITE|19.3.0.0.0|YES|CDB$ROOT|YES|FALSE"
PDB = f"AIOPS_PDB|ORDERS|5678|{GUID}|READ WRITE|1|EXAMPLE"
AUTH = "AIOPS_AUTH|C##TEST|SYSBACKUP"


def _settings(scope="PDB", kind="SERVICE", allow=False):
    return ProtectionPlanSettings(
        tool="RMAN_REMOTE", backup_execution={
            "tool": "RMAN_REMOTE", "root_connect_kind": kind,
            "oracle_home": "/opt/oracle/test-client19",
            "root_connect_name": "EXAMPLE_ROOT", "allow_cdb_backup": allow,
        },
        oracle_backup_scope=scope, backup_directory="/srv/oracle-backup",
    )


def _backend(*, root=ROOT, pdb=PDB, bound=PDB):
    source = SimpleNamespace(
        target_id=uuid7(), version="19c", revision=9, credential_revision="versioned",
        profile=TargetEndpoint(host="example.invalid", port=1521, service="orders", tls_enabled=False),
        container_scope="PDB", pdb_name="ORDERS", username="C##TEST", password="no-real-password",
    )
    adapter = OracleNetworkBackup(environment=NetworkBackupEnvironment(), source=AsyncMock(return_value=source),
                                  run=AsyncMock(), probe=AsyncMock())
    adapter._tools = AsyncMock(return_value=({"sqlplus": "/native/sqlplus", "rman": "/native/rman"}, {}))

    async def sql(tool, env, identity, descriptor, query, **kwargs):
        assert identity == source
        assert "dba_directories" not in query.lower() and "dba_tab_privs" not in query.lower()
        if "(SERVICE_NAME=orders)" in descriptor:
            assert "sys_context('USERENV','CON_ID')" in query
            return bound
        assert "(SERVICE_NAME=EXAMPLE_ROOT)" in descriptor or "(SID=EXAMPLE_ROOT)" in descriptor
        return "\n".join((root, AUTH, pdb))
    adapter._sql = sql
    return adapter


@pytest.mark.parametrize("path", ["relative/path", "/backup/../data", "/"])
def test_remote_rman_rejects_invalid_server_path(path):
    with pytest.raises(ValidationError):
        ProtectionPlanSettings.model_validate({**_settings().model_dump(), "backup_directory": path})


@pytest.mark.asyncio
async def test_remote_rman_still_requires_server_path():
    with pytest.raises(BackupPreflightRejected) as caught:
        await _backend().prepare({}, uuid7(), _settings().model_copy(update={"backup_directory": None}))
    assert caught.value.issues == ("ORACLE_BACKUP_DIRECTORY_REQUIRED",)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["SERVICE", "SID"])
async def test_platform_oracle_uses_bound_pdb_and_server_path_without_directory_object(kind):
    settings = _settings(kind=kind)
    backend = _backend()
    approved, *_ = await backend.prepare({}, uuid7(), settings)
    backend._tools.assert_awaited_once_with("/opt/oracle/test-client19", "19c")
    assert approved.backup_worker_id == MANAGED_BACKUP_WORKER
    assert (approved.oracle_pdb_name, approved.oracle_pdb_guid) == ("ORDERS", GUID)
    invocation = render_backup(settings, uuid7(), db_version="19c", oracle_pdb_name="ORDERS")
    assert "PLUGGABLE DATABASE ORDERS PLUS ARCHIVELOG" in invocation.command_file
    assert invocation.output_directory.startswith("/srv/oracle-backup/aiops-")
    assert invocation.output_directory + "-%U.bkp" in invocation.command_file
    guard = _guard(approved, "C##TEST")
    assert "name=''ORDERS''" in guard and f"hextoraw(''{GUID}'')" in guard
    assert "sys_context(''USERENV'',''AUTHENTICATED_IDENTITY'')" in guard
    assert "'" not in guard.replace("''", "")
    script = _guarded_rman_script("CONNECT TARGET ...;\n", guard, invocation.command_file)
    assert "dba_directories" not in script.lower() and "dba_tab_privs" not in script.lower()
    assert script.startswith('CONNECT TARGET ...;\nRUN {\n  SQL "declare')
    assert script.index("raise_application_error") < script.index("ALLOCATE CHANNEL")


@pytest.mark.asyncio
async def test_oracle_preflight_keeps_independent_missing_items():
    backend = _backend(root=ROOT.replace("ARCHIVELOG", "NOARCHIVELOG").replace("|YES|FALSE", "|NO|FALSE"),
                       bound=PDB.replace(GUID, "F" * 32))
    with pytest.raises(BackupPreflightRejected) as caught:
        await backend.prepare({}, uuid7(), _settings())
    assert set(caught.value.issues) == {
        "ORACLE_ARCHIVELOG_REQUIRED", "ORACLE_SPFILE_REQUIRED", "ORACLE_PDB_IDENTITY_UNVERIFIED",
    }


@pytest.mark.asyncio
async def test_root_backup_scope_needs_plan_and_deployment_approval():
    backend = _backend()
    with pytest.raises(BackupPreflightRejected) as caught:
        await backend.prepare({}, uuid7(), _settings("DATABASE", allow=True))
    assert caught.value.issues == ("ORACLE_CDB_BACKUP_NOT_AUTHORIZED",)
    backend._environment = NetworkBackupEnvironment(oracle_permit_cdb_from_pdb=True)
    approved, *_ = await backend.prepare({}, uuid7(), _settings("DATABASE", allow=True))
    assert approved.oracle_pdb_name is None and approved.source_identity["pdb_guid"] == GUID
    guard = _guard(approved, "C##TEST")
    assert "''CDB$ROOT''" in guard and "''C##TEST''" in guard
    assert "raise_application_error(-20041, ''AIOps backup binding changed'')" in guard
    assert "'" not in guard.replace("''", "")


def test_descriptor_preserves_tls_and_disallows_control_characters():
    endpoint = TargetEndpoint(host="example.invalid", port=2484, service="orders", tls_enabled=True)
    assert "(PROTOCOL=TCPS)" in _descriptor(endpoint, "SERVICE", "roots")
    assert "(SSL_SERVER_DN_MATCH=YES)" in _descriptor(endpoint, "SERVICE", "roots")
    assert _descriptor(endpoint, "SERVICE", "roots)(HOST=other)") is None


@pytest.mark.asyncio
async def test_missing_oracle_client_points_to_platform_tool_configuration():
    backend = _backend()
    backend._tools.return_value = ({}, {})
    with pytest.raises(BackupPreflightRejected) as caught:
        await backend.prepare({}, uuid7(), _settings())
    issue, = describe_backup_issues(caught.value.code, caught.value.issues, tool="RMAN_REMOTE")
    assert issue.code == "BACKUP_TOOL_UNAVAILABLE"
    assert "SQL*Plus 和 RMAN" in issue.title
    assert "/opt/oracle" in issue.action and "备份计划" in issue.action


@pytest.mark.parametrize("path", ["/tmp/client19", "/opt/oracle/../client19", "/opt/oracle"])
def test_oracle_home_disallows_unmanaged_paths(path):
    with pytest.raises(ValidationError):
        NetworkOracleBackupExecution(tool="RMAN_REMOTE", oracle_home=path)


@pytest.mark.parametrize(("uid", "mode", "allowed"), [(0, 0o755, True), (1000, 0o755, False), (0, 0o775, False)])
def test_oracle_home_checks_native_tool_owners_and_write_permission(monkeypatch, uid, mode, allowed):
    module = "aiops_agent.adapters.oracle_network_backup"
    home = "/opt/oracle/test-client19"
    monkeypatch.setattr(f"{module}._local_path", lambda path, **kwargs: Path(path))
    monkeypatch.setattr(f"{module}.os.walk", lambda path, **kwargs: [(home, [], ["rman"])])
    monkeypatch.setattr(Path, "lstat", lambda p: SimpleNamespace(
        st_uid=uid if p.name == "rman" else 0,
        st_mode=stat.S_IFREG | mode if p.name == "rman" else stat.S_IFDIR | 0o755,
    ))
    assert _trusted_oracle_home(home) == (home if allowed else None)


def test_oracle_dev_user_home_requires_explicit_development_configuration():
    assert not NetworkBackupEnvironment().oracle_allow_dev_user_home
    with pytest.raises(ValidationError):
        NetworkBackupEnvironment(oracle_allow_dev_user_home="true")
    config = NetworkBackupEnvironment(oracle_allow_dev_user_home=True)
    assert AIOpsSettings(environment="development", network_backup=config).network_backup.oracle_allow_dev_user_home
    for environment in ("production", "staging", "unknown"):
        with pytest.raises(ValidationError, match="oracle_allow_dev_user_home"):
            AIOpsSettings(environment=environment, network_backup=config)


@pytest.mark.parametrize(("unsafe", "uid", "mode"), [
    ("", 1000, 0o755), ("lib/libclient.so", 1001, 0o755), ("lib/libclient.so", 1000, 0o775),
    ("bin/rman", 1000, 0o4755), ("bin/sqlplus", 1000, 0o757), ("bin", 1000, 0o777),
    ("lib", 1000, 0o775), ("lib/alias.so", 1000, 0o777), ("sqlplus/admin/glogin.sql", 1000, 0o664),
    ("/opt", 1000, 0o755), ("/opt/oracle", 1001, 0o755),
])
def test_development_home_checks_runtime_only(monkeypatch, unsafe, uid, mode):
    module = "aiops_agent.adapters.oracle_network_backup"
    home = Path("/opt/oracle/client19")
    files = {"lib": ["libclient.so", "static.a"], "sqlplus/admin": ["glogin.sql"]}

    if unsafe == "lib/alias.so":
        files["lib"].append("alias.so")

    def attrs(path):
        owner = 1000 if path.is_relative_to("/opt/oracle") else 0
        kind = stat.S_IFREG if path.suffix or path.parent.name == "bin" else stat.S_IFDIR
        permissions = 0o664 if path.suffix == ".a" else 0o755
        if unsafe and path == home / unsafe:
            owner, permissions = uid, mode
        return SimpleNamespace(st_uid=owner, st_mode=kind | permissions)

    monkeypatch.setattr(f"{module}._local_path", lambda path, **kwargs: Path(path))
    monkeypatch.setattr(f"{module}.os.geteuid", lambda: 1000)
    monkeypatch.setattr(f"{module}.os.path.lexists", lambda path: path == home / "sqlplus/admin")
    monkeypatch.setattr(f"{module}.os.walk", lambda path, **kwargs: [(path, [], files[str(path.relative_to(home))])])
    monkeypatch.setattr(Path, "lstat", attrs)
    monkeypatch.setattr(Path, "is_symlink", lambda path: path.name == "alias.so")
    monkeypatch.setattr(f"{module}.os.readlink", lambda path: "../outside.so")
    assert _trusted_oracle_home(str(home), allow_dev_user=True) == (None if unsafe else str(home))


@pytest.mark.asyncio
async def test_dev_user_exception_is_pinned_to_configured_version_home(monkeypatch):
    config = NetworkBackupEnvironment(oracle_allow_dev_user_home=True)
    backend = _backend()
    seen = []
    monkeypatch.setattr("aiops_agent.adapters.oracle_network_backup._trusted_oracle_home",
                        lambda path, *, allow_dev_user: seen.append(allow_dev_user))
    backend._environment = config
    for path in (config.oracle19_home, config.oracle26_home, "/opt/oracle/other"):
        await OracleNetworkBackup._tools(backend, path, "19c")
    assert seen == [True, False, False]
    backend._probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_untrusted_oracle_home_never_launches_tool(monkeypatch):
    backend = OracleNetworkBackup(environment=NetworkBackupEnvironment(), source=AsyncMock(),
                                  run=AsyncMock(), probe=AsyncMock())
    monkeypatch.setattr("aiops_agent.adapters.oracle_network_backup._trusted_oracle_home", lambda path, **kwargs: None)
    assert await backend._tools("/opt/oracle/unsafe", "19c") == ({}, {})
    backend._probe.assert_not_awaited()


@pytest.mark.parametrize(("banner", "expected"), [
    ("Release 19.0.0.0.0 - Production\nVersion 19.3.0.0.0", "19c"),
    ("Release 23.0.0.0.0 - Production\nVersion 23.26.1.0.0", "26ai"),
    ("Release 23.26.0.0.0 - Production", "26ai"),
    ("Release 26.0.0.0.0 - Production", "26ai"),
    ("Release 23.0.0.0.0 - Production\nVersion 23.9.0.0.0", None),
    ("Release 23.0.0.0.0 - Production", None),
    ("Release 19.0.0.0.0\nVersion 23.26.0.0.0", None),
])
def test_oracle_client_release_and_full_version(banner, expected):
    for version in ("19c", "26ai"):
        assert _matches_oracle_client(version, banner) == (expected == version)


@pytest.mark.asyncio
async def test_26ai_never_substitutes_a_19c_rman(monkeypatch):
    module = "aiops_agent.adapters.oracle_network_backup"
    home = "/opt/oracle/custom26"
    monkeypatch.setattr(f"{module}._trusted_oracle_home", lambda path, **kwargs: path)
    monkeypatch.setattr(f"{module}._local_path", lambda path, **kwargs: Path(path))
    monkeypatch.setattr(Path, "stat", lambda path: SimpleNamespace(st_mode=stat.S_IFREG | 0o755))
    probe = AsyncMock(side_effect=[(0, "SQL*Plus: Release 23.0.0.0.0\nVersion 23.26.0.0.0", ""),
                                   (0, "Recovery Manager: Release 19.0.0.0.0", "")])
    backend = OracleNetworkBackup(environment=NetworkBackupEnvironment(oracle26_home=home),
                                  source=AsyncMock(), run=AsyncMock(), probe=probe)
    tools, env = await backend._tools(home, "26ai")
    assert tools == {"sqlplus": f"{home}/bin/sqlplus"}
    assert env == {"ORACLE_HOME": home, "LD_LIBRARY_PATH": f"{home}/lib"}
    assert {call.args[0] for call in probe.await_args_list} == {f"{home}/bin/sqlplus", f"{home}/bin/rman"}


@pytest.mark.asyncio
async def test_remote_26ai_uses_platform_home_and_checks_server():
    backend = _backend(root=ROOT.replace("19.3.", "23.26."))
    backend._source.return_value.version = "26ai"
    settings = _settings()
    settings = settings.model_copy(update={
        "backup_execution": settings.backup_execution.model_copy(update={"oracle_home": None}),
    })
    approved, *_ = await backend.prepare({}, uuid7(), settings)
    assert approved.db_version == "26ai" and approved.tool == "RMAN_REMOTE"
    backend._tools.assert_awaited_once_with("/opt/oracle/client26", "26ai")
    backend._source.return_value.version = "19c"
    with pytest.raises(BackupPreflightRejected) as rejected:
        await backend.prepare({}, uuid7(), settings)
    assert "BACKUP_VERSION_MISMATCH" in rejected.value.issues


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "release", "home"), [
    ("19c", "19.3.", "/opt/oracle/client19"), ("26ai", "23.26.", "/opt/oracle/client26"),
])
@pytest.mark.parametrize("failure_stage", [None, "备份", "备份片读回校验"])
async def test_client_rman_executes_and_validates_without_host_access(version, release, home, failure_stage):
    from aiops_agent.application.data_protection_jobs import _snapshot_binding

    backend = _backend(root=ROOT.replace("19.3.", release))
    backend._source.return_value.version = version
    settings = _settings()
    settings = settings.model_copy(update={
        "backup_execution": settings.backup_execution.model_copy(update={"oracle_home": None}),
    })
    resource_id, run_id = uuid7(), uuid7()
    backend._tools.return_value = (backend._tools.return_value[0], {"ORACLE_HOME": home})
    approved, *_ = await backend.prepare({}, resource_id, settings)
    backend._tools.assert_awaited_once_with(home, version)
    invocation = render_backup(settings, run_id, db_version=version, oracle_pdb_name="ORDERS")
    work = SimpleNamespace(scope={}, resource_id=resource_id, run_id=run_id, operation="BACKUP", backup=None,
                           snapshot={"approval": {"binding": _snapshot_binding(approved)}})
    probe_sql = backend._sql

    async def sql(tool, env, source, descriptor, query, **kwargs):
        if "AIOPS_PIECE|" in query:
            return ("AIOPS_BOUNDS|51|60\nAIOPS_REDO|45|70\nAIOPS_DATAFILES|YES\nAIOPS_SET|1|D|YES|YES|YES\nAIOPS_SET|2|L|NO|NO|NO\n"
                    f"AIOPS_PIECE|{invocation.output_directory}-piece.bkp|12345")
        return await probe_sql(tool, env, source, descriptor, query, **kwargs)

    backend._sql = sql
    replies = [(0, "", ""), (0, "validation complete\nvalidation complete", "")]
    if failure_stage:
        replies[0 if failure_stage == "备份" else 1] = (
            1, "CONNECT TARGET 'sensitive';\nRMAN-00569: stack\nRMAN-03009: failure\n",
            "RMAN-10015: sensitive SQL\nRMAN-10015: repeated\nORA-06550: line 1\n",
        )
    backend._run.side_effect = replies
    before = AsyncMock()
    result = await backend.backup(work, invocation, settings, before_write=before)
    before.assert_awaited_once()
    if failure_stage:
        assert result.exit_code == 1 and result.artifact is None
        assert result.message == f"RMAN {failure_stage}失败：PL/SQL 编译失败（RMAN-03009、RMAN-10015、ORA-06550）"
        assert backend._run.await_count == (1 if failure_stage == "备份" else 2)
        return
    assert result.artifact.size_bytes == 12345 and result.artifact.checksum_verified
    backup, check = backend._run.await_args_list
    assert backup.args == check.args == ("/native/rman", ("nocatalog",))
    for call in (backup, check):
        script = call.kwargs["script"]
        assert "''CDB$ROOT''" in script and "name=''ORDERS''" in script
        assert "AS SYSBACKUP';" in script
    assert "TAG 'AIOPS_" in backup.kwargs["script"]
    assert "VALIDATE BACKUPSET 1, 2" in check.kwargs["script"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("fault", "error"), [
    (None, None),
    ("sqlplus", "RMAN 备份清单查询失败（SP2-0734、SP2-0042）"),
    ("oracle", "RMAN 备份清单查询失败（ORA-00904）"),
    ("missing_file", "未确认全部目标数据文件已覆盖"),
    ("gap", "归档未连续覆盖"),
])
async def test_whole_database_inventory_and_redo_checks(fault, error):
    from aiops_agent.application.data_protection_jobs import _snapshot_binding

    backend = _backend()
    backend._environment = NetworkBackupEnvironment(oracle_permit_cdb_from_pdb=True)
    backend._tools.return_value[1]["ORACLE_HOME"] = "/opt/oracle/test-client19"
    settings = _settings("DATABASE", allow=True)
    resource_id, run_id = uuid7(), uuid7()
    approved, *_ = await backend.prepare({}, resource_id, settings)
    invocation = render_backup(settings, run_id, db_version="19c")
    work = SimpleNamespace(scope={}, resource_id=resource_id, run_id=run_id, operation="BACKUP", backup=None,
                           snapshot={"approval": {"binding": _snapshot_binding(approved)}})
    probe_sql = backend._sql

    async def sql(*args, **kwargs):
        if kwargs.get("readonly") is False:
            return await OracleNetworkBackup._sql(backend, *args, **kwargs)
        return await probe_sql(*args, **kwargs)

    backend._sql = sql
    inventory = ("AIOPS_SET|11|D|YES|YES|YES\nAIOPS_SET|12|L|NO|NO|NO\n"
                 f"AIOPS_PIECE|{invocation.output_directory}-piece.bkp|12345\n"
                 "AIOPS_DATAFILES|YES\nAIOPS_BOUNDS|8902315|8902318\n"
                 "AIOPS_REDO|8785480|8902317\nAIOPS_REDO|8902317|8902324\n")
    if fault == "missing_file":
        inventory = inventory.replace("AIOPS_DATAFILES|YES", "AIOPS_DATAFILES|NO")
    if fault == "gap":
        inventory = inventory.replace("AIOPS_REDO|8902317", "AIOPS_REDO|8902318")
    if fault == "sqlplus":
        inventory += "SP2-0734: private SQL\nSP2-0734: repeated\nSP2-0042: private text\n"
    stderr = "ORA-00904: private SQL" if fault == "oracle" else ""
    backend._run.side_effect = [(0, "", ""), (int(bool(stderr)), inventory, stderr),
                                (0, "validation complete\nvalidation complete", "")]
    result = await backend.backup(work, invocation, settings)
    script = backend._run.await_args_list[1].kwargs["script"]
    assert "set sqlblanklines on" in script
    assert all(line.strip() for line in script.splitlines())
    coverage, bounds = script.split("select 'AIOPS_BOUNDS|")
    assert "PDB$SEED" not in coverage and "from v$datafile f" in coverage
    assert "c.name='PDB$SEED' and c.open_mode='READ ONLY'" in bounds
    assert "c.guid=d.guid" in bounds and "d.absolute_fuzzy_change#=0" in bounds
    assert "f.checkpoint_change#=d.checkpoint_change#" in bounds
    assert "then null else d.checkpoint_change# end" in bounds
    if error:
        assert result.exit_code and result.artifact is None and backend._run.await_count == 2
        assert error in result.message and "private" not in result.message
    else:
        assert result.artifact.media["scn_window"] == [8902315, 8902318, 8902323]
        assert "VALIDATE BACKUPSET 11, 12" in backend._run.await_args_list[2].kwargs["script"]
