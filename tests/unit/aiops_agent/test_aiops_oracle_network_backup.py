"""Oracle 远程执行的绑定、预检缺项与固定命令，不连接真实目标。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from pathlib import Path
import stat

import pytest
from pydantic import ValidationError

from aiops_agent.adapters.oracle_network_backup import OracleNetworkBackup, _descriptor, _guard, _guarded_rman_script, _trusted_oracle_home
from aiops_agent.application.data_protection_backup import render_backup
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected, describe_backup_issues
from aiops_agent.config import NetworkBackupEnvironment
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


def _backend(*, root=ROOT, pdb=PDB, bound=PDB, repo="1"):
    source = SimpleNamespace(
        target_id=uuid7(), revision=9, credential_revision="versioned",
        profile=TargetEndpoint(host="example.invalid", port=1521, service="orders", tls_enabled=False),
        container_scope="PDB", pdb_name="ORDERS", username="C##TEST", password="no-real-password",
    )
    adapter = OracleNetworkBackup(environment=NetworkBackupEnvironment(), source=AsyncMock(return_value=source),
                                  run=AsyncMock(), probe=AsyncMock())
    adapter._tools = AsyncMock(return_value=({"sqlplus": "/native/sqlplus", "rman": "/native/rman"}, {}))

    async def sql(tool, env, identity, descriptor, query, **kwargs):
        assert identity == source
        if "AIOPS_REPOSITORY|" in query:
            assert "dba_directories" in query and "AUTHENTICATED_IDENTITY" in query
            return "AIOPS_REPOSITORY|" + repo
        if "(SERVICE_NAME=orders)" in descriptor:
            assert "sys_context('USERENV','CON_ID')" in query
            return bound
        assert "(SERVICE_NAME=EXAMPLE_ROOT)" in descriptor or "(SID=EXAMPLE_ROOT)" in descriptor
        return "\n".join((root, AUTH, pdb))
    adapter._sql = sql
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["SERVICE", "SID"])
async def test_platform_oracle_uses_bound_pdb_and_approved_server_path(kind):
    settings = _settings(kind=kind)
    backend = _backend()
    approved, *_ = await backend.prepare({}, uuid7(), settings)
    backend._tools.assert_awaited_once_with("/opt/oracle/test-client19")
    assert approved.backup_worker_id == MANAGED_BACKUP_WORKER
    assert (approved.oracle_pdb_name, approved.oracle_pdb_guid) == ("ORDERS", GUID)
    invocation = render_backup(settings, uuid7(), db_version="19c", oracle_pdb_name="ORDERS")
    assert "PLUGGABLE DATABASE ORDERS PLUS ARCHIVELOG" in invocation.command_file
    assert invocation.output_directory.startswith("/srv/oracle-backup/aiops-")
    assert invocation.output_directory + "-%U.bkp" in invocation.command_file
    guard = _guard(approved, settings.backup_directory, "C##TEST")
    assert "name='ORDERS'" in guard and GUID in guard and "AUTHENTICATED_IDENTITY" in guard
    assert "dba_tab_privs" in guard and "/srv/oracle-backup" in guard
    script = _guarded_rman_script("CONNECT TARGET ...;\n", guard, invocation.command_file)
    assert script.startswith('CONNECT TARGET ...;\nRUN {\n  SQL "declare')
    assert script.index("raise_application_error") < script.index("ALLOCATE CHANNEL")


@pytest.mark.asyncio
async def test_oracle_preflight_keeps_independent_missing_items():
    backend = _backend(root=ROOT.replace("ARCHIVELOG", "NOARCHIVELOG").replace("|YES|FALSE", "|NO|FALSE"),
                       bound=PDB.replace(GUID, "F" * 32), repo="0")
    with pytest.raises(BackupPreflightRejected) as caught:
        await backend.prepare({}, uuid7(), _settings())
    assert set(caught.value.issues) == {
        "ORACLE_ARCHIVELOG_REQUIRED", "ORACLE_SPFILE_REQUIRED", "ORACLE_PDB_IDENTITY_UNVERIFIED",
        "ORACLE_BACKUP_DIRECTORY_UNAPPROVED",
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


@pytest.mark.asyncio
async def test_untrusted_oracle_home_never_launches_tool(monkeypatch):
    backend = OracleNetworkBackup(environment=NetworkBackupEnvironment(), source=AsyncMock(),
                                  run=AsyncMock(), probe=AsyncMock())
    monkeypatch.setattr("aiops_agent.adapters.oracle_network_backup._trusted_oracle_home", lambda path: None)
    assert await backend._tools("/opt/oracle/unsafe") == ({}, {})
    backend._probe.assert_not_awaited()
