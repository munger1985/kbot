"""Oracle 服务端脚本和固定 SSH 协议回归；不访问真实数据库、主机或 SSH。"""

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from aiops_agent.adapters.oracle_ssh_backup import OracleSshBackup, _SSH_OPTIONS, _call
from aiops_agent.adapters.oracle_backup_target import _observe, oracle_backup_target_identity
from aiops_agent.application.configuration.data_protection_service import DataProtectionConfigurationMixin
from aiops_agent.application.data_protection_backup import render_work_backup
from aiops_agent.application.data_protection_execution import DrillRejected
from aiops_agent.application.data_protection_jobs import ProtectionWork, _snapshot_binding
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.application.oracle_source_backup import (
    ORACLE_SSH_COMMAND, ORACLE_SSH_CREDENTIAL_KIND, ORACLE_SSH_PROTOCOL, oracle_manual_profile,
    oracle_source_backup, render_oracle_source_script,
)
from platform_core.contracts.aiops.data_protection import (
    MANAGED_BACKUP_WORKER, OracleBackupDiscovery, OracleBackupScriptRequest, OracleBackupSourceIdentity,
    OracleScriptBackupReport, ProtectionBackupIdentityInput,
    ProtectionBackupSave, ProtectionBackupScheduleChange, ProtectionPlanSettings,
)
from platform_core.identity import uuid7


_PRIVATE_KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nZml4dHVyZQ==\n-----END OPENSSH PRIVATE KEY-----\n"
_HOST_KEY = "ssh-ed25519 " + "A" * 68
_GUID = "0123456789ABCDEF0123456789ABCDEF"
_ANCHOR = OracleBackupSourceIdentity(db_unique_name="ORDCDB", pdb_guid=_GUID, pdb_dbid=67890)
_IDENTITY = _ANCHOR.model_copy(update={"dbid": 12345, "oracle_sid": "ORDCDB"})
_CDB_IDENTITY = OracleBackupSourceIdentity(dbid=12345, db_unique_name="ORDCDB")


def _target(*, container="PDB", version="19c"):
    return SimpleNamespace(
        db_type="ORACLE", version_code=version, db_role="PRIMARY", status="ENABLED",
        deployment_type="SINGLE_INSTANCE", oracle_container_scope=container,
        oracle_pdb_name="ORDERS" if container == "PDB" else None,
        target_id=uuid7(), row_version=7, responsibility_group_id=uuid7(),
    )


def _settings(tool="RMAN_SCRIPT", *, directory="/backups/oracle", scope="PDB", authorize=False):
    ssh = tool == "RMAN_SSH"
    return ProtectionPlanSettings(
        tool=tool, oracle_backup_scope=scope, backup_directory=str(directory), backup_parallelism=2,
        backup_execution={
            "tool": tool, "allow_cdb_backup": authorize,
            **({"ssh_host": "oracle.example", "ssh_port": 2222, "ssh_host_key": _HOST_KEY} if ssh else {}),
        },
        backup_schedule={"cron": "0 2 * * *", "timezone": "UTC"} if ssh else None,
    )


def test_source_binding_validates_scope_and_escapes_rman_inputs():
    target, resource_id = _target(), uuid7()
    settings = _settings()
    binding = oracle_source_backup(target, resource_id, settings, _ANCHOR)
    script = render_oracle_source_script(binding, settings, manual_id=uuid7(), identity=_IDENTITY)
    assert "PLUGGABLE DATABASE ORDERS" in script and _GUID in script
    assert 'sys_context(' in script and 'CDB$ROOT' in script
    assert "VALIDATE BACKUPSET" in script and "BACKUP CURRENT CONTROLFILE" in script
    assert "BACKUP SPFILE" in script and "PLUS ARCHIVELOG" in script
    assert _PRIVATE_KEY not in script
    with pytest.raises(ValueError, match="DBA 授权"):
        oracle_source_backup(target, resource_id, _settings(scope="DATABASE"), _ANCHOR)
    entire = _settings(scope="DATABASE", authorize=True)
    cdb = oracle_source_backup(target, resource_id, entire, _ANCHOR)
    assert binding.profile != cdb.profile
    assert "PLUGGABLE DATABASE" not in render_oracle_source_script(cdb, entire, manual_id=uuid7(), identity=_IDENTITY)
    assert "p.dbid=67890" in script and "d.dbid=__SOURCE_DBID__" in script
    with pytest.raises(ValidationError):
        ProtectionBackupSave(expected_revision=0, settings={"backup_execution": {"tool": "RMAN_SCRIPT", "dbid": 1}})
    with pytest.raises(ValidationError):
        _settings(directory="/backups/../../tmp")
    with pytest.raises(ValidationError):
        ProtectionBackupIdentityInput(username="root", auth_mode="SSH_PRIVATE_KEY", private_key=_PRIVATE_KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope, facts, expected", [
    ("PDB", [(3, "ORDERS", "YES", 999, "ORDCDB", "PRIMARY"), ("ORDERS", 67890, _GUID), None], _ANCHOR),
    ("PDB", [(3, "ORDERS", "YES", 999, "ORDCDB", "PRIMARY"), ("ORDERS", 67890, _GUID), (12345,)], _IDENTITY.model_copy(update={"oracle_sid": None})),
    ("CDB_ROOT", [(1, "CDB$ROOT", "YES", 12345, "ORDCDB", "PRIMARY")], _CDB_IDENTITY),
    ("NON_CDB", [(0, None, "NO", 12345, "ORDCDB", "PRIMARY")], _CDB_IDENTITY),
    ("PDB", [(1, "CDB$ROOT", "YES", 12345, "ORDCDB", "PRIMARY")], None),
])
async def test_readonly_target_observation_never_treats_the_pdb_session_dbid_as_cdb_dbid(scope, facts, expected):
    class Cursor:
        execute = AsyncMock()
        fetchone = AsyncMock(side_effect=facts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    connection = SimpleNamespace(version="19.3.0.0.0", cursor=Cursor)
    if expected is None:
        with pytest.raises(BackupPreflightRejected) as rejected:
            await _observe(connection, _target(container=scope))
        assert rejected.value.code == "BACKUP_SOURCE_MISMATCH"
    else:
        assert await _observe(connection, _target(container=scope)) == expected


@pytest.mark.asyncio
async def test_target_identity_uses_scoped_readonly_credentials_and_tls(monkeypatch):
    target = _target(container="CDB_ROOT")
    target.readonly_connection_enabled = True
    target.endpoint_json = {"host": "oracle.example", "port": 1521, "service": "ORDCDB", "tls_enabled": True}
    target.diagnostic_credential_id = uuid7()
    scope, uow = {"domain_id": 19}, object()
    credentials = SimpleNamespace(read=AsyncMock(return_value={"username": "diagnostic", "password": "fixture"}))
    connection = SimpleNamespace()

    @asynccontextmanager
    async def connect(*, user, password, params):
        assert params.protocol == "tcps" and params.ssl_server_dn_match
        assert params.host == "oracle.example" and params.service_name == "ORDCDB"
        assert user == "diagnostic" and password == "fixture"
        yield connection

    monkeypatch.setattr("aiops_agent.adapters.oracle_backup_target.oracledb.connect_async", connect)
    observe = AsyncMock(return_value=_CDB_IDENTITY)
    monkeypatch.setattr("aiops_agent.adapters.oracle_backup_target._observe", observe)
    assert await oracle_backup_target_identity(uow=uow, credentials=credentials, scope=scope, target=target) == _CDB_IDENTITY
    credentials.read.assert_awaited_once_with(
        uow=uow, **scope, credential_id=target.diagnostic_credential_id,
        credential_kind="target_diagnostic", external_key=target.target_id,
    )
    observe.assert_awaited_once_with(connection, target)
    target.readonly_connection_enabled = False
    with pytest.raises(BackupPreflightRejected) as rejected:
        await oracle_backup_target_identity(uow=uow, credentials=credentials, scope=scope, target=target)
    assert rejected.value.code == "ORACLE_TARGET_CONNECTION_REQUIRED" and credentials.read.await_count == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="生成脚本拒绝 root 执行")
@pytest.mark.parametrize("outcome", ["VERIFIED", "ORACLE_ARCHIVELOG_REQUIRED", "ORACLE_RMAN_VALIDATION_FAILED",
                                    "BACKUP_SOURCE_MISMATCH", "ORACLE_SOURCE_SID_REQUIRED"])
def test_generated_manual_script_runs_with_simulated_native_tools(tmp_path, outcome):
    home, directory = tmp_path / "oracle", tmp_path / "repository"
    (home / "bin").mkdir(parents=True)
    directory.mkdir()
    sqlplus = home / "bin" / "sqlplus"
    result = {"ORACLE_ARCHIVELOG_REQUIRED": "ORACLE_ARCHIVELOG_REQUIRED",
              "BACKUP_SOURCE_MISMATCH": "READY|67891"}.get(outcome, "READY|12345")
    sqlplus.write_text(
        "#!/bin/bash\nreadall=$(cat)\n"
        "if [[ $readall == *AIOPS_CHECK* ]]; then\n"
        f"  printf 'AIOPS_CHECK|{result}\\n'\n"
        "else\n"
        "  printf 'AIOPS_SET|1|D|NO|NO|YES\\nAIOPS_SET|2|L|NO|NO|NO\\n"
        "AIOPS_SET|3|D|YES|NO|NO\\nAIOPS_SET|4|D|NO|YES|NO\\nAIOPS_DATAFILES|YES\\n'\n"
        "fi\n"
    )
    rman = home / "bin" / "rman"
    rman.write_text(
        "#!/bin/bash\nreadall=$(cat)\n"
        "if [[ $readall == *'VALIDATE BACKUPSET'* ]]; then\n"
        + ("  printf 'validation complete\\n%.0s' 1 2 3 4\n" if outcome == "VERIFIED" else "  exit 1\n")
        + "else\n"
        + """  dir=$(sed -n "s/.*FORMAT '\\(.*\\)\\/%U\\.bkp'.*/\\1/p" <<< "$readall" | head -1)\n"""
        + '  [[ -n "$dir" && -d "$dir" && $readall == *"d.dbid=12345"* ]] || exit 1\n  printf data > "$dir/piece.bkp"\nfi\n'
    )
    for binary in (sqlplus, rman):
        binary.chmod(0o700)
    target, resource_id, run_id = _target(), uuid7(), uuid7()
    settings = _settings(directory=directory)
    binding = oracle_source_backup(target, resource_id, settings, _ANCHOR)
    script = render_oracle_source_script(binding, settings, manual_id=run_id, identity=_IDENTITY)
    env = {"ORACLE_HOME": str(home)}
    if outcome != "ORACLE_SOURCE_SID_REQUIRED":
        env["ORACLE_SID"] = "ORDCDB"
    run = subprocess.run(
        ["/bin/bash", "-s"], input=script, env=env, check=False,
        capture_output=True, text=True, timeout=5,
    )
    assert run.returncode == (0 if outcome == "VERIFIED" else 1), run.stderr
    report = OracleScriptBackupReport.model_validate(json.loads(run.stdout))
    assert report.run_id == run_id and report.profile == oracle_manual_profile(binding, _IDENTITY)
    assert report.outcome == ("VERIFIED" if outcome == "VERIFIED" else "FAILED")
    assert outcome in run.stderr
    assert (directory / f"aiops-{run_id}").exists() == (outcome in ("VERIFIED", "ORACLE_RMAN_VALIDATION_FAILED"))
    if outcome == "VERIFIED":
        discovered = subprocess.run(
            ["/bin/bash", "-s"], input=render_oracle_source_script(binding, settings, manual_id=uuid7()),
            env=env, capture_output=True, text=True, timeout=5, check=True,
        )
        identity = OracleBackupDiscovery.model_validate_json(discovered.stdout)
        assert identity.dbid == 12345 and identity.pdb_dbid == 67890 and identity.profile == binding.profile
        ssh_settings = _settings("RMAN_SSH", directory=directory)
        ssh_binding = oracle_source_backup(target, resource_id, ssh_settings, _ANCHOR)
        ssh_script = render_oracle_source_script(ssh_binding, ssh_settings)
        ssh_id = uuid7()
        frame = f"{ORACLE_SSH_PROTOCOL} PRECHECK {ssh_binding.profile} {ssh_id} 12345 ORDCDB\n"
        request = subprocess.run(
            ["/bin/bash", "-c", ssh_script], input=frame,
            env={**env, "SSH_ORIGINAL_COMMAND": ORACLE_SSH_COMMAND},
            check=False, capture_output=True, text=True, timeout=5,
        )
        assert request.returncode == 0
        assert request.stdout == f"{ORACLE_SSH_PROTOCOL}|{ssh_binding.profile}|{ssh_id}|READY\n"
        assert not (directory / f"aiops-{ssh_id}").exists()
        verified = subprocess.run(
            ["/bin/bash", "-c", ssh_script], input=frame.replace(" PRECHECK ", " BACKUP "),
            env={**env, "SSH_ORIGINAL_COMMAND": ORACLE_SSH_COMMAND},
            check=True, capture_output=True, text=True, timeout=5,
        )
        from hashlib import sha256
        piece = sha256(b"data").hexdigest()
        digest = sha256(f"{piece}  ./piece.bkp\n".encode()).hexdigest()
        assert verified.stdout == f"{ORACLE_SSH_PROTOCOL}|{ssh_binding.profile}|{ssh_id}|VERIFIED|{digest}\n"


@pytest.mark.asyncio
async def test_ssh_uses_fixed_frames_verifies_response_and_binds_credential_revision():
    target, resource_id = _target(version="26ai"), uuid7()
    settings = _settings("RMAN_SSH")
    row = SimpleNamespace(credential_id=uuid7(), status="ACTIVE", nonce=b"revision")
    uow = SimpleNamespace(
        business_systems=SimpleNamespace(
            get_resource_scoped=AsyncMock(return_value=SimpleNamespace(resource_type_key="DATABASE", lifecycle_status="ACTIVE")),
            get_database_profile=AsyncMock(return_value=SimpleNamespace(target_id=target.target_id)),
        ),
        targets=SimpleNamespace(get_scoped=AsyncMock(return_value=target)),
        managed_credentials=SimpleNamespace(find=AsyncMock(return_value=row)),
    )

    @asynccontextmanager
    async def factory():
        yield uow

    async def invoke(execution, identity, request):
        assert execution.ssh_host_key == _HOST_KEY and identity.private_key == _PRIVATE_KEY
        protocol, action, profile, run_id, dbid, sid = request.strip().split()
        assert protocol == ORACLE_SSH_PROTOCOL
        if action == "DISCOVER":
            assert (dbid, sid) == ("-", "-")
            result = f"DISCOVERED|12345|ORDCDB|ORDCDB|67890|{_GUID}"
        else:
            assert (dbid, sid) == ("12345", "ORDCDB")
            result = "READY" if action == "PRECHECK" else "VERIFIED|" + "a" * 64
        return 0, f"{protocol}|{profile}|{run_id}|{result}\n", None

    credentials = SimpleNamespace(read=AsyncMock(return_value={
        "username": "ora_backup", "auth_mode": "SSH_PRIVATE_KEY", "private_key": _PRIVATE_KEY,
    }))
    mock_transport = AsyncMock(side_effect=invoke)
    observer = AsyncMock(return_value=_ANCHOR)
    backend = OracleSshBackup(uow_factory=factory, credentials=credentials, run=mock_transport, observe=observer)
    scope = {"domain_id": 19}
    binding = await backend.preflight(scope, resource_id, settings)
    assert binding.oracle_pdb_name == "ORDERS" and binding.backup_worker_id == MANAGED_BACKUP_WORKER
    assert credentials.read.await_args.kwargs["credential_kind"] == ORACLE_SSH_CREDENTIAL_KIND
    now = datetime.now(UTC)
    work = ProtectionWork(uuid7(), resource_id, scope, "BACKUP", now, now + timedelta(hours=1),
                          {"settings": settings.model_dump(), "approval": {"binding": _snapshot_binding(binding)}})
    invocation = render_work_backup(settings, work, db_version=target.version_code)
    result = await backend.backup(work, invocation, settings)
    assert result.artifact.checksum_verified and result.artifact.fingerprint == "a" * 64
    row.nonce = b"new-revision"
    with pytest.raises(DrillRejected, match="绑定或模板发生变化"):
        await backend.backup(work, invocation, settings)
    assert mock_transport.await_count == 3
    observer.return_value = _ANCHOR.model_copy(update={"pdb_dbid": 123})
    with pytest.raises(DrillRejected, match="源库发生变化"):
        await backend.backup(work, invocation, settings)
    with pytest.raises(BackupPreflightRejected) as rejected:
        await backend.preflight(scope, resource_id, settings)
    assert rejected.value.code == "BACKUP_SOURCE_MISMATCH" and mock_transport.await_count == 4
    with pytest.raises(BackupPreflightRejected, match="预检"):
        await _call(AsyncMock(return_value=(0, "READY\n", None)), settings.backup_execution, None,
                    oracle_source_backup(target, resource_id, settings, _ANCHOR), uuid7(), mode="PRECHECK", observed=_IDENTITY)
    assert ORACLE_SSH_COMMAND == "aiops-oracle-backup-v1"
    assert "StrictHostKeyChecking=yes" in _SSH_OPTIONS and "ClearAllForwardings=yes" in _SSH_OPTIONS


@pytest.mark.asyncio
async def test_manual_export_does_not_create_run_and_import_records_only_user_report():
    target, resource_id, scope = _target(), uuid7(), SimpleNamespace(domain_id=19, actor_id="owner")
    settings = _settings()
    plan = SimpleNamespace(revision=3, settings_json=settings.model_dump(mode="json"),
                           next_backup_at=None, next_drill_at=None, approval_json=None)
    repo = SimpleNamespace(
        get=AsyncMock(return_value=plan), list_backup_workers=AsyncMock(return_value=[]),
        reserve=AsyncMock(return_value=True), backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[]),
    )
    work_items = SimpleNamespace(
        get_group=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
        get_group_member=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
    )
    uow = SimpleNamespace(protection_plans=repo, work_items=work_items,
                          managed_credentials=SimpleNamespace(find=AsyncMock(return_value=None)), commit=AsyncMock())

    @asynccontextmanager
    async def factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = factory
    service._get_database_resource_and_target = AsyncMock(return_value=(SimpleNamespace(lifecycle_status="ACTIVE"), target))
    service._managed_credentials = object()
    service._oracle_backup_target_observer = AsyncMock(return_value=_ANCHOR)
    request = OracleBackupScriptRequest(expected_revision=3)
    discovery = await service.prepare_oracle_backup_script(scope=scope, resource_id=resource_id, request=request)
    assert discovery.kind == "DISCOVERY" and "VALIDATE BACKUPSET" not in discovery.script
    source = oracle_source_backup(target, resource_id, settings, _ANCHOR)
    observed = OracleBackupDiscovery(**_IDENTITY.model_dump(), profile=source.profile)
    wrong = await service.prepare_oracle_backup_script(
        scope=scope, resource_id=resource_id,
        request=request.model_copy(update={"discovery": observed.model_copy(update={"pdb_dbid": 1})}),
    )
    assert wrong.kind == "BLOCKED" and wrong.issues[0].code == "ORACLE_SOURCE_DISCOVERY_MISMATCH"
    repo.reserve.assert_not_called()
    uow.commit.assert_not_called()
    backup = await service.prepare_oracle_backup_script(
        scope=scope, resource_id=resource_id, request=request.model_copy(update={"discovery": observed}),
    )
    assert backup.kind == "BACKUP" and backup.source_identity == _IDENTITY
    uow.commit.assert_awaited_once()
    assert plan.approval_json["ORACLE_SOURCE"]["source_identity"]["dbid"] == 12345
    again = await service.prepare_oracle_backup_script(scope=scope, resource_id=resource_id, request=request)
    assert again.kind == "BACKUP" and again.filename != backup.filename
    report = OracleScriptBackupReport(
        format_version=1, run_id=Path(backup.filename).stem.removeprefix("aiops-oracle-backup-"),
        profile=oracle_manual_profile(source, _IDENTITY),
        started_at=datetime.now(UTC)-timedelta(seconds=30), completed_at=datetime.now(UTC), outcome="VERIFIED",
    )
    await service.import_oracle_backup_report(scope=scope, resource_id=resource_id, report=report)
    row = repo.reserve.await_args.args[0]
    assert row.run_id == report.run_id and row.status == "SUCCEEDED" and not row.active_key
    assert row.snapshot_json["source"] == "ORACLE_SCRIPT_IMPORT" and "artifact" not in row.result_json
    assert "AIOps 未独立验证" in row.result_json["message"]
    repo.reserve.return_value = False
    with pytest.raises(AIOpsApplicationError, match="已导入"):
        await service.import_oracle_backup_report(scope=scope, resource_id=resource_id, report=report)
    with pytest.raises(AIOpsApplicationError, match="不属于当前"):
        await service.import_oracle_backup_report(
            scope=scope, resource_id=resource_id, report=report.model_copy(update={"profile": "0" * 64}),
        )
    with pytest.raises(AIOpsApplicationError, match="不使用 AIOps 调度"):
        await service.change_data_protection_backup_schedule(
            scope=scope, resource_id=resource_id, request=ProtectionBackupScheduleChange(expected_revision=3, enabled=True),
        )
    work_items.get_group_member.return_value = None
    with pytest.raises(AIOpsApplicationError, match="责任组"):
        await service.prepare_oracle_backup_script(scope=scope, resource_id=resource_id, request=request)


@pytest.mark.asyncio
async def test_client_rman_rejects_ssh_and_queues_without_local_worker():
    target, resource_id, scope = _target(container="CDB_ROOT"), uuid7(), SimpleNamespace(domain_id=19, actor_id="owner")
    settings = _settings("RMAN_SSH", scope=None)
    row = None

    async def insert(value):
        nonlocal row
        row = value
        return value

    async def get(**_):
        return row

    repo = SimpleNamespace(
        get=get, add=insert, list_backup_workers=AsyncMock(return_value=[]), backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[]),
    )
    uow = SimpleNamespace(
        protection_plans=repo, commit=AsyncMock(),
        work_items=SimpleNamespace(
            get_group=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
            get_group_member=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
        ),
        managed_credentials=SimpleNamespace(find=AsyncMock(return_value=SimpleNamespace(status="ACTIVE"))),
    )

    @asynccontextmanager
    async def factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = factory
    service._managed_credentials = SimpleNamespace(put=AsyncMock())
    service._get_database_resource_and_target = AsyncMock(return_value=(SimpleNamespace(lifecycle_status="ACTIVE"), target))
    legacy = ProtectionBackupSave(
        expected_revision=0, settings=settings.model_dump(include={
            "backup_execution", "backup_directory", "backup_schedule",
        }), backup_identity={"username": "ora_backup", "auth_mode": "SSH_PRIVATE_KEY", "private_key": _PRIVATE_KEY},
    )
    with pytest.raises(AIOpsApplicationError, match="已停用 SSH"):
        await service.save_data_protection_backup(scope=scope, resource_id=resource_id, request=legacy)
    remote = ProtectionBackupSave(
        expected_revision=0, settings={**legacy.settings.model_dump(), "backup_execution": {"tool": "RMAN_REMOTE"}},
        backup_identity={"username": "backup_account", "password": "simulated"},
    )
    saved = await service.save_data_protection_backup(scope=scope, resource_id=resource_id, request=remote)
    assert saved.settings.tool == "RMAN_REMOTE" and saved.has_backup_identity
    assert saved.next_backup_at is None and "simulated" not in str(row.settings_json)
    assert saved.settings.backup_execution.oracle_home is None
    repo.get_run = AsyncMock(return_value=None)
    repo.reserve = AsyncMock(return_value=True)
    task_id = uuid7()
    single = await service.change_data_protection_backup_schedule(
        scope=scope, resource_id=resource_id, request=ProtectionBackupScheduleChange(
            expected_revision=saved.revision, enabled=True, action="FULL", request_id=task_id,
        ),
    )
    queued = repo.reserve.await_args.args[0]
    assert queued.status == "QUEUED" and queued.run_id == task_id
    assert single.next_backup_at is None and not single.backup_preflight_status
    assert _PRIVATE_KEY not in str(queued.snapshot_json)
    pending = await service.change_data_protection_backup_schedule(
        scope=scope, resource_id=resource_id, request=ProtectionBackupScheduleChange(expected_revision=saved.revision, enabled=True),
    )
    assert pending.backup_preflight_status == "PENDING" and pending.next_backup_at is None
    assert row.approval_json["BACKUP_REQUEST"]["worker_id"] == MANAGED_BACKUP_WORKER


@pytest.mark.asyncio
async def test_manual_script_with_independent_dbid_is_generated_directly():
    target, resource_id = _target(container="CDB_ROOT"), uuid7()
    scope = SimpleNamespace(domain_id=19, actor_id="owner")
    plan = SimpleNamespace(revision=1, settings_json=_settings(scope=None).model_dump(mode="json"), approval_json=None)
    uow = SimpleNamespace(
        protection_plans=SimpleNamespace(get=AsyncMock(return_value=plan)),
        work_items=SimpleNamespace(get_group=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
                                   get_group_member=AsyncMock(return_value=SimpleNamespace(status="ACTIVE"))),
        commit=AsyncMock(),
    )

    @asynccontextmanager
    async def factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = factory
    service._get_database_resource_and_target = AsyncMock(return_value=(SimpleNamespace(lifecycle_status="ACTIVE"), target))
    service._managed_credentials = object()
    service._oracle_backup_target_observer = AsyncMock(return_value=_CDB_IDENTITY)
    request = OracleBackupScriptRequest(expected_revision=1)
    result = await service.prepare_oracle_backup_script(scope=scope, resource_id=resource_id, request=request)
    assert result.kind == "BACKUP" and result.source_identity == _CDB_IDENTITY
    assert "manual_sid=-" in result.script and "d.dbid=12345" in result.script
    service._oracle_backup_target_observer.side_effect = BackupPreflightRejected(("ORACLE_TARGET_IDENTITY_UNAVAILABLE",))
    blocked = await service.prepare_oracle_backup_script(scope=scope, resource_id=resource_id, request=request)
    assert blocked.kind == "BLOCKED" and blocked.issues[0].code == "ORACLE_TARGET_IDENTITY_UNAVAILABLE"
    uow.commit.assert_awaited_once()
