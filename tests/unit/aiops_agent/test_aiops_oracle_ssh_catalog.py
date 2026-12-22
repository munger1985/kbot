"""不访问数据库、SSH 或目标环境，验证目录作用域和密钥隔离。"""

from base64 import b64encode
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.dialects import oracle

from aiops_agent.adapters.oracle_ssh_backup import OracleSshBackup, _HOST_ALIAS, _ssh, probe_host_ssh
from aiops_agent.application.configuration.business_system_service import BusinessSystemConfigurationMixin
from aiops_agent.application.configuration.data_protection_service import DataProtectionConfigurationMixin, _validate_ssh_save
from aiops_agent.application.data_protection_backup import render_work_backup
from aiops_agent.application.data_protection_execution import DrillRejected
from aiops_agent.application.data_protection_jobs import ProtectionWork, _snapshot_binding
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected, new_backup_preflight
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.application.host_ssh_profiles import HOST_SSH_PIN, OracleSshHostKeyChanged
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError, AIOpsManagedCredentialService
from aiops_agent.application.oracle_ssh_catalog import has_current_ssh_binding, resolve_ssh_binding
from aiops_agent.application.oracle_source_backup import ORACLE_SSH_PROTOCOL
from aiops_agent.repositories.data_protection import ProtectionPlanRepository
from platform_core.contracts.aiops.data_protection import (
    MANAGED_BACKUP_WORKER, OracleBackupSourceIdentity, OracleSshBackupExecution, ProtectionPlanSettings,
)
from platform_core.contracts.aiops.host_ssh import (
    HostSshConnectionTest, HostSshKeyReplacement, HostSshProfileInput, OracleSshProfileBind, ssh_host_key_fingerprint,
)
from platform_core.contracts.aiops.resource_graph import compute_ssh_endpoint
from platform_core.identity import uuid7
from platform_core.managed_credentials import ManagedCredentialCipher


_PRIVATE_KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nZml4dHVyZQ==\n-----END OPENSSH PRIVATE KEY-----\n"
_HOST_KEY = "ssh-ed25519 " + b64encode(b"\0\0\0\x0bssh-ed25519\0\0\0\x20" + bytes(range(32))).decode("ascii")
_NEXT_HOST_KEY = "ssh-ed25519 " + b64encode(b"\0\0\0\x0bssh-ed25519\0\0\0\x20" + b"x" * 32).decode("ascii")


@pytest.mark.asyncio
async def test_rotation_repository_limits_locking_to_scoped_backup_bindings():
    session = SimpleNamespace(scalars=AsyncMock(return_value=SimpleNamespace(all=lambda: [])))
    repo = ProtectionPlanRepository(session)
    ssh_host_id = str(uuid7())
    scope = {"domain_id": 19}
    await repo.oracle_ssh_plans(**scope, ssh_host_ids={ssh_host_id}, lock=True)
    statement = session.scalars.await_args.args[0]
    query = statement.compile(dialect=oracle.dialect())
    sql = str(query).upper()
    assert "FOR UPDATE" in sql and "DOMAIN_ID =" in sql
    assert "JSON_VALUE" in sql and "'$.BACKUP_EXECUTION.SSH_HOST_ID'" in sql
    assert [ssh_host_id] in query.params.values()


class _MemoryCredentials:
    def __init__(self):
        self.rows = []

    async def add(self, row):
        self.rows.append(row)

    async def get(self, *, lock=False, **filters):
        return next((row for row in self.rows if all(getattr(row, field) == value for field, value in filters.items())), None)

    find = get

    async def list_active_by_prefix(self, *, external_prefix, **filters):
        return [row for row in self.rows if all(getattr(row, field) == value for field, value in filters.items())
                and row.status == "ACTIVE" and row.external_key.startswith(external_prefix)]


@pytest.mark.asyncio
async def test_openssh_learns_in_temporary_file_only_and_flags_strict_mismatch(monkeypatch):
    async def spawn(*args, **kwargs):
        learning = "StrictHostKeyChecking=accept-new" in args
        path = Path(next(arg.split("=", 1)[1] for arg in args if arg.startswith("UserKnownHostsFile=")))
        assert path.stat().st_mode & 0o777 == 0o600
        if learning:
            assert not path.read_text()
            path.write_text(f"{_HOST_ALIAS} {_HOST_KEY}\n", encoding="ascii")
        else:
            assert "StrictHostKeyChecking=yes" in args and path.read_text().strip() == f"{_HOST_ALIAS} {_HOST_KEY}"
        return SimpleNamespace(
            stdin=SimpleNamespace(write=Mock(), close=Mock(), drain=AsyncMock()),
            stdout=SimpleNamespace(read=AsyncMock(side_effect=[b"fixture", b""] if learning else [b""])),
            stderr=SimpleNamespace(read=AsyncMock(side_effect=[b""] if learning else [
                b"WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!\n", b"",
            ])),
            returncode=0 if learning else 255, wait=AsyncMock(return_value=0 if learning else 255),
        )
    process = AsyncMock(side_effect=spawn)
    monkeypatch.setattr("aiops_agent.adapters.oracle_ssh_backup.asyncio.create_subprocess_exec", process)
    identity = SimpleNamespace(private_key=_PRIVATE_KEY, username="ora_backup")
    connection = SimpleNamespace(ssh_host="fixture.invalid", ssh_port=22, ssh_host_key=None)
    with pytest.raises(ValueError, match="首次备份预检"):
        await _ssh(connection, identity, f"{ORACLE_SSH_PROTOCOL} BACKUP fixture\n")
    process.assert_not_awaited()
    assert await _ssh(connection, identity, f"{ORACLE_SSH_PROTOCOL} DISCOVER fixture\n") == (0, "fixture", _HOST_KEY)
    connection.ssh_host_key = _HOST_KEY
    with pytest.raises(OracleSshHostKeyChanged):
        await _ssh(connection, identity, f"{ORACLE_SSH_PROTOCOL} PRECHECK fixture\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(("trusted", "diagnostic", "status"), [
    (False, 'Authenticated to fixture.invalid ([192.0.2.1]:22) using "publickey".', "CONNECTED"),
    (True, 'Authenticated to fixture.invalid ([192.0.2.1]:22) using "publickey".', "CONNECTED"),
    (True, "@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @", "HOST_KEY_CHANGED"),
    (True, "ora_backup@fixture.invalid: Permission denied (publickey).", "AUTH_FAILED"),
    (False, "ora_backup@fixture.invalid: Permission denied (publickey).", "AUTH_FAILED"),
    (False, "ssh: connect to host fixture.invalid port 22: Connection refused", "UNREACHABLE"),
    (False, "ssh: connect to host fixture.invalid port 22: Connection timed out", "TIMEOUT"),
])
async def test_probe_never_opens_a_remote_session_and_only_learns_after_authentication(monkeypatch, trusted, diagnostic, status):
    alive = status == "CONNECTED"
    process = SimpleNamespace(returncode=None if alive else 255, wait=AsyncMock(), kill=Mock())
    paths = []

    async def spawn(*args, **kwargs):
        assert "-N" in args and "-T" in args
        assert args[-2:] == ("--", "fixture.invalid")
        assert [item for item in args if item.startswith("StrictHostKeyChecking=")] == [
            "StrictHostKeyChecking=yes" if trusted else "StrictHostKeyChecking=accept-new",
        ]
        pin = Path(next(arg.split("=", 1)[1] for arg in args if arg.startswith("UserKnownHostsFile=")))
        log = Path(args[args.index("-E") + 1])
        paths.extend([pin, log])
        assert pin.stat().st_mode & 0o777 == log.stat().st_mode & 0o777 == 0o600
        assert pin.read_text() == (f"{_HOST_ALIAS} {_HOST_KEY}\n" if trusted else "")
        key = Path(args[args.index("-i") + 1])
        assert key.stat().st_mode & 0o777 == 0o600
        paths.append(key)
        if not trusted and status in {"CONNECTED", "AUTH_FAILED"}:
            pin.write_text(f"{_HOST_ALIAS} {_HOST_KEY}\n", encoding="ascii")
        log.write_text(diagnostic + "\n", encoding="ascii")
        return process

    monkeypatch.setattr("aiops_agent.adapters.oracle_ssh_backup.asyncio.create_subprocess_exec", spawn)
    endpoint = SimpleNamespace(ssh_host="fixture.invalid", ssh_port=22)
    result = await probe_host_ssh(
        endpoint, host_key=_HOST_KEY if trusted else None, username="ora_backup",
        private_key=_PRIVATE_KEY,
    )
    assert result == (status, _HOST_KEY if status == "CONNECTED" and not trusted else None)
    assert process.kill.call_count == int(alive)
    process.wait.assert_awaited_once()
    assert all(not path.exists() for path in paths)


@pytest.mark.asyncio
async def test_key_preview_never_passes_a_login_key_or_opens_a_remote_session(monkeypatch):
    child = SimpleNamespace(returncode=255, kill=Mock(), wait=AsyncMock())

    async def spawn(*args, **kwargs):
        assert "-N" in args and "-T" in args and args[-2:] == ("--", "fixture.invalid")
        assert "-i" not in args and "PubkeyAuthentication=no" in args
        path = Path(next(arg.split("=", 1)[1] for arg in args if arg.startswith("UserKnownHostsFile=")))
        path.write_text(f"{_HOST_ALIAS} {_NEXT_HOST_KEY}\n", encoding="ascii")
        return child

    monkeypatch.setattr("aiops_agent.adapters.oracle_ssh_backup.asyncio.create_subprocess_exec", spawn)
    endpoint = SimpleNamespace(ssh_host="fixture.invalid", ssh_port=22)
    assert await probe_host_ssh(endpoint, host_key=None, username="ora_backup", private_key=None) == ("CONNECTED", _NEXT_HOST_KEY)
    child.wait.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("enroll_via_ssh_test", [False, True])
async def test_catalog_reuse_and_runtime_resolution_stay_in_target_group_and_host(enroll_via_ssh_test):
    scope_keys = {"domain_id": 19}
    scope = SimpleNamespace(**scope_keys, actor_id="editor", request_id="fixture", trace_id="fixture")
    group_id = uuid7()
    target = SimpleNamespace(db_type="ORACLE", version_code="19c", status="ENABLED", deployment_type="SINGLE_INSTANCE",
                             db_role="PRIMARY", oracle_container_scope="CDB_ROOT",
                             responsibility_group_id=group_id, target_id=uuid7(), row_version=1)
    group = SimpleNamespace(status="ACTIVE")
    resource_id, shared_database, unrelated_database, system = uuid7(), uuid7(), uuid7(), uuid7()
    host_group = uuid7()
    physical = SimpleNamespace(resource_id=uuid7(), resource_type_key="PHYSICAL_SERVER", display_name="Oracle SSH",
                               owner_group_id=host_group, lifecycle_status="ACTIVE", row_version=1,
                               attributes_json={"ssh_address": "oracle.example", "ssh_port": "2222", "address": "monitor.example"})
    second = SimpleNamespace(resource_id=uuid7(), resource_type_key="VIRTUAL_MACHINE", display_name="第二台主机",
                             owner_group_id=host_group, lifecycle_status="ACTIVE", row_version=1,
                             attributes_json={"ssh_address": "second.example"})
    unrelated = SimpleNamespace(resource_id=uuid7(), resource_type_key="PHYSICAL_SERVER", display_name="无关主机",
                                owner_group_id=host_group, lifecycle_status="ACTIVE", row_version=1,
                                attributes_json={"ssh_address": "unrelated.example"})
    missing_ssh = SimpleNamespace(resource_id=uuid7(), resource_type_key="PHYSICAL_SERVER", display_name="缺少 SSH 入口",
                                  owner_group_id=host_group, lifecycle_status="ACTIVE", row_version=1,
                                  attributes_json={"address": "monitor.example"})
    container = SimpleNamespace(resource_id=uuid7(), resource_type_key="CONTAINER", display_name="Oracle 容器",
                                attributes_json={"address": "container.example"})
    edges = {
        (resource_id, None): [(container, system), (second, system), (missing_ssh, system)],
        (shared_database, None): [(physical, system)],
        (unrelated_database, None): [(unrelated, system)],
        (container.resource_id, system): [(physical, system)],
        (container.resource_id, None): [(unrelated, uuid7())],
    }

    async def workload_hosts(*, resource_id, business_system_id, **_):
        return edges.get((resource_id, business_system_id), [])

    assets = {item.resource_id: item for item in (physical, second, unrelated, missing_ssh, container)}
    repo = _MemoryCredentials()
    uow = SimpleNamespace(
        managed_credentials=repo, commit=AsyncMock(), flush=AsyncMock(),
        business_systems=SimpleNamespace(
            get_resource_scoped=AsyncMock(side_effect=lambda resource_id, **_: assets.get(
                resource_id, SimpleNamespace(resource_type_key="DATABASE", lifecycle_status="ACTIVE"),
            )),
            get_database_profile=AsyncMock(return_value=SimpleNamespace(target_id=target.target_id)),
            list_workload_host_rows=workload_hosts,
        ),
        targets=SimpleNamespace(get_scoped=AsyncMock(return_value=target)),
        work_items=SimpleNamespace(
            get_group=AsyncMock(return_value=group), get_group_member=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
        ),
    )

    @asynccontextmanager
    async def factory():
        yield uow

    class _Service(DataProtectionConfigurationMixin, BusinessSystemConfigurationMixin):
        _now = staticmethod(lambda: datetime.now(UTC))

    service = _Service()
    service._uow_factory = factory
    cipher = ManagedCredentialCipher(key=b"a" * 32, key_version="test")
    credentials = AIOpsManagedCredentialService(uow_factory=factory, cipher=cipher)
    service._managed_credentials = credentials
    service._get_database_resource_and_target = AsyncMock(return_value=(SimpleNamespace(lifecycle_status="ACTIVE"), target))
    args = {"scope": scope, "resource_id": resource_id}
    initial = await service.get_oracle_ssh_catalog(**args)
    candidates = {item.host_resource_id: item for item in initial.candidates}
    assert set(candidates) == {physical.resource_id, second.resource_id, missing_ssh.resource_id}
    assert candidates[physical.resource_id].ssh_host == "oracle.example"
    assert candidates[second.resource_id].ssh_port == 22
    assert candidates[missing_ssh.resource_id].ssh_host is None

    def profile_input(address, port=22, **updates):
        return HostSshProfileInput(
            display_name="专用登录", ssh_host=address, ssh_port=port,
            username="ora_backup", private_key=_PRIVATE_KEY, expected_resource_version=1, **updates,
        )

    async def open_profile(asset, request):
        result = await service.save_managed_resource_ssh(scope=scope, resource_id=asset.resource_id, request=request)
        assert "private_key" not in result.model_dump_json() and _HOST_KEY not in result.model_dump_json()
        return result.profiles[0]

    empty = await service.get_managed_resource_ssh(scope=scope, resource_id=unrelated.resource_id)
    assert not empty.profiles
    unbound = await open_profile(unrelated, profile_input("unrelated.example"))
    assert {row.credential_kind for row in repo.rows} == {"host_ssh_metadata", "host_ssh_private_key"}
    with pytest.raises(AIOpsApplicationError, match="物理服务器或虚拟机"):
        await open_profile(container, profile_input("container.example"))
    profile = await open_profile(physical, profile_input("oracle.example", 2222))
    sibling = await open_profile(second, profile_input("second.example"))

    service._host_ssh_tester = AsyncMock(return_value=("AUTH_FAILED", None))
    uow.commit.reset_mock()
    result = await service.test_managed_resource_ssh(
        scope=scope, resource_id=physical.resource_id,
        request=HostSshConnectionTest(profile_id=profile.profile_id, expected_revision=profile.revision),
    )
    assert result.status == "AUTH_FAILED" and result.fingerprint is None
    service._host_ssh_tester.assert_awaited_once_with(
        compute_ssh_endpoint(physical.resource_type_key, physical.attributes_json),
        host_key=None, username=profile.username, private_key=_PRIVATE_KEY,
    )
    uow.commit.assert_not_awaited()

    def bind_input(asset, item):
        return OracleSshProfileBind(host_resource_id=asset.resource_id, profile_id=item.profile_id, expected_revision=item.revision)

    for rejected_asset in (unrelated, missing_ssh):
        with pytest.raises(AIOpsApplicationError, match="不是当前数据库"):
            await service.bind_oracle_ssh_profile(**args, request=bind_input(rejected_asset, unbound))
    with pytest.raises(AIOpsApplicationError, match="配置已变更"):
        await service.bind_oracle_ssh_profile(**args, request=bind_input(physical, unbound))
    with pytest.raises(AIOpsApplicationError, match="配置已变更"):
        await service.bind_oracle_ssh_profile(**args, request=bind_input(physical, profile).model_copy(update={"expected_revision": "a" * 64}))

    uow.work_items.get_group_member.side_effect = lambda *, group_id, **_: None if group_id == host_group else SimpleNamespace(status="ACTIVE")
    assert not any(item.ssh_profiles for item in (await service.get_oracle_ssh_catalog(**args)).candidates)
    with pytest.raises(AIOpsApplicationError, match="主机技术责任组") as denied_host:
        await service.bind_oracle_ssh_profile(**args, request=bind_input(physical, profile))
    assert denied_host.value.status_code == 403
    uow.work_items.get_group_member.side_effect = None

    catalog = await service.get_oracle_ssh_catalog(**args)
    assert {item.profile_id for candidate in catalog.candidates for item in candidate.ssh_profiles} == {profile.profile_id, sibling.profile_id}
    target.db_type = "MYSQL"
    with pytest.raises(AIOpsApplicationError, match="仅启用的 Oracle"):
        await service.bind_oracle_ssh_profile(**args, request=bind_input(physical, profile))
    target.db_type = "ORACLE"
    bound = await service.bind_oracle_ssh_profile(**args, request=bind_input(physical, profile))
    host, login = bound.host, bound.identity
    assert host.fingerprint is None
    other_host = (await service.bind_oracle_ssh_profile(**args, request=bind_input(second, sibling))).host
    execution = OracleSshBackupExecution(tool="RMAN_SSH", ssh_host_id=host.host_id, ssh_identity_id=login.identity_id)
    assert await has_current_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, execution)
    plan_args = (uow, credentials, scope, resource_id, target)
    await _validate_ssh_save(*plan_args, execution, None)
    with pytest.raises(AIOpsApplicationError, match="不属于当前"):
        await _validate_ssh_save(*plan_args, execution.model_copy(update={"ssh_host_id": other_host.host_id}), None)

    host_details, identity, _ = await resolve_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, execution)
    assert host_details.ssh_host_key is None and identity.private_key == _PRIVATE_KEY
    settings = ProtectionPlanSettings(tool="RMAN_SSH", backup_execution=execution, backup_directory="/backups/oracle",
                                      backup_schedule={"cron": "0 2 * * *", "timezone": "UTC"})
    request = new_backup_preflight(worker_id=MANAGED_BACKUP_WORKER, actor_id=scope.actor_id,
                                   db_version=target.version_code, now=datetime.now(UTC), target_id=target.target_id)
    enrollment = request["id"]
    plan = SimpleNamespace(
        settings_json=settings.model_dump(mode="json"),
        approval_json={"BACKUP_REQUEST": request},
    )
    uow.protection_plans = SimpleNamespace(get=AsyncMock(return_value=plan))
    precheck_failure = False

    async def ssh(host_details, login, request):
        assert host_details.ssh_port == 2222
        assert login.private_key == _PRIVATE_KEY
        protocol, action, profile, run_id, *_ = request.split()
        if action != "DISCOVER":
            assert host_details.ssh_host_key == _HOST_KEY
        if action == "PRECHECK" and precheck_failure:
            return 1, f"{protocol}|{profile}|{run_id}|ORACLE_SOURCE_TOOLS\n", None
        result = "DISCOVERED|12345|ORDCDB|ORDCDB|-|-" if action == "DISCOVER" else "READY"
        learned = _HOST_KEY if host_details.ssh_host_key is None and action == "DISCOVER" else None
        return 0, f"{protocol}|{profile}|{run_id}|{result}\n", learned

    transport = AsyncMock(side_effect=ssh)
    backend = OracleSshBackup(
        uow_factory=factory, credentials=credentials, run=transport,
        observe=AsyncMock(return_value=OracleBackupSourceIdentity(dbid=12345, db_unique_name="ORDCDB")),
    )
    with pytest.raises(BackupPreflightRejected) as missing_pin:
        await backend.preflight(scope_keys, resource_id, settings)
    assert missing_pin.value.code == "ORACLE_SSH_HOST_KEY_UNREGISTERED"
    transport.assert_not_awaited()
    precheck_failure = True
    with pytest.raises(BackupPreflightRejected) as failed:
        await backend.preflight(scope_keys, resource_id, settings, enrollment_request_id=enrollment)
    assert failed.value.code == "ORACLE_SOURCE_TOOLS"
    assert not any(row.credential_kind == HOST_SSH_PIN for row in repo.rows)
    precheck_failure = False
    with pytest.raises(BackupPreflightRejected) as cancelled:
        await backend.preflight(scope_keys, resource_id, settings, enrollment_request_id="已取消")
    assert cancelled.value.code == "BINDING_CHANGED"
    assert not any(row.credential_kind == HOST_SSH_PIN for row in repo.rows)
    if enroll_via_ssh_test:
        service._host_ssh_tester = AsyncMock(return_value=("CONNECTED", _HOST_KEY))
        uow.commit.reset_mock()
        tested = await service.test_managed_resource_ssh(
            scope=scope, resource_id=physical.resource_id,
            request=HostSshConnectionTest(profile_id=profile.profile_id, expected_revision=profile.revision),
        )
        assert tested.status == "CONNECTED" and tested.fingerprint == ssh_host_key_fingerprint(_HOST_KEY)
        assert _HOST_KEY not in tested.model_dump_json()
        uow.commit.assert_awaited_once()
        assert uow.business_systems.get_resource_scoped.await_args.kwargs["lock"] is True
        # A first connection from this editor shares the trusted record with Oracle.
        approval = await backend.preflight(scope_keys, resource_id, settings)
    else:
        approval = await backend.preflight(scope_keys, resource_id, settings, enrollment_request_id=enrollment)
    catalog = await service.get_managed_resource_ssh(scope=scope, resource_id=physical.resource_id)
    profile = catalog.profiles[0]
    request = HostSshConnectionTest(profile_id=profile.profile_id, expected_revision=profile.revision)
    service._host_ssh_tester = AsyncMock(return_value=("CONNECTED", None))
    uow.commit.reset_mock()
    result = await service.test_managed_resource_ssh(scope=scope, resource_id=physical.resource_id, request=request)
    assert result.status == "CONNECTED" and result.fingerprint == ssh_host_key_fingerprint(_HOST_KEY)
    service._host_ssh_tester.assert_awaited_once_with(
        catalog.endpoint, host_key=_HOST_KEY, username=profile.username, private_key=_PRIVATE_KEY,
    )
    uow.commit.assert_not_awaited()
    service._host_ssh_tester.reset_mock()
    with pytest.raises(AIOpsApplicationError):
        await service.test_managed_resource_ssh(
            scope=scope, resource_id=physical.resource_id, request=request.model_copy(update={"expected_revision": "a" * 64}),
        )
    member = uow.work_items.get_group_member.return_value
    uow.work_items.get_group_member.return_value = None
    with pytest.raises(AIOpsApplicationError) as forbidden:
        await service.test_managed_resource_ssh(scope=scope, resource_id=physical.resource_id, request=request)
    assert forbidden.value.status_code == 403
    uow.work_items.get_group_member.return_value = member
    service._host_ssh_tester.assert_not_awaited()
    pin_row, = [row for row in repo.rows if row.credential_kind == HOST_SSH_PIN]
    original_pin = pin_row.ciphertext
    service._host_ssh_tester.return_value = ("HOST_KEY_CHANGED", None)
    assert (await service.test_managed_resource_ssh(
        scope=scope, resource_id=physical.resource_id, request=request,
    )).status == "HOST_KEY_CHANGED"
    uow.commit.assert_not_awaited()
    assert pin_row.ciphertext == original_pin
    assert _HOST_KEY.encode() not in original_pin
    assert _snapshot_binding(await backend.preflight(scope_keys, resource_id, settings)) == _snapshot_binding(approval)
    transport.side_effect = OracleSshHostKeyChanged("fixture")
    with pytest.raises(BackupPreflightRejected) as mismatch:
        await backend.preflight(scope_keys, resource_id, settings, enrollment_request_id=enrollment)
    assert mismatch.value.code == "ORACLE_SSH_HOST_KEY_CHANGED"
    assert pin_row.ciphertext == original_pin
    transport.side_effect = ssh
    previous_calls = transport.await_count
    now = datetime.now(UTC)
    work = ProtectionWork(uuid7(), resource_id, scope_keys, "BACKUP", now, now + timedelta(hours=1),
                          {"settings": settings.model_dump(), "approval": {"binding": _snapshot_binding(approval)}})
    invocation = render_work_backup(settings, work, db_version=target.version_code)
    secret = next(row for row in repo.rows if row.credential_kind == "host_ssh_private_key" and row.external_key.endswith(str(profile.profile_id)))
    assert _PRIVATE_KEY.encode() not in secret.ciphertext
    secret.status = "REVOKED"
    with pytest.raises(AIOpsManagedCredentialError):
        await resolve_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, execution)
    secret.status = "ACTIVE"

    physical.attributes_json["ssh_port"] = "2223"
    with pytest.raises(BackupPreflightRejected):
        await backend.preflight(scope_keys, resource_id, settings)
    assert (await service.get_oracle_ssh_catalog(**args)).hosts == (other_host,)
    physical.attributes_json["ssh_port"] = "2222"
    edges[(container.resource_id, system)] = []
    with pytest.raises(AIOpsApplicationError, match="不是当前数据库"):
        await _validate_ssh_save(*plan_args, execution, None)
    with pytest.raises(BackupPreflightRejected):
        await backend.preflight(scope_keys, resource_id, settings)
    edges[(container.resource_id, system)] = [(physical, system)]

    # 目录仅解密展示元数据；用无法解密的私钥仍能列出登记项。
    secret.ciphertext = b"invalid"
    catalog = await service.get_oracle_ssh_catalog(**args)
    assert set(item.host_id for item in catalog.hosts) == {host.host_id, other_host.host_id}
    assert login in catalog.identities
    assert "private_key" not in catalog.model_dump_json() and _HOST_KEY not in catalog.model_dump_json()
    shared, = (await service.get_oracle_ssh_catalog(scope=scope, resource_id=shared_database)).hosts
    assert shared.host_id == host.host_id and shared.fingerprint

    target.responsibility_group_id = uuid7()
    assert not (await service.get_oracle_ssh_catalog(**args)).hosts
    with pytest.raises(AIOpsApplicationError, match="不属于当前"):
        await _validate_ssh_save(*plan_args, execution, None)
    with pytest.raises(AIOpsManagedCredentialError):
        await resolve_ssh_binding(uow, credentials, scope_keys, target.responsibility_group_id, resource_id, execution)
    with pytest.raises(BackupPreflightRejected) as rejected:
        await backend.preflight(scope_keys, resource_id, settings)
    assert rejected.value.code == "ORACLE_SSH_CREDENTIAL_REQUIRED"
    assert transport.await_count == previous_calls

    target.responsibility_group_id = group_id
    update = profile_input("oracle.example", 2222, profile_id=profile.profile_id, expected_revision=profile.revision)
    changed = await open_profile(physical, update)
    assert changed.fingerprint == shared.fingerprint
    assert changed.revision != profile.revision
    assert (await service.get_oracle_ssh_catalog(**args)).hosts == (other_host,)
    assert not await has_current_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, execution)
    with pytest.raises(AIOpsManagedCredentialError):
        await resolve_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, execution)
    rebound = await service.bind_oracle_ssh_profile(**args, request=bind_input(physical, changed))
    assert rebound.host.host_id != host.host_id
    with pytest.raises(DrillRejected):
        await backend.backup(work, invocation, settings)
    assert transport.await_count == previous_calls

    # 既有组内拓扑登记无需迁移，仍可使用其原来的加密私钥。
    old_host, old_login = uuid7(), uuid7()
    old_host_ref = f"{group_id}/{old_host}"
    old_login_ref = f"{old_host_ref}/{old_login}"
    for kind, external_key, values in (
        ("protection_ssh_host", old_host_ref, {"host_resource_id": str(physical.resource_id),
          "endpoint_digest": candidates[physical.resource_id].endpoint_revision, "ssh_host_key": _HOST_KEY}),
        ("protection_ssh_login_metadata", old_login_ref, {"display_name": "旧登记", "username": "ora_backup"}),
        ("protection_ssh_login_key", old_login_ref, {"auth_mode": "SSH_PRIVATE_KEY", "username": "ora_backup", "private_key": _PRIVATE_KEY}),
    ):
        await credentials.put(uow=uow, **scope_keys, actor_id=scope.actor_id, credential_kind=kind, external_key=external_key, values=values)
    previous_execution = OracleSshBackupExecution(tool="RMAN_SSH", ssh_host_id=old_host, ssh_identity_id=old_login)
    assert await has_current_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, previous_execution)
    assert (await resolve_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, previous_execution))[1].private_key == _PRIVATE_KEY

    change_args = {"scope": scope, "resource_id": physical.resource_id}
    profile_ref = HostSshConnectionTest(profile_id=changed.profile_id, expected_revision=changed.revision)
    service._host_ssh_tester = AsyncMock(return_value=("CONNECTED", _NEXT_HOST_KEY))
    uow.commit.reset_mock()
    preview = await service.preview_managed_resource_ssh_key(**change_args, request=profile_ref)
    assert preview.previous_fingerprint == ssh_host_key_fingerprint(_HOST_KEY)
    assert preview.observed_fingerprint == ssh_host_key_fingerprint(_NEXT_HOST_KEY)
    service._host_ssh_tester.assert_awaited_once_with(
        compute_ssh_endpoint(physical.resource_type_key, physical.attributes_json),
        host_key=None, username=changed.username, private_key=None,
    )
    uow.commit.assert_not_awaited()
    with pytest.raises(ValueError):
        HostSshKeyReplacement(**profile_ref.model_dump(), **preview.model_dump(), confirmed_change=False)
    confirm = HostSshKeyReplacement(**profile_ref.model_dump(), **preview.model_dump(), confirmed_change=True)
    stale = confirm.model_copy(update={"observed_fingerprint": preview.previous_fingerprint})
    service._host_ssh_tester.reset_mock()
    with pytest.raises(AIOpsApplicationError) as changed_since_preview:
        await service.replace_managed_resource_ssh_key(**change_args, request=stale)
    assert changed_since_preview.value.status_code == 409
    assert service._host_ssh_tester.await_count == 1
    uow.commit.assert_not_awaited()
    assert pin_row.ciphertext == original_pin

    service._host_ssh_tester.side_effect = [("CONNECTED", _NEXT_HOST_KEY), ("AUTH_FAILED", None)]
    assert (await service.replace_managed_resource_ssh_key(**change_args, request=confirm)).status == "AUTH_FAILED"
    uow.commit.assert_not_awaited()
    assert pin_row.ciphertext == original_pin

    approved_plan = SimpleNamespace(resource_id=resource_id, settings_json=settings.model_dump(mode="json"),
        next_backup_at=now, next_drill_at=now, approval_json={"BACKUP": {"id": "stale"}, "DRILL": {"id": "keep"}})
    pending_plan = SimpleNamespace(resource_id=shared_database, next_backup_at=None, approval_json={"BACKUP_REQUEST": {"status": "PENDING"}})
    uow.protection_plans.oracle_ssh_plans = AsyncMock(return_value=[approved_plan, pending_plan])
    uow.protection_plans.has_running_backup = AsyncMock(return_value=True)
    uow.outbox = SimpleNamespace(add=AsyncMock())
    service._host_ssh_tester.side_effect = [("CONNECTED", _NEXT_HOST_KEY), ("CONNECTED", None)]
    with pytest.raises(AIOpsApplicationError) as running:
        await service.replace_managed_resource_ssh_key(**change_args, request=confirm)
    assert running.value.code == "OPS_SSH_HOST_BACKUP_RUNNING"
    uow.protection_plans.has_running_backup.assert_awaited_once_with({resource_id, shared_database})
    assert approved_plan.next_backup_at == now and pin_row.ciphertext == original_pin
    uow.commit.assert_not_awaited()
    uow.outbox.add.assert_not_awaited()

    uow.protection_plans.has_running_backup.return_value = False
    service._host_ssh_tester.side_effect = [("CONNECTED", _NEXT_HOST_KEY), ("CONNECTED", None)]
    replaced = await service.replace_managed_resource_ssh_key(**change_args, request=confirm)
    assert replaced.status == "CONNECTED" and replaced.fingerprint == preview.observed_fingerprint
    assert service._host_ssh_tester.await_args.kwargs == {
        "host_key": _NEXT_HOST_KEY, "username": changed.username, "private_key": _PRIVATE_KEY,
    }
    uow.commit.assert_awaited_once()
    assert uow.protection_plans.oracle_ssh_plans.await_args_list[0].kwargs == {
        **scope_keys, "ssh_host_ids": {str(host.host_id), str(rebound.host.host_id), str(old_host)}, "lock": True,
    }
    assert approved_plan.next_backup_at is None and approved_plan.next_drill_at == now
    assert approved_plan.approval_json == {
        "BACKUP_REQUEST": {"status": "REJECTED", "reason": "ORACLE_SSH_HOST_KEY_ROTATED"}, "DRILL": {"id": "keep"},
    }
    assert pending_plan.approval_json == {"BACKUP_REQUEST": {"status": "REJECTED", "reason": "ORACLE_SSH_HOST_KEY_ROTATED"}}
    assert approved_plan.settings_json["backup_schedule"] == settings.model_dump(mode="json")["backup_schedule"]
    event = uow.outbox.add.await_args.args[0]
    assert event.event_type == "SSH_HOST_KEY_REPLACED" and event.aggregate_id == physical.resource_id
    assert event.payload_json["actor_id"] == scope.actor_id
    assert event.payload_json["details"]["previous_fingerprint"] == preview.previous_fingerprint
    assert event.payload_json["details"]["observed_fingerprint"] == preview.observed_fingerprint
    assert _PRIVATE_KEY not in str(event.payload_json) and _NEXT_HOST_KEY not in str(event.payload_json)
    current_host, _, _ = await resolve_ssh_binding(uow, credentials, scope_keys, group_id, resource_id, previous_execution)
    assert current_host.ssh_host_key == _NEXT_HOST_KEY

    uow.work_items.get_group_member.return_value = None
    with pytest.raises(AIOpsApplicationError, match="责任组") as denied:
        await service.get_oracle_ssh_catalog(**args)
    assert denied.value.status_code == 403
    service._host_ssh_tester.reset_mock()
    with pytest.raises(AIOpsApplicationError) as denied_preview:
        await service.preview_managed_resource_ssh_key(**change_args, request=profile_ref)
    assert denied_preview.value.status_code == 403
    service._host_ssh_tester.assert_not_awaited()


@pytest.mark.parametrize(("resource_type", "attrs", "error"), [
    ("CONTAINER", {"ssh_address": "oracle.example"}, "只能配置在"),
    ("PHYSICAL_SERVER", {"ssh_port": "2222"}, "填写 SSH 地址"),
    ("PHYSICAL_SERVER", {"ssh_address": "https://oracle.example"}, "主机名或 IP"),
    ("PHYSICAL_SERVER", {"ssh_address": "::::"}, "主机名或 IP"),
    ("PHYSICAL_SERVER", {"ssh_address": "oracle.example", "ssh_port": "65536"}, "1 至 65535"),
])
def test_host_configuration_rejects_bad_ssh_endpoints(resource_type, attrs, error):
    with pytest.raises(ValueError, match=error):
        compute_ssh_endpoint(resource_type, attrs)
