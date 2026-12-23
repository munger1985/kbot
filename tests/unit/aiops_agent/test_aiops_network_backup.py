"""远程备份适配的固定命令、缺项汇总与产物边界，不访问现场数据库。"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
import tarfile
from unittest.mock import AsyncMock

import pytest

from aiops_agent.adapters.network_backup import (
    NetworkBackupBackend, _Source, _expand_pg_archives, _matches_client_version, _mysql_grants, _pg_wal_anchor,
)
from aiops_agent.application.data_protection_backup import backup_storage_key, render_backup
from aiops_agent.application.data_protection_jobs import ApprovedProtection, ProtectionWork, _snapshot_binding
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected, describe_backup_issues
from aiops_agent.config import NetworkBackupEnvironment
from platform_core.contracts.aiops.configuration import TargetEndpoint
from platform_core.contracts.aiops.data_protection import MANAGED_BACKUP_WORKER, ProtectionPlanSettings
from platform_core.identity import uuid7


def _settings(tool="PG_BASEBACKUP"):
    return ProtectionPlanSettings(tool=tool, backup_execution={"tool": tool},
                                  backup_directory="/srv/backup",
                                  backup_schedule={"cron": "0 2 * * *", "timezone": "UTC"})


def _source(version="16"):
    return _Source(uuid7(), 1, TargetEndpoint(host="example.test", port=5432, tls_enabled=False),
                   "credential-revision", "test_actor", "synthetic-only", version=version)


def _adapter():
    return NetworkBackupBackend(
        environment=NetworkBackupEnvironment(backup_root=None, postgresql_bin=None, mysql_bin=None),
        uow_factory=None, credentials=None,
    )


@pytest.mark.asyncio
async def test_preflight_returns_all_independently_observed_pg_issues():
    backend = _adapter()
    backend._source = AsyncMock(return_value=_source())
    backend._tools = AsyncMock(return_value=({"psql": "/native/psql"}, False))
    async def probe(executable, args, **kwargs):
        if "IDENTIFY_SYSTEM" in args:
            return 2, "", "rejected by pg_hba.conf more internal details"
        return 0, "160015|f|f|f|minimal|1|0|0", ""
    backend._probe = probe
    with pytest.raises(BackupPreflightRejected) as caught:
        await backend.preflight(scope={}, actor_id="test", resource_id=uuid7(), settings=_settings(), operation="BACKUP")
    assert set(caught.value.issues) == {
        "BACKUP_TOOL_UNAVAILABLE", "BACKUP_STORAGE_UNAVAILABLE", "PG_BACKUP_WAL_LEVEL",
        "PG_BACKUP_WAL_SENDERS", "PG_BACKUP_REPLICATION_SLOTS", "PG_BACKUP_REPLICATION_ROLE", "PG_BACKUP_HBA",
    }
    details = describe_backup_issues(caught.value.code, caught.value.issues)
    assert len(details) == 7 and all(row.title and row.action for row in details)
    assert "more internal details" not in repr(details)


@pytest.mark.asyncio
async def test_missing_credentials_do_not_claim_unobservable_privileges():
    backend = _adapter()
    backend._source = AsyncMock(return_value=replace(_source(), profile=None, username=None, password=None))
    backend._probe = AsyncMock()
    with pytest.raises(BackupPreflightRejected) as caught:
        await backend.preflight(scope={}, actor_id="test", resource_id=uuid7(), settings=_settings(), operation="BACKUP")
    assert set(caught.value.issues) == {
        "BACKUP_TOOL_UNAVAILABLE", "BACKUP_STORAGE_UNAVAILABLE", "BACKUP_ENDPOINT_REQUIRED", "BACKUP_CREDENTIAL_REQUIRED",
    }
    backend._probe.assert_not_called()


def test_mysql_reports_each_missing_schema_and_routine_grant():
    missing = _mysql_grants([
        "GRANT SELECT ON `business_db`.* TO account",
        "GRANT EVENT, TRIGGER ON `other_db`.* TO account",
        "GRANT SHOW VIEW ON `business_db`.`selected_table` TO account",
    ], "business_db", version="5.7")
    assert set(missing) == {"MYSQL_BACKUP_SHOW_VIEW", "MYSQL_BACKUP_TRIGGER", "MYSQL_BACKUP_EVENT", "MYSQL_BACKUP_ROUTINES"}
    assert not _mysql_grants([
        "GRANT SELECT, SHOW VIEW, EVENT, TRIGGER ON `business_db`.* TO account",
        "GRANT SELECT ON `mysql`.`proc` TO account",
    ], "business_db", version="5.7")


def test_mysql84_routines_need_new_privilege_not_mysql_proc():
    schema = "GRANT SELECT, SHOW VIEW, EVENT, TRIGGER ON `business_db`.* TO account"
    assert _mysql_grants([schema, "GRANT SELECT ON `mysql`.`proc` TO account"], "business_db", version="8.4") == (
        "MYSQL_BACKUP_SHOW_ROUTINE",
    )
    assert not _mysql_grants([schema, "GRANT SHOW_ROUTINE ON *.* TO account"], "business_db", version="8.4")
    assert _mysql_grants([schema, "GRANT SHOW_ROUTINE ON *.* TO account"], "business_db", version="5.7") == (
        "MYSQL_BACKUP_ROUTINES",
    )


def test_mysql84_schema_restriction_overrides_reported_global_access():
    grants = [
        "GRANT SELECT, SHOW VIEW, EVENT, TRIGGER ON *.* TO account",
        "GRANT SHOW_ROUTINE ON *.* TO account",
        "REVOKE EVENT ON `unrelated`.* FROM account",
        "REVOKE SELECT ON `business_db`.* FROM account",
    ]
    assert _mysql_grants(grants, "business_db", version="8.4") == ("MYSQL_BACKUP_SELECT",)


@pytest.mark.asyncio
async def test_mysql84_preflight_preserves_literal_underscore_in_schema_grant():
    async def probe(executable, args, *, env):
        if executable == "dump":
            assert "--no-data" in args
            return 0, "", ""
        schema = r"business\_db" if "--raw" in args else r"business\\_db"
        return 0, (
            "8.4.11\t01234567-89ab-cdef-0123-456789abcdef\t0\t0\t1\t1\n"
            f"GRANT SELECT, SHOW VIEW, EVENT, TRIGGER ON `{schema}`.* TO account\n"
            "GRANT SHOW_ROUTINE ON *.* TO account\n"
        ), ""

    backend = _adapter()
    backend._probe = AsyncMock(side_effect=probe)
    issues, identity, _ = await backend._mysql_checks(
        {"mysql": "client", "mysqldump": "dump"}, (), {}, "business_db", expected_version="8.4",
    )
    assert not issues and identity["database"] == "business_db"
    assert backend._probe.await_count == 2


@pytest.mark.parametrize(("tool", "expected", "out", "allowed"), [
    ("PG_BASEBACKUP", "17", "pg_basebackup (PostgreSQL) 17.6", True),
    ("PG_BASEBACKUP", "18", "pg_verifybackup (PostgreSQL) 18.1", True),
    ("PG_BASEBACKUP", "18", "pg_verifybackup (PostgreSQL) 17.6", False),
    ("MYSQLDUMP", "5.7", "mysqldump Ver 10.13 Distrib 5.7.44, for Linux", True),
    ("MYSQLDUMP", "8.4", "mysqldump  Ver 8.4.5 for Linux on x86_64", True),
    ("MYSQLDUMP", "8.4", "mysql  Ver 8.0.44 for Linux on x86_64", False),
    ("MYSQLDUMP", "8.4", "mysql  Ver 8.4.5-MariaDB", False),
])
def test_version_probe_disallows_cross_version_and_other_distributions(tool, expected, out, allowed):
    assert _matches_client_version(tool, expected, out, "") is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra_grant", "other_databases", "expected"), [
    ("", "0", "UNVERIFIED"),
    ("", "1", "SHARED"),
    ("GRANT SHOW DATABASES ON *.* TO account", "1", "SHARED"),
    ("GRANT SHOW DATABASES ON *.* TO account", "0", "EXCLUSIVE"),
    ("GRANT SHOW DATABASES ON business_db.* TO account", "0", "UNVERIFIED"),
    ("GRANT SHOW DATABASES ON *.* TO account", "?", "UNVERIFIED"),
])
async def test_mysql_pitr_scope_does_not_gate_single_database_full_backup(extra_grant, other_databases, expected):
    who = "01234567-89ab-cdef-0123-456789abcdef"
    output = "\t".join(("5.7.44", who, "0", "0", "1", other_databases)) + "\n" + "\n".join((
        "GRANT SELECT, SHOW VIEW, EVENT, TRIGGER ON `business_db`.* TO account",
        "GRANT SELECT ON `mysql`.`proc` TO account",
        extra_grant,
    ))
    backend = _adapter()
    backend._probe = AsyncMock(side_effect=((0, output, ""), (0, "", "")))
    issues, identity, scope = await backend._mysql_checks(
        {"mysql": "client", "mysqldump": "dump"}, (), {}, "business_db", expected_version="5.7",
    )
    assert not issues and identity["server_uuid"] == who and scope == expected
    sql = backend._probe.await_args_list[0].args[1][-1]
    assert "BINARY schema_name NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys', 'business_db')" in sql
    assert "--no-data" in backend._probe.await_args_list[1].args[1]


def test_platform_backup_invocation_has_no_source_worker_or_user_command():
    settings = _settings("MYSQLDUMP")
    assert settings.backup_execution.worker_id == MANAGED_BACKUP_WORKER
    invocation = render_backup(settings, uuid7(), db_version="5.7")
    assert invocation.preset.key == "mysqldump.mysql57.backup" and invocation.arguments == ()
    assert invocation.output_directory.startswith("/srv/backup/aiops-")
    assert invocation.command_file is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "version", "directory", "preset_key"), [
    ("PG_BASEBACKUP", "17", "/usr/lib/postgresql/17/bin", "pg-basebackup.postgresql17.backup"),
    ("PG_BASEBACKUP", "18", "/usr/lib/postgresql/18/bin", "pg-basebackup.postgresql18.backup"),
    ("MYSQLDUMP", "8.4", "/opt/mysql84/bin", "mysqldump.mysql84.backup"),
])
async def test_preflight_routes_by_registered_server_version(tmp_path, tool, version, directory, preset_key):
    source = _source(version)
    if tool == "MYSQLDUMP":
        source = replace(source, profile=source.profile.model_copy(update={"database": "business_db"}))
    backend = NetworkBackupBackend(
        environment=NetworkBackupEnvironment(backup_root=str(tmp_path)), uow_factory=None, credentials=None,
    )
    backend._source = AsyncMock(return_value=source)
    backend._tools = AsyncMock(return_value=({"client": "client"}, True))
    backend._pg_checks = AsyncMock(return_value=([], {"version": version}))
    backend._mysql_checks = AsyncMock(return_value=([], {"version": version}, "UNVERIFIED"))
    approval = await backend.preflight(
        scope={}, actor_id="test", resource_id=uuid7(),
        settings=_settings(tool).model_copy(update={"backup_directory": None}), operation="BACKUP",
    )
    assert approval.template_key == preset_key and approval.db_version == version
    requested_versions = backend._source.await_args.args[-1]
    assert version in requested_versions and "8.1" not in requested_versions
    assert backend._tools.await_args.args[0] == directory
    assert backend._tools.await_args.args[-2:] == (tool, version)
    server_checks = backend._pg_checks if tool == "PG_BASEBACKUP" else backend._mysql_checks
    assert server_checks.await_args.kwargs == {"expected_version": version}


@pytest.mark.parametrize(("tool", "version"), [("PG_BASEBACKUP", "16"), ("MYSQLDUMP", "5.7")])
def test_default_repository_requires_no_plan_directory_and_isolates_resources(tmp_path, tool, version):
    settings = _settings(tool).model_copy(update={"backup_directory": None})
    backend = NetworkBackupBackend(
        environment=NetworkBackupEnvironment(backup_root=str(tmp_path)), uow_factory=None, credentials=None,
    )
    run_id, resource_id, other_resource = uuid7(), uuid7(), uuid7()
    invocation = render_backup(settings, run_id, db_version=version)
    assert backup_storage_key(settings) == "platform-managed"
    assert invocation.output_directory == f"aiops-{run_id}"
    first = backend._storage(None, resource_id=resource_id)
    other = backend._storage(None, resource_id=other_resource)
    managed_root = tmp_path / ".managed"
    assert (first, other) == (managed_root / str(resource_id), managed_root / str(other_resource))
    assert first.stat().st_mode & 0o777 == 0o700
    assert backend._storage(str(other), resource_id=resource_id) is None
    assert backend._storage(None, resource_id="../escaped") is None
    alias = uuid7()
    (managed_root / str(alias)).symlink_to(first, target_is_directory=True)
    assert backend._storage(None, resource_id=alias) is None


def test_pg_wal_anchor_rejects_malformed_and_does_not_infer_across_timelines(tmp_path):
    manifest = tmp_path / "backup_manifest"
    manifest.write_text('{"WAL-Ranges":[{"Timeline":1,"Start-LSN":"0/40","End-LSN":"0/20"}]}')
    with pytest.raises(ValueError):
        _pg_wal_anchor(manifest)
    manifest.write_text('{"WAL-Ranges":[{"Timeline":1},{"Timeline":2}]}')
    assert _pg_wal_anchor(manifest) == {}


def _write_tar(path, name):
    with tarfile.open(path, "w") as archive:
        info = tarfile.TarInfo(name)
        info.size = 4
        archive.addfile(info, BytesIO(b"data"))


def test_pg_archive_unpack_accepts_only_expected_members_and_wal(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    _write_tar(staging / "base.tar", "PG_VERSION")
    _write_tar(staging / "pg_wal.tar", "segment")
    (staging / "backup_manifest").write_text("manifest")
    _expand_pg_archives(staging, tmp_path / "good")
    assert (tmp_path / "good/PG_VERSION").read_bytes() == b"data"
    assert (tmp_path / "good/pg_wal/segment").read_bytes() == b"data"
    assert (tmp_path / "good/backup_manifest").read_text() == "manifest"
    (staging / "backup_manifest").write_text("manifest")
    _write_tar(staging / "base.tar", "../escape")
    with pytest.raises(ValueError):
        _expand_pg_archives(staging, tmp_path / "bad")
    assert not (tmp_path / "escape").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "version"), [
    ("PG_BASEBACKUP", "16"), ("PG_BASEBACKUP", "17"), ("PG_BASEBACKUP", "18"),
    ("MYSQLDUMP", "5.7"), ("MYSQLDUMP", "8.4"),
])
@pytest.mark.parametrize("managed", [True, False])
async def test_fixed_tools_read_back_backup_without_credentials_in_argv(tmp_path, tool, version, managed):
    settings = _settings(tool).model_copy(update={"backup_directory": None if managed else str(tmp_path)})
    run_id, resource_id = uuid7(), uuid7()
    now = datetime.now(UTC)
    invocation = render_backup(settings, run_id, db_version=version)
    source = _source()
    approval = ApprovedProtection(
        source.target_id, 1, tool, invocation.preset.key, invocation.preset.revision,
        backup_storage_key(settings), version, backup_worker_id=MANAGED_BACKUP_WORKER,
        source_identity={"system_identifier": "9001"},
    )
    work = ProtectionWork(run_id, resource_id, {}, "BACKUP", now, now + timedelta(minutes=5), {
        "settings": settings.model_dump(mode="json"), "approval": {"binding": _snapshot_binding(approval)},
    })
    invoked = []

    async def run(executable, args, *, env=None, output=None):
        assert all(source.password not in arg and source.username not in arg for arg in args)
        invoked.append(executable)
        if executable == "mysql":
            return 0, "BASE TABLE\t74657374\n", ""
        if executable == "pg_basebackup":
            assert "--wal-method=stream" in args and "--format=tar" in args and env["PGSSLMODE"] == "disable"
            path = Path(args[-1])
            _write_tar(path / "base.tar", "PG_VERSION")
            _write_tar(path / "pg_wal.tar", "segment")
            (path / "backup_manifest").write_text(
                '{"WAL-Ranges":[{"Timeline":3,"Start-LSN":"1/2000028","End-LSN":"1/2000138"}]}'
            )
        elif executable == "pg_verifybackup":
            assert (Path(args[0]) / "pg_wal/segment").exists()
        elif executable == "pg_controldata":
            return 0, "Database system identifier:           9001", ""
        else:
            assert executable == "mysqldump" and args[-2:] == ("--databases", "business_db")
            assert "--single-transaction" in args and "--no-tablespaces" in args
            output.write(b"CREATE TABLE test (id int);\n-- Dump completed on 2026-01-01\n")
        return 0, "", ""

    backend = NetworkBackupBackend(
        environment=NetworkBackupEnvironment(backup_root=str(tmp_path)), uow_factory=None, credentials=None,
    )
    parent = backend._storage(settings.backup_directory, resource_id=resource_id)
    backend._run = run
    binaries = {name: name for name in ("pg_basebackup", "pg_verifybackup", "pg_controldata", "mysql", "mysqldump")}
    backend._prepare = AsyncMock(return_value=(approval, source, binaries, parent, "business_db"))
    result = await backend.backup(work, invocation)
    assert result.exit_code == 0 and result.artifact.checksum_verified and len(result.artifact.fingerprint) == 64
    assert result.continuous_logs_verified is None
    if tool == "PG_BASEBACKUP":
        assert (result.artifact.wal_timeline, result.artifact.start_lsn, result.artifact.end_lsn) == (
            3, 0x102000028, 0x102000138,
        )
    assert invoked == (["pg_basebackup", "pg_verifybackup", "pg_controldata"] if tool == "PG_BASEBACKUP" else ["mysql", "mysqldump", "mysql"])
    output = parent / result.artifact.reference
    assert output.is_dir() and not list(output.glob("native-*"))
