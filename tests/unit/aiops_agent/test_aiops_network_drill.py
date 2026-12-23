"""只使用临时介质、模拟进程和内存证据；不连接数据库。"""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aiops_agent.adapters import backup_media, network_drill
from aiops_agent.adapters.drill_isolation import _verify
from aiops_agent.adapters.network_drill import ENGINES
from aiops_agent.adapters.oracle_network_backup import _recovery_window
from aiops_agent.application.configuration.data_protection_service import _review_stopped_run
from aiops_agent.application.data_protection_execution import BackupArtifact, DrillRejected, DrillVerification
from aiops_agent.application.data_protection_jobs import _artifact_data, _artifact_from_run
from aiops_agent.application.errors import AIOpsApplicationError
from platform_core.contracts.aiops.data_protection import ProtectionBackupScheduleChange
from platform_core.identity import uuid7


def test_review_does_not_unlock_on_submission_or_self_review():
    run = SimpleNamespace(resource_id=uuid7(), operation="BACKUP", status="UNKNOWN", active_key="lock", result_json={})
    now = datetime.now(UTC)
    args = dict(expected_revision=1, enabled=True, blocked_run_id=uuid7(), evidence_ref="DBA-101")
    submit = ProtectionBackupScheduleChange(**args, action="STOP_EVIDENCE", request_id=uuid7())
    confirm = ProtectionBackupScheduleChange(**args, action="REVIEW_STOP", request_id=uuid7())
    _review_stopped_run(run, submit, run.resource_id, "a", now)
    for actor, resource in (("a", run.resource_id), ("b", uuid7())):
        with pytest.raises(AIOpsApplicationError):
            _review_stopped_run(run, confirm, resource, actor, now)
    assert run.active_key and run.status == "UNKNOWN"
    _review_stopped_run(run, confirm, run.resource_id, "b", now)
    assert run.active_key is None and run.status == "FAILED"
    assert run.result_json["stop_review"]["reviewed_by"] == "b"


def test_contiguous_oracle_archive_range():
    facts = "AIOPS_BOUNDS|51|80\nAIOPS_REDO|45|60\n"
    assert not _recovery_window(facts + "AIOPS_REDO|61|120")
    assert _recovery_window(facts + "AIOPS_REDO|60|120") == (51, 80, 119)


@pytest.mark.parametrize("fault", ["host", "volume", "expired", "namespace", "target", "mount", "inventory", None])
def test_isolation_requires_current_disjoint_evidence(fault):
    site = SimpleNamespace(identity=((1, 11), (1, 12), (2, 14)))
    config = SimpleNamespace(machine_id="other", destination_key="sandbox", source_target_id="source", os_user="drill")
    doc = dict(version=1, purpose="isolated-restore", resource_id="r", target_id="source",
               scope={"domain_id": "d"}, os_user="drill", destination="sandbox", machine_id="other",
               directories=[[1, 11], [1, 12], [2, 14]], issued_at=90, expires_at=150, boot_id="boot",
               net_namespace=45, network_policy="deny-production-egress", dedicated=True, inventory_complete=True,
               host_chain=["h2"], write_volumes=["v2"], repository_volumes=["v3"],
               production=[dict(machine_id="source", role="PRIMARY", host_chain=["h1"], data_volumes=["v1"])])
    changes = {"host": {"host_chain": ["h1"]}, "volume": {"write_volumes": ["v1"]},
               "expired": {"expires_at": 100}, "namespace": {"net_namespace": 1},
               "target": {"target_id": "unknown"}, "mount": {"directories": []},
               "inventory": {"inventory_complete": False}}
    doc.update(changes.get(fault, {}))

    def verify():
        return _verify(doc, {"domain_id": "d"}, "r", config, site, now=100, boot_id="boot", net_namespace=45)

    if fault:
        with pytest.raises(ValueError):
            verify()
    else:
        assert verify().network_isolated


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["PG_BASEBACKUP", "MYSQLDUMP", "RMAN_REMOTE"])
async def test_selected_media_integrity_and_fixed_invocation(tmp_path, monkeypatch, tool):
    reference, now = f"aiops-{uuid7()}", datetime.now(UTC)
    run_id = uuid7()
    site = SimpleNamespace(root=tmp_path, backup_root=tmp_path / "repo", data=tmp_path / "data")
    site.data.mkdir()
    folder = site.backup_root / reference
    folder.mkdir(parents=True)
    metadata = {"format": tool, "database": "orders", "identity": {"system_identifier": "100"}}
    signature = sha256(b"data").hexdigest()
    config = SimpleNamespace(postgres_bin=str(tmp_path), verification_database="orders", verification_objects=("orders.t",),
                             system_identifier="100", required_free_bytes=1, server_id=12, auxiliary_database="DRILL")
    run = AsyncMock(return_value=(0, "Database system identifier: 100"))
    engine = ENGINES[tool](config, site, None, "5.7", None, run, None)
    if tool == "RMAN_REMOTE":
        file = site.backup_root / (reference + "-copy")
        metadata.update(identity={"dbid":"42","db_unique_name":"ORIGINAL"}, pieces=[[file.name, 4]], digests={file.name: signature})
    elif tool == "MYSQLDUMP":
        metadata["objects"] = backup_media.mysql_inventory([("BASE TABLE", "74")])
        file = folder / "database.sql"
    else:
        (folder / "base").mkdir()
        file = folder / "base/backup_manifest"
    file.write_bytes(b"data")
    item = BackupArtifact("store", reference, now, True, fingerprint=signature, media=metadata, size_bytes=4, minimum_scn=60)
    restored = _artifact_from_run(SimpleNamespace(result_json={"artifact": _artifact_data(item)}), at=now)
    assert restored == item
    with pytest.raises(ValueError):
        await engine.media(item, run_id, None)
    monkeypatch.setattr(backup_media.os, "statvfs", lambda path: SimpleNamespace(
        f_flag=1, f_bavail=100, f_frsize=1024, f_blocks=100, f_bfree=100,
    ))
    verified = await engine.media(item, run_id, None)
    if tool == "RMAN_REMOTE":
        command = engine.invocation(verified).steps[0].command_file
        assert "NOOPEN" in command and "NOFILENAMECHECK" not in command and str(site.backup_root) not in command
    if tool == "MYSQLDUMP":
        args, socket = engine.invocation(verified)
        assert "--skip-networking" in args and socket.is_relative_to(site.root)
    file.write_bytes(b"xxxx")
    with pytest.raises(ValueError):
        await engine.media(item, run_id, None)
    assert not list(site.data.iterdir())

@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["MYSQLDUMP", "RMAN_REMOTE", "PG_BASEBACKUP"])
async def test_remote_restore_uses_private_copy_or_private_server(tmp_path, monkeypatch, tool):
    from time import monotonic

    run = tmp_path / "run"
    run.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    repo = tmp_path / "readonly"
    repo.mkdir()
    site = SimpleNamespace(root=tmp_path, data=data, backup_root=repo)
    config = SimpleNamespace(tool=tool, verification_objects=("orders.t",), auxiliary_database="DRILL",
                             oracle_sid="DRILL", verification_database="orders", postgres_bin="/tools",
                             server_id=12, mysqld_executable="/tools/mysqld")
    calls = []

    @asynccontextmanager
    async def start(executable, args, socket):
        assert socket.parent == run
        assert str(data) in " ".join(args)
        calls.append("start")
        yield
        calls.append("stop")

    monkeypatch.setattr(network_drill, "_start_local", start)
    monkeypatch.setattr(network_drill, "_executable", str)
    monkeypatch.setattr(backup_media, "checked", lambda path: path)
    digest = sha256(b"data").hexdigest()
    request = SimpleNamespace(backup=SimpleNamespace(fingerprint=digest, end_lsn=10, wal_timeline=1,
                                                     minimum_scn=12, dependencies=(), reference="piece"))
    fake = AsyncMock(return_value=(0, ""))
    engine = ENGINES[tool](config, site, None, "5.7", None, fake, fake)
    if tool == "PG_BASEBACKUP":
        (repo / "backup_manifest").write_bytes(b"data")
        (repo / "postgresql.auto.conf").write_text("primary_conninfo='production'")
        engine._verify = AsyncMock(return_value=({"timeline": 1, "lsn": "0/1A"}, None, monotonic(), 1))
        result = await engine.restore(engine.invocation(repo), repo, request)
        assert not (data / "postgresql.auto.conf").read_text()
        assert "production" in (repo / "postgresql.auto.conf").read_text()
        assert "listen_addresses=''" in (run / "postgresql.conf").read_text()
        assert result.database_verified and result.recovery_coordinate == "1:0/A"
        assert calls == ["start", "stop"]
    elif tool == "MYSQLDUMP":
        engine._import = AsyncMock(return_value=1)
        engine._verify = AsyncMock()
        result = await engine.restore(engine.invocation(repo), repo, request)
        engine._verify.assert_not_called()
        assert not result.database_verified and calls == ["start", "stop"]
    else:
        stage = tmp_path / "stage"
        (repo / "piece").write_bytes(b"data")
        verified = stage, {"piece": digest}
        answer = DrillVerification(True, datetime.now(UTC), "20:1", None, recovery_coordinate_kind="SCN")
        monkeypatch.setattr(network_drill._Oracle, "restore", AsyncMock(return_value=answer))
        request.backup.media = {"identity": {"dbid":"42", "pdb_name":"ORDERS"}}
        engine._sql = AsyncMock(side_effect=[["DRILL|57"], ["DRILL|MOUNTED"], [], ["DRILL|1", "DRILL|1"], []])
        result = await engine.restore(engine.invocation(verified), verified, request)
        assert result.database_verified and (stage / "piece").read_bytes() == b"data"
        assert "alter session set container=ORDERS" in engine._sql.await_args_list[-2].args[0]
        shutdown = engine._sql.await_args.args[0]
        assert "resetlogs_change#=20" in shutdown and "shutdown immediate" in shutdown
