"""独立恢复现场离线回归；不启动数据库，不发布实际隔离证明。"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
import os

import pytest
from pydantic import ValidationError

from aiops_agent.adapters.network_drill import RemoteOracle
from aiops_agent.application.data_protection_execution import DrillRejected
from aiops_agent.application.data_protection_jobs import drill_blocker, drill_preflight_state
from aiops_agent.application.drill_registry import inventory, require_site
from aiops_agent.commands.publish_drill_evidence import collect
from platform_core.contracts.aiops.data_protection import DrillObjectRule, ProtectionDrillScheduleChange
from platform_core.identity import uuid7


def test_environment_grant_is_scoped_and_expires():
    now = datetime.now(UTC)
    site = dict(key="site", tool="PG_BASEBACKUP", identity="approved", target_id="target",
                status="READY", objects=["sales.orders"], checked_at=now.isoformat())
    plan = SimpleNamespace(approval_json={"DRILL_SITES": {"site": site}})
    settings = SimpleNamespace(drill_destination_key="site", tool="PG_BASEBACKUP", drill_rules=())
    assert next(inventory(plan, now))["status"] == "PENDING"
    with pytest.raises(DrillRejected):
        require_site(plan, settings, now)
    plan.approval_json["DRILL_GRANTS"] = {"site": "approved"}
    assert require_site(plan, settings, now) == site
    with pytest.raises(DrillRejected):
        require_site(plan, settings, now + timedelta(seconds=90))
    settings.drill_rules = (DrillObjectRule(name="other.orders", minimum_rows=0),)
    with pytest.raises(DrillRejected):
        require_site(plan, settings, now)
    settings.drill_rules = ()
    site["identity"] = "new"
    with pytest.raises(DrillRejected):
        require_site(plan, settings, now)


def test_confirmation_expiry_and_action_exclusivity():
    now = datetime.now(UTC)
    assert drill_preflight_state({"status": "READY", "expires_at": now.isoformat()}, now)[0] == "REJECTED"
    with pytest.raises(ValidationError):
        ProtectionDrillScheduleChange(expected_revision=1, enabled=True, stop_run_id=uuid7())
    with pytest.raises(ValidationError):
        DrillObjectRule(name="orders.t where 1=1", minimum_rows=1)
    with pytest.raises(ValidationError):
        DrillObjectRule(name="orders.t", minimum_rows=-1)


def test_database_readback_alone_is_not_recovery_evidence():
    row = SimpleNamespace(snapshot_json={"settings": {}}, result_json={
        "artifact": {"kind": "FULL", "checksum_verified": True, "media": {"format": "RMAN_REMOTE"}},
    })
    assert "逐片摘要" in drill_blocker(row)
    row.snapshot_json["settings"]["oracle_backup_scope"] = "PDB"
    assert "仅 PDB" in drill_blocker(row)


def test_external_inventory_cannot_be_renewed_or_rebound(tmp_path, monkeypatch):
    site = tmp_path / "site"
    data = site / "data"
    repo = tmp_path / "repo"
    data.mkdir(parents=True)
    repo.mkdir()
    resource = uuid7()
    mounts = {key: {"path": str(path), "device": path.stat().st_dev, "inode": path.stat().st_ino}
              for key, path in (("root", site), ("data", data), ("repository", repo))}
    mounts["repository"]["device"] += 1
    original = Path.lstat

    def info(path):
        result = original(path)
        if path == repo:
            return SimpleNamespace(st_mode=result.st_mode, st_dev=result.st_dev + 1, st_ino=result.st_ino)
        return result

    monkeypatch.setattr(Path, "lstat", info)
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_RDONLY if path == repo else 0))
    doc = dict(version=1, purpose="isolated-restore", resource_id=str(resource), target_id=str(uuid7()),
               scope={"domain_id": "d"}, os_user="drill", destination="sandbox", machine_id="other",
               mounts=mounts, issued_at=90, expires_at=150, boot_id="boot",
               net_namespace=45, network_policy="deny-production-egress", dedicated=True, inventory_complete=True,
               host_chain=["h2"], write_volumes=["v2"], repository_volumes=["v3"],
               production=[dict(machine_id="source", role="PRIMARY", host_chain=["h1"], data_volumes=["v1"])])
    args = dict(machine="other", boot="boot", namespace=45)
    assert collect(resource, doc, now=100, **args)["expires_at"] == 150
    with pytest.raises(ValueError):
        collect(resource, doc, now=150, **args)
    # 同宿主、相同 machine-id 时仍须确认每个生产主备容器均与执行端隔离。
    local = {f"{key}_namespace": os.stat(f"/proc/self/ns/{key}").st_ino
             for key in ("net", "mnt", "pid", "ipc")}
    args["namespace"] = local["net_namespace"]
    doc.update(local, docker_id="a"*64)
    primary = doc["production"][0]
    primary.update({k: v+1 for k, v in local.items()}, docker_id="b"*64, machine_id="other",
                   host_chain=["h2"], boot_id="boot")
    standby = dict(primary, role="STANDBY", docker_id="c"*64, data_volumes=["v4"])
    doc["production"].append(standby)
    assert collect(resource, doc, now=100, **args)["docker_id"] == "a"*64
    for changes in ({"docker_id": "a"*64}, {"docker_id": "short"}, {"boot_id": "other"},
                    {"data_volumes": ["v2"]}, {"data_volumes": ["v3"]},
                    {"host_chain": ["h2", "vm"]}, *({k: v} for k, v in local.items())):
        with pytest.raises(ValueError):
            collect(resource, dict(doc, production=[primary, dict(standby, **changes)]), now=100, **args)
    for key, value in local.items():
        with pytest.raises(ValueError):
            collect(resource, dict(doc, **{key: value+2}), now=100, **args)
    mounts["data"]["inode"] += 1
    with pytest.raises(ValueError):
        collect(resource, doc, now=100, **args)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["19c", "26ai"])
async def test_auxiliary_identity_checked_before_open(tmp_path, version):
    config = SimpleNamespace(oracle_sid="DRILL", auxiliary_database="DRILL", tool="RMAN_REMOTE")
    secret = SimpleNamespace(username="tester", password="fixture")
    engine = RemoteOracle(config, SimpleNamespace(data=tmp_path), secret, version, None, None,
                          AsyncMock(return_value=(0, "")))
    engine._sql = AsyncMock(return_value=["DRILL|DRILL|DRILL|123|MOUNTED"])
    request = SimpleNamespace(backup=SimpleNamespace(media={"identity": {"dbid": "123"}}))
    stage = tmp_path / "copy"
    with pytest.raises(DrillRejected):
        await engine.restore(engine.invocation((stage, {})), (stage, {}), request)
    assert engine._sql.await_count == 1
    assert "open resetlogs" not in engine._sql.await_args.args[0].lower()


@pytest.mark.asyncio
async def test_cancel_releases_only_unclaimed_reservation():
    from aiops_agent.application.data_protection_jobs import cancel_reservation

    resource_id = uuid7()
    plan = SimpleNamespace(approval_json={"DRILL": {"reservation": str(uuid7())}}, resource_id=resource_id)
    for status in ("RUNNING", "UNKNOWN", "QUEUED"):
        row = SimpleNamespace(resource_id=resource_id, status=status, operation="DRILL", active_key="lease")
        repo = SimpleNamespace(get_run=AsyncMock(return_value=row))
        await cancel_reservation(repo, plan, datetime.now(UTC))
        if status == "QUEUED":
            assert row.active_key is None and row.status == "SKIPPED"
        else:
            assert row.active_key == "lease" and row.status == status


@pytest.mark.asyncio
async def test_worker_publication_never_grants_access():
    from contextlib import asynccontextmanager
    from aiops_agent.application.drill_registry import refresh_sites
    from aiops_agent.config import AIOpsLocalOracleDrillConfig

    resource, target = uuid7(), uuid7()
    plan = SimpleNamespace(domain_id=uuid7(), approval_json={"BACKUP": {"id": "keep"}})
    config = AIOpsLocalOracleDrillConfig(
        tool="RMAN_REMOTE", machine_id="b"*32, os_user="oracle", source_target_id=target,
        destination_key="sandbox", drill_root="/isolated", backup_root="/readonly",
        required_free_bytes=4096, verification_objects=["ERP.ORDERS"],
        oracle_home="/opt/oracle/db", oracle_sid="DRILL19", auxiliary_database="DRILL19",
    )
    backend = SimpleNamespace(registered_sites=lambda: [(resource, config)], describe_site=AsyncMock(
        return_value={"status": "READY", "hostname": "test", "available_bytes": 9999,
                      "path": "/isolated/data", "instance": "DRILL19"},
    ))
    repo = SimpleNamespace(registered_plan=AsyncMock(return_value=plan), get=AsyncMock(return_value=plan))
    systems = SimpleNamespace(get_database_profile=AsyncMock(return_value=SimpleNamespace(target_id=target)))

    @asynccontextmanager
    async def factory():
        yield SimpleNamespace(protection_plans=repo, business_systems=systems, commit=AsyncMock())

    now = datetime.now(UTC)
    await refresh_sites(backend, factory, now)
    assert plan.approval_json["BACKUP"]["id"] == "keep"
    site = next(inventory(plan, now))
    assert not site["authorized"] and site["status"] == "PENDING"
    assert site["objects"] == ["ERP.ORDERS"]
