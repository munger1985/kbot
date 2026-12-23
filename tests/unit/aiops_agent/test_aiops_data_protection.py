"""数据保护配置、恢复门禁和指标的纯代码回归；不启动任何数据库工具。"""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from sqlalchemy.orm.exc import DetachedInstanceError

from aiops_agent.application.configuration.data_protection_service import DataProtectionConfigurationMixin
from aiops_agent.application.data_protection_backup import backup_template
from aiops_agent.application.data_protection_execution import (
    BackupArtifact, DrillDestination, DrillPreflight, DrillRejected, DrillRequest,
    DrillVerification, execute_isolated_drill,
)
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.application.configuration.data_protection_help import TOOLS
from aiops_agent.domain.data_protection_metrics import evaluate_protection_metrics
from platform_core.contracts.aiops.data_protection import (
    MANAGED_BACKUP_WORKER, ProtectionBackupSave, ProtectionBackupScheduleChange, ProtectionBackupSettings,
    ProtectionPlanSave, ProtectionPlanSettings,
)
from platform_core.identity import uuid7


def _backup_responsibility():
    return SimpleNamespace(
        get_group=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
        get_group_member=AsyncMock(return_value=SimpleNamespace(status="ACTIVE")),
    )


def _backup_worker_directory(*tools):
    rows = [SimpleNamespace(worker_id=uuid7(), display_name=f"备份位置 {index}", tools_json=[tool],
                            session_id=uuid7(), lease_until=datetime.now(UTC) + timedelta(minutes=5))
            for index, tool in enumerate(tools, 1)]

    async def lookup(*, worker_id=None, **scope):
        return [row for row in rows if worker_id is None or row.worker_id == worker_id]

    return rows, AsyncMock(side_effect=lookup), SimpleNamespace(database_now=AsyncMock(side_effect=lambda: datetime.now(UTC)))


def test_plan_cannot_set_enabled_or_embed_a_command():
    with pytest.raises(ValidationError):
        ProtectionPlanSettings(tool="RMAN", enabled=True)
    with pytest.raises(ValidationError):
        ProtectionPlanSettings(tool="RMAN", rto_seconds=90, rpo_seconds=0)
    persisted = ProtectionPlanSettings.from_record({"tool": "RMAN", "rto_seconds": 90, "rpo_seconds": 0})
    assert "rto_seconds" not in persisted.model_dump() and "rpo_seconds" not in persisted.model_dump()
    with pytest.raises(ValidationError):
        ProtectionPlanSettings(tool="RMAN", backup_template_key="/usr/bin/rman")
    with pytest.raises(ValidationError):
        ProtectionPlanSettings(tool="RMAN", backup_schedule={
            "timezone": "UTC", "once_at": "2027-01-01T01:00:00Z",
        })


@pytest.mark.asyncio
@pytest.mark.parametrize("backup_only", [True, False])
async def test_backup_storage_binding_is_scoped_and_does_not_change_schedule(backup_only):
    resource_id, storage_id = uuid7(), uuid7()
    scope = SimpleNamespace(domain_id=19, actor_id="owner")
    target = SimpleNamespace(db_type="POSTGRESQL", version_code="16", db_role="PRIMARY",
                             responsibility_group_id=uuid7())
    settings = ProtectionPlanSettings(
        tool="PG_BASEBACKUP", backup_execution={"tool": "PG_BASEBACKUP"},
        backup_directory="/backup", backup_schedule={"cron": "0 2 * * *", "timezone": "UTC"},
    )
    scheduled = datetime.now(UTC) + timedelta(days=1)
    approved = {"BACKUP": {"id": "test"}, "DRILL": {"id": "test-drill"}}
    plan = SimpleNamespace(revision=1, settings_json=settings.model_dump(mode="json"),
                           next_backup_at=scheduled, next_drill_at=scheduled, approval_json=approved)
    lookup = AsyncMock(return_value=False)
    uow = SimpleNamespace(
        work_items=_backup_responsibility(), business_systems=SimpleNamespace(backup_storage_is_in_system=lookup),
        protection_plans=SimpleNamespace(get=AsyncMock(return_value=plan), list_backup_workers=AsyncMock(return_value=[]),
                                         backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[])),
        managed_credentials=SimpleNamespace(find=AsyncMock(return_value=None)), commit=AsyncMock(),
    )

    @asynccontextmanager
    async def factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = factory
    service._get_database_resource_and_target = AsyncMock(return_value=(object(), target))
    service._managed_credentials = None

    async def save(destination, revision):
        bound = settings.model_copy(update={"backup_storage_resource_id": destination})
        if backup_only:
            return await service.save_data_protection_backup(
                scope=scope, resource_id=resource_id, request=ProtectionBackupSave(
                    expected_revision=revision, settings=ProtectionBackupSettings.model_validate(bound.model_dump(
                        include=set(ProtectionBackupSettings.model_fields),
                    )),
                ),
            )
        return await service.save_data_protection(
            scope=scope, resource_id=resource_id, request=ProtectionPlanSave(expected_revision=revision, settings=bound),
        )

    with pytest.raises(AIOpsApplicationError, match="源数据库所在业务系统"):
        await save(storage_id, 1)
    lookup.assert_awaited_once_with(resource_id=resource_id, storage_resource_id=storage_id, domain_id=scope.domain_id)
    assert plan.revision == 1 and plan.settings_json["backup_storage_resource_id"] is None
    uow.commit.assert_not_awaited()

    lookup.return_value = True
    saved = await save(storage_id, 1)
    assert plan.settings_json["backup_storage_resource_id"] == str(storage_id)
    assert saved.revision == 2 and saved.settings.backup_storage_resource_id == storage_id
    assert saved.settings.backup_directory == "/backup"
    assert saved.next_backup_at == saved.next_drill_at == scheduled and plan.approval_json == approved
    assert (await save(None, 2)).settings.backup_storage_resource_id is None
    assert plan.next_backup_at == plan.next_drill_at == scheduled and plan.approval_json == approved


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_oracle19c_remote_backup_draft_and_preflight_without_registered_worker(legacy):
    resource_id = uuid7()
    target_id = uuid7()
    attached = False
    scope = SimpleNamespace(domain_id=19, actor_id="owner")

    class SessionBoundTarget(SimpleNamespace):
        @property
        def target_id(self):
            if not attached:
                raise DetachedInstanceError("UoW 关闭后不能读取目标字段")
            return target_id

    target = SessionBoundTarget(
        db_type="ORACLE", version_code="19c", db_role="PRIMARY",
        status="ENABLED", deployment_type="SINGLE_INSTANCE", oracle_container_scope="PDB", oracle_pdb_name="ORDERS",
        responsibility_group_id=uuid7(),
    )
    existing = SimpleNamespace(
        revision=1, next_backup_at=None, next_drill_at=None, approval_json=None,
        settings_json={"tool": "RMAN", "backup_directory": "/backup", "oracle_backup_scope": "PDB"},
    ) if legacy else None
    _, workers, clock = _backup_worker_directory()

    async def insert(row):
        nonlocal existing
        existing = row
        return row

    async def get(**_):
        return existing

    uow = SimpleNamespace(
        work_items=_backup_responsibility(),
        protection_plans=SimpleNamespace(get=get, add=insert, list_backup_workers=workers, backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[])),
        managed_credentials=SimpleNamespace(find=AsyncMock(return_value=SimpleNamespace(status="ACTIVE"))),
        runs=clock, commit=AsyncMock(),
    )

    @asynccontextmanager
    async def uow_factory():
        nonlocal attached
        attached = True
        try:
            yield uow
        finally:
            attached = False

    service = DataProtectionConfigurationMixin()
    service._uow_factory = uow_factory
    service._get_database_resource_and_target = AsyncMock(return_value=(object(), target))
    service._managed_credentials = SimpleNamespace(read=AsyncMock(side_effect=AssertionError("不读取 SSH 私钥")))
    initial = await service.get_data_protection(scope=scope, resource_id=resource_id)
    assert initial.backup_workers == ()
    assert initial.can_edit_backup
    uow.work_items.get_group.assert_awaited_once_with(
        group_id=target.responsibility_group_id, domain_id=scope.domain_id, lock=False,
    )
    uow.work_items.get_group_member.assert_awaited_once_with(
        group_id=target.responsibility_group_id, user_id=scope.actor_id,
    )
    assert initial.settings.tool == ("RMAN" if legacy else "RMAN_REMOTE")
    assert initial.oracle_source_backup_available and initial.available_network_backup_tool == "RMAN_REMOTE"
    saved = await service.save_data_protection_backup(
        scope=scope, resource_id=resource_id, request=ProtectionBackupSave(expected_revision=initial.revision, settings={
            "backup_execution": {"tool": "RMAN_REMOTE", "root_connect_name": "EXAMPLE_ROOT", "oracle_home": "/opt/oracle/test-client19"},
            "backup_directory": "/backup", "backup_schedule": {"cron": "0 2 * * *", "timezone": "UTC"},
        }),
    )
    assert saved.settings.oracle_backup_scope == "PDB"
    assert existing.settings_json["backup_execution"]["oracle_home"] == "/opt/oracle/test-client19"
    assert saved.settings.backup_execution.worker_id == MANAGED_BACKUP_WORKER
    assert saved.next_backup_at is None
    pending = await service.change_data_protection_backup_schedule(
        scope=scope, resource_id=resource_id,
        request=ProtectionBackupScheduleChange(expected_revision=saved.revision, enabled=True),
    )
    assert pending.backup_preflight_status == "PENDING" and pending.next_backup_at is None
    assert existing.approval_json["BACKUP_REQUEST"]["worker_id"] == MANAGED_BACKUP_WORKER
    assert existing.approval_json["BACKUP_REQUEST"]["target_id"] == str(target_id)
    uow.work_items.get_group_member.return_value = SimpleNamespace(status="INACTIVE")
    assert not (await service.get_data_protection(scope=scope, resource_id=resource_id)).can_edit_backup
    with pytest.raises(AIOpsApplicationError) as caught:
        await service.save_data_protection_backup(
            scope=scope, resource_id=resource_id, request=ProtectionBackupSave(expected_revision=saved.revision, settings={
                "backup_execution": {"tool": "RMAN_REMOTE", "oracle_home": "/opt/oracle/another-client19"},
            }),
        )
    assert caught.value.status_code == 403
    with pytest.raises(AIOpsApplicationError) as combined:
        await service.save_data_protection(
            scope=scope, resource_id=resource_id,
            request=ProtectionPlanSave(expected_revision=saved.revision,
                                       settings=saved.settings.model_copy(update={"backup_directory": "/another-repo"})),
        )
    assert combined.value.status_code == 403
    assert existing.revision == pending.revision


@pytest.mark.asyncio
@pytest.mark.parametrize(("engine", "db_version"), [
    ("ORACLE", "19c"), ("ORACLE", "26ai"), ("ORACLE", "UNKNOWN"),
    ("POSTGRESQL", "16"), ("POSTGRESQL", "17"), ("POSTGRESQL", "18"),
    ("MYSQL", "5.7"), ("MYSQL", "8.0"), ("MYSQL", "8.4"),
])
async def test_plan_draft_scoped_and_identity_uses_existing_secret_store(engine, db_version):
    resource_id = uuid7()
    scope = SimpleNamespace(domain_id=19, actor_id="owner")
    target = SimpleNamespace(db_type=engine, version_code=db_version, db_role="PRIMARY", status="ENABLED", responsibility_group_id=uuid7())
    rows, secrets = {}, {}

    async def put(*, external_key, credential_kind, values, **kwargs):
        secrets[str(external_key), credential_kind] = values

    async def find(*, external_key, credential_kind, domain_id, **kwargs):
        assert domain_id == scope.domain_id
        return SimpleNamespace(status="ACTIVE") if (external_key, credential_kind) in secrets else None

    async def get(*, resource_id, domain_id, **kwargs):
        assert domain_id == scope.domain_id
        return rows.get(resource_id)

    async def add(row):
        rows[row.resource_id] = row
        return row

    workers, directory, clock = _backup_worker_directory(TOOLS[engine], TOOLS[engine])
    west, east = workers
    uow = SimpleNamespace(
        work_items=_backup_responsibility(),
        protection_plans=SimpleNamespace(get=get, add=add, backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[]),
                                         list_backup_workers=directory),
        runs=clock,
        managed_credentials=SimpleNamespace(find=find), commit=AsyncMock(),
    )

    @asynccontextmanager
    async def uow_factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = uow_factory
    service._managed_credentials = SimpleNamespace(put=AsyncMock(side_effect=put))
    service._get_database_resource_and_target = AsyncMock(return_value=(object(), target))
    initial = await service.get_data_protection(scope=scope, resource_id=resource_id)
    assert initial.status == "NOT_ENROLLED"
    expected_remote = {
        ("POSTGRESQL", "16"): "PG_BASEBACKUP",
        ("POSTGRESQL", "17"): "PG_BASEBACKUP",
        ("POSTGRESQL", "18"): "PG_BASEBACKUP",
        ("MYSQL", "5.7"): "MYSQLDUMP",
        ("MYSQL", "8.4"): "MYSQLDUMP",
    }.get((engine, db_version))
    assert initial.available_network_backup_tool == expected_remote
    assert initial.settings.tool == (expected_remote or TOOLS[engine])
    settings = ProtectionPlanSettings(
        tool=TOOLS[engine],
        storage_key="warehouse" if engine == "POSTGRESQL" else None,
        backup_directory=None if engine == "POSTGRESQL" else "/srv/backup",
        backup_schedule={"cron": "0 2 * * *", "timezone": "Asia/Shanghai"},
    )
    request = ProtectionPlanSave(expected_revision=0, settings=settings,
                                 backup_identity={"username": "owner", "password": "sensitive-password"})
    saved = await service.save_data_protection(scope=scope, resource_id=resource_id, request=request)
    assert saved.status == "DRAFT" and saved.revision == 1
    assert saved.has_backup_identity and not saved.has_restore_identity
    assert "sensitive-password" not in saved.model_dump_json()
    assert "sensitive-password" not in str(rows[resource_id].settings_json)
    assert {row.status for row in saved.readiness} == {"MISSING", "UNVERIFIED"}
    service._get_database_resource_and_target.assert_awaited_with(
        uow=uow, scope=scope, resource_id=resource_id, lock=True,
    )
    with pytest.raises(AIOpsApplicationError):
        await service.save_data_protection(scope=scope, resource_id=resource_id, request=request)
    assert service._managed_credentials.put.await_count == 1
    uow.commit.assert_awaited_once()
    change = ProtectionBackupScheduleChange(expected_revision=saved.revision, enabled=True)
    preset = backup_template(settings.tool, db_version)
    assert saved.db_version == db_version
    if preset is None:
        assert saved.backup_template_key is None and saved.backup_template_version is None
        with pytest.raises(AIOpsApplicationError, match="数据库版本没有内置备份预设"):
            await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=change)
        assert rows[resource_id].next_backup_at is None
        return
    with pytest.raises(AIOpsApplicationError, match="选择执行位置并保存源库信息"):
        await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=change)
    assert rows[resource_id].next_backup_at is None
    target.target_id = uuid7()
    source_fields = {
        "ORACLE": {"oracle_sid": "TEST", "dbid": 12345, "db_unique_name": "TEST"},
        "POSTGRESQL": {"data_directory": "/data/pg", "socket_directory": "/run/pg", "system_identifier": "12345"},
        "MYSQL": {"data_directory": "/data/mysql", "socket": "/run/mysql.sock", "server_uuid": str(uuid7())},
    }
    execution = {"tool": settings.tool, "worker_id": str(west.worker_id), **source_fields[engine]}
    backup_settings = {**settings.model_dump(include=set(ProtectionBackupSettings.model_fields)),
                       "backup_execution": execution}
    with pytest.raises(AIOpsApplicationError, match="执行位置未注册"):
        await service.save_data_protection_backup(
            scope=scope, resource_id=resource_id, request=ProtectionBackupSave(expected_revision=1, settings={
                **backup_settings, "backup_execution": {**execution, "worker_id": str(uuid7())},
            }),
        )
    saved = await service.save_data_protection_backup(
        scope=scope, resource_id=resource_id, request=ProtectionBackupSave(expected_revision=1, settings=backup_settings),
    )
    assert rows[resource_id].settings_json["backup_execution"] == saved.settings.backup_execution.model_dump(mode="json")
    assert "target_id" not in rows[resource_id].settings_json["backup_execution"]
    change = ProtectionBackupScheduleChange(expected_revision=saved.revision, enabled=True)
    service._protection_backend = SimpleNamespace(preflight=AsyncMock())
    if engine == "ORACLE":
        target.oracle_container_scope = "PDB"
        with pytest.raises(AIOpsApplicationError, match="重新保存备份计划"):
            await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=change)
        service._protection_backend.preflight.assert_not_awaited()
        assert rows[resource_id].next_backup_at is None
        target.oracle_container_scope = "CDB_ROOT"
    west.lease_until = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(AIOpsApplicationError, match="不在线"):
        await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=change)
    assert rows[resource_id].next_backup_at is None
    west.lease_until = datetime.now(UTC) + timedelta(minutes=5)
    pending = await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=change)
    assert pending.backup_preflight_status == "PENDING" and pending.status == "DRAFT"
    assert rows[resource_id].next_backup_at is None
    assert pending.backup_template_key == preset.key and pending.backup_template_version == preset.revision
    assert pending.backup_tool_requirement == preset.tool_requirement
    queued = rows[resource_id].approval_json["BACKUP_REQUEST"]
    assert queued["worker_id"] == str(west.worker_id) and queued["db_version"] == db_version
    assert queued["target_id"] == str(target.target_id)
    service._protection_backend.preflight.assert_not_awaited()
    queued["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    expired = await service.get_data_protection(scope=scope, resource_id=resource_id)
    assert expired.backup_preflight_status == "REJECTED" and "Worker 是否在线" in expired.backup_preflight_message
    retried = await service.change_data_protection_backup_schedule(scope=scope, resource_id=resource_id, request=change)
    assert retried.backup_preflight_status == "PENDING" and retried.backup_preflight_message is None
    assert rows[resource_id].approval_json["BACKUP_REQUEST"]["id"] != queued["id"]
    relocated = await service.save_data_protection_backup(
        scope=scope, resource_id=resource_id,
        request=ProtectionBackupSave(expected_revision=saved.revision, settings={
            **backup_settings, "backup_execution": {**execution, "worker_id": str(east.worker_id)},
        }),
    )
    assert relocated.backup_preflight_status is None and rows[resource_id].approval_json is None
    disabled = await service.change_data_protection_backup_schedule(
        scope=scope, resource_id=resource_id,
        request=ProtectionBackupScheduleChange(expected_revision=relocated.revision, enabled=False),
    )
    assert disabled.next_backup_at is None and disabled.status == "DRAFT"
    assert disabled.backup_preflight_status is None and rows[resource_id].approval_json is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("container", "requested", "effective"), [
    ("PDB", None, "PDB"), ("PDB", "PDB", "PDB"), ("PDB", "DATABASE", "DATABASE"),
    ("CDB_ROOT", None, None), ("NON_CDB", None, None), ("CDB_ROOT", "PDB", "invalid"),
    ("NON_CDB", "PDB", "invalid"), (None, "DATABASE", "invalid"),
])
async def test_oracle_backup_scope_uses_bound_resource(container, requested, effective):
    resource_id = uuid7()
    scope = SimpleNamespace(domain_id=19, actor_id="owner")
    target = SimpleNamespace(db_type="ORACLE" if container else "MYSQL", version_code="19c",
                             db_role="PRIMARY", status="ENABLED", oracle_container_scope=container,
                             oracle_pdb_name="ORDERS" if container == "PDB" else None, responsibility_group_id=uuid7())
    at = datetime(2027, 1, 1, tzinfo=UTC)
    plan = SimpleNamespace(revision=1, next_backup_at=at, next_drill_at=at,
                           settings_json={"tool": TOOLS[target.db_type], "backup_directory": "/backup"},
                           approval_json={"BACKUP": {"id": "backup"}, "DRILL": {"id": "drill"}})
    uow = SimpleNamespace(
        work_items=_backup_responsibility(),
        protection_plans=SimpleNamespace(get=AsyncMock(return_value=plan), backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[]),
                                         list_backup_workers=AsyncMock(return_value=[])),
        managed_credentials=SimpleNamespace(find=AsyncMock(return_value=SimpleNamespace(status="ACTIVE"))),
        commit=AsyncMock(),
    )

    @asynccontextmanager
    async def uow_factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = uow_factory
    service._get_database_resource_and_target = AsyncMock(return_value=(object(), target))
    service._managed_credentials = SimpleNamespace(read=AsyncMock(side_effect=AssertionError("不读取 SSH 私钥")))
    args = {"scope": scope, "resource_id": resource_id}
    schedule = {"timezone": "UTC", "cron": "0 1 * * *"}
    request = ProtectionBackupSave(expected_revision=1, settings={
        "backup_directory": "/backup", "oracle_backup_scope": requested, "backup_schedule": schedule,
    })
    if effective == "invalid":
        with pytest.raises(AIOpsApplicationError, match="仅绑定 PDB"):
            await service.save_data_protection_backup(**args, request=request)
        uow.commit.assert_not_awaited()
        return
    if effective == "PDB":
        with pytest.raises(AIOpsApplicationError, match="只支持全量"):
            await service.save_data_protection_backup(**args, request=ProtectionBackupSave(expected_revision=1, settings={
                **request.settings.model_dump(), "backup_incremental_schedule": {**schedule, "cron": "0 2 * * *"},
            }))
    saved = await service.save_data_protection_backup(**args, request=request)
    assert saved.oracle_container_scope == container and saved.oracle_pdb_name == target.oracle_pdb_name
    assert saved.settings.oracle_backup_scope == effective and saved.next_backup_at is None
    assert saved.next_drill_at == (None if effective else at)
    assert plan.settings_json["oracle_backup_scope"] == effective


def test_backup_save_rejects_drill_fields():
    with pytest.raises(ValidationError, match="drill_schedule"):
        ProtectionBackupSave(expected_revision=1, settings={"drill_schedule": None})
    with pytest.raises(ValidationError, match="restore_identity"):
        ProtectionBackupSave(expected_revision=1, settings={}, restore_identity=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("drill_state", ["active", "pending"])
async def test_backup_save_invalidates_only_affected_operations(drill_state):
    resource_id = uuid7()
    scope = SimpleNamespace(domain_id=19, actor_id="owner")
    target = SimpleNamespace(db_type="POSTGRESQL", version_code="17", db_role="PRIMARY", responsibility_group_id=uuid7())
    settings = ProtectionPlanSettings(
        tool="PGBACKREST", storage_key="warehouse", drill_destination_key="isolated",
        drill_schedule={"cron": "0 9 * * 1", "timezone": "UTC"},
        timeout_seconds=3600, schedule_window_seconds=600,
    )
    at = datetime(2027, 1, 1, tzinfo=UTC)
    key = "DRILL" if drill_state == "active" else "DRILL_REQUEST"
    drill_approval = {"id": "drill", "status": "PENDING"}
    plan = SimpleNamespace(
        revision=1, next_backup_at=at, next_drill_at=at if drill_state == "active" else None,
        settings_json=settings.model_dump(mode="json"),
        approval_json={"BACKUP": {"id": "backup"}, key: drill_approval},
    )
    workers, directory, clock = _backup_worker_directory("PGBACKREST")
    uow = SimpleNamespace(
        work_items=_backup_responsibility(),
        protection_plans=SimpleNamespace(get=AsyncMock(return_value=plan), backup_sets=AsyncMock(return_value=[]), history=AsyncMock(return_value=[]),
                                         list_backup_workers=directory),
        runs=clock,
        managed_credentials=SimpleNamespace(find=AsyncMock(return_value=SimpleNamespace(status="ACTIVE"))),
        commit=AsyncMock(),
    )

    @asynccontextmanager
    async def uow_factory():
        yield uow

    service = DataProtectionConfigurationMixin()
    service._uow_factory = uow_factory
    service._managed_credentials = SimpleNamespace(put=AsyncMock())
    service._get_database_resource_and_target = AsyncMock(return_value=(object(), target))
    backup = ProtectionBackupSave(
        expected_revision=1, backup_identity={"username": "backup", "password": "test-secret"},
        settings={"storage_key": "warehouse", "backup_timeout_seconds": 7200,
                  "backup_execution": {"tool": "PGBACKREST", "worker_id": str(workers[0].worker_id), "data_directory": "/data/pg",
                                       "socket_directory": "/run/pg", "system_identifier": "12345"},
                  "backup_schedule_window_seconds": 900, "backup_schedule": {"cron": "0 2 * * *", "timezone": "UTC"}},
    )
    saved = await service.save_data_protection_backup(scope=scope, resource_id=resource_id, request=backup)
    assert saved.revision == 2 and saved.next_backup_at is None
    assert plan.approval_json == {key: drill_approval}
    assert saved.next_drill_at == (at if drill_state == "active" else None)
    assert saved.settings.drill_schedule == settings.drill_schedule
    assert saved.settings.drill_destination_key == "isolated"
    assert saved.settings.effective_backup_timeout == 7200 and saved.settings.timeout_seconds == 3600
    assert saved.settings.effective_backup_window == 900 and saved.settings.schedule_window_seconds == 600
    assert "test-secret" not in saved.model_dump_json()
    assert {call.kwargs["operation"] for call in uow.protection_plans.history.await_args_list} == {"BACKUP", "DRILL"}
    service._managed_credentials.put.assert_awaited_once()
    assert service._managed_credentials.put.await_args.kwargs["credential_kind"] == "protection_backup"
    with pytest.raises(AIOpsApplicationError, match="保护配置已变化"):
        await service.save_data_protection_backup(scope=scope, resource_id=resource_id, request=backup)
    service._managed_credentials.put.assert_awaited_once()

    moved = await service.save_data_protection_backup(scope=scope, resource_id=resource_id, request=ProtectionBackupSave(
        expected_revision=saved.revision, settings=backup.settings.model_copy(update={"storage_key": "new-warehouse"}),
    ))
    assert moved.next_drill_at is None and moved.drill_preflight_status is None and plan.approval_json is None
    assert moved.settings.drill_schedule == settings.drill_schedule

    approval = {"BACKUP": {"id": "new-backup"}}
    plan.approval_json = approval
    plan.next_backup_at = at
    saved = await service.save_data_protection(scope=scope, resource_id=resource_id, request=ProtectionPlanSave(
        expected_revision=moved.revision, settings=moved.settings.model_copy(update={"drill_destination_key": "new-isolated"}),
    ))
    assert saved.next_backup_at == at and plan.approval_json == approval


T0 = datetime(2026, 11, 18, 2, 0, tzinfo=UTC)
DESTINATION = DrillDestination("drill", "drill-instance", "/srv/drill/data")
ARTIFACT = BackupArtifact("repository", "backup-1", T0 - timedelta(hours=1), True)
REQUEST = DrillRequest("RMAN", DESTINATION, "repository", ARTIFACT, T0)
FACTS = DrillPreflight(DESTINATION, True, True, True, True, True, True, True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", [
    "dedicated_drill_environment", "no_production_overlap", "isolated_from_production", "empty_and_idle",
    "permissions_verified", "tool_compatible", "capacity_verified", "backup_readable",
])
async def test_every_unverified_destination_condition_blocks_write(condition):
    runner = SimpleNamespace(probe_drill=AsyncMock(return_value=replace(FACTS, **{condition: False})),
                             restore_and_verify=AsyncMock())
    with pytest.raises(DrillRejected):
        await execute_isolated_drill(REQUEST, runner)
    runner.restore_and_verify.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_destination_or_backup_not_available_at_t0_never_writes():
    runner = SimpleNamespace(probe_drill=AsyncMock(return_value=replace(
        FACTS, destination=replace(DESTINATION, instance_identity="other"),
    )), restore_and_verify=AsyncMock())
    with pytest.raises(DrillRejected):
        await execute_isolated_drill(REQUEST, runner)
    runner.probe_drill.reset_mock()
    with pytest.raises(DrillRejected):
        await execute_isolated_drill(replace(REQUEST, backup=replace(ARTIFACT, available_at=T0 + timedelta(seconds=1))), runner)
    runner.probe_drill.assert_not_awaited()
    runner.restore_and_verify.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", list(TOOLS.values()))
async def test_verified_empty_drill_calls_only_approved_restore_port(tool):
    request = replace(REQUEST, tool=tool)
    verified = DrillVerification(True, T0 + timedelta(minutes=15), "coordinate", T0 - timedelta(minutes=3))
    runner = SimpleNamespace(probe_drill=AsyncMock(return_value=FACTS),
                             restore_and_verify=AsyncMock(return_value=verified))
    assert await execute_isolated_drill(request, runner) == verified
    runner.probe_drill.assert_awaited_once_with(request)
    runner.restore_and_verify.assert_awaited_once_with(request)


def test_metrics_exceed_target_even_if_restore_passes_and_uncertainty_is_explicit():
    options = dict(simulated_failure_at=T0, verified_at=T0 + timedelta(minutes=47),
                   recovery_coordinate="SCN", recovered_at_latest=T0 - timedelta(minutes=18),
                   recovered_at_earliest=T0 - timedelta(minutes=18),
                   target_rto=1800, target_rpo=300, database_verified=True, latest_recovery_scenario=True)
    rto, rpo = evaluate_protection_metrics(**options)
    assert rto.verdict == "OVER_TARGET" and rto.gap_max_seconds == 17 * 60
    assert rpo.verdict == "OVER_TARGET" and rpo.gap_max_seconds == 13 * 60
    assert evaluate_protection_metrics(**(options | {"target_rto": 2820}))[0].verdict == "PASS"
    assert evaluate_protection_metrics(**(options | {"recovery_coordinate": None}))[1].verdict == "NOT_MEASURED"
    assert evaluate_protection_metrics(**(options | {"database_verified": False}))[0].verdict == "NOT_MEASURED"
    assert evaluate_protection_metrics(**(options | {"latest_recovery_scenario": False}))[1].verdict == "NOT_COMPARABLE"
    interval = evaluate_protection_metrics(**(options | {"recovered_at_latest": T0 - timedelta(minutes=1)}))[1]
    assert interval.verdict == "INCONCLUSIVE" and (interval.measured_min_seconds, interval.measured_max_seconds) == (60, 1080)
