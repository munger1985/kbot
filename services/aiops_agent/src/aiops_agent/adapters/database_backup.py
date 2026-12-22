"""按已保存的计划分派备份，始终遵守执行位置的工具和目录边界。"""

from pathlib import PurePosixPath

from aiops_agent.adapters.file_local_backup import FileLocalBackupBackend
from aiops_agent.adapters.oracle_local_backup import OracleLocalBackupBackend
from aiops_agent.application.backup_workers import BackupWorkerLease, assert_worker_lease
from aiops_agent.application.data_protection_execution import DrillRejected
from aiops_agent.config import (
    AIOpsOracleLocalBackupConfig, AIOpsPgBackRestConfig, AIOpsXtraBackupConfig,
)
from platform_core.contracts.aiops.data_protection import ProtectionPlanSettings


def _under_root(value: str, root: str) -> bool:
    path, allowed = PurePosixPath(value), PurePosixPath(root)
    return (value == path.as_posix() and root == allowed.as_posix()
            and ".." not in path.parts and ".." not in allowed.parts
            and path.is_relative_to(allowed))


class DatabaseBackupBackend:
    drill_resource_ids = frozenset()

    def __init__(self, *, lease: BackupWorkerLease, environment, uow_factory, credentials):
        self.lease = lease
        self.backup_worker_id = str(lease.worker_id)
        self._environment = environment
        self._uow_factory = uow_factory
        self._credentials = credentials

    async def _adapter(self, scope, resource_id, settings, operation, *, expected_target_id=None):
        execution = settings.backup_execution
        if (operation != "BACKUP" or scope != self.lease.scope or not execution or execution.tool != settings.tool
            or execution.worker_id != self.backup_worker_id):
            raise DrillRejected("此备份不属于当前 Worker", code="BINDING_CHANGED")
        async with self._uow_factory() as uow:
            if not await assert_worker_lease(uow, lease=self.lease):
                raise DrillRejected("备份 Worker 的运行授权已失效", code="BINDING_CHANGED")
            resource = await uow.business_systems.get_resource_scoped(resource_id=resource_id, **scope)
            if not resource or resource.resource_type_key != "DATABASE" or resource.lifecycle_status != "ACTIVE":
                raise DrillRejected("备份源数据库资源不再有效", code="BACKUP_SOURCE_MISMATCH")
            profile = await uow.business_systems.get_database_profile(resource_id)
            if not profile:
                raise DrillRejected("资源没有绑定数据库目标", code="BACKUP_SOURCE_MISMATCH")
            target_id = profile.target_id
            if expected_target_id is not None and str(target_id) != expected_target_id:
                raise DrillRejected("备份源目标已变化", code="BINDING_CHANGED")

        tool = execution.tool
        environment = getattr(self._environment, {"RMAN": "oracle", "PGBACKREST": "postgresql", "XTRABACKUP": "mysql"}[tool])
        if not environment:
            raise DrillRejected("当前 Worker 未配置对应的工具环境", code="BACKUP_TOOL_UNAVAILABLE")
        common = {"target_id": target_id, "worker_id": self.backup_worker_id, "backup_root": environment.backup_root}
        if tool == "RMAN":
            config = AIOpsOracleLocalBackupConfig(
                **common, oracle_home=environment.oracle_home, oracle_sid=execution.oracle_sid,
                dbid=execution.dbid, db_unique_name=execution.db_unique_name, pdb_guid=execution.pdb_guid,
                allow_cdb_backup=execution.allow_cdb_backup and environment.permit_cdb_from_pdb,
            )
            backend = OracleLocalBackupBackend
        else:
            socket = execution.socket_directory if tool == "PGBACKREST" else execution.socket
            if (not _under_root(execution.data_directory, environment.data_root)
                or not _under_root(socket, environment.socket_root)):
                raise DrillRejected("源数据目录或套接字超出 Worker 允许范围", code="BACKUP_SOURCE_UNAVAILABLE")
            common.update(tool=tool, executable=environment.executable, data_directory=execution.data_directory)
            if tool == "PGBACKREST":
                if not settings.storage_key:
                    raise DrillRejected("缺少 pgBackRest stanza", code="BACKUP_PARAMETERS_MISSING")
                config = AIOpsPgBackRestConfig(
                    **common, config_file=environment.config_file, stanza=settings.storage_key,
                    socket_directory=socket, port=execution.port, system_identifier=execution.system_identifier,
                )
            else:
                config = AIOpsXtraBackupConfig(
                    **common, checksum_executable=environment.checksum_executable, socket=socket,
                    server_uuid=execution.server_uuid,
                )
            backend = FileLocalBackupBackend
        return backend(bindings={resource_id: config}, uow_factory=self._uow_factory, credentials=self._credentials)

    async def preflight(self, *, scope, actor_id, resource_id, settings, operation):
        adapter = await self._adapter(scope, resource_id, settings, operation)
        return await adapter.preflight(
            scope=scope, actor_id=actor_id, resource_id=resource_id, settings=settings, operation=operation,
        )

    async def backup(self, work, invocation):
        settings = ProtectionPlanSettings.from_record(work.snapshot["settings"])
        adapter = await self._adapter(
            work.scope, work.resource_id, settings, work.operation,
            expected_target_id=work.snapshot["approval"]["binding"]["target_id"],
        )
        return await adapter.backup(work, invocation)

    async def drill_runner(self, work):
        raise DrillRejected("备份 Worker 不提供演练入口")
