"""按已登记资源装配本机备份和独立主机演练。"""

import asyncio
from contextlib import asynccontextmanager

from loguru import logger

from aiops_agent.adapters.database_backup import DatabaseBackupBackend
from aiops_agent.adapters.local_drill import LocalDrillBackend, machine_id
from aiops_agent.application.backup_workers import (
    HEARTBEAT_SECONDS, acquire_backup_worker, registration_digest, update_backup_worker,
)
from aiops_agent.workers.data_protection import DataProtectionWorker


@asynccontextmanager
async def local_protection_worker(app, runtime, backend, *, interval_seconds):
    """在同一 Worker 入口只运行数据保护循环，不装配普通任务。"""
    component = DataProtectionWorker(
        uow_factory=runtime.uow_factory, backend=backend, interval_seconds=interval_seconds,
        operations=("BACKUP",) if isinstance(backend, DatabaseBackupBackend) else ("DRILL", "REPORT"),
    )
    await runtime.start()
    task = asyncio.create_task(component.run_forever(), name="aiops-data-protection")
    heartbeat = None
    if isinstance(backend, DatabaseBackupBackend):
        async def renew():
            while True:
                await asyncio.sleep(HEARTBEAT_SECONDS)
                try:
                    alive = await update_backup_worker(uow_factory=runtime.uow_factory, lease=backend.lease)
                except Exception as exc:
                    logger.warning("备份 Worker 心跳更新失败：{}", type(exc).__name__)
                    alive = False
                if not alive:
                    task.cancel()
                    return

        heartbeat = asyncio.create_task(renew(), name="aiops-backup-worker-heartbeat")

    async def ready_check():
        checks = await runtime.check_database_connection()
        checks["component:data-protection"] = "failed" if task.done() or (heartbeat and heartbeat.done()) else "ok"
        return checks

    app.state.ready_check = ready_check
    try:
        yield
    finally:
        component.stop()
        await asyncio.gather(task, return_exceptions=True)
        try:
            if heartbeat is not None:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                try:
                    await update_backup_worker(uow_factory=runtime.uow_factory, lease=backend.lease, release=True)
                except Exception as exc:
                    logger.warning("备份 Worker 无法主动释放租约，将等待到期：{}", type(exc).__name__)
        finally:
            await runtime.close()


async def local_protection_backend(*, settings, uow_factory, credentials):
    worker = settings.worker
    registered = getattr(settings, "local_drills", {})
    local_id = machine_id() if registered else None
    drills = {key: binding for key, binding in registered.items() if binding.machine_id == local_id}
    if worker.protection_backup_only:
        if drills:
            raise ValueError("源端备份和隔离演练不能登记到同一 Worker")
        environment = settings.native_backup
        tools = tuple(tool for tool, env in (
            ("RMAN", environment.oracle), ("PGBACKREST", environment.postgresql), ("XTRABACKUP", environment.mysql),
        ) if env)
        if not tools:
            raise ValueError("专用备份 Worker 缺少原生备份工具配置")
        lease = await acquire_backup_worker(uow_factory=uow_factory, digest=registration_digest(), tools=tools)
        return DatabaseBackupBackend(
            lease=lease, environment=environment, uow_factory=uow_factory, credentials=credentials,
        )
    if drills:
        return LocalDrillBackend(bindings=drills, uow_factory=uow_factory, credentials=credentials)
    return None
