"""授权注册、自动 Worker ID、持久心跳与能力目录。"""

from dataclasses import dataclass, field
from datetime import timedelta
from hashlib import sha256
from os import getenv
from re import fullmatch
from uuid import UUID

from aiops_agent.entities.data_protection import BackupWorkerEntity
from platform_core.identity import uuid7


REGISTRATION_ENV = "KBOT_AIOPS_BACKUP_WORKER_TOKEN"
HEARTBEAT_SECONDS = 20
LEASE = timedelta(seconds=75)


def registration_digest() -> str:
    token = getenv(REGISTRATION_ENV, "")
    if not fullmatch(r"[a-f0-9]{64}", token):
        raise ValueError(f"{REGISTRATION_ENV} 需通过 Secret 注入 32 字节随机值（64 位十六进制）")
    return sha256(token.encode("ascii")).hexdigest()


def live(row, now) -> bool:
    return bool(row.session_id and row.lease_until and row.lease_until > now)


def _scope(row) -> dict:
    return {"domain_id": row.domain_id}


async def enroll_backup_worker(*, uow_factory, scope: dict, display_name: str, digest: str) -> UUID:
    display_name = display_name.strip()
    if not 1 <= len(display_name) <= 128:
        raise ValueError("执行位置名称须为 1 至 128 个字符")
    async with uow_factory() as uow:
        existing = await uow.protection_plans.get_worker_registration(digest, lock=True)
        if existing:
            if _scope(existing) != scope:
                raise ValueError("注册密钥已绑定到其他资源域")
            return existing.worker_id
        worker_id = uuid7()
        await uow.protection_plans.add_worker_registration(BackupWorkerEntity(
            registration_digest=digest, worker_id=worker_id, **scope, display_name=display_name, tools_json=[],
        ))
        await uow.commit()
        return worker_id


@dataclass(frozen=True)
class BackupWorkerLease:
    worker_id: UUID
    session_id: UUID
    scope: dict
    digest: str = field(repr=False)


async def acquire_backup_worker(*, uow_factory, digest: str, tools: tuple[str, ...]) -> BackupWorkerLease:
    async with uow_factory() as uow:
        row = await uow.protection_plans.get_worker_registration(digest, lock=True)
        if row is None:
            raise ValueError("备份 Worker 尚未完成授权注册")
        now = await uow.runs.database_now()
        if live(row, now):
            raise ValueError("此备份 Worker 已在线，请停止原进程或等待租约到期")
        session_id = uuid7()
        row.session_id, row.lease_until, row.tools_json = session_id, now + LEASE, list(tools)
        lease = BackupWorkerLease(row.worker_id, session_id, _scope(row), digest)
        await uow.commit()
        return lease


async def update_backup_worker(*, uow_factory, lease: BackupWorkerLease, release: bool = False) -> bool:
    async with uow_factory() as uow:
        row = await uow.protection_plans.get_worker_registration(lease.digest, lock=True)
        if not row or row.worker_id != lease.worker_id or row.session_id != lease.session_id:
            return False
        now = await uow.runs.database_now()
        if release:
            row.lease_until, row.session_id = None, None
        elif not live(row, now):
            return False
        else:
            row.lease_until = now + LEASE
        await uow.commit()
        return True


async def compatible_worker(uow, *, scope: dict, worker_id: str, tool: str, require_online=False) -> bool:
    try:
        identity = UUID(worker_id)
    except ValueError:
        return False
    if identity.version != 7 or str(identity) != worker_id:
        return False
    workers = await uow.protection_plans.list_backup_workers(**scope, worker_id=identity)
    now = await uow.runs.database_now() if require_online and workers else None
    return any(tool in row.tools_json and (now is None or live(row, now)) for row in workers)


async def assert_worker_lease(uow, *, lease: BackupWorkerLease):
    row = await uow.protection_plans.get_worker_registration(lease.digest)
    if not row or row.worker_id != lease.worker_id or row.session_id != lease.session_id:
        return False
    return live(row, await uow.runs.database_now())
