"""一次性授权注册命令；由站点管理员为一个 AIOps 资源域执行。"""

import argparse
import asyncio

from aiops_agent.application.backup_workers import enroll_backup_worker, registration_digest
from aiops_agent.config import get_aiops_settings
from aiops_agent.persistence import create_aiops_uow_factory
from platform_core.database.oracle import create_database_runtime


async def _enroll(scope, name, digest):
    database = create_database_runtime(get_aiops_settings())
    try:
        return await enroll_backup_worker(
            uow_factory=create_aiops_uow_factory(database.session_factory), scope=scope, display_name=name, digest=digest,
        )
    finally:
        await database.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="页面显示的执行位置名称")
    parser.add_argument("--domain-id", type=int, required=True)
    args = parser.parse_args()
    scope = {"domain_id": args.domain_id}
    try:
        worker_id = asyncio.run(_enroll(scope, args.name, registration_digest()))
    except ValueError as exc:
        parser.exit(2, f"备份 Worker 注册失败：{exc}\n")
    except Exception as exc:
        parser.exit(1, f"备份 Worker 注册失败：{type(exc).__name__}\n")
    print(f"执行位置已授权：{worker_id}。请通过同一 Secret 启动 Worker，无需复制此 ID。")


if __name__ == "__main__":
    main()
