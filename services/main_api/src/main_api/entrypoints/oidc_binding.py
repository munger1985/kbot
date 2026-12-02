"""由部署管理员给现有 KBot 用户绑定或解除现有 Keycloak 身份。"""

import argparse
import asyncio

from main_api.application.oidc import manage_oidc_identity
from main_api.config import get_main_api_settings, oidc_https_url
from main_api.persistence import create_main_api_uow
from platform_core.database.oracle import create_database_runtime


async def _run(args: argparse.Namespace) -> None:
    settings = get_main_api_settings()
    issuer = settings.keycloak_oidc.issuer
    oidc_https_url(issuer)
    if issuer.endswith("/"):
        raise ValueError("OIDC Issuer 不带末尾斜杠")
    runtime = create_database_runtime(settings)
    try:
        await manage_oidc_identity(
            uow_factory=create_main_api_uow(runtime.session_factory),
            issuer=issuer, subject=args.subject, user_id=args.user_id, bind=args.action == "bind",
        )
    finally:
        await runtime.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bind", "unbind"))
    parser.add_argument("--subject", required=True, help="对应 KBot Client 所见的 Keycloak sub")
    parser.add_argument("--user-id", required=True, help="已有 KBot 用户标识")
    args = parser.parse_args()
    try:
        asyncio.run(_run(args))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print("身份绑定操作完成。")


if __name__ == "__main__":
    main()
