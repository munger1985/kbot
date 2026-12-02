"""门户 OIDC 登录、一次性交接与会话生命周期。"""

from __future__ import annotations

import hashlib
import re
import secrets
import time

from sqlalchemy.exc import IntegrityError

from main_api.application.keycloak_oidc import KeycloakOidcClient
from main_api.application.user_auth import UserAuthenticationError, UserAuthService, UserTokenClaims
from main_api.entities.oidc import OidcIdentityEntity, OidcSessionEntity


LOGIN_TTL_SECONDS = 300
HANDOFF_TTL_SECONDS = 60
_BROWSER_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def _invalid_flow() -> UserAuthenticationError:
    return UserAuthenticationError("OIDC_FLOW_INVALID", "企业登录已失效，请从门户重新进入")


def _browser_session_id(browser_token: str | None) -> str:
    if not browser_token or not _BROWSER_TOKEN.fullmatch(browser_token):
        raise _invalid_flow()
    return hashlib.sha256(browser_token.encode("ascii")).hexdigest()


class OidcLoginService:
    def __init__(
        self, *, uow_factory, provider: KeycloakOidcClient, user_auth: UserAuthService, session_ttl_seconds: int,
    ):
        self._uow_factory = uow_factory
        self._provider = provider
        self._user_auth = user_auth
        self._session_ttl_seconds = session_ttl_seconds

    async def start(self) -> tuple[str, str]:
        browser_token, state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(4))
        url = await self._provider.authorization_url(state=state, nonce=nonce, verifier=verifier)
        now = int(time.time())
        async with self._uow_factory() as uow:
            await uow.oidc.prune_expired(now=now)
            await uow.oidc.add_session(OidcSessionEntity(
                session_id=_browser_session_id(browser_token), state=state, nonce=nonce,
                verifier=verifier, phase="PENDING", expires_at=now + LOGIN_TTL_SECONDS,
            ))
            await uow.commit()
        return url, browser_token

    async def callback(
        self, *, browser_token: str | None, state: str, code: str | None, issuer: str | None,
    ) -> None:
        session_id = _browser_session_id(browser_token)
        if not _BROWSER_TOKEN.fullmatch(state) or (issuer is not None and issuer != self._provider.issuer):
            raise _invalid_flow()
        async with self._uow_factory() as uow:
            row = await uow.oidc.lock_session(session_id)
            if (not self._usable(row, "PENDING") or row.state is None
                    or not secrets.compare_digest(row.state, state) or not row.verifier or not row.nonce):
                raise _invalid_flow()
            verifier, nonce = row.verifier, row.nonce
            row.phase = "EXCHANGING"
            row.state = row.nonce = row.verifier = None
            await uow.commit()

        # 换码期间不占用数据库事务。失败后不得重用同一次登录。
        if not code or len(code) > 4096:
            raise _invalid_flow()
        subject = await self._provider.identify(code=code, verifier=verifier, nonce=nonce)
        async with self._uow_factory() as uow:
            row = await uow.oidc.lock_session(session_id)
            if not self._usable(row, "EXCHANGING"):
                raise _invalid_flow()
            await self._bound_user(uow, self._provider.issuer, subject)
            row.issuer, row.subject = self._provider.issuer, subject
            row.phase, row.expires_at = "READY", int(time.time()) + HANDOFF_TTL_SECONDS
            await uow.commit()

    async def redeem(self, *, browser_token: str | None) -> dict[str, object]:
        session_id = _browser_session_id(browser_token)
        async with self._uow_factory() as uow:
            row = await uow.oidc.lock_session(session_id)
            if not self._usable(row, "READY") or row.issuer != self._provider.issuer or not row.subject:
                raise _invalid_flow()
            user = await self._bound_user(uow, row.issuer, row.subject)
            deadline = int(time.time()) + self._session_ttl_seconds
            result = self._user_auth.issue_oidc_root(
                user_id=user.user_id, display_name=user.display_name, origin=user.account_origin,
                session_id=session_id, expires_at=deadline,
            )
            row.phase, row.expires_at = "ACTIVE", deadline
            await uow.commit()
            return result

    async def logout(self, *, claims: UserTokenClaims) -> None:
        if not claims.oidc_session_id:
            raise UserAuthenticationError("OIDC_SESSION_REQUIRED", "该接口需要企业登录会话", status_code=403)
        async with self._uow_factory() as uow:
            row = await uow.oidc.lock_session(claims.oidc_session_id)
            if row is not None and row.phase == "ACTIVE" and row.issuer == self._provider.issuer:
                await uow.oidc.remove_session(row)
                await uow.commit()

    @staticmethod
    def _usable(row: OidcSessionEntity | None, phase: str) -> bool:
        return row is not None and row.phase == phase and row.expires_at > int(time.time())

    @staticmethod
    async def _bound_user(uow, issuer: str, subject: str):
        identity = await uow.oidc.get_identity(issuer, subject)
        if identity is None:
            raise UserAuthenticationError("OIDC_IDENTITY_UNBOUND", "企业账号尚未绑定 KBot，请联系管理员", status_code=403)
        user = await uow.access.get_user(identity.user_id)
        if user is None or user.status != "ACTIVE":
            raise UserAuthenticationError("USER_DISABLED", "KBot 账号不存在或已停用", status_code=403)
        return user


async def manage_oidc_identity(
    *, uow_factory, issuer: str, subject: str, user_id: str, bind: bool,
) -> None:
    """部署管理员显式绑定或解除绑定，不创建用户也不授予角色。"""
    if not 1 <= len(subject) <= 255 or any(not 33 <= ord(char) <= 126 for char in subject):
        raise ValueError("OIDC Subject 必须是有效的非空 ASCII 标识")
    if not user_id or len(user_id) > 256:
        raise ValueError("KBot 用户标识无效")
    try:
        async with uow_factory() as uow:
            if bind:
                user = await uow.access.get_user(user_id)
                if user is None or user.status != "ACTIVE":
                    raise ValueError("只能绑定已存在且启用的 KBot 用户")
                identity = await uow.oidc.get_identity(issuer, subject)
                if identity is not None:
                    if identity.user_id == user_id:
                        return
                    raise ValueError("该 OIDC 身份已绑定其他 KBot 用户，不能覆盖")
                await uow.oidc.add_identity(OidcIdentityEntity(issuer=issuer, subject=subject, user_id=user_id))
            elif not await uow.oidc.remove_identity(issuer=issuer, subject=subject, user_id=user_id):
                raise ValueError("未找到完全匹配的 OIDC 绑定，未解除绑定")
            await uow.commit()
    except IntegrityError:
        raise ValueError("身份绑定冲突或目标用户已变更，请复核后重试") from None
