"""OIDC 绑定与会话记录的仓储。"""

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from main_api.entities.oidc import OidcIdentityEntity, OidcSessionEntity


class OidcRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def get_identity(self, issuer: str, subject: str) -> OidcIdentityEntity | None:
        return await self._session.get(OidcIdentityEntity, (issuer, subject))

    async def add_identity(self, identity: OidcIdentityEntity) -> None:
        self._session.add(identity)
        await self._session.flush()

    async def remove_identity(self, *, issuer: str, subject: str, user_id: str) -> bool:
        result = await self._session.execute(delete(OidcIdentityEntity).where(
            OidcIdentityEntity.issuer == issuer, OidcIdentityEntity.subject == subject,
            OidcIdentityEntity.user_id == user_id,
        ))
        return result.rowcount == 1

    async def add_session(self, session: OidcSessionEntity) -> None:
        self._session.add(session)

    async def lock_session(self, session_id: str) -> OidcSessionEntity | None:
        return await self._session.scalar(select(OidcSessionEntity).where(
            OidcSessionEntity.session_id == session_id,
        ).with_for_update())

    async def active_deadline(self, *, session_id: str, issuer: str, user_id: str, now: int) -> int | None:
        value = await self._session.scalar(select(OidcSessionEntity.expires_at).join(
            OidcIdentityEntity,
        ).where(
            OidcSessionEntity.session_id == session_id,
            OidcSessionEntity.phase == "ACTIVE",
            OidcSessionEntity.issuer == issuer,
            OidcIdentityEntity.user_id == user_id,
            OidcSessionEntity.expires_at > now,
        ))
        return int(value) if value is not None else None

    async def remove_session(self, session: OidcSessionEntity) -> None:
        await self._session.delete(session)

    async def prune_expired(self, *, now: int) -> None:
        """每次启动登录仅清理少量过期记录，不引入额外后台进程。"""
        expired = select(OidcSessionEntity.session_id).where(
            OidcSessionEntity.expires_at <= now,
        ).order_by(OidcSessionEntity.expires_at).limit(100)
        await self._session.execute(delete(OidcSessionEntity).where(
            OidcSessionEntity.session_id.in_(expired),
            OidcSessionEntity.expires_at <= now,
        ).execution_options(synchronize_session=False))
