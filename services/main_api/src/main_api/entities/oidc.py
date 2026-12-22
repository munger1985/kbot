"""外部身份绑定及一次登录事务的持久化模型。"""

from sqlalchemy import ForeignKey, ForeignKeyConstraint, Index, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column

from platform_core.persistence.orm import BaseEntity


class OidcIdentityEntity(BaseEntity):
    __tablename__ = "KBOT_OIDC_IDENTITY"
    __table_args__ = (Index("IX_OIDC_IDENTITY_USER", "user_id"),)

    issuer: Mapped[str] = mapped_column(String(512), primary_key=True)
    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(256), ForeignKey("KBOT_PLATFORM_USER.user_id", name="FK_OIDC_IDENTITY_USER", ondelete="CASCADE"),
        nullable=False,
    )


class OidcSessionEntity(BaseEntity):
    __tablename__ = "KBOT_OIDC_SESSION"
    __table_args__ = (
        ForeignKeyConstraint(
            ["issuer", "subject"], ["KBOT_OIDC_IDENTITY.issuer", "KBOT_OIDC_IDENTITY.subject"],
            name="FK_OIDC_SESSION_IDENTITY", ondelete="CASCADE",
        ),
        Index("IX_OIDC_SESSION_IDENTITY", "issuer", "subject"),
        Index("IX_OIDC_SESSION_EXPIRES", "expires_at"),
    )

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    phase: Mapped[str] = mapped_column(String(16), nullable=False)
    expires_at: Mapped[int] = mapped_column(Numeric(19, 0), nullable=False)
    state: Mapped[str | None] = mapped_column(String(64))
    nonce: Mapped[str | None] = mapped_column(String(64))
    verifier: Mapped[str | None] = mapped_column(String(64))
    issuer: Mapped[str | None] = mapped_column(String(512))
    subject: Mapped[str | None] = mapped_column(String(255))


__all__ = ["OidcIdentityEntity", "OidcSessionEntity"]
