"""对接既有 Keycloak 的 OIDC Discovery、授权码交换和身份校验。"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import secrets
import time
from dataclasses import dataclass
from urllib.parse import urlencode

import aiohttp
from jose import jwt
from jose.exceptions import JOSEError

from main_api.application.user_auth import UserAuthenticationError
from main_api.config import KeycloakOidcConfig, oidc_https_url


def _origin(url: str) -> tuple[str | None, int]:
    parts = oidc_https_url(url)
    return parts.hostname, parts.port or 443


def _provider_unavailable() -> UserAuthenticationError:
    return UserAuthenticationError("OIDC_PROVIDER_UNAVAILABLE", "企业身份服务暂不可用，请稍后重试", status_code=503)


def _invalid_identity() -> UserAuthenticationError:
    return UserAuthenticationError("OIDC_IDENTITY_INVALID", "无法验证企业登录，请从门户重试")


@dataclass(frozen=True)
class _Discovery:
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str


class KeycloakOidcClient:
    """仅使用配置 Realm 的 HTTPS 端点，不跨主机跳转传递客户端密钥。"""

    def __init__(self, *, config: KeycloakOidcConfig, client_secret: str, http: aiohttp.ClientSession):
        self._config = config
        self._secret = client_secret
        self._http = http
        self._discovery: tuple[_Discovery, float] | None = None
        self._keys: tuple[str, list, float] | None = None

    @property
    def issuer(self) -> str:
        return self._config.issuer

    async def authorization_url(self, *, state: str, nonce: str, verifier: str) -> str:
        metadata = await self._metadata()
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode().rstrip("=")
        return metadata.authorization_endpoint + "?" + urlencode({
            "response_type": "code", "response_mode": "query", "client_id": self._config.client_id,
            "redirect_uri": self._config.redirect_uri, "scope": "openid",
            "state": state, "nonce": nonce, "code_challenge": challenge, "code_challenge_method": "S256",
        })

    async def identify(self, *, code: str, verifier: str, nonce: str) -> str:
        metadata = await self._metadata()
        payload = await self._json("POST", metadata.token_endpoint, data={
            "grant_type": "authorization_code", "code": code, "code_verifier": verifier,
            "redirect_uri": self._config.redirect_uri, "client_id": self._config.client_id,
            "client_secret": self._secret,
        })
        token = payload.get("id_token")
        if not isinstance(token, str) or not 1 <= len(token) <= 32768:
            raise _invalid_identity()
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if header.get("alg") != "RS256" or not isinstance(kid, str) or not kid:
                raise _invalid_identity()
            keys = await self._jwks(metadata.jwks_uri)
            key = self._signing_key(keys, kid)
            if key is None:
                key = self._signing_key(await self._jwks(metadata.jwks_uri, force=True), kid)
            if key is None:
                raise _invalid_identity()
            claims = jwt.decode(
                token, key, algorithms=["RS256"], issuer=self.issuer, audience=self._config.client_id,
                options={"require_exp": True, "require_iat": True, "require_aud": True,
                         "require_iss": True, "require_sub": True, "leeway": 30, "verify_at_hash": False},
            )
            token_nonce, subject, issued = claims.get("nonce"), claims.get("sub"), claims.get("iat")
            audience = claims["aud"]
            authorized_party = claims.get("azp")
            if (not isinstance(token_nonce, str) or not token_nonce.isascii()
                    or not secrets.compare_digest(token_nonce, nonce)
                    or not isinstance(subject, str) or not 1 <= len(subject) <= 255 or not subject.isascii()
                    or type(issued) is not int or issued > time.time() + 30
                    or (isinstance(audience, list) and len(audience) > 1 and authorized_party is None)
                    or (authorized_party is not None and authorized_party != self._config.client_id)):
                raise _invalid_identity()
            return subject
        except UserAuthenticationError:
            raise
        except (JOSEError, ValueError, TypeError, KeyError):
            raise _invalid_identity() from None

    @staticmethod
    def _signing_key(keys: list, kid: str) -> dict | None:
        matches = [key for key in keys if isinstance(key, dict) and key.get("kid") == kid
                   and key.get("kty") == "RSA" and key.get("alg", "RS256") == "RS256"
                   and key.get("use", "sig") == "sig"]
        return matches[0] if len(matches) == 1 else None

    async def _metadata(self) -> _Discovery:
        if self._discovery and self._discovery[1] > time.monotonic():
            return self._discovery[0]
        payload = await self._json("GET", self.issuer + "/.well-known/openid-configuration")
        try:
            metadata = _Discovery(*(payload[key] for key in ("authorization_endpoint", "token_endpoint", "jwks_uri")))
            if payload["issuer"] != self.issuer or any(
                _origin(endpoint) != _origin(self.issuer) for endpoint in
                (metadata.authorization_endpoint, metadata.token_endpoint, metadata.jwks_uri)
            ):
                raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError):
            raise _provider_unavailable() from None
        self._discovery = (metadata, time.monotonic() + 300)
        return metadata

    async def _jwks(self, uri: str, *, force: bool = False) -> list:
        if not force and self._keys and self._keys[0] == uri and self._keys[2] > time.monotonic():
            return self._keys[1]
        payload = await self._json("GET", uri)
        keys = payload.get("keys")
        if not isinstance(keys, list):
            raise _provider_unavailable()
        self._keys = (uri, keys, time.monotonic() + 300)
        return keys

    async def _json(self, method: str, url: str, *, data: dict | None = None) -> dict:
        try:
            async with self._http.request(
                method, url, data=data, timeout=aiohttp.ClientTimeout(total=8), allow_redirects=False,
            ) as response:
                if method == "POST" and response.status == 400:
                    raise _invalid_identity()
                if response.status != 200:
                    raise _provider_unavailable()
                payload = await response.json()
        except UserAuthenticationError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            raise _provider_unavailable() from None
        if not isinstance(payload, dict):
            raise _provider_unavailable()
        return payload
