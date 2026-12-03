"""门户 OIDC 协议和 KBot 现有本地会话的隔离回归。"""

import base64
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock

import bcrypt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jose import jwt

from main_api.app import create_main_api_app
from main_api.application.keycloak_oidc import KeycloakOidcClient
from main_api.application.oidc import OidcLoginService, manage_oidc_identity
from main_api.application.user_auth import UserAuthenticationError, UserAuthService, UserTokenCodec
from main_api.config import KeycloakOidcConfig, MainApiSettings
from platform_core.config import load_settings
from platform_core.middleware.log_middleware import _safe_url
from starlette.requests import Request


ORIGIN = "https://kbot.example.test"
ISSUER = "https://sso.example.test/realms/company"
AUTH = "/api/v1/auth"
OIDC = f"{AUTH}/oidc"
COOKIE = "__Host-kbot-oidc"


class _OidcRows:
    def __init__(self):
        self.sessions = {}
        self.identities = {}

    async def get_identity(self, issuer, subject):
        return self.identities.get((issuer, subject))

    async def add_identity(self, identity):
        self.identities[identity.issuer, identity.subject] = identity

    async def remove_identity(self, *, issuer, subject, user_id):
        identity = self.identities.get((issuer, subject))
        if identity is None or identity.user_id != user_id:
            return False
        del self.identities[issuer, subject]
        self.sessions = {key: row for key, row in self.sessions.items()
                         if (row.issuer, row.subject) != (issuer, subject)}
        return True

    async def prune_expired(self, *, now):
        self.sessions = {key: row for key, row in self.sessions.items() if row.expires_at > now}

    async def add_session(self, row):
        self.sessions[row.session_id] = row

    async def lock_session(self, session_id):
        return self.sessions.get(session_id)

    async def remove_session(self, row):
        self.sessions.pop(row.session_id)

    async def active_deadline(self, *, session_id, issuer, user_id, now):
        row = self.sessions.get(session_id)
        if row and row.phase == "ACTIVE" and row.issuer == issuer and row.expires_at > now:
            identity = await self.get_identity(row.issuer, row.subject)
            if identity and identity.user_id == user_id:
                return row.expires_at
        return None


class _Uow:
    def __init__(self):
        self.oidc = _OidcRows()
        self.user = SimpleNamespace(
            user_id="person", display_name="本地用户", status="ACTIVE",
            account_origin="APP", owner_app_id="knowledge_retrieval",
        )
        self.domain = SimpleNamespace(domain_id=3, name="研发", status="ACTIVE")
        credential = SimpleNamespace(
            password_hash=bcrypt.hashpw(b"local-pass", bcrypt.gensalt(rounds=4)).decode(),
            password_updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            must_change_password="N",
        )
        app = SimpleNamespace(app_id="knowledge_retrieval", display_name="知识检索", status="ACTIVE")
        self.access = SimpleNamespace(
            get_user=AsyncMock(side_effect=lambda user_id: self.user if user_id == self.user.user_id else None),
            get_user_credential=AsyncMock(return_value=credential),
            get_application=AsyncMock(return_value=app),
            list_applications=AsyncMock(return_value=[app]),
            list_active_app_ids=AsyncMock(return_value=[app.app_id]),
            list_active_domain_ids=AsyncMock(return_value=[3]),
        )
        self.domains = SimpleNamespace(
            get=AsyncMock(side_effect=lambda *, domain_id: self.domain if domain_id == 3 else None),
            list_by_ids=AsyncMock(return_value=[self.domain]),
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def commit(self):
        pass


class PortalOidcFlowTest(TestCase):
    def setUp(self):
        self.uow = _Uow()
        self.uow.oidc.identities[ISSUER, "kc-subject"] = SimpleNamespace(user_id="person")
        codec = UserTokenCodec(secret="t" * 32, issuer="kbot-test", ttl_seconds=3600)
        self.auth = UserAuthService(uow_factory=lambda: self.uow, codec=codec, oidc_issuer=ISSUER)
        self.provider = SimpleNamespace(
            issuer=ISSUER, identify=AsyncMock(return_value="kc-subject"),
            authorization_url=AsyncMock(side_effect=lambda **query: ISSUER + "/auth?" + urlencode(query)),
        )
        self.app = create_main_api_app(domain_validator=AsyncMock(return_value=True), enable_access_log=False)
        self.app.state.user_auth_service = self.auth
        self.app.state.oidc_login_service = OidcLoginService(
            uow_factory=lambda: self.uow, provider=self.provider, user_auth=self.auth, session_ttl_seconds=900,
        )
        self.app.state.oidc_redirect_uri = ORIGIN + OIDC + "/callback"
        self.client = TestClient(self.app, base_url=ORIGIN, follow_redirects=False)
        self.addCleanup(self.client.close)

    def _start(self):
        start = self.client.get(OIDC + "/start")
        self.assertEqual(start.status_code, 303)
        self.assertEqual(start.headers["cache-control"], "no-store")
        cookie = start.headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("Secure", cookie)
        self.assertIn("SameSite=lax", cookie)
        return parse_qs(urlsplit(start.headers["location"]).query)["state"][0]

    def _callback(self, state, *, code="provider-code", issuer=ISSUER):
        return self.client.get(OIDC + "/callback", params={"state": state, "code": code, "iss": issuer})

    def _redeem(self):
        return self.client.post(OIDC + "/session", headers={"Origin": ORIGIN})

    @staticmethod
    def _bearer(session):
        return {"Authorization": f"Bearer {session['access_token']}"}

    def test_portal_and_local_permissions_match_and_only_oidc_logout_revokes_descendants(self):
        state = self._start()
        callback = self._callback(state)
        self.assertEqual(callback.headers["location"], "/ui/oidc-complete.html")
        self.assertNotIn("provider-code", callback.headers["location"])
        self.assertEqual(callback.headers["referrer-policy"], "no-referrer")
        response = self._redeem()
        self.assertEqual(response.status_code, 200, response.text)
        root = response.json()
        self.assertEqual((root["user_id"], root["entry_kind"], root["authentication_source"]), ("person", "WORKSPACE", "OIDC"))
        root_headers = self._bearer(root)
        root_claims = self.auth.verify(root_headers["Authorization"])
        self.assertIsNone(root_claims.password_version)
        entries = self.client.get(AUTH + "/entries", headers=root_headers)
        self.assertEqual(entries.status_code, 200, entries.text)
        self.uow.access.get_user_credential.assert_not_awaited()

        local = self.client.post(AUTH + "/login", json={"user_id": "person", "password": "local-pass"}).json()
        self.assertNotIn("authentication_source", local)
        self.assertEqual(entries.json(), self.client.get(AUTH + "/entries", headers=self._bearer(local)).json())

        unauthorized = self.client.post(AUTH + "/exchange", headers=root_headers, json={"app_id": "knowledge_retrieval", "domain_id": 7})
        self.assertEqual(unauthorized.status_code, 403)
        business = self.client.post(AUTH + "/exchange", headers=root_headers,
                                    json={"app_id": "knowledge_retrieval", "domain_id": 3}).json()
        switched = self.client.post(AUTH + "/switch-domain", headers=self._bearer(business), json={"domain_id": 3})
        self.assertEqual(switched.status_code, 200, switched.text)
        refreshed = self.client.post(AUTH + "/refresh", headers=self._bearer(switched.json()))
        self.assertEqual(refreshed.status_code, 200, refreshed.text)
        for token in (business, switched.json(), refreshed.json()):
            claims = self.auth.verify(self._bearer(token)["Authorization"])
            self.assertEqual(claims.oidc_session_id, root_claims.oidc_session_id)
            self.assertEqual(claims.expires_at, root_claims.expires_at)
        self.assertEqual(self.client.post(OIDC + "/logout", headers=root_headers).status_code, 204)
        self.assertEqual(self.client.get(AUTH + "/entries", headers=root_headers).status_code, 401)
        self.assertEqual(self.client.get(AUTH + "/domains", headers=self._bearer(business)).status_code, 401)
        self.assertEqual(self.client.get(AUTH + "/entries", headers=self._bearer(local)).status_code, 200)

    def test_callback_and_handoff_are_single_use_and_bound_to_browser(self):
        state = self._start()
        second = TestClient(self.app, base_url=ORIGIN, follow_redirects=False)
        self.addCleanup(second.close)
        self.assertTrue(second.get(OIDC + "/callback", params={"state": state, "code": "code"})
                        .headers["location"].endswith("#failed"))
        self.provider.identify.assert_not_awaited()

        self.assertEqual(self._callback(state).headers["location"], "/ui/oidc-complete.html")
        cookie = self.client.cookies.get(COOKIE)
        denied = self.client.post(OIDC + "/session", headers={"Origin": "https://portal.example.test"})
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(self._redeem().status_code, 200)
        replay_headers = {"Cookie": f"{COOKIE}={cookie}"}
        callback_replay = second.get(OIDC + "/callback", params={"state": state, "code": "second"}, headers=replay_headers)
        self.assertTrue(callback_replay.headers["location"].endswith("#failed"))
        handoff_replay = second.post(OIDC + "/session", headers={**replay_headers, "Origin": ORIGIN})
        self.assertEqual(handoff_replay.status_code, 401)
        self.provider.identify.assert_awaited_once()

    def test_unbound_disabled_invalid_state_and_missing_provider_do_not_log_in(self):
        self.uow.oidc.identities.clear()
        self.assertTrue(self._callback(self._start()).headers["location"].endswith("#unbound"))
        self.assertEqual(self._redeem().status_code, 401)
        self.uow.oidc.identities[ISSUER, "kc-subject"] = SimpleNamespace(user_id="person")
        self.uow.user.status = "DISABLED"
        self.assertTrue(self._callback(self._start()).headers["location"].endswith("#disabled"))
        self._start()
        self.assertTrue(self._callback("a" * 43).headers["location"].endswith("#failed"))
        self.provider.identify.reset_mock()
        self.assertTrue(self._callback(self._start(), issuer="https://elsewhere.test").headers["location"].endswith("#failed"))
        self.provider.identify.assert_not_awaited()
        self.app.state.oidc_login_service = None
        self.uow.user.status = "ACTIVE"
        self.assertEqual(self.client.get(OIDC + "/start").status_code, 404)
        self.assertEqual(self.client.post(AUTH + "/login", json={"user_id": "person", "password": "local-pass"}).status_code, 200)

    def test_callback_access_log_drops_query(self):
        self.assertEqual(_safe_url(Request({
            "type": "http", "path": OIDC + "/callback", "headers": [],
            "query_string": b"code=private&state=state",
        })), OIDC + "/callback")

    def test_keycloak_outage_does_not_block_local_login(self):
        self.provider.authorization_url.side_effect = UserAuthenticationError(
            "OIDC_PROVIDER_UNAVAILABLE", "企业身份服务暂不可用", status_code=503,
        )
        self.assertEqual(self.client.get(OIDC + "/start").status_code, 503)
        self.assertEqual(self.client.post(AUTH + "/login", json={"user_id": "person", "password": "local-pass"}).status_code, 200)


class OidcDeploymentConfigTest(TestCase):
    def test_shared_loader_passes_only_oidc_deployment_fields_to_main_api(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kbot.toml"
            path.write_text(
                f'[integrations.keycloak_oidc]\nenabled = true\nissuer = "{ISSUER}"\n'
                f'client_id = "kbot"\nredirect_uri = "{ORIGIN}{OIDC}/callback"\n',
                encoding="utf-8",
            )
            config = load_settings(MainApiSettings, service="main_api", config_file=path).keycloak_oidc
        self.assertTrue(config.enabled)
        self.assertEqual(config.issuer, ISSUER)
        self.assertEqual(config.client_secret_env, "KBOT_KEYCLOAK_CLIENT_SECRET")

    def test_enabled_config_refuses_insecure_or_arbitrary_callback(self):
        for uri in ("http://kbot.example.test" + OIDC + "/callback", ORIGIN + "/other", ORIGIN + OIDC + "/callback?x=1"):
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                KeycloakOidcConfig(enabled=True, issuer=ISSUER, client_id="kbot", redirect_uri=uri)


class BindOidcIdentityTest(IsolatedAsyncioTestCase):
    async def test_only_exact_explicit_binding_and_unbinding(self):
        uow = _Uow()
        binding = dict(uow_factory=lambda: uow, issuer=ISSUER, subject="kc-subject", user_id="person")
        await manage_oidc_identity(**binding, bind=True)
        await manage_oidc_identity(**binding, bind=True)
        uow.user.user_id = "another"
        with self.assertRaisesRegex(ValueError, "不能覆盖"):
            await manage_oidc_identity(**{**binding, "user_id": "another"}, bind=True)
        with self.assertRaisesRegex(ValueError, "完全匹配"):
            await manage_oidc_identity(**{**binding, "user_id": "another"}, bind=False)
        await manage_oidc_identity(**binding, bind=False)
        self.assertIsNone(await uow.oidc.get_identity(ISSUER, "kc-subject"))
        uow.access.get_user_credential.assert_not_awaited()


class _JsonResponse:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def json(self):
        return self.payload


class KeycloakProtocolTest(IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.pem = cls.key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())

    def setUp(self):
        def encoded(value):
            return base64.urlsafe_b64encode(value.to_bytes((value.bit_length() + 7) // 8, "big")).decode().rstrip("=")

        pub = self.key.public_key().public_numbers()
        self.jwk = dict(kty="RSA", alg="RS256", use="sig", kid="kid-1", n=encoded(pub.n), e=encoded(pub.e))
        self.settings = KeycloakOidcConfig(enabled=True, issuer=ISSUER, client_id="kbot", redirect_uri=ORIGIN + OIDC + "/callback")
        self.requests = []
        self.metadata = dict(
            issuer=ISSUER, authorization_endpoint=ISSUER + "/auth", token_endpoint=ISSUER + "/token",
            jwks_uri=ISSUER + "/certs",
        )
        self.claims = dict(iss=ISSUER, sub="kc-subject", aud="kbot", azp="kbot", nonce="nonce",
                           iat=int(time.time()), exp=int(time.time()) + 600)
        self.jwks = {"keys": [self.jwk]}
        self.kid = "kid-1"
        self.client = KeycloakOidcClient(config=self.settings, client_secret="fixture-secret",
                                       http=SimpleNamespace(request=self._request))

    def _request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        if url.endswith("/.well-known/openid-configuration"):
            return _JsonResponse(self.metadata)
        if url.endswith("/certs"):
            return _JsonResponse(self.jwks)
        return _JsonResponse({"id_token": jwt.encode(self.claims, self.pem, algorithm="RS256", headers={"kid": self.kid})})

    async def test_code_pkce_nonce_and_client_binding(self):
        url = await self.client.authorization_url(state="state", nonce="nonce", verifier="verifier")
        params = parse_qs(urlsplit(url).query)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(b"verifier").digest()).decode().rstrip("=")
        self.assertEqual(params["code_challenge"], [challenge])
        self.assertEqual(params["code_challenge_method"], ["S256"])
        self.assertNotIn("client_secret", params)
        self.assertEqual(await self.client.identify(code="code", verifier="verifier", nonce="nonce"), "kc-subject")
        settings = next(options for method, _, options in self.requests if method == "POST")
        self.assertIs(settings["allow_redirects"], False)
        self.assertEqual(settings["data"]["code_verifier"], "verifier")
        self.assertEqual(settings["data"]["redirect_uri"], self.settings.redirect_uri)

    async def test_rejects_wrong_audience_nonce_issuer_azp_expiry_and_signing_key(self):
        original = self.claims.copy()
        for change in (
            {"aud": "portal"}, {"nonce": "wrong"}, {"iss": "https://other.example.test"},
            {"aud": ["kbot", "portal"], "azp": "portal"}, {"exp": 1}, {"iat": int(time.time()) + 600},
        ):
            with self.subTest(change=change):
                self.claims = {**original, **change}
                with self.assertRaises(UserAuthenticationError):
                    await self.client.identify(code="code", verifier="verifier", nonce="nonce")
        self.claims = original
        self.kid = "unknown"
        with self.assertRaises(UserAuthenticationError):
            await self.client.identify(code="code", verifier="verifier", nonce="nonce")

    async def test_discovery_cannot_send_secret_to_another_host(self):
        self.metadata["token_endpoint"] = "https://other.example.test/token"
        with self.assertRaises(UserAuthenticationError):
            await self.client.identify(code="code", verifier="verifier", nonce="nonce")
        self.assertEqual([request[0] for request in self.requests], ["GET"])
