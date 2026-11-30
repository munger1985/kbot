"""平台/App 分层用户与授权管理测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from main_api.app import create_main_api_app
from main_api.application import AccessControlService, AccessManagementError, AccessManagementService
from main_api.entities.access_control import PermissionEntity
from main_api.persistence.uow import create_main_api_uow
from platform_core.contracts import AuthContext, IdentityEntryKind, PrincipalKind


class _Access:
    def __init__(self):
        self.users = {}
        self.credentials = {}
        self.apps = {
            "knowledge_retrieval": SimpleNamespace(
                app_id="knowledge_retrieval", display_name="知识检索",
                status="ACTIVE", member_assignable="Y", row_version=1,
            )
        }
        self.roles = {
            ("knowledge_retrieval", "app_admin"): SimpleNamespace(
                app_id="knowledge_retrieval", role_code="app_admin",
                display_name="初始管理员", is_system="Y",
                scope_policy="ALL_APP_DOMAINS", status="ACTIVE", row_version=1,
            ),
            ("knowledge_retrieval", "app_user"): SimpleNamespace(
                app_id="knowledge_retrieval", role_code="app_user",
                display_name="用户", is_system="Y",
                scope_policy="SELECTABLE", status="ACTIVE", row_version=1,
            ),
            ("knowledge_retrieval", "app_manager"): SimpleNamespace(
                app_id="knowledge_retrieval", role_code="app_manager",
                display_name="业务管理员", is_system="Y",
                scope_policy="ALL_APP_DOMAINS", status="ACTIVE", row_version=1,
            ),
        }
        self.role_permissions = {
            ("knowledge_retrieval", "app_admin"): (
                "knowledge_retrieval:use",
                "knowledge_retrieval:member_manage",
            ),
            ("knowledge_retrieval", "app_user"): ("knowledge_retrieval:use",),
            ("knowledge_retrieval", "app_manager"): (
                "knowledge_retrieval:use",
                "knowledge_retrieval:knowledge_manage",
            ),
        }
        self.permissions = (
            SimpleNamespace(
                permission_code="knowledge_retrieval:use"
            ),
            SimpleNamespace(
                permission_code="knowledge_retrieval:knowledge_manage"
            ),
            SimpleNamespace(
                permission_code="knowledge_retrieval:member_manage"
            ),
            SimpleNamespace(
                permission_code="knowledge_retrieval:role_manage"
            ),
        )
        self.members = {}
        self.bindings = {}
        self.scopes = {}
        self.app_domains = {
            ("knowledge_retrieval", 1): SimpleNamespace(domain_id=1, status="ACTIVE")
        }
        self.domain_ids = {}
        self.effective_permissions = {}
        self.platform_permissions = {}
        self.platform_user_roles = {}
        self.audit_events = []

    async def get_user(self, user_id):
        return self.users.get(user_id)

    get_user_for_update = get_user

    async def add_user(self, row):
        self.users[row.user_id] = row

    async def add_user_credential(self, row):
        self.credentials[row.user_id] = row

    async def get_user_credential(self, user_id):
        return self.credentials.get(user_id)

    async def set_user_password(
        self, *, credential, password_hash, must_change_password
    ):
        credential.password_hash = password_hash
        credential.must_change_password = "Y" if must_change_password else "N"

    async def get_application(self, app_id):
        return self.apps.get(app_id)

    async def list_applications(self):
        return list(self.apps.values())

    async def list_app_members(self, *, app_id):
        return [row for (candidate, _), row in self.members.items() if candidate == app_id]

    async def list_app_domains(self, *, app_id):
        return [
            row
            for (candidate, _), row in self.app_domains.items()
            if candidate == app_id
        ]

    async def get_role(self, *, app_id, role_code):
        return self.roles.get((app_id, role_code))

    async def list_all_roles(self, *, app_id):
        return [row for (candidate, _), row in self.roles.items() if candidate == app_id]

    async def get_role_for_update(self, *, app_id, role_code):
        return self.roles.get((app_id, role_code))

    async def list_role_permission_codes(self, *, app_id, role_code):
        return self.role_permissions.get((app_id, role_code), ())

    async def list_permissions(self, *, app_id):
        return [row for row in self.permissions if getattr(row, "app_id", app_id) == app_id]

    async def add_role(self, row):
        self.roles[(row.app_id, row.role_code)] = row

    async def add_access_audit_event(self, row):
        self.audit_events.append(row)

    async def count_active_role_members(self, *, app_id, role_code):
        return len({
            user_id
            for (candidate_app, user_id, candidate_role), binding
            in self.bindings.items()
            if candidate_app == app_id
            and candidate_role == role_code
            and binding.status == "ACTIVE"
        })

    async def update_role(self, *, role, display_name, status=None):
        role.display_name = display_name
        if status is not None:
            role.status = status
        role.row_version += 1

    async def delete_role(self, *, role):
        affected_member_count = await self.count_active_role_members(
            app_id=role.app_id, role_code=role.role_code
        )
        self.scopes = {
            key: value for key, value in self.scopes.items()
            if (key[0], key[2]) != (role.app_id, role.role_code)
        }
        self.bindings = {
            key: value for key, value in self.bindings.items()
            if (key[0], key[2]) != (role.app_id, role.role_code)
        }
        self.role_permissions.pop((role.app_id, role.role_code), None)
        self.roles.pop((role.app_id, role.role_code), None)
        return affected_member_count

    async def replace_role_permissions(
        self, *, app_id, role_code, permission_codes
    ):
        self.role_permissions[(app_id, role_code)] = permission_codes

    async def add_app_member(self, row):
        self.members[(row.app_id, row.user_id)] = row

    async def get_app_member(self, *, app_id, user_id):
        return self.members.get((app_id, user_id))

    async def update_app_member_status(self, *, member, status):
        member.status = status

    async def delete_app_member(self, *, member):
        await self.delete_member_authorizations(app_id=member.app_id, user_id=member.user_id)
        del self.members[(member.app_id, member.user_id)]

    async def list_member_roles(self, *, app_id, user_id):
        return [row for key, row in self.bindings.items() if key[:2] == (app_id, user_id)]

    async def list_member_role_scopes(self, *, app_id, user_id, role_code):
        return self.scopes.get((app_id, user_id, role_code), ())

    async def upsert_member_role(self, **values):
        row = SimpleNamespace(**values)
        self.bindings[(values["app_id"], values["user_id"], values["role_code"])] = row
        return row

    async def replace_member_role_scopes(self, *, app_id, user_id, role_code, domain_ids):
        self.scopes[(app_id, user_id, role_code)] = domain_ids

    async def delete_member_authorizations(self, *, app_id, user_id):
        self.bindings = {
            key: value for key, value in self.bindings.items()
            if key[:2] != (app_id, user_id)
        }
        self.scopes = {
            key: value for key, value in self.scopes.items()
            if key[:2] != (app_id, user_id)
        }

    async def get_app_domain(self, *, app_id, domain_id):
        return self.app_domains.get((app_id, domain_id))

    async def list_active_domain_ids(self, user_id, app_id=None):
        return self.domain_ids.get((user_id, app_id), ())

    async def permissions_for(self, *, app_id, domain_id, user_id):
        return self.effective_permissions.get(
            (app_id, domain_id, user_id), set()
        )

    async def platform_permissions_for(self, *, user_id):
        return self.platform_permissions.get(user_id, set())

    async def list_platform_user_roles(self, *, user_id):
        return [SimpleNamespace(role_code=code) for code in self.platform_user_roles.get(user_id, ())]

    async def list_user_memberships(self, *, user_id):
        return [
            row for (_, candidate), row in self.members.items()
            if candidate == user_id
        ]


class _Domains:
    async def get(self, *, domain_id):
        return SimpleNamespace(domain_id=domain_id, name=f"业务空间 {domain_id}", status="ACTIVE")

    async def list_by_ids(self, *, domain_ids):
        return [await self.get(domain_id=domain_id) for domain_id in domain_ids]


class _Uow:
    def __init__(self):
        self.access = _Access()
        self.domains = _Domains()
        self.committed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def commit(self):
        self.committed = True


class _ForbiddenUowFactory:
    def __call__(self):
        raise AssertionError("保护规则应在访问数据库前生效")


class PermissionCatalogTest(unittest.IsolatedAsyncioTestCase):
    async def test_permission_catalog_survives_session_rollback_and_close(self):
        platform_item = {
            "app_id": "platform",
            "permission_code": "platform:role_manage",
            "display_name": "管理平台角色",
        }
        app_item = {
            "app_id": "knowledge_retrieval",
            "permission_code": "knowledge_retrieval:role_manage",
            "display_name": "管理应用角色",
        }
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        PermissionEntity.__table__.create(engine)
        with Session(engine) as seed:
            seed.add_all([PermissionEntity(**platform_item), PermissionEntity(**app_item)])
            seed.commit()

        for expected in (
            platform_item,
            {**app_item, "default_tier": "ADMIN", "custom_assignable": False},
        ):
            with self.subTest(app_id=expected["app_id"]), Session(
                engine, expire_on_commit=False
            ) as session:
                # 只适配 SQLite 的同步接口，保留真实仓储查询和 ORM 回滚失效行为。
                adapter = SimpleNamespace(
                    scalars=AsyncMock(side_effect=session.scalars),
                    in_transaction=session.in_transaction,
                    rollback=AsyncMock(side_effect=session.rollback),
                    close=AsyncMock(side_effect=session.close),
                )
                service = AccessManagementService(
                    uow_factory=create_main_api_uow(lambda: adapter)
                )
                self.assertEqual(
                    [expected], await service.list_permissions(app_id=expected["app_id"])
                )
                adapter.rollback.assert_awaited_once()
                adapter.close.assert_awaited_once()


class PlatformAppRoleRouteTest(unittest.TestCase):
    base = "/api/v1/platform/apps/media-studio"
    headers = {"Authorization": "Bearer isolated-platform"}
    create_payload = {
        "role_code": "reviewer", "display_name": "媒体审核员",
        "permissions": ["media_studio:use", "media_studio:media_read"],
    }

    def setUp(self):
        async def authenticate(request):
            token = request.headers.get("Authorization")
            if token not in {"Bearer isolated-platform", "Bearer isolated-business"}:
                return None
            platform = token == "Bearer isolated-platform"
            return AuthContext(
                principal_kind=PrincipalKind.PORTAL, client_id="isolated-user", api_key_id="user-jwt",
                request_id="permission-contract", trace_id="permission-contract",
                entry_kind=IdentityEntryKind.PLATFORM if platform else IdentityEntryKind.BUSINESS,
                app_id=None if platform else "media_studio", domain_id=None if platform else "1",
                asserted_user_id="ADMIN" if platform else "MEDIA_OWNER",
            )

        async def validate_domain(domain_id):
            return domain_id == "1"

        self.uow = _Uow()
        self.uow.access.platform_permissions["ADMIN"] = {
            "platform:role_manage", "platform:app_manage",
        }
        base_codes = {
            "aiops": ("use",),
            "knowledge_retrieval": ("use",),
            "media_studio": ("use", "media_read", "role_manage"),
        }
        self.uow.access.permissions = [
            SimpleNamespace(app_id=app_id, permission_code=f"{app_id}:{code}", display_name=code)
            for app_id, codes in base_codes.items() for code in codes
        ]
        for app_id in base_codes:
            self.uow.access.apps[app_id] = SimpleNamespace(status="ACTIVE")
            self.uow.access.roles[(app_id, "app_user")] = SimpleNamespace(
                app_id=app_id, role_code="app_user", display_name="应用用户",
                status="ACTIVE", is_system="Y", row_version=1, scope_policy="SELECTABLE",
            )
        factory = lambda: self.uow
        app = create_main_api_app(
            domain_validator=validate_domain, enable_access_log=False,
            test_authenticator=authenticate,
        )
        app.state.access_control_service = AccessControlService(uow_factory=factory)
        app.state.access_management_service = AccessManagementService(uow_factory=factory)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_platform_catalogs_work_without_app_or_domain(self):
        for app_id in ("media_studio", "knowledge_retrieval", "aiops"):
            with self.subTest(app_id=app_id):
                base = f"/api/v1/platform/apps/{app_id}"
                for resource in ("permissions", "roles"):
                    response = self.client.get(f"{base}/{resource}", headers=self.headers)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual({app_id}, {item["app_id"] for item in response.json()})
        denied = self.client.get("/api/v1/apps/media-studio/roles", headers=self.headers)
        self.assertEqual(403, denied.status_code)
        self.assertEqual("DOMAIN_CONTEXT_REQUIRED", denied.json()["code"])
        self.assertFalse(self.uow.access.members)

    def test_platform_and_both_permissions_are_required(self):
        no_token = self.client.get(f"{self.base}/roles")
        self.assertEqual(401, no_token.status_code)
        business = self.client.get(
            f"{self.base}/roles", headers={"Authorization": "Bearer isolated-business"},
        )
        self.assertEqual(403, business.status_code)
        self.assertEqual("PLATFORM_SESSION_REQUIRED", business.json()["code"])
        for permission in ("platform:role_manage", "platform:app_manage"):
            with self.subTest(permission=permission):
                grants = self.uow.access.platform_permissions["ADMIN"]
                grants.remove(permission)
                response = self.client.post(
                    f"{self.base}/roles", headers=self.headers, json=self.create_payload,
                )
                grants.add(permission)
                self.assertEqual(403, response.status_code)
                self.assertEqual("PLATFORM_PERMISSION_DENIED", response.json()["code"])
        self.assertFalse(self.uow.committed)

    def test_role_writes_use_version_and_audit_without_granting_memberships(self):
        created = self.client.post(f"{self.base}/roles", headers=self.headers, json=self.create_payload)
        self.assertEqual(201, created.status_code, created.text)
        self.assertEqual('"rv-1"', created.headers["ETag"])
        url = f"{self.base}/roles/reviewer"
        body = {"display_name": "媒体复核员", "permissions": ["media_studio:use"]}
        for extra, expected in (({}, 428), ({"If-Match": '"rv-2"'}, 412)):
            response = self.client.put(url, headers={**self.headers, **extra}, json=body)
            self.assertEqual(expected, response.status_code, response.text)
        edited = self.client.put(
            url, headers={**self.headers, "If-Match": created.headers["ETag"]}, json=body,
        )
        self.assertEqual(200, edited.status_code, edited.text)
        self.assertEqual('"rv-2"', edited.headers["ETag"])
        self.assertEqual(["media_studio:use"], edited.json()["permissions"])
        self.assertEqual(
            [("ADMIN", "media_studio", "ROLE_CREATED"), ("ADMIN", "media_studio", "ROLE_UPDATED")],
            [(row.actor_id, row.app_id, row.action) for row in self.uow.access.audit_events],
        )
        self.assertFalse(self.uow.access.members)
        self.assertFalse(self.uow.access.bindings)

    def test_platform_role_management_keeps_app_boundaries(self):
        protected = self.client.put(
            f"{self.base}/roles/app_user", headers={**self.headers, "If-Match": '"rv-1"'},
            json={"display_name": "修改系统角色", "permissions": ["media_studio:use"]},
        )
        self.assertEqual(409, protected.status_code)
        self.assertEqual("SYSTEM_ROLE_PROTECTED", protected.json()["code"])
        for invalid_code in ("media_studio:role_manage", "aiops:use"):
            with self.subTest(permission=invalid_code):
                result = self.client.post(
                    f"{self.base}/roles", headers=self.headers,
                    json={**self.create_payload, "permissions": ["media_studio:use", invalid_code]},
                )
                self.assertIn(result.status_code, (403, 422))
        invalid_app = self.client.get("/api/v1/platform/apps/platform/roles", headers=self.headers)
        self.assertEqual(404, invalid_app.status_code)
        self.uow.access.apps["media_studio"].status = "DISABLED"
        disabled = self.client.get(f"{self.base}/permissions", headers=self.headers)
        self.assertEqual(409, disabled.status_code)
        self.assertEqual("APP_DISABLED", disabled.json()["code"])
        self.assertFalse(self.uow.committed)


class AccessManagementProtectionTest(unittest.IsolatedAsyncioTestCase):
    async def test_three_system_roles_are_immutable(self):
        uow = _Uow()
        service = AccessManagementService(uow_factory=lambda: uow)

        for role_code in ("app_user", "app_manager", "app_admin"):
            with self.subTest(role_code=role_code):
                with self.assertRaises(AccessManagementError) as context:
                    await service.delete_role(
                        app_id="knowledge_retrieval", role_code=role_code,
                        actor_id="APP_ADMIN", expected_version=1,
                    )
                self.assertEqual("SYSTEM_ROLE_PROTECTED", context.exception.code)

    async def test_custom_role_cannot_receive_role_administration(self):
        uow = _Uow()
        service = AccessManagementService(uow_factory=lambda: uow)

        with self.assertRaises(AccessManagementError) as context:
            await service.create_role(
                app_id="knowledge_retrieval", role_code="delegated_admin",
                display_name="委派管理员",
                permission_codes=(
                    "knowledge_retrieval:use",
                    "knowledge_retrieval:role_manage",
                ),
                assignable_permissions=frozenset({
                    "knowledge_retrieval:use",
                    "knowledge_retrieval:role_manage",
                }),
                actor_id="APP_ADMIN",
            )

        self.assertEqual("ROLE_PERMISSION_ESCALATION", context.exception.code)

    async def test_selectable_role_cannot_cover_all_domains(self):
        uow = _Uow()
        service = AccessManagementService(uow_factory=lambda: uow)
        uow.access.users["NEW_USER"] = SimpleNamespace(user_id="NEW_USER", account_origin="PLATFORM", is_protected="N")

        with self.assertRaises(AccessManagementError) as context:
            await service.set_platform_app_grant(
                app_id="knowledge_retrieval", user_id="NEW_USER",
                role_bindings=({
                    "role_code": "app_user",
                    "scope_mode": "ALL_APP_DOMAINS",
                    "domain_ids": (),
                },),
                actor_id="ADMIN",
                actor_platform_permissions=frozenset({"platform:app_grant_manage", "platform:app_manage"}),
            )

        self.assertEqual("ROLE_SCOPE_ESCALATION", context.exception.code)

    async def test_custom_role_delete_is_physical_and_audited(self):
        uow = _Uow()
        role = SimpleNamespace(
            app_id="knowledge_retrieval", role_code="knowledge_manager",
            display_name="知识管理员", is_system="N",
            scope_policy="SELECTABLE", status="ACTIVE", row_version=3,
        )
        uow.access.roles[(role.app_id, role.role_code)] = role
        uow.access.role_permissions[(role.app_id, role.role_code)] = (
            "knowledge_retrieval:use",
        )
        uow.access.bindings[(role.app_id, "APP_USER", role.role_code)] = (
            SimpleNamespace(status="ACTIVE")
        )
        uow.access.scopes[(role.app_id, "APP_USER", role.role_code)] = (1,)
        service = AccessManagementService(uow_factory=lambda: uow)

        result = await service.delete_role(
            app_id=role.app_id, role_code=role.role_code,
            actor_id="APP_ADMIN", expected_version=3,
        )

        self.assertEqual(1, result["affected_member_count"])
        self.assertNotIn((role.app_id, role.role_code), uow.access.roles)
        self.assertFalse(uow.access.bindings)
        self.assertFalse(uow.access.scopes)
        self.assertEqual("ROLE_DELETED", uow.access.audit_events[0].action)

    async def test_role_update_rejects_stale_version(self):
        uow = _Uow()
        role = SimpleNamespace(
            app_id="knowledge_retrieval", role_code="knowledge_manager",
            display_name="知识管理员", is_system="N",
            scope_policy="SELECTABLE", status="ACTIVE", row_version=2,
        )
        uow.access.roles[(role.app_id, role.role_code)] = role
        service = AccessManagementService(uow_factory=lambda: uow)

        with self.assertRaises(AccessManagementError) as context:
            await service.update_role(
                app_id=role.app_id, role_code=role.role_code,
                display_name="新名称", status="ACTIVE",
                permission_codes=("knowledge_retrieval:use",),
                assignable_permissions=frozenset({"knowledge_retrieval:use"}),
                actor_id="APP_ADMIN", expected_version=1,
            )

        self.assertEqual("ROLE_VERSION_CONFLICT", context.exception.code)

    async def test_business_role_must_include_use_permission(self):
        uow = _Uow()
        service = AccessManagementService(uow_factory=lambda: uow)

        with self.assertRaises(AccessManagementError) as context:
            await service.create_role(
                app_id="knowledge_retrieval",
                role_code="knowledge_manager",
                display_name="知识管理员",
                permission_codes=("knowledge_retrieval:knowledge_manage",),
                assignable_permissions=frozenset({
                    "knowledge_retrieval:use",
                    "knowledge_retrieval:knowledge_manage",
                }),
                actor_id="APP_ADMIN",
            )

        self.assertEqual(
            "APP_USE_PERMISSION_REQUIRED", context.exception.code
        )
        self.assertFalse(uow.committed)

    async def test_business_role_with_use_permission_is_created(self):
        uow = _Uow()
        service = AccessManagementService(uow_factory=lambda: uow)

        result = await service.create_role(
            app_id="knowledge_retrieval",
            role_code="knowledge_manager",
            display_name="知识管理员",
            permission_codes=(
                "knowledge_retrieval:use",
                "knowledge_retrieval:knowledge_manage",
            ),
            assignable_permissions=frozenset({
                "knowledge_retrieval:use",
                "knowledge_retrieval:knowledge_manage",
            }),
            actor_id="APP_ADMIN",
        )

        self.assertTrue(uow.committed)
        self.assertEqual(
            [
                "knowledge_retrieval:use",
                "knowledge_retrieval:knowledge_manage",
            ],
            result["permissions"],
        )

    async def test_global_admin_can_only_be_created_by_initializer(self):
        service = AccessManagementService(uow_factory=_ForbiddenUowFactory())
        with self.assertRaises(AccessManagementError) as context:
            await service.create_platform_user(
                user_id="ADMIN", display_name="伪造管理员",
                password="Example@Password2026!", status="ACTIVE",
                must_change_password=False, max_security_level=3,
                platform_role_codes=(), actor_id="OPERATOR",
                actor_security_level=3, actor_permissions=frozenset(),
            )
        self.assertEqual("GLOBAL_ADMIN_PROTECTED", context.exception.code)

    async def test_initial_admin_is_protected_and_uses_all_domains(self):
        uow = _Uow()
        uow.access.app_domains.clear()
        service = AccessManagementService(uow_factory=lambda: uow)

        result = await service.create_initial_app_admin(
            app_id="knowledge_retrieval", user_id="KR_ADMIN",
            display_name="初始管理员", password="Example@Password2026!",
            must_change_password=False, max_security_level=3,
            actor_id="ADMIN", actor_security_level=3,
        )

        self.assertTrue(result["protected"])
        self.assertTrue(result["membership"]["initial_admin"])
        binding = uow.access.bindings[
            ("knowledge_retrieval", "KR_ADMIN", "app_admin")
        ]
        self.assertEqual("ALL_APP_DOMAINS", binding.scope_mode)

        with self.assertRaises(AccessManagementError) as context:
            await service.delete_user(
                user_id="KR_ADMIN",
                actor_id="ADMIN",
            )
        self.assertEqual("PROTECTED_USER", context.exception.code)

        with self.assertRaises(AccessManagementError) as context:
            await service.reset_platform_user_password(
                user_id="KR_ADMIN",
                password="Another@Password2026!", must_change_password=False,
                actor_id="APP_ADMIN",
            )
        self.assertEqual("PLATFORM_USER_REQUIRED", context.exception.code)

        initial_credential = uow.access.credentials["KR_ADMIN"]
        previous_hash = initial_credential.password_hash
        uow.committed = False
        reset = await service.reset_initial_app_admin_password(
            app_id="knowledge_retrieval", password="Another@Password2026!", must_change_password=True,
        )
        self.assertEqual({"user_id": "KR_ADMIN", "must_change_password": True}, reset)
        self.assertNotEqual(previous_hash, initial_credential.password_hash)
        self.assertEqual("Y", initial_credential.must_change_password)
        self.assertEqual("Y", uow.access.users["KR_ADMIN"].is_protected)
        self.assertIs(binding, uow.access.bindings[("knowledge_retrieval", "KR_ADMIN", "app_admin")])
        self.assertTrue(uow.committed)

    async def test_media_studio_initial_admin_still_requires_an_active_app_domain(self):
        uow = _Uow()
        uow.access.app_domains.clear()
        uow.access.apps["media_studio"] = uow.access.apps["knowledge_retrieval"]
        service = AccessManagementService(uow_factory=lambda: uow)

        with self.assertRaises(AccessManagementError) as context:
            await service.create_initial_app_admin(
                app_id="media_studio", user_id="MEDIA_ADMIN",
                display_name="初始管理员", password="Example@Password2026!",
                must_change_password=False, max_security_level=3,
                actor_id="ADMIN", actor_security_level=3,
            )

        self.assertEqual("APP_DOMAIN_REQUIRED", context.exception.code)
        self.assertFalse(uow.committed)

    async def test_platform_user_requires_explicit_app_grant(self):
        uow = _Uow()
        service = AccessManagementService(uow_factory=lambda: uow)
        perms = frozenset({"platform:app_grant_manage", "platform:app_manage"})
        user = await service.create_platform_user(
            user_id="PLATFORM_OP", display_name="平台用户", password="Example@Password2026!",
            status="ACTIVE", must_change_password=True, max_security_level=1,
            platform_role_codes=(), actor_id="ADMIN", actor_security_level=3, actor_permissions=perms,
        )
        self.assertEqual("PLATFORM", user["account_origin"])
        self.assertFalse(uow.access.members)
        self.assertEqual("Y", uow.access.credentials["PLATFORM_OP"].must_change_password)

        result = await service.set_platform_app_grant(
            user_id="PLATFORM_OP", app_id="knowledge_retrieval",
            role_bindings=({
                "role_code": "app_user", "scope_mode": "SELECTED_DOMAINS",
                "domain_ids": (1,),
            },),
            actor_id="ADMIN",
            actor_platform_permissions=perms,
        )

        self.assertEqual("PLATFORM_GRANT", uow.access.members[
            ("knowledge_retrieval", "PLATFORM_OP")
        ].member_source)
        self.assertEqual("ACTIVE", result["status"])
        uow.access.apps["aiops"] = SimpleNamespace(status="ACTIVE", member_assignable="Y")
        uow.access.roles[("aiops", "app_admin")] = SimpleNamespace(status="ACTIVE", scope_policy="ALL_APP_DOMAINS")
        await service.set_platform_app_grant(
            user_id="PLATFORM_OP", app_id="aiops",
            role_bindings=({"role_code": "app_admin", "scope_mode": "ALL_APP_DOMAINS"},),
            actor_id="ADMIN", actor_platform_permissions=perms,
        )
        await service.revoke_platform_app_grant(
            user_id="PLATFORM_OP", app_id="knowledge_retrieval", actor_id="ADMIN", actor_platform_permissions=perms,
        )
        self.assertNotIn(("knowledge_retrieval", "PLATFORM_OP", "app_user"), uow.access.scopes)
        self.assertIn(("aiops", "PLATFORM_OP", "app_admin"), uow.access.bindings)

    async def test_app_grant_options_respect_permissions_and_domain_membership(self):
        uow = _Uow()
        uow.access.apps["platform"] = SimpleNamespace(app_id="platform")
        service = AccessManagementService(uow_factory=lambda: uow)
        [app] = await service.list_app_grant_options(actor_permissions=frozenset({"platform:user_manage"}))
        self.assertFalse(app["manageable"])
        self.assertFalse(any(role["manageable"] for role in app["roles"]))
        self.assertEqual([{"domain_id": "1", "name": "业务空间 1", "active": True}], app["domains"])
        [app] = await service.list_app_grant_options(
            actor_permissions=frozenset({"platform:app_grant_manage", "platform:app_manage"}),
        )
        self.assertTrue(all(role["manageable"] for role in app["roles"]))

    async def test_grant_rejects_space_not_linked_to_app(self):
        uow = _Uow()
        uow.access.users["NEW_USER"] = SimpleNamespace(user_id="NEW_USER", account_origin="PLATFORM", is_protected="N")
        service = AccessManagementService(uow_factory=lambda: uow)
        with self.assertRaises(AccessManagementError) as context:
            await service.set_platform_app_grant(
                app_id="knowledge_retrieval", user_id="NEW_USER",
                role_bindings=({"role_code": "app_user", "domain_ids": (2,)},),
                actor_id="ADMIN", actor_platform_permissions=frozenset({"platform:app_grant_manage", "platform:app_manage"}),
            )
        self.assertEqual("APP_DOMAIN_NOT_FOUND", context.exception.code)
        self.assertFalse(uow.committed)

    async def test_platform_app_grant_cannot_target_actor(self):
        service = AccessManagementService(uow_factory=_ForbiddenUowFactory())

        with self.assertRaises(AccessManagementError) as context:
            await service.set_platform_app_grant(
                user_id="GRANT_ADMIN",
                app_id="knowledge_retrieval",
                role_bindings=(),
                actor_id="GRANT_ADMIN",
                actor_platform_permissions=frozenset({
                    "platform:app_grant_manage"
                }),
            )

        self.assertEqual("APP_GRANT_SELF_ESCALATION", context.exception.code)

    async def test_grant_admin_without_app_manage_can_only_assign_use_role(self):
        uow = _Uow()
        uow.access.users["PLATFORM_OP"] = SimpleNamespace(
            user_id="PLATFORM_OP", account_origin="PLATFORM",
            owner_app_id=None, is_protected="N",
        )
        service = AccessManagementService(uow_factory=lambda: uow)

        with self.assertRaises(AccessManagementError) as context:
            await service.set_platform_app_grant(
                user_id="PLATFORM_OP",
                app_id="knowledge_retrieval",
                role_bindings=({
                    "role_code": "app_admin",
                    "scope_mode": "ALL_APP_DOMAINS",
                    "domain_ids": (),
                },),
                actor_id="GRANT_ADMIN",
                actor_platform_permissions=frozenset({
                    "platform:app_grant_manage"
                }),
            )

        self.assertEqual("ROLE_ASSIGNMENT_ESCALATION", context.exception.code)

    async def test_grant_admin_cannot_revoke_existing_admin_role(self):
        uow = _Uow()
        uow.access.users["OP"] = SimpleNamespace(user_id="OP", account_origin="PLATFORM", is_protected="N")
        uow.access.members[("knowledge_retrieval", "OP")] = SimpleNamespace(
            app_id="knowledge_retrieval", user_id="OP", member_source="PLATFORM_GRANT",
        )
        uow.access.bindings[("knowledge_retrieval", "OP", "app_admin")] = SimpleNamespace(role_code="app_admin")
        service = AccessManagementService(uow_factory=lambda: uow)
        with self.assertRaises(AccessManagementError) as context:
            await service.revoke_platform_app_grant(
                user_id="OP", app_id="knowledge_retrieval", actor_id="LIMITED_ADMIN",
                actor_platform_permissions=frozenset({"platform:app_grant_manage"}),
            )
        self.assertEqual("ROLE_ASSIGNMENT_ESCALATION", context.exception.code)
        self.assertIn(("knowledge_retrieval", "OP", "app_admin"), uow.access.bindings)
        self.assertFalse(uow.committed)

    async def test_platform_manager_cannot_reset_superior_platform_user(self):
        uow = _Uow()
        uow.access.users.update({
            "USER_MANAGER": SimpleNamespace(
                user_id="USER_MANAGER", account_origin="PLATFORM",
                owner_app_id=None, is_protected="N",
                max_security_level=2, status="ACTIVE",
            ),
            "PLATFORM_SUPERIOR": SimpleNamespace(
                user_id="PLATFORM_SUPERIOR", account_origin="PLATFORM",
                owner_app_id=None, is_protected="N",
                max_security_level=2, status="DISABLED",
            ),
        })
        uow.access.platform_permissions["USER_MANAGER"] = {
            "platform:user_manage"
        }
        uow.access.platform_user_roles["PLATFORM_SUPERIOR"] = ("platform_admin",)
        uow.access.role_permissions[("platform", "platform_admin")] = ("platform:user_manage", "platform:role_manage")
        service = AccessManagementService(uow_factory=lambda: uow)

        with self.assertRaises(AccessManagementError) as context:
            await service.reset_platform_user_password(
                actor_id="USER_MANAGER",
                user_id="PLATFORM_SUPERIOR",
                password="Another@Password2026!",
                must_change_password=True,
            )

        self.assertEqual(
            "PASSWORD_RESET_PRIVILEGE_ESCALATION", context.exception.code
        )
        self.assertFalse(uow.committed)


if __name__ == "__main__":
    unittest.main()
