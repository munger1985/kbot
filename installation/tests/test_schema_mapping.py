"""真实 Schema 加载器与安装编排的离线回归；不连接数据库或 Docker。"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import importlib.util
import io
import itertools
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "installation"))
import release
from platform_core.database import oracle
from scripts.db import apply_oracle_schema as schema

SPEC = importlib.util.spec_from_file_location("schema_mapping_bootstrap", ROOT / "scripts/db/initialize_installation.py")
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


class ReachedSchema(Exception):
    """测试主动在任何 DDL 或账号写入前停止。"""


class SchemaMappingTest(unittest.TestCase):
    def setUp(self):
        self.catalog, self.topology = release.validate_catalog()
        apps = sorted(self.catalog["app_packs"])
        self.combinations = [list(enabled) for size in range(1, len(apps) + 1)
                             for enabled in itertools.combinations(apps, size)]

    def test_all_seven_app_combinations_render_load_and_parse_real_ddl(self):
        self.assertEqual(7, len(self.combinations))
        for apps in self.combinations:
            with self.subTest(apps=apps), tempfile.TemporaryDirectory() as directory:
                values = {"enabled_apps": apps}
                config = Path(directory) / "scope.ini"
                config.write_text(release.render_schema_services(self.catalog, values))
                actual = set(schema.load_service_selection(config).ordered)
                expected = bootstrap.selected_schema_services(self.catalog, apps) | set(schema.REQUIRED_SERVICES)
                self.assertEqual(expected, actual)
                self.assertEqual(expected - set(schema.REQUIRED_SERVICES), release.selected_schema_configs(self.catalog, values))
                self.assertTrue(schema.load_schema_statements(tuple(actual)))
                self.assertNotIn("knowledge_core", actual)

    def test_actual_initializer_scope_passes_before_any_database_writes(self):
        for apps in self.combinations:
            with self.subTest(apps=apps), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "configuration").mkdir()
                (root / "installation").mkdir()
                (root / "installation/catalog.toml").write_bytes((ROOT / "installation/catalog.toml").read_bytes())
                (root / "configuration/oracle_schema_services.ini").write_text(
                    release.render_schema_services(self.catalog, {"enabled_apps": apps}))
                with (
                    patch.object(bootstrap, "ROOT", root),
                    patch.object(schema, "apply_schema", new=AsyncMock(side_effect=ReachedSchema())),
                    patch.object(oracle, "create_database_runtime", side_effect=AssertionError("禁止连接数据库")),
                    patch("builtins.print"),
                ):
                    with self.assertRaises(ReachedSchema):
                        asyncio.run(bootstrap.initialize(apps, check_only=False, accounts_path=root / "accounts.json"))
                self.assertFalse((root / "accounts.json").exists())

    def test_all_mapped_schemas_are_canonical_and_runtime_selection_is_unchanged(self):
        mapped = {name for image in self.catalog["images"] for name in image["schema_services"]}
        self.assertEqual(set(schema.OPTIONAL_SERVICE_ORDER), mapped)
        for name in mapped:
            self.assertTrue(list((schema.SCHEMA_ROOT / name).glob("[0-9][0-9][0-9]_*.sql")))
        self.assertIn("knowledge_core", release.selected_service_configs(self.catalog, {"enabled_apps": ["aiops"]}))

    def test_any_image_can_explicitly_have_no_independent_schema(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["images"].append({"id": "test_runtime_only", "schema_services": []})
        catalog["app_packs"]["media_studio"]["service_configs"].append("test_runtime_only")
        values = {"enabled_apps": ["media_studio"]}
        self.assertIn("test_runtime_only", release.selected_service_configs(catalog, values))
        self.assertNotIn("test_runtime_only", release.render_schema_services(catalog, values))

    def test_catalogue_rejects_missing_or_malformed_mapping(self):
        for value in (None, "main_api", ["main_api", "main_api"], ["bad-scope"], [123]):
            with self.subTest(value=value):
                catalog = copy.deepcopy(self.catalog)
                catalog["images"][0]["schema_services"] = value
                with patch.object(release, "load_toml", side_effect=[catalog, self.topology]):
                    with self.assertRaisesRegex(release.ReleaseError, "schema_services"):
                        release.validate_catalog()

    def test_old_runtime_image_field_is_not_silently_accepted_as_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "scope.ini"
            config.write_text("[services]\nknowledge_core = false\n")
            with self.assertRaisesRegex(RuntimeError, "未知服务"):
                schema.load_service_selection(config)

    def test_initializer_does_not_expose_raw_exception_text(self):
        error = schema.SchemaPreflightError("DDL_PRIVILEGES_MISSING", "password=private-value")
        output = io.StringIO()
        with (
            patch.object(bootstrap, "initialize", new=AsyncMock(side_effect=error)),
            patch.object(sys, "argv", ["initialize_installation.py", "--apps", "media_studio"]),
            contextlib.redirect_stderr(output),
        ):
            self.assertEqual(1, bootstrap.main())
        self.assertIn("INSTALLATION_REASON=DDL_PRIVILEGES_MISSING", output.getvalue())
        self.assertNotIn("private-value", output.getvalue())


class PreflightConnection:
    """仅实现预检查使用的 SELECT；任何其他 SQL 都使测试失败。"""

    def __init__(self, *, privileges=None, quota=1024, segment="AUTO"):
        self.privileges = ["CREATE TABLE", "CREATE VIEW"] if privileges is None else privileges
        self.quota = quota
        self.segment = segment

    async def execute(self, statement, parameters=None):
        sql = " ".join(str(statement).split())
        if not sql.startswith("SELECT "):
            raise AssertionError("预检查禁止写入数据库")
        if "FROM session_privs" in sql:
            return SimpleNamespace(scalars=lambda: self.privileges)
        if "FROM user_users" in sql:
            return SimpleNamespace(scalar_one=lambda: "APP_DATA")
        if "FROM user_ts_quotas" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self.quota)
        if "FROM user_tablespaces" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self.segment)
        raise AssertionError("出现非预期 SQL")


class SchemaPreflightReasonTest(unittest.IsolatedAsyncioTestCase):
    async def test_missing_ddl_privilege_has_safe_reason(self):
        with self.assertRaises(schema.SchemaPreflightError) as caught:
            await schema._assert_ddl_privileges(PreflightConnection(privileges=["CREATE TABLE"]))
        self.assertEqual("DDL_PRIVILEGES_MISSING", caught.exception.installation_reason)

    async def test_missing_or_zero_quota_has_safe_reason(self):
        for quota in (None, 0):
            with self.subTest(quota=quota):
                with self.assertRaises(schema.SchemaPreflightError) as caught:
                    await schema._assert_ddl_privileges(PreflightConnection(quota=quota))
                self.assertEqual("DEFAULT_TABLESPACE_QUOTA_MISSING", caught.exception.installation_reason)

    async def test_non_assm_tablespace_has_safe_reason(self):
        with self.assertRaises(schema.SchemaPreflightError) as caught:
            await schema._assert_ddl_privileges(PreflightConnection(segment="MANUAL"))
        self.assertEqual("DEFAULT_TABLESPACE_NOT_ASSM", caught.exception.installation_reason)

    async def test_unlimited_quota_and_unlimited_privilege_are_preserved(self):
        await schema._assert_ddl_privileges(PreflightConnection(quota=-1))
        await schema._assert_ddl_privileges(PreflightConnection(
            privileges=["CREATE TABLE", "CREATE VIEW", "UNLIMITED TABLESPACE"], quota=None))


if __name__ == "__main__":
    unittest.main()
