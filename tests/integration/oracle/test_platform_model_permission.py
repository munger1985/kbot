"""隔离SQLite验证初始化权限清理和临时授权SQL；不连接Oracle或真实环境。"""

from __future__ import annotations

from pathlib import Path
import re
import unittest

from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from scripts.db import apply_oracle_schema as schema


ROOT = Path(__file__).resolve().parents[3]
PERMISSION = "platform:model_manage"
REPAIR_SQL = ROOT / "database/oracle/operations/restore_platform_model_management.sql"


class _AsyncConnection:
    """复用真实SQLAlchemy语句和绑定行为，底层仅使用内存SQLite。"""

    def __init__(self, connection):
        self.connection = connection

    async def execute(self, statement, parameters=None):
        return self.connection.execute(statement, parameters or {})


def _repair_statements() -> list[str]:
    content = re.sub(r"(?m)^WHENEVER[^\n]*", "", REPAIR_SQL.read_text(encoding="utf-8"))
    content = re.sub(r"(?m)^\s*--[^\n]*", "", content)
    return schema.split_oracle_statements(content)


def _sqlite_merge(statement: str) -> str:
    """仅转换本次两个insert-only MERGE，保留原来源查询、ON谓词和插入列值。"""
    match = re.fullmatch(
        r"MERGE INTO (?P<table>KBOT_[A-Z_]+) t\s+USING\s*\((?P<source>.*?)\) s\s+"
        r"ON\s*\((?P<predicate>.*?)\)\s+WHEN NOT MATCHED THEN\s+"
        r"INSERT\s*\((?P<columns>.*?)\)\s+VALUES\s*\((?P<values>.*?)\)",
        statement.strip(), re.S | re.I,
    )
    if match is None:
        raise AssertionError("临时授权SQL超出本测试支持的insert-only MERGE结构")
    values = match.groupdict()
    return (
        "INSERT INTO {table} ({columns}) SELECT {values} FROM ({source}) AS s "
        "WHERE NOT EXISTS (SELECT 1 FROM {table} AS t WHERE {predicate})"
    ).format(**values)


class PlatformModelPermissionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        self.connection = self.engine.connect()
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.connection.close)
        self.connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        for statement in (
            "CREATE TABLE DUAL (DUMMY TEXT)",
            "INSERT INTO DUAL VALUES ('X')",
            "CREATE TABLE KBOT_PERMISSION (PERMISSION_CODE TEXT PRIMARY KEY, APP_ID TEXT NOT NULL, DISPLAY_NAME TEXT NOT NULL)",
            "CREATE TABLE KBOT_APP_ROLE (APP_ID TEXT, ROLE_CODE TEXT, PRIMARY KEY (APP_ID, ROLE_CODE))",
            "CREATE TABLE KBOT_APP_ROLE_PERMISSION (APP_ID TEXT, ROLE_CODE TEXT, PERMISSION_CODE TEXT, "
            "PRIMARY KEY (APP_ID, ROLE_CODE, PERMISSION_CODE), "
            "FOREIGN KEY (APP_ID, ROLE_CODE) REFERENCES KBOT_APP_ROLE (APP_ID, ROLE_CODE), "
            "FOREIGN KEY (PERMISSION_CODE) REFERENCES KBOT_PERMISSION (PERMISSION_CODE))",
            "CREATE TABLE KBOT_PLATFORM_USER_CREDENTIAL (USER_ID TEXT PRIMARY KEY, PASSWORD_HASH TEXT)",
            "INSERT INTO KBOT_PLATFORM_USER_CREDENTIAL VALUES ('ADMIN', 'test-credential-unchanged')",
        ):
            self.connection.exec_driver_sql(statement)
        self.connection.execute(
            text("INSERT INTO KBOT_APP_ROLE VALUES (:app_id, :role_code)"),
            [{"app_id": app_id, "role_code": role_code} for app_id, role_code in schema.PLATFORM_FOUNDATION_ROLES],
        )
        self.connection.execute(
            text("INSERT INTO KBOT_PERMISSION VALUES (:permission_code, :app_id, :display_name)"),
            [{"permission_code": code, "app_id": code.split(":", 1)[0], "display_name": "测试权限"}
             for code in sorted(schema.PLATFORM_FOUNDATION_PERMISSIONS | {PERMISSION})],
        )
        self.connection.commit()
        self.async_connection = _AsyncConnection(self.connection)

    def counts(self) -> tuple[int, int]:
        permission_count = self.connection.scalar(
            text("SELECT COUNT(*) FROM KBOT_PERMISSION WHERE PERMISSION_CODE = :permission"),
            {"permission": PERMISSION},
        )
        role_count = self.connection.scalar(
            text("SELECT COUNT(*) FROM KBOT_APP_ROLE_PERMISSION WHERE APP_ID = 'platform' "
                 "AND ROLE_CODE = 'platform_admin' AND PERMISSION_CODE = :permission"),
            {"permission": PERMISSION},
        )
        return int(permission_count), int(role_count)

    def apply_temporary_repair(self):
        for statement in _repair_statements():
            if statement.upper().startswith("MERGE"):
                self.connection.exec_driver_sql(_sqlite_merge(statement))
            elif statement.upper() == "COMMIT":
                self.connection.commit()

    def test_model_permission_is_in_foundation_catalog(self):
        self.assertIn(PERMISSION, schema.PLATFORM_FOUNDATION_PERMISSIONS)

    def test_platform_admin_expected_mapping_includes_model_management(self):
        self.assertIn(PERMISSION, schema._expected_foundation_role_permissions()[("platform", "platform_admin")])

    def test_every_seeded_platform_permission_is_kept_by_cleanup(self):
        ddl = (ROOT / "database/oracle/main_api/001_access_control.sql").read_text(encoding="utf-8")
        bootstrap = schema.PLATFORM_FOUNDATION_SCRIPT.read_text(encoding="utf-8")
        seeded = set(re.findall(r"'(platform:[a-z_]+)'", ddl + "\n" + bootstrap))
        self.assertTrue(seeded)
        self.assertEqual(set(), seeded - schema.PLATFORM_FOUNDATION_PERMISSIONS)

    async def test_existing_model_permission_and_mapping_survive_repeated_cleanup(self):
        self.connection.execute(
            text("INSERT INTO KBOT_APP_ROLE_PERMISSION VALUES ('platform', 'platform_admin', :permission)"),
            {"permission": PERMISSION},
        )
        for _ in range(2):
            await schema._repair_foundation_role_permissions(self.async_connection)
            self.assertEqual((1, 1), self.counts())

    async def test_missing_role_mapping_is_restored(self):
        self.assertEqual((1, 0), self.counts())
        await schema._repair_foundation_role_permissions(self.async_connection)
        self.assertEqual((1, 1), self.counts())

    async def test_temporary_repair_survives_later_foundation_cleanup(self):
        self.connection.execute(text("DELETE FROM KBOT_PERMISSION WHERE PERMISSION_CODE = :permission"), {"permission": PERMISSION})
        self.assertEqual((0, 0), self.counts())
        self.apply_temporary_repair()
        self.assertEqual((1, 1), self.counts())
        await schema._repair_foundation_role_permissions(self.async_connection)
        self.assertEqual((1, 1), self.counts())

    def test_temporary_repair_is_idempotent(self):
        self.connection.execute(text("DELETE FROM KBOT_PERMISSION WHERE PERMISSION_CODE = :permission"), {"permission": PERMISSION})
        for _ in range(2):
            self.apply_temporary_repair()
            self.assertEqual((1, 1), self.counts())

    async def test_password_and_unrelated_canonical_permission_are_unchanged(self):
        before = self.connection.execute(text("SELECT * FROM KBOT_PLATFORM_USER_CREDENTIAL")).all()
        other = self.connection.execute(text("SELECT * FROM KBOT_PERMISSION WHERE PERMISSION_CODE = 'platform:user_manage'")).all()
        self.apply_temporary_repair()
        await schema._repair_foundation_role_permissions(self.async_connection)
        self.assertEqual(before, self.connection.execute(text("SELECT * FROM KBOT_PLATFORM_USER_CREDENTIAL")).all())
        self.assertEqual(other, self.connection.execute(text("SELECT * FROM KBOT_PERMISSION WHERE PERMISSION_CODE = 'platform:user_manage'")).all())

    def test_temporary_repair_does_not_create_missing_platform_role(self):
        self.connection.execute(text("DELETE FROM KBOT_APP_ROLE WHERE APP_ID = 'platform' AND ROLE_CODE = 'platform_admin'"))
        self.connection.execute(text("DELETE FROM KBOT_PERMISSION WHERE PERMISSION_CODE = :permission"), {"permission": PERMISSION})
        self.connection.commit()
        with self.assertRaises(IntegrityError):
            self.apply_temporary_repair()
        self.connection.rollback()
        self.assertEqual((0, 0), self.counts())

    def test_temporary_sql_has_only_two_insert_only_merges_and_verification(self):
        statements = _repair_statements()
        merges = [statement for statement in statements if statement.upper().startswith("MERGE")]
        self.assertEqual(2, len(merges))
        for statement in merges:
            _sqlite_merge(statement)
        self.assertEqual(["COMMIT"], [statement for statement in statements if statement.upper() == "COMMIT"])
        self.assertTrue(statements[-1].upper().startswith("SELECT"))
        self.assertNotRegex("\n".join(statements), r"(?i)\b(?:CREATE|ALTER|DROP|TRUNCATE|UPDATE|DELETE)\b")
        self.assertIn("WHENEVER SQLERROR EXIT SQL.SQLCODE ROLLBACK", REPAIR_SQL.read_text())


if __name__ == "__main__":
    unittest.main()
