"""部署入口：执行受版本保护的 Oracle AIOps 63–65 升级脚本。"""

import argparse
import json
import os
from pathlib import Path

import oracledb

from platform_core.config.settings import get_oracle_config
from scripts.db.apply_oracle_schema import split_oracle_statements


ROOT = Path(__file__).resolve().parents[2] / "database/oracle/operations"


def steps(version):
    source = (ROOT / f"apply_aiops_schema_{version}.sql").read_text(encoding="utf-8")
    guard, ddl = source.split("\n/\n", 1)
    yield guard[guard.index("\nDECLARE") + 1:].strip()
    yield from split_oracle_statements(ddl)


def current_version(cursor):
    cursor.execute("SELECT COMPONENT, SCHEMA_VERSION FROM KBOT_V_OPS_SCHEMA_VERSION")
    component, version = cursor.fetchone()
    if component != "AIOPS" or int(version) not in (62, 63, 64, 65):
        raise RuntimeError("目标不是受支持的 AIOps 62–65 Schema")
    return int(version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()
    config = get_oracle_config()
    with oracledb.connect(user=config.username, password=config.require_password(),
                          dsn=oracledb.makedsn(config.host, config.port, service_name=config.service_name)) as connection:
        connection.call_timeout = 30000
        with connection.cursor() as cursor:
            version = current_version(cursor)
            print(f"AIOps Schema：{version} → 65", flush=True)
            if not args.apply or version == 65:
                return
            if version <= 63:
                if args.backup is None:
                    parser.error("必须指定尚不存在的恢复目标备份文件")
                cursor.execute("SELECT RAWTOHEX(RECOVERY_PROFILE_ID), RTO_SECONDS, RPO_SECONDS FROM KBOT_OPS_RECOVERY_PROFILE")
                rows = cursor.fetchall()
                with os.fdopen(os.open(args.backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
                    json.dump(rows, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                print(f"已备份恢复目标：{len(rows)} 条", flush=True)
            cursor.execute("ALTER SESSION SET DDL_LOCK_TIMEOUT = 5")
            for target in range(version + 1, 66):
                for statement in steps(target):
                    cursor.execute(statement)
                if current_version(cursor) != target:
                    raise RuntimeError(f"AIOps Schema 未升级到 {target}")
                print(f"AIOps Schema 已升级到 {target}", flush=True)


if __name__ == "__main__":
    main()
