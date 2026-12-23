"""跨执行位置只读介质检查，禁止越界、链接、设备及可写子挂载。"""

from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import stat


def checked(path: Path, *, directory=False):
    mode = path.lstat().st_mode
    if (path.resolve(strict=True) != path or not path.is_absolute()
        or not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode))
        or not os.statvfs(path).f_flag & os.ST_RDONLY):
        raise ValueError("备份介质不是只读规范路径")
    return path


def digest(path):
    with checked(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def piece_digests(root, reference, pieces):
    checked(root, directory=True)
    hashes = {}
    for name, size in pieces:
        if (not re.fullmatch(re.escape(reference) + r"-[a-zA-Z0-9_.-]+", name)
            or name in hashes or size <= 0 or checked(root / name).stat().st_size != size):
            raise ValueError("备份片缺失或范围不符")
        hashes[name] = digest(root / name)
    if not hashes:
        raise ValueError("未找到备份片")
    return hashes


def check_tree(path):
    for child in checked(path, directory=True).iterdir():
        if child.is_dir():
            check_tree(child)
        else:
            checked(child)

def mysql_inventory_query(database):
    """以十六进制传输对象名，避免分隔符歧义。报告只保存集合摘要与计数。"""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,62}", database):
        raise ValueError("业务库名无效")
    return " UNION ALL ".join(
        f"SELECT {kind}, HEX(CONVERT({name} USING utf8mb4)) FROM information_schema.{table} "
        f"WHERE BINARY {schema}=BINARY '{database}'"
        for kind, name, table, schema in (
            ("TABLE_TYPE", "TABLE_NAME", "TABLES", "TABLE_SCHEMA"),
            ("'TRIGGER'", "TRIGGER_NAME", "TRIGGERS", "TRIGGER_SCHEMA"),
            ("'EVENT'", "EVENT_NAME", "EVENTS", "EVENT_SCHEMA"),
            ("ROUTINE_TYPE", "ROUTINE_NAME", "ROUTINES", "ROUTINE_SCHEMA"),
        )
    )


def mysql_inventory(rows):
    counts = dict.fromkeys(("BASE TABLE", "VIEW", "TRIGGER", "EVENT", "FUNCTION", "PROCEDURE"), 0)
    entries = set()
    for kind, name in rows:
        if kind not in counts or not re.fullmatch(r"(?:[A-F0-9]{2})+", name) or (kind, name) in entries:
            raise ValueError("对象清单无效")
        counts[kind] += 1
        entries.add((kind, name))
    if not counts["BASE TABLE"]:
        raise ValueError("没有可核验的业务表")
    return {"counts": counts, "digest": sha256(repr(sorted(entries)).encode()).hexdigest()}
