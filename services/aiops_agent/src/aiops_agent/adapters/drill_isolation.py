"""读取独立基础设施核验端发布的短效证明。执行用户、表单及计划均无权签发。"""

import json
import os
import re
from pathlib import Path
import stat
import time

from aiops_agent.adapters.local_drill import IsolationEvidence
from aiops_agent.application.data_protection_execution import DrillRejected


def _trusted_snapshot(path):
    # 只有系统管理的固定目录可以交付证明，拒绝链接、可写父目录和非常规文件。
    for parent in path.parents:
        info = parent.lstat()
        if info.st_uid or info.st_mode & 0o022 or not stat.S_ISDIR(info.st_mode):
            raise ValueError
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if info.st_uid or info.st_mode & 0o022 or not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
            raise ValueError
        return json.loads(stream.read(65537))


def _ids(values):
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError
    if any(v != v.strip() for v in values):
        raise ValueError
    return {v.casefold() for v in values}


def _docker_namespaces(record):
    # 完整容器 ID 由独立资产核验方关联；执行端复测 Linux 命名空间，不能只比较容器名。
    container = record.get("docker_id")
    if not isinstance(container, str) or not re.fullmatch("[0-9a-f]{64}", container):
        raise ValueError
    namespaces = {key: record.get(f"{key}_namespace") for key in ("net", "mnt", "pid", "ipc")}
    if any(type(value) is not int or value <= 0 for value in namespaces.values()):
        raise ValueError
    return namespaces


def _verify_docker_pair(doc, node):
    local = _docker_namespaces(doc)
    source = _docker_namespaces(node)
    if doc["docker_id"] == node["docker_id"] or node.get("boot_id") != doc["boot_id"]:
        raise ValueError
    for key, inode in local.items():
        if inode == source[key] or inode != os.stat(f"/proc/self/ns/{key}").st_ino:
            raise ValueError


def _verify(doc, scope, resource_id, config, site, *, now, boot_id, net_namespace):
    # 独立核验端提供底层宿主与卷标识。设备号和 inode 仅用于防止本机挂载被替换。
    if (doc["version"] != 1 or doc["purpose"] != "isolated-restore"
        or doc["scope"] != {k: str(v) for k, v in scope.items()}
        or doc["resource_id"] != str(resource_id) or doc["target_id"] != str(config.source_target_id)
        or doc["machine_id"] != config.machine_id or doc["boot_id"] != boot_id
        or doc["destination"] != config.destination_key or doc["os_user"] != config.os_user
        or doc["directories"] != [list(pair) for pair in site.identity]
        or doc["net_namespace"] != net_namespace or doc["network_policy"] != "deny-production-egress"
        or doc["inventory_complete"] is not True or doc["dedicated"] is not True
        or not (now - 300 <= doc["issued_at"] <= now < doc["expires_at"] <= doc["issued_at"] + 300)):
        raise ValueError
    production = doc["production"]
    if not isinstance(production, list) or not production or not any(p["role"] == "PRIMARY" for p in production):
        raise ValueError
    hosts = _ids(doc["host_chain"])
    volumes = _ids(doc["write_volumes"])
    repository = _ids(doc["repository_volumes"])
    if volumes & repository or site.identity[2][0] in {site.identity[0][0], site.identity[1][0]}:
        raise ValueError
    for node in production:
        source_hosts = _ids(node["host_chain"])
        if not node["machine_id"] or (volumes | repository) & _ids(node["data_volumes"]):
            raise ValueError
        if hosts & source_hosts:
            # 仅同一内核上的独立 Docker 容器例外；共享上层宿主的不同 VM 不适用。
            if hosts != source_hosts:
                raise ValueError
            _verify_docker_pair(doc, node)
        elif (node["machine_id"] == config.machine_id or node.get("boot_id") == boot_id
              or (doc.get("docker_id") and doc["docker_id"] == node.get("docker_id"))):
            raise ValueError
    return IsolationEvidence(config.machine_id, site.identity, True, True, True)


async def probe_isolation(scope, resource_id, config, site):
    try:
        path = Path("/run/aiops-drill-evidence") / f"{resource_id}.json"
        return _verify(
            _trusted_snapshot(path), scope, resource_id, config, site,
            now=time.time(), boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            net_namespace=os.stat("/proc/self/ns/net").st_ino,
        )
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        raise DrillRejected("隔离证据缺失、过期或与实际执行环境冲突", code="ISOLATION_UNVERIFIED") from None
