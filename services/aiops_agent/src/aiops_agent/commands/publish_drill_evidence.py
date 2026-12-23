"""独立核验方的一次性交付入口。只消费受保护的资产/网络核验结果，绝不签发新的有效期。"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace
from uuid import UUID

from aiops_agent.adapters.drill_isolation import _trusted_snapshot, _verify


def collect(resource_id, inventory, *, machine, boot, namespace, now):
    """核验方给出宿主、三个已核实的挂载位置和原始证据期限；本机复测目录身份。"""
    doc = dict(inventory)
    mounts = doc.pop("mounts")
    identities = []
    for key in ("root", "data", "repository"):
        item = mounts[key]
        path = Path(item["path"])
        info = path.lstat()
        if (not path.is_absolute() or path.resolve(strict=True) != path or not stat.S_ISDIR(info.st_mode)
            or info.st_dev != item["device"] or info.st_ino != item["inode"]
            or bool(os.statvfs(path).f_flag & os.ST_RDONLY) != (key == "repository")):
            raise ValueError("实际目录、底层设备或挂载读写属性不匹配")
        identities.append((info.st_dev, info.st_ino))
    if Path(mounts["root"]["path"]) / "data" != Path(mounts["data"]["path"]):
        raise ValueError("演练数据目录不属于批准的工作区")
    doc["directories"] = [list(pair) for pair in identities]
    config = SimpleNamespace(machine_id=machine, destination_key=doc["destination"],
                             source_target_id=UUID(doc["target_id"]), os_user=doc["os_user"])
    _verify(doc, doc["scope"], resource_id, config, SimpleNamespace(identity=tuple(identities)),
            now=now, boot_id=boot, net_namespace=namespace)
    return doc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("resource_id", type=UUID)
    resource_id = parser.parse_args().resource_id
    if os.geteuid() != 0:
        parser.error("仅允许独立核验端管理员发布")
    source = Path("/run/aiops-drill-inventory") / f"{resource_id}.json"
    destination = Path("/run/aiops-drill-evidence")
    try:
        doc = collect(resource_id, _trusted_snapshot(source),
                      machine=Path("/etc/machine-id").read_text(encoding="ascii").strip(),
                      boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                      namespace=os.stat("/proc/self/ns/net").st_ino, now=time.time())
        directory = destination.lstat()
        if not stat.S_ISDIR(directory.st_mode) or directory.st_uid or directory.st_mode & 0o022:
            raise ValueError("发布目录不受系统管理员保护")
        with NamedTemporaryFile(dir=destination, mode="w", encoding="utf-8", delete=False) as output:
            json.dump(doc, output)
            output.flush()
            os.fchmod(output.fileno(), 0o644)
        os.replace(output.name, destination / source.name)
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        parser.error("独立核验结果无效、过期或与当前宿主及挂载冲突，未发布证明")


if __name__ == "__main__":
    main()
