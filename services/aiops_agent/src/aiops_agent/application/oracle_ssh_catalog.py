"""Oracle SSH 主机和登录身份目录；元数据与私钥分别托管。"""

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from uuid import UUID

from aiops_agent.application.data_protection_preflight import backup_preflight_state
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.application.host_ssh_profiles import (
    HOST_SSH_KEY, HOST_SSH_METADATA, HOST_SSH_PIN, OracleSshHostKeyChanged, get_host_ssh_profiles,
    known_oracle_host_key, read_host_ssh_record, require_host_ssh_editor,
)
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError
from platform_core.contracts.aiops.data_protection import (
    MANAGED_BACKUP_WORKER, OracleSshCatalog, OracleSshHostCandidate, OracleSshHostOption, OracleSshIdentityOption, OracleSshProfileBinding,
    ProtectionBackupIdentityInput, ProtectionPlanSettings,
)
from platform_core.contracts.aiops.host_ssh import ssh_host_key_fingerprint
from platform_core.contracts.aiops.resource_graph import ComputeSshEndpoint, SSH_HOST_RESOURCE_TYPES, compute_ssh_endpoint
from platform_core.identity import uuid7


_HOST = "protection_ssh_host"
_LOGIN = "protection_ssh_login_metadata"
_SECRET = "protection_ssh_login_key"
_HOST_ERROR = "所选 SSH 主机不是当前数据库已绑定且已配置 SSH 入口的宿主机，请检查业务系统拓扑和主机配置"


async def topology_ssh_host_ids(uow, credentials, scope, host_resource_id):
    rows = await credentials.list_catalog_metadata(uow=uow, scope=scope, credential_kind=_HOST, external_prefix="")
    return {key.split("/")[1] for key, values in rows if values.get("host_resource_id") == str(host_resource_id)}


@dataclass(frozen=True)
class _SshConnection:
    ssh_host: str
    ssh_port: int
    ssh_host_key: str | None
    host_resource_id: UUID | None = None


async def bound_ssh_hosts(uow, scope, resource_id):
    """沿已确认的承载边查找执行 Oracle 的裸机或虚拟机，不拼接不同系统的路径。"""
    pending = deque([(resource_id, None, 0)])
    seen = set()
    hosts = {}
    budget = 128
    while pending:
        workload, system, depth = pending.popleft()
        if (workload, system) in seen:
            continue
        if not budget or depth >= 6:
            return {}, True
        seen.add((workload, system))
        rows = await uow.business_systems.list_workload_host_rows(
            **scope, resource_id=workload, business_system_id=system, limit=budget + 1,
        )
        if len(rows) > budget:
            return {}, True
        budget -= len(rows)
        for host, owning_system in rows:
            if host.resource_type_key in {"CONTAINER", "POD"}:
                pending.append((host.resource_id, owning_system, depth + 1))
            elif host.resource_type_key in SSH_HOST_RESOURCE_TYPES:
                try:
                    endpoint = compute_ssh_endpoint(host.resource_type_key, host.attributes_json)
                except ValueError:
                    endpoint = None
                hosts[str(host.resource_id)] = OracleSshHostCandidate(
                    host_resource_id=host.resource_id, display_name=host.display_name,
                    **({**endpoint.model_dump(), "endpoint_revision": _endpoint_digest(endpoint)} if endpoint else {}),
                )
    return hosts, False


async def _active(uow, scope, kind, key):
    row = await uow.managed_credentials.find(
        **scope, namespace="aiops", credential_kind=kind, external_key=key,
    )
    return row if row and row.status == "ACTIVE" else None


def _host_option(host_id, host, public_key, *, profile_key=None, profile_revision=None):
    return OracleSshHostOption(
        host_id=host_id, host_resource_id=host.host_resource_id, display_name=host.display_name,
        ssh_host=host.ssh_host, ssh_port=host.ssh_port, fingerprint=ssh_host_key_fingerprint(public_key) if public_key else None,
        profile_id=profile_key.split("/")[1] if profile_key else None, profile_revision=profile_revision,
    )


def _endpoint_digest(host):
    return sha256(f"{host.ssh_host}\n{host.ssh_port}".encode()).hexdigest()


def _match_host(candidates, values):
    host = candidates.get(values.get("host_resource_id"))
    return host if host and host.endpoint_revision and values.get("endpoint_digest") == host.endpoint_revision else None


async def list_ssh_catalog(uow, credentials, scope, group_id, resource_id, *, actor_id=None):
    candidates, truncated = await bound_ssh_hosts(uow, scope, resource_id)
    if actor_id is not None:
        for key, candidate in candidates.items():
            if not candidate.endpoint_revision:
                continue
            try:
                host = await require_host_ssh_editor(uow, scope, actor_id, candidate.host_resource_id)
            except AIOpsApplicationError as exc:
                if exc.status_code not in {403, 404, 422}:
                    raise
                continue
            profiles = await get_host_ssh_profiles(uow, credentials, scope, host)
            candidates[key] = candidate.model_copy(update={
                "ssh_profiles": tuple(item for item in profiles.profiles if item.endpoint_current),
            })
    async def metadata(kind):
        return await credentials.list_catalog_metadata(
            uow=uow, scope=scope, credential_kind=kind, external_prefix=f"{group_id}/",
        )

    hosts = []
    for key, values in await metadata(_HOST) if candidates else ():
        if (host := _match_host(candidates, values)) and await _current_profile(uow, credentials, scope, host, values):
            pin = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_PIN, str(host.host_resource_id))
            hosts.append(_host_option(
                UUID(key.split("/")[1]), host, pin["ssh_host_key"] if pin else values.get("ssh_host_key"),
                profile_key=values.get("profile_key"), profile_revision=values.get("profile_revision"),
            ))
    host_ids = {str(host.host_id) for host in hosts}
    identities = []
    for key, values in await metadata(_LOGIN) if host_ids else ():
        _, host_id, login_id = key.split("/")
        if host_id in host_ids:
            identities.append(OracleSshIdentityOption(host_id=host_id, identity_id=login_id, **values))
    return OracleSshCatalog(
        candidates=sorted(candidates.values(), key=lambda item: (item.display_name.casefold(), str(item.host_resource_id))),
        topology_truncated=truncated,
        hosts=sorted(hosts, key=lambda item: (item.display_name.casefold(), str(item.host_id))),
        identities=sorted(identities, key=lambda item: (item.display_name.casefold(), str(item.identity_id))),
    )


async def _current_profile(uow, credentials, scope, candidate, host_values):
    profile_key = host_values.get("profile_key")
    if not profile_key:
        return True
    host = await uow.business_systems.get_resource_scoped(**scope, resource_id=candidate.host_resource_id)
    if host is None or host.lifecycle_status != "ACTIVE" or not profile_key.startswith(f"{host.resource_id}/"):
        return False
    values = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_METADATA, profile_key)
    return bool(values and values["revision"] == host_values["profile_revision"]
                and values["owner_group_id"] == str(host.owner_group_id))


async def bind_ssh_profile(uow, credentials, scope, group_id, actor_id, resource_id, request):
    candidates, _ = await bound_ssh_hosts(uow, scope, resource_id)
    candidate = candidates.get(str(request.host_resource_id))
    if not candidate or not candidate.endpoint_revision:
        raise AIOpsManagedCredentialError(_HOST_ERROR)
    host = await require_host_ssh_editor(uow, scope, actor_id, request.host_resource_id, lock=True)
    endpoint = compute_ssh_endpoint(host.resource_type_key, host.attributes_json)
    profile_key = f"{host.resource_id}/{request.profile_id}"
    values = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_METADATA, profile_key)
    if (not values or values["owner_group_id"] != str(host.owner_group_id)
            or values["revision"] != request.expected_revision
            or not endpoint or _endpoint_digest(endpoint) != candidate.endpoint_revision
            or (endpoint.ssh_host, str(endpoint.ssh_port)) != (values["ssh_host"], values["ssh_port"])):
        raise AIOpsManagedCredentialError("主机 SSH 配置已变更，请刷新并选择已核验的配置")

    # 只有 Oracle 创建的责任组绑定可解析此版本；计划及目录均不存私钥。
    host_id, login_id = uuid7(), uuid7()
    host_key = f"{group_id}/{host_id}"
    login_key = f"{host_key}/{login_id}"
    login = {"display_name": values["display_name"], "username": values["username"]}
    public_key = await known_oracle_host_key(uow, credentials, scope, host)
    for kind, external_key, record in (
        (_HOST, host_key, {
            "host_resource_id": str(candidate.host_resource_id), "endpoint_digest": candidate.endpoint_revision,
            "profile_key": profile_key, "profile_revision": values["revision"],
            **({"ssh_host_key": public_key} if public_key else {}),
        }),
        (_LOGIN, login_key, login),
        (_SECRET, login_key, {"profile_key": profile_key, "profile_revision": values["revision"], "username": values["username"]}),
    ):
        await credentials.put(uow=uow, **scope, actor_id=actor_id, external_key=external_key, credential_kind=kind, values=record)
    return OracleSshProfileBinding(
        host=_host_option(host_id, candidate, public_key, profile_key=profile_key, profile_revision=values["revision"]),
        identity=OracleSshIdentityOption(host_id=host_id, identity_id=login_id, **login),
    )


async def ssh_catalog_binding(uow, scope, group_id, execution):
    if not group_id:
        return None
    host_key = f"{group_id}/{execution.ssh_host_id}"
    login_key = f"{host_key}/{execution.ssh_identity_id}"
    host = await _active(uow, scope, _HOST, host_key)
    login = await _active(uow, scope, _LOGIN, login_key) if host else None
    secret = await _active(uow, scope, _SECRET, login_key) if login else None
    return (host, secret) if secret else None


async def _read_host_connection(uow, credentials, scope, resource_id, row, *, allow_legacy=False, lock_host=False):
    if not row:
        raise AIOpsManagedCredentialError(_HOST_ERROR)
    values = await credentials.read(
        uow=uow, **scope, credential_id=row.credential_id, credential_kind=_HOST, external_key=row.external_key,
    )
    if allow_legacy and "host_resource_id" not in values:
        # 仅已保存的旧登记继续运行；不自动将地址映射到拓扑，也不允许新计划引用。
        endpoint = ComputeSshEndpoint(ssh_host=values["ssh_host"], ssh_port=int(values["ssh_port"]))
        return _SshConnection(endpoint.ssh_host, endpoint.ssh_port, values["ssh_host_key"])
    candidates, _ = await bound_ssh_hosts(uow, scope, resource_id)
    host = _match_host(candidates, values)
    if not host:
        raise AIOpsManagedCredentialError(_HOST_ERROR)
    if not await _current_profile(uow, credentials, scope, host, values):
        raise AIOpsManagedCredentialError("主机 SSH 配置已变更，请在 Oracle 备份配置中重新绑定")
    resource = await uow.business_systems.get_resource_scoped(**scope, resource_id=host.host_resource_id, lock=lock_host)
    if not resource or resource.lifecycle_status != "ACTIVE":
        raise AIOpsManagedCredentialError(_HOST_ERROR)
    key = await known_oracle_host_key(uow, credentials, scope, resource, values.get("ssh_host_key"))
    return _SshConnection(host.ssh_host, host.ssh_port, key, host.host_resource_id)


async def require_topology_ssh_binding(uow, credentials, scope, group_id, resource_id, execution):
    rows = await ssh_catalog_binding(uow, scope, group_id, execution)
    if not rows:
        raise AIOpsManagedCredentialError("所选 SSH 主机或登录身份不可用，或不属于当前 Target 责任组及主机")
    await _read_host_connection(uow, credentials, scope, resource_id, rows[0], lock_host=True)


async def has_current_ssh_binding(uow, credentials, scope, group_id, resource_id, execution):
    rows = await ssh_catalog_binding(uow, scope, group_id, execution)
    if not rows:
        return False
    try:
        await _read_host_connection(uow, credentials, scope, resource_id, rows[0], allow_legacy=True)
    except AIOpsManagedCredentialError:
        return False
    return True


async def resolve_ssh_binding(uow, credentials, scope, group_id, resource_id, execution):
    group = await uow.work_items.get_group(group_id=group_id, **scope) if group_id else None
    rows = await ssh_catalog_binding(uow, scope, group_id, execution) if group and group.status == "ACTIVE" else None
    if not rows:
        raise AIOpsManagedCredentialError("SSH 登记项不可用")
    host, secret = rows
    host_details = await _read_host_connection(uow, credentials, scope, resource_id, host, allow_legacy=True)
    values = await credentials.read(
        uow=uow, **scope, credential_id=secret.credential_id, credential_kind=_SECRET, external_key=secret.external_key,
    )
    if profile_key := values.get("profile_key"):
        profile_key_values = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_KEY, profile_key)
        if not profile_key_values or profile_key_values["revision"] != values["profile_revision"]:
            raise AIOpsManagedCredentialError("主机 SSH 私钥已变更，请重新绑定并通过备份预检")
        values = {"auth_mode": "SSH_PRIVATE_KEY", "username": values["username"], "private_key": profile_key_values["private_key"]}
    identity = ProtectionBackupIdentityInput.model_validate(values)
    if identity.auth_mode != "SSH_PRIVATE_KEY":
        raise AIOpsManagedCredentialError("SSH 登录身份不可用")
    revision = f"{group_id}/{execution.ssh_host_id}/{execution.ssh_identity_id}/{host.nonce.hex()}/{secret.nonce.hex()}"
    return host_details, identity, revision


async def remember_oracle_host_key(uow, credentials, scope, resource_id, request_id, settings, source, connection, revision):
    """预检通过后才登记。锁住主机资源，首个成功请求获准，冲突不覆盖。"""
    plan = await uow.protection_plans.get(**scope, resource_id=resource_id, lock=True)
    request = ((plan.approval_json or {}).get("BACKUP_REQUEST", {}) if plan else {})
    if (not plan or request.get("id") != request_id
            or request.get("worker_id") != MANAGED_BACKUP_WORKER or request.get("target_id") != str(source.target_id)
            or backup_preflight_state(request, datetime.now(UTC))[0] != "PENDING"
            or ProtectionPlanSettings.from_record(plan.settings_json) != settings):
        raise AIOpsManagedCredentialError("备份预检请求已变化")
    host = await uow.business_systems.get_resource_scoped(**scope, resource_id=connection.host_resource_id, lock=True)
    target = await uow.targets.get_scoped(target_id=source.target_id, domain_id=scope["domain_id"])
    if (not host or not target or target.row_version != source.revision
            or ("tenant_id" in scope and target.tenant_id != scope["tenant_id"])):
        raise AIOpsManagedCredentialError("备份资源已变化")
    current, _, current_revision = await resolve_ssh_binding(
        uow, credentials, scope, target.responsibility_group_id, resource_id, settings.backup_execution,
    )
    if (current_revision != revision or current.host_resource_id != connection.host_resource_id
            or (current.ssh_host, current.ssh_port) != (connection.ssh_host, connection.ssh_port)):
        raise AIOpsManagedCredentialError("备份 SSH 绑定已变化")
    if current.ssh_host_key and current.ssh_host_key != connection.ssh_host_key:
        raise OracleSshHostKeyChanged("此 SSH 主机已有不同的登记身份")
    if not current.ssh_host_key:
        actor_id = request["actor_id"]
        await credentials.put(
            uow=uow, **scope, actor_id=UUID(actor_id) if "tenant_id" in scope else actor_id,
            external_key=host.resource_id, credential_kind=HOST_SSH_PIN, values={"ssh_host_key": connection.ssh_host_key},
        )
