"""托管主机 SSH 配置。只有授权测试与显式绑定的用途能解析私钥。"""

from hashlib import sha256

from aiops_agent.application.errors import AIOpsApplicationError, resource_not_found, state_conflict, validation_failed
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError
from platform_core.contracts.aiops.host_ssh import (
    HostSshProfileCatalog, HostSshProfileSummary, ssh_host_key_fingerprint, validate_host_key,
)
from platform_core.contracts.aiops.resource_graph import SSH_HOST_RESOURCE_TYPES, compute_ssh_endpoint
from platform_core.identity import uuid7

HOST_SSH_METADATA = "host_ssh_metadata"
HOST_SSH_KEY = "host_ssh_private_key"
HOST_SSH_PIN = "oracle_ssh_host_pin"


class OracleSshHostKeyChanged(AIOpsManagedCredentialError):
    """已登记的主机身份冲突，不允许重新自动学习。"""


async def require_host_ssh_editor(uow, scope, actor_id, resource_id, *, lock=False):
    resource = await uow.business_systems.get_resource_scoped(**scope, resource_id=resource_id, lock=lock)
    if resource is None:
        raise resource_not_found("Managed Resource")
    if resource.resource_type_key not in SSH_HOST_RESOURCE_TYPES or resource.lifecycle_status != "ACTIVE":
        raise validation_failed("仅有效的物理服务器或虚拟机可以登记 SSH")
    group_id = resource.owner_group_id
    group = await uow.work_items.get_group(group_id=group_id, **scope) if group_id else None
    member = await uow.work_items.get_group_member(group_id=group_id, user_id=actor_id) if group and group.status == "ACTIVE" else None
    if not member or member.status != "ACTIVE":
        raise AIOpsApplicationError(
            code="OPS_SSH_HOST_GROUP_REQUIRED", message="只有主机技术责任组的有效成员可以管理或绑定此 SSH 配置", status_code=403,
        )
    return resource


def _endpoint(resource):
    return compute_ssh_endpoint(resource.resource_type_key, resource.attributes_json)


def _summary(profile_id, values, endpoint, host_key):
    current = bool(endpoint and endpoint.ssh_host == values["ssh_host"] and endpoint.ssh_port == int(values["ssh_port"]))
    return HostSshProfileSummary(
        profile_id=profile_id, revision=values["revision"], display_name=values["display_name"],
        username=values["username"], ssh_host=values["ssh_host"], ssh_port=int(values["ssh_port"]),
        fingerprint=ssh_host_key_fingerprint(host_key) if host_key else None, endpoint_current=current,
    )


async def host_ssh_metadata(uow, credentials, scope, resource_id, owner_group_id):
    rows = await credentials.list_catalog_metadata(
        uow=uow, scope=scope, credential_kind=HOST_SSH_METADATA, external_prefix=f"{resource_id}/",
    )
    return {key.split("/")[1]: values for key, values in rows if values["owner_group_id"] == str(owner_group_id)}


async def get_host_ssh_profiles(uow, credentials, scope, resource):
    endpoint = _endpoint(resource)
    rows = await host_ssh_metadata(uow, credentials, scope, resource.resource_id, resource.owner_group_id)
    pin = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_PIN, str(resource.resource_id))
    return HostSshProfileCatalog(endpoint=endpoint, resource_row_version=resource.row_version, profiles=tuple(
        _summary(profile_id, values, endpoint, pin["ssh_host_key"] if pin else values.get("ssh_host_key"))
        for profile_id, values in rows.items()
    ))


async def save_host_ssh_profile(uow, credentials, scope, actor_id, resource, request, now):
    if resource.row_version != request.expected_resource_version:
        raise state_conflict("主机资源已变更，请刷新后重试")
    endpoint = request.endpoint()
    old_endpoint = _endpoint(resource)
    profiles = await host_ssh_metadata(uow, credentials, scope, resource.resource_id, resource.owner_group_id)
    current = None
    if request.profile_id:
        current = profiles.get(str(request.profile_id))
        if not current or current["revision"] != request.expected_revision:
            raise state_conflict("SSH 配置已变更，请刷新后重试")
    elif len(profiles) >= 20:
        raise validation_failed("每台主机最多登记 20 套 SSH 身份")
    profile_id = request.profile_id or uuid7()
    external_key = f"{resource.resource_id}/{profile_id}"
    revision = sha256(uuid7().bytes).hexdigest()
    values = {
        "revision": revision, "owner_group_id": str(resource.owner_group_id), "display_name": request.display_name,
        "ssh_host": endpoint.ssh_host, "ssh_port": str(endpoint.ssh_port),
        "username": request.username,
    }
    if current and current.get("ssh_host_key"):
        # 保留已核验的旧身份；修改地址、端口或客户端私钥不能绕过主机校验。
        values["ssh_host_key"] = current["ssh_host_key"]
    if old_endpoint != endpoint:
        resource.attributes_json = {
            **(resource.attributes_json or {}), "ssh_address": endpoint.ssh_host, "ssh_port": endpoint.ssh_port,
        }
        resource.updated_by = actor_id
        resource.updated_at = now
    for kind, record in ((HOST_SSH_METADATA, values), (HOST_SSH_KEY, {
        "revision": revision, "private_key": request.private_key,
    })):
        await credentials.put(uow=uow, **scope, actor_id=actor_id, external_key=external_key, credential_kind=kind, values=record)


async def known_oracle_host_key(uow, credentials, scope, resource, binding_key=None):
    rows = await host_ssh_metadata(uow, credentials, scope, resource.resource_id, resource.owner_group_id)
    pin = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_PIN, str(resource.resource_id))
    # A human-confirmed rotation supersedes the older key copies in profiles and topology bindings.
    if pin and pin.get("source") == "confirmed_rotation":
        return pin["ssh_host_key"]
    keys = {item["ssh_host_key"] for item in rows.values() if item.get("ssh_host_key")}
    if binding_key:
        keys.add(binding_key)
    if pin:
        keys.add(pin["ssh_host_key"])
    if len(keys) > 1:
        raise OracleSshHostKeyChanged("此主机存在冲突的 SSH 身份")
    return next(iter(keys), None)


async def read_host_ssh_record(uow, credentials, scope, kind, key):
    row = await uow.managed_credentials.find(
        **scope, namespace="aiops", credential_kind=kind, external_key=key,
    )
    if row and row.status != "ACTIVE" and kind == HOST_SSH_PIN:
        raise OracleSshHostKeyChanged("此 SSH 主机登记身份不可用，不能自动覆盖")
    if not row or row.status != "ACTIVE":
        return None
    return await credentials.read(
        uow=uow, **scope, credential_id=row.credential_id, credential_kind=kind, external_key=key,
    )


async def resolve_host_ssh_test(uow, credentials, scope, host, request, *, read_identity=True):
    """Resolve only the authorized, saved profile. Never accept a probe address from the request."""
    endpoint = _endpoint(host)
    key = f"{host.resource_id}/{request.profile_id}"
    values = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_METADATA, key)
    if not values or values["owner_group_id"] != str(host.owner_group_id):
        raise resource_not_found("SSH Profile")
    if (values["revision"] != request.expected_revision or not endpoint
            or (endpoint.ssh_host, str(endpoint.ssh_port)) != (values["ssh_host"], values["ssh_port"])):
        raise state_conflict("SSH 配置或地址已变更，请刷新并保存后再测试")
    host_key = await known_oracle_host_key(uow, credentials, scope, host, values.get("ssh_host_key"))
    if not read_identity:
        return endpoint, host_key, values["username"], None
    secret = await read_host_ssh_record(uow, credentials, scope, HOST_SSH_KEY, key)
    if not secret or secret["revision"] != request.expected_revision:
        raise state_conflict("SSH 私钥已变更或不可用，请刷新配置")
    return endpoint, host_key, values["username"], secret["private_key"]


async def remember_host_ssh_test_key(uow, credentials, scope, actor_id, resource_id, request, endpoint, learned):
    # Share the resource lock and trusted record with Oracle backup preflight.
    host = await require_host_ssh_editor(uow, scope, actor_id, resource_id, lock=True)
    current_endpoint, current_key, _, _ = await resolve_host_ssh_test(uow, credentials, scope, host, request)
    if current_endpoint != endpoint:
        raise state_conflict("SSH 地址已变更，请刷新后再测试")
    if current_key is not None:
        if current_key != learned:
            raise OracleSshHostKeyChanged("此 SSH 主机已有不同的登记身份")
        return
    await credentials.put(
        uow=uow, **scope, actor_id=actor_id, external_key=host.resource_id,
        credential_kind=HOST_SSH_PIN, values={"ssh_host_key": validate_host_key(learned)},
    )


async def replace_host_ssh_key(uow, credentials, scope, host, actor_id, request, endpoint, learned):
    """Only call under the host lock, after the exact approved key authenticated."""
    current_endpoint, current_key, _, _ = await resolve_host_ssh_test(uow, credentials, scope, host, request)
    if (current_endpoint != endpoint or not current_key
            or ssh_host_key_fingerprint(current_key) != request.previous_fingerprint):
        raise state_conflict("原指纹或 SSH 配置已变化，请重新测试")
    if current_key == learned or ssh_host_key_fingerprint(learned) != request.observed_fingerprint:
        raise state_conflict("探测到的主机指纹已变化，请重新确认")
    await credentials.put(
        uow=uow, **scope, actor_id=actor_id, external_key=host.resource_id,
        credential_kind=HOST_SSH_PIN,
        values={"ssh_host_key": validate_host_key(learned), "source": "confirmed_rotation"},
    )
