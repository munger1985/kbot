"""主机资源的可选 SSH 配置。登记本身不授权任何执行用途。"""

from base64 import b64decode, b64encode
from hashlib import sha256
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, TypeAdapter, model_validator

from .resource_graph import ComputeSshEndpoint, compute_ssh_endpoint
from .types import AIOpsContract, UUIDv7

SshHostKey = Annotated[str, Field(pattern=r"^(?:ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa) [A-Za-z0-9+/]{20,8192}={0,2}$")]
SshProfileRevision = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


def validate_host_key(value: str) -> str:
    TypeAdapter(SshHostKey).validate_python(value)
    algorithm, _, encoded = value.partition(" ")
    raw = b64decode(encoded, validate=True)
    length = int.from_bytes(raw[:4], "big")
    if raw[4:4 + length] != algorithm.encode("ascii") or len(raw) <= 4 + length:
        raise ValueError("SSH 主机公钥格式无效")
    return value


def ssh_host_key_fingerprint(public_key: str) -> str:
    raw = b64decode(public_key.partition(" ")[2])
    return "SHA256:" + b64encode(sha256(raw).digest()).decode("ascii").rstrip("=")


class HostSshProfileInput(AIOpsContract):
    model_config = ConfigDict(hide_input_in_errors=True)
    display_name: str = Field(min_length=1, max_length=96, pattern=r"^\S(?:[^\r\n]*\S)?$")
    ssh_host: str
    ssh_port: int = Field(default=22, ge=1, le=65535, strict=True)
    username: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_.-]{0,63}$", repr=False)
    private_key: str = Field(
        min_length=1, max_length=16384, repr=False, json_schema_extra={"writeOnly": True},
        pattern=r"^-----BEGIN OPENSSH PRIVATE KEY-----\r?\n[A-Za-z0-9+/=\r\n]+-----END OPENSSH PRIVATE KEY-----\s*$",
    )
    profile_id: UUIDv7 | None = None
    expected_revision: SshProfileRevision | None = None
    expected_resource_version: int = Field(ge=1, strict=True)

    @model_validator(mode="after")
    def check_profile(self):
        if self.username == "root":
            raise ValueError("请输入非 root SSH 专用账号")
        if (self.profile_id is None) != (self.expected_revision is None):
            raise ValueError("修改 SSH 配置须指定配置及版本")
        self.endpoint()
        return self

    def endpoint(self) -> ComputeSshEndpoint:
        return compute_ssh_endpoint("PHYSICAL_SERVER", {"ssh_address": self.ssh_host, "ssh_port": self.ssh_port})


class HostSshProfileSummary(AIOpsContract):
    profile_id: UUIDv7
    revision: SshProfileRevision
    display_name: str
    username: str
    ssh_host: str
    ssh_port: int
    fingerprint: str | None = None
    endpoint_current: bool = True


class HostSshProfileCatalog(AIOpsContract):
    endpoint: ComputeSshEndpoint | None
    resource_row_version: int
    profiles: tuple[HostSshProfileSummary, ...]


class HostSshConnectionTest(AIOpsContract):
    profile_id: UUIDv7
    expected_revision: SshProfileRevision


HostSshConnectionStatus = Literal[
    "CONNECTED", "HOST_KEY_CHANGED", "AUTH_FAILED", "UNREACHABLE", "TIMEOUT", "UNAVAILABLE",
]


class HostSshConnectionResult(AIOpsContract):
    status: HostSshConnectionStatus
    fingerprint: str | None = None


HostSshFingerprint = Annotated[str, Field(pattern=r"^SHA256:[A-Za-z0-9+/]{43}$")]


class HostSshKeyPreview(AIOpsContract):
    previous_fingerprint: HostSshFingerprint
    observed_fingerprint: HostSshFingerprint


class HostSshKeyReplacement(HostSshConnectionTest, HostSshKeyPreview):
    confirmed_change: Literal[True]


class OracleSshProfileBind(AIOpsContract):
    host_resource_id: UUIDv7
    profile_id: UUIDv7
    expected_revision: SshProfileRevision
