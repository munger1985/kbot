"""固定 OpenSSH 通道：仅调用 DBA 安装的 Oracle 服务端备份入口。"""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
import os
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory

from aiops_agent.adapters.oracle_backup_target import oracle_backup_target_identity
from aiops_agent.application.data_protection_backup import backup_storage_key, backup_template, render_work_backup
from aiops_agent.application.data_protection_execution import BackupArtifact, DrillRejected
from aiops_agent.application.data_protection_jobs import ApprovedProtection, BackupResult, _snapshot_binding
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected, describe_backup_issues
from aiops_agent.application.host_ssh_profiles import OracleSshHostKeyChanged
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError
from aiops_agent.application.oracle_ssh_catalog import remember_oracle_host_key, resolve_ssh_binding
from aiops_agent.application.oracle_source_backup import (
    ORACLE_SSH_COMMAND, ORACLE_SSH_CREDENTIAL_KIND, ORACLE_SSH_PROTOCOL, matching_oracle_source,
    oracle_source_backup, validate_oracle_source_settings,
)
from platform_core.contracts.aiops.data_protection import (
    MANAGED_BACKUP_WORKER, OracleBackupDiscovery, ProtectionBackupIdentityInput,
)
from platform_core.contracts.aiops.host_ssh import HostSshConnectionStatus, validate_host_key
from platform_core.identity import uuid7


_HOST_ALIAS = "aiops-oracle-backup"
_SSH_OPTIONS = (
    "-F", "/dev/null", "-T",
    "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none",
    "-o", "PreferredAuthentications=publickey", "-o", "ClearAllForwardings=yes", "-o", "ControlMaster=no",
    "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no", "-o", "CheckHostIP=no",
    "-o", "GlobalKnownHostsFile=/dev/null", "-o", "HashKnownHosts=no", "-o", f"HostKeyAlias={_HOST_ALIAS}",
    "-o", "ConnectTimeout=5", "-o", "ConnectionAttempts=1",
    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
)


def _write_private(path, value):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as file:
        file.write(value)


def _ssh_options(learning):
    return tuple("StrictHostKeyChecking=accept-new" if learning and item == "StrictHostKeyChecking=yes" else item
                 for item in _SSH_OPTIONS)


async def probe_host_ssh(endpoint, *, host_key, username, private_key) -> tuple[HostSshConnectionStatus, str | None]:
    """Test login or preview a public key without opening a remote session."""
    discovery_only = private_key is None
    if discovery_only and host_key is not None:
        return "UNAVAILABLE", None
    try:
        with TemporaryDirectory(prefix="aiops-ssh-test-") as directory:
            path = Path(directory)
            pin, ssh_log, key = path / "known_hosts", path / "ssh.log", path / "key"
            _write_private(pin, f"{_HOST_ALIAS} {validate_host_key(host_key)}\n" if host_key else "")
            _write_private(ssh_log, "")
            if discovery_only:
                # The preview must not use a client identity or open a remote session.
                identity_options = ("-o", "PubkeyAuthentication=no")
            else:
                _write_private(key, private_key.replace("\r\n", "\n").strip() + "\n")
                identity_options = ("-i", str(key))
            # Keep client diagnostics separate from the server banner and never expose either in the API.
            process = await asyncio.create_subprocess_exec(
                "/usr/bin/ssh", *_ssh_options(host_key is None), "-N", "-n", "-v", "-E", str(ssh_log),
                "-o", f"UserKnownHostsFile={pin}", *identity_options,
                "-p", str(endpoint.ssh_port), "-l", username, "--", endpoint.ssh_host,
                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                async with asyncio.timeout(7):
                    while True:
                        if discovery_only and pin.stat().st_size:
                            return "CONNECTED", _learned_host_key(pin)
                        with ssh_log.open("rb") as stream:
                            lines = stream.read(16385).splitlines()
                        for line in lines:
                            if not discovery_only and (fullmatch(rb'Authenticated to .+ using "publickey"\.', line)
                                                       or line == b"debug1: Authentication succeeded (publickey)."):
                                return "CONNECTED", _learned_host_key(pin) if host_key is None else None
                            if host_key and line == b"@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @":
                                return "HOST_KEY_CHANGED", None
                        if process.returncode is not None:
                            if any(b": Permission denied (" in line for line in lines):
                                return "AUTH_FAILED", None
                            if any(b"Connection timed out" in line for line in lines):
                                return "TIMEOUT", None
                            if host_key and any(b"Host key verification failed" in line for line in lines):
                                return "HOST_KEY_CHANGED", None
                            return "UNREACHABLE", None
                        await asyncio.sleep(0.05)
            finally:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.wait()
    except TimeoutError:
        return "TIMEOUT", None
    except (OSError, ValueError):
        return "UNAVAILABLE", None


async def _read_limited(stream, limit):
    output = bytearray()
    while chunk := await stream.read(512):
        output += chunk
        if len(output) > limit:
            raise ValueError("SSH 入口返回非约定内容")
    return bytes(output)


def _learned_host_key(pin):
    with pin.open(encoding="ascii") as file:
        line = file.read(8400).rstrip("\n")
    host, _, key = line.partition(" ")
    if host != _HOST_ALIAS:
        raise ValueError("SSH 主机登记结果无效")
    return validate_host_key(key)


async def _ssh(execution, identity, request):
    learning = execution.ssh_host_key is None
    if learning and not request.startswith(f"{ORACLE_SSH_PROTOCOL} DISCOVER "):
        raise ValueError("只允许在首次备份预检时学习 SSH 主机身份")
    with TemporaryDirectory(prefix="aiops-oracle-ssh-") as directory:
        key = Path(directory) / "key"
        pin = Path(directory) / "known_hosts"
        _write_private(key, identity.private_key.replace("\r\n", "\n").strip() + "\n")
        _write_private(pin, "" if learning else f"{_HOST_ALIAS} {execution.ssh_host_key}\n")
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/ssh", *_ssh_options(learning), "-o", f"UserKnownHostsFile={pin}",
            "-i", str(key), "-p", str(execution.ssh_port), "-l", identity.username,
            "--", execution.ssh_host, ORACLE_SSH_COMMAND,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        streams = (
            asyncio.create_task(_read_limited(process.stdout, 512)),
            asyncio.create_task(_read_limited(process.stderr, 8192)),
        )
        try:
            try:
                process.stdin.write(request.encode("ascii"))
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            process.stdin.close()
            output, stderr = await asyncio.gather(*streams)
            code = await process.wait()
            if not learning and code == 255 and b"REMOTE HOST IDENTIFICATION HAS CHANGED!" in stderr:
                raise OracleSshHostKeyChanged("SSH 主机指纹已变化")
            return code, output.decode("ascii"), _learned_host_key(pin) if learning and code == 0 else None
        finally:
            for stream in streams:
                stream.cancel()
            await asyncio.gather(*streams, return_exceptions=True)
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await asyncio.gather(process.stdout.read(), process.stderr.read(), process.wait())


async def _call(run, execution, identity, source, run_id, *, mode, observed=None):
    dbid = observed.dbid if observed else "-"
    sid = observed.oracle_sid if observed else "-"
    try:
        code, output, learned = await run(
            execution, identity, f"{ORACLE_SSH_PROTOCOL} {mode} {source.profile} {run_id} {dbid} {sid}\n",
        )
    except OracleSshHostKeyChanged:
        raise BackupPreflightRejected(("ORACLE_SSH_HOST_KEY_CHANGED",)) from None
    except (OSError, ValueError):
        raise BackupPreflightRejected(("ORACLE_SSH_UNAVAILABLE",)) from None
    prefix = f"{ORACLE_SSH_PROTOCOL}|{source.profile}|{run_id}|"
    if not output.startswith(prefix) or not output.endswith("\n") or output.count("\n") != 1:
        raise BackupPreflightRejected(("ORACLE_SSH_UNAVAILABLE",))
    result = output[len(prefix):-1]
    if code == 0 and mode == "DISCOVER":
        try:
            action, dbid, unique_name, sid, pdb_dbid, guid = result.split("|")
            if action != "DISCOVERED":
                raise ValueError
            return OracleBackupDiscovery(
                profile=source.profile, dbid=int(dbid), db_unique_name=unique_name, oracle_sid=sid,
                pdb_dbid=int(pdb_dbid) if pdb_dbid != "-" else None, pdb_guid=guid if guid != "-" else None,
            ), learned
        except ValueError:
            raise BackupPreflightRejected(("ORACLE_SSH_UNAVAILABLE",)) from None
    if code == 0 and mode == "PRECHECK" and result == "READY":
        return None
    if code == 0 and mode == "BACKUP" and fullmatch(r"VERIFIED\|[0-9a-f]{64}", result):
        return result.partition("|")[2]
    if (code == 1 and fullmatch(r"[A-Z_]{1,64}", result) and not result.startswith("ORACLE_SSH_HOST_KEY_")
            and describe_backup_issues(result)):
        raise BackupPreflightRejected((result,))
    raise BackupPreflightRejected(("ORACLE_SSH_UNAVAILABLE",))


class OracleSshBackup:
    def __init__(self, *, uow_factory, credentials, run=_ssh, observe=oracle_backup_target_identity):
        self._uow_factory = uow_factory
        self._credentials = credentials
        self._run = run
        self._observe = observe

    async def _binding(self, scope, resource_id, settings):
        async with self._uow_factory() as uow:
            resource = await uow.business_systems.get_resource_scoped(resource_id=resource_id, **scope)
            if not resource or resource.resource_type_key != "DATABASE" or resource.lifecycle_status != "ACTIVE":
                raise BackupPreflightRejected(("BACKUP_SOURCE_MISMATCH",))
            profile = await uow.business_systems.get_database_profile(resource_id)
            target = await uow.targets.get_scoped(target_id=profile.target_id, domain_id=scope["domain_id"]) if profile else None
            if not target or ("tenant_id" in scope and target.tenant_id != scope["tenant_id"]):
                raise BackupPreflightRejected(("BACKUP_SOURCE_MISMATCH",))
            try:
                validate_oracle_source_settings(target, settings)
            except ValueError:
                raise BackupPreflightRejected(("BACKUP_PARAMETERS_MISSING",)) from None
            execution = settings.backup_execution
            if execution.ssh_host_id:
                try:
                    host, identity, revision = await resolve_ssh_binding(
                        uow, self._credentials, scope, target.responsibility_group_id, resource_id, execution,
                    )
                except OracleSshHostKeyChanged:
                    raise BackupPreflightRejected(("ORACLE_SSH_HOST_KEY_CHANGED",)) from None
                except (ValueError, KeyError, TypeError):
                    raise BackupPreflightRejected(("ORACLE_SSH_CREDENTIAL_REQUIRED",)) from None
                anchor = await self._observe(uow=uow, credentials=self._credentials, scope=scope, target=target)
                return oracle_source_backup(target, resource_id, settings, anchor), host, identity, revision
            row = await uow.managed_credentials.find(
                **scope, namespace="aiops", credential_kind=ORACLE_SSH_CREDENTIAL_KIND, external_key=str(resource_id),
            )
            if row is None or row.status != "ACTIVE":
                raise BackupPreflightRejected(("ORACLE_SSH_CREDENTIAL_REQUIRED",))
            try:
                identity = ProtectionBackupIdentityInput.model_validate(await self._credentials.read(
                    **scope, uow=uow, credential_id=row.credential_id, credential_kind=ORACLE_SSH_CREDENTIAL_KIND,
                    external_key=resource_id,
                ))
            except (ValueError, AIOpsManagedCredentialError):
                raise BackupPreflightRejected(("ORACLE_SSH_CREDENTIAL_REQUIRED",)) from None
            if identity.auth_mode != "SSH_PRIVATE_KEY":
                raise BackupPreflightRejected(("ORACLE_SSH_CREDENTIAL_REQUIRED",))
            revision = row.nonce.hex()
            anchor = await self._observe(uow=uow, credentials=self._credentials, scope=scope, target=target)
            source = oracle_source_backup(target, resource_id, settings, anchor)
        return source, settings.backup_execution, identity, revision

    def _approval(self, source, execution, revision, settings, observed):
        preset = backup_template(settings.tool, source.version)
        pdb = source.pdb_name if settings.oracle_backup_scope == "PDB" else None
        frozen = sha256(repr((
            source.profile, execution.ssh_host, execution.ssh_port, execution.ssh_host_key, revision,
        )).encode()).hexdigest()
        return ApprovedProtection(
            source.target_id, source.revision, settings.tool, preset.key, preset.revision, backup_storage_key(settings),
            source.version, execution_identity=frozen, oracle_pdb_name=pdb,
            oracle_pdb_guid=observed.pdb_guid.upper() if pdb else None, backup_worker_id=MANAGED_BACKUP_WORKER,
            source_identity={key: str(value) for key, value in observed.model_dump(exclude_none=True).items()},
        )

    async def preflight(self, scope, resource_id, settings, *, enrollment_request_id=None):
        source, execution, identity, revision = await self._binding(scope, resource_id, settings)
        learning = execution.ssh_host_key is None
        if learning and (not enrollment_request_id or not getattr(execution, "host_resource_id", None)):
            raise BackupPreflightRejected(("ORACLE_SSH_HOST_KEY_UNREGISTERED",))
        try:
            async with asyncio.timeout(12):
                observed, learned_key = await _call(self._run, execution, identity, source, uuid7(), mode="DISCOVER")
                if not matching_oracle_source(source, settings, observed):
                    raise BackupPreflightRejected(("BACKUP_SOURCE_MISMATCH",))
                if learning:
                    try:
                        execution = replace(execution, ssh_host_key=validate_host_key(learned_key))
                    except (ValueError, TypeError, AttributeError):
                        raise BackupPreflightRejected(("ORACLE_SSH_UNAVAILABLE",)) from None
                await _call(self._run, execution, identity, source, uuid7(), mode="PRECHECK", observed=observed)
        except TimeoutError:
            raise BackupPreflightRejected(("BACKUP_PREFLIGHT_TIMEOUT",)) from None
        if learning:
            try:
                async with self._uow_factory() as uow:
                    await remember_oracle_host_key(
                        uow, self._credentials, scope, resource_id, enrollment_request_id, settings, source, execution, revision,
                    )
                    await uow.commit()
            except OracleSshHostKeyChanged:
                raise BackupPreflightRejected(("ORACLE_SSH_HOST_KEY_CHANGED",)) from None
            except (ValueError, KeyError, TypeError):
                raise BackupPreflightRejected(("BINDING_CHANGED",)) from None
        return self._approval(source, execution, revision, settings, observed)

    async def backup(self, work, invocation, settings, *, before_write=None):
        binding = work.snapshot["approval"]["binding"]
        try:
            facts = dict(binding.get("source_identity") or {})
            facts["dbid"] = int(facts["dbid"])
            if "pdb_dbid" in facts:
                facts["pdb_dbid"] = int(facts["pdb_dbid"])
            observed = OracleBackupDiscovery.model_validate(facts)
        except (KeyError, ValueError, TypeError):
            raise DrillRejected("Oracle SSH 备份需要重新预检以核验源库", code="BINDING_CHANGED") from None
        source, execution, identity, revision = await self._binding(work.scope, work.resource_id, settings)
        if execution.ssh_host_key is None:
            raise BackupPreflightRejected(("ORACLE_SSH_HOST_KEY_UNREGISTERED",))
        if not matching_oracle_source(source, settings, observed):
            raise DrillRejected("Oracle SSH 备份源库发生变化", code="BINDING_CHANGED")
        approval = self._approval(source, execution, revision, settings, observed)
        if (_snapshot_binding(approval) != binding or observed.profile != source.profile
            or render_work_backup(settings, work, db_version=source.version) != invocation):
            raise DrillRejected("Oracle SSH 备份绑定或模板发生变化", code="BINDING_CHANGED")
        if before_write:
            await before_write()
        try:
            fingerprint = await _call(self._run, execution, identity, source, work.run_id, mode="BACKUP", observed=observed)
        except BackupPreflightRejected as exc:
            if exc.code in {"ORACLE_SSH_HOST_KEY_CHANGED", "ORACLE_SSH_HOST_KEY_UNREGISTERED"}:
                raise
            if exc.code == "ORACLE_SSH_UNAVAILABLE":
                # 通道中断无法断言远端没有写入或已经停止。
                raise
            return BackupResult(1, None, message=describe_backup_issues(exc.code)[0].title)
        return BackupResult(0, BackupArtifact(
            approval.storage_key, f"aiops-{work.run_id}", datetime.now(UTC), True, fingerprint=fingerprint,
        ))
