"""独立演练主机的本机恢复适配。批准范围由部署配置固定。"""

from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path
import pwd
import re
from uuid import UUID

from aiops_agent.adapters import native_drill
from aiops_agent.adapters.file_local_backup import _local_path, _run_local
from aiops_agent.adapters.oracle_local_backup import _run_local as _run_oracle
from aiops_agent.application.drill_registry import config_identity
from aiops_agent.application.data_protection_backup import backup_storage_key
from aiops_agent.application.data_protection_execution import DrillDestination, DrillPreflight, DrillRejected
from aiops_agent.application.data_protection_jobs import ApprovedProtection, _snapshot_binding
from aiops_agent.application.data_protection_restore import render_restore, restore_preset
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialError
from platform_core.contracts.aiops.data_protection import ProtectionPlanSettings


_REMOTE_TYPES = {"RMAN_REMOTE": "ORACLE", "PG_BASEBACKUP": "POSTGRESQL", "MYSQLDUMP": "MYSQL"}
_DB_TYPES = {**_REMOTE_TYPES, "RMAN": "ORACLE", "PGBACKREST": "POSTGRESQL", "XTRABACKUP": "MYSQL"}


def machine_id():
    try:
        value = Path("/etc/machine-id").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    return value if re.fullmatch(r"[a-f0-9]{32}", value) else None


def _isolated_user(config, read_machine):
    # 网络隔离由批准的演练主机提供；应用不通过连接生产库来验证它。
    try:
        username = pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        username = None
    if read_machine() != config.machine_id or os.geteuid() == 0 or username != config.os_user:
        raise DrillRejected("当前执行位置或系统用户与登记的演练主机或容器不符", code="ISOLATION_UNVERIFIED")


def _private(path):
    info = path.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise DrillRejected("演练写入目录须由专用用户独占", code="ISOLATION_UNVERIFIED")
    return (info.st_dev, info.st_ino)


def _read_only_mount(path):
    return bool(os.statvfs(path).f_flag & os.ST_RDONLY)


def _directory(value, *, writable=False):
    mode = os.R_OK | os.X_OK | (os.W_OK if writable else 0)
    return _local_path(str(value), predicate="is_dir", mode=mode)


@dataclass(frozen=True)
class _Identity:
    revision: str
    username: str = field(repr=False)
    password: str = field(repr=False)


@dataclass(frozen=True)
class _Site:
    root: Path
    data: Path
    backup_root: Path
    identity: tuple


@dataclass(frozen=True)
class IsolationEvidence:
    """只能由可信资产与网络核验器生成；不接受计划表单或脚本自报。"""

    machine_id: str
    site_identity: tuple
    dedicated: bool
    production_disjoint: bool
    network_isolated: bool


class LocalDrillBackend:
    backup_resource_ids = frozenset()

    def __init__(self, *, bindings, uow_factory, credentials, run=_run_local, run_oracle=_run_oracle,
                 read_machine=machine_id, verify_user=_isolated_user, read_only_mount=_read_only_mount,
                 engine_factory=native_drill.make_engine, isolation_probe=None):
        self._isolation_probe = isolation_probe
        self._bindings = dict(bindings)
        self.drill_resource_ids = frozenset(bindings)
        self._uow_factory = uow_factory
        self._credentials = credentials
        self._run = run
        self._run_oracle = run_oracle
        self._read_machine = read_machine
        self._verify_user = verify_user
        self._read_only_mount = read_only_mount
        self._engine_factory = engine_factory

    def registered_sites(self):
        return [(key, config) for key, config in self._bindings.items() if config.tool in _REMOTE_TYPES]

    def handles(self, resource_id, key, identity):
        config = self._bindings.get(resource_id)
        return bool(config and config.destination_key == key and config_identity(config) == identity)

    async def describe_site(self, scope, resource_id, config):
        fields = dict(hostname=os.uname().nodename, available_bytes=0,
                      instance=getattr(config, "oracle_sid", None) or config.verification_database,
                      path=str(Path(config.drill_root) / "data"))
        try:
            site = self._site(config)
            await self._isolation(scope, resource_id, config, site)
            usage = os.statvfs(site.data)
            fields.update(status="READY", available_bytes=usage.f_bavail * usage.f_frsize)
        except DrillRejected as exc:
            fields["status"] = "USED" if exc.code == "NOT_EMPTY" else exc.code
        except OSError:
            fields["status"] = "ISOLATION_UNVERIFIED"
        return fields

    def _site(self, config):
        self._verify_user(config, self._read_machine)
        try:
            root = _directory(config.drill_root, writable=True)
            repo = _directory(config.backup_root)
            if root.is_relative_to(repo) or repo.is_relative_to(root) or not self._read_only_mount(repo):
                raise DrillRejected("仓库必须只读挂载且与演练目录独立", code="ISOLATION_UNVERIFIED")
            data = _directory(root / "data", writable=True)
            root_id, data_id = _private(root), _private(data)
            if any(data.iterdir()):
                raise DrillRejected("演练目标非空，禁止恢复", code="NOT_EMPTY")
            for name in native_drill.workspace_directories(config.tool):
                child = _directory(root / name, writable=True)
                _private(child)
                if name != "stage" and any(child.iterdir()):
                    raise DrillRejected("演练运行或表空间目录非空", code="NOT_EMPTY")
                if child.stat().st_dev != root.stat().st_dev or os.path.ismount(child):
                    raise DrillRejected("工作目录不得覆盖登记卷", code="ISOLATION_UNVERIFIED")
            usage = os.statvfs(data)
            if usage.f_bavail * usage.f_frsize < config.required_free_bytes:
                raise DrillRejected("演练空间低于登记的容量要求")
            info = repo.stat()
            return _Site(root, data, repo, (root_id, data_id, (info.st_dev, info.st_ino)))
        except (OSError, ValueError):
            raise DrillRejected("演练目录或只读备份挂载不可用") from None

    async def _source(self, scope, resource_id, config, actor_id):
        async with self._uow_factory() as uow:
            resource = await uow.business_systems.get_resource_scoped(resource_id=resource_id, **scope)
            profile = await uow.business_systems.get_database_profile(resource_id)
            target = await uow.targets.get_scoped(target_id=config.source_target_id, domain_id=scope["domain_id"])
            if (not resource or resource.resource_type_key != "DATABASE" or resource.lifecycle_status != "ACTIVE"
                or not profile or profile.target_id != config.source_target_id or not target or target.status != "ENABLED"
                or target.db_type != _DB_TYPES[config.tool]
                or ("tenant_id" in scope and target.tenant_id != scope["tenant_id"])):
                raise DrillRejected("源端保护绑定已变化", code="BINDING_CHANGED")
            if config.tool in _REMOTE_TYPES:
                group_id = target.responsibility_group_id
                group = await uow.work_items.get_group(group_id=group_id, **scope) if group_id else None
                member = await uow.work_items.get_group_member(
                    group_id=group_id, user_id=str(actor_id),
                ) if group else None
                if not group or group.status != "ACTIVE" or not member or member.status != "ACTIVE":
                    raise DrillRejected("演练发起人不再具备备份数据使用权", code="BINDING_CHANGED")
            row = await uow.managed_credentials.find(
                **scope, namespace="aiops", credential_kind="protection_restore", external_key=str(resource_id),
            )
            if not row or row.status != "ACTIVE":
                raise DrillRejected("未登记有效的演练专用身份")
            try:
                values = await self._credentials.read(
                    **scope, uow=uow, credential_id=row.credential_id, credential_kind="protection_restore",
                    external_key=resource_id,
                )
            except AIOpsManagedCredentialError:
                raise DrillRejected("无法读取演练专用身份") from None
            username, password = values.get("username"), values.get("password")
            if (not isinstance(username, str) or not username or not isinstance(password, str) or not password
                or any(ch in username or ch in password for ch in "\0\r\n")):
                raise DrillRejected("演练专用身份格式无效")
            return target.version_code, target.row_version, _Identity(row.nonce.hex(), username, password)

    async def _isolation(self, scope, resource_id, config, site):
        if self._isolation_probe is None:
            raise DrillRejected("未取得主备宿主机、数据卷和网络隔离证据", code="ISOLATION_UNVERIFIED")
        evidence = await self._isolation_probe(scope, resource_id, config, site)
        if (not isinstance(evidence, IsolationEvidence)
                or evidence.machine_id != config.machine_id or evidence.site_identity != site.identity
                or evidence.dedicated is not True or evidence.production_disjoint is not True
                or evidence.network_isolated is not True):
            raise DrillRejected("演练环境未证实独立于所有生产主备资产", code="ISOLATION_UNVERIFIED")
        return evidence

    async def _binding(self, scope, resource_id, settings, actor_id=None):
        config = self._bindings.get(resource_id)
        if (not config or config.tool != settings.tool or config.destination_key != settings.drill_destination_key):
            raise DrillRejected("目标引用与获准演练位置不符", code="DESTINATION_CHANGED")
        site = self._site(config)
        evidence = await self._isolation(scope, resource_id, config, site)
        version, revision, credential = await self._source(scope, resource_id, config, actor_id)
        preset = restore_preset(config.tool, version, version)
        storage = backup_storage_key(settings)
        if not preset or preset.key != settings.restore_template_key or not storage:
            raise DrillRejected("没有适用于当前数据库版本的批准恢复模板", code="BINDING_CHANGED")
        if config.tool in _REMOTE_TYPES:
            if settings.drill_rules:
                names = tuple(rule.name for rule in settings.drill_rules)
                if set(names) != set(config.verification_objects):
                    raise DrillRejected("验证对象超出演练授权范围", code="BINDING_CHANGED")
                config = config.model_copy(update={"verification_objects": names})
            if not settings.drill_backup_id or not config.verification_objects:
                raise DrillRejected("指定备份集和验证对象后才允许恢复")
        elif config.tool == "PGBACKREST":
            if settings.backup_directory is not None or not settings.storage_key:
                raise DrillRejected("演练须使用已批准的 pgBackRest 仓库", code="BACKUP_UNAVAILABLE")
        elif settings.backup_directory != str(site.backup_root):
            raise DrillRejected("演练主机备份目录与选定仓库不符", code="BACKUP_UNAVAILABLE")
        engine = self._engine_factory(config, site, credential, version, settings, self._run, self._run_oracle)
        try:
            version_facts = await engine.inspect()
        except (OSError, ValueError, KeyError, TypeError):
            raise DrillRejected("演练实例、原生工具或仓库预检失败") from None
        destination = DrillDestination(
            config.destination_key, f"{config.machine_id}:{site.data}", str(site.data),
        )
        execution_identity = sha256(repr((
            config.model_dump_json(), site.identity, credential.revision, version_facts,
        )).encode()).hexdigest()
        return ApprovedProtection(
            config.source_target_id, revision, config.tool, preset.key, preset.revision, storage, version,
            destination, execution_identity,
        ), engine, evidence

    async def preflight(self, *, scope, actor_id, resource_id, settings, operation):
        if operation != "DRILL":
            raise DrillRejected("独立演练执行位置不执行源端备份")
        approval, _, _ = await self._binding(scope, resource_id, settings, actor_id)
        return approval

    async def validate_media(self, scope, resource_id, settings, actor_id, artifact, request_id):
        _, engine, _ = await self._binding(scope, resource_id, settings, actor_id)
        try:
            media = await engine.media(artifact, request_id, self._read_only_mount)
            engine.invocation(media)
        except (OSError, ValueError, KeyError, TypeError):
            raise DrillRejected("指定介质与清单不一致", code="BACKUP_UNAVAILABLE") from None

    async def backup(self, work, invocation):
        raise DrillRejected("独立演练执行位置不执行源端备份")

    async def drill_runner(self, work):
        if work.operation != "DRILL":
            raise DrillRejected("工作类型不是恢复演练")
        return _Runner(self, work)


class _Runner:
    def __init__(self, backend, work):
        self._backend, self._work = backend, work
        self._settings = ProtectionPlanSettings.model_validate(work.snapshot["settings"])

    async def _prepare(self, request):
        work, settings = self._work, self._settings
        current, engine, evidence = await self._backend._binding(
            work.scope, work.resource_id, settings, work.snapshot["approval"].get("actor_id"),
        )
        frozen = _snapshot_binding(current)
        if (frozen != work.snapshot["approval"]["binding"] or request.destination != current.destination
            or request.backup != work.backup or request.simulated_failure_at != work.scheduled_at):
            raise DrillRejected("演练目标、凭据、版本或产物与冻结计划不符", code="BINDING_CHANGED")
        try:
            media = await engine.media(request.backup, work.run_id, self._backend._read_only_mount)
        except (OSError, ValueError, KeyError):
            raise DrillRejected("不能只读核验本次演练用到的备份", code="BACKUP_UNAVAILABLE") from None
        if settings.tool in _REMOTE_TYPES:
            if str(settings.drill_backup_id) != work.snapshot.get("backup", {}).get("run_id"):
                raise DrillRejected("演练介质绑定变化", code="BINDING_CHANGED")
            invocation = engine.invocation(media)
        else:
            invocation = render_restore(
                settings, request, db_version=current.db_version, target_version=engine.db_version,
                run_id=work.run_id, media=media,
            )
        config = self._backend._bindings[work.resource_id]
        site = self._backend._site(config)
        if site.identity != evidence.site_identity:
            raise DrillRejected("演练目录或挂载已变化", code="DESTINATION_CHANGED")
        verified = await self._backend._isolation(work.scope, work.resource_id, config, site)
        return invocation, engine, media, verified

    async def probe_drill(self, request):
        _, _, _, evidence = await self._prepare(request)
        return DrillPreflight(
            request.destination, dedicated_drill_environment=evidence.dedicated,
            no_production_overlap=evidence.production_disjoint,
            isolated_from_production=evidence.network_isolated, empty_and_idle=True, permissions_verified=True,
            tool_compatible=True, capacity_verified=True, backup_readable=True,
        )

    async def restore_and_verify(self, request):
        # 写入前最后一次读取真实环境；不能复用前一次预检后可能已变化的目录、实例或身份。
        invocation, engine, media, evidence = await self._prepare(request)
        if self._settings.tool in _REMOTE_TYPES:
            work = self._work
            config = self._backend._bindings[work.resource_id]

            async def checkpoint(stage):
                site = engine.site
                info = site.backup_root.stat()
                if ((_private(site.root), _private(site.data), (info.st_dev, info.st_ino)) != evidence.site_identity
                    or not self._backend._read_only_mount(site.backup_root)
                    or any(path.resolve() != path for path in (site.root, site.data, site.backup_root))):
                    raise DrillRejected("演练期间挂载变化", code="DESTINATION_CHANGED")
                await self._backend._isolation(work.scope, work.resource_id, config, site)
                await self.progress(stage)

            engine.progress = checkpoint
            await checkpoint("介质准备与恢复")
        result = await engine.restore(invocation, media, request)
        if self._settings.tool == "RMAN_REMOTE" and not result.database_verified and not getattr(engine, "stopped", False):
            raise DrillRejected("RMAN 未确认辅助实例关停", code="AUXILIARY_UNCONFIRMED")
        self.verified_objects = list(engine.config.verification_objects) if (
            self._settings.tool in _REMOTE_TYPES and result.database_verified
        ) else []
        self.verification_count = len(self.verified_objects)
        return result
