"""在现有 Worker 内轮询已授权的 OEM 数据库 Incident。"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

from loguru import logger
from platform_core.identity import uuid7

from aiops_agent.application.monitoring_snapshot import freeze_source_config, oem_incidents_allowed
from aiops_agent.application.runtime.service import sha256_json
from aiops_agent.contracts.evidence import NormalizedSignalEvent
from aiops_agent.ports.diagnostic_source import (
    CAPABILITY_EVENT_QUERY, DiagnosticSourceContext, EventEvidenceRequest,
)


@dataclass(frozen=True)
class OEMBinding:
    domain_id: int
    source_id: UUID
    source_version: int
    binding_id: UUID
    binding_version: int
    target_id: UUID
    locator: str

    @classmethod
    def authorized(cls, source, binding):
        if not oem_incidents_allowed(source, binding):
            return None
        return cls(source.domain_id, source.diagnostic_source_id, int(source.row_version),
                   binding.resource_source_binding_id, int(binding.row_version),
                   binding.target_id, binding.source_locator_key)


def incident_signal(snapshot, item):
    incident = item["incident_id"].lower()
    resolved = not item["is_open"] or item["severity"] == "CLEAR"
    status = "RESOLVED" if resolved else "FIRING"
    severity = "INFO" if resolved else {
        "FATAL": "CRITICAL", "CRITICAL": "CRITICAL",
        "WARNING": "WARNING", "MINOR_WARNING": "WARNING",
    }[item["severity"]]
    updated = datetime.fromisoformat(item["updated_at"])
    return NormalizedSignalEvent(
        source_event_key=sha256_json([str(snapshot.binding_id), incident, status, severity, updated.isoformat()]),
        source_locator_key=snapshot.locator, event_type=f"oem.incident.{incident}",
        event_status=status, severity=severity, occurred_at=updated,
        fingerprint_basis=incident, summary=item["name"][:512],
        provider_attributes={key: item[key] for key in (
            "incident_id", "severity", "status", "is_open", "active_at", "updated_at",
        )},
        normalizer_version="oem.incident.v1",
    )


class OEMIncidentWorker:
    def __init__(self, *, uow_factory, registry, secrets, intake):
        self._uow_factory = uow_factory
        self._registry = registry
        self._secrets = secrets
        self._intake = intake
        self._stop = asyncio.Event()
        self._slots = asyncio.Semaphore(4)

    def stop(self):
        self._stop.set()

    async def run_forever(self):
        while not self._stop.is_set():
            try:
                await self.run_once()
            except Exception as exc:
                logger.warning("OEM 告警扫描失败：类型={}", type(exc).__name__)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=60)
            except TimeoutError:
                pass

    async def run_once(self):
        after = None
        while not self._stop.is_set():
            pending = []
            async with self._uow_factory() as uow:
                rows = await uow.diagnostic_sources.oem_database_bindings(after=after)
                if not rows:
                    return
                end = await uow.runs.database_now()
                for source, binding in rows:
                    after = binding.resource_source_binding_id
                    try:
                        snapshot = OEMBinding.authorized(source, binding)
                        if snapshot:
                            pending.append((snapshot, freeze_source_config(source)))
                    except Exception as exc:
                        logger.warning("OEM 告警配置无效：绑定={} 类型={}", after, type(exc).__name__)
            await asyncio.gather(*(self._poll(snapshot, config, end) for snapshot, config in pending))

    async def _poll(self, snapshot, config, end):
        async with self._slots:
            if self._stop.is_set():
                return
            try:
                reference = config.pop("secret_ref")
                config.pop("connectivity_status_at_plan")
                secret = await self._secrets.resolve(reference)
                adapter = self._registry.create(
                    DiagnosticSourceContext(**config, credentials=dict(secret.values)),
                    capability=CAPABILITY_EVENT_QUERY,
                )
                trace_id = str(uuid7())
                items, truncated = await adapter.poll_incidents(EventEvidenceRequest(
                    target_id=str(snapshot.target_id), binding_id=str(snapshot.binding_id),
                    source_locator_key=snapshot.locator, window_start=end - timedelta(hours=1),
                    window_end=end, max_events=100, trace_id=trace_id,
                ))
                if truncated:
                    logger.warning("OEM 告警读取达到单页上限，覆盖可能不完整：绑定={}", snapshot.binding_id)
                for item in reversed(items):
                    try:
                        await self._intake.intake_oem(
                            snapshot=snapshot, event=incident_signal(snapshot, item), trace_id=trace_id,
                        )
                    except Exception as exc:
                        logger.warning("OEM 告警入站失败：绑定={} 类型={}", snapshot.binding_id, type(exc).__name__)
            except Exception as exc:
                logger.warning("OEM 告警读取失败：绑定={} 类型={}", snapshot.binding_id, type(exc).__name__)
