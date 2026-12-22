"""Webhook 验签、去重、Target 映射与故障情境关联。"""

from __future__ import annotations

import base64
import hashlib
from datetime import datetime
from typing import Any

from loguru import logger
from platform_core.contracts.aiops import (
    SignalEventEnvelope,
    SignalEventIntakeReceipt,
)
from platform_core.identity import uuid7
from sqlalchemy.exc import IntegrityError

from aiops_agent.adapters.diagnostic_sources.base import DiagnosticSourceAdapterError
from aiops_agent.application.errors import (
    AIOpsApplicationError,
    dependency_unavailable,
    validation_failed,
)
from aiops_agent.application.managed_credentials import AIOpsManagedCredentialService
from aiops_agent.application.runtime.service import (
    canonical_bytes,
    sha256_json,
)
from aiops_agent.contracts.evidence import NormalizedSignalEvent
from aiops_agent.domain.evidence import correlate_signal_event
from aiops_agent.entities import (
    InboxEntity,
    OutboxEntity,
    SignalEventEntity,
    SituationEntity,
    SituationEventEntity,
)
from aiops_agent.ports.diagnostic_source import (
    CAPABILITY_EVENT_RECEIVE,
    DiagnosticSourceContext,
    SignalWebhookRequest,
)

_SEVERITY_RANK = {
    "INFO": 0,
    "WARNING": 1,
    "HIGH": 2,
    "CRITICAL": 3,
}


def _auto_run_idempotency_prefix(
    *, situation_id: Any, agent_id: Any
) -> str:
    """生成同一 Situation 与 Agent 的自动诊断幂等范围。"""
    return f"situation:{situation_id}:agent:{agent_id}:observe-run"


def _auto_run_idempotency_key(
    *, situation_id: Any, agent_id: Any, signal_event_id: Any
) -> str:
    """按触发 Signal Event 生成一代自动诊断请求幂等键。"""
    prefix = _auto_run_idempotency_prefix(
        situation_id=situation_id,
        agent_id=agent_id,
    )
    return f"{prefix}:signal:{signal_event_id}"


def _source_target_not_found() -> AIOpsApplicationError:
    """拒绝无法安全归属到逻辑 Target 的已验签事件。"""
    return AIOpsApplicationError(
        code="SOURCE_TARGET_NOT_FOUND",
        message=(
            "监控事件的 target_key 未匹配当前诊断源的 Active Target 映射"
        ),
        status_code=422,
    )


class SignalEventIntakeService:
    def __init__(
        self,
        *,
        uow_factory,
        diagnostic_source_registry,
        secret_store,
        system_agent_id,
        max_webhook_bytes: int,
        payload_store,
    ):
        self._uow_factory = uow_factory
        self._diagnostic_sources = diagnostic_source_registry
        self._secrets = secret_store
        self._system_agent_id = system_agent_id
        self._max_webhook_bytes = max_webhook_bytes
        self._payload_store = payload_store

    async def intake(
        self, envelope: SignalEventEnvelope
    ) -> SignalEventIntakeReceipt:
        body = self._decode_body(envelope)
        body_hash = hashlib.sha256(body).hexdigest()
        if body_hash != envelope.raw_body_hash:
            raise validation_failed("Webhook 正文 Hash 不匹配")

        source_snapshot = await self._load_source(
            envelope.webhook_key_hash
        )
        webhook_ref = source_snapshot["webhook_secret_ref"]
        if not webhook_ref:
            raise AIOpsApplicationError(
                code="SOURCE_AUTH_FAILED",
                message="诊断源未配置 Webhook 验签凭据",
                status_code=401,
            )
        try:
            secret = await self._secrets.resolve(webhook_ref)
        except AIOpsApplicationError as exc:
            raise dependency_unavailable("Webhook Secret 暂时不可用") from exc
        credentials = dict(secret.values)
        if "value" in credentials:
            credentials["webhook_secret"] = credentials.pop("value")
        try:
            adapter = self._diagnostic_sources.create(
                DiagnosticSourceContext(
                    source_id=source_snapshot["source_id"],
                    source_type=source_snapshot["source_type"],
                    adapter_id=source_snapshot["adapter_id"],
                    adapter_version=source_snapshot["adapter_version"],
                    config_version=source_snapshot["config_version"],
                    endpoint=source_snapshot["endpoint"],
                    credentials=credentials,
                    declared_capabilities=source_snapshot[
                        "declared_capabilities"
                    ],
                    config=source_snapshot["config"],
                ),
                capability=CAPABILITY_EVENT_RECEIVE,
            )
            batch = await adapter.verify_and_normalize_webhook(
                SignalWebhookRequest(
                    headers={
                        key.lower(): value
                        for key, value in envelope.signature_headers.items()
                    },
                    body=body,
                    received_at=envelope.received_at,
                )
            )
        except DiagnosticSourceAdapterError as exc:
            status = 401 if exc.code in {
                "SOURCE_AUTH_FAILED",
                "SOURCE_REPLAY_REJECTED",
            } else 422
            raise AIOpsApplicationError(
                code=exc.code,
                message=str(exc),
                status_code=status,
                retryable=exc.retryable,
            ) from exc
        except LookupError as exc:
            raise validation_failed(str(exc)) from exc

        delivery_key = self._delivery_key(
            source_id=source_snapshot["source_id"],
            body_hash=body_hash,
            provider_delivery_id=batch.provider_delivery_id,
        )
        stored_payload = await self._payload_store.store_verified(
            source_id=source_snapshot["source_id"],
            body=body,
            content_hash=body_hash,
        )
        async with self._uow_factory() as uow:
            now = await uow.runs.database_now()
            source = await uow.diagnostic_sources.get_scoped(
                diagnostic_source_id=source_snapshot["source_uuid"],
                domain_id=source_snapshot["domain_id"],
                lock=True,
            )
            if (
                source is None
                or source.status != "ENABLED"
                or int(source.row_version)
                != source_snapshot["config_version"]
            ):
                raise validation_failed("诊断源配置在验签期间发生变化")
            source_system = f"DIAGNOSTIC_SOURCE:{source.diagnostic_source_id}"
            existing = await uow.inbox.get_by_message(
                source_system=source_system,
                message_key=delivery_key,
                lock=True,
            )
            if existing is not None:
                return await self._duplicate_receipt(uow, existing)
            inbox = InboxEntity(
                inbox_id=uuid7(),
                source_system=source_system,
                message_key=delivery_key,
                message_type="SOURCE_WEBHOOK.v1",
                payload_json={
                    "content_type": envelope.content_type,
                    "event_count": len(batch.events),
                    "normalizers": sorted(
                        {
                            item.normalizer_version
                            for item in batch.events
                        }
                    ),
                },
                payload_uri=stored_payload.uri,
                payload_hash=body_hash,
                status="PROCESSING",
                received_at=envelope.received_at,
                row_version=1,
            )
            try:
                async with uow.session.begin_nested():
                    await uow.inbox.add(inbox)
            except IntegrityError:
                existing = await uow.inbox.get_by_message(
                    source_system=source_system,
                    message_key=delivery_key,
                    lock=True,
                )
                if existing is None:
                    raise
                return await self._duplicate_receipt(uow, existing)

            signal_event_ids = []
            situation_ids = []
            for normalized in batch.events:
                result = await self._process_event(
                    uow=uow,
                    source=source,
                    inbox=inbox,
                    event=normalized,
                    received_at=envelope.received_at,
                    trace_id=envelope.request_id,
                    now=now,
                )
                if result is not None:
                    signal_event_id, situation_id = result
                    signal_event_ids.append(signal_event_id)
                    if situation_id is not None:
                        situation_ids.append(situation_id)
            if batch.events and not signal_event_ids:
                inbox.status = "IGNORED"
                inbox.error_code = "SOURCE_TARGET_NOT_FOUND"
                inbox.error_message = "经验证事件未匹配 Active Target"
            else:
                inbox.status = "PROCESSED"
            inbox.processed_at = now
            await uow.commit()
            if inbox.status == "IGNORED":
                raise _source_target_not_found()
            return SignalEventIntakeReceipt(
                inbox_id=inbox.inbox_id,
                accepted=True,
                signal_event_ids=tuple(signal_event_ids),
                situation_ids=tuple(dict.fromkeys(situation_ids)),
            )

    @staticmethod
    async def _duplicate_receipt(uow, inbox) -> SignalEventIntakeReceipt:
        if (
            inbox.status == "IGNORED"
            and inbox.error_code == "SOURCE_TARGET_NOT_FOUND"
        ):
            raise _source_target_not_found()
        signal_event_ids = await uow.situations.list_signal_event_ids_by_inbox(
            inbox_id=inbox.inbox_id
        )
        return SignalEventIntakeReceipt(
            inbox_id=inbox.inbox_id,
            accepted=inbox.status in {"PROCESSED", "IGNORED"},
            duplicate=True,
            signal_event_ids=tuple(signal_event_ids),
        )

    async def _load_source(self, webhook_key_hash: str) -> dict[str, Any]:
        async with self._uow_factory() as uow:
            now = await uow.runs.database_now()
            source = await uow.diagnostic_sources.get_by_webhook_hash(
                webhook_key_hash=webhook_key_hash, now=now
            )
            if source is None:
                raise AIOpsApplicationError(
                    code="SOURCE_ROUTE_NOT_FOUND",
                    message="Webhook 路由不存在",
                    status_code=404,
                )
            return {
                "source_uuid": source.diagnostic_source_id,
                "source_id": str(source.diagnostic_source_id),
                "source_type": source.source_type,
                "adapter_id": source.adapter_id,
                "adapter_version": source.adapter_version,
                "config_version": int(source.row_version),
                "domain_id": int(source.domain_id),
                "endpoint": source.endpoint,
                "webhook_secret_ref": (
                    AIOpsManagedCredentialService.reference(
                        domain_id=int(source.domain_id),
                        external_key=source.diagnostic_source_id,
                        credential_kind="source_webhook",
                        credential_id=source.webhook_credential_id,
                    )
                    if source.webhook_credential_id
                    else None
                ),
                "declared_capabilities": dict(
                    source.declared_capabilities_json or {}
                ),
                "config": dict(source.config_json or {}),
            }

    def _decode_body(self, envelope: SignalEventEnvelope) -> bytes:
        if envelope.raw_body_base64 is None:
            raise validation_failed("当前部署尚未启用 Webhook 对象存储")
        try:
            body = base64.b64decode(
                envelope.raw_body_base64, validate=True
            )
        except ValueError as exc:
            raise validation_failed("Webhook Base64 正文无效") from exc
        if not body or len(body) > self._max_webhook_bytes:
            raise validation_failed("Webhook 正文为空或超过大小限制")
        return body

    @staticmethod
    def _delivery_key(
        *,
        source_id: str,
        body_hash: str,
        provider_delivery_id: str | None,
    ) -> str:
        basis = provider_delivery_id or body_hash
        return hashlib.sha256(
            f"{source_id}|{basis}|{body_hash}".encode("utf-8")
        ).hexdigest()

    async def intake_oem(self, *, snapshot, event: NormalizedSignalEvent, trace_id: str):
        """只接受内部 OEM 读取结果。锁定来源后复核映射，跨副本串行去重。"""
        async with self._uow_factory() as uow:
            source = await uow.diagnostic_sources.get_scoped(
                diagnostic_source_id=snapshot.source_id, domain_id=snapshot.domain_id, lock=True,
            )
            if (source is None or source.status != "ENABLED" or source.source_type != "OEM"
                    or source.row_version != snapshot.source_version
                    or event.source_locator_key != snapshot.locator):
                return
            binding = await uow.targets.get_source_binding_by_locator(
                diagnostic_source_id=snapshot.source_id,
                source_locator_key=event.source_locator_key, lock=True,
            )
            if (binding is None or binding.resource_source_binding_id != snapshot.binding_id
                    or binding.target_id != snapshot.target_id or binding.row_version != snapshot.binding_version
                    or not await uow.diagnostic_sources.oem_database_bindings(binding_id=snapshot.binding_id)):
                return
            latest = await uow.situations.latest_oem_signal(
                binding_id=snapshot.binding_id, event_class=event.event_type,
            )
            if latest is not None and (
                latest.occurred_at > event.occurred_at
                or (latest.occurred_at == event.occurred_at and latest.normalized_status == "RESOLVED")
                or (latest.source_status == event.event_status
                    and _SEVERITY_RANK[latest.severity] >= _SEVERITY_RANK[event.severity])
            ):
                return
            if latest is None and event.event_status == "RESOLVED":
                return
            system = f"DIAGNOSTIC_SOURCE:{snapshot.source_id}"
            if await uow.inbox.get_by_message(source_system=system, message_key=event.source_event_key, lock=True):
                return
            now = await uow.runs.database_now()
            payload = event.model_dump(mode="json")
            inbox = InboxEntity(
                inbox_id=uuid7(), source_system=system, message_key=event.source_event_key,
                message_type="OEM_INCIDENT.v1", payload_json=payload, payload_hash=sha256_json(payload),
                status="PROCESSING", received_at=now, row_version=1,
            )
            await uow.inbox.add(inbox)
            result = await self._process_event(
                uow=uow, source=source, inbox=inbox, event=event,
                received_at=now, trace_id=trace_id, now=now,
            )
            if result is not None:
                inbox.status = "PROCESSED"
                inbox.processed_at = now
                await uow.commit()

    async def _process_event(
        self,
        *,
        uow,
        source,
        inbox,
        event: NormalizedSignalEvent,
        received_at: datetime,
        trace_id: str,
        now: datetime,
    ):
        existing_event = await uow.situations.get_event_by_source(
            diagnostic_source_id=source.diagnostic_source_id,
            source_event_key=event.source_event_key,
        )
        if existing_event is not None:
            return existing_event.signal_event_id, None
        source_binding = await uow.targets.get_source_binding_by_locator(
            diagnostic_source_id=source.diagnostic_source_id,
            source_locator_key=event.source_locator_key,
            lock=True,
        )
        if source_binding is None:
            return None
        target = await uow.targets.get_scoped(
            target_id=source_binding.target_id,
            domain_id=int(source.domain_id),
            lock=True,
        )
        if target is None or target.status != "ENABLED":
            return None
        source_incident_hash = hashlib.sha256(
            (
                f"{source.diagnostic_source_id}|"
                f"{event.source_locator_key}|"
                f"{event.fingerprint_basis}"
            ).encode("utf-8")
        ).hexdigest()
        correlation = correlate_signal_event(
            target_id=str(target.target_id),
            source_event_class=event.event_type,
            mapping_overrides=source_binding.mapping_overrides_json,
        )
        entity = SignalEventEntity(
            signal_event_id=uuid7(),
            domain_id=int(source.domain_id),
            target_id=target.target_id,
            diagnostic_source_id=source.diagnostic_source_id,
            source_binding_id=source_binding.resource_source_binding_id,
            source_inbox_id=inbox.inbox_id,
            source_event_key=event.source_event_key,
            signal_kind=(
                "RECOVERY"
                if str(event.event_status) == "RESOLVED"
                else "FAULT"
            ),
            event_class=event.event_type,
            severity=str(event.severity),
            normalized_status=(
                "RESOLVED"
                if str(event.event_status) == "RESOLVED"
                else "OPEN"
            ),
            source_status=str(event.event_status),
            summary=event.summary,
            occurred_at=event.occurred_at,
            received_at=received_at,
            dedup_hash=source_incident_hash,
            payload_json={
                "summary": event.summary,
                "provider_attributes": event.provider_attributes,
            },
            payload_hash=sha256_json(event.model_dump(mode="json")),
            evidence_locator_json={
                "source_locator_key": event.source_locator_key,
                "canonical_event_class": (
                    correlation.canonical_event_class
                ),
            },
            normalizer_version=event.normalizer_version,
            processing_status="RECEIVED",
            trace_id=trace_id,
        )
        try:
            async with uow.session.begin_nested():
                await uow.situations.add_event(entity)
        except IntegrityError:
            existing_event = await uow.situations.get_event_by_source(
                diagnostic_source_id=source.diagnostic_source_id,
                source_event_key=event.source_event_key,
            )
            if existing_event is None:
                raise
            return existing_event.signal_event_id, None

        situation_created = False
        situation_resolved = False
        situation = await uow.situations.get_active_situation(
            target_id=target.target_id,
            correlation_hash=correlation.correlation_hash,
            lock=True,
        )
        previous_severity = situation.severity if situation is not None else None
        if event.event_status == "RESOLVED":
            if situation is not None:
                situation.last_observed_at = max(
                    situation.last_observed_at, event.occurred_at
                )
                situation.event_count = int(situation.event_count) + 1
        elif situation is None:
            candidate = SituationEntity(
                situation_id=uuid7(),
                domain_id=int(source.domain_id),
                target_id=target.target_id,
                situation_type=correlation.canonical_event_class,
                title=self._situation_title(event),
                summary=event.summary,
                status="OPEN",
                severity=str(event.severity),
                correlation_key=correlation.correlation_key,
                correlation_hash=correlation.correlation_hash,
                correlation_version=correlation.correlation_version,
                correlation_json={
                    "canonical_event_class": (
                        correlation.canonical_event_class
                    ),
                    "diagnostic_source_ids": [
                        str(source.diagnostic_source_id)
                    ],
                },
                first_observed_at=event.occurred_at,
                last_observed_at=event.occurred_at,
                event_count=1,
                row_version=1,
                created_at=now,
                updated_at=now,
            )
            try:
                async with uow.session.begin_nested():
                    await uow.situations.add_situation(candidate)
                situation = candidate
                situation_created = True
            except IntegrityError:
                situation = await uow.situations.get_active_situation(
                    target_id=target.target_id,
                    correlation_hash=correlation.correlation_hash,
                    lock=True,
                )
                if situation is None:
                    raise
                self._merge_situation(situation, event)
        else:
            self._merge_situation(situation, event)

        if situation is not None:
            self._merge_correlation_metadata(
                situation=situation,
                diagnostic_source_id=str(source.diagnostic_source_id),
                canonical_event_class=correlation.canonical_event_class,
            )

        entity.processing_status = (
            "CORRELATED" if situation is not None else "IGNORED"
        )
        if situation is not None:
            await uow.situations.add_situation_event(
                SituationEventEntity(
                    situation_event_id=uuid7(),
                    situation_id=situation.situation_id,
                    signal_event_id=entity.signal_event_id,
                    relation_type=(
                        "RECOVERY"
                        if str(event.event_status) == "RESOLVED"
                        else "TRIGGER"
                    ),
                    correlation_method=correlation.method,
                    correlation_score=1,
                    correlation_detail_json={
                        **correlation.detail,
                        "correlation_version": (
                            correlation.correlation_version
                        ),
                    },
                    attached_at=now,
                    attached_by="system:signal-intake",
                )
            )
            if (
                event.event_status == "RESOLVED"
                and not await uow.situations.has_open_signal_state(
                    situation_id=situation.situation_id
                )
            ):
                situation_resolved = situation.status != "RESOLVED"
                situation.status = "RESOLVED"
                situation.resolved_at = event.occurred_at
                if situation_resolved:
                    recovery_payload = {
                        "domain_id": int(situation.domain_id),
                        "situation_id": str(situation.situation_id),
                        "target_id": str(situation.target_id),
                        "actor_id": "system:signal-intake",
                        "recovery_event_id": str(entity.signal_event_id),
                        "resolved_at": event.occurred_at.isoformat(),
                        "trace_id": trace_id,
                    }
                    await uow.outbox.add(
                        OutboxEntity(
                            outbox_id=uuid7(),
                            aggregate_type="SITUATION",
                            aggregate_id=situation.situation_id,
                            event_type="OPS_SITUATION_RECOVERED",
                            idempotency_key=(
                                f"situation:{situation.situation_id}:"
                                f"recovered:{entity.signal_event_id}"
                            ),
                            payload_json=recovery_payload,
                            payload_hash=hashlib.sha256(
                                canonical_bytes(recovery_payload)
                            ).hexdigest(),
                            status="PENDING",
                            available_at=now,
                            max_attempts=8,
                            trace_id=trace_id,
                            created_at=now,
                            updated_at=now,
                        )
                    )
        auto_agent = None
        auto_run_cooldown_seconds = 0
        if situation is not None and situation.status != "RESOLVED":
            auto_agent_selection = await self._resolve_auto_agent(
                uow=uow,
                target=target,
                source_id=source.diagnostic_source_id,
                situation_id=situation.situation_id,
                severity=situation.severity,
                fingerprint=situation.correlation_hash,
                now=now,
            )
            if auto_agent_selection is not None:
                auto_agent, auto_run_cooldown_seconds = auto_agent_selection
        if (
            situation is not None
            and situation.status != "RESOLVED"
            and event.event_status != "RESOLVED"
            and auto_agent is not None
        ):
            active_run = await uow.runs.get_active_by_situation(
                situation_id=situation.situation_id
            )
            if active_run is None:
                await self._enqueue_auto_run(
                    uow=uow,
                    target=target,
                    situation=situation,
                    event_entity=entity,
                    agent_id=auto_agent.agent_id,
                    cooldown_seconds=auto_run_cooldown_seconds,
                    trace_id=trace_id,
                    now=now,
                )
            else:
                self._log_auto_agent_decision(
                    decision="SKIPPED",
                    reason="ACTIVE_RUN_EXISTS",
                    target_id=target.target_id,
                    source_id=source.diagnostic_source_id,
                    situation_id=situation.situation_id,
                    severity=situation.severity,
                    agent_id=auto_agent.agent_id,
                )
        notifier = getattr(uow, "platform_notifications", None)
        if notifier is not None and situation is not None:
            if situation_created:
                await notifier.emit_situation_event(
                    target=target,
                    situation=situation,
                    event_type="aiops.situation.detected",
                    stage="SITUATION_DETECTED",
                    summary=(
                        f"{target.display_name}：{situation.summary or situation.title}"
                    )[:1000],
                    trace_id=trace_id,
                )
            elif not situation_resolved and previous_severity is not None and (
                _SEVERITY_RANK[situation.severity] > _SEVERITY_RANK[previous_severity]
            ):
                await notifier.emit_situation_event(target=target, situation=situation,
                    event_type="aiops.situation.escalated", stage="SITUATION_DETECTED",
                    summary=f"{target.display_name} 的异常严重程度已升级为 {situation.severity}",
                    trace_id=trace_id)
            elif situation_resolved:
                await notifier.emit_situation_event(
                    target=target,
                    situation=situation,
                    event_type="aiops.situation.recovered",
                    stage="SITUATION_RECOVERED",
                    summary=f"{target.display_name} 的相关故障信号已全部恢复",
                    trace_id=trace_id,
                )
        return entity.signal_event_id, (
            situation.situation_id if situation is not None else None
        )

    @staticmethod
    def _situation_title(event):
        # 标题会进入自动诊断指令；OEM 原文只作为告警证据保存。
        if event.normalizer_version == "oem.incident.v1":
            return f"OEM Incident {event.fingerprint_basis}（{event.severity}）"
        return event.summary

    @staticmethod
    def _merge_situation(situation, event: NormalizedSignalEvent) -> None:
        situation.last_observed_at = max(
            situation.last_observed_at, event.occurred_at
        )
        if _SEVERITY_RANK[str(event.severity)] >= _SEVERITY_RANK[
            situation.severity
        ]:
            situation.severity = str(event.severity)
            situation.title = SignalEventIntakeService._situation_title(event)
            situation.summary = event.summary
        situation.event_count = int(situation.event_count) + 1

    @staticmethod
    def _merge_correlation_metadata(
        *,
        situation,
        diagnostic_source_id: str,
        canonical_event_class: str,
    ) -> None:
        metadata = dict(situation.correlation_json or {})
        source_ids = {
            str(item)
            for item in metadata.get("diagnostic_source_ids", ())
        }
        source_ids.add(diagnostic_source_id)
        metadata.update(
            {
                "canonical_event_class": canonical_event_class,
                "diagnostic_source_ids": sorted(source_ids),
            }
        )
        situation.correlation_json = metadata

    async def _resolve_auto_agent(
        self,
        *,
        uow,
        target,
        source_id,
        situation_id,
        severity: str,
        fingerprint: str,
        now: datetime,
    ):
        resolved = await uow.agents.resolve_auto_alert(
            domain_id=int(target.domain_id),
            source_id=source_id,
            target_id=target.target_id,
        )
        if resolved is None:
            self._log_auto_agent_decision(
                decision="SKIPPED",
                reason="NO_ELIGIBLE_AGENT",
                target_id=target.target_id,
                source_id=source_id,
                situation_id=situation_id,
                severity=severity,
            )
            return None
        binding, policy = resolved
        minimum = str(policy.rules_json.get("auto_observe_min_severity", "CRITICAL"))
        minimum_target_level = int(
            policy.rules_json.get("auto_observe_min_target_level", 1)
        )
        cooldown_seconds = int(policy.rules_json.get("alert_cooldown_seconds", 900))
        if _SEVERITY_RANK[severity] < _SEVERITY_RANK.get(
            minimum, _SEVERITY_RANK["CRITICAL"]
        ):
            self._log_auto_agent_decision(
                decision="SKIPPED",
                reason="BELOW_MINIMUM_SEVERITY",
                target_id=target.target_id,
                source_id=source_id,
                situation_id=situation_id,
                severity=severity,
                agent_id=binding.agent_id,
                minimum_severity=minimum,
            )
            return None
        target_level = int(target.importance_level)
        if target_level < minimum_target_level:
            self._log_auto_agent_decision(
                decision="SKIPPED",
                reason="BELOW_MINIMUM_TARGET_LEVEL",
                target_id=target.target_id,
                source_id=source_id,
                situation_id=situation_id,
                severity=severity,
                agent_id=binding.agent_id,
                target_level=target_level,
                minimum_target_level=minimum_target_level,
            )
            return None
        latest = await uow.runs.get_latest_by_situation_correlation(
            target_id=target.target_id,
            fingerprint=fingerprint,
        )
        cooldown_active = (
            latest is not None
            and latest.situation_id == situation_id
            and (now - latest.created_at).total_seconds() < cooldown_seconds
        )
        if cooldown_active:
            self._log_auto_agent_decision(
                decision="SKIPPED",
                reason="COOLDOWN_ACTIVE",
                target_id=target.target_id,
                source_id=source_id,
                situation_id=situation_id,
                severity=severity,
                agent_id=binding.agent_id,
                cooldown_seconds=cooldown_seconds,
            )
            return None
        self._log_auto_agent_decision(
            decision="SELECTED",
            reason=(
                "SUBSCRIBED_SOURCE_AGENT"
                if source_id in binding.diagnostic_source_ids
                else "TARGET_AGENT_FALLBACK"
            ),
            target_id=target.target_id,
            source_id=source_id,
            situation_id=situation_id,
            severity=severity,
            agent_id=binding.agent_id,
        )
        return binding, cooldown_seconds

    @staticmethod
    def _log_auto_agent_decision(
        *,
        decision: str,
        reason: str,
        target_id,
        source_id,
        situation_id,
        severity: str,
        agent_id=None,
        minimum_severity: str | None = None,
        target_level: int | None = None,
        minimum_target_level: int | None = None,
        cooldown_seconds: int | None = None,
        outbox_id=None,
        outbox_status: str | None = None,
    ) -> None:
        """记录不含凭据和原始告警内容的自动诊断决策。"""
        logger.bind(
            event_name="aiops.auto_diagnosis.decision",
            decision=decision,
            reason=reason,
            target_id=str(target_id),
            diagnostic_source_id=str(source_id),
            situation_id=str(situation_id),
            severity=severity,
            agent_id=str(agent_id) if agent_id is not None else None,
            minimum_severity=minimum_severity,
            target_level=target_level,
            minimum_target_level=minimum_target_level,
            cooldown_seconds=cooldown_seconds,
            outbox_id=(str(outbox_id) if outbox_id is not None else None),
            outbox_status=outbox_status,
        ).info(
            "自动告警诊断决策：decision={} reason={} target_id={} "
            "source_id={} situation_id={} severity={} agent_id={}",
            decision,
            reason,
            target_id,
            source_id,
            situation_id,
            severity,
            agent_id,
        )

    async def _enqueue_auto_run(
        self,
        *,
        uow,
        target,
        situation,
        event_entity,
        agent_id,
        cooldown_seconds: int,
        trace_id: str,
        now: datetime,
    ) -> None:
        idempotency_prefix = _auto_run_idempotency_prefix(
            situation_id=situation.situation_id,
            agent_id=agent_id,
        )
        latest = await uow.outbox.get_latest_by_idempotency_prefix(
            aggregate_type="SITUATION",
            aggregate_id=situation.situation_id,
            idempotency_prefix=idempotency_prefix,
            event_type="OPS_SITUATION_AUTO_RUN_REQUESTED",
        )
        if latest is not None and latest.status in {
            "PENDING",
            "PUBLISHING",
            "RETRY_WAIT",
        }:
            self._log_auto_agent_decision(
                decision="SKIPPED",
                reason="OUTBOX_IN_PROGRESS",
                target_id=target.target_id,
                source_id=event_entity.diagnostic_source_id,
                situation_id=situation.situation_id,
                severity=situation.severity,
                agent_id=agent_id,
                cooldown_seconds=cooldown_seconds,
                outbox_id=latest.outbox_id,
                outbox_status=latest.status,
            )
            return
        if latest is not None and latest.status == "PUBLISHED":
            published_at = (
                latest.published_at
                or latest.updated_at
                or latest.created_at
            )
            if (now - published_at).total_seconds() < cooldown_seconds:
                self._log_auto_agent_decision(
                    decision="SKIPPED",
                    reason="OUTBOX_COOLDOWN_ACTIVE",
                    target_id=target.target_id,
                    source_id=event_entity.diagnostic_source_id,
                    situation_id=situation.situation_id,
                    severity=situation.severity,
                    agent_id=agent_id,
                    cooldown_seconds=cooldown_seconds,
                    outbox_id=latest.outbox_id,
                    outbox_status=latest.status,
                )
                return
        idempotency_key = _auto_run_idempotency_key(
            situation_id=situation.situation_id,
            agent_id=agent_id,
            signal_event_id=event_entity.signal_event_id,
        )
        if await uow.outbox.get_by_idempotency(
            idempotency_key=idempotency_key
        ) is not None:
            self._log_auto_agent_decision(
                decision="SKIPPED",
                reason="SIGNAL_GENERATION_ALREADY_ENQUEUED",
                target_id=target.target_id,
                source_id=event_entity.diagnostic_source_id,
                situation_id=situation.situation_id,
                severity=situation.severity,
                agent_id=agent_id,
                cooldown_seconds=cooldown_seconds,
            )
            return
        payload = {
            "domain_id": int(target.domain_id),
            "agent_id": str(agent_id),
            "target_id": str(target.target_id),
            "situation_id": str(situation.situation_id),
            "signal_event_id": str(event_entity.signal_event_id),
            "occurred_at": event_entity.occurred_at.isoformat(),
            "trace_id": trace_id,
        }
        outbox = OutboxEntity(
            outbox_id=uuid7(),
            aggregate_type="SITUATION",
            aggregate_id=situation.situation_id,
            event_type="OPS_SITUATION_AUTO_RUN_REQUESTED",
            idempotency_key=idempotency_key,
            payload_json=payload,
            payload_hash=hashlib.sha256(
                canonical_bytes(payload)
            ).hexdigest(),
            status="PENDING",
            available_at=now,
            max_attempts=8,
            trace_id=trace_id,
            created_at=now,
            updated_at=now,
        )
        await uow.outbox.add(outbox)
        self._log_auto_agent_decision(
            decision="ENQUEUED",
            reason=(
                "PREVIOUS_OUTBOX_FAILED"
                if latest is not None and latest.status == "FAILED"
                else "NEW_DIAGNOSIS_GENERATION"
            ),
            target_id=target.target_id,
            source_id=event_entity.diagnostic_source_id,
            situation_id=situation.situation_id,
            severity=situation.severity,
            agent_id=agent_id,
            cooldown_seconds=cooldown_seconds,
            outbox_id=outbox.outbox_id,
            outbox_status=outbox.status,
        )
