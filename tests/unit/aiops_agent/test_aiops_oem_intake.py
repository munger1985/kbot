"""OEM 单源入站：真实适配器、事件关联、策略及诊断发件箱，模拟 OMS 和持久化。"""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

from platform_core.identity import uuid7
from aiops_agent.application.diagnostic_sources import SignalEventIntakeService
from aiops_agent.repositories.monitoring import DiagnosticSourceRepository
from aiops_agent.workers.oem_incidents import OEMIncidentWorker
from aiops_agent.workers.outbox_dispatcher import AIOpsDomainOutboxSink
from aiops_agent.application.monitoring_views import _database_ingress
from tests.unit.aiops_agent.test_aiops_oem_events import GUID, NOW, collection, events_adapter, incident


class OEMIntakeTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        domain = 7
        self.source = NS(
            diagnostic_source_id=uuid7(), source_type="OEM", adapter_id="oem", adapter_version="1.0.0",
            declared_capabilities_json={"event.query": {}}, domain_id=domain, tenant_id=uuid7(),
            endpoint="https://oem.example.test/em/api", status="ENABLED", row_version=1,
            config_json={}, connectivity_status="HEALTHY", auth_credential_id=uuid7(),
        )
        self.binding = NS(
            resource_source_binding_id=uuid7(), target_id=uuid7(), source_locator_key=GUID,
            row_version=1, capability_scope_json={}, mapping_overrides_json={},
        )
        target = NS(target_id=self.binding.target_id, domain_id=domain, tenant_id=self.source.tenant_id,
                    importance_level=5, status="ENABLED", display_name="测试库")
        self.uow = uow = MagicMock()
        uow.__aenter__.return_value = uow
        uow.__aexit__.return_value = False
        uow.platform_notifications = None
        uow.commit = AsyncMock()
        uow.runs = AsyncMock()
        uow.runs.database_now.return_value = NOW
        uow.runs.get_latest_by_situation_correlation.return_value = None
        uow.runs.get_active_by_situation.return_value = None
        uow.diagnostic_sources = AsyncMock()
        uow.diagnostic_sources.get_scoped.return_value = self.source
        uow.diagnostic_sources.oem_database_bindings.side_effect = lambda **kw: (
            [] if kw.get("after") else [(self.source, self.binding)]
        )
        uow.targets = AsyncMock()
        uow.targets.get_source_binding_by_locator.return_value = self.binding
        uow.targets.get_scoped.return_value = target
        uow.inbox = AsyncMock()
        uow.inbox.get_by_message.return_value = None
        uow.situations = AsyncMock()
        uow.situations.get_event_by_source.return_value = None
        uow.situations.get_active_situation.return_value = None
        uow.situations.latest_oem_signal.return_value = None
        uow.situations.has_open_signal_state.return_value = False
        uow.situations.add_event.side_effect = lambda e: setattr(uow.situations.latest_oem_signal, "return_value", e)
        uow.situations.add_situation.side_effect = lambda s: setattr(uow.situations.get_active_situation, "return_value", s)
        uow.agents = AsyncMock()
        uow.agents.resolve_auto_alert.return_value = (
            NS(agent_id=uuid7(), diagnostic_source_ids=(self.source.diagnostic_source_id,)),
            NS(rules_json={"auto_observe_min_severity": "CRITICAL"}),
        )
        uow.outbox = AsyncMock()
        uow.outbox.get_by_idempotency.return_value = None
        uow.outbox.get_latest_by_idempotency_prefix.return_value = None
        self.registry = MagicMock()
        secrets = AsyncMock()
        secrets.resolve.return_value = NS(values={})
        self.worker = OEMIncidentWorker(
            uow_factory=lambda: uow, registry=self.registry, secrets=secrets,
            intake=SignalEventIntakeService(
                uow_factory=lambda: uow, diagnostic_source_registry=self.registry,
                secret_store=secrets, system_agent_id=uuid7(), max_webhook_bytes=1024, payload_store=None,
            ),
        )

    async def poll(self, *items):
        adapter, calls = events_adapter(collection(list(items)))
        self.registry.create.return_value = adapter
        await self.worker.run_once()
        return calls

    async def test_only_oem_alert_escalation_duplicate_and_recovery(self):
        await self.poll(incident())
        self.uow.inbox.add.assert_awaited_once()
        self.uow.outbox.add.assert_not_awaited()
        critical = incident(severity="FATAL", timeUpdated="2026-10-28T06:56:00Z")
        await self.poll(critical)
        await self.poll(critical)
        await self.poll(incident(timeUpdated="2026-10-28T06:56:30Z"))
        await self.poll()
        self.assertEqual(self.uow.situations.add_event.await_count, 2)
        self.uow.outbox.add.assert_awaited_once()
        request = self.uow.outbox.add.await_args.args[0]
        self.assertEqual(request.event_type, "OPS_SITUATION_AUTO_RUN_REQUESTED")
        self.assertEqual(request.payload_json["target_id"], str(self.binding.target_id))
        turns = AsyncMock()
        turns.start_alert_diagnosis.return_value = {"conversation_id": "c", "turn_id": "t"}
        sink = AIOpsDomainOutboxSink(runtime_service=None, fallback=None, conversation_turn_service=turns)
        await sink.publish(request.event_type, request.payload_json)
        turns.start_alert_diagnosis.assert_awaited_once_with(request.payload_json)
        await self.poll(incident(isOpen=False, timeUpdated="2026-10-28T06:57:00Z"))
        self.assertEqual(self.uow.outbox.add.await_args.args[0].event_type, "OPS_SITUATION_RECOVERED")
        await self.poll(critical)
        self.assertEqual(self.uow.commit.await_count, 3)

    async def test_first_critical_signal_reaches_agent_but_message_is_not_an_instruction(self):
        await self.poll(incident(severity="CRITICAL", message="测试消息"))
        self.uow.outbox.add.assert_awaited_once()
        situation = self.uow.situations.add_situation.await_args.args[0]
        self.assertNotIn("测试消息", situation.title)
        self.assertEqual("测试消息", situation.summary)

    async def test_initial_clear_and_closed_incidents_are_not_faults(self):
        await self.poll(incident(severity="CLEAR"))
        await self.poll(incident(isOpen=False))
        self.uow.inbox.add.assert_not_awaited()
        self.uow.outbox.add.assert_not_awaited()

    async def test_no_receipt_for_wrong_target_or_revoked_mapping(self):
        await self.poll(incident(targets=[]))
        self.uow.targets.get_source_binding_by_locator.return_value = None
        await self.poll(incident(severity="CRITICAL"))
        self.uow.inbox.add.assert_not_awaited()

    async def test_no_agent_still_receives_signal(self):
        self.uow.agents.resolve_auto_alert.return_value = None
        await self.poll(incident(severity="CRITICAL"))
        self.uow.commit.assert_awaited_once()
        self.uow.outbox.add.assert_not_awaited()

    async def test_binding_without_event_access_never_contacts_oms(self):
        self.assertEqual(_database_ingress(self.source, [self.binding], set()), {self.binding.target_id})
        self.binding.capability_scope_json = {"capabilities": ["metric.query_range"]}
        self.assertFalse(_database_ingress(self.source, [self.binding], set()))
        self.assertFalse(await self.poll(incident()))
        self.registry.create.assert_not_called()

    async def test_scan_builds_database_scoped_query(self):
        session = MagicMock()
        session.execute = AsyncMock()
        session.execute.return_value = MagicMock()
        repo = DiagnosticSourceRepository(session, lambda: None)
        await repo.oem_database_bindings(after=uuid7())
        sql = str(session.execute.await_args.args[0]).lower()
        for field in ("domain_id", "lifecycle_status", "source_type", "resource_source_binding_id"):
            self.assertIn(field, sql)
