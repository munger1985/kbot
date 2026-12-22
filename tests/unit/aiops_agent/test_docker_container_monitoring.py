"""容器监控的来源身份、绑定与独立指标回归。"""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.orm import Session

from aiops_agent.adapters.diagnostic_sources.catalog import load_metric_catalog
from aiops_agent.adapters.diagnostic_sources.docker_containers import locator_key
from aiops_agent.adapters.diagnostic_sources.prometheus import PrometheusAdapter
from aiops_agent.adapters.diagnostic_sources.zabbix import ZabbixAdapter
from aiops_agent.application.errors import AIOpsApplicationError
from aiops_agent.application.monitoring_views import MonitoringApplicationService
from aiops_agent.entities import DiagnosticSourceEntity
from aiops_agent.monitoring import load_monitoring_profile_catalog
from aiops_agent.monitoring.catalog import resolve_metric_definitions
from aiops_agent.monitoring.query_policy import MonitoringQueryRejected, PromQueryPolicy, PromQueryPolicySnapshot
from aiops_agent.ports.diagnostic_source import (
    ContainerDiscoveryCandidate, DiagnosticSourceContext, InstanceDiscoveryRequest,
    InstanceDiscoveryResult, MetricsEvidenceRequest, MetricsEvidenceResult,
)
from platform_core.contracts.aiops import BusinessSystemResourceGraphCommit
from platform_core.contracts.aiops.configuration import ContainerCandidateFacts, InstanceDiscoveryRequest as DiscoveryRequest
from platform_core.contracts.aiops.monitoring import MonitoringViewRequest
from platform_core.identity import uuid7
from tests.unit.aiops_agent.test_business_system_publication_lifecycle import lab, publish, transition
from tests.unit.aiops_agent.test_resource_monitoring import configure_host


PROM_LOCATOR = {"resource_scope": "CONTAINER", "target_key": "wsl-container-01",
                "instance": "cadvisor:8080", "id": "/system.slice/docker-" + "a" * 64 + ".scope"}
ZABBIX_LOCATOR = {"resource_scope": "CONTAINER", "hostid": "41", "container_name": "/erp"}
CPU_KEY = 'docker.container_stats.cpu_usage.total.rate["/erp"]'
MEMORY_KEY = 'docker.container_stats.memory.usage_total["/erp"]'


class Response:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


def make_adapter(source_type):
    adapter_type = PrometheusAdapter if source_type == "PROMETHEUS" else ZabbixAdapter
    return adapter_type(
        context=DiagnosticSourceContext(source_id=str(uuid7()), source_type=source_type,
            adapter_id=source_type.lower(), adapter_version="1.0.0", config_version=1,
            endpoint="https://monitor.test", credentials={}, declared_capabilities={}, config={}),
        session=SimpleNamespace(get=Mock(return_value=Response())),
        request_timeout_seconds=2, webhook_replay_seconds=300,
    )


def prometheus_labels(**changes):
    return {"job": "cadvisor", "target_key": PROM_LOCATOR["target_key"],
            "instance": PROM_LOCATOR["instance"], "id": PROM_LOCATOR["id"],
            "image": "test/db", "name": "erp", **changes}


def item(hostid="41", key=CPU_KEY, **changes):
    return {"hostid": hostid, "key_": key, "status": "0", "state": "0",
            "value_type": "0" if key == CPU_KEY else "3", "units": "s" if key == CPU_KEY else "B",
            "hosts": [{"hostid": hostid, "name": "Docker " + hostid}], **changes}


def test_prometheus_discovery_does_not_confuse_a_host_or_a_same_name_container():
    adapter = make_adapter("PROMETHEUS")
    result = {"status": "success", "data": {"resultType": "vector",
        "result": [{"metric": labels} for labels in (
            prometheus_labels(), prometheus_labels(target_key="another-host"),
            prometheus_labels(id="/"), prometheus_labels(job="node"),
        )]}}
    adapter._response_json = AsyncMock(return_value=(result, "digest"))
    request = InstanceDiscoveryRequest(container_only=True, trace_id="fixture")
    found = asyncio.run(adapter.discover_instances(request))
    assert not found.host_candidates and not found.candidates
    assert {candidate.source_locator["target_key"] for candidate in found.container_candidates} == {"wsl-container-01", "another-host"}
    assert len({candidate.source_locator_key for candidate in found.container_candidates}) == 2
    exact = asyncio.run(adapter.discover_instances(request.model_copy(update={"container_locator": PROM_LOCATOR})))
    assert [candidate.source_locator for candidate in exact.container_candidates] == [PROM_LOCATOR]
    query = adapter._session.get.call_args.kwargs["params"]["query"]
    assert 'target_key="wsl-container-01"' in query and 'id="' + PROM_LOCATOR["id"] + '"' in query


@pytest.mark.parametrize(("image", "project", "category", "engine", "certainty"), [
    ("postgres:16", None, "DATABASE", "POSTGRESQL", "KNOWN_IMAGE"),
    ("docker.io/library/mysql:8.4", None, "DATABASE", "MYSQL", "KNOWN_IMAGE"),
    ("example.invalid:5000/custom/oracle19c:enterprise", None, "DATABASE", "ORACLE", "HINT"),
    ("example.invalid/custom/mysql-exporter", None, "OTHER", None, None),
    ("prom/mysqld-exporter:v0.20", None, "OBSERVABILITY", None, None),
    ("example.invalid/custom/oracle-db-exporter", "ammolite-aiops-observability", "OBSERVABILITY", None, None),
    ("example.invalid/custom/service", "kbot-aiops-observability", "OBSERVABILITY", None, None),
])
def test_prometheus_redacts_metadata_to_display_facts(image, project, category, engine, certainty):
    adapter = make_adapter("PROMETHEUS")
    labels = prometheus_labels()
    labels.update(image=image, container_label_com_docker_compose_project=project,
                  host_target_key="node-id", container_label_unrelated_secret="do-not-forward")
    adapter._response_json = AsyncMock(return_value=(
        {"status": "success", "data": {"resultType": "vector", "result": [{"metric": labels}]}}, "digest",
    ))
    found = asyncio.run(adapter.discover_instances(InstanceDiscoveryRequest(container_only=True, trace_id="fixture")))
    candidate, = found.container_candidates
    facts = candidate.container
    assert (facts.name, facts.image, facts.short_id) == ("erp", image, "a" * 12)
    assert (facts.host_key, facts.host_binding_key) == ("wsl-container-01", "node-id")
    assert (facts.category, facts.database_type, facts.database_certainty) == (category, engine, certainty)
    assert candidate.source_locator == PROM_LOCATOR
    assert "do-not-forward" not in candidate.model_dump_json()


def test_zabbix_discovery_uses_enabled_docker_items_grouped_by_host_id():
    adapter = make_adapter("ZABBIX")
    adapter._rpc = AsyncMock(return_value=([item(), item(key=MEMORY_KEY), item("42"),
                                           item("43", state="1"), item("44", "system.cpu.util")], "digest"))
    request = InstanceDiscoveryRequest(container_only=True, trace_id="fixture")
    found = asyncio.run(adapter.discover_instances(request))
    assert not found.host_candidates and not found.candidates
    assert {candidate.source_locator["hostid"] for candidate in found.container_candidates} == {"41", "42"}
    exact = asyncio.run(adapter.discover_instances(request.model_copy(update={"container_locator": ZABBIX_LOCATOR})))
    assert [candidate.source_locator for candidate in exact.container_candidates] == [ZABBIX_LOCATOR]
    method, params = adapter._rpc.call_args.args
    assert method == "item.get" and params["hostids"] == ["41"]
    assert set(params["filter"]["key_"]) == {CPU_KEY, MEMORY_KEY}


def metrics_request(source_type, locator):
    catalog = load_metric_catalog()
    codes = load_monitoring_profile_catalog(catalog).resolve_resource("container-overview", ("CONTAINER",)).metric_codes
    definitions = resolve_metric_definitions({"metrics": [catalog.get(code).model_dump() for code in codes]})
    now = datetime.now(UTC)
    return MetricsEvidenceRequest(
        target_id=str(uuid7()), binding_id=str(uuid7()), source_locator_key=locator_key(source_type, locator),
        source_locator=locator, metric_definitions=definitions,
        window_start=now-timedelta(hours=1), window_end=now, trace_id="fixture",
        requested_step_seconds=60, max_response_bytes=131072,
    )


def test_prometheus_samples_require_all_binding_labels_and_never_query_node():
    adapter = make_adapter("PROMETHEUS")
    bound = {key: value for key, value in PROM_LOCATOR.items() if key != "resource_scope"}
    request = metrics_request("PROMETHEUS", PROM_LOCATOR)
    adapter._query_range = AsyncMock(side_effect=[
        ([({"job": "cadvisor", **bound}, [(request.window_end, "1.5")])], "a" * 64),
        ([({"job": "cadvisor", **bound, "target_key": "other"}, [(request.window_end, "42")])], "b" * 64),
    ])
    result = asyncio.run(adapter.query_metrics(request))
    assert [observation.metric_code for observation in result.observations] == ["container.cpu.usage"]
    assert result.observations[0].series[0].points[0].value == 1.5
    assert any(gap.code == "SOURCE_TARGET_MISMATCH" and gap.metric_code == "container.memory.usage" for gap in result.gaps)
    for call in adapter._query_range.call_args_list:
        query = call.kwargs["query"]
        assert 'job="cadvisor"' in query and 'id="' + PROM_LOCATOR["id"] + '"' in query
        assert 'instance="cadvisor:8080"' in query and "node_" not in query


def test_promql_policy_requires_exact_container_scope_and_keeps_generic_queries_closed():
    policy = PromQueryPolicy(PromQueryPolicySnapshot())
    query = 'container_memory_usage_bytes{job="cadvisor",target_key="${host_target}",instance="${container_instance}",id="${container_id}"}'
    assert policy.validate(query, container_scope=True).target_scopes == ("CONTAINER",)
    with pytest.raises(MonitoringQueryRejected):
        policy.validate(query)
    with pytest.raises(MonitoringQueryRejected):
        policy.validate(query.replace('id="${container_id}"', 'id=~".*"'), container_scope=True)


def test_zabbix_samples_are_exact_items_without_host_metric_fallback():
    adapter = make_adapter("ZABBIX")
    request = metrics_request("ZABBIX", ZABBIX_LOCATOR)
    clock = int(request.window_end.timestamp())
    adapter._rpc = AsyncMock(side_effect=[
        ([{"hostid": "41", "host": "monitoring-host"}], "a" * 64),
        ([item(itemid="811")], "b" * 64),
        ([{"itemid": "811", "clock": clock, "value": "0.5"},
          {"itemid": "811", "clock": clock-60, "value": "0.25"}], "c" * 64),
        ([item("42", MEMORY_KEY, itemid="812")], "d" * 64),
    ])
    result = asyncio.run(adapter.query_metrics(request))
    assert result.observations[0].metric_code == "container.cpu.usage"
    assert [point.value for point in result.observations[0].series[0].points] == [0.25, 0.5]
    assert any(gap.metric_code == "container.memory.usage" and gap.code == "SOURCE_NO_DATA" for gap in result.gaps)
    assert adapter._rpc.await_args_list[0].args[1]["hostids"] == ["41"]
    assert adapter._rpc.await_args_list[1].args[1]["filter"] == {"key_": [CPU_KEY]}
    assert adapter._rpc.await_args_list[2].args[1]["itemids"] == ["811"]


@pytest.mark.parametrize(("source_type", "locator"), [
    ("PROMETHEUS", PROM_LOCATOR), ("ZABBIX", ZABBIX_LOCATOR),
])
def test_container_discover_publish_and_query_keep_own_binding(lab, source_type, locator):
    configure_host(lab)
    with Session(lab.engine) as session:
        source = session.get(DiagnosticSourceEntity, lab.source_id)
        source.source_type = source_type
        source.adapter_id = source_type.lower()
        session.commit()
    key = locator_key(source_type, locator)
    lab.adapter.discover_instances.return_value = InstanceDiscoveryResult(container_candidates=(
        ContainerDiscoveryCandidate(source_locator_key=key, source_locator=locator, display_name="ERP 容器",
            container=ContainerCandidateFacts(name="erp", host_key="test-host", host_name="测试宿主机")),
    ))

    async def run():
        page = await lab.service.discover_source_instances(scope=lab.scope, source_id=lab.source_id,
            request=DiscoveryRequest(resource_scope="CONTAINER"))
        assert not page.items and not page.host_items
        candidate, = page.container_items
        assert candidate.locator_key == key
        assert candidate.container.name == "erp"
        assert candidate.container.host_name == "测试宿主机"
        payload = lab.request.model_dump(mode="json")
        payload["resources"][1].update(resource_type_key="CONTAINER", architecture_layer_key="INFRASTRUCTURE")
        payload["resources"][1]["monitoring"]["candidate_ref"] = candidate.candidate_ref
        lab.request = BusinessSystemResourceGraphCommit.model_validate(payload)
        detail = await publish(lab)
        container = detail.resources[1].resource
        assert container.monitoring_bindings[0].source_locator == locator
        assert lab.adapter.discover_instances.call_args.args[0].container_locator == locator

        catalog = load_metric_catalog()
        service = MonitoringApplicationService(uow_factory=lab.service._uow_factory, metric_catalog=catalog,
            profile_catalog=load_monitoring_profile_catalog(catalog), diagnostic_source_registry=None,
            secret_store=None, max_response_bytes=262144)
        service._query_binding = AsyncMock(return_value=MetricsEvidenceResult())
        profiles = await service.list_profiles(scope=lab.scope, source_id=lab.source_id)
        assert any(p.profile_id == "container-overview" for p in profiles)
        request = MonitoringViewRequest(profile_id="container-overview", instance_ids=(container.resource_id,), window="1h")
        view = await service.get_view(scope=lab.scope, source_id=lab.source_id, request=request)
        assert {panel.metric_code for panel in view.panels} == {"container.cpu.usage", "container.memory.usage"}
        assert service._query_binding.call_args.kwargs["frozen"]["source_locator"] == locator
        with pytest.raises(AIOpsApplicationError):
            await service.get_view(scope=lab.scope, source_id=lab.source_id,
                request=request.model_copy(update={"profile_id": "host-overview"}))
        await transition(lab, detail, "disable", reason="测试下线")
        with pytest.raises(AIOpsApplicationError):
            await service.get_view(scope=lab.scope, source_id=lab.source_id, request=request)

    asyncio.run(run())
