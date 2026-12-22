"""Docker 容器身份发现：不扫描宿主机，也不把主机指标误作容器指标。"""

import hashlib
import json
import re

from aiops_agent.ports.diagnostic_source import ContainerDiscoveryCandidate, InstanceDiscoveryResult
from platform_core.contracts.aiops.configuration import ContainerCandidateFacts

from .base import DiagnosticSourceAdapterError


PROM_LABELS = ("target_key", "instance", "id")
_DOCKER_ID = re.compile(r"(?:/docker/|/docker-)([0-9a-f]{64})(?:[.]scope)?$")
_DOCKER_NAME = r"/?[a-zA-Z0-9][a-zA-Z0-9_.-]{0,254}"
_ZABBIX_HOST_ID = re.compile(r"[1-9][0-9]{0,19}")
_ZABBIX_STEMS = (
    "docker.container_stats.cpu_usage.total.rate",
    "docker.container_stats.memory.usage_total",
)
_ITEM = re.compile(r'(' + '|'.join(map(re.escape, _ZABBIX_STEMS)) + r')\["(' + _DOCKER_NAME + r')"\]')
_DISCOVERY_LIMIT = 1000
_MANAGED_PROJECTS = {"ammolite-aiops-observability", "kbot-aiops-observability"}
_MONITORING_IMAGES = {
    "prom/prometheus", "prom/alertmanager", "prom/node-exporter", "prom/mysqld-exporter",
    "grafana/alloy", "grafana/loki", "grafana/grafana", "ghcr.io/google/cadvisor",
    "quay.io/prometheuscommunity/postgres-exporter", "ghcr.io/iamseth/oracledb_exporter",
}
_DATABASE_IMAGES = {
    "mysql": "MYSQL", "postgres": "POSTGRESQL",
    "bitnami/mysql": "MYSQL", "bitnami/postgresql": "POSTGRESQL",
    "oracle/database": "ORACLE", "gvenzl/oracle-free": "ORACLE", "gvenzl/oracle-xe": "ORACLE",
    "container-registry.oracle.com/database/enterprise": "ORACLE",
    "container-registry.oracle.com/database/free": "ORACLE",
    "container-registry.oracle.com/database/express": "ORACLE",
}
_IMAGE_HINTS = (
    (re.compile(r"oracle(?:[-_]?db|[-_]?[0-9]{1,2}(?:c|ai|g)?)?"), "ORACLE"),
    (re.compile(r"postgres(?:ql)?(?:[-_]?[0-9]{1,2})?"), "POSTGRESQL"),
    (re.compile(r"mysql(?:[-_]?[0-9]{1,2})?"), "MYSQL"),
)


def _label(value, limit):
    return value[:limit] if isinstance(value, str) and value.strip() and value.isprintable() else None


def _image_repository(image):
    if not image:
        return ""
    parsed = image.lower().split("@", 1)[0].rsplit("/", 1)
    parsed[-1] = parsed[-1].split(":", 1)[0]
    return "/".join(parsed).removeprefix("docker.io/").removeprefix("index.docker.io/").removeprefix("library/")


def _prometheus_facts(labels, locator, short_id):
    image = _label(labels.get("image"), 384)
    repository = _image_repository(image)
    category, db_type, certainty = "OTHER", None, None
    project = _label(labels.get("container_label_com_docker_compose_project"), 256)
    if project in _MANAGED_PROJECTS or repository in _MONITORING_IMAGES:
        category = "OBSERVABILITY"
    elif repository in _DATABASE_IMAGES:
        category, db_type, certainty = "DATABASE", _DATABASE_IMAGES[repository], "KNOWN_IMAGE"
    else:
        basename = repository.rsplit("/", 1)[-1]
        for pattern, engine in _IMAGE_HINTS:
            if pattern.fullmatch(basename):
                category, db_type, certainty = "DATABASE", engine, "HINT"
                break
    host_binding_key = _label(labels.get("host_target_key"), 512)
    host_key = locator["target_key"]
    return ContainerCandidateFacts(
        name=_label(labels["name"].lstrip("/"), 256) or short_id,
        host_key=host_key, host_name=host_binding_key[:256] if host_binding_key else host_key[:256],
        host_binding_key=host_binding_key, image=image, short_id=short_id,
        category=category, database_type=db_type, database_certainty=certainty,
    )


def valid_locator(source_type, locator):
    if not isinstance(locator, dict) or locator.get("resource_scope") != "CONTAINER":
        return False
    if source_type == "PROMETHEUS":
        return (
            set(locator) == {*PROM_LABELS, "resource_scope"}
            and all(isinstance(locator[k], str) and 0 < len(locator[k]) <= 512
                    and locator[k].isprintable() for k in PROM_LABELS)
            and bool(_DOCKER_ID.search(locator["id"]))
        )
    if source_type == "ZABBIX":
        return (
            set(locator) == {"hostid", "container_name", "resource_scope"}
            and isinstance(locator["hostid"], str)
            and bool(_ZABBIX_HOST_ID.fullmatch(locator["hostid"]))
            and isinstance(locator["container_name"], str)
            and bool(re.fullmatch(_DOCKER_NAME, locator["container_name"]))
        )
    return False


def locator_key(source_type, locator):
    payload = json.dumps([source_type, locator], sort_keys=True, ensure_ascii=True)
    return "container:" + hashlib.sha256(payload.encode()).hexdigest()


def require_locator(source_type, key, locator):
    if not valid_locator(source_type, locator) or key != locator_key(source_type, locator):
        raise DiagnosticSourceAdapterError("SOURCE_TARGET_MISMATCH", "容器监控身份无效")


def _page(candidates, request):
    keys = sorted(k for k in candidates if request.after_locator_key is None or k > request.after_locator_key)
    return InstanceDiscoveryResult(container_candidates=tuple(candidates[k] for k in keys[:request.limit]))


def _truncated():
    raise DiagnosticSourceAdapterError("SOURCE_RESULT_TRUNCATED", "容器候选超过采集源的发现上限，请缩小来源范围")


def _invalid():
    raise DiagnosticSourceAdapterError("SOURCE_RESPONSE_INVALID", "容器发现响应无效")


async def discover_prometheus(adapter, request):
    """以新鲜的 cAdvisor 样本证明容器存在，而非根据历史系列或名称猜测。"""
    from .prometheus import _escape_prometheus_label

    bound = request.container_locator
    if bound is not None and not valid_locator("PROMETHEUS", bound):
        return InstanceDiscoveryResult()
    constraints = ('job="cadvisor"', 'image!=""', 'name!=""')
    matchers = tuple(
        f'{key}="{_escape_prometheus_label(bound[key])}"' if bound else f'{key}!=""'
        for key in PROM_LABELS
    )
    query = "container_last_seen{" + ",".join((*constraints, *matchers)) + "} > (time() - 300)"
    async with adapter._session.get(
        adapter._endpoint().rstrip("/") + "/api/v1/query",
        headers=adapter._headers(), params={"query": query, "limit": _DISCOVERY_LIMIT + 1},
        timeout=adapter._timeout,
    ) as response:
        payload, _ = await adapter._response_json(response, max_bytes=2 * 1024 * 1024)
    if not isinstance(payload, dict) or payload.get("status") != "success":
        _invalid()
    data = payload.get("data")
    if not isinstance(data, dict) or data.get("resultType") != "vector" or not isinstance(data.get("result"), list):
        _invalid()
    if payload.get("warnings") or len(data["result"]) > _DISCOVERY_LIMIT:
        _truncated()
    candidates = {}
    for item in data["result"]:
        if not isinstance(item, dict) or not isinstance(item.get("metric"), dict):
            _invalid()
        labels = item["metric"]
        if labels.get("job") != "cadvisor" or not labels.get("image") or not isinstance(labels.get("name"), str) or not labels["name"]:
            continue
        locator = {"resource_scope": "CONTAINER", **{key: labels.get(key) for key in PROM_LABELS}}
        if not valid_locator("PROMETHEUS", locator) or (bound is not None and locator != bound):
            continue
        key = locator_key("PROMETHEUS", locator)
        short_id = _DOCKER_ID.search(locator["id"])[1][:12]
        candidates[key] = ContainerDiscoveryCandidate(source_locator_key=key, source_locator=locator,
            display_name=f'{labels["name"][:144]} · {locator["target_key"][:80]} · {short_id}',
            container=_prometheus_facts(labels, locator, short_id))
    return _page(candidates, request)


def zabbix_item_key(stem, name):
    return f'{stem}["{name}"]'


def zabbix_container_metric_key(template, name):
    for stem in _ZABBIX_STEMS:
        if template == zabbix_item_key(stem, "${container_name}"):
            return zabbix_item_key(stem, name)
    raise DiagnosticSourceAdapterError("SOURCE_QUERY_UNSUPPORTED", "容器指标未使用受控的 Docker Item")


async def discover_zabbix(adapter, request):
    """使用官方 Agent 2 Docker 模板低级别发现生成的实际 Item，而非普通 Host。"""
    bound = request.container_locator
    if bound is not None and not valid_locator("ZABBIX", bound):
        return InstanceDiscoveryResult()
    params = {
        "output": ["hostid", "key_", "units", "value_type", "status", "state"],
        "selectHosts": ["hostid", "host", "name"],
        "monitored": True,
        "filter": {"state": 0, "status": 0},
        "limit": _DISCOVERY_LIMIT + 1,
    }
    if bound is None:
        params.update(search={"key_": [stem + "[" for stem in _ZABBIX_STEMS]},
            startSearch=True, searchByAny=True)
    else:
        params["hostids"] = [bound["hostid"]]
        params["filter"]["key_"] = [zabbix_item_key(stem, bound["container_name"]) for stem in _ZABBIX_STEMS]
    rows, _ = await adapter._rpc("item.get", params, max_bytes=2 * 1024 * 1024)
    if not isinstance(rows, list):
        _invalid()
    if len(rows) > _DISCOVERY_LIMIT:
        _truncated()
    candidates = {}
    for item in rows:
        if not isinstance(item, dict) or not isinstance(item.get("key_"), str):
            _invalid()
        match = _ITEM.fullmatch(item["key_"])
        if not match or str(item.get("status")) != "0" or str(item.get("state")) != "0":
            continue
        stem, name = match.groups()
        expected_type, unit = ("0", "s") if stem == _ZABBIX_STEMS[0] else ("3", "B")
        if str(item.get("value_type")) != expected_type or item.get("units") != unit:
            continue
        host_id = str(item.get("hostid", ""))
        hosts = item.get("hosts")
        if not isinstance(hosts, list) or len(hosts) != 1 or not isinstance(hosts[0], dict) or str(hosts[0].get("hostid")) != host_id:
            _invalid()
        locator = {"resource_scope": "CONTAINER", "hostid": host_id, "container_name": name}
        if not valid_locator("ZABBIX", locator) or (bound is not None and locator != bound):
            continue
        key = locator_key("ZABBIX", locator)
        host_name = _label(hosts[0].get("name"), 256) or _label(hosts[0].get("host"), 256) or host_id
        candidates[key] = ContainerDiscoveryCandidate(source_locator_key=key, source_locator=locator,
            display_name=f'{name[:150]} · {host_name[:78]} (#{host_id})',
            container=ContainerCandidateFacts(name=name.lstrip("/"), host_key=host_id, host_name=host_name))
    return _page(candidates, request)
