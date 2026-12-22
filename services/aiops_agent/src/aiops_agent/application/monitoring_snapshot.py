"""冻结监控绑定、指标目录和查询窗口的共享应用组件。"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from uuid import UUID

from aiops_agent.application.errors import validation_failed
from aiops_agent.application.managed_credentials import (
    AIOpsManagedCredentialService,
)
from aiops_agent.domain.evidence import DEFAULT_BASELINE_METRICS
from aiops_agent.domain.evidence.metric_time import canonical_metric_window
from aiops_agent.ports.diagnostic_source import (
    CAPABILITY_EVENT_QUERY,
    CAPABILITY_LOG_QUERY,
    CAPABILITY_METRIC_QUERY_RANGE,
    CAPABILITY_METRIC_DISCOVERY,
    CAPABILITY_ITEM_HISTORY,
)


class MonitoringSnapshotBuilder:
    """在事务内按 Agent 与 Target 权限冻结可重放的监控查询快照。"""

    def __init__(
        self,
        *,
        metric_catalog,
        default_window_seconds: int,
        max_response_bytes: int,
    ) -> None:
        self._metric_catalog = metric_catalog
        self._default_window_seconds = default_window_seconds
        self._max_response_bytes = max_response_bytes

    @property
    def metric_catalog(self):
        """关联资源取证复用同一已配置目录与清单哈希。"""
        return self._metric_catalog

    async def build(
        self,
        *,
        uow,
        domain_id: int,
        target,
        now: datetime,
        allowed_source_ids: tuple[UUID, ...] | None = None,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        requested_metric_codes: tuple[str, ...] | None = None,
    ) -> dict:
        if (window_start is None) != (window_end is None):
            raise validation_failed("观测窗口起止时间必须同时提供")
        resolved_end = window_end or now
        resolved_start = window_start or (
            resolved_end - timedelta(seconds=self._default_window_seconds)
        )
        if resolved_start >= resolved_end or resolved_end > now + timedelta(
            seconds=5
        ):
            raise validation_failed("观测窗口无效或结束时间位于未来")

        try:
            resolved_start, resolved_end = canonical_metric_window(resolved_start, resolved_end)
        except ValueError as exc:
            raise validation_failed(str(exc)) from exc

        monitors = await uow.targets.list_source_bindings(
            target_id=target.target_id,
            domain_id=domain_id,
            active_only=True,
        )
        if allowed_source_ids is not None:
            allowed = set(allowed_source_ids)
            monitors = [
                monitor
                for monitor in monitors
                if monitor.diagnostic_source_id in allowed
            ]

        snapshots = []
        initial_gaps = []
        observation_binding_ids = []
        log_binding_ids = []
        for monitor in monitors:
            source = await uow.diagnostic_sources.get_scoped(
                diagnostic_source_id=monitor.diagnostic_source_id,
                domain_id=domain_id,
            )
            if source is None or source.status != "ENABLED":
                initial_gaps.append(
                    self._gap(
                        monitor,
                        "DIAGNOSTIC_SOURCE_INACTIVE",
                        "监控源不存在或未激活",
                    )
                )
                continue
            # 健康状态只是上一轮探测快照。已启用且已授权的Source仍允许
            # 在本Turn预算内真实尝试一次，由执行结果形成Evidence Gap。
            configured = (monitor.capability_scope_json or {}).get(
                "metric_codes", DEFAULT_BASELINE_METRICS
            )
            if (
                not isinstance(configured, (list, tuple))
                or not configured
                or len(configured) > 64
                or not all(isinstance(item, str) and item for item in configured)
            ):
                raise validation_failed("监控绑定的 metric_codes 格式无效")
            configured_codes = tuple(dict.fromkeys(configured))
            if requested_metric_codes is None:
                requested_codes = configured_codes
            else:
                configured_set = set(configured_codes)
                requested_codes = tuple(
                    metric_code
                    for metric_code in dict.fromkeys(requested_metric_codes)
                    if metric_code in configured_set
                )
                if not requested_codes:
                    initial_gaps.append(
                        self._gap(
                            monitor,
                            "VISUALIZATION_METRICS_UNAVAILABLE",
                            "当前监控绑定未授权图表档案要求的指标",
                        )
                    )
            try:
                selected = self._metric_catalog.select(
                    requested_codes, db_type=target.db_type
                )
            except KeyError as exc:
                raise validation_failed("监控绑定引用了未知标准指标") from exc
            supported = tuple(
                item for item in selected if source.source_type in item.providers
            )
            selected_codes = {item.metric_code for item in selected}
            supported_codes = {item.metric_code for item in supported}
            declared = set((source.declared_capabilities_json or {}).keys())
            requested_capabilities = (monitor.capability_scope_json or {}).get(
                "capabilities"
            )
            if requested_capabilities is not None:
                if (
                    not isinstance(requested_capabilities, (list, tuple))
                    or not requested_capabilities
                    or not all(
                        isinstance(item, str) and item
                        for item in requested_capabilities
                    )
                ):
                    raise validation_failed(
                        "Source Binding capabilities 格式无效"
                    )
                effective = declared.intersection(requested_capabilities)
            else:
                effective = declared
            binding_id = str(monitor.resource_source_binding_id)
            if (
                CAPABILITY_EVENT_QUERY in effective
                or CAPABILITY_METRIC_DISCOVERY in effective
                or CAPABILITY_ITEM_HISTORY in effective
                or (
                    CAPABILITY_METRIC_QUERY_RANGE in effective
                    and bool(selected_codes)
                )
            ):
                observation_binding_ids.append(binding_id)
            if CAPABILITY_LOG_QUERY in effective:
                log_binding_ids.append(binding_id)
            snapshots.append(
                {
                    "binding_id": binding_id,
                    "binding_version": int(monitor.row_version),
                    "role": monitor.role,
                    "priority": int(monitor.priority),
                    "source_locator_key": monitor.source_locator_key,
                    "source_locator": dict(monitor.source_locator_json),
                    "source_locator_fingerprint": hashlib.sha256(
                        monitor.source_locator_key.encode("utf-8")
                    ).hexdigest(),
                    "mapping_overrides": dict(
                        monitor.mapping_overrides_json or {}
                    ),
                    "query_budget": dict(monitor.query_budget_json or {}),
                    "effective_capabilities": sorted(effective),
                    "resource_id": str(monitor.resource_id),
                    "resource_type_key": "DATABASE",
                    "source": freeze_source_config(source),
                    "metrics": [
                        item.model_dump(mode="json")
                        for item in supported
                        if CAPABILITY_METRIC_QUERY_RANGE in effective
                    ],
                    "unsupported_metrics": sorted(
                        selected_codes - supported_codes
                        if CAPABILITY_METRIC_QUERY_RANGE in effective
                        else ()
                    ),
                }
            )
        return {
            "window": {
                "start": resolved_start.isoformat(),
                "end": resolved_end.isoformat(),
            },
            "catalog_version": self._metric_catalog.version,
            "catalog_hash": self._metric_catalog.manifest_hash,
            "max_response_bytes": self._max_response_bytes,
            "bindings": snapshots,
            "observation_binding_ids": sorted(observation_binding_ids),
            "log_binding_ids": sorted(log_binding_ids),
            "initial_gaps": initial_gaps,
        }

    @staticmethod
    def _gap(monitor, code: str, detail: str) -> dict:
        return {
            "binding_id": str(monitor.resource_source_binding_id),
            "source_id": str(monitor.diagnostic_source_id),
            "code": code,
            "detail": detail,
        }


def oem_incidents_allowed(source, binding):
    """数据库告警入站和监控就绪提示使用相同的授权交集。"""
    scope = (binding.capability_scope_json or {}).get("capabilities")
    return (
        source.source_type == "OEM"
        and source.status == "ENABLED"
        and CAPABILITY_EVENT_QUERY in (source.declared_capabilities_json or {})
        and (scope is None or (isinstance(scope, (list, tuple)) and CAPABILITY_EVENT_QUERY in scope))
    )


def freeze_source_config(source):
    """冻结监控源配置；不将明文凭据写入快照。"""
    return {
        "source_id": str(source.diagnostic_source_id),
        "source_type": source.source_type,
        "adapter_id": source.adapter_id,
        "adapter_version": source.adapter_version,
        "config_version": int(source.row_version),
        "connectivity_status_at_plan": (
            source.connectivity_status
        ),
        "endpoint": source.endpoint,
        "secret_ref": (
            AIOpsManagedCredentialService.reference(
                domain_id=int(source.domain_id),
                external_key=source.diagnostic_source_id,
                credential_kind="diagnostic_source",
                credential_id=source.auth_credential_id,
            )
            if source.auth_credential_id
            else None
        ),
        "declared_capabilities": dict(
            source.declared_capabilities_json or {}
        ),
        "config": dict(source.config_json or {}),
    }
