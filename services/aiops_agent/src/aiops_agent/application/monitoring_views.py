"""实时监控来源、实例、Profile 与 View 应用用例。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from aiohttp import ClientError

from aiops_agent.adapters.diagnostic_sources.base import (
    DiagnosticSourceAdapterError,
)
from aiops_agent.application.errors import (
    AIOpsApplicationError,
    resource_not_found,
)
from aiops_agent.application.monitoring_snapshot import (
    MonitoringSnapshotBuilder, freeze_source_config, oem_incidents_allowed,
)
from platform_core.contracts.aiops.monitoring import (
    MonitoringBaselinePeriod,
    MonitoringBusinessSystemSummary,
    MonitoringResourceSummary,
    MonitoringGap,
    MonitoringInstanceSummary,
    MonitoringSourceSummary,
    MonitoringSeriesBaseline,
    MonitoringView,
    MonitoringViewRequest,
    MonitoringWindow,
)
from aiops_agent.contracts.evidence import ObservationGap
from aiops_agent.domain.evidence import METRIC_ROLE_AVAILABILITY
from aiops_agent.monitoring import (
    MonitoringQueryError,
    MonitoringViewBuilder,
    build_monitoring_cache_key,
    project_source_readiness,
    resolve_metric_definitions,
    resolve_monitoring_baseline_window,
    resolve_monitoring_window,
)
from aiops_agent.ports.diagnostic_source import (
    CAPABILITY_EVENT_RECEIVE,
    DiagnosticSourceContext,
    MetricsEvidenceResult,
    MetricsEvidenceRequest,
)


def _database_ingress(source, bindings, alertmanager_targets):
    if source.source_type == "OEM":
        return {item.target_id for item in bindings if oem_incidents_allowed(source, item)}
    return alertmanager_targets


def _availability_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(float(value))
    normalized = str(value).strip().upper()
    if normalized in {"UP", "AVAILABLE", "ONLINE", "TRUE", "1"}:
        return True
    if normalized in {"DOWN", "UNAVAILABLE", "OFFLINE", "FALSE", "0"}:
        return False
    return None


class MonitoringApplicationService:
    """只通过 UoW、冻结快照和 Adapter 生成脱敏实时视图。"""

    def __init__(
        self,
        *,
        uow_factory,
        metric_catalog,
        profile_catalog,
        diagnostic_source_registry,
        secret_store,
        max_response_bytes: int,
    ):
        self._uow_factory = uow_factory
        self._metric_catalog = metric_catalog
        self._profile_catalog = profile_catalog
        self._diagnostic_source_registry = diagnostic_source_registry
        self._secret_store = secret_store
        self._max_response_bytes = max_response_bytes
        self._snapshot_builder = MonitoringSnapshotBuilder(
            metric_catalog=metric_catalog,
            default_window_seconds=3600,
            max_response_bytes=max_response_bytes,
        )
        self._view_builder = MonitoringViewBuilder(
            metric_catalog=metric_catalog
        )
        self._cache: dict[str, tuple[datetime, MonitoringView]] = {}
        from aiops_agent.application.monitoring_native import NativeMonitoringService
        self.native = NativeMonitoringService(self)

    async def list_business_systems(self, *, scope) -> tuple[MonitoringBusinessSystemSummary, ...]:
        """先列出授权系统与资源，再投影每个资源的监控来源；目录读取不发起采集。"""
        async with self._uow_factory() as uow:
            rows = await uow.business_systems.list_monitoring_catalog(
                tenant_id=getattr(scope, "tenant_id", None), domain_id=scope.domain_id,
            )
            systems, resources, source_cache = {}, {}, {}
            for system, resource, target, binding in rows:
                systems.setdefault(system.business_system_id, system)
                if resource is None:
                    continue
                key = (system.business_system_id, resource.resource_id)
                record = resources.setdefault(key, [resource, target, []])
                if binding is None:
                    continue
                source_id = binding.diagnostic_source_id
                if source_id not in source_cache:
                    source_cache[source_id] = await uow.diagnostic_sources.get_scoped(
                        diagnostic_source_id=source_id, domain_id=scope.domain_id,
                    )
                source = source_cache[source_id]
                if source is None or source.source_type not in {"PROMETHEUS", "ZABBIX", "OEM"}:
                    continue
                if getattr(source, "tenant_id", None) != getattr(scope, "tenant_id", None):
                    continue
                if resource.resource_type_key == "EXADATA" and source.source_type != "OEM":
                    continue
                record[2].append(self._source_summary(
                    source, 1, alert_ingress_ready=False,
                ))
            result = []
            for system_id, system in systems.items():
                items = []
                for (owner_id, _), (resource, target, bound_sources) in resources.items():
                    if owner_id != system_id:
                        continue
                    instance_id = target.target_id if target is not None else resource.resource_id
                    ready = next((source for source in bound_sources if source.monitoring_readiness == "READY"), None)
                    supported = resource.resource_type_key in {"DATABASE", "PHYSICAL_SERVER", "VIRTUAL_MACHINE", "CONTAINER", "EXADATA", "ORACLE_ASM", "ORACLE_RAC", "ORACLE_LISTENER"}
                    enabled = resource.resource_type_key != "DATABASE" or target is not None and target.status == "ENABLED"
                    gaps = ()
                    if not supported or not enabled or not bound_sources:
                        gaps = (MonitoringGap(
                            scope="INSTANCE", instance_id=instance_id,
                            code="RESOURCE_MONITORING_UNAVAILABLE",
                            detail=("该资源类型暂无实时监控视图" if not supported else
                                    "数据库资源已停用" if not enabled else "该资源尚未绑定可查询指标的监控源"),
                        ),)
                    items.append(MonitoringResourceSummary(
                        instance_id=instance_id, display_name=resource.display_name,
                        db_type=target.db_type if target is not None else None,
                        resource_type_key=resource.resource_type_key,
                        business_system_id=system_id, business_system_name=system.display_name,
                        resource_id=resource.resource_id, resource_name=resource.display_name,
                        status="PARTIAL",
                        monitoring_readiness="CAPABILITY_MISSING" if gaps else
                            "READY" if ready else bound_sources[0].monitoring_readiness,
                        diagnostic_readiness="PARTIAL", capability_gaps=gaps,
                        sources=tuple(bound_sources),
                    ))
                result.append(MonitoringBusinessSystemSummary(
                    business_system_id=system_id, display_name=system.display_name, resources=tuple(items),
                ))
            return tuple(result)

    async def list_sources(self, *, scope) -> tuple[MonitoringSourceSummary, ...]:
        async with self._uow_factory() as uow:
            sources = await uow.diagnostic_sources.page_scoped(
                domain_id=scope.domain_id,
                statuses=None,
                before_created_at=None,
                before_id=None,
                limit=1000,
            )
            alert_ingress_targets = await self._alert_ingress_target_ids(
                uow=uow,
                domain_id=scope.domain_id,
                sources=sources,
            )
            summaries = []
            for source in sources:
                if source.source_type not in {"PROMETHEUS", "ZABBIX", "OEM"}:
                    continue
                bindings = await uow.targets.list_source_bindings_by_source(
                    diagnostic_source_id=source.diagnostic_source_id,
                    domain_id=scope.domain_id,
                )
                active = [item for item in bindings if item.status == "ACTIVE"]
                enabled_target_ids = set()
                for binding in active:
                    target = await uow.targets.get_scoped(
                        target_id=binding.target_id,
                        domain_id=scope.domain_id,
                    )
                    if target is not None and target.status == "ENABLED":
                        enabled_target_ids.add(target.target_id)
                hardware = await self._hardware_rows(uow=uow, scope=scope, source_id=source.diagnostic_source_id)
                summaries.append(
                    self._source_summary(
                        source,
                        len(enabled_target_ids) + len({resource.resource_id for resource, _, _ in hardware}),
                        alert_ingress_ready=(
                            bool(enabled_target_ids)
                            and enabled_target_ids.issubset(_database_ingress(source, active, alert_ingress_targets))
                        ),
                    )
                )
            return tuple(
                sorted(
                    summaries,
                    key=lambda item: (item.display_name, str(item.source_id)),
                )
            )

    async def list_instances(
        self, *, scope, source_id: UUID
    ) -> tuple[MonitoringInstanceSummary, ...]:
        async with self._uow_factory() as uow:
            assert uow.business_systems is not None
            source = await self._source(uow, scope.domain_id, source_id)
            bindings = await uow.targets.list_source_bindings_by_source(
                diagnostic_source_id=source_id,
                domain_id=scope.domain_id,
            )
            active = [item for item in bindings if item.status == "ACTIVE"]
            mapped_targets = []
            for binding in active:
                target = await uow.targets.get_scoped(
                    target_id=binding.target_id,
                    domain_id=scope.domain_id,
                )
                if target is None or target.status != "ENABLED":
                    continue
                mapped_targets.append((target, binding))
            alert_ingress_targets = await self._alert_ingress_target_ids(
                uow=uow,
                domain_id=scope.domain_id,
            )
            mapped_target_ids = {target.target_id for target, _ in mapped_targets}
            source_summary = self._source_summary(
                source,
                len(mapped_targets),
                alert_ingress_ready=(
                    bool(mapped_target_ids)
                    and mapped_target_ids.issubset(_database_ingress(
                        source, [binding for _, binding in mapped_targets], alert_ingress_targets
                    ))
                ),
            )
            context_scope = {"domain_id": scope.domain_id}
            if hasattr(scope, "tenant_id"):
                context_scope["tenant_id"] = scope.tenant_id
            contexts = await uow.business_systems.find_contexts_for_targets(
                target_ids=mapped_target_ids,
                **context_scope,
            )
            instances = [
                self._instance_summary(
                    target=target,
                    binding=binding,
                    source=source_summary,
                    context=contexts.get(target.target_id),
                )
                for target, binding in mapped_targets
            ]
            for resource, binding, system in await self._hardware_rows(uow=uow, scope=scope, source_id=source_id):
                if any(item.instance_id == resource.resource_id for item in instances):
                    continue
                hardware_source = self._source_summary(source, 1, alert_ingress_ready=False)
                instances.append(self._hardware_summary(resource=resource, system=system, source=hardware_source))
            return tuple(
                sorted(
                    instances,
                    key=lambda item: (item.display_name, str(item.instance_id)),
                )
            )

    async def list_profiles(self, *, scope, source_id: UUID):
        async with self._uow_factory() as uow:
            source = await self._source(uow, scope.domain_id, source_id)
            bindings = await uow.targets.list_source_bindings_by_source(
                diagnostic_source_id=source_id,
                domain_id=scope.domain_id,
            )
            databases = []
            for binding in bindings:
                if binding.status != "ACTIVE":
                    continue
                target = await uow.targets.get_scoped(
                    target_id=binding.target_id,
                    domain_id=scope.domain_id,
                )
                if target is None or target.status != "ENABLED":
                    continue
                databases.append((target.db_type, target.version_code or ""))
            hardware = await self._hardware_rows(uow=uow, scope=scope, source_id=source_id)
            hardware_by_profile = {}
            for resource, binding, _ in hardware:
                profile_id = self._hardware_profile(source.source_type, resource, binding)
                if profile_id:
                    hardware_by_profile.setdefault(profile_id, set()).add(resource.resource_type_key)
        profiles = list(self._profile_catalog.list_for_databases(tuple(databases))) if databases else []
        for profile_id in ("host-overview", "container-overview"):
            hardware_types = tuple(sorted(hardware_by_profile.get(profile_id, ())))
            if hardware_types:
                profiles.append(self._profile_catalog.resolve_resource(profile_id, hardware_types).summary())
        return tuple(profiles)

    async def list_target_profiles(self, *, scope, target_id: UUID):
        async with self._uow_factory() as uow:
            target = await uow.targets.get_scoped(
                target_id=target_id, domain_id=scope.domain_id
            )
            if target is None or target.status != "ENABLED":
                raise resource_not_found("Monitoring Instance")
            return self._profile_catalog.list_for_databases(
                ((target.db_type, target.version_code or ""),)
            )

    async def get_target_view(
        self,
        *,
        scope,
        target_id: UUID,
        source_id: UUID,
        profile_id: str,
        window: str,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        compare_source_id: UUID | None = None,
        baseline: MonitoringBaselinePeriod = "1w",
    ) -> MonitoringView:
        generated_at = datetime.now(UTC)
        explicit_window = self._explicit_window(
            window_start=window_start,
            window_end=window_end,
            now=generated_at,
        )
        try:
            request = MonitoringViewRequest(
                profile_id=profile_id,
                instance_ids=(target_id,),
                window=window,
            )
        except ValueError as exc:
            raise AIOpsApplicationError(
                code="MONITORING_REQUEST_INVALID",
                message="实时监控请求参数无效",
                status_code=422,
            ) from exc
        if compare_source_id == source_id:
            raise AIOpsApplicationError(
                code="MONITORING_COMPARE_SOURCE_INVALID",
                message="对比来源必须与主来源不同",
                status_code=422,
            )
        primary = await self.get_view(
            scope=scope,
            source_id=source_id,
            request=request,
            now=generated_at,
            window_override=explicit_window,
        )
        primary = self._attach_baselines(
            primary,
            await self.get_view(
                scope=scope,
                source_id=source_id,
                request=request,
                now=generated_at,
                window_override=resolve_monitoring_baseline_window(
                    baseline, now=generated_at
                ),
                reduce_observed_statuses=False,
            ),
            baseline,
        )
        if compare_source_id is None:
            return primary
        comparison = await self.get_view(
            scope=scope,
            source_id=compare_source_id,
            request=request,
            now=generated_at,
            window_override=explicit_window,
        )
        comparison = self._attach_baselines(
            comparison,
            await self.get_view(
                scope=scope,
                source_id=compare_source_id,
                request=request,
                now=generated_at,
                window_override=resolve_monitoring_baseline_window(
                    baseline, now=generated_at
                ),
                reduce_observed_statuses=False,
            ),
            baseline,
        )
        return self._merge_comparison(primary, comparison)

    async def get_view(
        self,
        *,
        scope,
        source_id: UUID,
        request: MonitoringViewRequest,
        now: datetime | None = None,
        window_override: MonitoringWindow | None = None,
        reduce_observed_statuses: bool = True,
    ) -> MonitoringView:
        if request.profile_id in {"host-overview", "container-overview"}:
            return await self._get_hardware_view(scope=scope, source_id=source_id, request=request, now=now, window_override=window_override)
        generated_at = (now or datetime.now(UTC)).astimezone(UTC)
        requested = set(request.instance_ids)
        window = window_override or resolve_monitoring_window(
            request.window, now=generated_at
        )
        async with self._uow_factory() as uow:
            source = await self._source(uow, scope.domain_id, source_id)
            bindings = [
                item
                for item in await uow.targets.list_source_bindings_by_source(
                    diagnostic_source_id=source_id,
                    domain_id=scope.domain_id,
                )
                if item.status == "ACTIVE" and item.target_id in requested
            ]
            if {item.target_id for item in bindings} != requested:
                raise resource_not_found("Monitoring Instance")
            targets = []
            for binding in bindings:
                target = await uow.targets.get_scoped(
                    target_id=binding.target_id,
                    domain_id=scope.domain_id,
                )
                if target is None or target.status != "ENABLED":
                    raise resource_not_found("Monitoring Instance")
                targets.append((target, binding))
            try:
                profile = self._profile_catalog.resolve(
                    request.profile_id,
                    tuple(
                        (target.db_type, target.version_code or "")
                        for target, _ in targets
                    ),
                )
            except KeyError as exc:
                raise AIOpsApplicationError(
                    code="MONITORING_PROFILE_NOT_FOUND",
                    message="Monitoring Profile 不存在",
                    status_code=404,
                ) from exc
            except LookupError as exc:
                raise AIOpsApplicationError(
                    code="MONITORING_PROFILE_INCOMPATIBLE",
                    message="Monitoring Profile 与数据库类型或版本不兼容",
                    status_code=422,
                ) from exc
            alert_ingress_targets = await self._alert_ingress_target_ids(
                uow=uow,
                domain_id=scope.domain_id,
            )
            source_summary = self._source_summary(
                source,
                len(bindings),
                alert_ingress_ready=(
                    bool(requested)
                    and requested.issubset(_database_ingress(source, bindings, alert_ingress_targets))
                ),
            )
            self._validate_query_gate(source_summary, profile, targets)
            cache_key = build_monitoring_cache_key(
                domain_id=str(scope.domain_id),
                source_id=source_id,
                instance_ids=request.instance_ids,
                profile_id=profile.profile_id,
                profile_version=profile.version,
                profile_variant_ids=profile.resolved_variant_ids,
                window=(
                    request.window
                    if window.name is not None
                    else f"{window.start.isoformat()}/{window.end.isoformat()}"
                ),
                end_time=generated_at,
                binding_versions=tuple(
                    int(item.row_version) for _, item in targets
                ),
                source_config_version=int(source.row_version),
            )
            cached = self._cache.get(cache_key)
            if cached is not None and cached[0] > generated_at:
                return cached[1]
            instances = tuple(
                self._instance_summary(
                    target=target, binding=binding, source=source_summary
                )
                for target, binding in targets
            )
            observations = []
            gaps = []
            for target, binding in targets:
                try:
                    snapshot = await self._snapshot_builder.build(
                        uow=uow,
                        domain_id=scope.domain_id,
                        target=target,
                        now=generated_at,
                        allowed_source_ids=(source_id,),
                        window_start=window.start,
                        window_end=window.end,
                        requested_metric_codes=profile.metric_codes,
                    )
                except (AIOpsApplicationError, KeyError, ValueError):
                    gaps.append(
                        MonitoringGap(
                            scope="INSTANCE",
                            source_id=source_id,
                            instance_id=target.target_id,
                            code="SOURCE_CONFIGURATION_INVALID",
                            detail="监控源或实例映射配置无效",
                        )
                    )
                    continue
                gaps.extend(
                    self._snapshot_gap(target.target_id, source_id, item)
                    for item in snapshot["initial_gaps"]
                )
                if not snapshot["bindings"]:
                    continue
                frozen = snapshot["bindings"][0]
                result = await self._query_binding(
                    target_id=target.target_id,
                    frozen=frozen,
                    window=window,
                    trace_id=scope.trace_id,
                    max_response_bytes=max(
                        1024, self._max_response_bytes // len(targets)
                    ),
                )
                observations.extend(result.observations)
                gaps.extend(
                    MonitoringGap(
                        scope="METRIC" if item.metric_code else "INSTANCE",
                        source_id=source_id,
                        instance_id=target.target_id,
                        metric_code=item.metric_code,
                        code=item.code,
                        detail=item.detail,
                        retryable=item.retryable,
                    )
                    for item in result.gaps
                )
        try:
            view = self._view_builder.build(
                source=source_summary,
                profile=profile,
                window=window,
                instances=instances,
                observations=tuple(observations),
                gaps=tuple(gaps),
                generated_at=generated_at,
            )
        except MonitoringQueryError as exc:
            raise AIOpsApplicationError(
                code=exc.code,
                message=str(exc),
                status_code=(
                    409 if exc.code == "MONITORING_SOURCE_NOT_READY" else 422
                ),
            ) from exc
        if len(view.model_dump_json().encode("utf-8")) > self._max_response_bytes:
            raise AIOpsApplicationError(
                code="MONITORING_QUERY_BUDGET_EXCEEDED",
                message="标准化监控视图超过单次响应预算",
                status_code=422,
            )
        if reduce_observed_statuses:
            await self._reduce_observed_statuses(observations)
        self._cache[cache_key] = (generated_at + timedelta(seconds=15), view)
        return view

    @staticmethod
    async def _hardware_rows(*, uow, scope, source_id):
        return await uow.business_systems.list_observable_hardware(
            domain_id=scope.domain_id, source_id=source_id,
            tenant_id=getattr(scope, "tenant_id", None),
        )

    @staticmethod
    def _hardware_summary(*, resource, system, source):
        return MonitoringInstanceSummary(
            instance_id=resource.resource_id, resource_id=resource.resource_id,
            display_name=resource.display_name, resource_name=resource.display_name,
            resource_type_key=resource.resource_type_key, db_type=None,
            business_system_id=system.business_system_id, business_system_name=system.display_name,
            status="PARTIAL", monitoring_readiness=source.monitoring_readiness,
            diagnostic_readiness="PARTIAL", diagnostic_gaps=source.diagnostic_gaps,
            capability_gaps=source.capability_gaps,
        )

    @staticmethod
    def _hardware_profile(source_type, resource, binding):
        scope = (binding.source_locator_json or {}).get("resource_scope")
        if resource.resource_type_key == "CONTAINER" and source_type in {"PROMETHEUS", "ZABBIX"}:
            return "container-overview" if scope == "CONTAINER" else None
        if source_type in {"PROMETHEUS", "OEM"} and scope == "HOST":
            return "host-overview"
        return None

    async def _get_hardware_view(self, *, scope, source_id, request, now=None, window_override=None):
        """每次请求重新检查系统归属，不复用撤销关联前的硬件缓存。"""
        generated_at = now or datetime.now(UTC)
        window = window_override or resolve_monitoring_window(request.window, now=generated_at)
        async with self._uow_factory() as uow:
            source = await self._source(uow, scope.domain_id, source_id)
            if source.source_type not in {"PROMETHEUS", "ZABBIX", "OEM"}:
                raise resource_not_found("Hardware Monitoring Source")
            rows = await self._hardware_rows(uow=uow, scope=scope, source_id=source_id)
            by_resource = {}
            for resource, binding, system in rows:
                if resource.resource_id in request.instance_ids and self._hardware_profile(source.source_type, resource, binding) == request.profile_id:
                    by_resource.setdefault(resource.resource_id, (resource, binding, system))
            if set(by_resource) != set(request.instance_ids):
                raise resource_not_found("Monitoring Resource")
            profile = self._profile_catalog.resolve_resource(request.profile_id, tuple(row[0].resource_type_key for row in by_resource.values()))
            source_summary = self._source_summary(source, len(by_resource), alert_ingress_ready=False)
            definitions = tuple(self._metric_catalog.get(code) for code in profile.metric_codes)
            frozen_source = freeze_source_config(source)
            instances = tuple(self._hardware_summary(resource=resource, system=system, source=source_summary) for resource, _, system in by_resource.values())
            frozen = [(resource.resource_id, {
                "binding_id": str(binding.resource_source_binding_id),
                "resource_id": str(resource.resource_id), "binding_version": int(binding.row_version),
                "source_locator_key": binding.source_locator_key,
                "source_locator": dict(binding.source_locator_json),
                "metrics": [definition.model_dump(mode="json") for definition in definitions],
                "source": frozen_source,
            }) for resource, binding, system in by_resource.values()]
        try:
            self._view_builder._validate_request(source_summary, profile, instances)
        except MonitoringQueryError as exc:
            raise AIOpsApplicationError(code=exc.code, message=str(exc), status_code=409 if exc.code == "MONITORING_SOURCE_NOT_READY" else 422) from exc
        observations, gaps = [], []
        for resource_id, binding_snapshot in frozen:
            result = await self._query_binding(
                target_id=resource_id, frozen=binding_snapshot, window=window,
                trace_id=scope.trace_id, max_response_bytes=max(1024, self._max_response_bytes // len(frozen)),
            )
            observations.extend(result.observations)
            gaps.extend(MonitoringGap(scope="METRIC" if item.metric_code else "INSTANCE", source_id=source_id, instance_id=resource_id, metric_code=item.metric_code, code=item.code, detail=item.detail, retryable=item.retryable) for item in result.gaps)
        # 返回前再次核验归属和绑定版本，防止采集期间移除资源仍泄露结果。
        async with self._uow_factory() as uow:
            current_source = await self._source(uow, scope.domain_id, source_id)
            if (current_source.status != "ENABLED" or current_source.connectivity_status != "CONNECTED"
                    or int(current_source.row_version) != int(frozen_source["config_version"])):
                raise AIOpsApplicationError(code="MONITORING_SOURCE_CHANGED", message="监控源状态或配置已变化，请重新查询", status_code=409)
            current = await self._hardware_rows(uow=uow, scope=scope, source_id=source_id)
            versions = {(str(resource.resource_id), str(binding.resource_source_binding_id), int(binding.row_version)) for resource, binding, _ in current}
            if any((str(resource_id), snapshot["binding_id"], snapshot["binding_version"]) not in versions for resource_id, snapshot in frozen):
                raise resource_not_found("Monitoring Resource")
        try:
            view = self._view_builder.build(
                source=source_summary, profile=profile, window=window, instances=instances,
                observations=tuple(observations), gaps=tuple(gaps), generated_at=generated_at,
            )
        except MonitoringQueryError as exc:
            raise AIOpsApplicationError(code=exc.code, message=str(exc), status_code=422) from exc
        if len(view.model_dump_json().encode("utf-8")) > self._max_response_bytes:
            raise AIOpsApplicationError(code="MONITORING_QUERY_BUDGET_EXCEEDED", message="标准化监控视图超过单次响应预算", status_code=422)
        return view

    async def refresh_target_availability(
        self,
        *,
        domain_id: int,
        target_id: UUID,
        trace_id: str,
        now: datetime | None = None,
    ) -> bool:
        """只查询可用性指标，供后台周期刷新 Target 观测状态。"""

        generated_at = (now or datetime.now(UTC)).astimezone(UTC)
        window = MonitoringWindow(
            start=generated_at - timedelta(minutes=5),
            end=generated_at,
        )
        async with self._uow_factory() as uow:
            target = await uow.targets.get_scoped(
                target_id=target_id,
                domain_id=domain_id,
            )
            if target is None or target.status != "ENABLED":
                return False
            profile = self._profile_catalog.overview_for_database(
                target.db_type, target.version_code or ""
            )
            requested_codes = tuple(
                code
                for code in profile.metric_codes
                if self._metric_catalog.get(code).semantic_role
                == METRIC_ROLE_AVAILABILITY
            )
            snapshot = await self._snapshot_builder.build(
                uow=uow,
                domain_id=domain_id,
                target=target,
                now=generated_at,
                window_start=window.start,
                window_end=window.end,
                requested_metric_codes=requested_codes,
            )
            frozen_bindings = tuple(
                item for item in snapshot["bindings"] if item["metrics"]
            )
        observations = []
        for frozen in frozen_bindings:
            result = await self._query_binding(
                target_id=target_id,
                frozen=frozen,
                window=window,
                trace_id=trace_id,
                max_response_bytes=max(
                    1024,
                    self._max_response_bytes
                    // max(1, len(frozen_bindings)),
                ),
            )
            observations.extend(result.observations)
        await self._reduce_observed_statuses(observations)
        return bool(observations)

    async def _reduce_observed_statuses(self, observations) -> None:
        """把实时可用性采样归并为 Target 的最新观测状态。"""

        values_by_target: dict[str, list[tuple[datetime, bool]]] = {}
        for observation in observations:
            if observation.semantic_role != METRIC_ROLE_AVAILABILITY:
                continue
            for series in observation.series:
                latest = next(
                    (
                        point
                        for point in reversed(series.points)
                        if point.quality == "GOOD"
                        and _availability_bool(point.value) is not None
                    ),
                    None,
                )
                if latest is None:
                    continue
                values_by_target.setdefault(observation.target_id, []).append(
                    (latest.observed_at, bool(_availability_bool(latest.value)))
                )
        if not values_by_target:
            return
        async with self._uow_factory() as uow:
            for target_id, samples in values_by_target.items():
                normalized = {value for _, value in samples}
                observed_status = (
                    "DEGRADED"
                    if len(normalized) > 1
                    else "UP"
                    if True in normalized
                    else "DOWN"
                )
                await uow.targets.update_observed_status(
                    target_id=(
                        target_id
                        if isinstance(target_id, UUID)
                        else UUID(str(target_id))
                    ),
                    observed_status=observed_status,
                    checked_at=max(observed_at for observed_at, _ in samples),
                    last_error_code=None,
                )
            await uow.commit()

    @staticmethod
    def _attach_baselines(
        current: MonitoringView,
        historical: MonitoringView,
        period: MonitoringBaselinePeriod,
    ) -> MonitoringView:
        historical_series = {
            series.series_key: series
            for panel in historical.panels
            for series in panel.series
        }
        panels = []
        for panel in current.panels:
            series_with_baselines = []
            for series in panel.series:
                historical_item = historical_series.get(series.series_key)
                values = [] if historical_item is None else [
                    float(point.value)
                    for point in historical_item.points
                    if point.quality == "GOOD"
                    and isinstance(point.value, (int, float, bool))
                ]
                series_with_baselines.append(
                    series.model_copy(
                        update={
                            "baseline": MonitoringSeriesBaseline(
                                period=period,
                                start=historical.window.start,
                                end=historical.window.end,
                                average=(sum(values) / len(values)) if values else None,
                                sample_count=len(values),
                                coverage_ratio=(
                                    historical_item.coverage_ratio
                                    if historical_item is not None else 0
                                ),
                            )
                        }
                    )
                )
            panels.append(
                panel.model_copy(update={"series": tuple(series_with_baselines)})
            )
        return current.model_copy(update={"panels": tuple(panels)})

    @staticmethod
    def _merge_comparison(
        primary: MonitoringView,
        comparison: MonitoringView,
    ) -> MonitoringView:
        if comparison.source.source_type == primary.source.source_type:
            raise AIOpsApplicationError(
                code="MONITORING_COMPARE_SOURCE_TYPE_DUPLICATE",
                message="单实例来源对比仅支持 Prometheus 与 Zabbix 互比",
                status_code=422,
            )
        comparison_panels = {
            panel.metric_code: panel for panel in comparison.panels
        }
        panels = []
        for panel in primary.panels:
            other = comparison_panels.get(panel.metric_code)
            if other is None:
                panels.append(panel)
                continue
            combined_series = panel.series + other.series
            if not combined_series:
                quality = "NO_DATA"
            elif panel.quality == "GOOD" and other.quality == "GOOD":
                quality = "GOOD"
            else:
                quality = "PARTIAL"
            panels.append(
                panel.model_copy(
                    update={
                        "series": combined_series,
                        "summary": {
                            "source_count": 2,
                            "series_count": len(combined_series),
                        },
                        "quality": quality,
                    }
                )
            )
        return primary.model_copy(
            update={
                "compare_source": comparison.source,
                "panels": tuple(panels),
                "gaps": primary.gaps + comparison.gaps,
                "partial": primary.partial or comparison.partial,
            }
        )

    async def _query_binding(
        self, *, target_id, frozen, window, trace_id, max_response_bytes
    ):
        source = frozen["source"]
        try:
            credentials = {}
            if source.get("secret_ref"):
                secret = await self._secret_store.resolve(source["secret_ref"])
                credentials = dict(secret.values)
                if "value" in credentials:
                    credentials["token"] = credentials["value"]
            context = DiagnosticSourceContext(
                source_id=str(source["source_id"]),
                source_type=source["source_type"],
                adapter_id=source["adapter_id"],
                adapter_version=source["adapter_version"],
                config_version=source["config_version"],
                endpoint=source["endpoint"],
                credentials=credentials,
                declared_capabilities=source["declared_capabilities"],
                config=source["config"],
            )
            adapter = self._diagnostic_source_registry.create(
                context, capability="metric.query_range"
            )
            seconds = int((window.end - window.start).total_seconds())
            return await adapter.query_metrics(
                MetricsEvidenceRequest(
                    target_id=str(target_id),
                    binding_id=str(frozen["binding_id"]),
                    source_locator_key=frozen["source_locator_key"],
                    source_locator=dict(frozen["source_locator"]),
                    metric_definitions=resolve_metric_definitions(frozen),
                    window_start=window.start,
                    window_end=window.end,
                    requested_step_seconds=max(60, seconds // 240),
                    max_response_bytes=max_response_bytes,
                    trace_id=trace_id,
                )
            )
        except AIOpsApplicationError as exc:
            return self._query_failure(
                frozen,
                code="SOURCE_CREDENTIAL_UNAVAILABLE",
                detail="监控源凭据本次不可用",
                retryable=exc.retryable,
            )
        except DiagnosticSourceAdapterError as exc:
            return self._query_failure(
                frozen,
                code=exc.code,
                detail="监控源查询失败",
                retryable=exc.retryable,
            )
        except (ClientError, TimeoutError):
            return self._query_failure(
                frozen,
                code="SOURCE_UNREACHABLE",
                detail="监控源暂时不可达",
                retryable=True,
            )
        except (LookupError, TypeError, ValueError):
            return self._query_failure(
                frozen,
                code="SOURCE_CONFIGURATION_INVALID",
                detail="监控源或实例映射配置无效",
            )

    @staticmethod
    def _query_failure(frozen, *, code, detail, retryable=False):
        return MetricsEvidenceResult(
            gaps=(
                ObservationGap(
                    source_id=frozen["source"]["source_id"],
                    binding_id=frozen["binding_id"],
                    code=code,
                    detail=detail,
                    retryable=retryable,
                ),
            )
        )

    @staticmethod
    def _explicit_window(*, window_start, window_end, now):
        if window_start is None and window_end is None:
            return None
        if window_start is None or window_end is None:
            raise AIOpsApplicationError(
                code="MONITORING_REQUEST_INVALID",
                message="精确时间窗起止时间必须同时提供",
                status_code=422,
            )
        try:
            window = MonitoringWindow(start=window_start, end=window_end)
        except ValueError as exc:
            raise AIOpsApplicationError(
                code="MONITORING_REQUEST_INVALID",
                message="精确时间窗无效",
                status_code=422,
            ) from exc
        if window.end > now + timedelta(seconds=5):
            raise AIOpsApplicationError(
                code="MONITORING_REQUEST_INVALID",
                message="精确时间窗结束时间不能位于未来",
                status_code=422,
            )
        return window

    async def _source(self, uow, domain_id, source_id):
        source = await uow.diagnostic_sources.get_scoped(
            diagnostic_source_id=source_id, domain_id=domain_id
        )
        if source is None or source.source_type not in {"PROMETHEUS", "ZABBIX", "OEM"}:
            raise resource_not_found("Monitoring Source")
        return source

    @staticmethod
    def _validate_query_gate(source, profile, targets):
        if source.monitoring_readiness != "READY":
            raise AIOpsApplicationError(
                code="MONITORING_SOURCE_NOT_READY",
                message="监控源尚未满足实时查询门禁",
                status_code=409,
            )
        supported = set(profile.supported_db_types)
        if any(target.db_type not in supported for target, _ in targets):
            raise AIOpsApplicationError(
                code="MONITORING_PROFILE_INCOMPATIBLE",
                message="Profile 与选定实例的数据库类型不兼容",
                status_code=422,
            )

    async def _alert_ingress_target_ids(
        self,
        *,
        uow,
        domain_id,
        sources=None,
    ) -> set[UUID]:
        """返回具备真实 Alertmanager Webhook 入站链路的 Target。"""
        if sources is None:
            sources = await uow.diagnostic_sources.page_scoped(
                domain_id=domain_id,
                statuses=None,
                before_created_at=None,
                before_id=None,
                limit=1000,
            )
        target_ids: set[UUID] = set()
        for source in sources:
            capabilities = set((source.declared_capabilities_json or {}).keys())
            if (
                source.source_type != "ALERTMANAGER"
                or source.status != "ENABLED"
                or CAPABILITY_EVENT_RECEIVE not in capabilities
                or source.webhook_key_hash is None
                or source.webhook_credential_id is None
            ):
                continue
            bindings = await uow.targets.list_source_bindings_by_source(
                diagnostic_source_id=source.diagnostic_source_id,
                domain_id=domain_id,
            )
            target_ids.update(
                binding.target_id
                for binding in bindings
                if binding.status == "ACTIVE"
            )
        return target_ids

    @staticmethod
    def _source_summary(
        source,
        active_binding_count,
        *,
        alert_ingress_ready: bool,
    ):
        capabilities = set((source.declared_capabilities_json or {}).keys())
        alert_ready = (
            CAPABILITY_EVENT_RECEIVE in capabilities
            if source.source_type == "ZABBIX"
            else alert_ingress_ready
        )
        return project_source_readiness(
            source_id=source.diagnostic_source_id,
            display_name=source.display_name,
            source_type=source.source_type,
            status=source.status,
            connectivity_status=source.connectivity_status,
            capabilities=capabilities,
            active_binding_count=active_binding_count,
            metrics_aligned=True,
            alert_ingress_ready=alert_ready,
        )

    @staticmethod
    def _instance_summary(*, target, binding, source, context=None):
        degraded = binding.health_status not in {"READY", "HEALTHY", "UNKNOWN"}
        system_id, system_name, resource_id, resource_name = context or (None, None, None, None)
        return MonitoringInstanceSummary(
            instance_id=target.target_id,
            display_name=target.display_name,
            db_type=target.db_type,
            business_system_id=system_id,
            business_system_name=system_name,
            resource_id=resource_id,
            resource_name=resource_name,
            status="PARTIAL" if degraded else "AVAILABLE",
            monitoring_readiness=source.monitoring_readiness,
            diagnostic_readiness=source.diagnostic_readiness,
            capability_gaps=source.capability_gaps,
            diagnostic_gaps=source.diagnostic_gaps,
        )

    @staticmethod
    def _snapshot_gap(instance_id, source_id, item):
        return MonitoringGap(
            scope="METRIC" if item.get("metric_code") else "INSTANCE",
            source_id=source_id,
            instance_id=instance_id,
            metric_code=item.get("metric_code"),
            code=str(item.get("code") or "SOURCE_QUERY_UNSUPPORTED"),
            detail=str(item.get("detail") or "监控证据不可用"),
        )
