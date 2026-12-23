"""AIOps Task Worker、Reconciler 与 Outbox Bootstrap。"""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import aiohttp
from loguru import logger

from aiops_agent.adapters.diagnostic_sources import DiagnosticSourceAdapterRegistry
from aiops_agent.actions import ActionRegistry
from aiops_agent.adapters.db_executor_client import DatabaseExecutorClient
from aiops_agent.adapters.model_serving import AIOpsStructuredModelClient
from aiops_agent.adapters.conversation_uploads import LocalConversationUploadStore
from aiops_agent.adapters.image_evidence import ImageEvidenceModelClient
from aiops_agent.adapters.agent_catalog import AIOpsAgentValidator
from aiops_agent.adapters.secret_store import ConfiguredSecretStore
from aiops_agent.adapters.diagnostic_sources.payload_store import LocalSignalPayloadStore
from aiops_agent.application.diagnostic_sources import SignalEventIntakeService
from aiops_agent.workers.oem_incidents import OEMIncidentWorker
from aiops_agent.bootstrap.common import (
    AIOpsProcessRuntime,
    configure_process_logging,
    create_model_catalog_clients,
    create_process_app,
)
from aiops_agent.config import AIOpsSettings, get_aiops_settings
from aiops_agent.bootstrap.cursors import create_cursor_codec
from aiops_agent.persistence import create_aiops_uow_factory
from aiops_agent.application.runtime import AIOpsRuntimeService
from aiops_agent.application.turn_queue import TurnQueueService
from aiops_agent.application.turn_planner import TurnPlannerService
from aiops_agent.application.turn_capabilities import (
    KnowledgeQuestionAdapter,
    MonitoringQueryAdapter,
    RuntimeQueryAdapter,
)
from aiops_agent.application.monitoring_views import MonitoringApplicationService
from aiops_agent.application.configuration import AIOpsConfigurationService
from aiops_agent.application.exadata import ExadataOEMService
from aiops_agent.application.turns import ConversationTurnService
from aiops_agent.application.investigation import (
    InvestigationReasoner,
    TurnPlanningService,
)
from aiops_agent.application.conversation_inputs import ConversationInputResolver
from aiops_agent.application.agents import AIOpsAgentService
from aiops_agent.application.managed_credentials import (
    AIOpsManagedCredentialService,
)
from aiops_agent.application.workload import WorkloadService
from aiops_agent.application.changes import AIOpsChangeService
from aiops_agent.application.changes.effect_followup import BusinessEffectFollowupService
from aiops_agent.application.work_items import SituationRecoveryProjector
from aiops_agent.application.operations_knowledge import OperationsKnowledgeService
from aiops_agent.bootstrap.output_jobs import create_output_job_worker
from aiops_agent.adapters.network_backup import NetworkBackupBackend
from aiops_agent.application.data_protection_jobs import ProtectionBackend
from aiops_agent.bootstrap.data_protection import (
    DatabaseBackupBackend, LocalDrillBackend, local_protection_worker, local_protection_backend,
)
from aiops_agent.workers.data_protection import DataProtectionWorker
from aiops_agent.application.configuration.connection_test import (
    test_target_connection,
)
from aiops_agent.application.monitoring_snapshot import MonitoringSnapshotBuilder
from aiops_agent.application.diagnostic_sources import (
    DiagnosticSourceConnectivityCheckService,
)
from aiops_agent.application.targets import TargetConnectivityCheckService
from aiops_agent.adapters.diagnostic_sources.catalog import load_metric_catalog
from aiops_agent.monitoring import load_monitoring_profile_catalog
from aiops_agent.diagnostics import (
    create_diagnostic_grant_codec,
    create_diagnostic_registry,
)
from aiops_agent.playbooks import PlaybookRegistry
from aiops_agent.executor.tls_profiles import TLSProfileResolver
from aiops_agent.tools import (
    InvestigationTaskCompiler,
    ToolExecutionSnapshotBuilder,
)
from aiops_agent.orchestration import create_kernel_blueprint_registry
from aiops_agent.orchestration.diagnosis import AIOpsPromptRegistry
from aiops_agent.workers import (
    AIOpsOutboxDispatcher,
    AIOpsDomainOutboxSink,
    AIOpsReconciler,
    AIOpsTaskWorker,
    LoggingOutboxSink,
    create_runtime_handler_registry,
    WorkloadRetentionWorker,
)
from platform_core.database.oracle import create_database_runtime
from platform_core.contracts.aiops import AIOpsCapability
from platform_core.managed_credentials import ManagedCredentialCipher
from platform_core.prompts import PromptResolver
from platform_core.dictionary import ModelCategory
from aiops_agent.composition.knowledge_business import install_business_knowledge
from platform_clients.model import AIModelConfigClient
from platform_clients.agent_runtime import AgentRuntimeClient
from aiops_agent.application.knowledge_child import OperationsKnowledgeChild


async def _resolve_model_snapshot(
    model_client: AIModelConfigClient, model_id
) -> dict[str, str]:
    definition = await model_client.get_model(model_id)
    technical_name = str(definition.get("provider_model_name") or "").strip()
    if not technical_name:
        raise RuntimeError("规划模型缺少 provider_model_name")
    return {
        "model_id": str(model_id),
        "technical_name": technical_name,
        "revision": str(model_id),
    }


async def _check_worker_readiness(
    *,
    runtime: AIOpsProcessRuntime,
    background_tasks: dict[str, asyncio.Task],
    workers: list[AIOpsTaskWorker],
    output_worker=None,
) -> dict[str, str]:
    """组合最小数据库连通性与真实后台消费组件状态。"""
    checks = await runtime.check_database_connection()
    for name, task in background_tasks.items():
        checks[f"component:{name}"] = "failed" if task.done() else "ok"
    for index, worker in enumerate(workers, start=1):
        key = f"component:task-worker-{index}"
        if not worker.healthy and checks[key] == "ok":
            checks[key] = "degraded"
    if output_worker is not None:
        key = "component:output-jobs"
        if not output_worker.healthy and checks.get(key) == "ok":
            checks[key] = "degraded"
    return checks


def create_aiops_worker_probe(
    settings: AIOpsSettings | None = None,
    *,
    protection_backend: ProtectionBackend | None = None,
):
    """创建可多副本运行的 Task、恢复、监控与 Outbox Worker。"""
    resolved = settings or get_aiops_settings()
    config = resolved.worker

    @asynccontextmanager
    async def lifespan(app):
        configure_process_logging(
            resolved,
            process="worker",
        )
        database_runtime = create_database_runtime(resolved)
        runtime = AIOpsProcessRuntime(
            settings=resolved,
            service_name=config.service_name,
            database_runtime=database_runtime,
            uow_factory=create_aiops_uow_factory(
                database_runtime.session_factory
            ),
        )
        app.state.runtime = runtime
        app.state.ready_check = runtime.check_database_connection
        credential_cipher = ManagedCredentialCipher.from_environment()
        managed_credential_service = AIOpsManagedCredentialService(
            uow_factory=runtime.uow_factory,
            cipher=credential_cipher,
        )
        if config.network_backup_only and (
            config.protection_backup_only or not config.network_backup_enabled or resolved.local_drills
        ):
            await runtime.close()
            raise ValueError("专用远程备份进程不能混用源端备份、演练或禁用备份模式")
        effective_protection_backend = protection_backend
        if effective_protection_backend is None:
            try:
                effective_protection_backend = await local_protection_backend(
                    settings=resolved, uow_factory=runtime.uow_factory,
                    credentials=managed_credential_service,
                )
            except Exception:
                await runtime.close()
                raise
        if isinstance(effective_protection_backend, (DatabaseBackupBackend, LocalDrillBackend)):
            async with local_protection_worker(
                app, runtime, effective_protection_backend, interval_seconds=config.claim_interval_seconds,
            ):
                yield
            return
        if effective_protection_backend is None:
            effective_protection_backend = NetworkBackupBackend(
                environment=resolved.network_backup, uow_factory=runtime.uow_factory,
                credentials=managed_credential_service,
            )
        if config.network_backup_only:
            async with local_protection_worker(
                app, runtime, effective_protection_backend, interval_seconds=config.claim_interval_seconds,
            ):
                yield
            return
        cursor_codec = create_cursor_codec(resolved)
        action_registry = ActionRegistry.load()
        model_catalogs = create_model_catalog_clients(
            resolved, caller_service=config.service_name,
        )
        model_client = model_catalogs[int(ModelCategory.LLM)]
        agent_catalog = AIOpsAgentValidator(
            AIOpsAgentService(
                uow_factory=runtime.uow_factory,
                action_registry=action_registry,
                environment=resolved.environment,
                model_client=model_client,
            ),
            model_client=model_client,
        )
        from aiops_agent.application.sql_plan_materials import SqlPlanMaterialService
        from aiops_agent.application.sql_plan_material_vault import SqlPlanMaterialVault
        from aiops_agent.application.sql_plan_capture_vault import SqlPlanCaptureVault
        from aiops_agent.application.sql_plan_results import SqlPlanCaptureResultReader
        plan_material_vault = SqlPlanMaterialVault(cipher=credential_cipher)
        plan_capture_reader = SqlPlanCaptureResultReader(
            materials=SqlPlanMaterialService(uow_factory=runtime.uow_factory, vault=plan_material_vault),
            vault=SqlPlanCaptureVault(material_vault=plan_material_vault))
        secret_store = ConfiguredSecretStore(
            managed_credentials=managed_credential_service,
        )
        metric_catalog = load_metric_catalog(
            Path(resolved.monitoring.catalog_path)
            if resolved.monitoring.catalog_path
            else None
        )
        monitoring_profile_catalog = load_monitoring_profile_catalog(
            metric_catalog
        )
        diagnostic_registry = create_diagnostic_registry(resolved)
        playbook_registry = PlaybookRegistry.load(
            allowed_tools=frozenset(
                (tool.definition.tool_id, tool.definition.version)
                for tool in diagnostic_registry.tools
            )
        )
        tool_snapshot_builder = ToolExecutionSnapshotBuilder(
            playbook_registry=playbook_registry,
            diagnostic_registry=diagnostic_registry,
        )
        tool_snapshot_builder.validate_catalog()
        diagnosis_prompts = AIOpsPromptRegistry(
            PromptResolver(
                session_factory=database_runtime.session_factory,
            )
        )
        # 本地资源校验失败时不应提前创建网络会话。
        client_session = aiohttp.ClientSession()
        from aiops_agent.adapters.diagnostic_sources.oem_emcli import OEMEMCLIClient
        exadata_emcli_client = OEMEMCLIClient(executable="/opt/aiops/emcli/emcli",
            session_root=Path(resolved.monitoring.payload_store_root).parent / "aiops-emcli-sessions")
        diagnostic_source_registry = DiagnosticSourceAdapterRegistry(
            exadata_emcli_client=exadata_emcli_client,
            session=client_session,
            request_timeout_seconds=(
                resolved.monitoring.provider_timeout_seconds
            ),
            webhook_replay_seconds=(
                resolved.monitoring.webhook_replay_seconds
            ),
        )
        diagnosis_model_client = AIOpsStructuredModelClient(
            base_url=resolved.clients.model_serving.base_url,
            audience=resolved.clients.model_serving.audience,
            caller_service=config.service_name,
            timeout_seconds=resolved.clients.model_serving.timeout_seconds,
            session=client_session,
        )
        conversation_upload_store = LocalConversationUploadStore(
            Path(resolved.limits.conversation_upload_store_root),
            max_bytes=resolved.limits.max_artifact_bytes,
            ttl_seconds=resolved.limits.conversation_upload_ttl_seconds,
        )
        conversation_input_resolver = ConversationInputResolver(
            upload_store=conversation_upload_store,
            image_model_client=ImageEvidenceModelClient(
                caller_service=config.service_name,
                ocr_config=resolved.clients.model_ocr,
                vlm_config=resolved.clients.model_vlm,
            ),
            prompt_registry=diagnosis_prompts,
            max_extracted_chars=resolved.limits.max_input_chars,
        )
        operations_documents = install_business_knowledge(app,
            settings=resolved, uow_factory=runtime.uow_factory, caller_service=config.service_name,
            register_routes=False)
        operations_knowledge_service = OperationsKnowledgeService(
            plan_capture_reader=plan_capture_reader,
            uow_factory=runtime.uow_factory,
            documents=operations_documents,
            model_catalogs=model_catalogs,
            structured_model=diagnosis_model_client,
            prompt_registry=diagnosis_prompts,
        )
        diagnostic_grant_codec = create_diagnostic_grant_codec(resolved)
        db_executor_client = DatabaseExecutorClient(
            base_url=resolved.clients.db_executor.base_url,
            audience=resolved.clients.db_executor.audience,
            caller_service=config.service_name,
            timeout_seconds=resolved.clients.db_executor.timeout_seconds,
            session=client_session,
        )
        workload_service = WorkloadService(uow_factory=runtime.uow_factory)
        from aiops_agent.application.resource_governance import ResourceGovernanceService

        handler_registry = create_runtime_handler_registry(
            diagnosis_config=resolved.diagnosis,
            resource_governance=ResourceGovernanceService(uow_factory=runtime.uow_factory),
            diagnostic_source_registry=diagnostic_source_registry,
            secret_store=secret_store,
            db_executor_client=db_executor_client,
            diagnostic_grant_codec=diagnostic_grant_codec,
            diagnostic_grant_issuer=resolved.executor.grant_issuer,
            diagnostic_grant_audience=resolved.executor.service_name,
            diagnostic_grant_ttl_seconds=(
                resolved.executor.grant_ttl_seconds
            ),
            diagnosis_model_client=diagnosis_model_client,
            diagnosis_prompt_registry=diagnosis_prompts,
            diagnostic_registry=diagnostic_registry,
            operations_knowledge_service=operations_knowledge_service,
            diagnosis_caller_service=config.service_name,
            action_registry=action_registry,
            action_execution_enabled=(
                resolved.management.agent_execution_enabled
            ),
            conversation_upload_store=conversation_upload_store,
            workload_service=workload_service,
        )
        monitoring_snapshot_builder = MonitoringSnapshotBuilder(
            metric_catalog=metric_catalog,
            default_window_seconds=(
                resolved.monitoring.default_window_seconds
            ),
            max_response_bytes=resolved.monitoring.max_response_bytes,
        )
        monitoring_service = MonitoringApplicationService(
            uow_factory=runtime.uow_factory,
            metric_catalog=metric_catalog,
            profile_catalog=monitoring_profile_catalog,
            diagnostic_source_registry=diagnostic_source_registry,
            secret_store=secret_store,
            max_response_bytes=resolved.monitoring.max_response_bytes,
        )
        exadata_service = ExadataOEMService(AIOpsConfigurationService(
            uow_factory=runtime.uow_factory, cursor_codec=cursor_codec,
            secret_store=secret_store, agent_catalog=agent_catalog,
            management=resolved.management, credential_cipher=credential_cipher,
            managed_credential_service=managed_credential_service,
            target_connection_tester=test_target_connection,
            diagnostic_source_registry=diagnostic_source_registry,
        ))
        runtime_service = AIOpsRuntimeService(
            plan_capture_reader=plan_capture_reader,
            uow_factory=runtime.uow_factory,
            blueprint_registry=create_kernel_blueprint_registry(),
            handler_registry=handler_registry,
            max_tasks_per_run=resolved.limits.max_tasks_per_run,
            default_run_timeout_seconds=(
                resolved.limits.run_timeout_seconds
            ),
            metric_catalog=metric_catalog,
            default_observation_window_seconds=(
                resolved.monitoring.default_window_seconds
            ),
            max_monitor_response_bytes=(
                resolved.monitoring.max_response_bytes
            ),
            diagnostic_registry=diagnostic_registry,
            diagnosis_config=resolved.diagnosis,
            diagnosis_prompt_registry=diagnosis_prompts,
            agent_catalog=agent_catalog,
            cursor_codec=cursor_codec,
            monitoring_snapshot_builder=monitoring_snapshot_builder,
        )
        workers = [
            AIOpsTaskWorker(
                runtime_service=runtime_service,
                handler_registry=handler_registry,
                worker_id=f"{config.worker_id}-{index + 1}",
                lease_seconds=config.lease_seconds,
                heartbeat_seconds=config.heartbeat_seconds,
                poll_interval_seconds=config.claim_interval_seconds,
            )
            for index in range(config.concurrency)
        ]
        turn_queue_service = TurnQueueService(
            uow_factory=runtime.uow_factory,
        )
        reconciler = AIOpsReconciler(
            runtime_service=runtime_service,
            interval_seconds=config.claim_interval_seconds,
            turn_queue_service=turn_queue_service,
            operations_knowledge_service=operations_knowledge_service,
            caller_service=config.service_name,
        )
        output_worker = create_output_job_worker(
            resolved, uow_factory=runtime.uow_factory,
            knowledge_service=operations_knowledge_service, runtime_service=runtime_service, session=client_session,
            plan_capture_reader=plan_capture_reader,
        )
        dispatcher = AIOpsOutboxDispatcher(
            uow_factory=runtime.uow_factory,
            sink=AIOpsDomainOutboxSink(
                runtime_service=runtime_service,
                fallback=LoggingOutboxSink(),
                operations_knowledge_service=operations_knowledge_service,
                caller_service=config.service_name,
                output_job_worker=output_worker,
                business_effect_service=BusinessEffectFollowupService(
                    uow_factory=runtime.uow_factory,
                    change_service=AIOpsChangeService(
                        uow_factory=runtime.uow_factory, cursor_codec=cursor_codec,
                    ),
                    workload_service=workload_service,
                ),
                diagnostic_source_connectivity_service=DiagnosticSourceConnectivityCheckService(
                    uow_factory=runtime.uow_factory,
                    diagnostic_source_registry=diagnostic_source_registry,
                    secret_store=secret_store,
                ),
                target_connectivity_service=TargetConnectivityCheckService(
                    uow_factory=runtime.uow_factory,
                    managed_credentials=managed_credential_service,
                    target_connection_tester=partial(
                        test_target_connection,
                        tls_profile_resolver=TLSProfileResolver(
                            Path(resolved.executor.tls_profile_root)
                        ),
                    ),
                ),
                db_executor_client=db_executor_client,
                turn_queue_service=turn_queue_service,
                conversation_turn_service=ConversationTurnService(
                    uow_factory=runtime.uow_factory,
                ),
                situation_recovery_projector=SituationRecoveryProjector(
                    uow_factory=runtime.uow_factory,
                ),
                turn_planner_service=TurnPlannerService(
                    uow_factory=runtime.uow_factory,
                    runtime_service=runtime_service,
                    structured_model=diagnosis_model_client,
                    prompt_registry=diagnosis_prompts,
                    model_resolver=partial(
                        _resolve_model_snapshot, model_client
                    ),
                    capability_adapters={
                        AIOpsCapability.KNOWLEDGE_QA: KnowledgeQuestionAdapter(
                            runtime_child=OperationsKnowledgeChild(service=operations_knowledge_service,
                            client=AgentRuntimeClient(base_url=resolved.clients.agent_runtime.base_url,
                                audience=resolved.clients.agent_runtime.audience, caller_service=config.service_name,
                                timeout_seconds=resolved.clients.agent_runtime.timeout_seconds)),
                            knowledge_service=operations_knowledge_service,
                            structured_model=diagnosis_model_client,
                            prompt_registry=diagnosis_prompts,
                            model_resolver=partial(
                                _resolve_model_snapshot, model_client
                            ),
                            caller_service=config.service_name,
                        ),
                        AIOpsCapability.ALERT_QUERY: RuntimeQueryAdapter(
                            runtime_service=runtime_service
                        ),
                        AIOpsCapability.INSPECTION_QUERY: RuntimeQueryAdapter(
                            runtime_service=runtime_service
                        ),
                        AIOpsCapability.REPORT_CASE_QUERY: RuntimeQueryAdapter(
                            runtime_service=runtime_service,
                            knowledge_service=operations_knowledge_service,
                            caller_service=config.service_name,
                        ),
                        AIOpsCapability.MONITORING_QUERY: MonitoringQueryAdapter(
                            monitoring_service=monitoring_service, exadata_service=exadata_service
                        ),
                        AIOpsCapability.ACTIVE_DIAGNOSIS: MonitoringQueryAdapter(
                            monitoring_service=monitoring_service, exadata_service=exadata_service
                        ),
                    },
                ),
                turn_planning_service=TurnPlanningService(
                    diagnosis_config=resolved.diagnosis,
                    plan_capture_reader=plan_capture_reader,
                    uow_factory=runtime.uow_factory,
                    investigation_reasoner=InvestigationReasoner(
                        diagnosis_model_client,
                        diagnosis_prompts,
                    ),
                    playbook_registry=playbook_registry,
                    task_compiler=InvestigationTaskCompiler(
                        playbook_registry,
                        model_timeout_seconds=(
                            resolved.clients.model_serving.timeout_seconds
                        ),
                    ),
                    tool_snapshot_builder=(
                        tool_snapshot_builder
                    ),
                    agent_catalog=agent_catalog,
                    monitoring_snapshot_builder=(
                        monitoring_snapshot_builder
                    ),
                    monitoring_profile_catalog=(
                        monitoring_profile_catalog
                    ),
                    conversation_input_resolver=(
                        conversation_input_resolver
                    ),
                ),
            ),
            dispatcher_id=f"{config.worker_id}-outbox",
            lease_seconds=config.lease_seconds,
            interval_seconds=config.claim_interval_seconds,
        )
        retention_worker = WorkloadRetentionWorker(
            workload_service=workload_service
        )
        named_components = {
            **{
                f"task-worker-{index + 1}": worker
                for index, worker in enumerate(workers)
            },
            "reconciler": reconciler,
            "oem-incidents": OEMIncidentWorker(
                uow_factory=runtime.uow_factory, registry=diagnostic_source_registry,
                secrets=secret_store,
                intake=SignalEventIntakeService(
                    uow_factory=runtime.uow_factory,
                    diagnostic_source_registry=diagnostic_source_registry,
                    secret_store=secret_store,
                    system_agent_id=resolved.runtime.system_aiops_agent_id,
                    max_webhook_bytes=resolved.monitoring.max_webhook_bytes,
                    payload_store=LocalSignalPayloadStore(Path(resolved.monitoring.payload_store_root)),
                ),
            ),
            "outbox-dispatcher": dispatcher,
            "workload-retention": retention_worker,
            "output-jobs": output_worker,
            "data-protection": DataProtectionWorker(
                uow_factory=runtime.uow_factory, backend=effective_protection_backend,
                operations=("BACKUP", "REPORT") if config.network_backup_enabled else ("REPORT",),
                interval_seconds=config.claim_interval_seconds,
            ),
        }
        background_tasks = {
            name: asyncio.create_task(
                component.run_forever(), name=f"aiops-{name}"
            )
            for name, component in named_components.items()
        }
        app.state.ready_check = partial(
            _check_worker_readiness,
            runtime=runtime,
            background_tasks=background_tasks,
            workers=workers,
            output_worker=output_worker,
        )
        await runtime.start()
        logger.info(
            "正在启动 AIOps Worker：concurrency={}",
            config.concurrency,
        )
        try:
            yield
        finally:
            for component in named_components.values():
                component.stop()
            await asyncio.gather(
                *background_tasks.values(), return_exceptions=True
            )
            await exadata_emcli_client.aclose()
            await client_session.close()
            await runtime.close()
            logger.info("AIOps Worker 资源已释放")

    return create_process_app(
        title="KBot AIOps Worker",
        description="AIOps Task、恢复和 Outbox 后台进程。",
        service_name=config.service_name,
        service_version=config.service_version,
        debug=False,
        lifespan=lifespan,
    )
