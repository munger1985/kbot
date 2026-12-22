"""KBot 4.0 Main API/BFF 进程入口。"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager

import aiohttp
import uvicorn
from fastapi import FastAPI
from loguru import logger

from main_api.api.oidc import OIDC_PREFIX
from main_api.app import create_main_api_app
from main_api.application.keycloak_oidc import KeycloakOidcClient
from main_api.application.oidc import OidcLoginService
from main_api.application.output_authority import OutputAuthorityService
from main_api.application import (
    AccessManagementService,
    AccessControlService,
    AppApiKeyService,
    DomainManagementService,
    DomainValidationService,
    NotificationCenterService,
    UserAuthService,
    create_user_token_codec,
)
from main_api.config import get_main_api_settings
from main_api.persistence import create_main_api_uow
from platform_clients.knowledge_library import KnowledgeLibraryClient
from platform_clients import (
    AIOpsClientAuth,
    AIOpsManagementClient,
    AgentRuntimeClient,
    AIModelConfigClient,
    KnowledgeRetrievalAppClient,
    MediaStudioClient,
    DataQueryClient,
)
from platform_core.database.oracle import create_database_runtime
from platform_core.dictionary import ModelCategory
from platform_core.logger import LogConfig, LogManager
from platform_core.platform.port_check import check_port_available
from platform_core.security import (
    create_auth_context_codec,
    create_service_identity_codec,
)
from platform_core.security.runtime import DEFAULT_DEV_API_KEY_PEPPER


settings = get_main_api_settings()
config = settings.api


def _configure_model_config_clients(app: FastAPI) -> None:
    """把各模型配置服务接入 Main API 的公开目录聚合。"""
    dependencies = (
        (ModelCategory.TXT_EMBEDDING.value, settings.model_embedding),
        (ModelCategory.LLM.value, settings.model_llm),
        (ModelCategory.IMG_EMBEDDING.value, settings.model_visual),
        (ModelCategory.VLM.value, settings.model_vlm),
        (ModelCategory.OCR.value, settings.model_ocr),
        (ModelCategory.IMAGE_GENERATION.value, settings.model_image),
    )
    app.state.model_config_clients = tuple(
        AIModelConfigClient(
            base_url=dependency.base_url,
            timeout=dependency.timeout_seconds,
            caller_service=config.service_name,
            audience=dependency.audience,
            category=category,
        )
        for category, dependency in dependencies
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """初始化 Main API 自有数据库和跨服务 Client。"""
    app.state.service_name = config.service_name
    app.state.main_api_settings = settings
    oidc = settings.keycloak_oidc
    oidc_secret = os.getenv(oidc.client_secret_env) if oidc.enabled else None
    if oidc.enabled and not oidc_secret:
        raise RuntimeError(f"启用 OIDC 必须设置环境变量 {oidc.client_secret_env}")
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, _OidcAccessLogFilter) for item in access_logger.filters):
        access_logger.addFilter(_OidcAccessLogFilter())
    LogManager(LogConfig(
        service="main_api",
        process="api",
        log_dir=settings.log.dir,
        level=settings.log.level,
        rotation=settings.log.rotation,
        retention=settings.log.retention,
    )).setup()
    db_runtime = create_database_runtime()
    app.state.db_runtime = db_runtime
    uow_factory = create_main_api_uow(db_runtime.session_factory)
    from main_api.application.notification_delivery_bootstrap import create_external_notifications
    app.state.external_notification_service = create_external_notifications(
        settings=settings, runtime=db_runtime, uow_factory=uow_factory)
    app.state.output_authority_service = OutputAuthorityService(uow_factory=uow_factory)
    app.state.domain_validation_service = DomainValidationService(
        uow_factory=uow_factory,
    )
    app.state.domain_management_service = DomainManagementService(
        uow_factory=uow_factory,
    )
    app.state.access_control_service = AccessControlService(
        uow_factory=uow_factory,
    )
    app.state.access_management_service = AccessManagementService(
        uow_factory=uow_factory,
    )
    app.state.user_auth_service = UserAuthService(
        uow_factory=uow_factory,
        codec=create_user_token_codec(settings=settings),
        oidc_issuer=oidc.issuer if oidc.enabled else None,
    )
    api_key_pepper = os.getenv(settings.security.api_key_pepper_env)
    if not api_key_pepper:
        if settings.is_production():
            raise RuntimeError(
                f"生产环境必须设置 {settings.security.api_key_pepper_env}"
            )
        logger.warning("当前使用开发 App API Key Pepper")
        api_key_pepper = DEFAULT_DEV_API_KEY_PEPPER
    app.state.app_api_key_service = AppApiKeyService(
        uow_factory=uow_factory,
        pepper=api_key_pepper,
    )
    app.state.notification_center_service = NotificationCenterService(
        uow_factory=uow_factory,
    )
    client_session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(
            total=settings.knowledge_core.timeout_seconds,
        )
    )
    if oidc_secret:
        app.state.oidc_redirect_uri = oidc.redirect_uri
        app.state.oidc_login_service = OidcLoginService(
            uow_factory=uow_factory, user_auth=app.state.user_auth_service,
            provider=KeycloakOidcClient(config=oidc, client_secret=oidc_secret, http=client_session),
            session_ttl_seconds=settings.security.user_jwt_ttl_seconds,
        )
    app.state.knowledge_library_client = KnowledgeLibraryClient(
        base_url=settings.knowledge_retrieval_app.base_url, caller_service=config.service_name,
        audience=settings.knowledge_retrieval_app.audience, timeout_seconds=600, session=client_session)
    app.state.knowledge_retrieval_app_client = KnowledgeRetrievalAppClient(
        base_url=settings.knowledge_retrieval_app.base_url,
        caller_service=config.service_name,
        audience=settings.knowledge_retrieval_app.audience,
        timeout_seconds=settings.knowledge_retrieval_app.timeout_seconds,
        session=client_session,
    )
    app.state.media_studio_client = MediaStudioClient(
        base_url=settings.media_studio_app.base_url,
        caller_service=config.service_name,
        audience=settings.media_studio_app.audience,
        timeout_seconds=settings.media_studio_app.timeout_seconds,
        session=client_session,
    )
    app.state.agent_runtime_client = AgentRuntimeClient(
        base_url=settings.agent_runtime.base_url,
        caller_service=config.service_name,
        audience=settings.agent_runtime.audience,
        timeout_seconds=settings.agent_runtime.timeout_seconds,
        session=client_session,
    )
    app.state.data_query_client = DataQueryClient(
        base_url=settings.data_query.base_url,
        caller_service=config.service_name,
        audience=settings.data_query.audience,
        timeout_seconds=settings.data_query.timeout_seconds,
        session=client_session,
    )
    _configure_model_config_clients(app)
    app.state.aiops_client = AIOpsManagementClient(
        base_url=settings.aiops.base_url,
        auth=AIOpsClientAuth(
            caller_service=config.service_name,
            audience=settings.aiops.audience,
            scopes=(
                "aiops.manage",
                "aiops.run",
                "aiops.hitl",
                "aiops.approve",
                "aiops.monitor.intake",
            ),
            auth_context_codec=create_auth_context_codec(),
            service_identity_codec=create_service_identity_codec(),
        ),
        timeout_seconds=settings.aiops.timeout_seconds,
        session=client_session,
    )
    logger.info("Main API 已启动，公开前缀=/api/v1")
    try:
        yield
    finally:
        await app.state.external_notification_service.sender.close()
        await app.state.external_notification_service.authority.client.close()
        await client_session.close()
        await db_runtime.close()
        logger.info("Main API 已停止")


app = create_main_api_app(lifespan=lifespan)


class _OidcAccessLogFilter(logging.Filter):
    """移除 Uvicorn 访问日志中 OIDC URL 的查询串。"""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
            path = args[2].partition("?")[0]
            if path.startswith(f"{OIDC_PREFIX}/"):
                record.args = (*args[:2], path, *args[3:])
        return True


if __name__ == "__main__":
    if not check_port_available(
        config.service_host,
        config.service_port,
        config.service_name,
    ):
        sys.exit(1)
    uvicorn.run(
        app,
        host=config.service_host,
        port=config.service_port,
        log_config=None,
        loop="asyncio",
    )
