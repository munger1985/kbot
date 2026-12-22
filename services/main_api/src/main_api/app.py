"""Main API/BFF 的 FastAPI 应用工厂。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from platform_clients.knowledge_computation import KnowledgeComputationClientError
from fastapi_offline import FastAPIOffline
from loguru import logger
from sqlalchemy import text

from main_api.api import (
    access_management_router,
    aiops_app_router,
    media_studio_app_router,
    app_api_clients_router,
    auth_router,
    data_query_router,
    development_agent_runs_router,
    development_logs_router,
    domain_router,
    integration_router,
    knowledge_router,
    knowledge_retrieval_app_router,
    memory_router,
    model_catalog_router,
    notification_router,
    ops_router,
)
from main_api.config import get_main_api_settings
from main_api.api.notification_delivery_auth import accepts_workspace_notification_session
from main_api.api.oidc import OIDC_LOGOUT_PATH, OIDC_PUBLIC_PATHS, router as oidc_router
from main_api.api.output_authority import OUTPUT_AUTHORITY_PATH, install_output_authority_boundary
from main_api.api.system_models import router as system_models_router
from main_api.application import (
    AppApiKeyError,
    UserAuthenticationError,
    authorize_business_app_route,
)
from main_api.log_reader import LocalLogSearchService
from platform_clients import (
    AIOpsClientError,
    MediaStudioClientError,
    AgentRuntimeClientError,
    KnowledgeRetrievalAppClientError,
    DataQueryClientError,
)
from platform_core.middleware.log_middleware import log_requests
from platform_core.contracts.aiops.data_protection import safe_backup_save_validation_detail
from platform_core.security import (
    PortalApiKeyError,
    create_public_auth_middleware,
)


LifespanFactory = Callable[[FastAPI], AbstractAsyncContextManager[Any]]


def _runtime_root() -> Path:
    """从部署资源目录确定仓库根，避免依赖安装包所在位置。"""
    resource_dir = str(os.getenv("KBOT_RESOURCE_DIR") or "").strip()
    if resource_dir:
        return Path(resource_dir).resolve().parent
    configured = Path(
        os.getenv("KBOT_CONFIG_FILE") or "configuration/kbot.toml"
    ).resolve()
    if configured.parent.name == "configuration":
        return configured.parent.parent
    return Path.cwd().resolve()


def _repository_path(value: str) -> Path:
    """将部署配置中的相对路径固定解析到 KBot 仓库根目录。"""
    path = Path(value)
    return path if path.is_absolute() else _runtime_root() / path


def _log_downstream_failure(
    *,
    request: Request,
    service_name: str,
    exc: Exception,
) -> None:
    """记录已被异常处理器转换为公开响应的下游失败。"""
    context = getattr(request.state, "auth_context", None)
    request_id = (
        request.headers.get("X-Request-ID")
        or getattr(context, "request_id", None)
        or "-"
    )
    status_code = getattr(exc, "status_code", 500)
    error_code = getattr(exc, "code", type(exc).__name__)
    cause = exc.__cause__
    log_method = logger.error if status_code >= 500 else logger.warning
    log_method(
        "下游服务请求失败 | service={} | status_code={} | error_code={} "
        "| request_id={} | cause_type={} | cause={}",
        service_name,
        status_code,
        error_code,
        request_id,
        type(cause).__name__ if cause else type(exc).__name__,
        str(cause or exc),
    )


def _problem_response(
    *,
    request: Request,
    status_code: int,
    code: str,
    title: str,
    detail: str,
    field_errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    context = getattr(request.state, "auth_context", None)
    request_id = (
        request.headers.get("X-Request-ID")
        or getattr(context, "request_id", None)
        or str(uuid4())
    )
    payload: dict[str, Any] = {
        "type": f"urn:kbot:error:{code.lower()}",
        "title": title,
        "status": status_code,
        "code": code,
        "detail": detail,
        "request_id": request_id,
    }
    if field_errors:
        payload["field_errors"] = field_errors
    return JSONResponse(
        status_code=status_code,
        media_type="application/problem+json",
        headers={"X-Request-ID": request_id},
        content=payload,
    )


def create_main_api_app(
    *,
    lifespan: LifespanFactory | None = None,
    domain_validator=None,
    enable_access_log: bool = True,
    test_authenticator=None,
) -> FastAPI:
    """构造只发布公开契约的 Main API 应用。"""
    settings = get_main_api_settings()
    config = settings.api
    development_logs_enabled = (
        settings.is_development() and settings.platform.debug
    )
    if settings.platform.debug and not settings.is_development():
        raise RuntimeError("开发日志接口只能在 development 环境启用")
    if test_authenticator is not None and not settings.is_development():
        raise RuntimeError("测试认证器只允许在 development 环境注入")
    if config.test_auth_bypass_enabled and not settings.is_development():
        raise RuntimeError("测试认证绕过只允许在 development 环境启用")
    if config.test_auth_bypass_enabled:
        logger.warning(
            "Main API 测试认证绕过已启用；仅供开发测试请求使用"
        )
    app_kwargs: dict[str, Any] = {}
    if lifespan is not None:
        app_kwargs["lifespan"] = lifespan
    app = FastAPIOffline(
        title="KBot Main API",
        description="KBot 4.0 的唯一公开 API/BFF 入口。",
        version=config.service_version,
        docs_url="/docs" if config.docs_enabled else None,
        redoc_url="/redoc" if config.docs_enabled else None,
        dependencies=[Depends(authorize_business_app_route)],
        **app_kwargs,
    )
    app.state.service_name = config.service_name

    async def validate_domain(domain_id: str) -> bool:
        if domain_validator is not None:
            return await domain_validator(domain_id)
        service = getattr(app.state, "domain_validation_service", None)
        if service is None:
            return False
        return await service.is_active(domain_id)

    async def authenticate_user(request: Request):
        """接受由 Main API 签发、绑定用户与 Domain 的公开用户 Token。"""
        if test_authenticator is not None:
            context = await test_authenticator(request)
            if context is not None:
                return context
        app_key_service = getattr(app.state, "app_api_key_service", None)
        if app_key_service is not None:
            try:
                context = await app_key_service.authenticate_request(
                    authorization=request.headers.get("Authorization"),
                    path=request.url.path,
                    headers={**request.headers, ":method": request.method},
                )
            except AppApiKeyError as exc:
                raise PortalApiKeyError(exc.code, str(exc)) from exc
            if context is not None:
                request.state.app_api_key_authenticated = True
                return context
        service = getattr(app.state, "user_auth_service", None)
        if service is None:
            return None
        context = service.authenticate_request(
            request.headers.get("Authorization")
        )
        if context is None:
            return None
        claims = service.verify(request.headers.get("Authorization"))
        try:
            await service.validate_session(claims=claims)
        except UserAuthenticationError as exc:
            raise PortalApiKeyError(exc.code, str(exc)) from exc
        if claims.entry_kind == "WORKSPACE" and (
            request.method, request.url.path
        ) not in {
            ("GET", "/api/v1/auth/entries"),
            ("POST", "/api/v1/auth/exchange"),
            ("POST", "/api/v1/auth/password"),
            ("POST", "/api/v1/auth/refresh"),
            ("POST", OIDC_LOGOUT_PATH),
            ("POST", "/api/v1/auth/knowledge-first-domain"),
        } and not accepts_workspace_notification_session(request.method, request.url.path):
            raise PortalApiKeyError(
                "WORKSPACE_SCOPE_DENIED", "当前接口不支持工作台会话",
            )
        if claims.must_change_password and request.url.path not in {
            "/api/v1/auth/me",
            "/api/v1/auth/password",
            "/api/v1/apps/aiops/auth/password",
            "/api/v1/apps/knowledge-retrieval/auth/password",
            "/api/v1/apps/media-studio/auth/password",
        }:
            raise PortalApiKeyError(
                "PASSWORD_CHANGE_REQUIRED", "首次登录必须先修改密码"
            )
        request.state.user_token_claims = claims
        return context

    if enable_access_log:
        app.middleware("http")(log_requests)
    domainless_paths = {
        "/api/v1/domains",
        "/api/v1/model-catalog",
    }
    domainless_prefixes = {"/api/v1/platform/", "/api/v1/notification-delivery/entries/"}
    public_paths = {
        *OIDC_PUBLIC_PATHS,
        "/health",
        "/healthz",
        "/readyz",
        "/live",
        "/ready",
        "/metrics",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/api/v1/auth/login",
        "/api/v1/auth/platform/login",
        "/api/v1/auth/apps",
        "/api/v1/apps/aiops/auth/login",
        "/api/v1/apps/knowledge-retrieval/auth/login",
        "/api/v1/apps/knowledge-retrieval/auth/entry",
        "/api/v1/apps/media-studio/auth/login",
    }
    public_prefixes = {
        OUTPUT_AUTHORITY_PATH,
        "/api/v1/auth/apps/",
        "/api/v1/integrations/aiops/signals/",
        "/static-offline-docs/",
    }
    if development_logs_enabled:
        public_paths.update(
            {
                "/api/v1/development/logs/services",
                "/api/v1/development/logs/events",
            }
        )
        public_prefixes.add("/api/v1/development/logs/events/")
    app.middleware("http")(
        create_public_auth_middleware(
            domain_validator=validate_domain,
            allow_test_bypass=config.test_auth_bypass_enabled,
            alternate_authenticator=authenticate_user,
            public_paths=public_paths,
            domainless_paths=domainless_paths,
            domainless_prefixes=domainless_prefixes,
            public_prefixes=public_prefixes,
        )
    )
    install_output_authority_boundary(app, audience=config.service_name,
        caller_service=config.output_authority_caller)
    # CORS 必须位于最外层，确保认证及业务错误响应也携带跨域响应头。
    if config.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            # 请求头名称不是授权边界。允许浏览器声明扩展请求头，避免上传
            # 元数据等公开 API 契约与一份独立 CORS 名单发生漂移；身份、
            # Domain 和功能权限仍由认证中间件及路由逐项校验。
            allow_headers=["*"],
        )
    app.include_router(knowledge_router)
    app.include_router(auth_router)
    app.include_router(oidc_router)
    app.include_router(app_api_clients_router)
    app.include_router(access_management_router)
    app.include_router(knowledge_retrieval_app_router)
    app.include_router(aiops_app_router)
    app.include_router(media_studio_app_router)
    app.include_router(model_catalog_router)
    app.include_router(system_models_router)
    app.include_router(notification_router)
    from main_api.api.notification_delivery import router as notification_delivery_router
    app.include_router(notification_delivery_router)
    app.include_router(domain_router)
    app.include_router(data_query_router)
    app.include_router(memory_router)
    app.include_router(ops_router)
    app.include_router(integration_router)
    if development_logs_enabled:
        log_config = settings.development_logs
        app.state.development_log_root = _repository_path(settings.log.dir)
        app.state.development_log_search_service = LocalLogSearchService(
            log_root=app.state.development_log_root,
            topology_path=_repository_path(log_config.topology_path),
            max_files_per_stream=log_config.max_files_per_stream,
            max_bytes_per_file=log_config.max_bytes_per_file,
            max_total_scan_bytes=log_config.max_total_scan_bytes,
            max_window_hours=log_config.max_window_hours,
            max_page_size=log_config.max_page_size,
            max_export_events=log_config.max_export_events,
            max_detail_chars=log_config.max_detail_chars,
            max_field_chars=log_config.max_field_chars,
        )
        app.include_router(development_logs_router)
        app.include_router(development_agent_runs_router)

    @app.exception_handler(UserAuthenticationError)
    async def user_authentication_error_handler(
        request: Request, exc: UserAuthenticationError,
    ):
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            code=exc.code,
            title=(
                "系统尚未初始化"
                if exc.code == "SYSTEM_NOT_INITIALIZED"
                else "用户认证失败"
            ),
            detail=str(exc),
        )

    @app.exception_handler(AppApiKeyError)
    async def app_api_key_error_handler(
        request: Request, exc: AppApiKeyError,
    ):
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            code=exc.code,
            title="App API Key 请求被拒绝",
            detail=str(exc),
        )

    @app.exception_handler(KnowledgeComputationClientError)
    async def knowledge_business_error(request: Request, exc: KnowledgeComputationClientError):
        status = exc.status_code if 400 <= exc.status_code <= 599 else 502
        detail = {
            (503, "RESOURCE_LIMIT"): "知识服务读取索引时达到资源上限，请稍后重试或联系管理员。",
            (504, "TIMEOUT"): "读取已发布索引超时，请重试。",
        }.get((status, exc.code), "请检查权限、处理状态或服务配置")
        return _problem_response(request=request, status_code=status, code=exc.code,
            title="知识请求未完成", detail=detail)

    @app.exception_handler(KnowledgeRetrievalAppClientError)
    async def knowledge_retrieval_app_error_handler(
        request: Request, exc: KnowledgeRetrievalAppClientError,
    ):
        _log_downstream_failure(
            request=request, service_name="knowledge-retrieval-app", exc=exc
        )
        if exc.status_code >= 500:
            return _problem_response(
                request=request, status_code=503,
                code="KNOWLEDGE_RETRIEVAL_APP_UNAVAILABLE",
                title="知识检索应用暂时不可用",
                detail="知识检索应用暂时无法完成请求",
            )
        return _problem_response(
            request=request, status_code=exc.status_code, code=exc.code,
            title="知识检索应用请求失败", detail=str(exc),
        )

    @app.exception_handler(MediaStudioClientError)
    async def media_studio_error_handler(
        request: Request, exc: MediaStudioClientError,
    ):
        _log_downstream_failure(
            request=request, service_name="media-studio-app", exc=exc
        )
        if exc.status_code >= 500:
            return _problem_response(
                request=request, status_code=503,
                code="MEDIA_STUDIO_UNAVAILABLE", title="多媒体创作工作台暂时不可用",
                detail="多媒体创作工作台暂时无法完成请求",
            )
        return _problem_response(
            request=request, status_code=exc.status_code, code=exc.code,
            title="多媒体创作工作台请求失败", detail=str(exc),
        )

    @app.exception_handler(DataQueryClientError)
    async def data_query_error_handler(
        request: Request,
        exc: DataQueryClientError,
    ):
        _log_downstream_failure(
            request=request,
            service_name="data-query",
            exc=exc,
        )
        if exc.status_code in {401, 403}:
            return _problem_response(
                request=request,
                status_code=502,
                code="UPSTREAM_AUTH_FAILED",
                title="下游服务认证失败",
                detail="Data Query 内部认证失败",
            )
        if exc.status_code >= 500:
            return _problem_response(
                request=request,
                status_code=503,
                code="DATA_QUERY_UNAVAILABLE",
                title="Data Query 暂时不可用",
                detail="Data Query 暂时无法完成请求",
            )
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            code=exc.code,
            title="Data Query 请求失败",
            detail=str(exc),
        )

    @app.exception_handler(AgentRuntimeClientError)
    async def agent_runtime_error_handler(
        request: Request,
        exc: AgentRuntimeClientError,
    ):
        _log_downstream_failure(
            request=request,
            service_name="agent-runtime",
            exc=exc,
        )
        if exc.status_code in {401, 403}:
            return _problem_response(
                request=request,
                status_code=502,
                code="UPSTREAM_AUTH_FAILED",
                title="下游服务认证失败",
                detail="Agent Runtime 内部认证失败",
            )
        if exc.status_code >= 500:
            return _problem_response(
                request=request,
                status_code=503,
                code="AGENT_RUNTIME_UNAVAILABLE",
                title="Agent Runtime 暂时不可用",
                detail="Agent Runtime 暂时无法完成请求",
            )
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            code=exc.code,
            title="Agent Runtime 请求失败",
            detail=str(exc),
        )

    @app.exception_handler(AIOpsClientError)
    async def aiops_error_handler(
        request: Request,
        exc: AIOpsClientError,
    ):
        _log_downstream_failure(
            request=request,
            service_name="aiops",
            exc=exc,
        )
        internal_auth_codes = {
            "AUTH_CONTEXT_REQUIRED",
            "AUTH_CONTEXT_EXPIRED",
            "INVALID_AUTH_CONTEXT",
            "SERVICE_IDENTITY_NOT_CONFIGURED",
            "SERVICE_IDENTITY_REQUIRED",
            "SERVICE_IDENTITY_EXPIRED",
            "INVALID_SERVICE_IDENTITY",
            "SERVICE_CALLER_DENIED",
            "SERVICE_SCOPE_DENIED",
            "SERVICE_CONTEXT_MISMATCH",
        }
        if exc.status_code == 401 or (
            exc.status_code == 403 and exc.code in internal_auth_codes
        ):
            return _problem_response(
                request=request,
                status_code=502,
                code="UPSTREAM_AUTH_FAILED",
                title="下游服务认证失败",
                detail="AIOps 内部认证失败",
            )
        if (getattr(request.scope.get("endpoint"), "__name__", None) in {
                "list_monitoring_native_metrics", "query_monitoring_native_metric"}
                and exc.code in {"SOURCE_PROVIDER_ERROR", "SOURCE_UNREACHABLE",
                    "SOURCE_RESULT_TRUNCATED", "SOURCE_RATE_LIMITED", "SOURCE_COLLECTION_CHANGED"}):
            return _problem_response(
                request=request, status_code=exc.status_code, code=exc.code,
                title="OEM 指标读取失败",
                detail={"SOURCE_PROVIDER_ERROR": "OEM 服务端查询失败；不是网络不可达或无数据",
                    "SOURCE_UNREACHABLE": "OEM 连接失败或超时",
                    "SOURCE_RESULT_TRUNCATED": "OEM 响应超出读取预算",
                    "SOURCE_RATE_LIMITED": "OEM 指标读取被限流",
                    "SOURCE_COLLECTION_CHANGED": "OEM 分页期间采集快照发生变化，请重新查询"}[exc.code],
            )
        if exc.status_code >= 500:
            return _problem_response(
                request=request,
                status_code=503,
                code="AIOPS_UNAVAILABLE",
                title="AIOps 暂时不可用",
                detail="AIOps 暂时无法完成请求",
            )
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            code=exc.code,
            title="AIOps 请求失败",
            detail=str(exc),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ):
        # 敏感材料端点连未知字段名、校验消息也不回显或写日志。
        route = request.scope.get("route")
        sensitive_input = bool((getattr(route, "openapi_extra", None) or {}).get("x-sensitive-input"))
        backup_detail = (
            safe_backup_save_validation_detail(exc.errors())
            if sensitive_input and getattr(route, "name", None) == "save_data_protection_backup"
            else None
        )
        field_errors = [
            {
                "location": list(item.get("loc", ())),
                "message": item.get("msg", "字段无效"),
                "type": item.get("type", "value_error"),
            }
            for item in (() if sensitive_input else exc.errors())
        ]
        request_id = request.headers.get("X-Request-ID") or "-"
        logger.warning(
            "请求字段校验失败 | path={} | request_id={} | fields={}",
            request.url.path,
            request_id,
            [
                {
                    "location": item["location"],
                    "type": item["type"],
                }
                for item in field_errors
            ],
        )
        return _problem_response(
            request=request,
            status_code=422,
            code="REQUEST_VALIDATION_FAILED",
            title="请求字段校验失败",
            detail=backup_detail or "一个或多个请求字段无效",
            field_errors=field_errors,
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            code = str(detail.get("code", "HTTP_ERROR"))
            message = str(detail.get("message", detail))
        else:
            code = "HTTP_ERROR"
            message = str(detail)
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            code=code,
            title="请求处理失败",
            detail=message,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception(
            "Main API 未处理异常：method={} path={} type={}",
            request.method,
            request.url.path,
            type(exc).__name__,
        )
        response = _problem_response(
            request=request,
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            title="服务内部错误",
            detail="请求暂时无法完成",
        )
        origin = request.headers.get("Origin")
        if origin and "*" in config.allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = "*"
        elif origin and origin.rstrip("/") in config.allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        return response

    @app.get("/healthz", tags=["System"], summary="存活检查")
    async def healthz():
        return {
            "status": "ok",
            "service": config.service_name,
            "version": config.service_version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/readyz", tags=["System"], summary="就绪检查")
    async def readyz(request: Request):
        checks: dict[str, str] = {}
        db_runtime = getattr(request.app.state, "db_runtime", None)
        if db_runtime is None:
            checks["database"] = "not_configured"
        else:
            try:
                async with db_runtime.session_factory() as session:
                    await session.execute(text("SELECT 1 FROM DUAL"))
                checks["database"] = "ok"
            except Exception:
                checks["database"] = "unavailable"
        # Main API 能继续服务时，下游局部故障由对应业务路由返回稳定错误，
        # 不应级联摘除整个公开 API 实例。
        ready = all(value == "ok" for value in checks.values())
        if not ready:
            logger.warning("Main API 尚未就绪：checks={}", checks)
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "SERVICE_NOT_READY",
                    "message": "一个或多个内部依赖暂时不可用",
                },
            )
        return {"status": "ready"}

    return app
