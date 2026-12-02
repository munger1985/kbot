"""门户跳转及 KBot 工作台会话交接接口。"""

from collections.abc import Awaitable
from datetime import datetime
from typing import Literal, TypeVar

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from loguru import logger
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from main_api.application.oidc import HANDOFF_TTL_SECONDS, LOGIN_TTL_SECONDS, OidcLoginService
from main_api.application.user_auth import UserAuthenticationError
from main_api.config import oidc_https_url
from platform_core.contracts import PUBLIC_API_V1


OIDC_PREFIX = f"{PUBLIC_API_V1}/auth/oidc"
OIDC_PUBLIC_PATHS = {f"{OIDC_PREFIX}/{path}" for path in ("start", "callback", "session")}
OIDC_LOGOUT_PATH = f"{OIDC_PREFIX}/logout"
_COOKIE = "__Host-kbot-oidc"
_LANDING = "/ui/oidc-complete.html"
_PRIVATE = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
_Result = TypeVar("_Result")

router = APIRouter(prefix=OIDC_PREFIX, tags=["Authentication"])


class OidcRootSession(BaseModel):
    access_token: str
    token_type: Literal["Bearer"]
    expires_at: datetime
    user_id: str
    display_name: str | None
    entry_kind: Literal["PLATFORM", "WORKSPACE"]
    app_id: None
    domain_id: None
    domain_name: None
    must_change_password: Literal[False]
    authentication_source: Literal["OIDC"]


def _service(request: Request) -> OidcLoginService:
    service = getattr(request.app.state, "oidc_login_service", None)
    if service is None:
        raise UserAuthenticationError("OIDC_DISABLED", "当前 KBot 未开启企业登录", status_code=404)
    return service


def _redirect(location: str) -> RedirectResponse:
    return RedirectResponse(location, status_code=303, headers=_PRIVATE)


def _set_handoff(response: Response, token: str, *, ttl: int) -> None:
    response.set_cookie(_COOKIE, token, max_age=ttl, secure=True, httponly=True, samesite="lax", path="/")


def _clear_handoff(response: Response) -> None:
    response.delete_cookie(_COOKIE, secure=True, httponly=True, samesite="lax", path="/")


def _same_origin(request: Request) -> bool:
    try:
        actual = oidc_https_url(request.headers.get("Origin", ""))
        declared = oidc_https_url(request.app.state.oidc_redirect_uri)
    except (AttributeError, ValueError):
        return False
    return (not actual.path and actual.hostname == declared.hostname
            and (actual.port or 443) == (declared.port or 443))


async def _storage_boundary(operation: Awaitable[_Result]) -> _Result:
    try:
        return await operation
    except SQLAlchemyError as exc:
        # 数据库异常可能携带 nonce 或 PKCE 参数；仅记录故障类型。
        logger.error("企业登录存储失败：type={}", type(exc).__name__)
        raise UserAuthenticationError(
            "OIDC_STORAGE_UNAVAILABLE", "企业登录暂不可用，请稍后重试", status_code=503,
        ) from None


@router.get("/start", status_code=303, response_class=RedirectResponse)
async def start_oidc(request: Request):
    """供外部门户应用卡片使用：由浏览器进入现有 Keycloak。"""
    url, browser_token = await _storage_boundary(_service(request).start())
    response = _redirect(url)
    _set_handoff(response, browser_token, ttl=LOGIN_TTL_SECONDS)
    return response


@router.get("/callback", status_code=303, response_class=RedirectResponse)
async def complete_oidc_callback(request: Request):
    """处理 Keycloak 回调，交换授权码后跳转到不含敏感参数的落地页。"""
    service = _service(request)
    query = request.query_params
    browser_token = request.cookies.get(_COOKIE)
    try:
        if (any(len(query.getlist(name)) > 1 for name in ("state", "code", "iss", "error"))
                or not query.get("state")):
            raise UserAuthenticationError("OIDC_FLOW_INVALID", "企业登录已失效，请从门户重新进入")
        await _storage_boundary(service.callback(
            browser_token=browser_token, state=query["state"],
            code=None if "error" in query else query.get("code"), issuer=query.get("iss"),
        ))
    except UserAuthenticationError as exc:
        result = {
            "OIDC_IDENTITY_UNBOUND": "unbound", "USER_DISABLED": "disabled",
            "OIDC_PROVIDER_UNAVAILABLE": "unavailable",
            "OIDC_STORAGE_UNAVAILABLE": "unavailable",
        }.get(exc.code, "failed")
        response = _redirect(f"{_LANDING}#{result}")
        _clear_handoff(response)
        return response
    response = _redirect(_LANDING)
    _set_handoff(response, browser_token, ttl=HANDOFF_TTL_SECONDS)
    return response


@router.post("/session", response_model=OidcRootSession)
async def redeem_oidc_session(request: Request, response: Response):
    """由同源落地页一次性领取 KBot 根会话。"""
    service = _service(request)
    if not _same_origin(request):
        return JSONResponse({"code": "OIDC_ORIGIN_DENIED"}, status_code=403, headers=_PRIVATE)
    try:
        result = await _storage_boundary(service.redeem(browser_token=request.cookies.get(_COOKIE)))
    except UserAuthenticationError as exc:
        failure = JSONResponse(
            {"code": exc.code, "message": str(exc)}, status_code=exc.status_code, headers=_PRIVATE,
        )
        _clear_handoff(failure)
        return failure
    response.headers.update(_PRIVATE)
    _clear_handoff(response)
    return result


@router.post("/logout", status_code=204, response_class=Response)
async def logout_oidc_session(request: Request):
    """注销本次 KBot 企业登录及其业务会话，不退出其他 Keycloak 应用。"""
    service = _service(request)
    claims = getattr(request.state, "user_token_claims", None)
    if claims is None:
        raise UserAuthenticationError("USER_SESSION_REQUIRED", "该接口需要用户登录 Token")
    await _storage_boundary(service.logout(claims=claims))
    return Response(status_code=204, headers=_PRIVATE)
