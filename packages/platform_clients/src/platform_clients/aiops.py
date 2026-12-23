"""Main API 与 Agent Runtime 使用的两类窄 AIOps Client。"""

from __future__ import annotations

from collections.abc import AsyncIterable
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
from urllib.parse import quote
from uuid import UUID

import aiohttp

from platform_core.contracts import AuthContext, INTERNAL_API_V1
from platform_core.contracts.aiops import (
    CONVERSATION_UPLOAD_MAX_BYTES,
    CreateOpsRunCommand,
    SignalEventEnvelope,
    OpsCommand,
    RootDelegationRequest,
)
from platform_core.security import (
    AuthContextJWTCodec,
    ServiceIdentityJWTCodec,
    build_scoped_internal_auth_headers,
)


@dataclass(frozen=True)
class AIOpsClientAuth:
    """Client 显式持有的调用身份和签名组件。"""

    caller_service: str
    audience: str
    scopes: tuple[str, ...]
    auth_context_codec: AuthContextJWTCodec
    service_identity_codec: ServiceIdentityJWTCodec

    def headers(self, context: AuthContext) -> dict[str, str]:
        return build_scoped_internal_auth_headers(
            audience=self.audience,
            caller_service=self.caller_service,
            scopes=self.scopes,
            context=context,
            auth_context_codec=self.auth_context_codec,
            service_identity_codec=self.service_identity_codec,
        )


class AIOpsClientError(RuntimeError):
    """AIOps Problem Details 的稳定 Client 映射。"""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


@dataclass(frozen=True)
class AIOpsBinaryResponse:
    """AIOps 二进制下载响应，保留安全的展示头。"""

    body: bytes
    media_type: str
    headers: dict[str, str]


async def _materialize_upload_body(body, *, max_bytes: int) -> bytes:
    """把上传流读入有界内存，避免边读边转发出错导致上游收不到正文。"""
    if isinstance(body, (bytes, bytearray, memoryview)):
        payload = bytes(body)
        if len(payload) > max_bytes:
            raise AIOpsClientError(
                status_code=422,
                code="AIOPS_UPLOAD_INVALID",
                message="上传文件超过允许的大小",
            )
        return payload
    if not hasattr(body, "__aiter__"):
        raise AIOpsClientError(
            status_code=422,
            code="AIOPS_UPLOAD_INVALID",
            message="上传内容无效",
        )
    chunks: list[bytes] = []
    size = 0
    async for chunk in body:
        if not chunk:
            continue
        size += len(chunk)
        if size > max_bytes:
            raise AIOpsClientError(
                status_code=422,
                code="AIOPS_UPLOAD_INVALID",
                message="上传文件超过允许的大小",
            )
        chunks.append(chunk)
    return b"".join(chunks)


class _BaseAIOpsClient:
    def __init__(
        self,
        *,
        base_url: str,
        auth: AIOpsClientAuth,
        timeout_seconds: int = 120,
        session: aiohttp.ClientSession | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._auth = auth
        self._timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self._session = session
        self._owns_session = session is None

    async def close(self) -> None:
        if (
            self._owns_session
            and self._session is not None
            and not self._session.closed
        ):
            await self._session.close()

    async def is_ready(self) -> bool:
        session = await self._get_session()
        try:
            async with session.get(f"{self._base_url}/ready") as response:
                return response.status == 200
        except (aiohttp.ClientError, TimeoutError):
            return False

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
            self._owns_session = True
        return self._session

    async def _json(
        self,
        method: str,
        path: str,
        *,
        auth_context: AuthContext,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        if_match: str | None = None,
    ) -> Any:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            **self._auth.headers(auth_context),
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if if_match:
            headers["If-Match"] = if_match
        session = await self._get_session()
        try:
            async with session.request(
                method,
                f"{self._base_url}{path}",
                headers=headers,
                json=payload,
                # Client 可能复用进程级 Session；每个依赖仍必须使用自己的
                # 超时，不能被其他服务更长的 Session 默认超时覆盖。
                timeout=self._timeout,
            ) as response:
                body = await self._response_payload(response)
                if response.status >= 400:
                    self._raise_error(response.status, body)
                return body
        except AIOpsClientError:
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise AIOpsClientError(
                status_code=503,
                code="OPS_UPSTREAM_UNAVAILABLE",
                message="AIOps 服务暂时不可用",
                retryable=True,
            ) from exc

    async def _bytes(
        self,
        method: str,
        path: str,
        *,
        auth_context: AuthContext,
        accept: str = "application/pdf",
    ) -> AIOpsBinaryResponse:
        headers = {
            "Accept": accept,
            **self._auth.headers(auth_context),
        }
        session = await self._get_session()
        try:
            async with session.request(
                method, f"{self._base_url}{path}", headers=headers,
                timeout=self._timeout,
            ) as response:
                body = await response.read()
                if response.status >= 400:
                    try:
                        payload = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        payload = {"code": "OPS_UPSTREAM_UNAVAILABLE"}
                    self._raise_error(response.status, payload)
                forwarded = {
                    name: value for name, value in response.headers.items()
                    if name.lower() in {"content-disposition", "cache-control"}
                }
                return AIOpsBinaryResponse(
                    body=body,
                    media_type=response.headers.get(
                        "Content-Type", "application/octet-stream"
                    ).split(";", 1)[0],
                    headers=forwarded,
                )
        except AIOpsClientError:
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise AIOpsClientError(
                status_code=503,
                code="OPS_UPSTREAM_UNAVAILABLE",
                message="AIOps 报告下载服务暂时不可用",
                retryable=True,
            ) from exc

    async def _upload(
        self,
        path: str,
        *,
        auth_context: AuthContext,
        file_name: str,
        media_type: str,
        body,
        max_bytes: int = CONVERSATION_UPLOAD_MAX_BYTES,
        idempotency_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "Content-Type": media_type,
            "X-File-Name": quote(file_name, safe=""),
            **self._auth.headers(auth_context),
        }
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        if extra_headers:
            headers.update(extra_headers)
        # 先把有界正文读完再转发。把 ASGI 请求流直接交给 aiohttp
        # 会在大文件（例如 AWR HTML）上形成分块传输死锁，120 秒后超时。
        payload = await _materialize_upload_body(body, max_bytes=max_bytes)
        session = await self._get_session()
        try:
            async with session.post(
                f"{self._base_url}{path}",
                headers=headers,
                data=payload,
                timeout=self._timeout,
            ) as response:
                response_payload = await self._response_payload(response)
                if response.status >= 400:
                    self._raise_error(response.status, response_payload)
                return response_payload
        except AIOpsClientError:
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise AIOpsClientError(
                status_code=503,
                code="OPS_UPSTREAM_UNAVAILABLE",
                message="AIOps 上传服务暂时不可用",
                retryable=True,
            ) from exc

    async def _multipart_upload(
        self,
        path: str,
        *,
        auth_context: AuthContext,
        content_type: str,
        body: AsyncIterable[bytes],
        idempotency_key: str,
    ) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "Content-Type": content_type,
            "Idempotency-Key": idempotency_key,
            **self._auth.headers(auth_context),
        }
        session = await self._get_session()
        try:
            async with session.post(
                f"{self._base_url}{path}",
                headers=headers,
                data=body,
                timeout=self._timeout,
            ) as response:
                payload = await self._response_payload(response)
                if response.status >= 400:
                    self._raise_error(response.status, payload)
                return payload
        except AIOpsClientError:
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise AIOpsClientError(
                status_code=503,
                code="OPS_UPSTREAM_UNAVAILABLE",
                message="AIOps 上传服务暂时不可用",
                retryable=True,
            ) from exc

    @staticmethod
    async def _response_payload(response: aiohttp.ClientResponse) -> Any:
        if response.status == 204:
            return None
        try:
            return await response.json()
        except (aiohttp.ContentTypeError, ValueError):
            return {"detail": await response.text()}

    @staticmethod
    def _raise_error(status_code: int, body: Any) -> None:
        if isinstance(body, dict) and "code" in body:
            code = str(body.get("code", "OPS_UPSTREAM_UNAVAILABLE"))
            message = str(body.get("detail", body.get("message", code)))
            retryable = bool(body.get("retryable", False))
        else:
            detail = (
                body.get("detail", body) if isinstance(body, dict) else body
            )
            if isinstance(detail, dict):
                code = str(
                    detail.get("code", "OPS_UPSTREAM_UNAVAILABLE")
                )
                message = str(
                    detail.get("detail", detail.get("message", code))
                )
                retryable = bool(detail.get("retryable", False))
            else:
                code = "OPS_UPSTREAM_UNAVAILABLE"
                message = str(detail)
                retryable = status_code in {429, 502, 503, 504}
        raise AIOpsClientError(
            status_code=status_code,
            code=code,
            message=message,
            retryable=retryable,
        )


class AIOpsManagementClient(_BaseAIOpsClient):
    """Main API 的管理、用户命令和 Direct Run Client。"""

    async def discover_exadata(self, source_id: UUID, *, auth_context: AuthContext, payload: dict | None = None):
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/exadata/sources/{source_id}/discoveries",
            payload=payload or {}, auth_context=auth_context)

    async def exadata_view(self, system_id: UUID, resource_id: UUID, source_id: UUID, payload: dict, *, auth_context: AuthContext):
        return await self._json("POST",
            f"{INTERNAL_API_V1}/aiops/exadata/systems/{system_id}/resources/{resource_id}/sources/{source_id}/view",
            payload=payload, auth_context=auth_context)

    async def diagnose_exadata(self, system_id: UUID, resource_id: UUID, source_id: UUID, payload: dict, *,
                               idempotency_key: str, auth_context: AuthContext):
        return await self._json("POST",
            f"{INTERNAL_API_V1}/aiops/exadata/systems/{system_id}/resources/{resource_id}/sources/{source_id}/diagnoses",
            payload=payload, idempotency_key=idempotency_key, auth_context=auth_context)

    async def exadata_baseline(self, system_id: UUID, resource_id: UUID, source_id: UUID, payload: dict, *, auth_context: AuthContext):
        return await self._json("POST",
            f"{INTERNAL_API_V1}/aiops/exadata/systems/{system_id}/resources/{resource_id}/sources/{source_id}/baselines",
            payload=payload, auth_context=auth_context)

    async def get_exadata_report(self, system_id: UUID, resource_id: UUID, source_id: UUID, report_id: UUID, *, auth_context: AuthContext):
        return await self._json("GET",
            f"{INTERNAL_API_V1}/aiops/exadata/systems/{system_id}/resources/{resource_id}/sources/{source_id}/reports/{report_id}",
            auth_context=auth_context)

    _CONFIG = f"{INTERNAL_API_V1}/aiops/config"
    _MONITORING = f"{INTERNAL_API_V1}/aiops/monitoring"

    async def list_monitoring_native_metrics(
        self, source_id: UUID, instance_id: UUID, *, search: str = "", offset: int = 0,
        limit: int = 100, auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = urlencode({"search": search, "offset": offset, "limit": limit})
        return await self._json("GET",
            f"{self._MONITORING}/sources/{source_id}/resources/{instance_id}/metrics?{query}",
            auth_context=auth_context)

    async def query_monitoring_native_metric(
        self, source_id: UUID, instance_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json("POST",
            f"{self._MONITORING}/sources/{source_id}/resources/{instance_id}/metric-samples",
            payload=payload, auth_context=auth_context)

    async def list_monitoring_business_systems(
        self, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET", f"{self._MONITORING}/business-systems", auth_context=auth_context
        )

    async def list_monitoring_sources(
        self, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET", f"{self._MONITORING}/sources", auth_context=auth_context
        )

    async def list_monitoring_instances(
        self, source_id: UUID, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET",
            f"{self._MONITORING}/sources/{source_id}/instances",
            auth_context=auth_context,
        )

    async def list_monitoring_profiles(
        self, source_id: UUID, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET",
            f"{self._MONITORING}/sources/{source_id}/profiles",
            auth_context=auth_context,
        )

    async def get_monitoring_view(
        self,
        source_id: UUID,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._MONITORING}/sources/{source_id}/views",
            payload=payload,
            auth_context=auth_context,
        )

    async def list_target_monitoring_profiles(
        self, target_id: UUID, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/targets/{target_id}/monitoring/profiles",
            auth_context=auth_context,
        )

    async def get_target_monitoring_view(
        self,
        target_id: UUID,
        *,
        source_id: UUID,
        compare_source_id: UUID | None = None,
        profile_id: str,
        window: str,
        window_start: str | None,
        window_end: str | None,
        baseline: str = "1w",
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = {
            "source_id": str(source_id),
            "profile_id": profile_id,
            "window": window,
            "baseline": baseline,
        }
        if compare_source_id is not None:
            query["compare_source_id"] = str(compare_source_id)
        if window_start is not None:
            query["window_start"] = window_start
        if window_end is not None:
            query["window_end"] = window_end
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/targets/{target_id}"
                f"/monitoring/view?{urlencode(query)}"
            ),
            auth_context=auth_context,
        )

    async def get_operations_knowledge_overview(
        self, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/overview",
            auth_context=auth_context,
        )

    async def list_operations_knowledge_bases(
        self, *, include_archived: bool, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/knowledge-bases"
            f"?include_archived={str(include_archived).lower()}",
            auth_context=auth_context,
        )

    async def create_operations_knowledge_base(
        self, *, payload: dict[str, Any], auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/knowledge-bases",
            payload=payload,
            auth_context=auth_context,
        )

    async def get_operations_knowledge_base(
        self, *, knowledge_base_id: UUID, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/knowledge-bases/{knowledge_base_id}",
            auth_context=auth_context,
        )

    async def update_operations_knowledge_base(
        self, *, knowledge_base_id: UUID, payload: dict[str, Any],
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/knowledge-bases/{knowledge_base_id}",
            payload=payload,
            auth_context=auth_context,
        )

    async def set_operations_knowledge_base_status(
        self, knowledge_base_id: UUID, *, action: str,
        expected_row_version: int, auth_context: AuthContext,
    ) -> dict[str, Any]:
        if action not in {"enable", "disable"}:
            raise ValueError("知识库状态操作无效")
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/knowledge-bases/{knowledge_base_id}:{action}",
            payload={"expected_row_version": expected_row_version},
            auth_context=auth_context,
        )

    async def delete_operations_knowledge_base(
        self, *, knowledge_base_id: UUID, expected_row_version: int,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/knowledge-bases/{knowledge_base_id}",
            payload={"expected_row_version": expected_row_version},
            auth_context=auth_context,
        )


    async def get_case_collection_models(self, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/case-collection/models",
            auth_context=auth_context,
        )

    async def configure_case_collection_models(self, *, models: dict[str, UUID],
        auth_context: AuthContext) -> dict[str, Any]:
        return await self._json(
            "PUT", f"{INTERNAL_API_V1}/aiops/operations-knowledge/case-collection/models",
            payload={"models": {role: str(model_id) for role, model_id in models.items()}},
            auth_context=auth_context,
        )

    async def list_operations_knowledge_tags(
        self, *, include_disabled: bool, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/tags?include_disabled={str(include_disabled).lower()}",
            auth_context=auth_context,
        )

    async def create_operations_knowledge_tag(
        self, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/operations-knowledge/tags",
            payload=payload, auth_context=auth_context,
        )

    async def update_operations_knowledge_tag(
        self, tag_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT", f"{INTERNAL_API_V1}/aiops/operations-knowledge/tags/{tag_id}",
            payload=payload, auth_context=auth_context,
        )

    async def set_operations_knowledge_tag_status(
        self, tag_id: UUID, *, action: str, expected_row_version: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/operations-knowledge/tags/{tag_id}:{action}",
            payload={"expected_row_version": expected_row_version},
            auth_context=auth_context,
        )

    async def list_operations_knowledge_assets(
        self, *, asset_kind: str | None, status: str | None, limit: int,
        knowledge_base_id: UUID | None = None,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = {"limit": str(limit)}
        if asset_kind:
            query["asset_kind"] = asset_kind
        if status:
            query["status"] = status
        if knowledge_base_id is not None:
            query["knowledge_base_id"] = str(knowledge_base_id)
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/assets?{urlencode(query)}",
            auth_context=auth_context,
        )

    async def get_operations_knowledge_asset(
        self, asset_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/assets/{asset_id}",
            auth_context=auth_context,
        )

    async def delete_operations_knowledge_asset(
        self, asset_id: UUID, *, expected_row_version: int,
        purge_source_objects: bool = False,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/assets/{asset_id}",
            payload={
                "expected_row_version": expected_row_version,
                "purge_source_objects": purge_source_objects,
            },
            auth_context=auth_context,
        )

    async def get_operations_knowledge_version(
        self, asset_version_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/versions/{asset_version_id}",
            auth_context=auth_context,
        )

    async def download_operations_knowledge_source(
        self, asset_version_id: UUID, *, auth_context: AuthContext, document_version_id: UUID | None = None
    ) -> AIOpsBinaryResponse:
        return await self._bytes(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/versions/{asset_version_id}/source" +
                (f"?document_version_id={document_version_id}" if document_version_id else ""),
            auth_context=auth_context,
            accept="*/*",
        )

    async def upload_operations_knowledge(
        self,
        *,
        content_type: str,
        body: AsyncIterable[bytes],
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._multipart_upload(
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/uploads:ingest",
            auth_context=auth_context,
            content_type=content_type,
            body=body,
            idempotency_key=idempotency_key,
        )

    async def upload_operations_manual_version(
        self, *, asset_id: UUID, expected_asset_row_version: int,
        file_name: str, media_type: str, body, metadata: dict[str, Any],
        content_sha256: str, idempotency_key: str, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._upload(
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/assets/{asset_id}/versions:ingest",
            auth_context=auth_context,
            file_name=file_name,
            media_type=media_type,
            body=body,
            idempotency_key=idempotency_key,
            extra_headers={
                "X-Upload-Metadata": quote(
                    json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
                    safe="",
                ),
                "X-Content-SHA256": content_sha256,
                "X-Expected-Asset-Row-Version": str(expected_asset_row_version),
            },
        )

    async def extract_operations_diagnosis_case(
        self, report_id: UUID, *, auth_context: AuthContext, idempotency_key: str
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/reports/{report_id}:extract-case",
            auth_context=auth_context,
            headers={"Idempotency-Key": idempotency_key},
        )

    async def list_output_jobs(self, *, auth_context: AuthContext, limit: int = 50,
        job_type: str | None = None, status: str | None = None,
        conversation_id: UUID | None = None, before_id: UUID | None = None):
        query = urlencode({key: str(value) for key, value in {
            "limit": limit, "job_type": job_type, "status": status,
            "conversation_id": conversation_id, "before_id": before_id,
        }.items() if value is not None})
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/output-jobs?{query}",
            auth_context=auth_context)

    async def get_output_projection(self, *, payload: dict, auth_context: AuthContext):
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/output-jobs:projection",
            payload=payload, auth_context=auth_context)

    async def get_workflow_projection(self, *, payload: dict, auth_context: AuthContext):
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/notifications:projection",
            payload=payload, auth_context=auth_context)

    async def resolve_notification_resource(self, *, payload: dict, auth_context: AuthContext):
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/notifications:resource",
            payload=payload, auth_context=auth_context)

    async def get_output_job(self, job_id: UUID, *, auth_context: AuthContext):
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/output-jobs/{job_id}",
            auth_context=auth_context)

    async def retry_output_job(self, job_id: UUID, *, payload: dict, auth_context: AuthContext):
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/output-jobs/{job_id}:retry",
            payload=payload, auth_context=auth_context)

    async def get_conversation_case_candidate(
        self, conversation_id: UUID, *, auth_context: AuthContext,
        turn_ids: list[UUID] | None = None,
    ) -> dict[str, Any]:
        from urllib.parse import urlencode
        query = "?" + urlencode([("turn_ids", str(value)) for value in turn_ids]) if turn_ids else ""
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/conversations/{conversation_id}/case-candidate{query}",
            auth_context=auth_context,
        )

    async def close_conversation_diagnosis(
        self, conversation_id: UUID, *, payload: dict[str, Any],
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/conversations/{conversation_id}:close-diagnosis",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def get_operations_diagnosis_case_overview(
        self, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/cases/overview",
            auth_context=auth_context,
        )

    async def list_operations_diagnosis_cases(
        self, *, status: str | None, limit: int, auth_context: AuthContext
    ) -> dict[str, Any]:
        query = urlencode({
            key: value for key, value in {"status": status, "limit": limit}.items()
            if value is not None
        })
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/cases?{query}",
            auth_context=auth_context,
        )

    async def get_operations_diagnosis_case(
        self, asset_id: UUID, *, auth_context: AuthContext,
        asset_version_id: UUID | None = None,
    ) -> dict[str, Any]:
        query = "?" + urlencode({"asset_version_id": str(asset_version_id)}) if asset_version_id else ""
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/operations-knowledge/cases/{asset_id}{query}",
            auth_context=auth_context,
        )

    async def create_operations_diagnosis_case_version(
        self, asset_id: UUID, *, payload: dict[str, Any],
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/cases/{asset_id}/versions",
            payload=payload,
            auth_context=auth_context,
        )

    async def record_operations_case_feedback(
        self, asset_id: UUID, *, payload: dict[str, Any], auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/operations-knowledge/cases/{asset_id}/feedback",
            payload=payload, auth_context=auth_context,
        )

    async def get_operations_diagnosis_case_eligibility(
        self, report_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/reports/{report_id}/case-eligibility",
            auth_context=auth_context,
        )

    async def reconcile_operations_knowledge_version(
        self, asset_version_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/versions/{asset_version_id}:reconcile",
            auth_context=auth_context,
        )

    async def review_operations_knowledge_version(
        self, asset_version_id: UUID, *, decision: str,
        expected_row_version: int, comment: str | None,
        auth_context: AuthContext,
        parse_strategy: str | None = None,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/versions/{asset_version_id}:{decision.lower()}",
            payload={
                "expected_row_version": expected_row_version,
                "comment": comment,
                **({"parse_strategy": parse_strategy} if parse_strategy is not None else {}),
            },
            auth_context=auth_context,
        )

    async def list_operations_knowledge_reviews(
        self, *, limit: int, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/reviews?limit={limit}",
            auth_context=auth_context,
        )

    async def preview_operations_knowledge_version(
        self, asset_version_id: UUID, *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/operations-knowledge/versions/{asset_version_id}/preview",
            auth_context=auth_context,
        )

    async def search_managed_operations_knowledge(
        self, payload: dict[str, Any], *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/operations-knowledge/search",
            payload=payload, auth_context=auth_context,
        )

    async def search_operations_knowledge(
        self, payload: dict[str, Any], *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/operations-knowledge:search",
            payload=payload, auth_context=auth_context,
        )

    async def list_notification_subscriptions(
        self, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/notification-subscriptions",
            auth_context=auth_context,
        )

    async def upsert_notification_subscription(
        self,
        target_id: UUID,
        payload: dict[str, Any],
        *,
        if_match: str | None,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT",
            f"{self._CONFIG}/notification-subscriptions/targets/{target_id}",
            payload=payload,
            if_match=if_match,
            auth_context=auth_context,
        )

    async def disable_notification_subscription(
        self,
        target_id: UUID,
        *,
        if_match: str,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            f"{self._CONFIG}/notification-subscriptions/targets/{target_id}",
            if_match=if_match,
            auth_context=auth_context,
        )

    @staticmethod
    def _list_path(
        path: str,
        *,
        status: str | None,
        cursor: str | None,
        limit: int,
    ) -> str:
        query = {"limit": str(limit)}
        if status:
            query["status"] = status
        if cursor:
            query["cursor"] = cursor
        return f"{path}?{urlencode(query)}"

    async def create_target(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def commit_business_system(self, payload: dict[str, Any], *, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/business-systems", payload=payload, idempotency_key=idempotency_key, auth_context=auth_context)

    async def list_business_systems(self, *, status: str | None, limit: int, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", self._list_path(f"{self._CONFIG}/business-systems", status=status, cursor=None, limit=limit), auth_context=auth_context)

    async def get_business_system(self, business_system_id: UUID, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{self._CONFIG}/business-systems/{business_system_id}", auth_context=auth_context)

    async def patch_business_system(self, business_system_id: UUID, payload: dict[str, Any], *, if_match: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PATCH", f"{self._CONFIG}/business-systems/{business_system_id}", payload=payload, if_match=if_match, auth_context=auth_context)

    async def list_managed_resources(self, *, resource_type_key: str | None, limit: int, auth_context: AuthContext) -> list[dict[str, Any]]:
        query = {"limit": str(limit)}
        if resource_type_key:
            query["resource_type_key"] = resource_type_key
        return await self._json("GET", f"{self._CONFIG}/managed-resources?{urlencode(query)}", auth_context=auth_context)

    async def get_managed_resource_ssh(self, resource_id: UUID, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{self._CONFIG}/managed-resources/{resource_id}/ssh", auth_context=auth_context)

    async def save_managed_resource_ssh(self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PUT", f"{self._CONFIG}/managed-resources/{resource_id}/ssh", payload=payload, auth_context=auth_context)

    async def test_managed_resource_ssh(self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/managed-resources/{resource_id}/ssh/test-connection",
                                payload=payload, auth_context=auth_context)

    async def preview_managed_resource_ssh_key(self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/managed-resources/{resource_id}/ssh/host-key-preview",
                                payload=payload, auth_context=auth_context)

    async def replace_managed_resource_ssh_key(self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/managed-resources/{resource_id}/ssh/host-key-replacement",
                                payload=payload, auth_context=auth_context)

    async def patch_managed_resource(self, resource_id: UUID, payload: dict[str, Any], *, if_match: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PATCH", f"{self._CONFIG}/managed-resources/{resource_id}", payload=payload, if_match=if_match, auth_context=auth_context)

    async def add_system_resource(self, business_system_id: UUID, payload: dict[str, Any], *, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/business-systems/{business_system_id}/resources", payload=payload, idempotency_key=idempotency_key, auth_context=auth_context)

    async def patch_system_resource(self, business_system_id: UUID, system_resource_id: UUID, payload: dict[str, Any], *, if_match: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PATCH", f"{self._CONFIG}/business-systems/{business_system_id}/resources/{system_resource_id}", payload=payload, if_match=if_match, auth_context=auth_context)

    async def remove_system_resource(self, business_system_id: UUID, system_resource_id: UUID, *, if_match: str, auth_context: AuthContext) -> None:
        await self._json("DELETE", f"{self._CONFIG}/business-systems/{business_system_id}/resources/{system_resource_id}", if_match=if_match, auth_context=auth_context)

    async def create_resource_relation(self, business_system_id: UUID, payload: dict[str, Any], *, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/business-systems/{business_system_id}/relations", payload=payload, idempotency_key=idempotency_key, auth_context=auth_context)

    async def patch_resource_relation(self, business_system_id: UUID, relation_id: UUID, payload: dict[str, Any], *, if_match: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PATCH", f"{self._CONFIG}/business-systems/{business_system_id}/relations/{relation_id}", payload=payload, if_match=if_match, auth_context=auth_context)

    async def delete_resource_relation(self, business_system_id: UUID, relation_id: UUID, *, if_match: str, auth_context: AuthContext) -> None:
        await self._json("DELETE", f"{self._CONFIG}/business-systems/{business_system_id}/relations/{relation_id}", if_match=if_match, auth_context=auth_context)

    async def get_host_topology(self, business_system_id: UUID, resource_id: UUID, *, max_nodes: int, max_depth: int, auth_context: AuthContext) -> dict[str, Any]:
        query = urlencode({"max_nodes": max_nodes, "max_depth": max_depth})
        return await self._json("GET", f"{self._CONFIG}/business-systems/{business_system_id}/hosts/{resource_id}/topology?{query}", auth_context=auth_context)

    async def get_business_system_topology(self, business_system_id: UUID, *, focus_resource_id: UUID | None, max_depth: int, max_nodes: int, auth_context: AuthContext) -> dict[str, Any]:
        query = {"max_depth": str(max_depth), "max_nodes": str(max_nodes)}
        if focus_resource_id is not None:
            query["focus_resource_id"] = str(focus_resource_id)
        return await self._json("GET", f"{self._CONFIG}/business-systems/{business_system_id}/topology?{urlencode(query)}", auth_context=auth_context)

    async def create_business_system_draft(self, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/business-system-drafts", payload=payload, auth_context=auth_context)

    async def list_business_system_drafts(self, *, limit: int, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{self._CONFIG}/business-system-drafts?{urlencode({'limit': str(limit)})}", auth_context=auth_context)

    async def get_business_system_draft(self, draft_id: UUID, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{self._CONFIG}/business-system-drafts/{draft_id}", auth_context=auth_context)

    async def save_business_system_draft(self, draft_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PUT", f"{self._CONFIG}/business-system-drafts/{draft_id}", payload=payload, auth_context=auth_context)

    async def commit_business_system_draft(self, draft_id: UUID, *, if_match: str, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/business-system-drafts/{draft_id}:commit", payload={}, if_match=if_match, idempotency_key=idempotency_key, auth_context=auth_context)

    async def abandon_business_system_draft(self, draft_id: UUID, *, if_match: str, auth_context: AuthContext) -> None:
        await self._json("DELETE", f"{self._CONFIG}/business-system-drafts/{draft_id}", if_match=if_match, auth_context=auth_context)

    async def command_business_system(self, business_system_id: UUID, command: str, payload: dict[str, Any], *, if_match: str, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/business-systems/{business_system_id}/{command}", payload=payload, if_match=if_match, idempotency_key=idempotency_key, auth_context=auth_context)

    async def delete_business_system(self, business_system_id: UUID, *, if_match: str, auth_context: AuthContext) -> None:
        await self._json("DELETE", f"{self._CONFIG}/business-systems/{business_system_id}", if_match=if_match, auth_context=auth_context)

    async def test_target_connection(
        self,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets/test-connection",
            payload=payload,
            auth_context=auth_context,
        )

    async def list_targets(
        self,
        *,
        status: str | None,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            self._list_path(
                f"{self._CONFIG}/targets",
                status=status,
                cursor=cursor,
                limit=limit,
            ),
            auth_context=auth_context,
        )

    async def get_target(
        self, target_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/targets/{target_id}",
            auth_context=auth_context,
        )

    async def patch_target(
        self,
        target_id: UUID,
        payload: dict[str, Any],
        *,
        if_match: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            f"{self._CONFIG}/targets/{target_id}",
            payload=payload,
            if_match=if_match,
            auth_context=auth_context,
        )

    async def command_target(
        self,
        target_id: UUID,
        command: str,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets/{target_id}/{command}",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def request_target_connectivity_check(
        self,
        target_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets/{target_id}/connectivity-checks",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def rotate_target_credential(self, target_id: UUID, kind: str, payload: dict[str, Any], *, if_match: str, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/targets/{target_id}/{kind}-credential:rotate", payload=payload, if_match=if_match, idempotency_key=idempotency_key, auth_context=auth_context)

    async def remove_execution_credential(self, target_id: UUID, *, if_match: str, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/targets/{target_id}/execution-credential:remove", payload={}, if_match=if_match, idempotency_key=idempotency_key, auth_context=auth_context)

    async def remove_diagnostic_credential(self, target_id: UUID, *, if_match: str, idempotency_key: str, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{self._CONFIG}/targets/{target_id}/diagnostic-credential:remove", payload={}, if_match=if_match, idempotency_key=idempotency_key, auth_context=auth_context)

    async def delete_target(self, target_id: UUID, *, if_match: str, idempotency_key: str, auth_context: AuthContext) -> None:
        await self._json("DELETE", f"{self._CONFIG}/targets/{target_id}", if_match=if_match, idempotency_key=idempotency_key, auth_context=auth_context)

    async def list_target_facts(
        self, target_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/targets/{target_id}/facts",
            auth_context=auth_context,
        )

    async def create_target_fact(
        self,
        target_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets/{target_id}/facts",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def retire_target_fact(
        self,
        target_id: UUID,
        fact_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets/{target_id}/facts/{fact_id}/retire",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def get_data_protection(
        self, resource_id: UUID, *, auth_context: AuthContext, drill_query: dict | None = None,
    ) -> dict[str, Any]:
        query = "?" + urlencode(drill_query) if drill_query else ""
        return await self._json(
            "GET", f"{self._CONFIG}/data-protection/resources/{resource_id}{query}", auth_context=auth_context,
        )

    async def get_oracle_ssh_catalog(
        self, resource_id: UUID, *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET", f"{self._CONFIG}/data-protection/resources/{resource_id}/oracle-ssh", auth_context=auth_context,
        )

    async def bind_oracle_ssh_profile(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{self._CONFIG}/data-protection/resources/{resource_id}/oracle-ssh/bindings", payload=payload, auth_context=auth_context,
        )

    async def save_data_protection(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT", f"{self._CONFIG}/data-protection/resources/{resource_id}",
            payload=payload, auth_context=auth_context,
        )

    async def save_data_protection_backup(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT", f"{self._CONFIG}/data-protection/resources/{resource_id}/backup",
            payload=payload, auth_context=auth_context,
        )

    async def change_data_protection_backup_schedule(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT", f"{self._CONFIG}/data-protection/resources/{resource_id}/backup-schedule",
            payload=payload, auth_context=auth_context,
        )

    async def prepare_oracle_backup_script(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{self._CONFIG}/data-protection/resources/{resource_id}/oracle-backup-script",
            payload=payload, auth_context=auth_context,
        )

    async def import_oracle_backup_report(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{self._CONFIG}/data-protection/resources/{resource_id}/oracle-backup-report",
            payload=payload, auth_context=auth_context,
        )

    async def change_data_protection_drill_schedule(
        self, resource_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT", f"{self._CONFIG}/data-protection/resources/{resource_id}/drill-schedule",
            payload=payload, auth_context=auth_context,
        )

    async def get_recovery_profile(
        self, resource_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any] | None:
        return await self._json(
            "GET",
            f"{self._CONFIG}/managed-resources/{resource_id}/protection-profile",
            auth_context=auth_context,
        )

    async def upsert_recovery_profile(
        self,
        resource_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PUT",
            f"{self._CONFIG}/managed-resources/{resource_id}/protection-profile",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def list_recovery_drills(
        self, resource_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/managed-resources/{resource_id}/recovery-drills",
            auth_context=auth_context,
        )

    async def create_recovery_drill(
        self,
        resource_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/managed-resources/{resource_id}/recovery-drills",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def review_recovery_drill(
        self,
        resource_id: UUID,
        drill_id: UUID,
        payload: dict[str, Any],
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/managed-resources/{resource_id}/recovery-drills/{drill_id}:review",
            payload=payload,
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def create_diagnostic_source(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def test_diagnostic_source_connection(
        self,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources/test-connection",
            payload=payload,
            auth_context=auth_context,
        )

    async def list_diagnostic_sources(
        self,
        *,
        status: str | None,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            self._list_path(
                f"{self._CONFIG}/diagnostic-sources",
                status=status,
                cursor=cursor,
                limit=limit,
            ),
            auth_context=auth_context,
        )

    async def get_diagnostic_source(
        self, source_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/diagnostic-sources/{source_id}",
            auth_context=auth_context,
        )

    async def patch_diagnostic_source(
        self,
        source_id: UUID,
        payload: dict[str, Any],
        *,
        if_match: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            f"{self._CONFIG}/diagnostic-sources/{source_id}",
            payload=payload,
            if_match=if_match,
            auth_context=auth_context,
        )

    async def delete_diagnostic_source(
        self,
        source_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            f"{self._CONFIG}/diagnostic-sources/{source_id}",
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def command_diagnostic_source(
        self,
        source_id: UUID,
        command: str,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources/{source_id}/{command}",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def check_diagnostic_source_connectivity(
        self,
        source_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources/{source_id}/connectivity-checks",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def rotate_diagnostic_source_webhook_key(
        self,
        source_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources/{source_id}/webhook-key:rotate",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def list_source_bindings(
        self, target_id: UUID, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/targets/{target_id}/source-bindings",
            auth_context=auth_context,
        )

    async def list_source_target_bindings(
        self, source_id: UUID, *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/diagnostic-sources/{source_id}/target-bindings",
            auth_context=auth_context,
        )

    async def discover_source_instances(
        self,
        source_id: UUID,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources/{source_id}/instance-discoveries",
            payload=payload,
            auth_context=auth_context,
        )

    async def map_source_instances(
        self,
        source_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/diagnostic-sources/{source_id}/instance-mappings",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def create_source_binding(
        self,
        target_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/targets/{target_id}/source-bindings",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def patch_source_binding(
        self,
        target_id: UUID,
        binding_id: UUID,
        payload: dict[str, Any],
        *,
        if_match: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            (
                f"{self._CONFIG}/targets/{target_id}"
                f"/source-bindings/{binding_id}"
            ),
            payload=payload,
            if_match=if_match,
            auth_context=auth_context,
        )

    async def delete_source_binding(
        self,
        target_id: UUID,
        binding_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            (
                f"{self._CONFIG}/targets/{target_id}"
                f"/source-bindings/{binding_id}"
            ),
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def command_source_binding(
        self,
        target_id: UUID,
        binding_id: UUID,
        command: str,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            (
                f"{self._CONFIG}/targets/{target_id}"
                f"/source-bindings/{binding_id}/{command}"
            ),
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def create_policy(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/policies",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def list_policies(
        self,
        *,
        status: str | None,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            self._list_path(
                f"{self._CONFIG}/policies",
                status=status,
                cursor=cursor,
                limit=limit,
            ),
            auth_context=auth_context,
        )

    async def get_policy(
        self, policy_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/policies/{policy_id}",
            auth_context=auth_context,
        )

    async def command_policy(
        self,
        policy_id: UUID,
        command: str,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/policies/{policy_id}/{command}",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def get_inspection_check_catalog(
        self, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/inspection-check-catalog",
            auth_context=auth_context,
        )

    async def create_inspection_plan(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/inspection-plans",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def list_inspection_plans(
        self,
        *,
        status: str | None,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            self._list_path(
                f"{self._CONFIG}/inspection-plans",
                status=status,
                cursor=cursor,
                limit=limit,
            ),
            auth_context=auth_context,
        )

    async def get_inspection_plan(
        self, plan_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{self._CONFIG}/inspection-plans/{plan_id}",
            auth_context=auth_context,
        )

    async def patch_inspection_plan(
        self,
        plan_id: UUID,
        payload: dict[str, Any],
        *,
        if_match: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            f"{self._CONFIG}/inspection-plans/{plan_id}",
            payload=payload,
            if_match=if_match,
            auth_context=auth_context,
        )

    async def delete_inspection_plan(
        self,
        plan_id: UUID,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            f"{self._CONFIG}/inspection-plans/{plan_id}",
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def command_inspection_plan(
        self,
        plan_id: UUID,
        command: str,
        *,
        if_match: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{self._CONFIG}/inspection-plans/{plan_id}/{command}",
            payload={},
            if_match=if_match,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def create_run(
        self,
        command: CreateOpsRunCommand,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/runs",
            auth_context=auth_context,
            payload=command.model_dump(mode="json"),
            idempotency_key=command.idempotency_key,
        )

    async def intake_signal_event(
        self,
        envelope: SignalEventEnvelope,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/intake/signal-events",
            auth_context=auth_context,
            payload=envelope.model_dump(mode="json"),
        )

    async def get_run(
        self,
        run_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/runs/{run_id}",
            auth_context=auth_context,
        )


    async def list_sql_plan_materials(self, run_id: UUID, *, auth_context: AuthContext):
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/runs/{run_id}/sql-plan-materials", auth_context=auth_context)


    async def revoke_sql_plan_material(self, run_id: UUID, material_id: UUID, *, auth_context: AuthContext):
        return await self._json("DELETE", f"{INTERNAL_API_V1}/aiops/runs/{run_id}/sql-plan-materials/{material_id}", auth_context=auth_context)
    async def get_dashboard(
        self, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/dashboard",
            auth_context=auth_context,
        )

    async def list_runs(self, *, target_id: UUID | None, status: str | None,
                        cursor: str | None, limit: int,
                        auth_context: AuthContext) -> dict[str, Any]:
        query = {"limit": str(limit)}
        if target_id is not None:
            query["target_id"] = str(target_id)
        if status is not None:
            query["status"] = status
        if cursor is not None:
            query["cursor"] = cursor
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/runs?{urlencode(query)}",
                                auth_context=auth_context)

    async def list_situations(self, *, target_id: UUID | None,
                              agent_id: UUID | None, status: str | None,
                              severity: str | None, cursor: str | None,
                              limit: int, auth_context: AuthContext) -> dict[str, Any]:
        query = {"limit": str(limit)}
        for key, value in (("target_id", target_id), ("agent_id", agent_id),
                           ("status", status), ("severity", severity),
                           ("cursor", cursor)):
            if value is not None:
                query[key] = str(value)
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/situations?{urlencode(query)}",
                                auth_context=auth_context)

    async def get_situation(self, situation_id: UUID, *,
                            auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/situations/{situation_id}",
                                auth_context=auth_context)

    async def list_work_items(
        self, *, status: str | None, priority: str | None,
        agent_id: UUID | None, target_id: UUID | None,
        assignee_user_id: str | None,
        unassigned: bool, overdue: bool, cursor: str | None, limit: int,
        visibility: str = "SCOPE",
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = {
            "limit": str(limit),
            "unassigned": str(unassigned).lower(),
            "overdue": str(overdue).lower(),
            "visibility": visibility,
        }
        for key, value in (
            ("status", status), ("priority", priority),
            ("agent_id", agent_id),
            ("target_id", target_id), ("assignee_user_id", assignee_user_id),
            ("cursor", cursor),
        ):
            if value is not None:
                query[key] = str(value)
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/work-items?{urlencode(query)}",
            auth_context=auth_context,
        )

    async def get_work_item(
        self, work_item_id: UUID, *, visibility: str = "SCOPE",
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET", (
                f"{INTERNAL_API_V1}/aiops/work-items/{work_item_id}"
                f"?{urlencode({'visibility': visibility})}"
            ),
            auth_context=auth_context,
        )

    async def create_work_item(
        self, payload: dict[str, Any], *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/work-items",
            payload=payload, auth_context=auth_context,
        )

    async def assign_work_item(
        self, work_item_id: UUID, payload: dict[str, Any], *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            f"{INTERNAL_API_V1}/aiops/work-items/{work_item_id}/assignment",
            payload=payload, auth_context=auth_context,
        )

    async def transition_work_item(
        self, work_item_id: UUID, payload: dict[str, Any], *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/work-items/{work_item_id}/transitions",
            payload=payload, auth_context=auth_context,
        )

    async def work_item_action(self, work_item_id: UUID, action: str, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/work-items/{work_item_id}:{action}", payload=payload, auth_context=auth_context)

    async def list_responsibility_groups(self, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/responsibility-groups", auth_context=auth_context)

    async def create_responsibility_group(self, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("POST", f"{INTERNAL_API_V1}/aiops/responsibility-groups", payload=payload, auth_context=auth_context)

    async def get_responsibility_group(self, group_id: UUID, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("GET", f"{INTERNAL_API_V1}/aiops/responsibility-groups/{group_id}", auth_context=auth_context)

    async def patch_responsibility_group(self, group_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PATCH", f"{INTERNAL_API_V1}/aiops/responsibility-groups/{group_id}", payload=payload, auth_context=auth_context)

    async def put_responsibility_group_member(self, group_id: UUID, user_id: str, payload: dict[str, Any], *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("PUT", f"{INTERNAL_API_V1}/aiops/responsibility-groups/{group_id}/members/{user_id}", payload=payload, auth_context=auth_context)

    async def remove_responsibility_group_member(self, group_id: UUID, user_id: str, *, auth_context: AuthContext) -> dict[str, Any]:
        return await self._json("DELETE", f"{INTERNAL_API_V1}/aiops/responsibility-groups/{group_id}/members/{user_id}", auth_context=auth_context)

    async def route_run_to_work_items(
        self, payload: dict[str, Any], *, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/work-items:route-run",
            payload=payload, auth_context=auth_context,
        )

    async def get_run_result(
        self,
        run_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/runs/{run_id}/result",
            auth_context=auth_context,
        )

    async def list_proposals(self, *, target_id: UUID | None,
                             status: str | None, cursor: str | None,
                             limit: int, auth_context: AuthContext) -> dict[str, Any]:
        query = {"limit": str(limit)}
        if target_id is not None:
            query["target_id"] = str(target_id)
        if status is not None:
            query["status"] = status
        if cursor is not None:
            query["cursor"] = cursor
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/proposals?{urlencode(query)}",
            auth_context=auth_context,
        )

    async def get_report(
        self,
        report_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/reports/{report_id}",
            auth_context=auth_context,
        )

    async def generate_user_report(
        self,
        *,
        conversation_id: UUID | None,
        ops_run_id: UUID | None,
        template_ref: str,
        template_version_id: UUID | None,
        period_kind: str,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/reports:generate",
            payload={
                "conversation_id": (
                    str(conversation_id) if conversation_id is not None else None
                ),
                "ops_run_id": str(ops_run_id) if ops_run_id is not None else None,
                "template_ref": template_ref,
                "template_version_id": (
                    str(template_version_id)
                    if template_version_id is not None else None
                ),
                "period_kind": period_kind,
            },
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def get_report_presentation(
        self, report_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/reports/{report_id}/presentation",
            auth_context=auth_context,
        )

    async def edit_report(
        self,
        report_id: UUID,
        payload: dict[str, Any],
        *,
        expected_report_version: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "PATCH",
            f"{INTERNAL_API_V1}/aiops/reports/{report_id}",
            payload={
                **payload,
                "expected_report_version": expected_report_version,
            },
            auth_context=auth_context,
        )

    async def download_report_pdf(
        self, report_id: UUID, *, auth_context: AuthContext
    ) -> AIOpsBinaryResponse:
        return await self._bytes(
            "GET", f"{INTERNAL_API_V1}/aiops/reports/{report_id}/pdf",
            auth_context=auth_context,
        )

    async def list_reports(
        self,
        *,
        target_id: UUID | None,
        report_type: str | None,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
        category: str | None = None,
        template_ref: str | None = None,
    ) -> dict[str, Any]:
        query = {"limit": str(limit)}
        if target_id is not None:
            query["target_id"] = str(target_id)
        if report_type is not None:
            query["report_type"] = report_type
        if category is not None:
            query["category"] = category
        if template_ref is not None:
            query["template_ref"] = template_ref
        if cursor is not None:
            query["cursor"] = cursor
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/reports?"
                f"{urlencode(query)}"
            ),
            auth_context=auth_context,
        )

    async def create_workload_report(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/workload/reports/workload",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def create_workload_diff_report(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/workload/reports/workload-diff",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def create_activity_report(
        self,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/workload/reports/activity",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def import_postgresql_pgbadger_artifact(
        self,
        *,
        target_id: UUID,
        period_start: str,
        period_end: str,
        file_name: str,
        media_type: str,
        body: bytes,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = urlencode(
            {
                "target_id": str(target_id),
                "period_start": period_start,
                "period_end": period_end,
            }
        )
        return await self._upload(
            f"{INTERNAL_API_V1}/aiops/workload/postgresql/"
            f"pgbadger-artifacts?{query}",
            auth_context=auth_context,
            file_name=file_name,
            media_type=media_type,
            body=body,
            idempotency_key=idempotency_key,
        )

    async def download_report_artifact(
        self,
        artifact_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> AIOpsBinaryResponse:
        return await self._bytes(
            "GET",
            f"{INTERNAL_API_V1}/aiops/artifacts/{artifact_id}/content",
            auth_context=auth_context,
        )

    async def list_report_versions(
        self,
        report_id: UUID,
        *,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = {"limit": str(limit)}
        if cursor is not None:
            query["cursor"] = cursor
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/reports/{report_id}/versions?"
                f"{urlencode(query)}"
            ),
            auth_context=auth_context,
        )

    async def list_inspection_fires(
        self,
        *,
        plan_id: UUID | None,
        status: str | None,
        cursor: str | None,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = {"limit": str(limit)}
        if plan_id is not None:
            query["plan_id"] = str(plan_id)
        if status is not None:
            query["status"] = status
        if cursor is not None:
            query["cursor"] = cursor
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/inspection-fires?"
                f"{urlencode(query)}"
            ),
            auth_context=auth_context,
        )

    async def get_inspection_fire(
        self,
        fire_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/inspection-fires/{fire_id}",
            auth_context=auth_context,
        )

    async def list_run_events(
        self,
        run_id: UUID,
        *,
        after_sequence: int,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/runs/{run_id}/events"
                f"?after={after_sequence}&limit={limit}"
            ),
            auth_context=auth_context,
        )

    async def get_pending_input(
        self,
        run_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/runs/{run_id}/pending-input",
            auth_context=auth_context,
        )

    async def get_hitl_input(
        self,
        hitl_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/hitl/{hitl_id}",
            auth_context=auth_context,
        )

    async def respond_hitl(
        self,
        hitl_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/hitl/{hitl_id}/response",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def skip_hitl(
        self,
        hitl_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/hitl/{hitl_id}/skip",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def decide_diagnostic_query(
        self,
        hitl_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/hitl/{hitl_id}/decision",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def command(
        self,
        command: OpsCommand,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/runs/{command.ops_run_id}/commands",
            auth_context=auth_context,
            payload=command.model_dump(mode="json"),
            idempotency_key=command.idempotency_key,
        )

    async def effect_verification_request(self, proposal_id, *, operation="effect", payload=None, auth_context, control_target_id=None):
        if operation not in {"effect", "effect-plan", "effect-evaluation"}:
            raise ValueError("效果验证操作无效")
        suffix = f"?control_target_id={UUID(str(control_target_id))}" if control_target_id is not None else ""
        return await self._json(
            "GET" if operation == "effect" else "POST",
            f"{INTERNAL_API_V1}/aiops/proposals/{proposal_id}/{operation}{suffix}",
            payload=payload, auth_context=auth_context,
        )

    async def get_proposal(
        self,
        proposal_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/proposals/{proposal_id}",
            auth_context=auth_context,
        )

    async def reject_proposal(
        self,
        proposal_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/proposals/{proposal_id}/reject",
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def approve_proposal(
        self,
        proposal_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            (
                f"{INTERNAL_API_V1}/aiops/proposals/{proposal_id}"
                "/approve"
            ),
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )

    async def record_manual_result(
        self,
        proposal_id: UUID,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            (
                f"{INTERNAL_API_V1}/aiops/proposals/{proposal_id}"
                "/manual-result"
            ),
            payload=payload,
            idempotency_key=idempotency_key,
            auth_context=auth_context,
        )


    async def agent_boundary_resources(self, business_system_ids, *, auth_context: AuthContext):
        """读取业务系统内无秘密的 Target 配置摘要。"""
        query = "&".join(f"business_system_ids={UUID(str(item))}" for item in business_system_ids)
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/agents/boundary-resources?{query}",
            auth_context=auth_context,
        )

    async def list_private_agents(self, *, auth_context: AuthContext, target_id: UUID | None = None):
        path = f"{INTERNAL_API_V1}/aiops/agents"
        if target_id is not None:
            path = f"{path}?target_id={target_id}"
        return await self._json(
            "GET", path,
            auth_context=auth_context,
        )

    async def get_private_action_catalog(
        self, resource_id: UUID, *, auth_context: AuthContext
    ):
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/agents/action-catalog/{resource_id}",
            auth_context=auth_context,
        )

    async def get_private_agent(
        self, agent_id: UUID, *, auth_context: AuthContext
    ):
        return await self._json(
            "GET", f"{INTERNAL_API_V1}/aiops/agents/{agent_id}",
            auth_context=auth_context,
        )

    async def create_private_agent(
        self, payload: dict[str, Any], *, auth_context: AuthContext
    ):
        return await self._json(
            "POST", f"{INTERNAL_API_V1}/aiops/agents",
            payload=payload, auth_context=auth_context,
        )

    async def update_private_agent(
        self, agent_id: UUID, payload: dict[str, Any], *, auth_context: AuthContext
    ):
        return await self._json(
            "PATCH", f"{INTERNAL_API_V1}/aiops/agents/{agent_id}",
            payload=payload, auth_context=auth_context,
        )

    async def delete_private_agent(
        self,
        agent_id: UUID,
        *,
        expected_row_version: int,
        auth_context: AuthContext,
    ) -> None:
        await self._json(
            "DELETE",
            f"{INTERNAL_API_V1}/aiops/agents/{agent_id}",
            payload={"expected_row_version": expected_row_version},
            auth_context=auth_context,
        )

    async def list_model_references(
        self, *, model_id: UUID, auth_context: AuthContext
    ) -> list[dict[str, Any]]:
        payload = await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/agents/model-references/{model_id}",
            auth_context=auth_context,
        )
        return list(payload.get("references") or [])

    async def start_conversation(
        self, payload: dict[str, Any], *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/conversations",
            payload=payload,
            auth_context=auth_context,
        )

    async def list_conversation_starters(
        self,
        *,
        agent_id: UUID,
        context_hint: dict[str, Any] | None = None,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        query = {"agent_id": str(agent_id)}
        if context_hint is not None:
            query["context_hint"] = json.dumps(
                context_hint,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/conversation-starters?{urlencode(query)}",
            auth_context=auth_context,
        )

    async def upload_conversation_input(
        self,
        *,
        file_name: str,
        media_type: str,
        body,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._upload(
            f"{INTERNAL_API_V1}/aiops/conversations/uploads",
            auth_context=auth_context,
            file_name=file_name,
            media_type=media_type,
            body=body,
        )

    async def list_conversations(
        self,
        *,
        agent_id: UUID | None,
        limit: int,
        auth_context: AuthContext,
        situation_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[dict[str, Any]]:
        path = f"{INTERNAL_API_V1}/aiops/conversations?limit={limit}"
        if agent_id is not None:
            path += f"&agent_id={agent_id}"
        if situation_id is not None:
            path += f"&situation_id={situation_id}"
        if run_id is not None:
            path += f"&run_id={run_id}"
        return await self._json("GET", path, auth_context=auth_context)

    async def get_conversation(
        self, conversation_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}",
            auth_context=auth_context,
        )

    async def archive_conversation(
        self, conversation_id: UUID, *, auth_context: AuthContext
    ) -> dict[str, Any]:
        return await self._json(
            "DELETE",
            f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}",
            auth_context=auth_context,
        )

    async def create_conversation_turn(
        self,
        conversation_id: UUID,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}/turns",
            payload=payload,
            auth_context=auth_context,
        )

    async def list_conversation_turns(
        self,
        conversation_id: UUID,
        *,
        after_turn_no: int,
        limit: int,
        auth_context: AuthContext,
    ) -> list[dict[str, Any]]:
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}/turns"
                f"?after_turn_no={after_turn_no}&limit={limit}"
            ),
            auth_context=auth_context,
        )

    async def get_conversation_turn(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}"
            ),
            auth_context=auth_context,
        )

    async def respond_to_conversation_turn_clarification(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/clarification-responses"
            ),
            payload=payload,
            auth_context=auth_context,
        )

    async def download_conversation_input_image(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        item_no: int,
        *,
        auth_context: AuthContext,
    ) -> AIOpsBinaryResponse:
        return await self._bytes(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/inputs/{item_no}/content"
            ),
            auth_context=auth_context,
            accept="image/*",
        )

    async def download_conversation_artifact(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        artifact_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> AIOpsBinaryResponse:
        """下载会话本轮Run拥有的不可变Artifact。"""
        return await self._bytes(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/artifacts/{artifact_id}/content"
            ),
            auth_context=auth_context,
            accept="*/*",
        )

    async def download_implementation_runbook_pdf(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> AIOpsBinaryResponse:
        """下载会话内已固化的数据库实施操作文档 PDF。"""
        return await self._bytes(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/implementation-runbook.pdf"
            ),
            auth_context=auth_context,
            accept="application/pdf",
        )

    async def download_implementation_runbook_markdown(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> AIOpsBinaryResponse:
        """下载会话内已固化数据库实施操作文档的 Markdown 投影。"""
        return await self._bytes(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/implementation-runbook.md"
            ),
            auth_context=auth_context,
            accept="text/markdown",
        )

    async def download_implementation_runbook_zip(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> AIOpsBinaryResponse:
        """下载会话内已固化数据库实施脚本 ZIP。"""
        return await self._bytes(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/implementation-runbook.zip"
            ),
            auth_context=auth_context,
            accept="application/zip",
        )

    async def list_conversation_turn_events(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        after_sequence: int,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/events?after_sequence={after_sequence}"
                f"&limit={limit}"
            ),
            auth_context=auth_context,
        )

    async def cancel_conversation_turn(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/cancel"
            ),
            payload={},
            auth_context=auth_context,
        )

    async def confirm_conversation_target_fact(
        self,
        conversation_id: UUID,
        turn_id: UUID,
        payload: dict[str, Any],
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            (
                f"{INTERNAL_API_V1}/aiops/conversations/{conversation_id}"
                f"/turns/{turn_id}/target-facts:confirm"
            ),
            payload=payload,
            auth_context=auth_context,
        )

    async def inspection_template_request(
        self,
        method: str,
        suffix: str,
        *,
        auth_context: AuthContext,
        payload: dict[str, Any] | None = None,
    ):
        return await self._json(
            method,
            f"{INTERNAL_API_V1}/aiops/inspection-templates{suffix}",
            payload=payload,
            auth_context=auth_context,
        )

    async def session_report_template_request(
        self,
        method: str,
        suffix: str,
        *,
        auth_context: AuthContext,
        payload: dict[str, Any] | None = None,
    ):
        return await self._json(
            method,
            f"{INTERNAL_API_V1}/aiops/session-report-templates{suffix}",
            payload=payload,
            auth_context=auth_context,
        )

    async def list_report_layouts(
        self, *, auth_context: AuthContext,
    ):
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/report-layouts",
            auth_context=auth_context,
        )


class AIOpsDelegationClient(_BaseAIOpsClient):
    """Agent Runtime 只能使用的 Root Delegation Client。"""

    async def create_delegation(
        self,
        request: RootDelegationRequest,
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/delegations",
            auth_context=auth_context,
            payload=request.model_dump(mode="json"),
            idempotency_key=idempotency_key,
        )

    async def list_events(
        self,
        delegation_id: UUID,
        *,
        after_sequence: int,
        limit: int,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            (
                f"{INTERNAL_API_V1}/aiops/delegations/{delegation_id}/events"
                f"?after={after_sequence}&limit={limit}"
            ),
            auth_context=auth_context,
        )

    async def get_result(
        self,
        delegation_id: UUID,
        *,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "GET",
            f"{INTERNAL_API_V1}/aiops/delegations/{delegation_id}/result",
            auth_context=auth_context,
        )

    async def cancel(
        self,
        delegation_id: UUID,
        *,
        idempotency_key: str,
        auth_context: AuthContext,
    ) -> dict[str, Any]:
        return await self._json(
            "POST",
            f"{INTERNAL_API_V1}/aiops/delegations/{delegation_id}/cancel",
            auth_context=auth_context,
            payload={},
            idempotency_key=idempotency_key,
        )
