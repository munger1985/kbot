"""由代码控制的模型 Provider 目录与参数校验。"""

from dataclasses import dataclass
from typing import Any

from platform_core.contracts import ModelProviderOption
from platform_core.dictionary import ModelCategory, VLMProvider

from model_serving.common.oci_auth import (
    oci_gemini_api_base,
    oci_openai_api_base,
    oci_sdk_service_endpoint,
    validated_oci_config,
)


@dataclass(frozen=True, slots=True)
class _ProviderSchema:
    required_fields: tuple[str, ...]
    allowed_model_params: tuple[str, ...]
    supports_tool_calling: bool = False
    max_context_tokens: int | None = None
    secret_fields: tuple[str, ...] = ("api_key",)


_COMMON_REMOTE = ("timeout", "max_retries")
_LLM_PARAMS = (
    "temperature", "max_tokens", "top_p", "frequency_penalty",
    "presence_penalty", "timeout", "compartment_id", "config_file", "oci_auth",
)
_EMBEDDING_PARAMS = (
    "model_revision", "processor_revision", "input_template",
    "embedding_dimension", "model_path", "device", "max_tokens", "timeout",
    "compartment_id", "config_file", "oci_auth", "batch_size", "normalize",
)
_VLM_PARAMS = ("max_tokens", "temperature", *_COMMON_REMOTE)
_VISUAL_PARAMS = (
    "model_path", "device", "dimension", "model_revision", "processor_revision",
    "input_template", "retrieval_directions", "max_representation_elements", *_COMMON_REMOTE,
)
_OCR_LOCAL_PARAMS = (
    "model_path", "languages", "device", "num_threads", "timeout_seconds",
)
_OCR_RAPIDOCR_PARAMS = (
    *_OCR_LOCAL_PARAMS, "config_path", "rapidocr_params",
)
_OCR_EASYOCR_PARAMS = (*_OCR_LOCAL_PARAMS, "download_enabled")
_OCR_TESSERACT_PARAMS = (*_OCR_LOCAL_PARAMS, "executable")
_OCR_DEEPSEEK_PARAMS = (
    "prompt", "max_tokens", "temperature", "timeout_seconds",
)
_IMAGE_PARAMS = (
    "timeout", "max_retries", "compartment_id", "config_file", "oci_auth",
    "project",
)

PROVIDER_SCHEMAS: dict[tuple[int, str], _ProviderSchema] = {
    **{
        (ModelCategory.LLM.value, provider): _ProviderSchema(
            ("api_endpoint", "api_key"), _LLM_PARAMS,
            supports_tool_calling=True, max_context_tokens=131072,
        )
        for provider in ("local_deepseek", "api_deepseek", "api_qwen", "chatgpt")
    },
    (ModelCategory.LLM.value, "oci"): _ProviderSchema(
        ("api_endpoint", "model_params.compartment_id"),
        (*_LLM_PARAMS, "project"),
        supports_tool_calling=True, max_context_tokens=131072,
        secret_fields=("api_key", "model_params.config_file", "model_params.oci_auth"),
    ),
    (ModelCategory.TXT_EMBEDDING.value, "local_bge"): _ProviderSchema(
        ("model_params.model_path", "model_params.embedding_dimension"),
        _EMBEDDING_PARAMS,
    ),
    (ModelCategory.TXT_EMBEDDING.value, "local_qwen"): _ProviderSchema(
        ("model_params.model_path", "model_params.embedding_dimension"),
        _EMBEDDING_PARAMS,
    ),
    **{
        (ModelCategory.TXT_EMBEDDING.value, provider): _ProviderSchema(
            ("api_endpoint", "api_key", "model_params.embedding_dimension"),
            _EMBEDDING_PARAMS,
        )
        for provider in ("api_qwen", "chatgpt")
    },
    (ModelCategory.TXT_EMBEDDING.value, "oci"): _ProviderSchema(
        (
            "api_endpoint", "model_params.compartment_id",
            "model_params.embedding_dimension",
        ),
        _EMBEDDING_PARAMS,
        secret_fields=("model_params.config_file", "model_params.oci_auth"),
    ),
    (ModelCategory.IMG_EMBEDDING.value, "local_qwen"): _ProviderSchema(
        ("model_params.model_path",), _VISUAL_PARAMS,
    ),
    **{
        (ModelCategory.VLM.value, provider): _ProviderSchema(
            ("api_endpoint", "api_key"), _VLM_PARAMS,
            max_context_tokens=32768,
        )
        for provider in ("api_qwen", "chatgpt")
    },
    (ModelCategory.VLM.value, VLMProvider.OCI_GEMINI.value): _ProviderSchema(
        ("api_endpoint", "api_key"), _VLM_PARAMS,
    ),
    (ModelCategory.OCR.value, "local_rapidocr"): _ProviderSchema(
        ("model_params.model_path",), _OCR_RAPIDOCR_PARAMS,
        secret_fields=(),
    ),
    (ModelCategory.OCR.value, "local_easyocr"): _ProviderSchema(
        ("model_params.model_path",), _OCR_EASYOCR_PARAMS,
        secret_fields=(),
    ),
    (ModelCategory.OCR.value, "local_tesseract"): _ProviderSchema(
        (), _OCR_TESSERACT_PARAMS, secret_fields=(),
    ),
    (ModelCategory.OCR.value, "api_deepseek_ocr"): _ProviderSchema(
        ("api_endpoint", "api_key"), _OCR_DEEPSEEK_PARAMS,
    ),
    (ModelCategory.IMAGE_GENERATION.value, "api_oci_image"): _ProviderSchema(
        (
            "api_endpoint", "model_params.compartment_id",
            "model_params.project",
        ),
        _IMAGE_PARAMS,
        secret_fields=(
            "api_key", "model_params.config_file", "model_params.oci_auth",
        ),
    ),
}


def list_provider_options(*, category: int) -> list[ModelProviderOption]:
    """列出一个模型类别可以使用的 Provider，不返回任何凭据值。"""
    return [
        ModelProviderOption(
            category=provider_category,
            provider=provider,
            required_fields=schema.required_fields,
            secret_fields=schema.secret_fields,
            allowed_model_params=schema.allowed_model_params,
            supports_tool_calling=schema.supports_tool_calling,
            max_context_tokens=schema.max_context_tokens,
        )
        for (provider_category, provider), schema in sorted(PROVIDER_SCHEMAS.items())
        if provider_category == category
    ]


def validate_provider_config(values: dict[str, Any]) -> None:
    """按类别和 Provider 拒绝未知参数并校验必要字段。"""
    category = int(values.get("category") or 0)
    provider = str(values.get("provider") or "").strip().lower()
    schema = PROVIDER_SCHEMAS.get((category, provider))
    if schema is None:
        raise ValueError(f"模型类别 {category} 不支持 Provider：{provider}")
    params = values.get("model_params") or {}
    if not isinstance(params, dict):
        raise ValueError("model_params 必须是对象")
    unknown = sorted(set(params) - set(schema.allowed_model_params))
    if unknown:
        raise ValueError(f"model_params 包含未知参数：{unknown}")
    missing: list[str] = []
    for path in schema.required_fields:
        if (
            values.get("api_key")
            and (category, provider) in {(ModelCategory.LLM, "oci"), (ModelCategory.IMAGE_GENERATION, "api_oci_image")}
            and path in {"model_params.compartment_id", "model_params.project"}
        ):
            continue
        if path.startswith("model_params."):
            value = params.get(path.removeprefix("model_params."))
        else:
            value = values.get(path)
        if value is None or value == "":
            missing.append(path)
    if missing:
        raise ValueError(f"Provider 配置缺少必要字段：{missing}")
    if provider == VLMProvider.OCI_GEMINI.value:
        oci_gemini_api_base(values.get("api_endpoint"))
        return
    if (category, provider) in {
        (ModelCategory.LLM, "oci"), (ModelCategory.IMAGE_GENERATION, "api_oci_image"),
    } and values.get("api_key"):
        oci_openai_api_base(values.get("api_endpoint"))
    elif provider in {"oci", "api_oci_image"}:
        oci_sdk_service_endpoint(values.get("api_endpoint"))
        auth = params.get("oci_auth")
        if auth is None:
            auth = params.get("config_file")
        if auth is None:
            raise ValueError("OCI 认证必须上传 config 文件或填写完整认证参数")
        validated_oci_config(auth)


def merge_model_params_preserving_secrets(
    *,
    category: int,
    provider: str,
    current: dict[str, Any],
    updated: dict[str, Any],
) -> dict[str, Any]:
    """PATCH 未提交 Secret 时保留当前值，显式提交时才轮换。"""
    schema = PROVIDER_SCHEMAS.get((int(category), provider.strip().lower()))
    if schema is None:
        return dict(updated)
    merged = dict(updated)
    for path in schema.secret_fields:
        prefix = "model_params."
        if not path.startswith(prefix):
            continue
        key = path.removeprefix(prefix)
        if key not in merged and key in current:
            merged[key] = current[key]
    if "oci_auth" in updated:
        merged.pop("config_file", None)
    elif "config_file" in updated:
        merged.pop("oci_auth", None)
    return merged
