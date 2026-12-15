"""验证 OCI Gemini 的目录、凭据约束和图文请求。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from openai import AsyncOpenAI

from model_serving.common.provider_catalog import list_provider_options, validate_provider_config
from model_serving.vlm.model_factory import create_vlm_model
from model_serving.vlm.model_pool import VLMModelPool
from platform_core.dictionary import VLMProvider


PROVIDER = VLMProvider.OCI_GEMINI.value
BASE = "https://inference.generativeai.us-ashburn-1.oci.oraclecloud.com/20231130/actions/v1"
MODEL = "google.gemini-2.5-flash-lite"
DEFAULTS = SimpleNamespace(timeout=60, max_tokens=1024)


def material(**changes):
    return {
        "category": 5, "provider": PROVIDER, "provider_model_name": MODEL,
        "api_endpoint": BASE, "api_key": "test-key",
        "model_params": {"max_tokens": 4096, "max_retries": 0}, **changes,
    }


def test_catalog_requires_oci_key_and_rejects_other_endpoints():
    validate = validate_provider_config
    option, = [item for item in list_provider_options(category=5) if item.provider == PROVIDER]
    assert option.secret_fields == ("api_key",)
    with pytest.raises(ValueError):
        validate(material(api_key=None))
    validate(material())
    validate(material(api_endpoint=BASE.replace("/20231130/actions", "/openai")))
    for endpoint in (BASE.replace("https:", "http:"), BASE + "?x=y", "https://example.org/v1"):
        with pytest.raises(ValueError):
            validate(material(api_endpoint=endpoint))
        with pytest.raises(ValueError):
            VLMModelPool()._build_config("id", PROVIDER, material(api_endpoint=endpoint), DEFAULTS)
    with pytest.raises(ValueError):
        VLMModelPool()._build_config("id", PROVIDER, material(api_key=None), DEFAULTS)


@pytest.mark.parametrize("stream", [True, False])
def test_gemini_uses_oci_vision_chat_with_model_budget(stream):
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "读取图中文字"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]

    def respond(request):
        assert str(request.url) == BASE + "/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == MODEL and body["messages"] == messages
        assert body["stream"] is stream and body["max_tokens"] == 4096
        assert request.extensions["timeout"]["read"] == 20
        part = {"role": "assistant", "content": "OK"}
        data = {"id": "test", "created": 1, "model": MODEL, "choices": [
            {"index": 0, "delta" if stream else "message": part, "finish_reason": "stop"},
        ]}
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=data)

    async def run():
        config = VLMModelPool()._build_config("id", PROVIDER, material(), DEFAULTS)
        model = create_vlm_model(config)
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as http:
            with patch("model_serving.vlm.model.openai_client.AsyncOpenAI",
                       side_effect=lambda **kw: AsyncOpenAI(http_client=http, **kw)):
                await model.startup()
            try:
                result = await model.inference(messages, stream=stream, timeout=20)
                if stream:
                    assert [chunk.choices[0].delta.content async for chunk in result] == ["OK"]
                else:
                    assert result.choices[0].message.content == "OK"
            finally:
                await model.shutdown()

    asyncio.run(run())
