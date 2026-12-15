"""模型服务只翻译上游明确的图像尺寸拒绝。"""

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from openai import AsyncOpenAI

from model_serving.vlm.model.openai_client import OpenAIVLM, OpenAIVLMConfig, VLMImageDimensionsUnsupported
from model_serving.vlm.vlm_service import VLMService
from platform_core.dictionary import VLMProvider

DIMENSION_MESSAGE = ("The image length and width do not meet the model restrictions. "
                     "[height:2 or width:963 must be larger than 10]")


@pytest.mark.parametrize("provider,code,message,expected", [
    (VLMProvider.API_QWEN, "invalid_parameter_error", DIMENSION_MESSAGE, VLMImageDimensionsUnsupported),
    (VLMProvider.API_QWEN, "invalid_parameter_error", "A different invalid parameter", RuntimeError),
    (VLMProvider.API_QWEN, "other_error", DIMENSION_MESSAGE, RuntimeError),
    (VLMProvider.CHATGPT, "invalid_parameter_error", DIMENSION_MESSAGE, RuntimeError),
])
def test_vlm_service_distinguishes_confirmed_dimension_rejection(provider, code, message, expected):
    def respond(request):
        return httpx.Response(400, json={"error": {"code": code, "message": message}}, request=request)

    async def run():
        model = OpenAIVLM(OpenAIVLMConfig(model_name="test-vlm", provider=provider, api_key="fixture"))
        service = VLMService()
        service.get_vlm_model = AsyncMock(return_value=model)
        async with AsyncOpenAI(api_key="fixture", base_url="https://example.invalid/v1", max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))) as client:
            model._openai_client = client
            model._is_initialized = True
            with pytest.raises(expected) as exc:
                await service.inference(uuid4(), [{"role": "user", "content": [{"type": "text", "text": "测试"}]}],
                                        expected_revision="a" * 64)
            assert type(exc.value) is expected
            assert service.get_vlm_model.await_args.kwargs["expected_revision"] == "a" * 64

    asyncio.run(run())


def test_vlm_request_budget_disables_hidden_retries_only_for_current_call():
    attempts = []

    def respond(request):
        attempts.append(request.extensions["timeout"])
        return httpx.Response(503, json={"error": {"message": "合成服务不可用"}}, request=request)

    async def run():
        model = OpenAIVLM(OpenAIVLMConfig(model_name="test-vlm", provider=VLMProvider.API_QWEN.value,
                                           api_key="fixture", timeout=600, max_retries=3))
        service = VLMService()
        service.get_vlm_model = AsyncMock(return_value=model)
        async with AsyncOpenAI(api_key="fixture", base_url="https://example.invalid/v1", max_retries=3,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))) as client:
            model._openai_client = client
            model._is_initialized = True
            with pytest.raises(RuntimeError):
                await service.inference(uuid4(), [{"role": "user", "content": [{"type": "text", "text": "核验"}]}],
                                        stream=True, timeout=20)
            assert len(attempts) == 1
            assert attempts[0]["read"] == 20
            assert client.max_retries == 3

    asyncio.run(run())


def test_verification_copy_preserves_aspect_ratio_and_original_data():
    import base64
    from io import BytesIO
    from random import Random
    from PIL import Image
    from model_serving.vlm.verification import verification_messages

    size = (1000, 563)
    source = Image.frombytes("RGB", size, Random(42).randbytes(1000 * 563 * 3))
    png = BytesIO()
    source.save(png, "PNG")
    original_url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
    part = {"type": "image_url", "image_url": {"url": original_url}}
    messages = [{"role": "user", "content": [{"type": "text", "text": "[D1]"}, part]}]
    result = verification_messages(messages)
    from unittest.mock import patch
    with patch("PIL.Image.open", side_effect=AssertionError("命中副本缓存后不应重复解码")):
        assert verification_messages(messages) == result
    assert result[0]["content"][0] == messages[0]["content"][0]
    assert messages[0]["content"][1]["image_url"]["url"] == original_url
    url = result[0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,") and len(url) < len(original_url)
    with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        assert 384 <= image.width < size[0]
        assert abs(image.height - image.width * size[1] / size[0]) <= 1
        assert len(base64.b64decode(url.split(",", 1)[1])) <= 48 * 1024
