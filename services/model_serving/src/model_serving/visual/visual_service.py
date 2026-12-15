"""视觉嵌入服务 — 通过模型池管理 ColQwen2 等视觉模型。

模型配置从数据库 model 表读取（category=IMG_EMBEDDING），
服务级配置从 TOML [visual] 段读取。
"""

from typing import Callable
from loguru import logger
from .model_pool import VisualModelPool


class VisualService:
    """视觉嵌入服务 — 模型生命周期 + 推理"""

    def __init__(self):
        self._pool = VisualModelPool()
        self._initialized = False

    def bind_session_factory(self, session_factory: Callable) -> None:
        self._pool.set_session_factory(session_factory)

    async def initialize(self, *, keep_resident=False):
        """初始化视觉模型池和健康检查。"""
        if self._initialized:
            return

        self._pool.keep_resident = keep_resident
        await self._pool.initialize()
        self._initialized = True
        logger.success("[VisualService] initialized")

    async def warmup(self) -> None:
        """启动时串行预热启用的视觉模型，后续沿用模型池的版本校验与失效机制。"""
        await self._pool.warmup()

    async def shutdown(self):
        if self._initialized:
            await self._pool.shutdown()
            self._initialized = False
            logger.info("[VisualService] shutdown complete")

    async def invalidate_model(self, model_id: str) -> None:
        """配置变更后立即移除旧实例，不触发模型服务初始化。"""
        if self._initialized:
            await self._pool.unload_model(model_id)

    def is_model_loaded(self, model_id: str) -> bool:
        return self._pool.is_model_loaded(model_id)

    async def embed(self, model_id: str, image_base64: str) -> list[float]:
        """图片 → 视觉 embedding"""
        if not self._initialized:
            await self.initialize()

        model = await self._pool.load_model(model_id)
        return await model.embed(image_base64)

    async def represent(self, model_id, *, input_kind, direction, text=None, image_base64=None, expected_revision=None):
        """传递模型原生 token 矩阵及有效 mask。"""
        if not self._initialized:
            await self.initialize()
        model = await self._pool.load_model(model_id, expected_revision=expected_revision)
        if not hasattr(model, "represent"):
            raise ValueError("当前视觉模型未登记原生多向量能力")
        return await model.represent(input_kind=input_kind, direction=direction, text=text, image_base64=image_base64)
