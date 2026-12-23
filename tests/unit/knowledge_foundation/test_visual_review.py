"""合成裁剪、同图多来源和不可信视觉响应的端到端合同测试。"""

import asyncio
import base64
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "knowledge_algorithms"))
from knowledge_algorithm_fixtures import CharacterTokenizer, FakeBackend, FakeModel, retrieval_profile, spec
from knowledge_algorithms.contracts.content import ContentKind
from knowledge_algorithms.contracts.query import QueryInput, QueryMode
from knowledge_algorithms.contracts.retrieval import ChannelSpec
from knowledge_algorithms.contracts.runtime import KnowledgeCompositionArtifact
from knowledge_algorithms.contracts.wire import encode
from knowledge_algorithms.retrieval.engine import RetrievalEngine
from knowledge_algorithms.retrieval.selection import PayloadCost
from knowledge_retrieval_app.adapters.knowledge_backend import PublishedKnowledgeBackend
from agent_runtime.adapters.knowledge_model import KnowledgeEvidenceModelGateway
from agent_runtime.application.knowledge_delivery import KnowledgeEvidenceComposer, QuestionImage
from agent_runtime.application.knowledge_image_query import plan_with_image_text, with_image_text
from agent_runtime.application.knowledge_presentation import public_composition


def png(image):
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


class VisualReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        backend = FakeBackend(owner="knowledge_retrieval")
        backend.diversify_images = True
        backend.distinct_images_first = PublishedKnowledgeBackend.distinct_images_first.__get__(backend)
        self.raw = {}
        for index in (0, 0, 1, 2, 3, 4, 5):
            image = Image.new("RGB", (96, 64), "white")
            ImageDraw.Draw(image).rectangle((12 + index, 10, 52, 40), outline="navy", width=2)
            raw = png(image)
            key = backend.add(str(len(self.raw)), ContentKind.FIGURE, cost=len(raw))
            self.raw[key] = raw
            backend.items[key] = replace(backend.items[key], content_hash=sha256(raw).hexdigest())
        self.keys = list(self.raw)
        self.crop = png(image.crop((8, 8, 60, 48)))
        self.backend = backend
        self.revoked = set()
        self.sent = []
        self.failure = None
        self.recorder = SimpleNamespace(record=AsyncMock())

    async def compose(self, *, uploaded=True, exact=False):
        backend = self.backend
        direction = "IMAGE_TO_IMAGE" if uploaded else "TEXT_TO_IMAGE"
        visual = ChannelSpec("pixels", "pixels", "DENSE", direction, 1., 10, 1., False,
                             spec("DENSE", "IMAGE", direction))
        backend.rows = {"pixels": tuple((key, 10. - n) for n, key in enumerate(self.keys))}
        query = QueryInput(QueryMode.RELEVANCE, 1, ("FIGURE",), text=None if uploaded else "图形",
                           image_handles=("user",) if uploaded else ())
        evidence = await RetrievalEngine(backend, FakeModel()).retrieve(query, backend.scope,
            retrieval_profile(channels=(visual,)), primary_relations_only=True, independent_modalities=True)
        self.assertEqual(len(evidence.primary_hits), 1)
        self.assertEqual([g.anchor_key for g in evidence.groups], self.keys[:1] + self.keys[2:] + self.keys[1:2])

        async def content(key, *, max_bytes):
            yield self.raw[key]

        async def revalidate(keys):
            return tuple(k for k in keys if k not in self.revoked)

        async def infer(*args, payload, **kwargs):
            urls = [p["image_url"]["url"] for p in payload["messages"][-1]["content"] if p["type"] == "image_url"]
            images = [base64.b64decode(url.split(",")[1]) for url in urls]
            self.sent.append(images)
            if payload["verification_copy"] and payload["timeout"] <= 6:
                if self.failure == "timeout":
                    await asyncio.Event().wait()
                candidates = images[int(uploaded):]
                match = next((i for i, data in enumerate(candidates, 1)
                              if png(Image.open(BytesIO(data)).crop((8, 8, 60, 48))) == self.crop), None)
                body = json.dumps({"confidence": "HIGH" if match else "LOW", "match": match})
                if self.failure == "forged":
                    body = '{"confidence":"HIGH","match":999}'
            else:
                body = "示意图 [D1]"
            return {"choices": [{"message": {"content": body}}]}

        gateway = KnowledgeEvidenceModelGateway(client=SimpleNamespace(json=infer), auth_context=None,
            model_snapshot_ref="frozen", model_payload={"model_id": "test", "max_tokens": 1024},
            system_prompt="合成测试", supports_images=True)
        composer = KnowledgeEvidenceComposer(tokenizer=CharacterTokenizer(), image_cost=lambda *_: 8,
            model_gateway=gateway, artifact_recorder=self.recorder, max_payload_bytes=100000,
            max_materialized_items=20, max_cover_states=1000, estimate_tokens=lambda item: 8)
        image = QuestionImage("image/png", self.raw[self.keys[-1]] if exact else self.crop)
        result = await composer.compose(run_ref="test", turn_ref="turn", model_snapshot_ref="frozen",
            evidence_set=evidence, content_port=SimpleNamespace(owner="knowledge_retrieval", content=content,
            revalidate=revalidate), question="查找对应原图", budget=PayloadCost(40, 5, 100000),
            question_images=(image,) if uploaded else (), image_results_only=not uploaded)
        composition = KnowledgeCompositionArtifact("receipt", evidence, result.delivery, result.answer,
            result.labels, result.excluded, result.selection, image_results_only=not uploaded)
        self.public = public_composition(encode(composition))
        return result

    async def test_visual_head_survives_dominant_text_channels(self):
        backend = self.backend
        pixels = ChannelSpec("pixels", "pixels", "DENSE", "IMAGE_TO_IMAGE", 1., 10, 1., False,
                             spec("DENSE", "IMAGE", "IMAGE_TO_IMAGE"))
        lexical = ChannelSpec("words", "words", "LEXICAL", "TEXT_TO_TEXT", 50., 10, 1., True)
        backend.rows = {"pixels": ((self.keys[-1], 1.),),
                        "words": tuple((key, 10. - n) for n, key in enumerate(self.keys[:-1]))}
        query = QueryInput(QueryMode.RELEVANCE, 2, ("FIGURE",), text="线索", image_handles=("user",))
        result = await RetrievalEngine(backend, FakeModel()).retrieve(query, backend.scope,
            retrieval_profile(channels=(pixels, lexical), candidate_budget=2, max_primary_count=2),
            independent_modalities=True)
        self.assertEqual([hit.evidence_key for hit in result.primary_hits], [self.keys[0], self.keys[-1]])
        self.assertIn("channel_heads", [stage.stage for stage in result.trace])

    async def test_small_image_budget_carries_over_unreviewed_candidates(self):
        with patch("agent_runtime.application.knowledge_visual_review.REVIEW_BATCH", 6):
            result = await self.compose()
        self.assertEqual(result.answer.references[0].evidence_key, self.keys[-1])
        self.assertEqual([len(batch) for batch in self.sent], [5, 3, 5])

    async def test_cropped_query_expands_and_cites_original_not_duplicate(self):
        result = await self.compose()
        self.assertEqual([len(batch) for batch in self.sent], [5, 3, 5])
        self.assertEqual(self.sent[0][0], self.crop)
        self.assertEqual(len(set(self.sent[0][1:] + self.sent[1][1:])), 6)
        self.assertEqual(result.answer.references[0].evidence_key, self.keys[-1])
        self.assertEqual(self.public["primary_hits"], [{"rank": 1, "key": self.keys[-1].stable_key}])

    async def test_text_verification_can_select_beyond_requested_count(self):
        result = await self.compose(uploaded=False)
        self.assertEqual(result.answer.references[0].evidence_key, self.keys[-1])
        self.assertEqual(len(self.sent[-1]), 1)
        self.assertEqual(self.public["verified_image_keys"], [self.keys[-1].stable_key])
        self.assertEqual(len(self.public["primary_hits"]), 1)

    async def test_exact_input_bypasses_review(self):
        result = await self.compose(exact=True)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(result.answer.references[0].evidence_key, self.keys[-1])

    async def test_timeout_preserves_initial_ranking_and_records_unknown(self):
        self.failure = "timeout"
        with patch("agent_runtime.application.knowledge_visual_review.REVIEW_CALL_SECONDS", .02):
            result = await self.compose()
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(result.answer.references[0].evidence_key, self.keys[0])
        self.assertEqual(self.recorder.record.await_args_list[1].args[-1].status, "UNKNOWN_DELIVERY")

    async def test_forged_number_and_revocation_never_introduce_a_source(self):
        self.failure = "forged"
        self.revoked.add(self.keys[-1])
        result = await self.compose()
        self.assertEqual(result.answer.references[0].evidence_key, self.keys[0])
        self.assertFalse(any(self.raw[self.keys[-1]] in batch for batch in self.sent))

    async def test_ocr_and_planning_overlap_and_preserve_short_labels(self):
        ready = asyncio.Event()
        async def plan():
            await ready.wait()
            return QueryInput(QueryMode.RELEVANCE, 1, ("FIGURE",), image_handles=("user",))
        async def read():
            ready.set()
            return ("T7\nY3\nT7",)
        async with asyncio.timeout(1):
            query, texts = await plan_with_image_text(plan(), read())
        query = with_image_text(query, texts)
        self.assertEqual(query.text, "T7\nY3")
        self.assertIsNone(query.image_text_phrases)
        self.assertEqual(query.image_handles, ("user",))
