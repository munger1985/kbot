"""新增基础能力的受控测试；没有真实文档、模型或开发数据库访问。"""

import asyncio
from contextlib import aclosing, asynccontextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(path) for path in ROOT.glob("packages/*/src")] + [str(path) for path in ROOT.glob("services/*/src")]
sys.path[:0] = [str(ROOT / "tests/unit/knowledge_algorithms")]
from knowledge_algorithm_fixtures import (FakeBackend, FakeModel, CharacterTokenizer, allowed, node, parse_profile,
    provenance, retrieval_profile, run_for, spec, source)
from knowledge_algorithms.contracts.content import ContentKind
from knowledge_algorithms.contracts.errors import AlgorithmError, ErrorCode
from knowledge_algorithms.contracts.identity import AppBackendBinding, SourceSpan, fingerprint
from knowledge_algorithms.contracts.query import QueryInput, QueryMode
from knowledge_algorithms.contracts.retrieval import ChannelSpec, ChannelRequest
from knowledge_algorithms.contracts.runtime import AppRetrievalArtifact, CitationLabelMap, RetrievalEvidenceArtifact
from knowledge_algorithms.contracts.wire import encode
from knowledge_algorithms.parsing.engine import ParseEngine
from knowledge_algorithms.ports.text_scan import (AuthorizedTextSource, TextScanRequest, lexical_family_order)
from knowledge_algorithms.projections.contracts import SearchUnit, ProjectedUnit, Representation, UnitSource
from knowledge_algorithms.references.citations import CitationTarget, canonical_identifier, resolve_citations, citation_edges
from knowledge_algorithms.references.relations import RelationType, ResolvedRelation, direct_figure_manifest
from knowledge_algorithms.retrieval.engine import RetrievalEngine
from knowledge_algorithms.retrieval.exact import IndexedUnit, ExactIndex, is_orphan_letter, lexical_tokens
from knowledge_algorithms.retrieval.fusion import ChannelShard, NativeHit
from knowledge_algorithms.retrieval.maxsim import TokenMatrix
from knowledge_algorithms.retrieval.selection import PayloadCost
from agent_runtime.application.knowledge_delivery import KnowledgeEvidenceComposer, ModelEvidenceReply, EvidenceDeliveryError, QuestionImage
from agent_runtime.adapters.knowledge_model import KnowledgeEvidenceModelGateway
from agent_runtime.application.knowledge_query import plan_knowledge_query
from agent_runtime.specialists.response_composer.app_knowledge_skill import AppKnowledgeComposerSkill
from agent_runtime.specialists.response_composer.skill import ResponseComposerSkill
from knowledge_core.adapters.document_parsing import WorkerArtifactWriter, NativeImageAdapter


def unit(name, text, representations=()):
    original = node(name, text)
    value = allowed(original)
    key = replace(original.key, projection_ref="projection-1")
    return IndexedUnit(ProjectedUnit(SearchUnit(key, original.key, key.object_key, original.kind,
        value.text, "", value.sources, value.locators, value.provenance, "view", "hash", None),
        representations), (("created_at", name),))


class ExactAndCitationTests(unittest.TestCase):
    def index(self, units):
        return ExactIndex(units, max_units=100, max_text_chars=10000, max_vector_elements=10000)

    def test_unicode_and_cjk_terms(self):
        self.assertIn("图像", lexical_tokens("ＡＩ 图像"))
        self.assertIn("ai", lexical_tokens("ＡＩ 图像"))

    def test_lexical_global_order_independent_of_input_order(self):
        units = [unit("a", "数据库连接"), unit("b", "图像检索 图像检索")]
        request = ChannelRequest(QueryInput(QueryMode.RELEVANCE, 2, ("TEXT",), text="图像检索"),
                                 retrieval_profile().channels[0], None, None)
        a, b = self.index(units), self.index(list(reversed(units)))
        self.assertEqual(a.statistics_ref, b.statistics_ref)
        self.assertEqual(a.search(request), b.search(request))
        self.assertEqual(a.search(request)[0].key, units[1].key)

    def test_explicit_budget_never_truncates_corpus(self):
        with self.assertRaises(AlgorithmError):
            ExactIndex([unit("a", "x"), unit("b", "y")], max_units=1,
                       max_text_chars=100, max_vector_elements=100)

    def test_literal_screenshot_passage_wins_over_related_terms_and_keeps_number_ranges(self):
        source = unit("page-10", "理赔人员在 １０–１５ 个工作日完成理赔。")
        wrong = unit("page-8", "理赔人员在1015个工作日完成理赔。理赔申请书和材料清单。")
        query = QueryInput(QueryMode.RELEVANCE, 2, ("TEXT",),
            text="材料清单 理赔申请书 10-15 个工作日完成理赔",
            image_handles=("current",), image_text_phrases=("10-15 个工作日完成理赔",))
        channel = retrieval_profile().channels[0]
        hits = self.index((wrong, source)).search(ChannelRequest(query, channel, None, None))
        self.assertEqual([(h.key, h.literal_matches) for h in hits], [(source.key, 1), (wrong.key, 0)])

    def test_isolated_letter_is_only_a_result_if_the_query_requests_the_letter(self):
        standalone = unit("fragment", "（Ａ）")
        real = unit("paragraph", "A 元素的荧光光谱法")
        query = QueryInput(QueryMode.RELEVANCE, 5, ("TEXT",), text="荧光光谱法")
        self.assertTrue(is_orphan_letter(standalone, query))
        self.assertFalse(is_orphan_letter(real, query))
        self.assertFalse(is_orphan_letter(standalone, replace(query, text="等级 A")))
        self.assertTrue(is_orphan_letter(standalone, replace(query, text="Alpha")))

    def test_native_multivector_mask_not_mean_pooled(self):
        specification = spec("MULTIVECTOR")
        a = unit("a", "a", (Representation(specification.space_id, matrix=TokenMatrix(specification.space_id,
            ((1., 0.), (-100., 0.)), (True, False))),))
        b = unit("b", "b", (Representation(specification.space_id, matrix=TokenMatrix(specification.space_id,
            ((0., 1.),), (True,))),))
        channel = ChannelSpec("multi", "multi", "MULTIVECTOR", "TEXT_TO_TEXT", 1., 10, 1., True, specification)
        representation = Representation(specification.space_id, matrix=TokenMatrix(specification.space_id,
            ((1., 0.),), (True,)))
        request = ChannelRequest(QueryInput(QueryMode.RELEVANCE, 2, ("TEXT",), text="x"), channel, representation, None)
        hits = self.index([a, b]).search(request)
        self.assertEqual(hits[0].key, a.key)
        self.assertEqual(hits[0].score, 1.)

    def test_cross_document_exact_doi_and_reverse(self):
        a = node("a").key
        b = replace(node("b").key, document_version_ref="other-version", parse_run_ref="other-parse")
        resolved = resolve_citations("参考 doi:10.1234/ABC。", a,
            (CitationTarget(b, ("https://doi.org/10.1234/abc",)),), policy_revision="v1")
        self.assertEqual(resolved[0].status, "RESOLVED")
        edge = citation_edges(resolved)[0]
        self.assertEqual(edge.relation_type, RelationType.CITES_DOCUMENT)
        self.assertIn(b, direct_figure_manifest(a, anchor_kind="TEXT", relations=(edge,),
                                               relation_pages_exhausted=True).linked_keys)
        self.assertIn(a, direct_figure_manifest(b, anchor_kind="TEXT", relations=(edge,),
                                               relation_pages_exhausted=True).linked_keys)

    def test_ambiguous_and_missing_citation_never_guessed(self):
        a = node("a").key
        b = replace(a, document_version_ref="b")
        c = replace(a, document_version_ref="c")
        targets = (CitationTarget(b, ("doi:10.1234/x",)), CitationTarget(c, ("doi:10.1234/x",)))
        values = resolve_citations("doi:10.1234/x doi:10.1234/y", a, targets, policy_revision="v1")
        self.assertEqual([value.status for value in values], ["AMBIGUOUS", "UNRESOLVED"])
        self.assertFalse(citation_edges(values))

    def test_cross_app_and_regular_cross_version_relation_rejected(self):
        a = node("a").key
        b = replace(a, owner_binding_ref="foreign")
        with self.assertRaises(AlgorithmError):
            resolve_citations("doi:10.1234/x", a, (CitationTarget(b, ("doi:10.1234/x",)),), policy_revision="v1")
        with self.assertRaises(AlgorithmError):
            ResolvedRelation("edge", RelationType.CAPTION_OF, a, replace(a, document_version_ref="other"), "bad")

    def test_urn_keeps_explicit_case_and_unknown_scheme_rejected(self):
        self.assertEqual(canonical_identifier("urn:example:Asset"), "urn:example:Asset")
        with self.assertRaises(ValueError):
            canonical_identifier("https://arbitrary.example/title")


class ImageParserTests(unittest.IsolatedAsyncioTestCase):
    async def test_image_bytes_and_artifact_are_committed_to_exact_object(self):
        from PIL import Image
        data = BytesIO()
        Image.new("RGB", (3, 2), "red").save(data, "PNG")
        raw = data.getvalue()
        reader = source("x", owner="knowledge_retrieval")
        reader.descriptor = replace(reader.descriptor, mime_type="image/png", byte_count=len(raw),
                                    sha256=sha256(raw).hexdigest())
        async def chunks():
            yield raw
        reader.chunks = chunks
        profile = parse_profile()
        with tempfile.TemporaryDirectory() as temporary:
            writer = WorkerArtifactWriter(temporary, expires_at=2000000000, max_bytes=10000, max_total_bytes=20000)
            def artifacts(kind, payload):
                return tuple(writer.artifacts[item["local_key"]] for item in payload.get("objects", ())
                             if item.get("local_key") in writer.artifacts)
            engine = ParseEngine(AppBackendBinding("knowledge_retrieval", "knowledge_retrieval"),
                                  (NativeImageAdapter(writer),), artifact_provider=artifacts)
            events = [event async for event in engine.parse_events(reader, profile, run_for(reader, profile))]
            self.assertEqual(events[-1].event_type.value, "RUN_COMPLETED")
            artifact = next(artifact for event in events for artifact in event.artifact_handles)
            copied = (Path(temporary) / ("artifact-" + artifact.sha256)).read_bytes()
            self.assertEqual(sha256(copied).hexdigest(), artifact.sha256)
            self.assertEqual(len(copied), artifact.byte_count)

    async def test_pixel_budget_rejected_before_materializing_large_image(self):
        from PIL import Image
        data = BytesIO()
        Image.new("RGB", (4, 4)).save(data, "PNG")
        raw = data.getvalue()
        from knowledge_core.adapters.document_parsing import checked_image
        with self.assertRaises(AlgorithmError):
            checked_image(raw, max_pixels=8)


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_screenshot_literal_hit_survives_fusion_and_reaches_the_evidence_budget(self):
        backend = FakeBackend()
        source = backend.add("page-10")
        adjacent = backend.add("page-8")
        original = unit("page-10", "理赔人员在 10–15 个工作日完成理赔。")
        distracting = unit("page-8", "理赔申请书和材料清单。")
        index = ExactIndex((original, distracting), max_units=10, max_text_chars=1000, max_vector_elements=10)
        keys = {original.key: source, distracting.key: adjacent}
        lexical = retrieval_profile().channels[0]
        dense = ChannelSpec("semantic", "semantic", "DENSE", "TEXT_TO_TEXT", 10., 10, 1., True, spec("DENSE"))
        backend.rows = {"semantic": ((adjacent, 2.), (source, 1.))}

        async def search_lexical(request, scope, snapshot):
            backend.check(scope, snapshot)
            hits = tuple(NativeHit(keys[hit.key], hit.score, hit.literal_matches) for hit in index.search(request))
            return (ChannelShard(lexical.channel_key, lexical.signal_family, "lexical", "native/v1",
                "global-stats", snapshot, hits),)

        backend.search_lexical = search_lexical
        query = QueryInput(QueryMode.RELEVANCE, 1, ("TEXT",), text="申请书，10-15 个工作日完成理赔",
            image_handles=("current",), image_text_phrases=("10-15 个工作日完成理赔",))
        profile = retrieval_profile(channels=(lexical, dense), payload_budget=PayloadCost(1, 0, 1))
        evidence = await RetrievalEngine(backend, FakeModel()).retrieve(query, backend.scope, profile,
            independent_modalities=True)
        self.assertIn("image_text_priority", [stage.stage for stage in evidence.trace])
        self.assertEqual(evidence.primary_hits[0].evidence_key, source)
        self.assertEqual(evidence.context_selection.selected_evidence_keys, (source,))

    async def setup_evidence(self, *, image=False, owner=None, image_results=False):
        backend = FakeBackend() if owner is None else FakeBackend(owner=owner)
        self.raw = b"synthetic-image" if image else "合成证据".encode()
        self.other_raw = b"another source"
        p = backend.add("p", ContentKind.FIGURE if image else ContentKind.PARAGRAPH)
        q = backend.add("q", ContentKind.FIGURE if image and image_results else ContentKind.PARAGRAPH)
        for key, raw in ((p, self.raw), (q, self.other_raw)):
            backend.items[key] = replace(backend.items[key], byte_count=len(raw),
                content_hash=sha256(raw).hexdigest(),
                estimated_cost=PayloadCost(1, int(backend.items[key].mime_type.startswith("image/")), len(raw)))
        backend.rows = {"lexical": ((p, 2), (q, 1))}
        profile = retrieval_profile(payload_budget=PayloadCost(10000, 10, 10000))
        model = None
        query = QueryInput(QueryMode.RELEVANCE, 2, ("MIXED",), text="x")
        if image_results:
            visual = ChannelSpec("visual", "visual", "DENSE", "TEXT_TO_IMAGE", 1.0, 10, 1.0, True,
                                 spec("DENSE", "IMAGE", "TEXT_TO_IMAGE"))
            profile = replace(profile, channels=(visual,))
            backend.rows = {"visual": ((p, 2), (q, 1)) if image else ()}
            model = FakeModel()
            plan = {"mode": "RELEVANCE", "requested_count": 1, "output_types": ["PHOTO"],
                    "text": "蓝天白云下的厂区航拍照片", "combination": None, "predicates": [], "order_by": []}
            client = SimpleNamespace(json=AsyncMock(return_value={"choices": [{"message": {
                "content": json.dumps(plan, ensure_ascii=False)}}]}))
            query = await plan_knowledge_query(text="找一张蓝天白云下的厂区航拍", image_handles=(),
                model={"model_id": str(uuid4()), "max_tokens": 1234}, prompt="合成查询编译",
                client=client, auth_context=None, independent_modalities=True)
        self.output_types = query.output_types
        self.evidence = await RetrievalEngine(backend, model).retrieve(query, backend.scope, profile)
        if image_results:
            self.assertEqual([call.kind for call in model.calls], ["TEXT"])
            self.assertEqual(model.calls[0].text, "蓝天白云下的厂区航拍照片")
        self.p, self.q = p, q
        outer = self
        class Port:
            owner = backend.binding.binding_ref
            broken, revoked = set(), set()
            calls = 0
            async def content(inner, key, max_bytes):
                if key in inner.broken:
                    raise OSError("合成读取失败")
                yield outer.raw if key == p else outer.other_raw
            async def revalidate(inner, keys):
                inner.calls += 1
                return tuple(key for key in keys if key not in inner.revoked)
        class Gateway:
            calls = []
            async def generate(inner, **kwargs):
                inner.calls.append(kwargs)
                return ModelEvidenceReply("可核对来源 [D1]", ("D1",), 1000)
        class Recorder:
            events = []
            async def record(inner, run, turn, kind, value):
                inner.events.append((kind, value))
        self.port, self.gateway, self.recorder = Port(), Gateway(), Recorder()
        self.composer = KnowledgeEvidenceComposer(tokenizer=CharacterTokenizer(), image_cost=lambda *args: 8,
            model_gateway=self.gateway, artifact_recorder=self.recorder,
            max_payload_bytes=10000, max_materialized_items=20, max_cover_states=1000)

    async def compose(self, **kwargs):
        return await self.composer.compose(run_ref="run-1", turn_ref="turn-1", model_snapshot_ref="model/v1",
            evidence_set=self.evidence, content_port=self.port, question="问题", budget=PayloadCost(10000,10,10000),
            **kwargs)

    async def test_prefetch_respects_byte_limit_and_rejects_replaced_keys(self):
        from agent_runtime.adapters.app_knowledge import AppEvidenceContentPort
        from knowledge_algorithms.contracts.retrieval import TEXT_BATCH_BYTES
        await self.setup_evidence(owner="knowledge_retrieval")
        items = [replace(item, byte_count=TEXT_BATCH_BYTES // 2 + 1) for item in self.evidence.evidence]
        client = SimpleNamespace(owner="knowledge_retrieval", read_text_batch=AsyncMock(side_effect=[
            {"items": [{"stable_key": item.key.stable_key, "text": None}]} for item in items]))
        port = AppEvidenceContentPort(client=client, auth_context=None, retrieval_ref="current",
                                      evidence_set=self.evidence)
        await port.prefetch_text(items)
        self.assertEqual(client.read_text_batch.await_count, 2)
        client.read_text_batch = AsyncMock(return_value={"items": [
            {"stable_key": items[1].key.stable_key, "text": "wrong"}]})
        with self.assertRaises(AlgorithmError):
            await port.prefetch_text(items[:1])

    async def test_batch_matches_streamed_evidence_order_and_citations(self):
        from agent_runtime.adapters.app_knowledge import AppEvidenceContentPort
        await self.setup_evidence(owner="knowledge_retrieval")
        backend = FakeBackend(owner="knowledge_retrieval")
        keys = [backend.add(f"{i:03}", cost=3) for i in range(95)]
        backend.rows = {"lexical": tuple((key, 100 - i) for i, key in enumerate(keys))}
        profile = retrieval_profile(max_primary_count=100, payload_budget=PayloadCost(10000, 0, 10000))
        self.evidence = await RetrievalEngine(backend, None).retrieve(
            QueryInput(QueryMode.RELEVANCE, 95, ("TEXT",), text="x"), backend.scope, profile)
        self.composer.max_items = 100
        values = {key.stable_key: f"{i:03}" for i, key in enumerate(keys)}
        reads = []

        async def content(key, *, max_bytes):
            reads.append(key)
            yield values[key.stable_key].encode()

        self.port.content = content
        baseline = await self.compose()
        self.assertEqual(len(reads), 95)
        parts = self.gateway.calls[-1]["evidence_parts"]

        async def batch(ref, stable_keys, **kwargs):
            return {"items": [{"stable_key": key, "text": values[key]} for key in stable_keys]}

        client = SimpleNamespace(owner="knowledge_retrieval", read_text_batch=AsyncMock(side_effect=batch))
        port = AppEvidenceContentPort(client=client, auth_context=None, retrieval_ref="current",
                                      evidence_set=self.evidence)
        port.revalidate = self.port.revalidate
        self.port = port
        result = await self.compose()
        self.assertEqual(client.read_text_batch.await_count, 1)
        self.assertEqual(result.delivery, baseline.delivery)
        self.assertEqual(result.answer, baseline.answer)
        self.assertEqual(self.gateway.calls[-1]["evidence_parts"], parts)
        values[keys[0].stable_key] = "bad"
        partial = await self.compose()
        self.assertIn((keys[0], "MATERIALIZATION_FAILED"), partial.excluded)
        self.assertEqual(len(self.gateway.calls[-1]["evidence_parts"]), 94)

    async def test_actual_text_bytes_sent_and_ordered_citations_audited(self):
        await self.setup_evidence()
        result = await self.compose()
        self.assertEqual(result.delivery.status, "SENT")
        self.assertEqual(self.gateway.calls[0]["evidence_parts"][0]["data"], self.raw)
        self.assertEqual([value.status for kind,value in self.recorder.events if kind == "MODEL_EVIDENCE_DELIVERY"],
                         ["PREPARED", "SENT"])
        self.assertEqual(result.answer.used_labels, ("D1",))

    @staticmethod
    def _model_frame(text):
        return ("data: " + json.dumps({"choices": [{"delta": {"content": text}}]}, ensure_ascii=False)).encode()

    async def _stream_skill(self, lines, *, image=False, image_results=False, vision=False, followup=None, lookup_only=None):
        await self.setup_evidence(owner="knowledge_retrieval", image=image, image_results=image_results)
        model_id, run_id, turn_id = str(uuid4()), uuid4(), uuid4()
        self.requested_models = []

        @asynccontextmanager
        async def response(method, path, *, auth_context, payload):
            self.requested_models.append(path)
            self.assertEqual((method, path), ("POST", "/internal/v1/inference" if vision
                                             else "/internal/v1/chat/completions"))
            self.assertIs(auth_context, self)
            self.assertEqual((payload["stream"], payload["max_tokens"]), (True, 1234))
            self.sent_question = payload["messages"][-1]["content"]
            if vision:
                parts = payload["messages"][-1]["content"]
                self.assertEqual(sum(part["type"] == "image_url" for part in parts), 1)
                self.assertIn("只引用画面中能确认符合描述的图片", payload["messages"][0]["content"][0]["text"])
            yield SimpleNamespace(content_type="text/event-stream", content=lines)

        self.composer.gateway = KnowledgeEvidenceModelGateway(client=SimpleNamespace(response=response),
            auth_context=self, model_snapshot_ref="m", model_payload={"model_id": model_id, "max_tokens": 1234},
            system_prompt="合成提示", supports_images=vision, clock=lambda: 1000)
        artifact = AppRetrievalArtifact(str(uuid4()), RetrievalEvidenceArtifact(
            str(run_id), str(turn_id), self.evidence, CitationLabelMap(str(run_id), ())),
            output_types=self.output_types if image_results else ("TEXT",), image_lookup_only=lookup_only)
        models = {"composer_llm": {"config_fingerprint": "m"}}
        if vision:
            models["query_vlm"] = {"config_fingerprint": "m"}
        context = SimpleNamespace(owner_app_id="knowledge_retrieval", run_id=run_id, task_id=uuid4(),
            original_input="找一张蓝天白云下的厂区航拍" if image_results else "问题", config_snapshot={
                "agent": {"owner_app_id": "knowledge_retrieval", "models": models},
                "app_knowledge": {"turn_ref": str(turn_id), "model_snapshot_ref": "m",
                                  "payload_budget": encode(PayloadCost(10000, int(vision), 10000))}},
            input_artifacts=(SimpleNamespace(artifact_type="RETRIEVAL_EVIDENCE", artifact_id=uuid4(),
                                             security_level=0, payload=encode(artifact)),))
        if followup:
            question, history, rewrite, required = followup
            context.original_input = question
            context.config_snapshot["route"] = {"context_required": required}
            context.config_snapshot["conversation"] = {"context": {"recent_items": history}}
            context.input_artifacts += (SimpleNamespace(artifact_type="CONTEXT_REWRITE",
                payload={"standalone_query": rewrite}, artifact_id=uuid4(), security_level=0),)

        def composer_factory(context, *, text_only):
            self.assertEqual(text_only, not vision)
            return self.composer

        app = AppKnowledgeComposerSkill(composer_factory=composer_factory,
                                        content_port_factory=lambda *args: self.port)
        return ResponseComposerSkill(model_client=None, prompt_resolver=None, app_knowledge=app).execute_stream(context)

    async def _answer_lines(self, body):
        yield self._model_frame(body) + b"\n"
        yield b"\n"
        yield b"data: [DONE]\n"
        yield b"\n"

    async def test_image_lookup_skips_configured_vlm_and_preserves_candidate(self):
        stream = await self._stream_skill(self._answer_lines("不应调用"),
                                          image=True, image_results=True, vision=True, lookup_only=True)
        result = [item async for item in stream][-1].artifact.payload
        self.assertEqual(self.requested_models, [])
        self.assertEqual(result["knowledge_composition"]["model_delivery"], "NOT_APPLICABLE")
        self.assertEqual(result["knowledge_composition"]["primary_hits"], [{"rank": 1, "key": self.p.stable_key}])
        self.assertEqual(result["knowledge_composition"]["verified_image_keys"], [])
        self.assertIn("未经视觉核验", result["answer"])

    async def test_verification_timeout_returns_unverified_candidates_without_retry(self):
        closed = asyncio.Event()

        async def stalled():
            try:
                yield b": heartbeat\n"
                await asyncio.Event().wait()
            finally:
                closed.set()

        stream = await self._stream_skill(stalled(), image=True, image_results=True, vision=True)
        with patch("agent_runtime.adapters.knowledge_model.VERIFY_FIRST_SECONDS", .05):
            async with asyncio.timeout(2):
                result = [item async for item in stream][-1].artifact.payload
        self.assertTrue(closed.is_set())
        self.assertEqual(self.requested_models, ["/internal/v1/inference"])
        self.assertEqual(result["knowledge_composition"]["model_delivery"], "UNKNOWN_DELIVERY")
        self.assertEqual(result["knowledge_composition"]["verified_image_keys"], [])
        self.assertEqual(result["knowledge_composition"]["primary_hits"][0]["key"], self.p.stable_key)
        self.assertFalse(result["references"])

    async def test_text_to_image_sends_one_ranked_image_and_keeps_real_citation(self):
        stream = await self._stream_skill(self._answer_lines("可查看这张厂区照 [D1]"),
                                          image=True, image_results=True, vision=True)
        answer = [item async for item in stream][-1].artifact.payload
        self.assertEqual(self.requested_models, ["/internal/v1/inference"])
        self.assertEqual(answer["knowledge_composition"]["primary_hits"],
                         [{"key": self.p.stable_key, "rank": 1}])
        self.assertEqual(answer["references"][0]["evidence_key"], self.p.stable_key)
        self.assertEqual(answer["knowledge_composition"]["delivered_count"], 1)
        self.assertTrue(answer["knowledge_composition"]["image_results_only"])
        self.assertEqual(answer["knowledge_composition"]["verified_image_keys"], [self.p.stable_key])

    async def test_text_to_image_with_no_vision_or_no_hit_does_not_send_text_instead(self):
        for image, vision, expected in ((True, False, "图片候选"), (False, True, "未找到可预览的图片")):
            with self.subTest(image=image, vision=vision):
                stream = await self._stream_skill(self._answer_lines("模型不应该被调用"),
                                                  image=image, image_results=True, vision=vision)
                answer = [item async for item in stream][-1].artifact.payload
                self.assertIn(expected, answer["answer"])
                self.assertEqual(answer["status"], "INSUFFICIENT_EVIDENCE")
                self.assertEqual(len(answer["knowledge_composition"]["primary_hits"]), int(image))
                self.assertTrue(answer["knowledge_composition"]["image_results_only"])
                self.assertEqual(answer["knowledge_composition"]["verified_image_keys"], [])
                self.assertEqual(answer["references"], [])
                self.assertEqual(self.requested_models, [])

    async def test_uncited_model_reply_preserves_retrieval_and_returns_safe_status(self):
        for image in (False, True):
            with self.subTest(image=image):
                stream = await self._stream_skill(self._answer_lines("没有可靠的证据"),
                                                  image=image, image_results=image, vision=image)
                items = [item async for item in stream]
                answer = items[-1].artifact.payload
                self.assertEqual(answer["status"], "INSUFFICIENT_EVIDENCE")
                self.assertNotIn("没有可靠的证据", answer["answer"])
                self.assertEqual(answer["references"], [])
                self.assertTrue(answer["knowledge_composition"]["primary_hits"])
                self.assertEqual(answer["knowledge_composition"]["model_delivery"], "SENT")
                if image:
                    self.assertEqual(answer["knowledge_composition"]["verified_image_keys"], [])
                else:
                    self.assertNotIn("image_results_only", answer["knowledge_composition"])

    async def test_followup_model_input_preserves_user_facts_and_corrections(self):
        async def lines():
            yield self._model_frame("标准依据 [D1]") + b"\n"
            yield b"\n"
            yield b"data: [DONE]\n"
            yield b"\n"

        history = []
        for question, rewrite, required in (
            ("首次等备件2小时，实际修复1小时，如何计算MTTR？", "首次故障", False),
            ("又修了3小时，平均多少？", "计算两次故障的平均修复时间", True),
            ("更正：第二次包含等待1小时。", "重新计算第二次更正后的MTTR", None),
            ("两次等待归哪类？", "可用性中的维修延时分类", True),
            ("晶片直径怎么测？", "独立问题", False),
        ):
            stream = await self._stream_skill(lines(), followup=(question, history, rewrite, required))
            async for _ in stream:
                pass
            sent = self.sent_question
            self.assertIn(question, sent)
            self.assertIn("[D1]", sent)
            self.assertNotIn("旧回答", sent)
            if required is not False:
                self.assertIn(rewrite, sent)
                for item in history:
                    if item["role"] == "USER":
                        self.assertIn(item["content"]["text"], sent)
            else:
                self.assertEqual(sent.split("\n\n")[0], question)
                self.assertNotIn("又修了3小时", sent)
            history.extend([{"role": "USER", "content": {"text": question}},
                            {"role": "ASSISTANT", "content": {"text": "旧回答 [D9]"}}])

    async def test_model_stream_previews_before_completion_and_finalizes_verified_citations(self):
        release = asyncio.Event()
        second = "。后续正文" * 60

        async def lines():
            yield self._model_frame("首段 [D") + b"\n"
            yield b"\n"
            await release.wait()
            yield self._model_frame("1]" + second) + b"\n"
            yield b"\n"
            yield b"data: [DONE]\n"
            yield b"\n"

        async with aclosing(await self._stream_skill(lines())) as stream:
            first = await asyncio.wait_for(anext(stream), 2)
            self.assertEqual((first.event_type, first.payload["delta"]), ("answer.preview.delta", "首段 "))
            self.assertEqual([value.status for _, value in self.recorder.events], ["PREPARED"])
            release.set()
            items = [item async for item in stream]
        self.assertEqual(items[0].event_type, "answer.preview.delta")
        self.assertEqual(items[0].payload["delta"], second)
        answer = items[-1].artifact.payload
        self.assertEqual(answer["answer"], "首段 [D1]" + second)
        self.assertEqual([row["citation_label"] for row in answer["references"]], ["D1"])
        self.assertEqual("".join(item.payload["delta"] for item in items[1:-1]), answer["answer"])

    async def test_model_stream_error_or_truncation_cannot_publish_partial_answer(self):
        for last in (b"", b"data: {broken}\n\n", b'data: {"error":"provider failed"}\n\n', b"data: [DONE]\n"):
            with self.subTest(last=last):
                async def lines():
                    yield self._model_frame("未完成的文字 [D1]") + b"\n"
                    yield b"\n"
                    for line in last.splitlines(keepends=True):
                        yield line
                items = [item async for item in await self._stream_skill(lines())]
                self.assertEqual(items[0].event_type, "answer.preview.delta")
                answer = items[-1].artifact.payload
                self.assertNotIn("未完成的文字", answer["answer"])
                self.assertEqual(answer["references"], [])
                self.assertEqual([value.status for _, value in self.recorder.events],
                                 ["PREPARED", "UNKNOWN_DELIVERY"])

    async def test_model_stream_forged_citation_never_becomes_a_final_answer(self):
        async def lines():
            yield self._model_frame("无效引用 [D999]") + b"\n"
            yield b"\n"
            yield b"data: [DONE]\n"
            yield b"\n"
        async with aclosing(await self._stream_skill(lines())) as stream:
            first = await anext(stream)
            self.assertEqual(first.payload["delta"], "无效引用 ")
            with self.assertRaises(AlgorithmError):
                await anext(stream)
        self.assertEqual([value.status for _, value in self.recorder.events], ["PREPARED", "SENT"])

    async def test_closing_preview_cancels_the_model_stream(self):
        closed = asyncio.Event()
        async def lines():
            try:
                yield self._model_frame("未完成的文字") + b"\n"
                yield b"\n"
                await asyncio.Future()
            finally:
                closed.set()
        async with aclosing(await self._stream_skill(lines())) as stream:
            self.assertEqual((await anext(stream)).event_type, "answer.preview.delta")
        self.assertTrue(closed.is_set())
        self.assertEqual([value.status for _, value in self.recorder.events], ["PREPARED", "UNKNOWN_DELIVERY"])

    async def test_image_only_payload_does_not_need_text_gate(self):
        await self.setup_evidence(image=True)
        result = await self.compose()
        self.assertEqual(result.delivery.status, "SENT")
        self.assertEqual(self.gateway.calls[0]["evidence_parts"][0]["kind"], "IMAGE")

    async def test_question_image_can_answer_without_library_evidence(self):
        await self.setup_evidence()
        self.port.broken = {self.p, self.q}
        image = QuestionImage("image/png", b"test-image")

        async def answer_from_upload(**kwargs):
            self.assertEqual(kwargs["evidence_parts"], ())
            self.assertEqual(kwargs["question_images"], (image,))
            return ModelEvidenceReply("上传的图中有两个步骤。", (), 1000)

        self.gateway.generate = answer_from_upload
        result = await self.compose(question_images=(image,))
        self.assertEqual(result.delivery.status, "SENT")
        self.assertEqual(result.delivery.question_image_count, 1)
        self.assertEqual(result.delivery.prepared, ())
        self.assertEqual(result.answer.used_labels, ())
        self.assertEqual(result.answer.references, ())

    async def test_question_image_never_silently_removed_for_text_only_model(self):
        await self.setup_evidence()
        self.composer.image_mime_types = frozenset()
        with self.assertRaises(AlgorithmError) as error:
            await self.compose(question_images=(QuestionImage("image/png", b"test-image"),))
        self.assertEqual(error.exception.code, ErrorCode.IMAGE_INPUT_UNSUPPORTED)
        self.assertFalse(self.gateway.calls)

    async def test_explicit_transcription_uses_ocr_without_sending_to_vision_model(self):
        await self.setup_evidence()
        result = await self.compose(question_images=(QuestionImage("image/png", b"test-image", "OCR 文字 [D1]"),),
            ocr_model_snapshot_ref="ocr/v1", transcription_requested=True)
        self.assertIn("OCR 文字 ［D1］", result.answer.body)
        self.assertEqual(result.answer.used_labels, ())
        self.assertEqual(result.delivery.question_image_kind, "OCR")
        self.assertEqual(result.delivery.model_snapshot_ref, "ocr/v1")
        self.assertFalse(result.selection.selected_evidence_keys)
        self.assertFalse(self.gateway.calls)

    async def test_ocr_only_does_not_claim_to_understand_image(self):
        await self.setup_evidence()
        self.composer.image_mime_types = frozenset()
        result = await self.compose(question_images=(QuestionImage("image/png", b"test-image", "供应商质量"),),
                                    ocr_model_snapshot_ref="ocr/v1")
        self.assertIn("未解读图形", result.answer.body)
        self.assertIn("供应商质量", result.answer.body)
        self.assertFalse(self.gateway.calls)

    async def test_incomplete_ocr_transcription_falls_back_to_original_image(self):
        await self.setup_evidence()
        result = await self.compose(
            question_images=(QuestionImage("image/png", b"img-one", "识别到的字"),
                             QuestionImage("image/png", b"img-two")),
            ocr_model_snapshot_ref="ocr/v1", transcription_requested=True)
        self.assertIsNone(result.delivery.question_image_kind)
        self.assertEqual(result.delivery.question_image_count, 2)
        delivered = self.gateway.calls[0]["question_images"]
        self.assertEqual(tuple(image.data for image in delivered), (b"img-one", b"img-two"))
        self.assertEqual(delivered[0].ocr_text, "识别到的字")

    async def test_ocr_without_visible_text_and_without_vision_reports_gap(self):
        await self.setup_evidence()
        self.composer.image_mime_types = frozenset()
        with self.assertRaises(AlgorithmError) as error:
            await self.compose(question_images=(QuestionImage("image/png", b"test-image"),),
                               ocr_model_snapshot_ref="ocr/v1")
        self.assertEqual((error.exception.code, error.exception.stage),
                         (ErrorCode.NO_ACCESSIBLE_PAYLOAD, "question_ocr"))
        self.assertFalse(self.gateway.calls)

    async def test_question_images_take_budget_before_library_evidence(self):
        await self.setup_evidence(image=True)
        gateway_calls = self.gateway.calls

        async def generate(**kwargs):
            gateway_calls.append(kwargs)
            return ModelEvidenceReply("根据用户图片回答。", (), 1000)

        self.gateway.generate = generate
        result = await self.composer.compose(run_ref="run-1", turn_ref="turn-1", model_snapshot_ref="model/v1",
            evidence_set=self.evidence, content_port=self.port, question="问题", budget=PayloadCost(10000, 1, 10000),
            question_images=(QuestionImage("image/png", b"test-image"),))
        self.assertEqual(result.delivery.question_image_count, 1)
        self.assertTrue(all(part["kind"] == "TEXT" for part in self.gateway.calls[0]["evidence_parts"]))

    async def test_question_image_may_not_invent_library_citations(self):
        await self.setup_evidence()
        self.port.broken = {self.p, self.q}
        with self.assertRaises(AlgorithmError):
            await self.compose(question_images=(QuestionImage("image/png", b"test-image"),))

    async def test_one_materialization_failure_preserves_other_sources(self):
        await self.setup_evidence()
        self.port.broken = {self.p}
        result = await self.compose()
        self.assertEqual(result.delivery.status, "SENT")
        self.assertEqual(self.gateway.calls[0]["evidence_parts"][0]["data"], self.other_raw)
        self.assertEqual(result.answer.coverage_status, "PARTIAL")

    async def test_budgeted_reads_are_bounded_and_keep_ranked_citations(self):
        await self.setup_evidence()
        backend, bodies = FakeBackend(), {}
        for rank in range(10):
            key = backend.add(f"p{rank}")
            raw = f"段落{rank}".encode()
            bodies[key] = raw
            backend.items[key] = replace(backend.items[key], byte_count=len(raw),
                content_hash=sha256(raw).hexdigest(), estimated_cost=PayloadCost(3, 0, len(raw)))
        backend.rows = {"lexical": tuple((key, 10 - rank) for rank, key in enumerate(bodies))}
        self.evidence = await RetrievalEngine(backend, None).retrieve(
            QueryInput(QueryMode.RELEVANCE, 10, ("TEXT",), text="段落"), backend.scope, retrieval_profile())
        reads, active, peak = [], 0, 0

        async def content(key, *, max_bytes):
            nonlocal active, peak
            reads.append(key)
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                self.assertEqual(max_bytes, len(bodies[key]))
                yield bodies[key]
            finally:
                active -= 1

        self.port.content = content
        result = await self.composer.compose(run_ref="run-1", turn_ref="turn-1", model_snapshot_ref="model/v1",
            evidence_set=self.evidence, content_port=self.port, question="问题", budget=PayloadCost(12, 0, 1000))
        ranked = [hit.evidence_key for hit in self.evidence.primary_hits]
        self.assertEqual(len(ranked), 10)
        self.assertEqual(reads, ranked[:4])
        self.assertEqual(peak, 4)
        self.assertEqual(tuple(label.evidence_key for label in result.labels.entries), tuple(ranked[:4]))
        self.assertEqual(result.answer.used_labels, ("D1",))

    async def test_single_slot_reads_next_candidate_only_after_failure(self):
        await self.setup_evidence()
        reads = []
        original = self.port.content

        async def content(key, *, max_bytes):
            reads.append(key)
            async for block in original(key, max_bytes):
                yield block

        self.port.content = content
        self.port.broken = {self.p}
        self.composer.max_payload_bytes = max(len(self.raw), len(self.other_raw))
        result = await self.composer.compose(run_ref="run-1", turn_ref="turn-1", model_snapshot_ref="model/v1",
            evidence_set=self.evidence, content_port=self.port, question="问题",
            budget=PayloadCost(100, 0, max(len(self.raw), len(self.other_raw))))
        self.assertEqual(reads, [self.p, self.q])
        self.assertEqual(result.labels.entries[0].evidence_key, self.q)
        self.assertEqual(result.delivery.status, "SENT")

    async def test_malformed_model_receipt_is_unknown_not_prepared(self):
        await self.setup_evidence()
        async def malformed(**kwargs):
            return {}
        self.gateway.generate = malformed
        result = await self.compose()
        self.assertEqual(result.delivery.status, "UNKNOWN_DELIVERY")

    async def test_send_failure_not_zero_retrieval(self):
        await self.setup_evidence()
        async def failed(**kwargs):
            raise EvidenceDeliveryError("FAILED")
        self.gateway.generate = failed
        result = await self.compose()
        self.assertEqual(result.delivery.status, "FAILED")
        self.assertIsNone(result.answer)
        self.assertTrue(self.evidence.primary_hits)

    async def test_forged_citation_rejected_after_truthful_sent_record(self):
        await self.setup_evidence()
        async def forged(**kwargs):
            return ModelEvidenceReply("伪造 [D999]", ("D999",), 1000)
        self.gateway.generate = forged
        with self.assertRaises(AlgorithmError):
            await self.compose()
        self.assertEqual(self.recorder.events[-1][1].status, "SENT")

    async def test_search_only_does_not_materialize_or_call_model(self):
        await self.setup_evidence()
        result = await self.compose(search_only=True)
        self.assertEqual(result.delivery.status, "NOT_APPLICABLE")
        self.assertFalse(self.gateway.calls)

    async def test_second_revalidation_reselects_remaining_valid_group(self):
        await self.setup_evidence()
        async def revalidate(keys):
            self.port.calls += 1
            return tuple(key for key in keys if self.port.calls == 1 or key != self.p)
        self.port.revalidate = revalidate
        result = await self.compose()
        self.assertEqual(result.delivery.status, "SENT")
        self.assertEqual(self.gateway.calls[0]["evidence_parts"][0]["data"], self.other_raw)

    async def test_http_model_payload_has_inline_bytes_not_preview_url(self):
        import base64
        class Client:
            payload = None
            async def json(inner, *args, **kwargs):
                inner.payload, inner.path = kwargs["payload"], args[1]
                return {"choices":[{"message":{"content":"图片 [D1]"}}]}
        client = Client()
        model_id = uuid4()
        gateway = KnowledgeEvidenceModelGateway(client=client, auth_context=None, model_snapshot_ref="m",
            model_payload={"model_id":str(model_id), "max_tokens":77}, system_prompt="合成受控提示",
            supports_images=True, clock=lambda:1000)
        result = await gateway.generate(question="图里是什么", model_snapshot_ref="m",
            evidence_parts=({"label":"D1", "kind":"IMAGE", "data":b"image", "mime_type":"image/png"},),
            question_images=(QuestionImage("image/jpeg", b"user-image", "识别文字"),))
        content = client.payload["messages"][1]["content"]
        self.assertEqual(content[0]["text"], "图里是什么")
        self.assertEqual(content[2]["image_url"]["url"], "data:image/jpeg;base64," + base64.b64encode(b"user-image").decode())
        self.assertIn("识别文字", content[3]["text"])
        self.assertLess(content.index({"type":"text", "text":"[D1]"}), len(content) - 1)
        self.assertEqual(content[-1]["image_url"]["url"], "data:image/png;base64," + base64.b64encode(b"image").decode())
        self.assertEqual(client.payload["max_tokens"],77)
        self.assertEqual(client.path,"/internal/v1/inference")
        from model_serving.vlm.model.openai_client import OpenAIVLM
        from model_serving.vlm.schema import VLMRequest
        request = VLMRequest.model_validate(client.payload)
        self.assertEqual(request.model_id, model_id)
        self.assertTrue(OpenAIVLM._validate_messages(None, request.messages))
        self.assertIn("合成受控提示", request.messages[0]["content"][0]["text"])
        self.assertEqual(result.used_labels,("D1",))


class ScannerTests(unittest.IsolatedAsyncioTestCase):
    async def scan(self, *, text="中文错误 ORA-123 和 --pre=x", patterns=("ORA-123",), candidates=(), mode="EXACT_RECALL",
                   max_bytes=10000, max_matches=100):
        if not shutil.which("rg"):
            self.skipTest("未安装独立可选 rg")
        from knowledge_text_scan.ripgrep import RipgrepTextScanner
        value = allowed(node("scan",text))
        key = replace(value.key, projection_ref="projection")
        source_value = AuthorizedTextSource(key,text,value.sources,sha256(text.encode()).hexdigest(),
                                           fingerprint(encode(value.sources)))
        backend = FakeBackend()
        class Provider:
            async def validate(inner,*args):
                return None
            async def sources(inner,*args):
                yield source_value
        with tempfile.TemporaryDirectory() as temporary:
            scanner = RipgrepTextScanner(binding=backend.binding, provider=Provider(),executable=shutil.which("rg"),
                                         temporary_root=temporary)
            request = TextScanRequest(mode, patterns,"ANY",candidates,100,max_bytes,max_matches,100000,2.)
            return await scanner.scan(request, backend.scope, backend.fixed_snapshot)

    async def test_unicode_byte_offsets_map_to_original_characters(self):
        result = await self.scan()
        self.assertTrue(result.exhaustive)
        match = result.matches[0]
        self.assertEqual(match.byte_start,len("中文错误 ".encode()))
        self.assertEqual(match.source_span.char_start,len("中文错误 "))

    async def test_pattern_option_injection_is_literal(self):
        result = await self.scan(patterns=("--pre=x",))
        self.assertEqual(len(result.matches),1)

    async def test_candidate_scan_does_not_widen_scope(self):
        result = await self.scan(mode="WITHIN_CANDIDATES")
        self.assertTrue(result.exhaustive)
        self.assertFalse(result.matches)

    async def test_budget_is_partial_not_complete_no_match(self):
        result = await self.scan(max_bytes=1)
        self.assertFalse(result.exhaustive)
        self.assertEqual(result.status,"PARTIAL")

    async def test_fulltext_and_scanner_get_one_lexical_rank(self):
        result = await self.scan(patterns=("ORA-123","--pre=x"))
        key = result.matches[0].key
        other = replace(key, object_key="another")
        ranked = lexical_family_order((other,key),result.matches,pattern_count=2,combination="ALL")
        self.assertEqual(ranked,(key,other))



class NativeModelAndOCRTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_visual_text_and_image_keep_token_mask(self):
        from model_serving.visual.model.colqwen2_local import ColQwen2Embedding, ColQwen2EmbeddingConfig
        class Tensor:
            def __init__(inner, value):
                inner.value = value
                def shape(item):
                    return (len(item),) + shape(item[0]) if isinstance(item,list) else ()
                inner.shape = shape(value)
                inner.ndim = len(inner.shape)
            def __getitem__(inner,key):
                return Tensor(inner.value[key])
            def to(inner,*args):
                return inner
            def detach(inner):
                return inner
            def cpu(inner):
                return inner
            def float(inner):
                return inner
            def tolist(inner):
                return inner.value
        processor = SimpleNamespace(process_queries=lambda queries:{"attention_mask":Tensor([[1,0]])})
        config = ColQwen2EmbeddingConfig(model_name="fixture",provider="fixture",dimension=2,
            model_revision="weights-v1",processor_revision="processor-v1",input_template="raw",
            retrieval_directions=("TEXT_TO_IMAGE",))
        model = ColQwen2Embedding(config)
        model._processor = processor
        class FakeModel:
            device = "cpu"
            def __call__(inner,**kwargs):
                return Tensor([[[2.,0.],[0.,0.]]])
        model._model = FakeModel()
        with patch.dict(sys.modules,{"torch":SimpleNamespace(inference_mode=lambda:nullcontext())}):
            result = await model.represent(input_kind="TEXT",text="图像问题",direction="TEXT_TO_IMAGE")
        self.assertEqual(result["vectors"],[[1.,0.],[0.,0.]])
        self.assertEqual(result["mask"],[True,False])
        self.assertEqual(result["model_revision"],"weights-v1")
        with self.assertRaises(ValueError):
            await model.embed("unused")
        with self.assertRaises(ValueError):
            await model.represent(input_kind="TEXT",text="x",direction="IMAGE_TO_IMAGE")

    async def test_local_ocr_preserves_word_coordinates_and_budget(self):
        from knowledge_core.adapters.local_ocr import parse_tsv
        header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        row = "5\t1\t1\t1\t1\t1\t10\t20\t30\t10\t92\t合成识别\n"
        values = parse_tsv(header+row,width=100,height=100,max_lines=10,max_text_bytes=100)
        self.assertEqual(values[0].bbox,(.1,.2,.4,.3))
        self.assertEqual(values[0].text,"合成识别")
        with self.assertRaises(AlgorithmError):
            parse_tsv(header+row,width=20,height=20,max_lines=10,max_text_bytes=100)

    async def test_image_ocr_is_transcription_with_explicit_parent_relation(self):
        from PIL import Image
        from knowledge_core.adapters.local_ocr import OCRLine
        data = BytesIO()
        Image.new("RGB",(10,10)).save(data,"PNG")
        raw = data.getvalue()
        reader = source("x",owner="knowledge_retrieval")
        reader.descriptor = replace(reader.descriptor,mime_type="image/png",byte_count=len(raw),sha256=sha256(raw).hexdigest())
        async def chunks():
            yield raw
        reader.chunks = chunks
        class OCR:
            revision = "synthetic-ocr/v1"
            async def transcribe(inner,image,profile):
                return (OCRLine("图内原生转录",(.1,.1,.5,.5)),)
        with tempfile.TemporaryDirectory() as temporary:
            writer = WorkerArtifactWriter(temporary,expires_at=2000000000,max_bytes=10000,max_total_bytes=20000)
            engine = ParseEngine(AppBackendBinding("knowledge_retrieval","knowledge_retrieval"),
                                  (NativeImageAdapter(writer,transcriber=OCR()),))
            profile = parse_profile()
            parsed = await engine.parse(reader,profile,run_for(reader,profile))
        text = next(value for value in parsed.nodes if value.text)
        figure = next(value for value in parsed.nodes if value.kind == ContentKind.FIGURE)
        self.assertEqual(text.provenance.kind.value,"OCR")
        self.assertEqual(text.parent_key,figure.key.object_key)
        manifest = direct_figure_manifest(text.key,anchor_kind="TEXT",relations=parsed.relations,relation_pages_exhausted=True)
        self.assertIn(figure.key,manifest.linked_keys)
        self.assertTrue(any(value.kind == RelationType.HAS_ASSET for value in manifest.relations
                            if hasattr(value,"kind")) or any(value.relation_type == RelationType.HAS_ASSET
                                                             for value in manifest.relations))

    async def test_docling_normalization_uses_exact_caption_parent_without_loading_models(self):
        from PIL import Image
        from knowledge_core.adapters.document_parsing import DoclingParsingAdapter
        reader = source("synthetic pdf",owner="knowledge_retrieval")
        reader.descriptor = replace(reader.descriptor,mime_type="application/pdf")
        items = {}
        class Ref:
            def __init__(inner,ref):
                inner.cref = ref
            def resolve(inner,document):
                return items[inner.cref]
        paragraph = SimpleNamespace(self_ref="#/texts/0",label="text",text="参见图 1-1 所示。",prov=[],parent=None)
        caption = SimpleNamespace(self_ref="#/texts/1",label="caption",text="图 1-1 结构示意",prov=[],parent=None)
        picture = SimpleNamespace(self_ref="#/pictures/0",label="picture",prov=[],parent=None,
            captions=[Ref("#/texts/1")],get_image=lambda document:Image.new("RGB",(3,2)))
        for item in (paragraph,caption,picture):
            items[item.self_ref] = item
        document = SimpleNamespace(pages={},iterate_items=lambda:iter([(paragraph,0),(caption,0),(picture,0)]))
        class Converter:
            def convert(inner,*args,**kwargs):
                return SimpleNamespace(status="success",document=document)
        with tempfile.TemporaryDirectory() as temporary:
            writer = WorkerArtifactWriter(temporary,expires_at=2000000000,max_bytes=10000,max_total_bytes=20000)
            adapter = DoclingParsingAdapter(writer,converter_factory=Converter)
            engine = ParseEngine(AppBackendBinding("knowledge_retrieval","knowledge_retrieval"),(adapter,))
            profile = parse_profile(timeout_seconds=15.)
            parsed = await engine.parse(reader,profile,run_for(reader,profile))
        self.assertTrue(any(relation.relation_type == RelationType.CAPTION_OF for relation in parsed.relations))
        self.assertTrue(any(relation.relation_type == RelationType.REFERS_TO for relation in parsed.relations))
        self.assertEqual(len(parsed.assets),1)


if __name__ == "__main__":
    unittest.main()
