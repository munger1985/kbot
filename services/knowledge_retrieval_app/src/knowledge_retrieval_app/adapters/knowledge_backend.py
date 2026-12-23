"""固定 App 的有界精确召回适配器；每次调用重新核权，不持有业务事务。"""

from dataclasses import replace
import json
from time import monotonic

from loguru import logger

from knowledge_algorithms.contracts.cursor import CursorBinding
from knowledge_algorithms.contracts.errors import require
from knowledge_algorithms.contracts.identity import canonical_json, fingerprint
from knowledge_algorithms.contracts.query import BackendCapabilities, QueryMode
from knowledge_algorithms.contracts.retrieval import EvidenceBatch, RelationPage, ValidationResult
from knowledge_algorithms.ports.ordered import OrderedPage
from knowledge_algorithms.retrieval.fusion import ChannelShard
from knowledge_algorithms.retrieval.selection import CandidateTargetMatch, MatchStatus
from ..domain.knowledge_ingestion import BINDING


class PublishedKnowledgeBackend:
    binding = BINDING
    capabilities = BackendCapabilities(
        frozenset({"title", "business_asset_ref", "created_at", "document_version_ref", "kind"}),
        frozenset({"EQ", "NE", "LT", "LE", "GT", "GE", "PREFIX"}),
        frozenset({"title", "created_at", "document_version_ref", "kind", "stable_key"}),
        "stable_key", frozenset({QueryMode.FILTERED_ORDER, QueryMode.EXHAUSTIVE}))

    def __init__(self, *, index, items, relations, scope, snapshot, subject_ref,
                 expires_at, profile_hash, cursor_codec, validate, clock,
                 primary_cursor=None, image_fingerprints=None, vector_batches=None, materialize=None,
                 candidate_filter=None):
        self.index, self.items, self.relations = index, items, tuple(relations)
        self._relation_index = None
        self.scope, self.fixed_snapshot, self.subject_ref = scope, snapshot, subject_ref
        self.expires_at, self.profile_hash = expires_at, profile_hash
        self.codec, self.validate, self.clock = cursor_codec, validate, clock
        self.primary_cursor = primary_cursor
        self.image_fingerprints = image_fingerprints or {}
        self.vector_batches, self.materialize = vector_batches, materialize
        self.candidate_filter = candidate_filter
        self.verify_query_image = None
        self.diversify_images = False
        self.text_scan = None
        self.scan_policy = None

    async def check(self, scope, snapshot=None):
        self.binding.check_owner(scope.owner_binding_ref)
        require(scope == self.scope and (snapshot is None or snapshot == self.fixed_snapshot),
                "后端范围或索引快照不一致")
        await self.validate()

    async def snapshot(self, scope):
        await self.check(scope)
        return self.fixed_snapshot

    def cursor_binding(self, *, role, query_hash, mode, order, position=None):
        return CursorBinding(self.binding.binding_ref, self.subject_ref, self.scope.scope_hash,
            self.fixed_snapshot.snapshot_ref, query_hash, self.profile_hash, role, mode,
            canonical_json(order), canonical_json(position or {}), self.expires_at)

    async def search_ordered(self, query, scope, snapshot):
        await self.check(scope, snapshot)
        self.capabilities.validate(query)
        keys = self.index.ordered(query)
        binding = self.cursor_binding(role="PRIMARY", query_hash=query.query_hash, mode=query.mode.value,
                                      order=[(o.field, o.descending) for o in query.order_by])
        start = 0
        if self.primary_cursor:
            decoded = self.codec.decode(self.primary_cursor, expected=binding, now=int(self.clock().timestamp()))
            previous = json.loads(decoded.position_json).get("last_key")
            positions = [i for i, key in enumerate(keys) if key.stable_key == previous]
            require(len(positions) == 1, "排序游标的精确位置已经失效")
            start = positions[0] + 1
        hits = keys[start:start + query.requested_count]
        exhausted = start + len(hits) == len(keys)
        continuation = None if exhausted else self.codec.encode(replace(
            binding, position_json=canonical_json({"last_key": hits[-1].stable_key})))
        return OrderedPage(snapshot, query.query_hash, hits, exhausted, continuation)

    def distinct_images_first(self, keys):
        """同图在其他页的来源仍可补位，不合并证据身份。"""
        seen, unique, repeated = set(), [], []
        for key in keys:
            item = self.items[key]
            if item.mime_type.startswith("image/"):
                if item.content_hash in seen:
                    repeated.append(key)
                    continue
                seen.add(item.content_hash)
            unique.append(key)
        return tuple(unique + repeated)

    async def search_channel(self, request, scope, snapshot):
        started = monotonic()
        await self.check(scope, snapshot)
        image_hash, visual_hash = None, None
        if request.channel.kind == "NEAR_DUPLICATE":
            handle = request.query.image_handles[request.input_index]
            require(handle in self.image_fingerprints, "查询图像未获当前主体授权")
            image_hash, visual_hash = self.image_fingerprints[handle]
        if self.vector_batches is not None and request.channel.kind in {"DENSE", "MULTIVECTOR"}:
            hits = await self.vector_batches.search(self.index, request, candidate_filter=self.candidate_filter)
        else:
            hits = self.index.search(request, image_sha256=image_hash, visual_hash=visual_hash,
                                     candidate_filter=self.candidate_filter)
        scan_complete, scan_reason = True, None
        if (self.verify_query_image is not None and request.channel.direction == "IMAGE_TO_IMAGE"
                and request.channel.representation_spec is not None):
            hits, scan_complete = await self.verify_query_image(request, hits)
            if not scan_complete:
                scan_reason = "IMAGE_VERIFICATION_LIMIT"
        if request.channel.kind == "LEXICAL" and self.text_scan is not None and self.scan_policy is not None:
            from knowledge_algorithms.ports.text_scan import lexical_family_order
            from knowledge_algorithms.retrieval.fusion import NativeHit
            try:
                scan_request = self.scan_policy(request.query)
            except Exception:
                scan_request = None
                scan_complete, scan_reason = False, "TEXT_SCAN_PLAN_FAILED"
            if scan_request is not None:
                try:
                    scanned = await self.text_scan.scan(scan_request, scope, snapshot)
                    require(all(match.key in self.items for match in scanned.matches), "扫描返回未授权对象")
                    eligible = {indexed.key for indexed in self.index.units if self.index.eligible(indexed, request.query)
                                and (self.candidate_filter is None or self.candidate_filter(indexed))}
                    matches = tuple(match for match in scanned.matches if match.key in eligible)
                    keys = lexical_family_order(tuple(hit.key for hit in hits), matches,
                        pattern_count=len(scan_request.patterns), combination=scan_request.combination)
                    literal_counts = {hit.key: hit.literal_matches for hit in hits}
                    hits = tuple(NativeHit(key, float(len(keys) - position), literal_counts.get(key, 0))
                                 for position, key in enumerate(keys))
                    hits = tuple(sorted(hits, key=lambda hit: -hit.literal_matches))
                    scan_complete = scanned.exhaustive
                    scan_reason = None if scanned.status == "COMPLETE" else "TEXT_SCAN_" + scanned.status
                except Exception:
                    # 可选扫描故障不能清空 BM25 命中；故障状态必须向调用方可见。
                    scan_complete, scan_reason = False, "TEXT_SCAN_FAILED"
        total = len(hits)
        if self.diversify_images:
            by_key = {hit.key: hit for hit in hits}
            hits = tuple(by_key[key] for key in self.distinct_images_first(by_key))
            logger.info("图片通道 | channel={} | hits={} | limit={} | truncated={} | top={} | duration_ms={:.1f}",
                        request.channel.channel_key, total, request.channel.limit, max(0, total - request.channel.limit),
                        [hit.key.stable_key[:12] for hit in hits[:6]], (monotonic() - started) * 1000)
        spec = request.channel.representation_spec
        return (ChannelShard(request.channel.channel_key, request.channel.signal_family,
            spec.space_id if spec else request.channel.kind.lower() + "/v1",
            "authorized-exact/" + request.channel.kind.lower() + "/v1",
            self.index.statistics_ref, snapshot, hits[:request.channel.limit],
            exhausted=scan_complete and len(hits) <= request.channel.limit, status_reason=scan_reason),)

    search_lexical = search_channel
    search_dense = search_channel
    search_multivector = search_channel
    search_near_duplicate = search_channel

    async def load_evidence(self, keys, scope, snapshot):
        await self.check(scope, snapshot)
        for key in keys:
            self.binding.check_owner(key.owner_binding_ref)
        items = tuple(self.items[key] for key in keys if key in self.items)
        return EvidenceBatch(items,
                             tuple((key, "EVIDENCE_NOT_IN_ALLOWED_VIEW") for key in keys if key not in self.items))

    async def persist_evidence(self, items):
        """仅在回执范围确定后写入不可变正文，避免逐个落盘未入选候选。"""
        if self.materialize is not None:
            for item in items:
                await self.materialize(item)

    async def revalidate(self, keys, scope, snapshot):
        await self.check(scope, snapshot)
        for key in keys:
            self.binding.check_owner(key.owner_binding_ref)
        return ValidationResult(tuple(key for key in keys if key in self.items),
                                tuple((key, "EVIDENCE_NOT_IN_ALLOWED_VIEW") for key in keys if key not in self.items))

    async def follow_relations_batch(self, requests, scope, snapshot):
        """在同一个冻结视图中一次核权，每个锚点独立分页、签发游标。"""
        await self.check(scope, snapshot)
        return tuple(self._relation_page(request) for request in requests)

    async def follow_relations(self, request, scope, snapshot):
        await self.check(scope, snapshot)
        return self._relation_page(request)

    def _relation_page(self, request):
        require(0 < request.limit <= 1000 and all(key in self.items for key in request.source_keys),
                "关联请求超出允许对象或分页预算")
        if self._relation_index is None:
            outgoing, incoming = {}, {}
            for index, edge in enumerate(self.relations):
                outgoing.setdefault(edge.source_key, []).append(index)
                incoming.setdefault(edge.target_key, []).append(index)
            self._relation_index = outgoing, incoming
        outgoing, incoming = self._relation_index

        def positions(keys, mapping):
            return {i for key in keys for i in mapping.get(key, ())}

        sources = set(request.source_keys)
        selected = positions(sources, outgoing)
        figures = sources.copy()
        for i in selected:
            edge = self.relations[i]
            if edge.relation_type.value in {"REFERS_TO", "CAPTION_OF"} or (
                    edge.relation_type.value == "PART_OF" and edge.basis == "EXPLICIT_TRANSCRIPTION_REGION"):
                figures.add(edge.target_key)
        parents = {self.relations[i].target_key for i in positions(figures, outgoing)
                   if self.relations[i].relation_type.value == "PART_OF"}
        selected.update(positions(figures, incoming))
        selected.update(i for i in positions(figures | parents, outgoing)
                        if self.relations[i].relation_type.value in {"HAS_ASSET", "PART_OF"})
        edges = sorted((self.relations[i] for i in selected), key=lambda edge: edge.relation_key)
        binding = self.cursor_binding(role="RELATION",
            query_hash=fingerprint(sorted(key.stable_key for key in sources)), mode="RELATION", order=["relation_key"])
        start = 0
        if request.cursor:
            decoded = self.codec.decode(request.cursor, expected=binding, now=int(self.clock().timestamp()))
            position = json.loads(decoded.position_json).get("last_key")
            positions = [i for i, edge in enumerate(edges) if edge.relation_key == position]
            require(len(positions) == 1, "关联游标位置无效")
            start = positions[0] + 1
        selected = edges[start:start + request.limit]
        exhausted = start + len(selected) == len(edges)
        continuation = None if exhausted else self.codec.encode(replace(binding,
            position_json=canonical_json({"last_key": selected[-1].relation_key})))
        return RelationPage(selected, exhausted, continuation)

    async def match_targets(self, keys, targets, scope, snapshot):
        await self.check(scope, snapshot)
        # 没有业务证明时保留 UNKNOWN，不调用模型逐条删候选。
        return tuple(CandidateTargetMatch(target.target_key, key, MatchStatus.UNKNOWN,
                     (), "app-target-policy/not-asserted") for target in targets for key in keys)
