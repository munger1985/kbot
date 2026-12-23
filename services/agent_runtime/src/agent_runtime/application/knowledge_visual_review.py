"""只在冻结回执内核验候选，选中编号不等于已确认的答案引用。"""

import asyncio
from dataclasses import replace
import time

from loguru import logger

from knowledge_algorithms.contracts.errors import require
from knowledge_algorithms.contracts.runtime import DeliveredEvidence, ModelEvidenceDelivery
from knowledge_algorithms.retrieval.selection import EvidenceGroup, PayloadCost, PayloadUnit


REVIEW_BATCH = 4
REVIEW_ROUNDS = 3
REVIEW_SECONDS = 12
REVIEW_CALL_SECONDS = 6


def image_candidates(manifests, items, costs):
    """以图像主命中为先，关系中的资产可以补位，不让投影、原节点和资产重复入模。"""
    seen, keys = set(), []
    anchors = [group.anchor_key for group in manifests]
    linked = [key for group in manifests for key in group.linked_keys]
    for key in (*anchors, *linked):
        if key in costs and costs[key].images and items[key].content_hash not in seen:
            keys.append(key)
            seen.add(items[key].content_hash)
    return keys


def visual_groups(manifests, items, available, preferred, *, image_results_only, primary_images):
    """图和对应图注相邻，关联正文独立计费。某段正文过大时仍可交付原图。"""
    groups, seen, hashes = [], set(), set()

    def append(key):
        if key not in available or key in seen:
            return
        if available[key].images:
            digest = items[key].content_hash
            if digest in hashes:
                return
            hashes.add(digest)
        seen.add(key)
        groups.append(EvidenceGroup(key.stable_key, key, (PayloadUnit(key, available[key]),)))

    if preferred is not None:
        append(preferred)
    for group in sorted(manifests, key=lambda g: preferred not in (g.anchor_key, *g.linked_keys)):
        if group.anchor_key not in available:
            continue
        if image_results_only and group.anchor_key not in primary_images:
            continue
        append(group.anchor_key)
        for key in group.linked_keys:
            if key in available and not available[key].images:
                append(key)
    if not image_results_only:
        for group in manifests:
            if group.anchor_key in available:
                for key in group.linked_keys:
                    append(key)
    return groups


async def review_images(*, candidates, costs, budget, load, materialized, port,
                        gateway, recorder, run_ref, turn_ref, model_snapshot_ref, question,
                        question_images, excluded):
    """只提升高置信候选。失败、低置信或超时不作为排除条件。"""
    started = time.monotonic()
    stop = started + REVIEW_SECONDS
    remaining = list(candidates)
    for index in range(REVIEW_ROUNDS):
        keys = []
        cost = PayloadCost(0, 0, 0)
        for key in remaining:
            value = costs[key]
            combined = PayloadCost(cost.tokens + value.tokens, cost.images + 1, cost.byte_count + value.byte_count)
            if not combined.fits(budget):
                continue
            keys.append(key)
            cost = combined
            if len(keys) >= REVIEW_BATCH:
                break
        if not keys or time.monotonic() >= stop:
            break
        remaining = [key for key in remaining if key not in keys]
        try:
            async with asyncio.timeout(max(0, stop - time.monotonic())):
                await load(keys)
                loaded = tuple(key for key in keys if key in materialized)
                if not loaded:
                    continue
                valid = set(await port.revalidate(loaded))
        except TimeoutError:
            logger.warning("图片核验读取超时 | run_id={} | round={}", run_ref, index + 1)
            return None
        require(valid <= set(loaded), "核验返回未请求的身份")
        for key in set(loaded) - valid:
            costs.pop(key)
            materialized.pop(key)
            excluded.append((key, "ACCESS_REVOKED_BEFORE_REVIEW"))
        batch = tuple(materialized[key] for key in loaded if key in valid)
        if not batch or time.monotonic() >= stop:
            continue
        prepared = tuple(DeliveredEvidence(v.item.key, f"V{n}", v.item.content_hash, "IMAGE", v.cost)
                         for n, v in enumerate(batch, 1))
        delivery = ModelEvidenceDelivery(run_ref, model_snapshot_ref, "PREPARED", prepared, None)
        await recorder.record(run_ref, turn_ref, "MODEL_EVIDENCE_DELIVERY", delivery)
        status = "UNKNOWN_DELIVERY"
        picked = None
        try:
            async with asyncio.timeout(min(REVIEW_CALL_SECONDS, max(0, stop - time.monotonic()))):
                picked = await gateway.verify_candidates(question=question, question_images=question_images,
                    candidates=batch, model_snapshot_ref=model_snapshot_ref, timeout=REVIEW_CALL_SECONDS)
            status = "SENT"
        except Exception as exc:
            logger.warning("图片核验降级 | run_id={} | round={} | error_type={} | elapsed_ms={:.1f}",
                           run_ref, index + 1, type(exc).__name__, (time.monotonic() - started) * 1000)
            return None
        finally:
            delivery = replace(delivery, status=status, sent_at=int(time.time()) if status == "SENT" else None)
            await recorder.record(run_ref, turn_ref, "MODEL_EVIDENCE_DELIVERY", delivery)
        if picked not in valid:
            picked = None
        logger.info("图片核验 | run_id={} | round={} | ranks={} | selected_rank={} | elapsed_ms={:.1f}",
                    run_ref, index + 1, [candidates.index(v.item.key) + 1 for v in batch],
                    candidates.index(picked) + 1 if picked else None, (time.monotonic() - started) * 1000)
        if picked is not None:
            return picked
    return None
