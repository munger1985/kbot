"""Runtime 对浏览器的知识结果投影；不输出 App 存储句柄、授权快照或模型内部载荷。"""

from knowledge_algorithms.contracts.runtime import KnowledgeCompositionArtifact
from knowledge_algorithms.contracts.wire import decode, encode


def public_composition(value):
    composition = decode(KnowledgeCompositionArtifact, value)
    evidence = composition.evidence
    image_result_fields = {}
    visible = [hit.evidence_key for hit in evidence.primary_hits]
    uploaded = any(t.kind == "INPUT_IMAGE" for t in evidence.plan.targets)
    if (composition.answer and evidence.owner_binding_ref == "knowledge_retrieval"
            and evidence.mode.value == "RELEVANCE" and (composition.image_results_only or uploaded)):
        # 展示已引用的候选图；不改召回回执、用户数量或任何原生排序。
        sent_images = {p.evidence_key for p in composition.delivery.prepared if p.input_kind == "IMAGE"}
        promoted = [ref.evidence_key for ref in composition.answer.references
                    if ref.evidence_key in sent_images and (uploaded or ref.evidence_key not in visible)]
        visible = list(dict.fromkeys(promoted + visible))[:len(visible)]
    if composition.image_results_only:
        # 只有实际以图片形式送达、且被答案引用的主结果才标记为模型确认。
        cited = {entry.evidence_key for entry in composition.answer.references} if composition.answer else set()
        sent = {entry.evidence_key for entry in composition.delivery.prepared if entry.input_kind == "IMAGE"
                and composition.delivery.status == "SENT"}
        confirmed = sent & cited
        image_result_fields = {"image_results_only": True, "verified_image_keys": [
            key.stable_key for key in visible if key in confirmed]}
    image_count = composition.delivery.question_image_count
    return {
        "retrieval_ref": composition.retrieval_ref, "status": evidence.status,
        "reason": evidence.reason, "mode": evidence.mode.value, "continuation": evidence.continuation,
        "primary_hits": [{"key": key.stable_key, "rank": rank} for rank, key in enumerate(visible, 1)],
        **image_result_fields,
        "items": [{"key": item.key.stable_key, "kind": item.kind.value, "mime_type": item.mime_type,
                   "byte_count": item.byte_count, "locators": encode(item.locators), "text": None}
                  for item in evidence.evidence],
        "linked": [{"anchor_key": group.anchor_key.stable_key,
                    "linked_keys": [key.stable_key for key in group.linked_keys],
                    "manifest_status": group.manifest_status, "continuation": group.continuation,
                    "incomplete_reason": group.incomplete_reason,
                    "relations": [{"relation_type": edge.relation_type.value,
                                   "source_key": edge.source_key.stable_key,
                                   "target_key": edge.target_key.stable_key} for edge in group.relations]}
                   for group in evidence.groups],
        "channels": encode(evidence.channel_status), "model_delivery": composition.delivery.status,
        "delivered_count": len(composition.delivery.prepared) if composition.delivery.status == "SENT" else 0,
        **({"question_image_count": image_count} if image_count and composition.delivery.status == "SENT" else {}),
        **({"question_image_kind": composition.delivery.question_image_kind} if composition.delivery.question_image_kind else {}),
        "coverage_status": composition.answer.coverage_status if composition.answer else "INSUFFICIENT",
        "excluded": [{"key": key.stable_key, "reason": reason} for key, reason in composition.excluded],
        "selection": {"selected_keys": [key.stable_key for key in composition.context_selection.selected_evidence_keys],
                      "cost": encode(composition.context_selection.cost)},
    }
