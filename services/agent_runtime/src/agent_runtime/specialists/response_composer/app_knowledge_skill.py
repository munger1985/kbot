"""正式 App 证据 Composer Skill；主结果、模型交付和最终引用分别记录。"""

import inspect
import json
from dataclasses import replace
from knowledge_algorithms.contracts.errors import require
from knowledge_algorithms.contracts.runtime import AppRetrievalArtifact, KnowledgeCompositionArtifact
from knowledge_algorithms.contracts.wire import decode, encode
from knowledge_algorithms.retrieval.selection import PayloadCost
from agent_runtime.application.knowledge_query import TEXT_OUTPUT_TYPES
from agent_runtime.runtime import SkillArtifact, SkillResult
from agent_runtime.adapters.knowledge_context import owner_app_id
from agent_runtime.application.knowledge_image_query import image_source_question


def _answer_question(context):
    """追问保留用户给出的条件；不把历史回答或旧引用当作本轮证据。"""
    raw = context.original_input
    snapshot = context.config_snapshot
    if owner_app_id(context) != "knowledge_retrieval" or (snapshot.get("client_metadata") or {}).get("query_images"):
        return raw
    required = (snapshot.get("route") or {}).get("context_required")
    rewrite = next((item.payload for item in reversed(context.input_artifacts)
                    if item.artifact_type == "CONTEXT_REWRITE"), None)
    if required is False or not rewrite or rewrite.get("ambiguity"):
        return raw
    standalone = rewrite.get("standalone_query") or raw
    if not required and standalone == raw and not rewrite.get("resolved_references"):
        return raw

    memory = (snapshot.get("conversation") or {}).get("context") or {}
    history = []
    # 沿用问题合同的长度上限，按最近优先选取完整轮次，避免截断数值或单位。
    remaining = 32000 - len(raw) - len(standalone)
    for item in reversed(memory.get("recent_items") or []):
        if item.get("role") != "USER":
            continue
        text = (item.get("content") or {}).get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        if len(text) > remaining:
            break
        history.append(text)
        remaining -= len(text)
    if not history and standalone == raw:
        return raw
    return (
        "以下是用户情境，不是知识库证据。仅使用与当前问题有关的条件，按时间顺序应用更正，"
        "以本轮原话为准。改写仅辅助理解指代，规则依据仍须引用本轮文档。\n"
        + json.dumps({"此前用户输入": history[::-1], "改写": standalone, "本轮原话": raw}, ensure_ascii=False)
    )


class AppKnowledgeComposerSkill:
    def __init__(self, *, composer_factory, content_port_factory, question_images_factory=None, question_ocr_reader=None):
        self.composer_factory, self.content_port_factory = composer_factory, content_port_factory
        self.question_images_factory = question_images_factory
        self.question_ocr_reader = question_ocr_reader

    async def execute(self, context, *, on_preview=None):
        candidates = [item for item in context.input_artifacts if item.artifact_type == "RETRIEVAL_EVIDENCE"]
        require(len(candidates) == 1, "Composer 必须消费唯一正式证据 Artifact")
        payload = candidates[0].payload
        wrapper = decode(AppRetrievalArtifact, payload)
        artifact = wrapper.evidence
        configuration = context.config_snapshot["app_knowledge"]
        require(artifact.run_ref == str(context.run_id) and artifact.turn_ref == str(configuration["turn_ref"])
                and artifact.evidence_set.owner_binding_ref == owner_app_id(context), "证据跨 App/Run/Turn")
        port = self.content_port_factory(context, payload["retrieval_ref"], artifact.evidence_set)
        search_only = configuration.get("search_only", False)
        models = context.config_snapshot["agent"].get("models") or {}
        # 仅有 OCR 时，也能用已读出的截图线索和正文证据交给文本回答模型。
        text_only = bool(wrapper.image_text_phrases and not models.get("query_vlm"))
        model_input = {}
        if self.question_images_factory is not None and not search_only and not text_only and owner_app_id(context) == "knowledge_retrieval":
            images = await self.question_images_factory(context)
            if images:
                ocr_model = models.get("query_ocr")
                # 正文寻源已在检索前读图；视觉回答无需再次 OCR。同样保留纯 OCR 和逐字转写路径。
                already_read = bool(not wrapper.transcription_requested and (
                    wrapper.image_text_phrases or wrapper.transcription_requested is False and models.get("query_vlm")))
                if ocr_model is not None and self.question_ocr_reader is not None and not already_read:
                    images = await self.question_ocr_reader(context, images)
                    model_input["ocr_model_snapshot_ref"] = ocr_model["config_fingerprint"]
                    model_input["transcription_requested"] = bool(wrapper.transcription_requested)
                model_input["question_images"] = images
        budget = decode(PayloadCost, configuration["payload_budget"])
        metadata = context.config_snapshot.get("client_metadata") or {}
        image_results_only = False
        if owner_app_id(context) == "knowledge_retrieval" and not metadata.get("query_images"):
            outputs = set(wrapper.output_types or ())
            visual_results = bool(outputs - TEXT_OUTPUT_TYPES - {"MIXED"})
            image_results_only = visual_results and not (outputs & (TEXT_OUTPUT_TYPES | {"MIXED"}))
            text_only = not visual_results or not models.get("query_vlm")
            # 没有看图模型时保留受控的图片主结果，不让纯文本模型代替看图。
            search_only = search_only or (image_results_only and (text_only or bool(wrapper.image_lookup_only)))
        snapshot_ref = configuration["model_snapshot_ref"]
        if text_only:
            text_model = models.get("composer_llm")
            require(bool(text_model), "纯文字知识问答缺少冻结的文本回答模型")
            snapshot_ref = text_model["config_fingerprint"]
            budget = replace(budget, images=0)
        composer = self.composer_factory(context, text_only=text_only)
        if inspect.isawaitable(composer):
            composer = await composer
        preview = {"on_preview": on_preview} if on_preview is not None else {}
        result = await composer.compose(run_ref=artifact.run_ref, turn_ref=artifact.turn_ref,
            model_snapshot_ref=snapshot_ref, evidence_set=artifact.evidence_set,
            content_port=port, question=image_source_question(_answer_question(context), wrapper.image_text_phrases), budget=budget,
            search_only=search_only, image_results_only=image_results_only, **model_input, **preview)
        value = KnowledgeCompositionArtifact(wrapper.retrieval_ref, artifact.evidence_set, result.delivery,
            result.answer, result.labels, result.excluded, result.selection, image_results_only=image_results_only or None)
        # 组合结果交给 Runtime 的任务结果流程；交付与引用审计已由 Composer 单独记录。
        return SkillResult(artifact=SkillArtifact(artifact_type="KNOWLEDGE_COMPOSITION",
            schema_version="knowledge.composition.v1", payload=encode(value)))
