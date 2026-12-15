"""将问题编译成受限检索合同；规划器不接触候选、重排或裁掉证据。"""

import json
from dataclasses import dataclass
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from knowledge_algorithms.contracts.query import QueryInput, QueryMode, Predicate, OrderBy
from knowledge_algorithms.contracts.errors import require
from platform_core.contracts.knowledge_app import KnowledgePredicate, KnowledgeOrder


TEXT_OUTPUT_TYPES = frozenset({"TEXT", "TABLE"})


@dataclass(frozen=True, slots=True)
class PlannedImageLookup:
    """只返回候选图和出处，不把外观核验当成检索的前置条件。"""
    query: QueryInput


class KnowledgeQueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["RELEVANCE", "FILTERED_ORDER", "EXHAUSTIVE"]
    requested_count: int = Field(ge=1, le=100)
    output_types: list[Literal["TEXT", "FIGURE", "PHOTO", "TABLE", "PAGE", "REGION", "MIXED"]]
    text: str | None
    combination: Literal["ANY", "ALL", "COMPOSED"] | None
    predicates: list[KnowledgePredicate] = Field(max_length=20)
    order_by: list[KnowledgeOrder] = Field(max_length=4)
    image_action: Literal["FIND", "VERIFY", "EXPLAIN"] | None = None

    def compile(self, handles, *, independent_modalities=False):
        ordering = tuple(OrderBy(row.field, row.descending) for row in self.order_by)
        if ordering and ordering[-1].field != "stable_key":
            ordering += (OrderBy("stable_key", False),)
        combination = self.combination
        if independent_modalities and handles:
            if self.mode != "RELEVANCE":
                handles, combination = (), None
            elif len(handles) == 1:
                combination = None
            elif len(handles) > 1 and combination in {None, "COMPOSED"}:
                # 联合看图由回答模型执行；检索只提供各图独立召回的候选。
                combination = "ANY"
        return QueryInput(QueryMode(self.mode), self.requested_count, tuple(self.output_types),
            text=self.text, image_handles=tuple(handles), combination=combination,
            predicates=tuple(Predicate(row.field, row.operator, row.value) for row in self.predicates),
            order_by=ordering)


class VisualKnowledgeQueryPlan(KnowledgeQueryPlan):
    transcription_requested: bool = False


@dataclass(frozen=True, slots=True)
class PlannedImageQuery:
    query: QueryInput
    transcription_requested: bool


async def plan_knowledge_query(*, text, image_handles, model, prompt, client, auth_context,
                               independent_modalities=False, classify_transcription=False, original_question=None):
    require(type(model.get("max_tokens")) is int and model["max_tokens"] > 0,
            "知识规划缺少冻结模型技术上限")
    text_input = independent_modalities and not image_handles
    if text_input:
        prompt += (
            "\n本轮没有提问图片，但输入模态与结果模态是两回事。"
            "用户明确要查找或展示库内图片时，按要求选择对应图片类型；"
            "要求同时提供正文和图片时，同时选择所需的文字和图片类型。"
            "仅提到图片或图号、但没有要求返回图片时，默认只查 TEXT 和 TABLE。"
            "普通解释、计算和追问只选 TEXT 和 TABLE，不因来源是 PDF 而选择图片。"
            "图文混合需求须列出具体图片类型和文字类型，不使用 MIXED 代替。"
            "仅找图、展示图片或出处时 image_action=FIND，主题描述本身不是核验要求。"
            "需要逐项确认画面条件是否成立时填 VERIFY；需要解释、比较、读图推理时填 EXPLAIN，"
            "并同时返回文字与具体图片类型。非图片任务填 null。"
            "相关性检索必须给出保留用户限制的文本检索词。"
        )
    if independent_modalities and image_handles:
        prompt += ("\n当前是带用户附件的问答。text 只填写问题中可用于知识库检索的主题词；"
                   "如果只是请解释图片且没有可检索主题，text=null，不把“图中是什么”等指代语当检索词。"
                   "联合理解图片由回答模型完成，检索只提供独立召回候选；如无需全部输入同时覆盖，使用 ANY。")
    schema = VisualKnowledgeQueryPlan if classify_transcription and image_handles else KnowledgeQueryPlan
    if schema is VisualKnowledgeQueryPlan:
        prompt += ("\n仅当用户明确只要求读取、识别或逐字转写图片文字时，transcription_requested=true；"
                   "如还要求判断方法、解释流程、解读图表或进行推理，一律填 false。")
    question_data = {"question": text, "image_count": len(image_handles), "schema": schema.model_json_schema()}
    if independent_modalities and image_handles:
        question_data["image_source"] = "CURRENT_TURN_ATTACHMENTS"
        prompt += ("\n查找附件原图、完整图、相似图或只提供局部图片和简短标题时，image_action=FIND；"
                   "核对画面时填 VERIFY；图文联合解读填 EXPLAIN。以上均须包含 FIGURE。"
                   "仅定位截图中的文字段落时选 TEXT，image_action=null。")
        prompt += "\n有 image_source 时，图片指本轮实际附件，不从其他回答或来源推断图片主题。"
    if text_input and original_question and original_question != text:
        question_data["original_question"] = original_question
        prompt += "\n有 original_question 时，结果类型、数量及顺序优先遵循原问题，question 用于补足上下文。"
    response = await client.json("POST", "/internal/v1/chat/completions", auth_context=auth_context,
        payload={"model_id": model["model_id"], "max_tokens": model["max_tokens"], "stream": False,
            "response_format": {"type": "json_object"}, "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(question_data, ensure_ascii=False)}]})
    raw = response["choices"][0]["message"]["content"]
    require(type(raw) is str, "知识规划模型未返回 JSON 文本")
    plan = schema.model_validate_json(raw)
    if independent_modalities and image_handles and plan.mode == "RELEVANCE" and plan.image_action:
        outputs = list(dict.fromkeys([*plan.output_types, "FIGURE"]))
        if plan.image_action == "EXPLAIN" and "TEXT" not in outputs:
            outputs.append("TEXT")
        plan = plan.model_copy(update={"output_types": outputs})
    if text_input:
        output_types = list(dict.fromkeys(plan.output_types)) or ["TEXT", "TABLE"]
        # MIXED 是不限制类型的通配符，非明确找图信号；精确筛选仍按原合同执行。
        if plan.mode == "RELEVANCE" and "MIXED" in output_types:
            output_types = list(dict.fromkeys(
                [kind for kind in output_types if kind != "MIXED"] + ["TEXT", "TABLE"]))
        if plan.mode == "RELEVANCE" and "PHOTO" in output_types and "FIGURE" not in output_types:
            # PDF 内嵌照片也以 FIGURE 入索引。只扩展语义召回候选，不改精确类型筛选。
            output_types.append("FIGURE")
        if (plan.image_action == "EXPLAIN" and plan.mode == "RELEVANCE"
                and set(output_types).isdisjoint(TEXT_OUTPUT_TYPES)):
            output_types.append("TEXT")
        plan = plan.model_copy(update={"output_types": output_types, "combination": None,
            "text": ((plan.text or "").strip() or text) if plan.mode == "RELEVANCE" else None})
    query = plan.compile(image_handles, independent_modalities=independent_modalities)
    if (text_input and plan.image_action == "FIND"
            and set(query.output_types).isdisjoint(TEXT_OUTPUT_TYPES | {"MIXED"})):
        return PlannedImageLookup(query)
    return PlannedImageQuery(query, plan.transcription_requested) if isinstance(plan, VisualKnowledgeQueryPlan) else query
