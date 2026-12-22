"""KBot 通知事件目录；事件类型与投影动作由代码控制。"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


ProjectionStatus = Literal[
    "RUNNING", "WAITING_USER", "SUCCEEDED", "PARTIAL", "FAILED", "CANCELLED", "EXPIRED"
]


@dataclass(frozen=True, slots=True)
class NotificationEventDefinition:
    event_type: str
    producer_service: str
    category: Literal["ACTION_REQUIRED", "TASK", "RESULT", "SYSTEM"]
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    title: str
    notify: bool = True
    operation_status: ProjectionStatus | None = None
    work_item_action: str | None = None
    resolve_work_item: bool = False
    work_item_resolution: str = "COMPLETED"
    retention_days: int = 90
    allowed_channels: tuple[str, ...] = ("IN_APP",)
    read_permissions: tuple[str, ...] = ()


def _event(
    event_type: str,
    producer: str,
    category: Literal["ACTION_REQUIRED", "TASK", "RESULT", "SYSTEM"],
    severity: Literal["INFO", "WARNING", "CRITICAL"],
    title: str,
    **projection,
) -> NotificationEventDefinition:
    if producer == "aiops":
        projection.setdefault("read_permissions", ("aiops:use", "aiops:proposal:approve")
            if event_type == "aiops.proposal.review_required" else ("aiops:use",))
    return NotificationEventDefinition(
        event_type=event_type,
        producer_service=producer,
        category=category,
        severity=severity,
        title=title,
        **projection,
    )


_EVENTS = (
    _event("aiops.business_system.backup_ssh_host_changed", "aiops", "RESULT", "WARNING", "Oracle SSH 备份已暂停"),
    _event("aiops.business_system.offline", "aiops", "RESULT", "INFO", "业务系统已下线"),
    _event("aiops.business_system.reonline", "aiops", "RESULT", "INFO", "业务系统已重新上线"),
    _event("aiops.proposal.invalidated", "aiops", "RESULT", "WARNING", "AIOps 变更方案已失效", work_item_action="aiops.proposal.review", resolve_work_item=True, work_item_resolution="CANCELLED"),
    _event("aiops.diagnostic.input_cancelled", "aiops", "RESULT", "WARNING", "AIOps 人工交互已取消", work_item_action="aiops.run.input", resolve_work_item=True, work_item_resolution="CANCELLED"),
    _event("aiops.execution.unknown", "aiops", "RESULT", "CRITICAL", "AIOps 变更执行结果未知，需核验"),
    _event("aiops.execution.timed_out", "aiops", "RESULT", "WARNING", "AIOps 变更执行开始前已超时"),
    _event("aiops.output_job.started", "aiops", "TASK", "INFO", "AIOps 输出已排队", notify=False, operation_status="RUNNING"),
    _event("aiops.output_job.failed", "aiops", "RESULT", "WARNING", "AIOps 输出未完成", operation_status="FAILED"),
    _event("aiops.case.draft_ready", "aiops", "RESULT", "INFO", "诊断案例草稿已生成", operation_status="SUCCEEDED"),
    _event("agent.run.input_required", "agent-runtime", "ACTION_REQUIRED", "WARNING", "Agent 运行等待输入", operation_status="WAITING_USER", work_item_action="agent.run.input"),
    _event("agent.run.completed", "agent-runtime", "RESULT", "INFO", "Agent 运行完成", operation_status="SUCCEEDED", work_item_action="agent.run.input", resolve_work_item=True),
    _event("agent.run.failed", "agent-runtime", "RESULT", "WARNING", "Agent 运行失败", operation_status="FAILED", work_item_action="agent.run.input", resolve_work_item=True),
    _event("knowledge.ingestion.started", "knowledge-core", "TASK", "INFO", "知识处理已开始", operation_status="RUNNING"),
    _event("knowledge.ingestion.completed", "knowledge-core", "RESULT", "INFO", "知识处理完成", operation_status="SUCCEEDED"),
    _event("knowledge.ingestion.partial", "knowledge-core", "ACTION_REQUIRED", "WARNING", "知识处理部分完成", operation_status="PARTIAL", work_item_action="knowledge.ingestion.repair"),
    _event("knowledge.ingestion.failed", "knowledge-core", "RESULT", "WARNING", "知识处理失败", operation_status="FAILED", work_item_action="knowledge.ingestion.repair", resolve_work_item=True),
    _event("knowledge.collection.purge_completed", "knowledge-core", "RESULT", "INFO", "知识库删除完成", operation_status="SUCCEEDED"),
    _event("knowledge.collection.purge_failed", "knowledge-core", "RESULT", "WARNING", "知识库删除失败", operation_status="FAILED"),
    _event("data_query.schema.discovery_started", "data-query", "TASK", "INFO", "正在发现数据库对象", notify=False, operation_status="RUNNING"),
    _event("data_query.schema.selection_required", "data-query", "ACTION_REQUIRED", "WARNING", "请选择数据采集范围", operation_status="WAITING_USER", work_item_action="data_query.schema.select"),
    _event("data_query.schema.capture_started", "data-query", "TASK", "INFO", "正在采集数据库结构", notify=False, operation_status="RUNNING", work_item_action="data_query.schema.select", resolve_work_item=True),
    _event("data_query.schema.capture_progress", "data-query", "TASK", "INFO", "数据库结构采集中", notify=False, operation_status="RUNNING"),
    _event("data_query.schema.capture_completed", "data-query", "RESULT", "INFO", "数据库结构采集完成", operation_status="SUCCEEDED", work_item_action="data_query.schema.select", resolve_work_item=True),
    _event("data_query.schema.capture_partial", "data-query", "ACTION_REQUIRED", "WARNING", "数据库结构部分采集失败", operation_status="PARTIAL", work_item_action="data_query.schema.repair"),
    _event("data_query.schema.capture_failed", "data-query", "ACTION_REQUIRED", "WARNING", "数据库结构采集失败", operation_status="FAILED", work_item_action="data_query.schema.repair"),
    _event("data_query.semantic_model.generation_started", "data-query", "TASK", "INFO", "正在生成语义模型", notify=False, operation_status="RUNNING"),
    _event("data_query.semantic_model.generation_completed", "data-query", "RESULT", "INFO", "语义模型生成完成", operation_status="SUCCEEDED"),
    _event("data_query.semantic_model.generation_failed", "data-query", "RESULT", "WARNING", "语义模型生成失败", operation_status="FAILED"),
    _event("data_query.semantic_model.review_requested", "data-query", "ACTION_REQUIRED", "WARNING", "语义模型等待审核", work_item_action="data_query.semantic_model.review"),
    _event("data_query.semantic_model.returned", "data-query", "RESULT", "WARNING", "语义模型已退回修改", work_item_action="data_query.semantic_model.review", resolve_work_item=True),
    _event("data_query.semantic_model.published", "data-query", "RESULT", "INFO", "语义模型已发布", work_item_action="data_query.semantic_model.review", resolve_work_item=True),
    _event("data_query.semantic_model.retired", "data-query", "RESULT", "INFO", "语义模型已停用"),
    _event("data_query.validation.started", "data-query", "TASK", "INFO", "正在验证业务问题", notify=False, operation_status="RUNNING"),
    _event("data_query.validation.completed", "data-query", "RESULT", "INFO", "语义模型验证完成", operation_status="SUCCEEDED"),
    _event("data_query.validation.failed", "data-query", "RESULT", "WARNING", "语义模型验证失败", operation_status="FAILED"),
    _event("data_query.run.completed", "data-query", "RESULT", "INFO", "数据查询完成", operation_status="SUCCEEDED"),
    _event("data_query.run.failed", "data-query", "RESULT", "WARNING", "数据查询失败", operation_status="FAILED"),
    _event("model.catalog.archive_blocked", "model-serving", "ACTION_REQUIRED", "WARNING", "模型归档被引用阻止"),
    _event("model.catalog.delete_blocked", "model-serving", "ACTION_REQUIRED", "WARNING", "模型删除被引用阻止"),
    _event("model.runtime.reload_failed", "model-serving", "SYSTEM", "CRITICAL", "模型运行时重新加载失败"),
    _event("aiops.diagnostic.input_required", "aiops", "ACTION_REQUIRED", "WARNING", "AIOps 诊断等待补充证据", operation_status="WAITING_USER", work_item_action="aiops.run.input"),
    _event("aiops.diagnostic.input_resolved", "aiops", "TASK", "INFO", "AIOps 人工交互已处理", notify=False, work_item_action="aiops.run.input", resolve_work_item=True),
    _event("aiops.diagnostic.input_expired", "aiops", "RESULT", "WARNING", "AIOps 人工交互已过期", work_item_action="aiops.run.input", resolve_work_item=True, work_item_resolution="CANCELLED"),
    _event("aiops.situation.detected", "aiops", "SYSTEM", "WARNING", "数据库异常已确认"),
    _event("aiops.situation.escalated", "aiops", "SYSTEM", "CRITICAL", "数据库异常严重程度已升级"),
    _event("aiops.diagnosis.started", "aiops", "TASK", "WARNING", "AIOps 主动诊断已启动", operation_status="RUNNING"),
    _event("aiops.situation.recovered", "aiops", "RESULT", "INFO", "数据库异常已恢复"),
    _event("aiops.proposal.review_required", "aiops", "ACTION_REQUIRED", "WARNING", "AIOps 变更方案等待审批", work_item_action="aiops.proposal.review"),
    _event("aiops.proposal.approved", "aiops", "TASK", "INFO", "AIOps 变更方案已批准", work_item_action="aiops.proposal.review", resolve_work_item=True),
    _event("aiops.proposal.rejected", "aiops", "RESULT", "WARNING", "AIOps 变更方案已拒绝", work_item_action="aiops.proposal.review", resolve_work_item=True),
    _event("aiops.proposal.expired", "aiops", "RESULT", "WARNING", "AIOps 变更方案已过期", work_item_action="aiops.proposal.review", resolve_work_item=True, work_item_resolution="CANCELLED"),
    _event("aiops.execution.started", "aiops", "TASK", "INFO", "AIOps 变更开始执行"),
    _event("aiops.execution.succeeded", "aiops", "RESULT", "INFO", "AIOps 变更执行成功，效果待验证"),
    _event("aiops.execution.failed", "aiops", "RESULT", "CRITICAL", "AIOps 变更执行失败"),
    _event("aiops.execution.cancelled", "aiops", "RESULT", "WARNING", "AIOps 变更执行已取消"),
    _event("aiops.proposal.manual_result_recorded", "aiops", "RESULT", "INFO", "AIOps 人工执行结果已登记"),
    _event("aiops.knowledge.review_required", "aiops", "ACTION_REQUIRED", "WARNING", "AIOps 案例来源需要重新核验"),
    _event("aiops.report.ready", "aiops", "RESULT", "INFO", "AIOps 报告已生成", operation_status="SUCCEEDED"),
    _event("aiops.run.failed", "aiops", "RESULT", "WARNING", "AIOps 诊断失败", operation_status="FAILED", work_item_action="aiops.run.input", resolve_work_item=True),
)

EVENT_TYPES = MappingProxyType({item.event_type: item for item in _EVENTS})


def event_definition(event_type: str) -> NotificationEventDefinition:
    try:
        return EVENT_TYPES[event_type]
    except KeyError as exc:
        raise ValueError("NOTIFICATION_EVENT_TYPE_UNKNOWN") from exc
