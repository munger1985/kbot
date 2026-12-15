from decimal import Decimal, InvalidOperation
from enum import IntEnum, Enum
from typing import Any

class Status(IntEnum):
    """状态枚举"""
    ENABLED = 1
    DISABLED = 0

class ParserEngine(str, Enum):
    """解析器引擎枚举"""
    TEXT = "text"
    SQL = "sql"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"

class DbType(str, Enum):
    """Database type enumeration."""
    ORACLE = "oracle"
    MYSQL = "mysql"
    POSTGRESQL = "postgresql"

class IntentType(str, Enum):
    # --- 1. 快捷响应轨 (Direct Response) ---
    CHITCHAT = "chitchat"           # 问候、情感交流
    OFF_TOPIC = "off_topic"         # 拒答、敏感词拦截
    SYSTEM_CMD = "system_command"   # 系统元指令 (清空记忆、设置参数)

    # --- 2. 复杂任务轨 (Planning Required) ---
    # 将原本的 BUSINESS 拆分为：
    KNOWLEDGE_QUERY = "knowledge_query" # 问文：基于知识库的检索 (RAG)
    DATA_ANALYSIS = "data_analysis"     # 问数：涉及 SQL、图表、计算 (Text2SQL)
    TASK_EXECUTION = "task_execution"   # 执行：如“生成报告”、“导出文件”、“发送邮件”
    
    # --- 3. 混合/模糊轨 ---
    COMPLEX_HYBRID = "complex_hybrid"   # 综合：既要问数又要问文，或需要多步推理
    AMBIGUOUS = "ambiguous"             # 模糊：信息不足，需要 Agent 反问（Clarification）

class PacketType(str, Enum):
    METADATA = "metadata"      # 元数据，包含会话 ID、消息 ID 等
    THOUGHT = "thought"       # 思考流
    ANSWER = "answer"         # 最终回复（给用户看）
    SQL_RESULTS = "sql_results" # 结构化 SQL 结果
    DOC_RESULTS = "doc_results" # 文档检索结果
    GRAPH_RESULTS = "graph_results" # 图谱检索结果
    METRIC_RESULTS = "metric_results" # 数据库指标查询结果
    MONITOR_RESULTS = "monitor_results" # Prometheus 指标查询结果
    CALL = "call"             # 工具调用状态
    CHART = "chart"           # 受控语义图表
    ERROR = "error"           # 错误信息
    DONE = "done"             # 结束信号
    WARNING = "warning"       # 警告信息（运维Agent使用）
    REQUIRE_APPROVAL = "require_approval"  # 需要人工审批（运维Agent高危操作门禁）
    WAIT_FOR_USER = "wait_for_user"  # HITL: Agent 需要用户输入（携带 request_id + 表单定义）
    ACTION_ITEMS = "action_items"  # 结构化自愈变更建议（含 SQL + 影响分析 + 回滚方案）
    VERIFICATION_RESULTS = "verification_results"  # 自愈验证结果
    CONFIRM_ACTION = "confirm_action"             # HITL: 逐条确认变更命令

class AgentCategory(IntEnum):
    """Agent category enumeration."""
    BUSINESS = 1    # 通用业务智能体
    OPS = 2         # 运维智能体

class ChunkType(str, Enum):
    """Knowledge chunk type enumeration."""
    TEXT = "text"
    TABLE = "table"
    PICTURE = "picture"
    HEADING = "heading"

class FeedbackType(IntEnum):
    """Feedback type enumeration."""
    NEUTRAL = 0
    POSITIVE = 1
    NEGATIVE = -1

class FileStatus(IntEnum):
    """File status enumeration."""
    UPLOADED = 1
    PENDING_APPROVE = 2
    APPROVED = 3
    REJECTED = 4
    PARSING = 5
    PARSED = 6
    FAILED = 7
    ARCHIVED = 8

class ProcessPriority(IntEnum):
    """Process priority enumeration."""
    HIGH = 3
    MEDIUM = 2
    LOW = 1

class SecurityLevel(IntEnum):
    """Security level enumeration."""  # Fixed incorrect comment from original
    LOW = 1
    MEDIUM = 2
    HIGH = 3

class KbCategory(IntEnum):
    """Knowledge base category enumeration."""
    KBOT = 1
    IMAGE_SEARCH = 2
    GEN_REPORT = 3
    TRANSLATE = 4
    SUMMARY = 5

class KbStatus(IntEnum):
    """Knowledge base status enumeration."""
    DISABLED = 0
    ENABLED = 1
    ARCHIVED = 2

class ModelCategory(IntEnum):
    """Model category enumeration."""
    LLM = 1
    TXT_EMBEDDING = 2
    IMG_EMBEDDING = 3
    VLM = 5
    OCR = 6
    IMAGE_GENERATION = 8

class PromptCategory(IntEnum):
    """Prompt category enumeration."""
    SYSTEM_PROMPT = 1
    PROMPT_TEMPLATE = 2
    AGENT_PROMPT = 3

class SplitStrategy(IntEnum):
    """Split strategy enumeration."""
    FIXED_SIZE = 1
    DOC_STRUCTURE = 2
    PAGE = 3
    SEMANTIC = 4
    ROW = 5

class AgentStatus(IntEnum):
    """Agent status enumeration."""
    DISABLED = 0
    ENABLED = 1
    ARCHIVED = 2

class MCPToolType(Enum):
    """MCP tool type enumeration."""
    KB_SEARCH = "kb_search"
    FUNCTION_CALL = "function_call"
    INTERNET_SEARCH = "internet_search"
    AGENT_CALL = "agent_call"
    CODE_EXECUTION = "code_execution"
    
class KBSearchType(IntEnum):
    """Knowledge base search type enumeration."""
    VECTOR = 1
    FULLTEXT = 2
    SUMMARY = 3
    GRAPH = 4

class AccessorType(IntEnum):
    """Accessor type enumeration."""
    USER = 1
    SERVICE = 2

class FileCategory(IntEnum):
    """File category enumeration."""
    TEXT = 1
    IMAGE = 2
    AUDIO = 3
    VIDEO = 4
    OTHER = 5

class EmbeddingProvider(str, Enum):
    """Supported embedding service provider enumeration."""
    LOCAL_BGE = "local_bge"
    LOCAL_QWEN = "local_qwen"
    API_QWEN = "api_qwen"
    CHATGPT = "chatgpt"
    OCI = "oci"

class LLMProvider(str, Enum):
    """Supported LLM provider enumeration."""
    LOCAL_DEEPSEEK = "local_deepseek"
    API_DEEPSEEK = "api_deepseek"
    API_QWEN = "api_qwen"
    CHATGPT = "chatgpt"
    OCI = "oci"


LOCAL_LLM_PROVIDERS = frozenset({LLMProvider.LOCAL_DEEPSEEK.value})


def is_local_llm_provider(provider: str | None) -> bool:
    """判断是否为客户近端部署的 LLM。走 OpenAI 兼容 HTTP，不是进程内加载。"""
    return str(provider or "").strip().lower() in LOCAL_LLM_PROVIDERS

class VisualEmbeddingProvider(str, Enum):
    """Supported visual embedding model provider enumeration."""
    LOCAL_QWEN = "local_qwen"

class VLMProvider(str, Enum):
    """Supported VLM provider enumeration."""
    API_QWEN = "api_qwen"
    CHATGPT = "chatgpt"
    OCI_GEMINI = "oci_gemini"

class OCRProvider(str, Enum):
    """由 Model Serving 托管、供业务图片文字提取使用的 OCR 提供方。"""

    LOCAL_RAPIDOCR = "local_rapidocr"
    LOCAL_EASYOCR = "local_easyocr"
    LOCAL_TESSERACT = "local_tesseract"
    API_DEEPSEEK_OCR = "api_deepseek_ocr"


class ImageGenerationProvider(str, Enum):
    """由独立图像生成进程托管的提供方。"""

    OCI = "api_oci_image"

# OCR 引擎中文标签映射
OCR_ENGINE_LABELS: dict[str, str] = {
    "local_rapidocr": "RapidOCR",
    "local_easyocr": "EasyOCR",
    "local_tesseract": "Tesseract OCR",
    "api_deepseek_ocr": "DeepSeek OCR",
}

# Service type enumeration
class ServiceType(str, Enum):
    INTERNAL = "internal"    # Internal service
    EXTERNAL = "external"    # External service
    THIRD_PARTY = "third_party"  # Third-party service

# API Key status enumeration
class APIKeyStatus(str, Enum):
    ACTIVE = "active"
    REVOKED = "revoked"
    EXPIRED = "expired"
    SUSPENDED = "suspended"

# User Token status enumeration
class UserTokenStatus(str, Enum):
    ACTIVE = "active"
    REVOKED = "revoked"
    EXPIRED = "expired"
    LOGGED_OUT = "logged_out"


_MODEL_CATEGORY_ALIASES = {
    "EMBEDDING": ModelCategory.TXT_EMBEDDING,
    "TEXT_EMBEDDING": ModelCategory.TXT_EMBEDDING,
    "IMAGE_EMBEDDING": ModelCategory.IMG_EMBEDDING,
    "VISUAL_EMBEDDING": ModelCategory.IMG_EMBEDDING,
    "IMAGE": ModelCategory.IMAGE_GENERATION,
    "IMAGE_GENERATION": ModelCategory.IMAGE_GENERATION,
}


def coerce_model_category(value: Any) -> ModelCategory | None:
    """把目录类别规范成 ModelCategory；无法识别时返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, ModelCategory):
        return value
    if isinstance(value, (int, float, Decimal)):
        try:
            return ModelCategory(int(value))
        except ValueError:
            return None
    text = str(value).strip().upper()
    if not text:
        return None
    try:
        return ModelCategory[text]
    except KeyError:
        pass
    aliased = _MODEL_CATEGORY_ALIASES.get(text)
    if aliased is not None:
        return aliased
    try:
        return ModelCategory(int(Decimal(text)))
    except (InvalidOperation, ValueError, TypeError):
        return None


def is_enabled_model_status(value: Any) -> bool:
    """判断模型是否处于已启用生命周期（ACTIVE / ENABLED / Status.ENABLED）。"""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, Status):
        return value is Status.ENABLED
    if isinstance(value, (int, float, Decimal)):
        try:
            return int(value) == int(Status.ENABLED)
        except (TypeError, ValueError):
            return False
    text = str(value).strip().upper()
    if text in {"ACTIVE", "ENABLED"}:
        return True
    try:
        return int(Decimal(text)) == int(Status.ENABLED)
    except (InvalidOperation, ValueError, TypeError):
        return False
