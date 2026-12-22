"""把指标、事件、日志、数据库和人工 Artifact 归一为可引用事实。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any

from aiops_agent.contracts.diagnosis import EvidenceFact, EvidenceIndex
from aiops_agent.domain.evidence import summarize_numeric_trend
from aiops_agent.domain.evidence.observations import parse_numeric_sample


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text_chunks(
    value: str,
    *,
    chunk_size: int = 1600,
    max_chunks: int = 4,
) -> tuple[str, ...]:
    text = value.strip()
    return tuple(
        text[offset : offset + chunk_size]
        for offset in range(0, min(len(text), chunk_size * max_chunks), chunk_size)
    )


def _fact(
    *,
    artifact_id: str,
    pointer: str,
    source_type: str,
    source_group_id: str,
    target_id: str,
    fact_type: str,
    value: Any,
    summary: str,
    unit: str | None = None,
    dimensions: dict[str, str] | None = None,
    window_start=None,
    window_end=None,
    captured_at=None,
    quality_flags: tuple[str, ...] = (),
    trust_level: str = "SOURCE_VERIFIED",
) -> EvidenceFact:
    basis = {
        "artifact_id": artifact_id,
        "pointer": pointer,
        "value": value,
        "fact_type": fact_type,
    }
    return EvidenceFact(
        fact_id=_digest(basis),
        source_artifact_id=artifact_id,
        source_json_pointer=pointer,
        source_type=source_type,
        source_group_id=source_group_id,
        trust_level=trust_level,
        target_id=target_id,
        observed_subject=target_id,
        metric_or_fact_type=fact_type,
        value=value,
        unit=unit,
        dimensions=dimensions or {},
        window_start=window_start,
        window_end=window_end,
        captured_at=captured_at,
        quality_flags=quality_flags,
        fact_summary=summary[:2000],
    )


def normalize_evidence_artifacts(
    artifacts: tuple[dict[str, Any], ...],
    *,
    target_id: str,
    max_facts: int | None = None,
) -> EvidenceIndex:
    facts: list[EvidenceFact] = []
    gaps: list[dict[str, Any]] = []
    expanded: list[dict[str, Any]] = []
    for artifact in artifacts:
        if (
            artifact["schema_version"]
            == "DIAGNOSIS_EVIDENCE_COLLECTION.v1"
        ):
            for index, result in enumerate(
                artifact["payload"].get("results", [])
            ):
                expanded.append(
                    {
                        "artifact_id": artifact["artifact_id"],
                        "schema_version": "DATABASE_DIAGNOSTIC_RESULT.v1",
                        "payload": result,
                        "_pointer_prefix": f"/results/{index}",
                    }
                )
        elif artifact["schema_version"] == "HITL_OUTCOME.v1":
            submission = artifact["payload"].get("submission")
            if submission:
                for index, result in enumerate(
                    submission.get("results", [])
                ):
                    expanded.append(
                        {
                            "artifact_id": artifact["artifact_id"],
                            "schema_version": (
                                "USER_PROVIDED_DB_RESULT.v1"
                            ),
                            "payload": result,
                            "_pointer_prefix": (
                                f"/submission/results/{index}"
                            ),
                        }
                    )
            elif artifact["payload"].get("gap_code"):
                gaps.append(
                    {
                        "code": artifact["payload"]["gap_code"],
                        "detail": "用户人工诊断数据未提供",
                        "retryable": False,
                    }
                )
        elif artifact["schema_version"] == "EVIDENCE_INDEX.v1":
            expanded.append(artifact)
        else:
            expanded.append(artifact)
    for artifact in expanded:
        schema = artifact["schema_version"]
        payload = artifact["payload"]
        artifact_id = artifact["artifact_id"]
        if schema == "KNOWLEDGE_CITATION_PACK.v1":
            if payload.get("gap_code"):
                gaps.append(
                    {
                        "code": payload["gap_code"],
                        "detail": "运维知识检索覆盖或排序有限，不代表没有匹配资料",
                        "knowledge_coverage": payload.get("knowledge_coverage", {}),
                        "retryable": True,
                    }
                )
            for citation_index, citation in enumerate(
                payload.get("citations", [])
            ):
                items = citation.get("items", [])
                summary_parts = []
                for item in items[:5]:
                    evidence = item.get("evidence", {})
                    text = (
                        evidence.get("retrieval_text")
                        or evidence.get("content_text")
                        or ""
                    )
                    if text:
                        summary_parts.append(str(text)[:400])
                summary = str(citation.get("quote") or "；".join(summary_parts) or "知识库引用")
                pointer = f"/citations/{citation_index}"
                facts.append(
                    EvidenceFact(
                        fact_id=_digest(
                            {
                                "artifact_id": artifact_id,
                                "pointer": pointer,
                                "citation": citation,
                            }
                        ),
                        source_artifact_id=artifact_id,
                        source_json_pointer=pointer,
                        source_type="KNOWLEDGE_CITATION",
                        source_group_id=f"knowledge:{artifact_id}",
                        trust_level="KNOWLEDGE_CITATION",
                        target_id=target_id,
                        observed_subject="product-knowledge",
                        metric_or_fact_type="knowledge.sop",
                        value={
                            "citation_label": citation.get(
                                "citation_label"
                            ),
                            "bundle_id": citation.get("bundle_id"),
                            "usage": "REFERENCE_ONLY_NOT_CURRENT_OBSERVATION",
                            "asset_version_id": citation.get("asset_version_id"),
                            "document_version_id": citation.get("document_version_id"),
                            "parse_run_id": citation.get("parse_run_id"),
                            "index_generation_id": citation.get("index_generation_id"),
                            "evidence_key": citation.get("evidence_key"),
                        },
                        fact_summary=summary[:2000],
                    )
                )
        elif schema == "EVIDENCE_INDEX.v1":
            facts.extend(
                EvidenceFact.model_validate(item)
                for item in payload.get("facts", [])
            )
            gaps.extend(payload.get("gaps", []))
        elif schema == "TARGET_RECOVERY_ASSURANCE.v1":
            source_group = f"recovery-assurance:{artifact_id}"
            profile = payload.get("profile")
            if profile:
                for name, unit in (
                    ("rpo_seconds", "s"),
                    ("rto_seconds", "s"),
                    ("required_drill_interval_days", "d"),
                    ("required_assurance_level", None),
                    ("required_backup_source_types", None),
                ):
                    if name not in profile:
                        continue
                    value = profile[name]
                    facts.append(
                        _fact(
                            artifact_id=artifact_id,
                            pointer=f"/profile/{name}",
                            source_type="USER_RESULT",
                            source_group_id=source_group,
                            target_id=target_id,
                            fact_type=f"recovery.objective.{name}",
                            value=value,
                            unit=unit,
                            captured_at=payload.get("captured_at"),
                            quality_flags=("USER_PROVIDED",),
                            summary=f"恢复策略 {name}={value}",
                            trust_level="USER_PROVIDED",
                        )
                    )
            for index, objective in enumerate(payload.get("system_objectives", ())):
                for name in ("rpo_seconds", "rto_seconds"):
                    value = objective.get(name)
                    if value is not None:
                        facts.append(_fact(
                            artifact_id=artifact_id, pointer=f"/system_objectives/{index}/{name}",
                            source_type="USER_RESULT", source_group_id=source_group, target_id=target_id,
                            fact_type=f"recovery.objective.{name}", value=value, unit="s",
                            captured_at=payload.get("captured_at"), quality_flags=("USER_PROVIDED",),
                            summary=f"业务系统 {objective['display_name']}：{name}={value}",
                            trust_level="USER_PROVIDED",
                        ))
            for field_name, fact_type in (
                ("latest_attempt", "recovery.drill.latest_attempt"),
                ("latest_verified_success", "recovery.drill.latest_verified_success"),
            ):
                drill = payload.get(field_name)
                if not drill:
                    continue
                facts.append(
                    _fact(
                        artifact_id=artifact_id,
                        pointer=f"/{field_name}",
                        source_type="USER_RESULT",
                        source_group_id=source_group,
                        target_id=target_id,
                        fact_type=fact_type,
                        value=drill,
                        captured_at=payload.get("captured_at"),
                        quality_flags=("USER_PROVIDED",),
                        summary=(
                            f"恢复演练 {drill.get('result')} / {drill.get('status')}，"
                            f"等级 {drill.get('assurance_level')}"
                        ),
                        trust_level=str(
                            drill.get("source_trust_level") or "USER_PROVIDED"
                        ),
                    )
                )
            gaps.extend(
                {
                    **item,
                    "code": str(item.get("code")),
                    "detail": str(item.get("detail") or "恢复保障证据不完整"),
                    "retryable": False,
                }
                for item in payload.get("gaps", [])
                if item.get("code")
            )
        elif schema == "OBSERVATION_SET.v1":
            source_group = f"monitor:{target_id}"
            for metric_index, metric in enumerate(
                payload.get("observations", [])
            ):
                summary = dict(metric.get("summary", {}))
                flags = list(metric.get("warnings", []))
                if metric.get("truncated"):
                    flags.append("TRUNCATED")
                if float(metric.get("coverage_ratio", 1)) < 0.8:
                    flags.append("LOW_COVERAGE")
                for name, value in sorted(summary.items()):
                    pointer = (
                        f"/observations/{metric_index}/summary/{name}"
                    )
                    facts.append(
                        _fact(
                            artifact_id=artifact_id,
                            pointer=pointer,
                            source_type="METRIC_OBSERVATION",
                            source_group_id=source_group,
                            target_id=target_id,
                            fact_type=f"{metric['metric_code']}.{name}",
                            value=value,
                            unit=metric.get("unit"),
                            dimensions={
                                "source_id": str(metric["source_id"]),
                                "binding_id": str(metric["binding_id"]),
                            },
                            window_start=metric.get("window_start"),
                            window_end=metric.get("window_end"),
                            quality_flags=tuple(sorted(set(flags))),
                            summary=(
                                f"指标 {metric['metric_code']} 的 {name}="
                                f"{value} {metric.get('unit', '')}".strip()
                            ),
                        )
                    )
                for series_index, series in enumerate(
                    metric.get("series", [])
                ):
                    samples = []
                    for point in series.get("points", []):
                        value = point.get("value")
                        if (
                            point.get("quality") != "GOOD"
                            or parse_numeric_sample(value) is None
                        ):
                            continue
                        try:
                            observed_at = datetime.fromisoformat(
                                str(point.get("observed_at", "")).replace(
                                    "Z", "+00:00"
                                )
                            )
                        except (ValueError, TypeError):
                            continue
                        samples.append((observed_at, value))
                    trend = summarize_numeric_trend(tuple(samples)) if metric.get("value_kind") == "GAUGE" else None
                    if trend is None:
                        continue
                    dimensions = {
                        **{
                            str(key): str(value)
                            for key, value in series.get(
                                "dimensions", {}
                            ).items()
                        },
                        "source_id": str(metric["source_id"]),
                        "binding_id": str(metric["binding_id"]),
                    }
                    facts.append(
                        _fact(
                            artifact_id=artifact_id,
                            pointer=(
                                f"/observations/{metric_index}/series/"
                                f"{series_index}/points"
                            ),
                            source_type="METRIC_OBSERVATION",
                            source_group_id=source_group,
                            target_id=target_id,
                            fact_type=(
                                f"{metric['metric_code']}.series.trend"
                            ),
                            value=trend,
                            unit=metric.get("unit"),
                            dimensions=dimensions,
                            window_start=metric.get("window_start"),
                            window_end=metric.get("window_end"),
                            quality_flags=tuple(sorted(set(flags))),
                            summary=(
                                f"指标 {metric['metric_code']} 的时间序列"
                                f"变化量为 {trend['change']}，"
                                f"日变化速度为 {trend['change_per_day']}"
                            ),
                        )
                    )
                if metric["metric_code"] in {
                    "db.storage.utilization",
                    "db.storage.free_bytes",
                    "db.storage.max_bytes",
                }:
                    for series_index, series in enumerate(
                        metric.get("series", [])
                    ):
                        last_point = next(
                            (
                                point
                                for point in reversed(
                                    series.get("points", [])
                                )
                                if point.get("quality") == "GOOD"
                                and isinstance(
                                    point.get("value"), (int, float)
                                )
                            ),
                            None,
                        )
                        if last_point is None:
                            continue
                        dimensions = {
                            **{
                                str(key): str(value)
                                for key, value in series.get(
                                    "dimensions", {}
                                ).items()
                            },
                            "source_id": str(metric["source_id"]),
                            "binding_id": str(metric["binding_id"]),
                        }
                        tablespace = dimensions.get(
                            "tablespace", f"series-{series_index + 1}"
                        )
                        facts.append(
                            _fact(
                                artifact_id=artifact_id,
                                pointer=(
                                    f"/observations/{metric_index}/series/"
                                    f"{series_index}/points/-1"
                                ),
                                source_type="METRIC_OBSERVATION",
                                source_group_id=source_group,
                                target_id=target_id,
                                fact_type=(
                                    f"{metric['metric_code']}.series.last"
                                ),
                                value=last_point["value"],
                                unit=metric.get("unit"),
                                dimensions=dimensions,
                                window_start=metric.get("window_start"),
                                window_end=metric.get("window_end"),
                                quality_flags=tuple(
                                    sorted(set(flags))
                                ),
                                summary=(
                                    f"表空间 {tablespace} 的 "
                                    f"{metric['metric_code']}="
                                    f"{last_point['value']} "
                                    f"{metric.get('unit', '')}".strip()
                                ),
                            )
                        )
            for alert_index, alert in enumerate(
                payload.get("active_alerts", [])
            ):
                facts.append(
                    _fact(
                        artifact_id=artifact_id,
                        pointer=f"/active_alerts/{alert_index}",
                        source_type="EVENT_OBSERVATION",
                        source_group_id=source_group,
                        target_id=target_id,
                        fact_type="monitor.alert.active",
                        value=alert,
                        summary=(
                            "存在活动监控告警："
                            + str(
                                alert.get("summary")
                                or alert.get("name")
                                or "未命名告警"
                            )
                        ),
                    )
                )
            gaps.extend(payload.get("gaps", []))
        elif schema == "LOG_EVIDENCE_SET.v1":
            source_group = f"log:{artifact_id}"
            flags = ("TRUNCATED",) if payload.get("truncated") else ()
            for entry_index, entry in enumerate(payload.get("entries", [])):
                labels = {
                    str(key): str(value)
                    for key, value in entry.get("labels", {}).items()
                }
                facts.append(
                    _fact(
                        artifact_id=artifact_id,
                        pointer=f"/entries/{entry_index}",
                        source_type="LOG_ENTRY",
                        source_group_id=source_group,
                        target_id=target_id,
                        fact_type="log.entry",
                        value={
                            "line": entry["line"],
                            "labels": labels,
                            "structured_fields": entry.get(
                                "structured_fields", {}
                            ),
                        },
                        dimensions={
                            **labels,
                            "source_id": str(payload["source_id"]),
                            "binding_id": str(payload["binding_id"]),
                        },
                        window_start=payload.get("window_start"),
                        window_end=payload.get("window_end"),
                        captured_at=entry.get("observed_at"),
                        quality_flags=flags,
                        summary=(
                            "日志记录：" + str(entry["line"])
                        ),
                    )
                )
            gaps.extend(payload.get("gaps", []))
        elif schema == "ATTACHMENT_EVIDENCE_SET.v1":
            source_group = f"attachment:{artifact_id}"
            flags = ("TRUNCATED",) if payload.get("truncated") else ()
            for match_index, match in enumerate(payload.get("matches", [])):
                facts.append(
                    _fact(
                        artifact_id=artifact_id,
                        pointer=f"/matches/{match_index}",
                        source_type="USER_ATTACHMENT",
                        source_group_id=source_group,
                        target_id=target_id,
                        fact_type="artifact.search",
                        value={
                            "file_name": payload.get("file_name"),
                            "line_start": match.get("line_start"),
                            "line_end": match.get("line_end"),
                            "text": match.get("text"),
                            "match_terms": match.get("match_terms", []),
                        },
                        quality_flags=flags,
                        trust_level="USER_PROVIDED",
                        summary=(
                            f"用户上传材料 {payload.get('file_name', '')} 的"
                            f"第 {match.get('line_start')}-{match.get('line_end')} 行："
                            f"{match.get('text', '')}"
                        ),
                    )
                )
        elif schema == "DATABASE_DIAGNOSTIC_RESULT.v1":
            if payload.get("status") != "SUCCEEDED":
                if payload.get("gap"):
                    gaps.append(payload["gap"])
                continue
            observation = payload["observation"]
            prefix = artifact.get("_pointer_prefix", "")
            source_group = f"database:{target_id}"
            columns = [
                item["name"] for item in observation.get("columns", [])
            ]
            for row_index, row in enumerate(observation.get("rows", [])):
                row_value = dict(zip(columns, row, strict=True))
                flags = (
                    ("TRUNCATED",)
                    if observation.get("truncated")
                    else ()
                )
                facts.append(
                    _fact(
                        artifact_id=artifact_id,
                        pointer=(
                            f"{prefix}/observation/rows/{row_index}"
                        ),
                        source_type="DATABASE_OBSERVATION",
                        source_group_id=source_group,
                        target_id=target_id,
                        fact_type=observation["tool_id"],
                        value=row_value,
                        captured_at=observation.get("captured_at"),
                        quality_flags=flags,
                        summary=(
                            f"数据库工具 {observation['tool_id']} 返回"
                            f"记录：{_safe_row_summary(row_value)}"
                        ),
                    )
                )
        elif schema == "USER_PROVIDED_DB_RESULT.v1":
            if payload.get("status") != "SUCCEEDED":
                gaps.append(
                    {
                        "code": "USER_RESULT_UNAVAILABLE",
                        "query_id": payload.get("query_id"),
                        "detail": payload.get("error")
                        or "用户未提供该查询结果",
                        "retryable": False,
                    }
                )
                continue
            prefix = artifact.get("_pointer_prefix", "")
            columns = payload.get("columns", [])
            source_group = f"user:{artifact_id}:{payload['query_id']}"
            raw_chunks = _text_chunks(str(payload.get("raw_output") or ""))
            for chunk_index, chunk in enumerate(raw_chunks):
                pointer = f"{prefix}/raw_output/{chunk_index}"
                basis = {
                    "artifact_id": artifact_id,
                    "pointer": pointer,
                    "value": chunk,
                }
                facts.append(
                    EvidenceFact(
                        fact_id=_digest(basis),
                        source_artifact_id=artifact_id,
                        source_json_pointer=pointer,
                        source_type="USER_RESULT",
                        source_group_id=source_group,
                        trust_level="USER_PROVIDED",
                        target_id=target_id,
                        observed_subject=target_id,
                        metric_or_fact_type=payload["query_id"],
                        value=chunk,
                        quality_flags=tuple(
                            sorted(
                                {
                                    *payload.get("quality_flags", ()),
                                    "RAW_TEXT",
                                }
                            )
                        ),
                        fact_summary=(
                            f"用户粘贴的 {payload['query_id']} 原始输出"
                            f"（第 {chunk_index + 1} 段）：{chunk}"
                        )[:2000],
                    )
                )
            for row_index, row in enumerate(payload.get("rows", [])):
                row_value = dict(zip(columns, row, strict=True))
                pointer = f"{prefix}/rows/{row_index}"
                basis = {
                    "artifact_id": artifact_id,
                    "pointer": pointer,
                    "value": row_value,
                }
                facts.append(
                    EvidenceFact(
                        fact_id=_digest(basis),
                        source_artifact_id=artifact_id,
                        source_json_pointer=pointer,
                        source_type="USER_RESULT",
                        source_group_id=source_group,
                        trust_level="USER_PROVIDED",
                        target_id=target_id,
                        observed_subject=target_id,
                        metric_or_fact_type=payload["query_id"],
                        value=row_value,
                        quality_flags=tuple(
                            payload.get("quality_flags", ())
                        ),
                        fact_summary=(
                            f"用户手工执行 {payload['query_id']} 返回记录："
                            f"{_safe_row_summary(row_value)}"
                        )[:2000],
                    )
                )
    facts = list({item.fact_id: item for item in facts}.values())
    facts.sort(key=lambda item: item.fact_id)
    if max_facts is not None and len(facts) > max_facts:
        gaps.append(
            {
                "code": "EVIDENCE_FACT_LIMIT_REACHED",
                "detail": "Evidence Index 已按服务端上限截断",
                "retryable": False,
            }
        )
        facts = facts[:max_facts]
    index_payload = [
        {
            "fact_id": item.fact_id,
            "source_group_id": item.source_group_id,
            "quality_flags": item.quality_flags,
        }
        for item in facts
    ]
    return EvidenceIndex(
        target_id=target_id,
        facts=tuple(facts),
        gaps=tuple(gaps),
        fact_count=len(facts),
        source_group_count=len({item.source_group_id for item in facts}),
        index_hash=_digest(index_payload),
    )


def _safe_row_summary(row: dict[str, Any]) -> str:
    parts = []
    for key, value in list(row.items())[:12]:
        rendered = str(value)
        if len(rendered) > 120:
            rendered = rendered[:117] + "..."
        parts.append(f"{key}={rendered}")
    return ", ".join(parts)[:1500]
