"""独立演练环境：按资源分区，心跳只更新观测，不授予执行权限。"""

from datetime import datetime, timedelta
from hashlib import sha256

from aiops_agent.application.data_protection_execution import DrillRejected


def inventory(plan, now):
    approvals = (plan.approval_json or {}) if plan else {}
    enabled = approvals.get("DRILL_GRANTS", {})
    for key, snapshot in approvals.get("DRILL_SITES", {}).items():
        fields = dict(snapshot)
        identity = fields.pop("identity")
        fields.pop("target_id")
        fields["authorized"] = enabled.get(key) == identity
        if not timedelta(0) <= now - datetime.fromisoformat(fields["checked_at"]) < timedelta(seconds=90):
            fields["status"] = "OFFLINE"
        elif not fields["authorized"] and fields["status"] == "READY":
            fields["status"] = "PENDING"
        yield fields


def require_site(plan, settings, now):
    site = next((item for item in inventory(plan, now) if item["key"] == settings.drill_destination_key), None)
    if not site or not site["authorized"] or site["status"] != "READY" or site["tool"] != settings.tool:
        raise DrillRejected("演练环境离线、未授权或不再为空", code="DESTINATION_CHANGED")
    if not site["objects"] or (settings.drill_rules and {r.name for r in settings.drill_rules} != set(site["objects"])):
        raise DrillRejected("验证对象不属于演练环境授权范围", code="BINDING_CHANGED")
    return plan.approval_json["DRILL_SITES"][site["key"]]


def config_identity(config):
    return sha256(config.model_dump_json().encode()).hexdigest()


async def refresh_sites(backend, factory, now):
    for resource_id, config in backend.registered_sites():
        async with factory() as uow:
            plan = await uow.protection_plans.registered_plan(resource_id)
            if plan is None:
                continue
            scope = {k: getattr(plan, k) for k in ("domain_id", "tenant_id") if hasattr(plan, k)}
            profile = await uow.business_systems.get_database_profile(resource_id)
            if not profile or profile.target_id != config.source_target_id:
                continue
        observed = await backend.describe_site(scope, resource_id, config)
        async with factory() as uow:
            plan = await uow.protection_plans.get(resource_id=resource_id, lock=True, **scope)
            if plan is None:
                continue
            approved = dict(plan.approval_json or {})
            sites = dict(approved.get("DRILL_SITES", {}))
            sites[config.destination_key] = {
                **observed, "key": config.destination_key, "tool": config.tool,
                "checked_at": now.isoformat(), "identity": config_identity(config),
                "target_id": str(config.source_target_id), "objects": list(config.verification_objects),
                "required_bytes": config.required_free_bytes,
            }
            approved["DRILL_SITES"] = sites
            plan.approval_json = approved
            await uow.commit()
