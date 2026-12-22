"""数据保护排程：用计划发生时刻判定备份类型和增量基线。"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from platform_core.contracts.aiops.data_protection import (
    ProtectionBackupKind, ProtectionBackupRotation, ProtectionPlanSettings, ProtectionPreviewDay,
    ProtectionSchedulePreview,
)


def _rotation_slot(
    rotation: ProtectionBackupRotation, day: date, zone: ZoneInfo,
) -> tuple[datetime | None, ProtectionBackupKind]:
    kind = "FULL" if (day - rotation.start_date).days % rotation.cycle_days == 0 else "INCREMENTAL"
    clock = rotation.full_time if kind == "FULL" else rotation.incremental_time
    local = datetime.combine(day, time.fromisoformat(clock), zone)
    try:
        utc = local.astimezone(UTC)
        wall_time = utc.astimezone(zone)
    except OverflowError:
        return None, kind
    # 跳过夏令时缺失的钟面时刻；重复的钟面时刻取第一次。
    return (utc if wall_time == local else None), kind


def next_backup_at(settings: ProtectionPlanSettings, after: datetime) -> datetime | None:
    if (rotation := settings.backup_rotation) is not None:
        zone = ZoneInfo(rotation.timezone)
        day = max(rotation.start_date, after.astimezone(zone).date())
        while True:
            at, _ = _rotation_slot(rotation, day, zone)
            if at is not None and at > after:
                return at
            if day == date.max:
                return None
            day += timedelta(days=1)

    # 配置服务也依赖任务用例，避免模块加载时循环导入。
    from aiops_agent.application.configuration.schedule import next_cron_run

    triggers = (
        next_cron_run(expression=schedule.cron, timezone_name=schedule.timezone, after=after,
                      first_occurrence_only=settings.incremental_enabled)
        for schedule in (settings.backup_schedule, settings.backup_incremental_schedule) if schedule
    )
    return min(triggers, default=None)


def scheduled_backup_kind(settings: ProtectionPlanSettings, at: datetime) -> ProtectionBackupKind | None:
    if (rotation := settings.backup_rotation) is not None:
        zone = ZoneInfo(rotation.timezone)
        day = at.astimezone(zone).date()
        if day < rotation.start_date:
            return None
        trigger, kind = _rotation_slot(rotation, day, zone)
        return kind if trigger == at else None

    from aiops_agent.application.configuration.schedule import backup_cron_matches

    if not settings.incremental_enabled:
        return "FULL" if settings.backup_schedule else None
    # 同时命中时只执行一次，优先全量，避免备份抢占和歧义。
    for kind, schedule in (("FULL", settings.backup_schedule), ("INCREMENTAL", settings.backup_incremental_schedule)):
        if backup_cron_matches(expression=schedule.cron, timezone_name=schedule.timezone, at=at):
            return kind
    return None


def required_full_at(settings: ProtectionPlanSettings, incremental_at: datetime) -> datetime | None:
    if (rotation := settings.backup_rotation) is not None:
        zone = ZoneInfo(rotation.timezone)
        day = incremental_at.astimezone(zone).date()
        phase = (day - rotation.start_date).days % rotation.cycle_days
        if day < rotation.start_date or phase == 0:
            return None
        at, _ = _rotation_slot(rotation, day - timedelta(days=phase), zone)
        return at

    from aiops_agent.application.configuration.schedule import previous_cron_run

    full = settings.backup_schedule
    return previous_cron_run(expression=full.cron, timezone_name=full.timezone, before=incremental_at)


@dataclass(slots=True)
class _DaySlots:
    backup_at: datetime | None = None
    backup_kind: ProtectionBackupKind | None = None
    backup_count: int = 0
    drill_at: datetime | None = None
    drill_count: int = 0


def protection_schedule_preview(settings: ProtectionPlanSettings, now: datetime) -> ProtectionSchedulePreview | None:
    """按展示时区汇总从今天起七天内的未来时刻，不读取或改变调度状态。"""
    from aiops_agent.application.configuration.schedule import cron_matcher

    rotation, full, incremental, drill = (
        settings.backup_rotation, settings.backup_schedule, settings.backup_incremental_schedule, settings.drill_schedule,
    )
    primary = rotation or full or drill
    if primary is None:
        return None
    zone = ZoneInfo(primary.timezone)
    today = now.astimezone(zone).date()
    days = {today + timedelta(days=index): _DaySlots() for index in range(7)}
    end = datetime.combine(today + timedelta(days=7), time.min, zone).astimezone(UTC)

    def day_for(at: datetime) -> _DaySlots:
        return days[at.astimezone(zone).date()]

    def add_backup(at: datetime, kind: ProtectionBackupKind) -> None:
        day = day_for(at)
        if day.backup_count == 0:
            day.backup_at, day.backup_kind = at, kind
        day.backup_count += 1

    def add_drill(at: datetime) -> None:
        day = day_for(at)
        if day.drill_count == 0:
            day.drill_at = at
        day.drill_count += 1

    if rotation is not None:
        at = next_backup_at(settings, now)
        while at is not None and at < end:
            day = at.astimezone(zone).date()
            _, kind = _rotation_slot(rotation, day, zone)
            add_backup(at, kind)
            at = next_backup_at(settings, at)
    if drill and drill.once_at is not None and now <= drill.once_at < end:
        add_drill(drill.once_at)

    # 复用调度匹配器，单次扫描固定七日窗口，不从每个触发点重新搜索整年。
    full_matches = cron_matcher(full.cron, full.timezone, first_occurrence_only=settings.incremental_enabled) if full else None
    incremental_matches = cron_matcher(incremental.cron, incremental.timezone, first_occurrence_only=True) if incremental else None
    drill_matches = cron_matcher(drill.cron, drill.timezone, first_occurrence_only=False) if drill and drill.cron else None
    if full_matches or incremental_matches or drill_matches:
        minute = timedelta(minutes=1)
        at = now.astimezone(UTC).replace(second=0, microsecond=0) + minute
        while at < end:
            if full_matches and full_matches(at):
                add_backup(at, "FULL")
            elif incremental_matches and incremental_matches(at):
                add_backup(at, "INCREMENTAL")
            if drill_matches and drill_matches(at):
                add_drill(at)
            at += minute
    return ProtectionSchedulePreview(timezone=primary.timezone, days=tuple(
        ProtectionPreviewDay(
            date=day, backup_at=slots.backup_at, backup_kind=slots.backup_kind,
            backup_count=slots.backup_count, drill_at=slots.drill_at, drill_count=slots.drill_count,
        )
        for day, slots in days.items()
    ))
