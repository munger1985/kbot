"""数据保护七日排程仅预览规则，不依赖数据库或任务。"""

from datetime import UTC, date, datetime

from aiops_agent.application.data_protection_schedule import protection_schedule_preview
from platform_core.contracts.aiops.data_protection import ProtectionBackupRotation, ProtectionPlanSettings, ProtectionSchedule


def test_preview_preserves_civil_day_rotation_and_groups_drill_in_display_zone():
    settings = ProtectionPlanSettings(
        tool="PGBACKREST",
        backup_rotation=ProtectionBackupRotation(
            timezone="Asia/Shanghai", start_date=date(2026, 12, 31),
            cycle_days=3, full_time="02:00", incremental_time="03:00",
        ),
        drill_schedule=ProtectionSchedule(timezone="America/New_York", once_at=datetime(2027, 1, 2, 19, tzinfo=UTC)),
    )
    preview = protection_schedule_preview(settings, datetime(2026, 12, 30, 20, tzinfo=UTC))
    assert preview.timezone == "Asia/Shanghai"
    assert [day.date for day in preview.days] == [date(2026, 12, 31), *(date(2027, 1, day) for day in range(1, 7))]
    assert preview.days[0].backup_count == 0  # 当日全量时刻已过。
    assert preview.days[1].backup_kind == "INCREMENTAL"
    assert preview.days[3].backup_kind == "FULL"
    assert preview.days[3].drill_at == settings.drill_schedule.once_at
    assert preview.days[3].drill_count == 1


def test_preview_uses_scheduler_matching_rules_at_dst_fold():
    schedule = ProtectionSchedule(timezone="America/New_York", cron="30 1 * * *")
    settings = ProtectionPlanSettings(
        tool="RMAN", backup_schedule=schedule, backup_incremental_schedule=schedule, drill_schedule=schedule,
    )
    preview = protection_schedule_preview(settings, datetime(2026, 11, 1, 4, tzinfo=UTC))
    first = preview.days[0]
    assert first.backup_at == first.drill_at == datetime(2026, 11, 1, 5, 30, tzinfo=UTC)
    assert first.backup_kind == "FULL"
    assert first.backup_count == 1  # 同时命中仅计全量；混合备份也跳过重复钟面时刻。
    assert first.drill_count == 2  # 演练 Cron 沿用独立的调度语义。
    assert preview.days[1].drill_count == 1


def test_preview_window_excludes_exact_end_and_returns_none_without_plans():
    now = datetime(2026, 11, 25, 12, tzinfo=UTC)
    assert protection_schedule_preview(ProtectionPlanSettings(tool="RMAN"), now) is None
    settings = ProtectionPlanSettings(
        tool="RMAN", drill_schedule=ProtectionSchedule(
            timezone="UTC", once_at=datetime(2026, 12, 2, tzinfo=UTC),
        ),
    )
    preview = protection_schedule_preview(settings, now)
    assert len(preview.days) == 7
    assert all(day.drill_count == 0 and day.drill_at is None for day in preview.days)
