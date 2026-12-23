"""容器数据库通过平台数据库协议备份，拒绝历史 SSH 调用。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from aiops_agent.adapters.network_backup import NetworkBackupBackend, _tool_failure
from aiops_agent.application.data_protection_preflight import BackupPreflightRejected
from aiops_agent.config import NetworkBackupEnvironment
from platform_core.contracts.aiops.data_protection import ProtectionPlanSettings


@pytest.mark.asyncio
async def test_old_ssh_plan_cannot_start_preflight_or_write():
    run = AsyncMock()
    backend = NetworkBackupBackend(environment=NetworkBackupEnvironment(), uow_factory=None, credentials=None, run=run)
    settings = ProtectionPlanSettings(tool="RMAN_SSH")
    work = SimpleNamespace(operation="BACKUP", snapshot={"settings": settings.model_dump(mode="json")})
    with pytest.raises(BackupPreflightRejected, match="备份预检") as caught:
        await backend.preflight(scope={}, actor_id="test", resource_id=None, settings=settings, operation="BACKUP")
    assert caught.value.code == "ORACLE_CLIENT_REQUIRED"
    with pytest.raises(BackupPreflightRejected):
        await backend.backup(work, None)
    run.assert_not_awaited()


def test_native_error_does_not_expose_connection_information():
    result = _tool_failure("pg_basebackup", 1, "connection refused: private-value")
    assert "端口映射" in result.message and "private-value" not in result.message
