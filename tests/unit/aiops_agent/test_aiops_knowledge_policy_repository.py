"""运维知识检索的 Agent 策略仓储回归。"""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiops_agent.repositories.agent import AIOpsAgentRepository, AIOpsAgentVersionEntity
from platform_core.identity import uuid7


class KnowledgePolicyRepositoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_reads_version_policy_with_current_library_bindings(self):
        version_id, library_id = uuid7(), uuid7()
        stored_policy = {
            "enabled": True,
            "source_kinds": ["MANUAL"],
            "knowledge_base_ids": [str(uuid7())],
        }
        session = SimpleNamespace(
            get=AsyncMock(return_value=SimpleNamespace(knowledge_policy_json=stored_policy)),
            scalars=AsyncMock(return_value=[library_id]),
        )
        guard = Mock()
        repository = AIOpsAgentRepository(session, guard)

        result = await repository.version_knowledge_policy(agent_version_id=version_id)

        session.get.assert_awaited_once_with(AIOpsAgentVersionEntity, version_id)
        session.scalars.assert_awaited_once()
        guard.assert_not_called()
        self.assertEqual({**stored_policy, "knowledge_base_ids": [library_id]}, result)

    async def test_missing_version_returns_no_policy(self):
        session = SimpleNamespace(get=AsyncMock(return_value=None), scalars=AsyncMock())
        repository = AIOpsAgentRepository(session, Mock())

        self.assertEqual({}, await repository.version_knowledge_policy(agent_version_id=uuid7()))
        session.scalars.assert_not_awaited()
