"""一期业务系统拓扑：复制组必须包含至少两个 MySQL 实例。"""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiops_agent.application.configuration.business_system_service import (
    BusinessSystemConfigurationMixin,
    _relation_rule_issues,
)
from aiops_agent.application.errors import AIOpsApplicationError
from platform_core.identity import uuid7


class DeploymentTopologyTest(unittest.IsolatedAsyncioTestCase):
    async def test_group_relation_rejects_non_mysql_members_on_edit(self):
        members = [SimpleNamespace(system_resource_id=uuid7(), status="ACTIVE") for _ in range(2)]
        participants = tuple(SimpleNamespace(system_resource_id=member.system_resource_id, participant_role="MEMBER") for member in members)
        database = SimpleNamespace()
        rows = [(member, SimpleNamespace(), database, SimpleNamespace(db_type="MYSQL")) for member in members]
        uow = SimpleNamespace(business_systems=SimpleNamespace(list_system_resource_rows=AsyncMock(return_value=rows)))
        service = BusinessSystemConfigurationMixin()
        arguments = dict(uow=uow, business_system_id=uuid7(), relation_type_key="MYSQL_GROUP_REPLICATION")
        await service._validate_relation_participants(**arguments, participants=participants)
        with self.assertRaises(AIOpsApplicationError):
            await service._validate_relation_participants(**arguments, participants=participants[:1])
        rows[1][3].db_type = "ORACLE"
        with self.assertRaises(AIOpsApplicationError):
            await service._validate_relation_participants(**arguments, participants=participants)

    def test_group_cannot_publish_with_non_database_member(self):
        first, second = uuid7(), uuid7()
        relation = SimpleNamespace(relation_id=uuid7(), relation_type_key="MYSQL_GROUP_REPLICATION")
        members = [SimpleNamespace(system_resource_id=identity, participant_role="MEMBER") for identity in (first, second)]
        mysql = SimpleNamespace(resource=SimpleNamespace(database=SimpleNamespace(db_type="MYSQL")))
        self.assertEqual(_relation_rule_issues(relation, members, {first: mysql, second: mysql}), [])
        host = SimpleNamespace(resource=SimpleNamespace(database=None))
        issues = _relation_rule_issues(relation, members, {first: mysql, second: host})
        self.assertIn("RELATION_ENGINE_INVALID", [issue.code for issue in issues])


if __name__ == "__main__":
    unittest.main()
