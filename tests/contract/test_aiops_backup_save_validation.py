"""备份保存校验与公开错误响应，不接触真实数据库。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import ValidationError

from main_api import app as main_app
from main_api.api import ops
from platform_clients.aiops import AIOpsClientError
from platform_core.contracts.aiops.data_protection import ProtectionBackupSave
from platform_core.identity import uuid7


@pytest.mark.parametrize("directory", ["/temp", "/temp/", "/temp///", "/srv/oracle/backup/"])
def test_backup_directory_is_canonicalized(directory):
    request = ProtectionBackupSave(expected_revision=0, settings={"backup_directory": directory})
    assert request.model_dump(mode="json")["settings"]["backup_directory"] == directory.rstrip("/")


@pytest.mark.parametrize("directory", [
    "/", "///", "temp/", "/temp//backups/", "/temp/../", "/temp/./", "/temp/with space/",
    "/temp;backup/", "/temp/\n", "/a" + "/" * 511,
])
def test_bad_backup_directory_is_not_normalized_into_a_valid_path(directory):
    with pytest.raises(ValidationError):
        ProtectionBackupSave(expected_revision=0, settings={"backup_directory": directory})


def _mock_api(route_name):
    route = next(item for item in ops.router.routes if isinstance(item, APIRoute)
                 and item.name == route_name)
    factory = getattr(main_app, "create_ammolite_main_api_app", None) or main_app.create_main_api_app
    handlers = factory(enable_access_log=False).exception_handlers
    app = FastAPI(exception_handlers={key: handlers[key] for key in (RequestValidationError, AIOpsClientError)})
    app.include_router(ops.router)

    async def authorize(request: Request):
        request.state.auth_context = None

    for dependency in route.dependant.dependencies:
        app.dependency_overrides[dependency.call] = authorize

    path = route.path.replace("{domain_code}", "test").replace("{resource_id}", str(uuid7()))
    return app, path, route


@pytest.fixture
def backup_save_api():
    app, path, route = _mock_api("save_data_protection_backup")
    assert route.openapi_extra["x-sensitive-input"] is True
    return app, path


def test_host_ssh_registration_422_does_not_echo_input():
    app, path, route = _mock_api("save_managed_resource_ssh")
    assert route.openapi_extra["x-sensitive-input"] is True
    response = TestClient(app).put(path, json={
        "ssh_host": "host.example", "display_name": "测试", "username": "root", "expected_resource_version": 1,
        "private_key": "private-key-that-must-not-be-returned",
        "sensitive-custom-key": "test-extra-redacted",
    })
    assert response.status_code == 422
    assert "field_errors" not in response.json()
    assert "private-key-that-must-not-be-returned" not in response.text
    assert "sensitive-custom-key" not in response.text


def test_backup_422_replies_with_known_field_hints_but_no_input_or_unknown_field_names(backup_save_api):
    app, path = backup_save_api
    response = TestClient(app).put(path, json={
        "expected_revision": 0,
        "settings": {"backup_directory": "not-an-absolute-path", "backup_parallelism": 42},
        "backup_identity": {"auth_mode": "ORACLE_OS", "username": "test-auth-redacted",
                            "password": "test-password-redacted"},
        "sensitive-custom-key": "test-extra-redacted",
    })
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "REQUEST_VALIDATION_FAILED"
    assert "备份目录须填写绝对路径" in body["detail"]
    assert "备份并行度须为 1 至 32 的整数" in body["detail"]
    assert "备份身份无效" in body["detail"]
    assert "field_errors" not in body
    for secret in ("not-an-absolute-path", "test-auth-redacted", "test-password-redacted",
                   "sensitive-custom-key", "test-extra-redacted"):
        assert secret not in response.text


def test_backup_save_keeps_group_membership_denial_as_403(backup_save_api):
    app, path = backup_save_api
    save = AsyncMock(side_effect=AIOpsClientError(
        status_code=403, code="OPS_BACKUP_GROUP_REQUIRED", message="只有该 Target 责任组的有效成员可以保存备份计划",
    ))
    app.state.aiops_client = SimpleNamespace(save_data_protection_backup=save)
    response = TestClient(app).put(path, json={"expected_revision": 0, "settings": {}})
    assert response.status_code == 403
    assert response.json()["code"] == "OPS_BACKUP_GROUP_REQUIRED"
    assert "责任组" in response.json()["detail"]
    save.assert_awaited_once()
