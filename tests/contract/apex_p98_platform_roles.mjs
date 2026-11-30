import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const exported = readFileSync(new URL("../../apex/f1002.sql", import.meta.url), "utf8");
const block = exported.split("prompt --application/shared_components/files/js_p98_role_permissions_js\n")[1]
  .split(",p_file_name=>'js/p98-role-permissions.js'")[0];
const script = Buffer.from([...block.matchAll(/g_varchar2_table\(\d+\) := '([A-F0-9]+)'/g)]
  .map((match) => match[1]).join(""), "hex").toString("utf8");

function openDialog(appId, isPlatformAdmin) {
  const ajax = [], requests = [], errors = [], closed = [];
  const callbacks = new Map(), nodes = new Map();
  const fields = new Map([
    ["P0_AUTH_APP_ID", isPlatformAdmin ? "" : appId],
    ["P0_IS_PLATFORM_ADMIN", isPlatformAdmin ? "Y" : "N"],
  ]);
  const codes = [`${appId}:use`, `${appId}:role_manage`];
  const inputs = codes.map((value) => ({
    value, checked: false, disabled: false, closest: () => ({}),
  }));
  const permissionsField = {
    querySelectorAll: (selector) => selector.endsWith(":checked") ? inputs.filter((item) => item.checked) : inputs,
  };
  const role = {
    role_code: "reviewer", display_name: "审核员", status: "ACTIVE", row_version: 7,
    permissions: [codes[0]], member_count: 2,
  };
  const node = (selector) => {
    if (!nodes.has(selector)) nodes.set(selector, {
      dataset: { existing: "Y" },
      classList: { toggle() {}, remove() {} },
      append() {},
      addEventListener(type, cb) { callbacks.set(`${selector}:${type}`, cb); },
    });
    return nodes.get(selector);
  };
  let init;
  const window = {
    sessionStorage: {
      getItem: () => JSON.stringify({
        action: "roles", appId, actorUser: "ADMIN", isPlatformAdmin,
        roles: [{ role_code: "stale", row_version: -1 }],
        permissions: [{ permission_code: "stale" }],
      }),
      removeItem() {},
    },
    apex: {
      env: { APP_USER: "ADMIN" },
      item: (name) => ({
        node: { closest: () => name === "P98_ROLE_PERMISSIONS" ? permissionsField : node(name) },
        getValue: () => fields.get(name) || "",
        setValue: (value) => fields.set(name, value),
      }),
      server: {
        process(name, parameters, options) {
          ajax.push({ name, parameters });
          if (name === "P98_GET_ROLE_AUTHORIZATION") options.success({ access_token: "mock-token" });
          else if (name === "P98_LOAD_ROLE_IMPACTS") options.success({ roles: [] });
          else throw new Error(`意外的 APEX 调用：${name}`);
        },
      },
      message: { clearErrors() {}, showErrors: (items) => errors.push(...items) },
      navigation: { dialog: { close: (...args) => closed.push(args) } },
      jQuery: (callback) => typeof callback === "function" ? (init = callback) : { on() {} },
    },
    KBotPermissionManifest: { permissionForApplication: () => `${appId}:role_manage` },
    KBotApi: {
      request(path, options) {
        requests.push({ path, options });
        if (path.endsWith("/permissions")) return codes.map((permission_code, i) => ({
          app_id: appId, permission_code, custom_assignable: i === 0,
        }));
        return [role];
      },
    },
  };
  runInNewContext(script, {
    window, document: { querySelector: node, getElementById: node }, console,
  });
  return { init, node, callbacks, ajax, requests, errors, closed, inputs };
}

for (const appId of ["media_studio", "knowledge_retrieval", "aiops"]) {
  test(`P98 使用平台会话读取和保存 ${appId} 角色，不换业务会话`, async () => {
    const dialog = openDialog(appId, true);
    await dialog.init();
    assert.equal(dialog.ajax.length, 1);
    assert.equal(dialog.ajax[0].name, "P98_GET_ROLE_AUTHORIZATION");
    assert.equal(dialog.ajax[0].parameters.x01, appId);
    assert.equal(dialog.ajax[0].parameters.x02, "PLATFORM");
    assert.equal("pageItems" in dialog.ajax[0].parameters, false);
    assert.deepEqual(dialog.requests.map(({ path }) => path).sort(), [
      `/api/v1/platform/apps/${appId}/permissions`, `/api/v1/platform/apps/${appId}/roles`,
    ]);
    assert.equal(dialog.inputs[1].disabled, true, "管理权限不可选进自定义角色");
    const save = dialog.callbacks.get("#p98-role-actions:click");
    await save({ target: { closest: dialog.node } });
    const { path, options } = dialog.requests.at(-1);
    assert.equal(path, `/api/v1/platform/apps/${appId}/roles/reviewer`);
    assert.equal(options.headers.Authorization, "Bearer mock-token");
    assert.equal(options.headers["If-Match"], '"rv-7"');
    assert.deepEqual(JSON.parse(options.body), {
      display_name: "审核员", permissions: [`${appId}:use`],
    });
    assert.equal(dialog.closed.length, 1);
    assert.equal(dialog.errors.length, 0);
  });
}

test("P98 保留普通 App 管理员的业务会话边界", async () => {
  const dialog = openDialog("aiops", false);
  await dialog.init();
  assert.equal(dialog.ajax[0].parameters.x02, "APP");
  assert.equal(dialog.ajax[0].parameters.pageItems, "#P0_DOMAIN_ID");
  assert.deepEqual(dialog.requests.map(({ path }) => path).sort(), [
    "/api/v1/apps/aiops/permissions", "/api/v1/apps/aiops/roles",
  ]);
  assert.equal(dialog.requests[0].options.permission, "aiops:role_manage");
});

test("APEX 使用现有平台会话获取能力，且旧写入通道不能修改三个业务 App", () => {
  const auth = exported.split("p_process_name=>'P98_GET_ROLE_AUTHORIZATION'")[1]
    .split("p_process_name=>'P98_LOAD_ROLE_IMPACTS'")[0];
  assert.match(auth, /not kbot_apex_auth\.is_platform_admin\(:APP_USER\)/);
  assert.match(auth, /l_session_app := ''platform''/);
  assert.match(auth, /p_target_app => l_session_app/);
  assert.match(auth, /p_apply_context => false/);
  assert.doesNotMatch(auth, /auth\/exchange/);
  const legacySave = exported.split("p_process_name=>'P98_SAVE_PLATFORM_APP_ROLE'")[1]
    .split("prompt --application/pages/page_00099")[0];
  assert.match(legacySave, /l_app_id is null or l_app_id <> ''km_asset''/);
});
