// 使用拦截的门户、Keycloak 和 KBot API，验证真实浏览器跳转及会话交接。
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(process.env.KBOT_BROWSER_REQUIRE_FROM
  || fileURLToPath(new URL("../../../ammolite_cube/apps/portal-web/package.json", import.meta.url)));
const { chromium, expect } = require("@playwright/test");
const root = new URL("../../", import.meta.url);
const kbot = "https://kbot-oidc.test";
const portal = "https://portal-oidc.test";
const idp = "https://idp-oidc.test";
const api = "/api/v1/auth";
const oidc = `${api}/oidc`;
const cookie = "__Host-kbot-oidc=browser-proof; Path=/; Secure; HttpOnly; SameSite=Lax";
// 拦截器只处理重定向链的首个 URL；用独立的顶层 GET 导航模拟各跳。
const navigate = (route, target, headers = {}) => route.fulfill({
  contentType: "text/html", headers, body: `<script>location.replace(${JSON.stringify(target)})</script>`,
});
const session = {
  access_token: "mock-kbot-session", user_id: "existing", display_name: "已绑定用户",
  entry_kind: "PLATFORM", authentication_source: "OIDC", must_change_password: false,
  expires_at: "2099-01-01T00:00:00Z",
};
const browser = await chromium.launch({ headless: true });
try {
  const context = await browser.newContext();
  const calls = [];
  const paths = [];
  await context.route(`${portal}/**`, (route) => route.fulfill({
    contentType: "text/html", body: `<a href="${kbot}${oidc}/start">KBot</a>`,
  }));
  await context.route(`${idp}/**`, (route) =>
    navigate(route, `${kbot}${oidc}/callback?code=mock-code&state=state`));
  await context.route(`${kbot}/**`, async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    paths.push(path);
    const headers = await request.allHeaders();
    if (path === `${oidc}/start`) {
      return navigate(route, `${idp}/auth`, { "Set-Cookie": cookie });
    }
    if (path === `${oidc}/callback`) {
      assert.equal(headers.cookie, "__Host-kbot-oidc=browser-proof");
      return navigate(route, "/ui/oidc-complete.html", { "Referrer-Policy": "no-referrer" });
    }
    if (path === `${oidc}/session`) {
      calls.push("handoff");
      assert.equal(request.method(), "POST");
      assert.equal(headers.origin, kbot);
      assert.equal(headers.cookie, "__Host-kbot-oidc=browser-proof");
      assert.ok(!headers.referer?.includes("mock-code"));
      return route.fulfill({
        json: session, headers: { "Set-Cookie": "__Host-kbot-oidc=; Max-Age=0; Path=/; Secure; HttpOnly; SameSite=Lax" },
      });
    }
    if (path === `${api}/entries` || path === `${oidc}/logout`) {
      calls.push(path);
      assert.equal(headers.authorization, "Bearer mock-kbot-session");
      return path.endsWith("/logout") ? route.fulfill({ status: 204 })
        : route.fulfill({ json: { apps: [], system_management: false, user_management: false } });
    }
    if (path === "/ui/runtime-config.js") {
      return route.fulfill({
        contentType: "text/javascript", body: "window.KBOT_UI_CONFIG={mainApiBaseUrl:location.origin};",
      });
    }
    if (path.startsWith("/ui/")) {
      return route.fulfill({ path: fileURLToPath(new URL(path.slice(1), root)) });
    }
    return route.fulfill({ status: 404 });
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (event) => { if (event.type() === "error") errors.push(event.text()); });
  await page.goto(`${portal}/home`);
  await page.getByRole("link", { name: "KBot" }).click();
  try {
    await page.waitForURL(`${kbot}/ui/index.html`, { timeout: 8000 });
  } catch (error) {
    throw new Error(JSON.stringify({ url: page.url(), paths, errors, calls,
      body: await page.locator("body").innerText({ timeout: 1000 }).catch(() => null) }), { cause: error });
  }
  await expect(page.locator("#portal-user")).toHaveText("已绑定用户");
  await expect(page.locator("#portal-sign-in")).toBeHidden();
  await page.locator("#portal-account summary").click();
  await page.locator("#portal-logout").click();
  await expect(page.locator("#portal-login")).toBeVisible();
  assert.deepEqual(calls, ["handoff", `${api}/entries`, `${oidc}/logout`]);

  await page.goto(`${kbot}/ui/oidc-complete.html#unbound`);
  await expect(page.getByRole("status")).toContainText("尚未绑定");
  assert.deepEqual(calls, ["handoff", `${api}/entries`, `${oidc}/logout`]);
  console.log("门户 OIDC 浏览器跳转、同源交接与退出检查通过");
} finally {
  await browser.close();
}
