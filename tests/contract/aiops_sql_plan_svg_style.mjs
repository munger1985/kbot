import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(process.env.KBOT_BROWSER_REQUIRE_FROM
  || fileURLToPath(new URL("../../../ammolite_cube/apps/portal-web/package.json", import.meta.url)));
const { chromium } = require("@playwright/test");
const chat = new URL("../../ui/aiops/chat.html", import.meta.url);
const markup = readFileSync(chat, "utf8");
const browser = await chromium.launch({ headless: true });

try {
  const page = await browser.newPage();
  // 使用真实聊天页的宿主和样式加载顺序，不连接服务或加载业务脚本。
  await page.setContent(markup.replace(/<script\b[^>]*><\/script>/g, "").replace(/<link\b[^>]*>/g, ""));
  for (const [, href] of markup.matchAll(/<link\s+rel="stylesheet"\s+href="([^"]+)"/g)) {
    await page.addStyleTag({ content: readFileSync(new URL(href, chat), "utf8") });
  }
  await page.addScriptTag({ path: fileURLToPath(new URL("./js/aiops-sql-plan-viewer.js", chat)) });
  const styles = await page.evaluate(() => {
    const nodes = [
      { node_id: 0, parent_id: null, operation: "VIEW" },
      { node_id: 1, parent_id: 0, operation: "TABLE ACCESS FULL", schema_name: "SYS", relation_name: "TEST_TABLE" },
    ];
    document.getElementById("message-list").innerHTML = globalThis.AIOpsSqlPlanViewer.html({
      plan_graph: { schema_version: "SQL_PLAN_GRAPH.v1", database_type: "ORACLE", nodes },
      columns: [{ name: "node_id" }, { name: "operation" }],
      rows: nodes.map(node => [node.node_id, node.operation]),
    });
    const stroke = selector => getComputedStyle(document.querySelector(selector)).stroke;
    return {
      labels: Array.from(document.querySelectorAll(".sql-plan-node text, .sql-plan-node tspan"),
        node => getComputedStyle(node).stroke),
      arrow: stroke(".sql-plan-graph marker path"),
      edge: stroke(".sql-plan-edge"),
      box: stroke(".sql-plan-node rect"),
      icon: stroke("#add-evidence svg path"),
    };
  });
  assert.ok(styles.labels.length > 0 && styles.labels.every(stroke => stroke === "none"), "执行计划文字不能继承图标描边");
  assert.equal(styles.arrow, "none", "箭头使用自身填充，不继承图标描边");
  for (const name of ["edge", "box", "icon"]) {
    assert.notEqual(styles[name], "none", name + " 应保留自身描边");
  }
  process.stdout.write("执行计划图层与聊天图标的 SVG 描边互不影响\n");
} finally {
  await browser.close();
}
