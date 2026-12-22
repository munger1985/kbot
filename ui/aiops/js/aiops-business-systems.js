(function () {
  "use strict";

  const api = "/api/v1/apps/aiops";
  const shell = globalThis.KBotAIOpsShell;
  const request = (path, options) => KBotAIOpsAuth.request(`${api}${path}`, options);
  const state = { items: [], groupsById: new Map(), status: "", search: "", busyId: "", canRestoreSchedules: false };
  const environmentLabels = { PROD: "生产", STG: "预发布", DEV: "开发" };
  const importanceLabels = { 1: "低", 2: "一般", 3: "重要", 4: "关键", 5: "核心" };
  const architectureLabels = {
    SINGLE_INSTANCE: "单实例",
    RAC: "Oracle RAC",
    DG: "Data Guard",
    DATA_GUARD: "Data Guard",
    RAC_DATA_GUARD: "RAC + Data Guard",
    MYSQL_REPLICATION: "MySQL 主从复制",
    MYSQL_GROUP_REPLICATION: "MySQL Group Replication",
    POSTGRES_STREAMING: "PostgreSQL 流复制",
    OGG: "Oracle GoldenGate",
    DEBEZIUM_CDC: "Debezium CDC",
    FLINK_CDC: "Flink CDC",
    DATAX: "DataX 批量同步",
    MIXED_VERSION: "混合版本",
  };

  function environmentLabel(value) {
    return environmentLabels[value] || "其他环境";
  }

  function importanceLabel(value) {
    return `L${value} ${importanceLabels[value] || "未分级"}`;
  }

  function architectureLabel(value) {
    return architectureLabels[value] || "待识别架构";
  }

  function resourceScale(item) {
    const count = Number(item.resource_count || 0);
    return `${count} 个资源`;
  }

  function statusLabel(value) {
    if (value === "ENABLED") return "运行中";
    if (value === "DRAFT") return "草稿";
    return "已下线";
  }

  function responsibilityGroupName(groupId, groupsById) {
    if (!groupId) return "未设置责任组";
    return groupsById.get(String(groupId))?.name || "责任组已不可用";
  }

  function card(item, groupsById) {
    const importanceLevel = Math.min(5, Math.max(1, Number(item.importance_level) || 1));
    const stepLabels = { BUSINESS_INFO: "业务信息", SYSTEM_COMPOSITION: "系统构成", TOPOLOGY_CONFIRMATION: "系统构成" };
    const labels = item.draft_id
      ? `<span>${shell.escape(stepLabels[item.current_step] || "业务信息")}</span>`
      : (item.architecture_labels || []).length
        ? item.architecture_labels.map((label) => `<span>${shell.escape(architectureLabel(label))}</span>`).join("")
        : "<span>待推导</span>";
    const workspaceLabel = item.status === "DRAFT" ? "继续配置" : "进入系统";
    const lifecycleAction = item.status === "ENABLED"
      ? `<details class="business-system-more"><summary>更多⌄</summary><div><button type="button" data-offline-system="${shell.escape(item.business_system_id)}">下线业务系统</button></div></details>`
      : item.status === "DRAFT" && !item.draft_id
        ? `<button type="button" data-enable-system="${shell.escape(item.business_system_id)}">上线</button><details class="business-system-more"><summary>更多⌄</summary><div><button class="danger" type="button" data-delete-system="${shell.escape(item.business_system_id)}">删除草稿</button></div></details>`
        : item.draft_id
          ? `<details class="business-system-more"><summary>更多⌄</summary><div><button class="danger" type="button" data-delete-draft="${shell.escape(item.draft_id)}">删除草稿</button></div></details>`
        : `<button type="button" data-enable-system="${shell.escape(item.business_system_id)}">重新上线</button><details class="business-system-more"><summary>更多⌄</summary><div><button class="danger" type="button" data-delete-system="${shell.escape(item.business_system_id)}">删除业务系统</button></div></details>`;
    const workspaceHref = item.draft_id
      ? `./business-system-workspace.html?id=${encodeURIComponent(item.draft_mode === "EDIT" && item.business_system_id ? item.business_system_id : "new")}&draft=${encodeURIComponent(item.draft_id)}`
      : `./business-system-workspace.html?id=${encodeURIComponent(item.business_system_id)}${item.status === "ENABLED" ? "&view=readonly" : ""}`;
    return `<article class="management-catalog-card business-system-card importance-level-${importanceLevel} ${item.draft_id ? "unpublished-draft-card" : ""}">
      <header><div><p class="eyebrow">${shell.escape(item.system_code)}</p><h3>${shell.escape(item.display_name)}</h3></div>${shell.badge(item.status, item.draft_id ? "未发布草稿" : statusLabel(item.status))}</header>
      <div class="aiops-catalog-card-body" tabindex="0" aria-label="卡片内容"><div class="architecture-tags">${labels}</div>
      <dl>
        <div><dt>环境 / 重要级</dt><dd class="business-system-context"><span>${shell.escape(environmentLabel(item.environment))}</span><strong class="business-importance">${shell.escape(importanceLabel(importanceLevel))}</strong></dd></div>
        <div><dt>资源数量</dt><dd>${shell.escape(resourceScale(item))}</dd></div>
        <div><dt>业务责任组</dt><dd>${shell.escape(responsibilityGroupName(item.responsibility_group_id, groupsById))}</dd></div>
        <div><dt>${item.draft_id ? "发布状态" : "数据保护"}</dt><dd>${item.draft_id ? "尚未写入生产资源表" : "开发中"}</dd></div>
      </dl></div>
      <footer class="management-catalog-action-bar is-compact business-system-card-actions"><div class="management-catalog-meta"><span class="management-catalog-note">更新于 ${shell.escape(shell.fmt(item.updated_at))}</span></div><div class="management-catalog-primary-actions"><a class="row-action" href="${workspaceHref}">${workspaceLabel}</a>${lifecycleAction}</div></footer>
    </article>`;
  }

  function addCard(empty) {
    const help = empty
      ? "当前暂无业务系统；从业务信息开始建立第一个系统"
      : "登记业务归属，再建立主机、容器、数据库、应用与存储的承载关系";
    return `<a class="management-catalog-add-card business-system-add-card" href="./business-system-workspace.html?id=new" data-write-ready>
      <span class="management-catalog-add-mark" aria-hidden="true">+</span><strong>新增业务系统</strong><small>${help}</small>
    </a>`;
  }

  async function load() {
    const [page, draftPage, groupPage] = await Promise.all([
      request("/business-systems?limit=200"),
      request("/business-system-drafts?limit=200"),
      request("/responsibility-groups"),
    ]);
    const systems = page.items || [];
    const enabledSystemIds = new Set(systems.filter((item) => item.status === "ENABLED").map((item) => String(item.business_system_id)));
    const drafts = (draftPage.items || []).filter((item) => !item.business_system_id || !enabledSystemIds.has(String(item.business_system_id))).map((item) => ({
      business_system_id: item.business_system_id || `draft:${item.draft_id}`,
      system_code: "未发布草稿", display_name: item.display_name,
      environment: item.environment || "PROD", importance_level: item.importance_level || 3,
      responsibility_group_id: item.responsibility_group_id || null,
      status: "DRAFT", protection_status: "UNCONFIGURED", resource_count: item.resource_count || 0,
      resource_type_summary: [], architecture_labels: [], row_version: item.revision, updated_at: item.updated_at,
      draft_id: item.draft_id, draft_mode: item.mode, current_step: item.current_step,
    }));
    state.items = [...drafts, ...systems];
    state.groupsById = new Map((groupPage.items || []).map((item) => [String(item.responsibility_group_id), item]));
    render();
  }

  function render() {
    const keyword = state.search.trim().toLocaleLowerCase();
    const items = state.items.filter((item) => (!state.status || item.status === state.status)
      && (!keyword || [item.display_name, item.system_code, responsibilityGroupName(item.responsibility_group_id, state.groupsById), ...(item.architecture_labels || []).flatMap((label) => [label, architectureLabel(label)])]
        .some((value) => String(value || "").toLocaleLowerCase().includes(keyword))));
    document.getElementById("system-count").textContent = `${items.length} 个`;
    document.querySelectorAll("#system-status-filter [data-status]").forEach((button) => button.classList.toggle("active", button.dataset.status === state.status));
    const empty = items.length ? "" : state.items.length ? '<p class="ops-empty">当前筛选条件下没有业务系统。</p>' : "";
    document.getElementById("system-list").innerHTML = `<div class="management-catalog-grid business-system-grid">${addCard(!state.items.length)}${items.map((item) => card(item, state.groupsById)).join("")}</div>${empty}`;
  }

  function itemById(id) {
    return state.items.find((item) => !item.draft_id && String(item.business_system_id) === String(id));
  }

  function confirmAction(title, message, confirmLabel, danger = false) {
    return shell.confirmAction({ title, message, confirmLabel, tone: danger ? "danger" : "warning" });
  }

  async function command(item, action, reason = null, restoreSchedules = false) {
    state.busyId = item.business_system_id;
    try {
      await request(`/business-systems/${encodeURIComponent(item.business_system_id)}/${action}`, {
        method: "POST",
        headers: { "If-Match": `"rv-${item.row_version}"`, "Idempotency-Key": KBotAIOpsAuth.uuid() },
        body: JSON.stringify(reason ? { reason } : { restore_schedules: restoreSchedules }),
      });
      shell.toast(action === "disable" ? "业务系统已下线，调度处理结果见通知中心"
        : item.status === "DRAFT" ? "业务系统已上线" : restoreSchedules ? "业务系统已重新上线，计划恢复情况见通知中心"
        : "业务系统已重新上线。暂停的计划需手动恢复");
      await load();
    } catch (error) { shell.toast(error.message); }
    finally { state.busyId = ""; }
  }

  async function enable(item) {
    if (!item || state.busyId) return;
    const first = item.status === "DRAFT";
    const result = await shell.confirmActionWithOption({
      title: first ? "上线业务系统？" : "重新上线业务系统？",
      message: `确认${first ? "上线" : "重新上线"}“${item.display_name}”？系统会先校验资源与拓扑配置。${first ? "" : "默认不恢复暂停的计划。"}`,
      confirmLabel: first ? "确认上线" : "重新上线", tone: "warning",
      option: !first && state.canRestoreSchedules ? {
        label: "恢复下线时暂停的计划",
        description: "只恢复仍符合条件的计划，不补跑离线期间的任务。备份和演练重新预检通过后才启用。",
      } : undefined,
    });
    if (result.confirmed) await command(item, "enable", null, result.optionSelected);
  }

  async function removeDraft(item) {
    if (!item || state.busyId) return;
    const draft = item.status === "DRAFT";
    const title = draft ? "删除草稿业务系统？" : "删除业务系统？";
    const message = draft
      ? `“${item.display_name}”的未发布系统记录将被永久删除。`
      : `“${item.display_name}”将被逻辑删除，无法重新上线；拓扑和诊断、巡检等历史记录保留。`;
    if (!await confirmAction(title, `${message} 不再被其他系统使用的资源将逻辑退役并停用监控与访问；共享资源完整保留，不会删除真实数据库或主机。`, draft ? "删除草稿" : "确认删除", true)) return;
    state.busyId = item.business_system_id;
    try {
      await request(`/business-systems/${encodeURIComponent(item.business_system_id)}`, { method: "DELETE", headers: { "If-Match": `"rv-${item.row_version}"` } });
      shell.toast("业务系统已删除；独占资源已退役，共享资源和历史记录保留");
      await load();
    } catch (error) { shell.toast(error.message); }
    finally { state.busyId = ""; }
  }

  async function removeUnpublishedDraft(item) {
    if (!item || state.busyId) return;
    if (!await confirmAction(item.draft_mode === "EDIT" ? "丢弃编辑草稿？" : "删除未发布草稿？", `“${item.display_name}”及其中尚未发布的修改将被永久删除，不会影响原业务系统、已有资源或历史记录。`, "删除草稿", true)) return;
    state.busyId = item.draft_id;
    try {
      await request(`/business-system-drafts/${encodeURIComponent(item.draft_id)}`, { method: "DELETE", headers: { "If-Match": `"rv-${item.row_version}"` } });
      shell.toast("未发布草稿已删除。");
      await load();
    } catch (error) { shell.toast(error.message); }
    finally { state.busyId = ""; }
  }

  async function offline(item) {
    if (!item || state.busyId) return;
    const result = await shell.confirmActionWithReason({
      title: "下线业务系统？", tone: "danger", confirmLabel: "确认下线",
      message: `确认下线“${item.display_name}”？将暂停本系统巡检和独占数据库的备份、恢复演练。共享数据库继续保护，保留产物与历史，结果会发到通知中心。`,
      reason: { label: "下线原因", maxLength: 1000, placeholder: "请说明本次下线的业务背景或变更依据" },
    });
    if (result.confirmed) await command(item, "disable", result.reason);
  }

  document.getElementById("system-status-filter").onclick = (event) => {
    const button = event.target.closest("[data-status]");
    if (!button) return;
    state.status = button.dataset.status || "";
    render();
  };
  document.getElementById("system-list").onclick = (event) => {
    const enableButton = event.target.closest("[data-enable-system]");
    const offlineButton = event.target.closest("[data-offline-system]");
    const deleteButton = event.target.closest("[data-delete-system]");
    const deleteDraftButton = event.target.closest("[data-delete-draft]");
    if (enableButton) enable(itemById(enableButton.dataset.enableSystem));
    if (deleteButton) removeDraft(itemById(deleteButton.dataset.deleteSystem));
    if (deleteDraftButton) removeUnpublishedDraft(state.items.find((item) => item.draft_id === deleteDraftButton.dataset.deleteDraft));
    if (offlineButton) void offline(itemById(offlineButton.dataset.offlineSystem));
  };

  document.getElementById("refresh-systems").onclick = load;
  document.getElementById("system-search").oninput = (event) => { state.search = event.target.value; render(); };
  shell.ready.then(access => {
    state.canRestoreSchedules = (access.permissions || []).includes("aiops:plan_manage");
    return load();
  }).catch((error) => shell.toast(error.message));
})();
