import { backupCycleExpression, backupCycleLabel, readBackupCycle } from "./backup-cycle.js?v=20261125_backup_cycle";
import { mountBackupCyclePicker } from "./backup-schedule-picker.js?v=20261125_backup_cycle";

(function () {
  "use strict";
  const shell = globalThis.KBotAIOpsShell;
  const request = (path, init) => KBotAIOpsAuth.request("/api/v1/apps/aiops" + path, init);
  const element = id => document.getElementById("protection-" + id);
  const form = element("form");
  const query = new URLSearchParams(location.search);
  const fields = form.elements;
  const fullCycle = mountBackupCyclePicker(element("full-cycle"), "全量备份");
  const incrementalCycle = mountBackupCyclePicker(element("incremental-cycle"), "增量备份");
  const backupFields = ["retention_days", "storage_key", "backup_directory", "backup_storage_resource_id", "backup_parallelism", "backup_timeout_seconds", "backup_schedule_window_seconds"];
  const drillFields = ["drill_backup_id", "restore_template_key", "drill_destination_key"];
  const url = () => "/data-protection/resources/" + encodeURIComponent(resourceId);
  const backupHelpDrawer = element("backup-help");
  const backupPreflightDrawer = element("backup-preflight");
  const runDrawer = element("run-detail");
  const backupRepository = settings => (settings.tool === "PGBACKREST" ? settings.storage_key : settings.backup_directory?.replace(/\/+$/, ""))
    || (["PG_BASEBACKUP", "MYSQLDUMP"].includes(settings.tool) ? "平台备份仓库" : null);
  const savedStorageName = id => id ? storageResources.find(item => item.resource_id === id)?.display_name
    || "已关联的存储不在当前业务系统" : "";
  const isNetworkBackup = tool => ["RMAN_REMOTE", "RMAN_SSH", "PG_BASEBACKUP", "MYSQLDUMP"].includes(tool);
  const isOracleBackup = tool => ["RMAN", "RMAN_REMOTE", "RMAN_SCRIPT", "RMAN_SSH"].includes(tool);
  const isOracleSource = tool => tool === "RMAN_SCRIPT" || tool === "RMAN_SSH";
  const unsupportedDrill = tool => isOracleSource(tool);
  const availableNetworkTool = () => view?.db_type === "ORACLE" ? "" : view?.available_network_backup_tool ?? "";
  const savedOracleManual = () => view?.settings.tool === "RMAN_SCRIPT";
  const savedOracleSource = () => view?.settings.tool === "RMAN_SCRIPT" && Boolean(view.settings.backup_execution);
  const oracleSourceUnavailable = () => view?.db_type === "ORACLE" && !view.oracle_source_backup_available;
  let draftBackupTool = "";
  function updateBackupMethod() {
    const remote = isNetworkBackup(draftBackupTool);
    const oracle = isOracleSource(draftBackupTool), manual = draftBackupTool === "RMAN_SCRIPT";
    const client = draftBackupTool === "RMAN_REMOTE";
    element("root-connection").hidden = !client;
    fields.root_connect_name.disabled = fields.root_connect_kind.disabled = !client;
    fields.root_connect_name.required = client && (canSelectOracleScope() || fields.root_connect_kind.value === "SID");
    element("root-label").textContent = canSelectOracleScope() ? "CDB 根库连接名" : "连接名";
    fields.root_connect_name.placeholder = canSelectOracleScope() ? "请填写根库服务名或 SID" : "默认使用 Target 服务名";
    element("execution-title").textContent = oracle ? "源库识别" : "备份执行位置";
    element("oracle-source-note").hidden = element("oracle-source-settings").hidden = !oracle;
    fields.oracle_sid.disabled = !oracle;
    element("oracle-mode-note").textContent = manual ? "DBA 须在数据库服务器或容器内使用具备 SYSBACKUP 权限的操作系统账号执行脚本，并将生成的 JSON 结果文件导入平台。"
      : "平台通过 Oracle Net 连接目标库。备份账号须具备 SYSBACKUP 权限。若目标为 PDB，请填写根库的服务名或 SID。";
    element("backup-warehouse-title").textContent = oracle ? "备份仓库" : "仓库与身份";
    for (const id of ["backup-user-field", "backup-password-field", "backup-identity-note"]) {
      element(id).hidden = oracle;
    }
    element("backup-identity-note").textContent = (view.has_backup_identity ? "备份身份已保管。" : "尚未配置备份身份。") + " 不更换时留空。";
    element("local-worker").hidden = remote || oracle;
    element("no-workers").hidden = remote || oracle || (view.backup_workers ?? []).some(worker => worker.online);
    element("use-remote").hidden = remote || oracle || !availableNetworkTool();
    element("repository").hidden = draftBackupTool !== "PGBACKREST";
    element("directory").hidden = draftBackupTool === "PGBACKREST" || (remote && !oracle && !client
      && !(view.settings.tool === draftBackupTool && view.settings.backup_directory));
    fields.backup_directory.placeholder = remote && !oracle && !client ? "留空使用平台备份仓库" : "/srv/backups/database";
    fields.backup_directory.required = oracle || client;
    element("parallelism").hidden = fields.backup_parallelism.disabled = remote;
    for (const [id, name] of [["backup-timeout", "backup_timeout_seconds"], ["backup-window", "backup_schedule_window_seconds"]]) {
      element(id).hidden = manual;
      fields[name].disabled = manual;
    }
    const toolNote = element("tool-note");
    toolNote.hidden = remote && !oracle && !client;
    if (oracle) {
      toolNote.textContent = "填写 Oracle 服务端或容器内已准备好的绝对目录。";
    } else if (client) {
      toolNote.textContent = "请使用专用备份账号，不使用 SYS 或 SYSTEM。备份目录须为数据库进程可写的绝对路径，无需创建 Oracle DIRECTORY 对象。容器部署时请填写容器内的持久卷路径。";
    } else if (remote) {
      toolNote.textContent = "";
    } else {
      toolNote.textContent = view.backup_template_key
        ? "工具要求：" + view.backup_tool_requirement + " · 内置预设 " + view.backup_template_key + " v" + view.backup_template_version
        : "登记版本暂无内置预设，不能启用定时备份。";
    }
  }
  const canSelectOracleScope = () => view?.db_type === "ORACLE" && view.oracle_container_scope === "PDB";
  function executionFields() {
    if (isOracleSource(draftBackupTool)) return [];
    if (isNetworkBackup(draftBackupTool) || view?.db_type === "ORACLE") return [];
    return [["data_directory", "源数据目录"], ...(draftBackupTool === "PGBACKREST"
      ? [["socket_directory", "套接字目录"], ["port", "数据库端口", true], ["system_identifier", "PostgreSQL 系统标识"]]
      : [["socket", "套接字文件"], ["server_uuid", "MySQL Server UUID"]])];
  }
  function updateExecutionFields() {
    const definitions = executionFields();
    const active = Boolean(definitions.length && fields.backup_worker_id.value.trim());
    element("execution-fields").hidden = !active;
    for (const [key] of definitions) fields[key].required = active;
  }
  fields.root_connect_kind.addEventListener("change", updateBackupMethod);
  function assignExecution(execution) {
    fields.root_connect_kind.value = execution?.root_connect_kind || "SERVICE";
    fields.root_connect_name.value = execution?.root_connect_name || "";
    fields.oracle_sid.value = isOracleSource(draftBackupTool) ? execution?.oracle_sid ?? "" : "";
    const workers = view.backup_workers ?? [];
    const choice = node("option", "选择执行位置");
    choice.value = "";
    fields.backup_worker_id.replaceChildren(choice, ...workers.map(worker => {
      const option = node("option", worker.display_name + (worker.online ? "" : "（离线）"));
      option.value = worker.worker_id;
      option.disabled = !worker.online;
      return option;
    }));
    const workerId = workers.some(worker => worker.worker_id === execution?.worker_id) ? execution.worker_id : "";
    fields.backup_worker_id.value = workerId;
    const container = element("execution-fields");
    container.replaceChildren(...executionFields().map(([key, title, numeric]) => {
      const input = node("input"), label = node("label", title + " ", "control-field");
      input.name = key;
      input.value = execution?.[key] ?? (key === "port" ? "5432" : "");
      if (numeric) input.inputMode = "numeric";
      label.append(input);
      return label;
    }));
    updateExecutionFields();
  }
  fields.backup_worker_id.addEventListener("change", updateExecutionFields);
  function selectNetworkBackup() {
    draftBackupTool = availableNetworkTool();
    fields.backup_directory.value = "";
    assignExecution(null);
    updateBackupMethod();
    updateOracleScope();
    state();
  }
  element("use-remote").addEventListener("click", selectNetworkBackup);
  fields.oracle_mode.addEventListener("change", () => {
    const previous = Object.fromEntries(executionFields().map(([key]) => [key, fields[key].value]));
    previous.oracle_sid = fields.oracle_sid.value;
    draftBackupTool = fields.oracle_mode.value;
    clearIdentity();
    assignExecution(previous);
    updateBackupMethod();
    updateOracleScope();
    state();
  });
  const savedOracleScope = () => !isOracleBackup(view?.settings.tool) ? ""
    : !canSelectOracleScope() || view.settings.oracle_backup_scope === "DATABASE" ? "整库"
      : ["仅 PDB", view.oracle_pdb_name].filter(Boolean).join(" · ");
  const isDrillWorkspace = () => area === "drill";
  const title = "数据保护";
  const planDrawer = element("plan-drawer");
  element("page-title").textContent = element("guide-title").textContent = document.title = title;
  element("plan-body").append(form);
  const selectionGuide = "请在左侧选择业务系统，再选择要查看或配置保护的数据库。";
  const unavailableSystem = "指定业务系统不在可选目录中。这里只显示运行中且包含数据库的业务系统。";
  const databaseCount = item => item.resource_type_summary.find(entry => entry.resource_type_key === "DATABASE")?.count ?? 0;
  const systemRows = new Map();
  let selectedSystem = null, resourceId = "", resources = [], systemVersion = 0, preferredResourceId = "";
  let storageResources = [];
  let view = null, canEdit = false, busy = false;
  const canEditPlan = kind => kind === "backup" ? view?.can_edit_backup === true : canEdit;
  let readingPreflight = false;
  let backupPreflightSubmitError = "";
  let awaitingOracleDiscovery = false, oracleDiscoveryIssues = [];
  let section = "backup", editing = false, selectedDay = "";
  const initialArea = query.get("view");
  let area = ["drill", "replication"].includes(initialArea) ? initialArea : "backup", workTab = "plans";
  const node = (tag, content, className) => {
    const value = document.createElement(tag);
    if (content !== undefined) value.textContent = content;
    if (className) value.className = className;
    return value;
  };
  function facts(container, rows) {
    container.replaceChildren(...rows.map(([label, value]) => {
      const row = node("div"), detail = node("dd");
      detail.append(value);
      row.append(node("dt", label), detail);
      return row;
    }));
  }
  function state() {
    for (const {button} of systemRows.values()) button.disabled = busy || editing;
    for (const radio of element("databases").querySelectorAll("input")) {
      radio.disabled = busy || editing;
      radio.checked = radio.dataset.resourceId === resourceId;
      radio.parentElement.classList.toggle("is-selected", radio.checked);
    }
    for (const group of form.querySelectorAll("[data-editor]")) {
      const mode = group.dataset.backupMode;
      group.hidden = group.dataset.editor !== section || (mode === "oracle" && !view?.oracle_source_backup_available)
        || (mode === "scheduled" && draftBackupTool === "RMAN_SCRIPT")
        || (mode === "execution-location" && isNetworkBackup(draftBackupTool))
        || (mode === "execution-config" && draftBackupTool === "RMAN_SSH");
      group.disabled = group.hidden || !editing || busy || !canEditPlan(section);
    }
    for (const nav of ["area", "tabs"]) {
      for (const button of element(nav).querySelectorAll("button")) {
        button.setAttribute("aria-pressed", (nav === "area" ? button.dataset.area === area : button.dataset.tab === workTab));
        button.disabled = busy || editing;
      }
    }
    const drillWorkspace = isDrillWorkspace();
    const replication = area === "replication";
    element("guide-title").textContent = drillWorkspace ? "恢复演练" : title;
    element("refresh").disabled = busy || editing;
    element("replication").hidden = !replication;
    element("selection-guide").hidden = replication || Boolean(view);
    element("panel").hidden = replication || !view;
    element("work").hidden = replication;
    const board = drillWorkspace && remoteDrill();
    element("panel").classList.toggle("protection-drill-page", board);
    element("drill-board").hidden = !board;
    if (board) renderDrillBoard();
    element("tabs").hidden = !drillWorkspace || board;
    element("isolation").hidden = !drillWorkspace;
    element("isolation").textContent = "仅允许使用独立空环境和只读备份介质。未取得主备宿主机、数据卷及网络隔离证据时禁止恢复写入。" + (view?.drill_preflight_reason || "");
    element("remote-drill-note").hidden = !drillWorkspace || !unsupportedDrill(view?.settings.tool);
    element("plans").hidden = board || drillWorkspace && workTab !== "plans";
    element("week").hidden = !drillWorkspace && savedOracleManual();
    element("history").hidden = board || drillWorkspace && workTab !== "reports";
    element("plan-detail").hidden = !drillWorkspace;
    element("panel").classList.toggle("protection-backup-page", !drillWorkspace);
    element("backup-actions").hidden = drillWorkspace;
    element("backup-overview").hidden = drillWorkspace;
    element("save").disabled = busy || !canEditPlan(section);
    element("save").textContent = busy ? "保存中…" : "保存草稿";
    element("cancel").disabled = busy;
    element("close-plan").disabled = busy;
    const backupEdit = section === "backup";
    element("save-warning").hidden = !(backupEdit
      ? view?.next_backup_at || view?.backup_preflight_status === "PENDING"
      : view?.next_drill_at || view?.drill_preflight_status === "PENDING");
    element("save-warning").textContent = backupEdit ? "修改备份配置后，需重新预检并启用备份。" : "保存后，需重新预检并启用演练。";
    element("editor-preview").hidden = section !== "drill";
    form.hidden = !editing;
    if (view) renderPlans();
  }
  element("area").addEventListener("click", event => {
    const button = event.target.closest("button[data-area]");
    if (!button || busy || editing || button.dataset.area === area) return;
    area = button.dataset.area;
    workTab = "plans";
    const locationUrl = new URL(location.href);
    if (area === "backup") locationUrl.searchParams.delete("view");
    else locationUrl.searchParams.set("view", area);
    history.replaceState(history.state, "", locationUrl);
    element("message").textContent = "";
    if (view) {
      renderSchedule();
      renderHistory();
    }
    state();
  });
  element("tabs").addEventListener("click", event => {
    const button = event.target.closest("button[data-tab]");
    if (!button || busy || editing) return;
    workTab = button.dataset.tab;
    element("message").textContent = "";
    state();
  });
  function edit(kind) {
    if (!view || !canEditPlan(kind) || busy || editing) return;
    section = kind;
    assignDraft(view);
    if (kind === "backup" && view.oracle_source_backup_available && draftBackupTool !== "RMAN_SCRIPT") {
      draftBackupTool = fields.oracle_mode.value = "RMAN_REMOTE";
      assignExecution(view.settings.backup_execution);
      updateBackupMethod();
      updateOracleScope();
    }
    editing = true;
    element("message").textContent = element("form-message").textContent = "";
    state();
    element("plan-title").textContent = kind === "backup" ? "备份计划与设置" : "恢复演练计划";
    element("plan-database").textContent = element("database-name").textContent;
    renderEditorPreview();
    planDrawer.showModal();
  }
  function finishEditing() {
    editing = false;
    if (planDrawer.open) planDrawer.close();
    state();
    if (!isDrillWorkspace()) element("backup-edit").focus();
    else element("plan-rows").querySelector('[data-edit-kind="' + section + '"]')?.focus();
  }
  function cancelEdit() {
    if (busy || !view) return;
    assignDraft(view);
    element("form-message").textContent = "";
    finishEditing();
  }
  element("backup-edit").addEventListener("click", () => edit("backup"));
  element("backup-enable").addEventListener("click", () => changeSchedule("backup"));
  element("cancel").addEventListener("click", cancelEdit);
  element("close-plan").addEventListener("click", cancelEdit);
  planDrawer.addEventListener("cancel", event => event.preventDefault());
  function clearIdentity() {
    for (const name of ["backup_username", "backup_password", "restore_username", "restore_password"]) fields[name].value = "";
  }
  function updateBackupStrategy() {
    const strategy = fields.backup_strategy.value;
    const cron = strategy === "CRON", rotation = strategy === "ROTATION";
    fullCycle.configure(!rotation, cron);
    incrementalCycle.configure(cron, true);
    for (const id of ["cycle-start", "cycle-days", "full-time", "incremental-time"]) {
      const input = fields[id.replace("-", "_")];
      element(id).hidden = input.disabled = !rotation;
      input.required = rotation;
    }
    element("cycle-hint").hidden = !cron;
    element("rotation-hint").hidden = !rotation;
    element("baseline-hint").hidden = strategy === "FULL";
  }
  function updateOracleScope() {
    const selectable = canSelectOracleScope(), pdbOnly = selectable && fields.oracle_backup_scope.value === "PDB";
    element("oracle-scope").hidden = !selectable || draftBackupTool === "RMAN_SSH";
    const hint = element("oracle-scope-hint");
    hint.hidden = draftBackupTool === "RMAN_SSH" || !isOracleBackup(draftBackupTool) || (selectable && !pdbOnly);
    hint.textContent = selectable ? "仅备所选 PDB 的数据文件，归档、控制文件和 SPFILE 仍来自 CDB。" : "备份范围：整库";
    fields.oracle_backup_scope.options[0].textContent = ["仅绑定的 PDB", view?.oracle_pdb_name].filter(Boolean).join(" · ");
    const fullOnly = pdbOnly || isNetworkBackup(draftBackupTool) || isOracleSource(draftBackupTool);
    for (const option of fields.backup_strategy.options) option.hidden = option.disabled = fullOnly && option.value !== "FULL";
    if (fullOnly) fields.backup_strategy.value = "FULL";
    updateBackupStrategy();
  }
  fields.oracle_backup_scope.addEventListener("change", () => { updateOracleScope(); updateExecutionFields(); });
  fields.backup_strategy.addEventListener("change", updateBackupStrategy);
  function assignDraft(value) {
    draftBackupTool = value.settings.tool;
    clearIdentity();
    const savedStorage = value.settings.backup_storage_resource_id;
    const choices = [new Option("不关联存储资产", ""), ...storageResources.map(item => new Option(item.display_name, item.resource_id))];
    if (savedStorage && !storageResources.some(item => item.resource_id === savedStorage)) {
      const missing = new Option(savedStorageName(savedStorage), savedStorage);
      missing.disabled = true;
      choices.push(missing);
    }
    fields.backup_storage_resource_id.replaceChildren(...choices);
    const network = isNetworkBackup(value.settings.tool);
    fields.drill_site.closest("label").hidden = fields.drill_immediate.closest("label").hidden = element("rules").hidden = !remoteDrill();
    fields.drill_destination_key.closest("label").hidden = remoteDrill();
    fields.drill_site.replaceChildren(new Option("选择已授权的就绪环境",""),...readySites().map(site=>new Option(site.key+" · "+site.instance+" · "+site.hostname,site.key)));
    fields.drill_site.value = value.settings.drill_destination_key || "";
    fields.drill_immediate.checked = Boolean(value.settings.drill_immediate);
    if (remoteDrill()) renderRules();
    const choice = node("option", "选择已校验的全备");
    choice.value = "";
    fields.drill_backup_id.replaceChildren(choice, ...(value.backup_sets || []).filter(row => row.drill_candidate).map(row => {
      const option = node("option", row.artifact_reference);
      option.value = row.run_id;
      return option;
    }));
    fields.drill_backup_id.closest("label").hidden = !network;
    fields.drill_backup_id.required = network;
    fields.restore_template_key.closest("label").hidden = network;
    fields.drill_mode.querySelector('[value="CRON"]').disabled = network;
    for (const name of [...drillFields, ...backupFields]) fields[name].value = value.settings[name] ?? "";
    fields.backup_timeout_seconds.value = value.settings.backup_timeout_seconds ?? value.settings.timeout_seconds;
    fields.backup_schedule_window_seconds.value = value.settings.backup_schedule_window_seconds ?? value.settings.schedule_window_seconds;
    const rotation = value.settings.backup_rotation;
    fields.backup_timezone.value = rotation?.timezone ?? value.settings.backup_schedule?.timezone ?? "UTC";
    fields.drill_timezone.value = value.settings.drill_schedule?.timezone ?? "UTC";
    fields.backup_strategy.value = rotation ? "ROTATION" : value.settings.backup_incremental_schedule ? "CRON" : "FULL";
    fields.oracle_backup_scope.value = value.settings.oracle_backup_scope ?? "PDB";
    fields.oracle_mode.value = draftBackupTool === "RMAN_SCRIPT" ? "RMAN_SCRIPT" : "RMAN_REMOTE";
    assignExecution(value.settings.backup_execution);
    updateBackupMethod();
    fullCycle.load(value.settings.backup_schedule?.cron);
    incrementalCycle.load(value.settings.backup_incremental_schedule?.cron);
    fields.cycle_start.value = rotation?.start_date ?? "";
    fields.cycle_days.value = rotation?.cycle_days ?? 3;
    fields.full_time.value = rotation?.full_time ?? "02:00";
    fields.incremental_time.value = rotation?.incremental_time ?? "02:00";
    updateOracleScope();
    fields.drill_cron.value = value.settings.drill_schedule?.cron ?? "";
    fields.drill_once.value = value.settings.drill_schedule?.once_at ?? "";
    fields.drill_mode.value = network || fields.drill_once.value ? "ONCE" : "CRON";
    updateDrillMode();
  }
  function assign(value) {
    view = value;
    selectedDay = value.schedule_preview?.days[0]?.date || "";
    assignDraft(value);
    element("selection-guide").hidden = true;
    element("panel").hidden = false;
    element("system-name").textContent = selectedSystem.display_name;
    element("database-facts").textContent = [view.db_type, view.db_version, view.db_role].filter(Boolean).join(" · ");
    renderSchedule();
    renderHistory();
  }
  let showSets = false;
  const activeBackup = () => view?.recent_runs.find(run => run.operation === "BACKUP"
    && ["QUEUED", "RUNNING", "UNKNOWN"].includes(run.status));
  let historyPage = 1;
  const rowsPerPage = () => Math.max(3, Math.min(8, Math.floor((window.innerHeight - 650) / 46)));
  let pageSize = rowsPerPage();
  const resultFilter = element("result-filter");
  function resetHistory() {
    showSets = false;
    historyPage = 1;
    resultFilter.value = "";
  }
  function changePage(page) {
    historyPage = page;
    if (view) renderHistory();
  }
  element("sets").onclick = () => { if (!showSets) { showSets = true; changePage(1); } };
  element("tasks").onclick = () => { if (showSets) { showSets = false; changePage(1); } };
  resultFilter.onchange = () => changePage(1);
  element("prev").onclick = () => changePage(historyPage - 1);
  element("next").onclick = () => changePage(historyPage + 1);
  window.addEventListener("resize", () => {
    if (pageSize === rowsPerPage()) return;
    pageSize = rowsPerPage();
    if (!isDrillWorkspace()) changePage(1);
    else if (remoteDrill()) { drillPage=1; renderDrillBoard(); }
  });
  const states = {QUEUED:"等待执行", RUNNING:"运行中", SUCCEEDED:"成功", FAILED:"失败", REJECTED:"已拒绝", SKIPPED:"已跳过", UNKNOWN:"状态未确认"};
  function runLabels(run) {
    const kind = run.trigger === "CHECK" ? "环境检查" : run.trigger === "FULL" ? "立即全备" : run.operation === "BACKUP" ? [
      {PDB:"PDB", DATABASE:"整库"}[run.oracle_backup_scope],
      {INCREMENTAL:"增量备份", FULL:"全量备份"}[run.backup_kind] || "备份",
    ].filter(Boolean).join(" · ") : "恢复演练";
    const result = run.status === "SUCCEEDED" && run.backup_verified === true ? "成功 · 备份集已校验"
      : run.result_source === "ORACLE_SCRIPT_IMPORT" ? "手动导入 · " + (run.status === "SUCCEEDED" ? "脚本报告成功" : "脚本报告失败")
      : states[run.status] || run.status;
    return {kind, result};
  }
  function runTable(title, entries) {
    const table = node("table", undefined, "protection-run-table");
    table.createCaption().textContent = title;
    const body = table.createTBody();
    for (const [label, value] of entries) {
      const heading = node("th", label);
      heading.scope = "row";
      body.insertRow().append(heading, node("td", value));
    }
    return table;
  }
  const remoteDrill = () => ["RMAN_REMOTE","PG_BASEBACKUP","MYSQLDUMP"].includes(view?.settings.tool);
  const readySites = () => (view?.drill_environments || []).filter(site => site.status === "READY" && site.authorized && site.tool === view.settings.tool);
  const drillRows = () => (view?.recent_runs || []).filter(run => run.operation === "DRILL");
  const activeDrill = () => drillRows().find(run => ["QUEUED","RUNNING","UNKNOWN"].includes(run.status));
  let reportsOnly = false, issuesOnly = false, drillPage = 1;

  const siteStatus = { RESERVED:'已预留', RUNNING:'演练中', UNKNOWN:'状态未确认', READY:'就绪', PENDING:'待授权', USED:'已使用', OFFLINE:'离线', ISOLATION_UNVERIFIED:'隔离异常' }
  function siteRows(site) {
    return [['主机 / 实例', site.hostname+' / '+site.instance], ['工具',site.tool], ['数据目录',site.path],
      ['可用 / 要求', site.available_bytes.toLocaleString()+' / '+site.required_bytes.toLocaleString()+' B'],
      ['授权对象',site.objects.join('、') || '未登记'], ['最近检查',site.checked_at]]
  }
  function drillGroups(run) {
    const verified = run.drill_verified_objects || []
    return [
      { title:'任务概况', rows:[['任务 ID',run.run_id],['来源备份',run.source_backup_id || '—'],['演练环境',run.drill_environment || '—'],['结果',states[run.status]],['耗时',runDuration(run)]] },
      { title:'执行阶段', rows:run.drill_stages?.length ? run.drill_stages.map(item=>[item.name,item.at]) : [['当前阶段',run.stage || '暂无阶段记录']] },
      { title:'数据库验证', rows:[['隔离检查',run.drill_isolated?'通过':'未确认'],['介质核验',run.drill_media_verified?'通过':'未确认'],['恢复坐标',run.drill_coordinate || '未确认'],['实例关停',run.drill_shutdown?'已关闭，保留现场':'未确认']] },
      { title:'业务对象验证', rows:verified.length ? verified.map(name=>[name,'通过']) : [['验证结果','未确认']] }
    ]
  }

  function action(label, click, primary = false) {
    const button = node("button", label, primary ? "primary-button" : "secondary-button");
    button.type = "button";
    button.disabled = busy || editing;
    button.onclick = click;
    return button;
  }
  async function drillAction(fields, message) {
    const current = view, id = resourceId;
    if (!current || !canEdit || !current.can_edit_backup || busy) return;
    if (!await shell.confirmAction({title:fields.confirmation_id ? "确认执行恢复演练？" : "恢复演练", message})
        || busy || id !== resourceId
        || (current !== view && !(fields.stop_run_id && fields.stop_run_id === activeDrill()?.run_id && current.revision === view?.revision))) return;
    busy = true;
    element("message").textContent = "";
    state();
    try {
      const updated = await request(url()+"/drill-schedule", {
        method:"PUT", body:JSON.stringify({expected_revision:current.revision, enabled:false, ...fields}),
      });
      if (id === resourceId) assign(updated);
    } catch (error) {
      element("message").textContent = [409,422].includes(error.status) ? error.message : "请求未确认，请刷新核对任务状态。";
    } finally { busy = false; state(); }
  }
  function showDrillDetail(run) {
    const drawer = element("drill-detail");
    drawer.classList.remove("protection-drawer-wide");
    const log = node("details");
    log.open = run.status !== "SUCCEEDED";
    log.append(node("summary","执行日志"), node("div",run.message || "暂无补充说明","drill-log"));
    element("drill-detail-title").textContent = "演练任务详情";
    element("drill-detail-content").replaceChildren(...drillGroups(run).map(group=>runTable(group.title,group.rows)),log);
    drawer.showModal();
  }
  function showSites() {
    const drawer = element("drill-detail");
    drawer.classList.add("protection-drawer-wide");
    const sites = view.drill_environments || [];
    const body = element("drill-detail-content");
    element("drill-detail-title").textContent = "环境管理";
    body.replaceChildren(node("p","仅允许独立宿主、专用空目录和只读介质。授权后仍须预检，不会自动启动恢复。"));
    if (!sites.length) body.append(node("p","暂无登记环境。请由管理员在独立演练机配置并启动 Restore Worker，核实权限与隔离证明后刷新。"));
    for (const site of sites) {
      body.append(runTable(site.key+" · "+(siteStatus[site.status] || "检查未通过"),siteRows(site)));
      if (canEdit && view.can_edit_backup) {
        const grant = action(site.authorized ? "撤销授权" : "授权环境", () => {
          element("drill-detail").close();
          drillAction({environment_action:site.authorized?"DISABLE":"AUTHORIZE", environment_key:site.key},
            (site.authorized?"撤销授权并取消该环境的安排：":"授权当前资源使用：")+site.key+" · "+site.path);
        });
        grant.disabled = !site.authorized && site.status !== "PENDING";
        body.append(grant);
      }
    }
    drawer.showModal();
  }
  let drillHistory, drillQuery, drillSource;
  function loadDrillHistory() {
    const query = new URLSearchParams({offset:(drillPage-1)*pageSize,limit:pageSize,reports:reportsOnly,issues:issuesOnly}).toString();
    if (drillSource === view && drillQuery === query) return;
    drillSource=view; drillQuery=query; drillHistory=null;
    const source=view;
    request(url()+"?"+query).then(current=>{
      if (source!==view || query!==drillQuery || current.drill_total==null || !isDrillWorkspace()) return;
      drillHistory={total:current.drill_total, rows:current.drill_history || []};
      drillPage=Math.min(drillPage,Math.max(1,Math.ceil(drillHistory.total/pageSize)));
      renderDrillBoard();
    }).catch(()=>{
      if (source!==view || query!==drillQuery) return;
      element("message").textContent="无法读取完整演练历史，当前仅显示近期记录。";
      if (drillPage!==1) { drillPage=1; renderDrillBoard(); }
    });
  }
  function renderDrillBoard() {
    loadDrillHistory();
    const board = element("drill-board"), current = view.settings;
    const runs = drillRows(), last = runs[0], active = activeDrill(), ready = readySites();
    const zone = current.drill_schedule?.timezone || "UTC", allowed = canEdit && view.can_edit_backup;
    const head = node("div",undefined,"drill-toolbar"), overview = node("dl",undefined,"protection-facts");
    head.append(node("h3","恢复演练"), action("环境管理", showSites));
    if (allowed) head.append(action(current.drill_backup_id ? "编辑演练计划" : "新建恢复演练",()=>edit("drill"),true));
    facts(overview, [
      ["可演练备份集",(view.backup_sets||[]).filter(row=>row.drill_candidate).length+" 份"],
      ["可用环境",ready.length+" 个"],["最近演练",last ? formatTime(last.scheduled_at,zone) : "尚未演练"],
      ["数据库恢复耗时",last?.drill_restore_seconds == null ? "—" : last.drill_restore_seconds+" 秒"],
      ["最近结果",last ? states[last.status] : "—"],
    ]);
    board.replaceChildren(head,overview);
    if (active) {
      const progress = node("div","当前演练 · "+(active.drill_environment||"")+" · "+(active.stage||states[active.status])+" "+(active.message||""),"protection-guard");
      if (active.status === "RUNNING" && allowed) progress.append(action("请求停止",()=>drillAction({stop_run_id:active.run_id},"请求在下一个安全检查点停止？")));
      board.append(progress);
    }
    if (current.drill_backup_id) {
      const box = node("div",undefined,"protection-guard");
      const status = view.next_drill_at ? "已安排："+formatTime(view.next_drill_at,zone)
        : ({PENDING:"正在预检",READY:"预检通过，等待发起人确认",REJECTED:"预检未通过"}[view.drill_preflight_status] || "尚未安排");
      box.append(node("strong",current.drill_destination_key+" · "+(current.drill_immediate?"确认后立即执行":formatTime(current.drill_schedule?.once_at,zone))),
        node("p","来源备份："+current.drill_backup_id),node("p",status+" "+(view.drill_preflight_reason||"")));
      if (view.drill_preflight_status==="READY") box.append(runTable("本次预检结果",[
        ["执行环境","主备隔离、空目录与容量检查通过"],
        ["工具与身份","工具版本匹配，已读取演练专用身份"],
        ["备份介质","指定备份集只读复核通过，执行前将重新检查"],
      ]));
      if (allowed && (!active || active.status==="QUEUED")) {
        const cancel = Boolean(view.next_drill_at || ["PENDING","READY"].includes(view.drill_preflight_status));
        const site = ready.find(item=>item.key===current.drill_destination_key);
        if (site && view.drill_confirmation_id) box.append(action("确认执行",()=>drillAction({enabled:true,confirmation_id:view.drill_confirmation_id},
          "来源备份："+current.drill_backup_id+"。目标："+site.key+" / "+site.instance+" · "+site.path+"。仅恢复至此独立环境，完成后关闭实例并保留现场。"),true));
        const check = action(cancel?"取消安排":"执行预检",()=>drillAction({enabled:!cancel},cancel?"取消本次演练安排？":"仅检查环境与介质，不执行恢复。"));
        check.disabled ||= !site && !cancel;
        box.append(check);
      }
      board.append(box);
    }
    const toolbar = node("div",undefined,"drill-toolbar");
    for (const report of [false,true]) {
      const button = action(report?"执行报告":"演练任务",()=>{ reportsOnly=report; drillPage=1; renderDrillBoard(); });
      button.setAttribute("aria-pressed",String(reportsOnly===report));
      toolbar.append(button);
    }
    const label = node("label",drillHistory?"演练记录":"近期记录","history-filter"), filter = node("select");
    filter.setAttribute("aria-label","筛选演练结果");
    filter.append(new Option("全部结果","all"),new Option("仅看异常","issues"));
    filter.value = issuesOnly ? "issues" : "all";
    filter.onchange = ()=>{ issuesOnly=filter.value==="issues"; drillPage=1; renderDrillBoard(); };
    label.append(filter);
    toolbar.append(label);
    board.append(toolbar);
    const list = runs.filter(run=>(!reportsOnly||run.report_id)&&(!issuesOnly||["FAILED","REJECTED","UNKNOWN","SKIPPED"].includes(run.status)));
    const total = drillHistory?.total ?? list.length;
    if (!total) { board.append(node("p","暂无符合条件的演练记录。")); return; }
    const pages = Math.ceil(total/pageSize);
    const start = (drillPage-1)*pageSize;
    const scroll = node("div",undefined,"protection-table-scroll"), table=node("table",undefined,"protection-table");
    table.createTHead().insertRow().append(...["执行时间","来源备份","环境","阶段","结果","耗时","操作"].map(name=>node("th",name)));
    const body = table.createTBody();
    for (const run of drillHistory?.rows ?? list.slice(start,start+pageSize)) {
      const source = view.backup_sets?.find(row=>row.run_id===run.source_backup_id);
      const operations = node("td");
      operations.append(action("详情",()=>showDrillDetail(run)));
      if (run.report_id) {
        const link=node("a","演练报告");
        link.href="./report-detail.html?id="+encodeURIComponent(run.report_id);
        operations.append(link);
      }
      const row = body.insertRow();
      row.onclick = event => { if (!event.target.closest("button,a")) showDrillDetail(run); };
      row.append(...[formatTime(run.claimed_at || run.scheduled_at,zone),
        source?formatTime(source.completed_at,zone):run.source_backup_id?.slice(0,8)||"—",run.drill_environment||"—",run.stage||"—",states[run.status],runDuration(run)].map(value=>node("td",value)),operations);
    }
    scroll.append(table);
    const footer=node("footer",undefined,"history-pages");
    const previous=action("上一页",()=>{drillPage--;renderDrillBoard();}), next=action("下一页",()=>{drillPage++;renderDrillBoard();});
    previous.disabled ||= drillPage===1;
    next.disabled ||= drillPage===pages;
    footer.append(node("span","第 "+(start+1)+"–"+Math.min(start+pageSize,total)+" 条，共 "+total+" 条"),previous,node("span",drillPage+" / "+pages),next);
    board.append(scroll,footer);
  }
  element("drill-close").onclick = () => element("drill-detail").close();
  function renderRules() {
    const site = readySites().find(item=>item.key===fields.drill_site.value);
    const rules = element("rules");
    rules.replaceChildren();
    if (!readySites().length) rules.append(node("p","暂无就绪环境，请先在环境管理中核对登记及授权。"));
    if (!site) return;
    rules.append(node("p","业务表最低记录数：0 仅检查表存在，1 表示非空。"));
    for (const name of site.objects) {
      const label = node("label",name), input=node("input");
      input.type="number"; input.min="0"; input.max="1000000"; input.required=true;
      input.dataset.object=name;
      input.value=view.settings.drill_rules?.find(rule=>rule.name===name)?.minimum_rows ?? 1;
      label.append(input);
      rules.append(label);
    }
  }
  fields.drill_site.onchange = renderRules;
  fields.drill_immediate.onchange = updateDrillMode;
  function renderHistory() {
    const drillWorkspace = isDrillWorkspace();
    let runs = view.recent_runs.filter(run => run.operation === (drillWorkspace ? "DRILL" : "BACKUP"));
    const listing = showSets && !drillWorkspace;
    const sets = view.backup_sets || [];
    element("history").setAttribute("aria-labelledby", drillWorkspace ? "protection-reports-title" : "protection-records");
    element("records").hidden = drillWorkspace;
    element("set-note").hidden = !listing || !sets.length;
    element("tasks").setAttribute("aria-pressed", String(!listing));
    element("sets").setAttribute("aria-pressed", String(listing));
    element("sets").textContent = "备份集 · " + sets.length;
    element("reports-title").hidden = !drillWorkspace;
    element("filter").hidden = drillWorkspace || listing;
    if (listing) runs = sets;
    else if (!drillWorkspace && resultFilter.value) {
      runs = runs.filter(run => resultFilter.value === "issues"
        ? ["FAILED", "REJECTED", "UNKNOWN", "SKIPPED"].includes(run.status)
        : run.status === resultFilter.value);
    }
    element("pages").hidden = drillWorkspace || !runs.length;
    if (!drillWorkspace) {
      const total = runs.length, pages = Math.max(1, Math.ceil(total / pageSize));
      historyPage = Math.max(1, Math.min(historyPage, pages));
      const start = (historyPage - 1) * pageSize;
      runs = runs.slice(start, start + pageSize);
      element("range").textContent = "第 " + (start + 1) + "–" + (start + runs.length) + " 条，共 " + total + " 条";
      element("page").textContent = historyPage + " / " + pages;
      element("prev").disabled = historyPage === 1;
      element("next").disabled = historyPage === pages;
    }
    const headers = listing ? ["完成时间", "工具", "备份集引用", "大小", "证据"]
      : ["计划时刻", "类型", "实际结果", "耗时", "详情"];
    element("history-table").querySelectorAll("th").forEach((th, i) => { th.textContent = headers[i]; });
    element("reports-title").textContent = drillWorkspace ? "近期演练" : "备份运行";
    element("no-history").textContent = listing ? "没有已校验的备份集。" : drillWorkspace ? "暂无演练记录。" : resultFilter.value ? "没有符合筛选条件的任务。" : "暂无备份运行记录。";
    element("run-fact").textContent = listing ? "大小" : drillWorkspace ? "说明" : "耗时";
    element("run-action").textContent = listing ? "证据" : drillWorkspace ? "报告" : "详情";
    element("no-history").hidden = Boolean(runs.length);
    element("history-table").hidden = !runs.length;
    element("history-rows").replaceChildren(...runs.map(run => {
      const row = node("tr"), report = node("td");
      const {kind, result} = runLabels(run);
      const timezone = rows().find(value => value.kind === "backup")?.timezone;
      if (!drillWorkspace) {
        const button = node("button", "查看结果", "secondary-button");
        button.type = "button";
        button.addEventListener("click", () => {
          const tables = element("run-facts");
          const summary = [["类型", kind], ["结果", result]];
          if (run.stage && run.message && run.stage !== run.message) summary.push(["执行阶段", run.stage]);
          summary.push(["说明", run.message || run.stage || "—"], ["任务 ID", run.run_id]);
          tables.replaceChildren(runTable("任务概况", summary), runTable("执行时间", [
            ["计划时刻", formatTime(run.scheduled_at, timezone)], ["认领时间", formatTime(run.claimed_at, timezone)],
            ["完成时间", formatTime(run.completed_at, timezone)], ["运行耗时", runDuration(run)],
          ]));
          const artifact = [];
          if (run.artifact_reference) artifact.push(["备份集引用", run.artifact_reference]);
          if (run.artifact_digest) artifact.push(["校验指纹", run.artifact_digest]);
          if (run.expires_at) artifact.push(["保留至", formatTime(run.expires_at, timezone)]);
          if (artifact.length) tables.append(runTable("备份集信息", artifact));
          element("run-verification").hidden = run.backup_verified !== true;
          element("run-detail").showModal();
        });
        if (!listing) row.dataset.result = run.status;
        row.onclick = event => {
          if (!event.target.closest("button")) button.click();
        };
        report.append(button);
        if (listing && run.drill_candidate) {
          const start = node("button", "恢复演练", "secondary-button");
          start.type = "button";
          start.disabled = busy || editing || !canEditPlan("drill");
          start.onclick = () => {
            if (busy || editing || !canEditPlan("drill")) return;
            element("area").querySelector('[data-area="drill"]').click();
            edit("drill");
            fields.drill_backup_id.value = run.run_id;
            fields.drill_once.value = "";
          };
          report.append(start);
        } else if (listing) report.append(node("span", run.drill_reason || (run.oracle_backup_scope === "PDB" ? "仅 PDB，无法重建整库" : "当前绑定或介质证据不满足演练条件")));
        if (listing && Date.parse(run.expires_at) <= Date.now()) report.append(node("span", "保留期已到"));
      } else if (run.report_id) {
        const link = node("a", "演练报告");
        link.href = "./report-detail.html?id=" + encodeURIComponent(run.report_id);
        report.append(link);
      } else report.textContent = "—";
      if (listing) {
        const drill = view.recent_runs.find(item => item.operation === "DRILL" && item.source_backup_id === run.run_id);
        const detail = drill ? "最近演练：" + (states[drill.status] || drill.status) : "近期无对应演练记录";
        const reference = node("td", run.artifact_reference);
        reference.append(node("br"), node("small", detail));
        row.append(node("td", formatTime(run.completed_at, timezone)), node("td", run.artifact_tool), reference,
          node("td", run.artifact_bytes == null ? "未知" : run.artifact_bytes.toLocaleString() + " B"), report);
        return row;
      }
      const resultCell = node("td");
      if (drillWorkspace) resultCell.textContent = result;
      else resultCell.append(node("span", result, "protection-tag"));
      row.append(node("td", drillWorkspace ? run.scheduled_at : formatTime(run.scheduled_at, timezone)),
        node("td", kind), resultCell, node("td", drillWorkspace ? run.message || "—" : runDuration(run)), report);
      return row;
    }));
  }
  function runDuration(run) {
    if (!run.claimed_at || !run.completed_at) return "—";
    const seconds = Math.floor((Date.parse(run.completed_at) - Date.parse(run.claimed_at)) / 1000);
    if (!Number.isFinite(seconds) || seconds < 0) return "—";
    return seconds < 60 ? seconds + " 秒" : Math.floor(seconds / 60) + " 分 " + seconds % 60 + " 秒";
  }
  function formatTime(at, timezone = "UTC", onlyTime = false) {
    if (!at) return "—";
    try {
      return new Intl.DateTimeFormat("zh-CN", {
        timeZone: timezone, ...(onlyTime ? {} : {month:"2-digit", day:"2-digit"}), hour:"2-digit", minute:"2-digit", hourCycle:"h23",
      }).format(new Date(at));
    } catch { return at; }
  }
  function rows() {
    const settings = view.settings, rotation = settings.backup_rotation, drillPlan = settings.drill_schedule;
    const backupRule = rotation ? rotation.cycle_days + " 天一轮" : [settings.backup_schedule, settings.backup_incremental_schedule]
      .map(schedule => backupCycleLabel(readBackupCycle(schedule?.cron))).filter(Boolean).join(" / ");
    const drillRule = drillPlan?.once_at ? "一次性" : drillPlan?.cron;
    return ["backup", "drill"].map(kind => {
      const backup = kind === "backup", rule = backup ? backupRule : drillRule;
      const next = view["next_" + kind + "_at"], preflight = view[kind + "_preflight_status"];
      const complete = backup
        ? Boolean(settings.backup_execution && view.backup_template_key && (settings.tool === "RMAN_SSH"
          ? settings.backup_directory
          : settings.tool === "RMAN_SCRIPT" ? settings.backup_directory : isNetworkBackup(settings.tool)
          || (view.has_backup_identity && (settings.tool === "PGBACKREST" ? settings.storage_key : settings.backup_directory))))
        : Boolean(!unsupportedDrill(settings.tool) && settings.restore_template_key && settings.drill_destination_key && view.has_restore_identity);
      const planned = view.schedule_preview?.days.map(day => day[kind + "_at"]).find(Boolean);
      return { kind, label:backup ? "备份" : "恢复演练", rule, next, planned, complete, preflight,
        timezone:backup ? rotation?.timezone || settings.backup_schedule?.timezone : drillPlan?.timezone,
        status:next ? "已调度" : preflight === "PENDING" ? "待预检" : preflight === "REJECTED" ? "预检未通过" :
          !complete ? "待配置" : rule ? "未调度" : "无计划" };
    });
  }
  function renderBackupPreflight(backup) {
    const status = backup.preflight ?? (backup.next ? "PASSED" : null);
    const identity = view.oracle_backup_source_identity;
    element("backup-preflight-open").hidden = !status && !backupPreflightSubmitError &&
      !awaitingOracleDiscovery && !oracleDiscoveryIssues.length && !identity;
    const body = element("backup-preflight-body");
    element("backup-preflight-database").textContent = element("database-name").textContent;
    body.replaceChildren();
    if (backupPreflightSubmitError) body.append(node("h3", "提交预检失败"), node("p", backupPreflightSubmitError));
    if (oracleDiscoveryIssues.length) {
      const list = node("ul");
      for (const issue of oracleDiscoveryIssues) {
        const row = node("li");
        row.append(node("strong", issue.title), " · ", issue.action);
        list.append(row);
      }
      body.append(node("h3", "无法核验 Oracle 源库"), list);
    }
    if (awaitingOracleDiscovery) {
      const instructions = node("p"), importButton = node("button", "导入只读探测结果", "secondary-button");
      instructions.append("在 Oracle 服务器或容器中执行 ", node("code", "bash aiops-oracle-discover.sh > discovery.json"),
        "。此步骤不会运行备份。导入结果后生成正式脚本。");
      importButton.type = "button";
      importButton.disabled = busy || !canEditPlan("backup");
      importButton.addEventListener("click", () => element("oracle-discovery-file").click());
      body.append(node("h3", "需核验 CDB 身份"), instructions, importButton);
    }
    if (identity) {
      const values = node("dl", undefined, "protection-facts");
      facts(values, [["Oracle SID", identity.oracle_sid || "执行时从 Oracle 环境读取"], ["DBID", String(identity.dbid)],
        ["DB_UNIQUE_NAME", identity.db_unique_name], ...(identity.pdb_guid ? [["PDB GUID", identity.pdb_guid]] : [])]);
      body.append(node("h3", "已识别的 Oracle 源库"), values);
    }
    if (status === "PENDING") {
      body.append(node("h3", "正在预检"), node("p", "正在检查源库、工具和仓库。预检通过后才启用调度。"));
    } else if (status === "PASSED") {
      body.append(node("h3", "预检通过"), node("p", "已启用备份调度。这不代表已完成备份或恢复演练。"));
      if (view.settings.tool === "MYSQLDUMP") {
        const scopeText = new Map([
          ["SHARED", "发现其他业务库。此实例只执行单库全备，不采集 Binlog。"],
          ["UNVERIFIED", "无法确认实例只承载所选业务库。此实例只执行单库全备，不采集 Binlog。"],
          ["EXCLUSIVE", "此次预检只发现所选业务库。该结果不代表已授权或启用 Binlog 采集与时间点恢复。"],
        ]).get(view.mysql_pitr_source_scope);
        if (scopeText) body.append(node("h3", "MySQL 时间点恢复范围"), node("p", scopeText));
      }
    } else if (status === "REJECTED") {
      const issues = view.backup_preflight_issues ?? [];
      body.append(node("h3", "预检未通过" + (issues.length ? " · " + issues.length + " 项待处理" : "")));
      if (issues.length) {
        const list = node("ul");
        for (const issue of issues) {
          const row = node("li");
          row.append(node("strong", issue.title), " · ", issue.action);
          list.append(row);
        }
        body.append(list);
      } else {
        body.append(node("p", view.backup_preflight_message || "未通过预检，备份未启用。"));
      }
      body.append(node("p", canEdit ? "处理后返回备份页面，点击「预检并启用」。" : "请联系管理员处理后重新预检。"));
    }
  }
  function renderPlans() {
    const backup = rows().find(row => row.kind === "backup"), settings = view.settings;
    const strategy = settings.backup_rotation ? "全量与增量 · 按天轮转"
      : settings.backup_incremental_schedule ? "全量与增量 · 分别安排"
      : savedOracleManual() ? "仅全量 · 手动执行" : settings.backup_schedule ? "仅全量 · 周期备份" : "未设置计划";
    const overview = (value, hint) => {
      const fragment = document.createDocumentFragment();
      fragment.append(node("strong", value), node("small", hint, "protection-plan-zone"));
      return fragment;
    };
    const active = activeBackup();
    const latest = active || view.recent_runs.find(run => run.operation === "BACKUP");
    const verified = view.backup_sets?.[0];
    const labels = latest && runLabels(latest);
    const task = node("span");
    task.setAttribute("aria-live", "polite");
    task.append(overview(labels ? labels.kind + " · " + labels.result : "暂无记录",
      latest?.message || (active ? active.stage || "请等待执行端更新" : "")));
    facts(element("backup-facts"), [[savedOracleManual() ? "备份方式" : "下次备份 · " + backup.status,
      overview(savedOracleManual() ? "手动脚本" : backup.next ? formatTime(backup.next, backup.timezone) : "尚未调度", backup.timezone || "")],
      ["策略与仓库", overview([savedOracleScope(), strategy].filter(Boolean).join(" · "),
        [savedStorageName(settings.backup_storage_resource_id), backupRepository(settings) || "未设置仓库"].filter(Boolean).join(" · "))],
      ["备份专用身份", overview(savedOracleManual() ? "Oracle 端 OS SYSBACKUP" : view.has_backup_identity ? "已保管" : "未配置",
        view.backup_tool_requirement || "当前版本暂无内置预设")],
      ["最近任务", task],
      ["最近校验备份", overview(verified ? formatTime(verified.completed_at, backup.timezone) : "暂无记录",
        "恢复能力须单独验证")]]);
    renderBackupPreflight(backup);
    const oracleNote = element("oracle-plan-note");
    oracleNote.textContent = oracleSourceUnavailable() ? "当前 Target 不支持 Oracle 服务端备份。请核对登记版本、单实例主库和 CDB/PDB 绑定。"
      : view.db_type === "ORACLE" && !["RMAN_SCRIPT", "RMAN_REMOTE"].includes(settings.tool) ? "原执行方式未自动转换。请编辑并保存客户端 RMAN 配置，检查环境后再启用周期。" : "";
    oracleNote.hidden = !oracleNote.textContent;
    element("backup-edit").hidden = !canEditPlan("backup") || oracleSourceUnavailable();
    element("backup-edit").disabled = editing || busy;
    element("backup-edit").textContent = backup.rule || savedOracleSource() ? "编辑备份计划" : "制定备份计划";
    element("backup-enable").hidden = !canEdit || !(backup.next || backup.preflight === "PENDING"
      || (backup.complete && backup.rule && (view.db_type !== "ORACLE" || settings.tool === "RMAN_REMOTE")));
    element("review").hidden = !(active?.status === "UNKNOWN" && canEdit && canEditPlan("backup"));
    element("evidence").value = active?.stop_evidence_ref || "";
    element("evidence").readOnly = Boolean(active?.stop_evidence_ref);
    element("review-action").textContent = active?.stop_evidence_ref ? "独立复核并结案" : "提交停止证据";
    element("review-action").onclick = () => startOnce(active?.stop_evidence_ref ? "REVIEW_STOP" : "STOP_EVIDENCE");
    for (const id of ["full", "check"]) {
      element(id).hidden = !(canEdit && view.revision && settings.backup_execution &&
        ["PG_BASEBACKUP", "MYSQLDUMP", "RMAN_REMOTE"].includes(settings.tool));
      element(id).disabled = busy || editing || !!active;
    }
    element("backup-enable").disabled = editing || busy;
    element("backup-enable").textContent = backup.next ? "停用备份" : backup.preflight === "PENDING" ? "取消预检" : "预检并启用";
    element("oracle-download").hidden = !canEditPlan("backup") || !savedOracleSource();
    element("oracle-download").disabled = editing || busy;
    element("oracle-download").textContent = "生成脚本";
    element("oracle-import").hidden = !canEditPlan("backup") || !savedOracleSource() || !savedOracleManual();
    element("oracle-import").disabled = editing || busy;
    const area = element("plan-rows"), focused = document.activeElement?.dataset.editKind;
    element("action-header").hidden = !canEdit;
    area.replaceChildren(...rows().filter(row => row.kind === "drill").map(row => {
      const line = node("tr"), name = node("th", row.label), tag = node("td");
      name.scope = "row";
      tag.append(node("span", row.status, "protection-tag"));
      const rule = node("td", row.rule || "—"), time = node("td", formatTime(row.next || row.planned, row.timezone));
      if (row.timezone) rule.append(node("small", row.timezone, "protection-plan-zone"));
      if (!row.next && row.planned) time.append(node("small", "拟执行", "protection-plan-zone"));
      line.append(name, tag, rule, time);
      if (canEdit) {
        const actionCell = node("td"), actions = node("div", undefined, "protection-actions");
        const button = (label, action) => {
          const value = node("button", label, "secondary-button");
          value.type = "button";
          value.disabled = busy || editing;
          value.addEventListener("click", action);
          actions.append(value);
          return value;
        };
        button((row.rule ? "编辑" : "新建") + (row.kind === "backup" ? "备份计划" : "演练计划"), () => edit(row.kind)).dataset.editKind = row.kind;
        if (row.next || row.preflight === "PENDING" || (row.kind === "backup" && row.complete && row.rule)) {
          button(row.next ? "停用" : row.preflight === "PENDING" ? "取消预检" : "预检并启用", () => changeSchedule(row.kind));
        }
        actionCell.append(actions);
        line.append(actionCell);
      }
      return line;
    }));
    if (focused && !editing) area.querySelector('[data-edit-kind="' + focused + '"]')?.focus();
  }
  function renderSchedule() {
    const drillWorkspace = isDrillWorkspace();
    const visible = rows().filter(row => row.kind === (drillWorkspace ? "drill" : "backup"));
    const preview = view.schedule_preview, days = visible.some(row => row.rule) ? preview?.days ?? [] : [];
    const grid = element("week-grid");
    element("week-scroll").hidden = !days.length;
    element("week-range").textContent = days.length ? days[0].date + " — " + days.at(-1).date + " · " + preview.timezone : "";
    const selectDay = date => {
      selectedDay = date;
      for (const button of grid.querySelectorAll("button[data-date]")) button.setAttribute("aria-pressed", button.dataset.date === date);
      for (const cell of grid.querySelectorAll("td[data-date]")) cell.classList.toggle("is-selected", cell.dataset.date === date);
      element("week-note").textContent = days.length && date ? date + " · 每日展示首个计划时刻，仅用于预览。"
        : drillWorkspace ? "暂无已保存的恢复演练计划。" : "暂无已保存的备份计划。";
    };
    const header = node("thead"), dates = node("tr"), body = node("tbody");
    dates.append(node("th", "计划日期"));
    const weekday = new Intl.DateTimeFormat("zh-CN", {weekday:"short", timeZone:"UTC"});
    for (const day of days) {
      const cell = node("th"), button = node("button", day.date.slice(5) + " " + weekday.format(new Date(day.date)));
      cell.scope = "col";
      button.type = "button";
      button.dataset.date = day.date;
      button.addEventListener("click", () => selectDay(day.date));
      cell.append(button);
      dates.append(cell);
    }
    header.append(dates);
    for (const {kind,label,next} of visible) {
      const track = node("tr"), axis = node("th", label);
      axis.scope = "row";
      track.append(axis);
      for (const day of days) {
        const cell = node("td"), at = day[kind + "_at"], count = day[kind + "_count"];
        cell.dataset.date = day.date;
        if (at) {
          const backup = kind === "backup", full = day.backup_kind === "FULL";
          const symbol = node("span", undefined, "protection-mark" + (backup ? full ? " is-full" : "" : " is-drill"));
          symbol.setAttribute("aria-hidden", "true");
          const scheduled = next && Date.parse(at) >= Date.parse(next);
          const text = backup ? (full ? "全量" : "增量") + (scheduled ? "" : " · 拟执行") : scheduled ? "已调度" : "拟执行";
          cell.append(symbol, node("span", formatTime(at, preview.timezone, true)), node("small", text));
          if (count > 1) cell.append(node("small", "共 " + count + " 次"));
        } else cell.append(node("span", "—"));
        track.append(cell);
      }
      body.append(track);
    }
    grid.replaceChildren(header, body);
    selectDay(selectedDay);
  }
  function renderEditorPreview() {
    if (section !== "drill" || !view) return;
    const row = rows().find(row => row.kind === section);
    const once = fields.drill_once.value.trim();
    const isOnce = section === "drill" && fields.drill_mode.value === "ONCE";
    const valid = /(Z|[+-]\d{2}:\d{2})$/i.test(once) && Date.parse(once) > Date.now();
    const saved = row.next || row.planned;
    element("editor-time").textContent = remoteDrill() && fields.drill_immediate.checked ? "预检通过并确认后立即执行。" : isOnce ? (valid
      ? formatTime(once, fields.drill_timezone.value.trim()) + " · " + fields.drill_timezone.value.trim() + " · 拟执行"
      : "请输入未来时间及有效时区偏移。")
      : saved ? "已保存的计划：" + formatTime(saved, row.timezone) + " · " + row.timezone : "保存草稿后查看七日排程。";
    element("editor-config-note").hidden = row.complete;
  }
  function updateDrillMode() {
    const once = fields.drill_mode.value === "ONCE";
    const immediate = remoteDrill() && fields.drill_immediate.checked;
    element("drill-once-field").hidden = !once || immediate;
    fields.drill_once.disabled = !once;
    fields.drill_once.required = once && !immediate;
    element("drill-cron-field").hidden = once;
    fields.drill_cron.disabled = once;
  }
  fields.drill_mode.addEventListener("change", () => {
    updateDrillMode();
    renderEditorPreview();
  });
  form.addEventListener("input", renderEditorPreview);
  function resetProtection() {
    for (const drawer of [backupHelpDrawer, backupPreflightDrawer, runDrawer]) if (drawer.open) drawer.close();
    backupPreflightSubmitError = "";
    awaitingOracleDiscovery = false;
    oracleDiscoveryIssues = [];
    view = null;
    resourceId = "";
    section = "backup"; editing = false; selectedDay = "";
    clearIdentity();
    element("panel").hidden = true;
    element("selection-guide").hidden = false;
    element("retry-resource").hidden = true;
    element("guide").textContent = selectionGuide;
    element("message").textContent = "";
  }
  async function selectResource(resource, refresh = false) {
    if (busy || (!refresh && resourceId === resource.resource_id && view)) return;
    if (resourceId !== resource.resource_id) {
      resetHistory(); drillPage=1; reportsOnly=issuesOnly=false;
    }
    resetProtection();
    resourceId = resource.resource_id;
    element("database-name").textContent = resource.display_name;
    element("guide").textContent = "正在读取数据保护配置…";
    busy = true; state();
    try { assign(await request(url())); }
    catch {
      element("guide").textContent = "无法读取数据保护，请检查资源访问权限。";
      element("retry-resource").hidden = false;
    }
    finally { busy = false; state(); }
  }
  const matches = (query, ...values) => {
    const needle = query.trim().toLocaleLowerCase();
    return values.some(value => value?.toLocaleLowerCase().includes(needle));
  };
  function renderDatabases() {
    const search = element("database-search").value;
    const visible = resources.filter(item => matches(search, item.display_name, item.resource_code,
      item.database.db_type, item.database.version_code));
    element("database-search-field").hidden = resources.length < 2;
    element("database-status").textContent = visible.length ? ""
      : resources.length ? "没有匹配的数据库。" : "此业务系统没有可配置保护的数据库。";
    element("database-status").hidden = Boolean(visible.length);
    element("databases").hidden = !visible.length;
    element("databases").replaceChildren(...visible.map(resource => {
      const option = node("label", undefined, "protection-database-option"), radio = node("input");
      radio.type = "radio";
      radio.name = "protection-database";
      radio.dataset.resourceId = resource.resource_id;
      radio.setAttribute("aria-label", "选择 " + resource.display_name);
      radio.addEventListener("change", () => selectResource(resource));
      const details = node("span"), title = node("strong", resource.display_name);
      title.title = resource.display_name;
      details.append(title, node("small", [resource.database.db_type, resource.database.version_code].filter(Boolean).join(" ")));
      option.append(radio, details);
      return option;
    }));
    state();
  }
  async function selectSystem(system, preferred = "") {
    if (busy || (system && !systemRows.has(system.business_system_id))) return;
    const generation = ++systemVersion;
    preferredResourceId = preferred;
    selectedSystem = system;
    resetProtection();
    resources = [];
    storageResources = [];
    element("retry-system").hidden = true;
    element("database-search-field").hidden = true;
    element("database-search").value = "";
    element("databases").replaceChildren();
    const branch = element("branch");
    branch.hidden = !system;
    for (const {item, button, chevron} of systemRows.values()) {
      const active = item === system;
      button.setAttribute("aria-expanded", String(active));
      chevron.textContent = active ? "⌄" : "›";
    }
    if (!system) {
      element("systems").after(branch);
      return;
    }
    systemRows.get(system.business_system_id).row.append(branch);
    element("database-status").hidden = false;
    element("database-status").textContent = "正在读取数据库…";
    try {
      const detail = await request("/business-systems/" + encodeURIComponent(system.business_system_id));
      if (generation !== systemVersion) return;
      // 防止目录读取后、展开前业务系统已下线。
      if (detail.status !== "ENABLED") {
        void selectSystem(null);
        systemRows.get(system.business_system_id).row.remove();
        systemRows.delete(system.business_system_id);
        updateResourceCount();
        filterSystems();
        element("guide").textContent = unavailableSystem;
        return;
      }
      resources = detail.resources.filter(entry => entry.status === "ACTIVE"
        && entry.resource.resource_type_key === "DATABASE" && entry.resource.database).map(entry => entry.resource);
      storageResources = detail.resources.filter(entry => entry.status === "ACTIVE"
        && entry.resource.resource_type_key === "STORAGE" && entry.resource.lifecycle_status === "ACTIVE").map(entry => entry.resource);
      renderDatabases();
      const resource = resources.find(item => item.resource_id === preferred);
      if (resource) await selectResource(resource);
    } catch {
      if (generation !== systemVersion) return;
      element("database-status").textContent = "无法读取该业务系统的数据库，请重试。";
      element("retry-system").hidden = false;
    }
  }
  function filterSystems() {
    let visible = false;
    for (const {item, row} of systemRows.values()) {
      row.hidden = !matches(element("system-search").value, item.display_name, item.system_code);
      visible ||= !row.hidden;
    }
    element("catalog-status").hidden = visible;
    element("catalog-status").textContent = visible ? "" : systemRows.size
      ? "没有匹配的业务系统。" : "当前资源域没有包含数据库的运行中业务系统。";
  }
  function updateResourceCount() {
    const total = [...systemRows.values()].reduce((sum, {item}) => sum + databaseCount(item), 0);
    element("resource-count").textContent = `${systemRows.size} 个业务系统 · ${total} 项数据库关联`;
  }
  async function loadCatalog() {
    element("retry-catalog").hidden = true;
    element("system-search").disabled = true;
    element("catalog-status").hidden = false;
    element("catalog-status").textContent = "正在读取业务系统…";
    try {
      const page = await request("/business-systems?status=ENABLED&limit=200");
      const list = element("systems");
      systemRows.clear();
      list.replaceChildren();
      for (const item of page.items) {
        const count = databaseCount(item);
        if (item.status !== "ENABLED" || count < 1) continue;
        const row = node("section", undefined, "protection-system-group"), button = node("button");
        const chevron = node("span", "›", "protection-system-chevron");
        button.type = "button";
        button.className = "protection-system-button";
        button.setAttribute("aria-expanded", "false");
        chevron.setAttribute("aria-hidden", "true");
        const total = node("span", count, "protection-system-count"), title = node("strong", item.display_name);
        title.title = item.display_name;
        total.setAttribute("aria-hidden", "true");
        button.append(chevron, title, total);
        button.addEventListener("click", () => selectSystem(selectedSystem === item ? null : item));
        row.append(button);
        list.append(row);
        systemRows.set(item.business_system_id, {item, row, button, chevron});
      }
      element("system-search").disabled = false;
      updateResourceCount();
      filterSystems();
      const requestedSystem = query.get("businessSystemId");
      if (requestedSystem) {
        const preferred = systemRows.get(requestedSystem);
        if (preferred) await selectSystem(preferred.item, query.get("resourceId"));
        else element("guide").textContent = unavailableSystem;
      }
    } catch {
      element("catalog-status").textContent = "无法读取业务系统，请重试。";
      element("retry-catalog").hidden = false;
    }
  }
  element("rail-toggle").addEventListener("click", event => {
    const collapsed = element("workspace").classList.toggle("rail-collapsed");
    event.currentTarget.setAttribute("aria-expanded", String(!collapsed));
    event.currentTarget.setAttribute("aria-label", collapsed ? "展开数据库导航" : "收起数据库导航");
  });
  element("system-search").addEventListener("input", filterSystems);
  element("database-search").addEventListener("input", renderDatabases);
  element("refresh").addEventListener("click", () => {
    const resource = resources.find(item => item.resource_id === resourceId);
    if (resource && !editing) void selectResource(resource, true);
  });
  element("retry-catalog").addEventListener("click", loadCatalog);
  element("retry-system").addEventListener("click", () => selectSystem(selectedSystem, preferredResourceId));
  element("retry-resource").addEventListener("click", () => {
    const resource = resources.find(item => item.resource_id === resourceId);
    if (resource) void selectResource(resource);
  });
  element("backup-help-open").addEventListener("click", () => backupHelpDrawer.showModal());
  element("backup-preflight-open").addEventListener("click", () => backupPreflightDrawer.showModal());
  element("backup-preflight-close").addEventListener("click", () => backupPreflightDrawer.close());
  element("backup-help-close").addEventListener("click", () => backupHelpDrawer.close());
  element("run-close").addEventListener("click", () => runDrawer.close());
  async function downloadOracleScript(discovery) {
    if (busy || editing || !canEditPlan("backup") || !savedOracleSource()) return;
    const previous = view;
    backupPreflightSubmitError = "";
    oracleDiscoveryIssues = [];
    busy = true; state();
    const showPreflight = () => { if (!backupPreflightDrawer.open) backupPreflightDrawer.showModal(); };
    try {
      const result = await request(url() + "/oracle-backup-script", {
        method:"POST", body:JSON.stringify({expected_revision:previous.revision, discovery}),
      });
      if (view !== previous) return;
      if (result.kind === "BLOCKED") {
        oracleDiscoveryIssues = result.issues;
        showPreflight();
        return;
      }
      const href = URL.createObjectURL(new Blob([result.script], {type:"text/x-shellscript;charset=utf-8"}));
      const link = node("a");
      link.href = href; link.download = result.filename; link.click();
      setTimeout(() => URL.revokeObjectURL(href), 1000);
      awaitingOracleDiscovery = result.kind === "DISCOVERY";
      if (awaitingOracleDiscovery) showPreflight();
      else {
        if (result.source_identity) view.oracle_backup_source_identity = result.source_identity;
        if (backupPreflightDrawer.open) backupPreflightDrawer.close();
        element("message").textContent = savedOracleManual() ? "在 Oracle 端执行：bash 下载的脚本 > result.json，然后导入执行结果。"
          : "请 DBA 安装此脚本为受限 SSH 入口，确认服务端环境后再预检。";
      }
    } catch (cause) {
      if (view === previous) {
        backupPreflightSubmitError = cause?.status && cause.status !== 422 ? cause.message
          : discovery ? "请选择只读探测脚本生成的有效 JSON 文件。" : "未能下载 Oracle 备份脚本。";
        showPreflight();
      }
    } finally { busy = false; state(); }
  }
  element("oracle-download").addEventListener("click", () => downloadOracleScript());
  element("oracle-discovery-file").addEventListener("change", async event => {
    const input = event.target, file = input.files[0];
    input.value = "";
    if (!file || busy || !savedOracleManual() || !awaitingOracleDiscovery) return;
    const previous = view;
    try {
      if (file.size > 8192) throw new Error();
      const discovery = JSON.parse(await file.text());
      if (view !== previous) return;
      if (!discovery || typeof discovery !== "object" || Array.isArray(discovery)) throw new Error();
      await downloadOracleScript(discovery);
    } catch {
      if (view === previous) {
        backupPreflightSubmitError = "请选择只读探测脚本生成的有效 JSON 文件。";
        state();
      }
    }
  });
  element("oracle-import").addEventListener("click", () => element("oracle-result-file").click());
  element("oracle-result-file").addEventListener("change", async event => {
    const input = event.target, file = input.files[0];
    input.value = "";
    if (!file || busy || editing || !canEditPlan("backup") || !savedOracleSource() || !savedOracleManual()) return;
    const previous = view, path = url();
    busy = true; state();
    try {
      if (file.size > 8192) throw new Error();
      const body = JSON.parse(await file.text());
      const result = await request(path + "/oracle-backup-report", {method:"POST", body:JSON.stringify(body)});
      if (view !== previous) return;
      assign(result);
      element("message").textContent = "已导入 Oracle 脚本执行结果。";
    } catch (cause) {
      shell.toast(cause?.status && cause.status !== 422 ? cause.message : "请选择脚本生成的有效 JSON 结果。");
    } finally { busy = false; state(); }
  });
  function invalidFieldMessage(field, missing = field.validity.valueMissing) {
    const name = (field.getAttribute("aria-label") || field.labels?.[0]?.textContent || "此字段").trim().replace(/\s+/g, " ");
    const label = `「${name}」`;
    if (missing) return field.type === "checkbox" ? `请确认${label}。`
      : field instanceof HTMLSelectElement ? `请选择${label}。` : `请填写${label}。`;
    if (field instanceof HTMLInputElement && (field.validity.rangeUnderflow || field.validity.rangeOverflow) && field.min && field.max)
      return `${label}须在 ${field.min} 至 ${field.max} 之间。`;
    return `请检查${label}的格式或取值。`;
  }
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (busy || !canEditPlan(section) || !view || !editing) return;
    const message = element("form-message");
    message.textContent = "";
    const invalid = form.querySelector("input:invalid, select:invalid, textarea:invalid");
    if (invalid) {
      message.textContent = invalidFieldMessage(invalid);
      invalid.focus();
      return;
    }
    const previous = view, backupOnly = section === "backup";
    const value = name => fields[name].value;
    const read = name => {
      const entry = value(name).trim();
      return !entry ? null : name.endsWith("_seconds") || ["retention_days", "backup_parallelism"].includes(name) ? Number(entry) : entry;
    };
    const schedule = (timezone, cron, when = null) => cron || when ? {timezone, cron:cron || null, once_at:when?.toISOString() ?? null} : null;
    const manual = backupOnly && draftBackupTool === "RMAN_SCRIPT";
    const kind = backupOnly ? "backup" : "restore";
    const username = manual ? "" : value(kind + "_username").trim();
    const password = manual ? "" : value(kind + "_password");
    if (Boolean(username) !== Boolean(password)) {
      message.textContent = "更新账号时，用户名与密码须同时填写。"; return;
    }
    const identity = username ? {username, password} : null;
    const settings = backupOnly ? Object.fromEntries(backupFields.map(name => [name, read(name)])) : {...view.settings};
    if (backupOnly) {
      const strategy = value("backup_strategy"), timezone = value("backup_timezone").trim();
      const fullDraft = fullCycle.read();
      const full = backupCycleExpression(fullDraft, view.settings.backup_schedule?.cron);
      const incremental = backupCycleExpression(incrementalCycle.read(), view.settings.backup_incremental_schedule?.cron);
      if (!manual && strategy !== "ROTATION" && !full && (strategy === "CRON" || fullDraft.frequency !== "NONE")) {
        message.textContent = "请完整选择全量备份周期。"; return;
      }
      if (strategy === "CRON" && !incremental) {
        message.textContent = "请完整选择增量备份周期。"; return;
      }
      settings[draftBackupTool === "PGBACKREST" ? "backup_directory" : "storage_key"] = null;
      const workerId = fields.backup_worker_id.value.trim();
      const execution = Object.fromEntries(executionFields().map(([key, , numeric]) => [
        key, numeric ? Number(fields[key].value.trim()) : fields[key].value.trim(),
      ]));
      settings.backup_execution = draftBackupTool === "RMAN_REMOTE" ? {
        tool: draftBackupTool, root_connect_kind: value("root_connect_kind"),
        root_connect_name: value("root_connect_name").trim() || null,
        allow_cdb_backup: canSelectOracleScope() && value("oracle_backup_scope") === "DATABASE",
      } : isOracleSource(draftBackupTool) ? {
        tool: draftBackupTool,
        oracle_sid: value("oracle_sid").trim() || null,
        allow_cdb_backup: canSelectOracleScope() && value("oracle_backup_scope") === "DATABASE",
      } : isNetworkBackup(draftBackupTool) ? {tool:draftBackupTool} : workerId ? {
        tool: draftBackupTool, worker_id: workerId, ...execution,
      } : null;
      Object.assign(settings, {
        oracle_backup_scope: canSelectOracleScope() ? value("oracle_backup_scope") : null,
        backup_schedule: !manual && strategy !== "ROTATION" ? schedule(timezone, full) : null,
        backup_incremental_schedule: !manual && strategy === "CRON" ? schedule(timezone, incremental) : null,
        backup_rotation: !manual && strategy === "ROTATION" ? {
          timezone, start_date:value("cycle_start"), cycle_days:Number(value("cycle_days")),
          full_time:value("full_time"), incremental_time:value("incremental_time"),
        } : null,
      });
    } else {
      for (const name of drillFields) settings[name] = read(name);
      if (remoteDrill()) {
        settings.drill_destination_key = fields.drill_site.value;
        settings.drill_immediate = fields.drill_immediate.checked;
        settings.drill_rules = [...element("rules").querySelectorAll("input")].map(input=>({name:input.dataset.object,minimum_rows:input.valueAsNumber}));
        if (!settings.drill_backup_id || !settings.drill_destination_key || (!settings.drill_immediate && !value("drill_once"))) {
          message.textContent = "请选择备份集、已授权的就绪环境和执行时间。"; return;
        }
      }
      const input = remoteDrill() && settings.drill_immediate ? new Date().toISOString() : value("drill_mode") === "ONCE" ? value("drill_once").trim() : "";
      const once = input ? new Date(input) : null;
      if (once && (!/(Z|[+-]\d{2}:\d{2})$/i.test(input) || !Number.isFinite(once.getTime()))) {
        message.textContent = "一次性演练时间须包含有效的时区偏移。"; return;
      }
      settings.drill_schedule = schedule(value("drill_timezone").trim(), value("drill_mode") === "CRON" ? value("drill_cron").trim() : "", once);
    }
    const scopeChanged = (settings.oracle_backup_scope ?? null) !== (view.settings.oracle_backup_scope ?? null);
    const affectsDrill = backupOnly && (scopeChanged || draftBackupTool !== view.settings.tool
      || backupRepository({...settings, tool:draftBackupTool}) !== backupRepository(view.settings))
      && Boolean(view.next_drill_at || view.drill_preflight_status === "PENDING");
    const payload = backupOnly ? {expected_revision:view.revision, settings, backup_identity:identity}
      : {expected_revision:view.revision, settings, restore_identity:identity};
    if (affectsDrill && !await shell.confirmAction({
      title:scopeChanged ? "更改备份范围？" : "更换备份仓库？", tone:"warning",
      message:scopeChanged ? "关联恢复演练将暂停或撤销预检。仅 PDB 备份不能用于整库恢复演练。"
        : "依赖现有仓库的恢复演练将暂停或撤销预检。保存后，需针对新仓库重新预检并启用演练。",
    })) return;
    if (busy || view !== previous || !editing) return;
    busy = true; state();
    try {
      const saved = await request(url() + (backupOnly ? "/backup" : ""), {method:"PUT", body:JSON.stringify(payload)});
      if (backupOnly) {
        backupPreflightSubmitError = "";
        awaitingOracleDiscovery = false;
        oracleDiscoveryIssues = [];
      }
      assign(saved);
      busy = false;
      finishEditing();
      element("message").textContent = saved.settings.tool === "RMAN_SCRIPT" ? "已保存。请生成脚本，在 Oracle 端执行后导入结果。"
        : affectsDrill ? "备份草稿已保存。关联恢复演练需重新预检。"
        : backupOnly ? (saved.next_backup_at ? "备份计划未变更，仍按原计划调度。" : "备份草稿已保存，预检通过后才会调度。")
          : "演练草稿已保存，需重新预检并启用。";
    } catch (cause) {
      const fallback = "未能保存：请检查字段或刷新后重试。";
      message.textContent = [403, 409, 422].includes(cause?.status) ? cause.message || fallback : fallback;
      if (backupOnly) shell.toast(message.textContent, planDrawer);
    } finally { fields.backup_password.value = fields.restore_password.value = ""; busy = false; state(); }
  });
  element("check").onclick = () => startOnce("CHECK");
  element("full").onclick = () => startOnce("FULL");
  async function startOnce(action) {
    const blocked = activeBackup(), review = ["STOP_EVIDENCE", "REVIEW_STOP"].includes(action);
    if (!view || busy || editing || !canEdit || (review ? blocked?.status !== "UNKNOWN" : blocked)) return;
    const evidence = blocked?.stop_evidence_ref || element("evidence").value.trim();
    if (review && !/^[A-Za-z0-9][A-Za-z0-9_.-]{2,95}$/.test(evidence)) {
      shell.toast("请填写停止证据工单号（3 至 96 位字母、数字、点、横线或下划线）"); return;
    }
    const previous = view, id = resourceId;
    const scope = view.db_type === "POSTGRESQL" ? "整个 PostgreSQL 实例" : view.db_type === "MYSQL"
      ? "当前 MySQL 业务库" : view.settings.oracle_backup_scope === "PDB" ? "当前 PDB（含 CDB 级归档）" : "整个 Oracle 数据库（含所有 PDB）";
    if (review && !await shell.confirmAction({title:"已核实外部备份进程已停止？",
      message:"任务 " + blocked.run_id + "，停止证据 " + evidence + "。请独立核对工具进程、RMAN 作业和介质。复核通过后按失败结案，不标记备份成功。"})) return;
    if (action === "FULL" && !await shell.confirmAction({
      title: "立即全备：" + scope + "？", message: "将按已保存配置读取生产数据并写入备份仓库，会增加 I/O 负载。请确认授权范围和空间，不改变定时计划。",
    })) return;
    if (view !== previous || resourceId !== id || busy || editing) return;
    busy = true; state();
    element("message").textContent = "";
    try {
      const current = await request(url() + "/backup-schedule", {
        method:"PUT", body:JSON.stringify({expected_revision:previous.revision, enabled:true, action, request_id:KBotAIOpsAuth.uuid7(),
          ...(review ? {blocked_run_id:blocked.run_id, evidence_ref:evidence} : {})}),
      });
      if (view === previous && resourceId === id) { resetHistory(); assign(current); }
    } catch (cause) {
      if (resourceId === id) shell.toast(cause.message || "请刷新核实任务状态后再提交。");
    } finally { busy = false; state(); }
  }
  const changeSchedule = async kind => {
    if (busy || !canEdit || !view) return;
    const previous = view, id = resourceId, drill = kind === "drill";
    const enabled = !(drill ? view.next_drill_at || view.drill_preflight_status === "PENDING"
      : view.next_backup_at || view.backup_preflight_status === "PENDING");
    const label = drill ? "空库演练" : "定时备份";
    if (!await shell.confirmAction({
      title: enabled ? "预检并启用已保存的" + label + "？" : "停用" + label + "？",
      message: enabled ? (drill ? `备份集：${view.settings.drill_backup_id || "按计划"}；目标：${view.settings.drill_destination_key}。仅在隔离空环境核验通过后执行。`
        : canSelectOracleScope() && view.settings.oracle_backup_scope === "DATABASE"
          ? (isOracleSource(view.settings.tool) ? "将备份整个 CDB，包含其他 PDB。预检通过后才会调度。"
            : "将备份整个 CDB，包含其他 PDB。只有 DBA 已为此资源授权整库备份且预检通过时才会调度。")
          : "仅使用已保存的参数。预检通过后才会调度。")
        : "停止后续调度，不删除已有记录或产物，也不中断已开始写入的作业。",
    })) return;
    if (busy || view !== previous || resourceId !== id) return;
    element("message").textContent = "";
    if (!drill) backupPreflightSubmitError = "";
    busy = true; state();
    try {
      assign(await request(url() + "/" + kind + "-schedule", {
        method:"PUT", body:JSON.stringify({expected_revision:previous.revision, enabled}),
      }));
      const stateAfter = rows().find(row => row.kind === kind);
      element("message").textContent = !drill && enabled ? ""
        : label + (enabled ? "：" + stateAfter.status + "。" : "已停用。");
    } catch (cause) {
      const fallback = enabled ? "请检查已保存的计划和执行环境后重试。" : "请刷新后重试。";
      const detail = [409, 422].includes(cause?.status) ? cause.message || fallback : fallback;
      if (!drill && enabled) {
        backupPreflightSubmitError = [409, 422].includes(cause?.status) ? detail : "请先刷新查看是否已有预检请求，再重试。";
        renderBackupPreflight(rows().find(row => row.kind === "backup"));
        backupPreflightDrawer.showModal();
        return;
      }
      shell.toast((enabled ? "启用" : "停用") + label + "失败：" + detail);
    } finally { busy = false; state(); }
  };
  window.setInterval(async () => {
    if ((view?.backup_preflight_status !== "PENDING" && view?.drill_preflight_status !== "PENDING" && !["QUEUED", "RUNNING"].includes(activeBackup()?.status) && activeDrill()?.status!=="RUNNING" && !(view?.next_drill_at && Date.parse(view.next_drill_at)<Date.now()+60000)) || readingPreflight || busy || editing || document.hidden) return;
    const previous = view, id = resourceId;
    readingPreflight = true;
    try {
      const current = await request(url());
      if (view === previous && id === resourceId && !busy && !editing) {
        assign(current);
        state();
      }
    } catch {
      // 临时读取失败不改预检结论；页面仍可手动刷新。
    } finally { readingPreflight = false; }
  }, 2500);
  shell.ready.then(async access => {
    canEdit = (access.permissions || []).includes("aiops:target_manage");
    state();
    await loadCatalog();
  }).catch(() => { element("catalog-status").textContent = "无法读取业务系统访问权限。"; });
})();
