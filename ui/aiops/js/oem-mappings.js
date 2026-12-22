// 标准项来自 baseline.v1；原生组、列和单位须按现场目录核实。
function mountOemMappings(root, saved = {}) {
  const catalog = [
    ["db.availability","数据库可用性","state","STATE",[]],
    ["db.cpu.utilization","CPU 使用率","percent","GAUGE",[]],
    ["db.connection.active","活动连接数","count","GAUGE",[]],
    ["db.connection.utilization","连接使用率","percent","GAUGE",[]],
    ["db.transaction.throughput","事务吞吐","transactions_per_second","GAUGE",[]],
    ["db.response.latency","响应延迟","milliseconds","GAUGE",[]],
    ["db.storage.utilization","存储使用率","percent","GAUGE",["instance","job","database","tablespace","type"]],
    ["db.error.rate","错误率","errors_per_second","GAUGE",[]]
  ];
  root.replaceChildren();
  root.open = false;
  const append = (parent, tag, text = "", className = "") => {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = className;
    parent.append(node);
    return node;
  };
  const button = (parent, text, click) => {
    const node = append(parent, "button", text, "secondary-button");
    node.type = "button";
    node.onclick = click;
  };
  const field = (parent, title, value = "", choices = null) => {
    const label = append(parent, "label", "", "control-field");
    append(label, "span", title, "field-label");
    const input = append(label, choices ? "select" : "input");
    if (choices) {
      for (const [key, name] of choices) input.add(new Option(name, key));
    } else input.maxLength = 64;
    input.value = value;
    return input;
  };
  const summary = append(root, "summary");
  append(root, "p", "原生监控无需映射。仅在 Agent 需要标准指标证据时，按 OEM 目录填写 Oracle 数据库指标。", "field-help");
  const picker = field(root, "添加标准指标", "", [["", "选择指标…"], ...catalog.map(([code, name]) => [code, name])]);
  const active = new Map();
  const result = { ...saved };
  let edited = false;
  root.oninput = () => { edited = true; };
  function refresh() {
    summary.textContent = "标准指标映射（可选） · 已配置 " + Object.keys(result).length + " 项";
    for (const option of picker.options) option.disabled = Object.hasOwn(result, option.value);
    picker.value = "";
  }
  function show([code, name, unit, kind, dimensions], raw) {
    const section = append(root, "section", "", "drawer-form-section");
    append(section, "strong", name + " · " + unit, "form-span");
    const group = field(section, "OEM 指标组", raw.metric_group);
    const column = field(section, "OEM 指标列", raw.metric_name);
    const nativeUnit = field(section, "原生单位", raw.native_unit);
    const scale = field(section, "换算倍率（原值 × 倍率）", raw.scale ?? "1");
    scale.disabled = kind === "STATE";
    const pairs = new Map();
    const list = append(section, "div", "", "form-span");
    function pair(key = "", target = "", filter = "") {
      const row = append(list, "div", "", "drawer-form-section");
      const source = field(row, "原生维度", key);
      const mode = field(row, "处理方式", target, [["", "精确筛选"], ...dimensions.map(d => [d, "保留为 " + d])]);
      const value = field(row, "筛选值", filter);
      value.maxLength = 256;
      value.disabled = Boolean(target);
      mode.onchange = () => { value.disabled = Boolean(mode.value); };
      pairs.set(row, { source, mode, value });
      button(row, "移除维度", () => { pairs.delete(row); row.remove(); edited = true; });
      if (!key) source.focus();
    }
    for (const [key, target] of Object.entries(raw.dimensions ?? {})) pair(key, target);
    for (const [key, value] of Object.entries(raw.filters ?? {})) pair(key, "", value);
    button(section, "添加维度", () => { pair(); edited = true; });
    button(section, "移除映射", () => {
      active.delete(code);
      delete result[code];
      section.remove();
      edited = true;
      refresh();
    });
    active.set(code, () => {
      const fail = (input, message) => {
        root.open = true;
        input.focus();
        throw new Error(name + "：" + message);
      };
      for (const input of [group, column, nativeUnit]) {
        if (!input.value.trim()) fail(input, "请填写指标组、指标列和原生单位");
      }
      const factor = scale.value.trim();
      if (!/^(0|[1-9]\d*)(\.\d+)?$/.test(factor) || +factor < 1e-18 || +factor > 1e18 ||
          (nativeUnit.value.trim() === unit && +factor !== 1)) fail(scale, "请输入有效的正数倍率，同单位倍率必须为 1");
      const keep = new Map(), filters = new Map();
      for (const { source, mode, value } of pairs.values()) {
        const key = source.value.trim();
        if (!/^[a-zA-Z_]\w{0,63}$/.test(key) || keep.has(key) || filters.has(key)) fail(source, "原生维度无效或重复");
        if (mode.value) {
          if ([...keep.values()].includes(mode.value)) fail(mode, "标准维度重复");
          keep.set(key, mode.value);
        } else {
          if (!value.value) fail(value, "请填写精确筛选值");
          filters.set(key, value.value);
        }
      }
      return { target_type: "oracle_database", metric_group: group.value.trim(), metric_name: column.value.trim(),
        native_unit: nativeUnit.value.trim(), unit, value_kind: kind, scale: factor,
        dimensions: Object.fromEntries(keep), filters: Object.fromEntries(filters) };
    });
    return group;
  }
  for (const [code, raw] of Object.entries(saved)) {
    const item = catalog.find(([key]) => key === code);
    if (item && raw.target_type === "oracle_database" && raw.unit === item[2] && raw.value_kind === item[3]
        && Object.values(raw.dimensions ?? {}).every(d => item[4].includes(d))) show(item, raw);
    else append(root, "p", code + " 与当前目录不匹配，将保留原配置。", "field-help");
  }
  picker.onchange = () => {
    const item = catalog.find(([key]) => key === picker.value);
    if (!item) return;
    result[picker.value] = {};
    edited = true;
    show(item, {}).focus();
    refresh();
  };
  refresh();
  return () => {
    if (!edited) return {};
    const mappings = { ...result };
    for (const [code, read] of active) mappings[code] = read();
    return { standard_metric_mappings: mappings };
  };
}
