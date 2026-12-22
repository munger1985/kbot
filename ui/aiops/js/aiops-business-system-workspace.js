(function () {
  "use strict";

  const api = "/api/v1/apps/aiops";
  const shell = globalThis.KBotAIOpsShell;
  const hardware = globalThis.KBotAIOpsHardware;
  const backupGraph = globalThis.KBotAIOpsBackupGraph;
  const deployment = globalThis.KBotAIOpsDeployment;
  const request = (path, options) => KBotAIOpsAuth.request(`${api}${path}`, options);
  const esc = shell.escape;
  const panel = document.getElementById("workspace-panel");
  const searchParams = new URLSearchParams(location.search);
  const systemId = searchParams.get("id") || "new";
  const creating = systemId === "new";
  let workspaceReadOnly = !creating && searchParams.get("view") === "readonly";

  const steps = ["BUSINESS_INFO", "SYSTEM_COMPOSITION"];
  const layers = [
    ["ACCESS", "接入层", "负载均衡、网关与反向代理"],
    ["APPLICATION", "应用层", "应用服务及其专属计算资源"],
    ["MIDDLEWARE", "中间件层", "消息队列、应用服务器与集成平台"],
    ["DATA", "数据层", "数据库与缓存服务"],
    ["INFRASTRUCTURE", "基础设施层", "共享计算、网络和存储"],
  ];
  const resourceCatalog = [
    ["EXADATA", "Exadata 一体机", "一体机", true],
    ["DATABASE", "数据库", "数据平台", true],
    ["ORACLE_ASM", "Oracle ASM 服务", "数据平台", true],
    ["ORACLE_RAC", "Oracle RAC 服务", "数据平台", true],
    ["ORACLE_LISTENER", "Oracle Listener", "数据平台", true], ["CACHE", "缓存", "数据平台", false],
    ["PHYSICAL_SERVER", "物理服务器", "计算资源", true],
    ["VIRTUAL_MACHINE", "虚拟机", "计算资源", true], ["CONTAINER", "容器", "计算资源", true], ["KUBERNETES_CLUSTER", "容器集群", "计算资源", false],
    ["APPLICATION_SERVICE", "应用服务", "应用与服务", true], ["APPLICATION_SERVER", "应用服务器", "中间件", false],
    ["MESSAGE_QUEUE", "消息队列", "中间件", false], ["LOAD_BALANCER", "负载均衡", "网络设施", false],
    ["NETWORK_DEVICE", "网络设备", "网络设施", true], ["STORAGE", "存储设备", "存储设施", true],
  ];
  const catalogTypes = deployment.resourcePickerTypes;
  const graphFilters = [["all","全部关系"],["focus","当前资源"],["production","仅生产"],["backup","仅备份"]];
  const deploymentLayers = [["SOFTWARE","软件"],["RUNTIME","运行环境"],["INFRASTRUCTURE","基础设施"]];
  const versions = { ORACLE: ["19c", "26ai"], MYSQL: ["5.7", "8.0", "8.4"], POSTGRESQL: ["16", "17", "18"] };
  const oracleScopeOptions = [["NON_CDB", "非 CDB"], ["CDB_ROOT", "CDB"], ["PDB", "PDB"]];
  const relationTypes = [
    ["ORACLE_RAC", "组成 Oracle RAC"], ["DATA_GUARD", "Data Guard 保护"],
    ["OGG", "Oracle GoldenGate 复制"],
    ["DEBEZIUM_CDC", "Debezium CDC"], ["FLINK_CDC", "Flink CDC"], ["DATAX", "DataX 批量同步"],
    ["MYSQL_REPLICATION", "MySQL 主从复制"], ["MYSQL_GROUP_REPLICATION", "MySQL Group Replication"],
    ["POSTGRES_STREAMING", "PostgreSQL 流复制"], ["RUNS_ON", "运行于"],
    ["USES_EXADATA", "使用 Exadata"], ["USES_STORAGE", "使用存储"], ["DEPENDS_ON", "依赖"], ["LOAD_BALANCES", "负载均衡到"],
  ];
  let step = 0;
  let furthest = 0;
  let loading = true;
  let saving = false;
  let dirty = false;
  let draftId = searchParams.get("draft") || "";
  let draftRevision = 0;
  let resourceDrawerOpen = false;
  let resourceDrawerMode = "CATALOG";
  let selectionClearedByRemoval = false;
  let snapshotState = null;
  let snapshotGeneration = 0;
  let detail = null;
  let groups = [];
  let sourceDirectory = [], sources = [];
  let resources = [];
  let relations = [];
  let dismissedInferenceKeys = [];
  const connectionTestStates = new Map();
  let activeLayer = "DATA";
  let activeResourceId = "";
  let activeRelationId = "";
  let backupLinks = Object.create(null), backupLinksBusy = false, backupGeneration = 0, loadedBackupCatalog = "", loadingBackupCatalog = "";
  let backupOnly = false, resourceQuery = "", graphFilter = "all";
  let drawerBaseline = null;
  let catalogType = catalogTypes[0];
  let pendingLeaveHref = "";
  let system = { display_name: "", environment: "PROD", importance_level: 3, responsibility_group_id: "", description: "", rto_seconds: null, rpo_seconds: null };
  let lastTimestamp = -1;
  let sequence = 0;

  function uuid7() {
    const bytes = new Uint8Array(16);
    if (globalThis.crypto?.getRandomValues) globalThis.crypto.getRandomValues(bytes);
    else for (let index = 0; index < bytes.length; index += 1) bytes[index] = Math.floor(Math.random() * 256);
    const timestamp = Math.max(Date.now(), lastTimestamp);
    if (timestamp === lastTimestamp) sequence = (sequence + 1) & 0x0fff;
    else {
      sequence = ((bytes[6] & 0x0f) << 8) | bytes[7];
      lastTimestamp = timestamp;
    }
    let remaining = timestamp;
    for (let index = 5; index >= 0; index -= 1) {
      bytes[index] = remaining % 256;
      remaining = Math.floor(remaining / 256);
    }
    bytes[6] = 0x70 | (sequence >> 8);
    bytes[7] = sequence & 0xff;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const value = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
    return `${value.slice(0, 8)}-${value.slice(8, 12)}-${value.slice(12, 16)}-${value.slice(16, 20)}-${value.slice(20)}`;
  }

  function mark() { dirty = true; updateFooter(); }
  function isPublishedView() { return !creating && workspaceReadOnly; }
  function currentResource() { return resources.find((item) => item.draft_resource_id === activeResourceId); }
  function currentRelation() { return relations.find((item) => item.draft_relation_id === activeRelationId); }
  function groupName(value) { return groups.find((item) => item.responsibility_group_id === value)?.name || "继承业务责任组"; }
  function layerName(value) { return layers.find((item) => item[0] === value)?.[1] || value; }
  function typeName(value) { return resourceCatalog.find((item) => item[0] === value)?.[1] || value; }
  function relationName(value) { return relationTypes.find((item) => item[0] === value)?.[1] || value; }
  function environmentName(value) { return { PROD: "生产", STG: "预发布", DEV: "开发" }[value] || value || "—"; }
  function deploymentName(value) { return value === "RAC" ? "Oracle RAC" : "单实例"; }
  function databaseRoleName(value) { return { PRIMARY: "主库", STANDBY: "备库 / 从库", UNKNOWN: "角色待识别" }[value] || value || "—"; }
  function connectivityName(value) { return { CONNECTED: "连接正常", CHECKING: "检查中", DEGRADED: "连接降级", MISCONFIGURED: "配置异常", UNREACHABLE: "无法连接", UNKNOWN: "尚未检查" }[value] || value || "—"; }
  function oracleScopeName(value) { return { CDB_ROOT: "CDB Root", CDB: "CDB Root", PDB: "PDB", NON_CDB: "非 CDB" }[value] || "—"; }
  function notifyValidationIssues(value) {
    if (!value?.validation_issues?.length) return;
    shell.toast(value.validation_issues.map((item) => item.message).join("；"));
  }
  function sourceFor(item) { return sources.find((source) => source.source_id === item.database?.source_id); }
  function monitoringSourceLabel(sourceId) {
    const source = sourceDirectory.find(row => row.source_id === sourceId);
    if (!source) return "原监控源（不可用）";
    return source.status === "ENABLED" ? source.display_name : `${source.display_name}（已停用或不可用）`;
  }
  function isMonitorGuid(value) {
    return /^(?:[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})$/i.test(value);
  }
  function monitoringTargetLabel(binding) {
    const locator = binding.source_locator || {};
    const name = [locator.target_name, locator.host, binding.source_locator_key]
      .map(value => typeof value === "string" ? value.trim() : "")
      .find(value => value && !isMonitorGuid(value));
    return name || "监控目标名称不可用";
  }
  function usesDiscovery(item) { return ["PROMETHEUS", "ZABBIX", "OEM"].includes(sourceFor(item)?.source_type || ""); }
  function databaseCandidateLabel(item, candidate) {
    return sourceFor(item)?.source_type === "OEM" || candidate.candidate_ref.startsWith("saved:")
      ? candidate.display_name : `${candidate.display_name} · ${candidate.locator_key}`;
  }
  function isRacResource(item) { return item?.database?.deployment_type === "RAC" && Boolean(item.rac_group_id); }
  function racMembers(item) {
    if (!item) return [];
    if (!item.rac_group_id) return [item];
    return resources
      .filter((row) => row.rac_group_id === item.rac_group_id)
      .sort((left, right) => Number(left.database?.rac_node_number || 0) - Number(right.database?.rac_node_number || 0));
  }
  const relationCompatibility = {
      DATA_GUARD: { source: ['ORACLE'], target: ['ORACLE'] },
      OGG: { source: ['ORACLE'], target: ['ORACLE', 'MYSQL', 'POSTGRESQL'] },
      DEBEZIUM_CDC: { source: ['ORACLE', 'MYSQL', 'POSTGRESQL'], target: ['ORACLE', 'MYSQL', 'POSTGRESQL'] },
      FLINK_CDC: { source: ['ORACLE', 'MYSQL', 'POSTGRESQL'], target: ['ORACLE', 'MYSQL', 'POSTGRESQL'] },
      DATAX: { source: ['ORACLE', 'MYSQL', 'POSTGRESQL'], target: ['ORACLE', 'MYSQL', 'POSTGRESQL'] },
      MYSQL_REPLICATION: { source: ['MYSQL'], target: ['MYSQL'] },
      POSTGRES_STREAMING: { source: ['POSTGRESQL'], target: ['POSTGRESQL'] },
  };
  const relationEndpointRoles = {
      DATA_GUARD: { source: 'PRIMARY', target: 'STANDBY' }, OGG: { source: 'SOURCE', target: 'TARGET' },
      DEBEZIUM_CDC: { source: 'SOURCE', target: 'TARGET' }, FLINK_CDC: { source: 'SOURCE', target: 'TARGET' }, DATAX: { source: 'SOURCE', target: 'TARGET' },
      MYSQL_REPLICATION: { source: 'SOURCE', target: 'REPLICA' }, POSTGRES_STREAMING: { source: 'PRIMARY', target: 'STANDBY' },
  };
  const databaseRelationTypes = relationTypes.filter(item => Object.hasOwn(relationCompatibility,item[0])).map(([value,label]) => ({value,label}));
  function databaseUnits() {
    const seen = new Set();return resources.flatMap(resource => {
      if (!resource.database) return [];const unitId = resource.rac_group_id ? `cluster:${resource.rac_group_id}` : `resource:${resource.draft_resource_id}`;if (seen.has(unitId)) return [];seen.add(unitId);
      return [{unit_id:unitId,resources:resource.rac_group_id ? racMembers(resource) : [resource],db_type:resource.database.db_type,display_name:resource.rac_cluster_name || resource.display_name || "未命名数据库",db_role:resource.database.db_role,is_rac:Boolean(resource.rac_group_id)}];
    });
  }
  function databaseUnitForResource(resourceId) {
      return databaseUnits().find(unit => unit.resources.some(resource => resource.draft_resource_id === resourceId));
  }
  function databaseUnit(unitId) { return databaseUnits().find(unit => unit.unit_id === unitId); }
  function compatibleDatabaseUnits(relationType, endpoint) {
      const engines = relationCompatibility[relationType]?.[endpoint] || [];
      return databaseUnits().filter(unit => engines.includes(unit.db_type));
  }
  function supportsRelationEndpoints(relationType, sourceUnit, targetUnit) {
      const compatibility = relationCompatibility[relationType];
      return Boolean(compatibility?.source.includes(sourceUnit.db_type) && compatibility.target.includes(targetUnit.db_type));
  }
  function relationSourceUnitId(item) {
      const sourceRole = relationEndpointRoles[item.relation_type_key]?.source;
      const participant = item.participants.find(row => row.participant_role === sourceRole)
          || item.participants.find(row => ['PRIMARY', 'SOURCE'].includes(row.participant_role))
          || item.participants[0];
      return participant ? databaseUnitForResource(participant.draft_resource_id)?.unit_id || '' : '';
  }
  function relationTargetUnitId(item) {
      const targetRole = relationEndpointRoles[item.relation_type_key]?.target;
      const sourceUnitId = relationSourceUnitId(item);
      const participant = item.participants.find(row => row.participant_role === targetRole && databaseUnitForResource(row.draft_resource_id)?.unit_id !== sourceUnitId)
          || item.participants.find(row => databaseUnitForResource(row.draft_resource_id)?.unit_id !== sourceUnitId);
      return participant ? databaseUnitForResource(participant.draft_resource_id)?.unit_id || '' : '';
  }
  function relationTypeOptions(item) {
      const sourceUnit = databaseUnit(relationSourceUnitId(item));
      const targetUnit = databaseUnit(relationTargetUnitId(item));
      if (!sourceUnit || !targetUnit)
          return [];
      return databaseRelationTypes.filter(option => supportsRelationEndpoints(option.value, sourceUnit, targetUnit));
  }
  function buildRelationParticipants(type, sourceUnit, targetUnit) {
      const roles = relationEndpointRoles[type];
      if (!roles)
          return [];
      const sourceParticipants = sourceUnit.resources.map((resource, index) => ({
          draft_resource_id: resource.draft_resource_id,
          participant_role: roles.source,
          display_order: index,
      }));
      return [
          ...sourceParticipants,
          ...targetUnit.resources.map((resource, index) => ({
              draft_resource_id: resource.draft_resource_id,
              participant_role: roles.target,
              display_order: sourceParticipants.length + index,
          })),
      ];
  }
  function generatedRelationName(type, sourceUnit, targetUnit) {
      return `${relationName(type)} · ${sourceUnit.display_name} → ${targetUnit.display_name}`;
  }
  function relationDatabaseAttributes(sourceUnit, targetUnit) {
      return { source_database_type: sourceUnit.db_type, target_database_type: targetUnit.db_type };
  }
  function relationEndpointSummary(item) {
      const source = databaseUnit(relationSourceUnitId(item))?.display_name || '未识别源端';
      const target = databaseUnit(relationTargetUnitId(item))?.display_name || '未识别目标端';
      return `${source} → ${target}`;
  }
  function hasDatabaseRelation(type, sourceUnitId, targetUnitId, except) {
      return relations.some(relation => relation !== except
          && relation.relation_type_key === type
          && relationSourceUnitId(relation) === sourceUnitId
          && relationTargetUnitId(relation) === targetUnitId);
  }
  function relationInferenceKey(item) {
      return typeof item.attributes.inference_key === 'string' ? item.attributes.inference_key : '';
  }
  function isInferenceOverride(item) {
      return item.attributes.inference_override === true && Boolean(relationInferenceKey(item));
  }
  function makeRelationManual(item) {
      if (!isInferredRelation(item) || isManagedRacRelation(item))
          return;
      item.origin = 'MANUAL';
      item.confirmation_status = 'CONFIRMED';
      item.attributes = { ...item.attributes, auto_inferred: false, inference_override: true };
  }
  function removeRelation(item) {
      const inferenceKey = relationInferenceKey(item);
      if (inferenceKey && !dismissedInferenceKeys.includes(inferenceKey))
          dismissedInferenceKeys.push(inferenceKey);
      relations = relations.filter(relation => relation !== item);
      activeRelationId = '';
      mark();
  }
  function restoreInferredRelation(item) {
      const inferenceKey = relationInferenceKey(item);
      relations = relations.filter(relation => relation !== item);
      dismissedInferenceKeys = dismissedInferenceKeys.filter(key => key !== inferenceKey);
      syncInferredDatabaseRelations();
      activeRelationId = relations.find(relation => relationInferenceKey(relation) === inferenceKey)?.draft_relation_id || '';
      mark();
  }
  function restoreDismissedRelations() {
      if (!dismissedInferenceKeys.length)
          return;
      dismissedInferenceKeys = [];
      syncInferredDatabaseRelations();
      mark();
      shell.toast('已重新生成当前能够确定的数据库关系。');
  }
  function managedRacRelation(item) {
    return item?.rac_group_id ? relations.find((relation) => relation.draft_relation_id === item.rac_group_id && relation.relation_type_key === "ORACLE_RAC") : undefined;
  }
  function isManagedRacRelation(relation) {
    return relation?.relation_type_key === "ORACLE_RAC"
      && relation.participants.length >= 2
      && relation.participants.every((participant) => resources.find((resource) => resource.draft_resource_id === participant.draft_resource_id)?.rac_group_id === relation.draft_relation_id);
  }
  function isInferredRelation(relation) {
    return relation?.attributes?.auto_inferred === true;
  }
  function isManagedRelation(relation) {
    return isManagedRacRelation(relation);
  }
  function syncInferredDatabaseRelations() {
      const definitions = {
          ORACLE: { relationType: 'DATA_GUARD', label: 'Data Guard' },
          MYSQL: { relationType: 'MYSQL_REPLICATION', label: 'MySQL 主从复制' },
          POSTGRESQL: { relationType: 'POSTGRES_STREAMING', label: 'PostgreSQL 流复制' },
      };
      const desired = new Map();
      for (const [dbType, definition] of Object.entries(definitions)) {
          const seen = new Set();
          const units = resources.flatMap(resource => {
              if (resource.database?.db_type !== dbType)
                  return [];
              const key = resource.rac_group_id || resource.draft_resource_id;
              if (seen.has(key))
                  return [];
              seen.add(key);
              const members = resource.rac_group_id ? racMembers(resource) : [resource];
              return [{ key, members, role: members[0]?.database?.db_role, name: resource.rac_cluster_name || resource.display_name || dbType }];
          });
          const primaries = units.filter(unit => unit.role === 'PRIMARY');
          const standbys = units.filter(unit => unit.role === 'STANDBY');
          if (primaries.length !== 1 || !standbys.length)
              continue;
          for (const standby of standbys) {
          if (dbType === "MYSQL" && deployment.mysqlGroup(standby.members[0], relations) && deployment.mysqlGroup(standby.members[0], relations) === deployment.mysqlGroup(primaries[0].members[0], relations)) continue;
              const sourceUnit = { unit_id: primaries[0].key, resources: primaries[0].members, db_type: dbType, display_name: primaries[0].name, db_role: primaries[0].role || 'UNKNOWN', is_rac: primaries[0].members.length > 1 };
              const targetUnit = { unit_id: standby.key, resources: standby.members, db_type: dbType, display_name: standby.name, db_role: standby.role || 'UNKNOWN', is_rac: standby.members.length > 1 };
              const inferenceKey = `DATABASE_ROLE:${dbType}:${primaries[0].key}:${standby.key}`;
              desired.set(inferenceKey, {
                  draft_relation_id: '', origin: 'DISCOVERY', confirmation_status: "SUGGESTED", relation_type_key: definition.relationType,
                  display_name: `${definition.label} · ${sourceUnit.display_name} → ${targetUnit.display_name}`,
                  responsibility_group_id: '', participants: buildRelationParticipants(definition.relationType, sourceUnit, targetUnit),
                  attributes: { auto_inferred: true, inference_rule: 'DATABASE_ROLE', inference_key: inferenceKey, database_type: dbType },
              });
          }
      }
      for (const key of dismissedInferenceKeys)
          desired.delete(key);
      for (const relation of relations) {
          if (isInferenceOverride(relation))
              desired.delete(relationInferenceKey(relation));
      }
      let changed = false;
      const retained = [];
      for (const relation of relations) {
          if (!isInferredRelation(relation) || relation.attributes.inference_rule !== 'DATABASE_ROLE') {
              retained.push(relation);
              continue;
          }
          // 已保存的推导键含旧草稿 ID；用当前关系端点匹配，保留原关系及确认状态。
          const source = databaseUnit(relationSourceUnitId(relation));
          const from = source?.resources[0];
          const to = databaseUnit(relationTargetUnitId(relation))?.resources[0];
          const inferenceKey = source && from && to
              ? `DATABASE_ROLE:${source.db_type}:${from.rac_group_id || from.draft_resource_id}:${to.rac_group_id || to.draft_resource_id}` : '';
          const next = desired.get(inferenceKey);
          if (!next) {
              changed = true;
              continue;
          }
          desired.delete(inferenceKey);
          const nextParticipants = JSON.stringify(next.participants);
          if (relationInferenceKey(relation) !== inferenceKey || relation.display_name !== next.display_name || relation.relation_type_key !== next.relation_type_key || JSON.stringify(relation.participants) !== nextParticipants) {
              relation.display_name = next.display_name;
              relation.relation_type_key = next.relation_type_key;
              relation.participants = next.participants;
              relation.attributes = next.attributes;
              relation.origin = 'DISCOVERY';
              changed = true;
          }
          retained.push(relation);
      }
      for (const relation of desired.values()) {
          const participantIds = new Set(relation.participants.map(item => item.draft_resource_id));
          const equivalent = retained.some(item => item.relation_type_key === relation.relation_type_key
              && item.participants.length === relation.participants.length
              && item.participants.every(participant => participantIds.has(participant.draft_resource_id)));
          if (equivalent)
              continue;
          relation.draft_relation_id = uuid7();
          retained.push(relation);
          changed = true;
      }
      if (changed)
          relations = retained;
      return changed;
  }
  function updateRacRelation(item) {
    const relation = managedRacRelation(item);
    if (!relation) return;
    relation.display_name = item.rac_cluster_name?.trim() || "";
    relation.participants = racMembers(item).map((member, index) => ({ draft_resource_id: member.draft_resource_id, participant_role: "MEMBER", display_order: index }));
  }
  function clusterMembers(relation) {
    return resources.filter(row => row.rac_group_id === relation.draft_relation_id);
  }
  function renameRacCluster(relation, name) {
    relation.display_name = name;
    for (const member of clusterMembers(relation)) member.rac_cluster_name = name;
    syncInferredDatabaseRelations();
    mark();
  }
  function changeRacRole(relation, role) {
    for (const member of clusterMembers(relation)) if (member.database) member.database.db_role = role;
    syncInferredDatabaseRelations();
    mark();
  }
  function selectOptions(items, selected, labels = null) {
    return items.map((value) => {
      const key = Array.isArray(value) ? value[0] : value;
      const label = Array.isArray(value) ? value[1] : labels?.[key] ? `${labels[key]}（${key}）` : key;
      return `<option value="${esc(key)}" ${key === selected ? "selected" : ""}>${esc(label)}</option>`;
    }).join("");
  }
  function normalizeDraftDatabase(database) {
    if (!database) return undefined;
    const selectedCandidate = (database.candidates || []).find((row) => row.candidate_ref === database.candidate_ref);
    return {
      ...database,
      tls_enabled: database.tls_enabled === true,
      oracle_scope: database.db_type === "ORACLE" && database.oracle_scope === "CDB" ? "CDB_ROOT" : database.oracle_scope,
      candidate_locator_key: database.candidate_locator_key || selectedCandidate?.locator_key || "",
      candidates: database.candidates || [],
      discovering: false,
    };
  }
  function groupOptions(selected, emptyLabel) {
    return `<option value="">${esc(emptyLabel)}</option>${groups.map((item) => `<option value="${esc(item.responsibility_group_id)}" ${item.responsibility_group_id === selected ? "selected" : ""}>${esc(item.name)}</option>`).join("")}`;
  }

  function emptyDatabaseResource() {
    return {
      draft_resource_id: uuid7(), mode: "NEW", resource_type_key: "DATABASE", display_name: "",
      owner_group_id: system.responsibility_group_id, architecture_layer_key: "DATA",
      responsibility_group_id: "", location_name: "", display_order: resources.length, saved: false,
      database: {
        db_type: "ORACLE", version_code: "19c", environment: system.environment,
        deployment_type: "SINGLE_INSTANCE", rac_node_number: null, db_role: "UNKNOWN",
        host: "", port: 1521, database: "", oracle_scope: "NON_CDB", oracle_pdb_name: "",
        tls_enabled: false,
        username: "", password: "", source_id: "", locator_key: "", candidate_ref: "",
        candidate_locator_key: "",
        candidates: [], discovering: false, discovery_revision: 0,
      },
    };
  }

  function newRacNode(source, nodeNumber) {
    const database = source.database;
    const item = {
      draft_resource_id: uuid7(), rac_group_id: source.rac_group_id, rac_cluster_name: source.rac_cluster_name,
      mode: "NEW", resource_type_key: "DATABASE", display_name: "",
      owner_group_id: source.owner_group_id, architecture_layer_key: source.architecture_layer_key,
      responsibility_group_id: "", location_name: source.location_name, display_order: resources.length, saved: false,
      database: {
        ...database, deployment_type: "RAC", rac_node_number: nodeNumber,
        host: "", database: "", username: "", password: "", source_id: "", locator_key: "", candidate_ref: "", candidate_locator_key: "",
        candidates: [], discovering: false, discovery_revision: 0, original_binding: undefined, monitoring_bindings: [], target_row_version: undefined,
        connectivity_status: "UNKNOWN", monitoring_ready: false, workload_snapshot_policy: undefined,
      },
    };
    item.display_name = item.rac_cluster_name?.trim() ? `${item.rac_cluster_name.trim()} · 节点 ${nodeNumber}` : `RAC 节点 ${nodeNumber}`;
    return item;
  }

  function ensureRacGroup(item) {
    if (!item.database || item.mode !== "NEW") return;
    item.rac_cluster_name ||= item.display_name;
    item.database.db_type = "ORACLE";
    item.database.deployment_type = "RAC";
    item.database.rac_node_number ||= 1;
    if (!item.rac_group_id) {
      const relationId = uuid7();
      item.rac_group_id = relationId;
      relations.push({ draft_relation_id: relationId, origin: "DISCOVERY", relation_type_key: "ORACLE_RAC", display_name: item.rac_cluster_name || "", responsibility_group_id: "", participants: [], attributes: { auto_inferred: true, inference_rule: "RAC_DEPLOYMENT" } });
    }
    if (racMembers(item).length < 2) resources.push(newRacNode(item, 2));
    if (!item.display_name.trim()) item.display_name = "RAC 节点 1";
    updateRacRelation(item);
  }

  function addRacNode(relation) {
    const item = clusterMembers(relation)[0];
    if (isPublishedView() || !item?.database) return;
    const before = racMembers(item);
    const used = new Set(before.map(member => member.database?.rac_node_number));
    const nextNumber = Array.from({length:1024}, (_, i) => i + 1).find(number => !used.has(number));
    if (!nextNumber) { shell.toast("没有可用的 RAC 节点编号。"); return; }
    const node = newRacNode(item, nextNumber);
    resources.push(node);
    updateRacRelation(item);
    extendRacLinks(before, node);
    syncInferredDatabaseRelations();
    mark();
  }

  function extendRacLinks(before, added) {
    const ids = new Set(before.map(member => member.draft_resource_id));
    for (const relation of relations) {
      const roles = relationEndpointRoles[relation.relation_type_key];
      if (!roles) continue;
      for (const role of [roles.source, roles.target]) {
        if (!before.every(member => relation.participants.some(p => p.draft_resource_id === member.draft_resource_id && p.participant_role === role))) continue;
        const last = relation.participants.map(p => p.participant_role === role && ids.has(p.draft_resource_id)).lastIndexOf(true);
        relation.participants = [...relation.participants.slice(0, last + 1),
          {draft_resource_id:added.draft_resource_id, participant_role:role}, ...relation.participants.slice(last + 1)]
          .map((participant, index) => ({...participant, display_order:index}));
      }
    }
  }

  function closeResourceDrawer(accept = false) {
    if (snapshotState?.mutating) { shell.toast("采集配置操作正在进行，请稍候。"); return; }
    snapshotGeneration += 1;
    snapshotState = null;
    if (drawerBaseline && !accept) {
      ({resources, relations, dismissedInferenceKeys, dirty} = drawerBaseline);
      connectionTestStates.clear();
    }
    drawerBaseline = null;
    resourceDrawerOpen = false;
    const drawer = document.getElementById("business-resource-drawer");
    if (drawer?.open) drawer.close();
    drawer?.replaceChildren();
    if (step === 1) renderComposition(true);
  }

  function removeResource(item) {
    if (isPublishedView() || snapshotState?.mutating) return;
    if (item.rac_group_id) {
      const before = racMembers(item);
      if (before.length <= 2) { shell.toast("Oracle RAC 至少保留两个节点。整组移除请使用拓扑中的 RAC 集群入口。"); return; }
      const after = before.filter(member => member !== item);
      const cluster = managedRacRelation(item);
      if (cluster) cluster.participants = after.map((member, index) => ({draft_resource_id:member.draft_resource_id, participant_role:"MEMBER", display_order:index}));
    }
    removeResourcesFromDraft(new Set([item.draft_resource_id]));
  }

  function removeResourcesFromDraft(removed) {
    removed.forEach((resourceId) => connectionTestStates.delete(resourceId));
    resources = resources.filter((row) => !removed.has(row.draft_resource_id));
    relations = deployment.dropResourceRelations(relations, removed);
    syncInferredDatabaseRelations();
    if (removed.has(activeResourceId)) { selectionClearedByRemoval = true; activeResourceId = ""; }
    activeRelationId = "";
    closeResourceDrawer(true); mark(); renderComposition();
  }

  async function removeRacCluster(relation) {
    if (isPublishedView() || currentRelation() !== relation || snapshotState?.mutating) return;
    const members = clusterMembers(relation).map(member => member.draft_resource_id);
    if (!await shell.confirmAction({title:"移除整个 RAC 集群？", message:`将从业务系统草稿移除「${relation.display_name || "未命名 RAC"}」的全部 ${members.length} 个节点及相关拓扑关系。发布前不会改动业务系统，也不会删除真实数据库。`, confirmLabel:"移除整个集群", tone:"danger"})) return;
    if (isPublishedView() || currentRelation() !== relation || !resourceDrawerOpen) return;
    removeResourcesFromDraft(new Set(members));
  }

  function openResourceCatalog() {
    catalogType = catalogTypes[0];
    resourceDrawerMode = "CATALOG";
    resourceDrawerOpen = true;
    renderComposition();
  }

  function openResourceEditor(resourceId) {
    startResourceChanges();
    activeResourceId = resourceId;
    resourceDrawerMode = "EDITOR";
    resourceDrawerOpen = true;
    snapshotState = null;
    renderComposition();
    if (currentResource()?.database) void loadSnapshotPolicy();
  }

  const backupIds = () => backupGraph.backupAssetIds(resources, backupLinks);
  const graphDatabases = () => resources.filter(item => item.database);

  function treeResources() {
    const ids = backupIds(), query = resourceQuery.trim().toLowerCase();
    return resources.filter(item => (!backupOnly || ids.has(item.draft_resource_id)) &&
      `${item.display_name} ${typeName(item.resource_type_key)} ${layerName(item.architecture_layer_key)}`.toLowerCase().includes(query));
  }
  function chooseResource(item) {
    selectionClearedByRemoval = false;
    activeResourceId = item.draft_resource_id;
    activeRelationId = "";
    activeLayer = item.architecture_layer_key;
  }
  function showResourceInTree(item) {
    if (backupOnly && !backupIds().has(item.draft_resource_id)) backupOnly = false;
    if (!treeResources().includes(item)) resourceQuery = "";
    chooseResource(item);
    step = 1;
    render();
    panel.querySelector("[data-resource][aria-pressed=true]")?.focus({preventScroll:true});
  }
  function openResourceDetails(item) {
    chooseResource(item); resourceDrawerMode = "DETAILS"; resourceDrawerOpen = true; renderComposition();
  }
  function openRelation(id) {
    const relation = relations.find(row => row.draft_relation_id === id);
    if (relation && isManagedRacRelation(relation)) startResourceChanges();
    activeRelationId = id; resourceDrawerMode = "RELATION"; resourceDrawerOpen = true; renderComposition();
  }
  function changeCarrier(item, id) {
    const old = resources.find(row => row.draft_resource_id === deployment.connectedIds(item, relations, "RUNS_ON")[0]);
    const carrier = resources.find(row => row.draft_resource_id === id);
    const previousHost = item.database?.host;
    if (carrier) deployment.applyCarrierDefault(item, carrier, resources, relations, old);
    relations = deployment.setConnections(item, relations, "RUNS_ON", id ? [id] : [], resources, uuid7);
    if (item.database && item.database.host !== previousHost) {
      connectionTestStates.delete(currentResource()?.draft_resource_id);
      item.saved = false;
    }
    mark();
  }
  function toggleWiring(item, type, id, checked) {
    const ids = deployment.connectedIds(item, relations, type);
    relations = deployment.setConnections(item, relations, type, checked ? [...ids, id] : ids.filter(value => value !== id), resources, uuid7);
    mark();
  }
  function databasePeerOptions(item) {
    const unit = databaseUnitForResource(item.draft_resource_id);
    if (!unit || !["PRIMARY","STANDBY"].includes(unit.db_role)) return [];
    const peerRole = unit.db_role === "PRIMARY" ? "STANDBY" : "PRIMARY";
    const group = deployment.mysqlGroup(item, relations);
    return databaseUnits().filter(peer => peer.db_type === unit.db_type && peer.db_role === peerRole
      && (!group || deployment.mysqlGroup(peer.resources[0], relations) !== group));
  }
  function chooseDatabasePeer(item, field) {
    const unit = databaseUnitForResource(item.draft_resource_id);
    const peer = databasePeerOptions(item).find(row => row.unit_id === field.value);
    field.value = "";
    if (!unit || !peer) return;
    const type = unit.db_type === "ORACLE" ? "DATA_GUARD" : unit.db_type === "MYSQL" ? "MYSQL_REPLICATION" : "POSTGRES_STREAMING";
    const [source,target] = unit.db_role === "PRIMARY" ? [unit,peer] : [peer,unit];
    const existing = relations.find(row => row.relation_type_key === type && relationSourceUnitId(row) === source.unit_id && relationTargetUnitId(row) === target.unit_id);
    if (existing) { existing.confirmation_status = "CONFIRMED"; makeRelationManual(existing); }
    else relations.push({
      draft_relation_id:uuid7(), relation_type_key:type, origin:"MANUAL", confirmation_status:"CONFIRMED",
      display_name:generatedRelationName(type, source, target), responsibility_group_id:"",
      participants:buildRelationParticipants(type, source, target), attributes:relationDatabaseAttributes(source, target),
    });
    mark(); renderComposition(true); shell.toast("主备关系已加入系统草稿。");
  }
  function databasePeerHtml(item) {
    const role = item.database?.db_role;
    if (isRacResource(item) || !["PRIMARY","STANDBY"].includes(role)) return "";
    const peers = databasePeerOptions(item);
    const entry = peers.length ? `<label><span>${role === "PRIMARY" ? "关联备库 / 从库" : "关联主库"}</span><select id="deployment-db-peer">${selectOptions([["","选择已登记数据库"], ...peers.map(peer => [peer.unit_id, peer.display_name])], "")}</select></label>`
      : "<p>暂无已登记的同引擎对端。可先完成当前数据库，再添加另一端。</p>";
    return `<section class="deployment-wiring"><h3>主备关系</h3>${entry}</section>`;
  }
  function wiring(item, options = {}) {
    return deployment.wiringHtml(item, resources, relations, typeName, {readOnly: isPublishedView(), ...options});
  }
  function startResourceChanges() {
    if (!drawerBaseline && !isPublishedView()) drawerBaseline = structuredClone({resources, relations, dismissedInferenceKeys, dirty});
  }
  function beginAdd(type) {
    if (!catalogTypes.includes(type) || isPublishedView()) return;
    startResourceChanges();
    const item = type === "DATABASE" ? emptyDatabaseResource() : hardware.create(type, "INFRASTRUCTURE", system.responsibility_group_id, uuid7);
    item.architecture_layer_key = item.database || hardware.serviceTypes.has(type) ? "DATA" : type === "APPLICATION_SERVICE" ? "APPLICATION" : "INFRASTRUCTURE";
    item.display_order = resources.length;
    resources.push(item);
    selectionClearedByRemoval = false;
    activeResourceId = item.draft_resource_id;
    resourceDrawerMode = "EDITOR";
    mark(); renderComposition();
  }
  function bindWiring(drawer) {
    if (isPublishedView()) return;
    drawer.querySelectorAll("[data-deployment-wiring]").forEach(input => input.onchange = () => {
      const item = resources.find(row => row.draft_resource_id === input.dataset.wiringItem);
      if (!item) return;
      if (input.dataset.deploymentWiring === "RUNS_ON") changeCarrier(item, input.value);
      else toggleWiring(item, input.dataset.deploymentWiring, input.value, input.checked);
      const body = drawer.querySelector(".admin-drawer-body"), scroll = body?.scrollTop || 0;
      const key = input.dataset.deploymentWiring, itemId = input.dataset.wiringItem, value = input.value;
      renderComposition();
      const next = drawer.querySelector(".admin-drawer-body");
      if (next) next.scrollTop = scroll;
      [...drawer.querySelectorAll("[data-deployment-wiring]")].find(el => el.dataset.deploymentWiring === key && el.dataset.wiringItem === itemId && el.value === value)?.focus({preventScroll:true});
    });
  }
  const backupCatalogKey = () => systemId + ":" + graphDatabases().filter(item => item.system_resource_id).map(item => item.resource_id).join(",");
  async function refreshBackupLinks() {
    const key = backupCatalogKey(), generation = ++backupGeneration;
    loadingBackupCatalog = key; backupLinksBusy = true;
    const links = await backupGraph.loadBackupLinks(resources, request);
    if (generation !== backupGeneration) return;
    backupLinksBusy = false; loadingBackupCatalog = "";
    if (key !== backupCatalogKey()) return;
    backupLinks = links; loadedBackupCatalog = key;
    if (step === 1) renderComposition(true);
  }

  function snapshotTargetId(item) {
    if (!item?.system_resource_id) return "";
    return detail?.resources?.find((row) => row.system_resource_id === item?.system_resource_id)?.resource?.database?.target_id || "";
  }

  function createWorkloadPolicy(value) {
    const defaults = { enabled: false, interval_minutes: 1, retention_days: 30, top_statement_limit: 100, round_timeout_seconds: 30 };
    return Object.fromEntries(Object.entries(defaults).map(([key, fallback]) => [key, value?.[key] ?? fallback]));
  }

  function validWorkloadPolicy(policy) {
    return typeof policy.enabled === "boolean"
      && [[policy.interval_minutes, 1, 60],
        [policy.retention_days, 1, 365], [policy.top_statement_limit, 10, 100],
        [policy.round_timeout_seconds, 5, 120]].every(([value, min, max]) => Number.isInteger(value) && value >= min && value <= max);
  }

  function snapshotError(error) {
    return [409, 412].includes(error?.status) ? "Target 配置已被其他操作修改，请重新打开业务系统后检查草稿。" : error?.message || "操作失败，请重试。";
  }

  function snapshotRender() {
    updateFooter();
    if (resourceDrawerOpen) {
      const scrollTop = document.querySelector(".resource-drawer-body")?.scrollTop || 0;
      renderResourceDrawer(); bindResourceDrawer();
      const body = document.querySelector(".resource-drawer-body");
      if (body) body.scrollTop = scrollTop;
    }
  }

  function snapshotToast(message) {
    const node = document.createElement("div");
    node.className = "ops-toast";
    node.textContent = message;
    node.setAttribute("role", "status");
    document.getElementById("business-resource-drawer").append(node);
    if (typeof node.showPopover === "function") {
      node.setAttribute("popover", "manual");
      node.style.inset = "auto 24px 24px auto";
      node.style.margin = "0";
      node.style.border = "0";
      node.showPopover();
    }
    setTimeout(() => node.remove(), 5000);
  }

  async function loadSnapshotPolicy() {
    const item = currentResource();
    const targetId = snapshotTargetId(item);
    const ticket = ++snapshotGeneration;
    snapshotState = { resourceId: item?.draft_resource_id, targetId, target: null, draft: null, busy: true, error: "" };
    if (!targetId && item?.database && !item.system_resource_id) {
      snapshotState.draft = createWorkloadPolicy(item.database.workload_snapshot_policy);
      snapshotState.busy = false;
      snapshotRender();
      return;
    }
    snapshotRender();
    if (!targetId) { snapshotState.busy = false; snapshotState.error = "未找到当前数据库对应的 Target，无法读取历史 SQL 采集策略。"; snapshotRender(); return; }
    try {
      const target = await request(`/targets/${encodeURIComponent(targetId)}`);
      if (ticket !== snapshotGeneration) return;
      snapshotState.target = target;
      const staged = currentResource()?.workload_snapshot;
      snapshotState.draft = createWorkloadPolicy(staged?.target_id === targetId ? staged.policy : target.workload_snapshot_policy);
    } catch (error) { if (ticket === snapshotGeneration) snapshotState.error = snapshotError(error); }
    finally { if (ticket === snapshotGeneration) { snapshotState.busy = false; snapshotRender(); } }
  }

  function stageSnapshotPolicy() {
    const item = currentResource();
    const state = snapshotState;
    if (isPublishedView() || !item || !state?.draft) return;
    if (!item.system_resource_id && item.database && !state.targetId) {
      item.database.workload_snapshot_policy = { ...state.draft };
      mark();
      return;
    }
    if (!state.target) return;
    const old = item.workload_snapshot?.target_id === state.targetId ? item.workload_snapshot : null;
    const original = old?.original_policy || state.target.workload_snapshot_policy;
    item.workload_snapshot = JSON.stringify(state.draft) === JSON.stringify(original) ? null : { target_id: state.targetId, target_row_version: old?.target_row_version || state.target.row_version, original_policy: { ...original }, policy: { ...state.draft } };
    mark();
  }

  async function snapshotOperation() {
    const item = currentResource();
    const state = snapshotState;
    if (isPublishedView() || !item || !state?.target || !state.draft || state.busy) return;
    const ticket = snapshotGeneration;
    state.busy = true; state.mutating = true; state.error = ""; snapshotRender();
    let notification = "";
    try {
      const url = `/targets/${encodeURIComponent(state.targetId)}`;
      const headers = { "If-Match": `"rv-${item.workload_snapshot?.target_row_version || state.target.row_version}"`, "Idempotency-Key": uuid7() };
      const target = await request(`${url}/connectivity-checks`, { method: "POST", headers });
      if (ticket !== snapshotGeneration) return;
      state.target = target;
      if (item.workload_snapshot) item.workload_snapshot.target_row_version = target.row_version;
      notification = `连接检查已完成：${target.connectivity_status || "状态未知"}。连接检查立即执行；采集策略仍需发布业务系统。`;
    } catch (error) { if (ticket === snapshotGeneration) state.error = snapshotError(error); }
    finally { if (ticket === snapshotGeneration) { state.busy = false; state.mutating = false; snapshotRender(); if (notification) snapshotToast(notification); } }
  }

  function snapshotHtml(item) {
    if (!item.system_resource_id && item.database && snapshotState?.resourceId !== item.draft_resource_id) {
      ++snapshotGeneration;
      snapshotState = { resourceId: item.draft_resource_id, targetId: "", target: null,
        draft: createWorkloadPolicy(item.database.workload_snapshot_policy), busy: false, error: "" };
    }
    const source = { POSTGRESQL: "pg_stat_statements（须启用扩展并赋予只读权限）", MYSQL: "performance_schema SQL digest（须启用统计并赋予只读权限）", ORACLE: "V$SQLSTATS（非 AWR，不改变 AWR 快照周期）" }[item.database?.db_type] || "数据库统计视图";
    const state = snapshotState;
    const status = state?.target;
    const policy = state?.draft;
    const disabled = state?.busy ? "disabled" : "";
    const formatTime = (value) => value ? new Date(value).toLocaleString("zh-CN", { hour12: false }) : "暂无";
    let content = state?.busy && !status ? "<p>正在加载采集策略…</p>" : "";
    if (state?.error) content += `<p class="snapshot-error" role="alert">${esc(state.error)} ${!status ? `<button type="button" id="snapshot-reload" ${disabled}>重试</button>` : ""}</p>`;
    if (policy && (status || !item.system_resource_id)) {
      content += status ? `<div class="snapshot-status">当前策略：${status.workload_snapshot_policy.enabled ? "已启用" : "未启用"} · 最近采集尝试：${esc(formatTime(status.workload_last_collected_at))} · 下次计划：${esc(formatTime(status.workload_next_run_at))}<br>最近采集错误：${esc(status.workload_last_error_code || "无")}</div>`
        : '<div class="snapshot-status">尚未发布：采集策略仅保存在草稿中，发布资源后才会创建 Target 并按策略采集，不会提前生成快照。</div>';
      if (!isPublishedView()) content += `<label class="snapshot-toggle"><input data-snapshot-field="enabled" type="checkbox" ${policy.enabled ? "checked" : ""} ${disabled}> 启用周期快照</label><div class="snapshot-fields"><label>采集间隔（分钟）<input data-snapshot-field="interval_minutes" type="number" min="1" max="60" step="1" value="${esc(policy.interval_minutes)}" ${disabled}></label><label>保留天数<input data-snapshot-field="retention_days" type="number" min="1" max="365" step="1" value="${esc(policy.retention_days)}" ${disabled}></label><label>跟踪 SQL 上限<input data-snapshot-field="top_statement_limit" type="number" min="10" max="100" step="1" value="${esc(policy.top_statement_limit)}" ${disabled}></label></div><div class="snapshot-actions">${status ? `<button class="secondary-button" type="button" id="snapshot-refresh" ${disabled}>测试连接并刷新能力</button>` : ""}<span id="snapshot-dirty" ${item.workload_snapshot || item.database?.workload_snapshot_policy ? "" : "hidden"}>策略已修改，将随业务系统发布</span></div>`;
      else content += `<p>多指标热点发现与连续跟踪 · SQL 上限：${esc(policy.top_statement_limit)} · 间隔：${esc(policy.interval_minutes)} 分钟 · 保留：${esc(policy.retention_days)} 天</p>`;
      if (status) content += `<button type="button" id="snapshot-status-refresh" class="secondary-button snapshot-reload" ${disabled}>刷新采集状态</button>`;
      else content += '<p>连接测试请使用抽屉底部的“测试连接”；测试或保存草稿不会启动采集。</p>';
    }
    const hint = isPublishedView() ? "运行中的业务系统仅供查看；下线后可编辑采集策略。" : "修改保存在业务系统草稿中，发布时生效；RAC 按当前节点配置。";
    return `<section class="snapshot-settings readonly-detail-section"><header><span>04</span><div><strong>历史 SQL 采集</strong><small>${hint}</small></div></header><div class="snapshot-body"><p>统计来源：${esc(source)}。采集需要已启用的 Target、可用的只读连接和运行中的采集服务，不依赖 Agent 绑定。</p><p>多指标热点发现与连续跟踪，默认每分钟最多 100 条；预留新热点名额，连续无增量后退出。只采集 SQL 摘要与计数器，计划和对象按需诊断；不代表全库完整排名。</p><p>启用后至少需要两次可比较的快照才能计算窗口增量，不回填历史；窗口可能未被完整覆盖。</p>${content}</div></section>`;
  }

  function renderBusiness() {
    const disabled = isPublishedView() ? "disabled" : "";
    panel.innerHTML = `<section class="step-surface business-step">
      <header><div><p class="eyebrow">STEP 1</p><h2>业务信息</h2></div></header>
      <div class="form-section"><div class="section-copy"><h3>基本信息</h3><p>名称面向业务人员和运维人员共同识别。</p></div><div class="form-grid"><label class="span-8"><span>业务系统名称</span><input name="display_name" value="${esc(system.display_name)}" placeholder="例如：MES 生产系统" ${disabled}></label><label class="span-4"><span>运行环境</span><select name="environment" ${disabled}>${selectOptions([["PROD", "生产"], ["STG", "预发布"], ["DEV", "开发"]], system.environment)}</select></label></div></div>
      <div class="form-section"><div class="section-copy"><h3>责任与影响</h3><p>业务责任组处理整体影响，资源可在下一步指定技术责任组。</p></div><div class="form-grid"><label class="span-6"><span>业务责任组</span><select name="responsibility_group_id" ${disabled}>${groupOptions(system.responsibility_group_id, "请选择")}</select></label><label class="span-6"><span>重要级</span><select name="importance_level" ${disabled}>${selectOptions([["1", "L1 低"], ["2", "L2 一般"], ["3", "L3 重要"], ["4", "L4 关键"], ["5", "L5 核心"]], String(system.importance_level))}</select></label></div></div>
      <div class="form-section">
        <div class="section-copy"><h3>恢复目标</h3><p>高可用和数据保护共用这组业务目标。留空表示未设置。</p></div>
        <div class="form-grid">
          <label class="span-6"><span>RTO（秒）</span><input name="rto_seconds" type="number" min="1" max="31536000" step="1" value="${esc(system.rto_seconds ?? "")}" placeholder="最多允许中断多久" ${disabled}></label>
          <label class="span-6"><span>RPO（秒）</span><input name="rpo_seconds" type="number" min="0" max="31536000" step="1" value="${esc(system.rpo_seconds ?? "")}" placeholder="最多允许丢失多久的数据" ${disabled}></label>
        </div>
      </div>
      <div class="form-section"><div class="section-copy"><h3>运维说明</h3><p>记录服务范围、影响窗口或跨团队协作背景。</p></div><label class="description-field"><span>说明（可选）</span><textarea name="description" rows="5" maxlength="1000" ${disabled}>${esc(system.description)}</textarea></label></div>
    </section>`;
    if (isPublishedView()) return;
    panel.querySelectorAll("[name]").forEach((input) => {
      input.addEventListener(input.tagName === "SELECT" ? "change" : "input", () => {
        system[input.name] = input.type === "number" ? (input.value === "" ? null : Number(input.value))
          : input.name === "importance_level" ? Number(input.value) : input.value;
        mark();
      });
    });
  }

  function catalogHtml() {
    return `<header class="admin-drawer-header"><div><h2>添加资源</h2><p>选择资源类型，再填写配置。</p></div><button id="close-resource-drawer" class="icon-button" type="button" aria-label="关闭添加资源">×</button></header>
      <div class="admin-drawer-body resource-drawer-body resource-picker-body">${deployment.resourcePickerHtml(typeName, catalogType)}</div>
      <footer class="admin-drawer-footer resource-picker-footer"><span class="resource-picker-selection">已选择 <strong>${esc(typeName(catalogType))}</strong></span><button id="cancel-resource-drawer" class="secondary-button" type="button">取消</button><button id="confirm-add-resource" class="primary-button" type="button">配置${esc(typeName(catalogType))}</button></footer>`;
  }

  function readonlyResourceHtml(item) {
    if (item && !item.database) return hardwareEditorHtml(item);
    if (!item) return `<aside class="resource-guidance"><h3>选择资源查看详情</h3><p>点击实例卡片查看运行配置。</p></aside>`;
    const database = item.database || {};
    const serviceLabel = database.db_type === "ORACLE" ? "Service Name" : "Database";
    const details = (rows) => rows.map(([label, value, technical = false]) => `<div><dt>${esc(label)}</dt><dd class="${technical ? "technical-value" : ""}">${esc(value ?? "—")}</dd></div>`).join("");
    const instanceRows = [
      ["数据库名称", item.display_name || "—"],
      ["数据库引擎", `${database.db_type || "—"} ${database.version_code || ""}`.trim()],
      ["运行环境", environmentName(database.environment)],
      ["部署形态", `${deploymentName(database.deployment_type)}${database.rac_node_number ? ` · 节点 ${database.rac_node_number}` : ""}`],
      ["数据库角色", databaseRoleName(database.db_role)],
      ["技术责任组", groupName(item.owner_group_id)],
      ["位置", item.location_name || "—"],
      ["资源状态", "已接入"],
    ];
    const connectionRows = [
      ["IP / 主机", database.host || "—", true],
      ["端口", database.port || "—", true],
      [serviceLabel, database.database || "—", true],
      ["登录用户", database.username || "—", true],
    ];
    if (database.db_type === "ORACLE") connectionRows.push(["容器范围", oracleScopeName(database.oracle_scope)]);
    if (database.db_type === "ORACLE" && database.oracle_scope === "PDB") connectionRows.push(["PDB 名称", database.oracle_pdb_name || "—", true]);
    const statusRows = [
      ["数据库连接", connectivityName(database.connectivity_status)],
      ["监控映射", database.monitoring_ready ? "已就绪" : "未就绪"],
    ];
    const section = (number, title, hint, rows) => `<section class="readonly-detail-section"><header><span>${number}</span><div><strong>${esc(title)}</strong><small>${esc(hint)}</small></div></header><dl>${details(rows)}</dl></section>`;
    return `<header class="admin-drawer-header"><div><p class="eyebrow">${esc(layerName(item.architecture_layer_key))} · ${esc(typeName(item.resource_type_key))}</p><h2>${esc(item.display_name || "数据库实例")}</h2><p>查看运行中业务系统的数据库实例与连接配置。</p></div><button id="close-resource-drawer" class="icon-button" type="button" aria-label="关闭实例详情">×</button></header><div class="admin-drawer-body resource-drawer-body readonly-resource-detail">${section("01", "实例信息", "数据库身份、部署形态与责任归属。", instanceRows)}${section("02", "连接信息", "只展示连接所需的非敏感元数据，不展示密码。", connectionRows)}${section("03", "运行状态", "连接检查与监控映射的当前结果。", statusRows)}${snapshotTargetId(item) && item.database ? snapshotHtml(item) : "<p>未找到当前数据库对应的 Target，无法配置历史 SQL 采集。</p>"}</div><footer class="admin-drawer-footer"><button id="finish-resource-drawer" class="primary-button" type="button">关闭</button></footer>`;
  }

  function resourceEditorHtml(item) {
    if (item && !item.database) return hardwareEditorHtml(item);
    if (!item) return `<aside class="resource-guidance"><h3>选择资源查看详情</h3><p>大型系统仍以列表为主；拓扑确认页只加载当前焦点范围。</p></aside>`;
    const database = item.database;
    const editing = Boolean(item.system_resource_id);
    const rac = isRacResource(item);
    const connectionTestState = connectionTestStates.get(item.draft_resource_id);
    const connectionTestMessage = connectionTestState?.message || (editing ? "修改将在保存业务系统时提交" : item.saved ? "数据库连接已测试" : "连接测试为可选项，不影响保存");
    const connectionTestTone = connectionTestState?.status === "SUCCEEDED" ? "good" : connectionTestState?.status === "FAILED" ? "bad" : "";
    const connectionTestRunning = connectionTestState?.status === "CHECKING";
    const baseFields = `<div class="editor-grid">${isRacResource(item) ? `<p class="span-all rac-guidance">当前仅配置此节点。集群名称、角色和成员请在拓扑关系列表的「RAC 集群」中维护。</p>` : ""}<label class="span-6"><span>数据库名称</span><input name="resource_name" value="${esc(item.display_name)}"></label><label class="span-6"><span>技术责任组</span><select name="owner_group_id">${groupOptions(item.owner_group_id, "请选择")}</select></label><label class="span-all"><span>位置（可选）</span><input name="location_name" value="${esc(item.location_name)}" placeholder="机房、地域或可用区"></label></div>`;
    const databaseFields = database ? `<div class="editor-grid database-grid"><label class="span-3"><span>数据库引擎</span><select name="db_type" ${editing || rac ? "disabled" : ""}>${selectOptions([["ORACLE", "Oracle"], ["MYSQL", "MySQL"], ["POSTGRESQL", "PostgreSQL"]], database.db_type)}</select></label><label class="span-3"><span>数据库版本</span><select name="version_code">${selectOptions(versions[database.db_type], database.version_code)}</select></label><label class="span-3"><span>数据库环境</span><select name="db_environment">${selectOptions([["PROD", "生产"], ["STG", "预发布"], ["DEV", "开发"]], database.environment)}</select></label><label class="span-3"><span>部署形态</span><select name="deployment_type" ${database.db_type !== "ORACLE" || editing || rac ? "disabled" : ""}>${selectOptions([["SINGLE_INSTANCE", "单实例"], ["RAC", "RAC（多节点）"]], database.deployment_type)}</select></label><label class="span-3"><span>数据库角色</span><select name="db_role" ${rac ? "disabled" : ""}>${selectOptions([["UNKNOWN", "待识别"], ["PRIMARY", "主库"], ["STANDBY", "备库"]], database.db_role)}</select></label></div>` : "";
    let connection = "";
    if (database) {
      const discovery = usesDiscovery(item);
      const oracle = database.db_type === "ORACLE";
      const pdb = oracle && database.oracle_scope === "PDB";
      const endpointFields = `<label><span>数据库地址</span><input name="host" value="${esc(database.host)}" placeholder="主机名或 IP"></label><label><span>端口</span><input name="port" value="${esc(database.port)}" type="number"></label><label><span>${oracle ? "Service Name" : "Database"}</span><input name="database" value="${esc(database.database)}"></label>${oracle ? `<label><span>容器范围</span><select name="oracle_scope">${selectOptions(oracleScopeOptions, database.oracle_scope)}</select></label>` : ""}`;
      const accessFields = `${pdb ? `<label><span>PDB 名称</span><input name="oracle_pdb_name" value="${esc(database.oracle_pdb_name)}"></label>` : ""}<label><span>诊断用户名</span><input name="username" value="${esc(database.username)}" autocomplete="off"></label><label><span>诊断密码</span><input name="password" placeholder="${editing ? "留空保留原密码" : ""}" value="${esc(database.password)}" type="password" autocomplete="new-password"></label>`;
      const unavailableMapping = !sourceFor(item) && database.original_binding?.source_id === database.source_id
        ? `<label><span>当前监控目标</span><input readonly value="${esc(monitoringTargetLabel(database.original_binding))}"></label>` : "";
      const monitoringFields = `<label><span>监控源（必选）</span><select name="source_id" required><option value="">请选择</option>${database.source_id && !sourceFor(item) ? `<option value="${esc(database.source_id)}" selected>${esc(monitoringSourceLabel(database.source_id))}</option>` : ""}${sources.map((row) => `<option value="${esc(row.source_id)}" ${row.source_id === database.source_id ? "selected" : ""}>${esc(row.display_name)} · ${esc(row.source_type)}</option>`).join("")}</select></label>${unavailableMapping || (!discovery ? `<label><span>监控定位键</span><input name="locator_key" value="${esc(database.locator_key)}" placeholder="与监控 Label 完全一致"></label>` : `<label><span>数据库候选</span><select name="candidate_ref" ${database.discovering ? "disabled" : ""}><option value="">请选择</option>${database.candidates.map((row) => `<option value="${esc(row.candidate_ref)}" ${row.candidate_ref === database.candidate_ref ? "selected" : ""}>${esc(databaseCandidateLabel(item, row))}</option>`).join("")}</select></label>`)}`;
      const bindingChoice = editing ? `<label><span>编辑哪条监控映射</span><select name="editing_binding_id"><option value="">新增映射（保留现有映射）</option>${(database.monitoring_bindings || []).map(binding => `<option value="${esc(binding.binding_id)}" ${binding.binding_id === database.original_binding?.binding_id ? "selected" : ""}>${esc(monitoringSourceLabel(binding.source_id))} · ${esc(monitoringTargetLabel(binding))}</option>`).join("")}</select></label><small>仅修改所选映射，其他监控源保持不变；数据库引擎、部署形态与 RAC 节点编号不可直接修改。</small>` : "";
      connection = `<div class="connection-layout"><section class="connection-field-group"><p>连接端点</p><div class="connection-row connection-endpoint-row ${oracle ? "oracle" : ""}">${endpointFields}</div></section>${!oracle ? `<section class="connection-field-group"><div class="connection-row"><label>TLS<select name="tls_enabled"><option value="true" ${database.tls_enabled ? "selected" : ""}>启用</option><option value="false" ${!database.tls_enabled ? "selected" : ""}>不启用</option></select></label>${database.db_type === "POSTGRESQL" && database.tls_enabled ? `<label>TLS Profile（可选）<input name="tls_profile_ref" value="${esc(database.tls_profile_ref || "")}" placeholder="已配置的 TLS Profile 标识"></label>` : ""}</div></section>` : ""}<section class="connection-field-group"><p>数据库访问</p><div class="connection-row connection-access-row ${pdb ? "pdb" : ""}">${accessFields}</div></section><section class="connection-field-group"><p>监控映射</p>${bindingChoice}${discovery ? `<button id="rediscover-databases" type="button" class="secondary-button" ${database.discovering ? "disabled" : ""}>重新发现数据库</button>` : ""}<div class="connection-row connection-monitoring-row ${discovery ? "discovery" : ""}">${monitoringFields}</div>${database.discovering ? `<p class="discovery-status">正在从监控源发现数据库…</p>` : ""}</section></div>`;
    }
    return `<header class="admin-drawer-header"><div><p class="eyebrow">${esc(layerName(item.architecture_layer_key))} · ${esc(typeName(item.resource_type_key))}</p><h2>${esc(item.display_name || "配置数据库")}</h2><p>${editing ? "编辑资源配置" : "配置连接与监控映射，可按需测试连接"}</p></div><button id="close-resource-drawer" class="icon-button" type="button" aria-label="关闭资源配置">×</button></header><form id="resource-editor" class="resource-editor resource-drawer-form"><div class="admin-drawer-body resource-drawer-body">${baseFields}<div>${wiring(item)}</div>${databaseFields}${database?.deployment_type === "RAC" ? `<label>RAC 节点编号<input type="number" min="1" max="1024" name="rac_node_number" value="${esc(database.rac_node_number)}" ${editing ? "disabled" : ""}></label>` : ""}${connection}${databasePeerHtml(item)}${deployment.mysqlGroupHtml(item, resources, relations)}${item.database ? snapshotHtml(item) : ""}</div><footer class="admin-drawer-footer resource-drawer-editor-footer"><span id="resource-connection-result" data-tone="${connectionTestTone}">${esc(connectionTestMessage)}</span><div class="resource-drawer-editor-actions"><button id="remove-resource" class="danger-button" type="button">${rac ? "移除此节点" : "移除资源"}</button><button id="finish-resource-drawer" class="secondary-button" type="button">完成</button>${`<button id="validate-resource" class="primary-button" type="submit" ${saving || connectionTestRunning ? "disabled" : ""}>${connectionTestRunning ? "正在测试…" : "测试连接"}</button>`}</div></footer></form>`;
  }

  const backupStorageFor = link => link?.storageId
    ? resources.find(r => r.resource_type_key === "STORAGE" && r.resource_id === link.storageId) : null;
  const backupStorageFallback = link => link.storageId ? "不在当前业务系统" : "未关联存储资产";

  function backupPlanSummaryHtml(item) {
    if (!item.database) return "";
    const link = backupLinks[item.resource_id], row = (label, value) => `<div><dt>${label}</dt><dd>${value}</dd></div>`;
    const host = link?.hostId ? resources.find(r => r.resource_id === link.hostId) : null;
    const storage = backupStorageFor(link);
    const summary = !item.system_resource_id ? "<p>资源接入后可配置备份。</p>"
      : backupLinksBusy && !link ? '<p role="status">正在读取备份配置…</p>'
      : link?.state === "unavailable" ? '<p>无法读取备份配置。</p>'
      : link?.state === "configured" ? `<dl>${row("执行方式", esc(link.method))}${row("执行位置", esc(host?.display_name || link.execution))}${row("备份存储", esc(storage?.display_name || backupStorageFallback(link)))}${row("写入目的地", `<code>${esc(link.destination || "尚未配置")}</code>`)}${row("备份状态", esc(link.status))}</dl>`
        : "<p>尚未配置备份。</p>";
    const config = detail?.status === "ENABLED" && link?.canEdit && link?.oracleSshAvailable
      ? '<div class="resource-tree-actions"><button id="configure-oracle-ssh-backup" type="button" class="secondary-button">配置 Oracle SSH 备份</button></div>' : "";
    return `<section class="resource-tree-section"><h3>数据保护</h3>${summary}${config}</section>`;
  }

  function renderComposition(preserveDrawer = false) {
    const visible = treeResources();
    if (!resourceDrawerOpen && !currentResource() && !selectionClearedByRemoval && !(backupOnly && backupLinksBusy)) {
      const preferred = visible.find(item => item.database) || visible[0];
      if (preferred) chooseResource(preferred); else activeResourceId = "";
    }
    const groupHtml = deploymentLayers.map(([key, title]) => {
      const members = visible.filter(row => deployment.deploymentTier(row) === key);
      return members.length ? `<ul class="resource-tree-group" aria-labelledby="tree-layer-${esc(key)}"><li><h3 id="tree-layer-${esc(key)}">${esc(title)}</h3></li>${members.map(row => `<li><button type="button" class="resource-tree-item" data-resource="${esc(row.draft_resource_id)}" aria-pressed="${row.draft_resource_id === activeResourceId}"><strong>${esc(row.display_name || "未命名资源")}</strong><small>${esc(typeName(row.resource_type_key))}</small></button></li>`).join("")}</ul>` : "";
    }).join("");
    const add = isPublishedView() ? "" : `<div class="resource-tree-add"><button data-open-resource-catalog class="secondary-button" type="button" aria-label="＋ 添加资源">＋ 添加资源</button></div>`;
    const incomplete = backupOnly && Object.values(backupLinks).some(link => link.state === "unavailable" || link.hostLookupFailed);
    const feedback = backupOnly && backupLinksBusy ? '<p role="status" class="resource-tree-note">正在读取备份链路…</p>' : !visible.length ? `<p class="resource-tree-note">${backupOnly && !resourceQuery ? "没有可显示的备份链路" : "没有匹配的资源"}</p>` : "";
    const body = deploymentBoardHtml();
    const oldTree = panel.querySelector(".resource-tree"), scroll = oldTree?.scrollTop || 0;
    const oldGraph = panel.querySelector(".deployment-workspace"), left = oldGraph?.querySelector(".deployment-scroll")?.scrollLeft || 0;
    const graphTop = oldGraph?.scrollTop || 0, relationsOpen = oldGraph?.querySelector(".deployment-relations")?.open;
    const focus = panel.contains(document.activeElement) ? document.activeElement : null;
    const caret = focus?.id === "resource-tree-search" ? focus.selectionStart : null;
    panel.innerHTML = `<section class="composition-layout"><aside class="layer-nav resource-tree" aria-label="系统资源"><header><h2>系统资源</h2><div class="resource-tree-switch" role="group" aria-label="资源筛选"><button type="button" class="workspace-filter-button" data-purpose="all" aria-pressed="${!backupOnly}">全部资源</button><button type="button" class="workspace-filter-button" data-purpose="backup" aria-pressed="${backupOnly}">仅备份链路</button></div><input id="resource-tree-search" type="search" aria-label="搜索资源" placeholder="搜索名称或类型" value="${esc(resourceQuery)}"></header>${feedback}${groupHtml}${incomplete ? '<p class="resource-tree-note">部分备份链路无法读取。<button type="button" class="secondary-button" data-backup-retry>重试</button></p>' : ""}${add}</aside>${body}</section>`;
    panel.querySelector(".resource-tree").scrollTop = scroll;
    panel.querySelector(".deployment-workspace").scrollTop = graphTop;
    const graphScroll = panel.querySelector(".deployment-scroll");
    if (graphScroll) graphScroll.scrollLeft = left;
    const relationList = panel.querySelector(".deployment-relations");
    if (relationList && relationsOpen) relationList.open = true;
    if (focus?.id === "resource-tree-search") {
      const input = panel.querySelector("#resource-tree-search");
      input.focus({preventScroll:true});
      if (caret !== null) input.setSelectionRange(caret,caret);
    } else if (focus?.dataset.resource) {
      [...panel.querySelectorAll("[data-resource]")].find(button => button.dataset.resource === focus.dataset.resource)?.focus({preventScroll:true});
    } else if (focus?.dataset.purpose) {
      panel.querySelector(`[data-purpose="${focus.dataset.purpose}"]`)?.focus({preventScroll:true});
    }
    bindComposition();
    if (!preserveDrawer) { renderResourceDrawer(); bindResourceDrawer(); }
  }

  function monitoringSourceType(item) { return sources.find(source => source.source_id === item.hardware?.source_id)?.source_type; }
  function containerPickerResults(item, model) {
    if (!model.groups.length) return '<p role="status">没有匹配的容器。<button type="button" class="secondary-button" data-clear-container-filter>清除筛选</button></p>';
    return model.groups.map(group => `<details data-container-group="${esc(group.key)}" ${group.open ? "open" : ""}>
      <summary>${esc(group.title)} <span>${group.rows.length}</span></summary>
      ${group.rows.map(row => `<label class="container-picker-row">
        <input type="radio" name="container-monitor-candidate" value="${esc(row.candidate.candidate_ref)}"
          ${row.candidate.candidate_ref === item.hardware.candidate_ref ? "checked" : ""} ${item.hardware.discovering ? "disabled" : ""}>
        <span><strong>${esc(row.name)}</strong>${row.engine || row.image ? `<small>${esc([row.engine, row.image].filter(Boolean).join(" · "))}</small>` : ""}
        ${row.host || row.shortId ? `<small>${esc([row.host, row.shortId].filter(Boolean).join(" · "))}</small>` : ""}
        ${row.recommended ? "<small>推荐：同宿主机，数据库类型匹配</small>" : ""}</span></label>`).join("")}</details>`).join("");
  }
  function containerPickerSelection(model) {
    return model.selected ? `已选：<strong>${esc(model.selected.name)}</strong>${model.selected.host ? `<span> · ${esc(model.selected.host)}</span>` : ""}` : "";
  }
  function containerPickerHtml(item) {
    const state = item.hardware, filter = state.container_filter;
    if (!state.candidates.length) return "";
    const model = hardware.containerPicker(item, resources, relations);
    const hostOptions = [["", "所有宿主机"], ...(model.hasPreferred ? [["auto", "拓扑宿主机 · " + model.carrierName]] : []), ...model.hostOptions];
    return `<div class="container-picker" role="group" aria-label="容器候选" aria-busy="${state.discovering}">
      <p class="container-picker-selected" ${model.selected ? "" : "hidden"}>${containerPickerSelection(model)}</p>
      <div class="container-picker-fields"><label><span>搜索容器</span><input id="container-candidate-search" type="search" aria-label="搜索容器" value="${esc(filter.query)}" placeholder="${monitoringSourceType(item) === "ZABBIX" ? "名称或宿主机" : "名称、镜像或短 ID"}"></label>
      ${model.hostOptions.length ? `<label><span>候选宿主机</span><select id="container-candidate-host" aria-label="候选宿主机">${hostOptions.map(([value, name]) => `<option value="${esc(value)}" ${value === model.scope ? "selected" : ""}>${esc(name)}</option>`).join("")}</select></label>` : ""}</div>
      ${model.canFilterDatabase ? `<div class="container-picker-filters" role="group" aria-label="容器类型筛选">
        <button type="button" class="workspace-filter-button" data-container-filter="all" aria-pressed="${!filter.databaseOnly}">全部容器</button>
        <button type="button" class="workspace-filter-button" data-container-filter="db" aria-pressed="${filter.databaseOnly}">仅看数据库候选</button></div>` : ""}
      <div class="container-picker-results">${containerPickerResults(item, model)}</div></div>`;
  }
  function bindContainerPicker(drawer, item) {
    const picker = drawer.querySelector(".container-picker");
    if (!picker) return;
    const filter = item.hardware.container_filter, results = picker.querySelector(".container-picker-results");
    const search = picker.querySelector("#container-candidate-search"), host = picker.querySelector("#container-candidate-host");
    const refresh = () => {
      const model = hardware.containerPicker(item, resources, relations);
      results.innerHTML = containerPickerResults(item, model);
      if (host) host.value = model.scope;
      picker.querySelectorAll("[data-container-filter]").forEach(button => button.setAttribute("aria-pressed", String((button.dataset.containerFilter === "db") === filter.databaseOnly)));
    };
    search.oninput = () => { filter.query = search.value; refresh(); };
    if (host) host.onchange = () => { filter.host = host.value; refresh(); };
    picker.onclick = ({ target }) => {
      const filterButton = target.closest("[data-container-filter]");
      if (filterButton) { filter.databaseOnly = filterButton.dataset.containerFilter === "db"; refresh(); }
      if (target.closest("[data-clear-container-filter]")) {
        Object.assign(filter, { query: "", host: "", databaseOnly: false });
        search.value = ""; refresh(); search.focus();
      }
    };
    results.onchange = ({ target }) => {
      if (target.name !== "container-monitor-candidate") return;
      const candidate = item.hardware.candidates.find(row => row.candidate_ref === target.value);
      if (!candidate) return;
      item.hardware.candidate_ref = candidate.candidate_ref;
      item.hardware.locator_key = candidate.locator_key;
      const selected = picker.querySelector(".container-picker-selected");
      selected.innerHTML = containerPickerSelection(hardware.containerPicker(item, resources, relations));
      selected.hidden = false;
      mark();
    };
  }
  function hardwareEditorHtml(item) {
    item.hardware ||= hardware.draft();
    item.attributes ||= {};
    const state = item.hardware, readonly = isPublishedView(), selected = new Set(hardware.linked(item, relations));
    const fields = [["address", "管理地址"], ["platform_name", "操作系统 / 平台"], ["platform_version", "平台版本"], ["manufacturer", "厂商"], ["model", "型号"], ["serial_number", "序列号"]];
    if (hardware.sshHostTypes.has(item.resource_type_key)) {
      fields.push(["ssh_address", "SSH 地址"], ["ssh_port", "SSH 端口"]);
    }
    const exadata = item.resource_type_key === "EXADATA";
    const service = hardware.serviceTypes.has(item.resource_type_key);
    const container = item.resource_type_key === "CONTAINER", sourceType = monitoringSourceType(item);
    const docker = container && sourceType !== "OEM";
    const monitored = service || exadata || hardware.hostTypes.has(item.resource_type_key);
    return `<header class="admin-drawer-header"><div><p class="eyebrow">${esc(typeName(item.resource_type_key))}</p><h2>${esc(item.display_name || "配置硬件资源")}</h2><p>${service ? "服务资源的权限跟随业务系统；来源与指标映射独立保存。" : "资源权限跟随业务系统；监控绑定独立保存。"}</p></div><button id="close-resource-drawer" class="icon-button" type="button" aria-label="关闭资源配置">×</button></header><div class="admin-drawer-body resource-drawer-body"><fieldset class="hardware-resource-editor" ${readonly ? "disabled" : ""}>${["CONTAINER","VIRTUAL_MACHINE","APPLICATION_SERVICE"].includes(item.resource_type_key) ? wiring(item) : ""}<div class="editor-grid"><label><span>资源名称</span><input data-hardware-field="display_name" value="${esc(item.display_name)}"></label><label><span>技术责任组</span><select data-hardware-field="owner_group_id">${groupOptions(item.owner_group_id, "请选择")}</select></label><label><span>位置</span><input data-hardware-field="location_name" value="${esc(item.location_name)}"></label>${fields.map(([key, label]) => `<label><span>${label}</span><input data-hardware-attribute="${key}" ${item.resource_id && key.startsWith("ssh_") ? "disabled" : ""} value="${esc(item.attributes[key] || "")}"></label>`).join("")}</div>${monitored ? `<section><h3>${service ? "ASM / RAC / Listener 服务监控绑定" : exadata ? "Exadata OEM 整机与成员确认" : container ? "容器监控绑定" : "主机监控绑定"}</h3><p>${service ? "明确绑定 OEM、Prometheus 或 Zabbix 服务身份；指标缺失不跨来源补数。" : exadata ? "OEM 整机独立绑定；请确认成员并显式关联数据库，不根据名称推断。" : container ? "选择容器的独立监控目标，不沿用宿主机监控。没有容器级采集时可暂不配置。" : "Prometheus / OEM 主机独立绑定；明确关联数据库，不根据名称推断承载关系。"}</p><label>监控源<select id="hardware-source"><option value="">暂不配置</option>${sources.filter(row => exadata ? row.source_type === "OEM" : (service || container ? ["PROMETHEUS", "OEM", "ZABBIX"] : ["PROMETHEUS", "OEM"]).includes(row.source_type)).map(row => `<option value="${esc(row.source_id)}" ${row.source_id === state.source_id ? "selected" : ""}>${esc(row.display_name)}</option>`).join("")}</select></label><button ${service ? "hidden" : ""} id="hardware-discover" class="secondary-button" type="button" ${!state.source_id || state.discovering ? "disabled" : ""}>${state.discovering ? "正在发现…" : exadata ? "发现 Exadata 整机" : docker ? "发现容器" : "发现主机"}</button>${docker ? containerPickerHtml(item) : `<label ${service ? "hidden" : ""}>${exadata ? "Exadata 整机（oracle_dbmachine）" : "主机候选"}<select id="hardware-candidate"><option value="">请选择</option>${state.candidates.map(row => `<option value="${esc(row.candidate_ref)}" ${row.candidate_ref === state.candidate_ref ? "selected" : ""}>${esc(row.display_name || row.locator_key)}</option>`).join("")}</select></label>`}${docker && state.discovered && !state.candidates.length ? `<p role="status">${sourceType === "ZABBIX" ? "未发现容器。请在 Zabbix 确认 Agent 2 Docker 模板已发现容器并生成可用监控项。" : "未发现容器。请确认 Prometheus 已采集 cAdvisor 的容器指标。"}</p>` : ""}${service ? `<label>服务绑定配置（JSON）<textarea id="service-source-binding" rows="14" spellcheck="false">${esc(state.source_binding_text)}</textarea></label><p>填写 source_locator_key、source_locator.resource_scope 和 mapping_overrides.oracle_service_metrics。OEM 需 target_id / target_type；Prometheus 使用精确 labels；Zabbix 使用 host。不接受查询语言或脚本。</p>` : ""}${exadata ? `<label>可选：OEM 子组件清单（JSON 数组）<textarea id="exadata-component-manifest" rows="7" spellcheck="false">${esc(state.component_manifest_text)}</textarea></label><p>每项包含 target_id、target_type、display_name、parent_target_id、evidence_ref。先选择整机，再重新发现复核。归属由管理员确认，OEM 接口仅复核身份。</p><p>保存即确认以下 OEM 成员；成员变化后须重新发现。不是按名称推测。</p><ul>${(state.candidates.find(row => row.candidate_ref === state.candidate_ref)?.members || []).map(row => `<li>${esc(row.target_type)} · ${esc(row.display_name)}</li>`).join("")}</ul>` : ""}</section>` : "<p>本阶段只登记此资源的属性与拓扑关系。</p>"}${service || exadata ? `<section><h3>${service ? "依赖此服务的数据库 / 容器" : monitored ? "运行于此资源的数据库 / 容器" : "使用此设备的数据库"}</h3><p>勾选后建立明确的拓扑关系，不根据 IP 或名称猜测。</p>${hardware.workloads(item, resources).map(row => `<label><input type="checkbox" data-hardware-workload="${esc(row.draft_resource_id)}" ${selected.has(row.draft_resource_id) ? "checked" : ""}> ${esc(row.display_name || "未命名资源")}</label>`).join("") || "<p>暂无可关联资源，可先添加数据库或容器。</p>"}</section>` : ""}</fieldset></div><footer class="admin-drawer-footer"><span id="hardware-error"></span>${readonly ? "" : '<button id="hardware-remove" class="danger-button" type="button">移除资源</button>'}<button id="finish-resource-drawer" class="primary-button" type="button">完成</button></footer>`;
  }

  function bindHardwareEditor(item) {
    if (isPublishedView()) return;
    const drawer = document.getElementById("business-resource-drawer");
    drawer.querySelectorAll("[data-hardware-field]").forEach(input => input.oninput = () => { item[input.dataset.hardwareField] = input.value; mark(); });
    drawer.querySelectorAll("[data-hardware-attribute]").forEach(input => input.oninput = () => { item.attributes[input.dataset.hardwareAttribute] = input.value; mark(); });
    drawer.querySelectorAll("[data-hardware-workload]").forEach(input => input.onchange = () => {
      const ids = [...drawer.querySelectorAll("[data-hardware-workload]:checked")].map(node => node.dataset.hardwareWorkload);
      relations = hardware.setLinked(item, ids, resources, relations, uuid7); mark();
    });
    const serviceBinding = document.getElementById("service-source-binding");
    if (serviceBinding) serviceBinding.oninput = () => { item.hardware.source_binding_text = serviceBinding.value; mark(); };
    const manifest = document.getElementById("exadata-component-manifest");
    if (manifest) manifest.oninput = () => { item.hardware.component_manifest_text = manifest.value; mark(); };
    const source = document.getElementById("hardware-source");
    if (source) source.onchange = () => { Object.assign(item.hardware, { component_manifest_text: "[]", confirmed_manifest: [], source_id: source.value, candidate_ref: "", locator_key: "", candidates: [], container_filter: { query: "", host: "auto", databaseOnly: false }, revision: item.hardware.revision + 1, discovering: false, discovered: false }); mark(); renderComposition(); };
    bindContainerPicker(drawer, item);
    const candidate = document.getElementById("hardware-candidate");
    if (candidate) candidate.onchange = () => { item.hardware.candidate_ref = candidate.value; item.hardware.locator_key = item.hardware.candidates.find(row => row.candidate_ref === candidate.value)?.locator_key || ""; mark(); if (item.resource_type_key === "EXADATA") renderComposition(); };
    const discover = document.getElementById("hardware-discover");
    if (discover) discover.onclick = async () => {
      const operation = hardware.discover(item, request, { sourceType: monitoringSourceType(item) }); renderComposition();
      try { await operation; mark(); } catch (error) { shell.toast(error.message || (item.resource_type_key === "CONTAINER" ? "容器监控发现失败" : "主机发现失败")); }
      if (currentResource() === item) renderComposition();
    };
    document.getElementById("hardware-remove").onclick = () => removeResource(item);
    document.getElementById("finish-resource-drawer").onclick = () => {
      const message = hardware.error(item);
      if (message) { document.getElementById("hardware-error").textContent = message; return; }
      if (item.resource_type_key === "CONTAINER" && !deployment.carrierHost(item, resources, relations)) { document.getElementById("hardware-error").textContent = "请选择容器所在的主机。"; return; }
      item.saved = true; closeResourceDrawer(true);
    };
  }

  function renderResourceDrawer() {
    const drawer = document.getElementById("business-resource-drawer");
    if (!resourceDrawerOpen) {
      if (drawer.open) drawer.close();
      drawer.innerHTML = "";
      return;
    }
    drawer.innerHTML = resourceDrawerMode === "CATALOG" ? catalogHtml()
      : resourceDrawerMode === "RELATION" ? relationDrawerHtml(currentRelation())
      : resourceDrawerMode === "DETAILS" ? resourceDetailsHtml(currentResource())
      : isPublishedView() ? readonlyResourceHtml(currentResource()) : resourceEditorHtml(currentResource());
    const drawerBody = drawer.querySelector(".admin-drawer-body");
    if (drawerBody) drawerBody.scrollTop = 0;
    if (!drawer.open) {
      drawer.showModal();
      drawer.querySelector(".resource-picker input:checked")?.focus({preventScroll:true});
    }
  }

  function bindComposition() {
    panel.onclick = event => {
      const filter = event.target.closest("[data-purpose],[data-graph-filter]");
      if (filter?.dataset.purpose) { backupOnly = filter.dataset.purpose === "backup"; renderComposition(true); return; }
      if (filter?.dataset.graphFilter) { graphFilter = filter.dataset.graphFilter; renderComposition(true); panel.querySelector(`[data-graph-filter="${graphFilter}"]`)?.focus(); return; }
      const resourceId = event.target.closest("[data-resource],[data-deployment-resource]");
      const item = resources.find(row => row.draft_resource_id === (resourceId?.dataset.resource || resourceId?.dataset.deploymentResource));
      if (item) { openResourceDetails(item); return; }
      const relation = event.target.closest("[data-deployment-relation]");
      if (relation) { openRelation(relation.dataset.deploymentRelation); return; }
      if (event.target.closest("[data-backup-retry]")) { if (!backupLinksBusy) { void refreshBackupLinks(); renderComposition(true); } return; }
      if (event.target.closest("[data-restore-relation]")) { restoreDismissedRelations(); renderComposition(true); return; }
      if (event.target.closest("[data-add-database-relation]")) { addRelation(); return; }
      if (event.target.closest("[data-open-resource-catalog]")) openResourceCatalog();
    };
    const search = panel.querySelector("#resource-tree-search");
    const applySearch = event => {
      if (event.isComposing) return;
      resourceQuery = event.target.value; renderComposition(true);
    };
    search.oninput = applySearch; search.oncompositionend = applySearch;
  }

  function bindDetails(drawer) {
    const item = currentResource();
    if (!item) return;
    drawer.querySelector("#edit-tree-resource").onclick = () => openResourceEditor(activeResourceId);
    const hostSsh = drawer.querySelector("#configure-host-ssh");
    if (hostSsh) hostSsh.onclick = () => {
      closeResourceDrawer();
      if (item.resource_id) void globalThis.KBotOpenHostSshConfig(item, request, ({endpoint, resource_row_version}) => {
        item.attributes = {...item.attributes, ssh_address:endpoint.ssh_host, ssh_port:endpoint.ssh_port};
        item.resource_row_version = resource_row_version;
        void refreshBackupLinks(); shell.toast("主机 SSH 配置已保存。");
      });
    };
    const sshConfig = drawer.querySelector("#configure-oracle-ssh-backup");
    if (sshConfig) sshConfig.onclick = () => {
      closeResourceDrawer();
      if (item.resource_id) void globalThis.KBotOpenOracleSshConfig(item, request, () => {
        void refreshBackupLinks(); shell.toast("SSH 备份配置已保存。可前往数据保护安排周期并预检。");
      });
    };
  }

  function bindRelation(drawer) {
    const relation = currentRelation();
    if (!relation || isPublishedView()) return;
    if (isManagedRacRelation(relation)) {
      drawer.querySelector("#rac-cluster-name").oninput = event => renameRacCluster(relation, event.target.value);
      drawer.querySelector("#rac-cluster-role").onchange = event => changeRacRole(relation, event.target.value);
      drawer.querySelector("#add-rac-node").onclick = () => { addRacNode(relation); renderComposition(); };
      drawer.querySelector("#remove-rac-cluster").onclick = () => void removeRacCluster(relation);
      return;
    }
    const remove = drawer.querySelector("#remove-relation");
    if (remove) remove.onclick = () => { removeRelation(relation); closeResourceDrawer(); };
    const restore = drawer.querySelector("#restore-inferred-relation");
    if (restore) restore.onclick = () => { restoreInferredRelation(relation); renderComposition(); };
    const confirm = drawer.querySelector("#confirm-deployment-relation");
    if (confirm) confirm.onclick = () => { relation.confirmation_status = "CONFIRMED"; mark(); closeResourceDrawer(); };
    drawer.querySelectorAll("[data-relation-endpoint]").forEach(select => { select.onchange = event => { changeRelationEndpoint(relation, select.dataset.relationEndpoint, event); renderComposition(); }; });
    const type = drawer.querySelector("#relation-type");
    if (type) type.onchange = event => { changeRelationType(relation, event); renderComposition(); };
  }

  function bindResourceDrawer() {
    if (!resourceDrawerOpen) return;
    const drawer = document.getElementById("business-resource-drawer");
    drawer.onclose = () => { if (!drawer.open) closeResourceDrawer(); };
    drawer.oncancel = event => { event.preventDefault();closeResourceDrawer(); };
    const close = document.getElementById("close-resource-drawer");
    if (close) close.onclick = () => closeResourceDrawer();
    const cancel = document.getElementById("cancel-resource-drawer");
    if (cancel) cancel.onclick = () => closeResourceDrawer();
    const finish = document.getElementById("finish-resource-drawer");
    if (finish) finish.onclick = () => {
      const item = currentResource();
      if (!isPublishedView() && item?.database && !item.display_name.trim() && !item.rac_cluster_name?.trim()) { shell.toast("请填写数据库名称。"); return; }
      closeResourceDrawer(true);
    };
    const confirmAdd = document.getElementById("confirm-add-resource");
    if (confirmAdd) {
      drawer.querySelector(".resource-picker").onchange = ({target}) => {
        if (!(target instanceof HTMLInputElement) || !target.checked || !catalogTypes.includes(target.value)) return;
        catalogType = target.value;
        const label = typeName(catalogType);
        drawer.querySelector(".resource-picker-selection strong").textContent = label;
        confirmAdd.textContent = "配置" + label;
      };
      confirmAdd.onclick = () => beginAdd(catalogType);
    }
    if (resourceDrawerMode === "DETAILS") { bindDetails(drawer); return; }
    if (resourceDrawerMode === "RELATION") { bindRelation(drawer); return; }
    const item = currentResource();
    if (resourceDrawerMode !== "EDITOR" || !item) return;
    bindWiring(drawer);
    const dbPeer = drawer.querySelector("#deployment-db-peer");
    if (dbPeer) dbPeer.onchange = () => chooseDatabasePeer(item, dbPeer);
    drawer.querySelectorAll("[data-deployment-mysql-member]").forEach(input => input.onchange = () => {
      const ids = [...drawer.querySelectorAll("[data-deployment-mysql-member]:checked")].map(el => el.dataset.deploymentMysqlMember);
      relations = deployment.setMysqlGroup(item, ids, resources, relations, uuid7);
      syncInferredDatabaseRelations(); mark(); renderComposition(true);
    });
    if (!item.database) { bindHardwareEditor(item); return; }
    if (snapshotState?.draft && !isPublishedView()) drawer.querySelectorAll("[data-snapshot-field]").forEach((input) => input.addEventListener(input.type === "checkbox" ? "change" : "input", () => {
      snapshotState.draft[input.dataset.snapshotField] = input.type === "checkbox" ? input.checked : input.value === "" ? "" : Number(input.value);
      stageSnapshotPolicy();
      document.getElementById("snapshot-dirty").hidden = !(item.workload_snapshot || item.database?.workload_snapshot_policy);
    }));
    const snapshotRefresh = document.getElementById("snapshot-refresh");
    if (snapshotRefresh) snapshotRefresh.onclick = () => void snapshotOperation();
    const snapshotStatusRefresh = document.getElementById("snapshot-status-refresh");
    if (snapshotStatusRefresh) snapshotStatusRefresh.onclick = () => void loadSnapshotPolicy();
    const snapshotReload = document.getElementById("snapshot-reload");
    if (snapshotReload) snapshotReload.onclick = () => void loadSnapshotPolicy();
    const rediscover = document.getElementById("rediscover-databases");
    if (rediscover) rediscover.onclick = () => void discover(item);
    const editor = document.getElementById("resource-editor");
    if (!editor) return;
    editor.querySelectorAll("[name]").forEach((input) => input.addEventListener(input.tagName === "SELECT" ? "change" : "input", () => updateResourceField(item, input)));
    document.getElementById("remove-resource").onclick = () => removeResource(item);
    editor.onsubmit = (event) => { event.preventDefault(); void validateResource(item); };
  }

  function updateResourceField(item, input) {
    const name = input.name;
    if (name === "editing_binding_id") { selectMonitoringBinding(item, input.value); mark(); renderComposition(); return; }
    connectionTestStates.delete(item.draft_resource_id);
    if (["resource_name", "owner_group_id", "location_name"].includes(name)) {
      const key = { resource_name: "display_name" }[name] || name;
      item[key] = input.value;
      if (name === "resource_name" && !item.system_resource_id) item.saved = false;
      mark();
      return;
    }
    if (!item.database) return;
    const key = name === "db_environment" ? "environment" : name;
    item.database[key] = name === "tls_enabled" ? input.value === "true" : ["port", "rac_node_number"].includes(name) ? Number(input.value) : input.value;
    if (name === "db_type") {
      item.database.discovery_revision += 1;
      Object.assign(item.database, { candidate_ref: "", candidate_locator_key: "", candidates: [], discovering: false });
      if (item.database.db_type !== "MYSQL") {
        const group = deployment.mysqlGroup(item, relations);
        if (group) {
          const remaining = group.participants.filter(p => p.draft_resource_id !== item.draft_resource_id);
          if (remaining.length > 1) group.participants = remaining;
          else relations = relations.filter(row => row !== group);
        }
      }
      item.database.version_code = versions[item.database.db_type][0];
      item.database.port = item.database.db_type === "ORACLE" ? 1521 : item.database.db_type === "MYSQL" ? 3306 : 5432;
      if (item.database.db_type !== "ORACLE") {
        item.database.deployment_type = "SINGLE_INSTANCE";
        item.database.rac_node_number = null;
      }
      item.database.tls_enabled = item.database.db_type !== "ORACLE";
      syncInferredDatabaseRelations();
      item.saved = false; mark(); renderComposition();
      if (item.database.source_id && usesDiscovery(item)) void discover(item);
      return;
    }
    if (name === "deployment_type") {
      if (item.database.deployment_type === "RAC") ensureRacGroup(item);
      else if (item.rac_group_id) item.database.deployment_type = "RAC";
      else item.database.rac_node_number = null;
      syncInferredDatabaseRelations();
      item.saved = Boolean(item.system_resource_id); mark(); renderComposition(); return;
    }
    if (name === "source_id") {
      item.database.discovery_revision += 1;
      Object.assign(item.database, { locator_key: "", candidate_ref: "", candidate_locator_key: "", candidates: [], discovering: false });
      item.saved = Boolean(item.system_resource_id);
      mark(); renderComposition();
      if (item.database.source_id && usesDiscovery(item)) void discover(item);
      return;
    }
    if (name === "candidate_ref") {
      item.database.candidate_locator_key = item.database.candidates.find((row) => row.candidate_ref === input.value)?.locator_key || "";
    }
    if (name === "db_role") { syncInferredDatabaseRelations(); mark(); renderComposition(); return; }
    if (name === "tls_enabled" || name === "oracle_scope") { item.saved = false; mark(); renderComposition(); return; }
    item.saved = Boolean(item.system_resource_id);
    if (["host", "port", "database", "oracle_pdb_name", "username", "password", "locator_key", "candidate_ref", "tls_profile_ref"].includes(name)) item.saved = false;
    mark();
  }

  function selectedDiscoveryLocators(database) {
    const candidate = database.candidates.find((row) => row.candidate_ref === database.candidate_ref);
    return {
      candidate: database.candidate_locator_key || candidate?.locator_key || "",
    };
  }

  function applyDiscoveryResult(items, found, selections, requireSelections = false) {
    const candidates = (found.items || []).map((row) => ({
      ...row,
      display_name: `${row.display_name}${row.mapping_status === "MAPPED" ? "（已配置，可复用）" : ""}`,
    }));
    items.forEach((member) => {
      if (!member.database) return;
      const selected = selections.get(member.draft_resource_id) || { candidate: "" };
      const candidate = candidates.find((row) => row.locator_key === selected.candidate);
      if (requireSelections && !selected.candidate) throw new Error(`${member.display_name}：草稿缺少数据库监控 Target 的稳定定位信息，请重新选择监控 Target。`);
      if (requireSelections && selected.candidate && !candidate) throw new Error(`${member.display_name}：原数据库监控 Target 已不存在，请重新选择。`);
      Object.assign(member.database, {
        candidates: [...candidates],
        candidate_ref: candidate?.candidate_ref || "",
        candidate_locator_key: candidate?.locator_key || "",
      });
    });
    return { candidates };
  }

  async function loadDiscoveryCandidates(sourceId, dbType) {
    const items = [], hosts = new Map(), cursors = new Set(), locators = new Set();
    let cursor = null;
    for (let page = 0; page < 20; page += 1) {
      const found = await request('/diagnostic-sources/' + encodeURIComponent(sourceId) + '/instance-discoveries', {
        method: "POST", body: JSON.stringify({ db_types: [dbType], page_size: 100, ...(cursor ? { cursor } : {}) }),
      });
      for (const candidate of found.items || []) {
        if (locators.has(candidate.locator_key)) throw new Error("监控目录在分页期间变化，请重新发现数据库。");
        locators.add(candidate.locator_key); items.push(candidate);
      }
      for (const host of found.host_items || []) hosts.set(host.locator_key, host);
      if (!found.has_more) return { items, host_items: [...hosts.values()] };
      if (!found.next_cursor || cursors.has(found.next_cursor)) throw new Error("监控目录分页无效，请重新发现数据库。");
      cursor = found.next_cursor; cursors.add(cursor);
    }
    throw new Error("监控数据库目录超过本次读取上限，请缩小监控账号可见范围后重试。");
  }

  async function discover(item, options = {}) {
    if (!item.database?.source_id) { shell.toast("请先选择监控源。"); return; }
    const members = [item];
    const selections = new Map(members.map((member) => [member.draft_resource_id, selectedDiscoveryLocators(member.database)]));
    const sourceId = item.database.source_id;
    const dbType = item.database.db_type;
    const revision = ++item.database.discovery_revision;
    members.forEach((member) => { if (member.database) member.database.discovering = true; });
    renderComposition();
    try {
      const found = await loadDiscoveryCandidates(sourceId, dbType);
      if (revision !== item.database.discovery_revision || sourceId !== item.database.source_id || dbType !== item.database.db_type) return;
      const { candidates, hostCandidates } = applyDiscoveryResult(members, found, selections, Boolean(options.requireSelections));
      if (!options.quiet) shell.toast(`发现 ${candidates.length} 个数据库候选、${hostCandidates.length} 个主机候选。`);
    } catch (error) {
      if (options.requireSelections) throw error;
      shell.toast(error.message);
    } finally {
      if (revision === item.database.discovery_revision) {
        members.forEach((member) => { if (member.database) member.database.discovering = false; });
        renderComposition();
      }
    }
  }

  async function refreshDiscoveryReferences() {
    await Promise.all(resources.filter(item => !item.database && item.hardware?.source_id && (item.mode === "NEW" || hardware.changed(item))).map(async item => {
      await hardware.discover(item, request, { requireSelection: item.resource_type_key === "EXADATA", sourceType: monitoringSourceType(item) });
      if (!item.hardware.candidate_ref) throw new Error(`${item.display_name} 的${item.resource_type_key === "EXADATA" ? "Exadata 整机" : "主机"}候选已失效，请重新发现。`);
    }));
    const groups = new Map();
    resources.filter((item) => (item.mode === "NEW" || monitoringChanged(item)) && usesDiscovery(item)).forEach((item) => {
      const key = `${item.database.source_id}:${item.database.db_type}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(item);
    });
    await Promise.all([...groups.values()].map(async (items) => {
      const sample = items[0];
      const selections = new Map(items.map((item) => [item.draft_resource_id, selectedDiscoveryLocators(item.database)]));
      const found = await loadDiscoveryCandidates(sample.database.source_id, sample.database.db_type);
      applyDiscoveryResult(items, found, selections, true);
    }));
  }

  function targetPayload(item) {
    const database = item.database;
    const oracle = database.db_type === "ORACLE";
    return { display_name: item.display_name.trim(), db_type: database.db_type, version_code: database.version_code, environment: database.environment, deployment_type: database.deployment_type, rac_node_number: database.rac_node_number, db_role: database.db_role, importance_level: Number(system.importance_level), responsibility_group_id: item.owner_group_id, readonly_connection_enabled: true, controlled_change_enabled: false, endpoint: { host: database.host.trim(), port: Number(database.port), service: oracle ? database.database.trim() : null, database: oracle ? null : database.database.trim(), tls_enabled: oracle ? database.tls_enabled === true : (database.tls_enabled ?? true), tls_profile_ref: database.db_type === "POSTGRESQL" && database.tls_enabled ? database.tls_profile_ref?.trim() || null : null }, oracle_container_scope: oracle ? database.oracle_scope : null, oracle_pdb_name: oracle && database.oracle_scope === "PDB" ? database.oracle_pdb_name.trim() : null, diagnostic_credential: { username: database.username, password: database.password }, capabilities: {}, workload_snapshot_policy: createWorkloadPolicy(database.workload_snapshot_policy) };
  }
  function monitoringPayload(item) {
    const database = item.database;
    const source = sourceFor(item);
    if (usesDiscovery(item)) return { source_id: database.source_id, candidate_ref: database.candidate_ref };
    return { source_id: database.source_id, source_binding: { source_id: database.source_id, source_locator_key: database.locator_key.trim(), source_locator: source?.source_type === "LOKI" ? { labels: { target_key: database.locator_key.trim() } } : { target_key: database.locator_key.trim() } } };
  }


  function monitoringDraft(database) {
    const bindings = [...(database.monitoring_bindings || [])].sort((a, b) => (a.role === "PRIMARY" ? 0 : 1) - (b.role === "PRIMARY" ? 0 : 1) || a.priority - b.priority || a.binding_id.localeCompare(b.binding_id));
    const binding = bindings[0] || null;
    const reference = binding ? "saved:" + binding.binding_id : "";
    return { monitoring_bindings: bindings, original_binding: binding, source_id: binding?.source_id || "", locator_key: binding?.source_locator_key || "", candidate_locator_key: binding?.source_locator_key || "", candidate_ref: reference, candidates: binding ? [{ candidate_ref: reference, locator_key: binding.source_locator_key, display_name: monitoringTargetLabel(binding) }] : [] };
  }
  function selectMonitoringBinding(item, bindingId) {
    const database = item.database;
    const bindings = database.monitoring_bindings || [];
    const selected = bindings.find(binding => binding.binding_id === bindingId);
    Object.assign(database, monitoringDraft({ monitoring_bindings: selected ? [selected] : [] }), { monitoring_bindings: bindings });
    database.discovery_revision += 1;
  }
  function monitoringChanged(item) {
    if (!item.database || item.mode === "NEW") return false;
    const database = item.database, original = database.original_binding;
    const selected = selectedDiscoveryLocators(database);
    return database.source_id !== (original?.source_id || "") || (usesDiscovery(item) ? selected.candidate : database.locator_key) !== (original?.source_locator_key || "");
  }
  function existingDatabasePatch(item) {
    const database = item.database;
    const original = detail?.resources?.find(row => row.system_resource_id === item.system_resource_id)?.resource.database;
    const patch = { version_code: database.version_code, environment: database.environment, deployment_type: database.deployment_type, rac_node_number: database.rac_node_number, db_role: database.db_role };
    if (original?.endpoint) {
      const endpoint = { ...original.endpoint, host: database.host.trim(), port: Number(database.port), service: database.db_type === "ORACLE" ? database.database.trim() : null, database: database.db_type === "ORACLE" ? null : database.database.trim(), tls_enabled: database.db_type === "ORACLE" ? original.endpoint.tls_enabled : database.tls_enabled === true, tls_profile_ref: database.db_type === "POSTGRESQL" && database.tls_enabled ? database.tls_profile_ref?.trim() || null : null };
      if (JSON.stringify(endpoint) !== JSON.stringify(original.endpoint)) patch.endpoint = endpoint;
      const scope = database.db_type === "ORACLE" ? (database.oracle_scope === "CDB" ? "CDB_ROOT" : database.oracle_scope) : null;
      const pdbName = scope === "PDB" ? database.oracle_pdb_name.trim() : null;
      if (scope !== (original.oracle_container_scope || null)) patch.oracle_container_scope = scope;
      if (pdbName !== (original.oracle_pdb_name || null)) patch.oracle_pdb_name = pdbName;
      if (database.username !== (original.diagnostic_username || "")) patch.diagnostic_username = database.username;
    }
    if (database.password) patch.diagnostic_password = database.password;
    if (monitoringChanged(item)) patch.monitoring = { ...monitoringPayload(item), binding_id: database.original_binding?.binding_id || null, binding_row_version: database.original_binding?.row_version || null };
    if (item.workload_snapshot) patch.workload_snapshot_policy = createWorkloadPolicy(item.workload_snapshot.policy);
    const scoped = ["endpoint", "oracle_container_scope", "oracle_pdb_name", "diagnostic_username", "diagnostic_password", "monitoring", "workload_snapshot_policy"].some(key => key in patch);
    if (scoped) Object.assign(patch, { target_row_version: database.target_row_version || original?.target_row_version || item.workload_snapshot?.target_row_version, business_system_id: systemId, system_resource_id: item.system_resource_id });
    return patch;
  }
  function existingConfigurationError(item) {
    const database = item.database;
    if (!item.display_name.trim() || !item.owner_group_id) return item.display_name + "：请填写名称和技术责任组。";
    if (!database.host.trim() || !database.database.trim() || !Number.isInteger(Number(database.port)) || Number(database.port) < 1 || Number(database.port) > 65535) return item.display_name + "：请填写有效的连接地址、端口和数据库服务。";
    if (database.db_type === "ORACLE" && database.oracle_scope === "PDB" && !database.oracle_pdb_name.trim()) return item.display_name + "：请填写 PDB 名称。";
    if (monitoringChanged(item)) {
      if (!sourceFor(item)) return item.display_name + "：请选择可用监控源。";
      if (usesDiscovery(item) && !database.candidate_ref) return item.display_name + "：请选择数据库候选。";
      if (!usesDiscovery(item) && !database.locator_key.trim()) return item.display_name + "：请填写监控定位键。";
    }
    return "";
  }

  function resourceConfigurationError(item) {
    if (!item.database) return hardware.error(item);
    if (item.system_resource_id) return existingConfigurationError(item);
    const database = item.database;
    const label = item.display_name || "未命名数据库";
    if (!item.display_name.trim()) return `${label}：请填写数据库名称。`;
    if (!item.owner_group_id) return `${label}：请选择技术责任组。`;
    if (!database.host.trim()) return `${label}：请填写 Host。`;
    if (!database.database.trim()) return `${label}：请填写 ${database.db_type === "ORACLE" ? "Service Name" : "Database"}。`;
    if (!database.username) return `${label}：请填写诊断用户名。`;
    if (!database.password) return `${label}：请填写诊断密码。`;
    if (!sourceFor(item)) return `${label}：请选择监控源。`;
    if (database.db_type === "ORACLE" && database.oracle_scope === "PDB" && !database.oracle_pdb_name.trim()) return "PDB 接入必须填写 PDB 名称。";
    const number = database.rac_node_number;
    if (database.deployment_type === "RAC" && (!number || !Number.isInteger(number) || number < 1 || number > 1024)) return `${label}：请填写 1～1024 范围内的 RAC 节点编号。`;
    if (usesDiscovery(item) && !database.candidate_ref) return `${label}：未配置数据库监控 Target。`;
    if (!usesDiscovery(item) && !database.locator_key.trim()) return `${label}：未填写监控定位键。`;
    return null;
  }

  function racClusterError(members) {
    if (members.length < 2) return "Oracle RAC 至少需要两个节点。";
    if (members.every(member => member.system_resource_id)) return null;
    for (const [label, values] of [[
      "节点编号", members.map(member => member.database?.rac_node_number),
    ], ["Host", members.map(member => member.database?.host.trim())], ["Service Name", members.map(member => member.database?.database.trim())]]) {
      const configured = values.filter(Boolean);
      if (new Set(configured).size !== configured.length) return `RAC 各节点的${label}不能重复。`;
    }
    return null;
  }

  async function validateResource(item) {
    const configurationError = resourceConfigurationError(item);
    if (configurationError) {
      connectionTestStates.set(item.draft_resource_id, { status: "FAILED", message: configurationError });
      renderComposition();
      return;
    }
    const members = [item];
    connectionTestStates.set(item.draft_resource_id, { status: "CHECKING", message: "正在测试数据库连接…" });
    saving = true; renderComposition(); updateFooter();
    try {
      for (const member of members) {
        const target = targetPayload(member);
        const response = await request("/targets/test-connection", { method: "POST", body: JSON.stringify({ db_type: target.db_type, version_code: target.version_code, endpoint: target.endpoint, oracle_container_scope: target.oracle_container_scope, oracle_pdb_name: target.oracle_pdb_name, ...(member.system_resource_id && !member.database.password ? { saved_target_id: detail.resources.find(row => row.system_resource_id === member.system_resource_id).resource.database.target_id, ...(member.database.username ? { diagnostic_username: member.database.username } : {}) } : { diagnostic_credential: target.diagnostic_credential }) }) });
        if (!response.ok) {
          const messages = {
            TARGET_UNREACHABLE: "无法连接数据库，请检查地址、端口和 TLS 设置。",
            AUTH_FAILED: "数据库认证失败，请检查诊断用户名和密码。",
            TIMEOUT: "连接数据库超时，请检查网络和防火墙设置。",
          };
          throw new Error(`${member.display_name}：${messages[response.error_code] || response.error_code || "连接测试失败"}`);
        }
      }
      members.forEach((member) => { member.saved = true; });
      connectionTestStates.set(item.draft_resource_id, { status: "SUCCEEDED", message: "当前数据库连接测试通过；正式提交前不会创建资源。" });
      mark();
    } catch (error) {
      connectionTestStates.set(item.draft_resource_id, { status: "FAILED", message: error.message });
    }
    finally { saving = false; renderComposition(); updateFooter(); }
  }

  function addRelation() {
      const selectedUnit = databaseUnitForResource(activeResourceId);
      if (!selectedUnit) {
          shell.toast('请先在拓扑中选择一个数据库。');
          return;
      }
      const nativeRelationType = selectedUnit.db_type === 'ORACLE' ? 'DATA_GUARD' : selectedUnit.db_type === 'MYSQL' ? 'MYSQL_REPLICATION' : 'POSTGRES_STREAMING';
      const relationTypeCandidates = [nativeRelationType, ...databaseRelationTypes.map(item => item.value).filter(type => type !== nativeRelationType)];
      const candidates = databaseUnits().filter(unit => unit.unit_id !== selectedUnit.unit_id);
      const selectedIsTarget = selectedUnit.db_role === 'STANDBY';
      const preferredRole = selectedIsTarget ? 'PRIMARY' : 'STANDBY';
      const orderedCandidates = [...candidates].sort((left, right) => Number(right.db_role === preferredRole) - Number(left.db_role === preferredRole));
      const choices = relationTypeCandidates.flatMap(type => orderedCandidates.flatMap(counterpart => {
          const orientations = selectedIsTarget
              ? [{ source: counterpart, target: selectedUnit }, { source: selectedUnit, target: counterpart }]
              : [{ source: selectedUnit, target: counterpart }, { source: counterpart, target: selectedUnit }];
          const orientation = orientations.find(({ source, target }) => supportsRelationEndpoints(type, source, target));
          return orientation ? [{ type, ...orientation }] : [];
      }));
      if (!choices.length) {
          shell.toast('当前没有可与该数据库建立关系的兼容数据库。');
          return;
      }
      const choice = choices.find(({ type, source, target }) => !hasDatabaseRelation(type, source.unit_id, target.unit_id));
      if (!choice) {
          shell.toast('当前数据库与兼容数据库之间的关系均已存在，请直接选择关系进行修改。');
          return;
      }
      const relationType = choice.type;
      const sourceUnit = choice.source;
      const targetUnit = choice.target;
      const item = {
          draft_relation_id: uuid7(), origin: 'MANUAL', relation_type_key: relationType,
          display_name: generatedRelationName(relationType, sourceUnit, targetUnit), responsibility_group_id: '',
          participants: buildRelationParticipants(relationType, sourceUnit, targetUnit), attributes: relationDatabaseAttributes(sourceUnit, targetUnit),
      };
      relations.push(item);
      openRelation(item.draft_relation_id);
      mark();
  }
  function changeRelationType(item, event) {
      const select = event.target;
      const relationType = select.value;
      const sourceUnit = databaseUnit(relationSourceUnitId(item));
      const targetUnit = databaseUnit(relationTargetUnitId(item));
      if (!sourceUnit || !targetUnit || !supportsRelationEndpoints(relationType, sourceUnit, targetUnit)) {
          select.value = item.relation_type_key;
          return;
      }
      if (hasDatabaseRelation(relationType, sourceUnit.unit_id, targetUnit.unit_id, item)) {
          select.value = item.relation_type_key;
          shell.toast('相同源端、目标端和类型的关系已经存在。');
          return;
      }
      makeRelationManual(item);
      item.relation_type_key = relationType;
      item.participants = buildRelationParticipants(relationType, sourceUnit, targetUnit);
      item.display_name = generatedRelationName(relationType, sourceUnit, targetUnit);
      item.attributes = { ...item.attributes, ...relationDatabaseAttributes(sourceUnit, targetUnit) };
      mark();
  }
  function changeRelationEndpoint(item, endpoint, event) {
      const select = event.target;
      const previousUnitId = endpoint === 'source' ? relationSourceUnitId(item) : relationTargetUnitId(item);
      const nextUnit = databaseUnit(select.value);
      const sourceUnit = endpoint === 'source' ? nextUnit : databaseUnit(relationSourceUnitId(item));
      const targetUnit = endpoint === 'target' ? nextUnit : databaseUnit(relationTargetUnitId(item));
      if (!sourceUnit || !targetUnit) {
          select.value = previousUnitId;
          return;
      }
      if (sourceUnit.unit_id === targetUnit.unit_id) {
          select.value = previousUnitId;
          shell.toast('源数据库和目标数据库不能相同。');
          return;
      }
      if (hasDatabaseRelation(item.relation_type_key, sourceUnit.unit_id, targetUnit.unit_id, item)) {
          select.value = previousUnitId;
          shell.toast('相同源端、目标端和类型的关系已经存在。');
          return;
      }
      makeRelationManual(item);
      item.participants = buildRelationParticipants(item.relation_type_key, sourceUnit, targetUnit);
      item.display_name = generatedRelationName(item.relation_type_key, sourceUnit, targetUnit);
      item.attributes = { ...item.attributes, ...relationDatabaseAttributes(sourceUnit, targetUnit) };
      mark();
  }

  function relationEditorHtml(relation) {
    if (relation.relation_type_key === "MYSQL_GROUP_REPLICATION") return `<p>此关系只登记复制组成员，不表示主从方向。成员在 MySQL 资源的编辑抽屉中维护。</p><ul>${relation.participants.map(p => `<li>${esc(resources.find(row => row.draft_resource_id === p.draft_resource_id)?.display_name || "")}</li>`).join("")}</ul>`;
    if (!databaseRelationTypes.some(option => option.value === relation.relation_type_key) && !isManagedRelation(relation)) return `<p>承载、存储和依赖关系在相应资源的编辑抽屉中维护。</p><p>${relation.participants.map(p => esc(resources.find(r => r.draft_resource_id === p.draft_resource_id)?.display_name || "资源")).join(" → ")}</p>`;
    if (isManagedRelation(relation)) {
      const members = clusterMembers(relation);
      const settings = isPublishedView() ? `<dl class="relation-readonly-summary"><div><dt>RAC 名称</dt><dd>${esc(relation.display_name || "未命名 RAC")}</dd></div></dl>`
        : `<div class="editor-grid"><label class="span-6"><span>RAC 名称</span><input id="rac-cluster-name" value="${esc(relation.display_name)}"></label><label class="span-6"><span>集群角色</span><select id="rac-cluster-role">${selectOptions([["UNKNOWN","待识别"],["PRIMARY","主库"],["STANDBY","备库"]], members[0]?.database?.db_role)}</select></label></div>`;
      return `<p class="inferred-relation-note">RAC 至少保留两个节点。连接、监控和责任组请在各节点中单独配置。</p>${settings}<p>成员节点 · ${members.length} 个</p>
        <div class="rac-relation-members">${members.map(item => `<article><strong>${esc(item.display_name || "未命名节点")}</strong><span>${esc(item.database?.host || "Host 待填写")}</span></article>`).join("")}</div>
        ${isPublishedView() ? "" : '<button id="add-rac-node" class="secondary-button rac-add-node" type="button">＋ 增加 RAC 节点</button>'}`;
    }
    if (isPublishedView()) return `<p class="inferred-relation-note">当前业务系统正在运行，关系配置仅供查看。</p><dl class="relation-readonly-summary"><div><dt>关系类型</dt><dd>${esc(relationName(relation.relation_type_key))}</dd></div><div><dt>连接方向</dt><dd>${esc(relationEndpointSummary(relation))}</dd></div><div><dt>来源</dt><dd>${isInferredRelation(relation) ? "系统自动推导" : "人工配置"}</dd></div></dl>`;
    const sourceId = relationSourceUnitId(relation), targetId = relationTargetUnitId(relation);
    const options = endpoint => compatibleDatabaseUnits(relation.relation_type_key,endpoint).map(unit => `<option value="${esc(unit.unit_id)}"${unit.unit_id === (endpoint === "source" ? sourceId : targetId) ? " selected" : ""}${unit.unit_id === (endpoint === "source" ? targetId : sourceId) ? " disabled" : ""}>${esc(unit.display_name)} · ${esc(unit.db_type)}</option>`).join("");
    return `${isInferredRelation(relation) ? '<p class="inferred-relation-note">系统已根据数据库引擎和主备角色建议这条关系。若判断不准确，可直接调整；首次修改后将转为人工校正。</p>' : isInferenceOverride(relation) ? '<p class="inferred-relation-note relation-override-note"><span>此关系已由自动推导转为人工校正。</span><button id="restore-inferred-relation" class="secondary-button" type="button">恢复自动推导</button></p>' : ""}<div class="relation-sentence" aria-label="数据库关系编辑"><label><span>源数据库 / RAC</span><select data-relation-endpoint="source">${options("source")}</select></label><span>通过</span><label><span>关系类型</span><select id="relation-type">${relationTypeOptions(relation).map(option => `<option value="${esc(option.value)}"${option.value === relation.relation_type_key ? " selected" : ""}>${esc(option.label)}</option>`).join("")}</select></label><span>连接到</span><label><span>目标数据库 / RAC</span><select data-relation-endpoint="target">${options("target")}</select></label></div><p class="relation-editor-help">异构同步可选择 OGG、Debezium CDC、Flink CDC 或 DataX；选择 RAC 时会自动包含全部节点。</p>`;
  }
  function deploymentBoardHtml() {
    const topology = deployment.topologyHtml(deployment.topologyModel(resources, relations, backupLinks, graphFilter, activeResourceId, typeName, relationName), activeResourceId);
    const incomplete = Object.values(backupLinks).some(link => link.state === "unavailable" || link.hostLookupFailed);
    const feedback = graphFilter === "production" ? "" : backupLinksBusy ? '<p class="deployment-note" role="status">正在读取备份链路…</p>'
      : incomplete ? '<p class="deployment-note">部分备份链路无法读取。<button type="button" class="secondary-button" data-backup-retry>重试</button></p>' : "";
    return `<section class="deployment-workspace" aria-label="系统拓扑"><header class="deployment-toolbar">
      <div><h2>系统拓扑</h2><p>${resources.length} 项资源 · 点击节点查看或编辑</p></div>
      <div class="resource-tree-switch" role="group" aria-label="关系筛选">${graphFilters.map(([id,label]) => `<button type="button" class="workspace-filter-button" data-graph-filter="${id}" aria-pressed="${graphFilter === id}" ${id === "focus" && !currentResource() ? "disabled" : ""}>${label}</button>`).join("")}</div>
      ${isPublishedView() ? "" : '<button type="button" class="primary-button" data-open-resource-catalog>＋ 添加资源</button>'}
      ${!isPublishedView() && currentResource()?.database ? '<button type="button" class="secondary-button" data-add-database-relation>＋ 添加数据库关系</button>' : ""}
      ${!isPublishedView() && dismissedInferenceKeys.length ? '<button type="button" class="secondary-button" data-restore-relation>恢复自动识别</button>' : ""}</header>${feedback}${topology}</section>`;
  }
  function resourceDetailsHtml(item) {
    if (!item) return "";
    const ids = new Set([item.draft_resource_id]);
    const linked = relations.filter(relation => relation.participants.some(p => ids.has(p.draft_resource_id)));
    return `<header class="admin-drawer-header"><div><p class="eyebrow">${esc(typeName(item.resource_type_key))} · ${deployment.capability(item)}</p><h2>${esc(item.display_name || "未命名资源")}</h2></div><button id="close-resource-drawer" type="button" class="icon-button" aria-label="关闭节点详情">×</button></header>
      <div class="admin-drawer-body resource-drawer-body deployment-detail-body"><div class="resource-tree-detail"><section class="resource-tree-section"><h3>连接与监控</h3><dl>${item.database ? `<div><dt>数据库引擎</dt><dd>${esc(item.database.db_type)} ${esc(item.database.version_code)}</dd></div><div><dt>只读诊断</dt><dd>${esc(connectivityName(item.database.connectivity_status))}</dd></div>` : ""}<div><dt>监控映射</dt><dd>${item.database ? item.database.monitoring_ready ? "已就绪" : "未就绪" : deployment.capability(item) === "仅监控" ? "已配置" : "未配置"}</dd></div><div><dt>位置</dt><dd>${esc(item.location_name || "未填写")}</dd></div></dl></section>${!item.database && hardware.sshHostTypes.has(item.resource_type_key) ? `<section class="resource-tree-section"><h3>SSH（可选）</h3><p>Linux 主机可登记专用 SSH 身份，目前仅供 Oracle 备份使用。</p>${item.resource_id && dataProtectionAllowed ? '<button id="configure-host-ssh" type="button" class="secondary-button">配置 SSH</button>' : !item.resource_id ? "<p>保存主机资源后可配置 SSH。</p>" : ""}</section>` : ""}${backupPlanSummaryHtml(item)}</div>
      <section class="resource-relations"><header><strong>资源关系</strong></header>${linked.length ? '<ul class="resource-relation-list">' + linked.map(relation => `<li><strong>${esc(relationName(relation.relation_type_key))}${relation.confirmation_status === "SUGGESTED" ? " · 待核对" : ""}</strong><small>${relation.participants.map(p => esc(resources.find(row => row.draft_resource_id === p.draft_resource_id)?.display_name || "")).filter(Boolean).join(" → ")}</small></li>`).join("") + '</ul>' : '<p>尚未登记关系。</p>'}</section></div>
      <footer class="admin-drawer-footer deployment-drawer-footer"><div><button id="edit-tree-resource" type="button" class="primary-button">${isPublishedView() ? "查看配置" : "编辑资源"}</button></div></footer>`;
  }
  function relationDrawerHtml(relation) {
    if (!relation) return "";
    const cluster = isManagedRacRelation(relation);
    return `<header class="admin-drawer-header"><div><h2>${cluster ? "RAC 集群" : esc(relationName(relation.relation_type_key))}</h2><p>${cluster ? "集群名称、角色与成员" : relation.confirmation_status === "SUGGESTED" ? "待核对" : relation.origin === "DISCOVERY" ? "自动推导" : "登记关系"}</p></div><button id="close-resource-drawer" class="icon-button" type="button" aria-label="关闭关系详情">×</button></header>
      <div class="admin-drawer-body topology-properties-body">${relationEditorHtml(relation)}</div>
      <footer class="admin-drawer-footer deployment-drawer-footer">${!isPublishedView() && cluster ? '<button id="remove-rac-cluster" class="danger-button" type="button">移除整个集群</button>' : !isPublishedView() && databaseRelationTypes.some(option => option.value === relation.relation_type_key) ? '<button id="remove-relation" class="danger-button" type="button">删除关系</button>' : ""}${!isPublishedView() && !cluster && relation.confirmation_status === "SUGGESTED" && isInferredRelation(relation) ? '<button id="confirm-deployment-relation" class="primary-button" type="button">确认关系</button>' : ""}<button id="finish-resource-drawer" type="button" class="secondary-button">完成</button></footer>`;
  }

  function publicationErrors() {
    const errors = [];
    if (!system.display_name.trim()) errors.push("业务信息：请填写业务系统名称。");
    if (!system.responsibility_group_id) errors.push("业务信息：请选择业务责任组。");
    for (const [label, value, minimum] of [["RTO", system.rto_seconds, 1], ["RPO", system.rpo_seconds, 0]]) {
      if (value != null && value !== "" && (!Number.isInteger(value) || value < minimum || value > 31536000)) {
        errors.push(`业务信息：${label} 请输入 ${minimum}～31536000 范围内的整数秒。`);
      }
    }
    if (!resources.length) errors.push("系统构成：至少接入一个资源。");
    for (const resource of resources.filter(item => !item.system_resource_id && item.resource_type_key === "CONTAINER")) {
      if (!deployment.carrierHost(resource, resources, relations)) errors.push(`${resource.display_name || "容器"}：请选择宿主机。`);
    }
    resources.filter((item) => !item.system_resource_id).forEach((item) => {
      const error = resourceConfigurationError(item);
      if (error) errors.push(error);
    });
    for (const relation of relations.filter(item => item.relation_type_key === "ORACLE_RAC")) {
      const members = clusterMembers(relation);
      if (!members.length && relation.participants.length >= 2) continue;
      const error = racClusterError(members);
      if (error) errors.push(error);
    }
    resources.forEach((item) => {
      if (item.system_resource_id && item.database) { const error = existingConfigurationError(item); if (error) errors.push(error); }
      if (!item.system_resource_id && item.database && !validWorkloadPolicy(createWorkloadPolicy(item.database.workload_snapshot_policy))) {
        errors.push(`${item.display_name}：历史 SQL 采集策略无效，请检查间隔、保留天数和候选数量。`);
      }
      const staged = item.workload_snapshot;
      if (!staged) return;
      const original = detail?.resources?.find((row) => row.system_resource_id === item.system_resource_id)?.resource?.database;
      const valid = validWorkloadPolicy(createWorkloadPolicy(staged.policy));
      if (!valid || !original || original.target_id !== staged.target_id || !Number.isInteger(staged.target_row_version) || staged.target_row_version < 1) errors.push(`${item.display_name}：历史 SQL 采集策略无效，请检查间隔、保留天数、候选数量及 Target。`);
    });
    relations.forEach((relation) => {
      const name = relation.display_name || relationName(relation.relation_type_key);
      if (relation.participants.length < 2) errors.push(`${name}：至少需要两个参与资源。`);
      else if (new Set(relation.participants.map((item) => item.draft_resource_id)).size !== relation.participants.length) errors.push(`${name}：参与资源不能重复。`);
    });
    return [...new Set(errors)];
  }
  function systemPayload() { return { display_name: system.display_name.trim(), environment: system.environment, importance_level: Number(system.importance_level), responsibility_group_id: system.responsibility_group_id, description: system.description.trim() || null, rto_seconds: system.rto_seconds, rpo_seconds: system.rpo_seconds }; }
  function resourcePayload(item) {
    if (!item.database) return { draft_resource_id: item.draft_resource_id, mode: "NEW", resource_type_key: item.resource_type_key, display_name: item.display_name.trim(), identity_kind: "STABLE", owner_group_id: item.owner_group_id, architecture_layer_key: item.architecture_layer_key, responsibility_group_id: null, location_name: item.location_name.trim() || null, display_order: item.display_order, attributes: item.attributes || {}, monitoring: hardware.mapping(item) };
    return { draft_resource_id: item.draft_resource_id, mode: "NEW", resource_type_key: item.resource_type_key, display_name: item.display_name.trim(), identity_kind: "STABLE", owner_group_id: item.owner_group_id, architecture_layer_key: item.architecture_layer_key, responsibility_group_id: null, location_name: item.location_name.trim() || null, display_order: item.display_order, attributes: {}, database: { target: targetPayload(item), monitoring: monitoringPayload(item) } };
  }
  function relationPatchPayload(item, systemIdByDraft = null) {
    return { display_name: item.display_name.trim() || null, responsibility_group_id: item.responsibility_group_id || null, confirmation_status: item.confirmation_status || "CONFIRMED", attributes: item.attributes || {}, participants: item.participants.map((participant) => systemIdByDraft ? { system_resource_id: systemIdByDraft.get(participant.draft_resource_id), participant_role: participant.participant_role, display_order: participant.display_order } : participant) };
  }
  function relationPayload(item, systemIdByDraft = null) {
    return { ...relationPatchPayload(item, systemIdByDraft), relation_type_key: item.relation_type_key, origin: item.origin || (isInferredRelation(item) ? "DISCOVERY" : "MANUAL") };
  }
  function draftPayload() {
    return {
      system: { ...system },
      resources: resources.map((item) => ({ ...item, database: item.database ? { ...item.database, discovering: false } : undefined })),
      relations,
      dismissed_inference_keys: dismissedInferenceKeys,
      step: steps[step],
      furthest,
      publish: { system: systemPayload(), resources: resources.map(resourcePayload), relations: relations.map((item) => ({ draft_relation_id: item.draft_relation_id, ...relationPayload(item) })) },
    };
  }
  function clearStaleDraftReference() {
    draftId = "";
    draftRevision = 0;
    const currentUrl = new URL(location.href);
    currentUrl.searchParams.delete("draft");
    history.replaceState(null, "", currentUrl);
  }
  async function persistDraft(showToast = true) {
    if (isPublishedView()) throw new Error("运行中的业务系统仅支持查看。");
    const payload = draftPayload();
    const canUpdateDraft = Boolean(draftId) && Number.isInteger(draftRevision) && draftRevision >= 1;
    const saved = canUpdateDraft
      ? await request(`/business-system-drafts/${encodeURIComponent(draftId)}`, { method: "PUT", body: JSON.stringify({ revision: draftRevision, current_step: steps[step], payload }) })
      : await request("/business-system-drafts", { method: "POST", body: JSON.stringify({ mode: creating ? "CREATE" : "EDIT", business_system_id: creating ? null : systemId, current_step: steps[step], payload }) });
    draftId = saved.draft_id;
    draftRevision = Number(saved.revision);
    dirty = false;
    const currentUrl = new URL(location.href);
    currentUrl.searchParams.set("draft", draftId);
    history.replaceState(null, "", currentUrl);
    updateFooter();
    if (showToast) shell.toast("草稿已保存到服务器，可稍后继续编辑。");
    return saved;
  }

  async function updateSystem() {
    if (isPublishedView()) throw new Error("运行中的业务系统仅支持查看。");
    const updatedSystem = await request(`/business-systems/${encodeURIComponent(systemId)}`, { method: "PATCH", headers: { "If-Match": `"rv-${detail.row_version}"` }, body: JSON.stringify(systemPayload()) });
    detail.row_version = updatedSystem.row_version || detail.row_version;
    const originalResources = new Map(detail.resources.map((item) => [item.system_resource_id, item]));
    const retainedSystemIds = new Set(resources.map((item) => item.system_resource_id).filter(Boolean));
    const originalRelations = new Map(detail.relations.map((item) => [item.relation_id, item]));
    const editedRelations = new Map(relations.map((item) => [item.relation_id, item]));
    for (const original of originalRelations.values()) {
      const edited = editedRelations.get(original.relation_id);
      if (edited && original.relation_type_key === edited.relation_type_key && (original.origin || "MANUAL") === relationPayload(edited).origin) continue;
      // 类型和来源仅在创建时指定；改动时重建关系，成功后立即记录以便重试。
      await request(`/business-systems/${encodeURIComponent(systemId)}/relations/${encodeURIComponent(original.relation_id)}`, { method: "DELETE", headers: { "If-Match": `"rv-${original.row_version}"` } });
      detail.relations = detail.relations.filter((item) => item.relation_id !== original.relation_id);
      if (edited) { delete edited.relation_id; delete edited.row_version; }
    }
    let current = await request(`/business-systems/${encodeURIComponent(systemId)}`);
    for (const item of resources) {
      if (item.system_resource_id) {
        const updatedResource = await request(`/managed-resources/${encodeURIComponent(item.resource_id)}`, { method: "PATCH", headers: { "If-Match": `"rv-${item.resource_row_version}"` }, body: JSON.stringify({ display_name: item.display_name.trim(), owner_group_id: item.owner_group_id, location_name: item.location_name.trim() || null, attributes: item.attributes || {}, ...(item.database ? { database: existingDatabasePatch(item) } : { monitoring: hardware.mapping(item, true), business_system_id: systemId, system_resource_id: item.system_resource_id }) }) });
        if (updatedResource.row_version) {
          item.resource_row_version = updatedResource.row_version;
          if (!item.database) item.hardware = hardware.draft(updatedResource.monitoring_bindings);
          const original = originalResources.get(item.system_resource_id)?.resource;
          if (original && updatedResource.database) original.database = { ...original.database, ...updatedResource.database, diagnostic_username: item.database.username };
          if (item.database && updatedResource.database) {
            Object.assign(item.database, monitoringDraft(updatedResource.database), { target_row_version: updatedResource.database.target_row_version, password: "" });
            if (item.workload_snapshot) item.workload_snapshot.target_row_version = updatedResource.database.target_row_version;
          }
        }
        current = await request(`/business-systems/${encodeURIComponent(systemId)}/resources/${encodeURIComponent(item.system_resource_id)}`, { method: "PATCH", headers: { "If-Match": `"rv-${item.system_row_version}"` }, body: JSON.stringify({ architecture_layer_key: item.architecture_layer_key, responsibility_group_id: null, display_order: item.display_order }) });
        item.system_row_version = current.resources.find(row => row.system_resource_id === item.system_resource_id)?.row_version || item.system_row_version;
      } else {
        const before = new Set(current.resources.map((row) => row.system_resource_id));
        current = await request(`/business-systems/${encodeURIComponent(systemId)}/resources`, { method: "POST", headers: { "Idempotency-Key": uuid7() }, body: JSON.stringify(resourcePayload(item)) });
        const added = current.resources.find((row) => !before.has(row.system_resource_id));
        if (!added) throw new Error(`无法确认新增资源“${item.display_name}”的服务端标识`);
        Object.assign(item, { system_resource_id: added.system_resource_id, resource_id: added.resource.resource_id, system_row_version: added.row_version, resource_row_version: added.resource.row_version });
      }
      detail.resources = current.resources;
    }
    const systemIdByDraft = new Map(resources.map((item) => [item.draft_resource_id, item.system_resource_id]));
    for (const item of relations) {
      const before = new Set(current.relations.map((row) => row.relation_id));
      if (item.relation_id) current = await request(`/business-systems/${encodeURIComponent(systemId)}/relations/${encodeURIComponent(item.relation_id)}`, { method: "PATCH", headers: { "If-Match": `"rv-${item.row_version}"` }, body: JSON.stringify(relationPatchPayload(item, systemIdByDraft)) });
      else current = await request(`/business-systems/${encodeURIComponent(systemId)}/relations`, { method: "POST", headers: { "Idempotency-Key": uuid7() }, body: JSON.stringify(relationPayload(item, systemIdByDraft)) });
      const saved = current.relations.find((row) => item.relation_id ? row.relation_id === item.relation_id : !before.has(row.relation_id));
      if (!saved) throw new Error(`无法确认关系“${item.display_name || item.relation_type_key}”的服务端标识`);
      item.relation_id = saved.relation_id;
      item.row_version = saved.row_version;
      detail.relations = current.relations;
    }
    for (const original of originalResources.values()) {
      if (!retainedSystemIds.has(original.system_resource_id)) {
        await request(`/business-systems/${encodeURIComponent(systemId)}/resources/${encodeURIComponent(original.system_resource_id)}`, { method: "DELETE", headers: { "If-Match": `"rv-${original.row_version}"` } });
        detail.resources = detail.resources.filter((item) => item.system_resource_id !== original.system_resource_id);
      }
    }
    return request(`/business-systems/${encodeURIComponent(systemId)}`);
  }

  async function commit() {
    if (isPublishedView() || saving || snapshotState?.mutating || resourceDrawerOpen) return;
    if (syncInferredDatabaseRelations()) mark();
    const errors = publicationErrors();
    if (errors.length) { shell.toast(errors.join("；")); return; }
    saving = true; updateFooter();
    try {
      await refreshDiscoveryReferences();
      let saved;
      if (creating) {
        const draft = await persistDraft(false);
        saved = await request(`/business-system-drafts/${encodeURIComponent(draft.draft_id)}:commit`, { method: "POST", headers: { "If-Match": `"rv-${draft.revision}"`, "Idempotency-Key": uuid7() }, body: JSON.stringify({}) });
      } else {
        saved = await updateSystem();
        if (draftId) await request(`/business-system-drafts/${encodeURIComponent(draftId)}`, { method: "DELETE", headers: { "If-Match": `"rv-${draftRevision}"` } });
      }
      draftId = "";
      draftRevision = 0;
      dirty = false; shell.toast(creating ? "业务系统资源已发布并上线。" : "业务系统资源已发布。");
      notifyValidationIssues(saved);
      const publishedUrl = new URL("./business-systems.html", location.href);
      for (const [key, value] of new URL(location.href).searchParams) {
        if (!["id", "draft", "view"].includes(key)) publishedUrl.searchParams.append(key, value);
      }
      location.replace(publishedUrl.href);
    } catch (error) { shell.toast(error.message); }
    finally { saving = false; updateFooter(); }
  }
  async function saveDraft() {
    if (isPublishedView() || saving || snapshotState?.mutating) return;
    saving = true; updateFooter();
    try { await persistDraft(); }
    catch (error) { shell.toast(error.message); }
    finally { saving = false; updateFooter(); }
  }
  function hydrateDraft(value) {
    if (isPublishedView()) return;
    const payload = value.payload || {};
    draftId = value.draft_id;
    draftRevision = Number(value.revision);
    system = { ...system, ...(payload.system || {}) };
    resources = Array.isArray(payload.resources) ? payload.resources.map((item) => ({ ...item, database: normalizeDraftDatabase(item.database) })) : [];
    relations = Array.isArray(payload.relations) ? payload.relations : [];
    dismissedInferenceKeys = Array.isArray(payload.dismissed_inference_keys) ? payload.dismissed_inference_keys.filter(item => typeof item === "string") : [];
    step = (payload.step || value.current_step) === "BUSINESS_INFO" ? 0 : 1;
    furthest = Math.min(steps.length - 1, Math.max(Number(payload.furthest || 0), step));
    activeResourceId = resources[0]?.draft_resource_id || "";
    activeLayer = resources[0]?.architecture_layer_key || "DATA";
  }

  function hydrate(value) {
    dismissedInferenceKeys = [];
    detail = value;
    workspaceReadOnly = !creating && value.status === "ENABLED";
    system = { display_name: value.display_name, environment: value.environment, importance_level: value.importance_level, responsibility_group_id: value.responsibility_group_id, description: value.description || "", rto_seconds: value.rto_seconds ?? null, rpo_seconds: value.rpo_seconds ?? null };
    const draftBySystem = new Map();
    resources = value.resources.filter((item) => item.status === "ACTIVE").map((item, index) => {
      const draftId = uuid7(); draftBySystem.set(item.system_resource_id, draftId);
      const database = item.resource.database;
      return { draft_resource_id: draftId, mode: "EXISTING", resource_id: item.resource.resource_id, system_resource_id: item.system_resource_id, resource_row_version: item.resource.row_version, system_row_version: item.row_version, resource_type_key: item.resource.resource_type_key, display_name: item.resource.display_name, owner_group_id: item.resource.owner_group_id, architecture_layer_key: item.architecture_layer_key, responsibility_group_id: item.responsibility_group_id || "", location_name: item.resource.location_name || "", display_order: item.display_order ?? index, saved: true, attributes: item.resource.attributes || {}, hardware: database ? undefined : hardware.draft(item.resource.monitoring_bindings), database: database ? { db_type: database.db_type, version_code: database.version_code, environment: database.environment, deployment_type: database.deployment_type, rac_node_number: database.rac_node_number ?? null, db_role: database.db_role, host: database.endpoint?.host || "", port: database.endpoint?.port || 0, database: database.endpoint?.service || database.endpoint?.database || "", oracle_scope: database.oracle_container_scope || "NON_CDB", oracle_pdb_name: database.oracle_pdb_name || "", username: database.diagnostic_username || "", password: "", source_id: "", locator_key: "", candidate_ref: "", candidates: [], discovering: false, discovery_revision: 0, connectivity_status: database.connectivity_status, monitoring_ready: database.monitoring_ready, target_row_version: database.target_row_version, tls_enabled: database.endpoint?.tls_enabled === true, tls_profile_ref: database.endpoint?.tls_profile_ref || "", ...monitoringDraft(database) } : undefined };
    });
    relations = value.relations.map((item) => ({ draft_relation_id: uuid7(), relation_id: item.relation_id, row_version: item.row_version, origin: item.origin || "MANUAL", confirmation_status: item.confirmation_status, relation_type_key: item.relation_type_key, display_name: item.display_name || "", responsibility_group_id: item.responsibility_group_id || "", attributes: item.attributes || {}, participants: item.participants.map((participant) => ({ draft_resource_id: draftBySystem.get(participant.system_resource_id) || "", participant_role: participant.participant_role, display_order: participant.display_order })) }));
    relations.filter((item) => item.relation_type_key === "ORACLE_RAC").forEach((relation) => {
      const memberIds = new Set(relation.participants.map((participant) => participant.draft_resource_id));
      const members = resources.filter((item) => memberIds.has(item.draft_resource_id));
      const clusterName = relation.display_name || members[0]?.display_name.replace(/\s*·\s*节点\s*\d+$/, "") || "";
      members.forEach((member) => {
        member.rac_group_id = relation.draft_relation_id;
        member.rac_cluster_name = clusterName;
      });
    });
    activeResourceId = resources[0]?.draft_resource_id || "";
    activeLayer = resources[0]?.architecture_layer_key || "DATA";
    document.getElementById("workspace-code").textContent = value.system_code || "业务系统";
    document.getElementById("workspace-title").textContent = value.display_name;
  }

  function updateFooter() {
    const published = isPublishedView();
    const editable = !loading && !published;
    document.querySelector(".workspace-actions").hidden = loading;
    const plansLink = document.getElementById("system-operations-plans"), historyLink = document.getElementById("system-inspection-history");
    plansLink.hidden = !published || !operationsPlanAllowed;historyLink.hidden = !published;
    plansLink.href = `./inspection-plans.html?businessSystemId=${encodeURIComponent(systemId)}`;
    historyLink.href = `./inspections.html?businessSystemId=${encodeURIComponent(systemId)}`;
    document.getElementById("step-copy").textContent = published ? "业务系统运行中，当前为只读查看" : dirty ? "有未保存修改" : draftId ? "草稿已保存到服务器" : "尚未保存草稿";
    document.getElementById("save-draft").hidden = !editable;
    document.getElementById("save-draft").disabled = saving || Boolean(snapshotState?.mutating);
    document.getElementById("previous").hidden = !editable || step === 0;
    document.getElementById("next").hidden = !editable || step === 1;
    document.getElementById("commit").hidden = !editable || step !== 1;
    document.getElementById("commit").disabled = saving || Boolean(snapshotState?.mutating);
    document.getElementById("commit").textContent = saving ? "正在发布…" : "发布资源";
  }
  function render() {
    panel.onclick = null;
    if (!loading && step > 0 && loadedBackupCatalog !== backupCatalogKey() && loadingBackupCatalog !== backupCatalogKey()) void refreshBackupLinks();
    document.querySelectorAll("#wizard-steps [data-step]").forEach((button, index) => { button.classList.toggle("active", index === step); button.classList.toggle("done", index < step); button.disabled = !isPublishedView() && index > furthest; });
    if (loading) panel.innerHTML = `<div class="ops-empty">正在加载业务系统工作区…</div>`;
    else if (step === 0) renderBusiness();
    else renderComposition();
    updateFooter();
  }

  async function load() {
    loading = true; render();
    try {
      const calls = [request("/responsibility-groups"), request("/diagnostic-sources?limit=200")];
      if (!creating) calls.push(request(`/business-systems/${encodeURIComponent(systemId)}`));
      const [groupPage, sourcePage, loadedDetail] = await Promise.all(calls);
      groups = (groupPage.items || []).filter((item) => item.status === "ACTIVE");
      sourceDirectory = sourcePage.items || [];
      sources = sourceDirectory.filter(item => item.status === "ENABLED");
      if (loadedDetail) {
        hydrate(loadedDetail); notifyValidationIssues(loadedDetail);
        const preferred = resources.find(item => item.resource_id === searchParams.get("resourceId"))
          || resources.find(item => item.database) || resources[0];
        if (preferred) chooseResource(preferred);
        step = 1; furthest = 1;
      }
      if (draftId && isPublishedView()) {
        clearStaleDraftReference();
        shell.toast("业务系统正在运行，已切换为只读查看。");
      } else if (draftId) {
        try {
          hydrateDraft(await request(`/business-system-drafts/${encodeURIComponent(draftId)}`));
        } catch (error) {
          if (error.status !== 404) throw error;
          clearStaleDraftReference();
          shell.toast("原草稿不存在或已失效，已切换为新草稿，请重新保存。");
        }
      }
      dirty = false;
    } catch (error) { shell.toast(error.message); }
    finally { loading = false; render(); }
  }

  document.getElementById("previous").onclick = () => { if (step > 0) { step -= 1; render(); } };
  document.getElementById("next").onclick = () => { if (step < 1) { step += 1; furthest = Math.max(furthest, step); render(); } };
  document.getElementById("commit").onclick = () => void commit();
  document.getElementById("save-draft").onclick = () => void saveDraft();
  document.querySelectorAll("#wizard-steps [data-step]").forEach((button) => button.onclick = () => { const next = Number(button.dataset.step); if (isPublishedView() || next <= furthest) { step = next; render(); } });
  document.addEventListener("click", async (event) => {
    const anchor = event.target.closest?.("a[href]");
    if (anchor && snapshotState?.mutating) { event.preventDefault(); shell.toast("采集配置操作正在进行，请稍候。"); return; }
    if (!dirty || !anchor || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || anchor.target === "_blank" || anchor.hasAttribute("download")) return;
    const destination = new URL(anchor.href, location.href);
    if (destination.href === location.href || (destination.origin === location.origin && destination.pathname === location.pathname && destination.search === location.search)) return;
    event.preventDefault();
    if (pendingLeaveHref) return;
    pendingLeaveHref = destination.href;
    const confirmed = await shell.confirmAction({ title: "离开业务系统编辑页？", message: "当前页面还有未保存修改，离开后这些修改将丢失。", confirmLabel: "放弃修改", tone: "warning" });
    pendingLeaveHref = "";
    if (!confirmed || snapshotState?.mutating) return;
    dirty = false;
    snapshotGeneration += 1;
    snapshotState = null;
    location.assign(destination.href);
  });
  addEventListener("beforeunload", (event) => { if (dirty || snapshotState?.mutating) event.preventDefault(); });
  addEventListener("pagehide",() => { snapshotGeneration += 1;snapshotState = null;backupGeneration += 1; });
  let operationsPlanAllowed = false, dataProtectionAllowed = false;
  shell.ready.then(access => {
    operationsPlanAllowed = (access.permissions || []).includes("aiops:plan_manage");
    dataProtectionAllowed = (access.permissions || []).includes("aiops:use");
    return load();
  }).catch((error) => shell.toast(error.message));
})();
