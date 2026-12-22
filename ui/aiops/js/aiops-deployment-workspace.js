(function () {
'use strict';
// Workspace projection only: no inferred host, monitoring identity, or persisted backup edge.
const hosts = new Set(['PHYSICAL_SERVER', 'VIRTUAL_MACHINE'])
const runtime = new Set(['CONTAINER', 'POD', 'KUBERNETES_CLUSTER'])
const infra = new Set([...hosts, 'STORAGE', 'NETWORK_DEVICE', 'EXADATA', 'LOAD_BALANCER'])
const escape = value => String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[ch])
const roles = {
  RUNS_ON: ['WORKLOAD', 'HOST'], USES_STORAGE: ['CONSUMER', 'PROVIDER'],
  USES_EXADATA: ['DATABASE', 'EXADATA'], DEPENDS_ON: ['CONSUMER', 'PROVIDER'],
  LOAD_BALANCES: ['BALANCER', 'BACKEND'], DATA_GUARD: ['PRIMARY', 'STANDBY'],
  POSTGRES_STREAMING: ['PRIMARY', 'STANDBY'], MYSQL_REPLICATION: ['SOURCE', 'REPLICA'],
  OGG: ['SOURCE', 'TARGET'], DATAX: ['SOURCE', 'TARGET'], DEBEZIUM_CDC: ['SOURCE', 'TARGET'], FLINK_CDC: ['SOURCE', 'TARGET'],
}
const wireRoles = { RUNS_ON: roles.RUNS_ON, USES_STORAGE: roles.USES_STORAGE, DEPENDS_ON: roles.DEPENDS_ON }

// 新增目录与已有资源类型分离；这里只收录一期允许新建的资源。
const pickerLayers = [
  { title: '基础设施', hint: '登记承载与存储', types: ['PHYSICAL_SERVER', 'VIRTUAL_MACHINE', 'STORAGE', 'EXADATA'] },
  { title: '运行环境', hint: '登记主机上的容器', types: ['CONTAINER'] },
  { title: '软件', hint: '登记数据库与应用', types: ['DATABASE', 'APPLICATION_SERVICE'] },
]
const resourcePickerTypes = Object.freeze(pickerLayers.flatMap(layer => layer.types))
const pickerOptions = {
  PHYSICAL_SERVER: ['登记实体主机', 'M4 3h16v7H4zM4 14h16v7H4zM7 6.5h2m-2 11h2'],
  VIRTUAL_MACHINE: ['可关联物理宿主', 'M3 4h18v13H3zM8 21h8m-4-4v4M7 8h8v5H7z'],
  STORAGE: ['关联生产或备份存储', 'm3 14 2-7h14l2 7M3 14h18v6H3zM7 17h2'],
  EXADATA: ['登记 Oracle 整机', 'M6 3h12v18H6zM6 9h12M6 15h12M10 6h1m-1 6h1m-1 6h1'],
  CONTAINER: ['配置时选择所属主机', 'm12 3 9 5v8l-9 5-9-5V8zM3 8l9 5 9-5m-9 5v8'],
  DATABASE: ['配置端点与监控映射', 'M20 6c0 1.65-3.58 3-8 3S4 7.65 4 6s3.58-3 8-3 8 1.35 8 3zM4 6v12c0 1.65 3.58 3 8 3s8-1.35 8-3V6M4 12c0 1.65 3.58 3 8 3s8-1.35 8-3'],
  APPLICATION_SERVICE: ['登记承载与数据库依赖', 'M3 4h18v16H3zM3 8h18m-14 5h4m-4 3h7'],
}
function pickerIcon(path) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`
}
function resourcePickerHtml(typeName, selection = resourcePickerTypes[0]) {
  const layers = pickerLayers.map(({ title, hint, types }, index) => {
    const choices = types.map(type => {
      const [description, icon] = pickerOptions[type]
      const id = 'workspace-resource-' + type
      return `<label class="resource-picker-card">
        <input type="radio" name="workspace-resource-type" value="${type}" aria-labelledby="${id}-label" aria-describedby="${id}-hint"${type === selection ? ' checked' : ''}>
        <span class="resource-picker-glyph">${pickerIcon(icon)}</span>
        <span class="resource-picker-copy"><strong id="${id}-label">${escape(typeName(type))}</strong><small id="${id}-hint">${description}</small></span>
        <span class="resource-picker-check" aria-hidden="true">${pickerIcon('m5 12 4 4L19 6')}</span>
      </label>`
    }).join('')
    return `<section class="resource-picker-layer" aria-labelledby="resource-picker-layer-${index}">
      <header class="resource-picker-layer-heading"><span aria-hidden="true">0${index + 1}</span><h3 id="resource-picker-layer-${index}">${title}</h3><p>${hint}</p></header>
      <div class="resource-picker-choices">${choices}</div>
    </section>`
  }).join('')
  return `<fieldset class="resource-picker"><legend>按拓扑层选择资源</legend>${layers}</fieldset>`
}

function deploymentTier(item) {
  return infra.has(item.resource_type_key) ? 'INFRASTRUCTURE' : runtime.has(item.resource_type_key) ? 'RUNTIME' : 'SOFTWARE'
}

function connectedIds(item, relations, type) {
  const [from, to] = wireRoles[type]
  return [...new Set(relations.filter(row => row.relation_type_key === type && (!row.confirmation_status || row.confirmation_status === 'CONFIRMED')
    && row.participants.some(p => p.draft_resource_id === item.draft_resource_id && p.participant_role === from))
    .flatMap(row => row.participants.filter(p => p.participant_role === to).map(p => p.draft_resource_id)))]
}

function setConnections(item, relations, type, ids, resources, uuid) {
  const [from, to] = wireRoles[type]
  const id = item.draft_resource_id
  const byId = new Map(resources.map(row => [row.draft_resource_id, row]))
  const allowed = row => type === 'RUNS_ON'
    ? item.resource_type_key === 'VIRTUAL_MACHINE' ? row.resource_type_key === 'PHYSICAL_SERVER'
      : hosts.has(row.resource_type_key) || (item.resource_type_key !== 'CONTAINER' && row.resource_type_key === 'CONTAINER')
    : type === 'USES_STORAGE' ? row.resource_type_key === 'STORAGE' : !!row.database
  const wanted = new Set(ids.filter(key => key !== id && byId.has(key) && allowed(byId.get(key))))
  const result = []
  for (const row of relations) {
    if (row.relation_type_key !== type || !row.participants.some(p => p.draft_resource_id === id && p.participant_role === from)) {
      result.push(row); continue
    }
    const targets = row.participants.filter(p => p.participant_role === to)
    const otherConsumers = row.participants.some(p => p.participant_role === from && p.draft_resource_id !== id)
    if (otherConsumers) {
      // Removing one consumer must not remove any other consumer's edges.
      if (targets.every(p => wanted.has(p.draft_resource_id))) {
        result.push(row)
        targets.forEach(p => wanted.delete(p.draft_resource_id))
      } else result.push({...row, participants: row.participants.filter(p => !(p.participant_role === from && p.draft_resource_id === id))})
    } else {
      const retained = targets.filter(p => wanted.delete(p.draft_resource_id))
      if (retained.length) result.push(retained.length === targets.length ? row : {...row, participants:row.participants.filter(p => p.participant_role !== to || retained.includes(p))})
    }
  }
  for (const key of wanted) result.push({
    draft_relation_id: uuid(), relation_type_key: type, display_name: '', origin: 'MANUAL', confirmation_status:'CONFIRMED',
    responsibility_group_id:'', attributes:{},
    participants:[{draft_resource_id:id, participant_role:from, display_order:0}, {draft_resource_id:key, participant_role:to, display_order:1}],
  })
  return result
}

function carrierHost(item, resources, relations) {
  if (hosts.has(item?.resource_type_key)) return item
  if (item?.resource_type_key !== 'CONTAINER') return undefined
  const parents = connectedIds(item, relations, 'RUNS_ON')
  const host = parents.length === 1 && resources.find(row => row.draft_resource_id === parents[0])
  return host && hosts.has(host.resource_type_key) ? host : undefined
}

function applyCarrierDefault(item, carrier, resources, relations, oldCarrier) {
  if (!item.database) return
  const oldAddress = String(carrierHost(oldCarrier, resources, relations)?.attributes?.address || '').trim()
  const address = String(carrierHost(carrier, resources, relations)?.attributes?.address || '').trim()
  const host = item.database.host
  if (address && (!host || (oldAddress && host === oldAddress))) item.database.host = address
}

function wiringHtml(item, resources, relations, typeName, {carrierOnly = false, skipCarrier = false, readOnly = false} = {}) {
  const name = row => escape(row.display_name || '未命名' + typeName(row.resource_type_key))
  const id = escape(item.draft_resource_id)
  const isContainer = item.resource_type_key === 'CONTAINER'
  const isApp = item.resource_type_key === 'APPLICATION_SERVICE'
  const isVM = item.resource_type_key === 'VIRTUAL_MACHINE'
  const disabled = readOnly ? ' disabled' : ''
  const known = connectedIds(item, relations, 'RUNS_ON')
  const candidates = resources.filter(row => isVM ? row.resource_type_key === 'PHYSICAL_SERVER' : hosts.has(row.resource_type_key) || (!isContainer && row.resource_type_key === 'CONTAINER'))
  const checkGroup = (type, options, label, empty) => {
    const linked = connectedIds(item, relations, type)
    return `<strong>${label}</strong>${options.length ? '<div class="deployment-checks">' + options.map(row =>
      `<label><input type="checkbox" data-deployment-wiring="${type}" data-wiring-item="${id}" value="${escape(row.draft_resource_id)}"${linked.includes(row.draft_resource_id) ? ' checked' : ''}${disabled}>${name(row)}</label>`).join('') + '</div>' : '<p>' + empty + '</p>'}`
  }
  const carrier = skipCarrier ? '' : `<label><span>${isContainer ? '所属主机' : isVM ? '物理宿主（可选）' : '直接承载'}</span><select data-deployment-wiring="RUNS_ON" data-wiring-item="${id}"${disabled}>
    <option value="">未关联</option>${candidates.map(row => {
      const host = carrierHost(row, resources, relations)
      return `<option value="${escape(row.draft_resource_id)}"${known[0] === row.draft_resource_id ? ' selected' : ''}${!host ? ' disabled' : ''}>${name(row)}${row.resource_type_key === 'CONTAINER' ? ' · 宿主：' + (host ? name(host) : '未关联') : ''}</option>`
    }).join('')}</select></label>${known.length > 1 ? '<p>已登记多个直接承载；重新选择将替换该实例的直接承载。</p>' : ''}`
  if (carrierOnly) return carrier
  const guidance = '请从系统资源的「添加资源」先登记主机与存储，再登记容器。连接地址可按实际入口修改，不会反推承载关系。'
  return `<section class="deployment-wiring">
    <h3>${isContainer ? '运行环境' : isApp ? '承载与依赖' : isVM ? '虚拟机承载' : '承载与生产存储'}
      <button class="icon-button inline-help-button" type="button" aria-label="登记建议：${guidance}" title="${guidance}"><span class="help-icon" aria-hidden="true"></span></button>
    </h3>
    ${carrier}
    ${item.database ? checkGroup('USES_STORAGE',resources.filter(row => row.resource_type_key === 'STORAGE'),'生产存储（可选）','尚未登记存储。') : ''}
    ${isApp ? checkGroup('DEPENDS_ON',resources.filter(row => row.database),'依赖的数据库（可选）','尚未登记数据库。') : ''}
  </section>`
}

const mysqlGroupType = 'MYSQL_GROUP_REPLICATION'

function dropResourceRelations(relations, removed) {
  return relations.flatMap(row => {
    const participants = row.participants.filter(p => !removed.has(p.draft_resource_id))
    if (participants.length === row.participants.length) return [row]
    if (row.relation_type_key === mysqlGroupType && participants.length > 1) return [{...row, participants}]
    if (roles[row.relation_type_key]?.every(role => participants.some(p => p.participant_role === role))) {
      return [{...row, participants:participants.map((participant, index) => ({...participant, display_order:index}))}]
    }
    return []
  })
}

function mysqlGroup(item, relations) {
  return relations.find(row => row.relation_type_key === mysqlGroupType && row.participants.some(p => p.draft_resource_id === item.draft_resource_id))
}

function setMysqlGroup(item, ids, resources, relations, uuid) {
  const existing = mysqlGroup(item, relations)
  const members = [...new Set([item.draft_resource_id, ...ids])]
  if (item.database?.db_type !== 'MYSQL' || members.some(id => {
    const row = resources.find(r => r.draft_resource_id === id)
    if (row?.database?.db_type !== 'MYSQL') return true
    const group = mysqlGroup(row, relations)
    return group && group !== existing
  })) return relations
  const rest = relations.filter(row => row !== existing)
  if (members.length < 2) return rest
  return [...rest, {
    draft_relation_id: uuid(), responsibility_group_id: '', attributes: {},
    ...(existing || {}), relation_type_key: mysqlGroupType, origin: 'MANUAL', confirmation_status:'CONFIRMED',
    display_name: existing?.display_name || ((item.display_name || 'MySQL') + ' 复制组'),
    participants: members.map((draft_resource_id, display_order) => ({draft_resource_id, participant_role:'MEMBER', display_order})),
  }]
}

function mysqlGroupHtml(item, resources, relations) {
  if (item.database?.db_type !== 'MYSQL') return ''
  const group = mysqlGroup(item, relations)
  const members = new Set((group?.participants || []).map(p => p.draft_resource_id))
  const candidates = resources.filter(row => row.database?.db_type === 'MYSQL' && row !== item)
  return `<section class="deployment-wiring"><h3>MySQL Group Replication（可选）</h3>
    <p>只登记已存在的复制组。每个实例单独配置连接与承载，勾选同组成员；不会创建复制组或推断主从方向。</p>
    ${candidates.length ? '<div class="deployment-checks">' + candidates.map(row => {
      const other = mysqlGroup(row, relations), disabled = !!other && other !== group
      return `<label><input type="checkbox" data-deployment-mysql-member="${escape(row.draft_resource_id)}"${members.has(row.draft_resource_id) ? ' checked' : ''}${disabled ? ' disabled' : ''}>${escape(row.display_name || '未命名实例')}${disabled ? '（已在其他复制组）' : ''}</label>`
    }).join('') + '</div>' : '<p>请先在系统构成中登记其他 MySQL 实例。</p>'}
  </section>`
}

function capability(item) {
  if (item.database) return '可诊断'
  return item.hardware?.source_id && (item.hardware.candidate_ref || item.hardware.original_binding || item.hardware.locator_key)
    ? '仅监控' : '仅拓扑'
}

function topologyModel(resources, relations, links, filter, selected, typeName, relationName) {
  const byId = new Map(resources.map(r => [r.draft_resource_id, r]))
  const byAsset = new Map(resources.filter(r => r.resource_id).map(r => [r.resource_id, r]))
  const edges = [], rac = new Map()
  const edge = (from, to, label, kind, relationId = '', pending = false, backupOf = '') => {
    if (byId.has(from) && byId.has(to) && from !== to) edges.push({from, to, label, kind, relationId, pending, backupOf})
  }
  if (filter !== 'backup') for (const relation of relations) {
    const type = relation.relation_type_key, id = relation.draft_relation_id
    const pending = !!relation.confirmation_status && relation.confirmation_status !== 'CONFIRMED'
    const label = (relationName(type) || type) + (pending ? ' · 待核对' : '')
    if (relation.confirmation_status === 'REJECTED') continue
    if (type === 'ORACLE_RAC' || type === mysqlGroupType) {
      for (const {draft_resource_id:member} of relation.participants.filter(p => p.participant_role === 'MEMBER')) {
        rac.set(member, {id, type, label: (relation.display_name || (type === 'ORACLE_RAC' ? 'Oracle RAC' : 'MySQL Group Replication')) + (pending ? ' · 待核对' : '')})
      }
      continue
    }
    if (!roles[type]) continue
    const [source, target] = roles[type]
    const kind = type === 'RUNS_ON' ? 'hosting' : type === 'USES_STORAGE' ? 'storage' : ['OGG','DEBEZIUM_CDC','FLINK_CDC','DATAX','DATA_GUARD','MYSQL_REPLICATION','POSTGRES_STREAMING'].includes(type) ? 'replication' : 'dependency'
    for (const a of relation.participants.filter(p => p.participant_role === source)) {
      for (const b of relation.participants.filter(p => p.participant_role === target)) edge(a.draft_resource_id, b.draft_resource_id, label, kind, id, pending)
    }
  }
  const backupNodes = new Set()
  for (const source of resources.filter(r => r.database)) {
    const link = links[source.resource_id]
    if (link?.state !== 'configured') continue
    const executor = byAsset.get(link.hostId), repository = byAsset.get(link.storageId)
    const db = source.draft_resource_id, host = executor?.draft_resource_id, store = repository?.resource_type_key === 'STORAGE' ? repository.draft_resource_id : ''
    const label = link.status ? ' · ' + link.status : ''
    backupNodes.add(db)
    if (host) backupNodes.add(host)
    if (store) backupNodes.add(store)
    if (filter === 'production') continue
    if (host) edge(db, host, '执行备份' + label, 'backup', '', false, db)
    if (store) edge(host || db, store, (host ? '备份写入' : '备份目的地') + label, 'backup', '', false, db)
  }
  let shown = edges, nodes = resources
  if (filter === 'backup') nodes = resources.filter(r => backupNodes.has(r.draft_resource_id))
  if (filter === 'production') {
    const productionNodes = new Set(edges.flatMap(e => [e.from, e.to]))
    nodes = resources.filter(r => r.database || !backupNodes.has(r.draft_resource_id) || productionNodes.has(r.draft_resource_id))
  }
  if (filter === 'focus' && byId.has(selected)) {
    // Enumerate immediate relations plus the confirmed container-to-host hop. Never assume a host from the DB endpoint.
    const direct = edges.filter(e => e.from === selected || e.to === selected || e.backupOf === selected)
    const containers = new Set(direct.filter(e => !e.pending && e.kind === 'hosting' && e.from === selected && runtime.has(byId.get(e.to).resource_type_key)).map(e => e.to))
    const related = new Set(direct)
    for (const e of edges) if (!e.pending && e.kind === 'hosting' && containers.has(e.from)) related.add(e)
    const members = new Set([selected, ...[...related].flatMap(e => [e.from, e.to])])
    const cluster = rac.get(selected)
    if (cluster) for (const [member, group] of rac) if (group.id === cluster.id) members.add(member)
    shown = [...related]
    nodes = resources.filter(r => members.has(r.draft_resource_id))
  }
  const tiers = [
    ['SOFTWARE', '03', '软件', '数据库与应用'],
    ['RUNTIME', '02', '运行环境', '容器'],
    ['INFRASTRUCTURE', '01', '基础设施', '主机与存储'],
  ].map(([key,num,label,hint]) => ({key,num,label,hint,nodes:nodes.filter(r => deploymentTier(r) === key)}))
  return {tiers, edges:shown, rac, byId, typeName}
}

function topologyHtml(model, selected) {
  const {tiers, edges, rac, byId, typeName} = model
  if (!tiers.some(tier => tier.nodes.length)) return '<div class="deployment-empty">没有可显示的资源。可切换筛选，或先登记主机与存储。</div>'
  const w = 194, h = 70, gap = 30, pitch = w + gap, left = 144, top = 14
  const width = left + Math.max(...tiers.map(tier => tier.nodes.length)) * pitch + 2
  const row = 120, height = row * tiers.length
  const points = new Map()
  const cards = tiers.map((tier, i) => {
    const y = top + row * i
    return `<div class="deployment-lane" style="--tier-top:${row*i}px;--tier-height:${row}px"><div class="deployment-tier-label"><small>${tier.num}</small><strong>${tier.label}</strong><span>${tier.hint}</span></div></div>` + tier.nodes.map((node,j) => {
      const id = node.draft_resource_id, x = left + j * pitch, group = rac.get(id)
      points.set(id, {x,y})
      const type = node.database ? `${node.database.db_type} · ${({PRIMARY:'主库',STANDBY:'备库'})[node.database.db_role] || '数据库'}` : typeName(node.resource_type_key)
      return `<button type="button" class="deployment-node" style="left:${x}px;top:${y}px;width:${w}px;height:${h}px" data-deployment-resource="${escape(id)}" aria-pressed="${selected === id}" title="${escape(node.display_name)}">
        <small>${escape(type)} · ${capability(node)}</small><strong>${escape(node.display_name || '未命名资源')}</strong>${group ? `<span>${escape(group.label)} · 成员</span>` : ''}</button>`
    }).join('')
  }).join('')
  const paths = edges.map(({from,to,kind,pending}) => {
    const a=points.get(from), b=points.get(to)
    if (!a || !b) return ''
    const same = a.y === b.y, down = a.y < b.y, right = a.x < b.x
    const x1 = same ? a.x + (right ? w : 0) : a.x + w/2 + (kind === 'backup' ? 34 : -10)
    const x2 = same ? b.x + (right ? 0 : w) : b.x + w/2 + (kind === 'backup' ? 34 : -10)
    const y1 = same ? a.y+h*.75 : a.y+(down ? h : 0)
    const y2 = same ? b.y+h*.75 : b.y+(down ? 0 : h)
    const middle = same ? a.y+h+20+(kind === 'backup' ? 10 : 0) : (y1+y2)/2
    const d = `M${x1} ${y1} C${x1} ${middle} ${x2} ${middle} ${x2} ${y2}`
    return `<path class="deployment-${kind}${pending ? ' pending' : ''}" d="${d}" marker-end="url(#deployment-arrow-${kind})"/>`
  }).join('')
  const labels = edges.map(e => {
    const route = `${byId.get(e.from).display_name || '未命名资源'} → ${byId.get(e.to).display_name || '未命名资源'}`
    return `<li><${e.relationId ? 'button type="button" data-deployment-relation="' + escape(e.relationId) + '"' : 'span'}><b class="deployment-${e.kind}">${escape(e.label)}</b><span>${escape(route)}</span></${e.relationId ? 'button' : 'span'}></li>`
  })
  for (const id of new Set(tiers.flatMap(t => t.nodes).map(r => rac.get(r.draft_resource_id)?.id).filter(Boolean))) {
    const members = [...rac].filter(([,g]) => g.id === id)
    labels.push(`<li><button type="button" data-deployment-relation="${escape(id)}"><b>${members[0][1].type === 'ORACLE_RAC' ? 'RAC 集群' : '集群成员'}</b><span>${escape(members[0][1].label)}：${escape(members.map(([key]) => byId.get(key)?.display_name).filter(Boolean).join('、'))}</span></button></li>`)
  }
  const markers = ['hosting','storage','dependency','replication','backup'].map(k => `<marker id="deployment-arrow-${k}" class="deployment-${k}" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto" viewBox="0 0 7 6"><path d="M0 0L7 3L0 6Z"/></marker>`).join('')
  return `<div class="deployment-scroll" tabindex="0" aria-label="分层系统拓扑"><div class="deployment-canvas" style="width:${width}px;height:${height}px">${cards}<svg aria-hidden="true" width="${width}" height="${height}"><defs>${markers}</defs>${paths}</svg></div></div>
    <div class="deployment-legend"><span>实线：承载、依赖、生产存储</span><span class="deployment-replication">实线：复制</span><span class="deployment-backup">虚线：备份</span></div>
    <details class="deployment-relations"><summary>关系列表（${labels.length}）</summary>${labels.length ? `<ul>${labels.join('')}</ul>` : '<p>当前范围没有已登记的关系。</p>'}</details>`
}

globalThis.KBotAIOpsDeployment = { resourcePickerTypes, resourcePickerHtml, deploymentTier, connectedIds, setConnections, carrierHost, applyCarrierDefault, capability, wiringHtml, dropResourceRelations, mysqlGroup, setMysqlGroup, mysqlGroupHtml, topologyModel, topologyHtml };
})();
