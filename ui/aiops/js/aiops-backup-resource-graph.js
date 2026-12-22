(function () {
"use strict";
const hostTypes = new Set(['PHYSICAL_SERVER', 'VIRTUAL_MACHINE', 'CONTAINER', 'POD', 'KUBERNETES_CLUSTER'])
const isStorage = resource => resource.resource_type_key === 'STORAGE'
const methods = {
  RMAN_SSH: 'Oracle RMAN · SSH', RMAN_SCRIPT: 'Oracle RMAN · 手动脚本', RMAN_REMOTE: 'Oracle RMAN · 远程连接',
  PG_BASEBACKUP: 'PostgreSQL · 远程连接', MYSQLDUMP: 'MySQL · 远程连接',
  PGBACKREST: 'pgBackRest', RMAN: 'Oracle RMAN', MYSQL_ENTERPRISE_BACKUP: 'MySQL Enterprise Backup',
}
const esc = value => String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[ch])

// 仅从已保存的计划和 SSH 登记投影业务关系，不按名称、地址或目录猜测。
async function loadBackupLinks(resources, request) {
  const sources = [...new Set(resources.filter(r => r.database && r.system_resource_id && r.resource_id).map(r => r.resource_id))]
  const links = Object.create(null)
  await Promise.all(Array.from({length:Math.min(4, sources.length)}, async () => {
    while (sources.length) {
      const id = sources.shift()
      const path = '/data-protection/resources/' + encodeURIComponent(id)
      try {
        const view = await request(path)
        const settings = view.settings || {}, execution = settings.backup_execution || {}
        const explicitExecution = execution.tool && !['PG_BASEBACKUP','MYSQLDUMP'].includes(execution.tool)
        const hasBackup = explicitExecution || settings.backup_directory || settings.storage_key || view.has_backup_identity
          || settings.backup_storage_resource_id || settings.backup_schedule || settings.backup_rotation || view.next_backup_at
        if (view.status === 'NOT_ENROLLED' || !hasBackup) {
          links[id] = {state:'empty', canEdit: view.can_edit_backup === true, oracleSshAvailable: view.oracle_source_backup_available === true}
          continue
        }
        let hostId = '', hostLookupFailed = false
        if (execution.tool === 'RMAN_SSH' && execution.ssh_host_id && view.can_edit_backup === true) {
          try {
            const catalog = await request(path + '/oracle-ssh')
            hostId = catalog.hosts?.find(host => host.host_id === execution.ssh_host_id)?.host_resource_id || ''
          } catch { hostLookupFailed = true }
        }
        links[id] = {
          state:'configured', canEdit: view.can_edit_backup === true, oracleSshAvailable: view.oracle_source_backup_available === true, hostId, hostLookupFailed,
          method: methods[execution.tool || settings.tool] || settings.tool || '',
          execution: execution.tool === 'RMAN_SCRIPT' ? 'Oracle 端手动执行'
            : execution.tool === 'RMAN_SSH' ? 'Oracle SSH 执行主机'
            : ['PG_BASEBACKUP','MYSQLDUMP','RMAN_REMOTE'].includes(execution.tool) ? 'AIOps 执行端' : '计划指定执行端',
          destination: settings.backup_directory || settings.storage_key
            || (['PG_BASEBACKUP','MYSQLDUMP'].includes(settings.tool) ? '平台备份仓库' : ''),
          storageId: settings.backup_storage_resource_id || '',
          status: view.backup_preflight_status === 'REJECTED' ? '预检未通过' : view.backup_preflight_status === 'PENDING' ? '预检中'
            : view.next_backup_at ? '已调度' : execution.tool === 'RMAN_SCRIPT' ? '手动执行' : '未调度',
        }
      } catch {
        links[id] = {state:'unavailable'}
      }
    }
  }))
  return links
}

function backupAssetIds(resources, links) {
  const configured = resources.filter(r => r.database && links[r.resource_id]?.state === 'configured')
  const hostIds = new Set(configured.map(r => links[r.resource_id].hostId).filter(Boolean))
  const storageIds = new Set(configured.map(r => links[r.resource_id].storageId).filter(Boolean))
  return new Set([...configured, ...resources.filter(r => hostIds.has(r.resource_id)
    || (isStorage(r) && storageIds.has(r.resource_id)))].map(r => r.draft_resource_id))
}

function productionChain(source, resources, relations) {
  const byId = new Map(resources.filter(r => hostTypes.has(r.resource_type_key)).map(r => [r.draft_resource_id,r]))
  const chain = [source], seen = new Set([source.draft_resource_id])
  let cursor = source.draft_resource_id
  let incomplete = false
  while (chain.length < 3) {
    const parents = new Set(relations.filter(r => r.relation_type_key === 'RUNS_ON'
      && r.participants.some(p => p.draft_resource_id === cursor && p.participant_role === 'WORKLOAD'))
      .flatMap(r => r.participants.filter(p => p.participant_role === 'HOST' && byId.has(p.draft_resource_id)).map(p => p.draft_resource_id)))
    if (!parents.size) break
    if (parents.size !== 1 || seen.has([...parents][0])) { incomplete = true; break }
    cursor = [...parents][0]
    seen.add(cursor)
    chain.push(byId.get(cursor))
  }
  if (chain.length === 3 && relations.some(r => r.relation_type_key === 'RUNS_ON' && r.participants.some(p => p.draft_resource_id === cursor && p.participant_role === 'WORKLOAD'))) incomplete = true
  return {chain, incomplete}
}

function renderBackupGraph(source, resources, relations, links, selected, production, typeName) {
  if (!source) return '<p class="backup-graph-note">系统中还没有数据库资源。</p>'
  const {chain, incomplete} = productionChain(source, resources, relations)
  const link = links[source.resource_id]
  const hasBackup = !production && link?.state === 'configured'
  const execution = hasBackup ? resources.find(r => link.hostId && r.resource_id === link.hostId) : undefined
  const backupStorage = hasBackup ? resources.find(r => link.storageId && r.resource_id === link.storageId && isStorage(r)) : undefined
  const storageById = new Map(resources.filter(isStorage).map(r => [r.draft_resource_id, r]))
  const storages = new Map()
  for (const relation of relations) {
    if (relation.relation_type_key !== 'USES_STORAGE') continue
    const consumers = chain.filter(r => relation.participants.some(p =>
      p.draft_resource_id === r.draft_resource_id && p.participant_role === 'CONSUMER'))
    if (!consumers.length) continue
    for (const p of relation.participants) {
      if (p.participant_role !== 'PROVIDER' || !storageById.has(p.draft_resource_id)) continue
      const users = storages.get(p.draft_resource_id) || new Set()
      consumers.forEach(r => users.add(r))
      storages.set(p.draft_resource_id, users)
    }
  }
  if (backupStorage && !storages.has(backupStorage.draft_resource_id)) storages.set(backupStorage.draft_resource_id, new Set())
  const p = [70,365,660], nodes = [], paths = [], labels = []
  const place = (x,y) => 'left:'+(x/9.2)+'%;top:'+y+'px'
  const glyphs = {
    DATABASE:'<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5v13c0 4 16 4 16 0v-13M4 12c0 4 16 4 16 0"/>',
    CONTAINER:'<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3zM4 7.5l8 4.5 8-4.5M12 12v9"/>',
    STORAGE:'<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 13h18m-14 3h1m3 0h1"/>',
    HOST:'<rect x="3" y="3" width="18" height="8" rx="2"/><rect x="3" y="13" width="18" height="8" rx="2"/><path d="M6 7h1m-1 10h1m4-10h7m-7 10h7"/>',
  }
  const control = (resource, x, y, extra = '') => {
    const name = esc(resource.display_name || '未命名资源'), type = resource.resource_type_key
    const icon = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">'+(glyphs[type] || glyphs.HOST)+'</svg>'
    return '<button type="button" class="backup-graph-node '+extra+'" style="'+place(x,y)+'" data-topology-resource="'+esc(resource.draft_resource_id)+'" title="'+name+'" aria-pressed="'+(selected===resource.draft_resource_id)+'">'+icon+'<strong>'+name+'</strong><small>'+esc(typeName(type))+'</small></button>'
  }
  const caption = (text,x,y) => '<text x="'+x+'" y="'+y+'" text-anchor="middle">'+esc(text)+'</text>'
  chain.forEach((r, i) => {
    nodes.push(control(r,p[i],64))
    if (i) {
      paths.push('<path d="M'+(p[i-1]+190)+' 96 H'+p[i]+'" marker-end="url(#protection-production-arrow)"/>')
      labels.push(caption('运行于',(p[i-1]+190+p[i])/2,87))
    }
  })
  const notes = []
  if (incomplete) notes.push('其余承载关系请在完整生产拓扑查看。')
  else if (chain.length === 1) notes.push('未登记数据库的承载关系。')
  const index = execution ? chain.findIndex(r=>r.draft_resource_id===execution.draft_resource_id) : -1
  if (execution) {
    const x = index >= 0 ? p[index]+115 : 755
    const endY = index >= 0 ? 128 : 195
    if (index < 0) nodes.push(control(execution,660,195,'protection-node'))
    paths.push('<path class="protection-edge" d="M165 128 V153 H'+x+' V'+endY+'" marker-end="url(#protection-backup-arrow)"/>')
    labels.push(caption('备份执行于',(165+x)/2,150))
  }
  if (hasBackup) {
    if (!execution) notes.push(link.hostLookupFailed ? '备份执行主机读取失败，未展示执行关系。' : '备份执行端未关联到可见主机，未展示执行关系。')
    if (backupStorage && link.destination) notes.push('备份目录／仓库：'+link.destination)
    if (link.storageId && !backupStorage) notes.push('已关联的备份存储不在当前业务系统，未展示备份写入关系。')
    if (!link.storageId && link.destination) notes.push('备份写入：'+link.destination+'（未关联存储资产）')
  } else if (!production && link?.state === 'unavailable') {
    notes.push('备份配置读取失败，未展示备份关系。')
  } else if (!production && link?.state === 'empty') {
    notes.push('当前数据库尚未配置备份。')
  }
  const separateExecution = execution && index < 0
  const baseHeight = separateExecution ? 278 : execution ? 174 : 151
  const storageTop = Math.max(baseHeight, 182) + 32
  let height = baseHeight
  for (const [id, consumers] of storages) {
    const top = height === baseHeight ? storageTop : height
    const writes = id === backupStorage?.draft_resource_id
    const ordered = chain.filter(r => consumers.has(r))
    nodes.push(control(storageById.get(id),660,top,ordered.length ? '' : 'protection-node'))
    ordered.forEach((consumer, i) => {
      const n = chain.indexOf(consumer)
      const y = top + (writes ? 14 : 20) + i * 10
      const rail = 382 + n * 68
      paths.push('<path class="production-storage-edge" d="M'+(p[n]+70)+' 128 V'+(160+n*8)+' H'+rail+' V'+y+' H660" marker-end="url(#protection-production-arrow)"/>')
    })
    if (ordered.length) labels.push(caption('使用存储',604,top + (writes ? 7 : 13)))
    if (writes) {
      const y = top + (ordered.length ? 51 : 33)
      paths.push('<path class="protection-edge backup-storage-edge" d="M104 128 V'+y+' H660" marker-end="url(#protection-backup-arrow)"/>')
      labels.push(caption('备份写入',604,y-7))
    }
    height = top + 83
  }
  return '<div class="backup-graph-square" tabindex="0" role="region" aria-label="数据库与备份拓扑画布"><div class="backup-graph-stage" style="height:'+height+'px"><span class="backup-graph-lane" style="top:23px">生产 · 数据库承载</span>'+
    (separateExecution ? '<span class="backup-graph-lane" style="top:172px">备份 · 执行资源</span>' : '')+
    (storages.size ? '<span class="backup-graph-lane" style="top:'+(storageTop-26)+'px">存储资源</span>' : '')+
    '<svg class="backup-graph-edges" viewBox="0 0 920 '+height+'" preserveAspectRatio="none" aria-hidden="true"><defs><marker id="protection-production-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="m0 0 8 4-8 4z"/></marker><marker id="protection-backup-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path class="protection-arrow" d="m0 0 8 4-8 4z"/></marker></defs>'+paths.join('')+labels.join('')+'</svg>'+nodes.join('')+'</div></div>'+
    '<div class="backup-graph-legends"><span>实线：生产关系</span>'+((execution || backupStorage) ? '<span class="protection-label">虚线：备份关系</span>' : '')+'</div>'+
    notes.map(note=>'<p class="backup-graph-note">'+esc(note)+'</p>').join('')
}

globalThis.KBotAIOpsBackupGraph = { loadBackupLinks, backupAssetIds, productionChain, renderBackupGraph };
})();
