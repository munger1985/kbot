import assert from 'node:assert/strict'
import { test } from 'node:test'
import '../../ui/aiops/js/aiops-backup-resource-graph.js'
const { loadBackupLinks, backupAssetIds, productionChain, renderBackupGraph } = globalThis.KBotAIOpsBackupGraph

const r = (id, resource_type_key, display_name = id) => ({
  draft_resource_id: 'draft-' + id, resource_type_key, display_name,
  resource_id: id, system_resource_id: 'system-' + id,
  ...(resource_type_key === 'DATABASE' ? { database: { db_type:'ORACLE' } } : {}),
})
const db = r('db','DATABASE','ORCLPDB1 <prod>'), other = r('other','DATABASE')
const host = r('host','PHYSICAL_SERVER'), container = r('container','CONTAINER')
const repo = r('repo','STORAGE','/mnt/backup'), spare = r('spare','PHYSICAL_SERVER'), app = r('app','VIRTUAL_MACHINE')
const assets = [db, other, host, container, repo, spare, app]
const placement = (child,host) => ({relation_type_key:'RUNS_ON',participants:[
  {draft_resource_id:child.draft_resource_id,participant_role:'WORKLOAD'},
  {draft_resource_id:host.draft_resource_id,participant_role:'HOST'},
]})
const relations = [placement(db,container),placement(container,host)]
const backup = {can_edit_backup:true, settings:{
  tool:'RMAN_SSH', backup_directory:'/mnt/backup', backup_execution:{tool:'RMAN_SSH',ssh_host_id:'ssh1'},
}}
const linkRequest = async path => {
  if (path.endsWith('/db/oracle-ssh')) return {hosts:[{host_id:'ssh2',host_resource_id:'spare'},{host_id:'ssh1',host_resource_id:'host'}]}
  if (path.endsWith('/db')) return backup
  if (path.endsWith('/other')) return {settings:{tool:'RMAN_SCRIPT'}}
  throw Error('不应读取非数据库资源的备份计划')
}

test('只过滤有配置的源库和实际 SSH 绑定；目录同名不代表资产绑定', async () => {
  const links = await loadBackupLinks(assets,linkRequest)
  assert.deepEqual([...backupAssetIds(assets,links)],['draft-db','draft-host'])
  assert.equal(links.other.state,'empty')
  assert.equal(links.db.destination,'/mnt/backup')
  assert.equal(links.db.status,'未调度')
})

test('审批或查询失败不可推导绑定，未发布资源不发请求', async () => {
  const draft = {...r('new','DATABASE'),system_resource_id:undefined}
  const calls = []
  const links = await loadBackupLinks([...assets,draft],async path=>{
    calls.push(path)
    if (path.endsWith('/db')) return {...backup,can_edit_backup:false}
    throw Error('不可用')
  })
  assert.equal(calls.length,2)
  assert.equal(links.other.state,'unavailable')
  assert.equal(links.db.hostId,'')
  assert.deepEqual([...backupAssetIds(assets,links)],['draft-db'])
  const failed = await loadBackupLinks([db],async path=>{
    if (path.endsWith('/oracle-ssh')) throw Error('不可用')
    return backup
  })
  assert.equal(failed.db.hostLookupFailed,true)
  assert.equal(failed.db.hostId,'')
  const graph = renderBackupGraph(db,assets,relations,failed,'draft-db',false,v=>v)
  assert.match(graph,/备份执行主机读取失败/)
  assert.doesNotMatch(graph,/class="protection-edge"/)
})

test('承载关系使用图上角色；歧义不任选一个主机', () => {
  assert.deepEqual(productionChain(db,assets,relations).chain,[db,container,host])
  assert.deepEqual(productionChain(db,assets,[...relations,placement(db,spare)]),{chain:[db],incomplete:true})
  const noPlacement = {relation_type_key:'DEPENDS_ON',participants:relations[0].participants}
  assert.deepEqual(productionChain(db,assets,[noPlacement]).chain,[db])
})

test('点阵图保留实际资源节点、实线/虚线与生产筛选', async () => {
  const links = await loadBackupLinks(assets,linkRequest)
  const render = production => renderBackupGraph(db,assets,relations,links,'draft-db',production,v=>v)
  assert.match(render(false), /ORCLPDB1 &lt;prod&gt;/)
  assert.match(render(false), /备份执行于/)
  assert.match(render(false), /备份写入/)
  assert.match(render(false), /未关联存储资产/)
  assert.equal((render(false).match(/class="protection-edge"/g)||[]).length,1)
  assert.equal((render(false).match(/class="backup-graph-node/g)||[]).length,3)
  assert.equal((render(false).match(/data-topology-resource="draft-host"/g)||[]).length,1)
  assert.doesNotMatch(render(false),/data-topology-resource="draft-repo"/)
  assert.doesNotMatch(render(true),/备份写入|备份执行于|\/mnt\/backup/)
  assert.match(render(true),/运行于/)
})

test('已登记的独立执行主机保留自己的节点和备份关系', async () => {
  const links = await loadBackupLinks([db],async path=>path.endsWith('/oracle-ssh')
    ? {hosts:[{host_id:'ssh1',host_resource_id:'spare'}]} : backup)
  const graph = renderBackupGraph(db,assets,relations,links,'draft-db',false,v=>v)
  assert.match(graph,/data-topology-resource="draft-spare"/)
  assert.match(graph,/备份 · 执行资源/)
  assert.equal((graph.match(/class="protection-edge"/g)||[]).length,1)
  assert.equal((graph.match(/class="backup-graph-node/g)||[]).length,4)
})

test('承载主机的生产存储和数据库的备份存储可共用节点', async () => {
  const usage = {relation_type_key:'USES_STORAGE', participants:[
    {draft_resource_id:host.draft_resource_id,participant_role:'CONSUMER'},
    {draft_resource_id:repo.draft_resource_id,participant_role:'PROVIDER'},
  ]}
  const links = await loadBackupLinks([db], async () => ({
    settings:{tool:'PG_BASEBACKUP',backup_storage_resource_id:repo.resource_id},
  }))
  const graph = renderBackupGraph(db,assets,[...relations,usage],links,'draft-db',false,v=>v)
  assert.equal(links.db.destination,'平台备份仓库')
  assert.match(graph,/production-storage-edge/)
  assert.match(graph,/backup-storage-edge/)
  assert.equal((graph.match(/data-topology-resource="draft-repo"/g)||[]).length,1)
  assert.deepEqual([...backupAssetIds(assets,links)],['draft-db','draft-repo'])
})
