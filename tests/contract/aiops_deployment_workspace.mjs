import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
const context = {}
runInNewContext(readFileSync(new URL('../../ui/aiops/js/aiops-deployment-workspace.js', import.meta.url), 'utf8'), context)
const deployment = context.KBotAIOpsDeployment

const resource = (draft_resource_id, resource_type_key, extra = {}) => ({draft_resource_id, resource_id:draft_resource_id, display_name:draft_resource_id, resource_type_key, ...extra})
const db = (id, db_type = 'ORACLE', host = '') => resource(id, 'DATABASE', {database:{db_type, host, db_role:'UNKNOWN'}})
const host = resource('宿主', 'PHYSICAL_SERVER', {attributes:{address:'database-host.example.invalid'}})
const container = resource('容器', 'CONTAINER')
const storage = resource('存储', 'STORAGE')
const app = resource('应用', 'APPLICATION_SERVICE')
const name = value => value
const identifiers = () => { let id=0; return () => 'relation-' + ++id }

test('承载关系跟随显式选择；容器只带出宿主的地址，不新增数据库到宿主的直接边', () => {
  const oracle = db('Oracle')
  const rows = [oracle, host, container, storage]
  const uid=identifiers()
  let rels = deployment.setConnections(container, [], 'RUNS_ON', [host.draft_resource_id], rows, uid)
  deployment.applyCarrierDefault(oracle, container, rows, rels)
  assert.equal(oracle.database.host, 'database-host.example.invalid')
  rels = deployment.setConnections(oracle, rels, 'RUNS_ON', [container.draft_resource_id], rows, uid)
  assert.equal(JSON.stringify(deployment.connectedIds(oracle, rels, 'RUNS_ON')), '["容器"]')
  const focused = deployment.topologyModel(rows, rels, {}, 'focus', oracle.draft_resource_id, name, name)
  assert.equal(focused.edges.length, 2)
  assert.equal(focused.tiers.find(tier => tier.key === 'INFRASTRUCTURE').nodes.length, 1)
  oracle.database.host = 'vip.example.invalid'
  deployment.applyCarrierDefault(oracle, host, rows, rels, container)
  assert.equal(oracle.database.host, 'vip.example.invalid')
  assert.equal(deployment.capability(container), '仅拓扑')
})

test('生产存储和备份目的地可使用同一资产，不复制节点或混淆关系', () => {
  const oracle = db('Oracle')
  const rows = [oracle, host, storage, app]
  const uid = identifiers()
  let rels = deployment.setConnections(oracle, [], 'USES_STORAGE', [storage.draft_resource_id], rows, uid)
  rels = deployment.setConnections(app, rels, 'DEPENDS_ON', [oracle.draft_resource_id], rows, uid)
  const links = {[oracle.resource_id]:{state:'configured',storageId:storage.resource_id,hostId:host.resource_id,status:'未调度'}}
  const all = deployment.topologyModel(rows, rels, links, 'all', '', name, name)
  assert.equal(all.tiers.flatMap(t => t.nodes).filter(r => r === storage).length, 1)
  assert.equal(all.edges.filter(e => e.kind === 'backup').length, 2)
  assert.equal(all.edges.filter(e => e.kind === 'storage').length, 1)
  assert.equal(deployment.topologyModel(rows, rels, links, 'production', '', name, name).edges.length, 2)
  assert.equal(deployment.topologyModel(rows, rels, links, 'backup', '', name, name).edges.length, 2)
})

test('明确登记 MySQL 复制组：全部成员，无主从箭头，移除一个成员不丢失其他成员', () => {
  const a=db('mysql-1','MYSQL'), b=db('mysql-2','MYSQL'), c=db('mysql-3','MYSQL'), other=db('oracle')
  const rows=[a,b,c,other], uid=identifiers()
  const rels=deployment.setMysqlGroup(a,[b.draft_resource_id,c.draft_resource_id],rows,[],uid)
  assert.equal(rels[0].relation_type_key,'MYSQL_GROUP_REPLICATION')
  assert.equal(rels[0].participants.length,3)
  assert.ok(rels[0].participants.every(p => p.participant_role === 'MEMBER'))
  const model=deployment.topologyModel(rows,rels,{},'all','',name,name)
  assert.equal(model.edges.length,0)
  assert.equal(model.rac.size,3)
  assert.equal(deployment.dropResourceRelations(rels,new Set([c.draft_resource_id]))[0].participants.length,2)
  assert.equal(deployment.setMysqlGroup(a,[other.draft_resource_id],rows,rels,uid),rels)
})

test('候选关系明确待核对，拒绝的关系不进拓扑', () => {
  const a=db('<源>'), b=db('备库')
  const relation={draft_relation_id:'pair',relation_type_key:'DATA_GUARD',confirmation_status:'SUGGESTED',
    participants:[{draft_resource_id:a.draft_resource_id,participant_role:'PRIMARY'},{draft_resource_id:b.draft_resource_id,participant_role:'STANDBY'}]}
  const suggested=deployment.topologyModel([a,b],[relation],{},'all','',name,name)
  assert.equal(suggested.edges[0].pending,true)
  const html=deployment.topologyHtml(suggested,'')
  assert.ok(html.includes('待核对'))
  assert.ok(html.includes('&lt;源&gt;'))
  assert.equal(deployment.topologyModel([a,b],[{...relation,confirmation_status:'REJECTED'}],{},'all','',name,name).edges.length,0)
})
