# AIOps Agent Oracle Schema

本轮规范为 Schema 60（`aiops-oracle-v60-exadata-oem`），新增 Exadata 确认成员与资源诊断报告。
不提供旧数据的通用迁移或回填；旧 Schema 不能直接运行新版代码，部署前须单独安排切换。
下文历史升级仅用于对应版本，不能直接升级到 60；保留配置的重建也只适用于同版表结构。

本目录当前拥有 AIOps 服务的 102 张表和 10 个只读视图，按以下顺序在空 Schema
一次性执行：

1. `001_ops_roots.sql`：Target、Policy、Agent Binding、Monitor Source；
2. `002_ops_runtime.sql`：Event、Alert、Run、Task、Artifact、Run Event；
3. `003_ops_change.sql`：Proposal、HITL、Approval Token、Execution；
4. `004_ops_inspection.sql`：Inspection Plan/Fire、Report；
5. `005_ops_messaging.sql`：Inbox、Outbox；
6. `006_ops_fks_views.sql`：循环外键、函数唯一索引和 APEX 投影；
7. `007_ops_agents.sql`：私有 Agent、版本和资源绑定；
8. `008_ops_conversations_reports.sql`：Turn、Skill调用、证据、回答块、对话和报告模板；
9. `009_ops_workload.sql`：MySQL/PostgreSQL工作负载快照、指标和活动采样；
10. `010_ops_knowledge.sql`：运维知识资产、版本、受控标签、适用范围、来源、索引引用和审核记录；
11. `011_ops_recovery.sql`：数据库组件恢复目标、数据库类型化恢复坐标和人工恢复演练记录。
12. `012_ops_work_items.sql`：DBA 工作项、发生记录、资源关联和审计活动。
13. `013_ops_resource_governance.sql`：共享只读资源池与执行租约的结构。
    `../bootstrap/aiops/resource_pool.sql` 单独初始化基础设施策略：默认全局8、Target2、
    来源4、清理宽限30秒。规范 DDL 不混入种子数据；部署初始化、升级和生成重建工件
    均接通此初始化步骤，幂等保留已有额度，不随 Worker/Executor 进程数相乘。
    手工执行全部十五份规范 DDL 后，还须执行该资源池初始化 SQL；不需要重置管理员。
14. `014_ops_knowledge_ingestion.sql`：应用自有知识入库及相关对象。
15. `015_ops_exadata.sql`：Exadata 整机确认成员快照与独立只读诊断报告；不改数据库任务。

`011_ops_recovery.sql` 为保护运行到保护计划的外键提供普通非唯一索引
`IX_OPS_PROT_RUN_RESOURCE (RESOURCE_ID)`。原始 4.2 离线安装在 DDL 执行完后，
可能因缺少该索引停在 `SCHEMA_VALIDATION`；已确认缺失的现场可由同一 Schema
所有者单独执行以下语句，不重建表、不清库，也不修改业务数据：

```sql
CREATE INDEX IX_OPS_PROT_RUN_RESOURCE
    ON KBOT_OPS_PROTECTION_RUN (RESOURCE_ID);
```

Oracle DDL 自动提交。补索引不代表完整安装已完成；必须重新通过 Schema 校验，
再继续尚未完成的 Prompt、平台/App 基础数据和随机初始账号初始化。
不要重跑要求空库的初始化入口，不要手动把安装状态改成成功，
也不要为了修复此索引执行下文的全量重建脚本。

仅在完整且匹配的 Schema 59 基线上，可于停机备份后执行
`../operations/apply_aiops_schema_60.sql`，新增上述两表并更新版本视图，不回填既有绑定。
脚本在创建前检查版本，但版本号不能代替完整 Schema 验收；旧 Schema 57 或其他漂移环境
不能直接执行它。Oracle DDL 隐式提交，若中断应保持停机、核查已创建对象后安排恢复，
不能假设自动回滚或盲目重跑。本次开发未执行该脚本。

从 Schema 50 升级时执行 `../operations/apply_aiops_schema_51.sql`。升级仅新增两表、
三个非唯一索引、初始配额行和版本视图，不修改既有运行、目标权限或业务数据。
升级前停止全部 AIOps 进程并备份；不能先运行新执行器再补表。配额缺失时准入失败关闭。

从 Schema 51 升级时执行 `../operations/apply_aiops_schema_52.sql`，新增 Run/Task 共八列，
持久化人工等待预算与审批续跑标记。必须先完成或取消旧运行再停机备份；
不能猜测旧请求的剩余预算，不提供新旧预算双读兼容，也不改变目标库权限。

从 Schema 52 升级时执行 `../operations/apply_aiops_schema_53.sql`，只将报告来源主键
扩展为 `(REPORT_ID, OPS_RUN_ID, SOURCE_ARTIFACT_ID)`，保留全部既有报告与来源行。
同一 Run 的调查、计划、执行回执及验证结果须分别保存，不能按 Run 去重吞掉来源。
停机备份后执行；Oracle DDL 隐式提交，如中断保持停机并重跑同一升级脚本，勿执行重建。

需要丢弃旧 AIOps 数据并重新部署时，停止 AIOps API、Worker、Scheduler，备份
需要保留的数据，然后用 KBot Schema 所有者执行
`../generated/aiops_agent/rebuild_aiops_schema.sql`。它会
直接删除 `KBOT_OPS_%` 表与 `KBOT_V_OPS_%` 视图，再内嵌执行上述十五份规范 DDL，避免
维护第二份建表定义。

在 SQL Developer 中打开该文件，确认当前连接是目标 KBot Schema，然后使用
Run Script（F5）执行。不要使用 Run Statement（Ctrl+Enter）。重建文件已经内嵌
全部十五份规范 DDL，不依赖 SQL Developer 的工作目录或其他 SQL 文件。脚本会先确认
共享的 `KBOT_PLATFORM_DOMAIN(DOMAIN_ID)` 与
`KBOT_MANAGED_CREDENTIAL(CREDENTIAL_ID, DOMAIN_ID)` 父键可用，再删除旧 AIOps
对象；结束时会按 Manifest 精确核对对象名称和 Schema 60 关键完整性合同。

此前由 `initialize_aiops.py` 创建的 `aiopsadmin`、`aiops_portal` Domain、AIOps
权限/角色/成员关系以及 `diagnosis-cases` 固定 KC Collection 位于共享平台/KC 表；用户创建的运维知识库各自拥有独立 KC Collection，
不会被本脚本删除，重建后无需再次初始化。不要无意中重复执行初始化脚本，因为它
会把 `aiopsadmin` 恢复成代码内置的初始密码。重建成功后确认
`KBOT_V_OPS_SCHEMA_VERSION` 返回 `AIOPS / 60 / aiops-oracle-v60-exadata-oem`，再启动 AIOps
服务并检查 `/readyz`。Schema 验收由部署脚本负责，不放入 readiness。

`schema_manifest.json` 是部署与 Entity 对齐的机器可读契约。版本、列和约束只在
部署/验收脚本中校验；应用启动、readiness 和业务请求不得探测自身 Schema，
不得执行 DDL、补列或调用 `create_all()`。APEX 只能读取 `KBOT_V_OPS_*`，
所有状态迁移仍通过 API Command 完成。

Schema 63 在 `KBOT_OPS_BUSINESS_SYSTEM` 增加可空的 `RTO_SECONDS` 和 `RPO_SECONDS`。
从 Schema 62 更新时，备份并停止 AIOps 写入后，由 DBA 执行
[`apply_aiops_schema_63.sql`](../operations/apply_aiops_schema_63.sql)。
升级不复制旧库级目标，也不更改保护计划或已生成的报告；业务目标在系统表单重新填写。

Schema 64 移除恢复档案中的两列旧目标，档案和演练实测值保留。从 63 升级使用
[`apply_aiops_schema_64.sql`](../operations/apply_aiops_schema_64.sql)，不回填。

Schema 65 新增备份 Worker 授权注册与心跳租约表。从 64 升级使用
[`apply_aiops_schema_65.sql`](../operations/apply_aiops_schema_65.sql)，不删除现有保护计划、历史或产物。

从 Schema 45 升级时执行 `../operations/apply_aiops_schema_46.sql`。该脚本创建受控标签表，
为知识版本增加标签分析结果，并把知识范围关联到稳定标签 ID；执行前必须先备份并停止 AIOps 写入服务。

从 Schema 46 升级时执行 `../operations/apply_aiops_schema_47.sql`。该脚本创建 Domain 级运维
知识库和 Agent 多选绑定表，并把既有运维知识、诊断 Agent 版本及固定知识问答 Agent 迁移到
默认运维知识库；执行前必须先备份并停止 AIOps 写入服务。

从 Schema 47 升级时执行 `../operations/apply_aiops_schema_48.sql`。该脚本增加知识问答 Agent
回答模型绑定列；升级后需要在管理页完成模型配置。

从 Schema 48 升级时先执行 `../operations/apply_aiops_schema_49.sql`，再执行
`../operations/apply_aiops_schema_50.sql`。已处于 Schema 49 的环境只执行后者。Schema 50
仅删除旧固定知识问答 Agent 的 Domain 绑定与知识库关联表，不读取、迁移或覆盖
`KBOT_OPS_AGENT_VERSION_KNOW_BASE` 中统一 Agent 版本的知识库绑定。

需要重建且必须保留已配置的监控源和运维目标时，在完整匹配的 Schema 60 基线经备份后使用
`../generated/aiops_agent/rebuild_aiops_preserve_sources_targets.sql`；它不是跨版本升级或失败后的通用恢复脚本。该文件同样在
SQL Developer 中使用 Run Script（F5）执行，会保留下列配置数据并重建全部 AIOps
对象：

- `KBOT_OPS_TARGET`：运维目标及其 Managed Credential 引用；
- `KBOT_OPS_TARGET_FACT`：人工确认或发现的目标事实；
- `KBOT_OPS_DIAGNOSTIC_SOURCE`：监控源、Webhook 和能力配置；
- `KBOT_OPS_RESOURCE_SOURCE_BINDING`：资源与监控源的定位和能力绑定；
- `KBOT_OPS_EXADATA_INVENTORY`：Exadata 绑定已确认的成员与摘要；
- `KBOT_OPS_BUSINESS_SYSTEM`、`KBOT_OPS_MANAGED_RESOURCE` 及资源拓扑表；
- `KBOT_OPS_RECOVERY_PROFILE`：数据库组件当前及历史恢复目标版本。

恢复后，脚本会为仍未归属组件的历史 Target 各自补建一个业务系统和数据库组件；
已经属于 RAC、Data Guard 或复制拓扑的 Target 保持原归属，不会重复生成组件。

策略、Agent、巡检计划、运行、任务、报告、对话、证据、消息和审计等其他 AIOps 数据
不会恢复。脚本在删除旧表前创建 `KBOT_KEEP_AIOPS_%` 临时备份表，按显式列名恢复并核对
行数；只有 Schema 和数据边界全部验证通过后才删除临时备份表。若执行中途失败，不要删除
这些临时表，应先根据 SQL Developer 报错修复或人工恢复。
