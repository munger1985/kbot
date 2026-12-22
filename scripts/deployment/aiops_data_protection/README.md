# AIOps 备份执行位置：远程、裸机、VM 与 Docker

新建 Oracle 备份计划使用「生成脚本」或「SSH 定时执行」，按[新版 Oracle 服务端备份指引](../../../docs/operations/aiops-database-backup-pitr.md#oracle-服务端备份)准备执行环境。无需在 AIOps 配置 Oracle Home。下面的 Oracle 远程 RMAN 和专用 Worker 说明只供仍在运行的旧计划使用；旧计划不会自动切换。

## 旧计划：Oracle 19c 平台远程 RMAN

在通用 Worker 所在主机安装 Oracle 19c SQL*Plus 和 RMAN。安装目录须在 `/opt/oracle/` 下，包含 `bin/sqlplus`、`bin/rman` 和 `lib`；由系统管理员安装并保护，不对普通用户开放写入。Target 责任组有效成员在备份计划填写 Oracle Home、CDB Service Name/SID 与专用账号；路径和连接参数随计划入库，凭据由平台托管，不需单独登记客户端。若旧部署设置过 `[aiops.network_backup].oracle_home`，删掉该项并在计划中填写实际路径；不会从 TOML 读取计划。若目标要求 TCPS，仍在 `[aiops.network_backup]` 配置 `oracle_tns_admin` 和证书信任，不降级到 TCP；当前不代用诊断专用 TLS Profile。无需为每个源库部署 Worker、打开 SSH 或挂载 Docker Socket。

在 Oracle 端由 DBA 授权仓库：由指向批准绝对路径的 Oracle DIRECTORY 对象表达授权，直接向专用 SYSBACKUP 账号授予该对象 READ 与 WRITE（CDB 在 `CDB$ROOT` 授权）。页面只填写绝对路径、专用账号以及绑定 PDB 时所需的 CDB Service Name 或 SID；路径按 Oracle 进程（可能在容器内）所见填写。DIRECTORY 记录不创建目录或挂载 NFS，AIOps 不检测挂载类型或掉挂载。请 DBA 确认实际 Oracle 账号能写该路径、权限与空间满足要求。执行中写入失败会报告失败，不标记为成功。

仅远程全备。PDB 默认仅备绑定的 PDB；改备整 CDB 须在计划确认 DBA 授权，且平台执行端明确允许 `oracle_permit_cdb_from_pdb`（默认关闭）。Oracle 26ai 或继续使用本机方案时，仍遵循下文的源端模式及原有隔离演练约束。

## PostgreSQL 16/17/18 与 MySQL 5.7/8.4：使用平台远程全备

这两条路径使用现有通用 AIOps Worker，不登记源端 Worker、不挂接目标数据卷或 Docker Socket。DBA 按实际 Worker 来源地址放行专用身份。执行端按 Target 版本分别查找 PostgreSQL 的 `psql`、`pg_basebackup`、`pg_verifybackup`、`pg_waldump`、`pg_controldata`（默认 `/usr/lib/postgresql/<16|17|18>/bin`），以及 MySQL 的 `mysql`、`mysqldump`（5.7 默认 `/opt/mysql57/bin`，8.4 LTS 默认 `/opt/mysql84/bin`）。自动发现不等于已打包；未提供匹配工具时预检会拒绝。平台如需覆盖工具目录，可在 `[aiops.network_backup]` 配置对应的 `postgresql_bin`、`postgresql17_bin`、`postgresql18_bin`、`mysql_bin` 或 `mysql84_bin`；不把这些部署路径交给备份计划操作者。

PG/MySQL 的新计划默认使用平台仓库，不填备份目录。部署默认根为 `/var/lib/kbot/aiops-backups`；平台数据目录须由 Worker 用户可写，且多副本须挂载同一持久仓库。Worker 在默认根下为每个数据库资源建立私有子目录，拒绝符号链接。旧计划可保留原来批准的自定义目录；清空目录可切回平台仓库，切换需重新预检。平台仍可通过 `[aiops.network_backup]` 覆盖工具和仓库边界，不登记任何 Target 或计划。

容器内的 `127.0.0.1` 指 Worker 自身，不一定是宿主机。真实连接读取 Target：PG 使用实例 TCP 地址；MySQL 还须明确登记业务库名。平台不因客户端未安装发起容器操作或自动降级工具。

- PostgreSQL 支持无额外表空间的单实例主库；预留物理复制连接、复制槽、WAL 和解包峰值空间。为专用账号授予 `REPLICATION`，仅放行实际执行端来源。仓库不会写到源库报告的表空间路径。
- MySQL 支持 InnoDB 的单库快照，不提供物理整实例备份，Binlog PITR 尚未接通。在线导出期间 DBA 应避免目标库 DDL。完整导出包含视图、触发器、事件和例程；5.7 使用 `mysql.proc` 只读权限，8.4 使用直接授予的 `SHOW_ROUTINE`。
- 这些产物暂不接入自动恢复演练。下文的源端模式仍用于现有本机计划、其他版本及尚未接入远程仓库授权的 Oracle。

计划由中心 API 管理；读取工具、源数据、套接字和备份仓库的是已登记的专用 Worker。两端沿用现有 AIOps 服务、数据库和凭据托管；此方案适用于同一可信部署，不是面向不可信网络的远程执行接口。中心 API 不需要 Oracle Home、数据库源码卷或 Docker Socket。

有 AIOps 使用权限的用户，仅能编辑并保存自己所属责任组的 Target 备份计划；Target 未分配有效责任组时不可编辑。启停调度仍需 Target 管理权限。执行环境须由 DBA 隔离，仅授予该环境获准源库的本地访问权限；不要在相互不信任的租户之间共享具备源库访问权限的执行环境。

## 配置中心与 Worker

按已确认的自动注册方案，先更新平台自身 Schema，再授权和启动 Worker。Oracle 新建环境使用 AIOps Schema 65；Schema 64 的现有环境使用 [64 → 65 升级脚本](../../database/oracle/operations/apply_aiops_schema_65.sql) 增补注册表。无需重建 AIOps 或回填旧手填 ID。

1. 为源端 Worker 准备独立的 [部署 TOML](backup-worker.toml.example)：只设置 `protection_backup_only`、原生工具路径及允许访问的本机目录，不设置备份 Worker ID。开启专用模式却没有工具环境时，进程启动失败，不会变成通用 Worker。中心 API 不配置备份执行清单。
2. 由站点管理员在升级 Schema 后，通过数据库管理环境授权注册。为每个位置准备独立的 32 字节随机 Secret，编码为 64 位小写十六进制，通过 `KBOT_AIOPS_BACKUP_WORKER_TOKEN` 注入；不要把值写进 TOML、命令参数、日志或计划。用现有平台部署配置手动执行一次 `python -m aiops_agent.commands.enroll_backup_worker --name 'Oracle 备份机' --domain-id <资源域ID>`。平台自动生成 Worker ID 并写入数据库；把同一个 Secret 注入执行端，每次启动自动找到该身份。正常退出释放租约，异常退出后最长等待 75 秒，同一个身份不能同时被两个进程占用。
3. 在数据保护 → 备份计划与设置选择数据库，从「执行位置」列表选择已上线的 Worker，再填写源实例及仓库参数。资源已绑定的 Target 直接从数据库读取，不重复登记。在线只表示进程已报到；预检还会读取并比对源实例、工具和仓库，保存通过核验的身份。允许通过 PDB 绑定备整库，仍需 DBA 授权和执行环境放行。
4. 配置 Worker 访问同一 AIOps 元数据存储与现有凭据解密所需的 Secret。沿用服务部署的 Secret 注入，只授予可信执行环境，不对容器网络公开元数据库或探针。备份与隔离恢复演练使用不同执行位置。
5. 已保存的旧手填 ID 不作为后备来源；升级后从列表重新选择执行位置、保存并预检。改绑不需要更改中心配置或重启 Worker。历史运行和已有备份文件不删除。

## 裸机或 VM

在数据库原生工具能访问实例、源数据及仓库的环境，以 DBA 授权的非 root 专用 OS 身份运行现有 Worker 入口：

```sh
KBOT_CONFIG_FILE=/etc/aiops/backup-worker.toml /opt/aiops-venv/bin/python -m aiops_agent.entrypoints.worker
```

上面是启动方式示例：解释器用部署好的 AIOps 环境。生产由站点现有进程管理工具守护。没有要求将工具安装到中心 API 主机。

## Docker / Compose

- **Oracle**：让 Worker 在 DBA 管理的 Oracle 执行环境里工作。最直接的是用已具备对应版本 SQL*Plus/RMAN 和 AIOps Python 运行依赖的 Oracle 容器镜像，在同一容器里以已授权的非 root OS SYSBACKUP 身份守护该 Worker。通过已有容器进程管理启动同一个 `python -m aiops_agent.entrypoints.worker` 入口。原始 Oracle 镜像如果没有 AIOps 依赖，需要先准备执行镜像；不在运行中的现有数据库容器临时安装。经 DBA 验证确实具备等价 Oracle 本地连接条件的隔离容器也可作为执行位置；仅加入相同 Docker 网络不构成等价。绑定 PDB 时在登记中填真实 `pdb_guid`；选择整库还需显式授权，PDB 备份需本地 Undo。
- **PostgreSQL / MySQL**：可在具备匹配工具的获准容器中运行同一 Worker。按现场挂载数据库工具需要访问的源数据和本地套接字，源数据挂载尽可能只读；pgBackRest 的配置及数据路径需与数据库报告一致，XtraBackup 的版本、套接字及服务器 UUID 必须匹配。不能用仅有 TCP 连接的普通容器代替。
- **仓库**：为 Worker 与数据库工具提供独立、持久、可写的已登记仓库。不能把备份留在容器可写层；本期复用原适配支持的 POSIX 目录或 pgBackRest 已配置的本机 repo1，不把任意对象存储 URL 当成路径。挂载和路径按工具实际运行的容器内视图填写。恢复演练使用单独的只读介质挂载与空目标环境。
- **边界**：中心不挂载 Docker Socket，不开 SSH 或自由命令转发。容器启停和周期管理由运维完成；重建 Worker 保留同一授权执行位置时复用原 Secret，无需填写 Worker ID。不得仅凭容器名称判定连接的是同一数据库。

## 页面结果与现场验收

手动启用和业务系统重新上线选择恢复计划，都写入同一类备份预检请求。页面显示「待预检」，通过后才排定下次时间。只读预检独立轮询，不必等同一 Worker 上正在进行的备份结束。两分钟未收到结果会拒绝该次请求，提示检查执行端是否在线及配置是否一致；超时并不证明 Worker 已离线。恢复执行端后重新发起，不补跑过期预检。未配置执行位置与执行端报告仓库不可用、身份不符、工具缺失等是不同结果。

现场分别用裸机/VM 和 Docker 测试源库确认预检、到点执行、持久化产物和工具读回，并确认另一位置不能认领、取消/超时不启用、执行结果不明不重复写入。Oracle PDB 与授权整库分别验收；PDB 产物不进入现有整库演练。本轮只交付代码和部署样例；Kubernetes Operator、云托管以及集群切换策略不属于首期已支持能力。
