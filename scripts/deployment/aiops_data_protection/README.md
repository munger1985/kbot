# AIOps 备份执行位置：远程、裸机、VM 与 Docker

## 数据保护容器部署架构（已确认，开发中）

**交付状态：** 远程全备可由通用或独立 Python Worker 调用本机工具。已有的源端原生备份 Worker（`protection_backup_only`）不是下图中的远程执行容器。独立镜像、按引擎分派任务和隔离恢复链路尚未完成交付；现有安装包不会自动部署这些容器。下文“Oracle 客户端 RMAN”起说明当前配置。

```text
KBot / Ammolite 数据保护中心（策略、调度、任务状态、告警与报告）
  ├─ 备份任务 → Oracle Worker     → Oracle Net → 源库 RMAN 通道 → 独立仓库
  ├─ 备份任务 → PostgreSQL Worker → 复制协议 → Worker 写入持久仓库
  ├─ 备份任务 → MySQL Worker      → 数据库协议 → Worker 写入持久仓库
  └─ 演练任务 → 隔离 Restore Worker → 只读使用备份副本 → 空白演练环境
```

### 镜像和运行边界

- 按数据库类型和工具版本按需部署。一个远程备份 Worker 可服务多个获授权且版本兼容的目标，不要求每个数据库都安装代理。主服务镜像不内置备份工具，宿主机无需另装 Oracle Client。
- Oracle Client、SQL*Plus、RMAN 和执行程序放在同一 Worker 镜像内，由非 root 进程直接调用。不另设纯 Client 容器，不使用 SSH、特权容器或 Docker Socket。19c 与 26ai 分镜像，分别使用 `/opt/oracle/client19` 和 `/opt/oracle/client26`。软件树由 root 管理，运行时只读。
- Oracle 19c 计划以 Oracle Linux 8 和匹配的 RU 为基础，构建前核对认证矩阵及许可。由用户提供获授权的完整 Client 安装介质，在私有环境构建；安装包不入库，不公开分发含 Oracle 软件的镜像。
- PostgreSQL 远程全备使用同大版本的 `pg_basebackup` 和 `pg_verifybackup`；MySQL 远程逻辑全备使用匹配版本的 `mysqldump`。已有 pgBackRest、XtraBackup 本机计划仍需源端数据访问权限，不能靠开放数据库端口替代。
- 每个执行角色独立注入运行所需的 Secret。目标、凭据引用、计划、任务分配与结果由平台管理，不写入镜像或部署 TOML。备份 Worker 仅领取备份任务，不执行恢复。

### 数据流与隔离恢复

Oracle Worker 通过 Oracle Net 以专用 SYSBACKUP 身份发起备份，**写入备份片的是源库进程**。例如把独立存储 `/mnt/backup/oracle` 挂到 Oracle 数据库容器的 `/backup/oracle`，则计划填写 `/backup/oracle`。只挂到 Worker 无效。PostgreSQL 和 MySQL 远程全备则把持久仓库挂到对应 Worker；容器重建后仍须可读。

**禁止在生产库原地恢复。** 用户提供版本匹配、存储独立的空白演练环境；Oracle 还需准备数据库软件和辅助实例。Restore Worker 使用独立身份，网络禁止访问生产库，不注入生产凭据，不挂载生产数据卷。仅向演练侧提供只读备份副本，恢复数据写入新的演练卷；Oracle 备份片须对辅助实例可读。

执行前必须核验源与目标身份、目标为空、网络和存储隔离。任一项无法确认即拒绝执行，不回退生产端。工具读回成功只说明备份可读，不能代替隔离环境的实际恢复与数据核验。

## 本机功能验证与隔离恢复（开发版）

开发阶段运行 Python Worker，不要求打包容器。Ammolite 由用户在本机手测；KBot4 保持接口和行为对齐，部署到 kbotdev 后再实测。被备份的库可运行在 Docker 内。此处不是生产镜像安装步骤，也不代表实库验收通过。

### 备份端

使用原有 `aiops_agent.entrypoints.worker` 入口。默认通用进程仍执行网络全备。若要分进程，在独立远程备份进程设置 `[aiops.worker] network_backup_only = true`，并在通用进程设置 `network_backup_enabled = false`；两者分别使用各自的配置文件。保留通用进程负责超时核实与报告。不要同时启用 `protection_backup_only` 或加载演练配置。远程进程共用平台队列，应装齐获准目标的工具，不要启动工具能力不一致的副本。

1. 选择数据库，保存专用凭据与范围。可设置保留天数，到期仅提醒，不自动删除。执行「检查环境」再「立即全备」，首次无需周期和演练环境。匹配当前绑定的全备校验通过后才允许启用周期。
2. `[aiops.network_backup]` 的 `minimum_free_bytes` 是管理员按峰值设置的剩余容量下限，不是自动容量估算；PG 应预留归档与解包双份空间另加 WAL。Oracle 源端写盘仍需 DBA 核对空间和配额。
3. Oracle 整库演练必须在**备份前**把数据库端备份目录另行只读挂载到备份执行端，并将 `oracle_media_root` 指向该只读挂载。计划目录仍是数据库进程看到的绝对路径。未配置只读挂载时可做 RMAN 读回，但没有逐片内容摘要，不能作为指定演练介质。PDB 单独备份与手工回执均不能替代整库介质。
4. 「备份集」按已校验的运行产物独立查询，不从最近任务推算。任务处于「状态未确认」时禁止重试；授权人员核实外部进程、RMAN 作业和介质均已停止变化后提交停止工单号，另一名有权限的责任组成员独立核对后按失败结案。系统记录两人和时间，不代查工单系统，不能凭工单把任务标成功。

### 演练端

仅在独立演练机或专用演练容器运行原 Worker 入口。使用现有 `[aiops.local_drills."<资源 UUID>"]` 登记专用执行位置。按实际配置提供 `source_target_id`、`machine_id`、`os_user`、`destination_key`、`drill_root`、`backup_root`、`required_free_bytes` 和非空 `verification_objects`。业务计划在页面绑定目标引用，不能输入脚本或连接串。身份独立保管，不向演练端提供源库账户。演练根目录及其空子目录须由非 root 专用 OS 账号独占；备份区只读且独立，根目录下直接可见 aiops-运行ID 目录或对应 Oracle 文件前缀。

| tool | 演练机准备 | 核验 |
| --- | --- | --- |
| RMAN_REMOTE | Oracle 服务端软件，`oracle_home`、`oracle_sid`、`auxiliary_database`，专用 NOMOUNT 实例、辅助密码文件、本地 OMF 和空 data | 逐片 SHA-256，复制选中片，无源连接 DUPLICATE，文件路径、SCN、指定 OWNER.TABLE 非空；仅核验辅助实例后关闭 |
| PG_BASEBACKUP | `postgres_bin`、`executable`（登记同版 pg_verifybackup）、`system_identifier`、`verification_database`、空 data 和 run，不运行 initdb | 只读清单和 WAL、复制后复验、独立配置和 socket；备份内须有独立验证角色，可读控制信息及指定 schema.table |
| MYSQLDUMP | `mysqld_executable`、`executable`（mysql）、`server_id`、`verification_database`、空 data 和 run | 单库 SQL 摘要、临时实例、仅本地 socket，导入出错即失败；核对对象清单和指定库表非空 |

### 指定全备演练操作（2026-12-22 更新）

1. 先完成指定资源的备份计划和全备。Oracle 确认备份时已有逐片摘要、SCN、DBID 和完整片清单。仅备份集已校验不代表具备恢复资格。备份机和演练机均不得把备份根映射到生产数据卷。
2. 演练环境参考 [restore-worker.toml.example](restore-worker.toml.example)，作为独立进程的配置覆盖，不与主 API 或网络备份进程共用。一个 Worker 每个资源只配置一个本机执行边界，环境编码在资源内唯一。不同位置分别部署，严禁对同一目标配置多个别名。verification_objects 是管理员批准的表范围，实际规则和授权归库。Oracle 实例审计及诊断目录须位于 drill_root 下但在 data 之外。控制文件位于 data 下，初始为空，诊断及密码文件预先准备；26ai 用匹配 Server Home。Docker 可与源库共用宿主机，须按下节准备独立容器。
3. 由独立基础设施核验方按下节提供真实证明。演练端使用现有 python -m aiops_agent.entrypoints.worker。按资源上报状态，20 秒一次，90 秒未收到心跳显示离线。演练资格不以心跳代替隔离证明。管理员在「恢复演练 → 环境管理」核对实例、目录、容量、授权对象后授权；登记信息改变须重新授权。授权只用于当前资源。
4. 从备份集选择指定全备或从工作台新建。选择就绪环境、逐表设定最低行数（0=表存在，1=非空，最高 100 万），使用演练专用凭据，选择确认后立即执行或带时区的单次时间。保存不执行。执行预检检查环境、实际介质、身份及工具；在页面确认目标后才预留和调度。预检两分钟，待确认五分钟；过期须重检。大介质需考虑校验时间。预检时不得用最近备份替代指定 ID。
5. 演练现场在写入前和关键阶段重查。预留可取消；运行中的停止请求仅在下一安全检查点处理，不等同于工具已停止。写入状态未确认时保留互斥，不自动清理、补跑或解除占用。核对正式报告中的备份 ID、恢复坐标、各阶段、对象及关停记录。恢复用时不等于生产 RTO，未知 RPO 不推算。演练后由 DBA 按数据安全要求处置现场，另备空环境后再次预检。

### 同宿主 Docker 演练

- 使用另一个专用容器，本地演练 Worker 和演练实例在该容器内运行。配置容器内有效的 /etc/machine-id、专用用户和独立空数据卷。Oracle 只准备 NOMOUNT 辅助实例，PG/MySQL 不预建数据库；关闭镜像默认自动建库。不要把已有实例中的空库当作空环境。
- 不挂载生产数据、生产 socket 或 Docker Socket，不用特权模式或宿主网络；仅允许必要的控制面通信。只读介质与恢复写入区仍须满足下述卷及设备隔离条件。核验方须检查实际挂载映射与网络策略，不能只比较卷名、容器名或端口。
- 在下述 v1 证明顶层和每个同宿主 production 条目中提供 `docker_id`（64 位小写十六进制完整 ID）、`boot_id`、`net_namespace`、`mnt_namespace`、`pid_namespace`、`ipc_namespace`。核验方从运行时关联容器 ID 和进程，按 /proc/<容器进程PID>/ns/{net,mnt,pid,ipc} 采集 inode 正整数。host_chain 使用同一套底层宿主标识，不填容器 ID。
- 同宿主双方 host_chain 集合与内核 boot_id 须一致，容器 ID 和四类命名空间须分别不同；允许 machine_id 相同。发布和执行时均复核本进程命名空间，发布命令也须在演练容器内由受信管理员运行。任一主备无法核实则拒绝。不同 VM 仅共享底层宿主不适用此例外。

### 独立核验方发布入口

支持下节 v1 证明直接交付，或使用一次性命令 `python -m aiops_agent.commands.publish_drill_evidence <资源UUID>`。后者由受信任的管理员在演练节点同一挂载和网络命名空间中执行，不能交给演练 Worker。预先建立 root 管理且普通用户不可写的 /run/aiops-drill-inventory 和 /run/aiops-drill-evidence；输入为前一目录下的 <资源UUID>.json。输入与下节 v1 相同，仅把 directories 换成 mounts 对象：root、data、repository 三个键各含 path（绝对路径）、device、inode（两个整数），分别来自核验方对已批准卷的实测。发布器核对本机身份、启动 ID、网络命名空间和实际目录/只读属性，原子发布到后一目录，不延长原始有效期。独立核验方必须持续刷新；不得用样例、自填 ID、仅更改时间戳或生产账号代替资产及网络核验。该命令不负责发现虚拟化、SAN、云网络或配置防火墙。未接入可信资产清单时拒绝演练。

### 隔离证明的信任边界

执行端只消费由独立基础设施核验方提供的证据，**不采集或签发生产资产清单和防火墙策略**。没有可信核验方时保持禁止恢复；不能用页面确认、手工填写布尔值或仅凭容器名称替代。生产主备资产、底层卷或网络策略变化时，核验方应立即撤销证据并停止授权。

证据接口：`/run/aiops-drill-evidence/<资源 UUID>.json`，文件与父目录必须由 root 管理，组和其他用户不可写、不可为链接。版本 1 由核验方在执行端可信边界内原子发布并刷新，最长 300 秒。应用在预检和写前重新核对：

- 授权范围：`version`、`purpose=isolated-restore`、`scope`（字符串化 domain_id，Ammolite 另含 tenant_id）、`resource_id`、`target_id`、`destination`、`os_user`、`issued_at` 和 `expires_at`（Unix 秒）。
- 本地实测：`machine_id`、`boot_id`、`net_namespace`（网络命名空间 inode）、`directories`（依次为演练根、data、备份根的设备号与 inode 对）。
- 外部核验：`inventory_complete`、`dedicated`、`network_policy=deny-production-egress`、`host_chain`、`write_volumes`、`repository_volumes`、`production`（逐个主备资产的 role、machine_id、host_chain、data_volumes）。核验方须使用归一化宿主和物理卷标识，包含 PRIMARY；同宿主未通过上述容器核验、生产数据卷重叠、证据缺失或过期均拒绝。

## Oracle 客户端 RMAN（19c / 26ai）

新计划默认使用平台 Worker 的 SQL*Plus 和 RMAN，通过 Oracle Net 连接单实例主库。平台端须实际具备 bin/sqlplus、bin/rman 和 lib；仅安装 Instant Client Basic 或 Python 驱动不够。安装目录位于 /opt/oracle 下，默认要求路径及软件树由 root 管理且普通用户不可改写，符号链接限于可信目录内。按版本选择以下部署配置（示例为默认值）：

```toml
[aiops.network_backup]
oracle19_home = "/opt/oracle/client19"
oracle_permit_cdb_from_pdb = false
oracle26_home = "/opt/oracle/client26"
```

Worker 按目标数据库版本选择客户端，不在两个版本间回退。19c 和 26ai 可安装在同一开发机的不同 Oracle Home，分别提供 `bin/sqlplus`、`bin/rman` 和 `lib`。26ai 客户端可能显示 `Release 23.0` 和完整的 `Version 23.26.x`，不能只凭 `Release 23` 判断。只安装 19c 时可继续备份 19c；26ai 计划在缺少匹配工具时会停在预检。修改路径后重启对应 Worker，无需重新初始化数据库。

仅限本机开发：在运行时 TOML 的 `[aiops.network_backup]` 下显式设置 `oracle_allow_dev_user_home = true`（默认 `false`），可使用当前非 root Worker 账号安装的客户端。仅对对应版本的 `oracle19_home` 或 `oracle26_home` 生效；其他计划路径仍按 root 整树校验。检查父目录、工具、动态库和网络配置等运行依赖，不要求安装器、文档和静态归档只读。运行依赖不得由组或其他用户写入，库别名仅限同目录。此模式信任该开发账号，不适用于共享或生产环境。非开发环境启用时配置校验失败。

已有远程计划显式指定的客户端目录仍须通过相同检查。TCPS 需配置 oracle_tns_admin 及证书信任。平台不安装客户端、不接管监听器、不使用 SSH 或 Docker Socket，不自动迁移旧计划。旧 SSH 计划无法执行，请在数据保护中改为客户端 RMAN，提供专用数据库凭据、确认范围和目录，保存后先检查环境、立即全备，再启用周期。手工脚本只供 DBA 自行执行。

复用 Target 的主机和监听端口，默认使用已登记服务。绑定 PDB 时必须另填同一监听下的根库 Service Name 或 SID。使用远程密码文件认证的专用 SYSBACKUP 账号，非 SYS/SYSTEM。Oracle 需开启 ARCHIVELOG 和 SPFILE；仅备 PDB 还需本地 Undo。Docker 使用执行端可达的映射地址或服务 DNS；RMAN 通道在数据库端写入，须将独立持久卷挂载到 Oracle 容器并填写容器内绝对路径。

RMAN 磁盘通道不需要 Oracle DIRECTORY 对象或该对象的 READ/WRITE 授权。DBA 应先创建目录，核实 Oracle 数据库进程的写权限、空间、配额和持久挂载。预检只核对路径格式，不探测操作系统权限或 NFS 掉挂载；实际可写性以 RMAN 写入为准，写入失败不得标记成功。

仅远程全备。PDB 默认仅备绑定的 PDB；改备整 CDB 须在计划确认 DBA 授权，且平台执行端明确允许 `oracle_permit_cdb_from_pdb`（默认关闭）。

## PostgreSQL 16/17/18 与 MySQL 5.7/8.4：使用平台远程全备

这两条路径使用平台网络备份进程，不登记源端 Worker、不挂接目标数据卷或 Docker Socket。DBA 按实际 Worker 来源地址放行专用身份。执行端按 Target 版本分别查找 PostgreSQL 的 `psql`、`pg_basebackup`、`pg_verifybackup`、`pg_waldump`、`pg_controldata`（默认 `/usr/lib/postgresql/<16|17|18>/bin`），以及 MySQL 的 `mysql`、`mysqldump`（5.7 默认 `/opt/mysql57/bin`，8.4 LTS 默认 `/opt/mysql84/bin`）。自动发现不等于已打包；未提供匹配工具时预检会拒绝。平台如需覆盖工具目录，可在 `[aiops.network_backup]` 配置对应的 `postgresql_bin`、`postgresql17_bin`、`postgresql18_bin`、`mysql_bin` 或 `mysql84_bin`；不把这些部署路径交给备份计划操作者。

PG/MySQL 的新计划默认使用平台仓库，不填备份目录。部署默认根为 `/var/lib/kbot/aiops-backups`；平台数据目录须由 Worker 用户可写，且多副本须挂载同一持久仓库。Worker 在默认根下为每个数据库资源建立私有子目录，拒绝符号链接。旧计划可保留原来批准的自定义目录；清空目录可切回平台仓库，切换需重新预检。平台仍可通过 `[aiops.network_backup]` 覆盖工具和仓库边界，不登记任何 Target 或计划。

容器内的 `127.0.0.1` 指 Worker 自身，不一定是宿主机。真实连接读取 Target：PG 使用实例 TCP 地址；MySQL 还须明确登记业务库名。平台不因客户端未安装发起容器操作或自动降级工具。

- PostgreSQL 支持无额外表空间的单实例主库；预留物理复制连接、复制槽、WAL 和解包峰值空间。为专用账号授予 `REPLICATION`，仅放行实际执行端来源。仓库不会写到源库报告的表空间路径。
- MySQL 支持 InnoDB 的单库快照，不提供物理整实例备份，Binlog PITR 尚未接通。在线导出期间 DBA 应避免目标库 DDL。完整导出包含视图、触发器、事件和例程；5.7 使用 `mysql.proc` 只读权限，8.4 使用直接授予的 `SHOW_ROUTINE`。
- 以上受支持的网络全备可经指定备份集的一次性预检和确认进入演练。下文的源端模式仍用于现有本机计划、其他版本及使用源端模式的 Oracle。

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

## Docker / Compose：平台远程全备和客户端 RMAN

保存后可先「检查环境」，再「立即全备」，两次操作各有独立任务 ID，不修改周期。检查不会生成备份。查看「备份任务」里的执行阶段和处理建议，再到「备份集」核对介质引用。只有实际校验过的产物列入备份集。手工导入不作为平台校验证据。

- **PostgreSQL / MySQL**：Target 填从通用 Worker 可达的地址与实际端口。同一受控网络内可使用服务 DNS 和数据库容器端口；网络外使用已获准的宿主机地址和映射端口。不要把容器内 localhost 用作远程地址。仅放行 Worker 来源；PG 同时放行复制协议，MySQL 允许该来源使用专用导出账号。匹配客户端安装在 Worker 侧，备份仓库挂载到 Worker 的持久卷，不读取生产数据卷。
- **Oracle**：按上方客户端 RMAN 配置数据库连接和持久目录。不要把备份文件留在容器可写层。
- **恢复限制**：没有可信的生产主备宿主机、卷和网络隔离核验器时，独立 Worker 拒绝演练（包括原本机路径）。部署方须提供上文所述的短效证明。不得以容器 ID、空目录、不同端口或用户确认替代隔离证据。三种新介质只允许指定备份集的一次性演练。

## Docker / Compose：既有本机工具计划

- **Oracle**：让 Worker 在 DBA 管理的 Oracle 执行环境里工作。最直接的是用已具备对应版本 SQL*Plus/RMAN 和 AIOps Python 运行依赖的 Oracle 容器镜像，在同一容器里以已授权的非 root OS SYSBACKUP 身份守护该 Worker。通过已有容器进程管理启动同一个 `python -m aiops_agent.entrypoints.worker` 入口。原始 Oracle 镜像如果没有 AIOps 依赖，需要先准备执行镜像；不在运行中的现有数据库容器临时安装。经 DBA 验证确实具备等价 Oracle 本地连接条件的隔离容器也可作为执行位置；仅加入相同 Docker 网络不构成等价。绑定 PDB 时在登记中填真实 `pdb_guid`；选择整库还需显式授权，PDB 备份需本地 Undo。
- **PostgreSQL / MySQL**：可在具备匹配工具的获准容器中运行同一 Worker。按现场挂载数据库工具需要访问的源数据和本地套接字，源数据挂载尽可能只读；pgBackRest 的配置及数据路径需与数据库报告一致，XtraBackup 的版本、套接字及服务器 UUID 必须匹配。不能用仅有 TCP 连接的普通容器代替。
- **仓库**：为 Worker 与数据库工具提供独立、持久、可写的已登记仓库。不能把备份留在容器可写层；本期复用原适配支持的 POSIX 目录或 pgBackRest 已配置的本机 repo1，不把任意对象存储 URL 当成路径。挂载和路径按工具实际运行的容器内视图填写。恢复演练使用单独的只读介质挂载与空目标环境。
- **边界**：中心不挂载 Docker Socket，不开 SSH 或自由命令转发。容器启停和周期管理由运维完成；重建 Worker 保留同一授权执行位置时复用原 Secret，无需填写 Worker ID。不得仅凭容器名称判定连接的是同一数据库。

## 页面结果与现场验收

手动启用和业务系统重新上线选择恢复计划，都写入同一类备份预检请求。页面显示「待预检」，通过后才排定下次时间。只读预检独立轮询，不必等同一 Worker 上正在进行的备份结束。两分钟未收到结果会拒绝该次请求，提示检查执行端是否在线及配置是否一致；超时并不证明 Worker 已离线。恢复执行端后重新发起，不补跑过期预检。未配置执行位置与执行端报告仓库不可用、身份不符、工具缺失等是不同结果。

现场分别用裸机/VM 和 Docker 测试源库确认预检、到点执行、持久化产物和工具读回，并确认另一位置不能认领、取消/超时不启用、执行结果不明不重复写入。Oracle PDB 与授权整库分别验收；PDB 产物不进入现有整库演练。本轮只交付代码和部署样例；Kubernetes Operator、云托管以及集群切换策略不属于首期已支持能力。
