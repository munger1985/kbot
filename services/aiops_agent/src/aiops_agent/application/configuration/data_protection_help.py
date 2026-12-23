"""数据保护权限说明，不作现场预检结论。"""

from platform_core.contracts.aiops.data_protection import ProtectionCheck, ProtectionPlanSettings


TOOLS = {"ORACLE": "RMAN", "POSTGRESQL": "PGBACKREST", "MYSQL": "XTRABACKUP"}
BACKUP_DATABASE_HELP = {
    "RMAN_SCRIPT": "以 Oracle 服务端非 root OS SYSBACKUP 用户执行生成的脚本。源库需 ARCHIVELOG 和 SPFILE；仅 PDB 还需本地 Undo。",
    "RMAN_SSH": "原备份方式已停用，请重新配置客户端 RMAN。",
    "RMAN_REMOTE": "使用专用 SYSBACKUP 身份；目标为 PDB 时，填写 CDB Service Name 或 SID。源库需 ARCHIVELOG 和 SPFILE；仅备份 PDB 还需本地 Undo。",
    "PG_BASEBACKUP": "通过目标的 TCP 地址备份整实例。由 DBA 为专用账号授予 REPLICATION，按 AIOps 实际来源配置 pg_hba.conf 的物理复制规则；不需要 SUPERUSER。",
    "MYSQLDUMP": "仅导出目标中登记的业务库，使用 InnoDB 一致性快照。由 DBA 为 AIOps 实际来源授予目标库的 SELECT、SHOW VIEW、TRIGGER、EVENT 及例程定义读取权限。",
    "RMAN": "首版定时备份需 DBA 授权本机 OS 用户以 SYSBACKUP 登录，不能只填远程数据库账号；整库在线备份需 ARCHIVELOG 和 SPFILE。",
    "PGBACKREST": "专用账号须经本机 socket 连接 postgres，读取实例设置，并可执行 pg_control_system、pg_backup_start/stop、pg_switch_wal 和 pg_create_restore_point。要求开启 WAL 归档；pg_monitor 不等于备份权限。",
    "XTRABACKUP": "本机全备需专用账号直接授予 PROCESS、RELOAD、LOCK TABLES 和 REPLICATION CLIENT；MySQL 8 另需 BACKUP_ADMIN，读取 performance_schema 下的 log_status、replication_group_members；8.4 另需读取 keyring_component_status。REPLICATION CLIENT 不等于 Binlog 流读取权。",
}
BACKUP_HOST_HELP = {
    "RMAN_SCRIPT": "使用 Oracle 服务端自带的 SQL*Plus 和 RMAN；执行后导入结果文件，不在 AIOps 配置 Oracle Home。",
    "RMAN_SSH": "请提供专用 SYSBACKUP 数据库身份和 Oracle 服务端备份目录。",
    "RMAN_REMOTE": "由平台统一运行匹配版本的 SQL*Plus 和 RMAN，不登记源端 Worker。填写 Oracle 数据库进程可写的服务端绝对路径，Docker 使用容器内持久卷路径。无需创建 Oracle DIRECTORY 对象。",
    "PG_BASEBACKUP": "由平台执行端运行与 Target 同大版本的 PostgreSQL 客户端及 pg_verifybackup，无需登记源端 Worker。",
    "MYSQLDUMP": "由平台执行端运行与 Target 对应版本的 MySQL 客户端，无需访问源数据目录或登记源端 Worker。",
    "RMAN": "设置执行 Worker 和源实例标识。Worker 须以此 OS 用户运行，并能调用 SQL*Plus 和 RMAN。",
    "PGBACKREST": "设置执行 Worker、源目录和套接字。Worker 运行 pgBackRest 2.55.0 或更新版本，使用所选 stanza 的 repo1。",
    "XTRABACKUP": "设置执行 Worker、源目录和套接字。Worker 运行与 MySQL 代际匹配的 XtraBackup 与 innochecksum。",
}
RESTORE_DATABASE_HELP = {
    "RMAN_SCRIPT": "手动导入的结果只用于查看备份运行，不作为已独立验证的自动恢复演练证据。",
    "RMAN_SSH": "服务端 SSH 备份的产物尚未接入自动恢复演练。",
    "RMAN_REMOTE": "只允许有只读介质内容摘要的整库备份，使用独立 NOMOUNT 辅助实例和演练凭据。",
    "PG_BASEBACKUP": "使用空 PGDATA 和匹配版本，重新校验清单与 WAL，仅通过本机 socket 验证。",
    "MYSQLDUMP": "只在独立空目录初始化一次性实例，导入指定单库并验证业务表。",
    "RMAN": "仅接受独立 NOMOUNT 辅助实例密码文件内的 SYSBACKUP，能在本机执行辅助恢复及读取状态；不使用源库身份。",
    "PGBACKREST": "恢复后使用备份内已有的验证角色，通过本机 socket 和 SCRAM 认证连接验证库，读取恢复状态、执行 pg_control_checkpoint() 并读取已选验证表。",
    "XTRABACKUP": "恢复后使用备份内已有的验证账号，通过本机 socket 登录；需要查看实例状态、验证库目录和已选验证表，不使用生产复制权限。",
}
def configuration_checks(
    settings: ProtectionPlanSettings, *, has_backup_identity: bool, has_restore_identity: bool,
    db_version: str | None = None,
) -> tuple[ProtectionCheck, ...]:
    """未绑定现场脚本/预检时不得把填写完成显示成可执行。"""
    managed_repository = settings.tool in ("PG_BASEBACKUP", "MYSQLDUMP") and not settings.backup_directory
    backup_database = BACKUP_DATABASE_HELP[settings.tool]
    if settings.tool == "MYSQLDUMP" and db_version == "5.7":
        backup_database += " MySQL 5.7 通过 mysql.proc 读取例程定义。"
    elif settings.tool == "MYSQLDUMP" and db_version == "8.4":
        backup_database += " MySQL 8.4 使用专用账号的 SHOW_ROUTINE 权限，不使用 mysql.proc。"
    return (
        ProtectionCheck(area="DATABASE", operation="BACKUP",
                        status="UNVERIFIED" if has_backup_identity or settings.tool == "RMAN_SCRIPT" else "MISSING",
                        guidance=backup_database),
        ProtectionCheck(area="HOST", operation="BACKUP",
                        status="UNVERIFIED" if settings.backup_execution else "MISSING",
                        guidance=BACKUP_HOST_HELP[settings.tool]),
        ProtectionCheck(area="STORAGE", operation="BACKUP",
                        status="UNVERIFIED" if managed_repository or settings.storage_key or settings.backup_directory else "MISSING",
                        guidance=("AIOps 使用平台备份仓库，保存计划后通过预检核对可写空间。" if managed_repository
                                  else "核对备份仓库、批准范围内的写入与校验权限、保留和空间。")),
        ProtectionCheck(area="NETWORK_TOOL", operation="BACKUP", status="UNVERIFIED",
                        guidance="确认现有执行通道与数据库、工具版本及仓库可达性。"),
        ProtectionCheck(area="DATABASE", operation="DRILL",
                        status="UNVERIFIED" if has_restore_identity else "MISSING",
                        guidance=RESTORE_DATABASE_HELP[settings.tool]),
        ProtectionCheck(area="HOST", operation="DRILL",
                        status="UNVERIFIED" if settings.drill_destination_key and settings.restore_template_key else "MISSING",
                        guidance="独立演练机的现有 Worker 须以已登记的非 root 专用系统用户运行，能执行本机工具并独占空目标及工作目录；只有数据库账号不够。"),
        ProtectionCheck(area="STORAGE", operation="DRILL",
                        status="UNVERIFIED" if settings.storage_key or settings.backup_directory else "MISSING",
                        guidance="批准的备份仓库须只读挂载并与演练写入目录分开；备份和工作副本所需空间由 DBA 准备。"),
        ProtectionCheck(area="NETWORK_TOOL", operation="DRILL", status="UNVERIFIED",
                        guidance="由 DBA 确认演练主机不能访问生产主库或备库，并安装匹配登记版本的原生工具；Worker 不探测生产网络。"),
        ProtectionCheck(area="VERIFY", operation="DRILL", status="UNVERIFIED",
                        guidance="演练只验证数据库。PG/MySQL 在恢复后才能验证账号和对象权限；预检通过不等于已验证登录或应用可用。"),
    )
