"""备份预检请求与有限期限；API 和 Worker 不共享执行环境。"""

from datetime import datetime, timedelta

from aiops_agent.application.data_protection_execution import DrillRejected
from platform_core.contracts.aiops.data_protection import BackupPreflightIssue
from platform_core.identity import uuid7


BACKUP_PREFLIGHT_WINDOW = timedelta(minutes=2)
BACKUP_PREFLIGHT_WAIT_EXPIRED = "BACKUP_PREFLIGHT_WAIT_EXPIRED"

# 只持久化固定错误码。客户端输出、账号、连接串和源库信息不进入结果。
_ISSUES = {
    "ORACLE_SSH_CREDENTIAL_REQUIRED": ("HOST", "Oracle SSH 主机或登录身份不可用", "检查数据库的承载关系。在宿主机资源核对 SSH 入口和身份；若配置已更新，在 Oracle 备份配置中重新选择并预检。"),
    "ORACLE_SSH_UNAVAILABLE": ("NETWORK_TOOL", "未收到可信的 Oracle SSH 入口响应", "核对 AIOps 执行端的 OpenSSH、主机和端口、专用登录身份和强制命令入口。不跳过主机校验。"),
    "ORACLE_SSH_HOST_KEY_CHANGED": ("HOST", "SSH 主机指纹已变化", "备份已阻止，原指纹未被覆盖。若确认为计划内变更，请联系主机技术责任组在主机 SSH 配置中确认更换指纹，再重新预检启用。"),
    "ORACLE_SSH_HOST_KEY_ROTATED": ("HOST", "SSH 主机指纹已更换", "已保留原备份周期。点击「预检并启用」，重新核验 Oracle 源库和备份条件后恢复。"),
    "ORACLE_SSH_HOST_KEY_UNREGISTERED": ("HOST", "尚无 SSH 主机指纹", "在主机 SSH 配置中点击「测试连接」，首次登录成功后会自动记录指纹。也可在数据保护中直接点击「预检并启用」。"),
    "ORACLE_SOURCE_TOOLS": ("NETWORK_TOOL", "Oracle 服务端原生工具不可用", "确认受限入口加载了 Oracle 服务端原有环境，SQL*Plus、RMAN 可执行。无需在 AIOps 安装 Oracle 客户端。"),
    "ORACLE_TARGET_CONNECTION_REQUIRED": ("DATABASE", "无法通过 Target 核对 Oracle 身份", "请在 Target 启用已登记的只读连接，核对 Service Name、TLS 和诊断账号，测试连接后重试。"),
    "ORACLE_TARGET_IDENTITY_UNAVAILABLE": ("DATABASE", "Target 只读连接无法读取 Oracle 身份", "请 DBA 核对当前容器下对 V_$DATABASE 的只读查询权限；绑定 PDB 时还需能读取当前 PDB 的 V_$PDBS 记录。不要授予 SYSBACKUP 或更广的权限来绕过核验。"),
    "ORACLE_SOURCE_SID_REQUIRED": ("HOST", "未从 Oracle 执行环境读取到 SID", "请让执行账号或受限 SSH 入口加载该实例的 Oracle 环境；仍无法识别时，在备份计划的「源库识别」中填写 Oracle SID。Service Name 不是 SID。"),
    "ORACLE_SOURCE_DISCOVERY_MISMATCH": ("DATABASE", "源端探测结果与当前 Target 不一致", "确认脚本是在正确的 Oracle 服务器或容器中执行的；请使用当前计划生成的只读探测脚本重新获取结果。"),
    "ORACLE_SOURCE_OS_AUTH": ("DATABASE", "Oracle 服务端 OS SYSBACKUP 未通过", "确认脚本以非 root 的 OS SYSBACKUP 专用用户运行，并能通过本机认证连接登记的 Oracle SID。"),
    "ORACLE_RMAN_FAILED": ("STORAGE", "Oracle 服务端 RMAN 备份未完成", "请 DBA 在执行端核对 Oracle 告警、备份目录权限和存储空间。保留失败现场。"),
    "ORACLE_RMAN_VALIDATION_FAILED": ("VERIFY", "Oracle 备份覆盖范围或 RMAN 读回校验未通过", "请 DBA 核对备份集、归档、控制文件和 SPFILE，保留失败现场。"),
    "ORACLE_HOME_REQUIRED": ("NETWORK_TOOL", "未填写 Oracle Home", "在备份计划填写 Worker 所在主机上已安装的 Oracle 19c 客户端目录，保存后重新预检。"),
    "ORACLE_ROOT_ENDPOINT_REQUIRED": ("DATABASE", "缺少 Oracle 连接信息", "PDB 目标须填写同一监听下的 CDB Service Name 或 SID；未绑定 PDB 时可沿用已登记的服务名。"),
    "ORACLE_ROOT_AUTH_UNVERIFIED": ("DATABASE", "无法以专用 SYSBACKUP 身份连接 Oracle", "核对 Service Name 或 SID、账号密码、密码文件中的 SYSBACKUP 授权及从 AIOps 的可达性。"),
    "ORACLE_BACKUP_DIRECTORY_REQUIRED": ("STORAGE", "未填写 Oracle 服务端仓库", "填写 DBA 已批准的绝对路径；路径以 Oracle 服务端或容器内为准，不需要填写 DIRECTORY 对象名。"),
    "ORACLE_BACKUP_DIRECTORY_UNAPPROVED": ("STORAGE", "Oracle 仓库路径或 DIRECTORY 授权不匹配", "请 DBA 将 DIRECTORY 指向填写的绝对路径（CDB 在 CDB$ROOT 授权），并向专用备份账号直接授予 READ、WRITE，确认 Oracle 进程能访问该路径。"),
    "BINDING_CHANGED": ("DATABASE", "已保存的备份绑定发生变化", "刷新配置，核对业务库绑定、专用账号和仓库，保存后重新预检。"),
    "BACKUP_PARAMETERS_MISSING": ("STORAGE", "备份计划参数不完整", "检查已保存的周期、备份方式和仓库配置，再重新预检。"),
    "BACKUP_ENDPOINT_REQUIRED": ("DATABASE", "缺少可用的目标连接地址", "在数据库目标填写主机、端口和库名后重新预检；不要填写容器内套接字。"),
    "BACKUP_CREDENTIAL_REQUIRED": ("DATABASE", "缺少可用的专用账号", "在备份计划填写专用用户名、密码并保存。不要使用管理员账号。"),
    "BACKUP_SOURCE_UNAVAILABLE": ("DATABASE", "专用账号连接或源库核验失败", "核对目标主机、端口、TLS、账号密码以及执行端来源是否获准；修正后重新预检。"),
    "BACKUP_SOURCE_MISMATCH": ("DATABASE", "目标不是已登记的单实例主库", "核对业务系统数据库绑定、主库角色及部署形态。"),
    "BACKUP_VERSION_MISMATCH": ("DATABASE", "实际版本与登记版本不符", "更新目标库登记版本并使用相同代际的原生客户端。"),
    "BACKUP_TLS_PROFILE_UNSUPPORTED": ("NETWORK_TOOL", "当前执行端未支持该专用 TLS 配置", "请管理员配置执行端的受信任证书与对应能力；不要为绕过预检关闭目标要求的 TLS。"),
    "BACKUP_TOOL_UNAVAILABLE": ("NETWORK_TOOL", "执行端缺少匹配的原生工具", "请平台管理员确认并配置产品提示的同代际原生客户端。无需为每个目标部署 Worker。"),
    "BACKUP_STORAGE_UNAVAILABLE": ("STORAGE", "备份目录不可用", "确认目录已建立，位于管理员批准的备份根目录下，路径无符号链接，执行身份可读写且空间充足。"),
    "PG_BACKUP_WAL_LEVEL": ("DATABASE", "PostgreSQL 的 wal_level 不支持物理复制", "由 DBA 将 wal_level 配置为 replica 或 logical，并按 PostgreSQL 要求生效。"),
    "PG_BACKUP_WAL_SENDERS": ("DATABASE", "PostgreSQL 的 WAL sender 配置不足", "由 DBA 配置至少两个 WAL sender，并给物理全备与 WAL 流同时预留连接。"),
    "PG_BACKUP_REPLICATION_SLOTS": ("DATABASE", "PostgreSQL 没有配置复制槽", "请 DBA 启用至少一个可用复制槽，以便 pg_basebackup 保留备份所需 WAL。"),
    "PG_BACKUP_TABLESPACES": ("DATABASE", "PostgreSQL 使用了额外表空间", "当前远程原生备份未配置表空间映射。请使用支持该布局的物理备份方案。"),
    "PG_BACKUP_REPLICATION_ROLE": ("DATABASE", "专用账号没有 PostgreSQL 复制权限", "由 DBA 为专用 LOGIN 账号授予 REPLICATION，不要授予 SUPERUSER。"),
    "PG_BACKUP_SUPERUSER": ("DATABASE", "PostgreSQL 备份账号是超级用户", "改用单独的非 SUPERUSER 账号，并仅授予所需登录和复制权限。"),
    "PG_BACKUP_METADATA_CONNECTION": ("DATABASE", "无法读取 PostgreSQL 备份所需的实例配置", "确认备份账号可从 AIOps 连接 postgres 数据库，并可读取 wal_level、WAL sender 等配置。"),
    "PG_BACKUP_HBA": ("DATABASE", "pg_hba.conf 未放行复制连接", "由 DBA 增加仅限备份账号和 AIOps 实际来源地址的 replication 规则，使用 SCRAM 并重新加载；普通库连接规则不覆盖物理复制。"),
    "PG_BACKUP_REPLICATION_UNVERIFIED": ("DATABASE", "未能建立 PostgreSQL 物理复制连接", "从 AIOps 执行端核对复制认证、TLS 和可用 WAL sender，再重新预检。"),
    "MYSQL_BACKUP_SELECT": ("DATABASE", "MySQL 备份账号缺少 SELECT", "仅向 AIOps 实际来源的专用账号授予目标库 SELECT。"),
    "MYSQL_BACKUP_SHOW_VIEW": ("DATABASE", "MySQL 备份账号缺少 SHOW VIEW", "给目标库授予 SHOW VIEW，避免漏掉视图定义。"),
    "MYSQL_BACKUP_TRIGGER": ("DATABASE", "MySQL 备份账号缺少 TRIGGER", "给目标库授予 TRIGGER，避免漏掉触发器。"),
    "MYSQL_BACKUP_EVENT": ("DATABASE", "MySQL 备份账号缺少 EVENT", "给目标库授予 EVENT，避免漏掉事件定义。"),
    "MYSQL_BACKUP_ROUTINES": ("DATABASE", "MySQL 5.7 备份账号不能读取例程定义", "请 DBA 评估并授予 mysql.proc 的只读 SELECT。MySQL 5.7 该权限会读取实例例程元数据，不等于其他业务库数据权限。"),
    "MYSQL_BACKUP_SHOW_ROUTINE": ("DATABASE", "MySQL 8.4 备份账号不能读取例程定义", "请 DBA 向专用账号直接授予 SHOW_ROUTINE。MySQL 8.4 不再使用 mysql.proc，不需要为此授予全局 SELECT。"),
    "MYSQL_BACKUP_ENGINE": ("DATABASE", "目标含不支持一致性导出的表引擎", "当前远程一致性备份只支持 InnoDB；请 DBA 迁移表引擎或改用现有物理备份方案。"),
    "MYSQL_BACKUP_DATABASE_UNAVAILABLE": ("DATABASE", "MySQL 备份账号看不到已登记的业务库", "核对 Target 中的业务库名和大小写，再让 DBA 检查这个库对专用账号的授权。"),
    "MYSQL_BACKUP_REMOTE_ACCOUNT": ("DATABASE", "MySQL 拒绝备份账号从当前来源登录", "核对备份账号密码，并让 DBA 按 AIOps 实际来源配置 MySQL 的账号 Host。仅 localhost 的授权不能用于远程备份。"),
    "MYSQL_BACKUP_DUMP_UNVERIFIED": ("DATABASE", "MySQL 结构导出校验未通过", "用 MySQL 5.7 客户端检查目标库对象及视图、触发器、事件和例程的访问权限；修复后重新预检。"),
    "ORACLE_ARCHIVELOG_REQUIRED": ("DATABASE", "Oracle 未开启 ARCHIVELOG", "请 DBA 按维护流程开启归档，并核对归档状况后重新预检。"),
    "ORACLE_SPFILE_REQUIRED": ("DATABASE", "Oracle 实例未使用 SPFILE", "请 DBA 核对实例启动参数，并按维护流程切换到 SPFILE，确保 RMAN 可以备份实例参数。"),
    "ORACLE_PDB_SCOPE_REQUIRED": ("DATABASE", "未确认 Oracle 备份范围", "在备份计划选择仅备份绑定 PDB，或由 DBA 明确授权整 CDB。保存后重新预检。"),
    "ORACLE_PDB_IDENTITY_UNVERIFIED": ("DATABASE", "绑定 PDB 的身份或打开状态不匹配", "请 DBA 核对 Target 的 PDB 名称、登记的 GUID 和实际打开状态，修正后重新预检。"),
    "ORACLE_CDB_BACKUP_NOT_AUTHORIZED": ("DATABASE", "尚未获准从 PDB 计划备份整 CDB", "请改为仅备份绑定的 PDB，或请 DBA 对该资源明确授权整 CDB 后重新预检。"),
    "ORACLE_PDB_LOCAL_UNDO_REQUIRED": ("DATABASE", "仅 PDB 备份需要本地 Undo", "请 DBA 核对 CDB 的 Local Undo 配置。不要将 PDB 备份自动改成整库备份。"),
    BACKUP_PREFLIGHT_WAIT_EXPIRED: ("HOST", "未收到备份预检结果", "请管理员检查 AIOps 执行端是否运行、能否领取此任务，确认后重新预检。"),
    "BACKUP_PREFLIGHT_TIMEOUT": ("NETWORK_TOOL", "执行端预检超时", "检查源库、工具或仓库的响应，再重新预检；超时项目不能视为已通过。"),
}


class BackupPreflightRejected(DrillRejected):
    def __init__(self, codes):
        codes = tuple(dict.fromkeys(code for code in codes if code in _ISSUES))
        super().__init__("备份预检未通过", code=codes[0] if codes else "UNVERIFIED")
        self.issues = codes


def describe_backup_issues(reason, codes=(), *, tool=None):
    if not isinstance(codes, (list, tuple)):
        codes = ()
    details = []
    for code in dict.fromkeys(code for code in (codes or (reason,)) if isinstance(code, str)):
        if code not in _ISSUES:
            continue
        area, title, action = _ISSUES[code]
        if code == "BACKUP_TOOL_UNAVAILABLE" and tool == "RMAN_REMOTE":
            title = "执行端无法使用 Oracle 19c SQL*Plus 和 RMAN"
            action = (
                "在备份计划填写 Worker 可用的 Oracle Home（/opt/oracle 下）。"
                "该目录应由系统管理员安装并保护，包含 Oracle 19c 的 bin/sqlplus、bin/rman 和 lib。"
                "保存后重新预检。"
            )
        elif code == "BACKUP_TOOL_UNAVAILABLE" and tool in ("PG_BASEBACKUP", "MYSQLDUMP"):
            action = "请平台管理员确认通用 Worker 已随 AIOps 提供此版本的客户端；无需修改目标主机或计划中的工具路径。"
        elif code == "BINDING_CHANGED" and tool == "RMAN_SSH":
            action = "核对当前计划；若实例、目录或范围变化，请重新下载并安装对应的 SSH 入口脚本，再预检。"
        elif code == "ORACLE_PDB_IDENTITY_UNVERIFIED" and tool in ("RMAN_SCRIPT", "RMAN_SSH"):
            action = "请 DBA 核对执行环境连接的实例、Target 对应的 PDB 及其打开状态。AIOps 不会使用手填标识绕过核验。"
        elif code == "BACKUP_STORAGE_UNAVAILABLE" and tool in ("PG_BASEBACKUP", "MYSQLDUMP"):
            action = "请平台管理员核对 AIOps 备份卷是否可写、空间是否充足。使用自定义仓库的旧计划也可清空目录，改用平台仓库。"
        details.append(BackupPreflightIssue(code=code, area=area, title=title, action=action))
    return tuple(details)


def new_backup_preflight(*, worker_id: str, actor_id, db_version: str, now: datetime, target_id) -> dict:
    return {
        "id": str(uuid7()), "status": "PENDING", "actor_id": str(actor_id),
        "db_version": db_version, "worker_id": worker_id, "target_id": str(target_id),
        "expires_at": (now + BACKUP_PREFLIGHT_WINDOW).isoformat(),
    }


def backup_preflight_state(request: dict, now: datetime) -> tuple[str | None, str | None]:
    state = request.get("status")
    if state == "REJECTED":
        return state, request.get("reason")
    if state != "PENDING":
        return None, None
    try:
        expires_at = datetime.fromisoformat(request["expires_at"])
        if not request.get("worker_id") or not request.get("target_id") or expires_at.utcoffset() is None:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return "REJECTED", "BINDING_CHANGED"
    if expires_at <= now:
        return "REJECTED", BACKUP_PREFLIGHT_WAIT_EXPIRED
    return state, None
