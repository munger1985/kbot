# ADMIN缺少AI模型管理入口：初始化权限修复

## 原因与源码修复

正常入口为统一工作台 → 平台管理 → AI模型管理。
`GET /api/v1/auth/entries` 的 `system_management` 由实际平台角色权限决定，
不会因为用户名为ADMIN就绕过权限检查。

规范DDL和 `database/oracle/bootstrap/platform/platform_foundation.sql` 已写入
`platform:model_manage` 及其 `platform/platform_admin` 角色映射，但
`scripts/db/apply_oracle_schema.py` 的 `PLATFORM_FOUNDATION_PERMISSIONS` 漏了此权限。
基础数据初始化随后调用 `_repair_foundation_role_permissions`，把它当作非规范权限删除。
本次交付的R2初始化脚本及调用它的R4续跑也受影响，因此会出现用户管理可用、模型管理入口隐藏。

源码修复将该权限纳入基础权限白名单，自动同步平台管理员的预期权限映射及安装期校验。
隔离测试覆盖规范种子与白名单一致、真实清理SQL执行后保留权限、补回缺失映射、重复执行、
临时补丁后再初始化清理以及密码保持不变，不向运行时或readiness增加Schema检查。

## 现有环境临时补齐

用原KBot应用Schema账号在一个独立维护会话中执行：

```sql
@database/oracle/operations/restore_platform_model_management.sql
```

上述路径相对代码仓库；在客户机上可将单个SQL文件复制到任意目录后执行其实际路径。
SQL Developer使用“运行脚本”(F5)。SQL*Plus可直接运行，脚本包含出错回滚指令。

该文件只执行两条insert-only MERGE：

- 若缺失，新增 `KBOT_PERMISSION.platform:model_manage`。
- 若缺失，将该权限映射到 `platform/platform_admin`。

可重复执行，不覆盖已有权限描述、角色或凭据；不创建替代管理员，不重置密码，
不改变业务App授权，不执行DDL，也不重新运行安装器。
如果原平台管理员角色缺失，外键错误会停止并回滚，请先诊断原角色，不扩大授权范围。

执行结束的两项计数均应为1。回到同一个已登录ADMIN的浏览器标签页刷新，
或者退出后重新登录，再进入：

```text
http://172.23.64.49:18080/ui/system_management/models.html
```

如果仍跳回用户管理，查看 `/api/v1/auth/entries` 中的 `system_management`、
`user_management` 和 `account_origin`，不要共享Authorization头、Token或密码。

## 发布边界

本次只修改源码并交付小型SQL补丁，不在真实数据库执行，不重启服务，
不重新打镜像或同步OCIR/Bucket。
已经发布的Installer镜像及R2/R4/R7离线介质仍是原字节，不能宣称其中已包含本次源码修复。
尤其不要直接改写原R2目录中的锁定脚本：会使离线工具的校验清单失效。
现有已安装环境使用本SQL；后续正式安装介质需要另行按修复后的源码发布。
在旧介质上重新运行基础权限修复，仍可能再次清掉模型管理权限，不应将重跑初始化当作处理方式。

## 本地验证

- 新增权限回归10项、安装器隔离测试6项、平台授权测试15项通过。
- 架构边界检查通过，没有在真实数据库执行SQL，也没有修改任何运行环境。
- 原Schema工具测试14项中11项通过，3项因既有DDL基线变化失败：JSON字段数量、
  最后一个索引名称、旧DOCUMENT_ROLE约束断言。移除本次白名单补充后在隔离进程中复测，
  同样是这3项失败，因此未在本次修复中修改这些无关断言或DDL。
- Oracle MERGE的来源查询、ON谓词和插入列值在内存SQLite中等价验证；
  这不代表已在客户Oracle版本上执行或完成客户UI验收。
