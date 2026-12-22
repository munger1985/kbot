# 现有 Keycloak 门户接入 KBot

门户的 KBot 应用卡片只需要配置浏览器跳转地址：

```text
https://kbot.example.com/api/v1/auth/oidc/start
```

不要把门户自己的 ID Token、Access Token 或用户标识放到链接中，也不需要从门户后端调用换票接口。直接打开 KBot 继续显示原有账号密码登录页。企业身份绑定到现有 KBot 用户，两条登录路径使用相同的 KBot 角色、App 授权和 Domain。两种登录是独立的：Keycloak 的停用和 MFA 不会关闭该用户原有的 KBot 本地密码入口；需同时禁止访问时，在 KBot 停用用户。

## 部署前准备

1. 在门户使用的同一个 Keycloak Realm 创建 OpenID Connect Client，例如 `kbot`。打开 Client authentication 和 Standard flow，关闭 Implicit flow、Direct access grants 和 Service accounts。PKCE 使用 `S256`，ID Token 签名使用 `RS256`。保留 Keycloak 默认的客户端密钥认证（支持 `client_secret_post`）。
2. Valid redirect URIs 精确登记 `https://kbot.example.com/api/v1/auth/oidc/callback`，不使用通配符。不需要给门户添加 KBot CORS 白名单。门户登录和 KBot 发起的 OIDC 请求应使用同一个对外 Keycloak Issuer，才能复用同一浏览器的 Keycloak 会话。
3. KBot 页面、`/ui/oidc-complete.html` 与 `/api/v1/auth/oidc/*` 必须在同一个 HTTPS Origin。通过网关把 `/api/` 转发到 Main API，UI 的 `main_api_base_url` 推荐同样使用该 HTTPS Origin。网关、APM 或其他代理不要记录回调的查询串、Cookie、`Set-Cookie` 或 Token 响应。仓库随附的 Docker Nginx 模板不写入 OIDC 路径的访问日志；自管网关也需相应设置。
4. 已有 Oracle 环境只在确认目标 Schema 未安装这两张表后，执行 [004_oidc.sql](../../database/oracle/main_api/004_oidc.sql) 中的增量 DDL；不要重跑完整初始化。新环境随规范 Schema 安装。这个脚本不更新或删除已有业务数据。Oracle DDL 部分失败后，先复核对象再继续，不能盲目重复执行。

## KBot 配置和人员绑定

在 Main API 使用的 `kbot.toml` 中填入下面配置，密钥仅通过服务的 Secret 环境注入，不能放仓库、TOML 或命令行。

```toml
[integrations.keycloak_oidc]
enabled = true
issuer = "https://sso.example.com/realms/company"
client_id = "kbot"
client_secret_env = "KBOT_KEYCLOAK_CLIENT_SECRET"
redirect_uri = "https://kbot.example.com/api/v1/auth/oidc/callback"
```

由具有部署权限的管理员，使用与 Main API 相同的环境和数据库配置，显式绑定人员：

```bash
python -m main_api.entrypoints.oidc_binding bind --subject "<Keycloak sub>" --user-id "<现有 KBot user_id>"
```

`sub` 必须是 KBot Client 所见的 Subject Identifier。默认通常为 Keycloak 用户 ID；若使用 pairwise subject 等 mapper，需要向身份管理员确认，不能用用户名、邮箱或门户侧显示名替代。一个外部身份不能覆盖已有的其他用户绑定。可用相同参数把 `bind` 换成 `unbind`，解除绑定同时撤销该身份的现有 KBot SSO 会话，不影响本地登录。

配置为空或 `enabled = false` 时，原 KBot 本地认证继续运行，SSO 入口不启用。启用后 Keycloak 临时不可用也不会阻止本地登录。

## 验收

- 在同一浏览器先登录门户，点 KBot 卡片，已有有效 Keycloak 会话时进入 KBot 工作台且不用再次提交密码。
- 直接访问 KBot，确认本地登录仍可用。同一个已绑定用户从两种入口进入时，只看到现有授权范围内的 App 和 Domain。
- 未绑定用户、已停用的 KBot 用户和重复使用的回调或一次性交接凭据不能建立会话。
- SSO 退出后，本次登录签发的 KBot 根会话及业务 Token 不再有效。KBot 不退出 Keycloak 的全局会话；重新点击门户仍可免密登录。OIDC 会话使用 KBot 配置的固定期限，续签不能将其延长到期限之后。
