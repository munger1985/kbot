# KBot 4.0 部署指南

> 数据保护（开发中）：计划按数据库类型独立部署备份 Worker，恢复仅在隔离空环境执行。当前安装包不含这些独立镜像。详见[容器部署架构与现有配置](../../scripts/deployment/aiops_data_protection/README.md)。

## 前置条件

- Linux x86_64；
- Python 3.10 或更高版本；
- Oracle Database 26ai，应用表空间使用 ASSM；
- 运行模型托管进程时准备相应 CPU/GPU、模型文件和 Provider 凭据；
- Portal/APEX 只访问 Main API，内部服务端口位于受控网络。

生产环境应为每个服务构建独立运行单元。当前共享 Oracle Schema，但服务可以部署
在不同主机；仅在开发机使用 `start_kbot.sh` 一次启动全部进程。单机容器交付、镜像
构建和后续 OCIR 发布使用 `installation/` 下的统一工具，详见
`installation/README.md`。

容器部署必须先填写权限为 `0600` 的 `installation/dev/deployment.ini`。
`[apps]` 开关决定实际启动的 App 进程及空库 Schema 初始化范围；选择 AIOps 后还可在
同一配置单的 `[observability.*]` 段选择 Prometheus、Loki、Alloy 和 Exporter；
实时图表统一由 AIOps 原生监控页面提供。
确认配置后使用无参数 `installation/dev/kbot-deploy`，不要分别手工拼接 Compose 命令。

## 单机容器部署的 Oracle Secret

新建 Oracle Schema 后，用户名写入部署配置，密码不写入 INI、镜像、Git 或命令行。
先在部署机的仓库根目录创建配置单并限制权限：

```bash
cp installation/dev/deployment.ini.example installation/dev/deployment.ini
chmod 600 installation/dev/deployment.ini
```

填写 Oracle 地址和 Schema 用户名：

```ini
[database]
host = 10.0.0.20
port = 1521
service_name = KBOTPDB
username = kbot_prod

[secrets]
oracle_password_file = secrets/oracle_password
master_key_file = secrets/master_key
```

然后由发布工具一次完成 Secret 文件准备：

```bash
installation/dev/kbot-release prepare-secrets \
  --config installation/dev/deployment.ini
```

命令会在终端无回显地要求输入并再次确认 Oracle Schema 密码，并在首次部署时随机生成
KBot 主密钥。两个路径都从配置单 `[secrets]` 读取，文件权限自动设置为 `0600`；命令
不会输出 Secret 内容。再次执行时默认保留两个已有文件，因此可安全用于升级前检查。

Oracle Schema 密码完成数据库侧轮换后，显式更新密码文件：

```bash
installation/dev/kbot-release prepare-secrets \
  --config installation/dev/deployment.ini \
  --replace-oracle-password
```

该参数只更新 Oracle 密码，不轮换 KBot 主密钥。主密钥用于平台加密和密钥派生，首次生成后
必须随生产 Secret 一起安全备份，并在升级、回滚和服务器迁移时恢复同一个文件；丢失或
重新生成会导致已有加密凭据无法解密。不得把 `installation/dev/secrets/` 加入发布包或
源码备份，也不要使用 `printf`、Shell 历史或聊天消息传递数据库密码。

准备完成后先校验配置，再执行无参数部署入口：

```bash
installation/dev/kbot-release validate \
  --deployment-config installation/dev/deployment.ini
installation/dev/kbot-deploy
```

渲染后的 Compose 将 Oracle 密码挂载为 `/run/secrets/kbot_oracle_password`，容器入口只在
进程内设置 `KBOT_ORACLE_PASSWORD`；KBot 主密钥使用同样的 Secret 注入方式。后文
`KBOT_ORACLE_PASSWORD`、`KBOT_MASTER_KEY` 环境变量示例适用于源码、systemd 或其他非
Compose 编排，不需要与此容器 Secret 方式重复配置。

## 空白环境一键部署

先准备 `configuration/kbot.toml` 和 Secret。目标必须是没有任何 `KBOT_%` 表或
视图的空白 Schema，然后在仓库根目录执行：

```bash
bash scripts/deployment/bootstrap_kbot.sh --production
```

脚本依次安装锁定依赖和内部包、校验配置与 25 进程拓扑、解析服务的
规范 DDL、检查 Oracle 权限与空库条件、创建表/视图/索引/约束，并初始化默认 App
角色、权限、角色映射和 Prompt Catalog。它不会重置已有 Schema，也不会创建
Domain、用户、成员授权、业务 Agent、模型或知识库数据。

只验证安装、配置和 Schema 计划而不连接数据库：

```bash
bash scripts/deployment/bootstrap_kbot.sh --production --schema-dry-run
```

## 安装

下载或克隆明确的 4.0 Release/Commit 后，开发环境安装锁定的第三方依赖和全部
editable 内部包：

```bash
bash scripts/deployment/install_workspace.sh
```

每个服务和共享包都有独立 `pyproject.toml`。安装脚本按依赖顺序执行
`pip install --no-deps -e`，`start_kbot.sh` 不再设置 `PYTHONPATH`。

生产环境构建并安装本地 Wheel：

```bash
bash scripts/deployment/install_workspace.sh --production
```

生产安装每次都会在 `var/release/wheels/` 下创建独立构建目录，
并仅从该目录强制重装当次构建的 Wheel。因此，即使内部包版本仍为
`4.0.0`，也不会误用之前部署留下的同名 Wheel。

### 启动时自动校验内部包

`start_kbot.sh` 在导入任何服务包之前，会比较仓库源码与当前 Python
解释器实际加载的内部包内容指纹。指纹覆盖全部 Python 文件，以及
`pyproject.toml` 声明的包内运行资源，因此能够识别“源码已更新，但
site-packages 仍是同版本旧 Wheel”的情况。

发现不一致时，启动脚本会在
`var/run/workspace-package-install.lock` 跨进程文件锁内调用规范安装脚本；
安装并复检成功后才启动服务。安装失败或复检仍不一致时，所有服务均不启动，
避免同一部署同时加载新旧包。

默认启用自动更新；如生产变更流程只允许检查，可设置：

```bash
KBOT_AUTO_INSTALL_PACKAGES=false bash start_kbot.sh
```

此时发现不一致会直接阻止启动，不会静默使用旧包。可单独执行只读检查：

```bash
python scripts/deployment/ensure_workspace_packages.py \
  --mode production --check-only
```

正式进程编排应使用统一单服务入口，而不是直接执行 `python -m`：

```bash
KBOT_PYTHON=/home/ubuntu/anaconda3/envs/kbot4/bin/python \
KBOT_INSTALL_MODE=production \
scripts/deployment/run_service.sh knowledge_core.entrypoints.api
```

systemd 或 Supervisor 并发拉起多个服务时，各进程会争用同一安装锁；第一个
进程完成更新后，其余进程只复检并启动，不会并发修改 Conda 环境。

### 同步现有数据库的 Prompt Catalog

部署包含 Prompt 内容变更的新代码后，必须使用同一运行环境把仓库 Catalog 同步到
现有 Oracle Schema。该脚本只写入 `KBOT_PLATFORM_PROMPT` 和
`KBOT_PLATFORM_PROMPT_VERSION`，不会执行 DDL，也不会修改 Domain、用户或授权：

```bash
cd /home/ubuntu/kbot4.0
KBOT_CONFIG_FILE=configuration/kbot.toml \
  /home/ubuntu/anaconda3/envs/kbot4/bin/python \
  scripts/db/sync_prompt_catalog.py
```

默认同步 Catalog 中全部服务；只更新 Agent Runtime 时可使用
`--service agent_runtime`。TOML 中的每个 Prompt 都是固定为 `1.0.0` 的文件初始化基准。
开发环境可重复执行同步，并原位更新数据库中的 `FILE_SEED@1.0.0` 正文、Hash 和契约，
不会因开发期间修改 Prompt 而创建文件版本。数据库页面修改 Prompt 时应创建并发布
`1.1.0`、`1.2.0` 等新版本，同时保留旧版本用于回退和追溯。文件同步不得覆盖
`DATABASE` 来源的版本，也不会把已有 Active 指针切回文件基准。非开发环境若发现已有
`FILE_SEED@1.0.0` 与文件 Hash 不同会明确失败；只有本次首次初始化的新 Prompt 才会
默认启用文件基准，既有 Prompt 的发布或取消发布状态始终由数据库管理。

可通过 `KBOT_PYTHON=/path/to/python` 指定解释器。未指定时，安装脚本与
`start_kbot.sh` 使用同一选择规则：优先安装到 `KBOT_CONDA_ENV`，否则自动选择
`kbot4`，仅当 `kbot4` 不存在时回退到 `cube`。安装开始时会打印目标解释器，安装后会
验证模块来源；发现其他工作区的同名 editable package 时直接失败。

例如明确安装到 `kbot4`：

```bash
KBOT_CONDA_ENV=kbot4 bash scripts/deployment/install_workspace.sh
```

### Conda OCR 依赖

Ubuntu 24.04 开发机可使用以下命令全新安装独立的 `model_ocr` 服务运行时，并让它与
Docling Parser 共用同一 Conda 环境内的 Tesseract、`tesserocr` 和语言包：

```bash
KBOT_CONDA_ENV=kbot4 \
bash scripts/deployment/install_model_ocr_ubuntu24.sh --download-models --install-service
```

安装器默认读取 `KBOT_CONFIG_FILE` 指向的部署配置；未指定时读取
`configuration/kbot.toml`。模型目录优先使用 `[paths].docling_models`，否则使用
`<data_dir>/models/docling_models`。只有临时验证其他模型副本时才需要显式设置
`KBOT_DOCLING_MODELS_DIR`。

安装器会依次识别 `CONDA_EXE`、当前 `PATH`，以及当前用户和 `/opt` 下的
`anaconda3`/`miniconda3`。若 Conda 安装在其他位置，请显式指定其可执行文件，例如：

```bash
CONDA_EXE=/srv/miniconda3/bin/conda \
KBOT_CONDA_ENV=kbot4 \
KBOT_DOCLING_MODELS_DIR=/data/docling_models \
bash scripts/deployment/install_model_ocr_ubuntu24.sh --install-service
```

`--download-models` 会通过 `docling-tools` 下载 RapidOCR 与 EasyOCR 的 Docling 模型到
`KBOT_DOCLING_MODELS_DIR`，并用 EasyOCR 补齐 KBot 所需的中文 `ch_sim` 与英文权重；它不会下载
无关的全量模型包。若该目录已有由运维同步的模型文件，可省略该参数。指定该参数时会强制补齐这两个
OCR 模型的缺失或不完整文件。安装器会安装 `easyocr`、`rapidocr`、`onnxruntime`、`tesseract` 与 `tesserocr`，验证本地
RapidOCR/EasyOCR 模型文件和中文、英文 Tesseract 语言包，再创建并启动
`kbot-model-ocr.service`。其中 ONNX Runtime 固定使用 CPU 构建，不会为开发环境引入 CUDA
工具链。它不会写入模型目录数据，也不会输出 `.env` 中的 Secret。

若依赖安装已经完成，只是在后续模型目录或运行时验证阶段失败，可避免重复安装并重新验证：

```bash
KBOT_CONDA_ENV=kbot4 \
bash scripts/deployment/install_model_ocr_ubuntu24.sh --skip-runtime-install
```

安装验证会将 Tesseract/Docling 与 EasyOCR/RapidOCR 放在独立 Python 进程中执行。EasyOCR 的
PyTorch 依赖会加载自己的图像库，不能与 `tesserocr` 合并为一次导入验证，否则可能产生不影响
两个独立服务运行的动态库加载顺序错误。

若旧环境曾混用 Conda 与 pip 安装 `onnxruntime`，出现 `OrtEpAssignedNode` 导入错误时，先以
实际 Conda 路径执行以下修复，再重新运行安装器：

```bash
/home/ubuntu/anaconda3/bin/conda run -n kbot4 \
  python -m pip install --no-cache-dir --force-reinstall --no-deps onnxruntime==1.29.0
```

若导入 `tesserocr` 时出现 `libtiff.so.6`、`jpeg12_write_raw_data` 等动态库 ABI 错误，执行：

```bash
/home/ubuntu/anaconda3/bin/conda install -y -n kbot4 \
  --override-channels -c conda-forge --strict-channel-priority --force-reinstall \
  tesseract tesserocr libtiff libjpeg-turbo
```

Knowledge Core Parser 默认通过 Docling 的 `TesseractOcrOptions` 执行中英文 OCR。
`requirements.txt` 中的 Docling 不包含可选的 Tesseract Python 绑定，因此使用 Conda
环境部署时，还必须在 KBot 实际运行的同一个环境中安装 `tesseract` 和 `tesserocr`：

```bash
conda install -n kbot4 --override-channels -c conda-forge \
  --strict-channel-priority --force-reinstall \
  tesseract tesserocr libtiff libjpeg-turbo
```

激活环境后，将 Tesseract 语言数据目录保存为该环境的持久变量：

```bash
conda activate kbot4
conda env config vars set TESSDATA_PREFIX="$CONDA_PREFIX/share/tessdata/"
conda deactivate
conda activate kbot4
```

安装后必须确认 Python 绑定可导入，并且语言列表至少包含简体中文 `chi_sim` 和英文
`eng`：

```bash
tesseract --version
tesseract --list-langs
python -c "import tesserocr; print(tesserocr.tesseract_version()); print(tesserocr.get_languages())"
```

如果部署使用 `KBOT_CONDA_ENV` 指定了其他环境，应将以上命令中的 `kbot4` 替换为
实际环境名。Parser 进程由 systemd 或其他进程管理器启动时，也必须继承该环境保存的
`TESSDATA_PREFIX`，否则 Docling 可能能导入 `tesserocr`，但仍无法加载中文语言数据。

`model_ocr` 为 AIOps 对话图片提供独立 OCR；其 `local_tesseract` 可复用以上 Tesseract
二进制和语言包，但不会调用 Docling。选择 `local_easyocr` 或 `local_rapidocr` 时，安装
工作区依赖后由对应 Provider 按模型目录参数加载本地模型；生产环境应先以一张不含敏感
信息的样图通过 OCR 服务的模型连接测试验证。

已有 Schema 首次启用类别 6 前，由 Schema Owner 执行
`database/oracle/operations/enable_model_serving_ocr_category.sql`。该脚本幂等删除旧的
`CK_AI_MODEL_CATEGORY`；类别定义与 Provider 的匹配由 Model Serving 应用层校验，不以
数据库检查约束固化，便于后续类别演进。

KBot 与其他使用 `platform_core`、`agent_runtime` 等相同 Import 名的项目不能同时在
一个 Python 环境中以 editable 模式安装。遇到来源冲突时应使用 KBot 专用环境，不能通过
调整 `PYTHONPATH` 或忽略来源检查绕过。
脚本会创建或补齐本地 `.env` 中的统一托管凭据加密密钥与版本；已有值不会覆盖。
生产使用外部 Secret 时设置 `KBOT_SKIP_LOCAL_ENV_INIT=1`。

## 配置与 Secret

### Oracle RMAN 初始化（可选）

使用 Oracle 19c 或 26ai 自动备份时，在安装输入 `deployment.ini` 中设置以下全局配置，部署时写入 AIOps Worker 使用的运行时 TOML。INI 路径不加引号，直接编辑 TOML 时须给路径加双引号。

```ini
[aiops.network_backup]
oracle19_home = /opt/oracle/client19
oracle26_home = /opt/oracle/client26
oracle_permit_cdb_from_pdb = false
```

`oracle19_home`、`oracle26_home` 分别是执行端 19c、26ai 完整 Oracle Client 的默认目录，须包含 SQL*Plus 和 RMAN，默认要求目录树及父目录由 root 持有且不可由组或其他用户写入。客户端需另行准备。开关默认关闭；仅经 DBA 批准才改为 `true`，对共用配置的所有 PDB 资源生效。计划仍须明确选择整个 CDB 并确认授权，不会自动扩大备份范围。

Worker 按目标数据库版本选择客户端，不在两个版本间回退。19c 和 26ai 可安装在同一开发机的不同 Oracle Home，分别提供 `bin/sqlplus`、`bin/rman` 和 `lib`。26ai 客户端可能显示 `Release 23.0` 和完整的 `Version 23.26.x`，不能只凭 `Release 23` 判断。只安装 19c 时可继续备份 19c；26ai 计划在缺少匹配工具时会停在预检。修改路径后重启对应 Worker，无需重新初始化数据库。

备份目录在计划中填写 Oracle 数据库进程可写的绝对路径（Docker 使用数据库容器内持久卷），不创建 Oracle DIRECTORY 对象。恢复演练只允许使用隔离空环境。

源码开发环境对应 `configuration/kbot.toml` 的同名节。

仅限本机开发：在运行时 TOML 的 `[aiops.network_backup]` 下显式设置 `oracle_allow_dev_user_home = true`（默认 `false`），可使用当前非 root Worker 账号安装的客户端。仅对对应版本的 `oracle19_home` 或 `oracle26_home` 生效；其他计划路径仍按 root 整树校验。检查父目录、工具、动态库和网络配置等运行依赖，不要求安装器、文档和静态归档只读。运行依赖不得由组或其他用户写入，库别名仅限同目录。此模式信任该开发账号，不适用于共享或生产环境。非开发环境启用时配置校验失败。

### 通用配置

复制唯一配置样例：

```bash
cp configuration/kbot.toml.example configuration/kbot.toml
cp .env.example .env
```

`configuration/kbot.toml` 只保存环境、数据/日志目录、Oracle 地址、全局 Embedding
维度、模型 Key 摘要和可选外部端点。公开 Main API 的 App Key 保存在数据库中，不进入
部署配置。服务端口、超时、Lease 和安全上限由
代码契约管理。生产可通过 `KBOT_CONFIG_FILE=/etc/kbot/kbot.toml` 指向外部文件。

至少注入：

```dotenv
KBOT_ORACLE_PASSWORD="..."
KBOT_MASTER_KEY="至少32字节的随机主密钥"
```

`KBOT_MASTER_KEY` 会按用途派生 `KBOT_USER_JWT_SECRET`。如需单独轮换普通用户登录
Token 的签名密钥，可显式注入同名环境变量，长度不得少于 32 字节。

推荐使用 systemd `EnvironmentFile`、Kubernetes Secret 或企业 Secret Manager，
不要把生产 `.env` 写入仓库。第三方 Main API 凭据由各 App 管理员在“API 客户端”页面
创建，固定绑定 App、Domain、服务账号、Scope 和 Agent；明文只显示一次。

已经使用 `001_access_control.sql` 的既有 Schema，在确认四张 `KBOT_APP_API_%` 表均不
存在后，由 DBA 仅执行一次 `database/oracle/main_api/002_app_api_clients.sql`，再运行
`scripts/db/apply_oracle_schema.py --foundation-only` 同步唯一权限目录，最后重启 Main API。
空白 Schema 由标准初始化按顺序执行 `001` 和 `002`，无需额外操作。

Main API 使用离线 Swagger UI，不依赖外部 CDN。在 `kbot.toml` 设置
`api_docs_enabled = true` 后，可访问 `http://<main-api-host>:18099/docs`，
OpenAPI JSON 位于 `/openapi.json`。

若门户页面在浏览器中直连 Main API，还必须在 `kbot.toml` 配置精确的跨域来源，例如：

```toml
api_allowed_origins = ["http://146.56.158.44:8080"]
```

修改后重启 Main API。该值必须与浏览器地址的协议、主机和端口完全一致，不能使用
末尾斜杠。若要临时允许任意网页来源，设置 `api_allowed_origins = ["*"]`。生产环境不要
将 App API Key 暴露给浏览器；用户页面应使用短期用户 Token。

## 统一核心权限规则切换

本次权限重构必须作为一个完整 Release 部署，不能只替换 Main API 或 AIOps Agent。
`platform_core` 的 App 注册表、Main API 授权入口、各业务服务、Oracle 权限目录和验收
脚本必须来自同一个提交。推荐使用蓝绿方式创建空白 Schema，并通过标准初始化器加载
当前规范；这是风险最低的生产切换方式。

若必须保留既有 KBot 4.0 数据，先停掉所有会写入 KBot Schema 的 API、Worker、Scheduler
和 Executor，完成 Schema 级备份，再由 Schema Owner 执行：

```sql
@database/oracle/operations/converge_core_authorization.sql
```

随后在安装新代码的同一 Python 环境中精确收敛并校验权限基础数据：

```bash
conda run -n kbot4 python scripts/db/apply_oracle_schema.py --foundation-only
conda run -n kbot4 python scripts/db/apply_oracle_schema.py --check-foundation
```

该过程会删除废弃的人类 Agent Grant 表、废弃权限以及系统内置角色的多余权限映射；
自定义角色保留，但引用废弃权限的映射会被删除。执行前必须导出权限表和旧 Grant 表，
回退时恢复 Schema 备份，不能把旧、新权限模型混合运行。

数据库校验通过后，安装同一 Release 的全部 Workspace 包，滚动重启所有加载
`platform_core` 的 KBot Python 服务；Main API 最后重启，避免 BFF 先使用新规则调用仍在
运行旧合同的下游服务。不得只热更新单个源码目录。

切换完成至少验收以下场景：

- 枚举 Main API 实际 FastAPI 路由表，确认每个 `/api/v1/apps/**` 业务路由都挂载
  `authorize_business_app_route` 全局核心依赖；新增路由即使遗漏局部权限调用，也必须被
  `{app_id}:use` 拒绝。
- 只有 `{app_id}:use` 的人类用户可查看并使用当前 Domain 的全部 ACTIVE Agent；不能查看
  其他 Domain 或 DRAFT、DISABLED、ARCHIVED Agent。
- 只有 `aiops:use` 的普通用户查询 Target 时，Main API 必须强制下游使用 `status=ENABLED`；
  显式请求 DISABLED Target 必须返回 403，Target 详情和管理操作继续要求
  `aiops:target_manage`。
- 移除 `{app_id}:use` 后，App 登录入口、Domain 列表、Agent、会话和运行接口立即拒绝。
- App API Client 只能访问核心注册表明确登记的方法和路径，且只能使用创建时绑定的
  ACTIVE Agent；未知子路径、跨 Domain Agent 和已撤销服务账号权限立即拒绝。
- `platform:app_grant_manage` 不能给自己授权；没有 `platform:app_manage` 时只能授予纯
  `{app_id}:use` 角色。
- 平台和 App 密码管理员不能重置 Domain 范围、安全等级或有效权限高于自己的账号。
- 执行 `python tests/acceptance/check_core_authorization_policy.py`，确认新增 App、权限、角色、
  机器路由和 Agent 规则都已进入唯一核心注册表。

通知中心由 Main API 的 Notification Worker 投影共享 Oracle Outbox。默认配置适合单机，
需要调整批量、租约、重试或 SSE 心跳时，在 `kbot.toml` 增加 `[notifications]`，字段见
`configuration/kbot.toml.example`。Outbox 状态为 `PENDING → PROCESSING → PUBLISHED`；
租约过期会回到 `PENDING`，超过重试上限进入 `QUARANTINED`。修复事件内容或对应投影代码
后，通过 Main API 的隔离重试接口重新投递。不得直接删除未发布 Outbox；Inbox 默认按事件
目录保留 90 天。删除外部 Actor 标识时，应调用 Actor 数据清理接口同步删除其 Inbox、偏好、
待办和关注记录。

## 初始化 Oracle

全新数据库执行标准 Schema 初始化时，会自动幂等创建首次登录基础数据：默认业务域
`default`、App 目录、完整权限与角色模板、受保护的 `ADMIN` 凭据及其
`platform_admin` 平台角色。`ADMIN` 不会自动成为任何 App 的成员。普通用户安全等级
默认是 `1`，`ADMIN` 固定为最高等级 `3`。
初始账号为 `ADMIN`，初始密码为 `Admin@2026!`，部署完成后应
立即重置密码。模型、Collection、Agent、会话和 AIOps 业务数据不会初始化。

既有数据库缺少基础数据时，优先执行：

```bash
python3 scripts/db/apply_oracle_schema.py --foundation-only
python3 scripts/db/apply_oracle_schema.py --check-foundation
```

旧授权结构和旧字段不提供原位升级入口。结构变化时应停服并备份需要保留的数据，重新
创建空白 Schema，再按当前规范部署；平台管理员随后通过平台接口逐 App 创建初始管理员。

在 `configuration/oracle_schema_services.ini` 选择需要部署的业务服务。`platform_core` 基础表
始终创建。先预检：

```bash
python3 scripts/db/apply_oracle_schema.py \
  --config configuration/oracle_schema_services.ini \
  --dry-run
```

KC 使用 `DBMS_ALERT` 通知 Worker，PDB 管理员需要直接授权：

```sql
GRANT EXECUTE ON SYS.DBMS_ALERT TO {KBOT_USER};
```

确认目标为空 Schema 后执行：

```bash
python3 scripts/db/apply_oracle_schema.py \
  --config configuration/oracle_schema_services.ini
```

初始化器拒绝覆盖已有 `KBOT_%` 对象。DDL 执行中断后应修复规范源并重新创建空白
Schema，不通过存量修复模式补齐对象。4.0 不读取、迁移或兼容 3.x 表和数据。完整
权限、表空间和执行顺序见 [Oracle 初始化说明](../../database/oracle/README.md)。

## 启动前检查

```bash
python3 tests/acceptance/check_configuration_contract.py
python3 scripts/deployment/check_deployment.py
python3 scripts/db/apply_oracle_schema.py --check-foundation
python3 tests/acceptance/check_oracle_schema.py
```

`check_deployment.py` 会校验 UI 使用的 `[ui].main_api_base_url`；生产环境仍使用
`kbot.example.com` 等示例地址时会拒绝启动。基础数据不完整时，检查命令返回专用退出码
`3`，并输出实际 PDB、Schema 和缺失项；数据库连接、配置或脚本运行异常仍返回通用失败，
不得误报为“系统尚未初始化”。这些命令属于部署和数据治理流程，不属于服务启动流程。
`start_kbot.sh` 不执行基础数据校验或修复；它只校验启动必需的包、配置和进程条件，
数据漂移由上述独立检查与受控 SQL 处理。

先启动 Oracle 和外部依赖，再按以下顺序启动：

1. Model Serving；
2. Knowledge Core API、Parser、Projection Worker；
3. Knowledge Retrieval App API；
4. Data Query API、Worker；
5. Agent Runtime API、Worker；
6. AIOps API、DB Executor、Worker、Scheduler；
7. Main API、Notification Worker。

各模块入口位于 `services/<service>/src/<package>/entrypoints/`。开发环境可执行：

```bash
bash start_kbot.sh
bash stop_kbot.sh
bash restart_kbot.sh
```

开发模式还会启动 `tools/dev_console/` 静态服务器，发布开发日志页和 `ui/`
正式页面；生产不得启用测试认证绕过或开发日志接口。

## 数据与日志

`data_dir` 派生 KC 对象、Agent 附件、AIOps Artifact 和模型缓存目录。生产部署应
使用持久卷并纳入备份。每个服务仅写：

- `<log_dir>/<service>/runtime.log`；
- `<log_dir>/<service>/access.log`。

日志页面只在开发环境开放。生产接入日志采集系统时按服务目录采集，使用
`trace_id/run_id/task_id` 关联跨服务调用。

## 验收与发布

发布前执行：

```bash
python3 scripts/release/verify_release.py
```

发布候选环境应同时执行 Oracle 与 Data Query 外部数据库 Smoke：

```bash
export KBOT_DQ_SMOKE_POSTGRES_PASSWORD='由测试环境 Secret 提供'
export KBOT_DQ_SMOKE_POSTGRES_DATABASE='kbot_dq_smoke'
export KBOT_DQ_SMOKE_POSTGRES_USERNAME='kbot_smoke'
export KBOT_DQ_SMOKE_MYSQL_PASSWORD='由测试环境 Secret 提供'
python3 scripts/release/verify_release.py --profile rc
```

`rc` 档位自动强制 Oracle 实库、Data Query 外部数据库 Smoke 和干净工作树门禁；
缺少相应测试环境或 Secret 时会失败，不会降级成 developer 证据。

PostgreSQL/MySQL 的主机、端口、数据库、账号和 Schema 可通过同名前缀的
`KBOT_DQ_SMOKE_POSTGRES_*`、`KBOT_DQ_SMOKE_MYSQL_*` 环境变量覆盖。Smoke 只创建固定
测试表并在结束时删除，不将密码写入日志或发布证据。

验收至少覆盖健康检查、Oracle Schema、模型目录、文件入库解析、全文/向量检索、
Agent SSE 与引用、AIOps 受控执行和 Domain 隔离。公开调用方只使用 `/api/v1`；
`/internal/v1` 不进入外部网关。

## 下载 Knowledge Core 使用的 Docling 模型

```bash
docling-tools models download layout tableformer easyocr \
  --force --output-dir models
```

当前 `KcDoclingConverter` 固定使用 Layout，默认启用 TableFormer，并支持从默认 Tesseract
切换到 EasyOCR。它没有启用 Docling 的 VLM、公式、图片分类、图表抽取、RapidOCR 或
Nemotron OCR，因此正式 1.0 离线包只携带上述三个模型目录。以后启用新的 Docling 能力
时，先更新 `installation/releases/1.0-docling-models.json`、重新制作离线包并完成断网
解析验收，不能让生产容器运行时自行下载模型。
