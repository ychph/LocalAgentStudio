# Local Agent Studio

一个本地优先的个人 Agent 工作台，用来试验对话记忆、文档审校和低成本串行协作。后端使用 Python、FastAPI、LangGraph 和 SQLite，浏览器界面为中文。当前公开版基于 V14.2，仍在开发中。

仓库提供工作台和调度代码。需要自行准备模型服务，不包含模型权重、私人数据、实验室部署脚本或外部项目管理程序。尚未通过对照实验证明多轮检查能提升小模型准确率。

## 从本地模型开始

准备 Python 3.12 和一个提供 OpenAI 兼容接口的本机模型服务。以下为 Windows PowerShell 示例，在仓库根目录执行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

编辑 `.env`，把 `AGENT_MODEL` 换成服务实际加载的模型 ID，检查 `AGENT_BASE_URL` 端口和 `/v1` 路径。示例使用 LM Studio 本机端点。已有配置时请保留自己的 .env。

```powershell
.\.venv\Scripts\python.exe -m uvicorn agentproject.main:app --host 127.0.0.1 --port 8013
```

打开 [本机工作台](http://127.0.0.1:8013/)，检查模型状态，先发一个短问题。模型需支持所选模式使用的工具调用或结构化输出。后台调度仅支持单进程，关闭网页后任务可以继续，服务停止期间暂停执行。

## 可以做什么

| 功能 | 实现范围 |
| --- | --- |
| 会话与记忆 | SQLite 保存消息、记忆及修订记录。可手动管理记忆、压缩上下文、回查原文。压缩可能遗漏细节。 |
| 项目 | 每个项目独立存放会话、附件、记忆、后台任务和角色。默认项目之外使用 SQLite，未开启 Mem0 和自动 Dream。 |
| Agent 注册 | 在侧栏「平台」设置名称、职责、模型和附件访问范围。自定义角色复用受限通用流程，不能上传任意 Python 图。 |
| 后台任务 | 支持暂停、取消、检查点恢复和最多三个角色依次交接。可以共用一个模型。执行中断时未完成的步骤可能重跑。 |
| 论文审校 | 单独的 LangGraph 流程，按批读取选中的 TeX、PDF 等附件，生成候选问题和复核记录。需要本机模型端点。图像检查还需视觉模型，PDF 页面渲染需安装 Poppler 并让 pdftoppm 可用。 |
| 可选集成 | 支持配置 DeepSeek、GLM、MCP、网页工具和受限工作区。云服务需要自己的密钥及可用模型权限。示例配置关闭 MCP 和请求日志。 |

审校结果可能包含误报、遗漏和错误引文。联网核对依赖实际取回的来源，不能保证每条参考文献都存在。工作台不会自动训练模型。

## 试一次串行任务

1. 在「平台」创建项目，注册“提取”和“复核”两个角色，均选用同一个本机模型，允许读取选定附件。
2. 为提取角色填写“列出文中出现的日期和对应原句”。为复核角色填写“回到原文逐条核对日期，只报告有证据的冲突”。
3. 按顺序选择两个角色，设置总调用上限，远程调用保持为零。点击完成，回到通用模式，上传一份测试文本并输入任务，点「后台运行」。
4. 在任务中心查看交接和消耗。普通发送不会启动角色链。只接收文本的角色仍能看到上一步答案中引用的原文。

后台按请求次数、远程请求次数和估算 Token 控制整条任务链。每次推理前按输入估算加最大输出预留，重试也计数，恢复不清零。它不能代替供应商账单或账户限额，也不限制普通聊天和其他外部服务。

## 账户与安全边界

**默认免登录，访问者拥有本机管理员身份。请仅在可信设备上绑定 127.0.0.1。** 本项目未按公网多租户服务设计。不要将端口直接暴露给外部网络。

如需区分账户，停止服务后在原目录依次运行下列命令。首位用户继承原默认项目和管理员权限，之后创建的用户只能使用各自项目和本机模型。命令会显示一次个人令牌，请妥善保存。对同名用户重新执行可轮换令牌，重启服务后通过网页登录。

```powershell
.\.venv\Scripts\python.exe -m agentproject.platform_core owner
.\.venv\Scripts\python.exe -m agentproject.platform_core reviewer
```

- 账户只在应用层隔离。拥有本机文件访问权限的人仍可读取数据库。备份时停止服务并保存完整的 `.data/`，包括账户目录库。移除账户库会使应用回到免登录模式。
- 模型和工具会处理用户输入。云端模型、搜索和 MCP 可能向外部发送内容。切换模型前先检查端点和选定附件。回环地址也可能对应转发服务。
- 工作区默认受限。仅对可信目录和工具授予权限，命令执行、网络访问和第三方 MCP 都有风险。请勿提交 .env、日志、数据库、私有文件或真实凭据。

## 阅读代码与测试

| 入口 | 作用 |
| --- | --- |
| [main.py](src/agentproject/main.py) | HTTP 接口和会话请求 |
| [platform_core.py](src/agentproject/platform_core.py) | 账户、项目和角色注册 |
| [dispatch.py](src/agentproject/runtime/dispatch.py) · [agent_loop.py](src/agentproject/runtime/agent_loop.py) | 内置模式分发和通用执行循环 |
| [background.py](src/agentproject/runtime/background.py) · [job_budget.py](src/agentproject/runtime/job_budget.py) | 后台调度、角色交接和额度 |
| [paper_review.py](src/agentproject/runtime/paper_review.py) | 论文审校流程 |
| [memory](src/agentproject/memory) | 记忆检索、修订和维护 |

安装开发依赖后，在未配置私人凭据的测试环境运行 `python -m pytest -q`，使用虚拟环境中的 Python。多数测试通过模拟模型检查程序行为，不能据此判断模型效果。部分功能与测试依赖 Windows 或可选组件。
