# FreeHand 功能模块全景拆解与裁剪评估

> 基线：`lean` 分支（`936c76d`，已完成第一轮裁剪：去掉非中英文 README、Electron `desktop/`、Copilot 桥接、Windows 重实现）。
> 基线代码总量：**46,557 行**（Python `26,481` 行 / 52 文件 + Web 前端 `20,076` 行 / 24 文件；另含 `1.8 MB` 模型元数据 JSON 与 `45,697` 行单测）。
> 表中 **近 60 次改动** 统计自上游 `main~60..main`。

---

## 整体依赖与分层图

```mermaid
flowchart TD
    L0["Layer 0: Runtime 极简内核 (~6.0k 行)\nagent / providers / auth / osutil / wsclient ..."]
    L1["Layer 1: 会话与扩展层 (~4.1k 行)\nsession / connections / mcp / hooks / questions"]
    L2["Layer 2: 可选辅助功能 (~2.3k 行)\nsnapshots / export / stats / limits / suggestions / updates / harbor"]
    L3["Layer 3: CLI + TUI 终端界面 (~8.4k 行)\ncli / ui / tui / inputs / meter / style"]
    L4["Layer 4: 程序化控制面 (~1.5k 行)\ncontrol.py"]
    L5["Layer 5: ACP 外部 IDE 协议 (~0.8k 行)\nacp / acp_mcp"]
    L6A["Layer 6A: Web 对话核心 (~16.6k 行)\nserver / daemon / session_search / app.js / md.js / i18n"]
    L6B["Layer 6B: Web Workbench 工作台 (~5.9k 行)\nworkbench / gitflow / html_preview / workbench.js / panels.js"]
    L6C["Layer 6C: Web 内置终端 (~0.5k 行)\nterminals / terminal_child / terminal.js"]

    L1 --> L0
    L2 --> L1
    L3 --> L1
    L3 --> L2
    L4 --> L1
    L4 --> L2
    L5 --> L4
    L6A --> L4
    L6B --> L6A
    L6C --> L6B
```

---

## Layer 0：Runtime 极简内核（5,965 行 Python + 7 行 prompt，Python 3.9 纯标准库）

| 模块 | 文件 | 行数 | 近 60 次改动 | 职责说明 | `kernel` 去留 |
|---|---|---:|---:|---|---|
| 系统提示词 | [prompt.md](../../src/freehand/prompt.md) | 7 | 0 | 给模型的极简环境说明（单 bash 工具 + 自编辑 `transcript.json` + 计量行） | 保留 |
| Agent 主循环 | [agent.py](../../src/freehand/runtime/agent.py) | 2,238 | 6 | 单 ReAct 循环、bash 工具与超时、transcript 改写检测、token/费用/耗时计量、重试与恢复 | 保留（保持与官方同构） |
| 模型协议层 | [providers.py](../../src/freehand/runtime/providers.py) | 1,915 | 1 | OpenAI Responses、OpenAI Chat Completions、Anthropic Messages 及跨协议 transcript 转换 | 保留（保持与官方同构） |
| 认证与密钥库 | [auth.py](../../src/freehand/runtime/auth.py) | 561 | 0 | ChatGPT Plus/Pro OAuth + Vertex ADC + `~/.freehand/auth.json` | 暂留（下一波评估） |
| WebSocket & TCP | [wsclient.py](../../src/freehand/runtime/wsclient.py) + [tcp.py](../../src/freehand/runtime/tcp.py) | 309 | 0 | Responses API WebSocket 模式 + 多 IP 错峰 TCP 建连 | 保留 |
| 可选滚动摘要 | [compaction.py](../../src/freehand/runtime/compaction.py) | 261 | 0 | Opt-in 滚动摘要压缩（默认关闭） | 暂留（下一波评估） |
| 本地图片冻结 | [imagefiles.py](../../src/freehand/runtime/imagefiles.py) | 240 | 1 | 固化 transcript 引用的本地图片快照 | 保留 |
| 无损调用追踪 | [calltrace.py](../../src/freehand/runtime/calltrace.py) | 182 | 0 | 无损落盘每次模型请求与响应（供 `freehand trace` 复盘） | 保留 |
| POSIX 原语壳 | [osutil.py](../../src/freehand/runtime/osutil.py) | 116 | 0 | 纯 POSIX 的进程组/文件锁/原子替换封装 | 保留 |
| 进度汇报提醒 | [progress.py](../../src/freehand/runtime/progress.py) | 52 | 0 | Opt-in 长任务进度汇报提醒（默认关闭） | 暂留（下一波评估） |
| Shell 环境与启动 | [shellenv.py](../../src/freehand/runtime/shellenv.py) + [pylaunch.py](../../src/freehand/runtime/pylaunch.py) + [run.sh](../../src/freehand/runtime/run.sh) | 98 | 0 | bash 环境变量过滤策略 + Python 子进程启动器 | 保留 |

---

## Layer 1：会话、配置与扩展能力层（~4,060 行）

| 模块 | 文件 | 行数 | 近 60 次改动 | 职责说明 | `kernel` 去留 |
|---|---|---:|---:|---|---|
| 会话与设置中心 | [session.py](../../src/freehand/session.py) + [safepath.py](../../src/freehand/safepath.py) | 1,553 | 7 | 会话生命周期、`config.json`、目录信任、首消息环境/Skills/`AGENTS.md`/MCP 注入、服务商预设 | 保留（去除 Web/Export 耦合） |
| 多连接档案管理 | [connections.py](../../src/freehand/connections.py) | 427 | 0 | 命名连接档案、跨连接切换模型 | 暂留（解耦 `workbench.py`，后续再决定） |
| 离线模型元数据 | [modelmetadata.py](../../src/freehand/modelmetadata.py) + `model-metadata.json` | 172 | 0 | 模型上下文窗口、reasoning effort 档位与单价 | 保留 |
| MCP CLI 客户端 | [mcp.py](../../src/freehand/mcp.py) | 589 | 1 | `freehand mcp add/tools/call`，通过 bash 调用 stdio/HTTP MCP | 保留 |
| MCP HTTP OAuth | `mcp_oauth.py` | 401 | 1 | 远端 HTTP MCP 的 OAuth 2.1 自动注册与 PKCE 登录 | **在 `kernel` 中移除** |
| 生命周期 Hooks | [hooks.py](../../src/freehand/hooks.py) | 298 | 0 | `~/.freehand/config.json` 配置的 `pre_bash`/`post_bash`/`post_turn` 钩子 | 保留 |
| 交互式提问工具 | `questions.py` | 286 | 3 | 交互模式下向模型注入提问工具 | **在 `kernel` 中移除** |
| 自定义斜杠命令 | [usercommands.py](../../src/freehand/usercommands.py) | 161 | 0 | Markdown 命令模板与 Skills 快捷触发 | 保留 |
| 图片附件配额 | `attachments.py` | 67 | 0 | Web/TUI 用户贴图配额与缩放 | **在 `kernel` 中移除** |

---

## Layer 2：辅助与周边功能（~2,340 行）

| 模块 | 文件 | 行数 | 近 60 次改动 | 职责说明 | `kernel` 去留 |
|---|---|---:|---:|---|---|
| Git 快照回滚 | `snapshots.py` + `gitpaths.py` | 930 | 4 | 每轮 shadow git 快照、`/undo`、`/diff` | **在 `kernel` 中移除** |
| 会话导出与回放 | `export.py` | 576 | 4 | journal 回放结构 + 单文件 HTML / Markdown 导出 | **在 `kernel` 中移除** |
| Harbor 评测适配 | `integrations/harbor.py` | 240 | 0 | Harbor benchmark 容器集成 | **在 `kernel` 中移除** |
| ChatGPT 额度查询 | `limits.py` | 198 | 0 | 调本机 `codex` app-server 查订阅额度 | **在 `kernel` 中移除** |
| 下一句预测建议 | `suggestions.py` + `web/suggestions.js` | 242 | 2 | Opt-in 后台猜测下一句输入 | **在 `kernel` 中移除** |
| Token 账单对比 | `stats.py` | 151 | 0 | 汇总 FreeHand/Codex/Claude Code 本地日志 | **在 `kernel` 中移除** |
| 新版本后台检查 | `updates.py` | 98 | 1 | 每日检查官方新版本并提示升级 | **在 `kernel` 中移除** |

---

## Layer 3：CLI 与终端交互界面（8,448 行）

| 模块 | 文件 | 行数 | 近 60 次改动 | 职责说明 | `kernel` 处理 |
|---|---|---:|---:|---|---|
| CLI 总入口 | [cli.py](../../src/freehand/cli.py) | 1,440 | 3 | 参数解析、无头 `-p` 与 15 个子命令 | **大幅瘦身**（仅留核心子命令） |
| 终端会话主控 | `ui.py` | 3,794 | 8 | Rich 渲染、22 个斜杠命令、登录向导 | **在 `kernel` 中以极简 `repl.py` 替代** |
| 全屏 TUI | `tui.py` | 2,136 | 4 | `prompt_toolkit` 底部输入区、弹窗选择器、Vim/鼠标模式 | **在 `kernel` 中移除** |
| 输入补全与贴图 | `inputs.py` | 446 | 1 | `/` 和 `@file` 补全、贴图路径解析 | **在 `kernel` 中移除** |
| 终端视觉件 | `meter.py` / `style.py` / `terminal_theme.py` / `brand.py` | 658 | 0 | 底栏上下文动效、亮暗色主题、OSC 探测、Logo | **在 `kernel` 中移除** |

---

## Layer 4 ~ Layer 6：控制面、ACP 与 Web 体系（25,671 行，占 `lean` 55%）

| 层级 | 主要文件 | 行数 | 近 60 次改动 | 职责说明 | `kernel` 处理 |
|---|---|---:|---:|---|---|
| Layer 4 控制面 | `control.py` | 1,458 | 5 | 供 Web 与 ACP 共用的并发事件流会话驱动 | **在 `kernel` 中移除** |
| Layer 5 ACP | `acp.py` + `acp_mcp.py` | 796 | 0 | ACP v1 stdio JSON-RPC IDE 协议与客户端 MCP 桥接 | **在 `kernel` 中移除** |
| Layer 6A Web 对话核心 | `server.py` / `daemon.py` / `session_search.py` / `modelicons.py` / `web/{app,md,i18n,timeline,state,auth,splash,...}` | 16,657 | **24+** | HTTP/SSE 服务与原生 JS 聊天单页应用 | **在 `kernel` 中移除** |
| Layer 6B Web Workbench | `workbench.py` / `gitflow.py` / `workbench_state.py` / `html_preview.py` / `web/{workbench,panels,file-icons}.*` | 5,955 | 5 | 浏览器侧栏文件树、Git 操作、设置面板、HTML 预览 | **在 `kernel` 中移除** |
| Layer 6C Web 内置终端 | `terminals.py` / `terminal_child.py` / `web/terminal.js` | 509 | 1 | 浏览器内嵌 POSIX PTY 终端 | **在 `kernel` 中移除** |

---

## 三种目标精简形态参考

| 形态 | 对应分支 | 保留范围 | 预估源码体量 |
|---|---|---|---:|
| Profile 1：纯净终端版 | 未来可从 `lean` 拉 `tui` | Runtime + Session/MCP/Hooks + 完整 CLI/TUI | ~18,000 行 |
| **Profile 2：极简研究/魔改内核版** | **`kernel`**（本轮目标） | **Runtime（原样）+ 精简 Session/Connections/MCP/Hooks + 极简 `cli.py` & `repl.py`（无头 `-p` / `--json` / 行式 REPL）** | **~8,500 ~ 9,500 行** |
| Profile 3：保留 Web 对话 | 未来可从 `lean` 拉 | 保留 Web 对话 + TUI，仅砍 ACP/Harbor/Stats/Updates/Limits/Snapshots 等 | ~36,000 ~ 43,000 行 |
