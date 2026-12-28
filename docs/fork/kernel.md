# `kernel` 分支说明（Profile 2：极简研究 / 魔改内核版）

`kernel` 从 `lean` 分支拉出，目标是把 FreeHand 压到**一眼能通读、纯 API Key 驱动、依赖极简、体积轻巧、单测快速跑完**的研究与二次改造底座，同时保持 `src/freehand/runtime/` 核心 ReAct 循环与三协议层与官方 `microsoft/FreeHand` 高度同构，便于持续按需跟进上游核心演进。

---

## 代码规模对比

| 阶段 | 源码行数（`src/` `.py`） | `.py` 文件数 | 静态数据 / 第三方运行依赖 |
|---|---:|---:|---|
| 官方 `main`（含 `desktop/`） | ~50,000+ | ~90+ | 1.39 MB JSON + `prompt_toolkit`, `rich`, `anthropic`, `pillow`, Electron/npm |
| `lean`（公共精简底座） | 46,557 | 76 | 1.39 MB JSON + `prompt_toolkit`, `rich`, `anthropic`, `pillow` |
| `kernel` 第一轮（`c04e956`） | 10,495（`runtime/` 5,965） | 24 | 1.39 MB JSON + 仅 `anthropic`（+ 可选 `vertex`） |
| `kernel` 第二轮（`a605df9`） | 8,646（`runtime/` 5,106） | 22 | 1.39 MB JSON + 仅 `anthropic` |
| **`kernel` 当前（第三轮后）** | **7,965**（`runtime/` **5,046**） | **21** | **零静态大表 + 仅 `anthropic`**（OpenAI Responses / Chat 路径纯标准库） |

---

## 本分支结构

```text
src/freehand/
├── prompt.md             #     7 行  极简系统提示词
├── runtime/              # 5,046 行  Python 3.9 纯标准库核心引擎（12 个 .py 文件）
│   ├── agent.py          # 1,986 行  单 bash ReAct 循环 + 自管理 transcript + 计量行 + 三层重试
│   ├── providers.py      # 1,888 行  Responses / Chat / Anthropic 原生协议适配与转换
│   ├── imagefiles.py     #   240 行  本地图片 SHA-256 快照冻结
│   ├── wsclient.py       #   217 行  Responses WebSocket 客户端（mid-turn steering）
│   ├── auth.py           #   182 行  纯 API Key 凭据存储（auth.json 0600）与 stdlib HTTP 辅助
│   ├── calltrace.py      #   182 行  无损请求响应追踪
│   ├── osutil.py         #   116 行  纯 POSIX 原语壳
│   ├── tcp.py            #    92 行  Happy Eyeballs 多 IP 错峰建连
│   ├── progress.py       #    52 行  Opt-in 进度提醒
│   ├── shellenv.py       #    51 行  bash 环境变量过滤
│   └── pylaunch.py       #    39 行  子进程启动器
├── session.py            #   834 行  平面 config.json、会话存储、信任、Skills/AGENTS.md/MCP 注入
├── cli.py                #   751 行  精简 CLI 入口与核心子命令（5 项核心 API Key 预设）
├── mcp.py                #   559 行  bash-based MCP CLI 客户端（已移除 HTTP OAuth）
├── repl.py               #   378 行  纯标准库无头 `-p` / `--json` / 极简行式 REPL
├── usercommands.py       #   161 行  自定义 Markdown 命令模板与 Skills 触发
├── hooks.py              #   133 行  `pre_bash` / `post_bash` / `post_turn` 生命周期钩子
└── safepath.py           #    95 行  防符号链接越权读写删
```

## 已裁剪内容（相对 `lean`）

### 第一轮（外围壳与重型 UI，`c04e956`）
- **Web 与工作台整套移除**：`src/freehand/web/`、`server.py`、`daemon.py`、`workbench.py`、`workbench_state.py`、`gitflow.py`、`html_preview.py`、`terminals.py`、`terminal_child.py`、`session_search.py`、`modelicons.py`、`model-icons.json`、`limits.py`、`suggestions.py`。
- **控制面与 ACP**：`control.py`、`acp.py`、`acp_mcp.py`。
- **重型 TUI 与渲染依赖**：`ui.py`、`tui.py`、`meter.py`、`style.py`、`terminal_theme.py`、`brand.py`、`inputs.py`、`questions.py`、`attachments.py`（移除 `prompt_toolkit`、`rich`、`pillow`）。
- **周边与 OAuth**：`mcp_oauth.py`、`snapshots.py`、`gitpaths.py`、`export.py`、`stats.py`、`updates.py`、`integrations/harbor.py`。

### 第二轮（内核瘦身与纯 API Key 化，`b255cec`..`3d71f96`）
- 移除 `connections.py`（542 行），退回平面 `config.json`；清理 `session.py` 残留 Web/TUI/Snapshots 死代码（-320 行）。
- 移除 `runtime/compaction.py`（261 行）与 `Agent.compact_context()`，仅在 `agent.py` 内联保留 `_is_overflow()`。
- `runtime/auth.py` 精简为纯 API Key 模式（561 → 182 行），移除 ChatGPT OAuth 浏览器登录流与 Google Vertex ADC / `vertex` 可选依赖。

### 第三轮（收口死挂件、1.4 MB 离线大表与边缘能力，`c77cfa9`..`f438f54`）
- **清理残余死代码（`c77cfa9`）**：移除 `hooks.py` 中原 TUI 专用的 `StatusLineCommand` 一族（298 → 133 行）、`agent.py` 中的 `tools_gate` / `user_input` 挂件，并修复 `repl.py` 重复触发 `on_session_start` 的问题。
- **移除 1.39 MB 离线模型大表与目录同步（`3f95068`）**：删除 `src/freehand/model-metadata.json`（53,667 行）与 `src/freehand/modelmetadata.py`（172 行），移除 `models.dev` 同步代码与 `freehand models --sync`；保留轻量 `CONTEXT_WINDOWS` 与按需 `models.json` 缓存。
- **移除 Persistent 24h 推理时钟（`33e3d91`）**：删除 `agent.py`/`providers.py`/`session.py`/`cli.py` 中的 `persistent` 时钟分支与 `tests/test_persistent.py`。
- **精简云厂商预设（`f438f54`）**：`session.SERVICES` 从 21 家收口为 5 项核心预设（`openai`、`anthropic`、`openrouter`、`gemini`、`deepseek`），消除 `cli.KEY_SERVICES` 重复定义，移除 Bedrock/Azure 占位模板与 `--region`/`--resource`/`--deployment` 参数（其他兼容服务仍可经 `--provider` / `--api-base` / `--api-key-env` 或 `config.json` 直连）。

## 三种使用形态

```bash
# 0. 保存 API Key（或直接 export OPENAI_API_KEY / ANTHROPIC_API_KEY）
freehand login openai
freehand status

# 1. 无头执行（过程输出到 stderr，最终回复输出到 stdout）
freehand -p "check git status and summarize"
freehand -c -p "follow up in the same session"

# 2. 结构化 NDJSON 事件流（方便外接自研 UI 或编排器）
freehand -p "check git status" --json

# 3. 极简行式 REPL（纯 stdlib input/readline，不劫持全屏）
freehand
# 内置命令：/new /resume /fork /model /effort /context /status /trace /help /quit
```

## 文档与后续方向

- 源码精读笔记见 `docs/fork/reading-notes.md`。
- 后续具体魔改实验（如自定义工具、上下文记忆策略、单协议极致精简等）建议从 `kernel` 拉出独立的 `exp/<topic>` 分支进行，保持 `kernel` 底座干净稳定。
