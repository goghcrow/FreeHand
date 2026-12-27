# `kernel` 分支说明（Profile 2：极简研究 / 魔改内核版）

`kernel` 从 `lean` 分支拉出，目标是把 FreeHand 压到**一眼能通读、纯 API Key 驱动、依赖极简、单测快速跑完**的研究与二次改造底座，同时保持 `src/freehand/runtime/` 核心 ReAct 循环与协议层与官方 `microsoft/FreeHand` 高度同构，便于持续按需跟进上游核心演进。

---

## 代码规模对比

| 阶段 | 源码行数（`src/` `.py`） | `.py` 文件数 | 第三方运行依赖 |
|---|---:|---:|---|
| 官方 `main`（含 `desktop/`） | ~50,000+ | ~90+ | `prompt_toolkit`, `rich`, `anthropic`, `pillow`, Electron/npm |
| `lean`（公共精简底座） | 46,557 | 76 | `prompt_toolkit`, `rich`, `anthropic`, `pillow` |
| `kernel` 第一轮（`c04e956`） | 10,495（`runtime/` 5,965） | 24 | 仅 `anthropic`（+ 可选 `vertex`） |
| **`kernel` 当前（第二轮后）** | **8,646**（`runtime/` **5,106**） | **22** | **仅 `anthropic`**（OpenAI Responses / Chat 路径纯标准库） |

---

## 本分支结构

```text
src/freehand/
├── prompt.md             #     7 行  极简系统提示词
├── runtime/              # 5,106 行  Python 3.9 纯标准库核心引擎（12 个 .py 文件）
│   ├── agent.py          # 2,039 行  单 bash ReAct 循环 + 自管理 transcript + 计量行
│   ├── providers.py      # 1,895 行  Responses / Chat / Anthropic 协议适配与转换
│   ├── imagefiles.py     #   240 行  本地图片快照冻结
│   ├── wsclient.py       #   217 行  Responses WebSocket 客户端（mid-turn steering）
│   ├── auth.py           #   182 行  纯 API Key 凭据存储（auth.json 0600）与 stdlib HTTP 辅助
│   ├── calltrace.py      #   182 行  无损请求响应追踪
│   ├── osutil.py         #   116 行  纯 POSIX 原语壳
│   ├── tcp.py            #    92 行  多 IP 错峰建连
│   ├── progress.py       #    52 行  Opt-in 进度提醒
│   ├── shellenv.py       #    51 行  bash 环境变量过滤
│   └── pylaunch.py       #    39 行  子进程启动器
├── session.py            # 1,041 行  平面 config.json、会话存储、信任、Skills/AGENTS.md/MCP 注入
├── cli.py                #   827 行  精简 CLI 入口与核心子命令（纯 API Key 登录管理）
├── mcp.py                #   559 行  bash-based MCP CLI 客户端（已移除 HTTP OAuth）
├── repl.py               #   379 行  纯标准库无头 `-p` / `--json` / 极简行式 REPL
├── hooks.py              #   298 行  `pre_bash` / `post_bash` / `post_turn` 生命周期钩子
├── modelmetadata.py      #   172 行  离线模型窗口与 effort 元数据
├── usercommands.py       #   161 行  自定义 Markdown 命令模板与 Skills 触发
└── safepath.py           #    95 行  防越权路径删除
```

## 已裁剪内容（相对 `lean`）

### 第一轮（外围壳与重型 UI，commit `c04e956`）
- **Web 与工作台整套移除**：`src/freehand/web/`、`server.py`、`daemon.py`、`workbench.py`、`workbench_state.py`、`gitflow.py`、`html_preview.py`、`terminals.py`、`terminal_child.py`、`session_search.py`、`modelicons.py`、`model-icons.json`、`limits.py`、`suggestions.py`。
- **控制面与 ACP**：`control.py`、`acp.py`、`acp_mcp.py`。
- **重型 TUI 与渲染依赖**：`ui.py`、`tui.py`、`meter.py`、`style.py`、`terminal_theme.py`、`brand.py`、`inputs.py`、`questions.py`、`attachments.py`（移除 `prompt_toolkit`、`rich`、`pillow`）。
- **周边与 OAuth**：`mcp_oauth.py`、`snapshots.py`、`gitpaths.py`、`export.py`、`stats.py`、`updates.py`、`integrations/harbor.py`。
- **单测精简**：移除 139 个 Web/TUI/ACP/Snapshots 测试文件，保留 47 个核心单测（含新增 `tests/test_repl.py`）。

### 第二轮（内核瘦身与纯 API Key 化）
- **移除多连接档案管理（`connections.py`，542 行）**：退回平面 `config.json`，`session.set_default_provider()` 与 `save_session_setting()` 直接维护单份配置（commit `b255cec`）。
- **清理 `session.py` 残留死代码（-320 行）**：移除 `SidebarIndex`、`additional_directories` / `file_search_roots`、`checkpointing` / `checkpoint.lock`、`trash` / `_move_to_trash`、`auto_title` / `auto_titles`、`sync_catalog_later` / `models_stale`、`service_of`、`model_metadata` 及 `create()` 遗留的 `worktree`/`web` 参数（commit `b255cec`）。
- **移除 `runtime/compaction.py`（261 行）与 `Agent.compact_context()`**：回归 FreeHand 原始“模型自管理 `transcript.json`”哲学，仅在 `agent.py` 内联保留 `_is_overflow()` 溢出检测，让 `context_full` 状态正常工作（commit `7843f03`）。
- **纯 API Key 认证（`runtime/auth.py` 561 → 182 行）**：移除 ChatGPT OAuth 浏览器登录/PKCE/Refresh 流程、Google Vertex ADC 与 `AnthropicVertex` 分支、`pyproject.toml` 中的 `vertex` 可选依赖及 CLI 的 ChatGPT/Vertex 选项；`freehand login` 默认保存 API Key（如 `freehand login openai`、`freehand login anthropic`）（commit `3d71f96`）。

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

## 后续可选研究 / 改造方向

1. **精读核心引擎**：重点研读 `runtime/agent.py`（自管理 transcript、edit-revert、状态行与重试状态机）与 `runtime/providers.py`（Responses / Anthropic / Chat 协议归一化、Prompt Cache 断点与 keepalive）。
2. **进一步可选裁剪（按需）**：若只用单一协议（如只用 Responses 或只用 Anthropic），可在独立 `exp/*` 分支继续裁剪 `providers.py` 协议转换与 `wsclient.py` / `imagefiles.py`。
3. **二次实验**：从 `kernel` 拉出 `exp/<topic>` 分支开展自定义工具、调度循环或上下文策略实验，保持 `kernel` 本身干净稳定。
