# `kernel` 分支说明（Profile 2：极简研究 / 魔改内核版）

`kernel` 从 `lean` 分支拉出，目标是把 FreeHand 压到**一眼能通读、依赖极简、单测秒级跑完**的研究与二次改造底座，同时保持 `src/freehand/runtime/` 与官方 `microsoft/FreeHand` 高度同构，便于持续跟进核心引擎演进。

---

## 代码规模对比

| 阶段 | 源码行数（`src/`） | 源码文件数 | 第三方运行依赖 |
|---|---:|---:|---|
| 官方 `main`（含 `desktop/`） | ~50,000+ | ~90+ | `prompt_toolkit`, `rich`, `anthropic`, `pillow`, Electron/npm |
| `lean`（公共精简底座） | 46,557 | 76 | `prompt_toolkit`, `rich`, `anthropic`, `pillow` |
| **`kernel`（本分支）** | **~10,500**（其中 `runtime/` 占 5,965） | **23** | **仅 `anthropic`**（OpenAI Responses / Chat 路径纯标准库） |

---

## 本分支结构

```text
src/freehand/
├── prompt.md             #     7 行  极简系统提示词
├── runtime/              # 5,965 行  与官方高度同构（Python 3.9 纯标准库，暂保持原样）
│   ├── agent.py          # 2,238 行  单 bash ReAct 循环 + 自管理 transcript + 计量行
│   ├── providers.py      # 1,915 行  Responses / Chat / Anthropic 及跨协议转换
│   ├── auth.py           #   561 行  ChatGPT OAuth / Vertex ADC / auth.json
│   ├── compaction.py     #   261 行  Opt-in 滚动摘要（默认关闭）
│   ├── imagefiles.py     #   240 行  本地图片快照冻结
│   ├── wsclient.py       #   217 行  Responses WebSocket 客户端
│   ├── calltrace.py      #   182 行  无损请求响应追踪
│   ├── osutil.py         #   116 行  纯 POSIX 原语壳
│   ├── tcp.py            #    92 行  多 IP 错峰建连
│   ├── progress.py       #    52 行  Opt-in 进度提醒（默认关闭）
│   ├── shellenv.py       #    51 行  bash 环境变量过滤
│   └── pylaunch.py       #    39 行  子进程启动器
├── session.py            # 1,383 行  会话存储、设置、信任、Skills/AGENTS.md/MCP 注入
├── cli.py                #   931 行  精简 CLI 入口与核心子命令
├── mcp.py                #   559 行  bash-based MCP CLI 客户端（已移除 HTTP OAuth）
├── connections.py        #   542 行  多连接档案管理（已与 workbench/ui 解耦，去留待定）
├── repl.py               #   381 行  纯标准库无头 `-p` / `--json` / 极简行式 REPL
├── hooks.py              #   298 行  `pre_bash` / `post_bash` / `post_turn` 生命周期钩子
├── modelmetadata.py      #   172 行  离线模型窗口与 effort 元数据
├── usercommands.py       #   161 行  自定义 Markdown 命令模板与 Skills 触发
└── safepath.py           #    95 行  防越权路径删除
```

## 已裁剪内容（相对 `lean`）

- **Web 与工作台整套移除**：`src/freehand/web/`、`server.py`、`daemon.py`、`workbench.py`、`workbench_state.py`、`gitflow.py`、`html_preview.py`、`terminals.py`、`terminal_child.py`、`session_search.py`、`modelicons.py`、`model-icons.json`、`limits.py`、`suggestions.py`。
- **控制面与 ACP**：`control.py`、`acp.py`、`acp_mcp.py`。
- **重型 TUI 与渲染依赖**：`ui.py`、`tui.py`、`meter.py`、`style.py`、`terminal_theme.py`、`brand.py`、`inputs.py`、`questions.py`、`attachments.py`（移除 `prompt_toolkit`、`rich`、`pillow`）。
- **周边与 OAuth**：`mcp_oauth.py`、`snapshots.py`、`gitpaths.py`、`export.py`、`stats.py`、`updates.py`、`integrations/harbor.py`。
- **单测精简**：移除 139 个 Web/TUI/ACP/Snapshots 测试文件，保留 47 个核心单测（含新增 `tests/test_repl.py`）。

## 三种使用形态

```bash
# 1. 无头执行（过程输出到 stderr，最终回复输出到 stdout）
freehand -p "check git status and summarize"
freehand -c -p "follow up in the same session"

# 2. 结构化 NDJSON 事件流（方便外接自研 UI 或编排器）
freehand -p "check git status" --json

# 3. 极简行式 REPL（纯 stdlib input/readline，不劫持全屏）
freehand
# 内置命令：/new /resume /fork /model /effort /context /status /trace /help /quit
```

## 下一波待研究 / 待裁剪项

1. **深度拆解 `src/freehand/runtime/`**：评估是否继续裁剪 `compaction.py`、`progress.py`、`auth.py`（ChatGPT OAuth / Vertex ADC）及 `session.py` 里庞大的云厂商预设表。
2. **`connections.py` 取舍**：保留多连接档案，还是进一步退回极简平面 `config.json`。
