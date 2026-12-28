# FreeHand `kernel` 分支源码精读笔记

> 基线：`kernel` 分支（`a605df9`，`src/` 共 22 个 `.py` 文件、8,646 行，其中 `runtime/` 5,106 行，仅依赖 `anthropic`，其余全 Python 3.9+ 纯标准库）。
>
> 目标：沉淀核心机制、隐蔽边界与工程细节，方便后续复盘与在 `exp/*` 分支开展二次改造。

---

## 全景架构与调用链

```text
用户 / 编排器
  │
  ▼
cli.py (827L) ──► repl.py (379L): run_headless(-p / --json) | run_repl(行式 REPL)
  │                    │
  │                    ├──► usercommands.py (161L): /cmd 展开 & 行内 /skill 触发
  │                    ├──► hooks.py (298L): pre_bash / post_bash / post_turn 钩子挂载
  │                    └──► session.py (1,041L): 信任边界、config.json、context_block()、fork()
  │                                 ├──► modelmetadata.py (172L): 离线窗口/effort 元数据
  │                                 ├──► safepath.py (95L): 防符号链接越权读写删
  │                                 └──► mcp.py (559L): bash-based MCP CLI + 持久化 daemon
  ▼
runtime/ (5,106L，Python 3.9 纯标准库，可独立拷入容器执行)
  ├──► agent.py (2,039L): 单 bash ReAct 主循环、transcript.json 热编辑/回滚、三层重试、崩溃自愈、计费
  ├──► providers.py (1,895L): Responses / Anthropic / Chat 原生格式适配、_StallWatch、Cache 断点与 Keepalive
  ├──► wsclient.py (217L): 零依赖 RFC 6455 WebSocket + HTTP CONNECT 代理（支撑 response.steer 轮中插话）
  ├──► tcp.py (92L): 纯标准库 Happy Eyeballs 多 IP 错峰建连
  ├──► imagefiles.py (240L): 本地图片 SHA-256 内容寻址快照冻结与帧完整性校验
  ├──► calltrace.py (182L): 会话外增量去重无损追踪（blobs.jsonl + requests.jsonl + SHA-256 验真）
  ├──► auth.py (182L): 纯 API Key 存储（auth.json 0600）与禁重定向 HTTP 辅助
  └──► osutil.py (116L) / shellenv.py (51L) / progress.py (52L) / pylaunch.py (39L)
```

---

## 第 1 讲：`prompt.md` 与 `agent.py` 核心主循环

### 1.1 极简哲学：7 行 `src/freehand/prompt.md`
FreeHand 刻意不替模型做任务规划、不内建子 Agent、不做框架级强制上下文压缩，系统提示词只交代 4 个事实：
1. **唯一工具**：`bash`（交互模式下由 `tool_specs()` 追加 `description` 参数，给用户展示动作摘要）。
2. **上下文即文件**：`{transcript_path}` 指向当前会话的真实 `transcript.json`，每轮结束后落盘，模型可直接用 `bash` 裁剪、删减或重组。
3. **看图即编辑上下文**：模型把图片按 `{image_part}` 格式写入 `transcript.json`，下一轮即可看到。
4. **计量反馈 + 停机协议**：每轮末尾追加一行状态（turn / context / tokens / cost / elapsed）；**不调工具直接回复文本 = 结束本轮/任务**。

### 1.2 单轮主循环：`Agent.run_turn()`（`runtime/agent.py`）
无头入口 `run()` 与交互入口 `submit()` 均先获取 `_session_lock()`，再进入同一个 `while True` 循环，单轮按 10 步推进：

1. **门禁检查**：`max_turns`、`max_cost_usd`（`_budget_stop()`）、`_check_cancel()`。
2. **轮前热加载**：`load_transcript_if_edited(when="before the call")`，捕获外部或用户 `/context` 编辑。
3. **图片快照冻结**：`imagefiles.capture()`，将本地图片固化到会话内防原图被改。
4. **注入注记与排队输入**：`flush_notes()` + `take_pending()`。
5. **调用模型**：`resp = call_model()`；若失败则按序尝试 4 级自愈恢复（见 1.3）。
6. **验收通过**：`edited_pending = False; _edit_tail.clear()`，确认本次 transcript 已被 API 接受。
7. **记账、安全拒答与空回复兜底**：`account(resp)` → `handle_refusal(resp)` → `provider.digest(resp)`；若既无 tool call 又无文本且非 `incomplete`，最多静默重试 2 次（不往上下文塞空回复）。
8. **顺序执行工具**：`for k, call in enumerate(calls, 1): tool_bash(...)` 并追加 `tool_result`。
9. **轮中热加载**：`load_transcript_if_edited(when="mid-turn")`，捕获模型刚通过 `bash` 改写的 `transcript.json`。
10. **落盘与停机判断**：`flush_notes()` → 追加 `status_line()` → `save_transcript()` → `save_meta()`；仅当无 `calls` 且 `status != "incomplete"` 时退出循环（输出触顶截断不视为模型主动停机）。

### 1.3 自管理 `transcript.json` 热编辑与安全回滚
核心实现位于 `save_transcript()`、`load_transcript_if_edited()` 及 `run_turn()` 异常处理段，解决 3 个关键难题：

- **轮中编辑不丢当前轮输出**：磁盘 `transcript.json` 是上一轮落盘版本，不含本轮新产生的 assistant tool_call 和 tool_result。框架记录 `self.saved_len`，切出 `tail = self.items[self.saved_len:]`，合并为 `items + tail`。
- **追加看图不击穿 Prompt Cache 前缀**：若模型仅在文件末尾追加了图片消息（`items[:before] == old` 且新增项均满足 `_image_message()`），判定 `append_view = True`，改为 `self.items + extra` 追加至最尾，避免把图片插到本轮 reasoning 前面破坏前缀缓存。
- **改坏文件的两级防线**：
  1. **JSON 语法/结构错误**：保留内存中旧 `self.items`，注入 `[harness]` note 报错并更新 `transcript_sha` 避免死循环重读。
  2. **合法 JSON 但违反 API 协议（HTTP 400/422 或流内校验拒收）**：只要 `edited_pending=True`，`save_transcript()` **拒绝覆盖** `.state/transcript.last_good.json`，并把编辑后新增消息记录在 `_edit_tail`（同时持久化进 `meta.json`）。一旦 API 拒收，自动用 `transcript.last_good.json + _edit_tail` 还原并附带错误信息让模型重来。
  - 紧随其后还有 3 条通用自愈路径：补全悬空 tool call（`repair_tool_pairs`）、剥离被拒图片（`strip_images`）、剥离跨模型失效的加密推理块（`strip_reasoning`）。

### 1.4 单 `bash` 工具工程细节（`Agent.tool_bash()`）
- **环境过滤与 Hook 拦截**：经 `shellenv.filter_env()` 过滤环境变量后注入 `FREEHAND_SESSION`；`pre_bash_hook` 拦截时直接返回 `"bash: blocked by hook: ..."` 作为工具输出喂回模型，让模型感知并调整方案。
- **进程树清理**：`osutil.popen()` 以 `start_new_session=True` 独立成组，超时/取消/Ctrl-C 一律 `osutil.kill_tree()` 向整个进程组发 `SIGKILL`，防后台孙进程残留。
- **先全量落盘，再双层截断**：输出全量写入 `log/outputs/t{turn:03d}_c{k}.txt`；读回超 4 MB 仅取首尾各 2 MB，再由 `truncate_middle()` 压至 `tool_output_max_chars`（默认 40,000 字符），截断标记里写明完整输出路径供模型按需 `sed`/`rg`。
- **长命令顺带 Cache 续命**：`_wait_command()` 在命令耗时超过 `cache_keepalive_s`（240s）且算账划算时，后台发起 Anthropic 零输出保活请求。

---

## 第 2 讲：`agent.py` 的容错、取消、崩溃自愈与计费

### 2.1 三层解耦重试状态机（`_send_request()` + `call_model()`）

| 层级 | 位置 | 负责错误类型 | 默认预算与策略 |
|---|---|---|---|
| **Layer 1: `request`** | `_send_request()` | HTTP 5xx、发包阶段网络错 | `request_max_retries=4`；$0.2 \times 2^n$（±10% jitter）或 `Retry-After` |
| **Layer 2: `stream`** | `call_model()` | `StreamInterrupted`、`StreamFailure`、408/409/429、不可解析 JSON | `stream_max_retries=5`；可选 `retry_budget_s` 封顶总等待时长 |
| **Layer 3: `connection`** | `call_model()` | 远端断网 / DNS / `ENETUNREACH`（`connection_failure()`） | `unbounded_connection_retries=True`；5s 起步封顶 60s 无限等待恢复 |

关键边界规则：
- **收到响应头后不走内层重发**：`_response_started=True` 时网络异常直接升格为 `StreamInterrupted` 交由外层 `stream` 统计。
- **本机拒绝连接快速止损**：`refused_here()` 识别 `localhost/127.x/::1` 拒绝连接，最多 3 次直接放弃，不落入无限等待。
- **永不重试项**：`ssl.SSLCertVerificationError`、`NON_RETRYABLE_CODES`（如 `insufficient_quota`、`invalid_api_key`、`reasoning_deadline_exceeded`）、5xx 里的 `_is_overflow()`（兼容把溢出报成 5xx 的本地服务）、无 `Retry-After` 的 `server_overloaded`。
- **WebSocket 耗尽自动降级 HTTPS**：WS `stream` 重试用尽后调用 `fallback_http()` 置 `_ws_off=True`，并重置 `retries=0` 给 HTTPS 完整重试机会。
- **网关嵌套报错剥离**：`_innermost()` 递归 `JSONDecoder().raw_decode()` 从 LiteLLM 等网关封装文本里抽出最内层上游真实报错。

### 2.2 毫秒级跨线程取消与竞态防护
- `cancel()` 在 `_cancel_lock` 下设置 `_cancel` Event（瞬间打断 `_sleep()`）、整树 `kill_tree(_proc)`，并调用 `_abort()` 对阻塞在内核态 `recv()` 的底层 socket 执行 `shutdown(SHUT_RDWR)`。
- **防漏杀竞态**：`tool_bash()` 在 `popen()` 后加 `_cancel_lock` 登记 `self._proc = p` 时同步复查 `_cancel.is_set()`，封死 `popen` 与登记之间的窗口。
- **中断后协议自洽**：`submit()` 在仍持有 `_session_lock()` 时调用 `interrupted()`，为所有悬空 `open_calls` 补上 `[interrupted by the user before this finished]` 再落盘。

### 2.3 崩溃自愈与多进程一致性
- **进程崩溃恢复（`load_state()` + `start()`）**：
  - `meta.json` 损坏/缺失时，`_recover_turn()` 扫 `log/outputs/t*_c*.txt` 和 `log/journal.jsonl`（容忍末尾半行）重建 turn；
  - `transcript.json` 损坏自动回退 `.state/transcript.last_good.json`；
  - `start()` 恢复会话时立即执行 `repair_tool_pairs()` 补齐崩在半路的孤立 `tool_call`；
  - 已有历史 items 但 `cost_usd` 丢失时显式置 `cost_known = False`，阻止 `_budget_stop()` 在花销未知时误放行 `max_cost_usd`。
- **多进程共享会话（`_session_lock()` + `sync()`）**：
  - `.state/session.lock` 非阻塞 `flock` 保证写互斥，冲突抛 `SessionBusy`；
  - `sync()` 用 `meta.json["transcript_sha"] == sha(transcript.json)` 精准区分“**另一 FreeHand 进程推进了会话**（两 hash 一致 → 静默重载）”与“**人手编辑了 `transcript.json`**（两 hash 不等 → 留给 `load_transcript_if_edited()` 按热编辑接管）”。

### 2.4 四维计费与 Keepalive 反向止损（`account()`）
- 区分 `plain`（`max(inp - cached - written, 0)`）、`cached`、`written`、`out` 四类单价，`_rates(inp)` 支持超长上下文全量切换阶梯价 `pr["long"]`。
- `keepalive=True` 验收：`hit = cached >= _last_cache_tokens and not written and not out`。一旦未全命中或触发重写，立刻清空 `_last_wire` 停止后续保活。

---

## 第 3 讲：`providers.py` 三协议归一化、防假活与 Prompt Cache

### 3.1 原生格式落盘 + 极窄鸭子接口 + 星型转换
- **不建统一中间消息模型**：`transcript.json` 永远保存当前 Provider 原生格式（`Responses` 的 `input`、`Anthropic` 的 `messages`、`Chat` 的 `messages`），确保模型热编辑所见即所发，并完整保真加密推理块、签名与 vendor 扩展字段。
- **跨协议 `/model` 切换**：仅在必要时经 `convert()` 以 `Responses` 为中心枢纽做星型转换（`Anthropic ↔ Responses ↔ Chat`），同步改写不合规范的 `tool_use_id`（`_anthropic_id()`）并剥离无法跨模型验证的推理块。
- **事件流统一**：`Anthropic.relay()` 与 `Chat.read_stream()` 都把流式事件归一化为 `Responses` 事件名（`response.output_text.delta` 等），让上层渲染器无感底层协议。

### 3.2 传输层防假活与安全边界
- **`_StallWatch`（反假活看门狗）**：过滤 SSE ping / keepalive 注释与心跳包，仅在收到有效回复 `data:` 时刷新活跃时间戳；超过 `stream_idle_timeout_ms`（默认 300s）直接由后台线程切断 socket 转为 `StreamStalled`。
- **统一接管 `urllib` 与 `httpx` socket**：前者通过 `_abortable_opener`，后者通过 `_hook_httpx_sockets()` 包装 `httpcore` 的 `connect_tcp`（含 `start_tls` 升级后 socket），实现全协议毫秒级取消与防假活。
- **禁重定向 + Loopback 绕过代理 + 密钥域隔离**：
  - `urllib` 用 `_NoRedirect`，`anthropic_client()` 设 `follow_redirects=False` 并对 `127.0.0.1/localhost/::1` 显式免代理；
  - `key_env()` 保证 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` 仅发往官方默认 `api_base`，自定义地址必须显式声明 `api_key_env`；`request_key()` 发送前校验 ASCII 可打印字符防报错泄露。

### 3.3 发包前无损净化（磁盘不变，仅线上清洗）
- **Responses**：`store=False` 时剥掉 `UNSENT_ID` 防上游连接池拒收；同带 `prompt_cache_key` 与 `session_id` 头提升缓存分片命中率；通过 `prune_transformations()` 同步清理服务端移除的历史 reasoning。
- **Anthropic**：`sendable()` 过滤无签名 `thinking` 与空文本；`joined_results()` 合并连续纯 `tool_result` user 消息兼容严格端点；无 `stop_reason` 判 `StreamInterrupted` 重试；`max_tokens` 截断的 `tool_use` 标 `invalid` 不执行。
- **Chat Completions**：`_chat_effort()` 映射各厂商思考强度字段（OpenRouter / DeepSeek / Kimi / GLM / MiniMax / Qwen / Mistral / Groq / Gemini）；`_chat_sends_reasoning()` 控制 `reasoning_content` 回传与空串补齐；`_mistral_id()` 映射 9 位字母数字 ID；`normalize_parts()` 容错修复手改畸形图片块；OpenRouter `anthropic/*` 自动透传 `cache_control`。

### 3.4 Prompt Cache 双重成本优化（Anthropic）
1. **3 历史断点防尾部编辑击穿（`Anthropic.cache_points()`）**：`agent.request_ends` 记住最近 3 次请求的 `len(messages)`，在对应位置打显式 `cache_control` 断点（绕开 `thinking` 块与空文本，不超 API 上限），防止模型修改尾部导致全量重付费。
2. **零输出保活（`Anthropic.keepalive()`）**：每次 `stop_reason == "tool_use"` 且命中/写入缓存时深拷贝 `wire` 到 `_last_wire`，并以**请求发起时刻 `started`** 为 TTL 起点；长命令超 240s 时算账后重放 `{**wire, "max_tokens": 0}` 刷新 5 分钟 TTL。

---

## 第 4 讲：实时控制、图片快照与无损追踪

### 4.1 纯标准库 WebSocket 与轮中插话（`wsclient.py` + `Responses.send_ws()`）
- **`wsclient.py`（217 行）**：支持 HTTP(S) 代理 `CONNECT` 隧道（逐字节 `recv(1)` 读代理头防偷吃载荷）、IPv6、`Sec-WebSocket-Accept` 校验、多线程 `_send_lock`、自动 ping/pong，大包用大整数按字宽 XOR 掩码（`_mask()`）。
- **`response.steer` 轮中插话**：通过 `early` / `pending` / `accepted` / `consumed` 四状态队列在模型思考输出中途注入用户新输入，服务端分片续写时将插话精准插入两段输出之间并分段记账；若前段以 `function_call` 结束则留回 `inbox` 顺延下轮；且纯文本插话绝不超车排在前面的图片消息。
- **`tcp.py`（92 行）**：纯标准库 Happy Eyeballs——IPv6/IPv4 交错排列，250ms 错峰非阻塞竞速，先连上者胜出、其余关闭，每 100ms 检 `check_cancel()`。

### 4.2 Persistent 24h 推理时钟
- 仅开放给原生 OpenAI Responses API + `PERSISTENT_MODELS` + API Key；注入 `reasoning.experimental.persistent.deadline="24h"` 与 `{"type": "clock"}` 工具。
- 严格 **Fail-Closed**：`deadline` 被编辑篡改、返回 `reasoning_deadline_exceeded` 或缺少 deadline 时一律报错停机，绝不静默降级或重试。

### 4.3 本地图片快照冻结（`imagefiles.py`，240 行）
- **`capture()`**：仅允许 `workdir` / `tmp` / `session/images` 内常规文件（拒符号链接）；无第三方库纯字节校验图片帧完整性（PNG 逐 chunk 验 CRC32 到 `IEND`、JPEG 验 SOS/EOI、GIF 验 trailer、WEBP 验 RIFF 长度，防半成品截屏）；按 SHA-256 原子存入 `session/image-blobs/<sha256>`，在 `transcript.json` 中替换为短引用 `freehand-image:<sha256>`。
- **`outgoing()`**：发包前一刻才复验哈希并按当前协议展开为 base64，既保持 `transcript.json` 轻量可编辑，又支持跨协议无缝迁移。

### 4.4 字节级无损增量追踪（`calltrace.py`，182 行）
- 存放在 session 之外的 `~/.freehand/trace/<sid>/`（防止模型偷看被自己裁剪掉的旧上下文）。
- **`blobs.jsonl` + `requests.jsonl`**：按 JSON SHA-256 去重存每个 item 与 `frame`；每次请求仅记 `keep`（复用上次前缀长度）+ `add`（新增哈希）+ 实际发包 `sha`；动态移动的 Anthropic `cache_points` 单独存储，避免破坏历史 item 去重。
- 支持 `freehand trace --verify` 逐条重建并比对整包 SHA-256，并完整记录每次 `kind="edit"` 的 `removed`/`added`/`after` 差异，非常适合上下文管理策略研究。

---

## 第 5 讲：外围壳层精读（`mcp` / `hooks` / `session` / `usercommands` / `repl` / `safepath`）

### 5.1 `mcp.py`（559 行）：不污染上下文的 bash-based MCP 客户端
- **按需发现，零前置 schema 开销**：首条消息仅通过 `<mcp_servers>` 告知服务器名和 3 条 CLI 用法（`freehand mcp tools <server>`、`tools <server> <tool>`、`call <server> <tool> '<JSON>'`），模型需要时才调 `bash` 查 schema 与执行。
- **双传输 + 持久化守护进程（`--persistent`）**：
  - `Stdio`：后台双线程分别读 JSON-RPC stdout 与 drain stderr（非 JSON 杂音自动归入 `errors` 队列不破坏解析）；
  - `Http`：Streamable HTTP（支持 JSON / SSE 响应、`Mcp-Session-Id`、禁重定向）；
  - `serve_daemon()` + `PersistentClient`：为慢启动 stdio 服务起后台守护进程，监听 0600 权限 Unix Domain Socket（路径含配置签名且防 macOS 104 字节限制），用 `flock` 防并发多启、用 `(st_dev, st_ino)` 防旧进程误删新 socket、空闲 300s 自动退出。
- **防死循环分页与非文本落盘**：`tools/list` 上限 50 页并检测重复 cursor；图片/音频响应自动落盘临时文件并把路径交给模型。

### 5.2 `hooks.py`（298 行）：人类侧生命周期钩子
- **只读 `~/.freehand/config.json`**，绝不加载仓库内配置（防未信任仓库任意代码执行）。
- 5 个事件：`on_session_start`、`on_session_end`、`pre_bash`（唯一阻塞事件，非零退出即拦截并把 stderr/stdout 返回给模型）、`post_bash`、`post_turn`。
- **防后台子进程卡死 EOF**：`_run_shell_json()` 刻意用 `tempfile.TemporaryFile()` 替代 `subprocess.PIPE` 作为 stdin/stdout/stderr，因此 hook 启动的后台子进程不会因持有管道 fd 而把 hook 拖到超时。
- 通过 `attach(agent, session_dir, cwd)` 反向注入回调，保持 `runtime/` 零依赖外围层。

### 5.3 `session.py`（1,041 行）：信任边界与首条消息上下文组装
- **防恶意 `.git/config`**：所有内部 git 探测固定使用 `git -c core.fsmonitor=false`。
- **信任一次冻结**：`create()` 时把 `trust(cwd)` 结果写入 `config["project_instructions"]`，未信任目录绝不加载项目 `AGENTS.md` / `CLAUDE.md`、项目 Skills 或项目斜杠命令。
- **一次性 `<context>` 注入**：`context_block()` 仅拼在首条用户消息前（`<environment>` + `<user_instructions>` + 仓库根到 cwd 逐级 `<project_instructions>` + `<skills>` 目录列表 + `<mcp_servers>`），后续轮次不再重复注入，稳定命中前缀缓存。
- **防 OOM 读技能头**：`_skill_lines()` 以 64 KiB 硬预算流式解析 `SKILL.md` frontmatter，未见闭合 `---` 时自动禁用 `model_invocation`（防截断漏读 `disable-model-invocation: true`）。
- **无损分支 `fork()`**：复制 `config.json`、`prompt.md`、`images/`、`image-blobs/`、按完整换行截断的 `log/journal.jsonl`（防另一进程写半行），再用 `Agent` 重建哈希一致的 `transcript.json`。

### 5.4 `usercommands.py`（161 行）与 `modelmetadata.py`（172 行）与 `safepath.py`（95 行）
- **`usercommands.py`**：`/` 命令本质是纯文本模板展开（优先级：内置 `/init` `/review` < Skills < `~/.freehand/commands/*.md` < 项目 `.freehand/commands/*.md`，且不覆盖内置控制命令）；`prose()` 剥离代码块与行内反引号，避免代码里的 `/foo` 误触发行内 Skill。
- **`modelmetadata.py`**：离线元数据与 `models.dev` 聚合器——当多个供应商报告不同限制时取**最保守交集**（`min` 窗口/输出上限、模态求交、`reasoning` 全为真才算支持）。
- **`safepath.py`**：从可信根逐段 `os.lstat()` 验证中间无符号链接，结合 `O_NOFOLLOW` 与 fd-based `shutil.rmtree`，保护 `sessions rm`、`gc` 和锁文件操作。

### 5.5 `repl.py`（379 行）与 `cli.py`（827 行）
- `repl.py` 是 `kernel` 分支的极简纯标准库驱动壳：提供 `-p --json` 的 `JsonEvents`（稳定 NDJSON 事件流）、`PlainRenderer`（零终端控制符）、`run_headless()` 与 `run_repl()`（基于 `input()`/`readline`，10 个内置 `/` 命令，退出时 `_discard_unused()` 清理空会话和空 trace）。
- `cli.py` 提供 `login`/`logout`/`status`/`models`/`sessions`/`trace`/`skills`/`mcp`/`doctor`/`gc` 等核心子命令，纯 API Key 驱动。

---

## 附：二次改造切入点速查（供后续 `exp/*` 参考）

| 改造方向 | 最小切入文件 | 思路提示 |
|---|---|---|
| 新增/替换工具（不止 `bash`） | `runtime/agent.py`（`tool_specs`、`run_turn` 工具分发段） | `tool_specs()` 定义 JSON schema，`run_turn()` 中按 `name` 分发，保持工具异常转字符串喂回模型 |
| 实验上下文管理/记忆策略 | `runtime/agent.py`（`run_turn`、`status_line`）+ `prompt.md` | 配合 `calltrace.py` 的 `edit` 事件与 `freehand trace` 量化评估 token/命中率 |
| 外接自研 UI 或多 Agent 编排器 | `repl.py`（`JsonEvents`）或直接 import `Agent` + 挂 `observer` | `freehand -p --json` 已有结构化 NDJSON 协议；进程内可直接复用 `Agent.observer` + `queue_message()` |
| 单协议极致精简版（~4k 行） | `runtime/providers.py` + `session.py` | 若只用单一协议，可只留一个 Provider 类、删掉 `convert()` 与另外两家适配代码 |
| 顺手发现的小待修项 | `repl.py`（`run_repl`） | `_open_session()` 内的 `hooks.attach()` 已发一次 `on_session_start`，`run_repl()` 下一行又发了一次，后续改造可去重 |
