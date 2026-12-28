"""MCP servers, reached from the command line: `freehand mcp tools <server>`, `freehand mcp call <server> <tool>`.

Freehand gives the model one tool, bash, and that does not change here. A session whose person has set up MCP
servers is told their names and these two commands in its first message; the model lists a server's tools when it
wants them and calls one like any other command. No tool schema is in the context until the model asks for it.

Servers are named under "mcp_servers" in ~/.freehand/config.json:

    {"mcp_servers": {"files": {"command": "npx", "args": ["-y", "some-mcp-server"], "env": {"TOKEN": "${MY_TOKEN}"}},
                     "docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"}}}}

A server with "command" is started for each call and spoken to over its standard input and output; one with "url" is
spoken to over HTTP (the streamable HTTP transport: a POST per message, answered as JSON or as an event stream).
`${NAME}` in env and headers is taken from the environment, so no secret has to be in the file. A repository cannot
add servers: like every setting, they are the person's own.

Standard library only. This client asks for tools and nothing else: a server's own requests (sampling, roots,
elicitation) are answered "not supported".
"""
from __future__ import annotations

# ======================================================================================================================
# 模块导读：mcp.py —— 纯标准库、Bash 驱动的按需 MCP 客户端与常驻守护代理
# ======================================================================================================================
# 【核心设计哲学：Bash-Based On-Demand MCP（零预加载 Schema 膨胀）】
#   传统 Coding Agent 会在会话初始化时连接全部 MCP Server，并把几十上百个工具的完整 JSON Schema 全部塞进
#   system prompt / tools 列表——这会瞬间吃掉数万上下文 token、稀释模型注意力并降低 Prompt Cache 命中率。
#   FreeHand 选择了彻底反其道而行之的极简路径：
#     1. 模型始终**只有一个工具 `bash`**，从不把 MCP 工具注册为 LLM 原生 function calling schema；
#     2. 首条消息的 `<context>` 里仅通过 `note()` 列出已配置的 server 名称和三条 CLI 用法；
#     3. 模型真正需要用到某个 MCP 服务时，才像调普通 CLI 一样执行 `freehand mcp tools <server>`、
#        `freehand mcp tools <server> <tool>`（按需看单个工具 schema）、`freehand mcp call <server> <tool> '{...}'`。
#   这样做不仅实现了“零 upfront token 开销”，还天然支持用 jq/管道/重定向二次加工工具输出，并把 MCP 协议复杂性
#   完全隔离在独立子进程 CLI 之后，零侵入 `runtime/agent.py`。
#
# 【上下游调用关系】
#   - 上游调用方：
#       1. `cli.py`（`cmd_mcp`）：承接 `list / add / remove / tools / call / _daemon` 子命令；
#       2. `session.py`（`context_block()`）：读取 `servers()` 并调用 `note()` 拼入首条消息 `<context>`。
#   - 下游依赖：
#       1. `runtime/auth.home()`：定位 `$FREEHAND_HOME/mcp/` 存放常驻代理的 Unix socket 和锁文件；
#       2. `runtime/osutil`：跨平台 `flock`、可执行文件解析、脱离终端会话的后台启动（`popen_detached`）；
#       3. `runtime/pylaunch`：防项目目录同名模块劫持的安全 Python 子进程引导器。
#
# 【关键安全与并发不变式】
#   1. 用户独占配置：MCP server 只能由用户配置在 `~/.freehand/config.json`，项目仓库不可声明或覆盖。
#   2. 凭证不落盘且不随重定向泄漏：`${VAR}` 运行时才从环境变量展开；`_NoRedirect` 彻底禁用 HTTP 3xx 跟随，
#      防止把 `Authorization` 等敏感请求头泄露给重定向目标地址。
#   3. 极简协议面：客户端声明 `capabilities: {}`，只主动调用 `tools/list` 与 `tools/call`；遇到服务端反向发起的
#      `sampling`/`roots`/`elicitation` 请求统一回 JSON-RPC `-32601`（仅回复 `ping` 保活），避免死锁。
#   4. 常驻 stdio 代理的 POSIX 工程防线：
#      - 配置签名哈希（`command/args/cwd/展开后的 env` 的 SHA-256）命名 socket，配置变更即刻隔离旧实例；
#      - macOS 104 字节 `sun_path` 长度限制自动回退至短临时目录；
#      - `umask(0o177)` 保障 socket 出生即 `0600`、`flock` 保障单实例、`(st_dev, st_ino)` 校验杜绝误删新 daemon
#        socket 的 ABA 竞态、子进程崩溃时先释放 socket 再回包以便调用方秒级拉起新实例。
#
# 【阅读顺序】
#   常量与安全辅助 -> 传输层（Stdio / Http） -> JSON-RPC 协议层（Client） -> 常驻代理层（serve_daemon /
#   PersistentClient / open_client） -> 输出降维与提示生成（result_text / note）。
# ======================================================================================================================

import hashlib
import json
import os
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from freehand import __version__
from freehand.runtime import auth, osutil, pylaunch

# 声明的 MCP 协议版本（对应引入 Streamable HTTP 传输规范的版本）。
PROTOCOL = "2025-06-18"
# 默认单次工具调用/请求超时（秒）；可通过 CLI `--timeout` 覆盖。
TIMEOUT_S = 120.0
# 常驻 stdio daemon 默认空闲自动退出时间（5 分钟无请求自动回收后台子进程）。
DAEMON_IDLE_S = 300.0
# 落盘二进制附件（图片/音频）时的扩展名白名单：只允许 1~10 位小写字母或数字，防止恶意 mimeType 夹带 `../` 路径穿越。
_SAFE_EXT = re.compile(r"^[a-z0-9]{1,10}$")


# 禁止 HTTP 重定向的自定义 Handler。
# 安全动机：urllib 默认会自动跟随 301/302/307/308，并可能把用户为目标域名配置的自定义请求头（如 Authorization:
# Bearer ...）原样转发到跳转后的陌生地址，造成凭证外泄。返回 None 让 urllib 把 3xx 当作 HTTPError 抛出，
# 再由 Http.send() 转化为明确的安全报错提示。
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would re-send the configured headers to whatever address a redirect names; a redirect is an error."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


# 全局复用禁用重定向的 urllib opener，确保本模块所有 HTTP 请求均受 _NoRedirect 约束。
_OPENER = urllib.request.build_opener(_NoRedirect)


# 面向终端用户与模型的统一 MCP 异常：保留可选的 HTTP 状态码和 WWW-Authenticate 质询头便于诊断。
class McpError(Exception):
    """What went wrong with a server, in words for whoever ran the command."""

    def __init__(self, message: str, status: int | None = None, challenge: str = "") -> None:
        super().__init__(message)
        self.status = status                         # the HTTP status, when that is what went wrong
        self.challenge = challenge                   # a 401's WWW-Authenticate header


# 单独区分超时异常的关键语义：在 PersistentClient._answers() 中，“ping 超时”代表 daemon 活着但正忙于前一个长耗时
# 工具调用（不能重复启动第二个 daemon），而其他 McpError（连接拒绝/socket 不存在）才代表 daemon 未运行或已挂掉。
class McpTimeout(McpError):
    pass


# 将配置值中的 `${VAR_NAME}` 占位符替换为当前进程环境变量的值（未定义则替换为空串）。
# 动机：允许 ~/.freehand/config.json 只写引用名而不落盘明文 Token/API Key；同时用严格的合法标识符正则避免误替换
# 普通 `$` 字符（如密码或正则中的 `$1`）。
def expand(value: Any) -> str:
    """`${NAME}` from the environment; a name that is not set becomes nothing."""
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.environ.get(m.group(1), ""), str(value))


# 从全局设置提取合法的 mcp_servers 映射：容错跳过残缺或非 dict 条目，仅保留至少配置了 command 或 url 的服务。
def servers(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    found = settings.get("mcp_servers")
    return {str(k): v for k, v in found.items() if isinstance(v, dict) and (v.get("command") or v.get("url"))} \
        if isinstance(found, dict) else {}


# 生成人类可读的一行摘要（URL 或完整命令行），供 `freehand mcp list` 和 `add` 反馈输出。
def describe(spec: dict[str, Any]) -> str:
    if spec.get("url"):
        return str(spec["url"])
    return " ".join([str(spec["command"]), *map(str, spec.get("args") or [])])


# ---- transports --------------------------------------------------------------------------------------------------- #
# Stdio 传输层：以本地子进程方式拉起 MCP Server，按 MCP stdio 规范以“每行一条 JSON-RPC 消息”在 stdin/stdout 通信。
#
# 【双守护线程架构动机】
#   1. `_read` 线程持续读 stdout 并投递到 `queue.Queue`：让 `receive(timeout)` 可以跨平台（包括不支持管道 select
#      的 Windows）精确控制等待超时，且遇到非 JSON 噪声行时能容错跳过而不中断连接；
#   2. `_drain` 线程持续抽干 stderr：如果 MCP Server 往 stderr 打印较多日志而父进程不读，写满 64 KiB 操作系统管道
#      缓冲区后子进程会被内核写阻塞进而死锁！同时用有界 `deque(maxlen=40)` 保留最新 40 行诊断输出，出故障时通过
#      `said()` 附带给用户排查，内存占用恒定有界。
class Stdio:
    """A server started as a process: one JSON message per line, in and out."""

    def __init__(self, spec: dict[str, Any]) -> None:
        # 内部保留标记 `_literal` 允许测试或调用方原样传递环境变量值，跳过 `${VAR}` 展开。
        value = str if spec.get("_literal") else expand
        env = {**os.environ, **{str(k): value(v) for k, v in (spec.get("env") or {}).items()}}
        argv = [str(spec["command"]), *map(str, spec.get("args") or [])]
        try:
            self.proc = subprocess.Popen(osutil.resolve_command(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, env=env, cwd=spec.get("cwd") or None,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            raise McpError(f"could not start `{' '.join(argv)}` ({exc.strerror or exc})") from None
        self.inbox: queue.Queue[Any] = queue.Queue()
        self.errors: deque[str] = deque(maxlen=40)
        self._broken = False
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain, daemon=True).start()

    # stdout 读取线程：宽容应对现实中大量 MCP Server（尤其 npx/uvx 启动时）向 stdout 打印启动横幅或警告文本。
    # 凡无法解析为 JSON object 的行都不抛异常，而是归入 self.errors 充当诊断日志，继续等待真正的 JSON-RPC 消息。
    def _read(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                message = json.loads(line)
                if isinstance(message, dict):
                    self.inbox.put(message)
                else:
                    self.errors.append(line)
            except ValueError:                       # a server that prints something else on stdout: not a message
                self.errors.append(line)
        # stdout 关闭（EOF）后置断连标志，并向队列投递 None 哨兵唤醒阻塞在 receive() 上的调用线程。
        self._broken = True
        self.inbox.put(None)

    # stderr 排空线程：防管道缓冲区写满导致子进程死锁，同时收集最近 40 行日志供失败诊断。
    def _drain(self) -> None:
        assert self.proc.stderr is not None
        for raw in self.proc.stderr:
            self.errors.append(raw.decode("utf-8", "replace").rstrip())

    # 拼装子进程最后 2000 字符的错误/噪声日志，附加在超时或断连报错后，极大降低排查难度。
    def said(self) -> str:
        tail = "\n".join(self.errors).strip()
        return f"; it said:\n{tail[-2000:]}" if tail else ""

    # 存活判定：进程既未退出，stdout 读取通道也未遇到 EOF（防止进程挂着但已关闭 stdout 造成僵尸存活假象）。
    def alive(self) -> bool:
        return self.proc.poll() is None and not self._broken

    def send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._broken = True
            raise McpError("the server stopped" + self.said()) from None

    def receive(self, timeout: float) -> dict[str, Any]:
        try:
            message = self.inbox.get(timeout=timeout)
        except queue.Empty:
            raise McpError(f"no answer from the server in {timeout:g} seconds" + self.said()) from None
        if message is None:
            # 关键细节：把 EOF 哨兵放回队列！这样即使上层意外再次调用 receive()，也会立刻感知已断开而不是干等到超时。
            self.inbox.put(None)
            try:
                # 稍微等一下进程收尾（最多 100ms），尽量拿到真实的 exit status 报告给用户。
                self.proc.wait(min(timeout, 0.1))
            except subprocess.TimeoutExpired:
                raise McpError("the server closed its output before replying" + self.said()) from None
            raise McpError(f"the server stopped (exit status {self.proc.returncode})" + self.said())
        return message

    # 遵循 MCP stdio 优雅关闭约定：先关闭 stdin 触发对端自行清理退出，最多宽限 3 秒，仍不退才 SIGKILL 强杀。
    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(3)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


# Http 传输层：实现 MCP 2025-06-18 规范的 Streamable HTTP 传输。
# 每次 JSON-RPC 消息作为一次 HTTP POST 发往统一端点；服务端可按需返回单个 `application/json` 响应，或返回一个
# `text/event-stream`（SSE）流以在返回最终结果前顺带推送服务端通知或反向请求，并通过 `Mcp-Session-Id` 维持有状态会话。
class Http:
    """A server at a URL: each message is a POST; its answer is one JSON message, or an event stream of them."""

    def __init__(self, spec: dict[str, Any], name: str | None = None) -> None:
        self.url = str(spec["url"])
        self.name, self.spec = name, spec
        value = str if spec.get("_literal") else expand
        self.headers = {str(k): value(v) for k, v in (spec.get("headers") or {}).items()}
        self.session: str | None = None
        self.version: str | None = None
        self.inbox: deque[dict[str, Any]] = deque()
        self.timeout = TIMEOUT_S

    def send(self, message: dict[str, Any]) -> None:
        # 同时声明接受 JSON 与 SSE，符合 Streamable HTTP 规范；用户自定义 headers 放在后面可按需覆写默认头。
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "User-Agent": f"freehand/{__version__}", **self.headers}
        # 会话初始化后服务端若下发了 Mcp-Session-Id，后续每次 POST 都必须原样带回以关联同一会话。
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        # 握手完成后带上协商后的 MCP-Protocol-Version（规范要求后续请求携带）。
        if self.version:
            headers["MCP-Protocol-Version"] = self.version
        req = urllib.request.Request(self.url, data=json.dumps(message).encode("utf-8"), headers=headers, method="POST")
        try:
            with _OPENER.open(req, timeout=self.timeout) as resp:
                # 捕获或更新服务端返回的 Mcp-Session-Id。
                self.session = resp.headers.get("Mcp-Session-Id") or self.session
                kind = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
                if kind == "text/event-stream":
                    # SSE 流解析：按照 EventSource 规范把同一事件内连续多行 `data:` 用换行拼接，遇空行派发一条完整事件。
                    data: list[str] = []
                    wanted = message.get("id") if "method" in message else None
                    for raw in resp:
                        line = raw.decode("utf-8", "replace").rstrip("\r\n")
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip())
                        elif not line and data:
                            self._take("\n".join(data))
                            data = []
                            # 关键提前退出条件：一旦在已收到的事件里看到匹配当前请求 id 的正式应答（无 method 且有
                            # result/error），立即跳出循环关闭响应流——避免部分长连接 SSE 服务端不主动关流导致挂起到超时。
                            if wanted is not None and any(m.get("id") == wanted and "method" not in m
                                                         and ("result" in m or "error" in m) for m in self.inbox):
                                break
                    # 若服务端直接 EOF 而未补最后一行空行，仍把已缓存的最后一条事件冲刷入队。
                    if data:
                        self._take("\n".join(data))
                else:
                    body = resp.read()
                    if body.strip():
                        self._take(body.decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            # 专门解释 3xx 失败原因：是客户端主动拒绝重定向以保护凭证，而非网络故障。
            if exc.code in (301, 302, 303, 307, 308):
                where = exc.headers.get("Location") or "another address"
                raise McpError(f"the server redirected (HTTP {exc.code}) to {where}; redirects are not followed, "
                               "because the configured headers are for this address only. Check the complete "
                               "endpoint with the service provider before changing the server's url") from None
            detail = exc.read().decode("utf-8", "replace")[:500].strip()
            raise McpError(f"the server answered HTTP {exc.code}" + (f": {detail}" if detail else ""),
                           exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise McpError(f"could not reach {self.url} ({getattr(exc, 'reason', exc)})") from None

    # 解析单条 JSON-RPC 对象或 JSON-RPC 批处理数组并压入本地收件箱；非 JSON 内容（如 SSE 心跳注释）静默忽略。
    def _take(self, text: str) -> None:
        try:
            parsed = json.loads(text)
        except ValueError:
            return
        self.inbox.extend(m for m in (parsed if isinstance(parsed, list) else [parsed]) if isinstance(m, dict))

    # HTTP 传输在 send() 内已完成整次 POST 的应答收集，因此 receive() 只需从 inbox 按序弹出；空队列说明服务端未返回匹配应答。
    def receive(self, timeout: float) -> dict[str, Any]:
        if not self.inbox:
            raise McpError("the server's answer did not hold the reply that was asked for")
        return self.inbox.popleft()

    def close(self) -> None:
        pass


# ---- client ------------------------------------------------------------------------------------------------------- #
# MCP JSON-RPC 2.0 协议客户端：屏蔽底层 Stdio/Http 差异，完成 MCP 初始化握手、反向请求应答、分页列举与工具调用。
class Client:
    def __init__(self, name: str, spec: dict[str, Any], timeout: float = TIMEOUT_S) -> None:
        self.name, self.timeout, self.n = name, timeout, 0
        self.transport: Any = Http(spec, name) if spec.get("url") else Stdio(spec)
        if isinstance(self.transport, Http):
            self.transport.timeout = timeout

    # 上下文进入时执行标准 MCP 两步握手：
    #   1. 发送 `initialize`（声明空 capabilities，表示本客户端只做工具消费者，不提供 sampling/roots 等回调）；
    #   2. 若走 HTTP，记录服务端协商确认的 `protocolVersion` 以供后续请求头携带；
    #   3. 发送 `notifications/initialized` 单向通知（无 id），正式开启会话。
    # 捕获 BaseException（包含 KeyboardInterrupt）确保握手任意阶段中断都能关闭子进程不泄漏孤儿进程。
    def __enter__(self) -> "Client":
        try:
            hello = self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                                "clientInfo": {"name": "freehand", "version": __version__}})
            if isinstance(self.transport, Http):
                self.transport.version = str(hello.get("protocolVersion") or PROTOCOL)
            self.transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except BaseException:
            self.transport.close()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        self.transport.close()

    # 发送一条 JSON-RPC 请求并等待匹配该 id 的应答。
    # 协议健壮性细节：等待期间可能穿插服务端发来的通知（无 id，跳过）或反向请求（有 method 和 id）：
    #   - 服务端 `ping`：按规范回空结果 `{"result": {}}` 保活；
    #   - 服务端其他反向请求（如 sampling / roots / elicitation）：明确回 JSON-RPC 标准错误 `-32601 Method not
    #     found`，防止服务端因苦等客户端回复而造成双方死锁！
    #   - id 不匹配的迟到应答直接丢弃，继续等待 `wanted`。
    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.n += 1
        wanted = self.n
        self.transport.send({"jsonrpc": "2.0", "id": wanted, "method": method,
                             **({"params": params} if params else {})})
        while True:
            message = self.transport.receive(self.timeout)
            if "method" in message:                  # the server's own request or notification, not our answer
                if "id" in message:
                    reply = ({"result": {}} if message["method"] == "ping" else
                             {"error": {"code": -32601, "message": "not supported by this client"}})
                    self.transport.send({"jsonrpc": "2.0", "id": message["id"], **reply})
                continue
            if message.get("id") != wanted:
                continue
            if message.get("error"):
                err = message["error"]
                raise McpError(str(err.get("message") if isinstance(err, dict) else err))
            result = message.get("result")
            return result if isinstance(result, dict) else {}

    # 分页拉取全部可用工具列表，内置双层防死循环/OOM 护栏：
    #   1. 最多拉取 50 页（正常服务远小于此值），超过直接报错而非默默返回残缺列表；
    #   2. 用 `cursors` 集合追踪已见过的游标并校验字符串类型，防止故障服务端返回重复游标造成无限分页循环。
    def tools(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        cursor = None
        cursors: set[str] = set()
        for _ in range(50):                          # pages; no real server has this many
            page = self.request("tools/list", {"cursor": cursor} if cursor else None)
            found += [t for t in page.get("tools") or [] if isinstance(t, dict) and t.get("name")]
            cursor = page.get("nextCursor")
            if not cursor:
                break
            if not isinstance(cursor, str) or cursor in cursors:
                raise McpError("the server returned an invalid or repeated tools/list cursor")
            cursors.add(cursor)
        else:
            raise McpError("the server's tool list exceeded 50 pages; the list is incomplete")
        return found

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.request("tools/call", {"name": tool, "arguments": arguments})


# ---- 常驻 stdio 代理子系统（Persistent Stdio Daemon）-------------------------------------------------------------- #
# 背景痛点：普通 Stdio 模式每次 `freehand mcp call` 都要冷启动一次子进程，对浏览器自动化（Playwright）、大型语言
# 服务器或重型 npx 服务来说既慢（数秒冷启动），又无法跨调用保留有状态会话（如已打开的页面/连接池）。
# 开启 `"persistent": true` 后，由独立的常驻进程（`freehand mcp _daemon <name>`）在后台托管这个 stdio 子进程，
# 并通过仅本用户可访问的 Unix Domain Socket 承接多次短生命周期 CLI 调用，空闲 DAEMON_IDLE_S 秒后自动退出回收。


# 计算常驻 stdio 服务对应的 Unix Domain Socket 路径。
# 两个关键工程设计：
#   1. 配置签名哈希（`sig`）：将 command、args、cwd 以及“已展开后的环境变量值”做 SHA-256 取前 12 位。一旦用户
#      修改了命令、参数、目录或轮换了环境变量里的 token，socket 路径立刻变化——新调用自动拉起带新配置的 daemon，
#      旧 daemon 不会用过期配置误服务新请求，随后自然空闲退出；
#   2. macOS / POSIX `sun_path` 字节长度限制回退：POSIX `struct sockaddr_un.sun_path` 在 macOS 上仅 104 字节
#      （Linux 108 字节），若 `$FREEHAND_HOME` 路径较深（如测试临时目录或长用户名）会导致 `bind()` 报 path too
#      long。因此先截短并清洗 server 名（≤20 字符），若 UTF-8 编码后路径仍超过 96 字节则回退到系统短临时目录，
#      并拼入 uid 隔离多用户空间。
def _socket_path(name: str, spec: dict[str, Any]) -> Path:
    """Stable Unix socket path for a persistent stdio server (changes when its command, args or env change)."""
    sig = hashlib.sha256(json.dumps({
        "command": spec.get("command"), "args": spec.get("args") or [],
        "cwd": spec.get("cwd"), "env": {str(k): expand(v) for k, v in sorted((spec.get("env") or {}).items())},
    }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    root = auth.home() / "mcp"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Unix socket paths are limited (~104 bytes on macOS), so keep the basename short.
    short = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:20]
    path = root / f"{short}-{sig}.sock"
    if len(os.fsencode(path)) > 96:
        path = Path(tempfile.gettempdir()) / f"fh-mcp-{os.getuid() if hasattr(os, 'getuid') else 0}-{sig}.sock"
    return path


# 通过短连接 Unix Socket 向常驻 daemon 发送单行 JSON 请求并读取单行 JSON 响应。
# 关键点：
#   - 显式拒绝 `bool`（Python 中 `isinstance(True, int)` 为 True）、<=0、NaN/Inf 等非法超时值；
#   - 发完请求后立刻 `shutdown(SHUT_WR)` 半关闭写端，既配合换行符明确界定请求结束，又保持读端接收响应；
#   - 严格区分 `TimeoutError -> McpTimeout`（daemon 可能正忙于其他调用）与 `OSError -> McpError`（未启动/已退出）。
def _sock_call(sock_path: Path, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    if isinstance(timeout, bool) or not (0 < timeout < float("inf")):
        raise McpError("timeout must be a positive finite number")
    body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    buf = bytearray()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect(str(sock_path))
            s.sendall(body)
            s.shutdown(socket.SHUT_WR)
            while chunk := s.recv(65536):
                buf.extend(chunk)
        except TimeoutError:
            raise McpTimeout(f"no answer from the server in {timeout:g} seconds") from None
        except OSError as exc:
            raise McpError(f"the persistent MCP proxy could not be reached ({exc.strerror or exc})") from None
    raw = buf.decode("utf-8", "replace").strip()
    if not raw:
        raise McpError("the persistent MCP proxy closed without answering")
    try:
        data = json.loads(raw)
    except ValueError:
        raise McpError("the persistent MCP proxy returned an invalid reply") from None
    if not isinstance(data, dict):
        raise McpError("the persistent MCP proxy returned an invalid reply")
    if data.get("error"):
        raise McpError(str(data["error"]))
    return data


def _client_alive(client: Client) -> bool:
    return client.transport.alive() if isinstance(client.transport, Stdio) else True


# 获取 socket 文件的 `(st_dev, st_ino)` 身份标识，用于后续安全清理时的 ABA 竞态防护。
def _socket_id(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


# 仅当磁盘上的路径依然对应本进程 bind 时的同一个 `(st_dev, st_ino)` 才删除它。
# 竞态防护动机：若旧 daemon 在退出清理阶段被系统调度延迟，期间新 daemon 已经抢到锁并在同一路径 bind 了新的
# socket 文件；直接 `path.unlink()` 会把新 daemon 正在监听的 socket 误删掉！核对 dev+inode 可彻底杜绝该竞态。
def _unlink_socket(path: Path, ident: tuple[int, int] | None) -> None:
    # Match device and inode so a dying daemon or racing client never removes a fresh daemon's socket.
    if ident is not None and _socket_id(path) == ident:
        path.unlink(missing_ok=True)


# 常驻 stdio MCP 守护进程主循环（由 `freehand mcp _daemon <name>` 进入）。
#
# 【并发、安全与生命周期关键设计】
#   1. `flock` 非阻塞单实例锁：多个并发调用同时发现 daemon 未启动并竞相拉起时，只有抢到 `<stem>.lock` 的赢家
#      会 bind socket 并拉起底层 MCP 子进程，其余输家静默返回 0；
#   2. `umask(0o177)` 包裹 `bind()`：在内核创建 socket 文件的那一瞬间即限制权限为 `0600`（仅本用户可读写），
#      消除 `bind()` 后再 `chmod(0o600)` 之间可能被同机其他用户抢连的 TOCTOU 安全窗口；
#   3. 1 秒 `accept()` 超时轮询：无需复杂异步事件循环，既支持 `listen(128)` 排队承接并发短连接（按到达顺序串行
#      转发给单一 stdio 管道），又能在空闲超过 `idle_s` 或底层子进程意外死亡时及时退出；
#   4. 崩溃/退出前“先释放 socket 再回包/收尸”：见循环内两处 `_release_socket()` 调用，避免把下一个调用卡在旧进程上。
def serve_daemon(name: str, spec: dict[str, Any], idle_s: float = DAEMON_IDLE_S) -> int:
    """Keep one stdio MCP server alive behind a 0600 Unix domain socket until idle for *idle_s* seconds."""
    if not hasattr(socket, "AF_UNIX"):
        return 1
    sock_path = _socket_path(name, spec)
    # Held while serving, so that calls made at the same time do not each leave a server running.
    running = open(auth.home() / "mcp" / f"{sock_path.stem}.lock", "w")
    try:
        osutil.lock(running, blocking=False)
    except BlockingIOError:
        running.close()
        return 0
    # 抢锁成功后，路径上若残留前一次异常崩溃留下的陈旧 socket 文件，安全移除后再重新 bind。
    sock_path.unlink(missing_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock_id: tuple[int, int] | None = None
    # 临时将 umask 设为 0o177，保证 bind 创建出的 socket 节点天生是 0600，不留权限空窗期。
    old_umask = os.umask(0o177)
    try:
        srv.bind(str(sock_path))
        sock_id = _socket_id(sock_path)
        os.chmod(sock_path, 0o600)
    finally:
        os.umask(old_umask)
    srv.listen(128)                    # calls wait here while another one runs
    srv.settimeout(1.0)
    lock = threading.Lock()
    last_active = time.time()

    # 幂等释放对外入口：关闭监听 socket -> 校验 inode 后删除 socket 路径 -> 关闭并释放 flock 锁文件。
    def _release_socket() -> None:
        try:
            srv.close()
        except OSError:
            pass
        _unlink_socket(sock_path, sock_id)
        running.close()

    try:
        # 强制覆盖 persistent=False，确保 daemon 内部直接持有真正的 Stdio Client 而不递归连接自己。
        with Client(name, {**spec, "persistent": False}) as client:
            while time.time() - last_active < idle_s and _client_alive(client):
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                last_active = time.time()
                with conn:
                    conn.settimeout(TIMEOUT_S)
                    buf = b""
                    while not buf.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buf += chunk
                    try:
                        req = json.loads(buf.decode("utf-8", "replace") or "{}")
                        op = req.get("op")
                        req_timeout = req.get("timeout")
                        with lock:
                            # 允许每次调用动态覆盖本次转发的超时时间（同样剔除 bool/非法数值）。
                            client.timeout = (float(req_timeout)
                                              if isinstance(req_timeout, (int, float))
                                              and not isinstance(req_timeout, bool)
                                              and 0 < req_timeout < float("inf")
                                              else TIMEOUT_S)
                            if op == "ping":
                                reply: dict[str, Any] = (
                                    {"ok": True} if _client_alive(client) else {"error": "the server stopped"}
                                )
                            elif op == "tools":
                                reply = {"tools": client.tools()}
                            elif op == "call":
                                reply = {"result": client.call(str(req.get("tool") or ""),
                                                               dict(req.get("arguments") or {}))}
                            elif op == "stop":
                                # 先释放 socket 路径与锁再回 ok，确保调用方收到回复后立即可见 daemon 已下线。
                                _release_socket()
                                conn.sendall(b'{"ok":true}\n')
                                break
                            else:
                                reply = {"error": f"unknown op {op!r}"}
                    except Exception as exc:  # noqa: BLE001
                        reply = {"error": str(exc) or exc.__class__.__name__}
                    dead = not _client_alive(client)
                    if dead:
                        # 关键时序：底层 MCP 子进程已崩溃时，在把错误发回客户端**之前**就先释放 socket 和锁！
                        # 这样客户端一旦收到报错并立即重试，就能马不停蹄地拉起新 daemon，不会再次撞上垂死的旧实例。
                        # Release the path before replying so the next call starts a fresh daemon right away.
                        _release_socket()
                    try:
                        conn.sendall((json.dumps(reply, ensure_ascii=False) + "\n").encode("utf-8"))
                    except OSError:
                        pass
                    if dead:
                        break
                last_active = time.time()
            # 同样在退出 `with Client` 之前提前释放 socket：Stdio.close() 最多可能等 3 秒才 kill 子进程，
            # 提前让出 socket 路径和锁能让这 3 秒内到来的新请求立即启动新 daemon，不必白等旧子进程收尸。
            _release_socket()          # closing the client can take seconds; a new call must not wait for this server
    finally:
        _release_socket()
    return 0


# 常驻 stdio 代理客户端：对外暴露与 Client 相同的上下文管理器和 tools()/call() 接口。
class PersistentClient:
    """Talks to a persistent stdio MCP daemon (starting it on demand); same interface as Client."""

    def __init__(self, name: str, spec: dict[str, Any], timeout: float = TIMEOUT_S) -> None:
        self.name, self.spec, self.timeout = name, spec, timeout
        self.sock = _socket_path(name, spec)

    # 轻量级存活探测（2 秒 ping）：
    # 核心语义——捕获 McpTimeout 返回 True！因为 daemon 是单线程顺序处理请求的，若另一个工具调用耗时 10 秒，
    # 此时 ping 会在 listen 队列里等待超过 2 秒而触发超时，但这说明 daemon 活着且正忙，绝不能把它当成“挂了”
    # 而盲目启动重复进程；只有 socket 不存在或连接被拒（普通 McpError）才返回 False。
    def _answers(self) -> bool:
        try:
            _sock_call(self.sock, {"op": "ping"}, timeout=2.0)
        except McpTimeout:
            return True                # busy with another call or still starting; a stopped one refuses the connection
        except McpError:
            return False
        return True

    # 按需拉起后台 daemon 并轮询等待就绪（最多等 15 秒或受限于本次调用 timeout）。
    # 安全与打包细节：
    #   - 桌面端冻结打包二进制（sys.frozen）本身即 CLI，直接传 `[sys.executable, "mcp", "_daemon", name]`；
    #   - 普通 Python 环境使用 `pylaunch.module_command` + `pylaunch.child_env()` 而非 `python -m freehand`，
    #     避免因为当前工作目录是不受信任仓库而把仓库里的恶意 `freehand/` 或 `json.py` 导入进 sys.path[0]！
    #   - 用 `popen_detached` 在新会话启动并全重定向 stdio 到 DEVNULL，确保 daemon 在当前 CLI 退出后继续存活，
    #     且绝不会握着父 shell 的 stdout 管道导致 bash 命令无法结束。
    def _ensure(self) -> None:
        if self._answers():
            return
        # The desktop app's bundled CLI is a frozen binary that takes Freehand's arguments, not Python's -m.
        command = ([sys.executable, "mcp", "_daemon", self.name] if getattr(sys, "frozen", False)
                   else pylaunch.module_command("freehand", "mcp", "_daemon", self.name))
        osutil.popen_detached(command, env=pylaunch.child_env(),
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + min(15.0, self.timeout)
        while time.time() < deadline:
            if self._answers():
                return
            time.sleep(0.05)
        raise McpError("the persistent server did not start in time")

    def __enter__(self) -> "PersistentClient":
        self._ensure()
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def tools(self) -> list[dict[str, Any]]:
        return list(_sock_call(self.sock, {"op": "tools", "timeout": self.timeout}, self.timeout).get("tools") or [])

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        payload = {"op": "call", "tool": tool, "arguments": arguments, "timeout": self.timeout}
        return dict(_sock_call(self.sock, payload, self.timeout).get("result") or {})


# 统一客户端工厂：仅在配置显式声明 persistent、走本地 stdio（非 url）、且平台支持 Unix Socket（POSIX）时
# 启用常驻代理；HTTP 本身无冷启动问题，Windows 无 AF_UNIX，均直接走一次性 Client。
def open_client(name: str, spec: dict[str, Any], timeout: float = TIMEOUT_S) -> Any:
    """Use PersistentClient when *spec* opts into persistent stdio mode on a POSIX host, else a fresh Client."""
    if spec.get("persistent") and not spec.get("url") and hasattr(socket, "AF_UNIX"):
        return PersistentClient(name, spec, timeout=timeout)
    return Client(name, spec, timeout=timeout)


# 将 MCP `tools/call` 返回的富媒体内容块列表降维为适合 bash stdout 与 LLM 阅读的纯文本。
# 两个关键处理策略：
#   1. 二进制附件（image / audio）绝不把海量 base64 吐到上下文里，而是解码落盘到临时目录（或 save_dir）并输出
#      `[image (image/png) saved to /tmp/...]`，模型如需查看可自行读取或传给下游工具；提取扩展名时剥离 `+xml`/
#      `;charset=...` 参数并经 `_SAFE_EXT` 白名单校验，不合规则安全降级为 `bin` 防路径注入；
#   2. 兼容新版 MCP 的 `structuredContent`：若 `content` 未产出任何文本，则格式化输出结构化结果兜底。
def result_text(result: dict[str, Any], save_dir: Path | None = None) -> str:
    """A tool's result as text: its text parts, and for anything else (an image, a resource) where it was saved or
    what it is."""
    import base64
    out: list[str] = []
    for part in result.get("content") or []:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            out.append(str(part.get("text", "")))
        elif kind in ("image", "audio") and part.get("data"):
            mime = str(part.get("mimeType") or "application/octet-stream")
            subtype = mime.split("/", 1)[1] if "/" in mime else mime
            raw_ext = subtype.split("+", 1)[0].split(";", 1)[0].strip().lower()
            ext = raw_ext if _SAFE_EXT.fullmatch(raw_ext) else "bin"
            folder = save_dir or Path(tempfile.mkdtemp(prefix="freehand-mcp-"))
            path = folder / f"{kind}-{len(out) + 1}.{ext}"
            try:
                path.write_bytes(base64.b64decode(part["data"]))
                out.append(f"[{kind} ({mime}) saved to {path}]")
            except (OSError, ValueError) as exc:
                out.append(f"[{kind} ({mime}) could not be saved: {exc}]")
        elif kind == "resource" and isinstance(part.get("resource"), dict):
            res = part["resource"]
            out.append(str(res.get("text")) if res.get("text") is not None else f"[resource {res.get('uri')}]")
        elif kind == "resource_link":
            out.append(f"[resource {part.get('uri')}]")
        else:
            out.append(json.dumps(part, ensure_ascii=False))
    if not out and result.get("structuredContent") is not None:
        out.append(json.dumps(result["structuredContent"], ensure_ascii=False, indent=1))
    return "\n".join(out)


# 生成注入首条用户消息 `<context>` 的 `<mcp_servers>` 索引提示块。
# 这里体现了整套按需 MCP 设计的落点：只向模型暴露 server 名称列表和 3 条 bash 发现/调用指令，不提前灌入任何
# 工具定义，把上下文开销压缩到几行文本。`command` 由 `session.own_command() + " mcp"` 传入，确保命中当前安装。
def note(names: list[str], command: str) -> str:
    """What a session's first message says about the servers: their names, and how bash reaches them."""
    return ("<mcp_servers>\nMCP servers the person has set up, reached from bash: "
            f"`{command} tools <server>` lists a server's tools, `{command} tools <server> <tool>` shows one with its "
            f"input schema, and `{command} call <server> <tool> '<JSON arguments>'` calls it.\n"
            + "\n".join(f"- {n}" for n in names) + "\n</mcp_servers>")
