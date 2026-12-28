"""Model providers: how the transcript is sent to an API and how the reply is added back to it.

Each provider keeps the transcript in its own API's native format, so what the model edits in transcript.json is what
is sent. The agent loop only uses this interface:

  image_part                  what an image is called in this API's transcript format (fills {image_part} in the prompt)
  user(parts)                 a user message from Responses-style parts (input_text / input_image)
  note(text)                  a harness note or status line; add_note(agent, text) appends one where the API allows
  tool_result(call_id, text)  the result of one tool call
  digest(resp)                (items to append, tool calls, reply text) from a normalized response
  open_calls(items)           call IDs that have no result yet (after an interrupt)
  pair_calls(items, text)     give every call without a result an error result in place (after a crash); returns count
  strip_images / strip_reasoning(items)   recoveries after the API rejects an image or a reasoning item
  send(agent, token, kind)    one model call; returns the normalized response or raises

A normalized response is a dict with "output" (provider-native output), "usage" in the Responses shape
(input_tokens incl. cached, input_tokens_details.cached_tokens / cache_write_tokens, output_tokens), "status"
("completed" or "incomplete"), "incomplete_details" and "model".

Standard library only, except the Anthropic provider, which imports the official `anthropic` SDK when it is used.
"""
from __future__ import annotations

# =================================================================================================================
# 模块导读：多协议适配、流式传输、缓存保活与凭据隔离引擎（providers.py）
# =================================================================================================================
#
# 1. 模块定位与核心架构哲思
#    本文件是 FreeHand kernel 与一切外部大模型 API 交互的唯一边界，负责：
#      - 三大协议实现：`Responses`（OpenAI Responses API + WebSocket 中途转向）、
#        `Chat`（OpenAI-compatible Chat Completions 生态：OpenRouter / DeepSeek / Kimi / GLM / MiniMax / Qwen /
#        Mistral / Gemini / Groq / 本地 vLLM/Ollama）、`Anthropic`（Claude Messages API 官方 SDK）。
#      - 抗假死与可即时取消的流式传输层：`_SocketTracker` + `_StallWatch` + `_TrackedNetStream` + `_post`。
#      - 跨协议热切换（`/model`）的星型转换中枢：`convert()`。
#      - 凭据域名隔离：`key_env()` / `api_key()` / `request_key()`。
#
#    【最核心的设计选择：为何在 transcript.json 里直接存各家原生 wire 格式，而不是抽象一套“统一中间 schema”？】
#    绝大多数 Agent 框架会定义一套通用消息格式（如统一 Message/ToolCall），发包前再翻译成各家 API 格式。
#    这种做法在现代推理模型上存在致命缺陷：
#      (a) 推理状态有损：OpenAI Responses 的 `reasoning.encrypted_content`、Anthropic 的带 `signature`
#          thinking/redacted_thinking block、DeepSeek/Kimi 的 `reasoning_content`、OpenRouter 的
#          `reasoning_details`、Gemini 的 `extra_content.google.thought_signature` 都是强绑定协议与签名的
#          不透明载荷，经过中间 schema 往返极易丢失或破坏字节级前缀一致性。
#      (b) Prompt Cache 极其脆弱：哪怕字段顺序/空值/块结构发生细微重排，都可能导致整段前缀缓存失配。
#      (c) FreeHand 的核心交互理念是“模型可直接读写/编辑自己的 transcript.json”（如换图、裁剪上下文）：
#          把原生 wire 格式直接存进 transcript.json，才能做到“模型所改即所发（what you edit is what is sent）”。
#    【重要不变式：发包净化（wire-only sanitization）绝不反向篡改磁盘上的 transcript.json】
#      诸如剥离 `UNSENT_ID`、过滤无签名 thinking、合并连续 `tool_result`、修复手写坏图片块、按需展开
#      `freehand-image:` 虚拟引用、把不合法位置的 `system` 降级为 `user` 等操作，全部只在构造本次请求体时
#      在内存中投影生成，磁盘账本始终保持用户/模型写入的原貌。
#
# 2. 上下游调用关系
#    - 上游调用方：
#      * `runtime/agent.py`：主循环通过鸭子类型（duck-typed）的 ~10 方法契约驱动 `self.provider`，完全不感知
#        具体协议细节；并复用了本模块导出的 `StreamFailure` / `StreamInterrupted` / `StreamStalled` /
#        `_SocketTracker` / `convert()` / `key_env()` / `request_key()`。
#      * `session.py` / `cli.py` / `repl.py`：使用 `PROVIDERS` / `get()` / `anthropic_client()` / `key_env()` /
#        `api_key()` / `request_key()` / `HTTPStatusError` 处理登录配置、模型列表拉取和跨模型切换。
#    - 下游依赖：
#      * `runtime/auth.py`：`api_opener()`（禁重定向 + socket 追踪）、`Store`（本地 `auth.json`）、`NeedLogin`。
#      * `runtime/imagefiles.py`：`outgoing()`（发包时将 `freehand-image:<sha256>` 展开为 inline data）、
#        `local_data()`、`image_mime()`、`PREFIX`。
#      * `runtime/calltrace.py`：`mark_cache_points()`（为 Anthropic 历史请求末尾注入 `cache_control` 断点）。
#      * `runtime/osutil.py`：`abort_socket()`（强制 shutdown/close 唤醒阻塞在 connect/recv 的线程）。
#      * `runtime/wsclient.py`：按需延迟导入的零依赖 WebSocket 客户端，仅用于 `Responses.send_ws()`。
#
# 3. Provider 鸭子类型契约（~10 个方法 + 统一归一化响应形状）
#    所有 Provider 暴露同一组极简方法供 `agent.py` 调用：
#      - 构造账本项：`image_part`, `user(parts)`, `note(text)`, `add_note(agent, text)`, `tool_result(call_id, text)`
#      - 解析与修复：`digest(resp, keep_reasoning)` -> `(new_items, calls, reply_text)`，`open_calls(items)`，
#                    `pair_calls(items, text)`（崩溃/中断后就地补齐悬空调用的错误结果），
#                    `strip_images(items)` / `strip_reasoning(items)`（API 拒绝图片或推理块时的降级自愈）
#      - 执行调用：`send(agent, token, kind)` -> 返回归一化响应字典：
#                  `{"output": <原生输出>, "usage": <Responses 形状用量>, "status": "completed"|"incomplete",
#                    "incomplete_details": ..., "model": ..., "refusal": ...}`
#      - 可选扩展钩子：`prune_transformations`（Responses）、`keepalive`（Anthropic）、`close`（如有资源）。
#
# 4. 推荐阅读顺序 & 后续魔改切入点
#    - 建议顺序：先看第 1 节流式原语与超时模型 -> 第 3 节传输层 `_SocketTracker`/`_StallWatch`/`_post` ->
#      再按需深入 `Responses`（含 WebSocket 4 态转向机） / `Chat`（厂商特判隔离表） / `Anthropic`（缓存断点与
#      `max_tokens=0` 保活） -> 最后看 `convert()` 星型中枢与 `key_env()` 凭据安全边界。
#    - 魔改切入点：
#      * 只保留单协议：删除未用 Provider 类与 `convert()` 中对应分支，保留 `PROVIDERS` 注册即可；
#      * 接入新的 OpenAI-compatible 厂商：通常只需在 `_INTERLEAVED_HOSTS` / `_chat_sends_reasoning` /
#        `_chat_effort` 增补识别规则，无需新建 Provider 类；
#      * 调整企业网关路由映射：修改 `deployment()`；
#      * 调整卡死检测阈值：修改 `KEEPALIVE_GRACE` 或配置 `stream_idle_timeout_ms`。
# =================================================================================================================

import base64
import copy
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterator

# 双模式导入：既支持以包形态运行（`freehand.runtime.providers`，宿主机 CLI 场景），
# 也支持把 `runtime/` 目录单独拷贝进隔离任务容器、直接以脚本方式启动（container mode）。
try:                                   # imported as freehand.runtime.providers
    from . import auth as _auth, imagefiles, osutil as _osutil
    from .calltrace import mark_cache_points
except ImportError:                    # run as a script (container mode)
    import auth as _auth  # noqa: E402
    import imagefiles  # noqa: E402
    import osutil as _osutil  # noqa: E402
    from calltrace import mark_cache_points  # noqa: E402

# 三大协议标识符，同时作为配置 `provider` 字段值、transcript 转换协议名和 `PROVIDERS` 注册表键名。
RESPONSES, ANTHROPIC, CHAT = "openai-responses", "anthropic", "openai-chat"


# =================================================================================================================
# 第 1 节：流式响应原语、异常分级、重试延迟解析与超时策略
#
# 上层 `agent.py` 对异常的恢复语义高度依赖本节精确区分四类失败：
#   1. `HTTPStatusError`：握手/响应头阶段即返回非 2xx（含 3xx 重定向），按状态码决定重试、刷新 token 或直接报错；
#   2. `StreamFailure`：HTTP 200 已建立流，但服务端在流内显式上报业务错误（`response.failed` / `error`），
#      可能携带 `retry_after_ms`，由上层按错误码判定是否可重试或触发降级（如去图、去推理）；
#   3. `StreamInterrupted`：流在最终完成事件前意外断开或返回半截 JSON，属于“未完整交付”，上层可直接安全重试，
#      绝不把残缺输出污染进 `transcript.json`；
#   4. `StreamStalled(TimeoutError)`：连接未断且持续收到心跳/ping，但在宽限时间内无实质回复数据，继承
#      `TimeoutError` 以便复用超时重试路径，同时让上层能打印更准确的诊断信息。
# =================================================================================================================

class StreamFailure(Exception):
    """The stream reported a failure (`response.failed` or an `error` event) after the HTTP 200."""

    def __init__(self, code: str | None, body: str, retry_after: float | None = None):
        super().__init__(f"{code or 'error'}: {body[:2000]}")
        self.code = code
        self.body = body
        self.retry_after = retry_after
        # 流式请求已经拿到 HTTP 200，HTTP 响应头通常没有 `Retry-After`；
        # 但部分后端（如 OpenAI 限流事件）会在流内 JSON error 对象中带 `retry_after_ms`（毫秒）。
        # 这里兜底提取并复用 `_retry_after` 做有限性/非负校验，供 `agent.py` 的退避调度使用。
        if retry_after is None:
            try:
                data = json.loads(body)
                error = data.get("error") or data
                self.retry_after = _retry_after({"Retry-After": float(error["retry_after_ms"]) / 1000})
            except (ValueError, TypeError, KeyError, AttributeError):
                pass


class StreamInterrupted(Exception):
    """The stream ended before its final event; the request did not succeed."""


class StreamStalled(TimeoutError):
    """The connection stayed alive on keep-alives, but no part of the reply came within the idle limit."""


# 轻量级 SSE（Server-Sent Events）逐行解析器，严格遵循 WHATWG EventSource 规范关键细节：
#   - 逐行读取字节流并使用 `errors="replace"` 容忍偶发畸形 UTF-8（避免单字节错误炸毁整条长回复）；
#   - 空行（剥离 `\r\n` 后为空串）标志着一个完整事件结束，若有累积 `data` 则用 `\n` 拼接产出；
#   - 以 `:` 开头的行是 SSE 注释（常被代理/网关用作 `: keep-alive` 心跳），直接跳过；
#   - `field: value` 中按规范**只剥离冒号后最多一个前导空格**（保留后续有意义的缩进空格）；
#   - 循环结束后若末尾未补空行仍有残留 `data`，兜底 flush 一次，兼容不严谨的 SSE 实现。
def iter_sse(lines: Any) -> Iterator[tuple[str | None, str]]:
    """(event, data) pairs from a server-sent-events byte stream."""
    event: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = None, []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


# `_ResponseItems`：在单次 Responses API 响应内收集并去重 `response.output_item.done` 产物。
#
# 为什么不能简单 `list.append`，也不能直接用 `dict[int, item]`？
#   - 某些上游网关/重试恢复机制会在同一个响应流内重放某个已完成的 `output_item.done`（带相同的
#     `output_index`）；若简单 append 会产生重复消息或重复 tool_call，导致账本污染与工具重复执行。
#   - 但同时又要兼容不带 `output_index` 的非标准兼容端点：无索引项只能按到达顺序赋予临时序号
#     `len(self.items)`。如果字典键只是 `int`，一个迟到的无索引项可能恰好撞上之前某个有索引项的槽位
#     并将其覆盖！
#   - 因此用 `(position, has_index)` 二元组作为字典键：
#       * 同一 `output_index` 的重放事件都落在 `(idx, True)`，天然幂等覆盖；
#       * 无索引项落在 `(pos, False)`，既不会覆盖 `(pos, True)`，也不会被后续 `(pos, True)` 误覆盖；
#       * `finish()` 按 `k[0]`（位置序号）排序输出，还原正确的逻辑顺序；且若流中未收到任何
#         `output_item.done`（例如部分网关只在 `response.completed` 里内联 `response.output`），
#         则保留 `final` 原有的 `output`，避免把服务端自带结果覆盖为空列表。
class _ResponseItems:
    """A replayed done event replaces the item at that index, within one response only."""

    def __init__(self) -> None:
        self.items: dict[tuple[int, bool], dict[str, Any]] = {}

    def add(self, event: dict[str, Any]) -> None:
        index = event.get("output_index")
        # A missing index gives arrival order, not an identity that can replace an indexed item.
        position = len(self.items) if index is None else int(index)
        self.items[position, index is not None] = event["item"]

    def finish(self, event: dict[str, Any]) -> dict[str, Any]:
        final = dict(event.get("response") or {})
        if self.items:
            final["output"] = [self.items[key] for key in sorted(self.items, key=lambda k: k[0])]
        return final


# 将 OpenAI Responses API 的 SSE 事件流聚合为与非流式 JSON 等价的响应对象。
#
# 核心设计点：
#   1. 增量事件（`*.delta`）仅通过 `listener`（即 `agent._on_stream`）转发给 TUI 实时渲染，并不参与最终
#      `output` 的拼装；真正落盘的权威项完全来自 `response.output_item.done`。原因是加密推理项
#      （`reasoning.encrypted_content`）和服务端最终规范化的 item 字段只在 `output_item.done` 中完整下发。
#   2. `kind = d.get("type") or event or ""` 同时兼容 JSON 体内 `type` 字段和外层 SSE `event:` 头。
#   3. 只有明确收到 `response.completed` 或 `response.incomplete` 才返回；即使收到 `[DONE]` 哨兵或正常 EOF，
#      只要没等到终态事件，一律抛 `StreamInterrupted`，绝不放过被中途截断的“假正常”流。
def read_stream(lines: Any, listener: Callable[[str, dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """Assemble a streamed Responses API call into the response object a non-streamed call returns.
    Output items come from `response.output_item.done` (complete items, including encrypted reasoning); the final
    `response.completed` (or `response.incomplete`) supplies status and usage. Anything else is a failure."""
    items = _ResponseItems()
    for event, data in iter_sse(lines):
        if data.strip() == "[DONE]":
            break
        try:
            d = json.loads(data)
        except json.JSONDecodeError:
            # 忽略网关偶发混入的非 JSON 心跳或脏行，避免中断正常流。
            continue
        kind = d.get("type") or event or ""
        if listener:
            listener(kind, d)
        if kind == "response.output_item.done" and isinstance(d.get("item"), dict):
            items.add(d)
        elif kind in ("response.completed", "response.incomplete"):
            return items.finish(d)
        elif kind == "response.failed":
            err = (d.get("response") or {}).get("error") or {}
            raise StreamFailure(err.get("code"), json.dumps({"error": err}))
        elif kind == "error":
            raise StreamFailure(d.get("code") or (d.get("error") or {}).get("code"), data)
    raise StreamInterrupted("the stream ended before response.completed")


# 非流式 JSON 响应的完整性守门员。
# 生产环境中大量中转网关/反代会犯两类毛病：(1) 上游失败时返回 HTTP 200 + `{"error": ...}`；
# (2) 连接半截断开或代理超时返回不完整的 JSON 对象（可解析但缺少 status/choices/finish_reason）。
# 本函数把这两类情况分别转译为 `StreamFailure` 和 `StreamInterrupted`，确保残缺响应永远进不了 transcript。
def check_json_reply(data: Any, complete: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """A non-streamed reply that came with HTTP 200. Some services (gateways, compatible APIs) report failures in a
    200 body, or a connection cut short leaves a body that parses but is not a finished response: an "error" body is
    a StreamFailure, anything *complete* does not accept a StreamInterrupted, so the call is retried rather than a
    partial reply kept in the transcript."""
    if not isinstance(data, dict):
        raise StreamInterrupted(f"the API returned {type(data).__name__} instead of a response object")
    if data.get("error"):
        err = data["error"] if isinstance(data["error"], dict) else {"message": str(data["error"])}
        raise StreamFailure(err.get("code") or err.get("type"), json.dumps({"error": err}))
    if not complete(data):
        raise StreamInterrupted("the API returned an unfinished response: " + json.dumps(data)[:500])
    return data


# 统一的重定向拒绝提示文案（HTTP 传输层 `_post` 与 Anthropic SDK 传输层 `Anthropic.send` 共用）。
# 禁止跟随 3xx 的安全原因：POST 请求携带 `Authorization` 凭据与敏感对话历史，自动重定向可能将其泄露给第三方域名。
_REDIRECT_ERROR = "The API returned a redirect. Configure the final API address instead."


class HTTPStatusError(Exception):
    """An API answered with an error status. call_model turns it into a ModelError and decides on retries."""

    def __init__(self, status: int, body: str, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.status, self.body, self.retry_after = status, body, retry_after


# 解析 HTTP `Retry-After` 响应头，返回距今还需等待的秒数（非负有限浮点数）或 `None`。
# 兼容 RFC 9110 定义的两种合法格式：相对秒数（如 `"12"` / `"1.5"`）与 HTTP-date（如 `"Wed, 21 Oct 2026 ... GMT"`）；
# 同时显式排查大小写（兼容普通 dict 与大小写不敏感的 `HTTPMessage`）以及 `NaN`/`Inf`/过去时间戳，防止睡死或负 sleep。
def _retry_after(headers: Any) -> float | None:
    raw = headers.get("Retry-After") if headers else None
    if raw is None and headers:
        raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(str(raw)).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


# 读取配置的单次静默读取超时（默认 300s = 5 分钟），下限钳位到 1ms 避免传入 0 触发底层非阻塞异常语义。
def response_timeout(agent: Any) -> float:
    value = agent.cfg.get("stream_idle_timeout_ms")
    return max(0.001, float(300000 if value is None else value) / 1000)


# 两级超时设计（response_timeout vs stall_timeout）：
#   - 沉默连接（连心跳都没发）：按 `response_timeout`（默认 5 分钟）直接由 socket 超时切断；
#   - 有心跳但无实质内容（SSE 注释 / ping / WebSocket ping）：不能立即当假死杀掉——例如 Claude 在隐藏思考文本
#     期间可能长达数分钟只发 ping 直到整块 thinking 签名完成，大体积工具参数有时也会在服务端缓存组装完再整块下发。
#     因此给予 `KEEPALIVE_GRACE = 4` 倍宽限（默认 20 分钟），既不误杀合法深度推理，又兜底避免上游卡死后靠代理心跳
#     无限期挂起整个会话。
# A model can be quiet for minutes while the service shows it is alive: Claude thinking with the thinking text omitted
# sends nothing but pings until the block is signed, and a long tool argument is held back until it is whole. So a
# connection with keep-alives gets several times the silent one's limit, enough for any reply, but not forever.
KEEPALIVE_GRACE = 4


def stall_timeout(agent: Any) -> float:
    """Seconds a stream may carry keep-alives without any part of the reply."""
    return response_timeout(agent) * KEEPALIVE_GRACE


# 供 `agent.py` 复用的图片魔数嗅探入口（实际实现在 `imagefiles.py`）。
image_mime = imagefiles.image_mime


def _data_url(url: str) -> tuple[str, str] | None:
    """(media type, base64 data) from a data: URL."""
    if not url.startswith("data:") or ";base64," not in url:
        return None
    head, data = url[5:].split(";base64,", 1)
    return head, data


# 从模型输出消息的 `content`（纯字符串或 Responses/Chat/Anthropic 的文本块列表）提取面向用户展示的纯文本。
# 注意此处只提取 `text` 与 `output_text`，刻意忽略 `input_text`、`thinking`、图片块等非回复文本。
def _text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    return "".join(p.get("text", "") for p in parts or [] if isinstance(p, dict) and p.get("type") in ("text", "output_text"))


# 当上游 API 因坏图片数据拒绝请求时，`strip_images()` 用此占位文本替换所有图片块，
# 使会话得以自动重试恢复，同时在账本中明确告知模型“图片为何消失”。
IMAGE_REMOVED = "[harness] an attached image was removed because the API rejected it as invalid image data]"


# =================================================================================================================
# 第 2 节：OpenAI Responses Provider（含 WebSocket 中途转向状态机）
#
# Responses API 的核心特性：
#   - 账本结构是扁平的 `input` item 列表（`message`、`reasoning`、`function_call`、`function_call_output`
#     平级排列，而非 Chat Completions 那样把 `tool_calls` 嵌套在 `assistant` 消息内）；
#   - 强制 `store=False` + `include=["reasoning.encrypted_content"]`：不在服务端留存状态，而是通过回传加密
#     推理载荷实现无状态多轮推理与客户端自由编辑 `transcript.json`；
#   - 缓存亲和：同时在请求体传 `prompt_cache_key` 并在 HTTP 头传标准 UUID 格式的 `session_id`（兼容上游及
#     部分仅依赖该 header 命中前缀缓存的后端路由）；
#   - WebSocket 中途转向（Mid-Turn Steering）：在 GPT-6+ 交互式会话中，用户在模型生成中途输入的新指令可实时
#     以 `response.steer` 注入当前响应，服务端会在当前 item 边界截断并续接一条新 response，本类把整条链
#     无缝缝合为单次调用的统一返回结果。
# =================================================================================================================
# ----------------------------------------------------------------------------------------------------------------- #
class Responses:
    """OpenAI Responses API (also the ChatGPT sign-in route). The transcript is the `input` item list."""

    name = RESPONSES
    api_base = "https://api.openai.com/v1"
    api_key_env = "OPENAI_API_KEY"
    image_part = "an input_image part"

    def user(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        return {"type": "message", "role": "user", "content": parts}

    # Responses API 原生支持在对话中途插入 `role="developer"` 消息，
    # 用来承载 harness 提示/状态行，既能与真实用户话语明确区分，又不会干扰 assistant/user 交替结构。
    def note(self, text: str) -> dict[str, Any]:
        return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}

    def add_note(self, agent: Any, text: str) -> None:
        agent.items.append(self.note(text))

    # 崩溃/重启后的孤儿 `function_call` 就地修补算法：
    #   - 背景：Responses API 要求每个 `function_call` 必须有对应 `call_id` 的 `function_call_output`，
    #     否则后续所有请求都会返回 400。若进程在工具执行中途崩溃，重启恢复时必须补齐缺失结果。
    #   - 为什么不能简单把所有缺失的 `function_call_output` 一股脑 append 到列表末尾？
    #     因为历史上可能有多个轮次的工具调用，缺失的输出必须放回所属的那一组连续调用/输出块的末尾，
    #     紧跟在已有结果之后、下一条非工具消息（如 `message` / `reasoning`）之前。
    #   - 哨兵技巧 `items + [{}]`：空字典的 `type` 为 `None`，不属于 `("function_call", "function_call_output")`，
    #     从而在遍历结束时自动触发一次 flush，把末尾残留的 `pending` 补齐，无需在循环外重复写收尾逻辑；
    #     最终用 `items[:] = out` 原地替换以保持外部对 `agent.items` 列表对象的引用不变。
    def pair_calls(self, items: list[dict[str, Any]], text: str) -> int:
        """Each output goes after the run of calls and outputs its call belongs to."""
        have = {it.get("call_id") for it in items if it.get("type") == "function_call_output"}
        out: list[dict[str, Any]] = []
        pending: list[Any] = []
        added = 0
        for it in items + [{}]:
            if pending and it.get("type") not in ("function_call", "function_call_output"):
                out += [{"type": "function_call_output", "call_id": c, "output": text} for c in pending]
                added += len(pending)
                pending = []
            if it:
                out.append(it)
            if it.get("type") == "function_call" and it.get("call_id") not in have:
                pending.append(it.get("call_id"))
        items[:] = out
        return added

    def tool_result(self, call_id: str, output: str) -> dict[str, Any]:
        return {"type": "function_call_output", "call_id": call_id, "output": output}

    # 消化单次归一化响应，产出 `(kept_items, calls, reply_text)` 三元组供 `agent.py` 落盘与调度工具：
    #   1. `reasoning`：仅在 `keep_reasoning=True` 且包含 `encrypted_content` 时保留，并白名单裁剪字段
    #      （丢弃 `status` 等仅响应侧出现的冗余属性）。在 `store=False` 模式下，没有 `encrypted_content`
    #      的 reasoning 项无法通过服务端校验，直接过滤掉可防止污染账本。
    #   2. `message` 且 `role == "user"`：**WebSocket 中途转向（`send_ws`）的特殊产物**！
    #      `send_ws` 会在续接响应出现时把已被服务端吃掉的用户转向消息原样插入 `resp["output"]`，
    #      此处必须原封不动放进 `kept`（保持时间线位置正确），且绝不能把用户的文本拼接进 `text`（模型回复）！
    #   3. 其他 `message`（assistant）：只保留核心字段，并显式透传非空 `phase`（如 GPT-5/6 用来区分
    #      `commentary` 阶段说明与 `final_answer` 最终答复的字段，丢掉会影响后续轮次行为与缓存）。
    #   4. `function_call`：保留关键字段并单独提取为 `agent.py` 统一的 `calls` 执行列表（空参数兜底 `"{}"`）。
    #   5. 其他未知 item 类型原样透传（前向兼容未来新增的内置输出项）。
    def digest(self, resp: dict[str, Any], keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        kept: list[dict[str, Any]] = []
        text = ""
        for it in resp.get("output") or []:
            t = it.get("type")
            if t == "reasoning":
                if keep_reasoning and it.get("encrypted_content"):
                    kept.append({k: it[k] for k in ("type", "id", "summary", "encrypted_content", "content") if k in it})
            elif t == "message" and it.get("role") == "user":     # steered in mid-turn: the person's words
                kept.append(it)
            elif t == "message":
                msg = {"type": "message", "role": it.get("role", "assistant"), "id": it.get("id"),
                       "content": it.get("content", [])}
                if isinstance(it.get("phase"), str) and it["phase"]:
                    msg["phase"] = it["phase"]
                kept.append(msg)
                text += _text(it.get("content"))
            elif t == "function_call":
                kept.append({k: it[k] for k in ("type", "id", "call_id", "name", "arguments") if k in it})
            else:
                kept.append(it)
        calls = [{"call_id": it.get("call_id"), "name": it.get("name"), "arguments": it.get("arguments") or "{}"}
                 for it in resp.get("output") or [] if it.get("type") == "function_call"]
        return kept, calls, text

    def open_calls(self, items: list[dict[str, Any]]) -> list[str]:
        answered = {i.get("call_id") for i in items if i.get("type") == "function_call_output"}
        return [i.get("call_id") for i in items if i.get("type") == "function_call" and i.get("call_id") not in answered]

    # 容错降级：当 API 返回图片格式错误时，原地将历史中所有 `input_image` 替换为 `IMAGE_REMOVED` 提示文本。
    def strip_images(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            content = it.get("content")
            if not isinstance(content, list):
                continue
            kept: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_image":
                    removed += 1
                    kept.append({"type": "input_text", "text": IMAGE_REMOVED})
                else:
                    kept.append(part)
            it["content"] = kept
        return removed

    # 容错降级：当 API 拒绝加密推理载荷（例如切换了组织/账号或签名损坏）时，一次性剥离全部 `reasoning` 项。
    def strip_reasoning(self, items: list[dict[str, Any]]) -> int:
        kept = [it for it in items if it.get("type") != "reasoning"]
        removed = len(items) - len(kept)
        items[:] = kept
        return removed

    # 响应后自愈钩子（由 `agent.py` 在收到 `resp["input_transformations"]` 时调用）：
    #   当用户编辑了历史前缀或切换了同协议下的不同组织账号时，上游 API 可能不会直接报错，而是在服务端静默
    #   剔除无法解密/不匹配的旧 `reasoning` 项，并在响应的 `input_transformations` 里报告哪些 ID 被移除。
    #   若不把这些“已被服务端抛弃的死项”也从本地 `agent.items` 中清掉，后续每一轮都会白白重复上传它们的
    #   大体积加密密文并反复触发服务端变换。
    #   `keep_ids` 用于保护调用方明确要求保留的 ID（如刚生成的项），避免误删。
    @staticmethod
    def prune_transformations(items: list[dict[str, Any]], entries: list[Any],
                              keep_ids: set[str] | None = None) -> int:
        """Drop reasoning items the API already removed from the request (prefix or organization mismatch)."""
        removed_ids = {
            e["id"] for e in entries
            if isinstance(e, dict) and e.get("type") == "reasoning" and e.get("action") == "removed"
            and isinstance(e.get("id"), str) and e["id"]
        }
        if keep_ids:
            removed_ids -= keep_ids
        if not removed_ids:
            return 0
        kept = [it for it in items
                if not (isinstance(it, dict) and it.get("type") == "reasoning" and it.get("id") in removed_ids)]
        dropped = len(items) - len(kept)
        if dropped:
            items[:] = kept
        return dropped

    # 【真实踩坑记录：发包时必须剥离这三类 item 的 `id` 字段！】
    # 账本 `transcript.json` 里会保留 `id`（便于 `prune_transformations` 精准定位移除项以及调试排障）；
    # 但发往服务端时（`store=False`），服务端不会按 ID 引用旧项，而部分池化/多后端上游会校验 ID 归属连接，
    # 频繁报 `"input item ID does not belong to this connection"`（实测同请求重放 6 次错 2 次，剥离 ID 后 6/6 全过）。
    # Output items go back without their IDs: with store=false nothing refers to them, and an
    # upstream that pools connections rejects an ID minted on another connection
    # ("input item ID does not belong to this connection", 2 of 6 replays of one request, 0 of 6 without IDs).
    UNSENT_ID = ("message", "reasoning", "function_call")

    # 仅在发包投影阶段过滤掉没有 `encrypted_content` 的残缺 `reasoning` 项（例如被截断或用户手写的项），
    # 避免锁死整个后续会话；磁盘上的 `transcript.json` 保持原样不删。
    @staticmethod
    def sendable(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What of the transcript can go out. With store=false a reasoning item verifies only by its encrypted content,
        so one without it (cut off, or written by hand) would fail every later request; it stays in the transcript."""
        return [it for it in items if not (isinstance(it, dict) and it.get("type") == "reasoning"
                                           and not it.get("encrypted_content"))]

    # 组装 OpenAI Responses 请求体：
    #   - `imagefiles.outgoing(agent, self.name)` 先把账本里的 `freehand-image:<sha256>` 虚拟引用展开为实际 data URL；
    #   - `sendable()` 过滤无密文推理项，再对 `UNSENT_ID` 类型剥离 `id`（浅拷贝新 dict，绝不改动 `agent.items`）；
    #   - `store=False` + `include=["reasoning.encrypted_content"]` 是无状态架构与自由编辑账本的基石；
    #   - `prompt_cache_key` 设为会话 ID，引导上游路由把同会话请求发往同一缓存分片；
    #   - `model` 经 `deployment()` 转换，支持企业网关按前缀路由到指定子账号。
    def body(self, agent: Any) -> dict[str, Any]:
        cfg = agent.cfg
        effort = cfg.get("reasoning_effort") or "medium"
        items = [{k: v for k, v in it.items() if k != "id"} if it.get("type") in self.UNSENT_ID and "id" in it else it
                 for it in self.sendable(imagefiles.outgoing(agent, self.name))]
        body: dict[str, Any] = {
            "model": deployment(cfg["model"], cfg.get("accounts")), "instructions": agent.prompt, "input": items, "tools": agent.tools,
            "parallel_tool_calls": bool(cfg.get("parallel_tool_calls", True)),
            "reasoning": {"effort": effort},
            "store": False, "include": ["reasoning.encrypted_content"],
            "stream": bool(cfg.get("stream", True)),
        }
        if cfg.get("service_tier") is not None:
            body["service_tier"] = cfg["service_tier"]
        if cfg.get("reasoning_summary"):
            body["reasoning"]["summary"] = cfg["reasoning_summary"]
        if cfg.get("prompt_cache_key", True):
            body["prompt_cache_key"] = agent.meta["session_id"]
        if cfg.get("max_output_tokens"):
            body["max_output_tokens"] = int(cfg["max_output_tokens"])
        return body

    # 执行单次 Responses 调用：优先尝试 WebSocket（若 `steerable(agent)` 为真），否则或降级后走 HTTP SSE。
    #
    # 几个关键工程细节：
    #   1. `session_id` 请求头：必须用 `uuid.UUID(...)` 规范化为标准带连字符 UUID 字符串。
    #      部分兼容路由（含上游历史 ChatGPT 后端）仅认此 HTTP header 做缓存亲和（实测 8K 前缀不带头 0/4 命中，带上后 98% 命中）。
    #   2. `agent.sending(body, "input")` 在真正发包前落盘 calltrace，确保即便传输失败也能在 trace 中还原发包。
    #   3. WebSocket 握手/建连失败的分流策略（非常精细，区分“瞬态业务/鉴权错”与“环境不支持 WS”）：
    #      - `HandshakeError` 且状态码为 401（token 过期需刷新）/ 429（限流）/ 5xx（服务端故障）：
    #        直接转抛 `HTTPStatusError` 走上层统一鉴权/退避重试，**不要误把整场会话永久降级回 HTTP**；
    #      - 其他 `HandshakeError`（如 400/403/404/426 明确拒绝 Upgrade）：调用 `agent.fallback_http()` 关闭本会话
    #        后续 WS 尝试，当场无缝落入下方 HTTP SSE 分支完成本次请求；
    #      - `ws.Closed` / `OSError` / `TimeoutError`（常见于企业代理/防火墙拦截直连 TCP 或 WS 升级）：
    #        先 `agent._check_cancel()` 排除用户主动取消，再 `agent.fallback_http()` 降级到 HTTP SSE。
    #      （注意：`send_ws` 内部建连成功后的断流或假死抛的是 `StreamInterrupted`，不会被上面的 except 吞掉，
    #       从而走普通重试而不会错误触发 HTTP 降级！）
    #   4. 即使走了 `_post`，仍要套一层 `check_json_reply`：当配置 `stream=False` 或某兼容网关无视 `stream=True`
    #      直接返回非流式 JSON 时，校验 `status` 与 `output` 类型防止残缺 JSON 蒙混过关。
    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        cfg = agent.cfg
        body = self.body(agent)
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if cfg.get("prompt_cache_key", True):
            # Session affinity. Without this header the ChatGPT sign-in route sent each call to a different cache:
            # 0 of 4 calls hit it on a 8K-token prefix; with it, 98% of the prefix was cached (2026-10-11).
            headers["session_id"] = str(uuid.UUID(agent.meta["session_id"]))
        url = str(cfg["api_base"]).rstrip("/") + "/responses"
        agent.sending(body, "input")
        if self.steerable(agent):
            ws = _wsclient()
            try:
                return self.send_ws(agent, url, headers, body)
            except ws.HandshakeError as exc:
                if exc.status in (401, 429) or exc.status >= 500:
                    raise HTTPStatusError(exc.status, exc.body, _retry_after(exc.headers)) from None
                agent.fallback_http(f"WebSocket mode refused (HTTP {exc.status}).")
            except (ws.Closed, OSError, TimeoutError) as exc:
                agent._check_cancel()
                # Corporate proxies or firewalls often block WebSocket upgrades or direct TCP; fall back to HTTP SSE.
                agent.fallback_http(f"WebSocket connection failed ({exc}).")
        agent._last_transport = "http"
        agent._response_started = False
        out = _post(agent, url, headers, body, lambda resp: read_stream(resp, agent._on_stream))
        # read_stream returns only a completed or incomplete response; a service that ignored "stream" (or a JSON
        # route) answers with one object, which must be one too.
        return check_json_reply(out, lambda d: d.get("status") in ("completed", "incomplete")
                                and isinstance(d.get("output", []), list))


    # 判定本次调用是否启用 WebSocket 中途转向模式：
    #   - 硬前置条件：配置未关闭（`False`/`"off"`）、前端支持交互输入（`agent.steerable`，非批处理/无头模式）、
    #     且本会话尚未因握手失败触发降级熔断（`agent._ws_off`）；
    #   - 显式 `True`/`"on"` 时强制开启（允许用户对着自建/兼容支持 WS 的地址启用）；
    #   - 默认 `"auto"` 时保守放行：仅对官方直连 `api.openai.com` 的 GPT-6 及以上代际模型启用。
    def steerable(self, agent: Any) -> bool:
        """Whether this call goes over the WebSocket mode, where a message typed while the model works steers the
        running response (`response.steer`) instead of waiting for the next call. Only for an interface someone types
        into, and by default only where it exists: the GPT-6 family at OpenAI itself. `mid_turn_steering`: "auto",
        true or false."""
        cfg = agent.cfg
        setting = cfg.get("mid_turn_steering", "auto")
        if setting in (False, "off") or not getattr(agent, "steerable", False) or getattr(agent, "_ws_off", False):
            return False
        if setting in (True, "on"):
            return True
        host = urllib.parse.urlparse(str(cfg.get("api_base") or "")).hostname
        slug = str(cfg.get("model") or "").split("/")[-1].lower()
        return host == "api.openai.com" and bool(re.match(r"gpt-(?:[6-9]|\d{2,})(?:[.\-]|$)", slug))

    # =============================================================================================================
    # WebSocket 单连接多响应链 + 4 态中途转向状态机（`send_ws`）
    #
    # 【核心难题】
    #   当模型正在流式输出回复时，用户在 TUI 敲入新消息。UI 线程会并发调用 `agent._steer(text)`，
    #   而当前工作线程正阻塞在 `ws.recv_json()` 读取服务端事件。如何保证：
    #     (1) 任何时刻敲入的消息都不丢、不重复进入 transcript；
    #     (2) 只有真正被服务端“吃进”续接响应的消息才从 `agent._inbox` 扣减，失败或来不及吃掉的消息安全留在
    #         `_inbox` 里留给下一轮普通调用；
    #     (3) 多段续接响应（response chain）对外表现为单次调用的统一 `result`，同时前序响应的 token 用量不漏记？
    #
    # 【4 态流转全景：`early` -> `pending` -> `accepted` -> `consumed`】
    #   所有跨线程共享状态装在 `state` 字典中，由 `lock` 严格串行化：
    #     - `current`：当前正在生成的 `response.id`（初始 `None`，收到 `response.created` 后填充）。
    #     - `open`：是否仍接受新的转向请求（初始 `True`，准备结束循环或进入 `finally` 时置 `False`）。
    #     - 状态 1 `early`（早到缓冲）：
    #         `agent._steer` 在 `ws.send_json(request)` **之前**就已经挂载！如果在服务端尚未返回第一条
    #         `response.created`（还没有 `current` ID）之前用户就发了消息，先压入 `state["early"]`；
    #         一旦收到 `response.created` 拿到 `current`，立刻在锁内把 `early` 逐条发出变成 `pending`。
    #     - 状态 2 `pending`（在途待确认）：
    #         已通过 `ws.send_json({"type": "response.steer", "previous_response_id": current, "input": text})`
    #         发给服务端，等待服务端回执：
    #           * 收到 `response.steer.accepted` -> FIFO 弹出队头移入 `state["accepted"]`；
    #           * 收到 `response.steer.failed`   -> FIFO 弹出队头直接丢弃（它从未进入 `consumed`，所以 `agent.py`
    #             不会把它从 `_inbox` 删掉，下一轮会自动作为普通用户消息重发！）。
    #     - 状态 3 `accepted`（服务端已受理，等待续接响应诞生）：
    #         服务端接受转向后，会在当前输出项边界结束旧 response（发出 `response.completed`/`incomplete`），
    #         紧接着自动开启一条新 response（发出新的 `response.created`）。
    #     - 状态 4 `consumed`（已真正注入续接响应并合入时间线）：
    #         只有当**下一条** `response.created` 到达（判定依据：`state["current"] is not None`，说明不是首条
    #         响应而是续接响应！）时，才把 `state["accepted"]` 逐条构造成 `self.user(...)` 追加到合并 `output`
    #         的准确位置，并同步记入 `consumed` 列表。函数返回后 `result["_steered"] = consumed` 告诉 `agent.py`
    #         精确从 `_inbox` 中移除这些消息，避免重复发送。
    #
    # 【循环退出不变式（为何 tool_use 后立刻 break）】
    #   每当某段响应结束（`not streaming`）或收到 `response.steer.*` 回执时，加锁检查是否可以收尾：
    #     - 如果刚刚结束的 `last` 里包含 `function_call`：OpenAI 服务端**不会**自动续接以工具调用结尾的响应
    #       （必须先由客户端执行工具并回传 `function_call_output`），因此无论 `pending`/`accepted` 里还有什么，
    #       都必须立刻 `state["open"] = False` 并 `break`，未消费的转向消息会原样留在 `_inbox` 供下轮使用；
    #     - 否则，只有当 `pending` 和 `accepted` 都清空时才退出；只要还有待确认的 steer 或已 accepted 等待
    #       续接的 `response.created`，循环就继续留在当前 WS 连接上接收下一段续接响应！
    # =============================================================================================================
    def send_ws(self, agent: Any, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        """One model call over a WebSocket, steerable while it runs. A message the person sends meanwhile goes out as
        `response.steer`; once accepted, the service ends the response at its current item and continues in a new
        one that has the message. The responses of such a chain come back as one: their output items in order, with
        each steered message as a user message where it went in (`_steered` lists them, so the agent takes them out
        of its inbox), and the last one's status and usage (the earlier ones are counted here). A response that ends
        in a tool call is not continued by the service: what was steered at it stays in the inbox for the next call."""
        ws_mod = _wsclient()
        with _SocketTracker(agent) as tracker:
            agent._last_transport = "websocket"
            # 把 `https://...` / `http://...` 映射为 `wss://...` / `ws://...`；
            # 握手阶段的连接异常（HandshakeError / OSError）会逃逸回 `send()` 触发优雅降级到 HTTP。
            ws = ws_mod.WebSocket("ws" + url[len("http"):] if url.startswith("http") else url, headers,
                                  timeout=response_timeout(agent), on_socket=tracker.track,
                                  check_cancel=getattr(agent, "_check_cancel", None))
            # 握手已成，标记 `_response_started = True`（告知上层此次调用已越过建连阶段）。
            agent._response_started = True
            # WebSocket 协议的 `response.create` 事件天然是流式且不支持 HTTP 专属的 `stream`/`background` 字段。
            request = {k: v for k, v in body.items() if k not in ("stream", "background")}
            request["type"] = "response.create"
            lock = threading.Lock()
            state: dict[str, Any] = {"current": None, "pending": [], "accepted": [], "early": [], "open": True}

            def send_steer(text: str) -> bool:        # with the lock held
                try:
                    ws.send_json({"type": "response.steer", "previous_response_id": state["current"], "input": text})
                except Exception:  # noqa: BLE001  -- not steered: it waits in the inbox for the next call
                    return False
                state["pending"].append(text)
                return True

            # 暴露给 UI/inbox 线程的并发入口：返回 True 仅表示“已接手尝试转向”，是否真正消费以 `_steered` 为准。
            def steer(text: str) -> bool:
                with lock:
                    if not state["open"]:
                        return False
                    if state["current"] is None:      # before the response has an id: sent as soon as it has one
                        state["early"].append(text)
                        return True
                    return send_steer(text)

            output: list[dict[str, Any]] = []
            consumed: list[str] = []
            items = _ResponseItems()
            last: dict[str, Any] | None = None
            streaming = True                                  # a response of the chain is under way
            agent._resp = ws
            # WebSocket 底层 `recv_json()` 会自动回 Pong 吞掉服务端 Ping 帧而不返回，
            # 因此单靠 socket timeout 无法发现“服务端光发 Ping 不吐事件”的假死，必须外挂 `_StallWatch`！
            watch = _StallWatch(tracker, stall_timeout(agent))     # recv_json answers pings without returning
            try:
                # 必须在发送 `response.create` 之前就挂好 `agent._steer`，堵住“刚发请求瞬间用户输入”的时间窗口。
                agent._steer = steer                          # before the request: a message typed at once is not lost
                ws.send_json(request)
                watch.start()
                while True:
                    try:
                        d = ws.recv_json()
                    except (ws_mod.Closed, OSError) as exc:
                        # 关键区分：一旦进入事件循环，无论是 `_StallWatch` 主动切流还是对端意外断流，
                        # 都必须统一转抛 `StreamInterrupted`（而不是裸放 `ws.Closed`/`OSError`），
                        # 防止外层 `send()` 的 `except (ws.Closed, OSError)` 误判为“代理不支持 WS”而永久关掉 WS 模式！
                        if watch.fired:       # like a silent socket: a retry here, not the fallback to HTTP
                            raise StreamInterrupted(f"the WebSocket stalled: {watch.error()}") from None
                        raise StreamInterrupted(f"the WebSocket closed before the response finished ({exc})") from None
                    # 收到任意应用层 JSON 帧，刷新防假死看门狗的最后活跃时间戳。
                    watch.data()
                    if not isinstance(d, dict):
                        continue
                    kind = str(d.get("type") or "")
                    ended = False
                    if kind == "response.steer.accepted":
                        with lock:
                            if state["pending"]:
                                state["accepted"].append(state["pending"].pop(0))
                    elif kind == "response.steer.failed":
                        with lock:
                            if state["pending"]:
                                state["pending"].pop(0)
                    else:
                        if kind == "response.created":
                            with lock:
                                if state["current"] is not None:      # a continuation: it carries what was steered in
                                    # 只有续接响应真正创建时，之前被 accepted 的转向消息才算进入上下文，
                                    # 在这里插入 user message 可精确落在“旧响应最后一条输出”与“新响应第一条输出”之间。
                                    output.extend(self.user([{"type": "input_text", "text": t}])
                                                  for t in state["accepted"])
                                    consumed.extend(state["accepted"])
                                    state["accepted"] = []
                                state["current"] = (d.get("response") or {}).get("id")
                                # 拿到 `current` ID 后，立即冲刷建连初期暂存的 `early` 消息。
                                early, state["early"] = state["early"], []
                                for text in early:
                                    send_steer(text)
                            # 每一段续接响应的 `output_index` 都从 0 重新编号，
                            # 必须重置 `_ResponseItems()` 防止不同段互相覆盖！
                            items, streaming = _ResponseItems(), True
                        agent._on_stream(kind, d)
                        if kind == "response.output_item.done" and isinstance(d.get("item"), dict):
                            items.add(d)
                        elif kind in ("response.completed", "response.incomplete"):
                            final = items.finish(d)
                            output.extend(final.get("output") or [])
                            # 多响应链计费：返回值只携带最后一段 `last` 的 usage（外层 `agent.py` 会对返回值记一次账），
                            # 所以当下一段覆盖 `last` 时，必须把前一段 `last` 先行调用 `agent.account(last)` 入账，
                            # 避免续接链中前序响应的 token 与费用被悄悄吞掉。
                            if last is not None:
                                agent.account(last)               # an earlier response of the chain
                            last, streaming = final, False
                            ended = True
                        elif kind == "response.failed":
                            err = (d.get("response") or {}).get("error") or {}
                            raise StreamFailure(err.get("code"), json.dumps({"error": err}))
                        elif kind == "error":
                            raise StreamFailure(d.get("code") or (d.get("error") or {}).get("code"), json.dumps(d))
                    if not streaming and (ended or kind.startswith("response.steer.")):
                        with lock:
                            calls = any(it.get("type") == "function_call" for it in last.get("output") or [])
                            if calls or not (state["pending"] or state["accepted"]):
                                # 在锁内同步把 `open` 关掉，保证此后不会再有并发 `steer()` 往已准备关闭的 socket 发帧。
                                state["current"], state["open"] = None, False   # what is left waits in the inbox
                                break
                            # else a steer is still to be answered, or its continuation is still to come
            finally:
                watch.stop()
                with lock:
                    state["open"] = False
                agent._steer = None
                agent._resp = None
                ws.close()
        result = dict(last or {})
        result["output"] = output
        result["_steered"] = consumed
        return result


# =================================================================================================================
# 第 3 节：可即时取消、抗心跳假死的跨传输层基础设施
#
# 本节解决 Python 同步网络库在 Agent 交互场景下的三个经典痛点：
#   1. 建连/首包前的“不可取消黑洞”：在 TCP connect、TLS 握手、等待响应头期间，urllib / httpx 尚未返回
#      response 对象，单纯 `resp.close()` 鞭长莫及。`_SocketTracker` 在底层 socket 创建瞬间就登记其句柄，
#      用户按 Ctrl+C / Esc 取消时立即 `shutdown + close` 强行唤醒阻塞系统调用。
#   2. 心跳续命导致的“永久假死”：只要上游或反代定时发 SSE 注释 `: keep-alive`、`{"type":"ping"}` 或
#      WebSocket Ping，操作系统的 `socket.settimeout()` 就会被不断重置，导致会话永不超时、永不重试。
#      `_StallWatch` 用单调时钟单独统计“距离上一次实质回复载荷过去了多久”，超时后经 `_SocketTracker`
#      强切连接并把引发的读异常转译为 `StreamStalled`。
#   3. 多传输引擎统一纳管：标准库 `urllib` 走 `_abortable_opener`，WebSocket 走 `wsclient(on_socket=...)`，
#      而 Anthropic 官方 SDK 走 `httpx2` + `httpcore`，因此通过 `_TrackedNetStream` + `_hook_httpx_sockets`
#      在连接池的 `connect_tcp` 与 `start_tls` 两处打桩，让三种传输享有完全一致的瞬时取消与防假死能力。
# =================================================================================================================

def _wsclient() -> Any:
    # 与顶部相同，支持包模式与容器内单目录脚本模式；且延迟导入以维持非 WS 路径零开销。
    try:
        from . import wsclient
    except ImportError:                  # the runtime run as a script: its own directory holds the siblings
        import wsclient  # type: ignore[no-redef]
    return wsclient


def _abort_socket(sock: Any) -> None:
    """Wake a thread blocked in connect/handshake/recv without waiting for a socket timeout."""
    _osutil.abort_socket(sock)


# `_SocketTracker`：单次在途请求的活跃 socket 登记表（上下文管理器）。
#
# 线程安全与 TOCTOU 防护：
#   - 取消线程可能与建连线程并发执行：如果用户取消刚好发生在 `connect_tcp()` 返回与 `track(sock)` 之间，
#     单纯把 socket 放进列表就会漏杀！因此 `track()` 必须**先持锁再复查** `self._aborted` 和
#     `self.agent._cancel.is_set()`，一旦发现已取消立刻原地 `_abort_socket(sock)` 并抛 `OSError("cancelled")`。
#   - `abort()` 在锁内将 `_aborted` 置 True 并复制快照 `live = list(self._socks)`，然后在**锁外**逐个调用
#     `_abort_socket(sock)`，避免释放系统句柄时长时间持锁阻塞其他线程。
#   - `__enter__` / `__exit__` 负责向 `agent` 挂载和摘除当前的 `_set_abort` 回调，保证调用结束后取消信号
#     不会误触已经归还给连接池复用的 socket。
class _SocketTracker:
    """Tracks live sockets of one in-flight call so cancel() cuts it even before response headers arrive."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self._lock = threading.Lock()
        self._socks: list[Any] = []
        self._aborted = False

    def track(self, sock: Any) -> Any:
        if sock is None:
            return sock
        with self._lock:
            if self._aborted or (hasattr(self.agent, "_cancel") and self.agent._cancel.is_set()):
                _abort_socket(sock)
                raise OSError("cancelled")
            self._socks.append(sock)
        return sock

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            live = list(self._socks)
        for sock in live:
            _abort_socket(sock)

    def __enter__(self) -> _SocketTracker:
        setter = getattr(self.agent, "_set_abort", None)
        if setter is not None:
            setter(self.abort)
        return self

    def __exit__(self, *_: Any) -> None:
        setter = getattr(self.agent, "_set_abort", None)
        if setter is not None:
            setter(None)


# 识别 SSE `data:` 行中的纯心跳事件（`ping` / `keepalive`），它们不算“实质回复数据”，不能重置 `_StallWatch`。
_KEEPALIVE_DATA = re.compile(rb'data:\s*\{\s*"type"\s*:\s*"(?:ping|keepalive)"')


# `_StallWatch`：按“实质回复内容”而非“网络字节到达”计时的流假死看门狗。
#
# 工作机制与精妙边界处理：
#   1. `_run()` 守护线程使用 `time.monotonic()`（单调时钟，免疫系统 NTP 校时回拨）计算剩余时间 `left`，
#      并调用 `self._done.wait(left)` 精准睡眠（而非粗粒度轮询）：既无 CPU 忙等，又能在 `stop()` 触发时
#      立即退出线程不留僵尸。
#   2. 到期切流前的二次加锁检查（`with self._lock: if self._done.is_set(): return; self.fired = True`）：
#      防止“请求刚好正常结束并释放连接、同一毫秒看门狗到期”的竞态——一旦 `stop()` 先置位 `_done`，
#      看门狗必须放弃切流，否则会误杀连接池里已被下一个请求复用的 socket！
#   3. 强切 socket 后的两种表象统一归因：
#      - 情况 A：读线程收到 `OSError`/`ReadError`/`IncompleteRead` 等异常 -> `__exit__` 见 `self.fired` 为真
#        且异常不是服务端已明确报出的 `StreamFailure` / `HTTPStatusError`，就将其转译为 `StreamStalled`；
#      - 情况 B：某些 HTTP/SSL 实现把被 `shutdown` 的 socket 静默读成“正常 EOF”（迭代器直接结束不抛异常）->
#        `lines()` 末尾和 Anthropic 流循环末尾都会显式调 `watch.ended()`，发现 `self.fired` 为真立即补抛
#        `StreamStalled`，防止被误当成正常结束或普通的 `StreamInterrupted`。
class _StallWatch:
    """The idle limit of a stream, counted in reply data rather than in bytes.

    The socket timeout is reset by anything that arrives, and a service (or a proxy in front of it) that has stopped
    producing a reply can go on sending keep-alives for hours: SSE comments, ping events, WebSocket pings. The call
    then neither fails nor is retried, and the session waits until the person stops it. data() is called for what
    belongs to the reply; once none has come for *limit* seconds (stall_timeout) the call's sockets are cut, and
    what the blocked read then reports becomes the timeout a silent connection would have raised."""

    def __init__(self, tracker: _SocketTracker, limit: float) -> None:
        self._tracker, self._limit = tracker, limit
        self._seen = time.monotonic()
        self._lock = threading.Lock()
        self._done = threading.Event()
        self.fired = False

    def data(self) -> None:
        self._seen = time.monotonic()

    def lines(self, lines: Any) -> Iterator[bytes]:
        """The lines of an SSE body, counting as data the `data:` lines of everything but a ping or keepalive event."""
        for raw in lines:
            # 只有真正的 `data:` 行且不是 ping/keepalive 心跳才刷新活跃时间；
            # `: keep-alive` 注释行、空行、`event:` 行都不计入有效回复数据。
            if raw.startswith(b"data:") and not _KEEPALIVE_DATA.match(raw):
                self.data()
            yield raw
        self.ended()

    def ended(self) -> None:
        """The stream ended without an error: a socket cut here can read as a clean end of the body."""
        if self.fired:
            raise self.error()

    def error(self) -> StreamStalled:
        return StreamStalled(f"only keep-alives and no reply data for {self._limit:g} s")

    def _run(self) -> None:
        while True:
            left = self._seen + self._limit - time.monotonic()
            if left > 0:
                if self._done.wait(left):
                    return
                continue
            with self._lock:                     # not after the call is over: its sockets are no longer ours to cut
                if self._done.is_set():
                    return
                self.fired = True
            self._tracker.abort()
            return

    def start(self) -> _StallWatch:
        self.data()
        threading.Thread(target=self._run, name="stream-stall-watch", daemon=True).start()
        return self

    def stop(self) -> None:
        with self._lock:
            self._done.set()

    def __enter__(self) -> _StallWatch:
        return self.start()

    def __exit__(self, _kind: Any, exc: Any, _tb: Any) -> None:
        self.stop()
        # A failure the service reported is kept; anything else after the cut is the cut itself.
        if self.fired and isinstance(exc, Exception) and not isinstance(exc, (StreamFailure, HTTPStatusError)):
            raise self.error() from None


# 构造供标准库 urllib 使用的 OpenerDirector（实现见 `auth.api_opener`）：
# 兼具三项防护：禁止 3xx 重定向、建连前检查取消状态、对 TCP 与 TLS 升级后的 socket 实时回调 `tracker.track`。
def _abortable_opener(tracker: _SocketTracker) -> urllib.request.OpenerDirector:
    return _auth.api_opener(track=tracker.track, check_cancel=getattr(tracker.agent, "_check_cancel", None))


# `_TrackedNetStream` + `_hook_httpx_sockets`：打通 Anthropic 官方 SDK（httpx2 / httpcore）的 socket 追踪。
#
# 为什么要专门拦截 `start_tls`？
#   `httpcore` 建立 HTTPS 连接分两步：先 `backend.connect_tcp()` 拿到裸 TCP `NetworkStream`，
#   再在其上调用 `stream.start_tls()` 进行 SSL 包装，返回一个持有全新 `SSLSocket` 的新 `NetworkStream`。
#   如果只在 `connect_tcp` 登记裸 socket，TLS 握手完成后读线程阻塞在新 `SSLSocket` 上，或者不同平台上
#   裸 socket 已被替换/接管；拦截 `start_tls` 并递归包裹成新的 `_TrackedNetStream`，可保证裸 socket 与
#   TLS-upgraded socket 全部登记在 `_SocketTracker` 中，确保 `cancel()` 与 `_StallWatch` 百发百中。
class _TrackedNetStream:
    """Wraps an httpcore NetworkStream so raw and TLS-upgraded sockets are registered for cancel()."""

    def __init__(self, inner: Any, track: Callable[[Any], Any]) -> None:
        self._inner = inner
        self._track = track
        # 兼容 httpcore 不同版本的内部属性名（直接 `_sock` 或标准 `get_extra_info("socket")`）。
        sock = getattr(inner, "_sock", None)
        if sock is None and hasattr(inner, "get_extra_info"):
            sock = inner.get_extra_info("socket")
        track(sock)

    def start_tls(self, *args: Any, **kwargs: Any) -> Any:
        return _TrackedNetStream(self._inner.start_tls(*args, **kwargs), self._track)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# 遍历 httpx 客户端的默认 `_transport` 以及按路由挂载的所有 `_mounts`（如 `anthropic_client` 为回环地址
# 单独挂载的无代理 transport），对其中每一个去重后的 `_network_backend` 包装 `connect_tcp`。
# 使用 `seen: set[int]` 按对象 `id` 去重，防止多个 transport 共享同一个 backend 实例时重复套娃包装。
def _hook_httpx_sockets(client: Any, tracker: _SocketTracker) -> None:
    http_client = getattr(client, "_client", None)
    if http_client is None:
        return
    transports = [getattr(http_client, "_transport", None)]
    mounts = getattr(http_client, "_mounts", None)
    if isinstance(mounts, dict):
        transports.extend(mounts.values())
    seen: set[int] = set()
    for transport in transports:
        backend = getattr(getattr(transport, "_pool", None), "_network_backend", None)
        if backend is None or id(backend) in seen or not hasattr(backend, "connect_tcp"):
            continue
        seen.add(id(backend))
        orig = backend.connect_tcp

        def connect_tcp(*args: Any, _orig: Any = orig, **kwargs: Any) -> Any:
            return _TrackedNetStream(_orig(*args, **kwargs), tracker.track)

        backend.connect_tcp = connect_tcp


# 标准库 HTTP POST 统一发送入口（供 `Responses` HTTP 模式和 `Chat` 共用）。
#
# 四个容易踩坑的协议细节：
#   1. 仅在调用方未自定义 `User-agent`（注意 urllib 内部把 header 名首字母大写规范化）时补默认 UA。
#   2. 识别流式响应的双重条件：`"event-stream" in ctype or (body.get("stream") and "json" not in ctype)`。
#      为什么要额外判断后半句？因为部分兼容后端（含上游历史 ChatGPT 路由）返回 SSE 流时经常**省略 `Content-Type` 响应头**；
#      但同时又要保留 `"json" not in ctype`，以兼容某些无视 `stream=True` 直接回 `application/json` 的网关！
#   3. 流内报 `StreamFailure` 时若 JSON 载荷中没给 `retry_after_ms`，尝试从外层 HTTP 响应头补抓 `Retry-After`。
#   4. 捕获 `urllib.error.HTTPError` 时把 3xx 明确拦截为 `_REDIRECT_ERROR`（由 `_NoRedirect` 阻止自动跟随并
#      触发 3xx `HTTPError`），杜绝把 API Key 与账本重定向发送到未配置的外部地址。
def _post(agent: Any, url: str, headers: dict[str, str], body: dict[str, Any], read_stream: Any) -> dict[str, Any]:
    """POST a JSON body; read a stream when one was asked for (the ChatGPT route sends no Content-Type), else JSON."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)
    if not req.has_header("User-agent"):
        req.add_header("User-Agent", agent.user_agent)
    try:
        with _SocketTracker(agent) as tracker:
            with _abortable_opener(tracker).open(req, timeout=response_timeout(agent)) as resp:
                agent._response_started = True
                agent._resp = resp
                try:
                    ctype = resp.headers.get("Content-Type") or ""
                    if "event-stream" in ctype or (body.get("stream") and "json" not in ctype):
                        try:
                            with _StallWatch(tracker, stall_timeout(agent)) as watch:
                                return read_stream(watch.lines(resp))
                        except StreamFailure as exc:
                            if exc.retry_after is None:
                                exc.retry_after = _retry_after(resp.headers)
                            raise
                    return json.loads(resp.read().decode("utf-8"))
                finally:
                    agent._resp = None
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            exc.close()
            raise HTTPStatusError(exc.code, _REDIRECT_ERROR) from None
        raise HTTPStatusError(exc.code, exc.read().decode("utf-8", "replace"), _retry_after(exc.headers)) from None


# =================================================================================================================
# 第 4 节：OpenAI Chat Completions Provider 与多厂商方言特判隔离层
#
# Chat Completions 表面上是“行业通用标准”，实则在推理模型时代已严重碎片化：
#   - 交错思考（Interleaved Thinking）回传要求各异（DeepSeek/Kimi 缺字段直接 400，普通服务多传字段也 400）；
#   - 思考开关/力度参数名五花八门（`reasoning.effort` / `thinking.type` / `enable_thinking` / `reasoning_effort`）；
#   - Mistral 对 `tool_call_id` 长度字符集和角色交替顺序有额外硬约束；
#   - OpenRouter 透传 Anthropic 缓存控制、带流式 `reasoning_details` 与 `cost` 计费；
#   - Gemini 在 tool_call delta 里夹带 `extra_content.google.thought_signature` 签名，丢失就会导致后续工具轮失败。
#
# 本节的设计策略是“隔离脏逻辑、保持主类干净”：把所有按 host/model 判定的厂商方言封装在下方几个纯函数中，
# 后续增减兼容厂商只需改表/分支，而无需污染 `Chat` 的通用协议主干。
# =================================================================================================================
# ----------------------------------------------------------------------------------------------------------------- #
# 已知支持/要求在多步工具调用间回传 `reasoning_content`（交错思考）的官方域名与模型名正则。
_INTERLEAVED_HOSTS = ("deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com", "bigmodel.cn", "z.ai",
                      "minimax.io", "minimax.cn", "minimaxi.com", "aliyuncs.com", "qwencloud.com")
_INTERLEAVED_RE = re.compile(
    r"^(?:deepseek-(?:reasoner|r\d|v3\.2|v[4-9]|flash)|kimi-k[2-9]|glm-(?:4\.[5-9]|[5-9])|"
    r"minimax-m[2-9]|qwen[3-9]|qwq)", re.I)
_MISTRAL_MODELS = ("mistral", "codestral", "devstral", "ministral", "pixtral")


# 统一提取目标 `(host, raw_model, slug)`：
# `slug` 剥掉提供商前缀（如 `openrouter` 的 `deepseek/deepseek-v3.2`）和账号路由后缀（如 `@team-a`），
# 确保同一底层模型无论直连还是经聚合网关调用都能命中正确的能力判定。
def _chat_target(api_base: Any, model: Any) -> tuple[str, str, str]:
    host = (urllib.parse.urlparse(str(api_base or "")).hostname or "").lower()
    raw = str(model or "").lower()
    slug = raw.rsplit("/", 1)[-1].split("@", 1)[0]
    return host, raw, slug


# 判定是否向服务端回传历史 assistant 消息中的推理字段，返回 `(send_reasoning, fill_empty_on_tool_calls)`：
#   - 为什么需要二元组而非单一布尔？
#     1. `send_reasoning`：DeepSeek / Kimi / GLM / MiniMax / Qwen 依赖多轮工具调用期间回传历史思考链，
#        OpenRouter 也会校验 `reasoning_details`（因此只要历史 items 里已出现过 `reasoning_details` 也会触发）；
#        反过来，通用 OpenAI 兼容端点（vLLM 旧版、部分企业网关）碰到非标准字段会直接 400，因此不能无脑全发。
#     2. `fill_empty`：DeepSeek、Kimi、GLM 更为严格——开启思考模式时，只要某条历史 assistant 消息带有
#        `tool_calls` 却缺少 `reasoning_content` 键（例如中途从别的模型 `/model` 切过来、或被 `strip_reasoning`
#        清掉过），API 会直接报 HTTP 400！设置 `fill_empty=True` 后，`Chat.body()` 会为这类消息补上空串
#        `reasoning_content: ""`（或复用 `reasoning` 字段）以通过服务端 schema 校验。
#   - 配置项 `send_reasoning` 支持显式 `"on"` / `"off"` 覆盖自动推断；注意显式关闭时连 `fill_empty` 一并关掉。
def _chat_sends_reasoning(setting: Any, host: str, slug: str, items: list[dict[str, Any]]) -> tuple[bool, bool]:
    """(send_reasoning, fill_empty_on_tool_calls). DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax and Qwen expect earlier
    `reasoning_content` back during tool-call turns (DeepSeek and Kimi reject a missing field with HTTP 400); OpenRouter
    verifies `reasoning_details`. Generic compatible servers often reject unknown fields on assistant messages."""
    interleaved = (any(host.endswith(h) for h in _INTERLEAVED_HOSTS)
                   or bool(_INTERLEAVED_RE.match(slug))
                   or any(isinstance(i, dict) and i.get("reasoning_details") for i in items))
    fill_empty = (any(host.endswith(h) for h in ("deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com",
                                                 "bigmodel.cn", "z.ai"))
                  or bool(re.match(r"^(?:deepseek-(?:reasoner|r\d|v[4-9])|kimi-k[2-9]|glm-)", slug)))
    if setting in (True, "on", "true", "always"):
        return True, fill_empty
    if setting in (False, "off", "false", "never"):
        return False, False
    return interleaved or "openrouter.ai" in host, fill_empty


# 将 FreeHand 统一的 `reasoning_effort`（如 `"none"` / `"off"` / `"low"` / `"medium"` / `"high"` / `"max"`）
# 翻译为目标厂商/具体小版本接受的思考控制字段（**分支顺序非常关键**，高优先级托管路由在前）：
#   1. OpenRouter：统一走嵌套对象 `{"reasoning": {"effort": ...}}`；
#   2. Mistral 托管的 DeepSeek-V4：必须排在通用 DeepSeek 分支之前，因为它吃 Mistral 的 `reasoning_effort`；
#   3. DeepSeek / Kimi / GLM / MiniMax / Qwen：细分到各代子版本——因为不少常驻思考模型（如 GLM-5.3+、
#      MiniMax-M3.1/M4、Kimi-K2.7）一旦传 `disabled` 或 `none` 就会直接 HTTP 400，必须精准规避；
#   4. 阿里云 DashScope / Qwen 使用布尔字段 `enable_thinking`（Qwen3.8+/4 起额外支持 `reasoning_effort`）；
#   5. Mistral / Groq / Google Gemini / OpenAI o-series / GPT-5+ / Grok 走标准 `reasoning_effort`；
#      注意 Gemini 官方端点不接受 `none`/`off`，关闭时返回 `{}` 省略该字段。
#   6. 最终 `Chat.body()` 会再 `body.update(cfg.get("request_extra") or {})`，让用户自定义参数永远拥有最高覆盖权。
def _chat_effort(effort: Any, host: str, slug: str) -> dict[str, Any]:
    """Use the provider's field names without changing effort levels. `request_extra` overrides these fields."""
    if not effort:
        return {}
    eff = str(effort)
    off = eff in ("none", "off")
    if "openrouter.ai" in host:
        return {"reasoning": {"effort": "none" if off else eff}}
    if host.endswith(".mistral.ai") and slug.startswith("deepseek-v4"):
        # Hosted DeepSeek takes Mistral's effort field, not the native DeepSeek thinking toggle.
        return {"reasoning_effort": "none" if off else eff}
    if host.endswith("deepseek.com") or slug.startswith(("deepseek-reasoner", "deepseek-v3.2", "deepseek-v4")):
        if off:
            return {"thinking": {"type": "disabled"}}
        out: dict[str, Any] = {"thinking": {"type": "enabled"}}
        if slug.startswith(("deepseek-v4", "deepseek-flash")):
            out["reasoning_effort"] = eff
        return out
    if host.endswith(("moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com")) or slug.startswith(("kimi-k2", "kimi-k3")):
        if slug.startswith("kimi-k3"):
            return {} if off else {"reasoning_effort": eff}
        if slug.startswith("kimi-k2.7"):
            return {"thinking": {"type": "enabled"}}
        if slug.startswith(("kimi-k2.5", "kimi-k2.6")):
            return {"thinking": {"type": "disabled" if off else "enabled"}}
        return {}
    if host.endswith(("bigmodel.cn", "z.ai")) or slug.startswith(("glm-4.5", "glm-4.6", "glm-4.7", "glm-5")):
        if re.match(r"glm-(?:5\.[3-9]|[6-9])", slug):     # GLM-5.3 and later always think; disabled -> error
            return {"thinking": {"type": "enabled"}} if off else {"thinking": {"type": "enabled"},
                                                                  "reasoning_effort": eff}
        if slug.startswith("glm-5.2") and not off:
            return {"thinking": {"type": "enabled"}, "reasoning_effort": eff}
        return {"thinking": {"type": "disabled" if off else "enabled"}}
    if slug == "minimax-m4" and host in ("api.minimax.io", "api.minimax.cn", "api.minimaxi.com"):
        # M4 always reasons adaptively; off/none are not valid effort values.
        return {"reasoning_effort": eff} if eff in ("low", "medium", "high", "xhigh", "max") else {}
    if host.endswith(("minimax.io", "minimax.cn", "minimaxi.com")) or slug.startswith(("minimax-m2", "minimax-m3")):
        if slug.startswith("minimax-m3.1"):                # always thinks, low to max; disabled/none -> 400
            return {} if off else {"reasoning_effort": eff}
        if slug.startswith("minimax-m3"):
            return {"thinking": {"type": "disabled" if off else "adaptive"}}
        return {}                                              # MiniMax-M2.x always thinks
    if host.endswith(("aliyuncs.com", "qwencloud.com")):
        if off:
            return {"enable_thinking": False}
        qwen_out: dict[str, Any] = {"enable_thinking": True}
        if slug.startswith(("qwen3.8", "qwen4")):
            qwen_out["reasoning_effort"] = eff
        return qwen_out
    if host.endswith("mistral.ai") or slug.startswith(("mistral-large-4", "mistral-medium-26", "mistral-medium-3")):
        if slug.startswith("mistral-large-4"):
            return {} if off else {"reasoning_effort": eff}
        if slug.startswith(("mistral-medium-26", "mistral-medium-3")):
            return {"reasoning_effort": "none" if off else eff}
        return {}
    if host.endswith("groq.com") and slug.startswith(("gpt-oss", "qwen3")):
        if off:
            return {"reasoning_effort": "none"} if slug.startswith("qwen3") else {}
        return {"reasoning_effort": eff}
    if ("generativelanguage.googleapis.com" in host or slug.startswith(("gemini-2.5", "gemini-3", "gemini-4",
                                                                         "o1", "o3", "o4", "gpt-5", "gpt-6",
                                                                         "grok-3-mini", "grok-4", "qwen3", "qwen4"))):
        if off and "generativelanguage.googleapis.com" in host:
            return {}
        return {"reasoning_effort": eff}
    return {}


# Mistral API 硬性规定：`tool_calls[].id` 与 `tool.tool_call_id` 必须是**恰好 9 位纯字母数字**（`[a-zA-Z0-9]{9}`），
# 而从其他模型切换过来的 call_id 往往带下划线或长达几十字符（如 `call_abc...` / `toolu_...`）。
# 本函数仅在本次发包作用域内通过 `mapping` 字典做确定性双射重写：
#   - 优先保留原 ID 的字母数字字符并截断/用 SHA-256 补齐至 9 位；
#   - 若与同一请求中已分配的 9 位 ID 碰撞，则反复加 `"x"` 做 SHA-256 链式探测直至无碰撞；
#   - 磁盘账本仍保留原始 ID，避免跨协议切回时破坏历史记录。
def _mistral_id(raw: Any, mapping: dict[str, str]) -> str:
    s = str(raw or "")
    if s in mapping:
        return mapping[s]
    clean = "".join(ch for ch in s if ch.isalnum())
    digest = hashlib.sha256(s.encode("utf-8")).hexdigest()
    cand = (clean[:9] if len(clean) >= 9 else (clean + digest)[:9]) or "call00001"
    used = set(mapping.values())
    while cand in used:
        cand = hashlib.sha256((cand + "x").encode("utf-8")).hexdigest()[:9]
    mapping[s] = cand
    return cand


# 流式聚合带 `index` 的字典数组（目前主要用于 OpenRouter 的 `delta.reasoning_details`）：
# 若到来的分片与 `acc[idx]` 索引相同且 `type` 一致，则把增量文本字段（`text`/`summary`/`data`/`signature`）
# 拼接到原字段末尾，其他非空元数据直接更新；否则视为新块追加到 `acc`。
def _merge_stream_list(acc: list[dict[str, Any]], incoming: Any) -> None:
    """Accumulate streamed indexed dicts (such as OpenRouter `reasoning_details`)."""
    if not isinstance(incoming, list):
        return
    for item in incoming:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(acc) and acc[idx].get("type") == item.get("type"):
            cur = acc[idx]
            for k, v in item.items():
                if k in ("text", "summary", "data", "signature") and isinstance(v, str):
                    cur[k] = str(cur.get(k) or "") + v
                elif v is not None:
                    cur[k] = v
        else:
            acc.append(dict(item))


# 当通过 OpenRouter Chat Completions 调用 `anthropic/*` / `claude-*` 模型时，
# OpenRouter 支持把消息内容块上的 `cache_control: {"type": "ephemeral"}` 透传给底层 Anthropic。
# 这里仅在副本上给第 0 条（稳定不变的 `system` 提示词）和最后一条消息的末尾内容块打上缓存断点：
# 若 `content` 是纯字符串，则先升格为单元素 `[{"type": "text", ...}]` 数组才能挂载 `cache_control`。
def _chat_mark_anthropic_cache(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenRouter forwards Anthropic `cache_control` breakpoints on `anthropic/*` models."""
    out = [dict(m) for m in messages]
    targets = [0] + ([len(out) - 1] if len(out) > 1 else [])
    for idx in targets:
        c = out[idx].get("content")
        if isinstance(c, str) and c:
            out[idx] = {**out[idx], "content": [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]}
        elif isinstance(c, list) and c and isinstance(c[-1], dict) and "cache_control" not in c[-1]:
            blocks = list(c)
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
            out[idx] = {**out[idx], "content": blocks}
    return out


class Chat:
    """OpenAI-compatible Chat Completions (OpenRouter, Gemini, DeepSeek, Kimi, Qwen, vLLM, Ollama, ...). The transcript
    is the `messages` list without the system message, which comes from prompt.md."""

    name = CHAT
    # 刻意不设默认 `api_base`：避免未配置地址时误向 OpenAI 发包（配合 `key_env()` 防止误带 `OPENAI_API_KEY`）。
    api_base = ""                 # no default: set api_base for the service you use
    api_key_env = "OPENAI_API_KEY"
    image_part = "an image_url part"

    # 纯文本用户消息折叠为普通字符串（而非 `[{"type": "text", ...}]` 数组），以最大限度兼容只认字符串 content 的
    # 轻量级本地模型服务（Ollama / 早期 vLLM 等）；只有真正包含图片时才展开为多模态 part 列表。
    def user(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        if all(p.get("type") == "input_text" for p in parts):
            return {"role": "user", "content": "".join(p.get("text", "") for p in parts)}
        content = []
        for p in parts:
            if p.get("type") == "input_image":
                content.append({"type": "image_url", "image_url": {"url": p.get("image_url")}})
            else:
                content.append({"type": "text", "text": p.get("text", "")})
        return {"role": "user", "content": content}

    # 绝大多数 Chat Completions 后端拒绝在对话中途出现第二条 `role="system"`，因此 harness 提示统一记作 `user`。
    def note(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def add_note(self, agent: Any, text: str) -> None:
        agent.items.append(self.note(text))

    def tool_result(self, call_id: str, output: str) -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": call_id, "content": output}

    # 崩溃恢复配对算法：Chat Completions 要求每个带 `tool_calls` 的 `assistant` 消息后面必须紧跟对应数量的
    # `role="tool"` 消息。这里用 `while` 手动推进游标 `i += 1 + len(new)`，跳过刚切片插入的补齐消息。
    def pair_calls(self, items: list[dict[str, Any]], text: str) -> int:
        """Missing tool messages go right after their assistant message, which must be followed by tool messages."""
        missing = set(self.open_calls(items))
        added = 0
        i = 0
        while i < len(items):
            ids = [c.get("id") for c in items[i].get("tool_calls") or []] if items[i].get("role") == "assistant" else []
            new = [{"role": "tool", "tool_call_id": c, "content": text} for c in ids if c in missing]
            items[i + 1:i + 1] = new
            added += len(new)
            i += 1 + len(new)
        return added

    def digest(self, resp: dict[str, Any], keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        msg = dict(resp.get("output") or {"role": "assistant", "content": ""})
        if not keep_reasoning:
            for k in ("reasoning_content", "reasoning", "reasoning_details"):
                msg.pop(k, None)
        calls = [{"call_id": c.get("id"), "name": (c.get("function") or {}).get("name"),
                  "arguments": (c.get("function") or {}).get("arguments") or "{}"} for c in msg.get("tool_calls") or []]
        return [msg], calls, _text(msg.get("content"))

    def open_calls(self, items: list[dict[str, Any]]) -> list[str]:
        answered = {i.get("tool_call_id") for i in items if i.get("role") == "tool"}
        return [c.get("id") for i in items if i.get("role") == "assistant" for c in i.get("tool_calls") or []
                if c.get("id") not in answered]

    # 兼容清理三种协议形态的图片块（`image_url` / `input_image` / `image`），因为模型手改账本时可能混入别家格式。
    def strip_images(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            if isinstance(it.get("content"), list):
                new = []
                for part in it["content"]:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                        removed += 1
                        new.append({"type": "text", "text": IMAGE_REMOVED})
                    else:
                        new.append(part)
                it["content"] = new
        return removed

    def strip_reasoning(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            for key in ("reasoning_content", "reasoning", "reasoning_details"):
                if key in it:
                    del it[key]
                    removed += 1
        return removed

    def tools(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["parameters"]}} for t in specs]

    # 发包前的内容块自愈清洗（绝不改写磁盘 `transcript.json`，仅投影为合法的线上发包格式）：
    #   为什么需要如此细致的修复？因为 FreeHand 允许模型直接编辑 `transcript.json`（比如粘贴截图或删改历史），
    #   实战中模型常犯三类手写错误：
    #     1. 写了 Responses 的 `input_text`/`output_text` 或 `input_image`，或 Anthropic 的 `image.source`；
    #     2. 把整个 `{"type": "image_url", "image_url": {"url": ...}}` 嵌套贴进了自己的 `image_url` 字段里
    #        （所以用 `while isinstance(raw, dict):` 剥洋葱直到掏出真正的字符串 URL，同时保留 `detail`）；
    #     3. 写了缺 URL 或损坏的图片块——若直接发给 API 会引发整个会话每轮都 400 卡死，因此降级为可读的文本占位提示，
    #        并全程小心保留原有 `cache_control` 属性，避免破坏缓存控制结构。
    @staticmethod
    def normalize_parts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Repair known content-part wrappers on send; the editable transcript keeps the original attachments
        and block names."""
        def part(block: Any) -> Any:
            if not isinstance(block, dict):
                return block
            kind = block.get("type")
            cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}
            if kind in ("input_text", "output_text") and isinstance(block.get("text"), str):
                return {"type": "text", "text": block["text"], **cache}
            if kind not in ("image_url", "input_image", "image"):
                return block
            raw = block.get("image_url")
            if (kind == "image_url" and isinstance(raw, dict)
                    and isinstance(raw.get("url"), str) and raw["url"]):
                return block
            detail = block.get("detail")
            if kind == "image":
                source = block.get("source")
                raw = None
                if Anthropic.valid_image_source(source):
                    raw = (source["url"] if source["type"] == "url" else
                           f"data:{source['media_type']};base64,{source['data']}")
            # Models sometimes paste an entire image block into its own image_url field.
            while isinstance(raw, dict):
                detail = raw.get("detail", detail)
                if isinstance(raw.get("url"), str) and raw["url"]:
                    raw = raw["url"]
                    break
                raw = raw.get("image_url")
            if isinstance(raw, str) and raw:
                url = {"url": raw}
                if detail in ("auto", "low", "high"):
                    url["detail"] = detail
                return {"type": "image_url", "image_url": url, **cache}
            return {"type": "text", "text": "[harness] image not sent: missing or invalid image URL or source.",
                    **cache}

        return [{**m, "content": [part(b) for b in m["content"]]} if isinstance(m.get("content"), list) else m
                for m in items]

    # 组装 Chat Completions 请求体：串联图片展开 -> 内容块修复 -> 厂商方言适配 -> 参数覆盖。
    def body(self, agent: Any) -> dict[str, Any]:
        cfg = agent.cfg
        host, raw, slug = _chat_target(cfg.get("api_base"), cfg.get("model"))
        send_reasoning, fill_empty = _chat_sends_reasoning(cfg.get("send_reasoning", "auto"), host, slug, agent.items)
        mistral = host.endswith("mistral.ai") or slug.startswith(_MISTRAL_MODELS)
        id_map: dict[str, str] = {}
        # Chat 协议下 `transcript.json` 不存系统提示词，每次发包现场把最新的 `agent.prompt`（来自 prompt.md）置顶。
        messages: list[dict[str, Any]] = [{"role": "system", "content": agent.prompt}]
        for it in self.normalize_parts(imagefiles.outgoing(agent, self.name)):
            role = it.get("role")
            if role == "assistant":
                m = dict(it) if send_reasoning else {
                    k: v for k, v in it.items() if k not in ("reasoning_content", "reasoning", "reasoning_details")}
                has_reasoning = bool(m.get("reasoning_content") or m.get("reasoning") or m.get("reasoning_details"))
                # 剔除完全空壳的 assistant 消息（比如被截断或剥离推理后既无文本也无工具调用），否则多数 API 报 400。
                if not m.get("content") and not m.get("tool_calls") and not (send_reasoning and has_reasoning):
                    continue                # nothing to send (a cut-off reply); most APIs reject it
                if m.get("content") is None:
                    m["content"] = ""       # several OpenAI-compatible gateways reject null assistant content
                # DeepSeek/Kimi/GLM 交错思考护栏：工具调用轮缺少 `reasoning_content` 键必报 400，补串兜底。
                if send_reasoning and fill_empty and m.get("tool_calls") and "reasoning_content" not in m:
                    m["reasoning_content"] = str(m.get("reasoning") or "")
                if mistral and m.get("tool_calls"):
                    m["tool_calls"] = [{**tc, "id": _mistral_id(tc.get("id"), id_map)} for tc in m["tool_calls"]]
                messages.append(m)
            elif role == "tool" and mistral:
                messages.append({**it, "tool_call_id": _mistral_id(it.get("tool_call_id"), id_map)})
            else:
                # Mistral 角色状态机特判：禁止 `role="tool"` 之后直接跟 `role="user"`（如 harness note 或用户插话），
                # 必须插入一条极简桥接 `assistant` 消息，满足 `assistant(tool_calls) -> tool -> assistant -> user`。
                if mistral and role == "user" and messages and messages[-1].get("role") == "tool":
                    messages.append({"role": "assistant", "content": "Done."})
                # A tool result the model wrote as content parts is refused by a gateway that wants a
                # string there; the transcript keeps what the model wrote.
                messages.append({**it, "content": _plain(it.get("content"))} if role == "tool" else it)
        if "openrouter.ai" in host and ("anthropic/" in raw or slug.startswith("claude-")):
            messages = _chat_mark_anthropic_cache(messages)
        stream = bool(cfg.get("stream", True))
        body: dict[str, Any] = {"model": deployment(cfg["model"], cfg.get("accounts")), "messages": messages,
                                "tools": self.tools(agent.tools), "stream": stream}
        # 默认请求流式末尾附带 token usage；若本会话已探测到后端拒绝 `stream_options`（`_no_stream_options`），则跳过。
        if stream and not getattr(agent, "_no_stream_options", False):
            body["stream_options"] = {"include_usage": True}
        if cfg.get("max_output_tokens"):
            # OpenAI 新一代推理/GPT-5+ 模型废弃了 `max_tokens`，强制要求使用 `max_completion_tokens`。
            key = "max_completion_tokens" if slug.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")) else "max_tokens"
            body[key] = int(cfg["max_output_tokens"])
        body.update(_chat_effort(cfg.get("reasoning_effort"), host, slug))
        body.update(cfg.get("request_extra") or {})            # explicit user fields always win
        return body

    # 执行单次 Chat Completions 调用：
    #   - OpenRouter 通过 `x-session-id` 请求头维持同会话路由与缓存亲和；
    #   - `stream_options` 400 自动熔断重试：许多老旧或自建兼容服务不认识 `stream_options`，收到 400 且错误体
    #     提到 `"stream_options"` 时，立刻在 `agent` 上置 `_no_stream_options = True`、重拼 body 并当场重试一次，
    #     无需用户手动改配置，本会话后续请求也不再踩坑；
    #   - 如果返回的是 `read_stream` 已归一化的 dict（含 `"output"` 和 `"usage"`），直接返回；
    #     否则（非流式请求或网关忽略 `stream=True` 直接回整包 JSON）先过 `check_json_reply` 校验 `choices[0].message`
    #     和 `finish_reason` 均存在，再用 `from_json` 归一化。
    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        if not agent.cfg.get("api_base"):
            raise HTTPStatusError(400, json.dumps({"error": {"message": "openai-chat needs api_base, e.g. "
                                                             "https://openrouter.ai/api/v1"}}))
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if "openrouter.ai" in (urllib.parse.urlparse(str(agent.cfg["api_base"])).hostname or "").lower():
            headers["x-session-id"] = str(uuid.UUID(agent.meta["session_id"]))
        url = str(agent.cfg["api_base"]).rstrip("/") + "/chat/completions"
        body = self.body(agent)
        agent.sending(body, "messages")
        try:
            out = _post(agent, url, headers, body, lambda resp: self.read_stream(resp, agent))
        except HTTPStatusError as exc:
            if exc.status == 400 and "stream_options" in exc.body and body.get("stream_options"):
                agent._no_stream_options = True
                body = self.body(agent)
                agent.sending(body, "messages")
                out = _post(agent, url, headers, body, lambda resp: self.read_stream(resp, agent))
            else:
                raise
        if isinstance(out, dict) and "output" in out and "usage" in out:   # assembled by read_stream
            return out
        # A service that ignored "stream" answers with one JSON response, which must be a finished one.
        return self.from_json(check_json_reply(out, lambda d: bool(d.get("choices")) and isinstance(
            (d["choices"][0] or {}).get("message"), dict) and (d["choices"][0] or {}).get("finish_reason") is not None))

    # 将非流式 Chat Completions JSON 响应转换为内核统一归一化格式（注意安全拦截 `refusal` / `content_filter`
    # 与长度截断 `finish_reason == "length"` 分别映射到 `refusal` 与 `status="incomplete"`）。
    def from_json(self, data: dict[str, Any]) -> dict[str, Any]:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            out["tool_calls"] = msg["tool_calls"]
        if msg.get("reasoning_content") or msg.get("reasoning"):
            out["reasoning_content"] = msg.get("reasoning_content") or msg.get("reasoning")
        if msg.get("reasoning_details"):
            out["reasoning_details"] = msg["reasoning_details"]
        return {"output": out, "usage": self.usage(data.get("usage") or {}), "model": data.get("model"),
                "status": "incomplete" if choice.get("finish_reason") == "length" else "completed",
                "refusal": {"type": "refusal"} if msg.get("refusal") or choice.get("finish_reason") == "content_filter"
                else None,
                "incomplete_details": {"reason": "length"} if choice.get("finish_reason") == "length" else None}

    # 将各家 Chat Completions 用量字段统一折算成 Responses 形状：
    #   - 缓存命中同时兼容 OpenAI `prompt_tokens_details.cached_tokens` 与 DeepSeek `prompt_cache_hit_tokens`；
    #   - 若网关（如 OpenRouter）直接返回实际账单美元数 `usage.cost`，透传为 `cost_usd` 供精确计费展示。
    @staticmethod
    def usage(u: dict[str, Any]) -> dict[str, Any]:
        details = u.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
        written = int(details.get("cache_write_tokens") or 0)
        out: dict[str, Any] = {
            "input_tokens": int(u.get("prompt_tokens") or 0),
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
            "output_tokens": int(u.get("completion_tokens") or 0),
            "output_tokens_details": {"reasoning_tokens": int(
                (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)},
        }
        if isinstance(u.get("cost"), (int, float)):
            out["cost_usd"] = float(u["cost"])
        return out

    # 消费 Chat Completions SSE 增量流并还原完整 assistant 消息，同时向 `agent._on_stream` 实时广播
    # Responses 风格的统一事件名，使 TUI 渲染层无需为三种协议写三套界面逻辑。
    #
    # 关键细节：
    #   1. 流内 `chunk.get("error")`（许多兼容网关在 HTTP 200 流中途发 error chunk）立即转抛 `StreamFailure`；
    #   2. 同时兼容 `delta.reasoning_content`（DeepSeek/Kimi/GLM/Qwen）、`delta.reasoning`（OpenRouter/部分本地端）
    #      以及 `delta.reasoning_details`（OpenRouter 加密/结构化推理数组）；
    #   3. 工具调用按 `tc["index"]` 分槽拼接 `name` 和 `arguments`；更重要的是**透传并合并厂商私有扩展字段**
    #      （典型代表：Gemini 2.5/3 在 tool_call 上附带的 `extra_content.google.thought_signature`，
    #       如果丢弃，下一轮回传该 `tool_calls` 时 Gemini 会拒绝请求！）；
    #   4. 完整性判定：`not done and finish is None` 说明既没收到 `[DONE]` 也没收到任何 `finish_reason`，
    #      属于连接中途断流，抛 `StreamInterrupted` 触发重试而不污染账本；
    #   5. 对缺少 `id` 的兼容模型工具调用补生成确定性的 `call_{n}`，保证后续 `tool_call_id` 配对正常。
    def read_stream(self, lines: Any, agent: Any) -> dict[str, Any]:
        content, reasoning, model, finish = "", "", None, None
        reasoning_details: list[dict[str, Any]] = []
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        done = False
        started_reasoning = False
        refused = False
        for _event, data in iter_sse(lines):
            if data.strip() == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("error"):
                err = chunk["error"] if isinstance(chunk["error"], dict) else {"message": str(chunk["error"])}
                raise StreamFailure(err.get("code") or err.get("type"), json.dumps({"error": err}))
            model = chunk.get("model") or model
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                refused = refused or bool(delta.get("refusal"))
                if delta.get("reasoning_details"):
                    _merge_stream_list(reasoning_details, delta["reasoning_details"])
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(piece, str):
                        if not started_reasoning:
                            started_reasoning = True
                            agent._on_stream("response.reasoning_summary_part.added", {})
                        reasoning += piece
                        agent._on_stream("response.reasoning_summary_text.delta", {"delta": piece})
                if delta.get("content"):
                    content += delta["content"]
                    agent._on_stream("response.output_text.delta", {"delta": delta["content"]})
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(int(tc.get("index", len(calls))),
                                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
                    # Keep vendor tool-call fields (e.g. Gemini 2.5/3 `extra_content.google.thought_signature`).
                    for k, v in tc.items():
                        if k not in ("index", "id", "type", "function") and v is not None:
                            if isinstance(v, dict) and isinstance(slot.get(k), dict):
                                slot[k] = {**slot[k], **v}
                            else:
                                slot[k] = v
                finish = choice.get("finish_reason") or finish
        if not done and finish is None:
            raise StreamInterrupted("the stream ended before its final chunk")
        if started_reasoning:
            agent._on_stream("response.reasoning_summary_part.done", {})
        agent._on_stream("response.output_item.done", {})
        agent._on_stream("response.completed", {})
        # 纯工具调用且无文本时用空串 `""` 避免下游拒收 `null`；
        # 无工具且无文本（仅思考/空回）则保留 `None`，便于 `body()` 识别为残缺空壳并过滤。
        msg: dict[str, Any] = {"role": "assistant", "content": content or ("" if calls else None)}
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
            for n, c in enumerate(msg["tool_calls"]):
                c["id"] = c["id"] or f"call_{n}"
        if reasoning:
            msg["reasoning_content"] = reasoning
        if reasoning_details:
            msg["reasoning_details"] = reasoning_details
        return {"output": msg, "usage": self.usage(usage), "model": model,
                "status": "incomplete" if finish == "length" else "completed",
                "refusal": {"type": "refusal"} if refused or finish == "content_filter" else None,
                "incomplete_details": {"reason": "length"} if finish == "length" else None}

# =================================================================================================================
# 第 5 节：Anthropic Messages Provider（官方 SDK、多断点提示词缓存、max_tokens=0 缓存保活与多账号网关路由）
#
# Anthropic Provider 在本内核中承担着最复杂的缓存与状态一致性工程，核心设计支柱包括：
#   1. 唯一外部依赖隔离：整个 runtime 只有用到 `Anthropic` 时才延迟导入 `anthropic` / `httpx2`，
#      其余协议保持 100% Python 标准库零依赖；
#   2. 无 `block_binding` 的自适应思考（Adaptive Thinking）：assistant 回复原样保留带 `signature` 的
#      `thinking` / `redacted_thinking` 块，并在发包前用 `sendable()` 静默滤除残缺无签名块；
#   3. 双层提示词缓存体系：
#      - 顶层 `cache_control: {"type": "ephemeral"}`（自动断点）+ 最近 3 次请求末尾的显式历史断点
#        （`cache_points()`），抵御模型编辑 `transcript.json` 尾部导致的整段前缀缓存失配；
#      - 工具执行期间的 `max_tokens=0` 缓存保活（`keepalive()`）：在耗时较长的 shell 命令运行期间，
#        趁 5 分钟 TTL 过期前用零输出请求给同一前缀续命（并精确从请求发起时刻 `started` 开始倒计时）；
#   4. 统一中断与容错：通过 `_hook_httpx_sockets` 把 SDK 底层 socket 纳入 `_SocketTracker` 与 `_StallWatch`，
#      同时把逃逸出 SDK 包装的 `httpx2` 读异常、缺少 `stop_reason` 的半截消息全部归类为 `StreamInterrupted`。
# =================================================================================================================
# ----------------------------------------------------------------------------------------------------------------- #
# Claude: adaptive thinking without block_binding (thinking blocks are kept with their signatures, and an edited
# transcript keeps them as it keeps reasoning items on GPT), the model's maximum output, harness notes as
# mid-conversation system messages, and prompt-cache breakpoints where the last requests ended. A response that a
# safety classifier stops ends the turn (agent.handle_refusal); it is never retried on another model.
MAX_TOKENS = 128000                    # max_output_tokens null = the model's maximum
CACHE_BREAKPOINTS = 4                  # the API's limit per request, the top-level automatic breakpoint included
# Models that take mid-conversation system messages; the others get harness notes as user text.
SYSTEM_MESSAGES = ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-sonnet-5-5", "claude-haiku-5-5",
                   "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-mythos")


# 从带企业网关前缀的模型名中提取真实 Claude 模型名（如 `gw-claude-opus-5-5` -> `claude-opus-5-5`），
# 确保后续版本能力判定（`takes_system`、`NO_ADAPTIVE_THINKING`）不受网关命名规则干扰。
def claude_name(model: Any) -> str:
    """The Claude model name inside a gateway's (my-gateway-claude-opus-5-5 -> claude-opus-5-5)."""
    name = str(model or "")
    i = name.find("claude-")
    return name[i:] if i >= 0 else name


# 企业多账号网关（如 LiteLLM）的发包模型名映射（三大 Provider 通用）：
#   配置中写 `"accounts": {"gw-": "team-a"}` 时，仅在发包瞬间把 `gw-gpt-6-astra` 改写为
#   `gw/gpt-6-astra@team-a`，而本地 UI 显示、计价表查询、上下文窗口计算都继续使用干净的原始配置名。
def deployment(model: Any, accounts: Any) -> str:
    """The name a request carries for *model*. *accounts* (config "accounts") maps a gateway prefix to one account
    behind it; LiteLLM names that deployment <prefix without its dash>/<model>@<account>:
    {"gw-": "team-a"} sends gw-gpt-6-astra as gw/gpt-6-astra@team-a. Everything else (display, price,
    context window) keeps the configured name; a model under no listed prefix goes as it is."""
    name = str(model or "")
    for prefix, account in (accounts or {}).items() if isinstance(accounts, dict) else ():
        if prefix and account and name.startswith(prefix) and len(name) > len(prefix):
            return f"{prefix.rstrip('-')}/{name[len(prefix):]}@{account}"
    return name


# 判定目标 Claude 版本是否支持对话中途穿插 `role="system"` 消息（白名单列出的 4.8/5.x 系列 + 未来 6+ 大版本）。
def takes_system(model: str) -> bool:
    name = claude_name(model).lower()
    return name.startswith(SYSTEM_MESSAGES) or bool(
        re.match(r"^claude-(?:opus|sonnet|haiku|fable)-(?:[6-9]|\d{2,})", name)
    )


# 较老一代 Claude 模型不支持 `thinking: {"type": "adaptive"}` 且最大输出上限为 64k（而非 128k）。
NO_ADAPTIVE_THINKING = ("claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5", "claude-opus-4-1", "claude-opus-4-0",
                        "claude-sonnet-4-0", "claude-3")


# 构造 Anthropic SDK 客户端，并强制对齐标准库传输层的两项安全/网络策略：
#   1. `follow_redirects=False`：SDK 默认会自动跟随 3xx 重定向，此处关闭以防 API Key 与对话历史外泄；
#   2. 回环地址直连（`mounts` 设为 `None`）：httpx 默认挂载系统代理但**不读取 macOS 的代理例外列表**，
#      导致指向本地网关或测试桩（`127.0.0.1` / `localhost` / `::1`）的流量被错误送给公司代理进而失败；
#      在 httpx 中将 host 挂载为 `None` 即表示“绕过代理直连”（与 `NO_PROXY` 内部实现机制等价）。
def anthropic_client(api_key: str, base_url: str, max_retries: int = 0, timeout: float = 300) -> Any:
    """An SDK client. Loopback addresses (a local gateway, a test double) never go through a proxy: the SDK mounts the
    system proxy for every host, and unlike urllib it ignores the macOS proxy exception list, so 127.0.0.1 would be
    sent to the proxy. A mount of None is httpx's own "no proxy" rule (the same one NO_PROXY produces)."""
    import anthropic
    kwargs: dict[str, Any] = {"base_url": base_url, "max_retries": max_retries, "timeout": timeout}
    # The SDK normally follows redirects. Match the endpoint policy of the standard-library transport.
    mounts = {}
    if urllib.parse.urlsplit(base_url).hostname in ("127.0.0.1", "localhost", "::1"):
        mounts = {"all://127.0.0.1": None, "all://localhost": None, "all://[::1]": None}
    kwargs["http_client"] = anthropic.DefaultHttpxClient(follow_redirects=False, mounts=mounts)
    return anthropic.Anthropic(api_key=api_key, **kwargs)


class Anthropic:
    """Claude through the Messages API, using the official `anthropic` SDK. The transcript is the `messages` list
    (assistant turns are kept exactly as returned, thinking blocks and signatures included)."""

    name = ANTHROPIC
    api_base = "https://api.anthropic.com"
    api_key_env = "ANTHROPIC_API_KEY"
    image_part = "an image block"

    def user(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        content = []
        for p in parts:
            if p.get("type") == "input_image" and _data_url(str(p.get("image_url", ""))):
                media, data = _data_url(str(p["image_url"]))  # type: ignore[misc]
                content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
            else:
                content.append({"type": "text", "text": p.get("text", "")})
        return {"role": "user", "content": content}

    # harness 提示以 append-only 方式追加在工具结果之后，绝不覆写历史消息，以免破坏前缀缓存或后续 thinking 签名。
    def note(self, text: str) -> dict[str, Any]:
        # A text block after the tool results, earlier copies left in place: append-only, so later thinking stays valid.
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    # 对话中途插入系统级提示（仅在支持 `takes_system` 的模型上启用）：
    #   - 若末尾已是 `system`（纯字符串），直接换行拼接合并，避免出现连续两条 `system` 消息；
    #   - 若末尾是 `user`，则安全追加一条 `role="system"`（待下一轮 assistant 回复紧跟其后，满足位置约束）；
    #   - 其他情况（空列表、末尾是 `assistant`、或老模型不支持）一律退化为普通 `user` 文本 note。
    def add_note(self, agent: Any, text: str) -> None:
        """A mid-conversation system message where the model takes one: only after a user message (one right after a
        system message is merged into it). Anywhere else the note is user text."""
        items = agent.items
        last = items[-1] if items else {}
        system = takes_system(agent.cfg["model"])
        if system and last.get("role") == "system" and isinstance(last.get("content"), str):
            last["content"] += "\n" + text
        elif system and last.get("role") == "user":
            items.append({"role": "system", "content": text})
        else:
            items.append(self.note(text))

    # 崩溃恢复配对算法：Anthropic 要求每条含 `tool_use` 的 assistant 消息后紧跟的第一条 user 消息必须以对应的
    # `tool_result` 块开头。这里把缺失调用包装为带 `is_error: True` 的 `user` 消息紧贴插在 `i + 1` 位置；
    # 发包时 `joined_results()` 会把它与后面已有的 `tool_result` 消息合并成一条，从而保证顺序与位置始终合法。
    def pair_calls(self, items: list[dict[str, Any]], text: str) -> int:
        """Missing results go in a user message right after their assistant message. On the wire it is joined with
        the results that follow (joined_results), and the API merges it with a user message after it, so the
        tool_result blocks come first, as they must."""
        missing = set(self.open_calls(items))
        added = 0
        i = 0
        while i < len(items):
            content = items[i].get("content")
            ids = [b.get("id") for b in content if isinstance(b, dict) and b.get("type") == "tool_use"] \
                if items[i].get("role") == "assistant" and isinstance(content, list) else []
            blocks = [{"type": "tool_result", "tool_use_id": t, "content": text, "is_error": True}
                      for t in ids if t in missing]
            if blocks:
                items.insert(i + 1, {"role": "user", "content": blocks})
                added += len(blocks)
                i += 1
            i += 1
        return added

    # =============================================================================================================
    # 多断点提示词缓存算法（`cache_points`）：抵御尾部编辑导致的整段缓存失效
    #
    # 【为什么要额外打 3 个历史断点，而不能只靠顶层自动 `cache_control: {"type": "ephemeral"}`？】
    #   Anthropic 的顶层自动断点每次都把整个请求末尾缓存下来，但服务端查找命中时只向前回溯约 20 个 content
    #   block 的窗口。在 FreeHand 中，模型经常直接编辑 `transcript.json` 靠近尾部的位置（比如把几轮前的截图
    #   替换成文字摘要以节省上下文）。一旦改动点距离末尾超过 ~20 个块，上一次请求的缓存哈希就会彻底失配，
    #   导致从头到尾的整个长前缀都要按昂贵的 cache-write 单价重新写入！
    #   通过在“最近 3 次历史请求各自结束的位置”额外保留显式断点（`CACHE_BREAKPOINTS - 1 = 3`，外加顶层自动
    #   断点刚好凑满 API 允许的 4 个上限），即使尾部被编辑，请求依然能在“编辑点之前的某个历史断点”处命中
    #   已缓存前缀，只需重算编辑点之后的一小段尾巴。
    #
    # 【细节约束】
    #   1. `cacheable(m)` 严格排除不能承载 `cache_control` 的目标：
    #      - 非 `user`/`assistant`（如中途 `system` 消息）或非列表/空列表 content；
    #      - 末尾块是 `thinking` / `redacted_thinking`（API 禁止直接给 thinking 块打缓存断点）；
    #      - 末尾块是空文本或已自带 `cache_control`。
    #      若目标下标 `i` 不可打点，则逐条向前退回（`while i >= 0 and not cacheable(...)`）找最近可缓存消息。
    #   2. `used` 先统计账本中用户/模型手工写入的已有 `cache_control` 数量，从剩余配额 `CACHE_BREAKPOINTS - 1 - used`
    #      中扣除，绝不超过 API 4 断点硬限（否则整个请求报 400）。
    #   3. `min(end - 1, len(messages) - 2)`：跳过最后一条消息（`len(messages) - 1` 已有顶层自动断点覆盖），
    #      并从最近的历史位置倒序挑选，最终升序返回供 `mark_cache_points()` 注入。
    # =============================================================================================================
    @staticmethod
    def cache_points(ends: list[int], messages: list[dict[str, Any]]) -> list[int]:
        """Messages that get an explicit prompt-cache breakpoint: where each of the last three requests ended.

        The top-level automatic breakpoint caches every request whole, but a read only finds an entry written at an
        earlier breakpoint within about 20 blocks. When the transcript is edited near its end (the model swapping images
        in and out through transcript.json), the last request's entry no longer matches and the edit is usually
        further back than that, so the whole prefix would be written again at the cache-write price. A breakpoint
        where each earlier request ended leaves an entry from before the edit. Breakpoints already in the transcript
        count against the API's limit."""
        def cacheable(m: dict[str, Any]) -> bool:
            c = m.get("content")
            if m.get("role") not in ("user", "assistant") or not isinstance(c, list) or not c:
                return False
            last = c[-1]
            return (isinstance(last, dict) and last.get("type") not in ("thinking", "redacted_thinking")
                    and not (last.get("type") == "text" and not last.get("text")) and "cache_control" not in last)
        used = sum(1 for m in messages if isinstance(m.get("content"), list)
                   for b in m["content"] if isinstance(b, dict) and "cache_control" in b)
        points: list[int] = []
        for end in sorted(set(ends), reverse=True):
            if len(points) >= CACHE_BREAKPOINTS - 1 - used:
                break
            i = min(end - 1, len(messages) - 2)       # the final message has the automatic breakpoint
            while i >= 0 and not cacheable(messages[i]):
                i -= 1
            if i >= 0 and i not in points:
                points.append(i)
        return sorted(points)

    def tool_result(self, call_id: str, output: str) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]}

    # SDK `to_dict()` 会把模型响应对象中大量未设值的可选属性序列化为 `None`；
    # 落盘前剔除 `None` 键，既保持 `transcript.json` 紧凑干净，又避免回传时被严格 schema 校验拒绝。
    @staticmethod
    def clean_block(block: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in block.items() if v is not None}

    # 消化单次 Anthropic 响应，特别注意截断/拒答安全护栏：
    #   当 `stop_reason` 为 `"max_tokens"` 或 `"refusal"` 时，响应虽包含 `tool_use` 块，但其入参极可能被截断
    #   （例如补丁内容残缺、或 SDK 把残缺 JSON 补全成 `{}`）或处于策略中止态。
    #   此时仍把 `tool_use` 放进 `calls`（以便 `agent.py` 按正常流程回写配对的 `tool_result` 保持账本闭合），
    #   但给它贴上非空 `"invalid"` 原因，指示 `agent.py` **绝不执行该工具**，而是直接把错误原因返回给模型重试！
    def digest(self, resp: dict[str, Any], keep_reasoning: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        blocks = [self.clean_block(b) for b in resp.get("output") or []
                  if keep_reasoning or b.get("type") not in ("thinking", "redacted_thinking")]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        calls = []
        cut = resp.get("stop_reason") in ("max_tokens", "refusal")
        for b in blocks:
            if b.get("type") == "tool_use":
                calls.append({"call_id": b.get("id"), "name": b.get("name"), "arguments": json.dumps(b.get("input")),
                              "invalid": "the response was cut off before this call was complete; it was not run"
                              if cut else None})
        return ([{"role": "assistant", "content": blocks}] if blocks else []), calls, text

    def open_calls(self, items: list[dict[str, Any]]) -> list[str]:
        answered = {b.get("tool_use_id") for i in items if i.get("role") == "user" and isinstance(i.get("content"), list)
                    for b in i["content"] if isinstance(b, dict) and b.get("type") == "tool_result"}
        return [b.get("id") for i in items if i.get("role") == "assistant" and isinstance(i.get("content"), list)
                for b in i["content"] if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in answered]

    # 递归替换所有图片块为 `IMAGE_REMOVED`：与 Responses/Chat 不同，Anthropic 允许图片嵌套在 `tool_result.content`
    # 列表中，因此需要内嵌递归函数 `clean()` 深入 `tool_result` 内部一并清理。
    def strip_images(self, items: list[dict[str, Any]]) -> int:
        removed = 0

        def clean(content: list[Any]) -> list[Any]:
            nonlocal removed
            out = []
            for b in content:
                if isinstance(b, dict) and b.get("type") == "image":
                    removed += 1
                    out.append({"type": "text", "text": IMAGE_REMOVED})
                elif isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                    out.append({**b, "content": clean(b["content"])})
                else:
                    out.append(b)
            return out

        for it in items:
            if isinstance(it.get("content"), list):
                it["content"] = clean(it["content"])
        return removed

    def strip_reasoning(self, items: list[dict[str, Any]]) -> int:
        removed = 0
        for it in items:
            if it.get("role") == "assistant" and isinstance(it.get("content"), list):
                kept = [b for b in it["content"] if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]
                removed += len(it["content"]) - len(kept)
                it["content"] = kept
        return removed

    # 仅作用于线上发包的净化过滤（不修改磁盘 `transcript.json`）：
    #   Anthropic 服务端对以下四类残缺数据零容忍，一旦落入历史便会导致后续每轮请求永久 400：
    #     1. 缺少 `signature` 的 `thinking` 块（例如流在思考中途被截断或人工手写）；
    #     2. 缺少 `data` 的 `redacted_thinking` 块；
    #     3. 空字符串的 `text` 块；
    #     4. 过滤后内容列表变空或字符串为空的整条消息。
    @staticmethod
    def sendable(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What of the transcript can go out; the transcript itself keeps everything. The API rejects a thinking block
        without its signature (a reply cut off mid-thinking), redacted thinking without data and an empty text block,
        and a message left with no content; any of them would fail every later request of the session."""
        def ok(b: Any) -> bool:
            if not isinstance(b, dict):
                return True
            kind = b.get("type")
            if kind == "thinking":
                return bool(b.get("signature"))
            if kind == "redacted_thinking":
                return bool(b.get("data"))
            if kind == "text":
                return bool(b.get("text"))
            return True
        out = []
        for m in items:
            c = m.get("content")
            if isinstance(c, list):
                kept = [b for b in c if ok(b)]
                if not kept:
                    continue
                m = m if len(kept) == len(c) else {**m, "content": kept}
            elif not c:
                continue
            out.append(m)
        return out

    # 发包时合并连续的纯 `tool_result` 用户消息（账本里依然是一条工具结果对应一条独立消息，便于阅读与编辑）：
    #   虽然 Anthropic 官方 API 会自动合并相邻 `user` 消息，但大量 Anthropic-compatible 企业网关/云托管端点
    #   并不会自动合并——并行调用 3 个工具时，第 2、3 个 `tool_result` 若落在下一条 `user` 消息里，网关会报错
    #   “assistant 的 tool_use 在紧随其后的 user 消息中缺少对应 tool_result”，直接锁死整场会话。
    @staticmethod
    def joined_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Consecutive user messages made only of tool results go out as one; the transcript keeps one per result.
        Anthropic's API joins them itself. An Anthropic-compatible endpoint that does not finds the later results of
        parallel calls missing from the message after the calls and refuses every request of the session."""
        def results(m: dict[str, Any]) -> bool:
            c = m.get("content")
            return (m.get("role") == "user" and isinstance(c, list) and bool(c)
                    and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in c))
        out: list[dict[str, Any]] = []
        for m in messages:
            if out and results(m) and results(out[-1]):
                out[-1] = {**out[-1], "content": out[-1]["content"] + m["content"]}
            else:
                out.append(m)
        return out

    # 开启 `eager_input_streaming: True`：让长工具入参（如大型文件编辑/补丁）边生成边向客户端推流，
    # 避免服务端整块攒齐才下发造成漫长静默等待（同时也降低了触发 `_StallWatch` 的风险）。
    def tools(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Streamed requests: tool inputs (patches can be long) stream as generated; they are validated before running.
        return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"],
                 "eager_input_streaming": True} for t in specs]

    # 仅校验 `source` 结构合法性而不解码/重编码内容：保证已有合法 API 原生图片的字节与 URL 原样无损透传。
    @staticmethod
    def valid_image_source(source: Any) -> bool:
        """Check the source schema, not the payload: existing API-native images must keep their bytes and URLs."""
        if not isinstance(source, dict):
            return False
        if source.get("type") == "url":
            return isinstance(source.get("url"), str) and bool(source["url"])
        return (source.get("type") == "base64"
                and source.get("media_type") in ("image/png", "image/jpeg", "image/gif", "image/webp")
                and isinstance(source.get("data"), str) and bool(source["data"]))

    # 发包前现场物化本地图片块（同样递归支持 `tool_result.content` 内部图片，且绝不回写磁盘账本）：
    #   模型编辑 `transcript.json` 时可以写入 `{"type": "image", "path": "foo.png"}` 这样的轻量本地路径引用。
    #   发包时如果 `source` 已合法就直接放行；否则按 `workdir` 读盘、检测 MIME 并转 base64；
    #   如果文件不存在/超限/格式非法，就地降级为可读文本说明（并保留原块上的 `cache_control`），
    #   防止单个坏附件路径炸掉整轮会话。
    def materialize_images(self, items: list[dict[str, Any]], workdir: str) -> list[dict[str, Any]]:
        """Resolve local image blocks only on the wire, so a bad attachment cannot poison later turns."""
        def image(block: dict[str, Any]) -> dict[str, Any]:
            if self.valid_image_source(block.get("source")):
                return block
            cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}

            def unavailable(reason: str) -> dict[str, Any]:
                return {"type": "text", "text": "[harness] image not sent: " + reason, **cache}

            raw = block.get("path")
            if not isinstance(raw, str) or not raw:
                return unavailable("missing or invalid source and no local image path.")
            try:
                data = imagefiles.local_data(raw, Path(workdir))
                mime = image_mime(data)
            except (OSError, ValueError, RuntimeError) as exc:
                return unavailable(str(exc))
            return {"type": "image", "source": {"type": "base64", "media_type": mime,
                                               "data": base64.b64encode(data).decode("ascii")}, **cache}

        def content(blocks: list[Any]) -> list[Any]:
            out = []
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "image":
                    out.append(image(b))
                elif isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                    out.append({**b, "content": content(b["content"])})
                else:
                    out.append(b)
            return out

        return [{**m, "content": content(m["content"])} if isinstance(m.get("content"), list) else m for m in items]

    # 组装 Anthropic Messages API 请求参数（尚未注入历史 `cache_points`，以便先给 `calltrace` 记录未打点快照）：
    #   1. 消息投影流水线：`imagefiles.outgoing` -> `sendable` -> `joined_results` -> `materialize_images`；
    #   2. 对话中途 `role="system"` 合法位置动态守卫：
    #      Anthropic 规定对话中的 `system` 消息**只能位于 `assistant` 之前或整个列表的最末尾**。
    #      如果用户在一条 `system` 提示后面又追加了消息，或者模型中途切到了不支持中途 `system` 的老版本，
    #      这里在发包副本中把不合位置的 `system` 降级为 `role="user"`，磁盘账本保持原样。
    #   3. 思考参数映射：新模型支持 `thinking: {"type": "adaptive"}` + `output_config: {"effort": effort}`；
    #      但 Claude 没有 `effort="none"`，关闭思考时必须改传 `thinking: {"type": "disabled"}` 且不带 `output_config`。
    def params(self, agent: Any) -> dict[str, Any]:
        cfg = agent.cfg
        model = cfg["model"]
        old = claude_name(model).startswith(NO_ADAPTIVE_THINKING)
        max_tokens = int(cfg.get("max_output_tokens") or (64000 if old else MAX_TOKENS))
        messages = self.materialize_images(self.joined_results(self.sendable(imagefiles.outgoing(agent, self.name))),
                                           cfg.get("workdir") or "/app")
        system = takes_system(model)
        # A system message must precede an assistant message or end the list. One that does not (the person's next
        # message, or an item the model appended to its transcript, follows it), and every one on a model that takes
        # none, goes as user text on the wire; the transcript keeps it as it is.
        messages = [dict(m, role="user") if m.get("role") == "system" and not (
            system and (i + 1 == len(messages) or messages[i + 1].get("role") == "assistant")) else m
            for i, m in enumerate(messages)]
        params: dict[str, Any] = {
            "model": deployment(model, cfg.get("accounts")), "max_tokens": max_tokens, "system": agent.prompt, "messages": messages,
            "tools": self.tools(agent.tools), "cache_control": {"type": "ephemeral"},
        }
        effort = str(cfg.get("reasoning_effort") or "medium")
        if not old and effort in ("none", "off"):    # Claude has no "none" effort: thinking is turned off instead
            params["thinking"] = {"type": "disabled"}
        elif not old:
            thinking: dict[str, Any] = {"type": "adaptive"}
            if cfg.get("reasoning_summary"):
                thinking["display"] = "summarized"
            params["thinking"] = thinking
            params["output_config"] = {"effort": effort}
        if not cfg.get("parallel_tool_calls", True):
            params["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        return params

    # 执行单次 Anthropic 流式调用，串起 SDK 传输、防假死/取消、缓存断点记录与保活快照保存：
    #
    # 必须注意的 6 个生产级隐含契约：
    #   1. `agent.sending(params, "messages", points)` 在 `mark_cache_points` **之前**调用：
    #      `calltrace.py` 按每条消息内容的 SHA-256 做内容寻址去重与公共前缀统计；如果先把滑动的 `cache_control`
    #      写进 `params["messages"]`，断点每次前移都会改变旧消息哈希从而击穿 trace 去重。分开传入 `params` 与
    #      `points`，让 trace 存储干净消息体并单独记录断点下标！
    #   2. `started = time.monotonic()` 必须在发起请求瞬间（进入 `stream` 之前）打点，而不是等回复结束再打点：
    #      Anthropic 5 分钟 ephemeral cache TTL 从服务端缓存写入/读取前缀的请求开始时就开始倒计时，
    #      模型深度思考和生成输出所花的几十秒到几分钟都会消耗 TTL！若从结束时刻计时，保活请求就会晚到过期。
    #   3. 异常转译完整覆盖 SDK 泄漏缺口：
    #      - `APIStatusError` 的 3xx 统一报 `_REDIRECT_ERROR`，其余携带 body 与 `Retry-After`；
    #      - `APIConnectionError` 必须拼接 `exc.__cause__`（如 `"Connection refused"` 仅藏在 cause 里）；
    #      - **关键坑点**：一旦 `client.beta.messages.stream()` 返回了流对象，后续迭代读取过程中发生的网络中断
    #        不会被 SDK 包装成 `APIConnectionError`，而是直接裸抛 `httpx2.ReadError` / `ReadTimeout` /
    #        `RemoteProtocolError`！此处显式捕获并转译为 `StreamInterrupted`，保证上层自动重试。
    #   4. 缺 `stop_reason` 守门员（`if not data.get("stop_reason")`）：
    #      Anthropic SDK 在底流异常干净关闭（如反代因上游超时直接 FIN 断流）时不会报错，而是把已经收到的半截
    #      事件拼成一个缺少 `stop_reason` 的 `Message` 对象返回（常包含未签名的半截 thinking 块）。
    #      绝不能放行落盘，必须先查 cancel 再抛 `StreamInterrupted` 重试！
    #   5. 滑动窗口记录最近 3 次请求的消息长度：
    #      `agent.request_ends = (agent.request_ends + [len(params["messages"])])[-3:]`，
    #      供后续轮次的 `cache_points()` 在历史边界放置缓存断点。
    #   6. `agent._last_wire = copy.deepcopy(wire)`（仅当 `stop == "tool_use"` 且确实命中或写入了缓存时）：
    #      工具执行期间模型/外部可能修改 `agent.items` 或对象内部 dict；必须深拷贝当前这一版**字节级精确的 `wire`**，
    #      才能保证 `keepalive()` 发出的 `max_tokens=0` 请求与刚建立的缓存前缀完全一致，否则保活不仅命中不了，
    #      反而会花冤枉钱多写一份新缓存！
    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        try:
            import anthropic
            import httpx2
        except ImportError:
            raise HTTPStatusError(400, json.dumps({"error": {"message": "the Anthropic provider needs the anthropic "
                                                             "package: pip install anthropic"}})) from None
        if not token:
            env = key_env(agent.cfg, self)
            need = f"set {env}" if env else 'name the variable that holds the key for this address ("api_key_env")'
            raise HTTPStatusError(401, json.dumps({"error": {"type": "authentication_error", "message": need}}))
        client = anthropic_client(token, str(agent.cfg.get("api_base") or self.api_base),
                                  timeout=response_timeout(agent))
        params = self.params(agent)
        points = self.cache_points(agent.request_ends, params["messages"])
        agent.sending(params, "messages", points)  # the SDK's own serialization may differ from json.dumps(params)
        wire = {**params, "messages": mark_cache_points(params["messages"], points)} if points else params
        try:
            with _SocketTracker(agent) as tracker:
                _hook_httpx_sockets(client, tracker)
                started = time.monotonic()  # generation time counts against the cache lifetime
                with client.beta.messages.stream(**wire) as stream:
                    agent._response_started = True
                    agent._resp = stream
                    try:
                        kinds: dict[int, str] = {}
                        # The SDK drops ping events and SSE comments, so only reply events reach this loop.
                        with _StallWatch(tracker, stall_timeout(agent)) as watch:
                            for event in stream:
                                watch.data()
                                self.relay(agent, event, kinds)
                            watch.ended()
                        msg = stream.get_final_message()
                    finally:
                        agent._resp = None
        except anthropic.APIStatusError as exc:
            if 300 <= exc.status_code < 400:
                raise HTTPStatusError(exc.status_code, _REDIRECT_ERROR) from None
            body = json.dumps(exc.body) if isinstance(exc.body, (dict, list)) else str(exc.body or exc.message)
            raise HTTPStatusError(exc.status_code, body, _retry_after(getattr(exc.response, "headers", None))) from None
        except anthropic.APITimeoutError:
            agent._check_cancel()
            raise TimeoutError("the Anthropic API timed out") from None
        except anthropic.APIConnectionError as exc:
            agent._check_cancel()
            cause = f" ({exc.__cause__})" if exc.__cause__ else ""     # "Connection refused" is said only there
            raise ConnectionError(f"Anthropic API connection failed: {exc}{cause}") from None
        except Exception as exc:
            agent._check_cancel()                 # a stream closed by cancel() surfaces as some transport error
            # Once the SDK has returned the stream, its reads can fail without an APIConnectionError wrapper.
            if isinstance(exc, (httpx2.ReadError, httpx2.ReadTimeout, httpx2.RemoteProtocolError)):
                raise StreamInterrupted(f"{type(exc).__name__}: {exc}") from None
            raise
        finally:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        data = msg.to_dict()
        if not data.get("stop_reason"):
            # The SDK assembles whatever arrived: a stream cut before message_delta/message_stop (a dropped connection,
            # a proxy that closes cleanly on an upstream failure) yields a message with no stop reason, often a thinking
            # block without its signature. It is not a reply; retry rather than keep it.
            agent._check_cancel()
            raise StreamInterrupted("the stream ended before message_stop (no stop_reason)")
        agent.request_ends = (agent.request_ends + [len(params["messages"])])[-3:]
        u = self.usage(data)
        stop = data.get("stop_reason")
        agent._last_wire = None
        if stop == "tool_use" and agent.cfg.get("cache_keepalive_s") and not agent._keepalive_off:
            tokens = u["input_tokens_details"]
            agent._last_cache_tokens = tokens["cached_tokens"] + tokens["cache_write_tokens"]
            if agent._last_cache_tokens:
                # The transcript can change after the call. A different prefix would pay for a new write.
                agent._last_wire = copy.deepcopy(wire)
                agent._cache_t0 = started
        # 归一化返回：`refusal` 保持 `status="completed"` 但填充 `refusal` 字段，交由 `agent.handle_refusal()`
        # 优雅结束本轮且绝不自动切模型重试；`max_tokens`/`model_context_window_exceeded` 标记 `incomplete`。
        details = {"reason": stop, **({"stop_details": data["stop_details"]} if data.get("stop_details") else {})}
        return {"output": data.get("content") or [], "model": data.get("model"), "stop_reason": stop,
                "status": "incomplete" if stop in ("max_tokens", "model_context_window_exceeded") else "completed",
                "incomplete_details": details if stop in ("max_tokens", "refusal", "model_context_window_exceeded")
                else None,
                "refusal": (data.get("stop_details") or {"type": "refusal"}) if stop == "refusal" else None,
                "input_transformations": data.get("input_transformations"), "usage": u}

    # Anthropic 的 `usage.input_tokens` 仅包含**未命中且未写入缓存**的零头部分，必须加上
    # `cache_read_input_tokens` 和 `cache_creation_input_tokens` 才等于 Responses 语义下的“总输入 token 数”。
    @staticmethod
    def usage(data: dict[str, Any]) -> dict[str, Any]:
        u = data.get("usage") or {}
        read, written = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
        return {"input_tokens": int(u.get("input_tokens") or 0) + read + written,
                "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
                "output_tokens": int(u.get("output_tokens") or 0), "output_tokens_details": {"reasoning_tokens": 0}}

    # 提示词缓存后台保活（由 `agent.py` 在长时间运行工具命令的等待间隙定时调用）：
    #   发送与刚才完全一致的 `wire` 前缀，仅将 `max_tokens` 覆盖为 `0`（非流式 `create` 调用）。
    #   服务端完成前缀缓存命中并刷新 5 分钟 TTL 后立即返回 0 个输出 token，绝不会真正生成任何多余回复；
    #   超时封顶 30 秒且同样挂载 `_hook_httpx_sockets`，确保命令结束或用户取消时能立刻打断保活请求。
    def keepalive(self, agent: Any, token: str, wire: dict[str, Any], tracker: _SocketTracker) -> dict[str, Any]:
        # The zero-output Messages API is non-streaming. Never fall back to generating a reply.
        url = str(agent.cfg.get("api_base") or self.api_base)
        with anthropic_client(token, url, timeout=min(response_timeout(agent), 30)) as client:
            _hook_httpx_sockets(client, tracker)
            msg = client.beta.messages.create(**{**wire, "max_tokens": 0})
            return self.usage(msg.to_dict())

    # 事件名桥接器：将 Anthropic SDK 事件翻译为 OpenAI Responses 风格事件名喂给 `agent._on_stream`，
    # 使前端 UI 仅需一套渲染状态机；`kinds` 按 `event.index` 记录每个内容块类型以便 `content_block_stop` 时
    # 精准区分结束的是 thinking 块还是普通输出块。对于不触发 UI 回调的事件（如 `input_json_delta`、
    # `signature_delta` 等），显式调 `agent._check_cancel()` 保证生成大工具入参期间也能毫秒级响应取消。
    @staticmethod
    def relay(agent: Any, event: Any, kinds: dict[int, str]) -> None:
        """Pass streamed events on in the Responses event names the display understands."""
        t = getattr(event, "type", "")
        if t == "content_block_start":
            kinds[event.index] = event.content_block.type
            if event.content_block.type == "thinking":
                agent._on_stream("response.reasoning_summary_part.added", {})
        elif t == "content_block_delta":
            d = event.delta
            if d.type == "text_delta":
                agent._on_stream("response.output_text.delta", {"delta": d.text})
            elif d.type == "thinking_delta":
                agent._on_stream("response.reasoning_summary_text.delta", {"delta": d.thinking})
            else:
                agent._check_cancel()
        elif t == "content_block_stop":
            kind = kinds.get(event.index)
            agent._on_stream("response.reasoning_summary_part.done" if kind == "thinking"
                             else "response.output_item.done", {})
        elif t == "message_stop":
            agent._on_stream("response.completed", {})
        else:
            agent._check_cancel()


# Provider 注册表：配置项 `provider` 到对应实现类的唯一映射。
PROVIDERS = {RESPONSES: Responses, CHAT: Chat, ANTHROPIC: Anthropic}


# =================================================================================================================
# 第 6 节：星型拓扑跨协议转换中枢（`/model` 会话中途热切换）
#
# 架构设计：为什么选择“以 `Responses` 为中心节点的星型拓扑”？
#   - FreeHand 在日常运行时保持各家原生格式（零转换损耗）；只有在用户执行 `/model` 跨协议切换模型时
#     （例如从 Claude 切到 GPT 或 DeepSeek），才调用一次 `convert(items, src, dst)` 将历史账本翻译成新格式。
#   - 若对 $N$ 种协议两两直连转换，需要维护 $N(N-1)$ 套转换器；以表达能力最扁平规整的 `Responses` 作为中枢，
#     只需维护 $2(N-1) = 4$ 个单向转换函数（`to_anthropic` / `to_responses` / `responses_to_chat` /
#     `chat_to_responses`）即可覆盖全部 $3 \times 3 = 9$ 种切换组合。
#   - 两个跨协议转换的核心不变式：
#     1. 推理载荷一律丢弃：各家签名/加密推理内容强绑定原始模型，跨协议后无法解密或验签，强制剔除
#        （`agent.py` 会同步插一条提示告知新模型历史推理已省略）；
#     2. `freehand-image:` 内部图片引用原样透传：`agent.py` 调 `convert()` 前会先 `imagefiles.capture(self)`
#        把内联大图收拢为 `freehand-image:<sha256>` 引用，以下各转换器都专门放行该前缀，避免转换时展开爆内存
#        或丢失本地附件引用；只有既非内联 data URL 也非 `freehand-image:` 的外部远端图片 URL 才降级为提示文本。
# =================================================================================================================
# ---- switching APIs mid-session (/model across Responses, Anthropic Messages and Chat Completions) ----------------- #
FORMAT_NAMES = {RESPONSES: "OpenAI Responses", ANTHROPIC: "Anthropic Messages", CHAT: "Chat Completions"}
_OTHER_URL_IMAGE = "[harness] an image that was not inline data was left out when the transcript changed format"
_ANTHROPIC_TOOL_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


# 确定性重写不符合 Anthropic `^[a-zA-Z0-9_-]{1,64}$` 规范的 `tool_use` / `tool_result` ID：
# Responses API 的 call_id 有时会带 `|` 分隔符或超过 64 字符；通过一次转换共享的 `mapping` 字典保证
# 同一 `call_id` 在 `tool_use` 与 `tool_result` 两端映射成完全相同的合法 ID，并拼 12 位 SHA-256 防截断碰撞。
def _anthropic_id(raw: Any, mapping: dict[str, str]) -> str:
    """Anthropic rejects tool_use IDs outside `^[a-zA-Z0-9_-]{1,64}$` (Responses IDs may have `|` or >64 chars)."""
    s = str(raw or "")
    if s in mapping:
        return mapping[s]
    if _ANTHROPIC_TOOL_ID.match(s) and s not in mapping.values():
        mapping[s] = s
        return s
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", s)[:48].strip("_") or "call"
    cand = f"{stem}_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:12]}"[:64]
    mapping[s] = cand
    return cand


# 将字符串或三家协议的文本内容块数组统一压平为纯字符串（用于 `developer`/`system` 消息和纯文本工具输出）。
def _plain(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(str(p.get("text") or "") for p in content or []
                   if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"))


# 将 Responses / Chat 风格的内容块转换为 Anthropic content blocks（特别保留 `freehand-image:` 虚拟 URL）。
def _anthropic_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out: list[dict[str, Any]] = []
    for p in content or []:
        t = p.get("type") if isinstance(p, dict) else None
        if t in ("input_text", "output_text", "text") and p.get("text"):
            out.append({"type": "text", "text": p["text"]})
        elif t == "refusal" and p.get("refusal"):
            out.append({"type": "text", "text": p["refusal"]})
        elif t in ("input_image", "image_url"):
            raw_url = p.get("image_url")
            url = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
            if isinstance(url, str) and url.startswith(imagefiles.PREFIX):
                out.append({"type": "image", "source": {"type": "url", "url": url}})
                continue
            data = _data_url(str(url or ""))
            out.append({"type": "image", "source": {"type": "base64", "media_type": data[0], "data": data[1]}}
                       if data else {"type": "text", "text": _OTHER_URL_IMAGE})
    return out


# 星型出边 1：Responses -> Anthropic Messages。
# 细节：Responses 里 assistant 的文本 `message` 与随后的多个 `function_call` 是平级拆开的 item；
# `push()` 会把连续的 `assistant` 块自动合并到同一条 Anthropic assistant 消息中，符合 Anthropic 的单轮结构。
# （而 `user` 的多条 `tool_result` 保持独立消息，发包时再由 `Anthropic.joined_results()` 合并。）
def to_anthropic(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Responses transcript as Messages API messages. Encrypted reasoning only works for the model that wrote it,
    so it is left out; calls and their outputs become tool_use / tool_result blocks with valid IDs."""
    out: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if role == "assistant" and out and out[-1]["role"] == "assistant":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for it in items:
        t, role = it.get("type"), it.get("role")
        if t == "function_call":
            try:
                inp = json.loads(it.get("arguments") or "{}")
            except ValueError:
                inp = {}
            push("assistant", [{"type": "tool_use", "id": _anthropic_id(it.get("call_id"), id_map),
                                "name": it.get("name"), "input": inp if isinstance(inp, dict) else {}}])
        elif t == "function_call_output":
            o = it.get("output")
            push("user", [{"type": "tool_result", "tool_use_id": _anthropic_id(it.get("call_id"), id_map),
                           "content": o if isinstance(o, str) else (_anthropic_parts(o) or "")}])
        elif t == "reasoning":
            continue
        elif role in ("developer", "system"):
            out.append({"role": "system", "content": _plain(it.get("content"))})
        elif role in ("user", "assistant"):
            push(role, _anthropic_parts(it.get("content")))
    return out


# 将 Anthropic / Chat / Responses 的内容块统一归一化为 Responses 输入块（`input_text` / `input_image`），
# 同样对 `freehand-image:` 前缀做零展开透传。
def _responses_parts(blocks: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b in blocks:
        t = b.get("type") if isinstance(b, dict) else None
        if t in ("text", "input_text", "output_text") and b.get("text"):
            out.append({"type": "input_text", "text": b["text"]})
        elif t == "image":
            src = b.get("source") or {}
            if src.get("type") == "url" and str(src.get("url")).startswith(imagefiles.PREFIX):
                out.append({"type": "input_image", "image_url": src["url"]})
                continue
            out.append({"type": "input_image", "image_url": f"data:{src.get('media_type')};base64,{src.get('data')}"}
                       if src.get("type") == "base64" else {"type": "input_text", "text": _OTHER_URL_IMAGE})
        elif t == "image_url":
            raw_url = b.get("image_url")
            url = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
            if url:
                out.append({"type": "input_image", "image_url": str(url)})
        elif t == "input_image" and b.get("image_url"):
            out.append({"type": "input_image", "image_url": str(b["image_url"])})
    return out


# 星型入边 1：Anthropic Messages -> Responses。
# 关键结构映射：
#   - `assistant` 消息内混排的 `text` 与 `tool_use` 被按原顺序拆分为平级的 `message(output_text)` 与
#     `function_call` item，`thinking`/`redacted_thinking` 自动忽略；
#   - `user` 消息内的 `tool_result` 转为 `function_call_output`（纯文本 `output`）；如果某个 `tool_result`
#     内部嵌有图片（Anthropic 独有能力），则把图片拆出并作为一条紧随其后的 `user` 图片消息跟在后面，
#     防止跨协议切换后丢失工具返回的图片信息。
def to_responses(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Messages API transcript as Responses items. Thinking blocks only verify for the model that wrote them, so
    they are left out; an image inside a tool result follows the output as a user message."""
    out: list[dict[str, Any]] = []
    for it in items:
        role, c = it.get("role"), it.get("content")
        if role == "system":
            out.append({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": _plain(c)}]})
            continue
        blocks = [{"type": "text", "text": c}] if isinstance(c, str) else [b for b in c or [] if isinstance(b, dict)]
        if role == "assistant":
            texts: list[dict[str, Any]] = []
            for b in blocks:
                if b.get("type") == "text" and b.get("text"):
                    texts.append({"type": "output_text", "text": b["text"]})
                elif b.get("type") == "tool_use":
                    if texts:
                        out.append({"type": "message", "role": "assistant", "content": texts})
                        texts = []
                    out.append({"type": "function_call", "call_id": b.get("id"), "name": b.get("name"),
                                "arguments": json.dumps(b.get("input") or {})})
            if texts:
                out.append({"type": "message", "role": "assistant", "content": texts})
        elif role == "user":
            parts: list[dict[str, Any]] = []
            for b in blocks:
                if b.get("type") == "tool_result":
                    rc = b.get("content")
                    sub = _responses_parts(rc) if isinstance(rc, list) else []
                    text = _plain(rc) if isinstance(rc, list) else str(rc or "")
                    out.append({"type": "function_call_output", "call_id": b.get("tool_use_id"), "output": text})
                    images = [p for p in sub if p["type"] == "input_image"]
                    if images:
                        out.append({"type": "message", "role": "user", "content": images})
                else:
                    parts += _responses_parts([b])
            if parts:
                out.append({"type": "message", "role": "user", "content": parts})
    return out


# 星型出边 2：Responses -> Chat Completions。
# 将连续的 `function_call` 归并进前一条 `assistant` 消息的 `tool_calls` 数组（同时合并相邻纯文本 assistant），
# `developer`/`system` 提示则通过 `chat.note()` 转为 `user` 文本（规避多数 Chat 后端拒绝中途 `system`）。
def responses_to_chat(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Responses transcript as Chat Completions messages. Encrypted reasoning is dropped."""
    out: list[dict[str, Any]] = []
    chat = Chat()
    for it in items:
        t, role = it.get("type"), it.get("role")
        if t == "reasoning":
            continue
        if t == "function_call":
            call = {"id": it.get("call_id"), "type": "function",
                    "function": {"name": it.get("name") or "", "arguments": it.get("arguments") or "{}"}}
            if out and out[-1].get("role") == "assistant":
                out[-1].setdefault("tool_calls", []).append(call)
            else:
                out.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif t == "function_call_output":
            o = it.get("output")
            out.append({"role": "tool", "tool_call_id": it.get("call_id"),
                        "content": o if isinstance(o, str) else _plain(o)})
        elif role in ("developer", "system"):
            out.append(chat.note(_plain(it.get("content"))))
        elif role == "user":
            c = it.get("content")
            out.append({"role": "user", "content": c} if isinstance(c, str) else chat.user(_responses_parts(c or [])))
        elif role == "assistant":
            text = _plain(it.get("content"))
            if text:
                if out and out[-1].get("role") == "assistant" and not out[-1].get("tool_calls"):
                    out[-1]["content"] = (out[-1].get("content") or "") + text
                else:
                    out.append({"role": "assistant", "content": text})
    return out


# 星型入边 2：Chat Completions -> Responses。
# 把嵌套在 `assistant.tool_calls` 里的工具调用拆成平级 `function_call`，并丢弃所有厂商私有推理字段。
def chat_to_responses(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A Chat Completions transcript as Responses items. Vendor-specific reasoning fields are left out."""
    out: list[dict[str, Any]] = []
    for it in items:
        role, c = it.get("role"), it.get("content")
        if role in ("system", "developer"):
            out.append({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": _plain(c)}]})
        elif role == "user":
            parts = [{"type": "input_text", "text": c}] if isinstance(c, str) else _responses_parts(c or [])
            if parts:
                out.append({"type": "message", "role": "user", "content": parts})
        elif role == "assistant":
            text = _plain(c)
            if text:
                out.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
            for tc in it.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out.append({"type": "function_call", "call_id": tc.get("id"), "name": fn.get("name"),
                            "arguments": fn.get("arguments") or "{}"})
        elif role == "tool":
            out.append({"type": "function_call_output", "call_id": it.get("tool_call_id"),
                        "output": c if isinstance(c, str) else _plain(c)})
    return out


# 跨协议转换统一入口：同协议直接零拷贝原样返回；跨协议一律经由 `Responses` 中枢做两跳组合 `from_resp(to_resp(items))`。
def convert(items: list[dict[str, Any]], src: str, dst: str) -> list[dict[str, Any]] | None:
    """*items* in the transcript format of *dst*, or None when *src* or *dst* is unknown."""
    if src == dst and src in PROVIDERS:
        return items
    to_resp = {RESPONSES: lambda x: x, ANTHROPIC: to_responses, CHAT: chat_to_responses}.get(src)
    from_resp = {RESPONSES: lambda x: x, ANTHROPIC: to_anthropic, CHAT: responses_to_chat}.get(dst)
    return from_resp(to_resp(items)) if to_resp and from_resp else None

def get(name: str | None) -> Any:
    try:
        return PROVIDERS[name or RESPONSES]()
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}") from None


# =================================================================================================================
# 第 7 节：凭据域名隔离与发包前密钥卫生校验
#
# 安全不变式：
#   1. 域名绑定防误发（`key_env`）：官方默认环境变量（`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`）**仅当请求目标
#      就是对应官方默认 `api_base` 时**才允许自动兜底使用！一旦用户把 `api_base` 改成了企业网关、代理中转、
#      OpenRouter 或本地服务，必须显式指定 `api_key_env`，严防将用户的官方高权限私钥默默发往第三方服务器。
#      （注意 `Chat.api_base == ""`，所以 Chat 协议永不隐式回退到 `OPENAI_API_KEY`。）
#   2. 防日志明文泄露（`request_key`）：如果在粘贴 API Key 时混入了换行符、控制字符或非 ASCII 字符，
#      urllib / httpx 在构造 `Authorization: Bearer ...` HTTP 头时抛出的底层异常信息常常会把整段 header 值
#      原样打印在 traceback 中，导致密钥明文泄露到终端或日志！因此在把密钥交给传输层之前，先用
#      `key.isascii() and key.isprintable()` 拦截并抛出不含密钥明文的 `_auth.NeedLogin`。
# =================================================================================================================

def key_env(cfg: dict[str, Any], provider: Any) -> str | None:
    """The variable that holds the API key of a session with this config. One the config names is used as named. The
    provider's own (OPENAI_API_KEY, ANTHROPIC_API_KEY) stands in only at the provider's own address: that key is
    that service's, and an address set for another service must name the key it is to be sent."""
    named = cfg.get("api_key_env")
    if named:
        return str(named)
    own = str(provider.api_base or "").rstrip("/")
    return provider.api_key_env if own and str(cfg.get("api_base") or own).rstrip("/") == own else None


# 凭据查找优先级：当前进程环境变量优先 -> 本地 `auth.json`（`freehand login <provider>` 保存）兜底；
# 捕获所有存储读取异常以兼容无 `$HOME` 目录的隔离任务容器环境，并 strip 首尾空白字符。
def api_key(env_name: str | None) -> str | None:
    """The key named *env_name*: from the environment, else the one saved under that name with `freehand login
    <provider>` (auth.json)."""
    if not env_name:
        return None
    value = os.environ.get(env_name)
    if not value:
        try:
            value = _auth.Store().api_keys().get(env_name)
        except Exception:  # noqa: BLE001  (a task container without a home directory has no saved keys)
            return None
    return value.strip() if value else None


# 仅对当前选中的单个密钥做发包前合法性检查（避免用户环境里其他未使用的脏变量误伤当前会话登录探测）。
def request_key(env_name: str | None) -> str | None:
    """Validate only the selected key, not unrelated settings checked while choosing a sign-in."""
    key = api_key(env_name)
    # HTTP header errors can include the entire value. Reject it before handing it to the transport.
    if key is not None and (not key or not key.isascii() or not key.isprintable()):
        raise _auth.NeedLogin(f"Invalid API key for {env_name}; check the value for unexpected characters.")
    return key

