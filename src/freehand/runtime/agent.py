#!/usr/bin/env python3
"""Freehand runtime: one ReAct loop; the model decides everything else, including what stays in its context.

A run lives in a session directory, $FREEHAND_SESSION (default /freehand). Only transcript edits are adopted at run
time:

  prompt.md         system prompt; loaded once at startup
  config.json       runtime settings; loaded once at startup (each key documented in the file)
  task.md           the task statement (first user message)
  transcript.json   the input items sent to the model, rewritten after every turn; an edited file replaces the in-memory
                    transcript before the next call (reverted, with the error shown, if the API rejects it)
  src/              this code when the runtime is copied into a container; edits are not reloaded
  log/              journal.jsonl (every call/tool/note), harness.log, outputs/ (full tool outputs), result.md

The call trace (every request as sent, every outcome, every context edit: calltrace.py) is kept outside this tree, in
calltrace.trace_dir(root), where the model does not look for the context it removed.
  .state/           meta.json (counters, hashes), transcript.last_good.json, last_error.txt

Standard library only, Python 3.9+: the runtime is copied into task containers that only have a system python3.
"""
from __future__ import annotations

# =================================================================================================================== #
# 模块导读：FreeHand 运行时核心（agent.py）
#
# 1. 模块定位与设计哲学
#    本文件是整个 FreeHand kernel 的心脏，实现了一个极简但高度健壮的单循环 ReAct 引擎：
#    - 模型仅拥有一个工具：`bash`（读写文件、跑测试、启动服务、乃至管理自身上下文全由 bash 完成）；
#    - 上下文管理权完全交给模型/用户：每轮结束后 `transcript.json` 会原样写回磁盘，模型或人类可以在运行期
#      直接编辑 `transcript.json` 来裁剪、改写或附带图片，下一次请求前运行时会自动感知并采纳变更；
#    - 仅依赖 Python 3.9+ 标准库：因为整个 `runtime/` 目录会被原样拷进只有系统 python3 的任务容器内运行。
#
# 2. 磁盘布局：会话目录（$FREEHAND_SESSION，默认 /freehand） vs 外部 trace 目录
#    会话目录内部（模型通过 bash 可见/可编辑）：
#      prompt.md                    系统提示词（仅启动时加载；含 {transcript_path}/{image_part} 占位符）
#      config.json                  运行时配置（模型、api_base、provider、预算、超时、重试策略等）
#      task.md                      无头批处理模式下的初始任务描述（第一条 user 消息）
#      transcript.json              发给模型的原生格式上下文；每轮落盘，外部编辑会在下次发包前被热加载
#      image-blobs/<sha256>         本地图片路径的内容寻址快照（由 imagefiles.py 冻结，发包时再展开为 base64）
#      src/                         容器模式下拷贝进去的运行时源码快照（改了不会热重载）
#      log/
#        journal.jsonl              人类/UI 可读的结构化事件日志（模型调用、工具调用、推理摘要、编辑审计等）
#        harness.log                带时间戳的运行时纯文本诊断日志
#        outputs/tNNN_cK.txt        每次 bash 调用的完整原始输出（含首行 `$ cmd`）；transcript 内只保留截断版
#        result.md                  无头运行结束时的最终状态与摘要
#      .state/
#        meta.json                  累计统计（turn/token/cost/hash/status 等）与挂起编辑的恢复元数据
#        transcript.last_good.json  最近一次“被 API 正式接受”的上下文底片，供坏编辑自动回滚
#        last_error.txt             未捕获崩溃时的完整 traceback
#        session.lock               POSIX flock 独占锁，防止多进程并发破坏同一会话
#    会话目录外部（calltrace.trace_dir(root)，如 ~/.freehand/trace/<id> 或 .<name>.trace）：
#      blobs.jsonl / requests.jsonl 无损、内容去重的线上发包与响应全量追踪。刻意放在会话目录外，
#                                   防止模型在删除上下文后通过 bash 去翻 trace 把删掉的历史“偷看”回来。
#
# 3. 上下游调用关系
#    上游调用方：
#      - cli.py / repl.py：交互式终端与命令行入口，创建 Agent 后通过 start() / submit() / cancel() /
#        queue_message() / switch_api() / add_user_context() 驱动会话；
#      - session.py：会话分叉/复制时构造 Agent 落盘初始 transcript 哈希与 last_good 底片；
#      - 容器内独立脚本：直接 `python3 agent.py` 走 main() -> Agent().run() 无头批处理。
#    下游依赖模块（同目录 runtime 兄弟模块）：
#      - providers.py：屏蔽 openai-responses / anthropic / openai-chat 协议差异（发包、流解析、steering、
#        keepalive、工具配对与格式互转）；
#      - auth.py：读取 ~/.freehand/auth.json 凭据、统一解析 API error_code；
#      - imagefiles.py：将本地图片路径冻结到 image-blobs/，发包前再按协议展开为 base64；
#      - calltrace.py：记录精确到字节的请求/响应/编辑 diff；
#      - progress.py：opt-in 静默进度提醒（附着在已有请求上，绝不额外发请求）；
#      - shellenv.py：按 shell_environment_policy 过滤 bash 子进程环境变量；
#      - osutil.py：跨调用点封装 POSIX 进程组 kill_tree、flock 文件锁、原子替换与 socket 强制中止。
#
# 4. 核心生命周期与五大不变式（Invariants）
#    生命周期：Agent(root) -> start() -> [run() 无头 | submit() 交互/断点重发] -> run_turn() ReAct 循环 -> finish()
#    不变式 1【底片保护】：用户或模型对 transcript.json 的编辑只有经 API 实际接受后，才更新 transcript.last_good.json；
#             在此之前 `edited_pending=True`，API 拒收即自动回滚并保留本轮新增尾巴 `_edit_tail`。
#    不变式 2【工具配对】：任何崩溃/中断残留的未闭合 tool call，在恢复或中断收尾时必须补齐合成 tool result。
#    不变式 3【并发安全】：跨进程用 session.lock + sync() 双哈希判定区分“他进程推进”与“人工编辑”；
#             跨线程取消用 _cancel_lock 消除注册与取消竞态；跨线程 steering 用 _inbox_lock 防止文本超车图片。
#    不变式 4【诚实计费】：未知模型定价或崩溃丢统计时立即标记 cost_known=False，启用 max_cost_usd 时宁停勿猜。
#    不变式 5【最小破坏自愈】：遇到坏编辑、孤立工具调用、毒化图片、失效加密推理或空回复时，优先原地修复续跑。
#
# 5. 推荐阅读顺序与魔改切入点
#    - 阅读顺序：常量与定价表 -> 错误分类与图片工具 -> Agent.__init__ 状态字段 -> 取消/Steering 并发原语
#      -> save_transcript / load_transcript_if_edited / sync / load_state（状态机精髓）
#      -> 三层重试（_send_once / _send_request / call_model）-> 计费与 bash/缓存保活 -> submit / run_turn 主循环。
#    - 常见魔改切入点：
#      * 增加新工具：扩展 tool_specs()、REQUIRED_ARGS、invalid_arguments() 及 run_turn() 中的工具分发分支；
#      * 命令安全审计/拦截：挂载 agent.pre_bash_hook / post_bash_hook；
#      * 接入自定义 UI：挂载 agent.observer 与 agent.stream_listener；
#      * 定制重试或模型定价：覆盖 config.json 的 pricing_per_token / request_max_retries / stream_max_retries。
# =================================================================================================================== #

import base64
import contextlib
import errno
import getpass
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple

# 双模式导入：既支持宿主机以包路径 `freehand.runtime.agent` 导入，也支持将整个 runtime/ 目录
# 拷贝进任务容器后直接执行 `python3 agent.py`（此时不存在父包，需把当前脚本目录压入 sys.path）。
try:                                   # imported as freehand.runtime.agent
    from . import auth as _auth
    from . import providers as _providers
    from . import progress as _progress
    from . import shellenv as _shellenv
    from . import osutil as _osutil
    from . import calltrace as _trace
    from . import imagefiles as _images
except ImportError:                    # run as a script (container mode): its own directory holds the siblings
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import auth as _auth  # noqa: E402
    import providers as _providers  # noqa: E402
    import progress as _progress  # noqa: E402
    import shellenv as _shellenv  # noqa: E402
    import osutil as _osutil  # noqa: E402
    import calltrace as _trace  # noqa: E402
    import imagefiles as _images  # noqa: E402
# 向外部调用方（CLI/测试等）保持兼容重导出：流异常、SSE 解析器与图片魔数识别实际定义在 providers.py。
# Re-exported: the stream helpers live with the providers.
StreamFailure, StreamInterrupted = _providers.StreamFailure, _providers.StreamInterrupted
iter_sse, read_stream = _providers.iter_sse, _providers.read_stream
image_mime = _providers.image_mime

VERSION = "0.2.0"
# 默认会话根目录：容器中常挂载于 /freehand；宿主机多会话场景由调用方传入具体 root 覆盖。
H = Path(os.environ.get("FREEHAND_SESSION", "/freehand"))
RUNTIME_DIR = Path(__file__).resolve().parent
# 请求/流级退避的初始基准延迟（0.2s 起步指数退避），与远程真断网的重连基准（5s 起步）分离，
# 避免短瞬抖动白等太久，也避免断网时高频空转刷日志。
RETRY_DELAY_S = 0.2
CONNECTION_RETRY_DELAY_S = 5.0
# 统一捕获可能由网络/socket/HTTP 客户端抛出的底层异常；注意 OSError 覆盖面较宽（含本地磁盘 IO 错），
# 因此捕获后必须再过一层 network_error(exc) 过滤，防止把本地文件系统异常误当成网络抖动重试。
NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)
# 永久性错误码白名单：命中这些错误说明再怎么原样重发也不可能成功（欠费、鉴权失败、参数/上下文非法、
# 策略违规等），必须在重试循环的第一时间快速失败，而不是空耗重试预算或触发限流。
# Error codes retrying cannot fix (API quota/auth and rejected requests).
NON_RETRYABLE_CODES = {
    "insufficient_quota", "quota_exceeded", "usage_limit_reached", "billing_hard_limit_reached",
    "invalid_api_key", "authentication_error", "permission_error", "invalid_request_error",
    "context_length_exceeded", "model_not_found", "content_policy_violation", "invalid_prompt",
}


# 判断一次 API 失败是否属于“上下文窗口溢出”。
# 关键防误判：许多网关的限流（TPM/RPM）报错里也会出现 "token limit" / "exceeded" 等词，若不先排除
# rate limit / throttle，就会把可重试的限流误判为不可恢复的 context_full 并直接终止会话。
# 各家上游（OpenAI / Anthropic / Gemini / 本地推理服务如 vLLM、llama.cpp、Apple fm serve）返回的状态码
# 与文案五花八门，因此同时覆盖 HTTP 413、标准错误码以及多套正则特征。
def _is_overflow(exc: Any) -> bool:
    body = str(getattr(exc, "body", ""))
    if re.search(r"rate limit|too many requests|throttl", body, re.I):
        return False
    return (getattr(exc, "status", None) == 413 or getattr(exc, "code", None) == "context_length_exceeded"
            or bool(re.search(r"context[_ ](?:length|window).*(?:exceed|limit)|exceeds.*context (?:window|length)|"
                              r"maximum context|prompt (?:is )?too long|input token count.*exceeds|"
                              r"maximum prompt length|exceeded model token limit|context window exceeds|"
                              r"reduce the length of the messages|exceeds the available context size|"
                              r"exceeded the model's context size", body, re.I)))


# 将“美元 / 百万 token”换算为运行时内部统一使用的四维“美元 / 单 token”费率字典：
# - input：普通未缓存输入；cached_input：缓存命中读取；cache_write：缓存写入；output：输出（含思考）。
def _per_million(inp: float, cached: float, write: float, out: float) -> dict[str, float]:
    return {"input": inp / 1e6, "cached_input": cached / 1e6, "cache_write": write / 1e6, "output": out / 1e6}


# 内置模型单价表（USD / token）：
# - 设计原则：宁可对未知模型隐藏费用（并置 cost_known=False），也绝不用猜测价误导模型或用户。
# - 长上下文阶梯计价（LONG_CONTEXT_ABOVE / long / long_above）：OpenAI、Gemini、Grok 等部分模型在单次请求
#   输入超过阈值时，不是“超出部分”涨价，而是**整笔请求的全部输入输出**统一切换到 `long` 费率（默认阈值
#   272_000，个别模型如 claude-haiku-5-5=100k、gemini-2.5-pro=200k、minimax-m3=512k 通过 `long_above` 覆写）。
# - 价格随厂商调整会过时：可通过会话 config.json 的 `pricing_per_token` 手动覆盖，或通过 `freehand models --sync`
#   落盘到 ~/.freehand/models.json 动态补充。
# USD per token, the prices the model sees in its status line; unknown models show no cost rather than a wrong one.
# Official standard rates (developers.openai.com/api/docs/pricing, read 2026-10-11): input, cached input, cache write,
# output. A request with more than LONG_CONTEXT_ABOVE input tokens is billed entirely at its "long" rates.
# Prices change: pricing_per_token in a session's config.json overrides this table.
LONG_CONTEXT_ABOVE = 272_000
PRICING: dict[str, dict[str, Any]] = {
    "gpt-6.2-astra": {**_per_million(8, 0.40, 10, 40), "long": _per_million(16, 0.80, 20, 60)},
    "gpt-6.2-sol": {**_per_million(2, 0.10, 2.50, 10), "long": _per_million(4, 0.20, 5, 15)},
    "gpt-6.1-sol": {**_per_million(2, 0.10, 2.50, 10), "long": _per_million(4, 0.20, 5, 15)},
    "gpt-6.1-terra": {**_per_million(1, 0.05, 1.25, 5), "long": _per_million(2, 0.10, 2.50, 7.50)},
    "gpt-6-astra": {**_per_million(10, 1, 12.50, 50), "long": _per_million(20, 2, 25, 75)},
    "gpt-6-sol": {**_per_million(2, 0.20, 2.50, 10), "long": _per_million(4, 0.40, 5, 15)},
    "gpt-6-luna": {**_per_million(0.10, 0.01, 0.125, 0.50), "long": _per_million(0.20, 0.02, 0.25, 0.75)},
    "gpt-5.6-sol": {**_per_million(4, 0.40, 5, 20), "long": _per_million(8, 0.80, 10, 30)},   # promotional price
    "gpt-5.6-terra": {**_per_million(2, 0.20, 2.50, 12), "long": _per_million(4, 0.40, 5, 18)},
    "gpt-5.6-luna": {**_per_million(0.20, 0.02, 0.25, 1.20), "long": _per_million(0.40, 0.04, 0.50, 1.80)},
    # Anthropic list prices (read 2026-10-06): input, cache read, 5-minute cache write, output.
    "claude-fable-5-2": _per_million(8, 0.20, 10, 40),
    "claude-fable-5-1": _per_million(10, 0.25, 12.50, 50),
    "claude-fable-5": _per_million(10, 1, 12.50, 50),
    "claude-opus-5-5": _per_million(4, 0.20, 5, 20),
    "claude-opus-5": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-8": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-7": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-6": _per_million(5, 0.50, 6.25, 25),
    "claude-sonnet-4-6": _per_million(3, 0.30, 3.75, 15),
    "claude-sonnet-5-5": _per_million(2, 0.20, 2.50, 10),
    "claude-sonnet-5": _per_million(2, 0.20, 2.50, 10),
    "claude-haiku-5-5": {**_per_million(0.10, 0.01, 0.125, 0.50), "long": _per_million(0.50, 0.05, 0.625, 2.50),
                         "long_above": 100_000},
    "claude-haiku-4-5": _per_million(1, 0.10, 1.25, 5),
    "claude-sonnet-4-5": _per_million(3, 0.30, 3.75, 15),
    "claude-opus-4-5": _per_million(5, 0.50, 6.25, 25),
    # Google Gemini, DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax, xAI: input, cache read, cache write, output.
    "gemini-4-neon": _per_million(3.00, 0.15, 3.00, 15.00),
    "gemini-4-hydrogen": _per_million(1.50, 0.075, 1.50, 7.50),
    "gemini-4-carbon": _per_million(2.00, 0.10, 2.00, 10.00),
    "gemini-4-argon": _per_million(2.00, 0.10, 2.00, 10.00),
    "gemini-2.5-pro": {**_per_million(1.25, 0.125, 1.25, 10), "long": _per_million(2.50, 0.25, 2.50, 15),
                       "long_above": 200_000},
    "gemini-2.5-flash": _per_million(0.30, 0.03, 0.30, 2.50),
    "gemini-2.5-flash-lite": _per_million(0.10, 0.01, 0.10, 0.40),
    "deepseek-v4-pro": _per_million(0.66, 0.022, 0.66, 1.98),
    "deepseek-v4.1-flash": _per_million(0.15, 0.003, 0.15, 0.60),
    "deepseek-v4-flash": _per_million(0.15, 0.003, 0.15, 0.60),
    "deepseek-chat": _per_million(0.28, 0.028, 0.28, 0.42),
    "deepseek-reasoner": _per_million(0.28, 0.028, 0.28, 0.42),
    "kimi-k3.1-pro": _per_million(2.00, 0.20, 2.00, 10.00),
    "kimi-k3": _per_million(2.00, 0.20, 3.00, 10.00),
    "kimi-k2.7-code": _per_million(0.60, 0.10, 0.60, 3.50),
    "kimi-k2.6": _per_million(0.60, 0.10, 0.60, 3.00),
    "qwen3.8-max": _per_million(2.00, 0.25, 2.50, 6.00),
    "qwen3.8-flash": _per_million(0.15, 0.016, 0.20, 0.47),
    "glm-5.3": _per_million(1.40, 0.26, 1.40, 4.40),
    "glm-5": _per_million(1.00, 0.20, 1.00, 3.20),
    "glm-4.7": _per_million(0.60, 0.11, 0.60, 2.20),
    "minimax-m3": {**_per_million(0.30, 0.06, 0.30, 1.20), "long": _per_million(0.60, 0.12, 0.60, 2.40),
                   "long_above": 512_000},
    "minimax-m3.1-flash": _per_million(0.15, 0.015, 0.15, 0.60),
    "mistral-large-4": _per_million(0.70, 0.07, 0.70, 2.10),
    "gpt-oss-120b": _per_million(0.15, 0.075, 0.15, 0.60),
    "grok-4.7": {**_per_million(2.00, 0.50, 2.00, 6.00), "long": _per_million(4.00, 1.00, 4.00, 12.00),
                 "long_above": 200_000},
    "grok-4": _per_million(3.00, 0.75, 3.00, 15.00),
}


# 动态定价兜底：当模型不在内置 PRICING 表中时，尝试读取 `$FREEHAND_HOME/models.json`（由 `freehand models --sync`
# 从外部目录同步生成）。查找顺序按“原始全名 -> 剥离前缀后的基础名 -> 小写基础名”递进，文件缺失或损坏时静默返回 None，
# 绝不因外部缓存文件问题影响主循环。
def cached_pricing(model: str) -> dict[str, Any] | None:
    """Per-token pricing from models.json (populated by `freehand models --sync`), when not in PRICING."""
    try:
        data = json.loads(_osutil.read_text((_auth.home() / "models.json")))
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            return None
        bm = base_model(model)
        for key in (model, bm, bm.lower()):
            entry = models.get(key)
            if isinstance(entry, dict) and isinstance(entry.get("pricing"), dict):
                return entry["pricing"]
    except (OSError, ValueError):
        pass
    return None


# 模型名归一化：把各种网关路由包装剥离回模型本体名，以便命中内置 PRICING 等查找表。
# 剥离步骤：
#   1. 去 `@account` 账号后缀（如 LiteLLM 的 `gw/gpt-6-astra@team-a`）；
#   2. 取最后一个 `/` 后的片段，再去掉 `:tag` 变体后缀（如 OpenRouter 的 `deepseek/deepseek-reasoner:free`）；
#   3. 若直接命中 PRICING 立刻返回；否则在字符串中寻找已知家族前缀（如 `my-gw-claude-opus-5-5` -> `claude-opus-5-5`）；
#   4. 最后兜底匹配 `-<PRICING_KEY>` 后缀（解决 `gw-gpt-6-astra` 这类自定义网关前缀），并按 `key=len` 取最长匹配，
#      防止短名（如 `gpt-6-sol`）错误截断更具体的型号名。
def base_model(model: Any) -> str:
    """The model's own name without a gateway or provider prefix, for the built-in tables: gw-gpt-6-astra ->
    gpt-6-astra, deepseek/deepseek-reasoner -> deepseek-reasoner, my-gateway-claude-opus-5-5 -> claude-opus-5-5."""
    name = str(model or "").split("@", 1)[0]
    slug = name.rsplit("/", 1)[-1].split(":", 1)[0]
    low = slug.lower()
    if low in PRICING:
        return low
    for fam in ("claude-", "gemini-", "deepseek-", "kimi-", "qwen", "glm-", "minimax-", "grok-"):
        i = low.find(fam)
        if i >= 0:
            return low[i:]
    return max((k for k in PRICING if low.endswith("-" + k)), key=len, default=slug)

# 会话默认配置模板（首次创建 config.json 时写入磁盘，同时作为 load_config() 缺失字段的默认值来源）：
# - 模型与协议路由：model / api_base / provider / api_key_env / auth / accounts / request_extra；
# - 推理与输出控制：stream / prompt_cache_key / reasoning_effort / reasoning_summary / service_tier /
#   max_output_tokens / parallel_tool_calls / keep_reasoning_items / send_reasoning；
# - 执行环境与限额：workdir / bash_timeout_s / tool_output_max_chars / image_max_bytes /
#   shell_environment_policy / max_turns / max_cost_usd / pricing_per_token / context_window；
# - 交互与保活：progress_updates / status_line / cache_keepalive_s / cache_keepalive_max；
# - 三层重试与流控：retry_budget_s / request_max_retries / stream_max_retries /
#   unbounded_connection_retries / stream_idle_timeout_ms。
# 内嵌 `_doc` 字段直接随 config.json 落盘，方便模型或用户打开文件即见自文档化说明。
DEFAULT_CONFIG: dict[str, Any] = {
    "model": "gpt-6-astra",
    "api_base": "https://api.openai.com/v1",
    "provider": "openai-responses",
    "api_key_env": "OPENAI_API_KEY",
    "auth": "auto",
    "stream": True,
    "prompt_cache_key": True,
    "reasoning_effort": "high",
    "reasoning_summary": None,
    "service_tier": None,
    "progress_updates": False,
    "max_output_tokens": None,
    "parallel_tool_calls": True,
    "keep_reasoning_items": True,
    "workdir": "/app",
    "bash_timeout_s": 120,
    "cache_keepalive_s": 240,
    "cache_keepalive_max": None,
    "tool_output_max_chars": 40000,
    "image_max_bytes": 4000000,
    "status_line": True,
    "max_turns": 1000,
    "max_cost_usd": None,
    "pricing_per_token": None,
    "context_window": None,
    "shell_environment_policy": None,
    "send_reasoning": "auto",
    "request_extra": None,
    "accounts": None,
    "retry_budget_s": None,
    "request_max_retries": 4,
    "stream_max_retries": 5,
    "unbounded_connection_retries": True,
    "stream_idle_timeout_ms": 300000,
    "_doc": {
        "model": "logical model name sent to the API (the proxy at api_base maps it to deployments)",
        "api_base": "OpenAI-compatible Responses API base URL including the version; POST {api_base}/responses",
        "provider": "openai-responses | anthropic | openai-chat: the API, and the native format of transcript.json",
        "api_key_env": "environment variable holding the API key; unset = no key (e.g. behind a proxy)",
        "auth": "auto | api_key | none: auto uses the API key from api_key_env (or saved in auth.json), otherwise no "
                "Authorization header",
        "stream": "stream responses as server-sent events",
        "prompt_cache_key": "send the session ID as prompt_cache_key and as the session_id header, so the provider routes "
                            "every turn of the session to the same prompt cache",
        "reasoning_effort": "reasoning effort: none | low | medium | high | xhigh | max",
        "reasoning_summary": "auto | concise | detailed: ask for reasoning summaries to show the person; null = none",
        "service_tier": "openai-responses: processing tier sent unchanged, e.g. priority; null = omit the field",
        "progress_updates": "progress instructions and bounded silence reminders; interactive sessions default to true",
        "max_output_tokens": "cap on output tokens per model call; null = no cap",
        "parallel_tool_calls": "whether the model may emit several tool calls in one turn (they run in order)",
        "keep_reasoning_items": "keep encrypted reasoning items in the transcript (continuity of reasoning across turns)",
        "workdir": "cwd of bash and the base for relative paths",
        "bash_timeout_s": "default seconds before a bash command is killed (bash may pass timeout_s per call)",
        "cache_keepalive_s": "anthropic: while a command runs, refresh the prompt cache this many seconds after the "
                             "last request began, so that a wait longer than the cache's five-minute lifetime does "
                             "not make the next call write the whole context again; null or 0 = never",
        "cache_keepalive_max": "most refreshes during one command; null = as many as cost less than writing the "
                               "context again at the model's prices",
        "tool_output_max_chars": "a tool result longer than this is truncated in the middle in the transcript; "
                                 "the full text is saved under log/outputs/",
        "image_max_bytes": "largest image file attached from the person's message (pasted, dropped or named)",
        "status_line": "append a one-line status (turn, context size, tokens, cost, elapsed) after every turn",
        "max_turns": "maximum loop iterations per run or user message; null = unlimited",
        "max_cost_usd": "the loop stops when the accumulated cost exceeds this; null = unlimited",
        "pricing_per_token": "USD per token used for the cost shown to you: input, cached_input, output and optionally "
                             "cache_write (default: the input rate); null = the built-in price of the model (a gateway "
                             "prefix such as gw- is ignored), or no cost shown when the model is unknown",
        "context_window": "the model's context window in tokens, shown to you in the status line; null = not shown",
        "shell_environment_policy": "Subprocess env filter: inherit (all|core|none), "
                                    "ignore_default_excludes, exclude, include_only, set",
        "send_reasoning": "openai-chat: auto | true | false: send earlier reasoning back where the model expects it",
        "request_extra": "openai-chat: extra request fields for the service, e.g. {\"reasoning\": {\"effort\": \"high\"}}",
        "retry_budget_s": "optional cap on accumulated retry waits per model call, excluding request time; "
                          "null = use retry counts and keep waiting for a lost network",
        "request_max_retries": "HTTP request retries (0-100, default 4)",
        "stream_max_retries": "stream reconnection retries per transport (0-100, default 5)",
        "unbounded_connection_retries": "keep waiting for failed remote connections until cancelled",
        "stream_idle_timeout_ms": "milliseconds without response data before reconnecting (default 300000)",
        "accounts": "gateway prefix -> one account behind it, e.g. {\"gw-\": \"team-a\"}: gw-gpt-6-astra is "
                    "requested as gw/gpt-6-astra@team-a (LiteLLM deployment names); null = the gateway picks",
    },
}

# 构造发给模型的唯一工具 schema（bash）。
# 设计取舍：
# - 交互模式（interactive=True）强制把 `description` 设为必填字段，引导模型用人类语言简述命令意图（供终端/Web UI
#   在折叠原始命令行时展示），并刻意约束其不要复述命令行标志、路径或内心独白，提升可读性；
# - 无头批处理模式（interactive=False）没人实时看 UI，省略 `description` 以节省输出 token 与推理负担。
def tool_specs(user: str = "root", *, interactive: bool = True) -> list[dict[str, Any]]:
    """The one tool, bash. Its description names the account commands run as (root in most task containers)."""
    specs = _tool_specs(user)
    if not interactive:
        return specs
    params = specs[0]["parameters"]
    params["properties"]["description"] = {
        "type": "string",
        "description": (
            "Required: a clear, concise description of what this command does, in active voice and in the "
            "person's language. Never use words like 'complex' or 'risk'; just describe what it does. "
            "Use plain words, not internal reasoning. Do not echo the command's text, flags or file paths: "
            "the person often reads this description without seeing the command. "
            "For simple commands (git, npm, standard CLI tools), keep it brief (about 5–10 English words, "
            "or similarly concise in the person's language): "
            "ls → 'List files in current directory'; git status → 'Show working tree status'; "
            "npm install → 'Install package dependencies'. "
            "For commands harder to parse at a glance (pipes, obscure flags, etc.), add enough context to "
            "clarify what they do: find . -name '*.tmp' -delete → 'Find and delete temporary files recursively'; "
            "git reset --hard origin/main → 'Discard all local changes and match remote main'; "
            "curl -s url | jq '.data[]' → 'Fetch JSON from URL and extract data array elements'."
        ),
    }
    params["required"].append("description")
    return specs


# 基础 bash 工具定义（采用 OpenAI Responses 扁平 function schema；其他 provider 在发包时按需转成各自格式）。
# 注意三处刻意设计：
# 1. 描述中注入当前运行用户名 `user`，让模型明确自己是否拥有 root 权限；
# 2. 显式提示后台常驻任务用 `nohup CMD > LOG 2>&1 &`，因为超时后会强杀整个进程组；
# 3. `additionalProperties: False` 约束结构化输出，防止模型幻觉出不存在的参数字段。
def _tool_specs(user: str) -> list[dict[str, Any]]:
    return [
    {
        "type": "function",
        "name": "bash",
        "description": (
            f"Run a bash command (bash -lc) as {user} in the workdir from config.json. Returns combined stdout+stderr and the "
            "exit code; the process group is killed after timeout_s seconds (default from config.json). For a job that "
            "should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer", "description": "seconds before the command is killed"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    ]


TOOLS: list[dict[str, Any]] = tool_specs("root")


# ---- 通用文件/哈希/图片编码辅助 -------------------------------------------------------------------------------- #
def now() -> float:
    return time.time()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(_osutil.read_text(path))
    except FileNotFoundError:
        return default


# 原子写 JSON：先写入同目录 `.tmp` 再通过 `os.replace` 原子替换目标文件。
# 动机：transcript.json 与 meta.json 会被人类编辑器、Web UI 或并发 FreeHand 进程随时读取，
# 也可能随时遭遇进程崩溃/断电；若直接覆盖写，读端可能读到半截损坏 JSON。
# 返回编码后的原始 bytes，方便调用方零二次读取直接算 `sha(raw)` 与 `len(raw)`。
def write_json(path: Path, data: Any) -> bytes:
    raw = (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    _osutil.replace(tmp, path)
    return raw


# 计算 runtime 源码目录的确定性指纹（排除 __pycache__），写入 meta.json 的 `src_hash`。
# 用于事后审计与容器复现：明确这次会话究竟是哪个精确版本的运行时代码跑出来的。
def src_hash(src: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(src.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(src)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


# 将原始图片字节包装为 OpenAI Responses 规范的 `input_image` 片段（内联 data URL）；
# 先用魔数校验 PNG/JPEG/GIF/WEBP，非受支持格式返回 None（由调用方拒绝或降级），避免把任意二进制发给 API。
def image_part(data: bytes) -> dict[str, Any] | None:
    """An input_image part for *data*, or None when it is not a png/jpeg/gif/webp image."""
    mime = image_mime(data)
    if not mime:
        return None
    return {"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}",
            "detail": "auto"}


# ---- 工具调用参数校验与孤立工具调用配对识别 -------------------------------------------------------------------- #
REQUIRED_ARGS = {"bash": ("command",)}
# 进程中途崩溃或被强杀后，重启恢复时为“有调用无结果”的 tool call 补齐的合成错误结果文案。
NO_RESULT = "[harness] this tool call has no result: the agent process stopped before it returned"
# 跨厂商“孤立工具调用”错误特征正则：覆盖 Anthropic Messages / OpenAI Responses / OpenAI Chat Completions /
# Google Gemini 在请求历史中出现“有 tool call 却缺对应 tool result”时的不同报错格式，供 run_turn() 精准触发自愈。
# The APIs' answers to a tool call without a result (Messages, Responses, Chat Completions).
UNPAIRED = re.compile(r"`tool_use` ids were found without `tool_result` blocks|No tool output found for function call|"
                      r"must be followed by tool messages responding to each|number of function response parts|"
                      r"not the same number of function calls and responses", re.I)


# 执行工具前对参数做结构化校验：流式接收 tool call JSON 时，可能出现截断、模型传非对象、缺失必填字段
# 或把 timeout_s 写成非数字字符串。提前拦截并返回人类与模型都可读的错误文案，作为 tool_result 喂回模型，
# 让模型自我纠正，而不至于在 tool_bash() 里抛未预期异常或静默误跑。
def invalid_arguments(name: str | None, args: Any) -> str | None:
    """Why a tool call cannot run as given, or None. Streamed tool inputs can arrive truncated or mistyped."""
    if not isinstance(args, dict):
        return f"{name}: arguments must be a JSON object; nothing was run"
    missing = [k for k in REQUIRED_ARGS.get(str(name), ()) if not isinstance(args.get(k), str)]
    if missing:
        return f"{name}: missing or invalid argument(s) {', '.join(missing)}; nothing was run. Received: {json.dumps(args)[:500]}"
    t = args.get("timeout_s") if name == "bash" else None
    if t is not None and not (isinstance(t, (int, float)) or (isinstance(t, str) and t.strip().isdigit())):
        return "bash: timeout_s must be a number of seconds; nothing was run"
    return None


# ---- 上下文编辑后的 Token 估算与三协议图片语义识别 ------------------------------------------------------------- #
# 仅用于编辑 transcript.json 后、下一次 API 返回真实 usage 前的 UI 临时估算（既不参与计费也不发给模型）。
IMAGE_TOKENS_EST = 1500                # a rough per-image figure for the display's estimate (not billed, not sent)


# 统计一段 transcript 的（剥离图片载荷后的 JSON 字符数, 图片张数）。
# 为什么必须剥离图片数据：一张截图 base64 编码后动辄几百 KB，但模型视觉编码器只计作约 1000~2000 tokens；
# 如果直接拿完整 JSON 字节数按比例缩放，加/删一张图就会让估算出的上下文 token 数暴涨或暴跌几十万。
def text_size(value: Any) -> tuple[int, int]:
    """(JSON characters without image data, number of images) of transcript items. An image is hundreds of KB of
    base64 but only a thousand or two tokens, so a context estimate scaled by bytes must leave images out."""
    images = 0

    def strip(v: Any) -> Any:
        nonlocal images
        if isinstance(v, dict):
            if v.get("type") in ("input_image", "image", "image_url"):
                images += 1
                return {"type": v.get("type")}
            return {k: strip(x) for k, x in v.items()}
        if isinstance(v, list):
            return [strip(x) for x in v]
        return v

    return len(json.dumps(strip(value), ensure_ascii=False)), images


# 编辑 transcript.json 后的上下文 token 粗估：
# 已知编辑前真实（或上次估算的）上下文总 token `t0`，先扣掉旧图片估算值得到纯文本 token 基数 `text`，
# 再按剥离图片后的字符数比例 `a / b` 缩放文本部分，最后加上新图片数量对应的估算值。
def estimate_tokens(t0: int, before: list[Any], after: list[Any]) -> tuple[int | None, int, int]:
    """The context after an edit, from the context before it (*t0* tokens): text scaled by its size, images counted.
    Returns (estimate, images before, images after)."""
    (b, bi), (a, ai) = text_size(before), text_size(after)
    if not t0 or not b:
        return None, bi, ai
    text = max(t0 - bi * IMAGE_TOKENS_EST, 0)
    return round(text * a / b + ai * IMAGE_TOKENS_EST), bi, ai


# 三大协议的图片块与文本块类型名集合：分别对应 Responses / Anthropic Messages / Chat Completions。
IMAGE_TYPES = ("input_image", "image", "image_url")     # Responses, Messages, Chat Completions
TEXT_TYPES = (None, "text", "input_text", "output_text")
# 模型通过编辑 transcript.json 看图时，允许在图片旁附带的说明标签总字符上限（超出则视为普通文本编辑）。
VIEW_LABEL_CHARS = 400                 # text a model may add beside the images it views ("[screenshot of ...]")


# 跨协议提取图片块的原始载荷字符串（data URL、纯 base64 或路径/URL），屏蔽 Anthropic `source.{data,url}`
# 与 OpenAI `image_url`（字符串或 `{"url": ...}` 对象）的嵌套差异。
def image_payload(part: dict[str, Any]) -> str:
    """An image part's data (a data: URL, base64, or a URL), whichever of the three formats it is in."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        return str(src.get("data") or src.get("url") or "")
    url = part.get("image_url")
    return str((url.get("url") if isinstance(url, dict) else url) or "")


# 纯标准库解析 base64 图片的近似体积（KB）与像素宽高（PNG / GIF / JPEG）：
# - 只解码头部最多 87,384 个 base64 字符（约 64KB 原始字节，足够越过 JPEG EXIF 元数据到达 SOF 帧头），
#   避免为大截图分配整张解码缓冲，且在容器无 Pillow 环境下也能准确向 journal/UI 汇报图片尺寸；
# - JPEG 通过遍历 `0xFF <marker>` 段跳过无关段，命中 SOF0..SOF15（排除 DHT 0xC4 / JPG 0xC8 / DAC 0xCC）取宽高。
def image_size(payload: str) -> dict[str, int]:
    """{"kb": size, "w": width, "h": height} of a base64 image (width and height when the header gives them)."""
    b64 = payload.split("base64,", 1)[1] if payload.startswith("data:") else payload
    out = {"kb": len(b64) * 3 // 4 // 1024}
    try:
        head = base64.b64decode(b64[:87_384] + "=" * (-len(b64[:87_384]) % 4))
    except ValueError:
        return out
    if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
        out["w"], out["h"] = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    elif head[:6] in (b"GIF87a", b"GIF89a"):
        out["w"], out["h"] = int.from_bytes(head[6:8], "little"), int.from_bytes(head[8:10], "little")
    elif head[:3] == b"\xff\xd8\xff":
        i = 2
        while i + 9 < len(head) and head[i] == 0xFF:
            marker, length = head[i + 1], int.from_bytes(head[i + 2:i + 4], "big")
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                out["h"], out["w"] = int.from_bytes(head[i + 5:i + 7], "big"), int.from_bytes(head[i + 7:i + 9], "big")
                break
            i += 2 + length
    return out


# 将三大原生协议（OpenAI Responses / Anthropic Messages / OpenAI Chat Completions）的嵌套 transcript
# 拍平为只有 4 种标签的线性语义 token 流，专供下游两个函数消费：
#   1. viewed_images(before, after)：判断一次编辑是不是“纯看图”（只增/换了图，最多加 user 外壳和 <=400 字短标签）；
#   2. _image_message(item)：判断尾部新增项是不是纯图文 user 消息，决定能否走 append_view 保住 Prompt Cache。
#
# 4 种 token 标签及其在 viewed_images 中的放行规则：
# - ("i", payload)：去壳后的纯图片载荷（对比前统一剔除，因此顺手删旧截图换新截图仍算纯看图）；
# - ("t", text)   ：纯文本内容（允许少量新增，累计 <= VIEW_LABEL_CHARS=400 字作为图片说明）；
# - ("u", json)   ：user 消息外壳元数据，不含 content（允许新增外壳来装新图，但不可删改旧外壳）；
# - ("o", json)   ：其他一切结构（assistant/developer/tool/reasoning 等，严格禁止任何增删改）。
def _edit_tokens(value: Any, out: list[tuple[str, str]]) -> None:
    """A transcript flattened for comparing two versions of it: ("t", text), ("i", image data), ("u", a user
    message's own fields) and ("o", anything else's own fields). A string content and a list of one text block are
    the same text, so turning one into the other is not a change."""
    if isinstance(value, str):
        out.append(("t", value))
    elif isinstance(value, list):
        for v in value:
            _edit_tokens(v, out)
    elif isinstance(value, dict):
        # ---- 分支 1：图片块 —— 抹平三大协议各自的图片嵌套结构，且命中后不再递归 ----
        # IMAGE_TYPES = ("input_image", "image", "image_url") 一一对应：
        #   - OpenAI Responses : {"type": "input_image", "image_url": "data:image/png;base64,AAA", "detail": "auto"}
        #                        -> ("i", "data:image/png;base64,AAA")
        #   - Anthropic Messages: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}
        #                        -> ("i", "AAA")
        #   - OpenAI Chat      : {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
        #                        -> ("i", "data:image/png;base64,AAA")
        # 这样既剥离了 detail/media_type 等无关字段，又防止内部 source 子字典被误拆成 "o" token。
        if value.get("type") in IMAGE_TYPES:
            out.append(("i", image_payload(value)))
        # ---- 分支 2：文本块 —— 解决“往旧消息插图时把字符串 content 升格为列表”导致的假 diff ----
        # TEXT_TYPES = (None, "text", "input_text", "output_text") 覆盖三大协议：
        #   Responses 用 input_text/output_text；Anthropic & OpenAI Chat 用 text；简写 {"text": "..."} 为 None。
        # 示例（Anthropic / OpenAI Chat 往旧 user 消息里塞截图）：
        #   编辑前：{"role": "user", "content": "帮我看看登录页样式"}
        #           -> [("u", '{"role": "user"}'), ("t", "帮我看看登录页样式")]
        #   编辑后：{"role": "user", "content": [
        #             {"type": "text", "text": "帮我看看登录页样式"},
        #             {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}
        #           ]}
        #           -> [("u", '{"role": "user"}'), ("t", "帮我看看登录页样式"), ("i", "AAA")]
        # 剔除 ("i", ...) 后前后序列完全一致；同时也自动忽略 cache_control/annotations 等无害元数据。
        # 附加 `"content" not in value` 作为防御条件：若某个容器壳恰好也有 text 字段，避免吃掉其 content 子树。
        elif value.get("type") in TEXT_TYPES and isinstance(value.get("text"), str) and "content" not in value:
            out.append(("t", value["text"]))
        # ---- 分支 3：消息外壳与其余结构 —— 剥离 content 单独递归，并用 "u" / "o" 区分普通 user 壳与其他对象 ----
        # 1) 为什么判断 `own.get("role") == "user" and own.get("type") in (None, "message")`？
        #    因为三大协议的 user 消息外壳不同：
        #      - Anthropic / OpenAI Chat：{"role": "user", "content": ...}                  -> type 为 None
        #      - OpenAI Responses       ：{"type": "message", "role": "user", "content": ...} -> type 为 "message"
        #    示例（模型在末尾新增一条 Responses 看图消息）：
        #      {"type": "message", "role": "user", "content": [
        #        {"type": "input_text", "text": "[screenshot of login page]"},
        #        {"type": "input_image", "image_url": "data:image/png;base64,AAA"}
        #      ]}
        #      拍平得：("u", '{"role": "user", "type": "message"}'), ("t", "[screenshot...]"), ("i", "...AAA")
        #      -> "u" 放行、短文本 "t" 放行、图片 "i" 记为新增；而 assistant/developer/function_call/reasoning
        #      全都会标成 "o"，只要有改动就被 viewed_images 一票否决。
        # 2) 剥离 content 单独递归的联动效果：
        #    - 无 content 的对象（function_call / function_call_output / reasoning / tool_use）：整对象打包成 "o"，
        #      _edit_tokens(None, out) 空返回，任何参数或思考改动都会被 100% 捕获；
        #    - Anthropic 的 tool_result 包在 role="user" 消息的 content 里：
        #        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [<image>]}]}
        #      外层产 "u"，内层 tool_result 落入本分支产 "o" 并继续递归其 content：
        #        a) 若只是往已有 tool_result 里加图，"o" 外壳不变，viewed_images 仍能正确识别为纯看图；
        #        b) _image_message 只检查 item["content"] 且要求全为 "i"/"t"，见到内层 "o" 立刻返回 False，
        #           防止把带图的 tool_result 误当成普通看图消息去走 append_view 重排顺序。
        # 3) `sort_keys=True`：模型用 Python/jq 重写 transcript.json 时常打乱 dict 键序，排序保证规范唯一，防假 diff。
        else:
            own = {k: v for k, v in value.items() if k != "content"}
            out.append(("u" if own.get("role") == "user" and own.get("type") in (None, "message") else "o",
                        json.dumps(own, sort_keys=True, ensure_ascii=False)))
            _edit_tokens(value.get("content"), out)
    elif value is not None:
        out.append(("o", json.dumps(value)))


# 判断单条 item 是否是“携带至少一张图片且其余部分仅为文本的 user 消息”。
# 供 load_transcript_if_edited() 的 `append_view` 缓存保护优化使用：特意与 viewed_images() 解耦，
# 因为即使模型附加的说明超过 400 字或重复查看同一张图，只要是纯尾部追加的 user 看图消息，依然值得保住前缀缓存。
def _image_message(item: dict[str, Any]) -> bool:
    """A user image with optional text, independent of the journal's label limit and image deduplication."""
    if item.get("role") != "user" or item.get("type") not in (None, "message"):
        return False
    parts: list[tuple[str, str]] = []
    _edit_tokens(item.get("content"), parts)
    return any(k == "i" for k, _ in parts) and all(k in ("i", "t") for k, _ in parts)


# 识别一次 transcript 编辑是否属于“仅看图（view image）”操作，供 UI/journal 决定展示为
# “模型查看了图片（附宽高/KB）”还是“模型改写了上下文”。
#
# 判定条件（同时满足才返回新增图片尺寸列表，否则返回 None）：
#   1. 至少新增了 1 张旧历史里没出现过的新图片（允许顺手删掉旧截图换新截图）；
#   2. 剥掉所有图片后，旧 token 序列 `a` 必须是新 token 序列 `b` 的**保序子序列**（旧历史一字未删、顺序未乱）；
#   3. `b` 相对 `a` 多出来的非图片 token，只允许是 `"u"`（新包一层 user 外壳）和累计 <= 400 字的 `"t"`（图片说明）。
#
# 常见场景推演（假设剥离图片后 a = [("u", U1), ("t", "看下页面"), ("o", A1)]）：
#   - [通过] 末尾新增看图消息 + 短标签：
#       b = [("u", U1), ("t", "看下页面"), ("o", A1), ("u", U2), ("t", "[login.png]")]
#       指针 i 依次匹配完 a[0..2]（i==3==len(a)），多出的 U2("u") 放行、"[login.png]" 计入 label=11 <= 400 -> 通过！
#   - [通过] 删掉旧截图 img1 并换成新截图 img2：
#       had={img1}, added=[img2] 非空；随后双方都剔除 "i"，剩余非图片序列完全一致 -> 通过！
#   - [拒绝] 删掉一条旧消息或修改了旧文本：
#       被删/被改的旧 token 卡在 a[i] 永远匹配不到，循环结束时 i < len(a) -> 返回 None。
#   - [拒绝] 新增或修改了 assistant/tool/reasoning 等结构：
#       这些 token 标签是 "o"，命中 `elif t[0] != "u"` 立刻一票否决 -> 返回 None。
#   - [拒绝] 借看图之名在图片旁塞入超过 400 字长文本：
#       label > VIEW_LABEL_CHARS -> 返回 None。
def viewed_images(before: list[Any], after: list[Any]) -> list[dict[str, int]] | None:
    """When an edit only puts images into the transcript, the way the prompt tells the model to view one, the new
    images' sizes; None when it changed anything else. Short labels beside the images, a user message holding them,
    and images taken out at the same time (swapping a screenshot for a newer one) still count as viewing."""
    a: list[tuple[str, str]] = []
    b: list[tuple[str, str]] = []
    _edit_tokens(before, a)
    _edit_tokens(after, b)
    # 步骤 1：找出“真正新增”的图片（剔除编辑前已存在的旧图）。
    # 若只是删掉旧图、或只改文本没加新图、或重复引用旧图，added 为空，不属于看新图。
    had = {d for k, d in a if k == "i"}
    added = [d for k, d in b if k == "i" and d not in had]
    if not added:
        return None
    # 步骤 2：双方都剥离所有图片 token（因此顺手移除旧截图来给新截图腾空间，不会破坏下面的子序列匹配）。
    a, b = [t for t in a if t[0] != "i"], [t for t in b if t[0] != "i"]
    # 步骤 3：贪心双指针检查“a 是否是 b 的保序子序列”，同时限制 b 中插进来的多余项只能是 "u" 或短文本 "t"。
    i, label = 0, 0
    for t in b:
        if i < len(a) and t == a[i]:      # 精准命中当前期待的旧 token，推进指针
            i += 1
        elif t[0] == "t":                 # 多出来的文本：累加字数（稍后校验是否 <= 400）
            label += len(t[1])
        elif t[0] != "u":                 # 多出来的既不是文本也不是 user 外壳（即 "o"），立即判为非纯看图
            return None
    # i < len(a) 说明有旧 token 被删除、篡改或重排；label 超限说明夹带了大段非标签文本。
    if i < len(a) or label > VIEW_LABEL_CHARS:
        return None
    return [image_size(d) for d in added]


# ---- 自愈清洗与消息构造工具 ------------------------------------------------------------------------------------ #
# 原地替换 Responses 格式中的所有 `input_image` 为简短文本占位符。
# 动机：一旦某张坏图/不支持的图片进到 transcript，后续每一次请求甚至崩溃恢复都会继续被 API 拒绝（“毒化历史”）；
# 用文本占位符替换既能解除毒化，又能明确告诉模型图片为何不见了。
def strip_image_parts(items: list[dict[str, Any]]) -> int:
    """Replace every input_image part in *items* with a short text stand-in. Returns how many were removed."""
    removed = 0
    for it in items:
        content = it.get("content")
        if not isinstance(content, list):
            continue
        kept: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image":
                removed += 1
                kept.append({"type": "input_text", "text": "[harness] an attached image was removed because the API "
                                                           "rejected it as invalid image data]"})
            else:
                kept.append(part)
        it["content"] = kept
    return removed


# 原地删除 Responses 格式中的所有 `reasoning` item（`items[:] = kept` 保持外部列表引用不变）。
# 用于跨模型切换（如 `/model`）或 API 拒绝历史加密思考块时的自愈清理。
def strip_reasoning_items(items: list[dict[str, Any]]) -> int:
    """Remove every reasoning item from *items* in place. Returns how many were removed."""
    kept = [it for it in items if it.get("type") != "reasoning"]
    removed = len(items) - len(kept)
    items[:] = kept
    return removed


def dev_message(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def user_message(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": parts}


# 掐中留头尾截断：当工具输出超过 `tool_output_max_chars` 时，保留前半与后半，中间替换为省略提示与完整落盘路径。
# 为什么截断中间而不是截断末尾：命令行输出最关键的信息通常集中在开头（配置、首条报错）和末尾（测试汇总、
# 最终异常堆栈）；同时在省略标记中给出 `full_path`，模型随时可以用 `bash`（如 sed/tail/grep）按需精读完整文件。
def truncate_middle(text: str, limit: int, full_path: str | None) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    removed = len(text) - head - tail
    where = f"; full output: {full_path}" if full_path else ""
    return text[:head] + f"\n…[{removed} chars truncated{where}]…\n" + text[-tail:]


# ---- API 错误建模、分类提取与重试判定 -------------------------------------------------------------------------- #
# 表示一次“最终失败”的模型调用（已放弃重试或不可重试）。
# 约定：`status == 0` 表示连接层未拿到任何 HTTP 响应（断网、DNS、拒连、超时）；`status > 0` 表示拿到 HTTP 状态码
# （注：`status == 200` 可能是 SSE 流建立后在流体内收到 `StreamFailure` 或无法解析的脏响应）；`retried_s` 记录累计等待秒数。
class ModelError(Exception):
    """An API call that failed for good. *status* 0: no answer at all (the connection, not the service)."""

    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:2000]}" if status else body[:2000])
        self.status = status
        self.body = body
        self.code = _auth.error_code(body)
        self.retried_s = 0.0

    # 判断该错误是否归因于“刚编辑过的 transcript.json 不合法”，从而允许 run_turn() 自动回滚到 last_good 底片：
    # - HTTP 400：绝大多数上游把非法对话历史都报 400，直接视作拒收编辑（注意 effort 校验错在 run_turn 里更早拦截）；
    # - HTTP 422：许多代理/服务端用 422 报任意参数 schema 错（包括 tool 定义或模型设置错），因此必须同时命中
    #   `messages[i]`/`input[i]` 路径定位与缺字段/类型错等关键词才回滚，避免误回滚无辜的上下文编辑；
    # - HTTP 200 流内错误：部分网关先返回 HTTP 200 建立 SSE，再在流事件里报 tool call/output 不配对校验错，
    #   此处精准捕获，让模型破坏了工具配对的编辑也能自动回滚。
    def rejects_transcript_edit(self) -> bool:
        if self.status == 400:
            return True
        if self.status == 422:
            # Only content-schema diagnostics identify the edited history, not tool definitions or model settings.
            message = error_detail(self.body)
            return bool(re.search(r"\b(?:messages|input)(?:\[\d+\]|\.\d+)(?:\.content)?(?=\s|:|$)", message, re.I)
                        and re.search(r"\b(?:missing field|invalid type|unknown variant|unknown field)\b",
                                      message, re.I))
        # A gateway can accept the HTTP request and reject its tool history inside the stream.
        if self.status != 200 or self.code not in ("validation_error", "invalid_request_error"):
            return False
        message = error_detail(self.body)
        return ("no tool call found for function call output" in message.lower()
                or bool(UNPAIRED.search(message)))


# 判断错误响应体是否明确指出“输入图片数据非法”。
# 审慎边界：服务端偶尔会因为短暂故障报泛化的 "could not process image"，所以仅当错误码明确为
# `invalid_request_error` 且整句精确匹配 `could not process (the )?image` 时，才当作永久性坏图；
# 否则只认明确的 invalid_image / normalization / decode 错误，防止把瞬态服务抖动误判为坏图而清空用户图片。
def image_input_error(body: str) -> bool:
    """Some gateways report image validation as an HTTP 200 stream with an unknown error code."""
    # A generic processing failure can also be transient. Only treat an explicit input rejection as permanent.
    if _auth.error_code(body) == "invalid_request_error" and re.fullmatch(
            r"could not process (?:the )?image[.!]?", error_detail(body), re.I):
        return True
    return bool(re.search(r"input_image image_url normalization error|\binvalid_image(?:_[a-z]+)?\b|"
                          r"\binvalid image\b|\bimage data\b.*\b(?:invalid|valid image|decode)\b", body, re.I))


# 将各类底层网络/流异常翻译成清晰的人类可读原因（而非难以理解的 Python repr），
# 供重试日志、UI 提示与最终 failure_text() 共用。
def _connection_problem(exc: BaseException | None) -> str:
    """What went wrong with a connection, in words rather than an exception's repr."""
    if isinstance(exc, StreamInterrupted):
        return "the connection was cut before the reply was finished"
    if isinstance(exc, _providers.StreamStalled):
        return f"the service did not answer in time ({exc})"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "the service did not answer in time"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ConnectionRefusedError):
            return "the connection was refused (is the service running at that address?)"
        if isinstance(reason, socket.gaierror):
            return "the service's address could not be found (DNS); check the network or api_base"
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "the service did not answer in time"
        return f"could not reach the service: {reason}"
    if isinstance(exc, (ConnectionError, http.client.HTTPException)):
        return f"the connection failed ({type(exc).__name__}: {exc})" if str(exc) else "the connection failed"
    return str(exc) if exc else "no answer"


# 本机回环地址连接被拒时的最大快速尝试次数：如果本地网关/Ollama 根本没启动，无限等下去也不会自己启动，
# 试 3 次即快速报错提示用户启动本地服务或核对端口。
LOCAL_REFUSED_TRIES = 3          # attempts at an address on this machine that refuses, before the turn says so


# 判断异常是否是“访问本机地址（localhost / 127.x / ::1 / 0.0.0.0）时遭遇 ConnectionRefused”。
# 同时兼容 macOS (errno 61) 与 Linux (errno 111) 的字符串错误形式（部分 SDK 包装异常不会保留原始异常类）。
def refused_here(exc: BaseException, api_base: Any) -> bool:
    """A connection refused by an address on this machine (localhost, 127.x, ::1): nothing listens there."""
    from urllib.parse import urlparse
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    refused = isinstance(reason, ConnectionRefusedError) or "connection refused" in str(exc).lower() \
        or "errno 61" in str(exc).lower() or "errno 111" in str(exc).lower()
    host = (urlparse(str(api_base or "")).hostname or "").lower()
    return refused and (host in ("localhost", "::1", "0.0.0.0") or host.startswith("127."))


# 从混乱的 API 错误响应体中抽取最核心的一句话可读诊断：
# 兼容 OpenAI/Anthropic `{"error": {"message": ...}}`、Google 列表包装 `[{"error": ...}]`、
# FastAPI `{"detail": ...}`、OAuth `error_description`，以及 Cloudflare/Nginx 返回的 HTML 错误页（提取 `<title>`
# 或剥除标签后截断）。提取出的字符串还会再经 `_innermost()` 剥掉网关嵌套包装。
def error_detail(body: str) -> str:
    """The message inside a service's error body: {"error": {"message"}} (OpenAI, Anthropic, most gateways), a list
    of those (Google), {"message"} or {"detail"}; an HTML page by its title; anything else as it came, cut short."""
    text = (body or "").strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        inner = data.get("error", data)
        if isinstance(inner, str):
            return _innermost(inner)
        if isinstance(inner, dict):
            for key in ("message", "detail", "error_description"):
                if isinstance(inner.get(key), str) and inner[key].strip():
                    return _innermost(inner[key])
        if isinstance(data.get("detail"), str):
            return _innermost(data["detail"])
    title = re.search(r"<title>(.*?)</title>", text, re.I | re.S)
    if title:
        return title.group(1).strip()[:200]
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()
    return text[:400] or "no details"


# “剥洋葱”解包网关内嵌 JSON：像 LiteLLM 这类代理常把上游完整 JSON 报错拼进自己的字符串消息里，
# 用 `JSONDecoder().raw_decode` 从首个 `{` 开始精准提取嵌入式 JSON 对象（忽略尾随杂文字），
# 再递归交回 `error_detail()` 拿到真正有用的上游根因，同时保留原始完整响应体在 calltrace 中备查。
def _innermost(message: str) -> str:
    """A gateway (LiteLLM, say) puts the service's whole error body inside its own message: "litellm.APIError: …
    {"error": {"message": "You have exceeded your monthly quota"}} … model group failed". The service's message is
    the one that says what is wrong."""
    start = message.find("{")
    if start >= 0:
        try:
            inner, _ = json.JSONDecoder().raw_decode(message[start:])
        except ValueError:
            inner = None
        if isinstance(inner, (dict, list)):
            deeper = error_detail(json.dumps(inner))
            if deeper != "no details" and not deeper.startswith("{"):
                return deeper
    return re.sub(r"\s+", " ", message).strip()[:400]


# 带 ±10% 随机抖动（jitter）的指数退避：防止多并发会话在服务端恢复瞬间同时惊群打爆接口；
# `min(attempt, 32)` 防止极端重试次数导致指数幂溢出。
def retry_delay(attempt: int) -> float:
    return RETRY_DELAY_S * 2 ** min(attempt, 32) * random.uniform(0.9, 1.1)


# 区分“真正的网络连接失败（断网/DNS 不可解析/路由不可达）”与“已连上但超时/协议错”：
# 命中者才进入第 3 层无上限断网重连（`unbounded_connection_retries`），等待 Wi-Fi/VPN 恢复而无需用户重新发消息。
def connection_failure(exc: BaseException) -> bool:
    cause = getattr(exc, "reason", exc)
    return isinstance(cause, (ConnectionError, socket.gaierror)) or getattr(cause, "errno", None) in (
        errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH)


# 将 `NETWORK_ERRORS` 捕获到的宽泛 `OSError` 精准收窄为真正的网络/TLS/HTTP 传输异常，
# 确保本地文件权限/磁盘满等非网络 `OSError` 直接冒泡暴露，绝不伪装成网络抖动重试。
def network_error(exc: BaseException) -> bool:
    return connection_failure(exc) or isinstance(exc, (
        urllib.error.URLError, TimeoutError, http.client.HTTPException, ssl.SSLError))


# ---- 内部控制信号与并发异常 ------------------------------------------------------------------------------------ #
class Cancelled(Exception):
    """The person stopped the turn (Agent.cancel from another thread)."""


# 交互式“重试上次失败请求”的令牌：携带 `turn` 号作为乐观并发版本号，
# 防止用户在 UI 点“重试”按钮前另一个进程已经推进了会话，导致误重发过时回合（见 submit -> can_resume）。
class Resume(NamedTuple):
    """Retry this failed model call, not a new message from the person."""
    turn: int


# 另一 FreeHand 进程持有 `.state/session.lock` 时立即抛出（非阻塞 flock），由上层提示用户而非静默覆盖文件。
class SessionBusy(RuntimeError):
    """Another Freehand process is currently running a turn in this session directory."""


# =================================================================================================================== #
# Agent：单个会话的完整状态机与执行内核
#
# 一个 Agent 实例绑定到一个会话根目录 `self.h`（如 ~/.freehand/sessions/<id> 或容器内的 /freehand），
# 负责把配置、transcript 持久化与热编辑、跨进程同步、三层重试、四维计费、bash 工具执行、
# Anthropic Prompt Cache 保活、多线程取消与实时 Steering 全部串成一条闭环。
# =================================================================================================================== #
class Agent:
    # 始终使用当前运行中内核的 VERSION 作为 HTTP User-Agent（而非 meta.json 里可能残留的旧版本号）。
    # Session metadata can retain an older version after an upgrade.
    user_agent = f"freehand/{VERSION}"

    def __init__(self, root: Path = H) -> None:
        # ---- 会话目录树：log/ 给人类与模型读；.state/ 放运行时内部状态底片；outputs/ 放 bash 全量日志 ----
        self.h = root
        self.log_dir = root / "log"
        self.state_dir = root / ".state"
        self.out_dir = self.log_dir / "outputs"
        for d in (self.log_dir, self.state_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)
        # ---- 配置、系统提示词与内存中的原生协议上下文 ----
        self.cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.prompt: str = ""
        self.items: list[dict[str, Any]] = []
        # ---- transcript.json 编辑感知与“未验收编辑回滚保护”状态机 ----
        # transcript_sha：最近一次读写并认可的磁盘 transcript.json 的 SHA-256；若下次检查不相等，即判定发生外部编辑。
        self.transcript_sha: str = ""
        # saved_len / saved_bytes：上次写盘时 self.items 的长度与字节数；
        # 关键用途：当 mid-turn 检测到编辑时，`self.items[self.saved_len:]` 就是本轮尚未落盘的增量尾巴（tail），
        # 用于在加载新 transcript 时不丢失本轮已经产出的模型回复/工具调用/工具结果。
        self.saved_len: int = 0             # number of items in the transcript.json we last wrote
        self.saved_bytes: int = 0           # its size
        # edited_pending：当前内存 transcript 含有“尚未被 API 验收通过”的外部编辑；
        # 只要为 True，save_transcript() 就绝不覆盖 `.state/transcript.last_good.json`，确保 API 拒收时总能回滚。
        self.edited_pending: bool = False   # an edited transcript has not yet been accepted by the API
        # _edit_tail：触发挂起编辑时本轮尚未落盘的尾巴（以及编辑后用户追加的消息）；
        # 若 API 拒绝该次编辑，回滚时拼回 `last_good + _edit_tail`，既撤掉坏编辑又不丢失本轮新消息。
        self._edit_tail: list[dict[str, Any]] = []  # current turn items outside the provisional edit
        # context_est：编辑 transcript 后、下一次 API 返回真实 usage 前的临时上下文 token 估算值。
        self.context_est: int | None = None # the estimated context after an edit, until a request reports usage
        # notes：待在下一次发包前通过 provider.add_note() 注入给模型的运行时通告队列。
        self.notes: list[str] = []          # harness notes queued for the next turn
        # state_loaded：标记 start() 是否已完成初始状态加载；main() 崩溃兜底时据此决定能否安全落盘，
        # 防止尚未 load_state() 就崩溃把空 self.items 覆盖掉磁盘上原有的会话历史！
        self.state_loaded = False           # start() has read the session's transcript and metadata
        # ---- 持久化到 .state/meta.json 的会话全量元数据与账本 ----
        self.meta: dict[str, Any] = {
            "turn": 0, "t0": now(), "status": "running", "finish_summary": None, "model_calls": 0,
            "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "last_context_tokens": 0, "model_latency_s": 0.0, "throttle_waits": 0, "throttle_wait_s": 0.0,
            "tool_calls": 0, "bash_calls": 0, "patches": 0, "images": 0,
            "restarts": 0, "crashes": 0, "transcript_edits": 0, "config_reloads": 0, "prompt_reloads": 0,
            "src_hash": "", "transcript_sha": "", "version": VERSION, "cost_known": True,
            "session_id": uuid.uuid4().hex, "auth": None,
        }
        # ---- 流式事件回调与推理摘要延迟缓冲 ----
        self.stream_listener: Callable[[str, dict[str, Any]], Any] | None = None   # sees every streamed event
        # _pending_summaries：当前单次请求尝试过程中收到的 reasoning summary 片段缓冲；
        # 只有整次请求成功返回后才在 _send_once() 刷进 journal.jsonl，避免重试失败的碎思考污染日志。
        self._pending_summaries: list[str] = []
        # ---- 跨线程取消与竞态防护原语（由 UI 线程调 cancel()，由工作线程检查/注册） ----
        self._cancel = threading.Event()     # set by cancel() from another thread; checked at every step
        # _cancel_lock：保护 `_cancel` 与 `_proc` / `_resp` / `_abort` 句柄注册的原子性，
        # 彻底消灭“cancel() 刚查完句柄为空 -> 工作线程立刻注册了新进程/socket”的经典漏杀竞态。
        self._cancel_lock = threading.Lock() # synchronizes cancel() with _proc / _abort registration
        self._proc: subprocess.Popen | None = None    # the running bash command, so cancel() can kill it
        self._resp: Any = None                         # the open model response, so cancel() can cut it
        # _abort：provider 在建连/TLS 握手阶段注册的底层 socket 强制关闭闭包，使 cancel() 能在响应头到达前就瞬间打断阻塞。
        self._abort: Callable[[], None] | None = None  # cuts the active network socket even before headers arrive
        # ---- 交互式实时 Steering 与消息收件箱 ----
        # _steer：当 OpenAI WebSocket 流支持中途插话时由 provider 挂载的实时发送函数，调用结束置回 None。
        self._steer: Any = None                        # while a steerable call runs: sends a message into it
        self.steerable = False                         # set by an interface someone types into (see Responses)
        # _ws_off：若 WebSocket 传输耗尽重试，设为 True 令本会话后续所有回合永久降级为 HTTPS。
        self._ws_off = False                           # the service refused WebSocket mode: HTTP for the session
        # _inbox：排队待发的用户消息 `(text, images)` 列表，由 `_inbox_lock` 保护；图文必须成对存放以保序。
        self._inbox: list[tuple[str, list[dict[str, Any]]]] = []  # keep each message paired with its images
        self._inbox_lock = threading.Lock()
        # ---- 外部无损调用追踪（与会话目录隔离，模型不可见） ----
        self.trace = _trace.Trace(_trace.trace_dir(root))   # what each call sent and got back; out of the model's view
        self._req: int | None = None                    # the request being sent in this attempt (trace number)
        self._summary = ""                              # the reasoning summary part being streamed
        # ---- Anthropic Prompt Cache 断点追踪与后台保活状态 ----
        # request_ends：最近最多 3 次请求的 messages 长度，供 Anthropic provider 放置最多 3 个稳定缓存断点。
        self.request_ends: list[int] = []               # message counts of the last requests (Claude cache points)
        # _last_wire：上一轮返回 tool_use 时发出的精确请求体深拷贝，仅在执行 bash 工具期间用于发 `max_tokens=0`
        # 保活探测（必须与原前缀逐字节一致，否则反而会花高价重写缓存）；任意不命中或工具结束即失效。
        self._last_wire: dict[str, Any] | None = None  # exact cached prefix, only while running tools
        self._cache_t0 = 0.0                           # 上次缓存写入/刷新的 monotonic 时间戳（用于判断 5 分钟 TTL）
        self._last_cache_tokens = 0                    # 上次命中的缓存 token 总量（用于保活止损经济学核算）
        self._keepalive_off = False                    # 若上游以 400/404/422 拒收 max_tokens=0，则本会话关闭保活
        # ---- 可插拔外部钩子（UI 观测、bash 前置拦截/后置审计、登录指引） ----
        self.observer: Callable[[str, dict[str, Any]], Any] | None = None   # a display: model calls, tools, edits, logs
        self.pre_bash_hook: Callable[[str], str | None] | None = None
        self.post_bash_hook: Callable[[str, int, float], Any] | None = None
        self.log_to_stderr = True
        self.login_hint = "`freehand login`"          # how the person signs in again where they are (ui: /login)
        try:
            self.user = getpass.getuser()
        except Exception:  # noqa: BLE001
            self.user = "the current user"
        self.provider: Any = _providers.get(None)
        self._interactive = True

    @property
    def tools(self) -> list[dict[str, Any]]:
        return tool_specs(self.user, interactive=self._interactive)

    # ---- files -------------------------------------------------------------------------------------------------- #
    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        with open(self.log_dir / "harness.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.log_to_stderr:
            print(line, file=sys.stderr, flush=True)
        self.observe("log", message=msg)

    # 安全通知外部观测者（CLI/Web UI 渲染层）：显示层抛出的任何异常都被吞掉，绝不能中断 Agent 执行。
    def observe(self, kind: str, **data: Any) -> None:
        if self.observer:
            try:
                self.observer(kind, data)
            except Exception:  # noqa: BLE001  (a display problem must never stop the agent)
                pass

    # ---- control from another thread (interactive UI) ------------------------------------------------------------ #
    def reset_cancel(self) -> None:
        with self._cancel_lock:
            self._cancel.clear()

    # 注册/注销当前活跃网络连接的强制中断回调（与 cancel()、tool_bash 注册 _proc 共用一套“双边兜底”协议）：
    # 为什么必须同时在锁内“写句柄 + 读 _cancel”，再在锁外补调 fn()？看一个经典漏杀竞态时间线：
    #   假设没有锁内复查：
    #     t1 [工作线程]: 准备发起 HTTP/WS 请求，刚创建好 _SocketTracker，还没来得及写 self._abort
    #     t2 [UI 线程] : 用户按 Esc 调 cancel() -> 置位 _cancel，看到 self._abort is None，什么也没关就返回了
    #     t3 [工作线程]: 写 self._abort = tracker.abort，随后阻塞在 TCP 建连/TLS 握手/读响应头，永久卡死！
    #   引入 _cancel_lock 后的双边兜底（工作线程与 UI 线程必有一方看见对方）：
    #     - 情况 A（UI 线程先拿锁）：UI 置位 _cancel -> 工作线程随后进锁看到 cancelled=True -> 锁外立刻补调 fn() 断网；
    #     - 情况 B（工作线程先拿锁）：工作线程写好 _abort -> UI 随后进锁拍到非空 abort 快照 -> 锁外立刻调 abort() 断网。
    #   tool_bash() 注册 self._proc 时也采用一模一样的对称写法（锁内写 _proc + 读 _cancel，锁外补 kill_tree）。
    def _set_abort(self, fn: Callable[[], None] | None) -> None:
        with self._cancel_lock:
            self._abort = fn
            cancelled = self._cancel.is_set()
        if fn is not None and cancelled:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    # 跨线程立即终止当前回合（由 UI 线程按 Esc/Stop 或信号处理器调用，与工作线程并发执行）：
    # 1) 为什么“锁内只拍快照、锁外才执行杀进程/断网”？
    #    kill_tree() / abort() 涉及系统调用和 _SocketTracker 内部锁；如果拿着 _cancel_lock 调它们，
    #    既可能和工作线程在 finally 里调 _set_abort(None)/清空 _proc 互相等待，也可能触发锁顺序死锁。
    # 2) 为什么断网有三级路径（abort() -> raw._sock shutdown -> resp.close()）？
    #    - 优先 `abort()`：由 providers._SocketTracker 在建连前就挂上，连 TCP 握手/TLS 阻塞都能瞬间打断；
    #    - 其次 `resp.fp.raw._sock` + `shutdown(SHUT_RDWR)`：在 Python 中，对另一线程正在阻塞 read() 的
    #      urllib 响应直接调 `resp.close()` 往往只是递减引用计数、无法唤醒内核里的阻塞读；
    #      必须对底层 socket 调 shutdown(SHUT_RDWR) 强制让阻塞读立刻抛错返回；
    #    - 最后兜底 `resp.close()`：兼容测试里的 mock 响应对象（没有 fp.raw._sock 属性）。
    def cancel(self) -> None:
        """Stop the running turn: cut the model response, kill the running command; submit() raises Cancelled."""
        with self._cancel_lock:
            self._cancel.set()
            proc, resp, abort = self._proc, self._resp, self._abort
        if proc is not None:
            _osutil.kill_tree(proc)
        if abort is not None:
            try:
                abort()
            except Exception:  # noqa: BLE001
                pass
        elif resp is not None:
            try:
                sock = resp.fp.raw._sock
            except Exception:  # noqa: BLE001
                sock = None
            if sock is not None:
                _osutil.abort_socket(sock)                     # unblocks a read that is waiting on the network
            else:
                try:
                    resp.close()
                except Exception:  # noqa: BLE001
                    pass

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    # 可瞬间打断的休眠：用 `Event.wait(seconds)` 替代 `time.sleep(seconds)`，
    # 即使正处于 60 秒断网重连退避中，用户点取消也能零延迟醒来抛 Cancelled。
    def _sleep(self, seconds: float) -> None:
        if self._cancel.wait(seconds):
            raise Cancelled()

    # 交互式向运行中的会话追加排队消息（UI 线程调用，与工作线程的 send_ws / run_turn 并发）：
    # 核心设计：两套投递通道 + “双写不丢” + “防图片超车”保序不变式！
    #   - 通道 1（常规 _inbox）：任何消息（纯文本或带图）都先无条件进 `_inbox`，等下一次模型调用统一发出。
    #   - 通道 2（实时 _steer）：当 OpenAI WebSocket 流正在跑时，`send_ws` 挂载 `self._steer`，支持中途插话。
    # 1) 为什么走了 `_steer` 还要先 append 进 `_inbox`（“先留底，后确认核销”）？
    #    因为 `steer(text)` 只是“尝试”发给服务端——此时当前响应可能刚好结束、或以 `function_call` 结尾
    #    （`send_ws` 见响应含工具调用会主动结束本轮 WS 先去执行本地工具），或 WebSocket 半途断线重连。
    #    只有等 `send_ws` 真正收到下一段续接响应的 `response.created`，才会把确实被吃掉的文本放进
    #    `resp["_steered"]`，再由 `self.steered()` 从 `_inbox` 精准核销；没被吃掉的自动留在 `_inbox` 里，
    #    下一轮照常发出，做到不丢也不重！
    # 2) 为什么用 `not any(parts for _, parts in self._inbox)` 严防“文本超车图片”？
    #    示例：用户先发 M1 = ("看看这张报错截图", [img1])，live steering 不支持图片，M1 留在 _inbox 等下一轮；
    #    1 秒后用户补发纯文本 M2 = ("重点看第二行红字", [])。如果只看 M2 自己没图就放它走 `_steer`，
    #    模型会先收到“重点看第二行红字”却根本还没看见图！检查整个 `_inbox` 无图才允许走 `_steer`，严格保序。
    # 3) 为什么在 `_inbox_lock` 锁外才调 `steer(text)`？
    #    `steer()` 内部会拿 `send_ws` 的局部锁并做网络 `ws.send_json()`，锁外调用避免网络 IO 拖住收件箱锁。
    def queue_message(self, text: str, images: list[dict[str, Any]] | None = None) -> None:
        """Keep a whole message for the next call. Only text-only messages use the live steering transport."""
        with self._inbox_lock:
            self._inbox.append((text, list(images or [])))
            # Do not let a later text steer overtake an image waiting for the next call.
            steer = self._steer if not any(parts for _, parts in self._inbox) else None
        if steer is not None:
            steer(text)

    # 实时 Steering 的“核销”步骤（由 run_turn 在收到 resp["_steered"] 后调用）：
    # 与 queue_message() 的“先入 _inbox 留底”配对：
    #   - 服务端真正消费并注入续接响应的消息，在此按 `(text, [])` 精确从 `_inbox` 摘除（只摘纯文本项，
    #     绝不会误删恰好同文但带图片的消息），防止下一轮 `take_pending()` 重复发给模型；
    #   - 服务端没来得及消费的消息不会出现在 `texts` 中，自然留在 `_inbox` 里等下一轮正常发送。
    def steered(self, texts: list[str]) -> None:
        """Messages the running response took in mid-turn: out of the inbox, into the journal where they went in."""
        with self._inbox_lock:
            for text in texts:
                if (text, []) in self._inbox:
                    self._inbox.remove((text, []))
        for text in texts:
            self.journal("user", text=text, queued=True, steered=True)
            self.observe("delivered", text=text, steered=True)

    def unqueue(self, text: str) -> bool:
        return self.withdraw_pending(text) is not None

    # 撤回最近一条匹配的排队消息（如用户在 UI 按退格编辑刚排队的待发消息）：
    # 示例（为什么纯文本在 `_steer is not None` 时宁可拒绝撤回）：
    #   假设用户在 WebSocket 生成中途发了纯文本 "改用方案 B"，queue_message() 已把它推给 `steer()` 发上网线。
    #   此时若允许 UI 强行把它从 `_inbox` 删掉，UI 会以为撤回成功，但 200ms 后服务端却按 "改用方案 B" 续写了回复，
    #   造成 UI 与模型上下文脑裂！而带图片的消息一定没走 `_steer`，即使 `_steer` 活跃也仍可安全撤回。
    def withdraw_pending(self, text: str) -> list[dict[str, Any]] | None:
        """Take back the latest matching message. An empty list means text only, None means not withdrawn."""
        with self._inbox_lock:
            for i in range(len(self._inbox) - 1, -1, -1):
                queued, images = self._inbox[i]
                if queued == text:
                    if self._steer is not None and not images:  # the live transport may already have it
                        return None
                    del self._inbox[i]
                    return images
            return None

    def take_pending(self, limit: int | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
        """Take queued messages with their image parts, in delivery order."""
        with self._inbox_lock:
            taken = self._inbox[:limit]
            del self._inbox[:limit]
            return taken

    def take_inbox(self) -> list[str]:
        """The terminal interface's text-only inbox."""
        return [text for text, _ in self.take_pending()]

    # 流式事件统一入口（三大 provider 均会归一化为 Responses 事件名回调到这里）：
    # - 每来一个 chunk 先 `_check_cancel()` 确保快速响应取消；
    # - 推理摘要（reasoning summary）先累积到 `self._summary`，收到 `part.done` 时立刻记入 calltrace，
    #   但只暂存到 `_pending_summaries` 而不立刻写 `journal.jsonl`：如果这次流半途断线触发重试，
    #   失败尝试的半截思考不会残留到对话历史日志里（见 _send_once() 成功后的刷盘）。
    def _on_stream(self, kind: str, data: dict[str, Any]) -> None:
        self._check_cancel()
        if kind == "response.reasoning_summary_text.delta":
            self._summary += str(data.get("delta") or "")
        elif kind == "response.reasoning_summary_part.done" and self._summary:
            self.trace.note(self._req, "summary", text=self._summary)
            # A failed attempt's thoughts must not reappear after reloading the conversation.
            self._pending_summaries.append(self._summary[:20000])
            self._summary = ""
        if self.stream_listener:
            self.stream_listener(kind, data)
        self.observe("stream", event=kind, data=data)

    def journal(self, kind: str, **fields: Any) -> None:
        rec = {"ts": round(now(), 3), "turn": self.meta["turn"], "kind": kind, **fields}
        with open(self.log_dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 启动时加载 config.json（若不存在则写入 DEFAULT_CONFIG）：
    # - 容错：配置文件被改坏时不崩溃，保留旧配置并向模型发一条 harness note 提醒修复；
    # - `progress_updates` 用 `type(...) is not bool` 严格校验，避免字符串 `"false"` 被 Python 当成真值开启；
    # - `api_key_env` 特判：如果用户自己的 config.json 里没有显式指定 `api_key_env`，不能继承 DEFAULT_CONFIG 的
    #   `OPENAI_API_KEY`（否则指向自定义网关或 Anthropic 时会误发 OpenAI key！），而是置 None 交给 `providers.key_env()`
    #   根据 `api_base` 自动推断对应厂商的环境变量。
    def load_config(self) -> None:
        p = self.h / "config.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raw = write_json(p, DEFAULT_CONFIG)
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("config.json must be a JSON object")
            if "progress_updates" in data and type(data["progress_updates"]) is not bool:
                raise ValueError("progress_updates must be true or false")
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"[harness] config.json is not valid JSON ({exc}); the previous settings stay in effect.")
            return
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(data)
        if not data.get("api_key_env"):
            # Not DEFAULT_CONFIG's OPENAI_API_KEY for a config that names none: key_env() decides, by the address.
            cfg["api_key_env"] = None
        self.cfg = cfg

    # 加载 prompt.md 并做两处运行时占位符注入：
    # 1. `{transcript_path}` -> 当前会话 transcript.json 的真实绝对路径（告知模型如何编辑自身上下文）；
    # 2. `{image_part}` -> 当前 provider 原生格式的图片块示例（切 API 后重载 prompt 即可教新模型正确贴图）；
    # 3. 若显式开启 `progress_updates is True`，追加静默进度沟通指令（见 progress.py）。
    def load_prompt(self) -> None:
        p = self.h / "prompt.md"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raw = b"You are a coding agent.\n"
            p.write_bytes(raw)
        # The prompt names the transcript by its real path, wherever this session lives, and an image in the words of
        # the API whose format transcript.json is in.
        self.prompt = (raw.decode("utf-8").replace("{transcript_path}", str(self.h / "transcript.json"))
                       .replace("{image_part}", self.provider.image_part))
        if self.cfg.get("progress_updates") is True:
            self.prompt += _progress.PROMPT

    # 交互式跨协议切换模型（例如会话中途用 `/model` 从 GPT Responses 切到 Claude Messages）：
    # 关键步骤与防坑顺序：
    # 1. 先采纳用户在切换前对 transcript.json 的任何离线编辑；
    # 2. 先 `_images.capture(self)` 冻结本地图片路径，再调用 `_providers.convert()` 将整个历史转为目标 API 的原生格式
    #    （同时剥离旧模型的加密 reasoning，因为密文思考只对产出它的那个模型/厂商验签通过）；
    # 3. 关闭旧 provider 连接（如 WebSocket），实例化新 provider 并 `load_prompt()` 更新 `{image_part}` 模板；
    # 4. 清空旧协议专属缓存状态：`request_ends`（Claude 断点）、`_last_wire`/`_keepalive_off`、`edited_pending`/`_edit_tail`；
    # 5. 若已有历史对话，追加一条切模型说明 note、记 journal，并立即持久化新格式的 transcript 与 meta。
    def switch_api(self, model: str, provider: str, **settings: Any) -> None:
        """Interactive, between turns: move the session to another API (a /model pick of a model that another API
        serves, e.g. Claude after GPT through one gateway). transcript.json is converted to that API's format, earlier
        reasoning is left out (it only verifies for the model that wrote it), and the model is told."""
        self.load_transcript_if_edited(when="between turns")
        old = self.provider.name
        items = _providers.convert(_images.capture(self), old, provider)
        if items is None:
            raise ValueError(f"a session cannot move from {old} to {provider}; start a new one with /new")
        before, previous = len(self.items), self.cfg.get("model")
        self.items = items
        self.cfg.update(model=model, provider=provider, **settings)
        if hasattr(self.provider, "close"):
            self.provider.close()
        self.provider = _providers.get(provider)
        self.load_prompt()                               # the image note names the new format
        self.request_ends = []
        self._last_wire, self._keepalive_off = None, False
        self.edited_pending = False
        self._edit_tail.clear()
        if before:
            self.notes.append(f"[harness] the person switched the model from {previous} to {model}. "
                              f"{self.h / 'transcript.json'} was converted to the "
                              f"{_providers.FORMAT_NAMES.get(provider, provider)} API format; earlier reasoning could "
                              f"not be carried over.")
            self.journal("api_switch", model=model, before=old, after=provider, items_before=before,
                         items_after=len(items))
            self.save_transcript()
            self.save_meta()

    # 注入一条运行时系统提示给模型，具体承载角色交给当前 provider 决定（Responses 用 developer message，
    # Claude 视支持度用 mid-conversation system 或 user text，Chat Completions 用 user text）。
    def append_note(self, text: str) -> None:
        """A harness note to the model: a developer message, on Claude a mid-conversation system message where the
        model takes one (else user text), on Chat Completions user text."""
        self.provider.add_note(self, text)

    # 将累积的多条运行时 note 合并为单条消息刷入 transcript（避免连续追加多条碎消息破坏某些 API 的角色交替约束）。
    def flush_notes(self) -> None:
        if self.notes:
            self.append_note("\n".join(self.notes))
            self.notes = []

    # 工具调用配对修复器（不变式 2 的核心实现）：
    # 如果进程在执行 bash 期间崩掉，重启后 transcript 末尾会留下“有 tool_call 无 tool_result”的孤立调用，
    # 任何主流 API 都会以 400 拒绝此类历史。这里用合成错误文案 `NO_RESULT` 补齐缺失结果，并告知模型按需重跑。
    def repair_tool_pairs(self) -> int:
        """Give tool calls left without a result (a crash mid-turn) an error result, so the next request is valid."""
        added = self.provider.pair_calls(self.items, NO_RESULT)
        if added:
            self.notes.append(f"[harness] {added} tool call(s) had no result because the agent process stopped "
                              "before they returned; each got an error result. Re-run them if still needed.")
            self.journal("tool_result_repair", added=added)
            self.save_transcript()
            self.save_meta()
        return added

    # ---- classifier refusals ------------------------------------------------------------------------------------- #
    # 安全分类器拒答检测与零污染止损：
    # 同时识别顶层 `resp["refusal"]`（如 Anthropic `stop_reason == "refusal"`）与 OpenAI Responses 的
    # `content[].type == "refusal"` 块。一旦命中：绝不把响应内容写入 transcript、绝不执行其中附带的任何工具调用、
    # 绝不重试也不切换备选模型，仅记日志与 trace 后立即终止本轮并返回给用户清晰提示。
    def handle_refusal(self, resp: dict[str, Any]) -> str | None:
        """A response that a safety classifier stopped ends the turn: none of it is
        kept in the transcript or run, and the request is not retried or sent to another model. Returns what the
        person is told, or None when the response is not a refusal."""
        details = resp.get("refusal")
        output = resp.get("output")
        if details is None and isinstance(output, list):
            for item in output:
                if item.get("type") == "message" and any(
                        part.get("type") == "refusal" for part in item.get("content") or []):
                    details = {"type": "refusal"}
                    break
        if details is None:
            return None
        category = details.get("category") if isinstance(details, dict) else None
        self.journal("refusal", details=details, discarded_blocks=len(resp.get("output") or []))
        self.trace.note(self._req, "refusal", category=category, discarded_blocks=len(resp.get("output") or []))
        self.log(f"classifier refusal [{category or 'unknown'}] on {self.cfg['model']}: stopped")
        return ("the model's safety classifier declined this turn" + (f" ({category})" if category else "")
                + "; nothing from that response was kept or run")

    # =============================================================================================================== #
    # Transcript 持久化、热编辑采纳、跨进程同步与崩溃恢复（本文件最精妙的状态机）
    # =============================================================================================================== #

    # 将内存中的 self.items 原子落盘到 transcript.json，并按需刷新“最后一次安全底片” transcript.last_good.json。
    # 关键细节：
    # 1. `_images.capture(self)` 先把任何本地路径图片冻结进 `image-blobs/<sha256>`（避免后续文件被删或修改后
    #    发包失败/上下文失真），transcript.json 只保存 `freehand-image:<sha256>` 稳定引用；
    # 2. 将 `edited_pending` 与 `_edit_tail` 一起同步到 `self.meta`（待 save_meta 落盘），这样即使挂起编辑还没发
    #    给 API 就崩溃重启，load_state() 依然知道当前处于未验收状态且回滚时不会丢掉 `_edit_tail`；
    # 3. 铁律：`good and not self.edited_pending` 时才覆盖 `transcript.last_good.json`——崩溃收尾（good=False）
    #    和尚未经过 API 验货的编辑（edited_pending=True）绝不允许污染安全底片！
    def save_transcript(self, good: bool = True) -> None:
        if hasattr(self, "provider"):
            self.items = _images.capture(self)
        self.meta["transcript_edit_pending"] = self.edited_pending
        if self.edited_pending and self._edit_tail:
            self.meta["transcript_edit_tail"] = self._edit_tail.copy()
        else:
            self.meta.pop("transcript_edit_tail", None)
        raw = write_json(self.h / "transcript.json", {"items": self.items})
        self.saved_bytes = len(raw)
        self.transcript_sha = sha(raw)
        self.saved_len = len(self.items)
        self.meta["transcript_sha"] = self.transcript_sha
        # An edited transcript becomes "last good" only once the API has accepted it; a crashed turn never does.
        if good and not self.edited_pending:
            shutil.copyfile(self.h / "transcript.json", self.state_dir / "transcript.last_good.json")

    # 检测并采纳外部（模型在 bash 中或人类在编辑器中）对 transcript.json 的热修改。
    # 三个调用时机：
    #   - when="between turns"  ：回合间人类用编辑器或 `/context` 改了文件（此时 tail 通常为空）；
    #   - when="before the call"：每轮发包前兜底检查；
    #   - when="mid-turn"       ：本轮 bash 工具刚执行完（最复杂！模型常在这里裁剪旧历史或贴截图）。
    #
    # 先用一张“mid-turn 内存 vs 磁盘快照图”理解下面所有变量（old / tail / items / extra）：
    #   上一轮落盘时（saved_len = 3）：
    #     磁盘 transcript.json = [U1, A1, T1]                <-- 即 old = self.items[:3]
    #   本轮模型回复并跑完 bash 后（尚未 save_transcript）：
    #     内存 self.items      = [U1, A1, T1, | A2, C2, R2]  <-- 竖线右边即本轮未落盘增量 tail = [A2, C2, R2]
    #   模型在刚才的 bash 里直接改写了磁盘 transcript.json（模型看不到内存里的 A2/C2/R2），得到新列表 items。
    #   本函数核心职责：把“磁盘上的新编辑 items”与“内存里本轮的新产出 tail”安全合并，同时留好 API 拒收时的回滚底牌。
    def load_transcript_if_edited(self, when: str = "before the call") -> None:
        """Adopt an edited transcript.json and keep the current turn's unsaved output. An append-only image edit
        follows that output so it preserves the conversation prefix of reasoning already generated."""
        p = self.h / "transcript.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            return
        # 1) O(1) 哈希快检：磁盘内容与上次读写时完全一致，说明无人编辑，直接跳过。
        if sha(raw) == self.transcript_sha:
            return
        # 切出本轮尚未落盘的内存尾巴（如上例中的 [A2, C2, R2]；between turns 时通常为 []）。
        tail = self.items[self.saved_len:]
        # 2) JSON 损坏容错：若改坏了语法/结构，不崩溃，继续沿用内存里的旧历史并通知模型。
        #    注意一定要把 transcript_sha 更新为这份坏文件的 sha(raw)：否则后续每一轮都会再次命中
        #    `sha(raw) != self.transcript_sha`，对同一份坏文件反复刷屏报错，直到磁盘再次被改动才重试。
        try:
            items = self._transcript_items(raw)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"[harness] transcript.json was edited but could not be loaded ({exc}); the previous transcript is used.")
            self.transcript_sha = sha(raw)
            return
        before, bytes_before = self.saved_len, self.saved_bytes
        old = self.items[:before]
        # 回合间人类编辑默认不当作“模型看图”，直接记为普通编辑；mid-turn / before the call 才走 viewed_images 识别。
        viewed = viewed_images(old, items) if when != "between turns" else None
        # 3) 判定是否命中 `append_view`（mid-turn 纯尾部贴图的 Prompt Cache 保护优化）：
        #    条件：mid-turn + 完整保留旧前缀 `items[:before] == old` + 末尾多出的 `extra` 非空且全为纯图文 user 消息。
        #    对照两种合并路径（承接上面的例子：old=[U1,A1,T1], tail=[A2,C2,R2]）：
        #      - 场景 A（普通裁剪，模型删掉了 T1）：
        #          磁盘 items = [U1, A1] -> append_view = False
        #          合并结果 items + tail = [U1, A1, A2, C2, R2]（既采纳裁剪，又保住本轮刚跑完的 A2/C2/R2）。
        #      - 场景 B（模型在 bash 截了图并追加到磁盘文件末尾）：
        #          磁盘 items = [U1, A1, T1, U_img]，extra = [U_img] -> append_view = True！
        #          * 如果错误地走 items + tail -> [U1, A1, T1, U_img, A2, C2, R2]：
        #            U_img 硬插在 T1 和 A2 中间，既立刻击穿 [U1..R2] 的 Prompt Cache 前缀，
        #            又造成因果倒置（截图出现在“执行截屏的 bash 命令 C2”之前）！
        #          * 改走 self.items + extra  -> [U1, A1, T1, A2, C2, R2, U_img]：
        #            既 100% 保住已生成前缀的 Prompt Cache，又让截图自然排在截屏结果 R2 之后！
        extra = items[before:]
        append_view = (when == "mid-turn" and bool(extra) and items[:before] == old
                       and all(_image_message(item) for item in extra))
        self.trace.edit(self.meta["turn"], when, old, items)
        # 4) 记录回滚尾巴 `_edit_tail`（仅在“首次进入挂起编辑”时记录，绝不覆盖！）：
        #    示例：首次编辑把历史改坏了，记下原始 `_edit_tail = [A2, C2, R2]` 并置 `edited_pending = True`；
        #    若在发给 API 验收之前又发生了第二次编辑（此时 tail 可能已为空），若覆盖 `_edit_tail` 就会把
        #    原始待保底的 [A2, C2, R2] 冲掉，一旦 API 拒收，回滚 `last_good + _edit_tail` 就会丢消息。
        if not self.edited_pending:
            self._edit_tail = tail
        self.items = self.items + extra if append_view else items + tail
        self.transcript_sha = sha(raw)
        # 5) 维护 `saved_len` 边界（同样按是否 append_view 分叉）：
        #    - 非 append_view：self.items = items(2项) + tail(3项)，把 saved_len 更新为 len(items)=2（磁盘现状）。
        #      这样若在下次 save_transcript() 前又发生第二次编辑，`self.items[2:]` 切出来的仍是那 3 项 tail，
        #      不会把旧内容误算进 tail 导致重复拼接。
        #    - append_view：此时磁盘是 [U1,A1,T1,U_img](4项)，内存是 [U1,A1,T1,A2,C2,R2,U_img](7项)，前缀已错位；
        #      若把 saved_len 改成 4，就会错把 A2 当作已落盘旧前缀！保持 saved_len=3 不动，等 run_turn
        #      几行后调用 save_transcript() 统一落盘重新对齐即可。
        if not append_view:
            # What the file now holds, so that a second edit before the next save takes only the items added after it.
            self.saved_len, self.saved_bytes = len(items), len(raw)
        # 6) 标记挂起编辑（在 API 真正接受本次请求前，save_transcript() 绝不会覆写 transcript.last_good.json）。
        self.edited_pending = True
        self.meta["transcript_edits"] += 1
        kept = f"; the {len(tail)} items of the current turn were appended after them" if tail and not append_view else ""
        self.notes.append(f"[harness] loaded your edited transcript.json ({before} -> {len(items)} items{kept}).")
        # 7) 估算编辑后上下文 token 数：若发包前连续编辑两次，第二次以第一次的估算值 `context_est` 为基数接力缩放，
        #    直到下一次真实 API 响应返回 usage 后由 account() 清空 `context_est`。
        # tokens: the context before the edit (the last request's real input, or the previous edit's estimate when
        # two edits come before the next request), and an estimate of the edited context until the next request
        t0 = self.context_est or int(self.meta.get("last_context_tokens") or 0)
        t1, i0, i1 = estimate_tokens(t0, old, items)
        self.context_est = t1
        self.journal("transcript_edit", when=when, items_before=before, items_after=len(items), tail=len(tail),
                     bytes_before=bytes_before, bytes_after=len(raw), tokens_before=t0 or None, tokens_after_est=t1,
                     images_before=i0, images_after=i1, viewed=viewed)
        self.observe("transcript_edit", when=when, before=before, after=len(items), bytes_before=bytes_before,
                     bytes_after=len(raw), tokens_before=t0 or None, tokens_after_est=t1, images_before=i0,
                     images_after=i1, viewed=viewed)

    # 双哈希跨进程同步协议（在持有 `_session_lock` 后调用，用于区分“他进程推进” vs “人工编辑”）：
    # 场景：终端 CLI（进程 A）和浏览器 Web UI（进程 B）同时打开同一个会话目录，初始哈希均为 H0。
    # 看三种磁盘状态对照表（记本进程内存哈希 = mine，meta.json 里哈希 = theirs，磁盘 transcript.json 哈希 = disk_sha）：
    #   1) 无人改动：mine == H0, theirs == H0, disk_sha == H0
    #      -> `theirs == mine`，直接返回 False（无需同步）。
    #   2) 进程 B 跑完了一轮：进程 B 会通过 save_transcript() + save_meta() 把两处一起更新为 H1：
    #      mine == H0, theirs == H1, disk_sha == H1（theirs != mine 且 disk_sha == theirs）
    #      -> 确认是“合法的另一 FreeHand 进程推进了会话”，调用 load_state() 静默追平并返回 True，
    #         不会误触发 transcript_edit 审计，也不会把正常新回合标记为待回滚的 edited_pending！
    #   3) 人类用编辑器改了 transcript.json（或进程 B 推进到 H1 后，人类又手改成了 H2）：
    #      - 人类直接改：mine == H0, theirs == H0, disk_sha == H2 -> `theirs == mine` 返回 False；
    #      - B 推进后人类又改：mine == H0, theirs == H1, disk_sha == H2 -> `disk_sha != theirs` 返回 False！
    #      -> 两种情况均交由紧随其后的 `load_transcript_if_edited()` 按“人工编辑”审计并开启回滚底片保护。
    def sync(self) -> bool:
        """Between turns: take up what another Freehand process did with this session since this one last saved it
        (the terminal and the browser both open on it). That process saved its transcript and, with it, its hash in
        meta.json; a person's edit of transcript.json leaves meta.json as it was, and is taken up as an edit."""
        disk = read_json(self.state_dir / "meta.json", None)
        theirs = disk.get("transcript_sha") if isinstance(disk, dict) else None
        if not theirs or theirs == self.transcript_sha:
            return False
        try:
            if sha((self.h / "transcript.json").read_bytes()) != theirs:
                return False
        except FileNotFoundError:
            return False
        self.load_state()
        self.context_est = None
        return True

    def save_meta(self) -> None:
        self.meta["elapsed_s"] = round(now() - self.meta["t0"], 1)
        write_json(self.state_dir / "meta.json", self.meta)

    # 校验并解包 transcript.json：同时兼容标准 `{"items": [...]}` 对象格式与裸数组 `[...]` 简写格式，
    # 并强校验每一项都必须是 dict，避免把格式错乱的编辑放进主循环导致深层 AttributeError。
    @staticmethod
    def _transcript_items(raw: bytes) -> list[dict[str, Any]]:
        data = json.loads(raw.decode("utf-8"))
        items = data["items"] if isinstance(data, dict) else data
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ValueError("expected {\"items\": [ {...}, ... ]}")
        return items

    # 崩溃后反推最大已用 turn 号（当 meta.json 缺失、损坏或尚未更新 turn 就崩掉时调用）：
    # 同时扫描 `log/outputs/tNNN_cK.txt` 文件名与 `log/journal.jsonl`（逐行容错，容忍最后一行因中途崩掉被截断），
    # 取两者最大值，确保恢复后新回合的 turn 编号单调递增，不会覆写崩溃前已落盘的工具输出文件。
    def _recover_turn(self) -> int:
        # A crash can leave an output on disk before the corresponding journal entry or counter update.
        last = 0
        for path in self.out_dir.iterdir():
            match = re.fullmatch(r"t([0-9]+)_c[0-9]+\.txt", path.name)
            if match:
                last = max(last, int(match[1]))
        journal = self.log_dir / "journal.jsonl"
        if journal.is_file():
            with journal.open("rb") as records:
                for line in records:
                    try:
                        record = json.loads(line)
                    except (ValueError, RecursionError):  # The last write may have been interrupted.
                        continue
                    if isinstance(record, dict) and type(record.get("turn")) is int:
                        last = max(last, record["turn"])
        return last

    # 从磁盘恢复既有会话状态（用于启动续跑或 sync() 跨进程追平）：
    # 四重防线保证崩溃恢复不丢状态、不造假账：
    # 1. meta.json 缺或 turn 非法时调用 `_recover_turn()` 从日志与输出文件名反推 turn；
    # 2. 恢复挂起编辑标志 `edited_pending` 与 `_edit_tail`（挂起编辑尚未验收时重启仍具备回滚能力）；
    # 3. 若磁盘 `transcript.json` 损坏无法解析，自动回退加载 `.state/transcript.last_good.json`，并把
    #    `transcript_sha` 置空（这样若损坏文件仍在磁盘上，下次加载前可感知状态差异）；
    # 4. 诚实计费不变式：如果已有对话历史 `self.items` 但 meta.json 丢失了 `cost_usd` 字段（崩溃发生在首轮
    #    save_transcript 之后、save_meta 之前），绝不能默认花费是 $0，必须强制标记 `cost_known = False`，
    #    防止绕过 `max_cost_usd` 预算门禁！
    def load_state(self) -> bool:
        """Resume after a restart. Returns True when a previous state existed."""
        meta = read_json(self.state_dir / "meta.json", None)
        if not isinstance(meta, dict):
            meta = {}
        self.meta.update(meta)
        if type(meta.get("turn")) is not int or meta["turn"] < 0:
            self.meta["turn"] = self._recover_turn()
        self.edited_pending = bool(self.meta.get("transcript_edit_pending"))
        self._edit_tail = list(meta.get("transcript_edit_tail", ())) if self.edited_pending else []
        p = self.h / "transcript.json"
        if not p.exists():
            return bool(meta)
        raw = _osutil.read_bytes(p)
        try:
            self.items = self._transcript_items(raw)
            self.transcript_sha = sha(raw)
        except (ValueError, KeyError):
            good = self.state_dir / "transcript.last_good.json"
            self.items = self._transcript_items(_osutil.read_bytes(good))
            self.transcript_sha = ""
        self.saved_len = len(self.items)
        # A crash can leave the conversation on disk before its counters. Missing spend isn't zero spend.
        if self.items and "cost_usd" not in meta:
            self.meta["cost_known"] = False
        return bool(meta or self.items)

    # =============================================================================================================== #
    # 模型调用与三层重试状态机 + 四维计费与预算门禁
    #
    # 三层重试分工概览：
    #   Layer 1（_send_request / request_max_retries，默认 4 次）：
    #     消化单次 HTTP 请求层的瞬态失败——5xx 服务端错误与响应首包前的瞬态网络抖动；
    #     遇到 SSL 证书错、5xx 上下文溢出（如 Apple fm serve）、非重试错误码或本机拒连（3 次）直接跳出。
    #   Layer 2（call_model / stream_max_retries，默认 5 次）：
    #     消化流式传输建立后的中断（StreamInterrupted / StreamStalled）、流内可重试错误（StreamFailure）、
    #     408/409、限流 429、以及带 Retry-After 建议的 429/5xx；还包含 1 次脏 JSON 容错。
    #     若 WebSocket 耗尽全部 stream_max_retries，永久降级 HTTPS（_ws_off=True）并重置 retries 给 HTTPS 完整预算。
    #   Layer 3（call_model / unbounded_connection_retries，默认开启）：
    #     针对远程真断网（connection_failure 且非本机拒连），以 5s -> 10s -> 20s -> 40s -> 60s 封顶无限等待网络恢复，
    #     直到用户 cancel 或撞上可选的 retry_budget_s 上限。
    # =============================================================================================================== #
    # 解析本次调用的鉴权密钥及类型（"api_key" 或 "none"，如直连免鉴权本地代理）。
    def credentials(self, force_refresh: bool = False) -> tuple[str | None, str]:
        """The secret for the next call and which credential it is: "api_key" or "none"."""
        mode = str(self.cfg.get("auth") or "auto")
        if mode in ("auto", "api_key"):
            key = _providers.request_key(_providers.key_env(self.cfg, self.provider))
            if key:
                return key, "api_key"
        return None, "none"

    # 将配置的重试上限钳位到 [0, 100]，防止误配负数或超大数字引发死循环。
    def _retry_limit(self, key: str) -> int:
        value = self.cfg.get(key)
        default = DEFAULT_CONFIG[key]
        return min(100, max(0, int(default if value is None else value)))

    # 统一退避等待器：
    # - `retry_budget_s`（若配置）仅统计“累计退避等待时间”（不含真实请求耗时），超预算返回 False 通知上层放弃；
    # - 向上层 observer 广播结构化 retry 事件（带 `retry_at` 与 `waiting_for_network` 标志供 UI 渲染倒计时）；
    # - 通过可中断的 `self._sleep(wait)` 睡眠，确保用户取消可零延迟打断退避；
    # - 单独累计 429 与 5xx 引发的限流等待次数与总秒数，写入 meta 便于事后分析瓶颈。
    def _backoff(self, wait: float, reason: str, attempt: int, status: int | None = None, detail: str = "",
                 *, layer: str = "stream", max_retries: int | None = None) -> bool:
        # An explicitly configured legacy budget remains an additional cap on waits, not a request deadline.
        budget = self.cfg.get("retry_budget_s")
        if budget is not None and self._retry_waited + wait > float(budget):
            return False
        self.log(f"model call failed ({reason}); retrying in {wait:g}s ({layer} retry {attempt + 1})")
        self.observe("retry", reason=reason, status=status, wait_s=wait, attempt=attempt + 1,
                     detail=detail[:2000], layer=layer, max_retries=max_retries,
                     retry_at=time.time() + wait, waiting_for_network=layer == "connection")
        self._sleep(wait)
        self._retry_waited += wait
        if status == 429 or (status is not None and status >= 500):
            self.meta["throttle_waits"] += 1
            self.meta["throttle_wait_s"] += wait
        return True

    # 当 WebSocket 传输耗尽流级重试后触发会话级单向降级：置位 `_ws_off` 切回 HTTPS，并通知 UI。
    def fallback_http(self, detail: str) -> None:
        self._ws_off = True
        message = "Falling back from WebSockets to HTTPS transport."
        self.log(f"{message} {detail}")
        self.observe("transport_fallback", message=message, detail=detail[:2000])

    # 执行单次底层 API 发送（三层重试的最内层原语），核心保证三件事：
    # 1) 瞬态字段清零：每次尝试前把 `_response_started=False`、`_last_transport="http"`、`_req=None` 归位。
    #    这两个标志决定异常归属哪一层重试：
    #      - provider 一旦收到响应头或完成 WS 握手，就会置 `_response_started = True`；
    #      - 若走 WebSocket，会置 `_last_transport = "websocket"`；
    #    归位防止上一次尝试的标志污染本次尝试的路由判断！
    # 2) calltrace 必闭环：用 `except BaseException`（连同 Cancelled / KeyboardInterrupt 一并捕获）确保
    #    只要发过包（`self._req is not None`），外部 trace 里必然有一条配对的 `_outcome(False, ...)` 结局记录。
    # 3) 推理摘要事务性（防重试脏日志）：流式收到的 reasoning summary 在 `_on_stream` 里只先缓存在
    #    `_pending_summaries`，直到整次调用完整成功返回才刷进 `journal.jsonl`。
    #    示例：第 1 次尝试吐了一半思考摘要就断链重试，第 2 次成功——重开会话加载 journal 时只会看到第 2 次的完整思考，
    #    绝不会出现“两段重叠的半截思考”。
    def _send_once(self, token: str | None, kind: str) -> dict[str, Any]:
        t1 = now()
        self._req, self._summary = None, ""
        self._pending_summaries = []
        self._response_started = False
        self._last_transport = "http"
        try:
            out = self.provider.send(self, token, kind)
        except BaseException as exc:
            self._outcome(False, latency_s=round(now() - t1, 3), error_type=type(exc).__name__,
                          status=getattr(exc, "status", None), code=getattr(exc, "code", None),
                          error=str(getattr(exc, "body", None) or exc))
            raise
        out["_latency_s"] = now() - t1
        self._outcome(True, latency_s=round(out["_latency_s"], 3), status=out.get("status"),
                      output=out.get("output"), usage=out.get("usage"),
                      **{k: out[k] for k in ("incomplete_details", "refusal", "stop_reason") if out.get(k)})
        for summary in self._pending_summaries:
            self.journal("reasoning", text=summary)
        self._pending_summaries = []
        return out

    # [Layer 1：请求级重试循环]（预算：`request_max_retries`，默认重试 4 次 / 最多 5 次尝试；指数退避约 0.2s -> 0.4s -> 0.8s -> 1.6s，含 ±10% jitter）
    # 职责定位：只处理“请求还没开始吐数据前”的短瞬故障——服务端 5xx 与首包前的网络抖动。
    # 5 个关键放行/升级边界（决定哪些错留在本层消化，哪些错必须立刻上抛给 Layer 2/3）：
    #   1) HTTP < 500（400/401/403/404/408/409/429）、永久错误码、或“伪装成 5xx 的上下文溢出”
    #      （真实案例：Apple `fm serve` 超窗会报 5xx）-> 原样 raise，绝不白等重发；
    #      注意 429 刻意不在 Layer 1 消化，因为 429 可能是欠费（insufficient_quota）也可能是限流，
    #      统一交给 Layer 2 结合 `rate_limit` 错误码与 `Retry-After` 决策。
    #   2) 5xx 用光本层 4 次后（`attempt == limit`）-> 原样 raise 给 Layer 2：若响应带了 `Retry-After` 头，
    #      Layer 2 还会尊重服务端建议再给一轮机会；没带则直接放弃。
    #   3) `SSLCertVerificationError` -> 证书/代理配置错，重试无意义，立刻转 ModelError(0) 失败。
    #   4) `self._response_started == True` 时遇到网络错 -> 说明已经拿到响应头/完成 WS 握手、是在读流中途断的！
    #      立刻转成 `StreamInterrupted` 升级到 Layer 2（只有升级到 Layer 2，WebSocket 耗尽重试后才能触发降级 HTTPS！）。
    #   5) 本机地址拒连（`refused_here`，如 localhost:11434 没起 Ollama）-> 最多快速尝试 3 次（`LOCAL_REFUSED_TRIES`，即初试 + 2 次重试）
    #      就直接 `_gave_up(local=True)`，因为等再久本地服务也不会自己启动；
    #      而远程地址建连失败用光本层 4 次重试后原样 raise 给 Layer 3 进入无上限断网等待。
    def _send_request(self, token: str | None, kind: str) -> dict[str, Any]:
        limit = self._retry_limit("request_max_retries")
        for attempt in range(limit + 1):
            self._check_cancel()
            try:
                return self._send_once(token, kind)
            except _providers.HTTPStatusError as exc:
                err = ModelError(exc.status, exc.body)
                # Some servers (Apple's `fm serve`) report an overflow as a 5xx; resending cannot make it fit.
                if exc.status < 500 or err.code in NON_RETRYABLE_CODES or _is_overflow(err) or attempt == limit:
                    raise
                wait = exc.retry_after if exc.retry_after is not None else retry_delay(attempt)
                if not self._backoff(wait, f"HTTP {exc.status}", attempt, exc.status, error_detail(exc.body),
                                     layer="request", max_retries=limit):
                    raise self._gave_up(err) from None
            except NETWORK_ERRORS as exc:
                self._check_cancel()
                if not network_error(exc):
                    raise
                cause = getattr(exc, "reason", exc)
                if isinstance(cause, ssl.SSLCertVerificationError):
                    raise ModelError(0, _connection_problem(exc)) from None
                if self._response_started:
                    raise StreamInterrupted(_connection_problem(exc)) from None
                local = refused_here(exc, self.cfg.get("api_base"))
                if local and attempt >= LOCAL_REFUSED_TRIES - 1:
                    raise self._gave_up(exc, local=True) from None
                if attempt == limit:
                    raise
                if not self._backoff(retry_delay(attempt), _connection_problem(exc), attempt,
                                     layer="request", max_retries=min(limit, 2) if local else limit):
                    raise self._gave_up(exc) from None
        raise AssertionError("request retry loop exhausted")

    # 重试彻底耗尽后统一封装为带 `retried_s` 的 ModelError 并落盘日志；
    # 对本机端口拒连（local=True）给出专门的排障建议（提示启动 LiteLLM/Ollama 或核对 api_base 端口）。
    def _gave_up(self, last: Exception | None, local: bool = False) -> ModelError:
        waited = f"after retrying for {self._retry_waited:.0f}s"
        if isinstance(last, ModelError):
            err = ModelError(last.status, last.body)
        elif local:
            from urllib.parse import urlparse
            where = urlparse(str(self.cfg.get("api_base") or ""))
            err = ModelError(0, f"nothing is listening at {where.netloc or where.path} (the connection was refused). "
                                "That address is on this machine: start the server there (a gateway such as LiteLLM, "
                                "or Ollama), or point api_base at the right port. Not retried for longer, because "
                                "waiting does not start a server")
        else:
            err = ModelError(0, _connection_problem(last))
        err.retried_s = self._retry_waited
        self.log(f"model call failed {waited}: {err}")
        return err

    # 将最终失败的 ModelError 翻译为面向用户的可执行中文/英文诊断文案（说明谁报错、含义、上游原话与下一步操作）：
    # - 细节打磨：若错误正文末尾是 URL，不追加句号，避免终端/浏览器自动链接识别把末尾 `.` 吃进 URL 导致点击 404；
    # - HTTP 401 区分两种截然不同的根因：`env` 为空说明自定义 api_base 未指定 key 变量（且内核出于安全绝不会把
    #   默认厂商的 key 发给陌生域名），提示配 `--api-key-env`；否则提示检查 `$env` 或执行 `login_hint`。
    def failure_text(self, exc: ModelError) -> str:
        """A failed model call in words the person can act on: who answered, what it means, the service's own
        message, and what to do; the raw body stays in the call trace."""
        from urllib.parse import urlparse
        host = urlparse(str(self.cfg.get("api_base") or "")).hostname or "the service"
        detail = error_detail(exc.body) if exc.status else exc.body
        # a sentence ends with a full stop, unless it ends with a link, which the stop would break when clicked
        detail = detail if detail.endswith((".", "!", "?")) or re.search(r"https?://\S+$", detail) else detail + "."
        env = _providers.key_env(self.cfg, self.provider)
        retried = f", still after retrying for {exc.retried_s:.0f}s" if exc.retried_s else ""
        status = exc.status
        if status == 0:
            return f"No answer from {host}{retried}: {detail}"
        if status == 401:
            if not env:
                # nothing was sent to refuse: the provider's own key stays with the provider's own address
                return (f"{host} asked for an API key and none was sent (HTTP 401): {detail} Name the variable that "
                        'holds the key for this address with --api-key-env (or "api_key_env" in config.json).')
            return (f"{host} did not accept the API key (HTTP 401): {detail} "
                    f"Check the key in ${env}, or save a new one with {self.login_hint}.")
        if status == 402 or exc.code == "insufficient_quota":
            return f"{host} says the account has no credit or quota left (HTTP {status}): {detail}"
        if status == 403:
            return f"{host} refused the request (HTTP 403): {detail}"
        if status == 404:
            return (f"{host} does not know the model {self.cfg.get('model')!s} or the address (HTTP 404): {detail} "
                    "Pick another model with /model, or check api_base.")
        if status == 413:
            return f"The request is too large for {host} (HTTP 413): {detail}"
        if status == 429:
            return f"{host} is limiting requests from this account (HTTP 429){retried}: {detail}"
        if status >= 500:
            return f"{host} is failing (HTTP {status}){retried}: {detail}"
        if status == 200:
            return f"{host} sent a reply that could not be read{retried}: {detail}"
        return f"{host} answered HTTP {status}: {detail}"

    # [Layer 2 + Layer 3 总控 & WebSocket -> HTTPS 降级阀门]
    # 三层重试协作全景（预算各自独立，退避时间共享可选的 `retry_budget_s` 上限）：
    #   Layer 1 (_send_request, request_max_retries=4) ：首包前 HTTP 5xx 与瞬态网络抖动（0.2s 起步指数退避）
    #   Layer 2 (本函数 retries, stream_max_retries=5) ：建流后的断链/卡死/流内错、408/409、限流 429、带 Retry-After 的 5xx
    #   Layer 3 (本函数 connection_retries, 无上限)    ：远程真断网（DNS/路由/建连失败），5s->10s->20s->40s->60s 封顶
    #
    # 为什么每次 while 循环都重新调 `self.credentials()`？
    #   如果会话卡在长达几十分钟的限流或断网重试里，用户在另一窗口 `freehand login` 更新了 auth.json，
    #   下一轮重试就能无缝用上新凭据，无需重启会话。
    #
    # WebSocket -> HTTPS 双路径降级全貌（与 providers.py 配合）：
    #   - 路径 A（providers.py 握手即失败）：企业代理/防火墙拦截 WS 升级或直连 TCP -> `providers.send()` 当场
    #     调 `agent.fallback_http()` 置 `_ws_off=True`，本次调用直接切 HTTPS 重试，零浪费流重试预算；
    #   - 路径 B（本函数底部阀门）：WS 握手成功了（`_last_transport=="websocket"`），但反复在流中途断链/报错，
    #     耗尽全部 5 次 `stream_max_retries` -> 触发 `fallback_http()` 永久关闭本会话 WS，并把 `retries` 归零，
    #     让 HTTPS 通道享有全新完整的 5 次流重试预算！
    def call_model(self) -> dict[str, Any]:
        unreadable = retries = connection_retries = 0
        limit = self._retry_limit("stream_max_retries")
        self._retry_waited = 0.0
        last: Exception | None = None
        while True:
            self._check_cancel()
            retry_after, status, detail = None, None, ""
            token, kind = self.credentials()
            self.meta["auth"] = kind
            try:
                return self._send_request(token, kind)
            except json.JSONDecodeError as exc:
                # 偶发代理返回截断或非 JSON 脏响应：仅容忍 1 次重试，连续 2 次则直接作为 HTTP 200 解析失败报错。
                self._check_cancel()
                unreadable += 1
                last = ModelError(200, f"the API returned a response that could not be parsed ({exc})")
                if unreadable > 1:
                    raise last from None
                reason, status = "the response could not be read", 200
            except _providers.HTTPStatusError as exc:
                self._check_cancel()
                last = ModelError(exc.status, exc.body)
                if last.code in NON_RETRYABLE_CODES:
                    raise last from None
                # 为什么 429 不能无脑重试？因为 OpenAI/代理有时会对“账号欠费”返回 HTTP 429 + code=insufficient_quota！
                # 上面先用 NON_RETRYABLE_CODES 拦住欠费 429，此处再精确放行：
                #   - 408(请求超时) / 409(并发冲突)；
                #   - 明确带限流错误码（rate_limit_exceeded / rate_limit_error）的 429；
                #   - 服务端显式给了 Retry-After 头的 429 或 5xx（5xx 已用光 Layer 1 预算，仅有服务端明确建议才给 Layer 2 机会）。
                # 其他 4xx（400/401/403/404/413/422）与无 Retry-After 的 5xx 直接 `_gave_up` 交给 run_turn 处理。
                # HTTP 5xx has already used its request retries. Only server advice permits another batch.
                rate_limit = last.code in ("rate_limit_exceeded", "rate_limit_error")
                if not (exc.status in (408, 409) or (exc.status == 429 and rate_limit)
                        or (exc.status == 429 or exc.status >= 500) and exc.retry_after is not None):
                    raise self._gave_up(last) from None
                retry_after, status = exc.retry_after, exc.status
                reason, detail = f"HTTP {status}", error_detail(exc.body)
            except StreamFailure as exc:
                # HTTP 200 SSE/WS 建立后在流体内收到的应用层失败：
                # 若属于不可重试码、坏图、上下文溢出、或“存在挂起编辑且命中编辑拒收特征”，立刻抛给 run_turn()
                # 走自愈分支（回滚编辑/剥图/报 context_full），切忌原地死重试！
                self._check_cancel()
                last = ModelError(200, exc.body)
                if (exc.code in NON_RETRYABLE_CODES or image_input_error(exc.body) or _is_overflow(last)
                        or (self.edited_pending and last.rejects_transcript_edit())):
                    raise last from None
                retry_after = exc.retry_after
                # 服务端过载/容量不足但没给 Retry-After 时不盲目重试，避免雪崩。
                if exc.code in ("server_overloaded", "policy_capacity_unavailable") and retry_after is None:
                    raise last from None
                status, reason, detail = last.status, f"the stream failed ({exc.code})", error_detail(exc.body)
            except StreamInterrupted as exc:
                # 流中途断链或超时停滞：交由下方 Layer 2 重试（耗尽后若是 WebSocket 则降级 HTTPS）。
                self._check_cancel()
                last, reason = exc, _connection_problem(exc)
                detail = str(exc)
            except Cancelled:
                raise
            except NETWORK_ERRORS as exc:
                self._check_cancel()
                last, reason = exc, _connection_problem(exc)
                if refused_here(exc, self.cfg.get("api_base")):
                    raise self._gave_up(exc, local=True) from None
                if not network_error(exc):
                    raise
                # [Layer 3：远程真断网无上限重连]（注意用的是独立的 `connection_retries`，不消耗 Layer 2 的 `retries`！）
                # 场景推演：笔记本合盖/切 Wi-Fi/VPN 掉线，DNS 解析或建连报错（`connection_failure(exc) == True`）：
                #   1) 先在 Layer 1 快速重试 4 次（初试 + 4 次约 0.2s/0.4s/0.8s/1.6s 退避，共 5 次尝试、总计 ~3s 消化短暂闪断）；
                #   2) 闪断没恢复 -> 冒泡到本层 Layer 3，以 5s -> 10s -> 20s -> 40s -> 60s -> 60s... 持续等待，
                #      UI 收到 `waiting_for_network=True` 提示“等待网络恢复”，直到网络通畅或用户按 Esc 取消。
                # 对比：普通超时（TimeoutError）不是 connection_failure，走下面的 Layer 2 有上限重试（默认 5 次）。
                # Timeouts have a bounded stream budget; a lost network can recover without a new user turn.
                if connection_failure(exc) and self.cfg.get("unbounded_connection_retries", True):
                    wait = min(CONNECTION_RETRY_DELAY_S * 2 ** min(connection_retries, 4), 60.0)
                    if not self._backoff(wait, reason, connection_retries, detail=reason, layer="connection"):
                        break
                    connection_retries += 1
                    continue
            except Exception:
                self._check_cancel()
                raise
            self._check_cancel()
            if retries >= limit:
                # [WebSocket -> HTTPS 传输降级阀门]（对应上文“路径 B”）：
                # 示例：WS 握手成功但网关每隔几秒就强断 WS 帧，连续 5 次 StreamInterrupted 耗尽 `retries == limit`：
                #   1) 若最后一次失败带了 `retry_after`，先按要求等完，避免切到 HTTPS 瞬间撞限流；
                #   2) 调 `fallback_http()` 置 `_ws_off = True`（本会话后续回合全部直走 HTTPS，不再反复踩 WS 坑）；
                #   3) 重置 `retries = 0` 并 `continue`，给全新的 HTTPS 通道一整套 5 次重试预算！
                if getattr(self, "_last_transport", None) == "websocket" and not getattr(self, "_ws_off", False):
                    if retry_after is not None:
                        if not self._backoff(retry_after, reason, retries, status, detail, max_retries=limit):
                            break
                    self.fallback_http(detail or reason)
                    retries = 0
                    continue
                break
            wait = retry_after if retry_after is not None else retry_delay(retries)
            if not self._backoff(wait, reason, retries, status, detail, max_retries=limit):
                break
            retries += 1
        raise self._gave_up(last)

    # provider 发包前回调：把即将发上网络的完整请求体与 Claude cache_points 记录到外部 calltrace，
    # 返回本次请求的递增序号 `self._req`，供 `_outcome()` 与 `_on_stream()` 关联。
    def sending(self, body: dict[str, Any], key: str, cache_points: list[int] | None = None) -> None:
        """Called by the provider with the request exactly as it is about to go out; `key` names its item list, and
        `cache_points` the items sent with a prompt-cache breakpoint on their last block (Claude)."""
        self._req = self.trace.request(body, key, self.meta["turn"], cache_points)

    def _outcome(self, ok: bool, **fields: Any) -> None:
        if self._req is not None:
            self.trace.response(self._req, ok, **fields)

    # 查询当前模型与输入规模对应的四维单价字典：
    # 优先级：1) 会话 config.json 手动覆盖的 `pricing_per_token` -> 2) 内置 `PRICING[base_model]` ->
    #        3) `$FREEHAND_HOME/models.json` 同步缓存。
    # 若该模型定义了 `long` 长上下文阶梯价且本次总输入 `inp > long_above`（默认 272k），整单切换为 `long` 费率。
    def _rates(self, inp: int) -> dict[str, Any]:
        model = str(self.cfg.get("model"))
        pr = self.cfg.get("pricing_per_token") or PRICING.get(base_model(model)) or cached_pricing(model) or {}
        return pr["long"] if pr.get("long") and inp > int(pr.get("long_above") or LONG_CONTEXT_ABOVE) else pr

    # 四维账本核算（普通输入 / 缓存读取 / 缓存写入 / 输出）与 Prompt Cache 保活止损判定：
    # 1) 为什么必须 `plain = max(inp - cached - written, 0)`？
    #    provider 归一化上报的 `input_tokens` 是总输入（已包含 cached 和 written）；必须先扣掉这两块
    #    再按普通 input 单价算钱，否则同一批 token 会被重复计费。
    # 2) 定价兜底顺序：本地四维单价表 -> 网关回报的 `usage.cost_usd` -> 均无则计 0 并置 `cost_known=False`
    #    （确保开启 `max_cost_usd` 时宁停勿猜）。
    # 3) `keepalive=True` 专用回包分支（严格止损 + 账目隔离）：
    #    - 为什么 `hit` 要同时满足 `cached >= _last_cache_tokens` 且 `not written` 且 `not out`？
    #      * `written > 0`：说明缓存已经过期或前缀飘移，这发保活反手触发了高价重写（一次重写抵 10+ 次读取）；
    #      * `cached < _last_cache_tokens`：缓存只命中了半截；
    #      * `out > 0`：说明代理忽略了 `max_tokens=0` 真的生成了回复！
    #      命中任意一条就立刻 `self._last_wire = None`，彻底止损、停掉本命令剩余期间的全部保活。
    #    - 为什么记完 `cost_usd` 和 `cache_keepalives` 就提前 `return`？
    #      保活探测要如实计入总花费（保证 `max_cost_usd` 诚实），但不是真正的对话轮次，因此不增加
    #      `model_calls`、不覆写 `last_context_tokens`，也不清空挂起编辑的 `context_est`。
    def account(self, resp: dict[str, Any], *, keepalive: bool = False) -> None:
        u = resp.get("usage") or {}
        inp = int(u.get("input_tokens") or 0)
        cached = int(((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
        written = int(((u.get("input_tokens_details") or {}).get("cache_write_tokens")) or 0)
        out = int(u.get("output_tokens") or 0)
        reasoning = int(((u.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0)
        priced = str(self.cfg.get("model"))
        rate = self._rates(inp)
        m = self.meta
        reported_cost = u.get("cost_usd")
        if rate:
            plain = max(inp - cached - written, 0)          # input tokens neither read from nor written to the cache
            cost = (plain * float(rate.get("input", 0)) + cached * float(rate.get("cached_input", 0))
                    + written * float(rate.get("cache_write", rate.get("input", 0))) + out * float(rate.get("output", 0)))
            has_cost = True
        elif isinstance(reported_cost, (int, float)):
            cost = float(reported_cost)
            has_cost = True
        else:
            cost = 0.0
            has_cost = False
            m["cost_known"] = False
        m["input_tokens"] += inp
        m["cached_tokens"] += cached
        m["cache_write_tokens"] = m.get("cache_write_tokens", 0) + written
        m["output_tokens"] += out
        m["reasoning_tokens"] += reasoning
        m["cost_usd"] = round(m["cost_usd"] + cost, 6)
        if keepalive:
            # Even a partial rewrite can cost more than many reads. Don't pay for another one.
            hit = cached >= self._last_cache_tokens and not written and not out
            if not hit:
                self._last_wire = None
            m["cache_keepalives"] = m.get("cache_keepalives", 0) + 1
            m["cache_keepalive_cost_usd"] = round(m.get("cache_keepalive_cost_usd", 0.0) + cost, 6)
            self.journal("cache_keepalive", ok=True, hit=hit, input_tokens=inp, cached_tokens=cached,
                         cache_write_tokens=written, output_tokens=out, cost_usd=round(cost, 6) if has_cost else None)
            return
        m["model_calls"] += 1
        m["last_context_tokens"] = inp
        self.context_est = None
        m["model_latency_s"] = round(m["model_latency_s"] + float(resp.get("_latency_s") or 0), 1)
        self.journal("model_call", request=self._req, model=resp.get("model"), request_model=priced,
                     status=resp.get("status"), input_tokens=inp, cached_tokens=cached,
                     cache_write_tokens=written,
                     output_tokens=out, reasoning_tokens=reasoning, cost_usd=round(cost, 6) if has_cost else None,
                     latency_s=round(float(resp.get("_latency_s") or 0), 1), incomplete=resp.get("incomplete_details"))

    # 费用上限熔断检查（不变式 4“诚实计费、宁停勿猜”的落地）：
    # 为什么必须先查 `not cost_known` 再查 `cost_usd >= limit`？
    #   示例：前 3 轮用了未收录定价的自建模型（`cost_known` 被永久置 False，账面 `cost_usd` 停在 $0.00），
    #   第 4 轮用户补配了 `max_cost_usd=5.0` 和 `pricing_per_token`。此时历史欠账已无法倒推，
    #   若只看账面 `$0.00 < $5.0` 放行就会失控超支；直接熔断并要求用户用剩余预算另开新会话。
    # 注：在 run_turn 每轮发包**前**检查，因此最后一轮正常跑完后可能略微超过 limit，下一轮前立即刹停。
    def _budget_stop(self) -> str | None:
        limit = self.cfg.get("max_cost_usd")
        if limit is None:
            return None
        if not self.meta.get("cost_known", True):
            return (f"Cannot enforce max_cost_usd={limit}: past spending is unknown. "
                    "Start a new session with known pricing (pricing_per_token) and a remaining budget. "
                    "Setting prices now cannot recover past costs.")
        if self.meta["cost_usd"] >= float(limit):
            return f"max_cost_usd={limit} reached"
        return None

    # =============================================================================================================== #
    # 工具执行（bash）、Anthropic Prompt Cache 后台保活与会话级文件锁
    # =============================================================================================================== #
    # 生成当前 turn 第 k 个工具调用的完整原始输出落盘路径（如 log/outputs/t005_c1.txt）；
    # 文件名格式同时被 `_recover_turn()` 正则解析用于崩溃后恢复 turn 编号，修改格式需两处同步。
    def out_path(self, k: int) -> Path:
        return self.out_dir / f"t{self.meta['turn']:03d}_c{k}.txt"

    # 运行唯一的 `bash` 工具（核心设计亮点：文件直写 + 进程组强杀 + 取消竞态守卫 + 4MB 磁盘读取边界）：
    # 1. 参数与环境准备：强校验 `timeout_s` 在 [1, 86400] 秒内；经 `_shellenv.filter_env` 剔除用户配置的敏感变量
    #    （如 *KEY*/*SECRET*/*TOKEN*）防止命令输出意外泄露凭据；注入 `FREEHAND_SESSION` 方便命令定位会话目录；
    # 2. `pre_bash_hook` 拦截点：上层可挂载审批/风控回调，返回非空拒绝理由时直接返回给模型且不启动子进程；
    # 3. 为什么把 stdout+stderr 直接重定向到磁盘文件 `outfile`，而不是 `subprocess.PIPE`？
    #    - 彻底杜绝大输出写满管道缓冲引发死锁或 Python 进程 OOM；
    #    - UI（收到 `tool_start` 里的 `output` 路径）可以实时 tail 该文件流式展示命令输出；
    #    - 即使返回给模型的 transcript 内容被 `truncate_middle` 截断，完整日志仍永久留在 `log/outputs/` 供按需检索；
    #    - `stdin=subprocess.DEVNULL` 防止交互式命令（如 ssh/sudo/read）无限卡死等标准输入；
    # 4. 进程组与取消竞态守卫：
    #    - `_osutil.popen` 使用 `start_new_session=True` 把 bash 放进独立进程组，超时或取消时 `kill_tree` 发送
    #      `os.killpg(pid, SIGKILL)` 连同所有孙子进程一锅端，不留孤儿后台进程；
    #    - 在 `_cancel_lock` 内注册 `self._proc = p` 并立即复查 `_cancel.is_set()`，封堵“cancel() 先跑 -> popen 后注册”
    #      的漏杀窗口；若因 Ctrl-C（KeyboardInterrupt）中断，因独立进程组收不到终端 SIGINT，必须显式 `kill_tree`；
    # 5. 4MB 磁盘边界 + 中间截断：若命令刷出上百 MB 日志，只读取文件头尾各 2MB 避免解码 OOM；剥离开头人为写入的
    #    `$ cmd\n` 标题行后，再按 `tool_output_max_chars` 掐中留头尾并附带 `[exit rc, dur]` 或超时尾标返回模型。
    def tool_bash(self, args: dict[str, Any], k: int) -> str:
        cmd = str(args.get("command") or "")
        raw_timeout = args.get("timeout_s") if args.get("timeout_s") is not None else (
            self.cfg.get("bash_timeout_s") or 120)
        try:
            timeout = int(float(raw_timeout))
        except (TypeError, ValueError):
            return f"bash: timeout_s must be a number of seconds, got {json.dumps(raw_timeout)[:200]}; the command was not run"
        if timeout < 1 or timeout > 86400:
            return f"bash: timeout_s must be between 1 and 86400 seconds, got {timeout}; the command was not run"
        cwd = self.cfg.get("workdir") or "/app"
        Path(cwd).mkdir(parents=True, exist_ok=True)
        outfile = self.out_path(k)
        env = _shellenv.filter_env(dict(os.environ), self.cfg.get("shell_environment_policy"))
        env["FREEHAND_SESSION"] = str(self.h)
        if self.pre_bash_hook:
            blocked = self.pre_bash_hook(cmd)
            if blocked:
                return f"bash: blocked by hook: {blocked}"
        t1 = now()
        shell = _osutil.find_bash()
        if shell is None:
            if _osutil.WINDOWS:
                return f"bash: {_osutil.NO_BASH}; the command was not run"
            shell = "bash"
        with open(outfile, "wb") as f:
            f.write(f"$ {cmd}\n".encode())
            f.flush()
            env = _osutil.bash_env(env)
            argv = _osutil.bash_argv(shell, cmd, env)
            p = _osutil.popen(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, env=env)
            with self._cancel_lock:
                self._proc = p
                cancelled = self._cancel.is_set()
            if cancelled:
                _osutil.kill_tree(p)
            killed = False
            try:
                rc = self._wait_command(p, timeout)
            except KeyboardInterrupt:          # the person interrupted: the command's own session never sees Ctrl-C
                _osutil.kill_tree(p)
                p.wait()
                raise
            except subprocess.TimeoutExpired:
                killed = True
                _osutil.kill_tree(p)
                rc = p.wait()
            finally:
                with self._cancel_lock:
                    self._proc = None
        # 如果是被 cancel() 强杀的，这里立刻抛 Cancelled 退出回合，绝不把残缺输出当正常结果喂给模型。
        self._check_cancel()                   # cancel() killed it: the turn ends, the output is not shown to the model
        dur = now() - t1
        if self.post_bash_hook:
            try:
                self.post_bash_hook(cmd, rc, dur)
            except Exception:  # noqa: BLE001
                pass
        size = outfile.stat().st_size
        with open(outfile, "rb") as f:
            if size <= 4_000_000:
                raw = f.read()
            else:
                raw = f.read(2_000_000) + f"\n…[{size - 4_000_000} bytes omitted here; full output: {outfile}]…\n".encode()
                f.seek(size - 2_000_000)
                raw += f.read()
        text = raw.decode("utf-8", errors="replace")
        prefix = f"$ {cmd}\n"
        text = text[len(prefix):] if text.startswith(prefix) else text
        self.meta["bash_calls"] += 1
        self.journal("tool_result", tool="bash", exit_code=rc, killed=killed, duration_s=round(dur, 1), chars=len(text), output=str(outfile))
        shown = truncate_middle(text, int(self.cfg.get("tool_output_max_chars") or 40000), str(outfile))
        tail = f"[killed after {timeout}s timeout]" if killed else f"[exit {rc}, {dur:.1f}s]"
        return (shown.rstrip("\n") + "\n" if shown.strip() else "") + tail

    # 等待 bash 子进程结束；期间对 Anthropic 会话自动执行“带严格盈亏止损的 Prompt Cache 续期”：
    # 背景痛点：Anthropic 的 Prompt Cache TTL 只有 5 分钟（300s）。编译/大测试/下载若跑超 5 分钟，
    # 缓存过期会导致下一轮按高价 `cache_write` 重新写一遍整段上下文。
    #
    # 盈亏平衡公式推导（为什么 `stop_at` 里是 `write - read` 而不是 `write`？）：
    #   记缓存体量为 N token，保活 k 次后命令结束、进入下一轮真实请求：
    #     - 方案 A（保活 k 次）：k 次保活读缓存 + 下一轮真实请求读缓存 = (k + 1) * N * read
    #     - 方案 B（躺平过期） ：保活花 $0      + 下一轮被迫重写缓存   = N * write
    #   方案 A 严格省钱 <=> k * N * read < N * (write - read)！
    #   具体数值示例（以 claude-opus-4-6 为例：read=$0.50/M, write=$6.25/M，N=100k tokens，初始花费 $1.00）：
    #     - 每次保活费 = 100k * $0.50/M = $0.05；过期重写一次 = $0.625；保活净省差价 = $0.625 - $0.05 = $0.575；
    #     - `stop_at = $1.00 + $0.575 = $1.575`：
    #       * 第 1~11 次保活（覆盖 4~44 分钟）：累计保活费 $0.05~$0.55，after <= $1.55 < $1.575 -> 划算，继续保活！
    #       * 第 12 次保活（第 48 分钟）：after = $1.60 >= $1.575 -> 立刻停刷！因为 12 次保活 $0.60 + 下一轮读取
    #         $0.05 = $0.65，已经比直接放它过期再重写一次（$0.625）更贵了。
    #
    # 四个时间细节（每一行都防真实生产坑）：
    #   1) `_cache_t0` 起点是上一轮**发包前**（见 providers.py `started = time.monotonic()`），因为模型生成
    #      tool_use 本身耗掉的 40s 也算在 300s TTL 内，所以 `due` 会自动扣除生成耗时（如 240-40=200s 后即刷新）；
    #   2) `due >= deadline - now`：若命令还有 100s 就超时强杀了，离下次保活还要 200s，没必要进保活逻辑；
    #   3) `now - _cache_t0 >= 300`：若笔记本中途休眠/系统卡顿导致醒来时早已超过 5 分钟，缓存已死，
    #      此时绝不能再发保活（发了反而花冤枉钱买一次无用的 cache_write）；
    #   4) 每次只等 `due` 秒后醒来检查并刷新，最后一次跳出循环后用剩余时间 `deadline - now` 正常 wait 子进程。
    def _wait_command(self, p: subprocess.Popen, timeout: int) -> int:
        deadline = time.monotonic() + timeout
        interval = self.cfg.get("cache_keepalive_s")
        if not self._last_wire or type(interval) not in (int, float) or not 0 < interval < 300:
            return _osutil.wait(p, timeout=timeout)
        rates = self._rates(self.meta["last_context_tokens"])
        read = float(rates.get("cached_input") or 0)
        write = float(rates.get("cache_write", rates.get("input")) or 0)
        if not 0 < read < write:
            return _osutil.wait(p, timeout=timeout)
        # A refresh is only useful while its cost is less than the write it can save.
        cap = self.cfg.get("cache_keepalive_max")
        stop_at = self.meta["cost_usd"] + self._last_cache_tokens * (write - read)
        budget = self.cfg.get("max_cost_usd")
        for _ in range(cap if isinstance(cap, int) else 200):
            due = max(0.0, self._cache_t0 + interval - time.monotonic())
            if not self._last_wire or due >= deadline - time.monotonic():
                break
            try:
                return _osutil.wait(p, timeout=due)
            except subprocess.TimeoutExpired:
                pass
            after = self.meta["cost_usd"] + self._last_cache_tokens * read
            if after >= stop_at or (budget and after > float(budget)):
                break
            if time.monotonic() - self._cache_t0 >= 300:  # already expired: refreshing would buy another write
                break
            if self._cancel.is_set() or p.poll() is not None or time.monotonic() >= deadline:
                break
            try:
                self._refresh_cache(p, deadline)
            except Exception as exc:  # noqa: BLE001 -- even failure to start the worker must not abandon the process
                self._last_wire = None
                self.log(f"prompt cache keep-alive failed ({exc.__class__.__name__})")
        return _osutil.wait(p, timeout=max(0.0, deadline - time.monotonic()))

    # 执行单次非阻塞式 Prompt Cache 保活探测（向 Anthropic 发送与上一轮逐字节一致的 `_last_wire` + `max_tokens=0`）：
    # 4 条并发与容错铁律：
    #   1) 保守重置计时起点：`self._cache_t0 = time.monotonic()` 写在发请求**之前**而非返回之后，
    #      确保网络往返耗时也被保守计入下一次 300s TTL 窗口，不会算晚导致缓存刚好过期。
    #   2) 主线程 50ms 轮询 + 强断网防拖慢（核心响应性保障）：
    #      网络请求丢给 daemon 子线程跑，主线程每 50ms 检查三件事——命令是否超时（left<=0）、用户是否按 Esc
    #      （_cancel）、bash 子进程是否刚好跑完（p.poll() is not None）。
    #      示例：第 240s 刚发出保活探测，网关卡死 30s，但第 241s bash 命令就跑完了 -> 主线程 50ms 内察觉并 return，
    #      `finally` 立刻调 `tracker.abort()` 强杀保活 socket，把命令结果秒还给模型，绝不傻等 30s 网络超时！
    #   3) 单写者原则防状态竞态：子线程只写局部闭包变量 `usage`/`status`，绝不碰 `self.meta`/`self.journal`；
    #      只有主线程确认 worker 正常结束后，才调用 `self.account(..., keepalive=True)` 记账。
    #   4) 区分“协议不支持”与“偶发网络抖动”：
    #      - 400 / 404 / 422：说明上游代理不支持 `max_tokens=0` 或 beta 端点 -> `_keepalive_off = True` 本会话永久关闭；
    #      - 5xx / 网络超时：仅清空本次命令的 `_last_wire = None`，下一轮新的 tool_use 仍可重新尝试保活。
    def _refresh_cache(self, p: subprocess.Popen, deadline: float) -> None:
        # Only the command's owner updates the session. A stalled request must never delay killing the process.
        wire, refresh = self._last_wire, self.provider.keepalive
        usage, status = None, None

        def send() -> None:
            nonlocal usage, status
            try:
                token, _ = self.credentials()
                if token:
                    usage = refresh(self, token, wire, tracker)
            except Exception as exc:  # noqa: BLE001 -- don't log provider error bodies or fail the command
                status = getattr(exc, "status_code", None)

        self._cache_t0 = time.monotonic()
        with _providers._SocketTracker(self) as tracker:
            worker = threading.Thread(target=send, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    left = deadline - time.monotonic()
                    if left <= 0 or self._cancel.is_set() or p.poll() is not None:
                        self._last_wire = None
                        return
                    worker.join(min(left, 0.05))
            finally:
                tracker.abort()
        if usage is None:
            self._last_wire = None
            self._keepalive_off = status in (400, 404, 422)
            self.journal("cache_keepalive", ok=False, status=status)
            return
        self.account({"usage": usage}, keepalive=True)

    # 会话目录级非阻塞独占锁（当前 kernel 为 POSIX `fcntl.flock(LOCK_EX | LOCK_NB)`，由 osutil 封装以保持上游跨平台接口签名）：
    # 为什么选“非阻塞 flock”而不是阻塞等待或写 PID 锁文件？
    #   1) 崩溃零残留：若进程被 `kill -9` 或断电强杀，OS 内核会在文件描述符关闭时自动释放 flock，
    #      永远不会出现传统 `.pid` 锁文件导致的“僵尸死锁，必须手工删锁文件才能重启”；
    #   2) 快速失败不排队：若 CLI 正在跑第 5 轮，Web UI 也点了发送，立刻抛 `SessionBusy` 提示“会话正忙”，
    #      而不是傻等十几分钟或者并发写盘把 transcript.json / meta.json 互相覆盖写花。
    @contextlib.contextmanager
    def _session_lock(self) -> Iterator[None]:
        """Advisory lock per session directory so two processes (e.g. CLI and Web) cannot corrupt one session."""
        if not _osutil.can_lock():
            yield
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = _osutil.session_lock_path(self.h, _auth.home())
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+") as f:
            try:
                _osutil.lock(f, blocking=False)
            except BlockingIOError:
                raise SessionBusy(f"session {self.h.name} is already running in another Freehand process") from None
            try:
                yield
            finally:
                _osutil.unlock(f)

    # =============================================================================================================== #
    # 会话生命周期（start / run / submit / interrupted / finish）与核心 ReAct 主循环（run_turn）
    # =============================================================================================================== #
    # 拼装每轮末尾注入给模型的单行状态栏（开启 `status_line` 时）：
    #   示例输出：`[harness] turn 7 | context 142,300 / 200,000 tokens | total in 510,200 (cached 380,000) out 18,400 | $1.24 | 6.3 min elapsed`
    #   设计用意：
    #     1) 让模型直观看到上下文水位与窗口余量，从而自主决定何时用 bash 裁剪旧历史，避免撞上 context_full；
    #     2) 当 `cost_known` 为 False 时刻意省略金额字段，绝不把虚假的 `$0.00` 喂给模型误导其费用判断；
    #     3) `run_turn` 在回合末落盘前就提前把它 append 进 `self.items`，既让磁盘 transcript.json 与下次发包内容
    #        严格一致，又让它在模型下轮回复前已经处于稳定前缀中。
    def status_line(self) -> str:
        m = self.meta
        cost = f" | ${m['cost_usd']:.2f}" if m.get("cost_known", True) else ""
        window = f" / {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
        used = m["last_context_tokens"]
        return (f"[harness] turn {m['turn']} | context {used:,}{window} tokens | total in {m['input_tokens']:,} "
                f"(cached {m['cached_tokens']:,}) out {m['output_tokens']:,}{cost} | "
                f"{(now() - m['t0']) / 60:.1f} min elapsed")

    # 无头批处理收尾：记录最终状态、写 `log/result.md`、落盘 transcript 与 meta。
    def finish(self, status: str, summary: str) -> None:
        self.meta["status"] = status
        self.meta["finish_summary"] = summary
        (self.log_dir / "result.md").write_text(f"# {status}\n\n{summary}\n", encoding="utf-8")
        self.journal("finish", status=status, summary=summary[:2000])
        self.save_transcript()
        self.save_meta()
        cost = f"${self.meta['cost_usd']:.2f}" if self.meta.get("cost_known", True) else "cost unknown"
        self.log(f"finished: {status} after {self.meta['turn']} turns, {cost}")

    # 会话冷启动/恢复统一入口（run() 与交互式 UI 均需先调用）：
    # 顺序要点：
    # 1. 先 `load_state()` 并立刻置 `state_loaded = True`（告知 main() 崩溃处理器此后允许安全落盘）；
    # 2. 再 `load_config()` -> 关闭旧 provider 并实例化目标 provider -> `load_prompt()`（因为 prompt 里的
    #    `{image_part}` 依赖已就绪的 `self.provider`）；
    # 3. 写入 `src_hash` 记录本次实际运行的代码指纹；
    # 4. 若是恢复既有会话，立刻调用 `repair_tool_pairs()` 修补上次崩溃可能残留的孤立工具调用。
    def start(self) -> bool:
        """Load state, config and prompt. Returns whether an earlier run of this session was resumed."""
        resumed = self.load_state()
        self.state_loaded = True
        self.load_config()
        previous = getattr(self, "provider", None)
        if hasattr(previous, "close"):
            previous.close()
        self.provider = _providers.get(self.cfg.get("provider"))
        self.load_prompt()
        self.meta["src_hash"] = src_hash(RUNTIME_DIR)   # the code running now is what is on disk
        if resumed:
            self.repair_tool_pairs()
        return resumed

    # 无头批处理入口（容器任务 / CLI 一次性运行）：
    # 全程持有 `_session_lock()`；首次运行读取 `task.md` 作为首条 user 消息并落盘，随后进入 `run_turn(interactive=False)`，
    # 结束后写 `result.md` 并以 Unix 退出码（0 成功，1 报错/超额）返回给外层评测/容器编排系统。
    def run(self) -> int:
        """Headless: work on task.md until the model replies without a tool call or a stop condition is reached."""
        with self._session_lock():
            resumed = self.start()
            if not resumed:
                tf = self.h / "task.md"
                task = tf.read_text(encoding="utf-8") if tf.exists() else "No task given."
                self.items = [self.provider.user([{"type": "input_text", "text": task}])]
                self.save_transcript()
                self.log(f"start: model={self.cfg['model']} effort={self.cfg['reasoning_effort']} "
                         f"api={self.cfg['api_base']}")
            else:
                self.log(f"resumed at turn {self.meta['turn']} ({len(self.items)} items)")
            status, summary = self.run_turn(interactive=False)
            self.finish(status, summary)
            return 1 if status in ("error", "stopped_usage_limit") else 0

    # 追加一条用户消息，同时维护挂起编辑回滚尾巴 `_edit_tail` 的一致性：
    # 关键细节：若当前处于 `edited_pending` 且消息附带图片，必须先调用 `_images.capture(self, pending=item)`
    # 把内联 base64 图片提前落盘为 `freehand-image:<sha256>` 快照引用，再分别加入 `self.items` 和 `self._edit_tail`——
    # 保证 transcript 与持久化在 meta.json 里的 `_edit_tail` 共享轻量快照引用，避免把几 MB base64 写进 meta.json！
    def _append_user(self, text: str, images: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        item = self.provider.user([{"type": "input_text", "text": text}, *(images or [])])
        if self.edited_pending and images:
            # The recovery tail and the transcript must share the snapshot, not the inline attachment.
            item = _images.capture(self, pending=item)[0]
        self.items.append(item)
        if self.edited_pending:
            self._edit_tail.append(item)
        return item

    # 从索引 `cut` 起截断内存历史（如回滚/撤销末尾消息时），同步从 `_edit_tail` 尾部弹出对应项，
    # 防止如果后续发生坏编辑回滚，已被剪掉的消息又从 `_edit_tail` 借尸还魂。
    def cut_items(self, cut: int) -> None:
        """Drop the items from *cut* on, also from what a rejected edit would put back."""
        for item in reversed(self.items[cut:]):
            if self._edit_tail and self._edit_tail[-1] == item:
                self._edit_tail.pop()
        self.items = self.items[:cut]

    # 回合间静默追加上下文而不触发模型调用（例如交互式终端的 `!ls` 把命令输出注入上下文）：
    # 必须持有 `_session_lock()` 且按 `sync() -> load_transcript_if_edited() -> _append_user() -> save_transcript()`
    # 顺序执行，避免不加锁写盘覆写另一个正在运行的 FreeHand 进程的历史。
    def add_user_context(self, text: str) -> None:
        """Interactive, between turns: something the person shares without asking for a turn (e.g. `!command`).
        Raises SessionBusy while another Freehand process runs a turn of this session."""
        # Unlocked, this save could land inside another process's turn and replace what that turn had written.
        with self._session_lock():
            self.sync()
            self.load_transcript_if_edited(when="between turns")
            self._append_user(text)
            self.journal("user", text=text, context_only=True)
            self.save_transcript()
            if self.edited_pending:
                self.save_meta()

    # 乐观锁校验：仅当会话非空、处于 error 状态且当前 turn 与令牌一致时，才允许 `Resume(turn)` 重发上次失败请求。
    def can_resume(self, turn: int) -> bool:
        return bool(self.items) and self.meta.get("status") == "error" and self.meta["turn"] == turn

    # 交互式多轮提交总入口（支持新消息 `str` 或失败重发 `Resume(turn)`）：
    # 这里的“锁内步骤顺序”暗藏三处专门防跨进程覆写/陈旧操作的竞态设计：
    # 1) 为什么进 `_session_lock` 第一件事就是 `self.sync()`（甚至早于 `_check_cancel()`）？
    #    反例推演：进程 B 刚把会话推进到 Turn 5；进程 A（还停在 Turn 4）准备提交，进锁瞬间就被用户 cancel。
    #    如果先 `_check_cancel()` 再 sync，except 分支里的 `interrupted()` 会把进程 A 内存里过时的 Turn 4
    #    写回磁盘，直接把进程 B 辛辛苦苦跑完的 Turn 5 抹掉！先 sync() 追平再查 cancel，彻底堵死回退竞态。
    # 2) 为什么 `Resume(turn)` 要在 sync() 之后做乐观锁校验 `can_resume(text.turn)`？
    #    示例：Web UI 看到 Turn 3 报错显示“重试”按钮；用户点按钮前，终端 CLI 已经修复并推进到 Turn 4。
    #    Web UI 进锁 sync() 后发现当前已是 Turn 4 != 3，立刻拒收过期 Resume 且 `started=False` 原样抛错，
    #    绝不会把 Turn 4 的正常结果错覆写成 error。
    # 3) 为什么 `interrupted()` 必须在**释放 `_session_lock` 之前**执行？
    #    反例推演：如果先退出 `with self._session_lock()` 放锁、再在调用方调 `interrupted()` 补 tool_result 并落盘：
    #    放锁到写盘的毫秒空隙里，进程 B 抢到锁跑起了 Turn 6，随后进程 A 迟到的 `save_transcript()` 落盘，
    #    直接把进程 B 的 Turn 6 冲掉！把清理动作死死包在锁内，保证放锁时磁盘永远是一致且闭合的。
    # 4) 提前落盘用户消息（`started = True`）后再进 `run_turn()`，保证哪怕首包断网或崩溃，用户消息已持久化。
    def submit(self, text: str | Resume, images: list[dict[str, Any]] | None = None, clear_cancel: bool = True,
               on_cancel: Callable[[], None] | None = None, *, interactive: bool = True) -> tuple[str, str]:
        """Submit a new message or resume a failed call. Returns (status, summary or reply text).
        A turn the person stops is tidied here (*on_cancel*, by default interrupted()) before Cancelled or
        KeyboardInterrupt goes on to the caller."""
        with self._session_lock():
            started = False
            try:
                self.sync()                 # first, so that a stop before the turn began tidies the session as it is
                if clear_cancel:
                    self.reset_cancel()
                self._check_cancel()
                self.load_transcript_if_edited(when="between turns")    # e.g. edited by the person with /context
                # Another process may have advanced the session since the button was clicked.
                if isinstance(text, Resume) and not self.can_resume(text.turn):
                    raise ValueError("This failed request is no longer current.")
                self.flush_notes()
                if isinstance(text, Resume):
                    self.journal("turn_resume")
                    self.observe("turn_resume")
                else:
                    self._append_user(text, images)
                    self.journal("user", text=text, images=len(images or []))
                self.meta["status"] = "running"
                self.save_transcript()
                if self.edited_pending:
                    self.save_meta()
                started = True
                status, summary = self.run_turn(interactive=interactive)
                if status == "done":  # A headless follow-up still replies within a resumable session.
                    status = "replied"
            except (Cancelled, KeyboardInterrupt):
                # Saved while the lock is still held: once it is free another process may start a turn, and a save
                # from here after that would put this process's older transcript over that turn's.
                (on_cancel or self.interrupted)()
                raise
            except Exception as exc:
                if not started:  # A stale resume or failed setup must not overwrite the previous turn's outcome.
                    raise
                # A live error alone disappears on reload. Never persist arbitrary SDK diagnostics in history.
                status, summary = "error", f"The turn failed unexpectedly ({type(exc).__name__})."
            self.meta["status"] = "idle" if status in ("replied", "done") else status
            self.meta["finish_summary"] = None if status in ("replied", "done") else summary
            if status == "error":
                self.journal("turn_end", status=status, summary=summary)
            self.save_meta()
            return status, summary

    # 用户主动打断回合后的现场清理（维护工具配对不变式）：
    # 遍历 `provider.open_calls(self.items)` 找出所有已发出但尚未收到结果的 tool_call，逐个补上
    # `[interrupted by the user before this finished]`，再追加一条中断 note、归位 `idle`、清 `_cancel` 并落盘。
    def interrupted(self) -> None:
        """The person stopped the turn. Close tool calls left without a result so the transcript stays valid.
        submit() calls this itself, under the session lock; call it only for a turn that did not go through it."""
        for call_id in self.provider.open_calls(self.items):
            self.items.append(self.provider.tool_result(call_id, "[interrupted by the user before this finished]"))
        self.notes.append("[harness] the user interrupted your previous turn.")
        self.journal("interrupt")
        self.meta["status"] = "idle"
        self._cancel.clear()
        self.save_transcript()
        self.save_meta()

    # =============================================================================================================== #
    # 核心 ReAct 主循环（run_turn）
    #
    # 每一轮迭代的完整数据流：
    #   [1] 预算与取消检查（max_turns / _budget_stop / _check_cancel）
    #   [2] 上下文同步（热加载 transcript 编辑 -> 冻结本地图片 -> flush_notes -> 消费排队用户消息并先落盘后广播）
    #   [3] turn += 1 + 可选静默进度提醒 -> 调用 call_model()
    #   [4] ModelError 精细分流（2 个直接终止分支 + 4 个自动原地自愈分支 + 兜底报错）
    #   [5] API 验收后：清 edited_pending/_edit_tail -> 处理实时 steered -> account() 记账 -> handle_refusal()
    #   [6] provider.digest() 拆解回复与工具调用 -> 空回复静默重试（最多 2 次）-> 处理 incomplete 截断提示
    #   [7] 顺序执行全部工具调用（参数校验 -> tool_bash -> 异常转工具输出，绝不炸毁主循环）
    #   [8] 收尾严格顺序：mid-turn 热加载编辑 -> prune_transformations -> flush_notes -> status_line -> 落盘
    #   [9] 结束条件：无工具调用 且 status != "incomplete" 才返回（被输出上限截断的回复会自动再跑一轮续写！）
    # =============================================================================================================== #
    def run_turn(self, interactive: bool = False) -> tuple[str, str]:
        """Call the model and run its tools until the turn ends; returns (status, summary). A turn ends when the model
        replies without a tool call (summary = the reply; status "done" headless, "replied" interactive) or a stop
        condition is reached."""
        # A session can move between an interactive interface and a headless script.
        self._interactive = interactive
        # 用 `start_turn` 记录本次 submit/run 的起始轮次：
        #   示例：历史会话已累计跑到 turn=12，配置 `max_turns=20`；本次新提交把 `start_turn=12`，
        #   允许本轮从 turn 13 跑到 turn 32（跑满 20 步才触发 `stopped_max_turns`），同时保持全局 turn 号单调递增。
        # Keep session-wide turn numbers while giving each run its own loop budget.
        start_turn = self.meta["turn"]
        empty_replies = 0
        progress = _progress.Reminder() if self.cfg.get("progress_updates") is True else None
        while True:
            # ---- [1] 迭代次数、费用预算与取消信号门禁 ----
            m = self.meta
            if m["turn"] - start_turn >= int(self.cfg.get("max_turns") or 10**9):
                return "stopped_max_turns", f"max_turns={self.cfg.get('max_turns')} reached"
            if reason := self._budget_stop():
                return "stopped_max_cost", reason
            self._check_cancel()
            # ---- [2] 发包前上下文整理（严格四步：热重载编辑 -> 冻结本地图 -> 刷入 notes -> 消费 inbox 并先落盘） ----
            # 细节联动：
            #   1) `_images.capture(self)` 把离线编辑/旧历史里引用的本地图片路径冻结为内容快照，防止后续文件被删/改；
            #   2) `_append_user()` 在 `edited_pending=True` 时会自动把每条新入队的 `pending` 消息也挂进 `_edit_tail`：
            #      这样即使紧接着发包触发“坏编辑回滚”（自愈分支 1），这些刚送达的用户排队消息也不会随回滚丢失！
            self.load_transcript_if_edited()
            # Older histories and offline edits may still refer to local files. Freeze them before the first send.
            frozen = _images.capture(self)
            if frozen is not self.items:
                self.items = frozen
                self.save_transcript()
            self.flush_notes()
            pending = self.take_pending()
            for text, images in pending:
                self._append_user(text, images)
            # [先落盘再 delivered 事务边界]：
            #   示例：模型跑 bash 期间用户在交互界面排队发了“顺便把单测也跑了”。上层收到 `delivered` 事件后就会把该消息
            #   从“待发队列”移入正式对话区。如果先发 `delivered` 再发包而未落盘，一旦下一行 `call_model()` 断网或崩溃，
            #   用户以为已经送达的消息重启后就会凭空蒸发！先 save_transcript + save_meta 再广播 delivered，彻底消除丢消息窗口。
            # Once a message is shown as delivered, a failed request must be resumable even after a restart.
            if pending:
                self.save_transcript()
                self.save_meta()
            for text, images in pending:
                self.journal("user", text=text, queued=True, images=len(images))
                self.observe("delivered", text=text, images=images)
            # ---- [3] 推进轮次、按需注入静默进度提醒（搭便车，不单发请求），然后调用模型 ----
            m["turn"] += 1
            if progress is not None:
                note = progress.note()
                if note:
                    self.append_note(note)
                    self.journal("progress_reminder", count=progress.sent)
                    self.save_transcript()
            self.observe("model_call", turn=m["turn"])
            try:
                resp = self.call_model()
            except ModelError as exc:
                # ---- [4] ModelError 精细分流：2 个前置直出 + 4 个原地自愈（顺序有严格因果依赖！） ----
                # 为什么这 6 个分支按此顺序排列，且绝不会死循环？
                #   1) 排序原则：先拦住“改历史也救不了的配置/超窗错误”，再优先走“代价最小、精度最高”的精确回滚
                #      （自愈 1），最后才依次做“补孤立配对 -> 剥全量图片 -> 剥全量加密思考”的定向清洗。
                #   2) 防死循环不变式（单调消耗）：每个自愈分支生效一次后，对应前置条件立刻归零：
                #      自愈 1 把 edited_pending 置 False；自愈 2/3/4 均返回“实际修复/删除条数”，
                #      若重发后仍报同错，下次返回 0（Falsy）自动穿透到底部 `return "error"`，绝不无限 continue。
                #
                # [前置直出 1] reasoning_effort / effort 参数校验失败（必须排在自愈 1 和自愈 4 之前！）：
                #   示例：切到不支持 `reasoning_effort="xhigh"` 的模型，API 报：
                #     HTTP 400: "Unsupported value 'xhigh' for reasoning_effort"
                #   若排在后面，报错里的 `400` 和 `reasoning` 会被自愈 1 误回滚合法编辑，或被自愈 4 误清空思考历史，
                #   且重发依然报错。放最前面一刀切直接止损。
                # An effort validation error cannot be repaired by rewriting the conversation or dropping thinking.
                if exc.status == 400 and re.search(r"\beffort\b|\breasoning_effort\b", exc.body, re.I):
                    return "error", self.failure_text(exc)
                # [前置直出 2] 上下文窗口彻底溢出：补配对/剥图片/剥思考无法系统性解决超窗，直接上报 `context_full`。
                if _is_overflow(exc):
                    window = f" of {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
                    return "context_full", (f"the context no longer fits the model's window{window} tokens "
                                            f"(last request: {m['last_context_tokens']:,} tokens before this turn)")
                # [自愈分支 1：坏编辑自动回滚] —— 必须排在自愈 2/3/4 之前，代价最小、精度最高
                #   触发条件：存在未验收编辑（edited_pending=True）+ API 明确拒收该编辑（rejects_transcript_edit：
                #   覆盖 HTTP 400、带 messages[i]/input[i] schema 诊断的 HTTP 422、以及 HTTP 200 流内工具配对校验错）
                #   + 磁盘存在最近一次被 API 接受的安全底片 `.state/transcript.last_good.json`。
                #   示例：模型在 bash 里裁剪 transcript.json 时不小心删掉了某条 function_call 却留着它的 output，
                #   同时本轮用户又发了新消息 U_new（保在 _edit_tail 中）。发包后 API 报 400/200 校验错：
                #     - 恢复为 `last_good + self._edit_tail`：精准撤回那次坏编辑，且不丢本轮新消息 U_new；
                #     - 把 API 报错原话放进 harness note 喂回模型，告诉模型刚才哪里改坏了；
                #     - 先将 `edited_pending = False` 再 `save_transcript()`：既防止再次进本分支死循环，
                #       又把“已恢复的历史 + 报错说明”刷新为新的 last_good 底片。
                last_good = self.state_dir / "transcript.last_good.json"
                if self.edited_pending and exc.rejects_transcript_edit() and last_good.is_file():
                    self.items = json.loads(_osutil.read_text(last_good))["items"] + self._edit_tail
                    self._edit_tail = []
                    reason = f"HTTP {exc.status}" if exc.status in (400, 422) else "stream validation"
                    self.append_note(f"[harness] the API rejected your edited transcript ({reason}); "
                                     f"the last accepted transcript was restored. Error: {exc.body[:1500]}")
                    self.journal("transcript_revert", error=exc.body[:1500])
                    self.edited_pending = False
                    self.save_transcript()
                    self.save_meta()
                    continue
                # [自愈分支 2：孤立工具调用配对修复]
                #   适用场景：没有挂起编辑（或底片缺失），但历史里仍残留“有 tool_call 无 tool_result”的断链
                #   （例如异常中断/外部改写/跨协议转换边角），各家 API 报 HTTP 400 且命中 UNPAIRED 正则：
                #     - Anthropic       : "`tool_use` ids were found without `tool_result` blocks"
                #     - OpenAI Responses: "No tool output found for function call ..."
                #     - OpenAI Chat     : "must be followed by tool messages responding to each ..."
                #     - Gemini          : "number of function response parts ..."
                #   `repair_tool_pairs()` 为每个未闭合 call_id 补一条合成错误结果 `NO_RESULT` 并落盘；
                #   实际补齐条数 > 0 才 continue 重发；返回 0 说明不是漏配对（或已无孤立项），穿透到后续分支。
                if exc.status == 400 and UNPAIRED.search(exc.body) and self.repair_tool_pairs():
                    continue
                # [自愈分支 3：毒化坏图清理]
                #   为什么叫“毒化（poison）”？一旦某张损坏 PNG、超限图、或纯文本模型不支持的图片进了 self.items，
                #   今后每一次对话甚至崩溃重启恢复都会反复撞墙导致整个会话报废。
                #   两类触发路径：
                #     1) HTTP 400 / 422 + 报错含 image/vision/multimodal 或命中 image_input_error()；
                #        示例：历史里有截图，随后 `/model` 切到不支持视觉的纯文本模型，报 400 "does not support vision"。
                #     2) HTTP 200 流内错误（StreamFailure -> ModelError(200)）+ 严格命中 image_input_error()；
                #        示例：部分网关先回 200 建 SSE，再在流事件里报 "input_image image_url normalization error"。
                #   自愈动作：`provider.strip_images(self.items)` 原地把历史里每张图替换为文本占位符
                #   `[harness] an attached image was removed because the API rejected it as invalid image data]`。
                #   细节：400/422 额外追加含报错原话与 bash 排查建议的 note；200 流内坏图因占位符已自解释不再重复加 note。
                #   返回值 > 0 才 continue，全部清完后若再报错返回 0 自动停止。
                image_rejected = ((exc.status in (400, 422)
                                   and (re.search(r"\b(?:image|vision|multimodal)\b", exc.body, re.I)
                                        or image_input_error(exc.body)))
                                  or (exc.status == 200 and image_input_error(exc.body)))
                if image_rejected and self.provider.strip_images(self.items):
                    # A rejected image part poisons every later request, including crash resumes: drop the attachments
                    # and keep going rather than losing the run.
                    # strip_images already leaves the existing rejection marker in place of each image.
                    if exc.status in (400, 422):
                        self.append_note(f"[harness] the API rejected an attached image (HTTP {exc.status}), "
                                         "so every image attached so far was removed from your transcript. "
                                         "Inspect such files with bash before viewing them. Error: " + exc.body[:1000])
                    self.journal("image_strip", error=exc.body[:1000])
                    self.save_transcript()
                    self.save_meta()
                    continue
                # [自愈分支 4：失效加密推理/思考签名清理]
                #   适用场景：同一 provider 内用 `/model` 切换模型（如 OpenAI Responses 从 gpt-6-astra 切到 gpt-6-sol，
                #   或 Anthropic 从 claude-opus 切到 claude-sonnet）。同协议切模型不会调用 switch_api() 重转历史，
                #   旧模型产出的 encrypted_content / thinking signature 仍留在 transcript 中；发给新模型时验签失败，
                #   报 HTTP 400 且正文命中 reasoning / encrypted / thinking / signature / thought。
                #   自愈动作：`provider.strip_reasoning(self.items)` 原地剥离全部历史思考块，发 note 告知模型后重发；
                #   同样靠返回值 > 0 保证最多触发一次，绝不死循环。
                if (exc.status == 400 and re.search(r"reasoning|encrypted|thinking|signature|thought", exc.body, re.I)
                        and self.provider.strip_reasoning(self.items)):
                    # Encrypted reasoning only verifies for the model that produced it, e.g. after /model.
                    self.append_note("[harness] the API rejected earlier reasoning items (HTTP 400), so "
                                     "they were removed from your transcript. Error: " + exc.body[:1000])
                    self.journal("reasoning_strip", error=exc.body[:1000])
                    self.save_transcript()
                    self.save_meta()
                    continue
                return "error", self.failure_text(exc)
            except _auth.NeedLogin as exc:
                return "error", f"{exc}"
            # ---- [5] API 验收通过：编辑转正、同步 steered 消息、记账、检查安全拒答 ----
            self.edited_pending = False      # the API accepted what we sent
            self._edit_tail.clear()
            if resp.get("_steered"):
                self.steered(list(resp["_steered"]))
            self.account(resp)
            refused = self.handle_refusal(resp)
            if refused:
                self.save_transcript()
                self.save_meta()
                return "stopped_refusal", refused
            # ---- [6] 拆解模型输出与处理空回复 / 截断回复 ----
            keep_reasoning = bool(self.cfg.get("keep_reasoning_items", True))
            new_items, calls, reply = self.provider.digest(resp, keep_reasoning)
            transformations = resp.get("input_transformations")
            if transformations:                           # reasoning/thinking blocks the API dropped (e.g. after edits)
                self.journal("input_transformations", entries=transformations)
            prune = None
            if isinstance(transformations, list) and transformations:
                prune = getattr(self.provider, "prune_transformations", None)
            if not calls and not reply.strip() and resp.get("status") != "incomplete":
                # [空回复静默自愈]（仅针对 status != "incomplete" 且无文本、无工具调用的空壳响应）：
                #   场景：部分上游偶发返回 `status="completed", output=[]`（或只有空壳思考块）。
                #   4 处防踩坑细节：
                #     1) 不塞空 assistant 回合、不加 harness note：避免污染对话上下文导致模型越聊越懵；
                #     2) 必须抢救 `role == "user"`（`kept_new`）：在 WebSocket live steering 模式下，用户在模型吐空回复前
                #        中途插的话已经被 `self.steered()` 从 `_inbox` 核销并由 `send_ws` 放进了 `new_items`！
                #        若这里整包扔掉 `new_items`，用户的实时插话就会彻底蒸发；只保留 user 项进 `self.items` 即可无损重试；
                #     3) 若服务端通过 `input_transformations` 告知剔除了旧 reasoning，重试前先同步 `prune` 掉，免得下次再带出去；
                #     4) 有界重试：最多静默重试 2 次（连续第 3 次仍为空回复则直接 `return "error"`），一旦拿到正常输出立刻清零计数。
                # A completed API request can still contain no answer. Retry without adding empty assistant turns
                # or extra harness notes to the context; the trace and usage keep every attempt.
                empty_replies += 1
                kept_new = [item for item in new_items if item.get("role") == "user"]
                self.items.extend(kept_new)
                if prune is not None:  # The retry must honor input removals, but not drop what this response added.
                    prune(self.items, transformations, {
                        it["id"] for it in kept_new
                        if it.get("type") == "reasoning" and isinstance(it.get("id"), str)})
                self.save_transcript()
                self.save_meta()
                if empty_replies >= 3:
                    return "error", ("the model returned no assistant text or tool calls in 3 consecutive responses; "
                                     "no final answer was received")
                self.log(f"model returned no assistant text or tool calls; retrying in {RETRY_DELAY_S:g}s "
                         f"({empty_replies}/2)")
                self.observe("retry", reason="the model sent an empty reply", status=None, wait_s=RETRY_DELAY_S,
                             attempt=empty_replies, max_retries=2, layer="empty")
                self._sleep(RETRY_DELAY_S)
                continue
            empty_replies = 0
            if progress is not None:
                progress.observe(reply)
            self.items.extend(new_items)
            if resp.get("status") == "incomplete":
                self.notes.append(f"[harness] the model response was cut off: {json.dumps(resp.get('incomplete_details'))}")
            if reply:
                self.journal("assistant", text=reply)
            # ---- [7] 按序执行本轮全部工具调用（即使 parallel_tool_calls=True 也串行执行以保副作用确定性） ----
            for k, call in enumerate(calls, 1):
                self._check_cancel()
                name = call.get("name")
                try:
                    args = json.loads(call.get("arguments") or "{}")
                except json.JSONDecodeError as exc:
                    args, result = {}, f"{name}: arguments are not valid JSON ({exc})"
                else:
                    result = call.get("invalid") or invalid_arguments(name, args)
                m["tool_calls"] += 1
                self.journal("tool_call", tool=name, args=json.dumps(args, ensure_ascii=False))   # whole: replay and traces need it
                # output: where a bash command's output is being written, for a display to show it as it comes
                self.observe("tool_start", name=name, args=args,
                             output=str(self.out_path(k)) if name == "bash" and result is None else None)
                if result is None:
                    try:
                        if name == "bash":
                            result = self.tool_bash(args, k)
                        else:
                            result = f"unknown tool {name}"
                    except Cancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001  -- a tool error is the model's to see, not a crash
                        result = f"{name}: the tool call failed ({exc.__class__.__name__}: {exc})"
                        self.journal("tool_error", tool=name, error=result[:3000])
                self.items.append(self.provider.tool_result(call.get("call_id"), result))
                self.observe("tool_end", name=name, args=args, result=result)
            # ---- [8] 回合末严格四步收尾（顺序有因果依赖，不可调换！） ----
            # 1) 先采纳模型刚刚在 bash 里对 transcript.json 做的编辑（裁剪历史或尾部贴图）：
            #    必须排在最前面，否则下面的 flush_notes / status_line 就会被磁盘旧文件覆盖，或落盘时把模型的新编辑冲掉；
            self.load_transcript_if_edited(when="mid-turn")   # edited through bash during this turn: keep the edit
            # 2) 同步服务端剪枝：把 API 告知已丢弃的失效旧 reasoning 从本地移除，并用 `new_ids` 白名单保护本轮刚生成的思考块；
            if prune is not None:
                new_ids = {
                    it["id"] for it in new_items
                    if isinstance(it, dict) and it.get("type") == "reasoning" and isinstance(it.get("id"), str)
                }
                prune(self.items, transformations, new_ids)
            # 3) 先把本轮积攒的 note（例如截断提示 `[harness] the model response was cut off` 或编辑加载提示）合并刷入，
            #    再追加单行 `status_line()` 并落盘——确保磁盘上的 `transcript.json` 逐项等于下一轮发包内容，
            #    同时让模型在下一轮开头就能看到截断原因与最新上下文水位；
            self.flush_notes()                                 # so transcript.json is exactly what the next call sends
            if self.cfg.get("status_line", True):
                self.append_note(self.status_line())
            self.save_transcript()
            self.save_meta()
            self.log(self.status_line()[10:] + f" | {len(calls)} tool calls | {len(self.items)} items")
            # ---- [9] 结束判定 & 截断回复自动续跑 ----
            # 示例：模型写长文件时撞上 `max_output_tokens` 被拦腰截断（`status="incomplete"`, `calls=[]`）：
            #   - 第 [6] 步已把半截回复入库，并往 `self.notes` 写了 `cut off` 提示（且第 [8] 步已刷入 transcript）；
            #   - 此处因为 `resp.get("status") == "incomplete"`，**不退出循环**，自动进入下一轮续跑让模型接着写完！
            # 只有“没有工具调用”且“不是输出截断”时，才认为是模型主动收尾，返回 `"replied"`（交互式）或 `"done"`（无头模式）。
            # A reply cut off by the output limit is not the model's decision to stop: it gets another call.
            if not calls and resp.get("status") != "incomplete":
                return ("replied" if interactive else "done"), reply


# 容器独立脚本模式入口与顶层崩溃兜底：
# - `SessionBusy` 返回退出码 2 且绝不写任何会话文件（原持有锁的进程才是当前事实来源）；
# - 任意未捕获异常记录完整 traceback 到 `.state/last_error.txt` 与 harness.log；
# - 关键防毁盘保护：仅当 `agent.state_loaded` 为 True 才调用 `save_transcript(good=False)` 与 `save_meta()`——
#   如果崩溃发生在 `start()` 加载既有历史之前，盲目写盘会把空的 `self.items` 覆写掉原本完整的会话记录！
#   同时传 `good=False` 确保崩溃现场绝不会覆盖安全的 `transcript.last_good.json`。
def main() -> int:
    agent = Agent()
    try:
        return agent.run()
    except SystemExit:
        raise
    except SessionBusy as exc:
        # Another process owns the session. Its files are current; this process loaded nothing to save.
        agent.log(f"not started: {exc}")
        return 2
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        agent.log("crash:\n" + tb)
        agent.meta["status"] = "error"
        agent.meta["crashes"] += 1
        agent.meta["finish_summary"] = "harness process crashed; see .state/last_error.txt"
        if agent.state_loaded:
            try:
                agent.save_transcript(good=False)
                agent.save_meta()
            except Exception:  # noqa: BLE001
                pass
        (agent.state_dir / "last_error.txt").write_text(tb, encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
