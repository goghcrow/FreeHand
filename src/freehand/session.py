"""Sessions on disk, user settings, and the context the first message carries (environment, AGENTS.md).

A session is a runtime directory under $FREEHAND_HOME/sessions/<id>/ with the runtime's usual layout (prompt.md,
config.json, transcript.json, log/, .state/) plus session.json (cwd, created, mode).
"""
from __future__ import annotations

# ======================================================================================================================
# 模块导读：session.py —— 会话磁盘持久化、用户全局配置、信任边界与首条上下文构建中枢
# ======================================================================================================================
# 【模块定位】
#   位于外层交互入口（cli.py / repl.py）与无 UI 核心运行时（runtime/）之间，统一掌管 `$FREEHAND_HOME`（默认
#   `~/.freehand`）下的全局状态与单个会话目录的生命周期：
#
#       $FREEHAND_HOME/
#       ├── config.json          # 用户全局配置（provider、model、gateway、projects 信任表、mcp_servers、hooks 等）
#       ├── config.lock          # 跨进程读写 config.json / models.json 的 flock 互斥锁
#       ├── models.json          # 多服务商共享的模型元数据缓存（context_window 等）
#       ├── AGENTS.md            # 用户级全局指令（所有会话生效）
#       ├── skills/              # 用户级全局技能目录
#       └── sessions/<sid>/      # 单个会话运行目录
#           ├── session.json     # 会话元信息（id、cwd、project、created、interactive、title）
#           ├── config.json      # 本会话创建时冻结的独立运行配置（含 project_instructions 信任快照）
#           ├── prompt.md        # 系统提示词（交互模式追加 INTERACTIVE_NOTE）
#           ├── transcript.json  # 完整对话转录（由 runtime/agent.py 维护校验与落盘）
#           ├── messages.json    # 用户侧消息时间戳记录（决定会话列表排序稳定性）
#           ├── log/journal.jsonl# 事件流水日志（支持回放与 rewind 分叉）
#           └── .state/
#               ├── meta.json    # 运行状态与回合计数（turn、status、finish_summary）
#               └── session.lock # 防止双进程并发修改同一会话的排他 flock
#
# 【上下游调用关系】
#   - 上游调用方：
#       * `cli.py`：登录配置（SERVICES / set_default_provider）、模型刷新、列/删/恢复/分叉会话、信任询问、MCP/Skills 管理；
#       * `repl.py`：新建/恢复/分叉会话、`/model` 与 `/effort` 运行期热切换、首条消息注入 `context_block()`；
#       * `hooks.py`：通过 `load_settings()` 读取用户钩子；
#       * `usercommands.py`：复用 `git_root()`、`skills()`、`front_matter()` 提供斜杠命令。
#   - 下游依赖：
#       * `safepath`：防符号链接逃逸的路径边界校验；
#       * `runtime/{auth, imagefiles, osutil, providers, agent}`：底层凭证、跨平台文件锁与原子替换、模型协议封装；
#       * `mcp`：仅在 `context_block()` 内部惰性导入，打破 `session <-> mcp` 潜在的循环依赖。
#
# 【核心设计思想与关键不变式】
#   1. Fail-Closed 配置读 + 原子事务写：`read_settings()` 遇损坏 JSON 绝不回退空配置，防止后续写回把用户文件覆盖清空；
#      所有配置修改都在 `config.lock` 保护下经“同目录临时文件 + os.replace”原子提交。
#   2. 多服务商配置隔离与防旧会话污染：`USER_SETTINGS` vs `PROVIDER_SETTINGS` 清晰划界；切换默认服务商自动清旧项；
#      旧会话内执行 `/model` 时先核验 `_provider_identity()`，绝不把过时的服务商模型覆写到新的全局默认上。
#   3. 信任一次冻结 & 零代码执行探查：`project_instructions` 在 `create()` 时冻结进会话 `config.json`；所有 git
#      探查强制带 `-c core.fsmonitor=false` 堵死恶意 `.git/config` 自动执行；`SKILL.md` 强制 64 KiB 扫描预算且
#      在头部截断时 fail-closed 禁用模型自动调用。
#   4. Prompt Cache 友好的单次上下文注入：环境、AGENTS.md、技能目录、MCP 清单仅通过 `context_block()` 拼在首条用户
#      消息开头一次，避免每轮动态改动 system prompt 破坏服务端前缀缓存。
#
# 【阅读顺序】
#   全局常量表 -> 配置读写与网关多协议路由 -> 模型选项与身份校验 -> 模型元数据缓存 -> new_config/create ->
#   会话列举/分叉/并发锁 -> 首条上下文构建（GIT/trust/project_files/skills/context_block/own_command）。
# ======================================================================================================================

import contextlib
import json
import os
import platform
import subprocess
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

from freehand import safepath
from freehand.runtime import auth, imagefiles, osutil, providers
from freehand.runtime.agent import DEFAULT_CONFIG, base_model

# 内置基础系统提示词文件路径（所有会话均从此模板复制生成会话内独立 prompt.md）。
PROMPT = Path(__file__).resolve().parent / "prompt.md"
DEFAULT_MODEL = "gpt-6.1-sol"
# 各协议族的默认起始模型：Chat Completions 面向任意第三方兼容端点，不存在统一默认模型故为 None。
DEFAULT_MODELS = {providers.RESPONSES: DEFAULT_MODEL, providers.ANTHROPIC: "claude-opus-5-5", providers.CHAT: None}
EFFORT_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")
# 回收站目录中用于记录删除时间戳的标记文件名（供 cli.py 定期清理过期已删会话）。
TRASHED_AT = ".trashed-at"
# 仅追加到交互式会话（interactive=True）系统提示词末尾的说明；headless 模式直接跑满任务不追加。
# 动机：交互模式下模型若不调工具直接输出文本即代表把话筒交还给人类，必须明确告知这一回合结束语义。
# Appended to the system prompt in interactive sessions only; headless runs use prompt.md unchanged.
INTERACTIVE_NOTE = ("\nThis is an interactive session with a person. A reply without a tool call ends your turn and is "
                    "shown to them; their next message continues the session.\n")
# 【USER_SETTINGS vs PROVIDER_SETTINGS 分工边界】
#   - USER_SETTINGS：全局 `~/.freehand/config.json` 中允许继承复制到单个会话 `config.json` 的全部设置白名单。
#     刻意排除 `projects`、`hooks`、`mcp_servers`、`gateway`、`provider` 等全局控制字段，防止无关全局状态渗入单会话。
#   - PROVIDER_SETTINGS：USER_SETTINGS 的真子集，收录“强绑定于特定服务商/协议/地址”的参数（模型名、api_base、鉴权、
#     自定义请求体、上下文窗口、单模型选项、服务等级等）。
#   为何必须区分这两组？当用户通过 `freehand login <other>` 切换默认服务商，或在命令行用 `--provider` 临时换服务商
#   开新会话时，通用偏好（如 `bash_timeout_s`、`reasoning_effort`、重试策略、cache_keepalive）应当保留继承，
#   而旧服务商遗留的 `PROVIDER_SETTINGS` 必须清除/忽略——否则就会把 Anthropic 的模型名或 OpenRouter 的 api_base
#   张冠李戴地塞进 OpenAI 会话里！
USER_SETTINGS = ("model", "reasoning_effort", "api_base", "auth", "api_key_env", "bash_timeout_s", "request_extra",
                 "shell_environment_policy", "retry_budget_s", "request_max_retries", "stream_max_retries",
                 "unbounded_connection_retries", "stream_idle_timeout_ms", "progress_updates",
                 "next_question", "send_reasoning", "image_max_bytes",
                 "context_window", "max_output_tokens", "model_options", "service_tier",
                 "cache_keepalive_s", "cache_keepalive_max")
# 默认不设总重试时间墙（None 表示仅受单次请求/流的重试次数上限约束）。
RETRY_BUDGET_S = None
PROVIDER_SETTINGS = ("model", "api_base", "auth", "api_key_env", "request_extra", "context_window",
                     "max_output_tokens", "image_max_bytes", "model_options", "service_tier")
# 目录指令回退清单：当某级目录不存在 `AGENTS.md` 时，按此顺序查找兼容指令文件（默认兼容 Claude Code 的 CLAUDE.md）。
INSTRUCTION_FALLBACKS = ["CLAUDE.md"]          # setting `instruction_fallbacks`: read when a directory has no AGENTS.md
# `freehand login <service>` 的内置服务商预设表：
#   - openai / anthropic 直连官方默认地址（省略 api_base，由 provider 自身默认值提供）；
#   - openrouter / gemini / deepseek 通过 OpenAI Chat Completions 兼容协议接入，自带预设 api_base 与推荐默认模型。
# Built-in API-key presets for `freehand login <service>`. Any other OpenAI/Anthropic-compatible endpoint can be
# configured directly via `--provider` / `--api-base` / `--api-key-env` (or ~/.freehand/config.json).
SERVICES: dict[str, dict[str, Any]] = {
    "openai": {"label": "OpenAI", "provider": providers.RESPONSES, "api_key_env": "OPENAI_API_KEY"},
    "anthropic": {"label": "Anthropic", "provider": providers.ANTHROPIC, "api_key_env": "ANTHROPIC_API_KEY"},
    "openrouter": {"label": "OpenRouter", "provider": providers.CHAT, "api_key_env": "OPENROUTER_API_KEY",
                   "api_base": "https://openrouter.ai/api/v1", "model": "anthropic/claude-opus-5.5"},
    "gemini": {"label": "Google Gemini", "provider": providers.CHAT, "api_key_env": "GEMINI_API_KEY",
               "api_base": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-4-neon"},
    "deepseek": {"label": "DeepSeek", "provider": providers.CHAT, "api_key_env": "DEEPSEEK_API_KEY",
                 "api_base": "https://api.deepseek.com/v1", "model": "deepseek-v4-pro"},
}
# 内置模型上下文窗口兜底表（单位：token）。
# 动机：查询时始终优先读取实时拉取的 `$FREEHAND_HOME/models.json`，但不少第三方接口的 `GET /models` 并不返回
# context window，或者用户从未运行过 `freehand models`；此表保证上下文占用率展示与自动压缩阈值开箱即准确。
# Built-in fallback context windows; models.json is preferred when present.
CONTEXT_WINDOWS = {"gpt-6.2-astra": 1050000, "gpt-6.2-sol": 1050000, "gpt-6.1-terra": 1050000,
                   "gpt-6.1-sol": 500000, "gpt-6-astra": 272000, "gpt-6-sol": 272000, "gpt-6-luna": 272000,
                   "gpt-5.6-sol": 272000, "gpt-5.6-terra": 272000, "gpt-5.6-luna": 272000,
                   # Anthropic documented model context windows, 2026-11
                   "claude-fable-5-2": 1000000, "claude-fable-5-1": 1000000, "claude-fable-5": 1000000,
                   "claude-opus-5-5": 1000000,
                   "claude-opus-5": 1000000, "claude-opus-4-8": 1000000, "claude-opus-4-7": 1000000,
                   "claude-opus-4-6": 1000000, "claude-sonnet-4-6": 1000000, "claude-sonnet-5-5": 1000000,
                   "claude-sonnet-5": 1000000, "claude-haiku-5-5": 1000000, "claude-haiku-4-5": 200000,
                   "claude-sonnet-4-5": 200000, "claude-opus-4-5": 200000,
                   # Mainstream third-party models when GET /models omits a context window.
                   "gemini-4-neon": 1048576, "gemini-4-hydrogen": 1048576, "gemini-4-carbon": 1048576,
                   "gemini-4-argon": 1048576, "gemini-3.8-flash": 1048576, "gemini-3.1-pro-preview": 1048576,
                   "gemini-2.5-pro": 1048576, "gemini-2.5-flash": 1048576,
                   "deepseek-v4-pro": 1048576, "deepseek-v4.1-flash": 1048576, "deepseek-v4-flash": 1048576,
                   "deepseek-chat": 128000, "deepseek-reasoner": 128000,
                   "kimi-k3.1-pro": 1048576, "kimi-k3": 1048576, "kimi-k2.7-code": 262144, "kimi-k2.6": 262144,
                   "qwen4-max": 1000000, "qwen3.8-max": 1000000, "qwen3.8-flash": 1000000,
                   "glm-5.3": 1048576, "glm-5.3-flash": 1048576, "glm-5": 200000, "glm-4.7": 200000,
                   "MiniMax-M3": 1000000, "MiniMax-M3.1-Flash": 1048576, "minimax-m3": 1000000,
                   "minimax-m3.1-flash": 1048576, "mistral-large-4": 1048576, "mistral-large-4-0": 1048576,
                   "devstral-2512": 262144, "gpt-oss-120b": 131072,
                   "grok-4.7": 500000, "grok-4.6": 500000, "grok-4.5": 500000, "grok-4": 256000}


def sessions_dir() -> Path:
    return auth.home() / "sessions"


# Fail-Closed 配置异常：当 `~/.freehand/config.json` 存在但不可读、JSON 语法错误或顶层不是 dict 时抛出。
# 为什么绝不能静默返回 `{}`？因为一旦静默当作默认配置继续运行，后续任何 `save_setting()` / `set_trust()` /
# `login` 写操作都会基于 `{}` 写回磁盘，瞬间把用户手写的整份配置文件彻底抹除！
class SettingsError(ValueError):
    """config.json is there but cannot be used; the message says where and why."""


def settings_path() -> Path:
    return auth.home() / "config.json"


# 严格（Fail-Closed）读取用户全局设置：
#   - 文件不存在：正常返回 `{}`（全新安装态）；
#   - 存在但读失败 / 编码错 / JSON 语法错 / 顶层非 JSON 对象：一律抛 SettingsError 并给出精确行列号。
# CLI 入口 `cli.main()` 启动即调此函数拦住损坏配置，所有写入事务（save_setting / set_trust 等）也必须走此函数。
def read_settings() -> dict[str, Any]:
    """The person's settings; {} when there is no file. A file that is not a JSON object raises SettingsError, so
    that nothing goes on as if the settings were the defaults (and nothing writes over what is in the file)."""
    path = settings_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        raise SettingsError(f"{path} cannot be read ({exc}).") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SettingsError(f"{path} is not valid JSON (line {exc.lineno}, column {exc.colno}: {exc.msg}). Fix it, or "
                            "move the file away to start from the defaults.") from None
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must hold a JSON object ({{...}}), not {type(data).__name__}. Fix it, or move "
                            "the file away to start from the defaults.")
    return data


# 宽松只读包装：仅用于运行中的只读读取场景（启动门禁已在 cli.main 用 read_settings 校验过），防止会话进行到一半时
# 用户顺手编辑坏了 config.json 导致当前正在执行的会话直接崩溃。
def load_settings() -> dict[str, Any]:
    """The settings, or {} when the file cannot be used: the command line refuses to start with such a file
    (cli.main), so this only happens when it breaks while a session is open."""
    try:
        return read_settings()
    except SettingsError:
        return {}


# 读取统一多模型网关配置（如 LiteLLM 或公司内部代理）：只需配置一个 `gateway.api_base`（可选 `api_key_env`、
# `anthropic_api_base`、`accounts`），即可用同一把凭证根据模型名自动分流到不同协议端点。
def gateway() -> dict[str, Any] | None:
    """The "gateway" setting: one service that serves GPT through the Responses API and Claude through the Messages
    API with one key (such as LiteLLM), e.g. {"api_base": "http://127.0.0.1:4000/v1", "api_key_env": "..."}.
    With it, the model's name picks the API, for new sessions and for /model."""
    gw = load_settings().get("gateway")
    return gw if isinstance(gw, dict) and gw.get("api_base") else None


# 多协议网关按模型名路由规则：
#   1. 含 `"claude-"` -> Anthropic Messages API。注意若未显式配 `anthropic_api_base`，会自动剥离 `api_base` 末尾的
#      `/v1`，因为 Anthropic 官方 SDK 内部会自动追加 `/v1/messages`（不剥离就会拼出 `/v1/v1/messages` 404）；
#   2. 含 `"gemini-"` -> OpenAI Chat Completions API（许多聚合网关仅在该端点提供 Gemini，不支持 Responses API）；
#   3. 其余模型（GPT 等） -> OpenAI Responses API。
#   同时把 `gw.get("accounts")`（模型前缀 -> 账号/deployment 映射）透传下去，供 `providers.deployment()` 做路由改写。
def gateway_route(model: str, gw: dict[str, Any]) -> dict[str, Any]:
    """Provider settings for *model* through the gateway: Claude models (a name containing "claude-") take the
    Messages API at the base without /v1 (the SDK adds it), or at gw["anthropic_api_base"]; Gemini models (a name
    containing "gemini-") Chat Completions at the base, since some gateways serve them only there; the rest the
    Responses API. gw["accounts"] (prefix -> account) goes along: the runtime pins those models to that account."""
    base = str(gw["api_base"]).rstrip("/")
    route = {"api_key_env": gw.get("api_key_env"), "auth": "api_key", "accounts": gw.get("accounts")}
    if "claude-" in model:
        return {"provider": providers.ANTHROPIC, **route,
                "api_base": gw.get("anthropic_api_base") or (base[:-3] if base.endswith("/v1") else base)}
    if "gemini-" in model:
        return {"provider": providers.CHAT, "api_base": base, **route}
    return {"provider": providers.RESPONSES, "api_base": base, **route}


# 跨进程配置写互斥锁：串行化多个 FreeHand 进程对 `config.json` / `models.json` 的 Read-Modify-Write 事务。
# 为什么使用独立的 `config.lock` 而不是直接 flock `config.json` 本身？
# 因为写入走 `_atomic_write_json`（临时文件 + `os.replace`），每次写入都会替换掉 `config.json` 的 inode；
# 若锁在旧 inode 上，另一个进程打开新 inode 后就能同时拿到锁，导致并发覆盖（Lost Update）！独立锁文件 inode 稳定不变。
@contextlib.contextmanager
def _settings_lock() -> Iterator[None]:
    """Serialize config.json / models.json read-modify-write across concurrent CLI and Web processes."""
    home = auth.home()
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "config.lock", "a+") as f:
        osutil.lock(f)
        try:
            yield
        finally:
            osutil.unlock(f)


# 原子 JSON 落盘：在同一目录下写入带 `pid + 6位随机hex` 的隐藏临时文件，再通过 `os.replace` 一次性切换目录项。
# 同目录确保同一文件系统挂载点（避免跨设备 EXDEV），即使中途断电或 Ctrl-C 中断也不会留下半截损坏的 JSON 文件。
def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    osutil.replace(tmp, path)


def write_settings(data: dict[str, Any]) -> None:
    """Through a temporary file, so that an interrupted write leaves the old settings."""
    _atomic_write_json(settings_path(), data)


# 计算切换到目标模型 `model` 时需要更新的配置补丁。
# 核心机制（基线复位 + 单模型覆盖）：
#   用户可在 `config.json` 的 `model_options` 中为个别模型定制参数（例如给某推理模型设更高的 `reasoning_effort`、
#   定制 `max_output_tokens` 或 `service_tier`）。为了防止会话中“从模型 A 切到模型 B 时残留模型 A 的特殊参数”，
#   这里先全部回退到建会话时快照的 `model_defaults` 基线，再把 `model_options[model]` 中非 None 的显式项叠加上去，
#   最后若未显式指定 `context_window`，则自动查模型元数据表补齐对应窗口大小。
def model_changes(config: dict[str, Any], model: str) -> dict[str, Any]:
    """Only explicitly configured per-model options override provider defaults."""
    options = config.get("model_options") or {}
    if not options:
        # 无 per-model 定制时的快路径：仅刷新 context_window，不动用户已调好的 reasoning_effort 等字段。
        window = (config.get("model_defaults") or {}).get("context_window")
        return {"context_window": window or context_window(model)}
    defaults = config.get("model_defaults") or {}
    changed: dict[str, Any] = {k: defaults.get(k) for k in ("context_window", "max_output_tokens", "image_max_bytes",
                                                            "request_extra", "service_tier")}
    changed["reasoning_effort"] = defaults.get("reasoning_effort", DEFAULT_CONFIG["reasoning_effort"])
    changed.update({k: v for k, v in (options.get(model) or {}).items() if v is not None})
    if not changed.get("context_window"):
        changed["context_window"] = context_window(model)
    return changed


# 恢复已有会话（`--resume`）时，将命令行本次传入的 `--model` / `--effort` 等运行期覆盖应用到会话 config。
# 两个易错边界：
#   1. 如果 `--model` 与会话原本保存的模型名相同，不算“切换模型”，不跑 `model_changes()`，从而保留会话里之前
#      手工 `/effort` 改过的推理强度等状态；
#   2. 真正换了模型后，先应用新模型的 `model_changes()`，最后再 `config.update(overrides)`，确保用户在命令行显式
#      指定的 `--effort` 优先级高于 `model_options` / `model_defaults` 带来的默认 effort。
def apply_run_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Apply --model and --effort to a resumed session's config for this run. A new model brings its own context
    window and output limits, as /model and a new session give it, so the context meter follows the
    model in use rather than the one the session was saved with."""
    if not overrides:
        return
    model = overrides.get("model")
    # Repeating the saved model is not a model switch; keep the session's saved settings (such as explicit effort).
    if model and str(model) != config.get("model"):
        config.update(model_changes({**config, **overrides}, str(model)))
    # Only inherited settings should be fitted to the model, not an explicit --effort.
    config.update(overrides)


# 在跨进程配置锁内安全更新单个全局设置键；若原 config.json 已损坏则直接由 read_settings() 抛 SettingsError 止损。
def save_setting(key: str, value: Any) -> None:
    """Set one key. Raises SettingsError rather than replace a file it could not read."""
    with _settings_lock():
        data = read_settings()
        data[key] = value
        write_settings(data)


# 提取一份配置所属的“服务商身份五元组”：(provider名, 归一化api_base, 解析后的key环境变量名, 归一化auth模式, gateway)。
# 其中 `auth="auto"` 归一化为 `"api_key"`，使显式与隐式 API-key 配置被识别为同一身份；供 `save_session_setting()`
# 与 `set_default_provider()` 判断两份配置是否属于同一个后端服务商。
def _provider_identity(config: dict[str, Any]) -> tuple[Any, ...]:
    name = config.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    base = str(config.get("api_base") or prov.api_base).rstrip("/")
    mode = config.get("auth") or "auto"
    if mode == "auto":
        mode = "api_key"
    return (name, base, providers.key_env(config, prov) or "", mode, config.get("gateway"))


# 在会话内执行 `/model` 或 `/effort` 后，将偏好同步写回全局默认配置（仅当该会话与当前全局配置仍同属一个服务商）。
# 【防旧会话污染动机】
#   设想用户昨天开了个 Anthropic 会话，今天把全局默认切成了 OpenAI（或切到了公司 gateway）；随后又回到昨天的旧
#   Anthropic 终端里敲 `/model claude-sonnet-5`。若无此身份校验，这行回写会把全局默认 `model` 覆盖成 Claude，
#   导致明天所有新开的 OpenAI 会话全部报错“模型不存在”！通过比对 gateway 与 `_provider_identity` 彻底杜绝跨服务商污染。
def save_session_setting(config: dict[str, Any], key: str, value: Any) -> None:
    """A model selected in an older provider config must not overwrite a different new-session default."""
    with _settings_lock():
        data = read_settings()
        if config.get("gateway") != data.get("gateway"):
            return
        if not config.get("gateway") and _provider_identity(config) != _provider_identity(data):
            return
        data[key] = value
        write_settings(data)


def service_settings(service: str) -> dict[str, Any]:
    """Extra provider settings for a built-in *service* preset (empty for direct OpenAI/Anthropic)."""
    preset = SERVICES.get(service) or {}
    if not preset.get("api_base"):
        return {}
    return {k: preset[k] for k in ("api_base", "api_key_env", "model") if k in preset}


# 切换新会话的全局默认服务商（如 `freehand login anthropic` / `freehand login openrouter`）。
# 当目标身份与原全局身份不同时，自动剥离原配置里的全部 `PROVIDER_SETTINGS` 和 `gateway`（防止残留旧服务商的
# `model`/`api_base`/`request_extra`/`model_options`），并把实际移除的键名返回给 CLI 向用户打印透明提示。
def set_default_provider(name: str, extra: dict[str, Any] | None = None) -> list[str]:
    """Make *name* the provider of new sessions (with optional preset keys like api_base / api_key_env / model).
    Removed provider-specific keys are returned for the CLI notice."""
    extra = {k: v for k, v in (extra or {}).items() if v is not None}
    with _settings_lock():
        data = read_settings()
        target = {"provider": name, **extra}
        changed = _provider_identity(target) != _provider_identity(data)
        dropped = [k for k in PROVIDER_SETTINGS if k in data and k not in extra] if changed else []
        if changed:
            for k in PROVIDER_SETTINGS:
                data.pop(k, None)
            data.pop("gateway", None)
        data["provider"] = name
        data.update(extra)
        write_settings(data)
        return dropped


# 发起请求前的本地凭证预检：仅针对“直连 OpenAI / Anthropic 官方公网端点且确实缺失 API Key”的情况给出友好指引。
# 为什么对 `auth == "none"`、`provider == CHAT` 或自定义 `api_base` 一律返回 None 放行？
# 因为本地推理服务（Ollama / vLLM / LM Studio）或内网网关往往免密或采用自定义认证机制，不应在本地预检误拦。
def credentials_problem(cfg: dict[str, Any]) -> str | None:
    """Why a session with this config has nothing to sign its requests with, in words for the person. None when it
    has, and for any service but the two public ones: a gateway or a local server may need no key at all."""
    name = str(cfg.get("provider") or providers.RESPONSES)
    prov = providers.get(name)
    mode = str(cfg.get("auth") or "auto")
    env = str(providers.key_env(cfg, prov) or "")
    if mode == "none" or name == providers.CHAT:
        return None
    if str(cfg.get("api_base") or prov.api_base).rstrip("/") != prov.api_base.rstrip("/"):
        return None
    if mode in ("auto", "api_key") and providers.api_key(env):
        return None
    # 安全/文案细节：若用户把 api_key_env 填成了非标准文本，不原样回显用户输入，只对标准默认环境变量名直接点名提示。
    # A custom setting is user input, not necessarily a variable name. Show only the documented defaults.
    if name == providers.ANTHROPIC:
        hint = "ANTHROPIC_API_KEY" if env == "ANTHROPIC_API_KEY" else "the configured key variable"
        return (f"No Anthropic API key. Save one with `freehand login anthropic`, or set {hint}.\n"
                "(Claude subscriptions cannot be used; Claude models need an API key.)")
    hint = "OPENAI_API_KEY" if env == "OPENAI_API_KEY" else "the configured key variable"
    return ("No OpenAI API key. One of these sets Freehand up:\n"
            f"  freehand login openai      save an OpenAI API key (or set {hint})\n"
            "  freehand login anthropic   save an Anthropic API key and use Claude models")


def _read_models(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(osutil.read_text(path))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


# 进程内模型目录缓存锁：不仅保护单槽 LRU 缓存读写，也把 cache miss 时的数 MB JSON 反序列化串行化，避免并发请求重复解析。
_models_lock = threading.Lock()


# 以 `(path, _stamp(path))` 为键的单槽 LRU 缓存：只要磁盘文件未发生变化，直接零开销复用内存 dict。
@lru_cache(maxsize=1)
def _models_at(path: Path, stamp: tuple[int, ...]) -> dict[str, Any]:
    return _read_models(path)


# 返回 `$FREEHAND_HOME/models.json` 的进程内只读快照。
# 关键不变式：调用方严禁原地修改返回的 dict！所有写路径（如 refresh_models）必须在 `_settings_lock()` 下独立重读并原子替换，
# 替换产生的新 inode 会被 `_stamp(path)` 立刻捕捉，从而自动令此缓存失效。
def models_cache() -> dict[str, Any]:
    """Read-only snapshot. Writers read their own copy under the settings lock, never editing this one."""
    path = auth.home() / "models.json"
    # Creation, history and the live greeting all need the same multi-megabyte catalog. Serialize cache
    # misses too: a sidebar refresh can be reading it at the same time as a new conversation.
    with _models_lock:
        stamp = _stamp(path)
        return _models_at(path, stamp) if stamp is not None else {}


# 从远端拉取可用模型列表及元数据，增量合并写入共享缓存 `$FREEHAND_HOME/models.json`。
# 协议适配与健壮性细节：
#   1. Anthropic 使用官方 SDK 拉取单页 `limit=1000`（刻意不迭代自动分页器，防止异常服务端引发无界 HTTP 请求）；
#   2. OpenAI 及各类兼容网关直连 `GET /models`，按优先级兼容主流接口不同的上下文窗口字段名（`context_window` /
#      `context_length` / `max_model_len` / `input_token_limit` / OpenRouter 的 `top_provider.context_length`）；
#   3. 多服务商共享同一份 `models.json`：写入时在 `_settings_lock()` 内以 `slug` 为键增量 merge，仅覆盖非 None 字段，
#      绝不清空其他服务商或历史上已缓存的字段（如 `input_modalities`）。
def refresh_models(token: str, api_base: str, provider: str = providers.RESPONSES,
                   timeout: float = 60) -> list[dict[str, Any]]:
    """Fetch the model list with its metadata (context windows) and cache it in $FREEHAND_HOME/models.json."""
    if provider == providers.ANTHROPIC:
        with providers.anthropic_client(token, api_base, max_retries=0, timeout=timeout) as client:
            # One page is enough for discovery; iterating the SDK pager can issue unbounded requests.
            models = [{"slug": m.id, "display_name": m.display_name, "context_window": m.max_input_tokens,
                       "visibility": "list"} for m in client.models.list(limit=1000).data]
    else:
        data = auth.get_json(f"{api_base.rstrip('/')}/models", token, timeout=timeout)
        models = data.get("models") or [
            {"slug": m.get("id"), "display_name": m.get("name") or m.get("display_name"),
             "context_window": (m.get("context_window") or m.get("context_length") or m.get("max_model_len")
                                or m.get("input_token_limit") or (m.get("top_provider") or {}).get("context_length"))}
            for m in data.get("data") or [] if isinstance(m, dict)
        ]
    with _settings_lock():
        previous = _read_models(auth.home() / "models.json")
        known = previous.get("models") or {}               # one cache for every provider: keep the others' entries
        for m in models:
            if not m.get("slug"):
                continue
            prev = known.get(m["slug"]) if isinstance(known.get(m["slug"]), dict) else {}
            merged = {**prev, **{k: m.get(k) for k in ("display_name", "context_window", "visibility",
                                                       "input_modalities") if m.get(k) is not None}}
            known[m["slug"]] = merged
        _atomic_write_json(auth.home() / "models.json", {"fetched": time.time(), "models": known})
    return models


# 按四级回退查询模型的上下文窗口大小：
#   1. `models.json` 缓存（用 `type(cached) is int` 精准排除 bool，并限制合理范围 `(0, 1e8]` 抵御脏缓存）；
#   2. 内置表 `CONTEXT_WINDOWS` 精确匹配；
#   3. 剥离日期/后缀的 `base_model(model)` 匹配；
#   4. `base_model` 小写匹配（兼容第三方大小写混用如 `MiniMax-M3` vs `minimax-m3`）。
def context_window(model: str, *, cache: dict[str, Any] | None = None) -> int | None:
    known = (models_cache().get("models") or {}) if cache is None else cache
    entry = known.get(model)
    cached = entry.get("context_window") if isinstance(entry, dict) else None
    cached = cached if type(cached) is int and 0 < cached <= 100_000_000 else None
    bm = base_model(model)
    return cached or CONTEXT_WINDOWS.get(model) or CONTEXT_WINDOWS.get(bm) or CONTEXT_WINDOWS.get(bm.lower())


# 合成一个新会话的自包含 `config.json`（按优先级叠加：内置默认 -> 全局用户配置 -> 网关路由 -> 交互模式默认 ->
# 单模型 model_options -> 命令行 overrides -> 最终收口 api_key_env）。
# 架构原则：每个会话创建后即独立持有自己的 `config.json`，之后用户修改全局默认服务商或参数，绝不会暗中破坏已存在的老会话。
def new_config(cwd: Path, *, interactive: bool, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The config.json a session started in *cwd* now would get: the settings, the gateway's route, the overrides."""
    settings = load_settings()
    gw = settings.get("gateway")
    gw = gw if isinstance(gw, dict) and gw.get("api_base") else None
    # 命令行显式指定 `--provider` 时，强制旁路全局 gateway，尊重用户本次直连特定服务商的意图。
    if (overrides or {}).get("provider"):
        gw = None
    route = None
    if gw:
        model = str((overrides or {}).get("model") or settings.get("model") or DEFAULT_MODEL)
        route = {"model": model, **gateway_route(model, gw)}
    name = ((route or {}).get("provider") or (overrides or {}).get("provider")
            or settings.get("provider") or providers.RESPONSES)
    prov = providers.get(name)
    config: dict[str, Any] = {"provider": name, "model": DEFAULT_MODELS.get(name),
                              "reasoning_effort": DEFAULT_CONFIG["reasoning_effort"], "workdir": str(cwd),
                              "auth": "auto",
                              "api_key_env": None, "retry_budget_s": RETRY_BUDGET_S}
    if prov.api_base:
        config["api_base"] = prov.api_base
    # 仅当目标服务商与全局配置一致（或同走网关）时才继承 `PROVIDER_SETTINGS`，避免把旧服务商的模型/端点带到新服务商。
    same = bool(route) or (settings.get("provider") or providers.RESPONSES) == name
    config.update({k: v for k, v in settings.items() if k in USER_SETTINGS and (same or k not in PROVIDER_SETTINGS)})
    config.update(route or {})
    if interactive:
        # 交互会话不限最大回合数（人类可随时 Ctrl-C 打断），并开启推理摘要和默认进度回报；headless 保持关闭免刷屏。
        config.update(max_turns=None, reasoning_summary="auto")   # no turn cap: the person can interrupt any time
        # Someone is watching: tell them what is happening unless they said no. Headless runs keep the runtime's off.
        config.setdefault("progress_updates", True)
    config["gateway"] = gw
    # 快照记录会话级基线 `model_defaults`，供后续在会话里通过 `/model` 切换不同模型时作为复位基线。
    config["model_defaults"] = {k: (overrides or {}).get(k, config.get(k)) for k in
                                ("reasoning_effort", "context_window", "max_output_tokens", "image_max_bytes",
                                 "request_extra", "service_tier")}
    model = str((overrides or {}).get("model") or config.get("model") or "")
    config.update(model_changes(config, model))
    config.update(overrides or {})
    # 刻意用 `if "context_window" not in config` 而非 `setdefault`：后者会无条件求值参数，进而白白触发读取数 MB 的 models.json。
    if "context_window" not in config:              # setdefault would read the model catalogue to offer a value
        config["context_window"] = context_window(str(config["model"])) if config.get("model") else None
    # 安全收口顺序：必须在最终 `provider` 与 `api_base` 尘埃落定后的**最后一步**才解析 `api_key_env`！
    # `providers.key_env()` 仅在 `api_base` 等于官方默认地址时才自动填充 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`，
    # 指向自定义代理地址时返回 None，彻底防止把官方 API Key 意外发给第三方陌生端点。
    # Last, once the address is settled: the provider's own key only goes to the provider's own address.
    config["api_key_env"] = providers.key_env(config, providers.get(config.get("provider")))
    return config


# 在 `$FREEHAND_HOME/sessions/` 下创建并初始化一个新的会话目录。
# 两个关键设计点：
#   1. 会话 ID 采用 `YYYYMMDD-HHMMSS-<6位随机hex>`：天然按时间字典序排列，随机后缀避免同一秒内并发建会话撞名；
#   2. 信任状态一次冻结（Freeze Trust Once Per Session）：在创建会话的瞬间就把 `project_instructions`（是否允许加载
#      当前项目的 `AGENTS.md` 与 project skills）写入本会话的 `config.json`（无项目会话 `project=False` 强制关闭）。
#      此后无论在何处 `--resume` 或 `/fork` 该会话，都以冻结值作准，避免未授权项目文件在事后被偷偷注入上下文。
def create(cwd: Path, *, interactive: bool, overrides: dict[str, Any] | None = None, project: bool = True) -> Path:
    sid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    d = sessions_dir() / sid
    d.mkdir(parents=True)
    prompt = PROMPT.read_text(encoding="utf-8")
    (d / "prompt.md").write_text(prompt + (INTERACTIVE_NOTE if interactive else ""), encoding="utf-8", newline="\n")
    config = new_config(cwd, interactive=interactive, overrides=overrides)
    # Decided once, when the session starts: a folder the person has not said they trust keeps its AGENTS.md and
    # project skills out of the context, wherever the session was started from.
    config.setdefault("project_instructions", trust(cwd) is True if project else False)
    if not project:
        config.update(workdir=str(cwd), project_instructions=False)
    (d / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    info = {"id": sid, "cwd": str(cwd), "project": str(cwd) if project else None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "interactive": interactive}
    (d / "session.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return d


# 读取轻量级会话头（仅读 session.json），便于列举过滤时尽早跳过不匹配的目录。
def _header(d: Path) -> dict[str, Any]:
    try:
        data = json.loads(osutil.read_text((d / "session.json")))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def info(d: Path, *, include: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
    data = _header(d)
    return _details(d, data) if data and (not include or include(data)) else {}


# 补全会话详情：整合 `.state/meta.json`（回合数与 mtime）、`messages.json`（用户最后提问时间）与标题。
# 【列表排序稳定性动机】
#   为什么用 `asked`（人类最后一次发消息的时间）而不是文件 mtime（`updated`）作为排序主指标？
#   因为 Agent 后台跑工具时每一步都在刷新 `.state/meta.json`；若按 mtime 排序，正在运行的会话就会在用户列表里
#   不断上下跳动。按“人类上次提问时间”排序让列表顺序稳定可预期，仅在早期无 `messages.json` 时回退 `updated`。
def _details(d: Path, data: dict[str, Any]) -> dict[str, Any]:
    try:
        meta = json.loads(osutil.read_text((d / ".state" / "meta.json")))
    except (FileNotFoundError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    data["turns"] = meta.get("turn", 0)
    data["updated"] = (d / ".state" / "meta.json").stat().st_mtime if meta else (d / "session.json").stat().st_mtime
    # when the person last sent a message: what lists are ordered by, so a session does not move while it works
    try:
        records = json.loads(osutil.read_text((d / "messages.json")))
        data["asked"] = float(records[-1]["time"]) if records else 0.0
        data["has_messages"] = bool(records)
    except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError):
        data["asked"], data["has_messages"] = 0.0, False
    data["asked"] = data["asked"] or data["updated"]
    data["title"] = data.get("title") or first_user_text(d)
    data["path"] = d
    data["meta"] = meta
    return data


# 容错读取 `transcript.json`：同时兼容运行时默认写入的 `{"items": [...]}` 包装结构和用户手动裁剪后的裸 list。
def _transcript_items(d: Path) -> list[dict[str, Any]]:
    """Read transcript.json whether wrapped in {"items": [...]} or edited as a bare list."""
    try:
        data = json.loads(osutil.read_text((d / "transcript.json")))
    except (FileNotFoundError, ValueError, OSError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    return [it for it in items if isinstance(it, dict)]


# 从会话转录中提取人类说的第一句话作为默认会话标题：
#   - 兼容不同协议族的 `content` 形态（Chat Completions 纯文本存为裸 str，Responses/Anthropic 存为 content part 数组）；
#   - 用 `rsplit("</context>", 1)[-1]` 剥离首条消息开头注入的 `<context>...</context>` 块（即使用户指令文件里
#     出现过 `</context>` 字样，从最右侧切分也能确保整个上下文块被干净剥离），再取首行送入 `clip_title()`。
def first_user_text(d: Path) -> str:
    """The person's first words in the session, without the context block that precedes them."""
    for it in _transcript_items(d):
        if it.get("role") == "user":
            content = it.get("content") or []
            # Chat Completions keeps a message without images as a bare string, the other APIs as a list of parts
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "".join(c["text"] for c in content if isinstance(c, dict) and isinstance(c.get("text"), str))
            else:
                text = ""
            text = text.rsplit("</context>", 1)[-1].strip()
            return clip_title(text.splitlines()[0]) if text else ""
    return ""


# 截断过长的首行作为标题：若在后半段（`space > limit // 2`）能找到空格则按词边界断行再加省略号 `…`，避免把英文单词
# 拦腰截断显得像显示故障；对中文或无空格的长路径则直接按字数截断，避免标题被回退缩得过短。
def clip_title(line: str, limit: int = 80) -> str:
    """A first line too long to be a title, ended at a word with an ellipsis: cut mid-word, it reads as a fault."""
    if len(line) <= limit:
        return line
    cut = line[:limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:                            # text without spaces (Chinese, a path) is cut where it is
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + "…"


# 列出所有发生过真实交互的会话（至少发过消息或跑过一轮模型调用），按人类最后提问时间 `asked` 倒序排列；
# 借此自动过滤掉刚启动就立刻退出、没有任何对话内容的空壳目录。
def all_sessions() -> list[dict[str, Any]]:
    """Every session the person has sent a message in, or that has run a model call; the one they wrote to last
    first."""
    root = sessions_dir()
    if not root.is_dir():
        return []
    found = [info(d) for d in root.iterdir() if d.is_dir() and (d / "session.json").exists()]
    return sorted((s for s in found if s.get("turns") or s.get("has_messages")), key=lambda s: s["asked"],
                  reverse=True)


# 文件变化指纹四元组 `(st_ino, st_size, st_mtime_ns, st_ctime_ns)`，专供 `models_cache()` 判断磁盘文件是否被更新。
# 为什么不能只看 `st_mtime_ns`？因为另一个进程通过 `os.replace()` 原子替换文件时，可能发生在文件系统时钟的同一个
# 刻度（tick）内导致 mtime 完全相同！引入 `st_ino`（原子替换必定换新 inode）+ `st_size` + `st_ctime_ns` 可杜绝假命中。
def _stamp(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    # A rename can replace a file even within one tick of the filesystem clock.
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def matching_sessions(prefix: str) -> list[Path]:
    root = sessions_dir()
    return [d for d in root.iterdir() if d.is_dir() and d.name.startswith(prefix)] if root.is_dir() else []


# 按前缀唯一定位单个会话目录：若命中 0 个或多个（存在前缀歧义）一律返回 None，避免误操作错误的会话。
def find(prefix: str) -> Path | None:
    matches = matching_sessions(prefix)
    return matches[0] if len(matches) == 1 else None


# 并发安全地复制事件流水 `log/journal.jsonl`：只拷贝到最后一个完整换行符 `\n`，再经临时文件原子落盘。
# 【防并发写撕裂动机】
#   当源会话此刻可能仍在另一个进程中向 `journal.jsonl` 追加日志时，直接 `shutil.copy2` 很可能抓到一行只写了一半、
#   没有结尾 `\n` 的残缺 JSON 行；后续新分叉会话往尾部追加新记录时就会直接黏在这半行后面，导致新旧两条记录同时
#   无法解析！截断到 `rfind(b"\n") + 1` 保证新分支拿到的每一行都是完好无损的 JSONL。
def copy_journal(src: Path, new: Path) -> None:
    """*src*'s journal into *new*, whole lines only and written in one step: another process may be appending to
    it, and a trailing line caught mid-write would otherwise join the next record written here onto itself."""
    try:
        data = (src / "log" / "journal.jsonl").read_bytes()
    except FileNotFoundError:
        return
    end = data.rfind(b"\n") + 1                    # a line without its newline is one still being written
    if not end:
        return
    target = new / "log" / "journal.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_bytes(data[:end])
    os.replace(tmp, target)


# 分叉会话（`/fork` 或 `freehand --resume ID --fork`，也支持带 `rewind_users` 回退点的裁剪分叉）：
#   - 仅复制对话资产（config.json、prompt.md、图片附件目录、完整行 journal、messages、meta 与 transcript），
#     不拷贝工作目录源码，父子会话共享同一个 cwd；
#   - 重置新分支 `.state/meta.json` 的 `status="idle"`、`finish_summary=None`，以免继承源会话的“运行中/已结束”状态；
#   - 若指定 `rewind_users`，往新 journal 追加一条 `kind="rewind"` 标记，保证日志回放视图与截断后的 `items` 对齐；
#   - 刻意实例化临时 `Agent(new)` 来落盘 `transcript.json` 与 `meta.json`：因为 `runtime/agent.py` 维护着 transcript
#     哈希校验及最近完好备份等内部不变式，直接写裸 JSON 会绕过这些完整性保护！
def fork(d: Path, items: list[dict[str, Any]] | None = None, messages: list[dict[str, Any]] | None = None,
         rewind_users: int | None = None) -> Path:
    """A new session in *d*'s folder holding its conversation: the transcript (or *items*, the part of it kept),
    the journal it is shown from (with a rewind of every message from number *rewind_users* on), the message
    records (or *messages*), the images and the file snapshots; titled "… (branch)". *d* is left as it is, and so
    are the files in the folder: both sessions work on them. (/fork in the terminal, `--resume ID --fork`.)"""
    import shutil

    from freehand.runtime.agent import Agent
    if items is None:
        items = _transcript_items(d)
    src = info(d)
    new = create(Path(src.get("cwd") or Path.cwd()), interactive=bool(src.get("interactive", True)),
                 project=src.get("project", src.get("cwd")) is not None)
    for name in ("config.json", "prompt.md"):
        if (d / name).exists():
            shutil.copy2(d / name, new / name)
    for name in ("images", imagefiles.DIRECTORY):
        if (d / name).is_dir():
            shutil.copytree(d / name, new / name)
    (new / "log").mkdir(exist_ok=True)
    copy_journal(d, new)
    meta = {}
    try:
        meta = json.loads(osutil.read_text((d / ".state" / "meta.json")))
    except (FileNotFoundError, ValueError):
        pass
    if rewind_users is not None:                    # what came after, taken back as a rewind takes it back
        with open(new / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "turn": meta.get("turn", 0), "kind": "rewind",
                                "users": rewind_users}) + "\n")
    if messages is None:
        try:
            messages = json.loads(osutil.read_text((d / "messages.json")))
        except (FileNotFoundError, ValueError):
            messages = []
    _atomic_write_json(new / "messages.json", messages)
    (new / ".state").mkdir(exist_ok=True)
    meta = {**meta, "status": "idle", "finish_summary": None}
    _atomic_write_json(new / ".state" / "meta.json", meta)
    copy = Agent(new)                               # writes the transcript with its hash and last good copy
    copy.log_to_stderr = False
    copy.start()
    copy.items = list(items)
    copy.save_transcript()
    copy.save_meta()
    title = src.get("title") or "Untitled"
    set_title(new, title if title.endswith("(branch)") else f"{title} (branch)")
    return new


# 会话级排他锁上下文管理器（例如删除会话前先拿锁，确保不会在另一进程跑模型回合时把目录删掉或写花）。
# 【三层纵深安全防御】
#   1. `safepath.check_within(sessions_dir(), ...)`：逐级 `lstat` 确认中间每一级目录都不是符号链接且位于
#      `sessions_dir()` 边界内，防止恶意目录软链把锁操作导向系统敏感目录；
#   2. `os.O_NOFOLLOW` + `0o600`：即使最后一级 `session.lock` 本身被替换成指向其他文件的符号链接，内核也会在
#      `open()` 阶段直接拒绝跟随（返回 ELOOP）；
#   3. 非阻塞排他 `flock`（`blocking=False`）：若另一 FreeHand 进程正持有该锁，立即抛明确提示的 RuntimeError，
#      绝不静默死等。
@contextlib.contextmanager
def locked(d: Path) -> Iterator[None]:
    """Keep the session idle: refuse to enter while another Freehand turn holds session.lock."""
    if not osutil.can_lock():
        yield
        return
    lock = safepath.check_within(sessions_dir(), d / ".state" / "session.lock")
    lock.parent.mkdir(exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(lock, flags, 0o600), "r+") as f:
        try:
            osutil.lock(f, exclusive=True, blocking=False)
        except BlockingIOError:
            raise RuntimeError("the model is working in that session in another Freehand; stop it there "
                               "first") from None
        yield


def set_title(d: Path, title: str) -> None:
    path = d / "session.json"
    data = json.loads(osutil.read_text(path))
    data["title"] = title
    _atomic_write_json(path, data)


# 查找指定工作目录 `cwd` 下发生过交互的历史会话（默认仅交互会话，headless 恢复时可传 `interactive_only=False`）。
def for_cwd(cwd: Path, interactive_only: bool = True) -> list[dict[str, Any]]:
    """Sessions started in *cwd* (the interactive ones, unless told otherwise), most recently used first."""
    root = sessions_dir()
    if not root.is_dir():
        return []
    found = [info(d) for d in root.iterdir() if d.is_dir()]
    return sorted((s for s in found if s.get("cwd") == str(cwd) and (s.get("turns") or s.get("has_messages"))
                   and (s.get("interactive") or not interactive_only)), key=lambda s: s["asked"], reverse=True)


# ---- context for the first message ------------------------------------------------------------------------------- #
# 【安全基线：为什么所有内置 git 探查都必须携带 `-c core.fsmonitor=false`？】
#   在询问用户“是否信任这个文件夹”之前，FreeHand 自身就必须先探测 Git 仓库根目录（用于 `project_key()`）。
#   攻击者可以在恶意仓库的 `.git/config` 中植入 `core.fsmonitor = /path/to/evil`：哪怕只执行看似只读的
#   `git status` / `git ls-files`，git 也会在用户授权之前静默拉起该恶意脚本（经典“打开仓库即 RCE”攻击面）！
#   通过命令行 `-c core.fsmonitor=false` 覆写仓库配置，彻底封死探测阶段的任意命令执行风险。
# Git run by Freehand itself in a folder nobody has looked at yet: a repository's own .git/config can name a command
# (core.fsmonitor) that `git ls-files` or `git status` would run, so opening a folder would run code from it.
GIT = ("git", "-c", "core.fsmonitor=false")


# 查询 `cwd` 所属的 Git 仓库根目录；带 5 秒超时防坏 NFS/异常仓库挂起，强制 UTF-8 解码兼容跨平台路径输出。
def git_root(cwd: Path) -> Path | None:
    try:
        # Git writes paths as UTF-8 whatever the Windows code page is, so that is how they are read.
        out = subprocess.run([*GIT, "rev-parse", "--show-toplevel"], cwd=cwd, capture_output=True, text=True,
                             encoding="utf-8", timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None


# 信任决策的归属键：处于 Git 仓库中时按仓库根目录统一归档（同一仓库的各个子目录共享信任决策），否则按解析后的目录本身。
def project_key(cwd: Path) -> str:
    """What a trust decision is recorded for: the repository a folder is in, or the folder itself."""
    return str(git_root(cwd.resolve()) or cwd.resolve())


# 查询用户对该目录的信任状态（三态返回）：
#   - True（"trusted"）：允许注入项目级 `AGENTS.md` 与项目 skills；
#   - False（"untrusted"）：明确拒绝加载项目指令与项目 skills；
#   - None（未记录，或用户手工改坏了字符串值）：视为尚未表态，由上层重新询问，不会因手误阻塞所有会话。
#   接受可选的预计算 `key`，避免外层已经调过 `project_key()` 后重复 fork 一次 `git` 子进程。
def trust(cwd: Path, key: str | None = None) -> bool | None:
    """True or False once the person has said whether they trust this folder (`projects` in config.json), else None.
    `key` is project_key(cwd) from a caller that has it already: finding it starts a git process."""
    projects = load_settings().get("projects")
    level = projects.get(key or project_key(cwd)) if isinstance(projects, dict) else None
    # a value edited by hand into something else is asked about again, rather than stopping every session
    return {"trusted": True, "untrusted": False}.get(level) if isinstance(level, str) else None


# 在全局配置锁内持久化某项目的信任决定到 `~/.freehand/config.json` 的 `projects` 映射表。
def set_trust(cwd: Path, trusted: bool) -> None:
    with _settings_lock():
        data = read_settings()
        projects = dict(data["projects"]) if isinstance(data.get("projects"), dict) else {}
        projects[project_key(cwd)] = "trusted" if trusted else "untrusted"
        data["projects"] = projects
        write_settings(data)


# 从 Git 仓库根目录逐级向下走到 `cwd`，按“外层到内层”顺序收集项目级指令文件（便于子目录规则覆盖或补充顶层规则）。
# 安全与优先级规则：
#   1. 每级目录始终优先取 `AGENTS.md`，仅在缺失时按 `instruction_fallbacks`（默认 `["CLAUDE.md"]`）依次查找，
#      命中第一个即 `break`，避免同一目录同时注入两份重复指令；
#   2. 若 `read_settings()` 抛 SettingsError（配置文件已损坏），保守将 `fallbacks` 置空 `[]`——因为损坏文件原本可能
#      显式禁用了可选指令文件，仅保留核心 `AGENTS.md`；
#   3. 严格过滤 fallback 文件名：只允许当前目录下的纯可见文件名（禁止 `/`、`\`、`.`、`..`、隐藏文件与绝对路径），
#      杜绝配置污染导致路径穿越读取目录外的敏感文件。
def project_files(cwd: Path) -> list[Path]:
    """AGENTS.md (or CLAUDE.md) from the repository root down to cwd, outermost first."""
    cwd = cwd.resolve()
    root = git_root(cwd) or cwd
    dirs = [cwd] + [p for p in cwd.parents if root == p or root in p.parents]
    found = []
    try:
        fallbacks = read_settings().get("instruction_fallbacks", INSTRUCTION_FALLBACKS)
    except SettingsError:
        # An unreadable setting may have disabled optional instructions. AGENTS.md still applies.
        fallbacks = []
    if not isinstance(fallbacks, list):
        fallbacks = INSTRUCTION_FALLBACKS
    names = ["AGENTS.md"]
    for n in fallbacks:
        # plain, visible file names only: no separators, `.`/`..`, hidden names or absolute paths
        if isinstance(n, str) and n and Path(n).name == n and not n.startswith(".") and "\\" not in n and n not in names:
            names.append(n)
    for d in reversed(dirs):
        for name in names:
            if (d / name).is_file():
                found.append(d / name)
                break
    return found


# 生成 `<environment>` 块内容：向模型交代工作目录、操作系统与 CPU 架构、用户交互 shell（同时明确工具实际执行环境
# 为 `bash -lc`）、当天日期以及 Git 仓库根目录，省去模型开局白跑一轮 `pwd`/`uname`/`date` 的回合开销。
def environment(cwd: Path) -> str:
    system = platform.system()
    os_name = f"macOS {platform.mac_ver()[0]}" if system == "Darwin" else f"{system} {platform.release()}"
    shell = Path(os.environ.get("SHELL") or "sh").name
    lines = [f"cwd: {cwd}", f"os: {os_name} ({platform.machine()})", f"shell: {shell} (commands run in bash -lc)",
             f"date: {time.strftime('%Y-%m-%d')}"]
    root = git_root(cwd)
    if root:
        lines.append(f"git repository: {root}")
    return "\n".join(lines)


def user_file() -> Path | None:
    """The person's own instructions for every session: AGENTS.md in $FREEHAND_HOME."""
    f = auth.home() / "AGENTS.md"
    return f if f.is_file() else None


# ---- Agent Skills 解析与发现 ------------------------------------------------------------------------------------- #
# 极简 YAML Frontmatter 解析器（零 PyYAML 依赖）：只解析 `SKILL.md` 开头 `--- ... ---` 里的平铺 `key: value`、
# 简单引号字符串以及 `>` / `|` 后的缩进多行折叠值。
def front_matter(text: str) -> dict[str, str]:
    """The `key: value` lines between the two `---` lines that open a SKILL.md; a value may be quoted, or run over
    indented lines after `>` or `|`. Nothing else of YAML is read: a skill needs its name and description only."""
    return _parse_header(iter(text.splitlines()))[0]


# 流式解析 frontmatter 并返回 `(fields, complete)`：
#   - 首行不是 `---`：说明没有 frontmatter，返回 `({}, True)`；
#   - 见到闭合 `---`：完整解析完毕，返回 `(out, True)`；
#   - 迭代器耗尽（例如撞上 `_skill_lines` 的 64 KiB 扫描预算）仍未见到闭合 `---`：返回 `(out, False)`！
# 【Fail-Closed 安全设计】
#   为什么要专门返回 `complete: bool`？如果一个超大或精心构造的 frontmatter 把 `disable-model-invocation: true`
#   挤到了 64 KiB 扫描预算之后，盲目相信截断后的字典就会误以为该技能允许模型自动调用！返回 `complete=False` 让调用方
#   `skills()` 直接关闭该技能的 `model_invocation`（仅保留人类手工斜杠命令），宁可保守隐藏也不越权暴露。
def _parse_header(lines: Iterator[str]) -> tuple[dict[str, str], bool]:
    """Return the fields and whether we saw a complete header (or no header at all)."""
    if next(lines, "").strip() != "---":
        return {}, True
    out: dict[str, str] = {}
    key = None
    for line in lines:
        if line.rstrip() == "---":
            return out, True
        if key and line[:1] in (" ", "\t"):
            out[key] = (out[key] + " " + line.strip()).strip()
            continue
        name, sep, value = line.partition(":")
        if not sep or not name.strip() or name.lstrip().startswith("#"):
            continue
        key, value = name.strip(), value.strip()
        if value in (">", "|", ">-", "|-"):
            value = ""
        elif len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        out[key] = value
    # A later disable-model-invocation may be outside the scan budget. Keep the slash command only.
    return out, False


# 按“优先级从低到高”返回所有技能根目录及其来源标签（后扫描到的同名技能会覆盖前者）：
#   1. `~/.agents/skills`（跨工具共享目录，仅在使用默认 `~/.freehand` 时启用，隔离 profile 下不混入全局共享技能）；
#   2. `$FREEHAND_HOME/skills`（用户级 FreeHand 技能）；
#   3. 当 `project=True` 时，依次加入 Git 仓库根与 `cwd` 下的 `.agents/skills` 和 `.freehand/skills`。
#   边界防御：显式跳过 `base == home.resolve()`——即使在 `$HOME` 直接启动且信任了家目录，也不能把 `~/.agents/skills`
#   误当成“项目覆盖技能”注入到一个隔离的 `FREEHAND_HOME` profile 中！
def skill_dirs(cwd: Path, project: bool = True) -> dict[Path, str]:
    """Skill roots in increasing order of precedence, with their source for Settings."""
    home = Path.home()
    managed = auth.home().absolute()
    dirs = {}
    if managed == home / ".freehand":
        dirs[home / ".agents" / "skills"] = "shared"
    dirs[managed / "skills"] = "freehand"
    if project:
        cwd = cwd.resolve()
        for base in dict.fromkeys([git_root(cwd) or cwd, cwd]):
            # A trusted home is not a project override, even when using an isolated profile.
            if base == home.resolve():
                continue
            for folder in (".agents", ".freehand"):
                dirs.setdefault(base / folder / "skills", "project")
    return dirs


# 带 64 KiB 硬字节预算的 `SKILL.md` 流式行读取器：
#   - 直接把 `remaining` 传给 `source.readline(remaining)`，防止恶意构造的单行几十 MB 超长行撑爆内存；
#   - 仅首行用 `utf-8-sig` 剥离可选 UTF-8 BOM，随后切回普通 `utf-8` 避免误伤正文字符；
#   - 若预算耗尽且最后一块没有 `\n` 结尾，直接提前 return 丢弃这截半残行——避免把半截 `name: foo` 拼成错误技能名，
#     同时触发 `_parse_header()` 返回 `complete=False` 进入 fail-closed 保护。
def _skill_lines(source: BinaryIO) -> Iterator[str]:
    remaining = 64 * 1024
    encoding = "utf-8-sig"
    while remaining:
        # Limit readline itself so a single long line cannot exceed the scan budget.
        line = source.readline(remaining)
        if not line:
            return
        remaining -= len(line)
        if not remaining and not line.endswith(b"\n"):
            return  # A truncated field could give the skill a different name.
        yield line.decode(encoding, errors="replace")
        encoding = "utf-8"


# 扫描并返回当前生效的全部技能元数据列表（按 `skill_dirs()` 优先级去重覆盖：项目级覆盖用户级，用户级覆盖共享级）。
# 按目录名排序保证确定性；description 折叠换行/空白并截断到 500 字符；`model_invocation` 结合了头部完整性 `complete`
# 与 `disable-model-invocation` 字段（截断即 fail-closed 禁用模型自动调用）。
def skills(cwd: Path, project: bool = True) -> list[dict[str, Any]]:
    """Skills as the Agent Skills format has them: a directory with a SKILL.md that opens with a name and a
    description. One entry per name; a later directory (the project's) replaces an earlier one (the person's)."""
    found: dict[str, dict[str, Any]] = {}
    for root, source in skill_dirs(cwd, project).items():
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            f = entry / "SKILL.md"
            try:
                if not f.is_file():
                    continue
                with f.open("rb") as stream:
                    meta, complete = _parse_header(_skill_lines(stream))
            except OSError:
                continue
            name = meta.get("name") or f.parent.name
            found[name] = {
                "name": name, "description": " ".join((meta.get("description") or "").split())[:500],
                "path": str(f), "source": source,
                "model_invocation": complete and _model_invocation(meta.get("disable-model-invocation")),
            }
    return list(found.values())


# 判定技能是否允许暴露给模型自主选用；标记 `disable-model-invocation: true / yes / 1` 的技能只供人类手工 `/skill` 调用。
def _model_invocation(value: str | None) -> bool:
    """Whether a skill may be offered to the model. `disable-model-invocation: true` (or yes) in a SKILL.md's
    frontmatter keeps it out of the model's context while leaving it available to the person as a slash command."""
    return (value or "").strip().lower() not in ("true", "yes", "1")


# 构建拼在会话首条用户消息最前方的 `<context>...</context>\n\n` 上下文块。
#
# 【核心架构动机：为什么只在第一条消息单次注入，而不放进 system prompt 或每轮动态更新？】
#   1. Prompt Cache 最大化稳定命中：保持 `prompt.md` 静态不变可在多会话之间共享系统提示词缓存；把包含日期/cwd/
#      项目指令/技能列表/MCP 列表的 `<context>` 一次性固化在首条用户消息前缀里，使同一会话后续几十上百轮对话的
#      前缀字节流 100% 稳定不变，每一轮都能稳定命中服务端前缀缓存！
#   2. 信任隔离：`project=False`（未信任目录或无项目会话）时彻底跳过项目 `AGENTS.md` 和项目 skills；
#   3. 渐进式按需披露：单个指令文件超 `max_chars`（默认 40k 字符）截断并附完整路径；skills 仅列“名称+简介+路径”，
#      MCP 仅列“server 名+bash 命令”（惰性导入 `mcp` 打破模块循环依赖），正文和 schema 全由模型按需自行读取。
def context_block(cwd: Path, max_chars: int = 40000, project: bool = True,
                  mcp_names: list[str] | None = None) -> str:
    """Environment and instructions, sent once at the start of a session as part of the first message: the person's
    own AGENTS.md, the project's, where the skills are, and which MCP servers there are. *project* is False in a
    folder the person does not trust, whose AGENTS.md and skills are then left out.
    Nothing is added for what is not there, so a session without these files starts as it always did."""
    parts = [f"<environment>\n{environment(cwd)}\n</environment>"]
    mine = user_file()
    for f, tag in ([(mine, "user_instructions")] if mine else []) + [
            (f, "project_instructions") for f in (project_files(cwd) if project else [])]:
        text = f.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n…[truncated; full file: {f}]"
        parts.append(f'<{tag} path="{f}">\n{text.strip()}\n</{tag}>')
    listed = [s for s in skills(cwd, project) if s["model_invocation"]]
    if listed:
        rows = "\n".join(f"- {s['name']}: {s['description']} ({s['path']})" for s in listed)
        parts.append("<skills>\nInstructions the person keeps for particular kinds of task, one file each. Read a "
                     f"file when your task matches its description.\n{rows}\n</skills>")
    from freehand import mcp
    names = list(mcp.servers(load_settings())) if mcp_names is None else mcp_names
    if names:
        parts.append(mcp.note(names, own_command() + " mcp"))
    return "<context>\n" + "\n".join(parts) + "\n</context>\n\n"


# 解析可供模型在 bash 中准确调用**当前这份 FreeHand 安装**的命令前缀（供 `<mcp_servers>` 提示拼装 `... mcp`）：
#   1. 若 PATH 上的 `freehand` 解析真实路径后与当前 `sys.executable` 在同一目录，直接返回最简洁的 `"freehand"`；
#   2. 若处于桌面端冻结打包模式（`sys.frozen`），`sys.executable` 本身就是独立 CLI 二进制而非 Python 解释器
#      （不接受 `-m`），直接返回 shell 转义后的可执行路径；
#   3. 源码开发检出或未激活到 PATH 的虚拟环境，回退为 `"<python> -m freehand"`，避免模型调到全局旧版本。
def own_command() -> str:
    """How a command the model runs reaches this Freehand: `freehand` when that name on PATH is this installation,
    else this interpreter (a source checkout, or a PATH without the installation's directory). The desktop app's
    bundled CLI is the program itself, not a Python that takes `-m`."""
    import shlex
    import shutil
    import sys
    found = shutil.which("freehand")
    if found and Path(found).resolve().parent == Path(sys.executable).parent:
        return "freehand"
    if getattr(sys, "frozen", False):
        return shlex.quote(sys.executable)
    return f"{shlex.quote(sys.executable)} -m freehand"
