"""The environment bash commands get (`shell_environment_policy`). Standard library only.

Freehand does not sandbox commands, so this is not a security boundary; it keeps API keys and tokens out of commands
for people who ask for that, so the model does not see them in a command's output by accident.
"""

# ====================================================================================================================
# 模块导读：shellenv.py —— Bash 子进程环境变量过滤策略（`shell_environment_policy`）
# ====================================================================================================================
# 1. 模块定位与调用关系：
#    由 `agent.py` 在执行模型的 `bash` 工具调用前（构造子进程 env 时）调用 `filter_env()`。
#
# 2. 安全边界的清醒界定（防“意外泄露”，而非“防恶意攻击”）：
#    FreeHand 不对命令做操作系统级沙箱，bash 命令理论上仍能读取宿主机磁盘文件（如 ~/.env 或 auth.json）。
#    本模块的真正目标是防止**意外上下文污染**：当用户开启敏感变量剔除策略后，避免模型执行 `env`、调试脚本
#    或崩溃堆栈打印环境信息时，把 `OPENAI_API_KEY`、`AWS_SECRET_ACCESS_KEY`、`GITHUB_TOKEN` 等凭据无意间
#    带入工具输出，进而暴露给远端模型、会话日志和 calltrace。
#
# 3. 为什么默认策略偏向“开箱可用”而非“默认全剔除”？
#    若默认即删除所有 `*KEY*`/`*SECRET*`/`*TOKEN*`，大量开发者依赖 `GITHUB_TOKEN`/`NPM_TOKEN` 等变量的
#    常规构建与测试命令会直接报错。因此默认 `inherit="all"` 且 `ignore_default_excludes=True`，把决定权
#    交给显式配置 `shell_environment_policy` 的用户。
#
# 4. 规则求值流水线（顺序不可互换）：
#    inherit（基线：all / core / none）
#      -> exclude（黑名单：可选默认敏感模式 + 用户 exclude）
#      -> include_only（白名单收缩：与上一步结果取交集）
#      -> set（显式注入：最高优先级，覆盖前述任何过滤）
# ====================================================================================================================
from __future__ import annotations

import fnmatch
import os
from typing import Any

# POSIX 下 `inherit="core"` 保留的最小可用环境变量集：
# 既包含 shell/本地化/临时目录/终端渲染必需变量，也显式保留 FREEHAND_HOME 与 FREEHAND_SESSION，
# 以便子命令中运行的项目脚本或钩子仍能定位当前 FreeHand 运行环境与会话目录。
CORE_ENV = {"HOME", "LANG", "LC_ALL", "LC_CTYPE", "LOGNAME", "PATH", "SHELL", "TERM", "TMPDIR", "USER", "TZ",
            "FREEHAND_HOME", "FREEHAND_SESSION"}
# What programs on Windows need to start at all (find their libraries, the profile, a temporary folder). Names there
# are not case sensitive: PATH is usually spelled Path.
# 尽管当前内核分支主打 POSIX，仍保留 Windows 核心变量集合以维持配置语义与跨平台兼容性。
WINDOWS_CORE_ENV = {"APPDATA", "COMSPEC", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATHEXT", "PROGRAMDATA",
                    "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERNAME",
                    "USERPROFILE", "WINDIR"}
# 仅在用户显式配置 `ignore_default_excludes: false` 时激活的默认敏感凭据通配符。
DEFAULT_ENV_EXCLUDES = ("*KEY*", "*SECRET*", "*TOKEN*")
WINDOWS = os.name == "nt"


def filter_env(env: dict[str, str], env_policy: dict[str, Any] | None = None) -> dict[str, str]:
    """Subprocess environment filtering according to `shell_environment_policy`.

    Defaults to inherit="all" with ignore_default_excludes=True so user workflows keep working out of the box;
    setting ignore_default_excludes=False drops variables matching *KEY*, *SECRET*, *TOKEN* (case-insensitive).
    """
    # 未配置或空策略时直接返回浅拷贝：既零开销透传，又保证调用方后续修改返回值不会污染传入的 env 字典。
    if not isinstance(env_policy, dict) or not env_policy:
        return dict(env)

    # ---- 第 1 步：确定继承基线（all / core / none）----
    inherit = str(env_policy.get("inherit") or "all").lower()
    if inherit == "none":
        out: dict[str, str] = {}
    elif inherit == "core":
        core = CORE_ENV | WINDOWS_CORE_ENV if WINDOWS else CORE_ENV
        # Windows 环境变量名大小写不敏感（如 Path vs PATH），因此比较前统一大写；POSIX 则严格区分大小写。
        out = {k: v for k, v in env.items() if (k.upper() if WINDOWS else k) in core}
    else:
        # 未知的 inherit 值也保守回落为 "all"，避免配置文件轻微拼写错误导致所有子命令因缺失 PATH 而瘫痪。
        out = dict(env)

    # ---- 第 2 步：黑名单排除（默认敏感模式 + 用户自定义 exclude）----
    ignore_defaults = env_policy.get("ignore_default_excludes", True)
    # 刻意使用 `is False` 而非 `not ignore_defaults`：只有用户明确填了布尔值 false 时才启用默认剔除，
    # 防止 null / 空串等非布尔配置值意外把用户的 API key 全清掉。
    excludes = list(DEFAULT_ENV_EXCLUDES) if ignore_defaults is False else []
    excludes += [str(p) for p in (env_policy.get("exclude") or []) if isinstance(p, str)]
    if excludes:
        # 为什么不直接用 `fnmatch.fnmatch`？因为 fnmatch 在 POSIX 大小写敏感、在 Windows 大小写不敏感。
        # 手动把模式和变量名都转 `.upper()` 再配合 `fnmatchcase`，保证所有平台均为确定性的大小写不敏感匹配
        # （例如 `github_token` 同样会被 `*TOKEN*` 命中）。
        pats = [p.upper() for p in excludes]
        out = {k: v for k, v in out.items() if not any(fnmatch.fnmatchcase(k.upper(), p) for p in pats)}

    # ---- 第 3 步：白名单收缩（include_only）----
    # 在 exclude 之后执行，意味着黑名单优先于白名单：被 exclude 删掉的变量不会被 include_only 重新捞回。
    only = [str(p).upper() for p in (env_policy.get("include_only") or []) if isinstance(p, str)]
    if only:
        out = {k: v for k, v in out.items() if any(fnmatch.fnmatchcase(k.upper(), p) for p in only)}

    # ---- 第 4 步：显式覆盖注入（set）----
    # 放在流水线最后，赋予最高优先级：即便用户开启了 `inherit="none"` 或 `exclude=["*TOKEN*"]`，
    # 显式 `set` 指定的专用变量依然能精准送进子进程。跳过 `v is None` 避免错写成字面量 `"None"`。
    for k, v in (env_policy.get("set") or {}).items():
        if isinstance(k, str) and v is not None:
            out[k] = str(v)
    return out
