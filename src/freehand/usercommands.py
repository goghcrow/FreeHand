"""Slash commands that are messages: the person's own (a Markdown file each), the skills by name, and two that come
with Freehand (/init, /review). Typed as `/name more words`, they send their text to the model, with the words put
in at `$ARGUMENTS` (or after it). They decide nothing for the model: they are what the person would type, kept.

Where they are looked for, a later one replacing an earlier one of the same name:
  ~/.freehand/commands/NAME.md                     the person's own
  <repository>/.freehand/commands/NAME.md          the project's, in a folder the person trusts (as its skills)
A file may open with `---` lines holding `description: ...`, shown in the `/` menu."""

# ================================================================================================
# 模块导读：消息型斜杠命令与行内 `/skill` 展开引擎（freehand/usercommands.py）
#
# 1. 模块定位与设计哲学：
#    Freehand 区分两类斜杠命令：
#    - 控制型命令（定义在 `repl.COMMANDS`，如 `/model`、`/fork`、`/quit`）：由宿主本地拦截执行；
#    - 消息型命令（本模块管理）：本质是"用户常用提示词模板"或"显式点名某个 Skill"，展开后
#      仍作为普通用户消息交给模型，不替模型编排步骤，也不把整份 SKILL.md 强塞进上下文。
#
# 2. 上下游调用关系：
#    - 上游调用方：
#      * `repl.py::run_repl` / `repl.py::run_headless`（用户输入与 `-c` 续聊消息提交前展开）
#      * `cli.py::run_print`（新建无头任务写 `task.md` 前展开）
#    - 下游依赖：`session.skills()`、`session.git_root()`、`session.front_matter()`、`auth.home()`。
#
# 3. 核心优先级与安全不变式（Invariants）：
#    - [优先级阶梯（低 -> 高，后者覆盖前者）]：
#        BUILTIN (`/init`, `/review`)
#          < skills（全局 ~/.agents/skills < ~/.freehand/skills < 受信任项目 skills）
#          < ~/.freehand/commands/*.md（用户自定义命令）
#          < <git_root>/.freehand/commands/*.md <= <cwd>/.freehand/commands/*.md（项目自定义命令）
#    - [不可遮蔽内建控制命令]：传入 `taken=repl.COMMANDS` 后，任何与控制命令同名的文件或 skill
#      都会被过滤掉，防止不受控或重名文件劫持 `/quit`、`/model`、`/context` 等核心交互命令。
#    - [目录信任门禁]：`project=False` 时跳过所有项目级 commands 与项目级 skills，只保留全局与内置。
#    - [代码屏蔽防误触]：扫描行内 `/skill` 引用前必须经 `prose()` 剔除围栏代码块与反引号代码，
#      避免消息里粘贴文件路径、URL 或命令示例时误触发无关 skill。
#    - [与 `disable-model-invocation` 协同]：在 `SKILL.md` 中声明 `disable-model-invocation: true`
#      的 skill 不会出现在 `session.context_block()` 的自动技能列表里，但 `session.skills()` 仍会
#      返回它，因此用户依然能通过 `/skill-name` 显式召唤。
#
# 4. 推荐阅读顺序：
#    `NAME` / `BUILTIN` -> `command_dirs` -> `available`（发现与优先级覆盖）-> `expand`（入口分流与
#    `$ARGUMENTS` 替换）-> `prose` / `inline_names` / `_with_skills` / `expand_inline`（行内 skill）
#    -> `_without_front_matter` / `_first_line`（Markdown 解析）。
# ================================================================================================

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from freehand import session
from freehand.runtime import auth

# 合法命令名白名单：仅小写字母/数字开头，后接字母/数字/`_`/`-`，最长 40 字符。
# 既保持命令行易读，也天然阻止文件名中的空格、斜杠或 `..` 路径成分混入命令名。
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")

# 随 Freehand 附带的两个开箱即用提示词模板，优先级最低，用户或项目随时可用同名 `.md` 覆写。
# 模板末尾显式放置 `$ARGUMENTS`，这样 `/review focus on auth.py` 能把附加说明自然接在末尾。
BUILTIN = {
    "init": ("write an AGENTS.md for this repository",
             "Look through this repository and write an AGENTS.md at its root for coding agents that work here: "
             "how to set it up, build, lint and run the tests (the exact commands), how the code is laid out, and "
             "the conventions and rules that matter here. Keep it short and specific to this repository. If there "
             "is an AGENTS.md already, improve it rather than starting over.\n\n$ARGUMENTS"),
    "review": ("review the uncommitted changes",
               "Review my uncommitted changes (`git diff` and `git diff --staged`, and new files) as a careful "
               "reviewer would: bugs, missed cases, and anything that does not do what it seems to mean, most "
               "important first, each with the file and line. Do not change any file.\n\n$ARGUMENTS"),
}


# 按优先级从低到高返回自定义 `.md` 命令目录列表：
# 1) 用户全局 `~/.freehand/commands`；
# 2) 若当前目录受信任（project=True），依次加入 `<git_root>/.freehand/commands` 与 `<cwd>/.freehand/commands`。
# 用 `dict.fromkeys` 去重且保序：在仓库子目录工作时，子目录命令可覆写仓库根命令；若 cwd 就是根则不重复扫描。
def command_dirs(cwd: Path, project: bool = True) -> list[Path]:
    dirs = [auth.home() / "commands"]
    if project:
        cwd = cwd.resolve()
        for base in dict.fromkeys([session.git_root(cwd) or cwd, cwd]):
            dirs.append(base / ".freehand" / "commands")
    return dirs


# 枚举当前目录可用的所有消息型斜杠命令，按“后者覆盖前者”的优先级阶梯合并去重，并剔除 `taken` 保留名。
def available(cwd: Path, project: bool = True, taken: Any = ()) -> list[dict[str, str]]:
    """Each command: name (without the /), description, kind ("builtin", "file" or "skill") and, for a file or a
    skill, its path. Names in *taken* (Freehand's own commands) are left out: those keep their meaning."""
    found: dict[str, dict[str, str]] = {}
    # 第 1 层（最低优先级）：内置命令 /init、/review。
    for name, (about, _) in BUILTIN.items():
        found[name] = {"name": name, "description": about, "kind": "builtin", "path": ""}
    # 第 2 层：Agent Skills（由 session.skills 按 shared < freehand < project 顺序返回，包含
    # disable-model-invocation 的仅手动触发 skill）。同名 skill 可覆盖内置命令。
    for skill in session.skills(cwd, project):
        name = skill["name"].lower()
        if NAME.fullmatch(name):
            found[name] = {"name": name, "description": skill["description"][:200] or "a skill",
                           "kind": "skill", "path": skill["path"]}
    # 第 3 & 4 层（最高优先级）：用户命令目录 < 仓库根命令目录 < 当前子目录命令目录。
    # 同一目录内按文件名排序扫描，保证跨文件系统（ext4/APFS）枚举顺序确定。
    for root in command_dirs(cwd, project):
        for f in sorted(root.glob("*.md")) if root.is_dir() else []:
            name = f.stem.lower()
            if not NAME.fullmatch(name):
                continue
            try:
                # 仅预览前 20 KiB 提取 front matter / 首行描述，避免超大文件拖慢命令发现。
                text = f.read_text(encoding="utf-8", errors="replace")[:20000]
            except OSError:
                continue
            # 摘要优先取 YAML front matter 的 `description:`，缺失时退回正文第一个非空行。
            about = session.front_matter(text).get("description") or _first_line(text)
            found[name] = {"name": name, "description": " ".join(about.split())[:200], "kind": "file",
                           "path": str(f)}
    # 剔除内建控制命令（如 repl.COMMANDS），兼容调用方传 "/quit" 或 "quit" 两种写法。
    gone = {str(t).lstrip("/") for t in taken}
    return sorted((c for c in found.values() if c["name"] not in gone), key=lambda c: c["name"])


# 将用户输入的原始消息展开为实际发给模型的文本；若首词以 `/` 开头但未命中任何命令，返回 None
# （由调用方回退使用原始文本，避免误吞以绝对路径开头的普通消息，例如 "/var/log/app.log 报错了"）。
def expand(cwd: Path, text: str, project: bool = True, taken: Any = ()) -> str | None:
    """The message a `/name words` stands for, or None when no such command is here."""
    parts = text.split(maxsplit=1)
    if not parts:
        return None
    # 首词不以 `/` 开头：不是行首命令，转入行内 `/skill` 扫描（例如 "请按 /sec-review 检查这个 PR"）。
    if not parts[0].startswith("/"):
        return expand_inline(cwd, text, project, taken)
    name, args = parts[0][1:].lower(), parts[1].strip() if len(parts) == 2 else ""
    commands = available(cwd, project, taken)
    command = next((c for c in commands if c["name"] == name), None)
    if command is None:
        return None
    if command["kind"] == "builtin":
        body = BUILTIN[name][1]
    elif command["kind"] == "skill":
        # 行首命中 skill：同时扫描整句里是否还顺带提及其他行内 `/skill`，
        # 通过 `leading=name` 把主 skill 指令置顶并在追加列表中去重。
        return _with_skills(args, inline_names(text.strip()), commands, leading=name)
    else:
        # 自定义 Markdown 命令：读全文件并剥离顶部 `---` front matter 元数据。
        try:
            body = _without_front_matter(Path(command["path"]).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return None
    # 参数代入策略：模板显式含 `$ARGUMENTS` 时定点替换（支持将参数插在模板中间）；
    # 未写占位符但用户附带了参数时，自动隔一空行拼在正文末尾，降低手写模板心智负担。
    if "$ARGUMENTS" in body:
        body = body.replace("$ARGUMENTS", args)
    elif args:
        body = body.rstrip() + "\n\n" + args
    return body.strip()


# 行内 `/skill` 匹配正则：
# - 左侧 `(?<!\S)`：要求 `/` 必须处于行首或空白之后，排除 `https://a/b`、`src/init` 等路径中间斜杠；
# - 右侧 `(?![\w/.-])`：要求名称之后不能紧跟单词字符、`/`、`.`、`-`，排除 `/usr/bin`、`/a.py`、
#   `/foo-bar` 被截断误匹配。
INLINE = re.compile(r"(?<!\S)/([a-z0-9][a-z0-9_-]{0,39})(?![\w/.-])", re.I)


# 剥离 Markdown 围栏代码块与行内反引号代码，仅保留自然语言正文供行内 `/skill` 扫描。
# 动机：开发者经常在提问里贴 Unix 路径、CLI 示例、日志或代码片段（如 `` `/review` `` 或
# ```sh\n/etc/hosts\n```）；如果不先遮蔽代码区，这些字面示例会被错当成 skill 调用。
# 同时支持“尚未闭合的代码块/反引号”，保证用户在交互输入半成品时也不会误触发补全或展开。
def prose(text: str) -> str:
    """Hide code from both completion and expansion, including unfinished examples while typing."""
    # 快路径：绝大多数普通消息不含反引号也不含 `~~~` 围栏，直接原样返回避免逐行切分开销。
    if "`" not in text and "~~~" not in text:
        return text
    lines = []
    # `fence` 记录当前围栏开头的反引号/波浪线串；`ticks` 记录当前跨行未闭合的行内反引号串。
    fence = ticks = ""
    for line in text.split("\n"):
        if fence:
            # CommonMark 围栏闭合规则：仅由同种围栏字符组成且长度 >= 开围栏长度的整行才结束代码块。
            marker = line.strip()
            if marker.startswith(fence) and not marker.strip(fence[0]):
                fence = ""
            # 围栏内所有内容（含闭合行本身）替换为空行，保持行号结构不变。
            lines.append("")
            continue
        # 检测新进入围栏代码块（3 个及以上 `` ` `` 或 `~`）；进入围栏同时重置行内反引号状态。
        opener = re.match(r"\s*(`{3,}|~{3,})", line)
        if opener:
            fence, ticks = opener[1], ""
            lines.append("")
            continue
        # 行内代码切分：奇索引为反引号定界符，偶索引为夹在中间的文本段。
        # Markdown 允许用多反引号（如 ``a ` b``）包裹单反引号，因此只有等长反引号串才算闭合。
        parts = re.split(r"(`+)", line)
        for i, part in enumerate(parts):
            if i % 2:
                ticks = "" if ticks == part else ticks or part
            elif ticks:
                # 处于行内代码内部的正文段全部清空。
                parts[i] = ""
        lines.append("".join(parts))
    return "\n".join(lines)


# 从剔除代码后的自然语言正文中按首次出现顺序提取所有不重复的小写 `/name` 提及。
def inline_names(text: str) -> list[str]:
    return list(dict.fromkeys(m[1].lower() for m in INLINE.finditer(prose(text))))


# 把命中的 skill 提及转换为简洁指令，要求模型自行读取对应的 SKILL.md 文件。
# 为什么不直接把 SKILL.md 全文拼进用户消息？
# 1) 避免把大段说明重复塞进多轮对话，让模型按需读取并可决定何时裁剪上下文；
# 2) 只响应 `kind == "skill"`，普通文件命令/内置命令不会因行内出现 `/review` 字样而误展开。
def _with_skills(text: str, names: list[str], commands: list[dict[str, str]], leading: str = "") -> str:
    skills = {c["name"]: c for c in commands if c["kind"] == "skill"}

    def note(name: str) -> str:
        return f"Use the `{name}` skill: read {skills[name]['path']} first and follow it."

    # 额外行内提及的 skill（排除已作为行首主命令的 `leading`，防止重复生成两条相同提示）。
    notes = [note(n) for n in names if n in skills and n != leading]
    if leading:
        text = (note(leading) + "\n\n" + text).rstrip()
    return text.rstrip() + "\n\n" + "\n".join(notes) if notes else text


# 非 `/` 开头消息的展开入口：只有消息中确实包含 `/` 且匹配到正文中的名称时才枚举可用 skills。
def expand_inline(cwd: Path, text: str, project: bool = True, taken: Any = ()) -> str:
    names = inline_names(text) if "/" in text else []
    return _with_skills(text, names, available(cwd, project, taken)) if names else text


# 剥离 Markdown 文件顶部以一对 `---` 包裹的 YAML front matter；无合法闭合 `---` 时原样保留全文。
def _without_front_matter(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for i, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                return "\n".join(lines[i + 1:])
    return text


# 从命令文件正文提取首个非空行作为回退描述，顺手去掉 Markdown 标题前缀 `#`。
def _first_line(text: str) -> str:
    for line in _without_front_matter(text).splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()
    return ""
