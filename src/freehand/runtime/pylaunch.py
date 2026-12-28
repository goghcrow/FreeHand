"""How Freehand starts a Python helper of its own (a terminal, an MCP worker, the web server).

`python -m module` puts the working directory first on sys.path, and these helpers run in the project folder: a
project that has a `freehand/` folder, or a file named like a standard module (`json.py`, `fcntl.py`), would then be
imported in place of Freehand's own code just by opening the project. The helper is started with `-c` instead, and
its first act is to drop that entry before anything else is imported. Standard library only: the runtime is also
copied on its own into task containers.
"""

# ====================================================================================================================
# 模块导读：pylaunch.py —— 防止“当前工作目录劫持导入路径”的 Python 子进程安全启动器
# ====================================================================================================================
# 1. 模块定位与上游调用：
#    当 FreeHand 需要在用户项目目录下派生自身的 Python 辅助进程（例如 mcp.py 中 PersistentClient._ensure()
#    拉起持久化 MCP 守护进程 `freehand mcp _daemon <name>`，或未来的终端/Web 辅助服务）时，统一通过本模块
#    构造命令行与环境变量。
#
# 2. 解决的核心痛点（为什么不能直接用 `python -m freehand ...`？）：
#    Python 解释器执行 `python -m module` 时，会自动把当前工作目录（''）插到 sys.path[0]。然而 FreeHand 的
#    辅助进程通常直接以用户的代码仓库作为 cwd 启动：
#      - 若项目恰好有一个同名目录 `freehand/`，它会遮蔽真正的 FreeHand 安装包；
#      - 若项目根目录存在 `json.py`、`fcntl.py`、`runpy.py` 等与标准库重名的文件，哪怕只是启动阶段就会
#        错误加载项目里的代码——轻则启动崩溃，重则在用户刚打开不受信任仓库时触发任意代码执行（RCE）。
#
# 3. 为什么不用 `python -I`（isolated mode）？
#    `-I` 虽然也能移除 CWD，但同时会忽略用户的 site-packages / 虚拟环境配置与合法的绝对路径 PYTHONPATH，
#    容易在 editable install、自定义环境或打包场景下找不到 freehand 自身。因此这里采用更精准的两段式防御：
#      (a) 用 `-c BOOT` 在任何非内建导入发生前精确摘除 `sys.path[0]`；
#      (b) 用 `child_env()` 剥离 PYTHONPATH 中的空段与相对路径，保留绝对路径。
# ====================================================================================================================
from __future__ import annotations

import os
import sys

# `import sys` and `import runpy` resolve to the interpreter's own modules: sys is built in, and the working directory
# has been taken off sys.path before runpy is looked up.
#
# 关键安全不变式 —— BOOT 启动桩的逐行时序设计：
#   1. `import sys`：sys 是 C 内建模块（built-in），直接从解释器内部表加载，完全不查询 sys.path，因此
#      即使项目目录里放了恶意 `sys.py` 也不可能被劫持。
#   2. `del sys.path[0]`：`python -c` 启动时同样会把 ''（或 '.'）放在 sys.path[0]，必须趁尚未导入任何
#      标准库模块前立刻剔除它，确保后续 `import runpy` 一定命中真正的标准库。
#   3. `module = sys.argv.pop(1)`：运行 `python -c BOOT mod arg1 arg2` 时，初始 sys.argv 为
#      ['-c', 'mod', 'arg1', 'arg2']。弹出索引 1 后既拿到模块名，又使 sys.argv 变为 ['-c', 'arg1', 'arg2']；
#      紧接着 `runpy.run_module(..., alter_sys=True)` 会将 sys.argv[0] 替换为模块文件路径，最终目标模块
#      观察到的 `sys.argv`、`__name__ == '__main__'` 语义与原生 `python -m mod arg1 arg2` 完全等价。
BOOT = ("import sys\n"
        "if sys.path and sys.path[0] in ('', '.'):\n"
        "    del sys.path[0]\n"
        "module = sys.argv.pop(1)\n"
        "import runpy\n"
        "runpy.run_module(module, run_name='__main__', alter_sys=True)\n")


def module_command(module: str, *args: str, python: str | None = None) -> list[str]:
    """The command that runs *module* like `python -m module args`, without importing from the working directory."""
    # 默认沿用当前进程的解释器 `sys.executable`，保证子进程落在同一虚拟环境/依赖栈内；
    # module 作为 argv[1] 传入，随后被 BOOT 中的 `sys.argv.pop(1)` 消费掉。
    return [python or sys.executable, "-c", BOOT, module, *args]


def child_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """*env* (default: this process's) without PYTHONPATH entries that would be read relative to the project folder."""
    # 仅在 BOOT 里删除 sys.path[0] 还不够：如果父进程环境中存在 PYTHONPATH（例如 `.:./src:/opt/lib`
    # 或前后带有冗余分隔符的 `:/opt/lib`），解释器启动时会把其中的相对路径及空段（空段在 Python 中等价于
    # CWD！）全部加入 sys.path，从而绕过对 sys.path[0] 的清理。
    out = dict(os.environ if env is None else env)
    raw = out.get("PYTHONPATH")
    if raw is not None:
        # `if p` 过滤掉由连续/首尾 pathsep 产生的空段（它们代表 CWD）；`os.path.isabs(p)` 剔除一切相对路径。
        kept = [p for p in raw.split(os.pathsep) if p and os.path.isabs(p)]
        if kept:
            out["PYTHONPATH"] = os.pathsep.join(kept)
        else:
            # 全部被滤空时直接删除键而非留空串，避免子进程或其派生的解释器将空 PYTHONPATH 误解释为 CWD。
            out.pop("PYTHONPATH")
    return out
