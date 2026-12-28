# ================================================================================================
# 模块导读：`python -m freehand` 包级执行入口（freehand/__main__.py）
#
# 1. 定位与职责：
#    提供与 `pyproject.toml` 中 `freehand = "freehand.cli:main"` 等价的模块启动垫片，将全部
#    命令行参数交由 `freehand.cli.main()` 解析执行，并把返回的整数退出码原样透传给进程退出状态。
#
# 2. 为什么除了 console script 外仍需要 `__main__.py`：
#    - 在源码检出开发、虚拟环境未加入 PATH、或系统 PATH 上的 `freehand` 指向另一份安装时，
#      `session.own_command()` 会回退生成 `<sys.executable> -m freehand` 写入首轮上下文。
#    - 这样模型在 `bash` 中调用 `freehand mcp tools/call` 等子命令时，始终命中与当前进程完全
#      一致的解释器与源码树。
#
# 3. 退出码契约：
#    通过 `sys.exit(main())` 保证 `0`（成功）、`1`（运行/工具失败）、`2`（启动参数/配置/凭证/
#    会话锁冲突）、`130`（Ctrl-C 中断）等约定退出码准确返回给外部脚本或编排器。
# ================================================================================================

import sys

from freehand.cli import main

sys.exit(main())
