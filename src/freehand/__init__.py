"""Freehand: an agent harness that leaves the decisions to the model."""

# ================================================================================================
# 模块导读：顶层包入口（freehand/__init__.py）
#
# 1. 定位与职责：
#    本文件刻意保持极简、零副作用导入，只暴露整个发行包的权威版本号 `__version__`，避免
#    `import freehand` 触发任何磁盘 I/O、网络或重型子模块加载。
#
# 2. 上下游调用关系：
#    - 打包元数据：`pyproject.toml` 通过 `[tool.setuptools.dynamic]` 直接读取 `freehand.__version__`。
#    - 运行期消费：`cli.py`（`--version` / `doctor`）、`repl.py`（启动横幅及 `--json` 的
#      `session.version` 字段）、`mcp.py`（HTTP `User-Agent` 与 MCP `clientInfo`）以及
#      `runtime/auth.py` 均以此值为准。
#
# 3. 关键不变式（改版本号必看）：
#    `src/freehand/runtime/` 为了可独立拷贝且仅依赖标准库，在 `runtime/agent.py` 中维护了
#    独立的 `VERSION` 常量。`tests/test_packaging.py::test_runtime_version_matches_the_package`
#    与 `tests/test_runtime.py` 会强制校验 `agent.VERSION == freehand.__version__`，发版升级
#    时必须两处同步修改。
# ================================================================================================

__version__ = "0.2.0"
