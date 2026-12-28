"""Stdlib-only agent runtime. agent.py also runs as a script inside task containers (see run.sh)."""

# ====================================================================================================================
# 模块导读：freehand.runtime —— 仅依赖 Python 标准库的 Agent 内核运行时子包
# ====================================================================================================================
# 1. 架构定位与双重运行形态（Dual-mode）：
#    `freehand.runtime` 是整个 FreeHand 编码 Agent 内核最底层的执行引擎，严格恪守“Python 3.9+ 纯标准库、
#    零第三方依赖”约束（唯一例外是宿主机走 Anthropic API 时由 providers.py 延迟导入 anthropic/httpx2）。
#    之所以如此克制，是因为它需要同时支持两种截然不同的部署形态：
#      - 宿主机包模式：作为 `freehand.runtime.*` 被上层 cli.py / repl.py / session.py / mcp.py / hooks.py 导入；
#      - 容器独立脚本模式：如本目录 `run.sh` 所示，整个 runtime/ 会被直接拷进隔离的任务容器作为 `src/`，
#        执行 `python3 src/agent.py` 独立运行，此时外层 `freehand` 包完全不存在。
#    因此，本包内相互依赖的模块（auth/wsclient/imagefiles/providers/agent）普遍采用
#    `try: from . import ... except ImportError: import ...` 的双态导入兼容写法。
#
# 2. 子包模块全景与推荐阅读顺序：
#    - 底座原语层：
#        * osutil.py     —— POSIX 进程组生命周期、fcntl 文件锁、原子文件替换、socket 强中断
#        * pylaunch.py   —— 规避工作目录 sys.path[0] 劫持的内部 Python 子进程启动器
#        * shellenv.py   —— `shell_environment_policy` 环境变量过滤（防敏感凭证意外进入模型上下文）
#    - 网络传输与凭据层：
#        * tcp.py        —— RFC 8305 Happy Eyeballs 风格的交错并发 TCP 建连（支持取消轮询）
#        * auth.py       —— `$FREEHAND_HOME/auth.json` 0600 原子凭据库与禁用重定向的 HTTP Opener
#        * wsclient.py   —— 零依赖 RFC 6455 WebSocket 客户端（含 HTTP CONNECT 隧道与逐字快掩码）
#    - 数据面与交互辅助层：
#        * imagefiles.py —— 图片帧完整性纯字节校验、SHA-256 内容寻址冻结与发包时按需展开
#        * calltrace.py  —— 置于模型视野之外的前缀差分去重调用账本（完整重建每次线上传输报文）
#        * progress.py   —— 零额外调用的静默预算状态机与“搭便车”进度更新提醒
#    - 核心编排层：
#        * providers.py  —— OpenAI Responses / Chat Completions / Anthropic 协议适配、流式解析与容错
#        * agent.py      —— Agent 主回合循环、工具调度、上下文编辑与会话持久化状态机
# ====================================================================================================================
