"""API-key credential store and stdlib HTTP helpers for Freehand's kernel runtime.

Credentials live in $FREEHAND_HOME/auth.json (default ~/.freehand), written atomically with mode 0600. Keys are never
logged or printed. Standard library only, Python 3.9+.
"""

# ====================================================================================================================
# 模块导读：auth.py —— 本地凭据存储（0700/0600 原子落盘）与防泄漏 stdlib HTTP 客户端底座
# ====================================================================================================================
# 1. 模块定位与上下游调用关系：
#    - 下游依赖：osutil.py（flock 锁、原子 replace、读取）、tcp.py（Happy Eyeballs + 可取消建连）。
#    - 上游调用：
#        * providers.py ：通过 `api_opener(track=..., check_cancel=...)` 发起所有标准库 HTTP/SSE API 请求，
#                         并读取 `Store.api_keys()` 与 `USER_AGENT`；
#        * agent.py     ：通过 `home()` 定位 `$FREEHAND_HOME`（读取 models.json、定位 session 锁）；
#        * cli.py / repl.py / session.py / usercommands.py / mcp.py：凭据读写（login/logout）与列举远端模型。
#
# 2. 四条核心安全与可靠性不变式：
#    (a) 严禁自动跟随 HTTP 重定向（`_NoRedirect`）：
#        API 请求携带 `Authorization: Bearer` 敏感凭据和完整代码上下文；如果配置了错误地址或遇到恶意/异常
#        3xx 跳转，默认 urllib 会自动转发请求甚至泄漏凭据，必须强行阻断并把 3xx 原样报错给调用方。
#    (b) 零权限竞态窗口的凭据落盘（`0o700` 目录 + `os.open(..., 0o600)` + `fsync` + `os.replace`）：
#        在文件创建的一瞬间就钉死 0600 权限，杜绝“先按 umask 创建 0644 再 chmod”之间的同机窃读窗口。
#    (c) 独立 `auth.lock` 跨进程互斥：
#        因为 `auth.json` 采用原子换 inode 写回，若直接锁 `auth.json` 会失效；独立常驻锁文件保证多终端并发
#        `freehand login` 不会丢更新（Lost Update）。
#    (d) 全链路 socket 追踪与可取消：
#        既追踪明文 TCP socket（应对 TLS 握手卡死），又追踪 `wrap_socket` 后的 TLS socket（应对流式读取卡死）。
# ====================================================================================================================
from __future__ import annotations

import contextlib
import http.client
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

# 双态导入：宿主机作为 `freehand.runtime.auth` 包模块导入；容器独立运行时作为平铺脚本直接 import 同目录模块。
try:
    from . import osutil as _osutil
    from .tcp import connect_tcp
except ImportError:  # standalone runtime
    import osutil as _osutil  # type: ignore[no-redef]  # noqa: E402
    from tcp import connect_tcp

try:
    from .. import __version__ as _version
except (ImportError, ValueError):  # copied into a container, where the package around it is absent
    _version = ""
# Some gateways refuse urllib's own "Python-urllib/3.x" (Cloudflare answers 403, error 1010).
# 显式伪装/声明自有 User-Agent，绕开 Cloudflare WAF 等网关对默认 `Python-urllib/3.x` 的 403(1010) 误杀。
USER_AGENT = f"freehand/{_version}" if _version else "freehand"
OPENAI_API_BASE = "https://api.openai.com/v1"


class AuthError(Exception):
    """A credential problem."""


class NeedLogin(AuthError):
    """No usable credentials: the user has to configure an API key."""


# 进程内已做过 0700 权限校验的目录缓存：因为 `home()` 会被高频调用，记录后避免反复触发 mkdir/stat/chmod 系统调用。
_PRIVATE_HOMES: set[str] = set()


def home() -> Path:
    """$FREEHAND_HOME (default ~/.freehand), tightened to mode 0700 on first use."""
    path = Path(os.environ.get("FREEHAND_HOME") or (Path.home() / ".freehand"))
    key = str(path)
    if key not in _PRIVATE_HOMES:
        _PRIVATE_HOMES.add(key)
        # 用 suppress(OSError) 兜底只读容器卷或受限目录场景，避免权限收紧失败反过来阻断正常启动。
        with contextlib.suppress(OSError):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            # 仅当目录已存在且 group/other 位过宽（& 0o077 非零），并且确实归当前用户所有（st_uid == getuid）时
            # 才执行 chmod(0o700)，防止对挂载自其他宿主机用户的目录做无效/报错的 chmod。
            if hasattr(os, "getuid") and path.stat().st_mode & 0o077 and path.stat().st_uid == os.getuid():
                path.chmod(0o700)
    return path


def error_code(body: str) -> str | None:
    # 宽松抽取各家模型 API / 兼容代理错误响应中的机器可读错误码，依次兼容：
    #   1. {"error": {"code": "...", "type": "..."}} （OpenAI / Anthropic 标准格式）
    #   2. {"error": "invalid_api_key"}             （OAuth / 部分中转网关格式）
    #   3. {"code": "..."}                          （扁平错误体）
    # 非 JSON（例如 502 Nginx/Cloudflare HTML 错误页）静默返回 None。
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if isinstance(err, dict):
        return err.get("code") or err.get("type")
    return err if isinstance(err, str) else data.get("code")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # 禁用所有 3xx 自动重定向：返回 None 会让 urllib.request 直接把 3xx 响应作为 HTTPError 抛给上层，
    # 彻底防止携带 Bearer API Key 和私有代码上下文的请求被重定向发往非配置域名。
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def api_opener(*, track: Callable[[Any], Any] | None = None,
               check_cancel: Callable[[], None] | None = None) -> urllib.request.OpenerDirector:
    """Only the configured endpoint may receive an API request, including its headers and body."""
    # 通过闭包构造每次请求专属的 Connection / Handler 子类，把三件事无缝注入标准库 urllib：
    #   1. `_NoRedirect` 阻断重定向泄密；
    #   2. `tcp.connect_tcp` 替换默认串行建连，获得 Happy Eyeballs 竞速与 100ms 取消轮询；
    #   3. `track(sock)` 回调把活跃 socket 登记到上层 `_SocketTracker`，使另一线程的 cancel/stall 能秒级打断阻塞读写。
    def create(*args: Any, **kwargs: Any) -> Any:
        sock = connect_tcp(*args, **kwargs, check_cancel=check_cancel)
        # 在明文 TCP 刚连上、尚未进入 TLS 握手前就先登记一次，确保即使卡死在 TLS ClientHello/ServerHello
        # 阶段也能被 `abort_socket()` 立即唤醒退出。
        return track(sock) if track else sock

    class _HTTPConn(http.client.HTTPConnection):
        def connect(self) -> None:
            self._create_connection = create
            super().connect()

    class _HTTPSConn(http.client.HTTPSConnection):
        def connect(self) -> None:
            self._create_connection = create
            super().connect()
            # `super().connect()` 内部会用 `ssl.SSLContext.wrap_socket()` 把明文 socket 包装替换成新的 SSLSocket；
            # 必须把包装后的 `self.sock` 再登记一次，后续请求/流式读取卡住时才能直接 shutdown 正确的 TLS 对象。
            if track:
                track(self.sock)

    class _HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_HTTPConn, req)

    class _HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            # Only the context: Python 3.12 dropped HTTPSHandler._check_hostname and HTTPSConnection's
            # check_hostname argument (the context carries it), and passing either fails every HTTPS call there.
            # 兼容 Python 3.9 ~ 3.13+ 的关键细节：Python 3.12 删除了旧的 `check_hostname` 参数，主机名校验由
            # `self._context` 自身携带，故此处只传 `context=self._context`。
            return self.do_open(_HTTPSConn, req, context=self._context)

    return urllib.request.build_opener(_NoRedirect, _HTTPHandler(), _HTTPSHandler())


def get_json(url: str, token: str | None = None, timeout: float = 60) -> Any:
    # 复用 `api_opener()` 而非 `urllib.request.urlopen()`：确保即便只是拉取 `/models` 元数据，也同样禁用重定向、
    # 携带防 WAF 拦截的 User-Agent，并受益于 Happy Eyeballs TCP 建连。
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with api_opener().open(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
        return json.loads(resp.read())


class Store:
    """auth.json: {"api_keys": {<ENV_NAME>: <secret>}}."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else home()
        self.path = self.root / "auth.json"

    def load(self) -> dict[str, Any]:
        try:
            data = json.loads(_osutil.read_text(self.path))
        except FileNotFoundError:
            return {}
        return data if isinstance(data, dict) else {}

    def _write_private(self, path: Path, text: str) -> None:
        # 原子且无权限竞态窗口的私密文件落盘四步曲：
        #   1. 临时文件与目标位于同一目录（保证同文件系统，满足原子 rename 前提），带 PID 避免极端并发冲突；
        #   2. 用底层 `os.open(..., 0o600)` 在创建 inode 瞬间钉死权限，杜绝“先按默认 umask 建出 0644 再 chmod”
        #      期间被同机其他用户抢先 open 窃取凭据的 TOCTOU 漏洞；
        #   3. `flush()` + `os.fsync()` 确保内容真正刷盘后再替换，防掉电/内核崩溃导致 auth.json 变空文件；
        #   4. 原子 `replace` 后再补一次 `chmod(0o600)` 作为最终权限兜底。
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _osutil.replace(tmp, path)
        os.chmod(path, 0o600)

    def save(self, data: dict[str, Any]) -> None:
        self._write_private(self.path, json.dumps(data, indent=1) + "\n")

    def api_keys(self) -> dict[str, str]:
        """API keys saved with `freehand login <service>`, keyed by environment variable name."""
        # 读路径对磁盘损坏/权限异常采取防御性降级（返回空字典），这样环境变量里的 API key 仍能继续工作，
        # 不会因为 auth.json 被手动改坏就彻底锁死 CLI。
        try:
            keys = self.load().get("api_keys")
        except (OSError, ValueError):
            return {}
        return {k: v for k, v in keys.items() if isinstance(v, str) and v} if isinstance(keys, dict) else {}

    def set_api_key(self, name: str, value: str | None) -> bool:
        """Save a key under *name*, or remove it with None. Returns whether anything changed."""
        # 整个“读取 -> 修改字典 -> 原子写回”必须在跨进程排他锁 `_locked()` 内完成，防止并发写入丢失更新。
        with self._locked():
            data = self.load()
            keys = data.get("api_keys") if isinstance(data.get("api_keys"), dict) else {}
            if value is None and name not in keys:
                return False
            if value is None:
                keys.pop(name)
            else:
                keys[name] = value
            data["api_keys"] = keys
            self.save(data)
            return True

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        # 必须锁在独立且永不被 replace 替换的 `auth.lock` 上，而不是 `auth.json` 本身：
        # 否则一旦一个进程执行 `os.replace(tmp, auth.json)` 换掉了 inode，后续进程打开新 inode 加锁将与
        # 原锁毫无关联，互斥彻底失效。
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(self.root / "auth.lock", "a") as f:
            _osutil.lock(f)
            try:
                yield
            finally:
                _osutil.unlock(f)


def list_models(token: str | None = None, api_base: str = OPENAI_API_BASE, timeout: float = 5) -> list[dict[str, Any]]:
    """Models exposed by GET {api_base}/models, supporting both {"data": [...]} and {"models": [...]}."""
    # 同时兼容两类主流模型发现接口格式：
    #   - {"models": [...]}：如 ChatGPT/部分聚合网关返回体，按 `visibility == "list"` 过滤隐藏内部模型；
    #   - {"data": [...]}  ：OpenAI 标准 `/v1/models` 响应体。
    data = get_json(f"{api_base.rstrip('/')}/models", token, timeout=timeout)
    if isinstance(data.get("models"), list):
        return [{"slug": m.get("slug"), "name": m.get("display_name") or m.get("slug")}
                for m in data["models"] if m.get("visibility", "list") == "list" and m.get("slug")]
    return [{"slug": m.get("id"), "name": m.get("id")} for m in data.get("data") or [] if m.get("id")]
