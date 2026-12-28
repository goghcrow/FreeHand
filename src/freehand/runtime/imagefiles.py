"""Freeze local transcript images once and expand their session-relative references only for requests."""

# ====================================================================================================================
# 模块导读：imagefiles.py —— 本地图片附件的纯字节完整性校验、内容寻址冻结与发包时按需展开
# ====================================================================================================================
# 1. 模块定位与上下游调用关系：
#    - 写入/冻结阶段：`agent.py` 在回合发包前、切换 provider、加载被编辑的 transcript 或记录恢复尾 `_edit_tail`
#      前调用 `capture()`，把本地路径/内联图片固化为内容寻址快照；
#    - 展开/发包阶段：`providers.py`（OpenAI Responses / Chat Completions / Anthropic）在构造线上请求体时调用
#      `outgoing()`（以及 Anthropic 的 `local_data()`），将快照引用临时展开为 Base64 Data URI 或 base64 source；
#    - 会话分叉：`session.py` 的 `fork()` 同步拷贝 `image-blobs/` 目录，确保分叉出的新会话能独立解析所有历史图片。
#
# 2. 核心设计思想（为什么分“冻结为 freehand-image:<sha256>”和“仅在发包时展开”两步？）：
#    (a) 防止原图漂移/被清理：用户贴入 `/tmp/shot.png` 或项目里的生成图后，文件可能很快被删改；首次捕获时按
#        SHA-256 原子快照到 `<session>/image-blobs/<digest>`，之后整场会话与回放永远看到同一份不可变字节。
#    (b) 保持 `transcript.json` 轻巧可编辑：FreeHand 允许模型直接阅读/编辑 `transcript.json`；若把几 MB 的
#        Base64 直接存进 transcript，文件会瞬间膨胀且无法编辑，每次 `save_transcript()` 也要反复刷几十 MB。
#    (c) 零依赖且防解压炸弹的帧完整性校验：不依赖 Pillow、不解码像素，仅按 PNG/JPEG/GIF/WebP 二进制容器帧结构
#        （魔数 + CRC32 / SOS+EOI / Trailer / RIFF 长度）拦下“刚写到一半的截图”和伪装文件，防止毒化 API 请求。
#    (d) 多层纵深安全防御（防任意文件读取与符号链接逃逸）：
#        - 只扫描 `role == "user"` 的结构化内容块，绝不把纯文本、assistant 回复或工具参数里的路径当附件；
#        - 严格限定本地图片必须落在 `workdir` / 系统临时目录 / `<session>/images` 三个白名单根目录下；
#        - 拒绝 `file://remote`、UNC 路径、NUL 字节以及 `images`/`image-blobs`/blob 文件上的任何符号链接；
#        - 展开时复核 64 位 hex 格式与磁盘字节 SHA-256，防止快照被篡改或路径穿越。
# ====================================================================================================================
from __future__ import annotations

import base64
import binascii
import hashlib
import re
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Callable

# 双态导入：兼容宿主机包模式与容器独立脚本模式。
try:
    from . import osutil
except ImportError:  # standalone runtime
    import osutil  # noqa: E402

# 存入 transcript.json 的不可变图片引用前缀（后接 64 位小写 SHA-256）；只改线上发包，不把 Base64 落回 transcript。
PREFIX = "freehand-image:"
DIRECTORY = "image-blobs"
# 硬性单图上限 20MB：即使配置中 `image_max_bytes` 写得更大也绝不允许突破，兼顾主流模型 API 上限与内存安全。
MAX_BYTES = 20_000_000


def image_mime(data: bytes) -> str:
    """Identify the format by its signature, not whether the file finished writing."""
    # 纯按文件头魔数（Magic Bytes）嗅探 MIME，绝不轻信文件扩展名（`.png` 可能是截断文件或伪造文本）。
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def _complete_png(data: bytes) -> bool:
    # Check chunk boundaries and checksums without decompressing untrusted pixel data.
    # 纯字节校验 PNG 块链表（不解压 zlib 像素，免疫解压炸弹与 C 解码器漏洞）：
    #   1. 8 字节签名之后首个 chunk 必须是长度严格为 13（0x0000000d）的 IHDR；
    #   2. 用 memoryview 零拷贝步进每个 chunk：`[4B 大端长度][4B 类型][sizeB 数据][4B CRC32]`，
    #      逐块校验边界与 `crc32(type + data)`，精准拦截半截未写完或损坏的文件；
    #   3. 必须至少见过一个非空 IDAT 像素块，且以长度为 0 的 IEND 块正常收尾。
    if data[8:16] != b"\x00\x00\x00\x0dIHDR":
        return False
    view = memoryview(data)
    pos = 8
    has_pixels = False
    while pos + 12 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        end = pos + 8 + size
        if end + 4 > len(data) or binascii.crc32(view[pos + 4:end]) != int.from_bytes(data[end:end + 4], "big"):
            return False
        if kind == b"IDAT" and size:
            has_pixels = True
        if kind == b"IEND":
            return has_pixels and size == 0
        pos = end + 4
    return False


def _looks_complete(data: bytes) -> bool:
    # A screenshot can have a valid signature while still being written. Check framing, not pixel decoding.
    # 针对四种主流位图格式分别检查容器帧尾完整性（防止用户在截图软件刚写完文件头、尚未落盘完毕时粘贴进来）：
    mime = image_mime(data)
    if mime == "image/png":
        return _complete_png(data)
    if mime == "image/jpeg":
        # JPEG：必须先出现 SOS（Start of Scan: FF DA），且跳过至少 8 字节扫描头后存在 EOI 结束标记（FF D9）。
        scan = data.find(b"\xff\xda")
        return scan >= 0 and data.find(b"\xff\xd9", scan + 8) >= 0
    if mime == "image/gif":
        # GIF：跳过 6B 签名 + 7B 逻辑屏幕描述符（共 13B）后须有图像块起始符 `,`(0x2c)，
        # 且跳过 11B 图像描述符及最小码长后存在“子块终结符 0x00 + 文件尾 `;`(0x3b)”。
        frame = data.find(b"\x2c", 13)
        return frame >= 0 and data.find(b"\x00;", frame + 11) >= 0
    if mime == "image/webp":
        # WebP：RIFF 头部 [4:8] 是小端声明的载荷字节数，完整文件长度至少须覆盖 `8 + riff_size`，
        # 且须大于 20 字节并在 [12:16] 持有合法的 VP8 / VP8L / VP8X 编码块标识。
        end = 8 + int.from_bytes(data[4:8], "little")
        return 20 < end <= len(data) and data[12:16] in (b"VP8 ", b"VP8L", b"VP8X")
    return False


def _read(path: Path, limit: int) -> bytes:
    # 拒绝目录、FIFO/命名管道、设备节点等非普通文件；刻意只读 `limit + 1` 字节而非先 `stat()` 再全读，
    # 既避免 stat-then-read TOCTOU，也防止超大文件或特殊文件一次性撑爆进程内存。
    if not path.is_file():
        raise ValueError("image does not exist or is not a regular file.")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("image is too large.")
    if not _looks_complete(data):
        raise ValueError("not a supported PNG, JPEG, GIF or WEBP image.")
    return data


def _local_path(raw: str) -> str:
    # 规范化并净化 `file://` URL 与本地路径字符串，在接触文件系统前拦下高危构造：
    if raw.lower().startswith("file:"):
        url = urllib.parse.urlsplit(raw)
        # 仅放行本机空主机或 localhost，严禁 `file://attacker/share` 触发跨网络 SMB/UNC 凭据外泄。
        if url.netloc.lower() not in ("", "localhost") or not url.path.startswith("/"):
            raise ValueError("not a local file URL.")
        # `errors="strict"` 拒绝非法 UTF-8 百分号序列，避免奇异编码绕过校验。
        raw = urllib.parse.unquote(url.path, errors="strict")
        if osutil.WINDOWS and re.match(r"^/[A-Za-z]:/", raw):
            raw = raw[1:]
    # Windows 下阻止 `\\server\share` / `//server/share` UNC 网络路径。
    if osutil.WINDOWS and raw.replace("\\", "/").startswith("//"):
        raise ValueError("not a local file path.")
    # 拦截嵌入的 NUL 字节，防止底层 C 系统调用截断路径。
    if "\x00" in raw:
        raise ValueError("local image path contains a NUL byte.")
    return raw


def local_data(raw: str, workdir: Path, home: Path | None = None, limit: int = MAX_BYTES) -> bytes:
    # 安全读取本地图片的核心闸门：解析真实物理路径后，强制校验其必须位于受信任根目录白名单之内。
    raw = _local_path(raw)
    # 相对路径按项目 `workdir` 解析，同时支持 `~` 展开；`.resolve()` 彻底消解所有 `..` 与符号链接。
    path = (workdir / Path(raw).expanduser()).resolve()
    roots = [workdir, Path(tempfile.gettempdir())]
    if not osutil.WINDOWS:
        # macOS 下 `tempfile.gettempdir()` 返回 `/var/folders/...`，但很多截图/脚本工具直接写 `/tmp`，故显式纳入。
        roots.append(Path("/tmp"))
    # 会话专属附件目录 `home/images` 仅在它自身不是符号链接时才可信（防软链指向 `/` 绕过白名单）。
    if home and not osutil.is_link(home / "images"):
        roots.append(home / "images")
    # 使用 `root.resolve() in path.parents` 做路径层级归属判定，彻底避免字符串前缀匹配把 `/app-secret`
    # 误判为 `/app` 子路径的经典安全漏洞。
    if not any(root.resolve() in path.parents for root in roots):
        raise ValueError("image is outside the working, attachment and temporary directories.")
    return _read(path, limit)


def _store(home: Path, data: bytes) -> str:
    # 将已验证的图片字节按 SHA-256 内容寻址原子写入 `<session>/image-blobs/<digest>`，返回不可变引用 URI。
    folder = home / DIRECTORY
    folder.mkdir(mode=0o700, exist_ok=True)
    # 再次校验目录不是符号链接，防止有人预先将 `image-blobs` 替换成指向敏感目录的软链。
    if osutil.is_link(folder):
        raise ValueError("invalid image storage directory.")
    digest = hashlib.sha256(data).hexdigest()
    target = folder / digest
    if not target.exists():
        # Publish a complete snapshot even if a different process opens the conversation during the write.
        # 原子发布：先写同目录临时文件再 `os.replace`，并发读进程要么看到旧状态要么看到完整图片；
        # `finally` 中的 `unlink(missing_ok=True)` 确保写盘中途异常时不残留半截垃圾临时文件。
        file = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        try:
            with file:
                file.write(data)
            osutil.replace(file.name, target)
        finally:
            Path(file.name).unlink(missing_ok=True)
    return PREFIX + digest


def _url(block: dict[str, Any]) -> str | None:
    # 从不同 provider 的图片块结构中统一提取“待转换的 URL 或路径”：
    #   - Anthropic `image`：已有 `source.type == "base64"` 时默认返回 None（外层 inline=True 时才接管冻结），
    #     `source.type == "url"` 返回 url，否则回落自定义 `path` 字段；
    #   - OpenAI Chat `image_url` / Responses `input_image`：剥开可能多层嵌套的 dict 取 `url`/`image_url` 或 `path`。
    kind = block.get("type")
    if kind == "image":
        source = block.get("source") or {}
        if isinstance(source, dict):
            if source.get("type") == "base64" and source.get("data"):
                return None
            if source.get("type") == "url" and source.get("url"):
                return source["url"]
        return block.get("path")
    if kind in ("image_url", "input_image"):
        raw = block.get("image_url")
        while isinstance(raw, dict):
            raw = raw.get("url") or raw.get("image_url")
        return raw or block.get("path")
    return None


def _replace(items: list[dict[str, Any]], provider: str, convert: Callable[[str], str | None],
             inline: bool = False) -> list[dict[str, Any]]:
    # 统一的不可变树重写引擎，同时驱动 `capture()`（冻结）和 `outgoing()`（展开）两条数据流：
    #   - 绝不原地修改输入 `items` 或其子字典；
    #   - 若整棵列表无任何图片被转换，按对象标识（`is`）原样返回原列表对象，供 `agent.py` 快速跳过无谓落盘。
    def part(block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        # 递归深入 `tool_result` 的内容块列表（例如 MCP 工具或视觉工具返回的图片附件）。
        if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            return message(block)
        url = _url(block)
        # 当 `inline=True`（如将新粘贴的带图消息存入编辑恢复尾 `_edit_tail`）时，把 Anthropic 已内联的
        # base64 块也折算成 Data URI 送进 `convert()` 冻结成轻量 `freehand-image:` 快照。
        if inline and block.get("type") == "image":
            source = block.get("source")
            if isinstance(source, dict) and source.get("type") == "base64":
                url = f"data:{source.get('media_type')};base64,{source.get('data')}"
        if not isinstance(url, str) or not url:
            return block
        # 透传 Anthropic Prompt Cache 断点标记，防止转换或降级替换后破坏缓存结构。
        cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}
        try:
            value = convert(url)
        except (OSError, ValueError, RuntimeError) as exc:
            # 优雅降级：单张坏图/越权路径/丢失快照不会炸毁整场对话，而是就地换成模型可见的文本说明，
            # 并按目标 provider 选用正确的文本块类型（Responses 用 `input_text`，其余用 `text`）。
            kind = "input_text" if provider == "openai-responses" else "text"
            reason = (exc.strerror or "could not read image") if isinstance(exc, OSError) else str(exc)
            return {"type": kind, "text": "[harness] image not sent: " + reason, **cache}
        if value is None:
            return block
        # 保留 OpenAI 视觉分辨率选项（detail: auto / low / high），无论它挂在块顶层还是嵌套在 image_url 字典内。
        detail = block.get("detail")
        raw = block.get("image_url")
        if isinstance(raw, dict):
            detail = raw.get("detail", detail)
        options = {"detail": detail} if detail in ("auto", "low", "high") else {}
        if provider == "anthropic":
            if value.startswith(PREFIX):
                # 冻结态在 Anthropic transcript 里暂存为 `source.type="url"`，待发包时由 `outgoing()` 展开为 base64。
                source = {"type": "url", "url": value}
            else:
                # 展开态把 `data:<mime>;base64,<b64>` 拆成 Anthropic 原生要求的 base64 source 结构。
                mime, data = value[5:].split(";base64,", 1)
                source = {"type": "base64", "media_type": mime, "data": data}
            return {"type": "image", "source": source, **cache}
        if provider == "openai-responses":
            return {"type": "input_image", "image_url": value, **options}
        return {"type": "image_url", "image_url": {"url": value, **options}, **cache}

    def message(item: dict[str, Any]) -> dict[str, Any]:
        old = item["content"]
        new = [part(b) for b in old]
        return item if all(a is b for a, b in zip(old, new)) else {**item, "content": new}

    # Never interpret a path in free text, an assistant response, or a tool's arguments as an attachment.
    # 核心安全不变式：仅扫描 `role == "user"` 且 `content` 为结构化列表的消息；绝不扫描 assistant 输出、
    # system 消息或 tool call 参数，防止提示词注入诱骗 harness 擅自读取本地文件。
    result = [message(m) if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list)
              else m for m in items]
    return items if all(a is b for a, b in zip(items, result)) else result


def capture(agent: Any, pending: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    # 冻结入口：将用户消息中的本地图片路径（以及当传入 `pending` 时的内联 base64 Data URI）校验并快照到
    # `<session>/image-blobs/<sha256>`，替换为 `freehand-image:<sha256>`。
    def freeze(url: str) -> str | None:
        if pending is not None and url.startswith("data:image/") and ";base64," in url:
            # 仅对新提交的 `pending` 消息展开并冻结内联 Data URI；`validate=True` 拒绝夹杂非法字符的伪造 base64。
            data = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
            if len(data) > MAX_BYTES or not _looks_complete(data):
                raise ValueError("invalid or oversized image attachment.")
            return _store(agent.h, data)
        # 区分“带 scheme 的远端/已冻结 URL（如 https://、data:、freehand-image:）”与“本地路径（含 Windows 盘符
        # C:\ 与 file://）”；非本地 URL 返回 None 原样放行，不尝试当成磁盘路径打开。
        drive = osutil.WINDOWS and re.match(r"^[A-Za-z]:[/\\]", url)
        if not drive and url[:5].lower() != "file:" and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
            return None
        workdir = Path(agent.cfg.get("workdir") or "/app")
        cap = agent.cfg.get("image_max_bytes")
        # 刻意用 `type(cap) is int` 而非 `isinstance(cap, int)`：Python 中 `bool` 是 `int` 的子类，
        # 防止配置误填 `true` 时被当成 1 字节上限；同时用 `min(cap, MAX_BYTES)` 守住 20MB 硬天花板。
        limit = min(cap, MAX_BYTES) if type(cap) is int and cap > 0 else MAX_BYTES
        return _store(agent.h, local_data(url, workdir, agent.h, limit))

    if pending is not None:
        return _replace([pending], agent.provider.name, freeze, inline=True)
    return _replace(agent.items, agent.provider.name, freeze)


def outgoing(agent: Any, provider: str) -> list[dict[str, Any]]:
    # 发包展开入口：仅在构造即将发往 LLM API 的线上报文时调用，把 `freehand-image:<sha256>` 按需读盘编码为
    # `data:<mime>;base64,...`（Anthropic 由 `_replace` 自动再拆成原生 base64 source），绝不回写 `agent.items`。
    # 单次发包内按 URL 缓存编码结果，避免同一张图片在对话中多次引用时重复读盘与 Base64 编码。
    encoded: dict[str, str] = {}

    def expand(url: str) -> str | None:
        if not url.startswith(PREFIX):
            return None
        if url in encoded:
            return encoded[url]
        digest = url[len(PREFIX):]
        folder = agent.h / DIRECTORY
        # 三重防线保护本地快照读路径：
        #   1. 严格正则校验 64 位小写十六进制，彻底阻断 `freehand-image:../../etc/passwd` 路径穿越；
        #   2. 拒绝 `image-blobs` 目录本身或目标 blob 文件为符号链接；
        if (not re.fullmatch("[0-9a-f]{64}", digest) or osutil.is_link(folder)
                or osutil.is_link(folder / digest)):
            raise ValueError("invalid image snapshot.")
        data = _read(folder / digest, MAX_BYTES)
        #   3. 内容寻址完整性复核：读回字节的 SHA-256 必须与引用里的 digest 完全一致，防磁盘篡改或损坏。
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("image snapshot has changed.")
        encoded[url] = f"data:{image_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"
        return encoded[url]

    return _replace(agent.items, provider, expand)
