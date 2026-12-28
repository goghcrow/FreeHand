"""Removing what Freehand manages, and only that: a path is taken apart from a trusted root one name at a time, and
no symbolic link (or Windows reparse point) on the way is followed. Standard library only."""

# ================================================================================================
# 模块导读：受管目录防符号链接逃逸安全层（freehand/safepath.py）
#
# 1. 模块定位与威胁模型：
#    Freehand 赋予模型无沙箱的 `bash` 执行能力，且 CLI 会对 `~/.freehand/` 下的受管目录执行
#    删除与写入操作（清理会话、孤儿 trace、垃圾箱、锁文件等）。如果恶意仓库、外部进程或误操作
#    在 `~/.freehand/` 子树中植入指向宿主机敏感位置（如 `~/`、`/etc`、或另一活跃会话）的
#    POSIX 符号链接或 Windows 目录联接（NTFS junction / reparse point），常规的 `Path.resolve()`
#    + `shutil.rmtree()` 或 `open(..., "wb")` 可能会跟随链接越界删除或覆盖宿主机文件。
#    本模块只依赖 Python 标准库，是所有受管路径边界校验与破坏性文件操作的统一门卫。
#
# 2. 上下游调用关系：
#    - 上游调用方：
#      * `cli.py::cmd_sessions`（删除会话目录及其 trace 目录）
#      * `cli.py::cmd_gc`（清理过期 trash、孤儿 trace、过期 log/outputs）
#      * `session.py::locked`（打开 `.state/session.lock` 前校验锁文件路径未逃逸）
#    - 下游依赖：仅标准库 `os` / `shutil` / `stat` / `pathlib`，零业务依赖。
#
# 3. 核心设计思想与不变式（Invariants）：
#    - [不变式 1] `root` 自身只解析一次：用户可能主动把 `~/.freehand` 软链到别的磁盘，这是合法
#      的；因此对 `root` 调一次 `os.path.realpath()`，但 `root` 之下绝不允许跟随任何链接。
#    - [不变式 2] 逐段 `os.lstat()` 校验中间目录：先做纯词法 `abspath` + `relative_to`（绝不提前
#      `resolve()`，否则指向 root 内部的软链会被“合法化”），再从 `root` 起逐级 `lstat` 每个
#      祖先目录，遇到 symlink / Windows reparse point / 非目录立即抛 `OutsideRoot`。
#    - [不变式 3] 末尾目标不跟随：最后一段本身允许是链接；`remove()` 只删链接本身，`write_bytes()`
#      先删掉占位链接再用 `O_NOFOLLOW` 创建普通文件，封堵 TOCTOU 竞态窗口。
#    - [不变式 4] 目录树删除不跟随子树链接：POSIX 下依赖 `shutil.rmtree()` 基于 dirfd 的安全
#      遍历，Windows（3.8+）下 `rmtree` 与 `os.rmdir` 保证只摘除 junction 本身而不下钻目标。
#
# 4. 推荐阅读顺序：
#    `OutsideRoot` -> `_is_link` -> `check_within`（核心边界校验）-> `make_parents`
#    -> `write_bytes`（防穿透覆写）-> `remove`（安全删除）。
# ================================================================================================

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path


# 继承自 OSError 而非自定义裸异常，便于调用方（如 cli.py 的 gc / sessions rm）
# 既能精确识别安全越界，也能与常规文件系统错误统一捕获和汇报。
class OutsideRoot(OSError):
    """The path is not, without following links, a real entry under its root."""


# 跨平台链接判定：
# POSIX 只需 `S_ISLNK(st_mode)`；但在 Windows 上，NTFS 目录联接（junction）和部分挂载点
# 在 `lstat` 中呈现为目录而非 `S_IFLNK`，必须额外检查 `st_reparse_tag` 非零才能识别。
def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0))


# 核心边界校验：验证 *path* 通过全真实目录路径位于 *root* 之内，返回归一化后的真实根下路径。
# 为什么不能直接用 `path.resolve().is_relative_to(root.resolve())`？
# 1) 如果 `trash/old` 被软链到 `sessions/active`（同在 root 内），`resolve()` 会判定它“仍在
#    root 内”，导致后续删除或覆写误伤活跃会话！
# 2) `resolve()` 会跟随最后一个组件本身，而 `remove()` 需要允许删除指向 root 外部的软链条目
#    （只删链接自身，不动目标）。
def check_within(root: Path, path: Path, *, allow_root: bool = False) -> Path:
    """*path* when it lies under *root* through real directories only (neither *root* nor any folder between them is a
    link). The last name itself may be anything; it is not followed. Raises OutsideRoot otherwise."""
    # 第一步：纯词法规范化（os.path.abspath 不访问文件系统、绝不跟随 symlink），
    # 确保在词法层级 *path* 确实落在 *root* 之下，并拆出相对路径分量。
    given = Path(os.path.abspath(root))
    try:
        relative = Path(os.path.abspath(path)).relative_to(given)
    except ValueError:
        raise OutsideRoot(f"{path} is outside {root}") from None
    # 默认禁止返回 root 自身，防止误把整个 `~/.freehand` 或 `sessions/` 根目录传给 `remove()`。
    if not relative.parts and not allow_root:
        raise OutsideRoot(f"{path} is the root itself")
    # 兜底防御异常路径分量，确保下面逐段拼接时不存在任何向上回退或空段。
    if any(part in ("..", "") for part in relative.parts):
        raise OutsideRoot(f"{path} is not a plain path under {root}")
    # The root is the person's choice (a folder opened through a link is fine): it is resolved once, and everything
    # below it is checked without following anything.
    # 第二步：仅对用户选择的 trusted root 做一次 realpath 解析，并确认它确实指向真实目录。
    root = Path(os.path.realpath(given))
    if not root.is_dir():
        raise OutsideRoot(f"{root} is not a directory")
    # 第三步：沿相对路径逐级 `lstat` 检查所有中间祖先目录（不含末尾节点 `relative.parts[-1]`）。
    current = root
    for part in relative.parts[:-1]:
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            # 该级祖先尚不存在，意味着其下更深层也不可能埋有 symlink；提前退出以支持待创建路径。
            break                                    # nothing further down exists yet, so nothing there is a link
        # 只要任一已存在的中间分量是链接（symlink / junction）或普通文件等非目录，立刻拒绝。
        if _is_link(info) or not stat.S_ISDIR(info.st_mode):
            raise OutsideRoot(f"{current} is a link or not a directory")
    # 返回以解析后 `root` 为前缀的完整路径，使调用方后续操作不再受 root 以上路径组件变化影响。
    return root.joinpath(*relative.parts)


# 安全创建父目录：替代 `path.parent.mkdir(parents=True, exist_ok=True)`。
# 原因：标准 `mkdir(parents=True)` 遇到已存在的 symlink 目录会静默穿过它并在目标位置继续建目录；
# 这里逐级 `os.mkdir`，撞到已存在项时立刻 `os.lstat` 验证它确为真实目录而非链接。
def make_parents(root: Path, path: Path) -> None:
    """Create the missing folders above *path*, below *root*, refusing any link on the way."""
    path = check_within(root, path)
    real = Path(os.path.realpath(root))
    current = real
    for part in path.relative_to(real).parts[:-1]:
        current = current / part
        try:
            os.mkdir(current)
        except FileExistsError:
            info = os.lstat(current)
            if _is_link(info) or not stat.S_ISDIR(info.st_mode):
                raise OutsideRoot(f"{current} is a link or not a directory") from None


# 安全写入字节：保证绝不“穿透符号链接”覆盖外部文件，也不向非普通文件（如 FIFO/目录）写入。
def write_bytes(root: Path, path: Path, data: bytes) -> None:
    """Write *path* under *root* as a new regular file: a link in its place is replaced, not written through."""
    # 先安全建齐父目录，再复查一次完整祖先链（缩短校验与写入之间的窗口）。
    make_parents(root, path)
    path = check_within(root, path)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        info = None
    # 若目标位置已存在符号链接、目录或特殊文件，先删掉占位条目本身，而非往链接指向处写入。
    if info is not None and (_is_link(info) or not stat.S_ISREG(info.st_mode)):
        remove(root, path)
    # 关键内核防线 `O_NOFOLLOW`：即便在上面 `lstat`/`remove` 到 `os.open` 的极短 TOCTOU 窗口内
    # 有并发进程把 *path* 替换成 symlink，内核也会直接拒绝打开（ELOOP）而不会写穿目标。
    # `O_BINARY` 确保 Windows 按原始字节写入不做换行符转换；权限 `0o666` 交由进程 umask 裁剪。
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o666)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


# 安全删除：可删除普通文件、符号链接、Windows junction 或整棵目录树，且绝不触及任何链接的目标。
def remove(root: Path, path: Path) -> None:
    """Remove *path* (a file, a link, or a whole directory tree) when check_within(root, path) allows it. A link is
    removed itself, never what it points to; inside a tree nothing is followed (shutil.rmtree's fd-based walk)."""
    # 所有祖先目录必须都是真实目录；最后一段 *path* 自身可以是链接。
    path = check_within(root, path)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        # 幂等处理：目标已不存在直接返回。
        return
    if stat.S_ISDIR(info.st_mode) and _is_link(info):
        # A Windows junction is a directory entry, not a file symlink. Remove only the junction itself.
        # Windows 特判：NTFS junction 在元数据上是目录条目，`os.unlink` 会报权限错，
        # 必须用 `os.rmdir` 仅解除联接条目本身，绝不进入目标目录删除文件。
        os.rmdir(path)
    elif stat.S_ISDIR(info.st_mode):
        # POSIX: an fd-based walk that never follows a link. Windows: rmtree removes junctions and links without
        # descending into them (Python 3.8+).
        # 真实目录删除：POSIX 上 Python 的 `shutil.rmtree` 使用基于目录文件描述符的 `openat`/`unlinkat`
        # 遍历（`_rmtree_safe_fd`），天生抵抗并发 symlink 替换攻击且不跟随子链接；
        # Windows（Python 3.8+）的 `rmtree` 同样只移除内部 junction/symlink 而不下钻。
        shutil.rmtree(path)
    else:
        # 普通文件、POSIX 符号链接（无论指向文件还是目录）或其他非目录条目：直接解除链接本身。
        os.unlink(path)
