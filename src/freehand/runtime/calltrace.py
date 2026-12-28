"""A lossless record of what the model was sent and what came back, cheap enough to keep for every call.

The trace lives outside every directory the model reads or edits (trace_dir()): it holds the context the model
removed, so the model must not be able to look it up there. Two files:

    blobs.jsonl      every distinct JSON value once, keyed by the sha256 of its JSON: {"h": ..., "v": ...}
    requests.jsonl   per attempt to call the model, a request line and then its outcome:
        {"n": 7, "kind": "request", "ts": ..., "turn": 5, "frame": h, "key": "input", "keep": 41, "add": [h, ...],
         "items": 43, "sha": ..., "bytes": ...}
        {"n": 7, "kind": "response", "ts": ..., "ok": true, "latency_s": ..., "output": [h, ...], "usage": {...}}
        {"n": 8, "kind": "response", "ts": ..., "ok": false, "status": 429, "error": "<the whole error body>"}
                     per context edit, the hashes it removed, added (what the model wrote) and the list after it:
        {"kind": "edit", "ts": ..., "turn": 9, "when": "mid-turn", "removed": [h, ...], "added": [h, ...], "after": [...]}
                     and notes about a request, such as a streamed reasoning summary:
        {"n": 7, "kind": "summary", "ts": ..., "text": "**Checking the tests** ..."}
    A Claude request line may also carry "cache_points": [i, ...]: the items that were sent with a
    prompt-cache breakpoint on their last block. The items are stored unmarked, so a breakpoint that moves from call
    to call does not make an unchanged item look edited; body() puts the breakpoints back.

A request is its frame (everything but the item list: model, instructions, tools, settings) with the item list put
back under `key`; the list is the first `keep` items of the previous request's list followed by `add`. Retries and
the usual append-only growth therefore cost a few hashes per call, and the transcript's items are stored once however
often they are sent. `sha` is the sha256 of json.dumps(request), the bytes sent over HTTP, so rebuild() can be checked.

Nothing here is shown to the model; the record only grows (resumed sessions continue it).
"""

# ====================================================================================================================
# 模块导读：calltrace.py —— 置于模型视野之外的无损、前缀差分去重调用轨迹账本
# ====================================================================================================================
# 1. 模块定位与上下游调用关系：
#    - 写入方：`agent.py` 在构造会话时创建 `Trace(trace_dir(root))`，每次发起模型调用前记录 `request()`，
#      收到结果/错误后记录 `response()`，发生上下文编辑时记录 `edit()`，流式推理摘要或拒答时记录 `note()`。
#    - 公共辅助：`providers.py`（AnthropicProvider）直接导入 `mark_cache_points()`，保证线上真实发包与
#      calltrace 回放使用完全一致的 Prompt Cache 断点注入逻辑。
#    - 读取方：`cli.py`（`freehand trace` / `--request N` / `--verify`）与 `repl.py` 通过 `Reader` 还原历史。
#
# 2. 三个核心架构决策（WHY）：
#    (a) 为什么必须放在会话目录外面（`trace_dir()`）？
#        FreeHand 允许模型自行编辑 `transcript.json` 来裁剪旧上下文。如果完整调用轨迹放在会话目录或工作区里，
#        模型只需执行 bash 就能从 trace 里把“自己删掉的上下文”重新偷看回来，破坏上下文裁剪隔离与评测公平性。
#    (b) 如何把 O(N^2) 的全量请求日志压缩到接近 O(N) 且逐字节无损？
#        - 值级内容寻址去重（`blobs.jsonl`）：把每条消息、请求外框 frame（挖空消息列表后的 model/tools/instructions）
#          及模型 output item 都按 SHA-256 存盘一次，哪怕被重复发送 50 轮（含大体积 base64 图片）也只落盘一份；
#        - 列表级前缀差分（`keep` + `add`）：记录与上一次请求共享的最长公共前缀长度 `keep` 以及尾部新增哈希
#          列表 `add`；失败重试时 `add` 为空，正常对话每轮仅需追加 2~3 个哈希。
#    (c) 为什么 Claude 的 `cache_points` 绝不写进 blob，而是旁置记录？
#        Anthropic 的 ephemeral 缓存断点随对话推进不断往后滑动；若把 `cache_control` 混进消息 blob，一条从未
#        改动的历史消息在“打断点/撤断点”时会变成两个不同的哈希，既造成大图重复落盘，又会让 `keep` 前缀断裂、
#        在 trace 审计中误判为消息被编辑。因此统一存“未打标”版本，发包与回放重建时再纯函数式叠加上去。
#
# 3. 容错与校验不变式：
#    - 严格保留 JSON 键顺序（不设 `sort_keys=True`），使 `Reader.body(n)` 重建结果与实际发出的 `json.dumps(sent)`
#      逐字节一致，可用 `Reader.check(n)` 对齐 `sha` 验证零失真；
#    - 只追加（append-only），读取端跳过进程崩溃遗留的截断残行，resume 后自然续写。
# ====================================================================================================================
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterator

# 存入 blobs.jsonl 的 frame 中用来占据消息列表字段（如 "input" 或 "messages"）的槽位标记；
# 这样只要模型/提示词/工具定义不变，不同轮次的请求就能复用同一个 frame blob，而不受消息列表增长影响。
HOLE = "<items>"                                       # where the item list sits in a stored frame


def trace_dir(root: Path) -> Path:
    """Where the trace of a run rooted at *root* goes: beside it, never inside. A Freehand session
    ($FREEHAND_HOME/sessions/<id>) uses $FREEHAND_HOME/trace/<id>; anything else a hidden sibling, .<name>.trace."""
    # 隔离规则：绝不落在 root 子树内。标准会话目录移至平行的 `trace/<id>` 树，独立/测试目录则放隐藏兄弟目录。
    root = Path(root)
    if root.parent.name == "sessions":
        return root.parent.parent / "trace" / root.name
    return root.parent / f".{root.name}.trace"


def _json(v: Any) -> str:
    # 刻意不启用 `sort_keys=True`：必须忠实保留原始字典插入顺序，才能保证 `Reader.body(n)` 重建出来的对象
    # 经 `json.dumps()` 后与当初实际线上发包字节的 SHA-256（`sha` 字段）逐字节吻合。
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))   # key order kept: a rebuilt request is exact


def _sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def mark_cache_points(items: list[Any], points: list[int] | None) -> list[Any]:
    """*items* with a prompt-cache breakpoint on the last content block of each item in *points*; the items passed in
    are not changed."""
    # 纯函数、无副作用的浅拷贝路径复制（copy-on-write）：只复制最外层列表、被命中的 item 字典、其 content
    # 列表以及最后一个 content block 字典，绝不原地污染调用方持有的 `items`（保证 transcript 与缓存表干净）。
    if not points:
        return items
    out = list(items)
    for i in points:
        content = list(out[i]["content"])
        content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
        out[i] = {**out[i], "content": content}
    return out


class Trace:
    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.blobs, self.requests = self.dir / "blobs.jsonl", self.dir / "requests.jsonl"
        # `seen` 记录 blobs.jsonl 中已落盘的全部 64 位 SHA-256 哈希，实现 O(1) 内存去重。
        self.seen: set[str] = set()
        self.n, self.last = 0, []                       # the last request's number and item hashes
        if self.blobs.exists():
            # 极速 resume 优化：blobs.jsonl 里可能存有几十 MB 的历史大输出与 base64 图片，启动时不需要做
            # 全量 `json.loads()`。因为 `put()` 写盘格式严格固定为 `{"h":"<64位hex>","v":...}\n`，直接切片
            # `[6:70]` 即可零解析提取哈希集合，把会话恢复开销降到近乎为零。
            with open(self.blobs, encoding="utf-8") as f:
                for line in f:
                    if line.startswith('{"h":"'):
                        self.seen.add(line[6:70])
        # 重放已有 requests.jsonl，恢复最后一次请求的序号 `self.n` 与完整消息哈希列表 `self.last`，
        # 使会话 resume 后的新请求能无缝接续上次的前缀差分链条。
        for rec in _lines(self.requests):
            if rec.get("kind") == "request":
                self.n, self.last = rec["n"], self.last[:rec["keep"]] + rec["add"]

    def put(self, value: Any) -> str:
        # 内容寻址写入：按紧凑 JSON 字节求 SHA-256；若已存在则直接返回哈希，否则追加一行到 blobs.jsonl。
        # 注意格式前缀 `{"h":"<h>","v":` 与 `__init__` 中的 `line[6:70]` 切片严格契约绑定，不可随意改动字段顺序。
        text = _json(value)
        h = _sha(text)
        if h not in self.seen:
            with open(self.blobs, "a", encoding="utf-8") as f:
                f.write(f'{{"h":"{h}","v":{text}}}\n')
            self.seen.add(h)
        return h

    def request(self, body: dict[str, Any], key: str, turn: int, cache_points: list[int] | None = None) -> int:
        """Record a request about to be sent (its items unmarked, *cache_points* beside them); returns its number for
        response()."""
        # 1. 将消息列表中每条（未打标）item 逐个去重入库，得到本次请求的哈希序列 `hs`。
        hs = [self.put(it) for it in body.get(key) or []]
        # 2. 计算与上一次请求 `self.last` 的最长公共前缀长度 `keep`：
        #    - 正常追加对话时 `keep == len(self.last)`，只写尾部新增项；
        #    - 原样重试时 `keep == len(hs)`，`add` 为空列表；
        #    - 发生上下文编辑时 `keep` 停在第一处改动位置，自动捕获最小变更后缀。
        keep = 0
        while keep < min(len(hs), len(self.last)) and hs[keep] == self.last[keep]:
            keep += 1
        # 3. 构造真正线上发包形态 `sent`（仅当存在 Claude cache_points 时临时注入断点），计算精确字节数与 sha，
        #    供后续 `freehand trace --verify` 核验无损重建。
        sent = {**body, key: mark_cache_points(body.get(key) or [], cache_points)} if cache_points else body
        raw = json.dumps(sent).encode("utf-8")
        self.n += 1
        # 4. 将 `body` 中的消息列表槽位挖空替换为 `HOLE`，单独存为 `frame` blob，使每轮不变的大段 system prompt
        #    与 tools schema 也只落盘一次。
        self._write({"n": self.n, "kind": "request", "ts": round(time.time(), 3), "turn": turn,
                     "frame": self.put({k: HOLE if k == key else v for k, v in body.items()}), "key": key,
                     "keep": keep, "add": hs[keep:], "items": len(hs), "sha": _sha(raw), "bytes": len(raw),
                     **({"cache_points": list(cache_points)} if cache_points else {})})
        self.last = hs
        return self.n

    def response(self, n: int, ok: bool, **fields: Any) -> None:
        # 成功响应中的 `output` 条目同样进入 blobs.jsonl 去重——因为这些条目在下一轮请求里几乎都会立刻作为
        # 历史上下文再发给模型一次，提前入库可让下一轮 `request()` 全部命中 `self.seen`，零重复落盘。
        if isinstance(fields.get("output"), list):
            fields["output"] = [self.put(it) for it in fields["output"]]
        self._write({"n": n, "kind": "response", "ts": round(time.time(), 3), "ok": ok, **fields})

    def note(self, n: int | None, kind: str, **fields: Any) -> None:
        """Something else about request n, e.g. a streamed reasoning summary ("summary", text=...)."""
        self._write({"n": n, "kind": kind, "ts": round(time.time(), 3), **fields})

    def edit(self, turn: int, when: str, old: list[dict[str, Any]], new: list[dict[str, Any]]) -> None:
        """A context edit: the items before it (`old`, without this turn's tail) and after it (`new`)."""
        # 记录上下文编辑（模型/用户修改 transcript.json）前后的哈希集合差：
        # `removed` 是被裁掉的条目，`added` 是新写入的摘要/替代条目，`after` 保留编辑后的完整有序序列，
        # 便于事后审计上下文压缩行为（如 `freehand trace` 概览打印）。
        before, after = [self.put(it) for it in old], [self.put(it) for it in new]
        in_before, in_after = set(before), set(after)
        self._write({"kind": "edit", "ts": round(time.time(), 3), "turn": turn, "when": when,
                     "removed": [h for h in before if h not in in_after], "added": [h for h in after if h not in in_before],
                     "after": after})

    def _write(self, rec: dict[str, Any]) -> None:
        with open(self.requests, "a", encoding="utf-8") as f:
            f.write(_json(rec) + "\n")


# ---- reading ---------------------------------------------------------------------------------------------------- #
def _lines(path: Path) -> Iterator[dict[str, Any]]:
    # 崩溃容错的 JSONL 流式读取器：文件尚未创建时返回空迭代；若某行因进程中途 SIGKILL/断电被截断而无法解析，
    # 跳过该残行继续读，保证绝不因为尾部半行坏数据而毁掉整份历史追踪记录或阻断会话恢复。
    try:
        f = open(path, encoding="utf-8")
    except FileNotFoundError:
        return
    with f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:                        # a line cut by a crash mid-write
                continue


class Reader:
    """Rebuilds what a run's model calls sent and received, and what its context edits did, from its trace dir."""

    def __init__(self, directory: Path) -> None:
        d = Path(directory)
        self.blobs = {rec["h"]: rec["v"] for rec in _lines(d / "blobs.jsonl")}
        self.requests: dict[int, dict[str, Any]] = {}
        self.responses: dict[int, list[dict[str, Any]]] = {}
        self.edits: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []             # e.g. reasoning summaries
        # 顺着 requests.jsonl 逐步展开 `last[:keep] + add`，为每次请求物化完整的哈希索引列表 `rec["list"]`。
        last: list[str] = []
        for rec in _lines(d / "requests.jsonl"):
            if rec.get("kind") == "request":
                rec["list"] = last = last[:rec["keep"]] + rec["add"]
                self.requests[rec["n"]] = rec
            elif rec.get("kind") == "edit":
                self.edits.append(rec)
            elif rec.get("kind") == "response":
                self.responses.setdefault(rec["n"], []).append(rec)
            else:
                self.notes.append(rec)

    def body(self, n: int) -> dict[str, Any]:
        """Request n exactly as it was sent."""
        # 浅拷贝 frame 防止污染 `self.blobs` 缓存，随后回填消息列表并重新贴回该次请求时的 `cache_points` 断点。
        rec = self.requests[n]
        frame = dict(self.blobs[rec["frame"]])
        frame[rec["key"]] = mark_cache_points([self.blobs[h] for h in rec["list"]], rec.get("cache_points"))
        return frame

    def check(self, n: int) -> bool:
        # 端到端完整性自检：重新构造请求并用默认 `json.dumps()` 序列化，核对 SHA-256 是否与发包前记录的完全一致。
        return _sha(json.dumps(self.body(n)).encode("utf-8")) == self.requests[n]["sha"]

    def output(self, n: int) -> list[Any] | None:
        # 返回第 n 次请求首个成功响应对应的反序列化 output 列表（若该次请求全部失败则返回 None）。
        for rec in self.responses.get(n, []):
            if rec.get("ok") and isinstance(rec.get("output"), list):
                return [self.blobs[h] for h in rec["output"]]
        return None
