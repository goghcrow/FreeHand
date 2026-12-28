# Fork 分支拓扑与维护约定

本仓库是 [`microsoft/FreeHand`](https://github.com/microsoft/FreeHand) 的个人学习与精简改造 Fork。
为了在**持续裁剪不需要的功能**的同时**低摩擦跟进官方核心改进**，本仓库采用分层分支拓扑，所有个人维护文档统一放在 `docs/fork/` 下，避免与官方 `docs/*.md` 发生路径冲突。

---

## 分支层级

```text
upstream/main (microsoft/FreeHand 官方主线)
    │  (仅做 ff-only 同步，绝不提交个人改动)
    ▼
  main      ← 官方纯净镜像（diff 参考基线）
    │
    ▼
  lean      ← 公共精简底座（各定制版本共享）
    ├──► kernel      ← Profile 2：极简研究/魔改内核版（~8.0k 行，纯 API Key，零大表，零重型 UI/Web）
    │     └──► annotated ← kernel 全量中文深度源码注释分支（仅增 `#` 注释，AST/Token 与 kernel 严格等价）
    ├──► (future) tui  ← 可选 Profile 1：保留完整终端 TUI、砍掉 Web/ACP
    └──► (future) exp/* ← 基于 kernel 的实验与二次改造分支
```

### 各分支定位与边界

| 分支 | 上游基线 | 定位 | 已裁剪内容 | 关键不变式 |
|---|---|---|---|---|
| `main` | `upstream/main` | 官方纯净镜像 | 无 | 永远只通过 `git merge --ff-only upstream/main` 更新 |
| `lean` | `main` | 通用精简底座 | 非中英文 README；Electron `desktop/` 壳及工作流/测试；GitHub Copilot 桥接；Windows “保壳去肉 + 删外围”（`osutil.py` 保留签名收窄为纯 POSIX，移除 `winpty.py`/`install.ps1`/`docs/windows.md` 与 Windows CI） | 保留 CLI/TUI/Web/MCP/ACP/Snapshots 全能力；`osutil.*` 接口签名不变 |
| `kernel` | `lean` | **极简研究/魔改内核版**（Profile 2） | 第一轮移除 Web/Workbench/Terminals、`control.py`、ACP、重型 TUI、`snapshots.py`、`export.py`、`mcp_oauth.py`、`stats`/`updates`/`limits`/`suggestions`/`harbor` 等，换用纯 stdlib `repl.py` + 精简 `cli.py`；第二轮移除 `connections.py`、`session.py` 死代码、`runtime/compaction.py` 及 OAuth/Vertex（纯 API Key）；第三轮移除 `StatusLineCommand`、`tools_gate`/`user_input`、1.39 MB `model-metadata.json` + `modelmetadata.py`、Persistent 24h 时钟并精简云厂商预设至 5 项 | **`src/freehand/runtime/` 核心循环与三协议层保持与官方高度同构**（Python 3.9 纯标准库），保留 `mcp.py`、`hooks.py`，仅依赖 `anthropic` |
| `annotated` | `kernel` | **内核全量深度精读注释版** | 无功能裁剪（与 `kernel` 运行逻辑 100% 一致），仅面向阅读与后续改造为 `src/freehand/` 全部 21 个 `.py` 文件补充中文动机/不变式/边界注释 | **零逻辑改动不变式**：全部 21 个 `.py` 文件的 `ast.dump()` 与非注释 Token 流与 `kernel` 逐位等价，纯学习与改造对照基线 |

---

## 跟进官方更新的标准流程

### 1. 同步官方基线 `main`
```bash
git fetch upstream
git checkout main
git merge --ff-only upstream/main
git push origin main
```

### 2. 查看官方核心改动（重点关注 `runtime/`）
```bash
# 查看自上次同步以来官方对核心引擎的改动
git log lean..main --oneline -- src/freehand/runtime/ src/freehand/prompt.md

# 查看特定文件差异
git diff kernel..main -- src/freehand/runtime/
```

### 3. 按需移植到 `lean`、`kernel` 与 `annotated`
- **完整分层同步 SOP**（含 `lean` 清理规则、`kernel` 白名单筛选与 `sync/kernel` 水位标签、`annotated` 增量合并与 `scripts/verify-annotated.py` 验真）详见 [`docs/fork/sync-workflow.md`](./sync-workflow.md)。
- **不建议直接把 `main` 全量 merge 到 `kernel`**（会拉回已被裁剪的 Web/Desktop/TUI 代码）。
- 推荐做法：针对关心的官方 commit（尤其是 `src/freehand/runtime/` 的修复、新模型协议兼容、缓存/重试优化），在目标分支按需 `git cherry-pick -x <commit>` 或只挑选相关文件变更。

---

## 当前演进清单与待定研究项

- [x] `lean` 第一轮裁剪：多语言 README、Electron `desktop/`、Copilot 桥接、Windows 保壳去肉 + 删外围
- [x] `docs/fork/` 文档落盘（`branches.md`、`module-map.md`、`kernel.md`）
- [x] `kernel` 第一轮构建完成：无头 `-p` + `--json` + 极简行式 REPL，保留 `runtime/`、`mcp.py`、`hooks.py`
- [x] `kernel` 第二轮内核瘦身完成：移除 `connections.py`、`session.py` 死代码、`runtime/compaction.py`，并将 `auth.py` 精简为纯 API Key 模式（`src/` 降至 8,646 行）
- [x] 全栈源码精读完成并沉淀至 `docs/fork/reading-notes.md`（覆盖 `runtime/` 核心 4 讲 + 外围壳层第 5 讲）
- [x] `kernel` 第三轮甜点收口完成：移除 `StatusLineCommand`、`tools_gate`/`user_input`、1.39 MB `model-metadata.json` + `modelmetadata.py`、Persistent 24h 时钟，精简云厂商预设至 5 项（`src/` 降至 **7,965 行**、21 个 `.py` 文件）
- [x] `annotated` 精读注释分支完成：为 `kernel` 全部 21 个 `.py` 文件补充动机导向的中文深度注释（0 逻辑变更，AST & 非注释 Token 严格等价）
- [x] 上游同步 SOP 落盘（`docs/fork/sync-workflow.md`、`scripts/verify-annotated.py`、`sync/kernel` 水位标签）
- [ ] **下一步**：
  1. 基于 `kernel` 拉出 `exp/*` 分支开展具体的 Agent Harness 魔改与实验。
