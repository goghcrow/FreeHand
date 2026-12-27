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
    ├──► kernel   ← Profile 2：极简研究/魔改内核版（~8.5k 行，零重型 UI/Web）
    ├──► (future) tui  ← 可选 Profile 1：保留完整终端 TUI、砍掉 Web/ACP
    └──► (future) exp/* ← 基于 kernel 的实验与二次改造分支
```

### 各分支定位与边界

| 分支 | 上游基线 | 定位 | 已裁剪内容 | 关键不变式 |
|---|---|---|---|---|
| `main` | `upstream/main` | 官方纯净镜像 | 无 | 永远只通过 `git merge --ff-only upstream/main` 更新 |
| `lean` | `main` | 通用精简底座 | 非中英文 README；Electron `desktop/` 壳及工作流/测试；GitHub Copilot 桥接；Windows “保壳去肉 + 删外围”（`osutil.py` 保留签名收窄为纯 POSIX，移除 `winpty.py`/`install.ps1`/`docs/windows.md` 与 Windows CI） | 保留 CLI/TUI/Web/MCP/ACP/Snapshots 全能力；`osutil.*` 接口签名不变 |
| `kernel` | `lean` | **极简研究/魔改内核版**（Profile 2） | 在 `lean` 基础上移除：整套 Web + Workbench + 内置终端、`control.py`、ACP、重型 TUI（`ui.py`/`tui.py`/`rich`/`prompt_toolkit`/`pillow`）、`snapshots.py`、`export.py`、`mcp_oauth.py`、`stats`/`updates`/`limits`/`suggestions`/`harbor` 等；以极简纯标准库 `repl.py`（无头 `-p` / `--json` / 行式 REPL）+ 精简 `cli.py` 替代 | **`src/freehand/runtime/` 保持与官方高度同构**（Python 3.9 纯标准库），保留 `mcp.py`、`hooks.py`、`connections.py`（暂留待定） |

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

### 3. 按需移植到 `lean` 或 `kernel`
- **不建议直接把 `main` 全量 merge 到 `kernel`**（会拉回已被裁剪的 Web/Desktop/TUI 代码）。
- 推荐做法：针对关心的官方 commit（尤其是 `src/freehand/runtime/` 的修复、新模型协议兼容、缓存/重试优化），在目标分支按需 `git cherry-pick <commit>` 或只挑选相关文件变更。

---

## 当前演进清单与待定研究项

- [x] `lean` 第一轮裁剪：多语言 README、Electron `desktop/`、Copilot 桥接、Windows 保壳去肉 + 删外围
- [x] `docs/fork/` 文档落盘（`branches.md`、`module-map.md`、`kernel.md`）
- [x] `kernel` 构建完成：无头 `-p` + `--json` + 极简行式 REPL，保留 `runtime/`、`mcp.py`、`hooks.py`、`connections.py`
- [ ] **下一波研究项**：
  1. 深度拆解 `src/freehand/runtime/`，评估是否进一步裁剪 `compaction.py`、`progress.py`、`auth.py`（ChatGPT OAuth / Vertex ADC）或多余的云厂商预设；
  2. 评估 `connections.py`（多连接档案）是否保留，还是退回极简单一 `config.json`；
  3. 基于 `kernel` 开展具体的 Agent Harness 学习与魔改实验。
