# 官方上游更新同步 SOP（`main` → `lean` → `kernel` → `annotated`）

本文档固化将官方 [`microsoft/FreeHand`](https://github.com/microsoft/FreeHand) 更新逐层同步到个人 Fork 各分支的标准操作流程。
**核心原则**：四条分支与官方的代码差异度完全不同，每层必须采用对应的 Git 策略与验证门禁，不可一刀切。

---

## 分层同步策略总览

| 目标分支 | 上游来源 | 推荐策略 | 原因 | 同步水位追踪 | 必过门禁 |
|---|---|---|---|---|---|
| **`main`** | `upstream/main` | `git merge --ff-only` | 官方纯净镜像，绝不提交个人改动 | 分支指针本身 | 无 |
| **`lean`** | `main` | `git merge --no-commit --no-ff` + 清理裁剪项 | 保留 ~95% 官方代码，3-way merge 最省力 | Git merge-base 自动记录 | 禁回流目录检查 + `pyflakes` + Py3.9 + `pytest` |
| **`kernel`** | `main` | **白名单筛选 + `cherry-pick -x` / 路径级 patch** | 裁掉了 ~80% 文件，**严禁 `git merge`** | 轻量 Tag **`sync/kernel`** | `pyflakes` + Py3.9 + 依赖/文件数检查 + `pytest` |
| **`annotated`** | `kernel` | **`git merge --no-commit --no-ff kernel` + 按 diff 刷新注释** | 仅增 `#` 注释，增量 merge 冲突极小且不改写历史 | Git merge-base 自动记录 | **`scripts/verify-annotated.py`**（AST & Token 100% 等价）+ `pyflakes` |

---

## 第 0 步：同步官方基线 `main`（每次必做）

```bash
git fetch upstream
git checkout main
git merge --ff-only upstream/main
git push origin main

# 概览自上次 kernel 同步水位以来的官方新提交
git log sync/kernel..main --oneline --no-merges
```

> 水位标签 `sync/kernel` 记录 `kernel` 分支最近一次完整审阅/筛选过的 `main` commit（初始基线为 `7ad0123`）。每次完成 `kernel` 同步后推进该标签，下次就只需看增量提交，避免反复重读已跳过的历史 PR。

---

## 流程 1：将官方更新 Patch 到 `lean`

`lean` 相对 `main` 仅裁剪了 4 块明确外围：
1. 非中英文 `README.*.md`（只保留 `README.md` 与 `README.zh-CN.md`）；
2. Electron 桌面壳 `desktop/` 及其 workflow 与测试；
3. GitHub Copilot 桥接与相关 provider/测试；
4. Windows 外围（`src/freehand/runtime/winpty.py`、`install.ps1`、`docs/windows.md`、Windows CI；`osutil.py` 保留跨平台接口签名但实现收窄为纯 POSIX）。

### 1.1 发起受控合并
```bash
git checkout lean
git merge --no-commit --no-ff main
```

### 1.2 固定冲突与回流清理规则
1. **Modify/Delete 冲突（官方修改了 `lean` 删除的文件）或新增进裁剪目录的文件**：直接坚持删除：
   ```bash
   git rm -rf --ignore-unmatch \
     desktop \
     src/freehand/runtime/winpty.py \
     install.ps1 \
     docs/windows.md
   # 检查 git status -s，移除任何新增的非中英文 README.*.md、desktop/windows workflow、copilot 文件
   git status -s
   ```
2. **局部代码冲突**：
   - `src/freehand/runtime/osutil.py`：丢弃 Windows 实现分支；若官方**新增了导出函数或变更了签名**，同步补齐对应的 POSIX 实现/签名以保证调用点不破损。
   - Copilot 入口（`providers.py` / `cli.py` / `session.py`）：丢弃新增的 Copilot 路由与开关。

### 1.3 验证与提交
```bash
# 1. 确认被裁目录/文件未回流
test ! -d desktop && test ! -f src/freehand/runtime/winpty.py

# 2. 静态检查 + Python 3.9 纯标准库运行时契约
uv run --no-sync pyflakes src tests .github/scripts
uv run --no-project --python 3.9 python -I -c "import sys; sys.path.insert(0, 'src/freehand/runtime'); import agent, providers, auth, shellenv, osutil, wsclient, calltrace, imagefiles, progress, tcp, pylaunch; print('py3.9 ok')"

# 3. 测试验证（带 HOME=/tmp 避开本机登录 shell profile 启动抖动）
HOME=/tmp env -u GEMINI_API_KEY uv run --no-sync pytest -q tests/test_osutil.py tests/test_provider_conformance.py

# 4. 提交并推送
git commit -m "sync(lean): merge upstream/main up to $(git rev-parse --short main)"
git push origin lean
```

---

## 流程 2：将官方更新 Patch 到 `kernel`

> **铁律：严禁在 `kernel` 上执行 `git merge main` 或 `git merge lean`**，否则会把已裁剪的 Web/Workbench/TUI/ACP/1.39 MB `model-metadata.json`/OAuth/Compaction 重新拉回来。

`kernel` 采用 **三步漏斗：白名单筛选 → 分类移植 → 边界守卫**。

### 2.1 白名单筛选（Triage）

只扫描触及 `kernel` 存活文件的官方提交（官方 70%–85% 的 Web/Desktop/TUI/Windows/大表提交自动过滤）：

```bash
# ① 高价值核心区（与官方高度同构，优先逐条评估移植）
git log sync/kernel..main --oneline --no-merges -- \
  src/freehand/prompt.md \
  src/freehand/runtime/ \
  src/freehand/mcp.py \
  src/freehand/hooks.py \
  src/freehand/safepath.py \
  src/freehand/usercommands.py

# ② 高差异壳层区（kernel 已大幅精简，按需浏览即可）
git log sync/kernel..main --oneline --no-merges -- \
  src/freehand/session.py \
  src/freehand/cli.py
```

### 2.2 按命中形态分三类移植

先切回 `kernel`：
```bash
git checkout kernel
```

- **A 类 — 纯核心提交**（仅改 `runtime/` / `prompt.md` / `mcp.py` / `safepath.py` / `usercommands.py` 及对应单测）：
  按时间从旧到新直接 cherry-pick，加 `-x` 保留上游 commit 溯源：
  ```bash
  git cherry-pick -x <commit>
  ```

- **B 类 — 混合提交**（既改了 `runtime/` 等核心，又同时改了已删除的 Web/TUI/Desktop 文件）：
  跳过 modify/delete 冲突噪音，仅抽取 `kernel` 存活路径和对应测试的 diff 做 3-way apply：
  ```bash
  git diff <commit>~1 <commit> -- \
    src/freehand/runtime/ \
    src/freehand/prompt.md \
    src/freehand/mcp.py \
    src/freehand/hooks.py \
    src/freehand/safepath.py \
    src/freehand/usercommands.py \
    tests/test_agent.py \
    tests/test_transport.py \
    tests/test_provider_conformance.py \
    tests/test_mcp.py \
    | git apply --3way

  git commit -m "port(kernel): <改动摘要> (from upstream $(git rev-parse --short <commit>))"
  ```

- **C 类 — 壳层修复或夹杂已裁特性的提交**（`session.py` / `cli.py` / `auth.py` / `hooks.py`）：
  用 `git show <commit> -- <file>` 读懂意图后手工移植，并**主动剔除以下已裁分支**，杜绝特性回流：
  - `compaction.py` / `compact_context`
  - ChatGPT OAuth / Google Vertex ADC / `connections.py`
  - `model-metadata.json` / `modelmetadata.py` / `models --sync`
  - Persistent 24h 时钟 / `StatusLineCommand` / `tools_gate` / `user_input` / Windows 分支

### 2.3 守卫门禁、推进水位并推送

```bash
# 1. 静态检查 + Py3.9 纯标准库契约
uv run --no-sync pyflakes src tests .github/scripts
uv run --no-project --python 3.9 python -I -c "import sys; sys.path.insert(0, 'src/freehand/runtime'); import agent, providers, auth, shellenv, osutil, wsclient, calltrace, imagefiles, progress, tcp, pylaunch; print('py3.9 ok')"

# 2. 核心单测（必要时补跑本次改动涉及的专属测试文件）
HOME=/tmp env -u GEMINI_API_KEY uv run --no-sync pytest -q \
  tests/test_repl.py tests/test_auth.py tests/test_transport.py \
  tests/test_calltrace.py tests/test_mcp.py tests/test_provider_conformance.py

# 3. 核对依赖与文件边界未膨胀
git diff origin/kernel..HEAD -- pyproject.toml
find src/freehand -name '*.py' | sort | wc -l

# 4. 推进水位标签、更新文末同步记录并推送
git tag -f sync/kernel main
git push origin kernel
git push -f origin refs/tags/sync/kernel
```

---

## 流程 3：将 `kernel` 的更新 Patch 到 `annotated`

`annotated` **永远只单向跟随 `kernel`**（不直接从 `main` 或 `lean` 同步）。
推荐使用 **`git merge --no-commit --no-ff kernel`** 而非 `rebase`：不改写已推送到 GitHub 的 commit SHA，且每次只需处理 `old_kernel..new_kernel` 这一小段增量 diff，长期维护冲突最小。

### 3.1 合并 `kernel` 增量代码

```bash
# 记录合并前 annotated 与 kernel 的共同祖先，供下一步精准定位变更区
OLD_KERNEL=$(git merge-base annotated kernel)

git checkout annotated
git merge --no-commit --no-ff kernel
```

**冲突解决铁律**：
冲突几乎只发生在“某条代码上方紧贴着中文 `#` 注释，而 `kernel` 改了这行代码”。
- **所有可执行代码与英文 docstring 100% 以 `kernel`（incoming）为准**；
- 保留原 `#` 中文注释，随后在 3.2 步核对刷新。

### 3.2 按增量 Diff 刷新中文注释（防止注释漂移）

```bash
git diff ${OLD_KERNEL}..kernel -- src/freehand/
```

对照每一处 hunk 完成三项检查：
1. **新增函数 / 分支 / 兜底逻辑** → 补充动机导向的中文 `#` 注释（写清 Why、不变式与边界）；
2. **修改的逻辑 / 顺序 / 默认值** → 立刻更新紧邻注释与文件头部模块导读；
3. **删除的代码** → 清理对应孤儿注释，不留过时说明。

### 3.3 一键数学验真与提交

运行仓库内置的 AST & 非注释 Token 等价性校验脚本 [`scripts/verify-annotated.py`](../../scripts/verify-annotated.py)：

```bash
python3 scripts/verify-annotated.py --stats
uv run --no-sync pyflakes src tests .github/scripts
```

只要打印 `PASS`，即可数学证明 `annotated` 下全部 `.py` 文件与 `kernel` 在 AST 和非注释代码 Token 上**逐位完全一致**（零逻辑误改）。随后提交并推送：

```bash
git add -A
git commit -m "sync(annotated): merge kernel $(git rev-parse --short kernel) and refresh comments"
git push origin annotated
```

---

## 日常最省事节奏与 Agent 协作口令

1. **按需跳过 `lean`**：如果当前只关注研究和魔改 `kernel` / `annotated`，每次只需走 `upstream/main → main → kernel → annotated`，不必同步 `lean`；等需要完整功能版时再一次性把 `main` merge 进 `lean`。
2. **让 AI Agent 驱动半自动同步**：只需下达两步指令：
   - 第一步：*“按 `docs/fork/sync-workflow.md` 拉取 `upstream/main`，列一下 `sync/kernel..main` 里命中 `kernel` 白名单的改动分类（建议移植 / 需裁剪 / 跳过）。”*
   - 第二步：确认清单后，*“把勾选的提交移植到 `kernel`，同步合并到 `annotated` 刷新注释，跑完 `verify-annotated.py` 与单测后推送。”*

---

## 同步水位记录

| 日期 | 上游 `main` SHA | `lean` | `kernel` | `annotated` | 备注 |
|---|---|---|---|---|---|
| 2026-12-28 | `7ad0123` | `badfca9` | `79eab79` | `5684208` | 初始基线与 `sync/kernel` 标签落盘 |
