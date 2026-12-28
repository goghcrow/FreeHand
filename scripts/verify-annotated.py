#!/usr/bin/env python3
"""Verify that the `annotated` branch has zero executable-code differences from `kernel`.

Compares every `.py` file under `--root` (default: `src/freehand`) in the current working tree
against `--base` (default: `kernel`) along three invariants:
  1. Exact `.py` file set equality (no accidentally added, deleted, or renamed modules).
  2. Exact Python AST equality (`ast.dump(ast.parse(...))`).
  3. Exact non-comment, non-newline Python token stream equality (preserves docstrings, literals,
     formatting tokens, and indentation structure verbatim).

Standard library only; works on Python 3.9+.
"""
from __future__ import annotations

import argparse
import ast
import io
import pathlib
import subprocess
import sys
import tokenize
from typing import List, Tuple

_IGNORED_TOKENS = frozenset({
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
})

TokenItem = Tuple[int, str, Tuple[int, int]]


def _git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise SystemExit(f"git {' '.join(args)} failed: {msg}")
    return proc.stdout


def _code_tokens(src: str) -> List[TokenItem]:
    return [
        (tok.type, tok.string, tok.start)
        for tok in tokenize.generate_tokens(io.StringIO(src).readline)
        if tok.type not in _IGNORED_TOKENS
    ]


def _first_token_diff(base_toks: List[TokenItem], cur_toks: List[TokenItem]) -> str:
    limit = min(len(base_toks), len(cur_toks))
    for i in range(limit):
        bt, bs, bpos = base_toks[i]
        ct, cs, cpos = cur_toks[i]
        if bt != ct or bs != cs:
            return (
                f"token #{i}: base {tokenize.tok_name[bt]}({bs!r}) at L{bpos[0]}:{bpos[1]} "
                f"!= current {tokenize.tok_name[ct]}({cs!r}) at L{cpos[0]}:{cpos[1]}"
            )
    if len(base_toks) != len(cur_toks):
        return f"token count mismatch: base={len(base_toks)}, current={len(cur_toks)}"
    return "unknown difference"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify AST & non-comment token equivalence between current working tree and base ref."
    )
    parser.add_argument("--base", default="kernel", help="Git ref to compare against (default: kernel)")
    parser.add_argument("--root", default="src/freehand", help="Directory to scan for .py files (default: src/freehand)")
    parser.add_argument("--stats", action="store_true", help="Print per-file line counts and comment deltas")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only print on failure or final summary")
    args = parser.parse_args(argv)

    repo_root = pathlib.Path(_git("rev-parse", "--show-toplevel").strip())
    base_sha = _git("rev-parse", "--verify", "--short", args.base).strip()

    root_rel = pathlib.PurePosixPath(args.root.strip("/"))
    root_dir = repo_root / root_rel
    if not root_dir.is_dir():
        print(f"FAIL: directory not found: {root_dir}", file=sys.stderr)
        return 1

    cur_files = sorted(
        p.relative_to(repo_root).as_posix()
        for p in root_dir.rglob("*.py")
    )
    base_files = sorted(
        line for line in _git("ls-tree", "-r", "--name-only", args.base, "--", str(root_rel)).splitlines()
        if line.endswith(".py")
    )

    if cur_files != base_files:
        only_cur = sorted(set(cur_files) - set(base_files))
        only_base = sorted(set(base_files) - set(cur_files))
        print("FAIL: Python file set differs from base:", file=sys.stderr)
        if only_cur:
            print(f"  only in working tree: {only_cur}", file=sys.stderr)
        if only_base:
            print(f"  only in {args.base}: {only_base}", file=sys.stderr)
        return 1

    failures: List[str] = []
    tot_base = 0
    tot_cur = 0

    for rel in cur_files:
        base_src = _git("show", f"{args.base}:{rel}")
        cur_src = (repo_root / rel).read_text(encoding="utf-8")

        try:
            base_ast = ast.dump(ast.parse(base_src, filename=f"{args.base}:{rel}"))
            cur_ast = ast.dump(ast.parse(cur_src, filename=rel))
        except SyntaxError as exc:
            failures.append(f"{rel}: SyntaxError: {exc}")
            continue

        if base_ast != cur_ast:
            base_toks = _code_tokens(base_src)
            cur_toks = _code_tokens(cur_src)
            failures.append(f"{rel}: AST mismatch ({_first_token_diff(base_toks, cur_toks)})")
            continue

        base_toks = _code_tokens(base_src)
        cur_toks = _code_tokens(cur_src)
        if [(t, s) for t, s, _ in base_toks] != [(t, s) for t, s, _ in cur_toks]:
            failures.append(f"{rel}: token mismatch ({_first_token_diff(base_toks, cur_toks)})")
            continue

        b_lines = len(base_src.splitlines())
        c_lines = len(cur_src.splitlines())
        tot_base += b_lines
        tot_cur += c_lines
        if args.stats and not args.quiet:
            print(f"PASS {rel:40s} {b_lines:4d} -> {c_lines:4d} ({c_lines - b_lines:+d})")

    if failures:
        print(f"FAIL: {len(failures)}/{len(cur_files)} file(s) diverged from {args.base} ({base_sha}):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(
        f"PASS: {len(cur_files)}/{len(cur_files)} files under {root_rel} are AST & code-token identical "
        f"to {args.base} ({base_sha}) [{tot_base} -> {tot_cur} lines, {tot_cur - tot_base:+d}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
