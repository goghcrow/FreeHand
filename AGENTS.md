# Rules for coding agents in this repository (`kernel` branch)

This branch is the minimal research/customization kernel of Freehand (see `docs/fork/branches.md` and
`docs/fork/kernel.md`).

## Commands

```bash
uv sync --extra dev                                # set up
uv run pyflakes src tests .github/scripts          # lint; must print nothing
uv run pytest -q tests/test_runtime.py -k <name>   # targeted test
uv run --no-sync python .github/scripts/ci.py parallel --shards 3 -- uv run --no-sync pytest -q
```

When changing `src/freehand/runtime/`, verify stdlib-only Python 3.9 imports:

```bash
uv run --no-project --python 3.9 python -I -c \
  "import sys; sys.path.insert(0, 'src/freehand/runtime'); import agent, providers, auth, shellenv, osutil, wsclient, calltrace"
```

## Layout

- `src/freehand/runtime/`: the agent loop and providers. Standard library only, Python 3.9-compatible, kept closely
  aligned with upstream `microsoft/FreeHand`.
- `src/freehand/cli.py`, `repl.py`: minimal stdlib CLI, headless `-p` / `--json` runner, and line-based REPL.
- `src/freehand/session.py`, `connections.py`, `hooks.py`, `usercommands.py`, `modelmetadata.py`, `safepath.py`:
  session storage, settings, skills, hooks, and model metadata.
- `src/freehand/mcp.py`: the MCP client behind `freehand mcp` (reached from bash; never injected as model tools).
- `src/freehand/prompt.md`: the system prompt.
- `docs/fork/`: fork branch topology (`branches.md`), module map (`module-map.md`), and kernel notes (`kernel.md`).
- `tests/`: fast offline test suite (`fakes.py` and `fake_providers.py` script the model APIs).

## Rules

- What the model sees (`prompt.md`, `tool_specs`, status line, harness notes, `session.context_block`) is not changed
  as part of another task. Ask first.
- A change in behaviour comes with a test. Never call a real model API from a test.
- The version lives in two places that must match: `__version__` in `src/freehand/__init__.py` and `VERSION` in
  `src/freehand/runtime/agent.py`.
- Lines are at most 120 characters. Comments say why, not what.
- Never write credentials, tokens or the contents of `~/.freehand/auth.json` to a log, transcript or test fixture.
- Do not push or tag unless asked.
