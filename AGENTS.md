# AGENTS.md

## Environment

- Use the repo virtual environment via `uv`.
- From the repo root, run `uv sync` before first local execution when dependencies may be missing or stale.
- Run Python and pytest through `uv run`. Do not use system, conda, or Docker Python for local validation.

## Test workflow

- Prefer the smallest meaningful test scope first. Do not run the full test suite by default.
- In plan-only or analysis-only tasks, inspect tests and propose commands, but do not run tests unless the user explicitly asks for execution.
- For narrow changes, start with one of:
  - the changed test file(s)
  - the nearest relevant test module or directory
  - `uv run pytest tests/ -q -m "not jax"` for non-`env/` changes
  - `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` for h_group-only work
- Run JAX verification only if you will run JAX-marked tests or touch code under `env/`:
  - `uv run python -c "import jax; print('JAX:', jax.__version__)"`
- Escalate to broader coverage only when:
  - shared interfaces, `env/`, shared fixtures, or test infrastructure changed
  - dependency or configuration files changed
  - many modules changed
  - targeted tests suggest wider regression
  - the user explicitly asks for full regression
- Full-suite command:
  - `uv run pytest tests/ -q`
- Docker-backed validation is optional:
  - use Docker commands only when Docker access is explicitly available

## Reporting

- Report only the commands you actually ran.
- State whether you ran targeted tests or the full suite, and why.
- For failures, include failing test ids and enough traceback/output to diagnose the issue. Do not paste large passing logs unless the user asks for raw output.
- Include JAX version output only if JAX verification was relevant to the work you performed.

## Dependencies

- If `pyproject.toml` changes, run `uv sync`.
- If the lockfile must be refreshed, run `uv lock && uv sync`.
- Do not edit `uv.lock` manually.

## Python changes

- Before modifying Python files, read `docs/standards/python-docstrings.md`.
- Follow Google-style docstrings.
- Add comments for non-obvious logic.

## Scope of this file

- Keep this root file limited to repo-wide rules.
- Put area-specific or long workflow guidance in nested `AGENTS.md` files or dedicated docs.

## Agent workflow conventions

- `agent-docs/` is the directory for all agent-written markdown artifacts.
- Milestone audit workflows should use the repo skill `milestone-audit`.
- Audit runs are read-only unless the task explicitly asks for code changes.
- Audit outputs should be written to `agent-docs/`.
