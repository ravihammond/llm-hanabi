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
  - `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` for h_group-only work
- Do not use repo-wide test targets as the first validation pass.
- Run JAX verification only if you will run JAX-marked tests or touch code under `env/`:
  - `uv run python -c "import jax; print('JAX:', jax.__version__)"`
- Escalate to broader coverage only when:
  - shared interfaces, `env/`, shared fixtures, or test infrastructure changed
  - dependency or configuration files changed
  - many modules changed
  - targeted tests suggest wider regression
  - the user explicitly asks for full regression
- When broader non-JAX coverage is justified, use:
  - `uv run pytest tests/ -q -m "not jax"`
- Full-suite command:
  - `uv run pytest tests/ -q`
- Docker-backed validation is optional:
  - use Docker commands only when Docker access is explicitly available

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

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues for this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

Triage uses the default mattpocock/skills label vocabulary. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo: read root `CONTEXT.md`, root `docs/adr/`, and treat `src/obl/obl_train` as the project source root. See `docs/agents/domain.md`.

### Convention test scope

This repo currently has two h-group-related convention areas. They are intentionally separate.

Legacy/current convention code used by the active constrained-RL PRD lives directly under:

- `src/obl/obl_train/conventions/*.py`
- `tests/obl/obl_train/conventions/test_*.py`

The nested `h_group` package is a newer/in-progress implementation and is not part of the default validation scope:

- `src/obl/obl_train/conventions/h_group/**`
- `tests/obl/obl_train/conventions/h_group/**`

For changes to direct convention modules, do not run the recursive convention directory target:

- Do not run `uv run pytest tests/obl/obl_train/conventions -q`

Use the non-recursive direct-module glob instead:

- `uv run pytest tests/obl/obl_train/conventions/test_*.py -q`

Only run nested h_group tests when the task explicitly modifies or asks to validate the nested h_group
implementation:

- `uv run pytest tests/obl/obl_train/conventions/h_group/ -q`
