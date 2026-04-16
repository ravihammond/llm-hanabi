# AGENTS.md

## Environment Setup

This project uses `uv` for local development and `Docker + Poetry` for Docker-backed workflows.
Run this first from the repo root:

```bash
uv sync
```

- This creates `.venv/` using Python 3.11 from `.python-version`.
- If `uv` is not installed: `brew install uv`
- Do NOT use the bare `python`, `python3`, or `pytest` commands. Always use `uv run python` and `uv run pytest`.
- Do NOT use packages from `.local/lib/python3.10/`. These are Linux Docker container artifacts visible via volume mount and cannot run on macOS.
- Do NOT use the conda Python at `/opt/homebrew/Caskroom/miniconda/base/bin/python`. It has a NumPy ABI mismatch that breaks JAX.

## Verifying The Environment

Run this before any JAX-dependent work:

```bash
uv run python -c "import jax; print('JAX:', jax.__version__)"
# Expected: JAX: 0.4.33
```

Include that output in your final summary.

## Running Tests

Always use `uv run` so the repo venv is active.

- `uv run pytest tests/ -q` — canonical all-tests command; requires JAX; typically under 10 seconds on a healthy local environment.
- `make test-local` — alias for the canonical all-tests command; requires JAX; typically under 10 seconds.
- `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` — h_group only; no JAX required; typically under 1 second.
- `uv run pytest tests/ -q -m "not jax"` — fallback when JAX verification fails; skips JAX-marked tests; typically under a few seconds.

## Class A Vs Class B Tests

- Class A tests (`h_group` conventions, utils) do not import JAX. They run in under 1 second.
- Class B tests (any test importing from `env/`) require JAX and are marked `@pytest.mark.jax`.
- After `uv sync`, both classes should work with `uv run pytest`.

## When Docker Is Required

- `make test` is Docker-backed and requires Docker plus a built image.
- `make run-detached` and all pipeline targets require Docker.
- Agents must not attempt Docker-backed commands unless Docker access is explicitly available.
- If a task requires Docker validation, say that in the final summary instead of guessing.

## Before Making Changes

1. Run `uv sync`.
2. Run `uv run pytest tests/ -q` and record the baseline pass/fail result.
3. Make changes.
4. Run `uv run pytest tests/ -q` again.
5. Report the exact command, full counts, and whether the result changed from baseline.

## After Running Tests

Include all of the following in your summary:

- Exact command run
- Full test count: passed / failed / skipped
- Full failure output for any failures, not truncated
- JAX availability status from `uv run python -c "import jax; print('JAX:', jax.__version__)"`
- Whether the result changed from baseline

## Dependency Updates

- If `pyproject.toml` dependencies change, run `uv sync`.
- If `uv.lock` is stale, run `uv lock` then `uv sync`.
- Do NOT manually edit `uv.lock`.
- Updating dependencies requires updating both `[project]` and `[tool.poetry]` in `pyproject.toml`.

## Python documentation and commenting standard

For any task that adds or modifies Python code, read
`docs/standards/python-docstrings.md` before editing Python files.

Non-negotiable defaults:
- Follow Google-style Python docstrings using triple double quotes.
- Add module docstrings to non-test Python modules.
- Add class docstrings to all public classes.
- Add docstrings to every new or modified public function, public method,
  nontrivial helper, and function with non-obvious logic.
- Add explanatory comments for tricky or non-obvious logic; do not narrate
  obvious code line-by-line.
- Comments and docstrings must be grammatically correct and professionally
  written.
- Before considering Python work complete, ensure docstring/commenting checks
  pass for all changed Python files.

