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
  - at most one explicitly relevant H-Group test file, or selected test nodes from that file, per pytest process; run only one pytest process at a time
- Do not use repo-wide test targets as the first validation pass.
- Temporary resource guardrail: aggregate H-Group test runs are prohibited until the performance and memory work removes this restriction. This applies to both:
  - `tests/obl/obl_train/conventions/h_group/**`
- For either H-Group path, do not run a whole directory, a glob selecting all test files, a loop over every test file, or any broader command that collects those tests.
- Run at most one explicitly relevant H-Group test file, or selected test nodes from that file, per pytest process; run only one pytest process at a time. Do not broaden H-Group coverage solely because many H-Group modules changed.
- Run JAX verification only if you will run JAX-marked tests or touch code under `env/`:
  - `uv run python -c "import jax; print('JAX:', jax.__version__)"`
- Escalate to broader coverage only when:
  - shared interfaces, `env/`, shared fixtures, or test infrastructure changed
  - dependency or configuration files changed
  - many modules changed
  - targeted tests suggest wider regression
  - the user explicitly asks for full regression
- When broader non-JAX coverage is justified, use:
  - `uv run pytest tests/ -q -m "not jax" --ignore=tests/obl/obl_train/conventions/h_group`
- While the H-Group resource guardrail is active, do not run `uv run pytest tests/ -q`. The broadest permitted suite is:
  - `uv run pytest tests/ -q --ignore=tests/obl/obl_train/conventions/h_group`
- Docker-backed validation is optional:
  - use Docker commands only when Docker access is explicitly available

### Approved H-Group regressions

- Read [the approved-suite instructions](tests/obl/obl_train/conventions/h_group/approved/AGENTS.md) before working on HSM behavior, profiler output, shared replay or semantic projection, or the approved suite.
- Never add, change, delete, rename, or weaken approved expectations, their verifier, or their protection rules without explicit user authorization for that work. A failing test or a request to change implementation does not authorize changing expectations or bypassing verification.
- Run `uv run python tests/obl/obl_train/conventions/h_group/approved/verify.py` when completing implementation work. Analysis-only and documentation-only tasks do not require execution. The sequential standalone verifier is permitted; the aggregate H-Group pytest prohibition above remains in force.

## Dependencies

- If `pyproject.toml` changes, run `uv sync`.
- If the lockfile must be refreshed, run `uv lock && uv sync`.
- Do not edit `uv.lock` manually.

## Python changes

- Follow Google-style docstrings.
- Add comments for non-obvious logic.

## Changed-size check

- Run `uv run python scripts/check_changed_size.py <fixed-comparison-revision>`
  for implementation work. The command checks the complete final changed tree,
  including untracked files, against the caller-supplied commit.
- Every added, modified, or renamed final-tree file must contain at most 1,000
  physical lines. Every added or modified Python callable must contain at most
  100 physical lines. Approved game JSON is data and is exempt from line limits.

## Scope of this file

- Keep this root file limited to repo-wide rules.
- Put area-specific or long workflow guidance in nested `AGENTS.md` files or dedicated docs.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues for this repo; external PRs are not a triage surface. See `docs/agents/issue-tracker.md`.

### Triage labels

Triage uses the default mattpocock/skills label vocabulary in GitHub. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo: read root `CONTEXT.md`, root `docs/adr/`, and treat `src/obl/obl_train` as the project source root. See `docs/agents/domain.md`.

### Convention test scope

Legacy/current convention code used by the active constrained-RL PRD lives directly under:

- `src/obl/obl_train/conventions/*.py`
- `tests/obl/obl_train/conventions/test_*.py`

The canonical replay-and-solve HSM implementation lives under:

- `src/obl/obl_train/conventions/h_group/**`
- `tests/obl/obl_train/conventions/h_group/**`
