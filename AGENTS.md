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
- Temporary resource guardrail: aggregate HSM, profiler, and verifier test runs are prohibited until the performance and memory work removes this restriction. During migration this applies to all current and prospective locations:
  - `tests/obl/obl_train/conventions/h_group/**`
  - `tests/obl/obl_train/hsm_profiler/**`
  - `tests/obl/obl_train/hgroup_verifier/**`
  - `tests/rl/conventions/h_group/**`
  - `tests/rl/hsm_profiler/**`
  - `tests/rl/hgroup_verifier/**`
  - Profiler and capture test files currently under `tests/llm_hanabi/`.
- For these groups, do not run a whole directory, a glob selecting all test files, a loop over every test file, or any broader command that collects those tests.
- Run at most one explicitly relevant HSM, profiler, or verifier test file, or selected nodes from that file, per pytest process; run only one pytest process at a time. Do not broaden coverage solely because many HSM modules changed.
- Run JAX verification only if you will run JAX-marked tests or touch code under `env/`:
  - `uv run python -c "import jax; print('JAX:', jax.__version__)"`
- Escalate to broader coverage only when:
  - shared interfaces, `env/`, shared fixtures, or test infrastructure changed
  - dependency or configuration files changed
  - many modules changed
  - targeted tests suggest wider regression
  - the user explicitly asks for full regression
- When broader non-JAX coverage is justified, use:
  - `uv run pytest tests/ -q -m "not jax" --ignore=tests/obl/obl_train/conventions/h_group --ignore=tests/obl/obl_train/hsm_profiler --ignore=tests/obl/obl_train/hgroup_verifier --ignore=tests/llm_hanabi --ignore=tests/rl/conventions/h_group --ignore=tests/rl/hsm_profiler --ignore=tests/rl/hgroup_verifier`
- While the H-Group resource guardrail is active, do not run `uv run pytest tests/ -q`. The broadest permitted suite is:
  - `uv run pytest tests/ -q --ignore=tests/obl/obl_train/conventions/h_group --ignore=tests/obl/obl_train/hsm_profiler --ignore=tests/obl/obl_train/hgroup_verifier --ignore=tests/llm_hanabi --ignore=tests/rl/conventions/h_group --ignore=tests/rl/hsm_profiler --ignore=tests/rl/hgroup_verifier`
- Docker-backed validation is optional:
  - use Docker commands only when Docker access is explicitly available

### Approved H-Group regressions

The explicitly authorized RL namespace migration may relocate verifier source
and tests and update their imports and resource locators without changing
comparison or replay behavior. The final protected directories are
`src/rl/hgroup_verifier/` and `tests/rl/hgroup_verifier/`, including support and
approved games. Protections also remain on old and intermediate locations until
final isolation. Ticket 12 moves approved games directly to their final location
once without changing bytes. No capture or regeneration is permitted. Read the
[approved-game instructions](tests/rl/hgroup_verifier/approved/AGENTS.md).
Run `uv run verify-hgroup` after changes under either the old or new
`conventions/h_group/` source root.

- Never create, modify, delete, rename, or regenerate anything under `tests/obl/obl_train/conventions/h_group/approved/`.
- Never create, modify, delete, rename, or regenerate anything in src/obl/obl_train/verify_hgroup.py or src/obl/obl_train/hgroup_comparison.py.
- Never create, modify, delete, rename, or regenerate anything under `tests/rl/hgroup_verifier/approved/`.
- Never run `hsm-profiler --capture-game`. The user captures games manually.
- Never modify or bypass the protected verifier, comparator, or protections.
- After any changes to anything inside of src/obl/obl_train/conventions/h_group directory, run `uv run verify-hgroup` and report the result.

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
- Every added, modified, or renamed code file must contain at most 800 code
  lines, and every Python callable in those files at most 50 code lines.
  Blank lines, comments, and docstrings do not count. Other text files retain
  the 1,000-physical-line limit. Approved game JSON and the root generated
  `uv.lock` are exempt from file-line limits; refresh the lock only through uv.
- The two byte-preserved `ippo_maxent_neg.txt` and `ippo_maxent_pos.txt` game
  traces under `artifacts/legacy-obl/obl_train/proxy_eval/manual_games/` are
  archived data and exempt only from the file-line limit. Other archived files
  and executable content retain their existing checks.

## Scope of this file

- Keep this root file limited to repo-wide rules.
- Put area-specific or long workflow guidance in nested `AGENTS.md` files or dedicated docs.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues for this repo; external PRs are not a triage surface. See `docs/agents/issue-tracker.md`.

### Triage labels

Triage uses the default mattpocock/skills label vocabulary in GitHub. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo: read root `CONTEXT.md`, root `docs/adr/`, and treat `src/rl` as the project source root. See `docs/agents/domain.md`.

### Convention test scope

Ordinary convention code used by the active constrained-RL PRD lives directly under:

- `src/rl/conventions/*.py`
- `tests/rl/conventions/test_*.py`

The canonical replay-and-solve HSM implementation lives under:

- `src/rl/conventions/h_group/**`
- `tests/rl/conventions/h_group/**`
