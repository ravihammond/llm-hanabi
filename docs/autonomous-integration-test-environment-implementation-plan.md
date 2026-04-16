# Autonomous Integration Test Environment Implementation Plan

## Scope Of This Plan

This plan specifies exactly how to implement the environment strategy recommended by `docs/autonomous-integration-test-environment-audit.md` so that autonomous agents (Codex, Claude Code) can reliably bootstrap the correct Python environment and run real integration tests against the actual Hanabi system without human intervention.

**What this plan covers:**
- Adding PEP 621 `[project]` metadata to `pyproject.toml` alongside the existing `[tool.poetry]` section
- Generating and committing `uv.lock`
- Establishing `AGENTS.md` and `CLAUDE.md` as canonical agent instruction surfaces
- Adding a `test-local` Makefile target as the agent-safe test command
- Configuring pytest with `testpaths`, `jax` marker, and PYTHONPATH
- Adding a root `conftest.py`
- Validating the full bootstrap flow on macOS arm64

**What this plan does NOT do:**
- Modify `poetry.lock`, `Dockerfile`, or any Docker workflow
- Migrate GPU training from Poetry to UV
- Add GitHub Actions CI (deferred to Phase 5)
- Write any new application code or test code
- Change any runtime behaviour of the project

**Source files inspected to produce this plan:**
- `docs/autonomous-integration-test-environment-audit.md` (primary source)
- `pyproject.toml` — full content including all `[tool.poetry]` sections
- `poetry.lock` — package versions and wheel platform tags (jaxlib 0.4.33 cp310/cp311 only)
- `Makefile` — all targets, especially `lock`, `build`, `test`, `workflow-test`
- `Dockerfile` — base image, `POETRY_VIRTUALENVS_CREATE=false`, `poetry install`
- `.venv/pyvenv.cfg` — venv Python version and base executable
- `.gitignore` — what is and is not committed
- `tests/__init__.py` — sys.path bootstrap
- `src/obl/obl_train/conventions/h_group/*.py` — no JAX imports (Class A)
- `src/obl/obl_train/conventions/base.py` — JAX imports (Class B surface)
- `env/hanabi.py` — `import jax` at top level (Class B boundary)
- `README.md` — two-line stub

---

## Executive Summary

The repository has no functional local Python environment and no agent instructions. Every autonomous agent that reaches for Python hits either a broken `.venv` (wrong Python, no packages), a conda environment with a fatal NumPy ABI mismatch, or Linux Docker binaries from a volume-mounted container directory — none of which can import JAX on macOS. The fix is not a full migration from Poetry to UV. It is a layered approach: UV owns the local macOS venv exclusively, while Docker + Poetry continue to own GPU training unchanged.

The staged implementation runs across five active phases and one deferred phase. Phase 1 modifies `pyproject.toml` to add PEP 621 metadata (keeping `[tool.poetry]` intact) and produces the `uv.lock` that all subsequent steps depend on. Phase 2 validates the environment on a clean checkout. Phase 3 adds `AGENTS.md`, `CLAUDE.md`, and the `test-local` Makefile target — the minimum for unblocking autonomous agents. Phase 4 hardens pytest configuration and adds `conftest.py`. Phase 5 adds CI and drift-prevention tooling. Phase 6 (deferred, no concrete date) addresses full Poetry → UV migration if and when the Docker GPU surface is ready for it.

This path is correct because it solves the immediate agent-blocking problem (no local JAX environment) with zero risk to the production GPU training workflow. `jaxlib-0.4.33-cp311-cp311-macosx_11_0_arm64.whl` exists on PyPI, numpy 1.26.4 is compatible, and Homebrew Python 3.11 is already on the machine. The infrastructure cost is three new/modified files and one generated lockfile.

---

## Target End-State

### Local development (macOS arm64)
After a clean `git clone` and running `uv sync`, a developer or agent has a fully populated `.venv` at the repo root containing Python 3.11.11 (Homebrew), JAX 0.4.33, jaxlib 0.4.33, numpy 1.26.4, all transitive dependencies, and pytest. `uv run pytest tests/ -q` runs all tests including JAX-dependent ones. `import jax` succeeds. `from env.hanabi import HanabiEnv` succeeds. LSP (pyright, pylsp, neovim) points at `.venv/bin/python` and resolves all project types correctly.

### Autonomous agents (Codex, Claude Code)
Agents read `AGENTS.md` on first load. They run `uv sync` before doing any work. They use `uv run pytest` for all test execution. They never invoke bare `python`, `pytest`, or `pip`. They distinguish Class A tests (h_group, utils — no JAX, instant) from Class B tests (env-dependent — require JAX, slower) using the `jax` marker. They include structured test output in their final summaries.

### Docker / GPU training
Completely unchanged. `make build` still uses `nvcr.io/nvidia/jax:24.10-py3`. `make test` still runs `pytest ./tests/` inside Docker. `make run-detached` still launches GPU training. `poetry.lock` is still the lockfile for this surface. No Dockerfile lines change. No Makefile Docker targets change.

### Dependency management
Two lockfiles with clear, non-overlapping ownership:
- `uv.lock` — macOS arm64, Python 3.11, local dev, agents, LSP, CI (future)
- `poetry.lock` — Linux aarch64, Python 3.10, Docker, GPU training

When a dependency constraint changes in `pyproject.toml`, the engineer updates both `[project].dependencies` and `[tool.poetry.dependencies]` and regenerates both lockfiles. A `make check-deps` target (Phase 5) catches drift.

### Test command surface
Agents use exactly two commands: `uv sync` (bootstrap) and `uv run pytest tests/ -q` (validate). All other test commands (marker subsets, linting, Docker validation) are documented in `AGENTS.md` but are supplementary. The Makefile gains a `test-local` target as a single-word alias for the canonical agent test command.

### Documentation
`AGENTS.md` at repo root is the single authoritative source for all environment, bootstrap, and test instructions. `CLAUDE.md` contains only `@AGENTS.md`. `README.md` gains a one-paragraph setup pointer but is not the primary doc.

---

## Non-Goals / Deferred Work

The following are explicitly not part of Phases 1–4 of this implementation:

- **No Dockerfile changes.** The `nvcr.io/nvidia/jax:24.10-py3` base, `POETRY_VIRTUALENVS_CREATE=false`, and `poetry install` workflow are untouched.
- **No `poetry.lock` changes.** It is regenerated only if a Docker-side dependency changes, which is not part of this plan.
- **No GitHub Actions CI.** Deferred to Phase 5 after the local env is stable and verified.
- **No application code changes.** No new tests are written in this plan; test-marking (`@pytest.mark.jax`) is added to existing tests only in Phase 4.
- **No full Poetry → UV migration for Docker.** This is Phase 6 and requires separate planning, Docker rebuild validation, and GPU-training verification.
- **No conda environment cleanup.** The conda ABI mismatch is addressed by warning agents away from it in `AGENTS.md`, not by modifying the user's global conda state.
- **No Docker volume mount strategy change.** The `.local/` pollution from Docker volume mounts is addressed by documentation, not by changing the mount pattern.

---

## Current-State Constraints That Shape The Plan

**Constraint 1: jaxlib 0.4.33 has no cp312+ wheel.**
`poetry.lock` lists `jaxlib-0.4.33-cp310-*` and `jaxlib-0.4.33-cp311-*` wheels only. The `[project].requires-python` constraint must be `">=3.10,<3.12"`. The `.python-version` file must pin `3.11`. If uv picks Python 3.12+, jaxlib installation fails and the entire local env is broken.

**Constraint 2: The build-system change from poetry-core to hatchling is safe but must be explained.**
`poetry install` inside Docker reads `[tool.poetry.dependencies]` and `poetry.lock` directly, independent of `[build-system]`. The build backend is invoked only for editable installation of the project's own packages (not for installing dependencies). Switching to hatchling affects only how `src/obl`, `src/rejax`, and `src/llm_hanabi` are exposed in the venv as an editable package. Docker auto-fetches hatchling as a PEP 518 build dep; no Docker change is needed.

**Constraint 3: Two sections in pyproject.toml must stay in sync manually.**
`[project].dependencies` and `[tool.poetry.dependencies]` will express the same constraints in different syntax. If one is updated without the other, `uv.lock` and `poetry.lock` will diverge. This is the primary ongoing risk of Option D and must be addressed by both process documentation and eventually a lint check.

**Constraint 4: The `.venv` must be deleted and recreated.**
The existing `.venv` is backed by `/usr/bin/python3.10` with wrong symlinks and no packages. `uv sync` will detect the existing `.venv`, see it has the wrong Python (3.10.12 vs target 3.11), and recreate it. To avoid any ambiguity, the implementation should explicitly delete `.venv` before running `uv sync` for the first time.

**Constraint 5: Homebrew Python 3.11 is the correct base — not conda.**
`/opt/homebrew/bin/python3.11` (Python 3.11.11) is a clean Homebrew install with no project packages, no ABI mismatches, and no conda pollution. uv will discover it via `.python-version` → `3.11` and the system PATH. This is the correct Python for the local venv.

**Constraint 6: `tests/__init__.py` adds repo root to sys.path — this must be preserved.**
All test imports use the `src.obl...` namespace (e.g., `from src.obl.obl_train.conventions.h_group.action_codec import ...`). This works because `tests/__init__.py` prepends the repo root to `sys.path`. The `conftest.py` to be added in Phase 4 must preserve this behaviour, not replace it with a conflicting mechanism.

---

## Design Principles

1. **Zero risk to Docker / GPU training.** Every change in Phases 1–4 is additive to `pyproject.toml` or creates new files. Nothing in the Docker build path is modified.

2. **Explicit over implicit.** Every Python version, dependency, command, and environment assumption must be written down. Agents must not be able to misread the intended setup.

3. **`uv run` is the only safe command prefix for agents.** All test, lint, and Python invocations in `AGENTS.md` use `uv run` to guarantee the correct venv is active, regardless of what the agent's shell `$PATH` resolves to.

4. **Staged and independently verifiable.** Each phase has explicit exit criteria that can be checked before proceeding to the next phase. No phase should be left in a partial state.

5. **Lockfile integrity is a first-class concern.** The two-lockfile pattern is a known tradeoff. Process and tooling (Phase 5) must make drift visible before it becomes a "works in Docker, fails locally" bug.

6. **Agent instructions are the product, not an afterthought.** `AGENTS.md` is not a convenience; it is the primary deliverable of Phase 3. Its content must be tested by simulating an agent workflow before the phase is declared complete.

7. **Backwards compatibility in naming.** The existing `make test` target retains its Docker-backed semantics. The new target is named `make test-local` to make the distinction self-documenting.

---

## Implementation Overview

| Phase | Goal | Key files changed | Est. risk |
|---|---|---|---|
| 0 | Preparation: document invariants, identify all constraints | None | None |
| 1 | Add PEP 621 metadata to `pyproject.toml` | `pyproject.toml` | Low |
| 2 | Generate `uv.lock`, bootstrap `.venv`, verify JAX locally | `uv.lock` | Low–Medium |
| 3 | Create `AGENTS.md`, `CLAUDE.md`, add Makefile target | `AGENTS.md`, `CLAUDE.md`, `Makefile` | Low |
| 4 | Harden pytest config, add `conftest.py`, add `.python-version` | `conftest.py`, `.python-version`, `pyproject.toml` | Low |
| 5 | CI, drift protection, `make check-deps` | `.github/workflows/`, `Makefile` | Low |
| 6 | (Deferred) Full Poetry → UV migration for Docker | All | High |

Phases 1–4 must be executed in sequence. Phase 2 depends on Phase 1 output. Phase 3 can be partially executed in parallel with Phase 4 but both depend on Phase 2 completing successfully. Phase 5 can only begin after Phase 4 is stable. Phase 6 is not scheduled.

---

## Detailed Implementation Plan

### Phase 0 — Preparation and invariants

**Objective:** Establish a shared understanding of what must not change, what must be verified before starting, and what a successful final state looks like. No files are modified in this phase.

**Why this phase exists:** The most dangerous mistake in this implementation is breaking the Docker GPU training workflow. Phase 0 locks in the invariants that all subsequent changes must respect.

**Files to create/modify:** None.

**Detailed implementation tasks:**

0.1. Verify the current Docker build still works independently.  
Run `make build` and confirm the image builds without error. If the current image is already stale (the `.local/` version mismatches suggest it might be), record the current image state before any `pyproject.toml` changes. This is the baseline against which Docker regression must be tested in Phase 2.

0.2. Confirm `poetry.lock` is internally consistent.  
Run `poetry check --lock` inside Docker (or via `make lock` which triggers this check). If it fails, fix before beginning Phase 1 — a broken `poetry.lock` would make it impossible to distinguish Phase 1 regressions from pre-existing issues.

0.3. Document the pre-existing package version mismatches.  
Record that `.local/lib/python3.10/site-packages/` shows `jaxmarl-0.0.7`, `gymnax-0.0.8`, and `flashbax-0.1.3` while `poetry.lock` pins `jaxmarl==0.1.0`, `gymnax==0.0.9`, and `flashbax==0.1.0`. These discrepancies are a pre-existing issue unrelated to this plan but must not be confused with regressions introduced here.

0.4. Record the test baseline on the current broken system.  
Run `pytest tests/obl/obl_train/conventions/h_group/ -q` using the system Python (expecting success, 39 tests) and attempt `import jax` using the system Python (expecting failure). This documents the before-state.

0.5. Confirm uv is installed and at a current version.  
`which uv` → `/opt/homebrew/bin/uv`. `uv --version` → `0.10.9` or later. If uv is not installed, stop: `brew install uv` and retry.

0.6. Confirm Homebrew Python 3.11 is available.  
`/opt/homebrew/bin/python3.11 --version` must return `Python 3.11.x`. This is the Python that will back the new `.venv`. Do not use the conda Python.

**Validation steps:** No code changes, so no code validation. Confirm: `make build` succeeds (or is known-broken pre-existing); `poetry check --lock` succeeds inside Docker; `uv --version` returns a version; `/opt/homebrew/bin/python3.11` exists.

**Risks / edge cases:** Docker image may already be stale. That is pre-existing; document it, do not fix it in this phase.

**Exit criteria:** All invariants documented. Phase 1 can begin.

**Out of scope for this phase:** Any code changes; any lockfile changes; any Dockerfile changes.

---

### Phase 1 — Add PEP 621 metadata to `pyproject.toml`

**Objective:** Modify `pyproject.toml` to add the PEP 621 `[project]` table, `[dependency-groups]`, updated `[build-system]`, `[tool.hatch.build.targets.wheel]`, `[tool.uv]`, and `[tool.pytest.ini_options]` — all while keeping `[tool.poetry]` and `[tool.poetry.dependencies]` completely intact. This is the single most critical change in the entire plan.

**Why this phase exists:** `uv sync` cannot operate on a pyproject.toml that has only `[tool.poetry]` and no `[project]` table. Everything else in the plan depends on `uv sync` working.

**Files to create/modify:** `pyproject.toml` only.

**Detailed implementation tasks:**

1.1. Add `[project]` table at the top of `pyproject.toml`, before the existing `[tool.poetry]` section.

The table must contain:
- `name = "llm-hanabi"` — matches `[tool.poetry].name`
- `version = "0.1.0"` — matches `[tool.poetry].version`
- `description = "Hanabi Coordination with LLMs."` — matches `[tool.poetry].description`
- `readme = "README.md"`
- `license = {file = "LICENSE"}`
- `authors = [{name = "Ravi Hammond", email = "ravihammond@gmail.com"}]` — PEP 621 format differs from Poetry's `["Name <email>"]` format; both are correct for their respective sections
- `requires-python = ">=3.10,<3.12"` — critical upper bound; jaxlib 0.4.33 has no cp312+ wheel
- `dependencies = [...]` — full list, see mapping below

The `dependencies` list is a direct translation of `[tool.poetry.dependencies]` to PEP 621 specifier syntax. The full mapping is:

| Poetry constraint | PEP 621 specifier | Notes |
|---|---|---|
| `python = ">=3.10"` | Becomes `requires-python` | Not a dep |
| `jax = "==0.4.33"` | `"jax==0.4.33"` | Exact pin |
| `jaxlib = "==0.4.33"` | `"jaxlib==0.4.33"` | Exact pin |
| `jaxmarl = "~0.1.0"` | `"jaxmarl>=0.1.0,<0.2"` | `~` in Poetry = compatible release |
| `flax = "*"` | `"flax"` | No constraint |
| `safetensors = "*"` | `"safetensors"` | No constraint |
| `chex = "*"` | `"chex"` | No constraint |
| `brax = "==0.10.3"` | `"brax==0.10.3"` | Exact pin |
| `mujoco = "==3.1.3"` | `"mujoco==3.1.3"` | Exact pin |
| `matplotlib = "*"` | `"matplotlib"` | No constraint |
| `pillow = "*"` | `"pillow"` | No constraint |
| `scipy = "<=1.12"` | `"scipy<=1.12"` | Upper bound |
| `gymnax = "*"` | `"gymnax"` | No constraint |
| `optax = "*"` | `"optax"` | No constraint |
| `distrax = "*"` | `"distrax"` | No constraint |
| `flashbax = "==0.1.0"` | `"flashbax==0.1.0"` | Exact pin |
| `wandb = "*"` | `"wandb"` | No constraint |
| `hydra-core = ">=1.3.2"` | `"hydra-core>=1.3.2"` | Lower bound |
| `omegaconf = ">=2.3.0"` | `"omegaconf>=2.3.0"` | Lower bound |
| `pettingzoo = ">=1.24.3"` | `"pettingzoo>=1.24.3"` | Lower bound |
| `tqdm = ">=4.66.0"` | `"tqdm>=4.66.0"` | Lower bound |
| `attrs = ">=23.2,<25"` | `"attrs>=23.2,<25"` | Range |
| `boto3 = "*"` | `"boto3"` | No constraint |
| `fastapi = "*"` | `"fastapi"` | No constraint |
| `uvicorn = {extras = ["standard"], version = "*"}` | `"uvicorn[standard]"` | Extras syntax differs |

**Critical review note:** `mujoco==3.1.3` is a heavy package with platform-specific wheels. Verify that `mujoco-3.1.3-cp311-cp311-macosx_11_0_arm64.whl` exists on PyPI before committing. If it does not, this constraint must be loosened to `"mujoco"` (unpinned) for the `[project]` section while keeping the exact pin in `[tool.poetry]`. The poetry.lock will tell you what version was previously resolved; match that.

1.2. Add `[dependency-groups]` table for dev dependencies (PEP 735).

```toml
[dependency-groups]
dev = [
    "pytest>=8.3.5",
    "pygame>=2.6.1",
    "black>=25.1.0",
    "flake8>=7.2.0",
    "isort>=6.0.1",
    "pre-commit>=4.2.0",
]
```

This replaces the role of `[tool.poetry.group.dev.dependencies]` for the uv surface. The `[tool.poetry.group.dev.dependencies]` section remains unchanged.

`uv sync` by default includes all dependency groups. Agents get dev tools without extra flags.

1.3. Replace `[build-system]` with hatchling.

The current content is:
```toml
[build-system]
requires = ["poetry-core>=1.8.0"]
build-backend = "poetry.core.masonry.api"
```

Replace with:
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

Add immediately after:
```toml
[tool.hatch.build.targets.wheel]
packages = ["src/llm_hanabi", "src/rejax", "src/obl"]
```

**Compatibility analysis:**
- `poetry install` (inside Docker) reads `[tool.poetry.dependencies]` and `poetry.lock` to install all dependencies. The `[build-system]` entry is invoked only for the *editable install of the project itself* (`llm_hanabi`, `rejax`, `obl`), not for installing third-party packages. When `[build-system]` changes from poetry-core to hatchling, Docker's `poetry install` will:
  1. Install all dependencies from `poetry.lock` via pip (unchanged)
  2. Build and editable-install the local project packages using hatchling (changed)
  3. hatchling is auto-fetched as a PEP 518 build dep — no explicit Docker change needed
- Risk: If any Docker run has been tested with the assumption that `poetry-core` is the build backend and certain behaviour depends on that, this could regress. In practice, the editable install behaviour is identical (package discovery from `src/`) so regression is unlikely but must be validated (see Phase 2).

1.4. Add `[tool.uv]` section.

```toml
[tool.uv]
package = true
```

`package = true` instructs uv to build and editable-install the project itself (via the `[build-system]` backend) into the venv, in addition to installing declared dependencies. This makes `import obl`, `import llm_hanabi`, `import rejax` work inside `uv run` without needing a PYTHONPATH workaround.

1.5. Add `[tool.pytest.ini_options]` section.

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "jax: marks tests that require the JAX stack (deselect with '-m not jax')",
]
addopts = "-q"
```

Notes on each key:
- `testpaths = ["tests"]` — prevents pytest from walking `.local/`, `src/`, or any other directory that contains conftest files. This is a safety-critical setting given the Docker volume-mount pollution in `.local/lib/python3.10/site-packages/`.
- `markers = [...]` — registers the `jax` marker so `pytest -m "not jax"` works without a warning. Agents can selectively skip JAX tests if the environment is degraded.
- `addopts = "-q"` — makes bare `uv run pytest tests/` output quiet by default, matching the canonical command. Can be overridden per-invocation with `-v`.

1.6. Add a large block comment at the very top of `pyproject.toml` explaining the dual-section structure.

The comment must state:
- Which sections are read by `uv` (local dev, agents, LSP)
- Which sections are read by `poetry` (Docker, GPU training)
- That both must be kept in sync when dependencies change
- The procedure for updating both (see Phase 5)

This comment is critical for maintainability. Without it, a future engineer will not understand why both `[project]` and `[tool.poetry]` exist.

**Validation steps for Phase 1:**

1A. Validate the TOML syntax: `python3 -c "import tomllib; tomllib.load(open('pyproject.toml', 'rb'))"` (or `uv run python -c "import tomllib; ..."` once uv is usable). Must parse without error.

1B. Validate that Poetry still understands the file: inside Docker (or via `poetry check` if poetry is available locally), run `poetry check`. The output must not contain errors related to `[project]` or `[build-system]`. Poetry 2.x supports dual-mode files. If `poetry check` complains, investigate before proceeding.

1C. Verify the `[project].dependencies` list matches `[tool.poetry.dependencies]` constraint-for-constraint. This is a manual review step. Create a side-by-side comparison (do not automate — the mapping is semantically meaningful). The review must catch: any dependency present in poetry but absent from project; any version constraint that diverged; the `uvicorn[standard]` extras syntax.

1D. Do NOT run `uv sync` yet — that is Phase 2. Phase 1 ends with a valid, parseable `pyproject.toml`.

**Risks / edge cases:**

*Risk 1A: mujoco wheel unavailability.*
If `mujoco==3.1.3` has no cp311-macosx arm64 wheel on PyPI, `uv sync` will fail in Phase 2 trying to install it. Mitigation: check PyPI before committing the exact pin. If no wheel: use `"mujoco"` (no pin) in `[project]` but keep `"mujoco==3.1.3"` in `[tool.poetry]` and document the divergence in the comment.

*Risk 1B: Poetry 2.x rejects `[project]` table alongside `[tool.poetry]`.*
Poetry 2.x (used in this repo, as confirmed by `poetry.lock` header: `@generated by Poetry 2.2.1`) supports the dual-mode pattern documented in Poetry 2.x release notes. However, verify this in Docker via `poetry check` before proceeding. If Poetry complains, the fallback is to keep `[build-system]` as `poetry-core` and add `[project]` without the build-system change — uv can still read `[project]` with `poetry-core` as backend.

*Risk 1C: `jaxmarl = "~0.1.0"` resolves differently in uv.*
Poetry's `~0.1.0` means `>=0.1.0, <0.2.0`. The PEP 621 equivalent is `"jaxmarl>=0.1.0,<0.2"`. Verify these match after `uv lock` in Phase 2 — the resolved version should be `0.1.0` as in `poetry.lock`.

**Exit criteria:** `pyproject.toml` is syntactically valid TOML. `poetry check` succeeds. Manual cross-reference of `[project].dependencies` vs `[tool.poetry.dependencies]` is complete and documented.

**Out of scope for this phase:** Running `uv lock` or `uv sync`; modifying any other file; Docker changes.

---

### Phase 2 — Generate `uv.lock`, bootstrap `.venv`, verify JAX

**Objective:** Generate the `uv.lock` from Phase 1's `pyproject.toml`, bootstrap a clean `.venv` with `uv sync`, and verify that JAX imports correctly so the local environment is ready for agents.

**Why this phase exists:** The `pyproject.toml` changes in Phase 1 are hypothetical until proven by a successful `uv lock` + `uv sync` + `import jax` sequence. Phase 2 is the acceptance test for Phase 1.

**Files to create/modify:** `uv.lock` (new), `.venv/` (rebuilt, not committed), `.python-version` (new, committed).

**Detailed implementation tasks:**

2.1. Create `.python-version` containing exactly the text `3.11`.

This must be committed to git. It is not in `.gitignore`. This one-line file is read by:
- `uv` — automatically selects Homebrew Python 3.11 for `uv venv` and `uv sync`
- `pyenv` — if the developer uses pyenv
- `direnv` — if configured with a pyenv layout
- Any agent that probes the repo for Python version signals

Without this file, `uv sync` without an explicit `--python` flag may select Python 3.14 (the first Python in the system PATH) and fail on jaxlib installation.

2.2. Delete the broken `.venv`.

Run `rm -rf .venv`. This removes the virtualenv-created Python 3.10/3.9.6 hybrid with no packages. Do not attempt to reuse it. uv will create a fresh one.

2.3. Run `uv lock`.

This generates `uv.lock` by resolving all deps from `[project].dependencies` and `[dependency-groups].dev` against the constraint `requires-python = ">=3.10,<3.12"` and the Python 3.11 target.

Expected outcomes:
- `uv.lock` is created in the repo root
- Resolution succeeds for all packages
- Key resolved versions should include: `jax==0.4.33`, `jaxlib==0.4.33` (cp311-macosx_11_0_arm64 wheel), `numpy==1.26.4` (or latest 1.x compatible), `jaxmarl==0.1.0`

If `uv lock` fails:
- **"No solution found"**: Likely a dependency conflict. Common cause: mujoco wheel unavailability (see Risk 1A above). Adjust the `[project]` pin and retry.
- **"No Python found for interpreter `3.11`"**: `.python-version` not read, or Homebrew Python 3.11 not in PATH. Run `uv python install 3.11` to have uv download and manage Python 3.11, then retry.
- **"Distribution not found"**: Unusual; check PyPI availability for the failing package.

2.4. Inspect the generated `uv.lock` and cross-check key versions.

Before running `uv sync`, manually verify that `uv.lock` contains:
- `jaxlib` resolved to version `0.4.33` with the wheel filename `jaxlib-0.4.33-cp311-cp311-macosx_11_0_arm64.whl`
- `numpy` resolved to `1.26.x` (not `2.x`)
- `jaxmarl` resolved to `0.1.0`
- `gymnax` resolved to `0.0.9` (matching `poetry.lock`)
- `flashbax` resolved to `0.1.0` (matching `poetry.lock`)

If numpy resolves to 2.x, the jaxlib constraint must be enforced differently. In practice, `jax==0.4.33` declares `numpy>=1.24,<2.0` as its own dependency, which should force numpy<2.0 automatically. If it does not, add `"numpy>=1.24,<2"` explicitly to `[project].dependencies`.

2.5. Run `uv sync`.

This creates `.venv/`, installs all resolved packages into it using the Homebrew Python 3.11 binary, and editable-installs the project packages (`src/obl`, `src/rejax`, `src/llm_hanabi`) via hatchling.

Expected terminal output (abbreviated):
```
Using CPython 3.11.11 interpreter at: /opt/homebrew/bin/python3.11
Creating virtual environment at: .venv
...
Installed N packages in Xs
```

If `.venv` creation fails because an old `.venv` was not fully deleted, re-run `rm -rf .venv && uv sync`.

2.6. Verify the venv Python version.

```bash
.venv/bin/python --version
```
Must return `Python 3.11.11`. If it returns anything else, the `.python-version` was not read correctly — investigate before proceeding.

2.7. Verify numpy version is correct.

```bash
uv run python -c "import numpy; print(numpy.__version__)"
```
Must return `1.26.x`. If it returns `2.x`, stop — the ABI mismatch will follow.

2.8. Verify JAX imports without error.

```bash
uv run python -c "import jax; print('JAX:', jax.__version__)"
```
Must return `JAX: 0.4.33` with no warnings. If there is a NumPy ABI warning, the numpy version resolution failed (step 2.7).

2.9. Verify the Hanabi environment imports.

```bash
uv run python -c "from env.hanabi import HanabiEnv; print('HanabiEnv OK')"
```
This imports `jax`, `chex`, and the full Hanabi environment. Must succeed without error. This is the precise import that Codex's probe attempted and failed.

If it fails:
- `ModuleNotFoundError: No module named 'env'` — the project editable install is not working. Check that `[tool.uv] package = true` is set and that `uv sync` completed without errors. Also check that `env/` is reachable from the repo root (it is a top-level directory, not inside `src/`). The `env/` directory is not a packaged module — it is discovered via PYTHONPATH / sys.path (see constraint 6 above). The `conftest.py` or `tests/__init__.py` approach is what makes it importable; verify this.
- **Alternative**: The `env/` module is accessible because `tests/__init__.py` adds the repo root to `sys.path`. Running via `uv run python` in the repo root should make `env/` importable without `sys.path` manipulation. If not, add `PYTHONPATH=.` to the uv run invocation: `PYTHONPATH=. uv run python -c "..."`. If that is required, it must be documented in `AGENTS.md`.

2.10. Run the existing Class A tests.

```bash
uv run pytest tests/obl/obl_train/conventions/h_group/ -q
```
Must return `39 passed in 0.13s` (same as before). Any regression here means Phase 1's editable install broke something — investigate immediately.

2.11. Commit `uv.lock` and `.python-version`.

Both files must be committed to git. They are the reproducibility guarantee for the local environment.
- `uv.lock` is managed by uv and must not be manually edited.
- `.python-version` is a one-line file managed by humans.
- Neither is in `.gitignore`.

**Validation steps for Phase 2:**

2A. `.venv/bin/python --version` → `Python 3.11.11`
2B. `uv run python -c "import numpy; print(numpy.__version__)"` → `1.26.x`
2C. `uv run python -c "import jax; print(jax.__version__)"` → `0.4.33`
2D. `uv run python -c "import jaxlib; print(jaxlib.__version__)"` → `0.4.33`
2E. `PYTHONPATH=. uv run python -c "from env.hanabi import HanabiEnv; print('OK')"` → `OK`
2F. `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` → `39 passed`
2G. `uv.lock` and `.python-version` committed to git

**Docker regression check (critical):**
After Phase 2, run `make build` inside Docker to confirm the build-system change (poetry-core → hatchling) did not break the Docker build. If `poetry install` fails inside Docker after Phase 1's build-system change, the fallback is to revert `[build-system]` to poetry-core and instead configure `[tool.hatch.build]` as a separate tool section without touching the build backend. This fallback is available because uv can install editable packages using the declared build backend independently of what poetry uses.

**Risks / edge cases:**

*Risk 2A: mujoco or brax wheel missing for cp311-macosx.*
These are large packages with native extensions. If either lacks a macOS arm64 wheel for Python 3.11, `uv sync` will attempt to build from source — which will fail unless Xcode tools and the relevant C headers are available. Check PyPI before Phase 1 commit. If a wheel is missing, exclude the package from `[project].dependencies` for now (document the exclusion), then investigate whether a local source build is feasible or whether the package must be Docker-only.

*Risk 2B: `env/` module not importable via `uv run python` without PYTHONPATH.*
The `env/` directory at the repo root is not installed as a package — it is accessed via sys.path manipulation in `tests/__init__.py`. When running outside pytest, `PYTHONPATH=.` must be set. This is acceptable for tests (pytest loads `tests/__init__.py`) but inconvenient for standalone scripts. Phase 4 adds a root `conftest.py` that ensures sys.path is correct for all pytest runs. For standalone probe scripts, `PYTHONPATH=.` must be documented.

*Risk 2C: uv resolves a different numpy version than expected.*
If numpy resolves to something other than `1.26.4`, verify it is still <2.0. The constraint comes from jax's own metadata. If uv resolves 1.26.5+ or 1.27.x, that is fine as long as it is <2.0.

**Exit criteria:**
- All validation steps 2A–2G pass
- `make build` inside Docker succeeds with the new `pyproject.toml` (hatchling build-system)
- `uv.lock` and `.python-version` committed

**Out of scope for this phase:** Writing `AGENTS.md` or `CLAUDE.md`; modifying the Makefile; marking tests; adding conftest.py.

---

### Phase 3 — Agent instructions and command surface

**Objective:** Create `AGENTS.md`, `CLAUDE.md`, and the `test-local` Makefile target. After this phase, an autonomous agent can follow written instructions to bootstrap the environment and run tests correctly, without human guidance.

**Why this phase exists:** A working local environment (Phase 2) is necessary but not sufficient for autonomous agents. Without `AGENTS.md`, Codex and Claude Code still guess commands, default to conda Python, and fail. `AGENTS.md` is what transforms the Phase 2 environment into an agent-operable environment.

**Files to create/modify:** `AGENTS.md` (new), `CLAUDE.md` (new), `Makefile` (add `test-local` target).

**Detailed implementation tasks:**

3.1. Create `AGENTS.md` at the repo root.

The file must be complete, self-contained, and terse enough to read in seconds but precise enough to leave no decisions to the agent. The implementation agent should use the wording from the audit's AGENTS.md Recommendation section as the near-final content, with the following additions and refinements:

**Section: Environment Setup** must include:
- The command `uv sync` as the single bootstrap command
- The explicit statement: "Do NOT use the bare `python`, `python3`, or `pytest` commands. Always use `uv run python` and `uv run pytest`."
- The explicit statement: "Do NOT use packages from `.local/lib/python3.10/`. These are Linux Docker container artifacts visible via volume mount and cannot run on macOS."
- The explicit statement: "Do NOT use the conda Python at `/opt/homebrew/Caskroom/miniconda/base/bin/python`. It has a NumPy ABI mismatch that breaks JAX."
- If `uv` is not installed: `brew install uv`

**Section: Verifying the environment** must include:
```bash
uv run python -c "import jax; print('JAX:', jax.__version__)"
# Expected: JAX: 0.4.33
```
This is the canonical environment health check. Agents should run it before any JAX-dependent work and include its output in their final summary.

**Section: Running Tests** must include:
- `uv run pytest tests/ -q` — all tests (canonical)
- `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` — h_group only (fast, no JAX)
- `uv run pytest tests/ -q -m "not jax"` — safe fallback if JAX verification fails
- `make test-local` — alias for the canonical all-tests command
- Each command annotated with: what it runs, whether it requires JAX, typical runtime

**Section: Class A vs Class B tests** must clearly state:
- "Class A tests (h_group conventions, utils) do not import JAX. They run in under 1 second."
- "Class B tests (any test importing from `env/`) require JAX and are marked `@pytest.mark.jax`."
- "After `uv sync`, both classes work with `uv run pytest`."

**Section: When Docker is required** must clearly state that `make test`, `make run-detached`, and all pipeline targets require Docker, and that agents must not attempt these commands. If a task requires Docker-backed validation, the agent should note this limitation in its summary.

**Section: Before making changes** must state:
1. Run `uv sync` (idempotent, safe to run always)
2. Run `uv run pytest tests/ -q` and record baseline pass count
3. Make changes
4. Run `uv run pytest tests/ -q` again
5. Report: exact command, pass count, whether it changed

**Section: After running tests** must specify exactly what agents should include in their summaries:
- Exact command run
- Full test count (passed / failed / skipped)
- Full failure output if any failures (not truncated)
- JAX availability status: `uv run python -c "import jax; print(jax.__version__)"` output
- Whether result changed from baseline

**Section: Dependency updates** must state:
- "If `pyproject.toml` dependencies change, run `uv sync` to refresh the venv."
- "If `uv.lock` is stale, run `uv lock` then `uv sync`."
- "Do NOT manually edit `uv.lock`."
- "Updating dependencies requires updating both `[project]` and `[tool.poetry]` sections — see the comment at the top of `pyproject.toml`."

3.2. Create `CLAUDE.md` at the repo root.

Content is exactly:
```
@AGENTS.md
```

One line. No trailing content. Claude Code reads this file and loads the referenced `AGENTS.md`. This is the canonical mechanism for directing Claude Code to agent instructions.

3.3. Add `test-local` target to `Makefile`.

Add the following target immediately after the existing `test` target:

```makefile
test-local:
	uv run pytest tests/ -q
```

Notes on placement and naming:
- The target must be named `test-local` (not `test-uv`, `test-dev`, or `local-test`) to make the local/Docker distinction self-documenting.
- It must be added to the `.PHONY` declaration on the same line as other phony targets.
- A brief comment above it: `# Local test target — no Docker required; use this for development and agent workflows`.
- The target does not accept GPU arguments (unlike `make run-detached`); it is intentionally simple.

Optionally, add a `lint` target as well:
```makefile
lint:
	uv run flake8 src/ tests/
	uv run black --check src/ tests/
	uv run isort --check src/ tests/
```

This gives agents and developers a single-word command for lint, consistent with the `AGENTS.md` instructions.

**Validation steps for Phase 3:**

3A. `AGENTS.md` exists at repo root. Read it: every command is prefixed with `uv run`. No bare `python` or `pytest` appears in any command example.

3B. `CLAUDE.md` exists at repo root with exactly `@AGENTS.md` as content.

3C. `make test-local` runs and passes. Output is identical to `uv run pytest tests/ -q`.

3D. **Simulate an agent workflow** (critical validation step):
- Open a fresh terminal session (or clear PATH to ensure conda is first)
- Do NOT activate any venv
- Run `cat AGENTS.md` to simulate what an agent would read
- Run exactly the commands as written in `AGENTS.md`: `uv sync`, then `uv run pytest tests/ -q`
- Confirm no error, no conda interference, correct output
- This simulation proves the instructions work for an agent that cannot interact

**Risks / edge cases:**

*Risk 3A: Agent ignores `AGENTS.md` and uses conda anyway.*
Some agent invocations may not read `AGENTS.md` before executing commands. The Makefile `test-local` target helps here because it does not require the agent to know about `uv run` — it just uses `make test-local`. However, `AGENTS.md` must still be the primary instruction surface. Future improvement: add `AGENTS.md` to the project's CI check (Phase 5).

*Risk 3B: `AGENTS.md` becomes stale.*
If commands change and `AGENTS.md` is not updated, agents will follow wrong instructions. Mitigation: keep `AGENTS.md` minimal (high-level commands only) and lean on `make test-local` as a stable alias rather than listing raw pytest commands that might change.

*Risk 3C: `make test-local` target name conflicts.*
The name `test-local` does not currently exist in the Makefile. Verify before adding. The `.PHONY` declaration must be updated.

**Exit criteria:**
- `AGENTS.md` and `CLAUDE.md` exist at repo root
- `make test-local` passes
- Agent simulation (step 3D) succeeds without any manual intervention

**Out of scope for this phase:** Marking tests with `@pytest.mark.jax`; adding conftest.py; CI.

---

### Phase 4 — Pytest hardening, conftest.py, and test-class documentation

**Objective:** Complete the pytest configuration by adding a root `conftest.py` that standardizes sys.path setup, annotating any JAX-dependent tests with `@pytest.mark.jax`, and confirming that pytest discovers exactly `tests/` and nothing else.

**Why this phase exists:** Phase 1 added `testpaths = ["tests"]` and the `jax` marker declaration, but the infrastructure to use these correctly requires a root conftest and explicit test annotations. Without these, the marker is declared but unused, and the sys.path bootstrap is inconsistent.

**Files to create/modify:** `conftest.py` (new at repo root), any test files containing JAX imports (add `@pytest.mark.jax`).

**Detailed implementation tasks:**

4.1. Create `conftest.py` at the repo root.

```python
# conftest.py
"""
Root pytest configuration. Adds the repository root to sys.path so that
both `src.*` package imports and bare `env.*` imports work correctly.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

**Critical notes:**
- This does exactly what `tests/__init__.py` currently does, but at a higher level. Pytest loads `conftest.py` before any test file or `__init__.py`. Having the bootstrap in `conftest.py` means it applies even if a test is run in isolation via `-k` or by file path.
- Do NOT remove `tests/__init__.py` or its sys.path manipulation. Keep both for safety. The `tests/__init__.py` mechanism predates conftest and removing it could break test collection in ways that are hard to trace.
- Verify after adding: `uv run pytest tests/obl/obl_train/conventions/h_group/test_action_codec.py -q` still passes (testing that conftest doesn't conflict with the existing bootstrap).
- Verify that `from env.hanabi import HanabiEnv` works inside a test file after conftest runs — this is the prerequisite for Phase B (JAX) tests.

4.2. Identify all existing tests that would qualify as `@pytest.mark.jax`.

As of the current repo state, no test in `tests/` imports from `env/`. The h_group tests import from `src/obl/obl_train/conventions/h_group/` (pure Python, no JAX). The utils tests import from `utils/` (pure Python, no JAX). There are currently **zero** tests to mark.

This is important: do not add `@pytest.mark.jax` to any existing tests unless they actually import JAX or from `env/`. The marker should be applied prospectively as new JAX-dependent tests are written.

Document this in a comment in `conftest.py`:
```python
# Tests that import from env/ (which imports jax) must be marked:
#   @pytest.mark.jax
# This allows agents to deselect JAX tests with: pytest -m "not jax"
```

4.3. Verify pytest discovery scope.

Run:
```bash
uv run pytest --collect-only 2>&1 | head -50
```

Confirm:
- All collected tests are under `tests/`
- No conftest from `.local/lib/python3.10/site-packages/` is loaded
- No tests from `src/` or `env/` are collected (those are source, not tests)

If any `.local/` conftest is still loaded despite `testpaths = ["tests"]`, investigate whether the conftest is in a location that pytest searches globally (e.g., rootdir-level conftest). The fix may require adding `norecursedirs` to `[tool.pytest.ini_options]`:
```toml
norecursedirs = [".local", ".venv", "dist", "build", "*.egg-info"]
```

4.4. Verify marker usage works correctly.

```bash
uv run pytest tests/ -q -m "jax"
```
Must report `no tests ran` (since no test is currently marked `jax`).

```bash
uv run pytest tests/ -q -m "not jax"
```
Must report `39 passed` (all current tests, since none are marked `jax`).

This proves the marker infrastructure works and agents can safely use `pytest -m "not jax"` as a fallback.

4.5. Update `AGENTS.md` with the canonical test-class explanation.

Add or update the Class A / Class B section to reference the `@pytest.mark.jax` marker explicitly:
```
Class B tests are marked @pytest.mark.jax. When a new test imports from env/
or uses HanabiEnv, it must be marked @pytest.mark.jax to allow selective skipping.
```

**Validation steps for Phase 4:**

4A. `uv run pytest --collect-only` shows only tests under `tests/`
4B. `uv run pytest tests/ -q` → same pass count as Phase 3 (no regressions)
4C. `uv run pytest tests/ -q -m "jax"` → `no tests ran`
4D. `uv run pytest tests/ -q -m "not jax"` → all tests pass
4E. Import test: `PYTHONPATH=. uv run python -c "from env.hanabi import HanabiEnv; print('OK')"` → `OK`

**Risks / edge cases:**

*Risk 4A: conftest.py conflicts with tests/__init__.py.*
Both add the repo root to sys.path. In Python, `sys.path.insert(0, ROOT)` is idempotent if ROOT is already present (the if-guard in both files prevents duplicate insertion). The risk is low, but test carefully after adding conftest.

*Risk 4B: `norecursedirs` needed for `.local/`.*
If `testpaths = ["tests"]` alone is not sufficient to prevent `.local/` conftest loading (which would be unusual but possible depending on pytest version), add explicit `norecursedirs`. Test before deciding.

**Exit criteria:**
- Root `conftest.py` exists
- `pytest --collect-only` shows only `tests/` content
- Markers work as expected
- All tests pass (no regression from Phase 3)

**Out of scope for this phase:** Writing new JAX tests; CI; Docker changes.

---

### Phase 5 — CI, drift protection, and hardening (deferred but planned)

**Objective:** Add automated protection against the two main post-implementation failure modes: lockfile drift and test regressions. This phase is deferred until Phases 1–4 have been stable for a period (at minimum, after `uv.lock` has been used in at least one dependency update cycle).

**Why this phase exists:** Option D's two-lockfile structure requires a process to prevent drift. Without automation, `[project].dependencies` and `[tool.poetry.dependencies]` will diverge silently when one section is updated without the other.

**Files to create/modify:** `.github/workflows/ci.yml` (new), `Makefile` (add `check-deps` target), possibly a small Python script for dep comparison.

**Detailed implementation tasks:**

5.1. Add GitHub Actions CI workflow.

The workflow must:
- Trigger on: push to any branch, pull_request to main
- Jobs: `test` (runs uv sync + uv run pytest) on ubuntu-latest or macos-latest
- Steps:
  1. `actions/checkout@v4`
  2. `astral-sh/setup-uv@v4` (or `pip install uv`)
  3. `uv sync`
  4. `uv run pytest tests/ -q`
- Must NOT require Docker or GPU
- Must NOT include GPU training steps

5.2. Add `make check-deps` target.

This target should verify that `[project].dependencies` and `[tool.poetry.dependencies]` declare constraints for the same set of packages. It does not need to verify exact version strings (those legitimately differ in syntax) but should detect missing packages.

Implementation approach: a small Python script (`scripts/check_deps_sync.py`) that:
- Reads `pyproject.toml` using `tomllib`
- Extracts package names from both `[project].dependencies` and `[tool.poetry.dependencies]`
- Reports packages present in one section but absent in the other
- Exits non-zero if any mismatch is found

5.3. Add `make update-deps` target documenting the two-lockfile update procedure.

```makefile
update-deps:
	@echo "Updating uv.lock..."
	uv lock
	@echo "To update poetry.lock, run: make lock"
	@echo "Remember to update BOTH [project] and [tool.poetry] sections in pyproject.toml."
```

5.4. Consider pre-commit hook for dep sync.

If the team uses pre-commit (it is in the dev dependencies), add a hook that runs `make check-deps` before each commit. This prevents lockfile drift at the source.

**Exit criteria (Phase 5, when eventually implemented):**
- CI runs on push and passes
- `make check-deps` catches a deliberately introduced mismatch (test this)
- Process for dep updates is documented and automated

---

### Phase 6 — Full Poetry → UV migration (deferred, no schedule)

**Objective:** Eventually migrate the Docker GPU training workflow from Poetry + Docker to a UV-based setup that also works inside the `nvcr.io/nvidia/jax:24.10-py3` image.

**Why this phase exists:** Option D is a bridge, not a permanent state. Having two lockfiles is a maintenance cost. The end goal is a single `uv.lock` that works everywhere.

**When to consider Phase 6:**
- After `uv.lock` has been in production use for several months without drift issues
- After GitHub Actions CI runs on every push and passes reliably
- After a GPU training run has been validated with `uv sync` inside Docker on a test branch
- When the team has bandwidth for a potentially week-long validation period

**Key risks that require investigation before Phase 6:**
- The `nvcr.io/nvidia/jax:24.10-py3` image has a specific JAX installation. `uv sync` running inside this image must not downgrade or conflict with it. This requires adding `uv pip install --no-deps` handling or using uv's `constraint` mechanism.
- `poetry install` resolves against an already-installed JAX. uv does not have the same "install on top" semantic. The Docker build must be redesigned.
- `POETRY_VIRTUALENVS_CREATE=false` means packages are installed system-wide inside Docker. uv's equivalent is `uv pip install --system` — this must be validated.

**Out of scope for Phases 1–5. Do not begin Phase 6 until Phase 5 is stable.**

---

## File-By-File Change Plan

### `pyproject.toml`
**Why it changes:** To enable `uv sync` by adding a PEP 621 `[project]` table.
**What changes:**
- Add `[project]` table with name, version, description, readme, license, authors, requires-python, dependencies
- Add `[dependency-groups]` with dev group
- Replace `[build-system]` from poetry-core to hatchling
- Add `[tool.hatch.build.targets.wheel]`
- Add `[tool.uv]`
- Add `[tool.pytest.ini_options]`
- Add top-of-file comment explaining dual-section structure
- Keep `[tool.poetry]`, `[tool.poetry.dependencies]`, `[tool.poetry.group.dev.dependencies]` unchanged
**Major caveats:**
- `[tool.poetry]` and `[project]` must declare the same packages with equivalent constraints
- `requires-python = ">=3.10,<3.12"` is non-negotiable (jaxlib wheel constraint)
- The mujoco pin must be verified against PyPI arm64 wheel availability
- Poetry 2.x compatibility with dual-mode must be verified via `poetry check`
**Validation requirements:**
- `python3 -c "import tomllib; tomllib.load(open('pyproject.toml','rb'))"` → no error
- `poetry check` (inside Docker) → no error
- `uv lock` → resolves without error
- `uv sync` → installs without error

---

### `.python-version`
**Why it changes:** New file. Signals the correct Python version to uv, pyenv, and agents.
**What changes:** File created with content `3.11` (exactly, no trailing whitespace).
**Major caveats:** Must not be in `.gitignore` (it isn't). Must be committed.
**Validation requirements:** `uv venv --python $(cat .python-version) .venv-test` creates a 3.11 venv; then clean up with `rm -rf .venv-test`.

---

### `uv.lock`
**Why it changes:** New file. Generated by `uv lock`. The reproducibility guarantee for the local environment.
**What changes:** File generated by `uv lock`. Must be committed. Must not be manually edited.
**Major caveats:** Contains hashes for all resolved packages. If `pyproject.toml` deps change, must be regenerated with `uv lock`. Completely separate from `poetry.lock`.
**Validation requirements:** `uv sync --frozen` (uses existing `uv.lock` without re-resolving) must succeed after `uv.lock` is committed. This is the command agents should use to verify reproducibility.

---

### `AGENTS.md`
**Why it changes:** New file. The primary instruction surface for autonomous agents.
**What changes:** Created with full content as specified in the audit and Phase 3 tasks.
**Major caveats:** Every command must use `uv run` prefix. The file must be kept short enough to read in under 60 seconds. No command in the file should require Docker.
**Validation requirements:** Simulate an agent workflow from a fresh terminal following only the instructions in `AGENTS.md`. All commands must succeed. No human interpretation should be needed.

---

### `CLAUDE.md`
**Why it changes:** New file. Directs Claude Code to `AGENTS.md`.
**What changes:** Created with content `@AGENTS.md` (one line).
**Major caveats:** Must be exactly this content. No prose, no additional commands, no project description.
**Validation requirements:** Claude Code reads the file and loads `AGENTS.md` instructions (observable from Claude Code's behaviour in the next agent session).

---

### `Makefile`
**Why it changes:** Needs a `test-local` target as the agent-safe local test command.
**What changes:**
- Add `test-local` to `.PHONY` declaration
- Add `test-local` target: `uv run pytest tests/ -q`
- Optionally add `lint` target: `uv run flake8 src/ tests/ && uv run black --check src/ tests/`
- Keep ALL existing targets unchanged
**Major caveats:** The existing `test` target must not change (it is Docker-backed and tested in CI-equivalent contexts). `test-local` is additive only.
**Validation requirements:** `make test-local` passes. `make test` still invokes Docker (no regression in Docker test path).

---

### `conftest.py` (repo root)
**Why it changes:** New file. Standardizes sys.path bootstrap for all pytest runs.
**What changes:** Created with 6-line root conftest adding repo root to sys.path.
**Major caveats:** Must not conflict with `tests/__init__.py`. Both can coexist. Must not be placed inside `tests/` (root placement means it applies before any test module).
**Validation requirements:**
- `uv run pytest --collect-only` shows only tests from `tests/`
- `uv run pytest tests/ -q` passes (no regression)
- `from env.hanabi import HanabiEnv` works inside a test function (validates sys.path)

---

### `README.md`
**Why it changes:** Currently a two-line stub. Should point to `AGENTS.md` for setup.
**What changes:** Add a "Setup" section (3–5 lines) pointing to `AGENTS.md`.
**Major caveats:** The README is not the primary doc. It should not duplicate `AGENTS.md` content.
**Validation requirements:** A new contributor can find the setup instructions by reading the README.

---

## Canonical Command Surface

The following is the final desired command interface, annotated by audience:

| Command | Audience | Requires Docker | Requires JAX | Notes |
|---|---|---|---|---|
| `uv sync` | Agents, devs (mandatory first step) | No | No | Idempotent bootstrap |
| `uv run pytest tests/ -q` | Agents, devs (canonical test) | No | Yes (via uv) | All tests |
| `make test-local` | Agents, devs (alias) | No | Yes (via uv) | Same as above |
| `uv run pytest tests/ -q -m "not jax"` | Agents (safe fallback) | No | No | Skip JAX tests |
| `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` | Devs, agents (fast) | No | No | h_group only |
| `uv run python -c "import jax; print(jax.__version__)"` | Agents (JAX health check) | No | Yes | Must return 0.4.33 |
| `uv run flake8 src/ tests/` | Agents, devs | No | No | Lint |
| `uv run black --check src/ tests/` | Agents, devs | No | No | Format check |
| `make lint` | Devs (shortcut) | No | No | If lint target added |
| `make test` | Docker validation | **Yes** | Yes | Full Docker test |
| `make build` | Docker build | **Yes** | No | Build image |
| `make run-detached` | GPU training | **Yes** | GPU | Training runs |
| `uv lock` | Devs (dep update) | No | No | Update uv.lock |
| `make lock` | Devs (dep update) | Yes | No | Update poetry.lock |

**Commands that MUST NOT appear in `AGENTS.md` without a `uv run` prefix:**
- `python`, `python3`, `pytest` — unsafe, picks conda Python
- `pip install` — operates on wrong env
- `make test` — requires Docker, unavailable to agents

---

## Testing And Validation Strategy

### Environment bootstrap validation
The environment bootstrap must be tested on a clean checkout to simulate an agent's first run:
1. Clone the repo to a fresh directory (or use `git clean -xdf` on existing)
2. From the fresh directory, run only `uv sync`
3. Verify `.venv` exists and contains Python 3.11
4. Run `uv run python -c "import jax; print(jax.__version__)"` → `0.4.33`
5. Run `uv run pytest tests/ -q` → all pass

This test must be performed on the developer's machine and documented in `AGENTS.md` completion notes.

### JAX compatibility validation
After `uv sync`:
```bash
uv run python -c "
import jax
import jax.numpy as jnp
import numpy as np
import chex
print('JAX:', jax.__version__)
print('numpy:', np.__version__)
print('platform:', jax.default_backend())
x = jnp.ones((3,))
print('jnp.ones OK:', x)
"
```
All lines must succeed. `numpy` must be `1.26.x`. `platform` will be `cpu` on macOS (no GPU) — this is correct.

### Hanabi environment validation
```bash
PYTHONPATH=. uv run python -c "
import jax
from env.hanabi import HanabiEnv
env = HanabiEnv(num_players=2)
print('HanabiEnv created OK, num_actions:', env.num_actions)
"
```
Must succeed without error. `num_actions` should be 11 for a 2-player game (the canonical 2-player action count per `env/hanabi.py`).

### Agent simulation validation
Before declaring Phase 3 complete, perform this full simulation:
1. Open a new terminal (fresh session)
2. `cd /path/to/llm-hanabi`
3. `cat AGENTS.md` (read instructions as an agent would)
4. `uv sync` (bootstrap)
5. `uv run python -c "import jax; print('JAX:', jax.__version__)"` (health check)
6. `uv run pytest tests/ -q` (full test)
7. `make test-local` (alias test)

All steps must succeed following the instructions in `AGENTS.md`. If any step requires judgment not specified in `AGENTS.md`, update the file before declaring Phase 3 done.

### Docker regression validation (Phase 1–2 boundary)
After Phase 1 (build-system change from poetry-core to hatchling), run the Docker build:
```bash
make build
```
The image must build without error. Then run:
```bash
make test
```
All Docker tests must pass. Any failure here means the hatchling build-system change broke Docker and must be reverted or the editable install must be restructured.

---

## Risk Register

### ENV-PLAN-RISK-001 — mujoco/brax wheel missing for Python 3.11 macOS arm64
- **Severity:** High
- **Affected areas:** Phase 2, `uv sync`, local JAX environment
- **Description:** `mujoco==3.1.3` and `brax==0.10.3` are heavy packages with native extensions. If either lacks a `cp311-cp311-macosx_11_0_arm64` wheel on PyPI, `uv sync` will attempt a source build, likely failing.
- **Why this risk exists:** These packages are pinned to exact versions in `[tool.poetry]` because they are validated against the Docker base image. The macOS arm64 wheel availability for those exact versions has not been verified.
- **Mitigation:** Before committing Phase 1's `pyproject.toml`, run `pip index versions mujoco` and `pip index versions brax` to confirm wheel availability, or attempt `pip install mujoco==3.1.3 brax==0.10.3 --dry-run` on a Python 3.11 environment. If wheels are missing: (a) loosen the pin in `[project]` only (keeping the exact pin in `[tool.poetry]`) and document the divergence; (b) accept source build if it succeeds; (c) exclude the package from `[project]` deps and document that it is Docker-only — this is acceptable because mujoco/brax are training infrastructure, not testing infrastructure.
- **Validation:** `uv lock` succeeds; `uv sync` completes without attempting a source build for mujoco or brax.
- **Residual risk:** Low, if the wheel is available. Medium if source build is required (introduces Xcode build toolchain dependency).

---

### ENV-PLAN-RISK-002 — Poetry 2.x rejects dual-mode pyproject.toml
- **Severity:** Medium
- **Affected areas:** Phase 1, Docker build, `poetry install`
- **Description:** Poetry 2.x added support for PEP 621 `[project]` tables alongside `[tool.poetry]`. However, the exact behaviour depends on the Poetry 2.x minor version. If the Docker image installs a Poetry version that does not support dual-mode, `poetry check` or `poetry install` may fail.
- **Why this risk exists:** The Docker build does `pip install poetry` without pinning a version. The Poetry version inside Docker is indeterminate at phase-execution time.
- **Mitigation:** Test by running `poetry check` inside the Docker image on the modified `pyproject.toml` before finalizing Phase 1. If Poetry rejects the `[project]` table, revert `[build-system]` to `poetry-core` (keeping the `[project]` table, just changing the backend). Poetry 2.x uses `[tool.poetry]` for its own metadata regardless of `[build-system]`.
- **Validation:** `make build` succeeds; `poetry check` inside container returns no errors.
- **Residual risk:** Low — Poetry 2.x explicitly supports this pattern per its documentation. But must be verified.

---

### ENV-PLAN-RISK-003 — numpy resolves to 2.x in uv, breaking JAX ABI
- **Severity:** Critical
- **Affected areas:** Phase 2, `uv sync`, JAX imports
- **Description:** `jax==0.4.33` requires `numpy>=1.24,<2.0`. If uv's resolver picks a numpy version >=2.0 (e.g., 2.3.4 as in the conda env), `import jax` will fail with the same ABI mismatch that blocked Codex.
- **Why this risk exists:** uv's resolver is more aggressive than pip's about picking the latest version. If the `jax==0.4.33` dependency metadata is outdated or if uv doesn't respect all transitive dep constraints, numpy 2.x could slip through.
- **Mitigation:** Verify in `uv.lock` that numpy resolves to `1.26.x`. If not, add explicit `"numpy>=1.24,<2"` to `[project].dependencies`. This is safe because jax already requires this range — it is not an additional restriction.
- **Validation:** `uv run python -c "import numpy; print(numpy.__version__)"` → `1.26.x`.
- **Residual risk:** None if explicit numpy constraint is added as a safety net.

---

### ENV-PLAN-RISK-004 — Python version selection error (3.12+ picked by uv)
- **Severity:** High
- **Affected areas:** Phase 2, `.python-version`, `uv venv`
- **Description:** Without `.python-version`, uv may select Python 3.14.3 (the first system Python in PATH on this machine) for the venv, making jaxlib installation impossible.
- **Why this risk exists:** The machine has Python 3.14.3 (Homebrew) as the first available version. uv defaults to the system's highest available Python if no pin is provided.
- **Mitigation:** Create `.python-version` with content `3.11` before running `uv sync`. This is Phase 2 task 2.1 and must happen before any `uv sync` invocation.
- **Validation:** After `.python-version` exists: `uv venv .venv-test --seed && .venv-test/bin/python --version` → `Python 3.11.x`. Clean up: `rm -rf .venv-test`.
- **Residual risk:** None if `.python-version` is created and committed before Phase 2 proceeds.

---

### ENV-PLAN-RISK-005 — hatchling build-system breaks Docker editable install
- **Severity:** Medium
- **Affected areas:** Phase 1, `make build`, Docker `poetry install`
- **Description:** Changing `[build-system]` from `poetry-core` to `hatchling` changes how `poetry install` performs the editable install of the local project (`src/obl`, `src/rejax`, `src/llm_hanabi`). If hatchling is not correctly auto-fetched inside Docker, or if its package discovery differs from poetry-core's, the Docker editable install may fail.
- **Why this risk exists:** Docker's `poetry install` auto-fetches build deps via PEP 518. hatchling is a small, widely-available package, but the network fetch adds a step that previously did not exist in the Docker build.
- **Mitigation:** Validate `make build` after Phase 1 as part of Phase 2 Docker regression check. If hatchling fails, fallback: keep `[build-system]` as `poetry-core`, add `[tool.hatch.build]` as a separate config section, and configure uv to use `hatchling` only for local installs via `[tool.uv]` settings.
- **Validation:** `make build` succeeds; Docker image contains correct editable installs of all three project packages.
- **Residual risk:** Low — hatchling is a standard tool with broad adoption.

---

### ENV-PLAN-RISK-006 — Two-lockfile drift causes environment divergence
- **Severity:** High (long-term)
- **Affected areas:** Ongoing, all phases post-Phase 2
- **Description:** `poetry.lock` and `uv.lock` will diverge silently if a developer updates one without the other. The most likely failure: a dep is updated in `[tool.poetry.dependencies]` and `poetry.lock` is regenerated, but `[project].dependencies` and `uv.lock` are not updated. Agents then run with the old version while Docker runs with the new version.
- **Why this risk exists:** Option D requires manual synchronization of two sections. There is no automated enforcement until Phase 5.
- **Mitigation (immediate):** Document the two-lockfile update procedure in the top-of-file comment in `pyproject.toml` and in `AGENTS.md`. Mitigation (Phase 5): add `make check-deps` script and pre-commit hook.
- **Validation:** Deliberately introduce a mismatch (add a package to `[project]` but not `[tool.poetry]`) and confirm `make check-deps` catches it (Phase 5 validation only).
- **Residual risk:** Medium until Phase 5. Low after Phase 5.

---

### ENV-PLAN-RISK-007 — `env/` module not importable via `uv run python` (PYTHONPATH issue)
- **Severity:** Medium
- **Affected areas:** Phase 2, JAX integration tests, Class B test execution
- **Description:** `env/` is a directory at the repo root that is not installed as a package. It is importable in tests because `tests/__init__.py` and `conftest.py` add the repo root to `sys.path`. However, standalone `uv run python -c "from env.hanabi import ..."` invocations outside pytest may fail with `ModuleNotFoundError: No module named 'env'`.
- **Why this risk exists:** uv's venv does not include the repo root in `sys.path` by default (unlike pytest which loads conftest). The project's editable install covers `src/` packages but not top-level directories like `env/`.
- **Mitigation:** For standalone validation: prefix with `PYTHONPATH=.`. For pytest runs: conftest.py handles it. Document `PYTHONPATH=.` in `AGENTS.md` for any standalone Python probes. Consider whether `env/` should be moved into `src/` or made into a proper package (deferred to future refactoring, not part of this plan).
- **Validation:** `PYTHONPATH=. uv run python -c "from env.hanabi import HanabiEnv; print('OK')"` succeeds.
- **Residual risk:** Low — documented workaround with explicit `PYTHONPATH=.`.

---

### ENV-PLAN-RISK-008 — Agent uses `make test` instead of `make test-local`
- **Severity:** Medium
- **Affected areas:** Phase 3, agent test execution
- **Description:** Agents that scan the Makefile will see `make test` and may use it. `make test` requires Docker and a built image. Agents cannot run Docker.
- **Why this risk exists:** `make test` is the existing, well-known test target. Agents are pattern-matching machines; they may prefer the shorter, familiar command.
- **Mitigation:** `AGENTS.md` must explicitly state "Do not use `make test` unless you have Docker access." The `test-local` naming makes the distinction self-documenting. Add a comment in the Makefile above `make test`: `# Docker-backed test — requires Docker and a built image. For local/agent use: make test-local`.
- **Validation:** Search `AGENTS.md` for any occurrence of `make test` that is not prefixed with `test-local`. There should be one mention of `make test` only in the "When Docker is required" section.
- **Residual risk:** Low if documentation is clear.

---

### ENV-PLAN-RISK-009 — `.local/lib/python3.10/` adds unexpected conftest files to pytest discovery
- **Severity:** Medium
- **Affected areas:** Phase 1 (pytest config), Phase 4 (conftest.py)
- **Description:** `.local/lib/python3.10/site-packages/` contains `flashbax/conftest.py`, `matplotlib/tests/conftest.py`, `scipy/conftest.py`, and others. If pytest discovers these, it may load incorrect fixtures, modify global state, or produce confusing errors.
- **Why this risk exists:** Pytest uses the `rootdir` and `testpaths` to determine where to search. However, conftest files that are already on sys.path or in directories that pytest happens to traverse can still be loaded unexpectedly.
- **Mitigation:** `testpaths = ["tests"]` in `[tool.pytest.ini_options]` restricts test discovery to `tests/`. Additionally, `norecursedirs` can explicitly exclude `.local/` and `.venv/`. Validate by running `pytest --collect-only` and confirming no `.local/` conftest is loaded.
- **Validation:** `uv run pytest --collect-only 2>&1 | grep -i local` → no output. All collected tests are under `tests/`.
- **Residual risk:** Low if `testpaths` + `norecursedirs` are set correctly.

---

## Milestone Acceptance Checklist

### Phase 0 — Preparation
- [ ] `make build` succeeds (or pre-existing failure is documented)
- [ ] `poetry check --lock` passes (inside Docker)
- [ ] `uv --version` returns version info
- [ ] `/opt/homebrew/bin/python3.11 --version` returns `3.11.x`
- [ ] Pre-existing `.local/` version mismatches documented

### Phase 1 — pyproject.toml metadata
- [ ] `pyproject.toml` parses as valid TOML
- [ ] `[project]` table exists with all required fields
- [ ] `requires-python = ">=3.10,<3.12"` is set
- [ ] `[dependency-groups].dev` exists
- [ ] `[build-system]` is `hatchling`
- [ ] `[tool.hatch.build.targets.wheel]` lists all three package paths
- [ ] `[tool.uv] package = true` is set
- [ ] `[tool.pytest.ini_options]` with `testpaths` and `markers` is set
- [ ] `[tool.poetry]` and `[tool.poetry.dependencies]` are unchanged
- [ ] Top-of-file comment explains dual-section structure
- [ ] Manual dep cross-reference completed: every poetry dep has a matching project dep
- [ ] `poetry check` passes (inside Docker)

### Phase 2 — Lockfile and environment
- [ ] `.python-version` file exists with content `3.11`, committed to git
- [ ] `uv lock` succeeds without errors
- [ ] `uv.lock` reviewed: `jaxlib==0.4.33` with arm64 wheel, `numpy==1.26.x`
- [ ] `uv.lock` committed to git
- [ ] `.venv` deleted and recreated by `uv sync`
- [ ] `.venv/bin/python --version` → `Python 3.11.x`
- [ ] `uv run python -c "import numpy; print(numpy.__version__)"` → `1.26.x`
- [ ] `uv run python -c "import jax; print(jax.__version__)"` → `0.4.33`
- [ ] `uv run python -c "import jaxlib; print(jaxlib.__version__)"` → `0.4.33`
- [ ] `PYTHONPATH=. uv run python -c "from env.hanabi import HanabiEnv; print('OK')"` → `OK`
- [ ] `uv run pytest tests/obl/obl_train/conventions/h_group/ -q` → 39 passed
- [ ] `make build` (Docker) succeeds after build-system change

### Phase 3 — Agent instructions and command surface
- [ ] `AGENTS.md` exists at repo root
- [ ] `AGENTS.md` contains no bare `python` or `pytest` commands (all prefixed with `uv run`)
- [ ] `AGENTS.md` explicitly warns against conda Python, `.local/`, and `make test`
- [ ] `AGENTS.md` includes JAX health check command
- [ ] `AGENTS.md` includes both Class A and Class B test explanations
- [ ] `AGENTS.md` specifies what to include in agent summaries
- [ ] `CLAUDE.md` exists with content `@AGENTS.md`
- [ ] `Makefile` has `test-local` target in `.PHONY`
- [ ] `make test-local` passes (same output as `uv run pytest tests/ -q`)
- [ ] Agent simulation completed (fresh terminal, commands from `AGENTS.md` only, all succeed)

### Phase 4 — pytest hardening
- [ ] `conftest.py` exists at repo root with sys.path bootstrap
- [ ] `uv run pytest --collect-only` shows only tests under `tests/`
- [ ] No `.local/` conftest files loaded (confirmed by `--collect-only` output)
- [ ] `uv run pytest tests/ -q -m "jax"` → `no tests ran`
- [ ] `uv run pytest tests/ -q -m "not jax"` → all pass
- [ ] `PYTHONPATH=. uv run python -c "from env.hanabi import HanabiEnv; print('OK')"` → `OK`
- [ ] Total test count unchanged from Phase 3 (no regression)

---

## Future Follow-On Work

### CI (Phase 5)
Add GitHub Actions workflow running `uv sync && uv run pytest tests/ -q` on push. This requires Phase 4 to be stable and gives agents a CI signal to cite in their summaries.

### Lockfile drift automation (Phase 5)
Add `scripts/check_deps_sync.py` and `make check-deps` to detect when `[project]` and `[tool.poetry]` diverge. Add as a pre-commit hook.

### Docker image rebuild (separate from this plan)
Rebuild the Docker image from the current `poetry.lock` to eliminate the version drift in `.local/` (`jaxmarl-0.0.7` vs `0.1.0`, etc.). This is a separate concern from the UV setup.

### Full Poetry → UV migration for Docker (Phase 6, no schedule)
When the GPU training workflow is ready, migrate `Dockerfile` to use `uv sync` inside the `nvcr.io/nvidia/jax:24.10-py3` container, generating a unified `uv.lock` that replaces `poetry.lock`. Requires: CI validation, Docker build testing, GPU training verification.

### `env/` package restructuring (separate, future)
The `env/` directory at the repo root is not a proper Python package — it is discovered via `sys.path` manipulation. A future cleanup could move it into `src/` as `src/env/` and install it as a proper package, eliminating the `PYTHONPATH=.` workaround. This is not part of the current plan.

### Class B test writing (separate, active work)
The Milestone 1 audit identified the absence of real-environment JAX tests as the primary incompleteness. Writing those tests is a separate implementation task. The environment setup in this plan is a prerequisite for that work — you cannot write tests that import `HanabiEnv` until the local JAX environment works. Execute this plan first, then write the tests.

---

## Final Recommendation

**Recommended execution order:** Phases must run sequentially. Do not start Phase 2 until Phase 1 is complete and validated. Do not start Phase 3 until `uv sync` succeeds and JAX imports work. Phase 4 can overlap with Phase 3 if resources permit, but the conftest addition (Phase 4) must be validated before declaring Phase 3's agent simulation complete.

**What to implement first:** Phase 0 (preparation) is immediate and zero-risk. Phase 1 (pyproject.toml changes) is the single highest-leverage change — everything else depends on it. It can be implemented in a single focused session of approximately 2 hours, including the manual dep cross-reference and Docker validation.

**What must be validated before claiming autonomous integration tests are supported:**
1. `uv sync` completes without error on the actual machine
2. `uv run python -c "import jax; print(jax.__version__)"` → `0.4.33`
3. `PYTHONPATH=. uv run python -c "from env.hanabi import HanabiEnv; print('OK')"` → `OK`
4. `uv run pytest tests/ -q` passes all tests
5. The agent simulation (Phase 3, step 3D) completes successfully from a fresh terminal

Until all five of these pass, the repository does not support autonomous integration testing and Codex will fail for the same reasons it failed before.

The implementation is low-risk, staged, and does not touch the Docker GPU training workflow at all. The main effort is the `pyproject.toml` edit (Phase 1) and the env validation (Phase 2). Phases 3 and 4 are straightforward file creation tasks. The entire implementation should be completable in a focused half-day session.
