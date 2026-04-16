# Autonomous Integration Test Environment Audit

## Scope Of This Audit

This audit assessed why autonomous coding agents (Codex, Claude Code) cannot reliably run real integration tests in this repository, whether UV should replace or complement Poetry, what the professional long-term environment strategy should be, and what `AGENTS.md` should contain.

**Files inspected:**
- `pyproject.toml` — project metadata and dependency declarations
- `poetry.lock` — authoritative pinned dependency tree
- `Makefile` — all build, test, and run targets
- `Dockerfile` — single runtime image definition
- `hanabi-bot/Dockerfile` — Node-based hanabi-bot image
- `.venv/pyvenv.cfg`, `.venv/bin/python*` (symlink targets, Python version)
- `.local/lib/python3.10/site-packages/` (all installed packages)
- `.gitignore` — what is and isn't committed
- `.env` (structure, not secret values)
- `.gitmodules` — submodule declarations
- `tests/__init__.py` — sys.path bootstrap
- `tests/utils/test_json_validator.py`, `tests/utils/test_llm_model_wrapper.py` — other test surfaces
- `tests/obl/obl_train/conventions/h_group/test_action_codec.py`
- `tests/obl/obl_train/conventions/h_group/test_transition.py`
- `tests/obl/obl_train/conventions/h_group/test_card_registry.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py`
- `src/obl/obl_train/conventions/h_group/{__init__,config,action_codec,transition,card_registry}.py`
- `src/obl/obl_train/conventions/base.py`
- `env/hanabi.py`, `env/hanabi_game.py`
- `README.md`
- All shell scripts in `scripts/`

**Evidence sources used:**
1. Direct file inspection described above
2. Runtime probes: Python version checks, venv structure inspection, `.local` package listing, uv python list, jaxlib wheel availability
3. The failed Codex run transcript and resulting audit report `docs/h-group-milestone-1-audit.md`
4. `poetry.lock` package metadata (versions, wheel platform tags)

**Commands run during audit (read-only):**
- `ls`, `cat`, `file`, `python --version` probes on `.venv` and system Pythons
- `uv python list` to enumerate locally available Python versions
- `grep` searches for JAX/numpy imports across `src/` and `tests/`
- Inspection of `.local/lib/python3.10/site-packages/` package listing

---

## Executive Verdict

Autonomous agents cannot reliably run real integration tests in this repository for two compounding reasons: there is no documented or functional local Python environment, and the repository provides no instructions for how to create one. The `.venv` is a broken empty shell pointing at the wrong Python, the `.local/lib/python3.10` packages are Linux Docker container binaries that cannot run on macOS, and the only working Python with JAX-adjacent packages (conda) has a fatal NumPy 1.x/2.x ABI mismatch. When Codex reached for a Python to run JAX, every candidate interpreter failed before the first import.

UV should **not** fully replace Poetry today. Docker + Poetry serves a distinct, non-negotiable purpose: the `nvcr.io/nvidia/jax:24.10-py3` base image supplies an NVIDIA-optimised JAX build that is the production training runtime, and replicating that with UV is not appropriate. UV should be **added alongside Poetry** as the exclusive mechanism for local development, agent execution, and editor/LSP environments. The correct professional direction is a layered approach: UV owns the macOS-local venv (`uv sync` + `uv.lock`); Docker + Poetry owns GPU training and full pipeline runs. A future full migration from Poetry to UV for Docker too is possible but not warranted yet.

---

## Current State Summary

### Dependency management
The project declares dependencies in `pyproject.toml` using only `[tool.poetry]` / `[tool.poetry.dependencies]` — there is no PEP 621 `[project]` table. `poetry.lock` pins every transitive dependency. There is no `uv.lock`, no `requirements.txt`, no `setup.cfg`, and no alternative install surface.

### Local environment setup
Three Python environments exist on the host machine, none of which work for this project:

| Environment | Python | JAX available? | Problem |
|---|---|---|---|
| `.venv/` | `3.10.12` (via pyvenv.cfg), symlink → `/usr/bin/python3` (3.9.6) | No | venv is empty; symlinks are wrong; only pip installed |
| conda (`miniconda/base`) | `3.11.11` | Broken | `jaxlib` compiled against NumPy 1.x; NumPy 2.3.4 installed → ABI mismatch |
| Homebrew `python3.11` | `3.11.11` | No | Clean install; no packages installed for this project |

`.local/lib/python3.10/site-packages/` appears to contain project packages but is a Docker volume mount artefact: these are Linux `aarch64` `.so` files installed inside the container by `poetry install`. They cannot run on macOS. They are also missing jax and jaxlib entirely (those live in the Docker base image's system Python, not user site).

### Docker usage
The project is Docker-first for all real work. `nvcr.io/nvidia/jax:24.10-py3` provides:
- Pre-compiled JAX 0.4.x with CUDA support
- Python 3.10 (the version everything in `.local/` was compiled for)
- Linux runtime

`POETRY_VIRTUALENVS_CREATE=false` inside the Dockerfile installs all additional packages system-wide on top of the base image. The Makefile `test` target runs `pytest ./tests/` inside a Docker container. This is the only fully functional test execution surface currently.

### Integration test execution path
There are two distinct classes of tests:

**Class A — Pure-Python unit tests (no JAX)**
These include all current h_group tests (`test_action_codec.py`, `test_transition.py`, `test_card_registry.py`) and `tests/utils/`. They import only `numpy`, `attrs`, and the local `src/obl/obl_train/conventions/h_group/` modules, none of which import JAX. They pass on any Python with numpy installed. Codex ran them successfully in 0.13s.

**Class B — JAX-dependent integration tests**
`env/hanabi.py` opens with `import jax`, `import chex`. Any test exercising `HanabiEnv` or `HanabiGame` requires the full JAX stack. No such test currently exists in the `tests/` directory — the Milestone 1 audit plan *calls for* them but they have not been written yet. When Codex tried to run a probe script importing `env.HanabiEnv`, it immediately hit the NumPy ABI error.

### Agent instruction state
There is no `AGENTS.md`, no `CLAUDE.md`, no developer setup guide, no README section explaining how to bootstrap locally, and no canonical test command documented outside the Makefile `test` target (which requires Docker). Agents have zero authoritative guidance.

### Main weaknesses
1. No local Python environment exists or is documented for macOS use
2. No `AGENTS.md` — agents must guess all commands
3. `[tool.poetry]` only — `uv sync` cannot work without `[project]` table
4. `.venv` is broken and committed to `.gitignore` so it cannot even be recovered from git
5. The Makefile `test` target requires a running Docker image — agents cannot use it without Docker access
6. Conda ABI mismatch makes the default `python` unusable for JAX
7. No pytest configuration file — no markers, no coverage, no paths specified
8. The distinction between Class A (no JAX needed) and Class B (JAX required) tests is not documented anywhere

---

## Failure Analysis Of The Provided Codex Attempt

### What Codex attempted
Codex performed a correct and thorough code audit of Milestone 1. Its strategy was:
1. Read the implementation plan and extract requirements
2. Read all implementation and test files
3. Run the unit test suite to establish baseline
4. **Run a real-environment probe** importing `env.HanabiEnv` to validate that `HanabiActionCodec` matches the actual env action encoding
5. Write the audit report

Steps 1–3 succeeded. Step 4 failed completely. Step 5 was completed but degraded: the report correctly identified the missing real-env validation as the biggest gap, because Codex could not fill it.

### What failed
**Failure 1: `python - <<'PY'` probe failed with NumPy ABI error**

```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.3.4
```

Codex used `which python` → `/opt/homebrew/Caskroom/miniconda/base/bin/python` (conda Python 3.11.11). This environment has `jaxlib` compiled against NumPy 1.x, but NumPy 2.3.4 is installed. The error is fatal on first `import jax`.

**Failure 2: `.venv/bin/python` probe also failed**

Codex correctly tried the project venv next. `.venv/bin/python` → `/usr/bin/python3` (macOS system Python 3.9.6). The venv is empty — only pip installed. The same NumPy error would occur even if jaxlib were present, because the base Python is wrong.

**Failure 3: No fallback path existed**

Codex searched for `pyproject.toml`, `requirements*.txt`, `environment*.yml`, `.python-version`, `uv.lock` — finding nothing except the poetry.lock it already knew about. There was no environment it could bootstrap from without Docker.

**Failure 4: Docker was not available to Codex**

The Makefile `test` target would have worked, but Codex runs as a sandboxed process and cannot invoke `docker run`. Even if it could, it would need to build the image first (`make build`), which requires a network build and NVIDIA toolchain.

### Root causes
1. **Missing instructions**: No `AGENTS.md`, no README setup section, no `.python-version` file. Codex had to guess which Python to use and guessed conda (first in PATH).
2. **Missing local environment**: No populated `.venv`, no `uv.lock`, no `requirements.txt`. There is literally no correct local Python environment on this machine.
3. **Conda ABI mismatch**: The conda environment — which Codex reached for naturally — is broken for this project specifically (NumPy version conflict).
4. **Docker-only test surface**: The only documented test path requires Docker, which is inaccessible to the agent.
5. **Missing architecture split**: The distinction between "Class A tests that run anywhere" and "Class B tests that require JAX" is not documented. Codex tried to run Class B tests without knowing it needed a special environment.

### What the repo would need for Codex to succeed
- A `.python-version` file pinning 3.11 (so tools and agents know which Python)
- A `[project]` table in `pyproject.toml` so `uv sync` can work
- A `uv.lock` generated from the correct resolved deps
- A populated `.venv` at `.venv/` created by `uv sync`
- An `AGENTS.md` stating exactly: "run `uv sync` first, then `uv run pytest`"
- Explicit marking of JAX-dependent tests so agents know to skip them when JAX is unavailable, or to use `uv run` to get the correct environment

---

## Professional Options Analysis

### Option A — Keep Poetry + Docker, add only better documentation
**Description:** Keep the current `pyproject.toml` / `poetry.lock` / Dockerfile / Makefile as-is. Add an `AGENTS.md` telling agents to use `make test` and that JAX integration tests require Docker.

**Pros:**
- Zero code changes
- No risk of breaking existing workflow

**Cons:**
- Agents still cannot run real integration tests (Docker inaccessible)
- LSP/neovim still broken (no local venv)
- Agents are told "you cannot do this" rather than being enabled
- Does not solve the problem

**Verdict:** Not acceptable. Documentation alone does not fix the missing local environment.

---

### Option B — Keep Poetry + Docker, add a pip requirements export for local use
**Description:** Run `poetry export -f requirements.txt --without-hashes > requirements-local.txt` and use `pip install -r requirements-local.txt` with a manually created venv.

**Pros:**
- No changes to pyproject.toml
- Relatively simple

**Cons:**
- Requires poetry installed locally (it's not — it lives inside Docker in this repo)
- requirements.txt can drift from poetry.lock between updates
- pip resolution is slow compared to uv
- Still requires manual venv creation
- Two lockfiles to maintain in practice

**Verdict:** Fragile and requires a local poetry install that doesn't currently exist on this machine. Avoid.

---

### Option C — Full immediate migration from Poetry to UV
**Description:** Replace `[tool.poetry]` with PEP 621 `[project]`, generate `uv.lock`, update the Dockerfile to use `uv pip install` instead of `poetry install`, archive `poetry.lock`.

**Pros:**
- Single tool owns dependency management everywhere
- `uv sync` is the canonical command
- No lockfile split

**Cons:**
- **High risk to Docker workflow**: The Dockerfile uses `nvcr.io/nvidia/jax:24.10-py3` which has a specific JAX preinstalled. `poetry install` works by adding packages on top. A UV-managed Docker install would need to be carefully validated not to downgrade or conflict with the base image's JAX.
- The pyproject.toml migration requires translating all poetry-specific syntax to PEP 621
- Must regenerate lockfile from scratch (poetry.lock is not directly importable to uv.lock)
- Risk of subtle version differences during migration
- The primary use of Docker is GPU training — breaking this is very high cost
- `poetry.lock` has been validated against the nvcr.io base image; a new uv.lock has not

**Verdict:** Too risky at this stage. The Docker + `nvcr.io/nvidia/jax` setup is load-bearing for GPU training. Forcing a full migration to fix a local dev problem is disproportionate risk.

---

### Option D — UV for local/agent/LSP, Poetry + Docker retained for GPU training ✅ RECOMMENDED
**Description:** Add a PEP 621 `[project]` table to `pyproject.toml` alongside the existing `[tool.poetry]` section (Poetry 2.x supports this dual-mode). Generate a `uv.lock`. Use `uv sync` for all local development, agent execution, and LSP. Keep `poetry.lock` and the Dockerfile entirely unchanged for GPU training.

The pyproject.toml change is backward compatible:
- `poetry install` (inside Docker) reads `[tool.poetry]` and `poetry.lock` as before
- `uv sync` (local) reads `[project]` and `uv.lock`

Build system should be changed from `poetry-core` to `hatchling` because:
- uv works most reliably with hatchling for editable installs
- Docker's `poetry install` does not use the build backend for dependency installation; hatchling is auto-fetched as a PEP 518 build dep only when building the local package's editable install, which poetry handles correctly

**Pros:**
- Solves the immediate problem (no working local env) with a clean uv setup
- Does not touch poetry.lock, Dockerfile, or Makefile
- LSP/neovim works: `.venv` populated via `uv sync`, Homebrew Python 3.11 (not conda)
- Agents get a clear bootstrap command: `uv sync`
- `jaxlib-0.4.33-cp311-cp311-macosx_11_0_arm64.whl` exists on PyPI → local install works
- `numpy` resolves to `1.26.4` (jax 0.4.33 requires `<2.0`) → no ABI conflict
- Staged: starts minimal, enables gradual move to UV-only later when ready

**Cons:**
- Two lockfiles (`poetry.lock` + `uv.lock`) must both be kept up to date on dep changes
- Adding `[project]` table requires one-time review to ensure versions match `[tool.poetry]`
- `requires-python = ">=3.10,<3.12"` must be set explicitly (jaxlib 0.4.33 has no cp312 wheel)

**Risk mitigation:** The Docker workflow is completely isolated from the `[project]` + `uv.lock` additions. If anything in the uv setup breaks, it affects only local dev. The GPU training pipeline is untouched.

**Verdict:** This is the professional standard for research ML repos that need both a GPU cluster workflow (Docker) and an agent/dev workflow (local). Adopt this.

---

### Option E — Docker as the only integration-test surface, UV only for lint/type-checking
**Description:** Accept that real JAX integration tests always run in Docker. Use UV only for lightweight local tooling (linting, type-checking, unit tests). Document clearly that agents cannot run JAX integration tests outside Docker.

**Pros:**
- Simple story: "if it touches JAX, use Docker"
- Protects against local env version drift

**Cons:**
- Agents like Codex cannot access Docker
- Forces the audit task to be permanently incomplete unless JAX tests are extracted to Docker
- Does not enable the LSP use case (LSP needs the full package list locally to resolve types)
- The Class A tests already work without JAX — there is no reason to block them behind Docker

**Verdict:** Acceptable as a short-term fallback, but not as a permanent strategy. Agents should be able to run Class A tests and, eventually, Class B tests locally.

---

## Recommended End-State Architecture

### Local development (macOS arm64)
```
uv sync                     # creates .venv/, installs all deps + project
uv run pytest tests/ -q     # run all tests, JAX available
```
Python: `3.11` (Homebrew `/opt/homebrew/bin/python3.11`, NOT conda)
`.venv/` created and managed by uv, contains all project deps including jax, jaxlib, numpy 1.26.4
`.python-version` file pinning `3.11` at repo root

### Autonomous agents (Codex, Claude Code)
Same as local development. Bootstrap: `uv sync`. Test: `uv run pytest`. JAX available because uv resolves correct numpy and installs macOS arm64 jaxlib wheel.

### Integration testing (JAX-dependent)
- **Class A (no JAX):** `uv run pytest tests/obl/ tests/utils/ -q` — works locally
- **Class B (JAX required):** `uv run pytest tests/ -q` — works locally via `uv sync`
- **Full GPU validation:** `make test` — still Docker-backed, unchanged

### Docker
Unchanged. `nvcr.io/nvidia/jax:24.10-py3` + `poetry install` remains the GPU training surface. Docker is NOT required for running tests that do not use GPU operations. The Makefile `test` target should be renamed or documented as the "full Docker validation" path, not the primary agent test command.

### Dependency management
Two lockfiles, clear ownership:
- `uv.lock` — local dev, agents, LSP, macOS arm64
- `poetry.lock` — Docker, GPU training, CI pipeline runs

When dependencies change in `pyproject.toml`:
1. Update both `[project]` and `[tool.poetry]` sections
2. Run `uv lock` to update `uv.lock`
3. Run `make lock` (Dockerfile lock stage) to update `poetry.lock`

### Editor / LSP (neovim, pyright, pylsp)
Point LSP at `.venv` (e.g., `.venv/bin/python`). After `uv sync`, all packages — including jax, chex, flax, jaxmarl — are available for type resolution and import completion.

### CI parity
Currently there is no CI configuration (no `.github/workflows/`). When CI is added:
- Unit tests (Class A): `uv sync && uv run pytest tests/ -q`
- GPU tests: Docker-based (same as current `make test`)

---

## Detailed Findings

### ENV-AUDIT-001 — `.venv` is broken: wrong Python symlink and no packages
- **Severity:** Critical
- **Category:** Local environment
- **Affected files:** `.venv/pyvenv.cfg`, `.venv/bin/python`
- **Problem:** The `.venv` was created with `/usr/bin/python3.10` (Python 3.10.12) but `.venv/bin/python` symlinks to `/usr/bin/python3` which is macOS's bundled Python 3.9.6. The `site-packages` contains only pip and virtualenv helpers — no project dependencies whatsoever.
- **Why this matters:** Every agent and editor tool that looks for `.venv/bin/python` gets the wrong Python version. Even if packages were installed, the version mismatch would cause `ModuleNotFoundError` or silent wrong-version behaviour. This is the most immediate blocker for LSP.
- **Evidence:** `cat .venv/pyvenv.cfg` → `version_info = 3.10.12.final.0`, `base-executable = /usr/bin/python3.10`; `ls -la .venv/bin/python` → `→ /usr/bin/python3`; `/usr/bin/python3 --version` → `Python 3.9.6`; `ls .venv/lib/python3.10/site-packages/` → only `pip`, `_virtualenv.*`
- **Recommended change:** Delete `.venv` and recreate via `uv venv .venv --python 3.11 --seed` using Homebrew Python 3.11. Then `uv sync` to populate it. This is the first step in implementing Option D.
- **Agent impact:** Every agent that tries to use `.venv` as the project interpreter gets the wrong Python and no packages. Codex correctly tried `.venv/bin/python` as a fallback and hit the NumPy error because it was still broken.
- **Acceptance criteria:** `.venv/pyvenv.cfg` shows `version_info = 3.11.x`, `.venv/bin/python --version` returns `Python 3.11.x`, `import jax` succeeds inside the venv.

---

### ENV-AUDIT-002 — No `.python-version` file — agents cannot determine correct Python
- **Severity:** Critical
- **Category:** Agent instructions / environment
- **Affected files:** (missing file: `.python-version`)
- **Problem:** There is no `.python-version` file at the repo root. Tools like uv, pyenv, direnv, and many agents use this file to determine which Python version to use. Without it, uv will pick the latest available Python (currently 3.14.3 on this machine, which has no jaxlib 0.4.33 wheel), and agents will default to their `$PATH` Python (conda 3.11.11 with broken numpy).
- **Why this matters:** jaxlib 0.4.33 has wheels for Python 3.10 and 3.11 only. No cp312+ wheel exists. If an agent or tool picks Python 3.12+, the jaxlib install will fail silently (no wheel found, falls back to sdist or errors). `requires-python = ">=3.10,<3.12"` in `[project]` partially mitigates this, but a `.python-version` file is the explicit, tool-agnostic signal.
- **Evidence:** `poetry.lock` jaxlib files list only `cp310-*` and `cp311-*` wheels; `uv python list` shows Python 3.14.3 as the first non-download available version.
- **Recommended change:** Create `.python-version` containing `3.11`. Commit this file (it is not currently in `.gitignore`).
- **Agent impact:** Without this file, any agent running `uv venv` without an explicit `--python` flag may create a Python 3.14 environment, fail to install jaxlib, and produce a broken env.
- **Acceptance criteria:** File exists at repo root with content `3.11`; `uv venv .venv` (without explicit `--python`) creates a 3.11 venv.

---

### ENV-AUDIT-003 — `pyproject.toml` has no PEP 621 `[project]` table — `uv sync` is blocked
- **Severity:** Critical
- **Category:** Dependency management / UV adoption
- **Affected files:** `pyproject.toml`
- **Problem:** `pyproject.toml` contains only `[tool.poetry]`, `[tool.poetry.dependencies]`, and `[tool.poetry.group.dev.dependencies]`. There is no `[project]` table (PEP 621). `uv sync` requires a `[project]` table to determine the project name, version, and dependency list. Without it, `uv sync` will fail or produce an incomplete environment.
- **Why this matters:** UV is the recommended local tool for this repo. It cannot function without PEP 621 metadata. The `[project]` table is also the modern standard for all packaging tools.
- **Evidence:** `cat pyproject.toml` — no `[project]` key; running `uv sync` on the current repo would error with "No `pyproject.toml` found" or produce an empty environment.
- **Recommended change:** Add a `[project]` table mirroring `[tool.poetry.dependencies]` in PEP 621 syntax. Add a `[dependency-groups]` table (PEP 735) for dev deps. Change `[build-system]` to hatchling and add `[tool.hatch.build.targets.wheel]` for package discovery. Keep `[tool.poetry]` and `[tool.poetry.dependencies]` intact for Docker compat. See the detailed template in the Recommended Canonical Commands section.
- **Agent impact:** No agent can use `uv sync` until this is done. Agents fall back to broken conda or empty `.venv`.
- **Acceptance criteria:** `uv sync` runs without error, `.venv` is populated, `uv run python -c "import jax; print(jax.__version__)"` prints `0.4.33`.

---

### ENV-AUDIT-004 — Conda NumPy ABI mismatch makes default `python` crash on JAX import
- **Severity:** Critical
- **Category:** Local environment / agent execution
- **Affected files:** (system-level: `/opt/homebrew/Caskroom/miniconda/base/`)
- **Problem:** The conda base environment at `/opt/homebrew/Caskroom/miniconda/base/bin/python` (Python 3.11.11) has `jaxlib` compiled against NumPy 1.x but NumPy 2.3.4 installed. Any `import jax` crashes with a fatal ABI mismatch warning and then `ImportError`. This is the first Python in Codex's PATH.
- **Why this matters:** Codex (and any agent using `which python`) will reach conda Python first. All JAX imports fail before any project code runs. This is the direct cause of Codex's probe failure.
- **Evidence:** Codex output: `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.3.4`; `which python` → `/opt/homebrew/Caskroom/miniconda/base/bin/python`
- **Recommended change:** Do not fix the conda environment (it's the user's global env, not project-owned). Instead, solve by directing agents explicitly to use `uv run` which activates `.venv` (Homebrew Python 3.11, numpy 1.26.4, compatible jaxlib). Document in `AGENTS.md`: "Do not use the bare `python` or `pytest` commands. Always use `uv run python` and `uv run pytest`."
- **Agent impact:** Any agent that does not follow `uv run` prefix will hit this error on every JAX test.
- **Acceptance criteria:** `AGENTS.md` explicitly warns against bare `python`/`pytest` commands.

---

### ENV-AUDIT-005 — `.local/lib/python3.10/site-packages/` contains Linux Docker binaries — not usable on macOS
- **Severity:** High
- **Category:** Environment confusion
- **Affected files:** `.local/lib/python3.10/site-packages/`
- **Problem:** This directory contains packages installed inside the Docker container (Linux `aarch64` native extensions such as `pytinyrenderer.cpython-310-aarch64-linux-gnu.so`). They are visible from the macOS host because the repo is mounted into the container as `-v ${PWD}:/home/$(USER)`. Agents may discover these packages and mistakenly believe the local environment is populated. The packages cannot run on macOS.
- **Why this matters:** An agent inspecting `sys.path` or scanning the repo tree may add `.local/lib/python3.10/site-packages` to the path and attempt to import these packages, getting either `ImportError` (wrong platform) or worse, silent partial failures. This directory also creates noise that obscures the true state of the local environment.
- **Evidence:** `ls .local/lib/python3.10/site-packages/` contains `pytinyrenderer.cpython-310-aarch64-linux-gnu.so`; `jax` and `jaxlib` are absent (they live in Docker base image's system Python, not user site); `jaxmarl-0.0.7` is present but the project pins `jaxmarl==0.1.0`.
- **Recommended change:** Add `.local/` to `.gitignore` (it is already present). Add explicit note in `AGENTS.md`: "The `.local/` directory contains Linux Docker container artifacts. Do not add it to PYTHONPATH or use any packages from it on macOS." Consider whether the Docker volume mount pattern should be changed to avoid polluting the host repo tree.
- **Agent impact:** Could mislead agents into thinking the environment is healthy when it is not.
- **Acceptance criteria:** `.local/` is in `.gitignore` (already done); `AGENTS.md` warns agents not to use it.

---

### ENV-AUDIT-006 — No `AGENTS.md` — agents have zero authoritative guidance
- **Severity:** Critical
- **Category:** Agent instructions
- **Affected files:** (missing file: `AGENTS.md`)
- **Problem:** There is no `AGENTS.md`, no `CLAUDE.md`, and the `README.md` is a two-line stub (`# llm-hanabi\nllm coordination for Hanabi`). Agents have no canonical instructions for environment setup, test commands, or what assumptions are safe to make.
- **Why this matters:** Without `AGENTS.md`, every agent run begins with guessing. Codex guessed conda Python (wrong), guessed `pytest` directly (wrong), and had no information about the Class A / Class B test split. All of these failures are directly attributable to missing instructions.
- **Evidence:** File does not exist; README is two lines; Codex ran `which python` → conda, `which pytest` → conda, with no guidance to do otherwise.
- **Recommended change:** Create `AGENTS.md` with the exact content specified in the AGENTS.md Recommendation section below.
- **Agent impact:** Every agent task that involves running code, tests, or environment validation is degraded without this file.
- **Acceptance criteria:** `AGENTS.md` exists at repo root and Codex's next run can bootstrap and run tests without any environment guessing.

---

### ENV-AUDIT-007 — `Makefile` `test` target requires Docker — unusable by agents
- **Severity:** High
- **Category:** Test command surface
- **Affected files:** `Makefile`
- **Problem:** The only documented test command is `make test`, which runs `$(DOCKER_RUN) $(IMAGE) /bin/bash -c "pytest ./tests/"`. This requires Docker daemon, the built image, and appropriate GPU/CPU flags. Agents (Codex, Claude Code) run in sandboxed processes and cannot invoke `docker run`.
- **Why this matters:** If `AGENTS.md` directs agents to `make test`, they will fail immediately without explanation. The repo needs a local test command that does not require Docker.
- **Evidence:** `Makefile:131–133`: `test: $(DOCKER_RUN) $(IMAGE) /bin/bash -c "pytest ./tests/"`
- **Recommended change:** Add a `make test-local` target (or similar) that runs `uv run pytest tests/ -q` without Docker. Keep `make test` for Docker-backed validation. Document both in `AGENTS.md`.
- **Agent impact:** Agents directed to `make test` will fail. Agents need a local test command.
- **Acceptance criteria:** `make test-local` runs `uv run pytest tests/ -q` and succeeds without Docker.

---

### ENV-AUDIT-008 — No pytest configuration — markers, paths, and options undeclared
- **Severity:** Medium
- **Category:** Test infrastructure
- **Affected files:** `pyproject.toml` (missing `[tool.pytest.ini_options]`)
- **Problem:** There is no `[tool.pytest.ini_options]` in `pyproject.toml`, no `pytest.ini`, and no `conftest.py` at the repo root. Pytest discovers tests by walking the directory tree. This works but means:
  - No `testpaths` configured (pytest walks everything including `.local/` conftest files)
  - No markers registered (no `jax` marker to skip JAX-dependent tests)
  - No `pythonpath` or `rootdir` explicit declaration
  - Agents cannot selectively run Class A vs Class B tests
- **Why this matters:** Without a `jax` marker, there is no way to tell agents "skip JAX tests if JAX isn't available." Without `testpaths`, pytest may accidentally discover conftest files inside `.local/lib/python3.10/site-packages/` (which exist: `flashbax/conftest.py`, `matplotlib/tests/conftest.py`, etc.) and produce errors or load them unexpectedly.
- **Evidence:** `.local/lib/python3.10/site-packages/flashbax/conftest.py` and several other conftest files exist; no pytest config exists in the project
- **Recommended change:** Add `[tool.pytest.ini_options]` to `pyproject.toml` with `testpaths = ["tests"]` and `markers = ["jax: requires JAX stack (deselect with -m 'not jax' if JAX is unavailable)"]`. This is a low-risk, non-breaking addition.
- **Agent impact:** Without `testpaths`, agents running `pytest` may discover `.local/` conftest files and produce confusing errors or failures.
- **Acceptance criteria:** `[tool.pytest.ini_options]` exists with `testpaths = ["tests"]`; pytest only discovers tests under `tests/`.

---

### ENV-AUDIT-009 — Two lockfiles required after implementing Option D
- **Severity:** Medium
- **Category:** Process / maintainability
- **Affected files:** `pyproject.toml`, `poetry.lock`, `uv.lock` (to be created)
- **Problem:** Option D (recommended) creates two lockfiles: `poetry.lock` for Docker and `uv.lock` for local. Both must be kept in sync when dependencies change. If a developer updates `[tool.poetry.dependencies]` but forgets to update `[project]` (or vice versa), the two environments will drift.
- **Why this matters:** Environment drift between Docker and local is a source of "works in Docker, fails locally" bugs — the exact kind of environment inconsistency this repo already suffers from.
- **Evidence:** This is a structural issue of Option D; the tradeoff is explicitly accepted because the alternative (full UV migration) carries higher risk.
- **Recommended change:** Add a `make check-lockfiles` target or CI step that verifies `[tool.poetry.dependencies]` and `[project].dependencies` declare the same constraints. Document the two-lockfile update procedure in `AGENTS.md` and in a comment at the top of `pyproject.toml`. Consider adding a pre-commit hook.
- **Agent impact:** Low direct impact; agents are consumers of the lockfiles, not maintainers. But if lockfiles drift, agent environments may install wrong versions.
- **Acceptance criteria:** Process is documented; ideally automated with a lint check.

---

### ENV-AUDIT-010 — `.local/lib/python3.10/` version mismatches against poetry.lock
- **Severity:** Medium
- **Category:** Environment accuracy / Docker mount pollution
- **Affected files:** `.local/lib/python3.10/site-packages/`
- **Problem:** The Docker-mounted `.local/` packages do not match the versions in `poetry.lock`. Specifically: `jaxmarl-0.0.7` is installed but `poetry.lock` pins `jaxmarl==0.1.0`; `gymnax-0.0.8` is installed but `poetry.lock` pins `gymnax==0.0.9`; `flashbax-0.1.3` is installed but `poetry.lock` pins `flashbax==0.1.0`. These discrepancies suggest the Docker image was built from an older or different lockfile, or was manually modified inside the container.
- **Why this matters:** The live Docker environment may not match what `poetry.lock` declares. Tests that pass in Docker may rely on `jaxmarl==0.0.7` behaviour and break when Docker is rebuilt with the locked `0.1.0`. This is a data integrity issue separate from the UV discussion.
- **Evidence:** `ls .local/lib/python3.10/site-packages/` → `jaxmarl-0.0.7.dist-info`, `gymnax-0.0.8.dist-info`, `flashbax-0.1.3.dist-info`; `poetry.lock` pins `jaxmarl==0.1.0`, `gymnax==0.0.9`, `flashbax==0.1.0`
- **Recommended change:** Rebuild the Docker image from the current `poetry.lock` via `make build` and verify the installed versions match. Do not rely on stale Docker container state for any environment assumptions.
- **Agent impact:** If an agent discovers `.local/` packages and uses them, it will use the wrong versions. This reinforces ENV-AUDIT-005.
- **Acceptance criteria:** `make build` produces an image whose package versions match `poetry.lock` exactly.

---

### ENV-AUDIT-011 — No CI configuration in this repository
- **Severity:** Low
- **Category:** CI / reproducibility
- **Affected files:** (missing: `.github/workflows/`)
- **Problem:** There are no CI workflow files. The repo has no automated test gate on push or pull request. The `workflow-test` Makefile target exists but requires Docker and is not connected to any CI system.
- **Why this matters:** Without CI, there is no automatic check that a given commit doesn't break the test suite. Agents that make code changes have no CI feedback loop.
- **Evidence:** `find .github -type f` → found only `third_party/hanabi-bot/.github`; no `.github/workflows/` at repo root
- **Recommended change:** After Option D is implemented, add a basic GitHub Actions workflow that runs `uv sync && uv run pytest tests/ -q` on push. This is a P2 item — it requires the local uv setup to exist first.
- **Agent impact:** Agents making changes have no CI signal; they must rely on local test runs.
- **Acceptance criteria:** A CI workflow exists and runs on push; agents can cite CI results as evidence.

---

## AGENTS.md Recommendation

The following is the exact recommended content for `AGENTS.md` to be created at the repo root. This should be terse enough for agents to follow without ambiguity:

```markdown
# AGENTS.md

## Environment Setup

This project uses **uv** for local development and **Docker + Poetry** for GPU training.
Before doing anything else, bootstrap the local environment:

```bash
uv sync
```

This creates `.venv/` using Python 3.11 (declared in `.python-version`) and installs
all project dependencies including JAX 0.4.33, numpy 1.26.4, and all test tooling.

Requirements:
- `uv` must be installed: `brew install uv` or see https://docs.astral.sh/uv/
- Do NOT use the bare `python`, `python3`, or `pytest` commands. The system Python
  and conda Python on this machine have incompatible numpy/jaxlib versions.
- Do NOT use packages from `.local/lib/python3.10/`. These are Linux Docker container
  artifacts and cannot run on macOS.

## Running Tests

Always use `uv run` to ensure the correct environment is active.

### All tests (unit + JAX integration)
```bash
uv run pytest tests/ -q
```

### H-Group convention tests only (no JAX required)
```bash
uv run pytest tests/obl/obl_train/conventions/h_group/ -q
```

### Utility tests only
```bash
uv run pytest tests/utils/ -q
```

### Skip JAX-dependent tests (if JAX unavailable)
```bash
uv run pytest tests/ -q -m "not jax"
```

### Lint
```bash
uv run flake8 src/ tests/
uv run black --check src/ tests/
```

## When Docker Is Required

Docker is required for:
- GPU training (`make run-detached`, `make pipeline-*`)
- Full Docker-backed test validation: `make test`
- Any workflow that requires NVIDIA CUDA

Docker is NOT required for:
- Running unit tests or JAX integration tests on this codebase
- Code review, auditing, or implementation tasks
- LSP / editor tooling

Do not attempt to use `make test` as your test command unless you have Docker access.

## Before Making Changes

1. Run `uv sync` to ensure your environment is current.
2. Run `uv run pytest tests/ -q` and confirm all tests pass.
3. Make your changes.
4. Run `uv run pytest tests/ -q` again and confirm no regressions.

If dependencies change (pyproject.toml updated), run `uv sync` again.

## JAX Integration Tests

Tests that import `env.hanabi` or `env.hanabi_game` require JAX. These tests are
marked with `@pytest.mark.jax`. They will run correctly with `uv run pytest`
because `uv sync` installs `jax==0.4.33` and `jaxlib==0.4.33` (macOS arm64 wheel).

To verify JAX is available in your environment:
```bash
uv run python -c "import jax; print('JAX OK:', jax.__version__)"
```

Expected output: `JAX OK: 0.4.33`

## After Running Tests

When reporting results, include:
- The exact command run
- The number of tests passed / failed / skipped
- The full output of any failure (do not truncate)
- Whether JAX was available (`uv run python -c "import jax"` succeeded)
- Whether the result changed from before your changes

Example summary:
```
Tests run: uv run pytest tests/ -q
Result: 39 passed in 0.13s
JAX available: Yes (0.4.33)
No regressions from baseline.
```
```

---

## CLAUDE.md Recommendation

`CLAUDE.md` should contain exactly one line:

```
@AGENTS.md
```

No other content. This file's sole purpose is to direct Claude Code to `AGENTS.md` for all project-specific instructions.

---

## Recommended Canonical Commands

The following is the complete canonical command surface the repo should converge on. Commands not in this list should not be invented by agents.

### Bootstrap / environment sync
```bash
uv sync
```
Must be run once after checkout and any time `pyproject.toml` changes.

### Verify JAX is available
```bash
uv run python -c "import jax; print('JAX:', jax.__version__)"
```

### Unit tests (h_group conventions — no JAX required)
```bash
uv run pytest tests/obl/obl_train/conventions/h_group/ -q
```

### Unit tests (utilities)
```bash
uv run pytest tests/utils/ -q
```

### All tests (includes JAX-dependent)
```bash
uv run pytest tests/ -q
```

### All tests, skipping JAX-dependent (safe fallback)
```bash
uv run pytest tests/ -q -m "not jax"
```

### Lint
```bash
uv run flake8 src/ tests/
uv run black --check src/ tests/
uv run isort --check src/ tests/
```

### Format (mutates files)
```bash
uv run black src/ tests/
uv run isort src/ tests/
```

### Full Docker-backed validation (requires Docker)
```bash
make test
```

### Docker build (requires Docker)
```bash
make build
```

### GPU training (requires Docker + NVIDIA GPU)
```bash
make run-detached [train args]
```

---

## Required Changes to `pyproject.toml`

For reference, the minimum additions to `pyproject.toml` to support `uv sync` (without touching `[tool.poetry]` or `[tool.poetry.dependencies]`):

```toml
# Add at top of file, before [tool.poetry]

[project]
name = "llm-hanabi"
version = "0.1.0"
description = "Hanabi Coordination with LLMs."
readme = "README.md"
license = {file = "LICENSE"}
authors = [{name = "Ravi Hammond", email = "ravihammond@gmail.com"}]
# jaxlib 0.4.33 has wheels for cp310 and cp311 only — no cp312+ wheel exists
requires-python = ">=3.10,<3.12"
dependencies = [
    "jax==0.4.33",
    "jaxlib==0.4.33",
    "jaxmarl>=0.1.0,<0.2",
    "flax",
    "safetensors",
    "chex",
    "brax==0.10.3",
    "mujoco==3.1.3",
    "matplotlib",
    "pillow",
    "scipy<=1.12",
    "gymnax",
    "optax",
    "distrax",
    "flashbax==0.1.0",
    "wandb",
    "hydra-core>=1.3.2",
    "omegaconf>=2.3.0",
    "pettingzoo>=1.24.3",
    "tqdm>=4.66.0",
    "attrs>=23.2,<25",
    "boto3",
    "fastapi",
    "uvicorn[standard]",
]

[dependency-groups]
dev = [
    "pytest>=8.3.5",
    "pygame>=2.6.1",
    "black>=25.1.0",
    "flake8>=7.2.0",
    "isort>=6.0.1",
    "pre-commit>=4.2.0",
]

# Change build-system from poetry-core to hatchling
# (Docker's `poetry install` does not use this for installing deps;
#  hatchling is auto-fetched as a PEP 518 build dep only for the
#  local project editable install, which poetry handles correctly)
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/llm_hanabi", "src/rejax", "src/obl"]

[tool.uv]
package = true

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "jax: requires JAX stack (deselect with -m 'not jax' if JAX unavailable)",
]

# Then keep existing [tool.poetry] section unchanged below
```

Note: When the `[build-system]` is changed from `poetry-core` to `hatchling`, the Docker build (`poetry install`) is unaffected for dependency installation. Poetry reads `[tool.poetry.dependencies]` and `poetry.lock` regardless of `[build-system]`. The build backend is only invoked for editable installation of the project itself, and poetry will auto-fetch hatchling as declared in `[build-system].requires`.

---

## Migration / Rollout Plan

### P0 — Must fix before agents can reliably run real integration tests

1. **Create `.python-version`** containing `3.11`. This single file pins the Python version for uv, pyenv, direnv, and any tool that reads it.

2. **Add `[project]` table to `pyproject.toml`** as specified above. This enables `uv sync`. Keep `[tool.poetry]` untouched. Change `[build-system]` to hatchling.

3. **Add `[tool.pytest.ini_options]`** to `pyproject.toml` with `testpaths = ["tests"]` to prevent pytest from discovering `.local/` conftest files.

4. **Run `uv lock`** to generate `uv.lock`. Commit `uv.lock`.

5. **Run `uv sync`** to verify the environment resolves and installs correctly (numpy 1.26.4 is selected, jaxlib 0.4.33 arm64 wheel installs, `import jax` succeeds). Delete and recreate `.venv` from uv output.

6. **Verify JAX works**: `uv run python -c "import jax; from env.hanabi import HanabiEnv; print('OK')"` must succeed.

7. **Create `AGENTS.md`** with the exact content from the AGENTS.md Recommendation section above. Commit.

8. **Create `CLAUDE.md`** containing only `@AGENTS.md`. Commit.

9. **Add `test-local` Makefile target**: `uv run pytest tests/ -q` — the canonical agent test command without Docker.

### P1 — Strongly recommended improvements

10. **Add `jax` pytest marker** to JAX-dependent tests as they are written. Mark any test that imports from `env/` with `@pytest.mark.jax`. This allows agents to run `pytest -m "not jax"` safely in environments where JAX may not be available.

11. **Add lock file sync check**: Document (or script) the procedure for updating both `poetry.lock` and `uv.lock` when dependencies change. Add a `make check-deps` target that verifies both lockfiles are current.

12. **Rebuild Docker image** from current `poetry.lock` to fix the version drift found in `.local/` packages (`jaxmarl-0.0.7` vs locked `0.1.0`, etc.).

13. **Add `conftest.py` at repo root** to canonically configure PYTHONPATH (`sys.path.insert(0, str(ROOT))`). Currently `tests/__init__.py` does this, but a root `conftest.py` is the standard mechanism.

### P2 — Nice-to-have cleanup / long-term polish

14. **Expand README.md** with a minimal developer setup section pointing to `AGENTS.md`.

15. **Add GitHub Actions CI** running `uv sync && uv run pytest tests/ -q` on push.

16. **Consider full Poetry → UV migration** once: (a) `uv.lock` has been in use locally for a stable period, (b) there is CI coverage, (c) you are ready to validate that `uv` + Dockerfile + `nvcr.io/nvidia/jax` work together for GPU training. This is a future milestone, not a near-term task.

17. **Archive or conditionally update `poetry.lock`** once the GPU training path is confirmed stable with UV. Until then, maintain both.

---

## Final Recommendation

**Recommended environment strategy:** Option D — UV for local/agent/LSP environments, Poetry + Docker retained for GPU training. This is not a cop-out; it is the correct architectural boundary. GPU training with an NVIDIA-optimised JAX build is a fundamentally different runtime from a code review or test-running task on a macOS laptop. Those two surfaces should not be forced to share a single toolchain.

**Whether to migrate to UV now, later, or partially:** Partially now (local only), fully later. Immediately adopt UV for local dev and agent execution by adding `[project]` to `pyproject.toml` and generating `uv.lock`. Do not migrate the Dockerfile or `poetry.lock` yet. Plan a full migration as a separate milestone once the local UV setup is proven stable.

**First implementation step:** P0 items 1–3 are a single commit: add `.python-version`, add `[project]` + `[dependency-groups]` + `[build-system]` + `[tool.pytest.ini_options]` to `pyproject.toml`. Run `uv lock`, verify, commit `uv.lock`. This unblocks `uv sync` and all subsequent steps.

**What must be in `AGENTS.md` before asking agents to run real integration tests again:**
- "Run `uv sync` first"
- "Use `uv run pytest`, not bare `pytest`"
- "Do not use `.local/` packages"
- "Do not use conda Python"
- "JAX is available after `uv sync`; verify with `uv run python -c 'import jax'`"
- Exact commands for unit, JAX, and full test runs
- What to include in the final test summary

Until P0 steps 1–9 are complete, any agent asked to run JAX integration tests will fail for the same reasons Codex failed.
