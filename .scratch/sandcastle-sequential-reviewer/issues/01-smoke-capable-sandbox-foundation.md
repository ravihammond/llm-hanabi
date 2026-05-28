Status: ready-for-agent
Type: AFK

# Smoke-Capable Sandcastle Sandbox Foundation

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Create the v1 Sandcastle foundation that proves the container, Codex auth, GitHub auth, logging, and smoke workflow work before real autonomous issue work is attempted.

This slice should preserve the proven operational behavior from the old simple-loop setup while keeping the official `createSandbox` direction for the new runner. It should add the read-only smoke prompt, smoke CLI mode, live stdout option, iteration parsing, Docker image build-if-missing behavior, GitHub token discovery, Codex auth mount/copy, and the hardened CPU-only Docker image needed for later real runs.

The smoke path must be end-to-end runnable and must not select GitHub issues or modify repository state.

## Acceptance criteria

- [ ] `npm run sandcastle -- --smoke` uses the active `.sandcastle` setup and runs a bounded read-only smoke prompt.
- [ ] `npm run sandcastle -- --smoke --stdout` streams live output.
- [ ] `npm run sandcastle -- --smoke --iterations 3` runs three smoke iterations without relying on the normal completion signal.
- [ ] The runner builds `sandcastle:llm-hanabi` if missing and prints a manual rebuild reminder if it already exists.
- [ ] The Docker provider receives `GH_TOKEN`, `CODEX_HOME=/home/agent/.codex`, `JAX_PLATFORMS=cpu`, `MUJOCO_GL=osmesa`, `PYGAME_HIDE_SUPPORT_PROMPT=1`, and `WANDB_MODE=disabled`.
- [ ] The sandbox mounts `~/.codex-shared` read-only and copies only `auth.json`, `config.toml`, optional `AGENTS.md`, and optional `rules` into `/home/agent/.codex`.
- [ ] No Codex skills, sessions, history, caches, plugins, memories, logs, or database state are copied into the sandbox.
- [ ] The smoke prompt verifies `pwd`, `git status --short`, `codex login status`, `gh auth status`, `/tmp` write/read, Codex auth, GitHub auth, and clean repo behavior.
- [ ] The Dockerfile keeps `node:22-bookworm`, installs GitHub CLI, Codex CLI, uv from the official uv image, uv-managed Python 3.11, and the conservative CPU/headless scientific library baseline.
- [ ] The Dockerfile uses conflict-safe UID/GID alignment and pre-creates needed agent directories such as `/home/agent/.codex` and `/home/agent/.config`.
- [ ] `.sandcastle/.gitignore` ignores `.env`, `logs/`, `worktrees/`, and `artifacts/`.
- [ ] `.sandcastle/CODING_STANDARDS.md` is not changed.

## Blocked by

None - can start immediately.
