Status: ready-for-agent
Type: AFK

# Deterministic Ready Issue Selection and Branch Setup

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Add the real-mode runner path that selects one suitable GitHub issue, maps it to a deterministic branch, and creates a shared Sandcastle sandbox for that issue without yet completing the full implement/review/finalize workflow.

The runner should query open issues labeled `ready-for-agent`, sort by issue number ascending, skip explicitly blocked issues, skip obvious parent PRD/planning issues that link to implementation children, and choose the first suitable issue. It should create or reuse `sandcastle/issue-{number}`, gather issue body/comments and linked PRD context where possible, and pass that metadata as prompt args to later phases.

This slice establishes the core branch and issue-selection contract that all later slices depend on.

## Acceptance criteria

- [ ] Real mode defaults to `--iterations 1`.
- [ ] `--iterations N` is parsed and validated as a positive integer.
- [ ] Real mode lists open GitHub issues with label `ready-for-agent`, not `Sandcastle`.
- [ ] Issue selection is deterministic by locally sorting issue numbers ascending.
- [ ] Explicitly blocked issues are skipped.
- [ ] Obvious parent PRD/planning issues with linked implementation children are skipped.
- [ ] If no suitable issue exists, the runner stops with a clear message and does not create a sandbox.
- [ ] For a selected issue, the runner creates or reuses branch `sandcastle/issue-{number}`.
- [ ] The runner uses `createSandbox({ branch, sandbox: docker(...), hooks, copyToWorktree: [] })`.
- [ ] Real-mode sandbox setup copies Codex auth and runs `uv sync --locked` after auth setup.
- [ ] Smoke mode continues to skip issue selection and dependency sync.
- [ ] The runner does not use `branchStrategy: { type: "merge-to-head" }` for real ticket work.
- [ ] The runner does not push, comment, close, merge, create PRs, or edit labels in this slice.

## Blocked by

- `.scratch/sandcastle-sequential-reviewer/issues/01-smoke-capable-sandbox-foundation.md`
