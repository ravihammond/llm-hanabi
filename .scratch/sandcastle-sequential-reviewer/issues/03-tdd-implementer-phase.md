Status: ready-for-agent
Type: AFK

# TDD Implementer Phase

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Wire the selected issue into a dedicated Codex implementer phase and rewrite the implement prompt so code changes follow explicit test-driven development rules without depending on a `/tdd` skill inside the sandbox.

The implementer should read the selected issue and any linked PRD/context, implement only that issue, use vertical TDD slices, run appropriate verification before committing, and commit work to the deterministic issue branch. If the issue is blocked, already satisfied, underspecified, unsafe, or impossible under the workflow constraints, the implementer should not make speculative commits. It should instead emit a clear blocked/no-op handoff in stdout.

## Acceptance criteria

- [ ] The implementer runs as a separate Codex run on the shared issue sandbox and branch.
- [ ] The implementer uses `gpt-5.4` with high reasoning effort and `CODEX_HOME=/home/agent/.codex`.
- [ ] The implement prompt receives issue number, title, body, comments, linked PRD/context if available, and branch name from the runner.
- [ ] The implement prompt forbids GitHub comments, issue closure, label edits, pushes, PR creation, merges, and starting unrelated tickets.
- [ ] The implement prompt embeds TDD rules directly: one failing behavior test first, smallest correct implementation, repeat one vertical slice at a time, no all-tests-first workflow, public-interface tests preferred, avoid mocking internals, refactor only while green.
- [ ] The implement prompt requires PRDs to be read-only context and the selected issue to remain the binding scope.
- [ ] The implement prompt forbids long training/evaluation, W&B-backed runs, heavy downloads, and artifact-producing commands unless explicitly authorized by the issue.
- [ ] The implement prompt default-denies generated artifacts, experiment outputs, logs, checkpoints, W&B files, downloaded weights, and large binaries.
- [ ] The implementer commits completed work to `sandcastle/issue-{number}` when it has made changes.
- [ ] If `implement.commits.length === 0`, the runner stops immediately without reviewer, extractor, push, comment, close, merge, PR creation, or label edits.
- [ ] No-commit implementer stdout explains what was checked, why no commit was made, and what information or decision is needed.

## Blocked by

- `.scratch/sandcastle-sequential-reviewer/issues/02-deterministic-ready-issue-selection.md`
