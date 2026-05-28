Status: ready-for-agent
Type: AFK

# Constrained Reviewer Phase

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Add a separate Codex reviewer phase that runs after a successful implementer commit on the same sandbox and branch. The reviewer should act as an active backpressure gate: inspect the issue, linked PRD/context, branch diff, commits, tests, artifact policy, and verification requirements; make constrained repair edits when needed; and commit reviewer repairs when it changes code.

The reviewer must not broaden the issue, start unrelated requirements, push, comment, close, merge, create PRs, or edit labels. Its output should be clear enough for the later extractor to produce a structured verdict.

## Acceptance criteria

- [ ] Reviewer runs only when the implementer produced at least one commit.
- [ ] Reviewer runs as a fresh separate Codex run, not a continuation of the implementer conversation.
- [ ] Reviewer uses `gpt-5.4` with high reasoning effort and the same sandbox, branch, auth, and environment as the implementer.
- [ ] Review prompt receives issue metadata, linked PRD/context, branch name, commit summaries, and diff context.
- [ ] Reviewer is allowed to make constrained repairs: correctness fixes, test additions/repairs, verification-failure fixes, flakiness tightening, and small clarity/maintainability improvements needed for acceptance.
- [ ] Reviewer is forbidden from expanding ticket scope, broad unrelated refactors, scientific/algorithmic intent changes not required by the issue, pushes, comments, issue closure, label edits, merges, and PR creation.
- [ ] Reviewer follows staged verification: cheap syntax/import sanity check, focused changed-area tests, broader non-JAX or JAX/full-suite escalation based on touched surface.
- [ ] Reviewer does not run long training/evaluation, W&B-backed runs, heavy downloads, or artifact-producing commands unless explicitly authorized by the issue.
- [ ] Reviewer treats flaky/stochastic tests as defects to reduce, using deterministic seeds, bounded fixtures, explicit tolerances, and stable invariant/property checks.
- [ ] Reviewer inspects committed and uncommitted changes for disallowed artifacts and blocks ambiguous or disallowed artifact status.
- [ ] Reviewer commits repair changes if it modifies code or tests.
- [ ] Reviewer stdout includes a clear handoff describing findings, changes, checks run, skipped checks, blockers, PRD notes, and artifact policy for the extractor.

## Blocked by

- `.scratch/sandcastle-sequential-reviewer/issues/03-tdd-implementer-phase.md`
