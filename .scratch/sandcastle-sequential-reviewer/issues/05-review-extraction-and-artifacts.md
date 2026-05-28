Status: ready-for-agent
Type: AFK

# Review Extraction and Local Artifacts

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Add a read-only extraction phase that runs after the reviewer and converts reviewer stdout plus runner metadata into a validated structured review result. The extractor must be a fresh Codex run in the same sandbox and branch, but it must not edit files or run commands.

The runner should parse the extractor's `<review_result>{...}</review_result>` stdout block locally, validate required fields and approval rules, retry extraction up to three attempts with validation feedback, and write local per-issue artifacts.

## Acceptance criteria

- [ ] A dedicated review extraction prompt file exists.
- [ ] The extraction prompt forbids editing files, running commands, pushing, commenting, closing, merging, creating PRs, and editing labels.
- [ ] The extractor receives issue metadata, linked PRD/context if available, branch name, implementer commit SHAs/summaries, reviewer commit SHAs/summaries, changed-file/diff summary if available, reviewer stdout, log paths, required schema, and retry feedback when applicable.
- [ ] The extractor must emit exactly one `<review_result>{...}</review_result>` block.
- [ ] The runner parses extractor stdout locally because `sandbox.run(...)` does not expose `Output.object(...)` in the installed API.
- [ ] The structured schema includes `verdict`, `summary`, `checksRun`, `skippedChecks`, `blockers`, `prdNotes`, `artifactPolicy`, `remoteBranchReady`, and `issueComment`.
- [ ] Approved verdicts require non-empty summary, non-empty checks or explicit skipped-check justification, empty blockers, non-empty issue comment, satisfied artifact policy, and remote-branch readiness.
- [ ] Blocked verdicts require non-empty blockers and a non-empty issue comment.
- [ ] Extraction retries are bounded to three attempts and include the validation error plus previous invalid output.
- [ ] Failed extraction after all retries fails closed: write failure artifacts if possible, leave the issue open, do not push, do not comment, do not close, and stop the invocation.
- [ ] Valid extraction writes `.sandcastle/artifacts/issue-{number}/review_result.json`, `summary.md`, and `verdict.txt`.
- [ ] `.sandcastle/artifacts/` is ignored by Git.

## Blocked by

- `.scratch/sandcastle-sequential-reviewer/issues/04-constrained-reviewer-phase.md`
