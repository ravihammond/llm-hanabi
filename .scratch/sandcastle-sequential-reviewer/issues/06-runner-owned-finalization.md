Status: ready-for-agent
Type: AFK

# Runner-Owned Finalization

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Implement runner-owned finalization after a valid structured review result. Agents must never push branches, post GitHub comments, close issues, merge, create PRs, or edit labels. The runner alone should perform the durable handoff and issue state transition.

For approved verdicts, the runner should push the deterministic branch to origin, post the final issue comment from the generated summary, and close the issue as completed. For blocked verdicts, the runner should post the blocked summary, leave the issue open, avoid pushing by default, and stop the current invocation.

## Acceptance criteria

- [ ] Implementer, reviewer, and extractor prompts all forbid pushing, commenting, closing, merging, PR creation, and label edits.
- [ ] On approved verdict, the runner validates final conditions before any push or closure.
- [ ] On approved verdict, the runner pushes `sandcastle/issue-{number}` to `origin`.
- [ ] On approved verdict, the runner posts `summary.md` with `gh issue comment <number> --body-file summary.md`.
- [ ] On approved verdict, the runner closes with `gh issue close <number> --reason completed`.
- [ ] On blocked verdict, the runner posts the blocked summary, leaves the issue open, does not push by default, does not close, and stops the invocation.
- [ ] The final issue comment includes remote branch name when pushed, commit SHAs/summaries, checks run, skipped checks, artifact paths, log paths, PRD notes, artifact policy, blockers if any, and closure rationale.
- [ ] The runner prints a concise terminal summary: selected issue, branch, implementer commits, reviewer commits, checks, artifact paths, log paths, push status, comment status, closure status, and stop reason.
- [ ] Approved closed issues naturally disappear from later selection because selection uses open `ready-for-agent` issues.
- [ ] The runner does not edit labels in any finalization path.
- [ ] The runner does not auto-merge to main and does not create a PR.

## Blocked by

- `.scratch/sandcastle-sequential-reviewer/issues/05-review-extraction-and-artifacts.md`
