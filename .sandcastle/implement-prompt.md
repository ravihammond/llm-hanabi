# Implementation Task

Implement issue **#{{ISSUE_NUMBER}}**
("{{ISSUE_TITLE}}") on branch `{{BRANCH}}`.

Pull in the issue with `gh issue view {{ISSUE_NUMBER}} --comments`. If it has a
parent PRD, pull that in too. Only work on this issue.

Implement or finish the entire ticket. Every acceptance criterion that is `[ ]`
when Implement begins, including every clause of a compound criterion, is
mandatory implementation work.

Before editing, create an internal completion ledger that preserves the ordinal
and exact text of every initially unchecked criterion and splits each compound
criterion into its individual clauses. A ledger entry is complete only when
every clause is implemented and direct implementation and validation evidence
supports it.

Treat existing `[x]` criteria as the accepted regression baseline: preserve
their behavior, but do not redo them solely to reassess their acceptance.
Do not change the issue body or any acceptance-criteria checkbox marker.

**Resuming partial progress:** prior commits on `{{BRANCH}}` may already
partially implement this issue (this prompt can run again with a fresh context).
Before writing anything, run `git log --oneline {{BASE_BRANCH}}..HEAD` and read
the existing changes. Commit messages are navigation hints, not completion
evidence: verify the current tree and tests against every ledger entry, continue
from valid progress, and do not restart or redo completed work.

Make commits locally, run tests, but **do not push and do not close the issue** —
a separate reviewer phase handles that.

## Submodule Handoff

Inspect changed entries by Git object mode, not by a hard-coded path. For every
changed submodule (mode 160000), commit the change inside the nested repository
first, then commit the resulting parent gitlink. Do not push either repository.
Sandcastle transports the actual nested commit objects to durable host handoff
refs after this phase; a SHA recorded only in the parent is not a valid handoff.
If the nested commit and parent gitlink cannot both be committed, stop without
reporting completion.

## Workflow

**Claim** — before any other issue work, assign the ticket to
yourself:

`gh issue edit {{ISSUE_NUMBER}} --add-assignee @me`

The assignee is the claim. If claiming fails, stop without
working on the issue.

1. **Explore** — read the issue, every initially unchecked criterion, and the
   parent PRD if referenced. Build the completion ledger described above, then
   read the relevant source files, tests, branch history, and current diff.
2. **Plan** — determine the smallest coherent changes needed to complete every
   ledger entry. Order dependent work and preserve behavior that is already
   correct.
3. **Execute** — for each behavioral ledger entry, use the `$tdd` skill
   (Red → Green → Repeat → Refactor): reproduce the required behavior with a
   failing test, implement it, and confirm it passes. Treat the GitHub issue,
   linked PRD, and existing tests as the approved behavior list; do not stop for
   user approval. Do not improvise new test seams merely to make testing easier.
4. **Verify** — follow the repo's `AGENTS.md` test workflow. Prefer the smallest
   meaningful `uv run pytest ...` scope first. Run `uv run python -m compileall -q
   src/rl src/hanabi_live src/willflame_interface tests` as the type/syntax check. Run every permitted validation explicitly
   required by the completion ledger, issue, and linked PRD. A failed, skipped,
   timed-out, or unexecuted required check is not passing evidence; fix every
   failure before completion. Do not run full training, W&B-backed commands, or
   prohibited broad test suites.
5. **Commit** — commit every implementation and test change locally. Messages MUST:
   - Start with the `RALPH:` prefix.
   - Include the issue number and any PRD reference.
   - Identify the ledger entries completed and their validation evidence.
   - List key decisions made and files changed.
6. **Stop** — `<promise>COMPLETE</promise>` describes the verified state of the
   whole ticket, not the end of a work pass. Before outputting it, reread the
   issue and completion ledger and confirm that every initially unchecked
   criterion and every clause is implemented, the accepted regression baseline
   remains preserved, every required permitted validation passes, every change
   is committed, and the worktree is clean. If any condition is false, continue
   working. Output `<promise>COMPLETE</promise>` only as the final output and
   never earlier. Do not start another issue.

## Rules

- Work on **one issue only**.
- Other than assigning the issue to yourself as the initial claim, do not push, create/edit PRs, post comments, close issues, or edit labels — the host and reviewer handle that.
- Do not leave commented-out code or TODO comments in committed code.
- Assume external prerequisites were satisfied before this run. Do not
  voluntarily stop, defer a ledger entry, report residual risk as completion,
  or end after partial progress. Continue until every completion condition is
  satisfied. Do not close or edit the issue.

## Test Scope Guardrail

Aggregate HSM, profiler, and verifier test runs are prohibited until the performance and memory work
removes this temporary resource guardrail. This applies to
`tests/obl/obl_train/conventions/h_group/**`,
`tests/obl/obl_train/hsm_profiler/**`, `tests/obl/obl_train/hgroup_verifier/**`,
`tests/src/rl/conventions/h_group/**`, `tests/src/rl/hsm_profiler/**`,
`tests/src/rl/hgroup_verifier/**`, and legacy profiler/capture files under
`tests/llm_hanabi/`, even when an issue explicitly
names that path:

- Run at most one explicitly relevant HSM, profiler, or verifier test file, or selected test nodes
  from that file, per pytest process; run only one pytest process at a time.
- Do not run the whole directory, a glob selecting all of its tests, a loop over
  every test file, or a broader suite that collects that path.
- Do not broaden HSM coverage solely because many HSM modules changed.

Run only targeted validation permitted by `AGENTS.md`. Never run aggregate
H-Group/HSM targets. When acceptance requires explicitly required individual
JAX test nodes, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with only one pytest process at a time. Do not broaden H-Group coverage merely because many
H-Group modules changed. Do not run performance benchmarks, training jobs, or
W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only
explicitly relevant individual JAX nodes known to be short. Required validation
must be satisfied by permitted checks or evidence applicable to the final
implementation; an unrun, skipped, timed-out, or failed validation is not
completion evidence.
