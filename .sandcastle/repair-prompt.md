# Implement Task

Fully implement issue **#{{ISSUE_NUMBER}}** ("{{ISSUE_TITLE}}") on branch `{{BRANCH}}`,
which was cut from `{{BASE_BRANCH}}`.

The following things must be fully implemented from the <todo-list>:

<todo-list>
{{FINDINGS}}
</todo-list>

You must completely and correctly implement everything listed in the <todo-list>. An item is resolved only when every clause is implemented, the reported failure no longer exists, and direct implementation and validation evidence supports it. Read the whole ticket and applicable PRD context so every change aligns with the ticket and PRD.

You may use subagents when useful, while remaining responsible for coordinating their work and completing every requirement.

Treat cited files and examples as confirmed instances, not necessarily the full scope. Find and fix the underlying cause and every equivalent production path. Do not substitute renaming, forwarding wrappers, aggregate facades, or structural name/count checks for the architecture or behavior the criterion requires.

Inspect the ticket's current acceptance-criteria checkboxes. Before editing, create an internal completion ledger that preserves the original identifier and text of every supplied <todo-list> item, splits every compound item into its individual clauses, and adds every currently unchecked criterion. Currently checked criteria are not implementation work items: do not add them to the ledger, re-audit them, reimplement them, or seek new evidence for them. Preserve them while completing the ledger. Never merge, omit, deprioritize, or mark a ledger entry complete without direct implementation and validation evidence.

Do not change the Github issue body or acceptance-criteria checkbox markers.

**Resuming partial progress:** before writing anything, run `git log --oneline {{BASE_BRANCH}}..HEAD` and inspect the existing changes. Commit messages are navigation hints, not completion evidence: verify the current tree and tests against every unfinished ledger entry, understand why those entries did not pass Review, and continue from valid progress without restarting or redoing completed work.

Make commits locally, run tests, but **do not push and do not close the issue** — a fresh Review phase decides whether the ticket is accepted.

## Submodule Changes

Inspect changed entries by Git object mode, not by a hard-coded path. For every changed submodule (mode 160000), commit the change inside the nested repository first, then commit the resulting parent gitlink. Do not push either repository. Sandcastle transports the actual nested commit objects to durable host refs after this phase; a SHA recorded only in the parent is not a valid result. Before changing a submodule, verify that both the nested commit and parent gitlink can be committed.

## Workflow

1. **Explore** — read the issue, every required <todo-list> item, and every linked PRD or issue needed to understand the specification. Read `AGENTS.md`, `CONTEXT.md` when present, relevant ADRs, the relevant source files and tests, the existing branch history, and the current diff from `{{BASE_BRANCH}}`.
2. **Plan** — determine the smallest coherent causal changes needed to close every ledger entry for this ticket. Order dependent work, preserve behavior that is already correct, and avoid unrelated cleanup, mass-generated rewrites, or broad architectural replacement unless a criterion requires them.
3. **Execute** — for each behavioral ledger entry, use the `$tdd` skill through an existing approved public or integration seam: reproduce the exact failure, reuse an existing test when possible, confirm RED for the intended reason, implement the behavior, and confirm GREEN. Treat the issue, linked PRD, and existing tests as the approved behavior list; do not stop for user approval. Do not add test-only production seams or use symbol, name, count, or report-shape assertions to prove semantic behavior. For a standards-only entry, make the required cleanup and run the nearest deterministic check.
4. **Verify** — follow the repo's `AGENTS.md` test workflow. Prefer the smallest meaningful `uv run pytest ...` scope first. Run `uv run python -m compileall -q src/rl src/hanabi_live src/willflame_interface tests` as the syntax check. Run every permitted validation required by the completion ledger, issue, and linked PRD. Every required check must pass; a failed, skipped, timed-out, or unexecuted check is not passing evidence. Fix every failure before completion. Rerun each exact reproduction, the nearest affected regression tests, and inspect the final diff for regressions and unrelated scope.
5. **Commit** — commit every implementation change locally, including tests and nested repository changes. Messages **must**:
     - Include the issue number and any PRD reference.
     - Identify the ledger items completed and the validation evidence for them.
     - List key decisions made and files changed.
6. **Stop** — `<promise>COMPLETE</promise>` describes the verified state of the whole ticket, not the end of a work pass. Before outputting it, reread the original <todo-list> and completion ledger and confirm that every supplied item and clause is resolved, every initially unchecked criterion is implemented, no initially checked criterion was knowingly regressed by the changes made in this phase, every required permitted validation passes, no required test or evidence was weakened, every change is committed, and the worktree is clean. If any condition is false, continue working; do not end after partial progress. Output `<promise>COMPLETE</promise>` only as the final output and never earlier. Do not start another issue.

## Rules

- Work on **one issue only**.
- Do not push, create or edit a PR, post comments, close or edit issues, edit labels, assign or reassign the issue, or start Merge. Other agents will handle that.
- Do not leave commented-out code or TODO comments in committed code.
- Never delete, weaken, skip, or replace an existing behavioral test or required evidence merely to make a finding disappear. Replace it only after proving equivalent coverage through an approved public or integration seam.
- Do not substitute generated inventories, names, counts, or report shapes for required semantic behavior. Generated evidence must be deterministic and idempotent; run its generator twice and confirm the second run leaves no diff.
- Assume external prerequisites were satisfied before this run. Do not voluntarily stop, defer a ledger entry, report residual risk as completion, or end after partial progress; continue until every completion condition is satisfied. Do not close the issue.

## Test Scope Guardrail

Aggregate HSM, profiler, and verifier test runs are prohibited until the performance and memory work
removes this temporary resource guardrail. This applies to
`tests/obl/obl_train/conventions/h_group/**`,
`tests/obl/obl_train/hsm_profiler/**`, `tests/obl/obl_train/hgroup_verifier/**`,
`tests/src/rl/conventions/h_group/**`, `tests/src/rl/hsm_profiler/**`,
`tests/src/rl/hgroup_verifier/**`, and legacy profiler/capture files under
`tests/llm_hanabi/`, even when a finding or issue
explicitly names that path:

- Run at most one explicitly relevant HSM, profiler, or verifier test file, or selected test nodes from that file, per pytest process; run only one pytest process at a time.
- Do not run the whole directory, a glob selecting all of its tests, a loop over every test file, or a broader suite that collects that path.
- Do not broaden HSM coverage solely because many HSM modules changed.

Run only targeted validation permitted by `AGENTS.md`. Never run aggregate
H-Group/HSM targets. When acceptance requires explicitly required individual
JAX test nodes, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with only one pytest process at a time. Do not broaden H-Group coverage merely because many
H-Group modules changed. Do not run performance benchmarks, training jobs, or
W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only explicitly relevant individual JAX nodes known to be short. Required validation must be satisfied by permitted checks or evidence applicable to the final implementation; an unrun, skipped, timed-out, or failed validation is not completion evidence.
