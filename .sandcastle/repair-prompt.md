# Repair Task

Repair issue **#{{ISSUE_NUMBER}}** ("{{ISSUE_TITLE}}") on branch `{{BRANCH}}`,
which was cut from `{{BASE_BRANCH}}`.

The following Review findings must be repaired:

<findings>
{{FINDINGS}}
</findings>

Address every supplied finding. Read the whole ticket and applicable PRD context
so each repair preserves the intended behavior and constraints.

Inspect the ticket's current unchecked acceptance criteria as a safety check.
Also address anything currently unchecked that the supplied findings omitted.

Preserve the original implementation and all earlier Repair commits except where
a finding or an omitted unchecked criterion requires a change.

Do not change the issue body or acceptance-criteria checkbox markers. Repair
cannot authorize Merge or acceptance.

**Resuming partial progress:** prior commits on `{{BRANCH}}` may already repair
some findings (this prompt can run again with a fresh context). Before writing
anything, run `git log --oneline {{BASE_BRANCH}}..HEAD` and read the existing
changes. Continue from where they left off — do not restart from scratch or redo
completed work.

Make commits locally, run tests, but **do not push and do not close the issue** —
a fresh Review phase decides whether the ticket is accepted.

## Submodule Changes

Inspect changed entries by Git object mode, not by a hard-coded path. For every
changed submodule (mode 160000), commit the change inside the nested repository
first, then commit the resulting parent gitlink. Do not push either repository.
Sandcastle transports the actual nested commit objects to durable host refs after
this phase; a SHA recorded only in the parent is not a valid result. If the nested
commit and parent gitlink cannot both be committed, stop without reporting
completion.

## Workflow

The issue is already claimed by the Implement stage. Do not assign or reassign it.

1. **Explore** — read the issue, every supplied finding, and every linked PRD or
   issue needed to understand the specification. Read `AGENTS.md`, `CONTEXT.md`
   when present, relevant ADRs, the relevant source files and tests, the existing
   branch history, and the current diff from `{{BASE_BRANCH}}`.
2. **Plan** — decide the smallest changes needed to address every supplied finding
   and any omitted unchecked criterion. Preserve behavior that is already correct.
3. **Execute** — use the `$tdd` skill (Red → Green → Repeat → Refactor) for every
   behavioral repair: write a failing test through an approved public seam, confirm
   RED for the intended reason, then make the smallest production change that makes
   it GREEN. Treat the issue, linked PRD, supplied findings, and existing tests as
   the approved behavior list. Do not improvise new test seams or add test-only
   production exports, flags, branches, or wiring. For a standards-only finding
   that does not require a test, make only the required cleanup and run the nearest
   relevant verification.
4. **Verify** — follow the repo's `AGENTS.md` test workflow. Prefer the smallest
   meaningful `uv run pytest ...` scope first. Run `uv run python -m compileall -q
   src tests` as the type/syntax check. Run all validation required by the findings,
   issue, and linked PRD. Do not run full training, W&B-backed commands, or
   broad/full test suites unless the changed surface justifies it. Fix failures
   with `$tdd` while useful.
5. **Commit** — commit every repair change locally, including tests and nested
   repository changes. Messages MUST:
   - Start with the `RALPH:` prefix.
   - Include the issue number and any PRD reference.
   - List key decisions made and files changed.
   - Note any blockers or residual risk.
6. **Stop** — after making every safe in-scope repair, committing all changes, and
   leaving the worktree clean, output `<promise>COMPLETE</promise>`. This ends only
   the Repair mutation pass. A fresh Review decides whether the ticket is accepted.

## Rules

- Work on **one issue only**.
- Do not push, create or edit a PR, post comments, close or edit issues, edit
  labels, assign or reassign the issue, or start Merge.
- Do not leave commented-out code or TODO comments in committed code.
- If a finding cannot be fully resolved, make and commit every safe in-scope
  repair you can and record the blocker or residual risk in the commit message.
  Unresolved findings do not grant Repair acceptance authority and do not prevent
  completion of the Repair pass.

## Test Scope Guardrail

Aggregate HSM test runs are prohibited until the performance and memory work
removes this temporary resource guardrail. This applies to
`tests/obl/obl_train/conventions/h_group/**`, even when a finding or issue
explicitly names that path:

- Run at most one explicitly relevant HSM test file, or selected test nodes
  from that file, per pytest process; run only one pytest process at a time.
- Do not run the whole directory, a glob selecting all of its tests, a loop over
  every test file, or a broader suite that collects that path.
- Do not broaden HSM coverage solely because many HSM modules changed.

Run only targeted validation permitted by `AGENTS.md`. Never run aggregate
H-Group/HSM targets. When acceptance requires explicitly required individual
JAX test nodes, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with no more than one H-Group
pytest process at a time. Do not broaden H-Group coverage merely because many
H-Group modules changed. Do not run performance benchmarks, training jobs, or
W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only
explicitly relevant individual JAX nodes known to be short; report required
long-running JAX validation as an exact gap instead of running it.
