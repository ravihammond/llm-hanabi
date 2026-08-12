# Repair Task

Repair issue **#{{ISSUE_NUMBER}}** ("{{ISSUE_TITLE}}") on branch `{{BRANCH}}`,
which was cut from `{{BASE_BRANCH}}`.

The following findings must be repaired:

<findings>
{{FINDINGS}}
</findings>

The supplied Review findings contain:

- every criterion Review left unchecked;
- every blocking non-checklist finding.
- every non-blocking non-checklist finding.

Address every supplied finding. Repair is the sole owner of mutations required
by these findings. Repair cannot authorize Merge or acceptance.

# Inputs

Read the issue and all comments:

`gh issue view {{ISSUE_NUMBER}} --comments`

Read every linked PRD or issue needed to understand the specification. Read
`AGENTS.md`, `CONTEXT.md` when present, relevant ADRs, the existing branch
history, and the current diff from `{{BASE_BRANCH}}`. Preserve the original
implementation and all earlier Repair commits except where a finding requires a
change.

Read the whole ticket and applicable PRD context, inspect the ticket's current
unchecked criteria, and also address anything currently unchecked that the
supplied findings omitted.

Do not change the issue body or acceptance-criteria checkbox markers.

# Repair Workflow

Use the `$tdd` skill for every behavioral finding. Treat the issue, linked PRD,
and existing public test seams as the approved behavior contract.

For each behavioral finding:

1. Add or update one focused test through an approved public seam.
2. Run it and confirm RED for the intended reason.
3. Implement the smallest production change that makes it GREEN.
4. Repeat for the next finding.

For a standards-only finding that does not require a test, make only the needed
cleanup and run the nearest relevant verification. Do not add test-only
production exports, flags, branches, or wiring.

For every changed submodule (Git object mode 160000), commit the nested change
before committing the parent gitlink. Do not push either repository.

# Validation

Run the targeted validation required by the findings, issue, PRD, and
`AGENTS.md`. Never run aggregate H-Group/HSM targets. When acceptance requires
explicitly required individual JAX test nodes, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with no more than one H-Group
pytest process at a time. Do not broaden H-Group coverage merely because many
H-Group modules changed. Do not run performance benchmarks, training jobs, or
W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only
explicitly relevant individual JAX nodes known to be short; report required
long-running JAX validation as an exact gap instead of running it.

If required validation fails, continue the TDD loop while useful. Make and
commit every safe in-scope repair you can; unresolved findings do not prevent
completion of the Repair pass.

# Commit and Completion

Commit every repair change locally, including tests and nested repository
changes. Leave the worktree clean. Do not push, create or edit a PR, post
comments, close or edit issues, edit labels, or start Merge.

Completion ends this Repair pass only. A fresh Review decides whether the ticket
is accepted. After making every safe in-scope repair, committing all changes,
and leaving the worktree clean, output exactly:

<promise>COMPLETE</promise>
