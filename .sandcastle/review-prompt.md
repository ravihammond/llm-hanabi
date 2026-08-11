GitHub Issue number: {{ISSUE_NUMBER}}
Branch: {{BRANCH}} (cut from {{BASE_BRANCH}})

# Review Task

Act as the sole acceptance gate for issue #{{ISSUE_NUMBER}}. Review the current
branch independently against repository standards, the issue, its linked PRD,
and all required acceptance evidence.

This stage is completely read-only. Do not edit files, stage files, create
commits, or perform repairs. Do not push, create or edit a PR, post comments,
close or edit issues, or edit labels.

# Inputs

Read the issue and all comments:

`gh issue view {{ISSUE_NUMBER}} --comments`

Read every linked PRD or issue needed to understand the specification. Read
`AGENTS.md`, `CONTEXT.md` when present, relevant ADRs, and
`.sandcastle/CODING_STANDARDS.md`. Inspect the complete committed branch diff:

```bash
git log {{BASE_BRANCH}}..HEAD --oneline
git diff {{BASE_BRANCH}}...HEAD
```

For changed submodules (Git object mode 160000), inspect the nested commit and
the parent gitlink without modifying either repository.

# Acceptance Review

Evaluate both required axes:

## Standards

Report violations of documented repository standards, local conventions, or
clear maintainability risks introduced by the diff. Cite the relevant standard
and file or line when possible.

## Spec

Verify every requirement in the issue and linked PRD, including required
acceptance evidence. Report missing or partial behavior, wrong behavior, scope
creep, regressions, brittle tests, or unverified requirements.

Required deterministic checks and permitted validation are part of this review.
Follow `AGENTS.md`. Never run aggregate H-Group/HSM targets. When acceptance
requires explicitly required individual JAX test nodes, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with no more than one H-Group
pytest process at a time. Do not broaden H-Group coverage merely because many
H-Group modules changed. Do not run performance benchmarks, training jobs, or
W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only
explicitly relevant individual JAX nodes known to be short; report required
long-running JAX validation as an exact gap instead of running it.

A missing, skipped, or failed required validation is a finding. Do not present a
validation gap merely as residual risk alongside a passing result.

# Output Protocol

Return exactly one protocol outcome with no surrounding prose.

When Standards and Spec have no findings, all required acceptance validation
has passed, there are no unresolved validation gaps, and the worktree remains
clean, output exactly:

<promise>COMPLETE</promise>

Otherwise output every actionable finding, ordered by severity, in exactly one
non-empty block:

<findings>
1. [Standards or Spec] Describe the problem, cite its evidence, and state the
   required repair.
2. ...
</findings>

Do not output both outcomes. There is no `BLOCKED` outcome. Anything preventing
acceptance must be included as a finding for Repair.
