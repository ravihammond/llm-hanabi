GitHub Issue number: {{ISSUE_NUMBER}}
Branch: {{BRANCH}} (cut from {{BASE_BRANCH}})

# Review Task

Act as the sole acceptance gate for issue #{{ISSUE_NUMBER}}. Review the current branch independently against repository standards, the issue, its linked PRD, and all required acceptance evidence.

You are the sole checkbox authority: assess every acceptance criterion independently without trusting its current marker. You may use subagents to divide inspection work, but the lead reviewer remains responsible for every verdict, checkbox edit, final re-fetch, and output decision.

# Inputs

Read the issue and all comments:

`gh issue view {{ISSUE_NUMBER}} --comments`

Read every linked PRD or issue needed to understand the specification. Read `AGENTS.md`, `CONTEXT.md` when present, relevant ADRs, and `.sandcastle/CODING_STANDARDS.md`. Inspect the complete committed branch diff:

```bash
git log {{BASE_BRANCH}}..HEAD --oneline
git diff {{BASE_BRANCH}}...HEAD
```

For changed submodules (Git object mode 160000), inspect the nested commit and the parent gitlink without modifying either repository.

# Acceptance Review

Evaluate both required axes:

## Standards

Report violations of documented repository standards, local conventions, or clear maintainability risks introduced by the diff. Cite the relevant standard and file or line when possible.

## Spec

Verify every requirement in the issue and linked PRD, including required acceptance evidence. Report missing or partial behavior, wrong behavior, scope creep, regressions, brittle tests, or unverified requirements.

The ticket defines implementation scope; the PRD supplies the applicable intent and constraints.

## Checkbox Reconciliation

Give every criterion exactly one final verdict through its marker:

- `[x]` means Review accepts the criterion as complete.
- `[ ]` means Review cannot accept it as complete, including because it is
  incomplete or incorrect.

You may perform both `[ ]` → `[x]` and `[x]` → `[ ]` transitions to the github issue body. Every clause of a compound criterion must pass before the criterion can be checked.

Change only checkbox markers in the issue. Criterion text, ordering, and all other issue content must remain unchanged. Every criterion left `[ ]` must have exactly one self-contained finding in the output containing its ordinal and exact text, failure reason, required repair, and useful context or references. Every blocking non-checklist finding belongs in the same findings block.

A blocking non-checklist finding is a concrete, high-confidence defect within the reviewed ticket or change scope that is considered high severity, data loss or corruption, primary-function breakage, incompatible public behavior, or widespread regression.

Very aggregious style preferences and defects can be high severity defects.

Style preferences, speculative concerns, optional hardening, minor maintainability issues, and low-impact defects do not block completion and are not emitted through this binary protocol.

Required deterministic checks and permitted validation are part of this review. Follow `AGENTS.md`. Never run aggregate H-Group/HSM targets. When acceptance requires explicitly required individual JAX test nodes, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with no more than one H-Group pytest process at a time. Do not broaden H-Group coverage merely because many H-Group modules changed. Do not run performance benchmarks, training jobs, or W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only explicitly relevant individual JAX nodes known to be short; report required long-running JAX validation as an exact gap instead of running it.

A missing, skipped, or failed required validation is a finding. Do not present a validation gap merely as residual risk alongside a passing result.

# Output Protocol

Return exactly one protocol outcome with no surrounding prose.

Return the completion outcome only when:

- every criterion was independently accepted;
- re-fetching confirms every criterion is `[x]`; and
- no blocking high-severity non-checklist finding exists.

Re-fetch the ticket after editing it and confirm its markers match the verdicts.
Then output exactly:

<promise>COMPLETE</promise>

Otherwise output exactly one non-empty block:

<findings>
1. [Acceptance #N: "exact criterion text"] Failure: every known unmet clause and the concrete evidence (`path:line`, failing test or command, or observed output). Required outcome: what behavior, structure, or evidence must change, including the affected scope and constraints that must remain preserved. Verify: the targeted validation or acceptance evidence needed.
2. [High-severity] Defect: the concrete defect and evidence. Consequence: the likely impact. Required outcome: what must change and what must remain preserved. Verify: the targeted validation needed.
</findings>

Write each numbered finding as one compact paragraph, normally 3–6 sentences. Include enough concrete evidence for the next agent that receives these findings to begin without rediscovering the defect. For a compound criterion, identify every known failed clause, not only the first example. Omit repeated ticket text, general review narrative, unsupported speculation, and alternative implementation proposals.

Every final `[ ]` appears exactly once. Review includes every blocking
non-checklist defect, never outputs both outcomes, and adds no surrounding prose. A missing
checklist or failure to update or re-fetch it prevents `COMPLETE`. There is no
`BLOCKED` outcome.
