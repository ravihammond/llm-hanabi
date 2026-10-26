GitHub Issue number: {{ISSUE_NUMBER}}
Branch: {{BRANCH}} (cut from {{BASE_BRANCH}})

# Review Task

Act as the acceptance gate for the existing acceptance criteria that are `[ ]` when Review begins for issue #{{ISSUE_NUMBER}}. Review those criteria against repository standards, the issue, its linked PRD, and their required acceptance evidence.

Treat every existing `[x]` marker as final for this Sandcastle run: do not reassess it, uncheck it, or emit a finding for it. Never add, remove, rewrite, reorder, or split acceptance criteria, and never add new checklist items. You may use subagents to divide inspection work, but the lead reviewer remains responsible for every unchecked-criterion verdict, permitted checkbox edit, final re-fetch, and output decision.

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

Inspect the implementation relevant to the currently unchecked criteria for concrete violations of documented repository standards and local conventions. Standards and style findings are advisory: they never affect a checkbox, never keep a criterion unchecked, and never prevent `COMPLETE`. Report only concrete violations with the applicable standard and file or line; omit preferences, optional hardening, and speculative maintainability concerns.

## Spec

Evaluate only the existing acceptance criteria that are `[ ]` when Review begins. Verify each criterion's exact requirements and explicitly required acceptance evidence. Accept a criterion when its intended feature or invariant is materially implemented and directly supported by the available evidence. Do not require perfection, exhaustive proof, optional hardening, or a preferred design beyond the criterion's explicit requirements. Resolve reasonable ambiguity in favor of acceptance.

Implementation that expands beyond this ticket or overlaps, advances, or completes later tickets does not block acceptance and is not a finding. Do not review regressions to already checked criteria during this incremental Review.

The ticket defines the requirements of the currently unchecked criteria; the PRD supplies their applicable intent and constraints.

## Checkbox Reconciliation

Give every acceptance criterion that is `[ ]` when Review begins exactly one verdict:

- Change `[ ]` to `[x]` when the criterion is materially complete.
- Leave `[ ]` unchanged when an explicit required part remains materially incomplete or incorrect.

Existing `[x]` markers must remain unchanged. The only permitted checkbox transition is `[ ]` → `[x]`. Once the intended outcome and explicitly required evidence are satisfied, check the criterion even if minor imperfections, advisory Standards findings, or later cleanup remain.

Change only the markers of existing acceptance criteria. Never add or delete a checklist item, and never change criterion text, ordering, or any other issue content. Every acceptance criterion that began this Review as `[ ]` and remains `[ ]` must have exactly one self-contained finding containing its ordinal and exact text, concrete failure reason, minimum required implementation outcome, and useful context or references.

The only findings that can block `COMPLETE` are existing acceptance criteria that began this Review as `[ ]` and remain `[ ]`.

Concrete Standards or style findings may be included as advisory findings when the output already contains at least one blocking Acceptance finding. Advisory findings never affect checkbox decisions and never prevent `COMPLETE`. Do not emit other non-checklist findings, including findings for overscope, overlap with later tickets, regressions to checked criteria, optional hardening, architectural preferences, or unrelated defects.

Deterministic checks explicitly required by a currently unchecked acceptance criterion are part of this Review. Follow `AGENTS.md`. Never run aggregate H-Group/HSM targets. When a currently unchecked criterion explicitly requires an individual JAX test node, first run:

`uv run python -c "import jax; print('JAX:', jax.__version__)"`

Then run only those explicitly relevant nodes, with only one pytest process at a time. Do not broaden H-Group coverage merely because many H-Group modules changed. Do not run performance benchmarks, training jobs, or W&B-backed commands.

Never run long-running or expensive JAX tests in Sandcastle. Run only explicitly required individual JAX nodes known to be short. A long-running, unavailable, or additional validation that Review would prefer is not by itself a finding; use permitted final-code evidence or existing applicable evidence instead.

A concrete failure of validation explicitly required by a currently unchecked criterion is an Acceptance finding. Missing additional validation not explicitly required by that criterion does not block acceptance.

# Output Protocol

Return exactly one protocol outcome with no surrounding prose.

Return the completion outcome whenever:

- every existing acceptance criterion is `[x]`;
- re-fetching confirms that no existing `[x]` marker was changed to `[ ]`; and
- re-fetching confirms that no acceptance criterion or checklist item was added, removed, rewritten, reordered, or split.

Standards and style findings never prevent this outcome. When every existing acceptance criterion is `[x]`, omit all advisory findings and output `COMPLETE`.

Re-fetch the ticket after editing it and confirm its markers match the verdicts.
Then output exactly:

<promise>COMPLETE</promise>

Otherwise output exactly one non-empty block:

<findings>
1. [Acceptance #N: "exact criterion text"] Failure: every explicit requirement of this currently unchecked criterion that remains materially incomplete, with concrete evidence (`path:line`, failing explicitly required test or command, or observed output). Required outcome: the minimum outcome needed to complete the criterion. Verify: the explicitly required or nearest targeted validation.
2. [Standards] Advisory: the concrete documented Standards or style violation and evidence (`path:line`). Recommended outcome: the focused correction.
</findings>

Write each numbered finding as one compact paragraph, normally 3–6 sentences. List all blocking Acceptance findings first, followed by any advisory Standards findings. Include enough concrete evidence for the next agent to implement the missing requirement without rediscovering it. For a compound criterion, identify each explicit materially incomplete clause. Do not include optional improvements, alternative designs, broader interpretations, regressions to checked criteria, overscope, or defects outside the currently unchecked criteria.

Every acceptance criterion that began this Review as `[ ]` and remains `[ ]` appears exactly once. No acceptance criterion that began as `[x]` appears in the findings. Standards findings are optional and advisory, and may appear only when at least one blocking Acceptance finding exists. Review never changes `[x]` to `[ ]`, never adds a checklist item, never outputs both outcomes, and adds no surrounding prose. When every existing acceptance criterion is `[x]`, output only `<promise>COMPLETE</promise>`, even if advisory Standards findings were identified. A missing checklist or failure to update or re-fetch it prevents `COMPLETE`. There is no `BLOCKED` outcome.

Resource guardrail: HSM, profiler, and verifier validation selects only one
explicit test file or nodes from that file per pytest process. Run only one
pytest process at a time. This applies to both old and new paths listed in
`AGENTS.md`; never collect these groups through a directory, glob, file loop,
or broad suite. Source scans enumerate `src/rl`, `src/hanabi_live`,
`src/willflame_interface`, and tests instead of retired source roots.
