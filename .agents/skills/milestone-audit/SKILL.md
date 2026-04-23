---
name: milestone-audit
description: Run the repo's milestone audit workflow when the user explicitly invokes $milestone-audit to infer or confirm the implementation plan, resolve the milestone in a second step when needed, use the bundled canonical prompt assets, and drive the audit artifact flow into agent-docs/.
---

# Milestone Audit

Use this skill only on explicit invocation via `$milestone-audit`.

## Trigger and Scope

Run this workflow when the user wants a milestone completion audit for this
repository. Treat it as a read-only audit unless the user explicitly asks for
code changes.

## Input Policy

Extract any explicit implementation-plan path or milestone name from the user
request first. Do not ask about models, sandbox policy, output locations, or
supporting docs.

## Discovery-First Behavior

Infer the likely implementation plan and milestone before asking questions.
When deterministic helper scripts are available under `scripts/`, use them
instead of improvising discovery or artifact preparation in free-form text.
Run `discover_targets.py` first, then `resolve_selection.py` to determine
whether the discovery result is already usable or needs clarification.

## Clarification Behavior

Ask only about the unresolved target, one thing at a time.

- If the implementation plan is explicit or discovery can auto-select it, do
  not ask about the plan.
- If the plan is ambiguous, ask only for the plan first.
- After the user picks a plan, re-run milestone discovery for that concrete
  plan and either auto-select the milestone or ask only for the milestone.
- Use native picker UI when available; otherwise fall back to the
  helper-generated numbered plain-text choice list without rewriting the
  options.

## Artifact Policy

Keep runtime artifacts in the run directory workflow under `.codex-runs/`.
Write the durable final audit markdown to `agent-docs/audits/`.

## Execution Policy

Follow this sequence:

1. Resolve explicit inputs from the user request.
2. Run `discover_targets.py`.
3. Run `resolve_selection.py` on the discovery result.
4. Confirm only the currently unresolved plan or milestone choice.
5. If the user picked a plan, re-run `resolve_selection.py` so it can
   re-discover milestones for that plan.
6. Run `prepare_run.py` with the finalized selection.
7. Run `render_generator_input.py` to create the runtime wrapper around the
   canonical prompt assets.
8. Run `run_prompt_generation.py`.
9. Only if prompt generation succeeds, run `run_final_audit.py`.
10. Return the durable audit path and run directory path.

If prompt generation or final audit fails, surface the manifest path and
failure reason rather than improvising recovery steps.

## Runtime Defaults

Use the normal workflow defaults for real milestone audits:

- prompt generation: `gpt-5.4` with `medium` reasoning
- final audit: `gpt-5.4` with `xhigh` reasoning

Live smoke tests may override those settings, but only through tightly scoped
test harness bootstrap. Do not weaken the normal workflow defaults just to make
live smoke cheaper.

## Prompt Asset Rule

Treat the files in `assets/` as canonical source materials. The current
Codex-facing generator prompt is the repo-approved two-input asset; it is not a
historical placeholder that needs to be preserved separately. Runtime context belongs
in generated wrapper artifacts only.

## Fallback Rule

If picker UI is unavailable or fails, present concise numbered options for the
remaining unresolved plan or milestone selection exactly as rendered by
`resolve_selection.py`, then continue from the user's reply.
