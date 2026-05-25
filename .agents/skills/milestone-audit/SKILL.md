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
- Use the root-thread native `request_user_input` tool path for any
  clarification question.
- Ask at most two clarification questions total: one plan picker and one
  milestone picker.
- Use only the exact helper-provided options and descriptions.
- Do not render numbered plain-text fallback prompts.
- Do not ask the user to type a custom plan path or milestone label during the
  clarification flow.
- If the current Codex runtime cannot use `request_user_input`, run
  `diagnose_picker_runtime.py` as a standalone helper command first, persist
  the JSON and markdown diagnostics under
  `.codex-runs/milestone-audit/diagnostics/`, then stop and report the exact
  blocker plus the diagnostic artifact paths instead of falling back to
  free-form terminal input.

## Artifact Policy

Keep runtime artifacts in the run directory workflow under `.codex-runs/`.
Write the durable final audit markdown to `agent-docs/audits/`.

## Execution Policy

Follow this sequence:

1. Resolve explicit inputs from the user request.
2. Run `resolve_target.py` as a standalone `uv run python ...` command.
3. If the result is already resolved, continue immediately.
4. If the result contains one clarification question, call
   `request_user_input` with the helper-provided `request_user_input` payload
   from that question.
5. If the root thread cannot call `request_user_input`, run
   `diagnose_picker_runtime.py` as a standalone `uv run python ...` command,
   report its artifact paths and blocker summary, and stop without asking for
   arbitrary typed input.
6. If the user picked a plan, re-run `resolve_target.py` with the chosen
   `--plan-selection` so it can re-discover milestones for that plan.
7. If the user picked a milestone, re-run `resolve_target.py` with the chosen
   `--milestone-selection`.
8. Only continue once the target is fully resolved.
9. Run `prepare_run.py` with the finalized selection.
10. Run `render_generator_input.py` to create the runtime wrapper around the
   canonical prompt assets.
11. Run `run_prompt_generation.py`.
12. Only if prompt generation succeeds, run `run_final_audit.py`.
13. Return the durable audit path and run directory path.

Every helper-script invocation in this skill must be a single standalone
command such as `uv run python .agents/skills/milestone-audit/scripts/resolve_target.py ...`.
Do not use `zsh -lc`, do not chain helper commands with `&&`, `||`, or `;`,
and do not wrap helper execution in shell snippets just to print or concatenate
intermediate JSON.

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

## Explicit User Inputs

If the user already provided a concrete implementation-plan path or milestone
label in the initial request, pass it through the helper scripts as an explicit
selection. That is the only supported non-picker path. Do not invent new
free-form prompts later in the flow.
