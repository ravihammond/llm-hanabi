# Generate a milestone-specific audit prompt

## Implementation plan
`{{IMPLEMENTATION_PLAN_PATH}}`

## Milestone to audit
`{{MILESTONE_SELECTION}}`

You are not performing the audit. You are generating the audit prompt that will later be given to an auditing agent.

Use the generic audit prompt template already in context as your model, structure, and standard of rigor.

Do **not** copy that template mechanically or character-for-character. You may customize the resulting prompt when the repository, implementation plan, architecture docs, milestone scope, or milestone-specific risks make adaptation useful. But the final prompt must still preserve the generic template’s substance, rigor, structure, and essential components.

## Your task
Generate one high-quality, milestone-specific audit prompt for the selected milestone.

## Requirements
1. Read the implementation plan and identify exactly what the selected milestone requires:
   - scope,
   - required implementation work,
   - required files/surfaces,
   - required tests,
   - success criteria,
   - dependencies,
   - and milestone-specific risks/failure modes.

2. Read the relevant architecture/spec docs needed to understand what that milestone is supposed to realize in substance. Do not rely only on the milestone bullet list if deeper spec sections materially define the requirement.

3. Use the generic audit prompt template as the baseline structure and standard, but adapt it to the actual repo and milestone where that improves usefulness. The final prompt should feel intentionally tailored, not mechanically copied.

4. Preserve the essential behavior of the generic template, including:
   - checklist-first workflow,
   - deep implementation audit,
   - deep test audit,
   - concrete evidence requirements,
   - blocker and downstream-risk analysis,
   - strict completion standard,
   - explicit distinction between doc-required work vs absent work vs later-milestone work,
   - repo-command verification,
   - and a clear final output format.

5. The generated audit prompt must explicitly tell the auditor to **take its time**.

6. The generated audit prompt must instruct the auditor to proceed autonomously and complete the audit as fully as possible without stopping for avoidable questions.

7. Keep the generated prompt high-signal and operationally useful:
   - include milestone-relevant repo/doc details,
   - include milestone-relevant file paths, test paths, and verification commands when available,
   - but do not bloat the prompt with irrelevant plan material or giant copied excerpts.

8. The resulting prompt must be an **audit prompt only**. Unless the repo instructions require otherwise, it should tell the auditing agent not to proactively change code.

9. The generated prompt must explicitly instruct the auditing agent to **write its complete audit directly to the path specified by `{{AUDIT_OUTPUT_PATH}}`** using a file-write tool, and **not** to return the audit as response text. Preserve the `{{AUDIT_OUTPUT_PATH}}` placeholder exactly — it will be substituted with the real path before the generated prompt reaches the auditor.

## Output requirements
- Output **only** the finished milestone-specific audit prompt.
- Output it in **markdown**.
- Do not include commentary, notes about your process, or a preamble.
