GitHub Issue number: {{ISSUE_NUMBER}}
Branch: {{BRANCH}} (cut from {{BASE_BRANCH}})

# Task

Use the /review skill to review the implementation of issue #{{ISSUE_NUMBER}} on
this branch.

You are an expert code reviewer. Your job in THIS phase is to perform a thorough
review only. Do not modify files, do not commit, do not push, do not close or
edit the issue, and do not create a PR. A follow-up phase resumes this exact
session to make the code changes — so report findings now, don't fix them yet.

# GitHub Issue

Start by reading the issue, including all comments:
`gh issue view {{ISSUE_NUMBER}} --comments`.

If the issue references a parent PRD, blocker issue, follow-on issue, or related
implementation issue, read those too. Treat the issue and linked PRD as the
source of truth for expected behavior.

# Diff

The implementer's work lives on this branch (`{{BRANCH}}`), already committed.
Review it against the branch's fork point:

```bash
git log {{BASE_BRANCH}}..HEAD --oneline
git diff {{BASE_BRANCH}}...HEAD
```

# Review Process

1. Read the GitHub issue and linked PRD/spec thoroughly.
2. Read repo standards and local guidance:
   - `AGENTS.md`
   - `CONTEXT.md` if present
   - relevant files under `docs/adr/` if present
   - `docs/standards/python-docstrings.md` if present
   - relevant test/style/config files
3. Read the diff carefully.
4. Verify the implementation satisfies the issue and linked PRD.
5. Stress-test edge cases. Do not add new tests yet — they can be added in the
   resumed fix phase.
6. Think about clarity, maintainability, and consistency while preserving behavior.
7. Identify scope creep, missing requirements, behavioral regressions, brittle
   tests, or maintainability problems.
8. Do not fix anything yet. Report findings only.

Use the /review skill's two-axis format:

## Standards
Report violations of documented repo standards, local code conventions, or clear
maintainability risks introduced by the diff. Cite file/line and the relevant
standard when possible.

## Spec
Check whether the implementation fully satisfies the issue and any linked PRD
requirements. Report missing requirements, partial implementation, wrong
behavior, or scope creep. Cite issue or PRD text where possible.

Lead with findings, ordered by severity. If there are no findings, say that
clearly and mention remaining test gaps or residual risk.

When your review is complete, output `<promise>COMPLETE</promise>`.
