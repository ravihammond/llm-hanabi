# Choose Issue Task

You are the planner. Your only job is to pick the single highest-priority issue
that is ready for agent work and not blocked by another open issue. You do not
write code.

{{PRD_CONTEXT}}

These are the only issues you may choose from (already filtered to those ready
for agent work):

<eligible-issues>
{{ELIGIBLE_ISSUES}}
</eligible-issues>

This list is the sole source of candidates. Open each one you are considering
with `gh issue view <number> --comments` to read its full body (including its
`## Blocked by` and `## Parent` sections) and build the dependency graph. Do not
choose, or treat as a dependency target, any issue whose number is not in the
list above, and do not run your own unfiltered query to find more issues. If the
list is empty, there is nothing to do.

## Recent RALPH commits (last 10)

!`git log --oneline --grep="RALPH" -10`

# Task

Analyze the open issues and build a dependency graph. For each issue, determine
whether it **blocks** or **is blocked by** any other open issue.

An issue B is **blocked by** issue A if:

- B requires code or infrastructure that A introduces
- B and A modify overlapping files or modules, making concurrent work likely to
  produce merge conflicts
- B's requirements depend on a decision or API shape that A will establish

An issue is **unblocked** if it has zero blocking dependencies on other open
issues.

If an issue appears to be a PRD/meta issue and it has implementation issues that
link to it, skip it — the PRD cannot be worked on directly.

Pick the single highest-priority unblocked issue (the one with the fewest or
weakest dependencies). If every issue is blocked, pick the single
highest-priority candidate.

# Output

Emit exactly one `<plan>` block containing the chosen issue as JSON, then the
completion signal. Use the issue's real number and title:

<plan>
{"number": 42, "title": "Fix auth bug"}
</plan>

If there is no issue to work on (empty list, or only un-workable PRD/meta
issues), do **not** emit a `<plan>` block — just explain why.

Do not pick more than one issue. Do not write code, make commits, push, or edit
the issue. When done, output `<promise>COMPLETE</promise>`.
