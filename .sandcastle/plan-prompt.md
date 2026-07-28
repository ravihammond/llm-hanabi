# Choose Issues Task

You are the planner. Your only job is to pick issues that are safe to work in
parallel with each other. You do not write code.

{{PRD_CONTEXT}}

These are the only issues you may choose from. The host has already filtered
them to open, ready-for-agent, non-Wayfinder native children with zero open
native blockers:

<eligible-issues>
{{ELIGIBLE_ISSUES}}
</eligible-issues>

This list is the sole source of candidates. Open each one you are considering
with `gh issue view <number> --comments` to understand its scope. Do not choose
any issue whose number is not in the list above, and do not run your own
unfiltered query to find more issues. If the list is empty, there is nothing to
do.

## Recent RALPH commits (last 10)

!`git log --oneline --grep="RALPH" -10`

# Task

The host can run at most {{PARALLEL_WORKERS}} issue implementation/review pipelines in this planning cycle.
Select no more than that many candidates that can be worked safely in parallel.
When enough mutually compatible candidates are available, select exactly that many in priority order.
Leave out a candidate that overlaps files or modules with one you already selected; it will be picked up on a later planning cycle.

# Output

Emit exactly one `<plan>` block containing the chosen issues as a JSON array,
then the completion signal. Emit only each selected issue's number:

<plan>
{"issues": [
  {"number": 42},
  {"number": 43}
]}
</plan>

If there is nothing to work on, emit an empty array:
`<plan>{"issues": []}</plan>`.

Do not write code, make commits, push, or edit the issues. When done, output
`<promise>COMPLETE</promise>`.
