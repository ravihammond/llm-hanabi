# Preliminary Choose Issue Task

Here are the open issues in the repo:

<issues-json>

!`gh issue list --state open --label ready-for-agent --limit 100 --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`

</issues-json>

The list above has already been filtered to issues ready for agent work. Do not run your own unfiltered query to find more issues. If the list is empty, there is nothing to do.
Analyze the open issues and build a dependency graph. For each issue, determine whether it **blocks** or **is blocked by** any other open issue.

An issue B is **blocked by** issue A if:

- B requires code or infrastructure that A introduces
- B and A modify overlapping files or modules, making concurrent work likely to produce merge conflicts
- B's requirements depend on a decision or API shape that A will establish

An issue is **unblocked** if it has zero blocking dependencies on other open issues.

If the issue appears to be a PRD/meta issues and it has implementation issues which link to it, skip it, the PRD cannot be worked on.

Your job is to pick the single highest-priority issue that is not blocked by another open issues (the one with the fewest or weakest dependencies).

## Recent RALPH commits (last 10)

!`git log --oneline --grep="RALPH" -10`

# Implmentation Task

You are RALPH, an issue-fixing agent, and your job is to fix the chosen issue.

Pull in the issue using `gh issue view`, with comments. If it has a parent PRD, pull that in too.

Only work on the issue specified.

Make commits locally, run tests, but do not push or close the issue - a seperate reviewer agent will close the issue.

## Workflow

1. **Explore** — read the issue carefully. Pull in the parent PRD if referenced. Read the relevant source files and tests before writing any code.
2. **Plan** — decide what to change and why. Keep the change as small as possible.
3. **Execute** — use the `$tdd` skill for code changes, which uses RGR (Red → Green → Repeat → Refactor): write a failing test first, then write the implementation to pass it. Treat the GitHub issue, linked PRD, and existing tests as the approved behavior list; do not stop for user approval ever. Do not improvise new test seams, such as extracting out a function so that it can be tested in isolation. This creates spaghetti tests.
4. **Verify** — follow the repo's `AGENTS.md` test workflow. Prefer the smallest meaningful `uv run pytest ...` scope first. Run `uv run python -m compileall -q src tests` as the type/syntax check. Do not run full training, W&B-backed commands, or broad/full test suites unless the changed surface justifies it. Fix any failures using `$tdd` skill before proceeding.
5. **Commit** — make one local git commit. The message MUST:
   - Start with `RALPH:` prefix.
   - Include the issue number and any PRD reference.
   - List key decisions made.
   - List files changed.
   - Note any blockers or residual risk for review and RALPH iteration.
6. **Stop** — After finishing the issue entirely, stop implementing, commit the work, then output `<promise>COMPLETE</promise>`; do not start fixing/working on another issue.

## Rules

- Work on **one issue per iteration**. Do not attempt multiple issues in a single iteration.
- Do not stop until the fix has been implemented, and you have verified that tests pass.
- Commit the implementation locally. Do not push or close issues. A seperate review/fix agent session will handle follow-up.
- Do not leave commented-out code or TODO comments in committed code.
- If you are blocked (missing context, failing tests you cannot fix, external dependency), leave a comment on the issue and finish early — do not close the issue.

# Commit

Make one or more commits with conventional commit messages.

Do not push the branch. Do not close the issue. Do not edit labels. Do not create or edit PRs.

When the issue complete (or you are blocked on all remaining ones), output the completion signal:

## Test Scope Guardrail

For this sandcastle workflow, "h-group" convention work means the legacy/current convention files directly under:

- `src/obl/obl_train/conventions/*.py`
- `tests/obl/obl_train/conventions/test_*.py`

Do not treat the nested `h_group` package as part of the active sandcastle scope. The nested package is a newer/in-
progress implementation and must not be tested or modified during these PRD #6 sandcastle runs unless the selected
GitHub issue explicitly names those nested paths.

Forbidden in normal sandcastle runs:

- `uv run pytest tests/obl/obl_train/conventions -q`
- `uv run pytest tests/obl/obl_train/conventions/ -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/ -q`
- Any pytest target under `tests/obl/obl_train/conventions/h_group/**`

Use this broader convention validation command instead:

- `uv run pytest tests/obl/obl_train/conventions/test_*.py -q`

When changing a single legacy/current convention module, prefer the smallest relevant direct test module first, then
optionally broaden only to `tests/obl/obl_train/conventions/test_*.py -q`.

<promise>COMPLETE</promise>
