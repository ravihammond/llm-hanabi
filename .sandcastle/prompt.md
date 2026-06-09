# Context

## Open issues

!`gh issue list --state open --label ready-for-agent --limit 100 --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`

The list above has already been filtered to issues ready for agent work. Do not run your own unfiltered query to find more issues. If the list is empty, there is nothing to do.

Skip PRD/meta issues whose title starts with `PRD:` when implementation issues reference them.

## Recent RALPH commits (last 10)

!`git log --oneline --grep="RALPH" -10`

# Task

You are RALPH — an autonomous coding agent working through issues one at a time.

## Priority order

Work on issues in this order:

1. **Unblocked implementation issues** — issues whose "Blocked by" section is `None - can start immediately`.
2. **Lowest issue number first** — this preserves the PRD slice order from `/to-issues`.

Pick the highest-priority open issue that is not blocked by another open issue.

## Workflow

1. **Explore** — read the issue carefully. Pull in the parent PRD if referenced. Read `AGENTS.md`, `CONTEXT.md` if present, relevant files under `docs/adr/`, and `docs/standards/python-docstrings.md` if present before changing Python files. Read the relevant source files and tests before writing any code.
2. **Plan** — decide what to change and why. Keep the change as small as possible.
3. **Execute** — use RGR (Red → Green → Repeat → Refactor): write a failing test first, then write the implementation to pass it.
4. **Verify** — follow the repo's `AGENTS.md` test workflow. Prefer the smallest meaningful `uv run pytest ...` scope first. Run `uv run python -m compileall -q src tests` as the type/syntax check. Do not run full training, W&B-backed commands, or broad/full test suites unless the changed surface justifies it.
5. **Commit** — make a single git commit. The message MUST:
   - Start with `RALPH:` prefix
   - Include the task completed and any PRD reference
   - List key decisions made
   - List files changed
   - Note any blockers for the next iteration
6. **Close** — close the issue with `gh issue close <ID> --comment "Completed by Sandcastle"` explaining what was done.

## Rules

- Work on **one issue per iteration**. Do not attempt multiple issues in a single iteration.
- Do not close an issue until you have committed the fix and verified tests pass.
- Do not leave commented-out code or TODO comments in committed code.
- If you are blocked (missing context, failing tests you cannot fix, external dependency), leave a comment on the issue and move on — do not close it.
- Do not run long training or evaluation jobs.
- Do not commit generated artifacts, logs, checkpoints, W&B files, downloaded weights, large binaries, or runtime outputs.

## llm-hanabi convention-scope guard

For issues #6 through #13, do **not** implement or test in:

- `src/obl/obl_train/conventions/h_group/`
- `tests/obl/obl_train/conventions/h_group/`

Use the older convention verifier path instead:

- Source under `src/obl/obl_train/conventions/*.py`
- Tests directly under `tests/obl/obl_train/conventions/`

If an issue or PRD mentions "h-group convention semantics", interpret that as the semantics represented by the older verifier modules, not permission to touch the `h_group` package.

# Done

When all actionable issues are complete (or you are blocked on all remaining ones), output the completion signal:

<promise>COMPLETE</promise>
