Use the /tdd skill to fix all valid findings from the review you just did.

You are continuing the same session as the review, so you already have the
findings, the issue, and the diff in context. Your job is now to make code
changes. Address every review finding that needs fixing. If nothing needs fixing,
skip straight to # Commit.

# Context To Re-Read

Before editing:
1. Re-read your own review findings above.
2. Re-read the GitHub issue and relevant comments if useful
   (`gh issue view` with `--comments`).
3. Inspect the current branch diff if useful: `git log --oneline` and
   `git diff` against the fork point.

# Fix Process

Use /tdd strictly:

1. For each behavioral or spec finding, first add or update a focused failing test.
2. Implement the smallest correct fix.
3. Run the targeted test and get it green.
4. Repeat one finding at a time.
5. Refactor only while tests are green.
6. Keep tests behavior-focused through public interfaces. Do not create artificial
   test seams just to test internals.

For standards-only findings that do not need tests, make the smallest code cleanup
and run the nearest relevant verification.

# Verification

Before committing:
- Run the smallest meaningful pytest scope for the touched code.
- Run `uv run python -m compileall -q src tests` if Python code changed.
- Run any additional focused checks the findings specifically require.
- Do not run full training jobs or W&B-backed commands.

If verification fails, fix it before proceeding. If you are genuinely blocked,
explain the blocker and stop — do not fabricate a fix.

# Commit

When all valid findings are fixed and verification passes, make one follow-up
local commit with a conventional message:

- Prefer `fix: address review findings for issue #<issue number>`.
- Mention the issue number in the body if useful.

Do **not** push the branch, create a PR, post comments, close the issue, or edit
labels — the host merges the branch and closes the issue after this phase.

When done, output `<promise>COMPLETE</promise>`.
