# TASK

Merge the following branches into the current branch:

{{BRANCHES}}

Sandcastle has merged and published these changed submodule histories before
starting the parent merge:

{{SUBMODULES}}

For each branch:

1. Run `git merge <branch> --no-ff --no-edit`
2. If there are merge conflicts, resolve them intelligently by reading both sides and choosing the correct resolution.
3. For every listed submodule, update the parent gitlink to exactly the published SHA. Update duplicate commit pins wherever the repository records the same nested revision.
4. After resolving conflicts, verify with the smallest relevant `uv run pytest` scope for the merged code, plus `uv run python -m compileall -q src tests` if Python changed. Do not run aggregate `tests/obl/obl_train/conventions/h_group/**` targets or full training/W&B jobs.
5. If tests fail, fix the issues before proceeding to the next branch.

The merge phase may push integration refs in nested repositories only when
recovery requires republishing a listed result. It must not push the
superproject. Do not push unrelated nested refs.

For every changed gitlink, run `git -C <path> fetch --no-tags <configured-remote> <recorded-gitlink-sha>`.
Then verify from a fresh superproject clone with recursive `git submodule sync`
and `git submodule update --init --recursive`; do not rely on nested objects left
in the merge checkout.

After all branches are merged, make a single commit summarizing the merge.

# ISSUE COMPLETION

Do not close or edit these issues; the Sandcastle host closes them only after
the merged parent passes remote-backed fresh verification:

{{ISSUES}}

Any failed submodule initialization, merge, publication, reachability check, or
fresh verification is fatal. Preserve the recovery context, leave the parent
merge incomplete, and do not output COMPLETE when any such step fails. Otherwise,
output <promise>COMPLETE</promise>.
