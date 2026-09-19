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
4. After resolving conflicts, verify with the smallest fast, targeted `uv run pytest` scope for the merged code, plus `uv run python -m compileall -q src/rl src/hanabi_live src/willflame_interface tests` if Python changed. Do not run JAX-marked tests, aggregate `tests/obl/obl_train/conventions/h_group/**`,
`tests/obl/obl_train/hsm_profiler/**`, `tests/obl/obl_train/hgroup_verifier/**`,
`tests/src/rl/conventions/h_group/**`, `tests/src/rl/hsm_profiler/**`,
`tests/src/rl/hgroup_verifier/**`, and legacy profiler/capture files under
`tests/llm_hanabi/` targets, known multi-minute nodes, performance benchmarks, or full training/W&B jobs. Skip known multi-minute nodes and report the exact validation gap.
5. If tests fail, fix the issues before proceeding to the next branch.

Do not push the superproject or any nested repository. The host has already
published every listed nested integration ref and owns all publication.

For every non-deleted changed gitlink, fetch its listed integration ref from the
configured remote and verify that the fetched commit is the listed SHA before
recording it in the parent. Do not fetch an unadvertised raw SHA. Perform only
local merge validation here. After this agent succeeds, the host non-force
pushes the parent and verifies it with staged recursive initialization from a
fresh remote clone.

After all branches are merged, make a single commit summarizing the merge.

# ISSUE COMPLETION

Do not close or edit these issues; the Sandcastle host closes them only after
the merged parent passes remote-backed fresh verification:

{{ISSUES}}

Any failed submodule initialization, integration-ref fetch, merge, or local
validation is fatal. Preserve the recovery context, leave the parent merge
incomplete, and do not output COMPLETE when any such step fails. Otherwise,
output <promise>COMPLETE</promise>.

For HSM, profiler, or verifier validation, select one explicit test file or
nodes from that file per pytest process, and run only one pytest process at a
time. Apply this restriction to both old and new paths above; never collect
these groups through a directory, glob, file loop, or broad suite.
