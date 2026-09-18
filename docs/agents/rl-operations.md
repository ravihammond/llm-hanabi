# RL commands and stored artifacts

Active training and evaluation code lives in `src/rl`. Synchronize the repository
virtual environment with `uv sync`, then launch package modules from the repository
root:

```sh
uv run python -m rl.train --config-file src/rl/config/ippo.yaml
uv run python -m rl.train --config-file src/rl/config/ippo_maxent.yaml
uv run python -m rl.train --config-file src/rl/config/ippo_maxent_hsm_rcpo.yaml
uv run python -m rl.proxy_eval.run_pipeline_eval --help
uv run hsm-profiler --help
uv run verify-hgroup
```

The refactor validates IPPO, high-entropy IPPO, and RCPO with HSM rewards.
Other retained trainer commands receive structural migration only; their
pre-existing runtime failures are not repaired by the namespace move.

## Configuration and checkpoint locations

Package configuration files now live in `src/rl/config`,
`src/rl/pipeline_configs`, and `src/rl/proxy_eval/eval_configs`. Profiler corpora
belong to `rl.hsm_profiler`; approved verifier games have one owner under
`tests/rl/hgroup_verifier/approved/games`.

Existing checkpoints, generated datasets, logs, and remote storage remain at
their established locations. A path containing `src/obl/obl_train/outputs` or
`src/obl/obl_train/models` may identify a stored artifact; it is not a Python
import. The migration does not move those artifacts or rewrite saved snapshots.
Use an explicit existing checkpoint path when launching evaluation or Live play.
AWS bucket names and checkpoint keys retain their existing meanings.

The Live examples `single_game_trained_model.yaml`,
`single_game_local_human_local_model_bot.yaml`, and their seeded/remote variants
continue to identify the existing `outputs/2026-06-16/06-16-12` run. Their recorded
model paths are intentionally preserved. On another machine, set the model path
to the location of that existing checkpoint before launching the example; a code
namespace change does not create or download the checkpoint.

Make launchers use `-m rl...` and new package configuration paths while retaining
their existing artifact working directories. Relative pipeline `models_root`
values retain their pre-migration storage base; absolute values remain absolute.
No output relocation or remote transfer is part of this refactor.

## Validation and source scans

Use the smallest relevant test scope. HSM, profiler, and verifier validation
selects one explicit file, or nodes from that file, per pytest process, with only
one pytest process running at a time. This applies to both old and new paths in
root `AGENTS.md`; never select these groups through a directory, glob, file loop,
or broad suite. Broad Make test targets exclude them.

Scan active source roots explicitly:

```sh
uv run python -m compileall -q src/rl src/hanabi_live src/willflame_interface tests
```

Approved games remain immutable during validation. Do not regenerate approvals
or invoke capture. Verifier failures are reported as observed; the existing
migration baseline contains 32 differences and exit status 1 in both modes.

## Package isolation and filesystem protection

Normal and exact editable installations expose only `rl`, `hanabi_live`, and
`willflame_interface`. Frozen `src/llm_hanabi` remains in the checkout but is
excluded from distributions. Package exclusion controls imports; it does not
prevent filesystem access.

The `standard` Codex permission profile denies reads of frozen LLM source and
protects the complete verifier source and test directories from writes, including
support code and approved data. Select that profile when running sandboxed work.
Ticket 14 verified these rules in an actual `codex sandbox -P standard` child
process using read and write-open probes that never wrote protected contents.
The outer refactoring session has unrestricted filesystem access; this check
does not claim that changing repository configuration retroactively restricts it.
