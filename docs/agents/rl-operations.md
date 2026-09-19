# RL commands and stored artifacts

Active training and evaluation code lives in `src/rl`. Synchronize the repository
virtual environment with `uv sync`, then launch package modules from the repository
root:

```sh
uv run python -m rl.training.train --config-file src/rl/config/ippo.yaml
uv run python -m rl.training.train --config-file src/rl/config/ippo_maxent.yaml
uv run python -m rl.training.train --config-file src/rl/config/ippo_maxent_hsm_rcpo.yaml
uv run python -m rl.proxy_eval.run_pipeline_eval --help
uv run hsm-profiler --help
uv run verify-hgroup
```

The refactor validates IPPO, high-entropy IPPO, and RCPO with HSM rewards.
Other retained trainer commands receive structural migration only; their
pre-existing runtime failures are not repaired by the namespace move.

## Package and test ownership

The package root contains only `__init__.py`. Modules belong to their workflow
or shared responsibility; import them directly from that owner.

```text
src/rl/
├── training/          # Main training orchestration, updates, metrics, and BC
│   └── hdr/           # Retained HDR training workflows
├── models/            # Networks, recurrent cells, agents, and checkpoint storage
├── evaluation/        # Inference, cross-play, reports, rendering, and manual play
├── envs/              # Environment setup, wrappers, and rollout array layouts
├── game/              # Seeds, physical layouts, and action-prefix parsing
├── cli/               # Lightweight command-line progress
├── pipelines/         # Multi-step training orchestration
├── datasets/          # Dataset loading and recorded-trajectory conversion
├── constraints/       # Reward and constraint controllers
├── conventions/       # Convention rewards, including the fixed h_group/ owner
├── proxy_eval/        # Proxy policies and cross-play evaluation
├── willflame/         # RL-side Willflame dataset tools
├── toy_examples/      # Retained examples
├── hsm_profiler/       # Fixed profiler implementation and corpus resources
├── hgroup_verifier/   # Fixed protected verifier implementation
├── config/            # Training and evaluation configuration resources
└── pipeline_configs/  # Pipeline configuration resources
```

Application tests mirror source directories: `src/<package>/<area>` maps to
`tests/<package>/<area>`, including shared fixtures and support modules. Live
adapter tests therefore belong to `tests/hanabi_live/adapters`. A test module
may cover several scenarios for the same owner without matching one source
filename. Package-root contract tests may sit beside the corresponding test
package's `__init__.py`.

The two approved exceptions are `tests/scripts` for repository-script tests and
`tests/repository` for packaging, build, and repository-configuration tests
whose owners are outside `src`. Only pytest/package infrastructure remains at
the `tests` root. Approved games retain their protected location under
`tests/rl/hgroup_verifier/approved/games`; they are not moved with other tests.

## Configuration and checkpoint locations

Package configuration files now live in `src/rl/config`,
`src/rl/pipeline_configs`, and `src/rl/proxy_eval/eval_configs`. Profiler corpora
belong to `rl.hsm_profiler`; approved verifier games have one owner under
`tests/rl/hgroup_verifier/approved/games`.

Retained local checkpoints, generated datasets, logs, and saved source snapshots
move from `src/obl/<relative-path>` to
`artifacts/legacy-obl/<relative-path>` without changing their bytes. The training
artifact root is therefore `artifacts/legacy-obl/obl_train`. Saved source and
configuration snapshots remain historical data in that archive. Committed proxy
weights belong to `src/rl/proxy_eval`; the examples use their canonical locations.
Remote storage, AWS bucket names, and checkpoint keys retain their existing
meanings. No remote transfer is performed by the migration.
Absolute external checkpoint, dataset, and output settings such as
`/home/shashank/src/obl/obl_train/...` retain their original values because those
external artifacts were not moved. Committed proxy assets are the exception:
their configured source locations follow their actual move into `src/rl`.

The Live examples `single_game_trained_model.yaml`,
`single_game_local_human_local_model_bot.yaml`, and their seeded/remote variants
continue to identify the existing `outputs/2026-06-16/06-16-12` run under the
archive root. On another machine, set the model path to the location of that
existing checkpoint before launching the example; the refactor does not create
or download the checkpoint.

Make launchers use `-m rl...` and package configuration paths, with artifact
working directories under the archive. Relative pipeline `models_root` values
use that archive base; explicit absolute caller paths remain absolute. Local
download and sync destinations also use the archive, while checkpoint search
still recognizes historical remote output locations.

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
`willflame_interface`. Retired `src/obl`, `src/llm_hanabi`, and `src/rejax` trees
are removed from the checkout and excluded from distributions. Package exclusion
controls imports; it does not prevent filesystem access.

The `standard` Codex permission profile denies reads at the retired LLM path and
protects the complete verifier source and test directories from writes, including
support code and approved data. Select that profile when running sandboxed work.
Ticket 14 verified these rules in an actual `codex sandbox -P standard` child
process using read and write-open probes that never wrote protected contents.
The outer refactoring session has unrestricted filesystem access; this check
does not claim that changing repository configuration retroactively restricts it.
