# HSM profiler CLI

`uv run hsm-profiler` is the installed H-Group profiler process interface. It
owns two workloads with separate contracts: Selected Rollout Timing and
Boundary Catalogue Inspection. It is not a generic HSM evaluator.

## Common invocations

```text
# Default timing: one complete corpus game, Game Index/Game Seed 0, HSM on
uv run hsm-profiler

# Full-corpus timing: all ten games, HSM on
uv run hsm-profiler --time-rollout --num-games 10

# Instrumentation-floor timing over the first three games, HSM off
uv run hsm-profiler --num-games 3 --disable-hsm

# Explicit inspection of Replay Boundary zero
uv run hsm-profiler --inspect-boundary --preset-actions ''

# Exact legacy compatibility form for the same inspection
uv run hsm-profiler --preset-actions ''

# Reuse a longer history while inspecting its Replay Boundary 2 prefix
uv run hsm-profiler --inspect-boundary --turn 2 \
  --preset-actions 28,6,9,4 --num-players 5
```

A bare invocation and `--time-rollout` both select Selected Rollout Timing.
`--num-games COUNT` selects the consecutive corpus prefix with Game Indexes and
Game Seeds `0..COUNT-1`; `--num-games` must be an integer from 1 through 10.
HSM is enabled unless `--disable-hsm` is present.

Selected Rollout Timing treats the packaged action sequences as trusted project
data. It decodes only the requested ordered prefix, then reports real runtime
boundaries for startup/import, requested-game preparation, JAX lowering, JAX
compilation, and execution. It does not checksum, schema-validate, or
semantically replay the corpus during an installed invocation.

`--inspect-boundary` selects Boundary Catalogue Inspection. For compatibility,
supplying any boundary-only coordinate without a selector also selects that
workload. It requires an explicit preset history, including `--preset-actions
''` for Replay Boundary zero. A history may be longer than the requested
boundary: only the prefix ending at the requested Replay Boundary is replayed.
The inspection then classifies every authority-legal action without applying a
candidate action or advancing the boundary.

## Options and aliases

The retained logical aliases are:

| Meaning | Equivalent spellings |
| --- | --- |
| Run Seed | `--seed` / `--run-seed` |
| Replay Boundary | `--turn` / `--replay-boundary` |
| Preset Canonical Action IDs | `--preset-actions` / `--preset-action-ids` |

Boundary-only controls are those aliases plus `--game-index`, `--num-players`,
and `--show-search-choices`. Timing-only controls are `--num-games` and
`--disable-hsm`. Both workloads accept `--json-output` and the positive,
finite supervision controls `--timeout-seconds`,
`--heartbeat-interval-seconds`, `--sample-interval-seconds`, and
`--termination-grace-seconds`.

Run `uv run hsm-profiler --help` for the executable option list and examples.

## Fail-closed validation

Usage errors stop before worker launch:

- `--time-rollout` and `--inspect-boundary` are mutually exclusive.
- Timing-only options are rejected with Boundary Catalogue Inspection.
- Boundary-only options are rejected with Selected Rollout Timing.
- Mixing timing-only and boundary-only options without a selector is rejected.
- Supplying both spellings of one logical alias is an error; neither spelling
  takes precedence.
- Boundary coordinates must be non-negative, player count must be 2 through 5,
  and preset actions must be comma-separated integers.
- Selected Rollout Timing accepts only 1 through 10 games.
- Supervision durations must be positive and finite.

Boundary Catalogue Inspection retains its established rich catalogue result.
Selected Rollout Timing has a separate versioned success/failure result. See
the [timing contract](hsm-profiler-selected-rollout-timing.md) and [Preset Game
Corpus contract](hsm-profiler-preset-game-corpus.md) for those operator-facing
schemas and guarantees.
