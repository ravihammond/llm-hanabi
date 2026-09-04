# HSM profiler CLI

`uv run hsm-profiler` is the installed process interface for the bounded
forward HSM. It provides Selected Rollout Timing by default and an explicit
Boundary Catalogue Inspection mode.

## Common invocations

```text
# Time all ten committed five-player games with HSM enabled
uv run hsm-profiler

# Time only Game Seed 0 in the two-player corpus
uv run hsm-profiler --time-rollout --num-players 2 --num-games 1

# Measure the same three-player rollout plumbing with the HSM body disabled
uv run hsm-profiler --num-players 3 --num-games 3 --disable-hsm

# Inspect the initial boundary of five-player Game Seed 0
uv run hsm-profiler --inspect-boundary --num-players 5 \
  --seed 0 --game-index 0 --turn 0 --preset-actions ''

# Inspect Game Seed 0 after two real actions
uv run hsm-profiler --inspect-boundary --num-players 5 \
  --turn 2 --preset-actions 28,6

# Also write the versioned structured result
uv run hsm-profiler --num-players 4 --num-games 2 \
  --json-output /tmp/hsm-profile.json
```

## Options

| Option | Contract |
| --- | --- |
| `--time-rollout` | explicitly selects the default timing workload |
| `--inspect-boundary` | selects one read-only catalogue inspection after a real prefix |
| `--num-games N` | positive synchronized batch width; committed seed/history pairs repeat after ten lanes |
| `--num-players P` | independently compiled standard topology, `P` in 2–5 |
| `--disable-hsm` | timing only in intent; uses same-shape inert HSM outputs |
| `--seed N` | non-negative Run Seed for boundary inspection |
| `--game-index N` | non-negative offset; inspected Game Seed is `seed + game-index` |
| `--turn N` | inspected turn; must equal the number of preset actions |
| `--preset-actions IDS` | comma-separated Canonical Action IDs for the real prefix |
| `--json-output PATH` | writes the workload's versioned JSON document |

The current command has no legacy aliases, search-detail switches, worker or
timeout controls, policy proposal, or generic evaluator mode. Run
`uv run hsm-profiler --help` for the executable parser output.

## Seed behavior

Selected Rollout Timing maps the first ten lanes to corpus entries and Game
Seeds `0..9`. Wider performance batches repeat those exact seed/history pairs
in order. Thus
`--num-players 2 --num-games 1`, for example, runs the same two-player Game
Seed 0 layout as `uv run hanabi-live ... --seed 0`.

Boundary inspection instead computes `Game Seed = --seed + --game-index` and
requires the supplied actions to be legal for that exact layout. The same
JAXMARL Game Seed contract provides Deck Order, initial hands, and Seat Order
to both tools.

## Workload behavior

Selected Rollout Timing loads the topology-specific committed corpus, resets
raw JAXMARL for each Game Seed, executes complete real histories, and reports
one synchronized duration per turn plus terminal scores. `--disable-hsm`
preserves the authority path and call shape but returns only false masks; its
timings are an instrumentation floor, not semantic performance.

Boundary Catalogue Inspection compiles `step_selected` once when the explicit
prefix is nonempty, reuses that executable for every causal real transition,
and reports selected-step compilation separately from warm prefix replay. It
then separately compiles and runs one HSM call across the complete action
width. Only legal actions are displayed. The `BELIEF` panel renders `Grounded`
literal/copy support and then convention-conditioned `Posterior` for every
valid card. Nonempty `Good Touch`, `Play`, `Prompt`, `Finesse`, `5 Save`,
`2 Save`, `Critical Save`, and `Trash` masks follow in that order. Structured
note rows retain their numeric identity masks; no label is inferred by the
host. The boundary schema is `hsm-profiler-boundary-v5`, with no legacy alias.
`False/False` is implicit unclassified, and
capacity overflow is displayed explicitly. There is no replay-history store,
MCVP, or search inside the HSM.

Boundary timing is split into initialization, selected-step compilation, warm
prefix replay, catalogue compilation, catalogue HSM call, host projection, and
rendering. Empty prefixes report zero selected-step compilation and replay.

See [Selected Rollout Timing](hsm-profiler-selected-rollout-timing.md) and the
[Preset Game Corpus](hsm-profiler-preset-game-corpus.md).
