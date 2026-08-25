# Selected Rollout Timing

Selected Rollout Timing measures the selected-action HSM integration while
completing one through ten five-player games from the trusted [Preset Game
Corpus](hsm-profiler-preset-game-corpus.md). It calls the exact
`evaluate_selected_action` operation used by selected-action training and does
not load a policy or include action selection.

The measurement is an **instrumented host-observed concurrent selected-action
HSM makespan**. It is one wall-clock makespan for all active lanes at one
compiled loop position: not per-game latency and not pure-kernel latency. An
active Game Seed list makes lane participation auditable without inventing a
duration for an individual game.

## Complete finite compiled lifecycle

One request decodes only the trusted corpus prefix `0..N-1`, direct-resets those
Game Seeds, and creates a compilation width of exactly `N`. Preparation
initializes raw Game Authority plus `CanonicalReplay` directly from the
requested committed action sequences. The workload
then lowers and compiles a fixed-width batch-level scalar loop before starting
one complete finite compiled invocation. Compilation is never part of a Timed
Turn.

At each loop position, every lane that has not completed contributes its next
recorded authority-legal Canonical Action ID. This position is one concurrent
Timed Turn, numbered contiguously from zero. Completed lanes remain terminal
and frozen while longer histories continue; padding work cannot become a
Canonical Transition. The last accepted action is classified and advanced
before its lane freezes, so terminal actions are included.

One ordered start callback and one ordered stop callback provide the host
timing effects outside the selected-action `vmap`. The start callback publishes
`Turn X`, records its authoritative timestamp, and only then returns an opaque
scalar Boolean execution permit. That runtime value selects a
[`jax.lax.cond`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html)
whose permitted branch contains the complete selected-action HSM operation and
the ordered stop callback. The denied branch contains neither HSM work nor a
stop callback. The collector always returns `True`; a denied permit leaves an
open Turn, and callback-protocol validation fails the run.

The per-turn execution sequence is therefore: publish and open the Turn;
return the execution permit; select the permitted branch; run all batched HSM
work; record and publish the stop; then consume the stop-returned action,
Follow, and Violation in Game Authority, `CanonicalReplay`, and result-carry
paths. Authority and replay advancement remain outside the authoritative
interval. The worker's fixed-capacity collector requires exactly one
contiguous start/stop pair and records exact integer nanoseconds plus the
active-lane mask.

After the single executable invocation, the complete result tree is passed to
`jax.block_until_ready`; `jax.effects_barrier` then completes ordered callback
effects. Collector snapshot, device-mask comparison, terminal validation, and
report construction happen only after both synchronization steps. A callback,
mask, synchronization, history, or terminal mismatch fails the workload.

## Progress and terminal presentation

The preamble states game count, Game Seeds, CPU backend, and whether HSM is
enabled. Progress keeps retained startup/import, requested-game preparation,
JAX lowering, JAX compilation, and execution rows, followed by one retained
`Turn X` row per Timed Turn. Each phase begins at its real operation boundary.
The
active interactive row may animate from supervisor receipt time, but completion
replaces that estimate with the worker's exact duration. Redirected and CI
output uses stable lines without cursor movement and emits every completed
Turn even when running heartbeats are rate-limited. A failed open Turn is shown
as failed without fabricating a duration.

The final human report repeats every exact Timed Turn, then prints the exact
total and arithmetic mean, followed by one completion line for every Game
Seed. That line distinguishes raw JAXMARL score from physical fireworks score.

## Versioned success result

Structured output is a timing-owned document with `schema_version: 1`,
`workload: selected_rollout_timing`, and a closed outcome. A `kind: success`
outcome contains exactly these groups:

| Group | Contract |
| --- | --- |
| `context` | corpus ID/version, Run Seed, player count, requested count, ordered Game Indexes and Game Seeds, JAX backend/device, static HSM state, and measurement name |
| `timed_turns` | ordered `turn`, `active_game_seeds`, and exact non-negative integer `duration_ns` for each contiguous Timed Turn |
| `summary` | `timed_turn_count`, exact integer `total_duration_ns`, and `arithmetic_mean_duration_ns` equal to total divided by count |
| `games` | one ordered execution-derived terminal record for every selected Game Seed |

Each game record contains corpus case ID, Game Index, Game Seed, completion
status, action count, terminal Timed Turn, authority turn count, Canonical
Transition count, raw JAXMARL score, physical fireworks score, firework
heights, information and life tokens, remaining deck count, raw last-round
count, and independent terminal-cause Booleans for life exhaustion, completed
fireworks, and deck exhaustion. Coincident causes remain independently true.

## Atomic failure result

Any invalid executed history, illegal action, chronology divergence, HSM or
rollout failure, callback or mask defect, synchronization failure, malformed
protocol, timeout, bounded-stream failure, worker crash, unexpected exit, or
cleanup failure aborts the whole invocation. Cleanup failure overrides an
otherwise complete worker result.

When structured output was requested, a `kind: failure` outcome contains only
the stable failure group, code, message, and an optional bounded diagnostic.
It contains no partial Timed Turns, aggregates, or game-completion array.
Partial progress is operational evidence, never successful timing data.

## HSM-off interpretation

HSM is statically enabled by default. `--disable-hsm` compiles a separate
executable that replaces only the HSM body with same-shape false/false results;
the same direct trusted-data path, finite rollout, ordered callbacks,
callback-returned execution permit, conditional branch, synchronization, and
execution validation remain. The permitted branch still owns the stop callback
but contains no HSM engine equations. Its raw durations are an
**instrumentation floor** for that invocation.

The instrumentation floor has no numerical threshold, must not be subtracted
from HSM-on timings as an exact uninstrumented HSM cost, does not prove
correctness, and does not prove benchmark acceptance. HSM-on and HSM-off values
are reported as separate, host-observed instrumented measurements.
