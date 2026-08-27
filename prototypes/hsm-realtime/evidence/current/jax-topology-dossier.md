# Current selected-action HSM: JAX topology and timing dossier

Date inspected: 2026-08-26

Scope: bounded Phase 2 trace of the current selected-action timing and
production composition. This dossier describes the audited implementation; it
does not propose a replacement algorithm. Protected source and tests were read
only. No tests or profiler commands were run for this analysis-only task.

The canonical account is `docs/reference/hsm-runtime-complexity-audit.md`
(`AUDIT`), especially §§3, 6, and 10–13. Source was checked directly rather
than treating this dossier as a substitute for `AUDIT`.

## 1. Evidence vocabulary and executive capsule

- **SOURCE FACT** means a claim established by current repository source or a
  test assertion inspected in source. An unexecuted test is not a measurement.
- **MEASURED** means a value copied from the supplied profiler output, exactly
  as bounded by `AUDIT` §3.1. It was not reproduced here.
- **PROVED BOUND** means arithmetic over source-declared fixed capacities under
  stated assumptions. It is not a wall-clock or physical-allocation result.
- **INFERENCE** means a conclusion that follows from the cited facts but is not
  directly timed or traced.

**SOURCE FACT.** Profiler and production call the same narrow semantic
operation, `evaluate_selected_action`, which consumes a pre-transition
`HGroupLaneState` plus one selected action and returns only scalar Follow and
Violation Booleans. The surrounding batching, callbacks, topology,
compilation lifetime, and synchronization differ. Sources:
`projections/selected.py:36-47,125-149`; `wrapper.py:89-107`; `AUDIT:4092-4121`.

**SOURCE FACT.** One profiler command lowers one complete rollout, compiles it,
and invokes its executable exactly once. Every turn is an iteration of the one
compiled `jax.lax.while_loop`; there is no source-level per-turn lowering or
compilation. Sources: `profiler/rollout_execution.py:38-102`;
`profiler/selected_rollout.py:286-373`; `AUDIT:334-341,4185-4199`.

**MEASURED.** In the supplied CPU, five-player, width-one run, HSM-off completed
53 callback brackets with a 69.152 microsecond arithmetic mean. HSM-on
completed only Turn 0, in 10.923 seconds. Turn 1 started but produced no paired
completion before the whole command exceeded its supplied 300-second limit;
it has no authoritative duration. `AUDIT:250-300` is the sole authority for
these copied numbers.

**INFERENCE.** The supplied number is evidence of a severe problem in the
shared semantic path under the profiler composition. It is not a numerical
production-lane latency, production-batch makespan, or production throughput
measurement. Sources: `AUDIT:4092-4099,4296-4327`.

## 2. Three boundaries that must not be conflated

### 2.1 Narrow semantic-operation boundary

**SOURCE FACT.** The current operation has this logical interface:

```text
evaluate_selected_action(
    lane: HGroupLaneState,              # pre-transition archive
    selected_action_id: scalar integer, # assumed authority-legal
    num_players: static topology,
    mcvp_enabled: static Boolean,
) -> FollowViolation(follows: bool, violates: bool)
```

Within that call, current source performs:

```text
derive current boundary and observer from archive.transition_count
build selected evaluation request
build observer-relative replay projection and PreparedReplayBoundary
compile chronological Knowledge and the literal 17-table plan
interpret accepted historical actions and build the first Source graph
resolve Mistaken Actions to a fixed point
build the second Source graph and current action plan
compact licenses, close relevance, order Decisions, and exact-solve
reduce to Follow/Violation and stop gradients
```

Sources: `projections/selected.py:99-149`; rebuild ownership in
`AUDIT:3927-3966`; exact internal execution map in `AUDIT` §6.8–§6.16.

**SOURCE FACT.** Action lookup and authority-legality/chronology prevalidation
are outside `evaluate_selected_action`. In the profiler they precede the timed
bracket. Raw authority advancement and archive append consume the action
returned by the stop callback and are downstream of it. Sources:
`profiler/selected_rollout.py:188-210,302-366`;
`profiler/transition.py:65-112,181-245`; `AUDIT:929-958,1247-1274`.

### 2.2 Supplied profiler Timed Turn boundary

**SOURCE FACT.** A Timed Turn is one host-observed, callback-bracketed,
fixed-width batch makespan. It is not a pure kernel timer and it is not an
end-to-end environment step.

| Relative position | Exact logical work | In authoritative duration? |
| --- | --- | :---: |
| Before start sample | Fetch action; fixed-width prevalidation; enter outer `cond`; start callback validates mask and publishes the start frame | No |
| Start edge | Start callback samples `perf_counter_ns` after publication, then returns scalar `True` permit | Sample; permit return is inside elapsed interval |
| Bracket body | Permit-controlled `lax.cond`; inactive-input substitution; one fixed-width `vmap(evaluate_selected_action)`; work needed to deliver the ordered stop callback | Yes |
| Stop edge | Stop callback samples `perf_counter_ns` immediately on entry | Sample |
| After stop sample | Validate/store duration; publish completion; return action/Follow/Violation arrays to device | No |
| Downstream | Authority step, archive append, mask/carry updates, next iteration lookup/prevalidation | No |
| Invocation completion | `block_until_ready(final_tree)`, `effects_barrier()`, collector snapshot, result projection/validation | No |

Sources: `profiler/rollout_callbacks.py:18-94`;
`profiler/timing_collector.py:64-195`;
`profiler/selected_rollout.py:302-371`;
`profiler/rollout_execution.py:78-102`; `AUDIT:961-1013`.

**SOURCE FACT.** There is one start/stop pair per scalar loop turn with any
execution-active lane, not one pair per lane. The record contains one duration
and the tuple of active lane indices. With `G>1`, this is complete fixed-width
batch makespan; it cannot be divided by `G` and relabelled measured lane
latency. Sources: `timing_collector.py:45-51,85-181`;
`test_selected_rollout_timing.py:223-238,587-597`; `AUDIT:4156-4165`.

**SOURCE FACT.** At later profiler turns, inactive lanes are replaced by the
first active lane and still traverse the fixed-width `vmap`; result adoption is
masked. Neither inactivity nor shorter logical history changes the compiled
map width. Sources: `selected_rollout.py:144-173,245-268,350-365`;
`AUDIT:4143-4154`.

### 2.3 Research qualification boundary

**SOURCE FACT (task contract).** The hard-gate benchmark is broader than the
current Timed Turn. Its warmed per-turn boundary starts with compiled,
device-resident pre-action HSM state and an authority-legal selected action. It
must include every semantic preparation, incremental HSM-state/cache update,
and synchronization required to return the caller-consumed Follow/Violation
and the persistent HSM state needed by the next turn. It ends only when those
outputs are ready. Required host/device transfers cannot be hidden outside it.

The policy network's action selection, raw Hanabi authority transition, reward
calculation, and PPO update are separate caller work unless a candidate makes
them necessary to its HSM result or persistent-state update. Compilation may be
reported separately only when every runtime shape is fixed and all gameplay
uses the precompiled executable. A later shape-triggered compilation counts as
turn latency.

**INFERENCE.** The current profiler Timed Turn covers the complete internal
`evaluate_selected_action` call but excludes current replay advancement and the
final ready/barrier operations. It therefore supplies baseline evidence but is
not, by itself, a complete hard-gate measurement under the task contract.

## 3. Profiler process and executable lifecycle

### 3.1 Closed workload coordinates

**SOURCE FACT.** Selected Rollout Timing is a fresh supervised worker process
with fixed coordinates:

| Coordinate | Current value |
| --- | ---: |
| Backend | CPU only |
| Live players / hand size | 5 / 4 |
| Requested games | 1 through 10 |
| Run seed / first game index | 0 / 0 |
| Corpus | `willflame_hgroup_level1_5p_v1` |
| Recorded action rectangle | `[G,72]`, padded with `-1` |
| MCVP passed to selected classifier | `False` |

Sources: `profiler/timing_configuration.py:13-43`;
`profiler/selected_rollout.py:36,94-141,156-173,667-723`.

**SOURCE FACT.** `hsm-profiler` samples the whole-command clock before argument
parsing, supervises a child using the same Python executable and
`-m obl.obl_train.conventions.h_group.profiler.worker`, and the worker imports
and executes the selected rollout. Sources: `profiler/command.py:82-129`;
`profiler/worker.py:185-195,253-321`;
`profiler/supervision.py:450-481`.

### 3.2 Exact lower/compile/invoke/synchronize sequence

**SOURCE FACT.** The sequence is strict:

```text
emit PREPARATION
  rectangularize actions; construct 5p JAXMARL authority
  vmap reset/initialize archives; construct collector and jitted rollout
emit LOWERING
  lowered = jitted_rollout.lower(initial_tree)
emit COMPILATION
  executable = lowered.compile()
emit EXECUTION
  final_tree = executable(initial_tree)       # exactly one invocation
  final_tree = jax.block_until_ready(final_tree)
  jax.effects_barrier()
  timed_turns = collector.snapshot()
  project and validate synchronized result
```

Sources: `selected_rollout.py:689-723`;
`rollout_execution.py:38-102`; ordering assertion in
`test_selected_rollout_timing.py:321-367`.

**SOURCE FACT.** The executable contains a scalar `lax.while_loop` whose
condition is `turn < 72 and any(active)`. Turn 0 is the first timed runtime
iteration; there is no post-compilation warm-up. Eager preparation can dispatch
asynchronous JAX work because it has no intervening readiness block. Sources:
`selected_rollout.py:286-373`; `AUDIT:302-341`.

### 3.3 Progress and timeout semantics

**SOURCE FACT.** Lifecycle rows are parent/protocol phases, not a partition of
exclusive device-kernel time. `Executing requested games` ends when the parent
observes the first start frame, so its displayed `0.000 s` is only a rounded
lead-in and is not full-game execution time. A completed Turn row is replaced
with the worker-clock callback duration. Sources: `profiler/progress.py:421-495`;
`AUDIT:302-332,1030-1053`.

**SOURCE FACT.** The timeout monitor compares the whole-command elapsed clock
against the configured ceiling and only then begins process-tree cleanup.
Therefore an open Turn receives no manufactured duration. Sources:
`command.py:122-129`; `supervision.py:354-447`;
`progress.py:462-482`; timeout contract test source at
`test_profiler_supervision.py:228-285`.

**SOURCE FACT / discrepancy guard.** The current CLI default is 120 seconds
(`profiler/configuration.py:14,38-46`). `AUDIT`'s 300 seconds describes the
supplied command/output, not the current default. These statements do not
conflict.

### 3.4 Callback semantics and HSM-off

**SOURCE FACT.** Both callbacks are ordered JAX effects. The start callback's
returned scalar Boolean is the predicate of a `lax.cond`; only its permitted
branch contains the classifier and stop callback. This is a control dependency,
not a passive timestamp annotation. Sources: `rollout_callbacks.py:59-94`;
closed-JAXPR assertions in `test_selected_rollout_timing.py:370-431`.

**SOURCE FACT.** HSM-off retains the loop, action lookup/prevalidation,
callbacks, permit-controlled conditional, same-shaped returned arrays,
downstream authority/replay advancement, final synchronization, and result
validation. It substitutes an inert classifier and traces no semantic engine.
Sources: `selected_rollout.py:176-185,286-373`;
`test_selected_rollout_timing.py:433-467`; `AUDIT:1016-1028,4178-4183`.

**INFERENCE.** HSM-off is an instrumentation-floor control. Its mean cannot be
subtracted from HSM-on to recover an uninstrumented semantic-kernel time because
the callback-controlled branch can change scheduling, fusion, and
materialization non-additively.

## 4. Production wrapper and transform topology

### 4.1 State and wrapper nesting

**SOURCE FACT.** The canonical training route is composed as:

```text
raw jaxmarl Hanabi authority
  -> HGroupWrapper
  -> ConventionRewardLogWrapper

LogEnvState
  .env_state: HGroupWrapperState
    .env_state: raw Hanabi authority state
    .hsm_lane.archive: current generation archive
```

`make_train` selects `HGroupRuntime` only when `VERIFIER_TYPE == "h-group"`,
wraps the environment, then adds the logging wrapper. Sources:
`train.py:85-127`; `training.py:21-60`; `wrapper.py:19-61`;
`wrappers.py:62-112`; state-unwrapping at `production_step.py:100-114`.

**SOURCE FACT.** Per environment lane, `HGroupWrapper.step` selects the current
acting roster player's one action, classifies it against the pre-transition
archive, advances raw authority, appends that accepted action to replay, and
either returns the advanced lane or resets both authority and archive at
terminal. Only acting-player Follow/Violation and reset metadata are exposed in
`info`. Sources: `wrapper.py:63-148,158-210`.

### 4.2 Checked configuration is two-player, not five-player

**SOURCE FACT.** The checked canonical config has:

| Field | Value |
| --- | ---: |
| `ENV_KWARGS.num_agents` | 2 |
| `NUM_ENVS` | 1,024 per mapped device |
| `NUM_STEPS` | 128 |
| `TOTAL_TIMESTEPS` | 10,000,000,000 |
| `LOG_INTERVAL` | 1,000 |
| `OBL` / `DEBUG` | `false` / `false` |
| `VERIFIER_TYPE` / MCVP | `h-group` / `false` |

Source: `config/ippo_maxent_hsm_rcpo.yaml:4-10,34-48,50-70`.
`test_configuration_routes.py:150-172,198-208` asserts the canonical route and
builder wiring, but those assertions are not a production benchmark.

**INFERENCE.** This checked config establishes production composition, not the
five-player objective's runtime. Five-player validation needs the five-player
topology/capacities and cannot inherit a two-player timing claim.

### 4.3 Logical transform stack and exact logical counts

**SOURCE FACT.** For the checked config, the source-level composition is:

```text
Python loop over 76 outer updates
  pmap(update_agents) across jax.device_count() devices
    @jax.jit update_agents
      scan 1,003 update steps
        scan 128 environment turns
          production_step
            vmap 1,024 env.step calls per device
              @jax.jit ConventionRewardLogWrapper.step
                HGroupWrapper.step
                  evaluate_selected_action once per environment lane
        PPO epoch/minibatch scans (no environment/HSM call)
```

Sources: `train.py:391-443,1025-1114,1116-1147`;
`production_step.py:213-227`; `wrappers.py:69-94`;
`AUDIT:4201-4270`.

The mapped device count comes from `jax.device_count()`. “GPU” variable names
and log text do not establish the hardware type returned by a particular
runtime.

**PROVED BOUND.** Configuration arithmetic gives:

```text
NUM_UPDATES                = 76,293
NUM_OUTER_UPDATES          = 76
NUM_UPDATES_PER_INNER_LOOP = 1,003

logical selected evaluations per device per pmapped_update
  = 1,003 * 128 * 1,024
  = 131,465,216

if all 76 Python iterations complete:
  executed update steps per device = 76,228
  logical selected evaluations per device = 9,991,356,416
```

The nested integer divisions leave 65 nominal updates undispatched. These are
logical evaluations, not serial calls, kernel counts, FLOPs, or elapsed-time
bounds. Source derivation: `train.py:163-174,391-443,1113-1147` and the config
above; reconciled arithmetic at `AUDIT:4219-4251`.

### 4.4 Production callbacks, readiness, and gradients

**SOURCE FACT.** Production has no `TimedTurnCollector`, no profiler start/stop
callbacks, and no equivalent per-action callback-controlled `lax.cond`. In the
adaptive HSM route it skips the legacy trajectory-metrics callback, but still
executes `log_global_metrics` through one `io_callback` per update step.
`jax.block_until_ready(update_states)` occurs after the complete pmapped update;
there is no matching training `effects_barrier()`. Sources:
`train.py:459-465,1085-1114,1142-1147`; `AUDIT:4272-4285`.

**SOURCE FACT.** Follow/Violation and replay advancement are stopped-gradient,
so HSM is repeated forward-rollout work and is not traversed by PPO
backpropagation. Sources: `projections/selected.py:125-149`;
`replay/__init__.py:125-137`; `AUDIT:4287-4294`.

**INFERENCE.** The printed production `Time for Update` includes tracing or
compilation on a first call, all mapped rollout work, PPO work, callbacks, and
returned-state readiness. It cannot isolate selected-action latency. Static
source also does not prove that all later calls reuse one physical executable;
it proves only stable source shapes and reuse of one constructed pmapped
callable at the Python level.

## 5. Static topology, dynamic prefixes, and fixed capacities

### 5.1 Global and topology-specific geometry

**SOURCE FACT / PROVED BOUND.** Replay arrays use global Standard Hanabi axes
even when the live topology has a shorter reachable game:

| Coordinate | Global | Five-player | Checked two-player |
| --- | ---: | ---: | ---: |
| Players / maximum hand slots / identities / cards | `5 / 5 / 25 / 50` | `5 / 4 / 25 / 50` | `2 / 5 / 25 / 50` |
| Global transitions / boundaries | `89 / 90` | archive still `89 / 90` | `89 / 90` |
| Topology transitions `H` / boundaries | — | `72 / 73` | `89 / 90` |
| Canonical actions including No-op | global max 49 | 49 | 21 |
| Selected Knowledge / merge cache rows | — | `0 / 0` | `0 / 0` |
| Compact license rows / direct physical width | — | `181 / 4` | `107 / 5` |

Sources: `replay/limits.py:5-12`;
`solver/capacities.py:80-115,199-255`; `AUDIT:3602-3649`.

### 5.2 Full action-local plan capacities

**SOURCE FACT.** Each selected call constructs fixed-capacity plan arrays. The
five-player and checked two-player row capacities are:

| Relation | 5p | 2p | Relation | 5p | 2p |
| --- | ---: | ---: | --- | ---: | ---: |
| Decisions | 1,058 | 1,474 | Guards | 112 | 99 |
| Knowledge Frames | 1,460 | 720 | Identity Restrictions | 77,098 | 40,995 |
| Cardinalities | 1,825 | 2,250 | Focused Interpretations | 288 | 356 |
| Play Connections | 288 | 445 | Play Prerequisites | 1,152 | 1,780 |
| Witnesses | 576 | 890 | Obligations | 576 | 890 |
| Progress | 288 | 445 | Action Licenses | 19,862 | 14,625 |
| Sources | 72 | 89 | Provenance | 3,600 | 4,450 |
| Output Contributions | 2,785 | 3,084 | Physical Predicate Sets | 3,360 | 1,485 |
| Predicate Formulas | 400 | 400 |  |  |  |

Every table has a scalar count and a full-capacity validity array. A logical
prefix changes masks/loop bounds, not array shapes. Sources:
`solver/capacities.py:15-34,117-196`;
`AUDIT:3651-3691`; capacity proof test source at
`test_capacity_proofs.py:18-69`.

### 5.3 Representative transient shapes

**SOURCE FACT.** Important current shapes include:

```text
prepared boundary validity                            [90]
hands by boundary/player/slot                         [90,5,5]
identity domains                                      [90,50]
remaining identity counts                             [90,25]

Source active/focus                                   [H,5]
Source prerequisites                                  [H,5,5]
Source candidate card IDs                             [H,5,5,5]
boundary connection support                           [H+1,H,5]
boundary candidate IDs by prerequisite                [H+1,H,5,5]
dependency nodes / edges                              [H*5*6]

physical-witness domain stack                         [51,50] uint32
```

For the displayed boundary-candidate field, five players retain 131,400 `int8`
elements (`73*72*5*5`); two players retain 200,250. Sources and full shape
ledger: `AUDIT:3762-3809`.

### 5.4 Static versus data-dependent dimensions

**SOURCE FACT.** Static specialization coordinates include topology, hand/action
geometry, table capacities, MCVP behavior, profiler game width, production
`NUM_ENVS`, scan lengths, device map width, and pytree shapes/dtypes. Runtime
values include selected action, archive generation/count, current actor,
history-valid masks, logical plan counts, active-lane masks, and search/fixed-
point control values.

**SOURCE FACT.** The profiler while-loop trip count and many semantic loops are
data-dependent but statically bounded. Logical history prefixes mask full
arrays; they do not trigger a new shape per turn. The selected and profiler
projections share one action-local runtime shape for a given topology. Sources:
`solver/capacities.py:225-261`; `selected_rollout.py:286-373`;
`test_capacity_proofs.py:57-69`; `AUDIT:3858-3879`.

**INFERENCE.** Later turns do not have a source-level reason to recompile merely
because `transition_count` changes. This does not prove backend cache behavior
across fresh processes or production invocations; compilation/cache logs are
absent.

## 6. Per-lane logical memory and batch implications

### 6.1 Persistent archive payload

**PROVED BOUND.** Combining the archive constructor's fixed shapes and explicit
dtypes on the current JAXMARL normalization route gives exactly 254,500 logical
payload bytes per lane (about 248.535 KiB):

| Major field group | Bytes |
| --- | ---: |
| Topology/counters, boundary scalars, hands, geometry, registry, public state, transition facts | 25,050 |
| Transition touch masks | 4,450 |
| Grounded validity and masks | 40,500 |
| Remembered identity masks | 90,000 |
| Literal-gotten checkpoints | 4,500 |
| Literal identity domains | 90,000 |
| **Total** | **254,500** |

The grouped first row is the sum of `AUDIT:3821-3827`; the exact ungrouped
ledger and source constructors are at `AUDIT:3811-3856`,
`replay/archive.py:144-272`, and `replay/state.py:197-300`.

**PROVED BOUND.** Archive-only logical replication is:

| Composition | Logical payload |
| --- | ---: |
| One profiler game | 254,500 bytes |
| Maximum profiler width 10 | 2,545,000 bytes (about 2.427 MiB) |
| Checked `NUM_ENVS=1024`, per mapped device | 260,608,000 bytes (about 248.535 MiB) |
| Across `D` mapped devices | `260,608,000 * D` bytes of archive payload |

The archive axes are global, so the persistent archive byte count is the same
for a five-player lane and a two-player lane on this route.

### 6.2 Ephemeral semantic payload

**PROVED BOUND.** The ten plan-table field groups explicitly byte-counted in
`AUDIT:3730-3750` sum to 7,831,101 logical bytes for one five-player
action-local plan. This is a partial logical payload: seven plan relations and
other carried values are additional. It is not a peak-memory measurement.

**SOURCE FACT.** Full five-player licenses are scanned before compacting to 181
rows; the prepared-boundary, Source-graph, witness stack, solver continuations,
and fixed-point values are additional per-call transients. None is retained in
the lane returned to the next turn. Sources: `AUDIT:3752-3809,3927-3966`.

**INFERENCE.** Multiplying constructor payload by apparent `vmap` width gives a
logical batching concern, not a physical-residency result. XLA can fuse,
eliminate padding, alias, or reuse buffers. No current buffer assignment, peak
device-memory trace, host-transfer trace, or liveness report establishes actual
allocation. Sources: `AUDIT:3594-3600,3881-3890`.

## 7. Retained state versus rebuilding

### 7.1 What survives a nonterminal production turn

**SOURCE FACT.** The complete HSM lane schema has exactly one field:
`HGroupLaneState.archive`. `HGroupWrapperState` retains that lane alongside raw
authority state. The archive retains generation/topology counters, Stable Card
birth/location/identity history, every accepted transition and outcome, public
boundary state, Grounded Repairs, remembered identity masks, literal-gotten
checkpoints, and literal clue domains. Sources:
`replay/__init__.py:44-52`; `wrapper.py:19-24`;
`replay/state.py:197-300`; `AUDIT:3898-3916`.

**SOURCE FACT.** Static Python objects retain the wrapped environment, MCVP
Boolean, and an `lru_cache(maxsize=4)` of immutable `RuntimeShape` metadata.
That cache contains capacities, not archive-dependent semantic answers. Source:
`wrapper.py:36-51`; `solver/capacities.py:225-249`.

### 7.2 What is rebuilt on every selected action

**SOURCE FACT.** None of these values is carried into the next call:

| Rebuilt value | Cross-call retention |
| --- | --- |
| Selected request and observer projection / all 90 prepared actor rows | None |
| Empty/literal 17-table plan and chronological Knowledge solutions | None |
| Installed Sources, accepted-action meanings, first Source graph | None |
| Mistaken Action fixed point / disabled-source mask | None |
| Second Source graph and current meanings/plan | None |
| Compacted license plan, relevance closure, Decision order | None |
| Decision DFS, Semantic Cell traversal, witness/cardinality/matching continuation | None |
| Knowledge/Cardinality answer cache | Fresh zero-row structure; no hit or retained answer |
| Final Follow/Violation | Returned for current action only |

Sources: `projections/selected.py:99-149`; `AUDIT:3927-3966,4009-4034`.

**SOURCE FACT.** There are exactly two Source-graph compiler calls per selected
evaluation: one before accepted-history interpretation and one after fixed-point
convergence for current interpretation. The graph is not rebuilt on each
fixed-point pass. Source reconciliation: `AUDIT:3992-4007`.

**SOURCE FACT.** Call-local reuse exists: the prepared boundary feeds all later
compilation, the accepted plan and first graph feed all fixed-point passes, and
one Decision leaf reuses its base Knowledge solution while traversing its
Semantic Cells. This reuse is not cross-turn retention. `AUDIT:3968-3990`.

### 7.3 Advancement and terminal reset

**SOURCE FACT.** Nonterminal production classifies against the pre-transition
archive and returns the newly advanced archive. At terminal it constructs the
advanced terminal lane, but the returned wrapper state selects a newly reset
authority/archive generation; production does not expose the completed
terminal archive. Sources: `wrapper.py:89-148`; `AUDIT:4044-4071`.

**SOURCE FACT.** The profiler does not auto-reset lanes: trusted games become
inactive and their completed authority/archive carry is frozen. Sources:
`selected_rollout.py:332-366,442-521`;
`test_selected_rollout_timing.py:564-597`.

## 8. Measurements, non-measurements, and Turn 0

### 8.1 Supplied observations only

**MEASURED.** The complete copied timing table is in `AUDIT:256-268`. Key rows:

| Quantity | HSM-off | HSM-on |
| --- | ---: | ---: |
| Lowering | 1.112 s | 23.161 s |
| Explicit compile | 0.764 s | 35.345 s |
| Completed Turn 0 | 0.000137500 s | 10.923 s |
| Completed timed turns | 53 | 1 |
| Timed-turn mean | 0.000069152 s | not reported |
| Terminal result | score 23 after 53 actions | none |
| Failure | none | Turn 1 open at whole-command timeout |

These are first-command, CPU, callback-instrumented values. There is no same-
coordinate warmed sample and no callback-free companion sample.

### 8.2 What Turn 0 proves about history

**SOURCE FACT / PROVED BOUND.** At Turn 0, logical history length `B=0`:

- no accepted historical action body is logically valid, although the fixed
  `H`-slot scan remains staged;
- Mistaken Action passes `p(0)=0`;
- historical exact-solve invocation count is zero; and
- the Early Game historical `B^2` contribution is zero.

Sources and qualifications: `AUDIT:343-362,3589-3592`.

**INFERENCE.** The measured 10.923 seconds cannot be blamed on historical replay
or historical exact solves. It still brackets fixed observer preparation, full
plan construction, current chronological Knowledge, fixed historical scan,
two Source graphs, fixed-point setup/finalization, current compilation, current
exact solve, and callback/scheduling effects. No current evidence attributes
elapsed time among those stages.

### 8.3 Explicitly unmeasured

**SOURCE FACT (evidence absence).** The repository/supplied output provides no:

- authoritative Turn 1 duration or turn-growth curve;
- internal work ledger for Decision/Semantic Cell/witness/cardinality/matching
  events at the supplied coordinates;
- per-stage host/device trace across the Timed Turn;
- callback-free same-coordinate comparison;
- warm identical-input repeat;
- retained StableHLO/HLO, kernel, compile-cache, or buffer-assignment evidence;
- actual peak device memory, buffer liveness/aliasing, or host-transfer volume;
- profiler width-scaling or heterogeneous-lane scaling measurements;
- production selected-action latency, batch makespan, throughput, or memory;
- profiler CPU model, thread/runtime flags, or callback-free CPU baseline;
- runtime-confirmed production accelerator, JAX/jaxlib build, flags, or raw
  samples.

Canonical missing-evidence ledger: `AUDIT:4417-4426`. `pyproject.toml:10-12`
pins JAX/jaxlib 0.4.33 and a JAXMARL revision, but a dependency declaration is
not runtime-environment evidence.

**INFERENCE.** The open Turn 1 does not establish that runtime is exponential in
turn number. The only safe statement is that Turn 0 was already unacceptable
and the first bracket with history did not finish before the command-wide
deadline. Source: `AUDIT:364-370,4405-4412`.

## 9. JAX execution requirements and batch terminology

### 9.1 Constraints for any exact replacement benchmark

**SOURCE FACT (task contract).** The supported path must have:

- static shapes and predictable bounded memory for each compiled topology;
- `jit` compatibility with no Python loop on the timed path;
- no per-turn host callback or host-controlled semantic decision;
- no data-dependent recompilation during gameplay;
- compatibility with `vmap` over simultaneous games, temporal `scan`, and
  device-level parallelism such as `pmap`;
- device-ready result synchronization for every timed JAX sample; and
- honest separation of lowering, compile, first execution, warmed execution,
  cache construction/invalidation, transfer, batch makespan, and throughput.

**INFERENCE.** The current semantic operation is JAX-stageable and has fixed
shapes, but the profiler callback bracket is intentionally not production
composition. Production transformability is established at the source/dataflow
level; production latency, memory, and scaling remain unmeasured.

### 9.2 Required terminology

| Term | Exact use |
| --- | --- |
| Scalar selected-action latency | Ready time for one semantic lane under a declared one-lane executable boundary |
| Batch makespan | Ready time for the entire mapped heterogeneous batch; this is the profiler Turn unit for `G>1` |
| Throughput | Completed selected actions divided by a directly measured interval |
| Per-lane quotient | Batch makespan divided by width; useful derived throughput arithmetic, never measured lane latency |
| End-to-end update time | Policy, mapped environment/HSM turns, trajectories, PPO work, callbacks, and synchronization in one production update |
| First-call latency | May include tracing/compile/runtime initialization unless an explicit lifecycle excludes them |
| Warmed latency | Same fixed executable after declared warmups, with readiness synchronization and no hidden required maintenance |

Sources: `AUDIT:4296-4327`; current collector unit at
`timing_collector.py:45-51`.

## 10. Source/test concordance

The tests below were inspected but not run in this task.

| Contract | Owning source | Read-only test assertion |
| --- | --- | --- |
| One lower/compile/invoke, ready, barrier, snapshot order | `rollout_execution.py:38-102` | `test_selected_rollout_timing.py:321-367` |
| Start permit gates semantic work and stop callback | `rollout_callbacks.py:18-94` | `test_selected_rollout_timing.py:370-431` |
| HSM-off preserves callbacks but omits HSM trace | `selected_rollout.py:176-185` | `test_selected_rollout_timing.py:433-467` |
| Timed HSM-on equals direct selected action for active lanes | `selected_rollout.py:156-173` | `test_selected_rollout_timing.py:470-561` |
| One duration belongs to each concurrent fixed-width turn | `timing_collector.py:45-181` | `test_selected_rollout_timing.py:564-597` |
| Start publication precedes start clock; completion follows stop clock | `timing_collector.py:85-181` | `test_profiler_progress.py:68-102` |
| Timeout supervises and cleans the owned process tree | `supervision.py:354-481` | `test_profiler_supervision.py:228-285` |
| Selected/profiler share width-one runtime shape | `solver/capacities.py:225-261` | `test_capacity_proofs.py:31-69` |
| Two-player selected JAXPR has no global action-catalogue axis | `projections/selected.py:125-149` | `test_replay_architecture.py:108-127` |
| Replay owner composes with JIT and independent lanes | `replay/__init__.py:87-137` | `test_workflow_adapters.py:16-39,76-108` |
| Canonical config reaches HSM `make_train` route | `train.py:85-127` | `test_configuration_routes.py:150-208` |

## 11. Discrepancy audit

**SOURCE FACT.** No material discrepancy was found between `AUDIT` §§3, 6, and
10–13 and the current owning source/test definitions inspected for this dossier.
The following precision guards prevent apparent conflicts:

1. `AUDIT`'s 300-second ceiling is the supplied run's configured ceiling; the
   current CLI default is 120 seconds.
2. “One compiled selected rollout” means the entire `lax.while_loop` executable,
   not a fresh standalone executable invocation of `evaluate_selected_action`
   per turn.
3. “Concurrent Timed Turn” is protocol vocabulary for one batch bracket. It is
   not proof of physical parallel lane execution.
4. The `@jax.jit` wrapper inside `pmap`/`scan` is a logical source transform
   boundary; source does not prove separate physical executables or kernels.
5. The checked production route is two-player. The profiler and research
   objective are five-player; no timing transfers numerically between them.
6. Archive and plan bytes are logical source payloads, not allocation peaks.
7. HSM-off is an instrumentation floor, not an HSM-free production baseline or
   an additive callback-cost estimate.
8. Test assertions are source concordance here, not newly executed evidence.

**INFERENCE.** Any later report that claims a removed cost, stable warmed
execution, sub-second worst case, or production-suitable batching must supply
evidence beyond this current-state trace: the dossier deliberately establishes
the baseline boundary and evidence gaps, not such a result.
