# Parallel-v2 common-caller prototype

Status: source-reviewed, research-only candidate. The import-light source gate
and one fake-v2 terminal-workflow node have passed in isolated coordinator runs;
G=1, MCVP-off real-v2 scalar parity has also passed. Broader real-v2 semantic
parity and performance remain unexecuted. This does not qualify the production
Selected Rollout Timing workflow, the project common caller, or either latency
target.

## Question

Can the frozen parallel-v2 selected-action module be called once per Timed Turn
inside the genuine compiled rollout control flow, while preserving ordered
callback timing, heterogeneous game completion, and atomic workflow state?

The prototype answers only whether that integration has a coherent executable
shape. It is not a production promotion. ADR 0024 requires selected-action
training and Selected Rollout Timing to share one canonical HSM engine;
production therefore cannot import this second research implementation.

## Deep module interface

The module exposes one interface:

```python
execute_selected_rollout(
    games,
    *,
    hsm_enabled=True,
    mcvp_enabled=False,
    clock_ns=perf_counter_ns,
    event_sink=None,
    phase_callback=lambda phase: None,
)
```

All padding, substitution, callback control, v2 scheduling, retained-state
completion, transition attempts, and four-owner commits stay behind that seam.
It returns the existing production `SelectedRolloutResult` shape and invokes
the existing final validator. The two MCVP profiles are separate static JAX
specializations through the same interface. Bounded v2 failure bits remain an
internal carry certificate and do not leak schedule evidence into that result.

## Exact turn sequence

For `G` requested games, the module closes over the smallest reviewed
power-of-two width `N`:

| G | N |
|---:|---:|
| 1 | 1 |
| 2 | 2 |
| 3–4 | 4 |
| 5–8 | 8 |
| 9–10 | 16 |

Each iteration of one scalar compiled `lax.while_loop` is:

```text
prevalidate G selected actions
  -> ordered start callback with the authentic G-wide active mask
  -> scalar permit condition
       true:
         substitute inactive/terminal G lanes from first execution-active donor
         append donor copies for N-G pad lanes
         run exactly one N-wide parallel-v2 selected-action call
         restore inactive public retained state
         reduce every N-wide proposed retained leaf into a completion dependency
         ordered stop callback(
           action, Follow, Violation, valid, bounded failure bits, dependency
         )
       false:
         no parallel-v2 call and no stop callback
  -> require callback action identity
  -> attempt authority and CanonicalReplay transition without adopting it
  -> form one commit mask:
       prevalid
       & stop_valid
       & action_unchanged
       & accepted
       & archive_consistent
       & terminal_matches_expected_final_action
  -> use that same mask for authority, CanonicalReplay, RNG, and retained state
  -> record a committed terminal action, then freeze its lane
```

`parallel_v2.next_carry.lanes` remains pre-transition. The workflow advances
Game Authority and `CanonicalReplay` itself, then pairs that advanced lane with
the retained state proposed at the same pre-transition coordinate. Inactive,
terminal, and pad substitutions never become public state.

The HSM-off specialization retains the ordered callback instrumentation floor
but does not invoke parallel v2.

## Static evidence files

- `parallel_v2_common_caller.py`: research adapter and sole public interface.
- `test_parallel_v2_common_caller_source.py`: hash, seam, control, and atomicity
  contract without importing JAX code.
- `test_parallel_v2_common_caller_behavior.py`: substitution, restoration,
  completion, action-identity, terminal-chronology, atomic-commit, exact HSM-off
  parity, compile-once phase counters, heterogeneous authentic G=10/N=16
  workflows under both MCVP profiles, and a synthetic all-live B71 peer stress.
- `test_parallel_v2_common_caller_hlo.py`: permitted/denied JAXPR ancestry,
  callback topology, lowered fake-v2 workflow shape, and both real G=10/N=16
  call-site profiles.

The implementation pins the six frozen parallel-v2 runtime modules. Their own
loaders recursively pin the integrated/serial candidate graph. It additionally
pins a sorted manifest of every Python/JSON file under the canonical H-Group
source tree, the Game Seed implementation and contract, `pyproject.toml`,
`uv.lock`, the direct production timing seams, and ADR 0024. This layered
closure binds CanonicalReplay, corpus data, profiler protocol/result validation,
the JAX/JAXMARL revision contract, and the candidate graph. A source mismatch
fails import rather than silently changing the experiment.

The max-history campaign deliberately cycles four separately hash-pinned,
authority-validated 72-action games across ten lanes. It is a synthetic peer
isolation stress, not evidence that ten distinct max-history Preset Games exist.
It requires every peer to stay live through B71, records no B72, checks all four
candidate owners for peer contamination, then separately checks a clean B0
initial carry. The authentic heterogeneous G=10 test independently checks that
a fresh compiled rollout commits B0 under both profiles. These are separate
finite invocations; the prototype does not claim same-executable generation
rollover evidence.

The parity evidence is layered because production has no retained-state owner:
the authentic G=10 tests compare authority, CanonicalReplay, RNG, chronology,
and callback masks to the canonical production common caller; compare Follow
and Violation to the production selected-action operation under both MCVP
profiles; and compare retained state to the frozen scalar selected component at
G=1. There is no independent production oracle for the candidate's fourth,
retained owner. This unresolved cross-implementation oracle gap is another
reason the prototype cannot support a promotion or equivalence claim.

## Execution gate

The source hashes were frozen and the independent static review passed before
the coordinator executed any gate. Do not collect the three test files in one
process.

### Executed isolated records

The coordinator ran the import-light source gate exactly as follows:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_source.py -q
```

It passed 14/14 tests with process exit `0` and tool wall time `0.524s`. The
gate imported neither JAX nor candidate runtime code and emitted no raw
artifact. This is source-contract evidence only.

The required environment check was then run exactly as follows:

```bash
uv run python -c "import jax; print('JAX:', jax.__version__)"
```

It reported `JAX: 0.4.33`, exited `0`, and had tool wall time `0.601s`.

The coordinator next ran the smallest documented compiled-workflow debugging
node:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_genuine_compiled_rollout_preserves_terminal_workflow_with_fake_v2 -q
```

It passed 1/1 test with process exit `0` and tool wall time `7.339s`; no raw
artifact was emitted. This establishes only fake-v2 integration-mechanics
debugging evidence. It is not real-v2 semantic evidence, synchronized reference-
host timing evidence, or latency evidence.

The coordinator then ran the G=1, MCVP-off real-v2 scalar-parity node exactly as
follows:

```bash
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_real_g1_complete_common_caller_matches_scalar_every_turn_and_state[False]' -q
```

It passed 1/1 test with process exit `0`, approximate aggregate tool wall time
`6m46s` (about `406s`), and no raw artifact. The node established full 53-turn
scalar Follow, Violation, and retained-state parity for G=1 with MCVP disabled.
That aggregate wall time is not latency evidence: it includes import,
compilation, callbacks, and oracle execution rather than isolating synchronized
Timed Turn runtime.

The exact G=1 counterpart with MCVP enabled then ran in its own fresh process:

```bash
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_real_g1_complete_common_caller_matches_scalar_every_turn_and_state[True]' -q
```

It passed 1/1 test with process exit `0`, approximate aggregate tool wall time
`6m20s` (about `380s`), and no raw artifact. Both static MCVP profiles therefore
have complete G=1 scalar Follow, Violation, and retained-state parity at the
frozen code/test hashes. As above, this aggregate pytest wall includes import,
compilation, callbacks, synchronization, and oracle work; it is not a Timed
Turn latency measurement.

The HSM-off G=10 canonical-workflow comparison then ran alone:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_hsm_off_g10_matches_the_complete_production_workflow -q
```

It passed 1/1 test with process exit `0`, tool wall time `10.194s`, and no raw
artifact. This establishes exact public workflow and callback-mask parity for
the instrumentation floor; it deliberately does not exercise v2 semantics or
provide latency evidence.

The compile/execution ownership node then ran alone:

```bash
uv run pytest prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_rollout_execution_lowers_compiles_and_invokes_exactly_once -q
```

It passed 1/1 test with process exit `0`, tool wall time `5.697s`, and no raw
artifact. Its phase trace contained exactly one lowering, one compilation, one
executable invocation, one result synchronization, and one effects barrier.
This is execution-ownership evidence, not latency evidence.

### Aborted heterogeneous G=10/N=16 gate

The coordinator next started the real heterogeneous G=10/N=16 MCVP-off
parity check in a fresh process:

```bash
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_real_g10_n16_matches_canonical_workflow_and_selected_semantics[False]' -q
```

The process produced no pytest result or raw artifact. At about 47.5 minutes it
was still consuming approximately one CPU core inside the compiled XLA
`WhileThunk`; the Python main thread was blocked in
`PyArray::BatchedBlockUntilReady`. The candidate call occurs before the HSM-off
floor and per-turn scalar oracle in this test, so the observed interval cannot
be attributed to those later comparisons. An interrupt was not serviced inside
the native call; the coordinator terminated the exact pytest child and the
unified process exited `143`. This is an explicit manual abort and negative
workflow-performance diagnostic, not a timeout, pass, test failure, or latency
sample.

The node injects a deterministic counter clock whose callback measurements are
always `13ns`, so it could never establish real latency even if allowed to
finish. Static trace also shows why this result matters: every one of up to 56
outer rollout turns invokes v2 once; N=16 then serially scans two C=8 chunks,
and the ten live lanes occupy five sequential S=2 semantic groups per turn.
Literal/atomic materialization and current compilation/folds add nested serial
loops within those groups. The source therefore preserves the desired single
call site but does not yet expose useful simultaneous-game execution at the
common-caller level.

All further real-v2 common-caller JAX nodes, including MCVP-on, B71 peer stress,
and common-caller HLO topology, are paused. The next gate is source-level
performance redesign and independent rereview; only after that should one
isolated synchronized N=16 diagnostic be authorized. A future pass could
establish integration mechanics, not latency by itself. Only an independently
reviewed synchronized run through the revised common caller on the declared
M3/16 GB CPU reference host can support a genuine Selected Rollout Timing
performance claim.

The source/process diagnosis is frozen in
`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md`, SHA-256
`e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252`.
It ranks serial lane worklists first, unresolved pair-route cost second,
repeated static-width certification/compiler work third, and callback/carry
traffic fourth; its next gate is a bounded candidate-only real-clock route
ledger rather than another full workflow.
