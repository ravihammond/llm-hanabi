# Timing selected-action HSM work inside a compiled full-game rollout

## Decision

The requested measurement is possible under the repository's pinned JAX
0.4.33. It requires an ordered `jax.experimental.io_callback` returning a
runtime scalar permit that controls a `jax.lax.cond`; `jax.debug.callback` and
an optimization barrier are not reliable substitutes.

The callback pair must surround the **batched selected-action HSM operation**
inside one compiled, batch-level full-game loop:

```text
compiled while/scan iteration
  preset action selection
  start io_callback: publish Turn X, record time, return scalar permit
  cond(permit)
    true: vmap(the existing selected-action HSM) over the fixed game width
          stop io_callback: record time, publish completion, return results
    false: no HSM and no stop callback
  the existing authority/archive advancement
```

The start callback's returned value is not incidental. Selected-action ancestry
alone is incomplete because the lane and active mask can independently feed
pure classifier work. Likewise, an optimization barrier constrains only work
that depends on its outputs; operations after it that are independent of those
outputs can still execute early. The runtime permit instead controls whether
the complete HSM branch executes. Downstream rollout code consumes only the
values returned by the stop callback. This gives the compiler the complete
control and data chain:

```text
start callback -> permit-controlled HSM branch -> stop callback -> result/carry
```

Use one callback pair per **parallel batch turn**, not one pair per game lane.
For one game, that is naturally one game turn. For two through ten vectorized
games, it is the wall-clock latency of the real batched HSM invocation, with
the active-lane mask recorded alongside it. A vectorized device operation does
not have separately observable wall-clock intervals for its individual lanes.
As in normal vmapped evaluation, finished lanes retain their old carry while
the fixed-width body continues until the last lane terminates; their discarded
body work is not dynamically compacted out of the batch.

This is a small integration seam, not a claim that callbacks are free. The
reported duration is the host-observed latency of the instrumented HSM region,
including the callback/device rendezvous at its edges. HSM-off measures that
instrumentation floor. Report raw on and off measurements; do not present their
difference as an exact uninstrumented HSM time.

## Repository execution shape

The dependency pins are exactly JAX and jaxlib 0.4.33
([`pyproject.toml`](../../pyproject.toml#L10-L11)).

The canonical training route already has the right outer shape. It performs an
environment-lane `vmap(env.step)` inside the production step
([`production_step.py`](../../src/obl/obl_train/production_step.py#L213-L227))
and calls that batched production step from a compiled `lax.scan`
([`train.py`](../../src/obl/obl_train/train.py#L420-L443)). Within each scalar
environment step, `HGroupWrapper.step` selects the acting action, calls the
width-one `evaluate_selected_action`, then advances authority and the archive
([`wrapper.py`](../../src/obl/obl_train/conventions/h_group/wrapper.py#L88-L107)).
The exact selected-action operation is already isolated and has a
`selected_action_hsm` named scope
([`selected.py`](../../src/obl/obl_train/conventions/h_group/projections/selected.py#L99-L149)).

Folder evaluation has a different transformation order. `eval_folder` delegates
to `get_cross_play_scores`
([`eval_folder.py`](../../src/obl/obl_train/eval_folder.py#L400-L422)); that code
puts a scalar `lax.while_loop` inside `play_game`
([`utils.py`](../../src/obl/obl_train/utils.py#L180-L204),
[`utils.py`](../../src/obl/obl_train/utils.py#L296-L317)) and then applies game
and joint-policy `vmap`s outside it
([`utils.py`](../../src/obl/obl_train/utils.py#L333-L340)). It also deliberately
uses raw authority rather than constructing the canonical HSM when
`VERIFIER_TYPE == "h-group"`
([`utils.py`](../../src/obl/obl_train/utils.py#L119-L127)). Therefore the new
preset-driven integration mode should copy the **full-game semantics**, but
cannot simply insert ordered I/O callbacks into that existing
`vmap(while_loop(...))` expression.

## Why `debug.callback` is not a sound timer

JAX documents `debug.callback` as an innocuous debugging effect whose calls may
be dropped, duplicated, or reordered by higher-order primitives and
transformations. It returns no value. Its `ordered=True` option only orders it
relative to other ordered callbacks
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/debugging.py#L219-L264));
the official callback comparison consequently marks its execution as not
guaranteed
([JAX external-callback documentation](https://docs.jax.dev/en/latest/external-callbacks.html#flavors-of-callback)).

Those properties defeat a strict bracket. Passing Follow/Violation into a stop
debug callback makes that callback depend on the HSM, but a start debug callback
has no returned value that the HSM can consume. Ordering the two callback
effects orders their hidden effect tokens; it does not create a data dependency
from the first callback into the intervening pure HSM operations. JAX's effect
sequencing design explicitly identifies data dependence as the tool that
enforces computation order
([JEP 10657](https://docs.jax.dev/en/latest/jep/10657-sequencing-effects.html#enforcing-ordered-effects)).

`vmap` introduces another distortion: in 0.4.33 the debug-callback batching rule
unrolls a callback across the mapped axis
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/debugging.py#L104-L121)).
Thus a callback written around a scalar HSM becomes multiple host calls around
one vectorized operation, rather than one clean batch-turn bracket.

`debug.callback` remains useful for diagnostic logging, but not for the
authoritative timing result requested here.

## Why `io_callback` and `lax.cond` form the control bracket

`io_callback` is the JAX callback intended for impure host effects. It returns
values with declared static shapes and dtypes, and its execution is guaranteed
under the documented callback contract
([JAX external-callback documentation](https://docs.jax.dev/en/latest/external-callbacks.html#exploring-io-callback),
[`io_callback` API](https://docs.jax.dev/en/latest/_autosummary/jax.experimental.io_callback.html)).
In 0.4.33 its lowering marks the Python custom call as side-effecting, and the
ordered form threads an effect token through sequential calls
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/callback.py#L430-L470)).

The former action-pass-through design created one data dependency on the start
event, but it did not constrain work derived from the lane or active mask.
Ordered effects likewise sequence callback effects without inherently
constraining ordinary pure calculations. A
full-input optimization barrier does not turn the following source region into
an execution region: later operations that do not depend on barrier outputs may
still execute before the callback completes.

Instead, the start callback returns a scalar Boolean only after progress is
published and the timestamp is recorded. That opaque runtime value is the
predicate of `jax.lax.cond`; the true branch contains the complete classifier
and stop callback, while the false branch contains neither. XLA cannot select
and execute the HSM branch until the callback has produced the predicate
([`jax.lax.cond` API](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html),
[JAX external-callback documentation](https://docs.jax.dev/en/latest/external-callbacks.html)).

Returning the incoming action and Follow/Violation unchanged from the stop
callback makes rollout consumption wait for the stop event. The callbacks must
return NumPy values of exactly the declared shapes and dtypes; the 0.4.33
Python-callback lowering validates both
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/interpreters/mlir.py#L2774-L2805)).

A schematic batch-level adapter is:

```python
started = io_callback(
    timer.start_and_return_permit,
    jax.ShapeDtypeStruct((), jnp.bool_),
    turn_index,
    active_lanes,
    ordered=True,
)

action, follows, violates = jax.lax.cond(
    started,
    classify_then_stop,
    unstarted_failure_values,
    (lanes, action, active_lanes),
)
```

This is schematic rather than drop-in code: the `vmap` axes for the lane
pytree and static `num_players`/MCVP arguments must match the existing selected
projection. The important structure is that the ordered callbacks are outside
that `vmap`, the callback-returned scalar controls the branch containing every
HSM equation and the stop callback, and all remain inside the compiled game
loop. The real collector always returns `True`; a false result deliberately
leaves the Turn open so existing callback-protocol validation rejects the run.

## Control-flow and batching constraints in JAX 0.4.33

An ordered `io_callback` cannot itself be transformed by `vmap`; the 0.4.33
batching rule raises `Cannot vmap ordered IO callback`
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/callback.py#L412-L427)).
Unordered mapped callbacks are lowered through `lax.map`, and official docs
warn that their invocation order is not stable
([JAX external-callback documentation](https://docs.jax.dev/en/latest/external-callbacks.html#exploring-io-callback)).

Most importantly for the current eval implementation, the JAX 0.4.33 batching
rule for `while_loop` rejects ordered I/O effects under `vmap`, and rejects
unordered I/O effects when the mapped loop predicate is batched
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/lax/control_flow/loops.py#L1385-L1423)).
The current per-game `done` predicate becomes batched when the outer game
`vmap` is applied, so changing only `HGroupWrapper.step` to emit either kind of
I/O callback is not viable for that evaluator.

The supported composition is the inverse transformation order:

```text
jit(batch-level while/scan containing callbacks and vmap(HSM/step))
```

not:

```text
jit(vmap(per-game while/scan containing callbacks))
```

Both ordered I/O effects and ordinary I/O effects are registered as allowed
inside JAX control flow in 0.4.33
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/callback.py#L342-L355)).
Therefore a batch-level scalar loop predicate such as “any game lane is still
active” can own the ordered pair. The body operates on fixed-shape arrays for
one through ten games, records the active-lane mask, and preserves finished
lane carry while the remaining lanes finish. This is the same batching rule JAX
uses for the existing outer-vmapped finite evaluator: the body keeps its static
width, and masked carry selection discards updates for completed lanes. This
runs complete games in one compiled invocation and times every batched HSM turn
through the longest game without inventing a dynamic-lane execution model.

For fidelity and code size, the loop should reuse the existing selected-action
projection and share the wrapper's action selection, classification projection,
authority step, archive advance, and terminal/reset helpers. The only necessary
structural refactor is to expose a private batch-level seam between selected
action extraction and selected-action HSM evaluation; it should not introduce
a second semantic implementation.

## Asynchronous dispatch and completion

Normal Python timing around a JAX call measures dispatch unless the result is
synchronized. JAX arrays are futures, and the official asynchronous-dispatch
guide requires host materialization or `block_until_ready()` to measure actual
execution
([JAX asynchronous-dispatch documentation](https://docs.jax.dev/en/latest/async_dispatch.html)).

The callback timestamps occur during executable runtime, so their per-turn
deltas are not dispatch-only measurements. Nevertheless, after the full-game
call the driver must:

1. call `jax.block_until_ready` on the complete result tree; and
2. call `jax.effects_barrier()` before reading or presenting telemetry.

JAX 0.4.33 defines `effects_barrier` specifically to wait for outstanding
side-effects
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/api.py#L2920-L2923));
its runtime token set blocks both ordered-effect tokens and per-device output
tokens
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/dispatch.py#L107-L165)).

Compilation is naturally outside the callback interval because callbacks run
only when the executable runs. Compile explicitly before the measured game and
report compile time separately if it is useful; do not mix it into turn times.

## Timing sink and an external supervisor

The callback executes Python in the JAX worker process. In 0.4.33 JAX moves its
arguments to a local CPU device and directly invokes the Python callable
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/callback.py#L358-L380)).
Consequently it can:

- record `time.perf_counter_ns()` in a worker-owned collector;
- append a small fixed-size record to an inherited pipe or Unix socket; or
- write a bounded binary event to a dedicated profiler process.

The MVP also needs live progress. The start callback first sends a tiny bounded
`Turn X` progress frame through the profiler's existing supervised protocol,
then samples its worker-local start timestamp immediately before returning the
scalar execution permit. The stop callback samples its timestamp as soon as the
HSM result is available, stores the authoritative duration, and only then sends
the matching completion frame. Protocol serialization, pipe scheduling, and
terminal rendering therefore sit outside the recorded interval. The parent
receipt time drives only the visual running timer; it is never used as
measurement data.

The worker-local collector remains the source of truth. After synchronization,
the worker sends its complete timing result through the existing terminal-result
path; live frames neither accumulate the report nor permit partial success. A
bounded, continuously drained protocol is still required, because backpressure
can delay the overall rollout even when the frame writes are outside the timed
interval. The writer must remain serialized so callback, lifecycle, and
terminal frames cannot interleave.

The collector should be lock-protected because host callbacks need not execute
on the program's main Python thread. A callback exception is logged and raised
by JAX 0.4.33, so a malformed event or closed sink should fail the profiling run
rather than silently produce partial timings
([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/callback.py#L358-L380)).

## Measurement contract and unavoidable perturbation

Use `time.perf_counter_ns()` at these two points:

- **start:** as late as possible in the start callback, immediately before it
  returns the scalar execution permit;
- **stop:** as early as possible on entry to the stop callback, after JAX has
  made the Follow/Violation operands available to the host.

For turn `t`:

```text
duration[t] = stop_callback_entry_ns[t] - start_callback_return_ns[t]
average = sum(duration[t]) / number_of_recorded_batch_turns
```

Each record should contain the batch turn, batch capacity, active-lane count or
mask, and duration. Do not average per-lane duplicates. The summary must state
the backend and game count because CPU and accelerator callback costs differ.
Active-lane details belong in structured/final telemetry, not the live progress
row: the terminal UI should display only `Turn X` and its running timer, with
the selected game count and seed range stated once in the setup preamble.

The interval includes:

- the start callback's result handoff back into the executable;
- selection of the permit-controlled conditional branch;
- the exact selected-action HSM computation for that batched turn;
- any device/host synchronization and transfer needed to invoke the stop
  callback; and
- runtime scheduling between those dependency points.

It excludes model inference when preset actions are supplied, authority work
that remains after the stop dependency, compilation, report rendering, and the
host work performed after the stop timestamp.

Callbacks perturb the program. JAX documents that host callbacks can inhibit
fusion, force intermediate materialization, add accelerator/host communication,
and execute asynchronously
([JAX compiled-debugging sharp bits](https://docs.jax.dev/en/latest/debugging/print_breakpoint.html#sharp-bits)).
This callback-permit conditional deliberately adds the control dependency that
makes the bracket true. It measures the instrumented integration path, not an
invisible probe of the uninstrumented executable.

The HSM-off setting should retain the same two callbacks, scalar permit,
conditional gate, and passthrough values but replace the HSM body with
fixed-shape zero/default Follow/Violation. The stop callback remains inside the
permitted branch. Its result is the callback/synchronization floor and should
be small relative to expensive HSM turns, but it is not expected to be
literally zero. Because the instrumentation can change fusion and scheduling,
subtracting the off duration from the on duration is only a diagnostic delta,
not a formally exact correction.

The existing `selected_action_hsm` named scope makes an XProf trace a useful
secondary validation of which device work lies between the callbacks. JAX's
official profiler guidance also requires synchronizing the result before
ending a trace
([JAX profiling documentation](https://docs.jax.dev/en/latest/profiling.html#programmatic-capture)).
Trace capture is not needed for the MVP text summary.

## Risks and acceptance checks for implementation

1. **Bracket placement:** inspect the lowered Jaxpr/StableHLO and verify there
   is one start callback whose scalar Boolean result controls a conditional
   containing one batched selected-action HSM followed by one stop callback per
   loop iteration. No ordered callback may remain inside a transformed `vmap`.
2. **Control and data dependencies:** tests should fail if any selected-action
   HSM equation or stop callback exists outside the permitted branch, if the
   denied branch contains either, or if downstream code consumes values from
   before the stop callback.
3. **Semantic parity:** for HSM-on, preset-driven games must produce the same
   authority transitions, archive transitions, Follow, and Violation as the
   untimed selected-action route.
4. **Full-game completion:** one compiled call must run every requested game to
   terminal; timing records must identify which lanes are active on each batch
   turn.
5. **HSM-off floor:** it must run the same full games, callback pair, and
   callback-controlled conditional while skipping only selected-action HSM
   evaluation.
6. **Synchronization:** no report may be built before both the result tree and
   effect barrier complete.
7. **Backend scope:** Python callbacks require a local CPU callback device; the
   0.4.33 implementation raises if none is available
   ([JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/jax-v0.4.33/jax/_src/callback.py#L366-L380)).
8. **Failure atomicity:** missing, duplicate, or unmatched start/stop events
   make the run fail rather than changing the denominator.
9. **Perturbation disclosure:** output labels the values as instrumented
   host-observed batched-HSM wall-clock durations and reports the off floor.
10. **Single-device MVP:** `vmap` over one device is supported; do not promise
    ordered callback behavior for `pmap`/multi-controller execution without a
    separate design and validation.

## Conclusion

The feature does not need to break a full game into host-driven turns. A full
game—or one vectorized batch of up to ten full games—can remain one compiled JAX
invocation. The professional minimal route is a batch-native compiled game
loop, preset action inputs, one ordered `io_callback` pair whose start result
controls a `lax.cond` around the existing batched `evaluate_selected_action`
and stop callback, bounded live `Turn X` events, a small worker-local
authoritative timing collector, and final synchronization before reporting.
This preserves the real selected-action HSM implementation and normal
finite-eval completion behavior while making the timer boundary explicit,
enforced, and testable.
