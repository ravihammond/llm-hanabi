# Parallel-v2 common-caller performance diagnosis

Status: **NEGATIVE WORKFLOW DIAGNOSTIC / NOT QUALIFYING**

This note diagnoses the isolated run of:

```bash
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_common_caller_behavior.py::test_real_g10_n16_matches_canonical_workflow_and_selected_semantics[False]' -q
```

It is a read-only source and process diagnosis. No candidate source, protected
source, or test was changed during the diagnosis. The run emitted no pytest
verdict and no raw evidence artifact. It was terminated after approximately
47.5--48 minutes, before the HSM-off floor and scalar oracle stages, because
the real candidate rollout had not completed.

## What the run establishes

The run cannot support a latency claim. The test supplies `count(0, 13)` as
the candidate clock and therefore manufactures a 13-nanosecond duration for
every completed callback pair
(`test_parallel_v2_common_caller_behavior.py:770-784,809-810`). It also does
not emit live phase or Timed Turn progress.

It is nevertheless strong negative workflow evidence:

- At 42:47 elapsed, the pytest child had accumulated 43:15 CPU time and was
  using approximately one CPU core. A one-second native sample found the main
  thread blocked in `PyArray::BatchedBlockUntilReady`, one XLA CPU worker in
  nested `WhileThunk` execution, and the general worker pool idle. The sampled
  physical footprint was approximately 2.9 GB and its process peak was 6.5 GB.
- At 45:40 elapsed, the child had accumulated 46:07 CPU time and remained at
  approximately one CPU core.
- The compiled candidate execution was still incomplete when terminated. The
  later HSM-off and scalar-oracle statements occur only after it returns
  (`test_parallel_v2_common_caller_behavior.py:775-790`).
- Compilation and execution were not timestamped separately. The native sample
  proves compilation had completed by that sample, and the candidate then
  remained incomplete for several additional minutes. It does not identify a
  per-turn distribution or the exact stalled route.

This is enough to reject any present claim that the common-caller candidate is
likely to keep every supported turn below one second. It is not enough to say
which Timed Turn exceeded the deadline, because the test deliberately replaced
the real clock and retained no progress ledger.

## Exact work topology

There is no per-turn recompilation and there are not ten scalar candidate call
sites per turn:

1. `_run_candidate_private` constructs one whole-rollout JIT and gives it to
   the production execution owner
   (`test_parallel_v2_common_caller_behavior.py:133-162`). That owner lowers,
   compiles, invokes once, and then blocks the complete result tree
   (`src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py:78-102`).
2. The v2 program is constructed once outside the rollout body
   (`parallel_v2_common_caller.py:606-622`). The scalar outer `while_loop`
   runs until all games are inactive (`parallel_v2_common_caller.py:624-681`).
   The packaged G=10 corpus has action counts
   `53, 51, 55, 56, 55, 54, 52, 53, 54, 54`, so this invocation can execute
   56 global turns.
3. One permitted outer body calls `program(...)` exactly once at the named
   `parallel_v2_selected_action` seam
   (`parallel_v2_common_caller.py:357-410,639-650`). The static topology test
   independently requires one outer while, one v2 call site, and two callbacks
   (`test_parallel_v2_common_caller_hlo.py:210-258`). Thus this workflow has at
   most 56 N-wide v2 calls, not 537 candidate calls.
4. N=16 defaults to C=8 and S=2
   (`parallel_batch_v2.py:361-408`). Each v2 call reshapes N into two C=8
   chunks and executes them through one `lax.scan`
   (`parallel_batch_v2.py:234-326`). With ten games active, the first chunk
   executes four S=2 semantic groups and the second executes one: five semantic
   groups are visited sequentially by the compacted semantic `while_loop`
   (`parallel_batch_v2_semantics.py:171-227`).

Within each global turn, the repeated work is:

- substitute every inactive authentic lane with an active donor, then pad G to
  N (`parallel_v2_common_caller.py:269-288`);
- prepare requests and replay boundaries across every lane in each C=8 chunk,
  including donor padding (`parallel_batch_v2.py:100-138`);
- validate retained state for every chunk lane, classify chronology routes, and
  visit ordinary/full/refresh worklists sequentially
  (`parallel_batch_v2_chronology.py:66-117,126-152,206-259`);
- rebuild the protected-compatible literal plan and atomic inputs for every live
  semantic lane (`parallel_batch_v2_chronology.py:328-338` and
  `parallel_batch_v2_semantics.py:42-83`);
- resolve history and compile the current action; materialization and current
  preparation visit the S slots serially
  (`parallel_batch_v2_semantics.py:114-168` and
  `parallel_batch_v2_current.py:63-129`);
- execute the common scalar-current route serially; only axis/pair route chunks
  use a width-limited `vmap` (`parallel_batch_v2_current.py:132-219`);
- fold every proposed retained-state leaf into the stop dependency, execute the
  ordered stop callback, attempt G-wide authority/archive/RNG transitions, and
  commit all persistent owners under one mask
  (`parallel_v2_common_caller.py:311-410,510-603`).

The retained chronology cache avoids re-solving every old subset row, but it
does not avoid full cache certification or call-local plan reconstruction.
`_prepare_state` checks the complete retained state and source witnesses
(`prototypes/hsm-realtime/candidates/chronology-retained/chronology_retained.py:493-540`),
while `_compilation` rebuilds the complete action-local plan on every selected
call (`chronology_retained.py:608-622`).

## Why the later test stages are not the cause

After the candidate returns, the test would separately compile and execute the
HSM-off production floor, then build two scalar JITs and loop over every action
of every game (`test_parallel_v2_common_caller_behavior.py:55-81,785-790`). The
packaged corpus contains 537 actions, so the scalar oracle would issue 537
synchronized semantic calls and 537 replay advances.

That design would add substantial post-candidate wall time, but neither stage
had started when the run was terminated. They cannot explain this aborted
candidate rollout. They are still a reason not to reuse the test as a
performance feedback loop.

## Ranked causes and falsifiable predictions

### 1. Game-level work is predominantly serialized

This is the leading explanation. N=16 is rolled through two serial C=8 chunks;
active lanes are then rolled through serial S=2 groups; materialization, current
compilation, and the common scalar current route are serial even inside a
group. The observed approximately one-core execution is consistent with this
source topology.

Prediction: real-clock candidate-only Timed Turn makespan will grow near the sum
of active scalar-lane work for common scalar-current routes. CPU utilization
will remain near one core, and increasing G without changing route mix will not
show useful throughput scaling.

### 2. One or more later historical/current pair routes dominate

Historical roots are split into axis and rank-2/8/16/42 pair buckets, with pair
work executed in compact serial chunks
(`parallel_batch_v2_history.py:165-252`). Current pair work is likewise a
separate serial chunk loop (`parallel_batch_v2_current.py:191-219`). The source
cannot identify which route was active because the common caller discards
`schedule_counts` after each v2 result and the fake clock hides the stalled
turn. The documented rank-42 envelope is explicitly a serious finite risk
(`README.md:422-446`).

Prediction: a per-turn route ledger will place the long interval on a turn with
nonzero historical pair roots, a current pair lane, or a large historical
second-pass count. If every long turn is no-positive/scalar, this hypothesis is
false.

### 3. Full certification and literal/current compilation are repeated too widely

Request/boundary preparation and retained-state preparation run at the static
chunk width before semantic compaction. At G=10/N=16, six padded donor lanes
therefore repeat this upstream work; completed lanes also become donor inputs
on later turns. Every live semantic lane then reconstructs literal, atomic, and
current compiler values.

Prediction: no-positive scalar-route timings will still scale materially with
N and with active-lane count. Stage-level probes will attribute time to retained
certification, literal/atomic materialization, or current compilation rather
than a physical pair fold.

### 4. Completion/callback and large-carry traffic add a secondary serial tax

The stop cannot occur until reductions over every retained output leaf finish,
including N-G donor outputs, and ordered callbacks prevent turns from
overlapping. Atomic authority/archive/RNG/retained commits then traverse the
large carry. This is required correctness work, but it may amplify the first
three causes.

Prediction: a same-shape inert-v2 workflow will be much faster than real v2 but
will reveal the nonsemantic floor; a retained-output dependency ablation in a
throwaway diagnostic will change only this residual, not route-dependent
semantic cost.

## Minimum instrumentation and revalidation sequence

Do not run the max-history common-caller nodes or the MCVP-on G=10 node yet.
They are broader and cannot locate this failure.

1. **Candidate-only phase ledger.** Run one supervised subprocess with real
   `perf_counter_ns`, phase events for lowering/compilation/execution, and a
   durable Timed Turn start/complete event sink. Impose separate bounded compile
   and execution timeouts and terminate the entire process group on expiry.
   Do not append the HSM-off floor or scalar oracle to this process.
2. **Small route ledger.** Retain only compact per-turn v2 schedule facts:
   active lanes, chronology ready/ordinary/full counts, historical axis/pair
   bucket counts, second-pass count, current scalar/axis/pair counts, backend
   IDs, and real duration. The current `ParallelBatchResult` already owns these
   facts (`parallel_batch_v2_common.py:90-154`); the common caller currently
   drops them. No large plan or semantic diagnostic payload is needed.
3. **Tight component screen.** Compile one direct v2 turn, then execute one
   first and at least two synchronized warmed calls at authentic B0 and the
   first observed expensive route. Start with G=1/N=1 and G=10/N=16, MCVP off.
   A warmed call above one second rejects the coordinate; above 0.5 seconds
   misses the preferred margin. Use a hard subprocess timeout and record RSS.
4. **Separate parity from timing.** Write candidate semantic/state digests in
   the candidate process. Run the 537-call scalar oracle only in a separate
   process or compare against a frozen, source-bound oracle artifact. An
   import-light comparator should join the records. Never make oracle work part
   of a candidate latency command.
5. **One-turn common-caller seam.** Once direct v2 is within budget, exercise a
   statically bounded one-turn G=10/N=16 caller carry to check callback,
   transition, and atomic-commit overhead. Only then broaden to two turns and a
   finite heterogeneous workflow.

## Smallest source correction to test

Instrumentation should choose the correction; the aborted run does not justify
one blindly. If the route ledger confirms scalar/no-positive work dominates,
the smallest relevant experiment is to make the existing S-wide group actually
S-wide:

- replace the serial live-slot loops in `_materialize_group`,
  `_empty_results`, `prepare_current_batch`, and `_run_scalar` with donor-safe,
  masked S-wide evaluation;
- measure S=2 first, including optimized HLO and peak RSS;
- widen S only after S=2 demonstrates useful concurrency and remains inside the
  16-GB envelope; and
- separately remove upstream work for N-G padding, or add exact-G program
  widths, if the no-positive screen shows padding-sensitive cost.

If pair-route counts dominate, optimize or replace that exact pair kernel
before changing the outer caller. If neither change yields real multi-game
speedup, the serial C-chunk `lax.scan` is the next seam: it cannot by itself
provide parallel execution across chunks.

The current candidate therefore remains useful exact-semantics research, but
the common-caller workflow is empirically disqualified pending a tight,
real-clock, route-attributed feedback loop.
