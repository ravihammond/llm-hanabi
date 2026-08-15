# H-Group performance baseline

This reference fixes the pre-shared-engine comparison corpus, measurement
contract, and budgets for PRD #185. The machine-readable authorities are:

- [`h-group-performance-corpus.json`](h-group-performance-corpus.json), which
  fixes semantic coordinates for the installed profiler and corresponding
  selected-action training input; and
- [`h-group-performance-contract.json`](h-group-performance-contract.json),
  which fixes measurements, work accounting, line-count context, and the
  numerical budget inherited by issues #188–#226.

The baseline identity is `pre-shared-engine-e0e6613f`, at source commit
`e0e6613f7f9d752cf97c9e19e586569dd7f1dbba`. A comparison must use the same
case ID, public workflow seam, semantic options, software environment, and
accelerator topology. A changed coordinate is a new baseline, not a result in
the existing series.

## Fixed corpus

The six cases cover two-, three-, four-, and five-player games. `easy`,
`ambiguous`, and `search-heavy` are stable corpus strata, not complexity
claims. The checked-in action prefixes and selected actions are immutable.
Before recording the first performance samples, the host must run every prefix
through `uv run hsm-profiler` and confirm that each listed selected action is
authority-legal. That first capture also confirms the strata with the exact
work ledger; later slices may not relabel a case to improve a comparison.

Profiler and training compare the same Game Seed, Replay Boundary, observer,
archive prefix, and default-off MCVP option. The profiler
catalogue may contain additional authority-legal actions, but the paired
training coordinate is only the listed selected action.

## Environment record

The Sandcastle checkout recorded the following non-benchmark coordinates:

| Coordinate | Baseline value |
| --- | --- |
| Architecture | `aarch64` |
| Logical CPUs | `4` |
| Reported memory | `8,306,143,232` bytes |
| Operating system | Linux |
| Kernel | `6.8.0-117-generic` |
| Python | `3.11.14` |
| uv | `0.9.30` |
| JAX | `0.4.33` |
| jaxlib | `0.4.33` |
| NumPy | `1.26.4` |
| MCVP | disabled |

The durable capture must additionally record the hardware model, XLA backend,
accelerator kind and count, and effective `XLA_FLAGS`. These may not be inferred
from architecture or package metadata.

## Measurement procedure

Measure only the installed `hsm-profiler` command and the real selected-action
training adapter. Do not add a solver benchmark API, production benchmark mode,
callback, or test-only runtime branch.

For each corpus case and seam:

1. Record every required environment field from the JSON contract and the
   exact command or training coordinates.
2. Lower and compile explicitly. Synchronize compilation before recording its
   duration.
3. Execute one unmeasured warm-up and call `jax.block_until_ready` on the full
   result tree.
4. Execute five measured repetitions, synchronizing the full result tree after
   each dispatch.
5. Retain all five literal samples. Report their median, minimum, and maximum;
   do not retain only the summary.
6. Record compile time, warm synchronized latency, XLA output, temporary, and
   alias bytes, recursively counted host-result bytes, and device dispatches as
   separate values.
7. Sample the attributed process-tree RSS every `0.1` seconds. Report the
   highest observation as **highest observed sampled process-tree RSS at a
   0.1-second interval**. It is not a hard peak-memory ceiling.
8. Preserve the exact classifications and relevant structured profiler result
   for parity. A partial or failed run contributes no sample.

Compilation is not part of warm latency. Dispatch-only time is not warm
latency. Asynchronous work must not be charged to report rendering or the next
repetition. Preparation, action solving, host projection, rendering, and whole
command time remain separate even when their durations overlap and therefore
cannot be added.

## Work accounting

For `T` accepted transitions and authority-legal action `a`, use exactly:

```text
Profiler = ReplayScan(T) + SharedPrepare(T)
           + sum over legal actions a of (L_a + N_a + W_a R)

Training = ArchiveUpdate + Shared/CurrentPrepare
           + L_selected + N_selected + W_selected R
```

`L_a` is action-local lowering, `N_a` is exact search and propagation work,
`W_a` is the number of feasible worlds reduced, and `R` is semantic and
hierarchy-reduction work per world. Training has a legal-action multiplier of
one. Profiler work is a sum of independent candidate-action work and never a
product across candidate worlds.

`ReplayScan(T)` contains physical and literal replay only. `ArchiveUpdate`
records the accepted transition in HSM Archive State. `Shared/CurrentPrepare`
prepares the current Replay Boundary through the shared replay and observer
projection owners and does not absorb action-local or historical convention
work. Record accepted historical-action lowering, search/propagation, feasible
worlds, and semantic reduction in four separate ledger fields. Exact CSP
remains exponential in the worst case; fixed Hanabi capacities do not establish
polynomial complexity.

## Pre-slice budget

Every dependent issue #188–#226 inherits the budget before implementation:

- zero semantic-result mismatches across the complete fixed corpus; and
- a maximum after/baseline ratio of `1.0` for compile time, warm synchronized
  latency, XLA output bytes, XLA temporary bytes, XLA alias bytes, host-result
  bytes, device dispatch count, and sampled process-tree RSS.

A ticket may declare a stricter numerical budget before changing code. It may
not loosen this budget after seeing its result. Line-count estimates are
supporting context only and cannot accept a slower, less exact, or less readable
change.

## Baseline capture status

Raw timing and resource samples are intentionally not recorded from
Sandcastle: issue execution explicitly prohibits performance benchmarks and
known multi-minute H-Group nodes. The durable host must perform the first
capture before any dependent replacement begins and commit the raw samples and
summaries beside these references. Until that capture exists, no later issue
can make a baseline-relative performance claim.

No measurement was substituted, estimated, or copied from a fake HSM test
implementation. The current source context is 45,809 H-Group production Python
lines and 23,589 H-Group test Python lines. The PRD's planning estimates are
recorded verbatim in the JSON contract and are not acceptance gates.
