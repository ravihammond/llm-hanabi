# H-Group issue #222 action scheduling decision

Issue #222 retains sequential legal-action mapping inside the one profiler
catalogue executable and deletes the Work Arena.

## Retained catalogue schedule

The profiler traverses the static canonical action axis with `lax.fori_loop`.
The authority-legal mask skips illegal and padding entries before action-local
compilation and solving. Each legal action therefore enters the shared
compiler, exact CSP, streamed world reducer, and hierarchy reducer once in
canonical order. The enclosing compiled operation remains one catalogue device
dispatch; action scheduling is not a public or private selectable mode.

Fixed internal action tiles and full-action `vmap` are not retained. Both would
multiply action-local scratch across concurrently materialized actions, while
the fixed corpus contains no repeatable synchronized-latency or memory evidence
that earns that cost. The required fallback is consequently the simplest
implementation: sequential mapping with shared boundary and knowledge state.

## Work Arena decision

The prior Work Arena was configured with width one at every production call.
It could not start a concurrent branch, yet retained a lane axis, scheduling
branches, and profiler counters for forks, backpressure, and peak active lanes.
It is replaced by one deterministic fixed-shape depth-first continuation. The
action-local compiler, local propagation, exact matching, feasible-world fold,
classification, beliefs, witnesses, and bounded decision ledger are unchanged.
Arena-only configuration and command telemetry are deleted.

Peak search storage is now the shared plan, one action-local DFS continuation
and solver scratch, compact all-action output, and explicitly requested bounded
detail. It does not scale as all legal actions times all candidate worlds.

## Validation and evidence boundary

Sandcastle validation is limited to fast targeted tests and syntax compilation;
it does not run JAX-marked workflow gates, performance benchmarks, or aggregate
H-Group tests. The checked-in pre-slice baseline also records that raw fixed-
corpus timing and resource samples are pending durable-host capture. No latency
or memory improvement is claimed from this phase.

The durable host must run the fixed corpus measurement protocol for the retained
sequential executable: one warm-up and five synchronized repetitions, recording
compile time, catalogue latency, action work and divergence observations, XLA
output/temporary/alias bytes, host-result bytes, sampled process-tree RSS, and
the exact replay/catalogue dispatch counts. It must also run selected/profiler
parity, independent oracle, privacy, capacity, exact-belief, deterministic-
witness, and two- through five-player gates. The selection remains sequential
unless comparable, repeatable evidence later justifies a new issue.
