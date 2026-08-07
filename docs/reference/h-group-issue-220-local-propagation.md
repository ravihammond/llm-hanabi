# H-Group issue #220 local exact propagation

Issue #220 changes only the private scheduling of the shared physical CSP.
Selected-action training still returns only Follow and Violation, while the
installed `hsm-profiler` remains exhaustive and reports same-solve work.

## Retained scheduler

The compiler records a fixed-shape cell-to-cardinality-row incidence matrix in
the `SolverPlan`. Initial cardinality propagation queues every retained row and
reaches a fixed point before search. After any domain restriction, only rows
incident to a changed cell are notified. The device worklist is a Boolean row
set; the lowest queued row is processed first, making propagation deterministic
without a dynamic queue or a whole-constraint rescan.

Semantic query variables are selected by minimum remaining values after that
initial fixed point. A remaining value is query-false or query-true when the
propagated physical domain intersects that side of the predicate. Equal widths
use the compiler's canonical query priority as the stable tie-break. Branch
values retain false-before-true order because selected-action training may stop
once a feasible false Play branch makes its hierarchy pair mathematically
final; the profiler still visits every remaining feasible branch.

Every forced identity edge starts from an already-propagated parent domain and
notifies only that cell's incident cardinality rows. Exact copy matching and
deterministic witness recovery are unchanged. Feasible support is still folded
directly into reduction, with no feasible-world table or intermediate world
aggregation.

## Complexity and evidence

MRV and local notification reduce avoidable work but do not change the exact
CSP's exponential worst-case complexity. The profiler schema records semantic
branches visited and incident cardinality rows processed as separate same-solve
counts. The fixed corpus and resource procedure in
[`h-group-performance-baseline.md`](h-group-performance-baseline.md) remain the
authority for warm latency, compilation time, solver scratch, XLA
output/temporary/alias bytes, and sampled process-tree RSS.

Sandcastle validation is limited to fast targeted tests and syntax compilation;
it does not run JAX-marked workflow gates, performance benchmarks, or aggregate
H-Group tests. The durable host must run selected/profiler parity, physical
oracle, privacy, capacity, deterministic-witness, and two- through five-player
resource gates on the fixed corpus. No baseline-relative latency or memory claim
is made from this phase.
