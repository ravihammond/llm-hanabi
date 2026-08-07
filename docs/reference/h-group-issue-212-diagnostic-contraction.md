# H-Group issue #212 diagnostic contraction

Issue #212 removes the disconnected full-diagnostic execution and publication
path. The retained measurements below come from the generated capacity
accounting on `hgroup-ravi` and on this branch.

## Removed payload

The deleted schema allocated 96 HSM Diagnosis rows, 512 Physical Guard clauses
per row, and 2,124 Convention Application entries per clause. Its two Boolean
application tensors each had shape `96 × 512 × 2,124`, for 104,398,848 bytes
apiece. Those two leaves alone occupied 208,797,696 bytes before correlated
card notes, connections, obligations, classifications, guard card domains, or
other correctness storage.

Generated full-diagnostic correctness storage on `hgroup-ravi` was:

| Players | Before (bytes) | Retained selected storage (bytes) | Removed (bytes) |
| ---: | ---: | ---: | ---: |
| 2 | 231,337,260 | 1,271,533 | 230,065,727 |
| 3 | 232,573,524 | 1,469,200 | 231,104,324 |
| 4 | 233,957,418 | 1,583,721 | 232,373,697 |
| 5 | 234,760,103 | 1,678,920 | 233,081,183 |

No retained result has a diagnosis, guard-clause, consensus, or rich-failure
axis. Selected-action training returns only Follow and Violation. The profiler
retains its legal-action catalogue, compact same-solve beliefs and reasons,
bounded requested detail, and work counters.

## Source and schema contraction

The directly owned runtime family (`contract.py`, `compiler.py`, `solver.py`,
`semantics.py`, `outcomes.py`, `pipeline.py`, and `manifests.py`) contracts from
29,810 to 24,033 lines. `semantics.py`, the host serializer/materializer, is
deleted completely. Full-diagnostic DTOs, staged execution, correlated solver
tables and caches, compiler projection, payload accounting, and their dedicated
tests are also deleted.

Live worker/session/transport caches and inspector state are unchanged here;
they remain issue #213's ownership boundary.

## Retained-workflow measurement gap

The fixed-corpus baseline has no raw timing or resource samples. As documented
in [`h-group-performance-baseline.md`](h-group-performance-baseline.md), the
Sandcastle execution contract prohibits the performance benchmarks and known
multi-minute H-Group nodes needed to create that baseline. Consequently this
phase makes no before/after or no-regression claim for retained-workflow import
and startup time, compile time, synchronized warm latency, XLA output,
temporary, or alias bytes, host-result bytes, dispatch count, or highest
observed sampled process-tree RSS.

The durable host must capture the fixed corpus for both retained workflow seams
before final performance acceptance. No estimate, unsynchronized sample, or
structural byte count above substitutes for those measurements.
