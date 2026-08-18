# H-Group issue #213 live-debug contraction

Issue #213 deleted the disconnected Hanabi.live HSM inspector, worker/session
transport, fixtures, and the runtime/generated capacity-manifest machinery. At
that migration point, PRD #185 retained two external interfaces: the training
package interface and the installed `hsm-profiler` process interface. ADR 0024
now governs three workflows through those two external interfaces.

## Deletion evidence

The source tree was inspected after deletion for the removed module, transport,
inspector, and manifest names. No runtime reference remains. The deletion
removes 12 parent-repository files containing 265,012 bytes and 48 nested
Hanabi.live files containing 6,582,202 bytes, for 6,847,214 deleted Git blob
bytes in total. It also removes 356 lines of inspector-only styling from the
shared Hanabi.live stylesheet. The blob counts include the deleted tests and
standalone inspector prototype assets; they are source-artifact sizes, not
runtime-memory measurements.

The selected-action result remains a `FollowViolation` pytree containing only
two scalar boolean array leaves. Its logical array payload is therefore two
bytes. Python object, allocator, and device-runtime overhead are intentionally
not presented as retained-result bytes.

## Runtime resource evidence

No before/after XLA output, temporary, or alias bytes; profiler sampled
process-tree RSS; or warm training/profiler latency was collected in
Sandcastle. The issue execution contract prohibits performance benchmarks,
JAX-marked tests, and known multi-minute H-Group runs, while the performance
baseline explicitly records that no durable raw samples exist yet. Inventing a
replacement sample from a fake or structural seam would not satisfy that
measurement contract.

The durable host validation gap is therefore exact: run the fixed corpus and
measurement procedure in `h-group-performance-baseline.md` before and after
this commit, recording all required XLA byte categories, recursively counted
host-result bytes, 0.1-second sampled process-tree RSS, and synchronized warm
latencies. The required non-regression ratio remains 1.0.

## Retained invariants

- Private topology-derived runtime shapes and their exhaustive topology tests
  remain, without manifest generation, identity, hashing, or registry plumbing.
- Selected-action execution still projects only Follow and Violation.
- The profiler keeps its compact facts, counters, explanations, and bounded
  requested search detail; optional policy proposal and validity fields are
  absent. Its structured output and text report retain measured host phase
  timings without publishing always-unavailable internal region placeholders;
  that structured-output contraction increments the schema version to 2.
- No tensor or schema restores the removed combined
  world/guard/diagnosis/consensus/rich-failure axes from issue #212. The
  structural review found no equivalent greater-than-200-MiB successor.
- Normal Hanabi.live play does not import or execute an HSM diagnostic module.

## Sandcastle validation

Validation used the no-debug Hanabi.live CLI seam, the control API, the H-Group
contract and private-capacity proof tests, selected training/runtime nodes,
non-JAX profiler interface nodes, targeted nested Go research-session tests,
and Python compileall. Boundary-zero and nonempty real-profiler execution are
left to the durable host because their retained tests are JAX-marked and
excluded by the task guardrail.
