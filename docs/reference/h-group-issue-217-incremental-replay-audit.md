# H-Group issue #217 incremental replay audit

Issue #217 replaces repeated replay-prefix masking and dense card-axis updates
without changing the selected-action training or installed `hsm-profiler`
interfaces.

## Retained architecture

- `HSMArchiveState` persists physical state, remembered identities, Literal
  Facts, and Grounded Repair availability at chronological Replay Boundary
  checkpoints. `ObserverReplayProjection` forwards those checkpoints once;
  semantic consumers bound all chronology access by the target or evidence
  boundary, while the evidence-pruned Candidate Identity Mask remains the
  Physical Card Identity privacy barrier.
- Clue touches and positive/negative literal domains scatter over the
  recipient's fixed-capacity hand. Padding maps to the one-past-`MAX_CARDS`
  sentinel and is dropped, so the update does `O(H)` indexed work rather than
  constructing a card-axis occupancy matrix.
- Play and discard compaction scatter owner and HSM Hand Slot updates directly
  by Stable Card ID in `O(H)` indexed work. The removed dense `H x C`
  occupancy matrix has no successor.
- The training wrapper advances raw authority state, records the accepted
  Canonical Transition, and constructs replacement authority and Replay
  Boundary zero state only inside the terminal branch. Ordinary steps retain
  their advanced state without a whole-state rollback or selection mask.

Physical and literal replay work remains separate from historical accepted-
action lowering, exact search and propagation, feasible-world reduction, and
semantic hierarchy work. The governing formulas and distinct profiler ledger
fields remain those in
[`h-group-performance-baseline.md`](h-group-performance-baseline.md); this
change makes no claim that exact HSM solving is linear or polynomial.

## Performance and parity validation gap

No fixed-corpus benchmark was run in Sandcastle. This review phase explicitly
prohibits performance benchmarks, JAX-marked parity suites, known multi-minute
nodes, and full training jobs. In addition, the issue #187 baseline records no
durable raw samples, so no truthful before/after ratio can be calculated here.

The durable host must run the fixed corpus and procedure in
[`h-group-performance-baseline.md`](h-group-performance-baseline.md).
Acceptance still requires zero selected/profiler classification mismatches and
after/baseline ratios no greater than
`1.0` for compile time, warm synchronized latency, XLA output/temporary/alias
bytes, host-result bytes, device dispatch count, and highest observed sampled
process-tree RSS at the specified interval. It must also record physical and
literal replay/checkpoint work separately from historical lowering, search,
feasible-world, and semantic-reduction work. No estimate or structural
inspection in this audit substitutes for those measurements.
