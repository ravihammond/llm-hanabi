# Author review notes: certified final streaming classifier

These notes describe the post-review revision. They are not independent
approval.

## Independent findings accepted

The complete independent review is
[`final-streaming-classifier-review.md`](../../evidence/reviews/final-streaming-classifier-review.md).
The author accepts every blocker:

- the old all-BRANCH-false generic evaluator was not exact selected semantics;
- the old public context/base/Source/capacity seam did not authenticate its
  premises;
- an out-of-range fast Source could be silently disabled;
- Formula count zero did not reject stale valid rows;
- the prior `vmap` converted backend conditionals to selects and replicated
  pair and Formula temporaries; and
- the former tests did not exercise the decisive malformed/provenance cases.

## Revision map

1. The generic physical-Formula/Decision/Guard evaluator was deleted. Non-null
   Decision, Guard, required Source, Formula, or stale Formula validity now
   fails closed with no semantic answer.
2. `certificates.py` owns a narrow current-writer certificate. Request,
   context, Source/fixed-point, and capacity stages carry complete coordinates
   and compare every field rather than an unchecked hash.
3. Context validation requires the selected ONTIC frame at the exact outer
   observer/root and rebuilds the complete packed base from supported domains
   and derived exact copy residuals. Provenance copies of the four frontier
   domains and 25 residual counts must first equal an independent derivation;
   all rebuilt words must then match. Evidence domains are birth-masked before
   certification because canonical unborn projection padding retains full
   literal masks.
4. Raw Source storage and the transition mapping are retained as provenance.
   The prepared Source-valid vector is recomputed from root chronology and the
   final disabled mask; every other Source field must be unchanged.
5. Accepted-plan, Source graph, Mistaken fixed point, current compilation,
   context, and selected compaction fits share the same coordinate. Raw selected
   count and observed direct width are cross-checked with compact storage.
6. Only the reviewed clue, Play, and Discard Action-License routes are accepted;
   all nine classifier IDs and the static MCVP profile remain explicit.
7. Batch execution no longer vmaps a backend-polymorphic scalar. It compacts
   axis and pair lane IDs on device, guards each bucket with a scalar
   conditional, vmaps an axis-only kernel, and processes pair-only chunks of
   two through only the live device chunk count.
8. Tests now include Decision/Guard and Formula rejection, out-of-range Source,
   forged base, wrong frame/observer, stale prepared Source, false stage fit,
   contradictory copy geometry, rank overflow, every classifier, Source cuts,
   mixed bucket scatter, pair-padding collision resistance, complete
   unsupported outputs, and the forced-axis rank-180 balanced envelope.

## Static author checks

- The group algebra, positive-minus-negative reduction, rule-local and global
  Violation precedence, and existential/universal fold are unchanged.
- The generic Formula evaluator and generic backend constant no longer exist.
- Batch `vmap` appears only around preparation, scalar-only fold, axis-only
  fold, and pair-only chunks; backend conditions are scalar batch guards.
- Padded compact lane IDs scatter to the out-of-range batch index with
  `mode="drop"`, avoiding duplicate lane-zero writes.
- Pair chunk width two bounds join replication independently of full batch
  width.
- Rank and word loops remain fixed by 180 rectangles, four axes, 25 identities,
  36 groups, and 12,208 packed words.

## Risks for rereview and measurement

- Confirm the structured stage proof is produced atomically by the eventual
  integrated caller; this component verifies content and coordinates but does
  not rerun historical compilation.
- Differentially confirm that supported frame domains are contained in the
  observer evidence domains for every tested root and that bit-for-bit base
  reconstruction accepts authentic inconsistent/empty cases where required.
- Confirm the current-writer route census is neither too permissive nor too
  narrow for all reachable clue/play/discard rows.
- Inspect optimized HLO to verify inactive pair code remains conditional in the
  batch executable and axis compaction does not retain a dense `[group,W]`
  output.
- Measure scalar/axis/pair compilation and temporary memory after removal of
  the Formula branch.
- Compare the forced rank-180/four-balanced-mask axis profile with the pair
  backend. Prefer deleting pair dispatch and bucketing if the axis hard
  envelope is comfortably within the component budget.
- Choose pair chunk width and any threshold only from synchronized makespan,
  throughput, and memory evidence.
- Obtain a new independent semantic, complexity, JAX, benchmark, and source
  review. The author cannot approve this revision.

## Current verdict

Prototype-local correctness file passed all 26 collected cases after one
preserved fixture/provenance-boundary failure and correction. The full process
took approximately 491 seconds including JAX imports/compilation; peak RSS was
not available. This is correctness evidence only. There is no current latency,
memory, finalist, integration, or sub-second claim, and independent rereview is
still required.
