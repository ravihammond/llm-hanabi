# Independent review: parallel batch v2 route-evidence delta

Date: 2026-08-27 (Europe/London)

Scope: static inspection of the one-line mixed-route fixture correction and the
accumulated evidence prose. I did not run Python, JAX, pytest, lowering, HLO
inspection, or a benchmark, and I did not edit candidate or test source.

## Decision

**REVISE (documentation only).** The fixture correction and its exact assertions
pass source review, and all six runtime modules remain frozen. The document does
not yet identify the current route-test coordinate and contains one stale run-
status sentence.

## Blocking documentation findings

1. `PARALLEL_BATCH_V2.md:121` still lists the preceding route-test SHA-256
   `3867a266...`, while the reviewed file is
   `852b06d074f33418764b23ab81f244ade50fdc71805fbd6d63cbb0f44a8afb54`.
   Replacing only line 108's `scan_cost=None` with `scan_cost=511` reproduces
   `3867a266...`, so the hash drift is exactly the stated one-line correction.
   The evidence-coordinate table should record the current hash and distinguish
   this post-rereview test-only change.
2. `PARALLEL_BATCH_V2.md:252-254` says every other JAX node remains unrun, but
   lines 256-259 immediately and correctly record later protected, repair, and
   route-node passes. Narrow the stale sentence to the genuinely remaining
   nodes.

## Passed checks

- The natural rank-9 fixture is representable and low cost. With `scan_cost=None`,
  eight ordinary slots contribute `8 * 4` scan units and slot 41 contributes
  two, for exact cost 34, below the axis limit 512. The former explicit cost 511
  is impossible for rank 9 because those eight adjustable slots can contribute
  at most 384 after slot 41's fixed cost two; the helper therefore rejects it
  before JAX as reported.
- The pair-42 isolated test requires scalar-streaming tree equality, validity,
  exclusive pair-42/root-chunk occupancy, zero axis and other pair buckets, and
  one Source assembly. The mixed test independently compares both lanes to the
  frozen scalar streaming compiler and requires exactly one axis root/chunk,
  one pair-42 root/chunk, zero other pair buckets, and two assemblies.
- The run narrative otherwise matches the supplied execution record: pair-42
  first passed alone; the first mixed attempt failed during fixture construction;
  the corrected mixed node passed alone; the final two-node rerun passed 2/2 in
  about 5.53 s; inactive repair passed 1/1 in about 241.4 s; and active repair
  among ordinary lanes passed 1/1 in about 268.1 s. The document correctly
  declines to treat these total tool walls as latency or throughput evidence.
- The proposed node ID
  `test_repairs_use_only_exact_kr_suffix_chunks[q0-52-7]` matches the authored
  parameter tuple. At the B51 repair coordinate, q0 selects 52 suffix roots and
  therefore seven `Kr=8` chunks. The prose claims only those counts and explicitly
  leaves latency, memory, lowering, and useful concurrency unproved.
- Frozen runtime hashes remain `c7f4c078...`, `393e6e0f...`, `e782080c...`,
  `48eff3b0...`, `23dc8b12...`, and `f45cd645...`. The reviewed document is
  `5c992525b25dc4540b3a2ca0d5d50fabebb2810d12ece1e723fabc0652379246`.
- The changed test is 245 lines and the document is 316 lines. Every test
  callable is below 100 physical lines (maximum 31), and both files are free of
  trailing-whitespace and `git diff --check` defects.

No runtime-source or test-source revision is requested.

## Superseding disposition after documentation correction

Rechecked 2026-08-27 without executing Python, JAX, pytest, lowering, or a
benchmark. **PASS. The earlier documentation-only REVISE verdict is
superseded.**

- The evidence table now records the current route-test hash
  `852b06d074f33418764b23ab81f244ade50fdc71805fbd6d63cbb0f44a8afb54`.
  The six runtime hashes remain unchanged at the frozen coordinate listed
  above.
- The stale blanket “every other JAX node” claim is gone. The replacement
  inventory distinguishes completed scheduler nodes from remaining deep,
  outer-scan, HLO, memory, and benchmark gates, and explicitly identifies
  `qmid-27-4` as proposed and unrun.
- The q0 and qlate records match the unchanged authored parameter matrix and
  assertions: q0 requires scalar/state parity, one full lane, zero ordinary
  lanes, 52 roots, and seven chunks; qlate requires the same parity with six
  roots and one chunk.
- The mixed-current record matches its node: `scan320` and `pair` are compared
  independently with the frozen private fold, and the counters require one
  axis lane, one pair lane, and one Kcp=1 pair chunk. The seven-role matrix
  names exactly `scalar`, `scan319`, `scan320`, `scan321`, `pair`, `rank180`,
  and fail-closed `rank181`; each result is tree-equal to the private fold, and
  only rank181 is required to schedule no supported route.
- The current document SHA-256 is
  `b21d7f5ddecfcc2630cdb6ae1cf57df7b924cd488168f23268aa44ebffcfff7b`.
  It is 341 lines; the unchanged route and deep tests are 245 and 289 lines.
  All remain below 1,000 lines, their callables remain below 100 lines, and no
  trailing-whitespace or `git diff --check` defect was found.

The recorded tool walls remain correctness-run metadata only and add no warmed
latency, memory, HLO, legal-turn, or useful-concurrency evidence.
