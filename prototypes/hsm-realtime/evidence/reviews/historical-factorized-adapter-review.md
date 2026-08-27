# Independent review: historical factorized adapter

Date: 2026-08-26

Reviewer: `/root/historical_factorized_review`, independent of the candidate
author. I did not edit the candidate or any protected file. Per the coordinator's
serialization rule I did not run pytest or a benchmark. I performed one approved
lower/HLO/compile-memory inspection of the frozen B51 adapter executable and did
not execute that compiled adapter.

## Executive verdict

The five-family mask algebra, chronological Source scan, and two-query Mistaken
reduction are semantically sound **conditional on** the reviewed current-writer,
all-false, shared-base, rank, and active-writer-completeness premises. The frozen
device adapter is nevertheless not ready for integrated use. Its exact
Source-response certificate lowers a logical `72 x 19,862 x 288` product and the
CPU executable reports 1,714,647,216 bytes of temporary storage before the
factorized join is included. This is a hard width-one and batch-memory blocker,
not a hypothetical optimization concern.

| Review gate | Verdict | Reason |
| --- | --- | --- |
| Core historical factorization semantics | **PASS, conditional** | Pointwise positive-minus-negative masks, exact correlated physical base, Source chronology, scalar MCVP, and final universality agree with the protected fold under the stated fragment certificates. |
| Semantic component promotion as frozen | **REVISE** | The adapter still relies on unauthenticated caller certificates/coordinates, lacks a stored-plan bijection check for guarded 2-Save Source reuse, and has thin guarded-family differential coverage. |
| Integrated selected-action use as frozen | **REJECT** | It is not a complete selected-action path, does not model current Follow/Violation, and its adapter alone has a 1.60-GiB measured temporary. |
| Factorized-kernel complexity | **PASS** | Fixed `H=S=72`, rank 42, five families, two Source queries, and no root-by-Source rectangle join; history growth is capped by the audited static geometry. |
| Adapter complexity | **REVISE** | The certificate is `Theta(H*L*FI)` Boolean/count work, not the claimed small linear validation seam. An exact `Theta(H*(L+FI))` ordered certificate is available. |
| JAX transformability | **PASS, narrow** | The code has static shapes and device control flow and uses no timed Python/host callback. |
| JAX memory and batch suitability | **REJECT** | HLO and executable memory confirm the huge certificate tensor; no fused resolver or bucketed batch memory evidence exists. |
| Existing component benchmark methodology | **PASS, scoped** | It synchronizes, separates lower/compile/first/warm calls, retains 30 samples, and reports whole-batch makespan. |
| Benchmark support for a sub-second complete turn | **REJECT** | The artifact excludes the adapter, dynamic cut derivation, accepted/context construction, current classification, and the complete selected-action path. |

The appropriate funnel status remains `VIABLE` for the algebraic component and
`REVISE` for this executable adapter. It is not a `FINALIST` or `QUALIFYING`
candidate.

## Frozen material and evidence boundary

I recomputed these SHA-256 values before review:

```text
adapter.py                                      42ffdacd1884abb0ae578942b2edc0ec11069d26edcce783d99a0a81b2dd3706
factorized.py                                   4bc1280d86496de25fc9d1f4b20253c40504f0d7f6024db2fee37426672721a0
test_factorized.py                              dbbf3745d52be99b43030f387d2a588fc18dc2dfe57d5dca30016c70f03a25f2
README.md                                       77b1164c982c5e4acfe1b4ce5cbe633ff79f503369e5912eaa7a82aa8eecc2f1
results/benchmark-cpu-2026-08-26.json           b1d41f633e8032ab71c60fb04ef1ff1191366d34ffe2ef8b3e54d2f7be75f789
results/captured-census.json                    4c5e0345aa2287bae3841b08ad452443218dd58b5c9471c2052234eb32c9d987
results/correctness-2026-08-26.json              996d1d6163900290b682497bb5da46be1f7ef000741c900f47ab3ffc4ab117fb
```

The review treats `docs/reference/hsm-runtime-complexity-audit.md` (`AUDIT`) as
the current-algorithm authority. In particular:

- `AUDIT:372-402` defines exactness as conditional on proof-derived capacities;
- `AUDIT:469-504` defines observer projection, Action Licenses, Sources, and the
  bounded Mistaken fixed point;
- `AUDIT:531-553` requires physical witnesses and exact deck-copy multiplicity;
- `AUDIT:638-670` distinguishes scalar-work from XLA wall time and fixes
  five-player `H=72`, `C=50`, and `I=25`;
- `AUDIT:1714-1833` owns accepted Source installation and historical plan
  compilation;
- `AUDIT:1908-2043` owns the protected Mistaken loop and final proof snapshot;
- `AUDIT:3594-3809` owns the fixed capacities and memory ledger; and
- `AUDIT:3973-3985` confirms that the accepted plan and first Source graph are
  immutable while only disabled Sources grow inside one selected call.

The decisive protected source anchors are:

- `history/interpretation.py:317-436` (chronological accepted-root scan);
- `history/source_graph.py:48-98,325-552` (one clue Source, reverse map, and
  immutable dependency graph);
- `rules/clues/license_storage.py:11-101` (atomic clue-license packing);
- `rules/clues/licenses.py:36-111` (ordinary and paired guarded Focused rows);
- `rules/clues/outputs.py:131-419,422-483` (outputs and focused
  interpretations);
- `rules/play_discard/plan.py:22-176,179-284` (Save-response and resolved
  Play/Discard writers);
- `solver/activation.py:421-507` and `solver/hierarchy.py:22-41` (assertion,
  retraction, and Violation precedence); and
- `history/fixed_point.py:82-239,242-469` (root proof, Source dependency
  retraction, iteration, and publication).

## Semantic reconstruction

### Accepted historical rows and current-writer census

`SOURCE FACT`: every protected accepted root is compiled in chronological order
through both clue and Play/Discard routes (`interpretation.py:352-422`). Clue
writers store null Decision/Guard/Source/Formula gates on ordinary rule rows
(`clues/license_storage.py:54-99`). The resolved Play/Discard writer can emit
Violation rows only for Play Response, Early Game, and Trash Before Chop; Prompt
and Finesse Violation inputs are literal false
(`play_discard/plan.py:243-276`). Optional MCVP emits one scalar Follow or
Violation row under the static request bit (`clues/mcvp.py:22-62`).

The adapter's route census at `adapter.py:143-199` matches these protected
Violation writers:

```text
Focused Clue ordinary positive        -> one positive family slot
Focused Clue guarded negative PLAY    -> Finesse family
Focused Clue guarded negative 2-SAVE  -> 2-Save family
Good Touch positive physical          -> Good-Touch family
Play Response / MCVP / Early / Trash  -> scalar channels when source-free
Save response                          -> positive sourced Play-Response row
```

Ignoring Follow rows is exact for the historical Mistaken query: Action Licenses
classify but do not constrain world feasibility, and the protected proof asks
only whether final Violation is universal. The current selected Follow path is a
different required consumer and remains outside this candidate.

### Physical correlation, exact copies, and observer privacy

`SOURCE FACT`: the candidate consumes `DensePhysicalContext.base_words`, not
independent supported card domains. The reviewed builder first solves the
outer-observer ONTIC frame, separates at most four nonsingleton cards, subtracts
fixed singleton copy use, and enumerates all `25^4` frontier tuples subject to
the residual standard-deck multiplicities
(`integrated-dense-engine/selected_classifier.py:88-165` and
`dense-physical-mask/dense_mask.py:68-108`). Thus duplicate/copy constraints
remain correlations in one exact relation; they are not replaced by a Cartesian
product of marginal domains.

The five-player ONTIC frontier bound has already received a conditional source
PASS in `evidence/reviews/frontier-cardinality-proof-review.md:114-145`. Under
that premise, intersecting each normalized four-axis rectangle with the shared
base is witness-existence equivalent to the protected current call graph. Empty
bases are satisfiability-gated in `factorized.py:421-430`, so vacuous
universality is not introduced.

No hidden Physical Card Identity enters this component. Frontier domains come
from the observer-relative ONTIC frame; Source focus and played Stable Card are
public registry/location keys, not identity truth. The candidate has no
cross-observer or cross-turn cache. `PASS, conditional` for privacy and physical
correlation therefore depends on constructing `history`, `context`, and the
played-card vector atomically from the same request coordinate.

That dependency is not authenticated by the low-level adapter. It checks
`context.valid_input` and the packed tail (`adapter.py:480-514`) but cannot
recompute that `base_words` is the relation implied by the domains and residual
copy counts, because those residual counts are absent. It also does not check
that `context.frame_id`, `historical_roots.observer`, `request.perspective_player`,
and the Source graph's built-through boundary are one canonical coordinate.
These are acceptable typed-pipeline preconditions only if the integrated API
inlines or collision-freely authenticates their construction; they are not
standalone malformed-input certificates.

Patch-ready counterexample: flip any in-range semantic bit of `base_words`, keep
the last-word padding canonical and leave `context.valid_input=true`. The frozen
adapter accepts the altered base and can change universality. Either carry and
recompute the residual-base certificate on device or narrow the API to a single
atomic context-builder/resolver that never accepts caller-supplied context.

### Source-response pairing and chronology

The protected response writer filters the then-existing Focused Interpretation
prefix by valid nonnegative Source, Save meaning, current hand membership, and
the selected play slot. It packs every eligible interpretation, preserving
table order, and copies the output's complete physical predicate payload into a
positive `PLAY_RESPONSE` Violation (`play_discard/plan.py:31-81,83-175`). Stable
Card IDs are unique within a canonical hand, so the adapter's equivalent
predicate

```text
root is Play
AND played_stable_card[root] == interpretation.focus_card_id
AND source_transition[source] < root_boundary[root]
```

reconstructs the writer opportunity from the final chronological plan.

The adapter compares Source, polarity, kind/classifier, null prerequisites,
direct card/mask payload, predicate-set IDs/expectations, and Formula fields
without hashes (`adapter.py:293-391`). Its equivalence-class counts preserve
duplicate interpretations and reject missing or extra rows. Zero-eligible roots
also compare against zero actual rows. The algebra of that multiset check is
correct.

Ordinary Save masks are merged per canonical Source; guarded 2-Save boxes reuse
the 2-Save negative-Focused family at that clue transition
(`adapter.py:230-290,414-432`; `factorized.py:261-268`). The chronological scan
queries a root before adding the Source born at that transition and validates
the bidirectional Source map, availability `transition+1`, nonliteral status,
focus range, root geometry, and packed tail
(`dense_mask.py:317-392,395-482`). Induction over that scan yields exactly the OR
of enabled earlier Save Source masks for the played Stable Card. It removes the
old root-by-Source eligibility product without weakening chronology.

There is one stored-plan authentication gap. A valid guarded 2-Save output/FI
and its later Source-response rows can remain while its paired negative Focused
license is removed and the Action License table is re-compacted. With a
caller-supplied `accepted_complete=true`, `_set_semantics` still owns the set,
the response multiset still matches, and all route/rank checks can pass, but the
2-Save family no longer contains the predicate reused to build `S_s`. The
protected response still contains it. Current atomic writers plus a genuine
`A_complete` make this mutation unreachable, but the adapter's claimed writer
authentication does not prove it from its inputs.

Patch: require a bijection from every owned PLAY/2-SAVE physical set to the
protected pair of guarded Focused Follow/negative-Violation rows at the owning
Source transition/action, including identical set ID and canonical payload.
For the historical Violation seam only the negative row is semantically needed,
but checking the writer pair gives the stronger current-schema certificate.
Continue treating `A_complete` as compiler-produced evidence; a caller Boolean
cannot self-authenticate a final plan.

### MCVP and dynamic historical Play/Discard behavior

MCVP is preserved inside this seam. `Classifier.MCVP == 6`; its current writer's
Violation row is positive, source-free, and physical-free, so route 6 becomes an
exact scalar true channel (`adapter.py:40-43,168-197`). The trusted captures use
default-off MCVP, so this source argument has no reachable differential test in
the candidate. Add explicit enabled/disabled cases before semantic promotion.

Historical Play/Discard scalar classification was computed from the actor's
candidate domains, Early Game state, and first Source-graph relationship view at
that root (`interpretation.py:383-401`; `play_discard/plan.py:221-276`). The
protected Mistaken loop does not recompile those rows; the accepted plan and
first Source graph stay immutable. Only Action Licenses gated by disabled
Sources change. The factorized candidate follows that concrete behavior: it
retains scalar rows and varies only Source-response masks.

This finding does not cover the **current target**. Protected HSM rebuilds the
Source graph with final retractions and compiles current clue and Play/Discard
rows afterward (`interpretation.py:439-533`; `AUDIT:436-444`). The candidate
explicitly omits that path and all selected Follow output. Any integrated engine
must preserve it separately, including MCVP true and false.

### Compile once, query stage 0, derive cut, query stage 1

`SOURCE FACT`: protected `_disable_proven_sources` computes direct and transitive
dependency retractions in one bounded graph closure and only adds authorized
nonliteral Sources (`fixed_point.py:159-239`). The original loop publishes the
last proof snapshot only after the disabled set is stable
(`fixed_point.py:336-469`).

Within the certified current fragment, every Source-sensitive Violation is
positive Play Response. Enlarging the disabled set can therefore only remove
Violation worlds/rows; it cannot create a newly universally violating root.
Stage 0 can establish a first monotone disabled set. A stage-1 query at that set
can remove proofs, but applying `_disable_proven_sources` with the already-grown
set cannot add a Source not already justified at stage 0. Equality is therefore
the required stability certificate. This is the reviewed two-stage theorem, not
an assumption that the general protected loop always needs two passes.

The implementation respects that order:

1. `compile_canonical_history[_bucketed]` builds cut-independent families once
   (`adapter.py:521-566`);
2. `_resolve_compiled` queries the empty cut, calls protected proof/disable
   transfer, conditionally queries `disabled1`, and checks final cut equality
   (`adapter.py:590-645`);
3. final Mistaken rows use the final query's per-rule mask, while the published
   disabled set is `disabled1`, equal to the checked final set on valid output.

`PASS, conditional`. Invalid/capacity-failed outputs are zero/gated and marked
`valid_input=false`; they are not an exact fallback. Integration must not consume
their partial disabled set.

## Rank dispatch and physical-mask kernel

The source-reviewed exact capacities are one Focused positive box, one Finesse
box, five 2-Save boxes, 34 Good-Touch boxes, and one ordinary Source box: rank
42. `adapter.py:461-466` packs those families independently and rejects an
overflow. `factorized.py:173-220` computes each union as an exact Boolean
left/right pair join. The maximum integer dot sum is 34, so int8 inputs with an
int32 accumulator cannot overflow.

The bucketed kernel compacts live descriptors while carrying their original
family IDs, selects ranks 2/8/16/42, and retains rank 42 for every larger live
count (`factorized.py:197-243`). Padding is false/zero and each branch computes
the same union. `PASS` for mathematical equivalence, including counts 0/1 and
the gaps between buckets, even though the tests exercise only exactly
2/8/16/42. Add sparse cross-family cases and counts adjacent to every boundary.

For `vmap`, scalar `lax.switch` may become predicated/select execution across a
heterogeneous batch. No bucketed heterogeneous batch HLO, time, or memory result
exists, so the rank reduction is not yet a batch-performance fact.

## Decisive JAX memory finding

The coordinator specifically requested inspection of
`_source_license_certificate`. Static shape derivation gives:

```text
R  = 72 historical roots
L  = 19,862 Action License rows
FI = 288 Focused Interpretation rows

actual_at_root[:, :, None] & payload[None, :, :] & save[None, None, :]
    -> bool[72,19_862,288]
element count = 411,858,432
```

One Boolean realization is 411,858,432 bytes (392.78 MiB). The subsequent
`sum(..., dtype=int32)` also admits a 1,647,433,728-byte logical int32 tensor.
Fusion could in principle avoid these realizations, so the static count alone
would not prove an allocation (`AUDIT:649-660`). The approved diagnostic does.

`MEASURED`, frozen B51 `build_factorized_history_jit` lowering:

```text
broadcast.3049 = pred[72,19862,288]{2,1,0} ...
broadcast.3052 = pred[72,19862,288]{2,1,0} ...
and.3053       = pred[72,19862,288]{2,1,0} ...
broadcast.3253 = pred[72,19862,288]{2,1,0} ...
broadcast.3256 = pred[72,19862,288]{2,1,0} ...
and.3257       = pred[72,19862,288]{2,1,0} ...
and.3262       = pred[72,19862,288]{2,1,0} ...
convert.3263   = s32[72,19862,288]{2,1,0} ...
```

The compiled CPU executable reported:

```text
argument bytes       6,933,613
output bytes           102,636
temporary bytes  1,714,647,216  (1.60 GiB)
generated code         248,056
lowering                 0.264222 s
compilation              0.517382 s
```

Canonical capture-input construction took 22.123083 s and is reported
separately; it is not an adapter warmed-latency sample. The compiled adapter was
not executed. These numbers are a compiler/buffer diagnostic, not a turn
benchmark.

The temp is about 10% of the entire 16-GiB reference host at width one before
the rank join, context/current path, or training batch. A naive width-eight
mapping cannot be considered predictable or suitable. Full-resolver fusion may
change scheduling, but the certificate's reduced validity bit is live, so dead
code elimination cannot simply remove its work. Fused memory must be remeasured
after redesign.

### Patch-ready exact linear certificate

The protected writer gives a collision-free linear alternative. For each root:

1. Build `actual_mask[root,L]` for valid sourced rows owned by the root and its
   accepted action. `_license_routes` continues to validate positive
   Play-Response Violation shape and root ownership.
2. Build `expected_mask[root,FI]` from valid paired Save interpretations whose
   Source transition is earlier, focus equals the played Stable Card, and root
   is a Play.
3. Compute both counts. Require `actual_count == expected_count <= FI`.
4. `jnp.nonzero(..., size=FI)`-pack actual license IDs and expected
   interpretation IDs separately, preserving table order.
5. Gather paired IDs at the same static position and compare every current
   payload field elementwise under `position < count`.

Why order is authoritative:

- Focused Interpretations are appended chronologically and preserve output
  order (`clues/outputs.py:437-483`);
- at a historical root the then-existing interpretations are exactly the final
  rows whose Source transition is earlier;
- `_append_source_save_response_licenses` uses `jnp.nonzero(valid)` and appends
  that packed order contiguously (`play_discard/plan.py:53-64`); and
- the accepted root scan itself is chronological (`interpretation.py:352-422`).

Under genuine `A_complete`, no per-root response append partially commits.
Therefore ordered equality is stronger than semantic multiset equality and
accepts every current protected output. It preserves duplicates as separate
positions, needs no hash/collision assumption, and explicitly validates count
zero for zero-eligible roots. A future writer that changes order is
conservatively rejected until re-reviewed.

This changes the logical certificate from `Theta(H*L*FI)` to
`Theta(H*(L+FI*P))`, where fixed payload width `P` is small. Its large mask is
`bool[H,L]` (1,430,064 elements), plus `H*FI` packed IDs/payloads, rather than
`H*L*FI`. It must still be lowered, memory-inspected, and timed; the bound is not
a performance measurement.

## Capacity and malformed-input assessment

The candidate correctly keeps three independent gates:

- `accepted_safe` from the structural all-false/Source certificate;
- `accepted_complete` from activation-normalized compiler-time fit; and
- per-root selected-row/direct-width fit plus primitive-family rank fit.

It also correctly uses only `source_by_transition[:72]` while separately
validating every live Source reverse mapping; global archive `T=89` and
five-player logical `H=72` are not conflated. Root fit counts `<=181` selected
rows and direct width `<=4`, matching the protected historical compaction seam
(`adapter.py:394-411`). Exactly one ONTIC frame per root is required.

Important qualifications:

1. `accepted_complete` cannot be reconstructed from the final plan. It must be
   carried from the same compiler invocation; passing a literal true is not a
   certificate.
2. `accepted_safe=false`, `accepted_complete=false`, rank overflow, a frontier
   failure, or malformed metadata produces invalid/zero output. No
   latency-qualified exact fallback exists.
3. Request/history/context coordinate equality is a current-builder invariant,
   not checked here.
4. The guarded-set/license bijection described above is missing.
5. Relationship Output/Provenance package canonicality is not fully checked by
   the imported `accepted_plan_source_guard_certificate`. That omission does not
   affect this narrow historical Violation fold when those rows cannot reach a
   physical or license gate, but the proof/API must say so; it cannot claim a
   canonical complete plan generally.

Patch-ready negative tests should mutate one premise at a time and require
rejection: corrupted-but-tail-valid base relation; mismatched request/observer/
context frame; Source graph built-through mismatch; valid 2-Save FI/output with
its guarded negative license removed; duplicate/missing/reordered response rows;
zero-eligible root with one sourced row; multiple payload-equal Save FIs; MCVP
enabled; empty exact base; selected row counts 180/181/182; and live ranks around
2/8/16/42.

## Complexity, history growth, and batch behavior

For `A=25^4=390,625`, `W=12,208`, fixed `H=S=72`, and rank `R=42`:

```text
pair-join scalar envelope       H*R*625^2 = 1,181,250,000 integer MACs
retained five-family payload    H*5*W*4   =    17,579,520 bytes
retained Source payload         S*W*4     =     3,515,904 bytes
two-cut Source/query work       Theta(2*(H+S)*W + 2*H*W)
```

These are operation/payload bounds, not wall time. They eliminate the protected
`B*p(B)` historical exact solves and the root-by-Source rectangle join inside
the modeled seam. Later turns cannot enlarge rank, Source count, root count, or
the two-query count beyond the fixed envelope. Thus the factor kernel addresses
the current kind of history-driven nested explosion.

The frozen adapter spoils the intended systems envelope with fixed but enormous
`H*L*FI` validation. Fixed-size is not sufficient for the user's latency/batch
goal. After the ordered rewrite, remaining full-capacity prefix/reference scans
are additive and bounded, but they still require measurement in the integrated
selected path.

The resident component API returns about 21.10 MB of outputs at width one and
the saved pre-adapter `vmap` width-four executable reports 84,387,808 output and
95,906,336 temporary bytes. A compact resolver return may permit family-output
dead-code elimination, but no fused/bucketed resolver memory result exists. A
training-relevant width, heterogeneous bucket behavior, chunk schedule, and
whole-batch makespan remain blockers.

## Tests and raw benchmark review

I inspected but did not rerun `test_factorized.py`. The recorded final result is
22/22. The suite includes direct pair-join checks, exact 2/8/16/42 comparison,
focused retraction/scalars, chronological cuts, malformed fixed IR, width-two
component `vmap`, trusted seed-0 B3/B18/B51 row-oracle comparisons, one B51
Source-payload mutation, and one B51 dynamic two-stage comparison.

Coverage limits are material:

- all three captures are one seed and contain zero physical predicate sets;
- guarded Finesse/2-Save **adapter mapping** is not differentially exercised;
- captured MCVP is off;
- no protected exact-solver differential is performed in this file; the oracle
  enumerates already-normalized rows under the same shared-base theorem;
- adapter/resolver `vmap`, duplicate Save payloads, maximum eligible Sources,
  empty base, request-coordinate mismatches, and compiler-fit provenance are not
  covered; and
- 22 tests cannot support a universal all-legal-game claim.

I independently checked the raw sample counts and maxima: 30 warmed direct
samples, direct max `0.147015500 s`; and 30 samples each at vmap widths 1/2/4
with maxima `0.162278875`, `0.280039083`, and `0.558805042 s`. The harness calls
`block_until_ready`, separately lowers/compiles/executes first/warm calls, and
reports whole-batch throughput (`benchmark.py:97-140,177-210`).

Those measurements apply only to the unbucketed fixed-IR component with
caller-supplied cuts. The raw artifact expressly excludes canonical-plan and
context construction, the adapter/writer certificate, dynamic Mistaken cut,
host/device transfer, and complete selected action. It predates the exact rank
buckets. Therefore it is valid scoped evidence but provides no sub-second gate
evidence for the current integrated candidate.

## Required corrections and re-review gate

Before integrated use:

1. replace the `H*L*FI` Source multiset broadcast with the ordered exact
   certificate and repeat optimized-HLO/memory inspection;
2. add the guarded physical-set/negative-license/Source reuse bijection;
3. make `A_complete` and the shared context/request coordinate authenticated
   outputs of one atomic device pipeline, not freely supplied Booleans/records;
4. add reachable or exhaustively reduced Finesse/2-Save adapter differentials,
   MCVP-on coverage, malformed cases above, and direct protected-solver checks;
5. benchmark the fused bucketed resolver, including adapter, stage-0 cut,
   optional stage 1, synchronization, and compact return;
6. integrate and differentially test final current Follow/Violation and the
   second Source-graph/current Play/Discard compilation; and
7. report heterogeneous widths `1,2,4,8,...`, peak memory, whole-batch makespan,
   throughput, and a production-relevant simultaneous-game width.

An independent semantic reviewer should recheck the new ordered certificate and
guarded bijection. A separate JAX reviewer should inspect optimized HLO and fused
buffer liveness. Until both pass, the frozen adapter must not be used as the
integrated historical engine.

## Final assessment

`PASS, conditional` for the mathematical historical factorization. It preserves
observer-relative physical correlation, exact deck copies, MCVP Violation,
historical Play/Discard scalar rows, Source chronology, and the final Mistaken
snapshot within the reviewed current-writer/capacity fragment.

`REVISE` for semantic component promotion because the executable certificates
do not yet fully authenticate all premises and the guarded families lack direct
adapter evidence.

`REJECT` for frozen integrated/JAX use because a measured 1,714,647,216-byte
adapter temporary is incompatible with predictable parallel training, and no
complete selected-action benchmark or Follow path exists. No sub-second or
production-suitability claim follows from this candidate's current evidence.
