# Independent re-review: corrected historical-factorized adapter

Date: 2026-08-26

Reviewer: `/root/historical_factorized_rereview`, independent of the candidate
author and of the first adapter reviewer. I did not edit the candidate or any
protected repository file. I did not rerun pytest or execute a benchmark. With
an exclusive window granted by the coordinator, I performed one fresh-process
CPU lower/compile/HLO/buffer diagnostic of the complete atomic, bucketed,
compact Mistaken resolver; the compiled resolver was not executed.

## Executive verdict

The correction removes the prior catastrophic `H*L*FI` Source certificate.
The ordered per-root comparison is collision-free, preserves duplicate rows and
writer order, and is linear in the two table prefixes. The corrected fused B51
resolver has a measured compiler temporary of `124,408,952` bytes, versus
`1,714,647,216` bytes for the rejected adapter. Its optimized HLO has no
`[72,19862,288]`, `[19862,288]`, root-by-Source-mask, or all-root pair-join
value. The pair join remains root-local.

This is a major correction, but semantic promotion still needs revision. The
public atomic surface does not authenticate the supplied chronological
compilation: arbitrary historical actor masks or a different literal plan can
change accepted history while the current coordinate certificate still passes.
The guarded package check also proves a license pair per set but does not prove
the complete output/set reuse premise needed by a 2-Save Source. In particular,
it accepts a mapped non-`PLAY`/non-`TWO_SAVE` interpretation and does not require
a guarded output's true-expected set/direct focus gate to be exactly implied by
the reused set. Both gaps admit concrete semantic counterexamples for the
standalone adapter, although current protected writers cannot emit them.

There is also a decisive no-history systems issue. The B0 and B51 lowered HLO
are byte-identical, and B0 retains all pair-join dots: the candidate compiles
families before `_resolve_compiled` tests `violation_possible`. It therefore
does avoid the query at Turn 0, but not the expensive family construction.

| Review gate | Verdict | Reason |
| --- | --- | --- |
| Five-family algebra | **PASS, conditional** | Exact positive-minus-negative Focused reduction, Good Touch, scalars, Source chronology, shared physical base, and final universality remain sound under the reviewed emitted-writer/frontier/fit premises. |
| Ordered Source-response certificate | **PASS** | Exact table-order bijection with explicit count and field equality; no hash and no `H*L*FI` product. |
| Guarded Finesse/2-Save package authentication | **REVISE** | Exact Follow/negative-Violation license counts are now checked, but output/set ownership and guarded Source-gate equivalence are incomplete. |
| Atomic provenance | **REVISE** | `A_complete`, context, frame ID, and played Stable Cards are derived inside the call, but the supplied chronological plan and historical actor domains are not authenticated against the boundary/request. |
| MCVP | **PASS, scoped** | The route census preserves MCVP Violation and the recorded expanded suite includes an enabled case. Current selected Follow remains outside this component. |
| Rank buckets and two-cut theorem | **PASS, conditional** | Buckets are exact rank padding; Source-sensitive rows are positive only, so the stage-1 proof set can only shrink and cannot grow the already admitted cut. |
| Worst-case history growth | **PASS for this seam** | `H=S=72`, rank 42, and at most two Source queries bound work independently of later history beyond the fixed capacities. |
| Turn-0/no-history work | **REVISE** | The no-pass branch is after family compilation; B0 still contains all pair joins. |
| JAX transformability | **PASS, narrow** | Static arrays, `lax.map`/`scan`/`cond`, no timed Python or callback, and one compiled shape. |
| Scalar executable memory | **PASS for further integration experiments** | Measured `118.65 MiB` temporary and compact `1,406`-byte output; the old 1.60-GiB blocker is gone. |
| Parallel batch suitability | **REVISE** | No atomic batch API, heterogeneous HLO, chunk schedule, or width scaling exists; scalar HLO still has material tensors such as `pred[72,9,19862]`. |
| Corrected benchmark evidence | **REJECT** | There is no warmed execution of the corrected adapter/resolver. Existing samples predate it and time only the fixed-IR component. |
| Complete selected-action qualification | **REJECT** | Follow/current action, replay/chronology integration, complete timing, adversarial corpus, and batch gates remain outside this component. |

The candidate remains `VIABLE`, not `FINALIST` or `QUALIFYING`. It should be
retained as the historical factor kernel, corrected at the two semantic seams
below, guarded before no-history compilation, and measured only inside the next
complete selected-action integration.

## Frozen evidence boundary

I recomputed the requested hashes before the diagnostic and again afterward:

```text
adapter.py                              89fe0429615385e627025a445922b7226b5ca40b612d7e9a575964a0d2710adb
factorized.py                           4bc1280d86496de25fc9d1f4b20253c40504f0d7f6024db2fee37426672721a0
capture.py                              a8be10f98de1a19b0e2a447326fa019ec910f82a5716d7d2669c40b9dd615d45
test_factorized.py                      655426f7b21cbb0709e466c573f46e2d211d311f84202b78811ed02fa7e5ab77
README.md                               856b66515c266fc45a2e00ed40988bb91da2ce735504773ade4b7fa9313a543a
results/correctness-2026-08-26.json     6efac34f3fd22179ff30072e1232b50bfa96f686c8dd975928b4996166b036ca
```

The source hierarchy is unchanged. `docs/reference/hsm-runtime-complexity-audit.md`
(`AUDIT`) is authoritative for the current execution and capacity model;
`docs/h-group/**` is normative for conventions; protected source/tests are the
concrete behavioral oracle when they agree with that contract. Decisive anchors
are `AUDIT:372-553`, `638-670`, `1714-1833`, `1908-2043`, `3594-3809`, and
`3973-3985`, plus the source anchors listed in the first review.

I also rechecked the prior proof chain:

- `evidence/reviews/frontier-cardinality-proof-review.md` for the conditional
  four-card ONTIC quotient;
- `evidence/reviews/rectangle-rank-source-audit.md` for the exact emitted-writer
  census and ranks `1+1+5+34+1=42`;
- `evidence/reviews/violation-mask-factorization-review.md` and
  `evidence/current/violation-mask-factorization-lemma.md` for the pointwise
  mask and Stable-Card Source algebra;
- `evidence/reviews/accepted-history-fit-certificate-review.md` for the
  separate `A_safe`, `A_complete`, and root-fit obligations; and
- the prior `historical-factorized-adapter-review.md` for the exact corrections
  under review.

No finite test or source theorem makes this component a universal all-legal-game
result. Exactness below is conditional on current protected writer geometry,
the proved capacities, and canonical typed upstream construction.

## 1. Ordered Source-response certificate

### 1.1 Exact writer order and duplicate preservation: PASS

`SOURCE FACT`: `_append_source_save_response_licenses` constructs its eligible
mask over the then-existing Focused Interpretation table, uses fixed-size
`jnp.nonzero`, and appends the packed rows contiguously in that order
(`rules/play_discard/plan.py:31-176`). Accepted roots are emitted in chronological
order (`history/interpretation.py:317-436`). The final FI prefix filtered by
`source_transition < root_boundary` is therefore exactly the prefix visible to
that historical writer.

The replacement certificate (`adapter.py:366-412`) independently constructs:

```text
actual[r,l]   := valid sourced license l owned by root/action r
expected[r,i] := valid Save interpretation i, born before r, for r's played card
```

It checks equal counts, packs each Boolean row to static width `FI=288`, and
compares the license/output payload at every active position
(`adapter.py:415-455`). This is a sequence equality, not a multiset hash:

- duplicate payloads remain distinct positions;
- a missing or extra row changes the count;
- a permutation of distinct rows fails at the first changed position;
- a zero-eligible root requires zero actual sourced rows; and
- atomic `A_complete` excludes a partially committed protected response writer.

`PROVED BOUND`: the certificate work is

```text
Theta(H*L + H*FI*d_payload)
```

where `d_payload` is the fixed schema field width (at most the padded hand/reference
width), not `25^2`. Its largest intentional match relation is `bool[H,L]`.
There is no `L*FI` or `H*L*FI` semantic relation and no collision assumption.

The README's displayed `Theta(H*(L+FI*P))` is symbolically ambiguous because
the same section defines `P=25^2=625` for pair states. Read literally it is
wrong: payload comparison does not perform `FI*625` work. Use a distinct symbol
such as `d_payload=O(K_h)`.

### 1.2 Compiler evidence: rejected product removed

`MEASURED`: the optimized fused resolver HLO contains zero occurrences of:

```text
pred[72,19862,288]
*[19862,288]
*[72,42,625,625]
*[72,72,12208]
```

It does contain `pred[72,19862]`, as intended by `actual`, and `u32[72,5,12208]`
for the five compiled root families. The old 411,858,432-element Boolean
certificate and possible 1.65-GiB int32 reduction are gone.

The optimized HLO text contains `[288,288]` signatures. Static source inspection
does not identify these as FI-by-FI Source matching: the adapter has no such
operation, while protected `prepare_knowledge_frame_domains` constructs a
Play-Connection package equivalence relation over the independently also-288
Play Connection capacity (`solver/propagation.py:397-404`). The diagnostic
therefore establishes absence of the forbidden Source `L*FI`/`H*L*FI` relation,
not the literal absence of every square whose coincident capacity is 288.

## 2. Guarded Finesse/2-Save ownership

### 2.1 License-pair correction: PASS

`_guarded_pair_certificate` now checks each valid physical set has exactly one
source-free Focused positive Follow and exactly one Focused negative Violation,
with the same root/action, set ID, canonical padding, null Decision/Guard/Source/
required-Source/Formula gates, and true set expectation (`adapter.py:169-213`).
The route validator additionally ties each Violation to a valid accepted root
and accepted action (`adapter.py:216-271`).

This closes the first review's concrete mutation: deleting and recompacting the
negative half no longer leaves a valid 2-Save Source primitive. The recorded
35-case suite includes Finesse and 2-Save positive packages and missing,
duplicate, and wrong-owner negatives. I inspected but did not rerun that suite.

### 2.2 Complete package bijection: REVISE

The check is not yet the complete writer/package bijection claimed by the
README. `_set_semantics` counts only mapped meanings `PLAY` and `TWO_SAVE` in
`owner_count`, but computes `root_by_set` and `action_by_set` over every mapped
meaning (`adapter.py:124-155`). It never requires:

```text
mapped interpretation => meaning in {PLAY, TWO_SAVE}
mapped_count[set] == 1
```

Patch-ready counterexample: append a valid `CRITICAL_SAVE` FI/output pointing
to an existing 2-Save set at another Source while preserving one canonical
`TWO_SAVE` owner and its license pair. `owner_count==1` can still hold. The
ordered response certificate correctly accepts the copied later response row,
but `_source_words` obtains 2-Save masks only from the set owner's transition
(`factorized.py:261-268`), so the added Source's protected gate can be absent.

The guarded Source reuse has a second missing premise. A protected guarded
2-Save response gate is:

```text
paired output direct focus mask AND paired physical set truth
```

Current writers make the physical set imply that same focus lane
(`focused_saves.py:135-207`; `clues/physical.py:210-325`; `clues/outputs.py:184-217`),
which is why reusing the 2-Save set is source-correct. The adapter validates
that the response license copies the output payload, but does not validate that
the output set expectation is true or that its direct focus mask is implied by
the owned set. `_source_words` then uses the set alone.

Patch-ready counterexamples:

1. change the paired output and copied response to `set_expected=false`; or
2. narrow the paired output and copied direct focus mask to a mask not implied
   by the set while leaving the guarded license pair unchanged.

Both can pass the current payload-equality certificate but the protected Source
gate differs from the reused family mask. These are malformed-plan attacks,
not states emitted by current protected writers, but the stated executable
authentication contract promises to reject them.

Required correction:

```text
for each valid set:
    require exactly one mapped FI/output owner
    require owner meaning PLAY xor TWO_SAVE
    require output Source/focus/root/action ownership
    if TWO_SAVE:
        require set_expected true and direct focus mask implied by every set clause
        (or intersect the direct mask into the Source family explicitly)
```

Add one negative for each attack, including an extra nonowner Save FI that
shares a set. This keeps the rank bound unchanged because intersecting one unary
focus mask into each existing 2-Save box does not increase rectangle count.

## 3. Atomic coordinate and typed upstream state

### 3.1 Corrected internal derivations: PASS

The public atomic API no longer accepts a caller-provided base relation,
`A_complete`, played-card vector, or frame ID. `_atomic_inputs` invokes the
activation-normalized accepted compiler, derives the target ONTIC frame ID,
builds the shared exact context from that accepted plan, and derives played
Stable Cards from public hand geometry (`adapter.py:595-619`). `A_complete` is
the same compiler invocation's fit result. `A_safe`, root selected-row fit, and
shared-base validity remain independent gates (`adapter.py:664-705`).

The coordinate certificate correctly ties request target/evidence/observer,
five-player topology, target actor, historical root prefix/action/actor rows,
Source graph built-through boundary, frame ID, current hand/card geometry, and
current candidate-mask low-bit/subset geometry (`adapter.py:533-592`). Requiring
the compiler-refined current masks to be nonempty subsets of prepared evidence
masks is necessary; equality would incorrectly reject exact solver refinement.

### 3.2 Chronological compilation provenance: REVISE

Subset geometry is not a proof that the supplied compilation is the exact
chronological solve for this boundary/request. The accepted compiler consumes:

- `compilation.plan` as its initial literal plan; and
- every row of `compilation.actor_candidate_identity_masks` while compiling
  historical Play/Discard rules.

The coordinate certificate checks neither against a same-request construction.
It checks only the current `hand_*` and current `candidate_identity_masks`
fields. A caller can change one historical actor mask, or substitute a
different structurally valid literal plan/current frame while preserving the
checked current fields. Accepted Action Licenses, Sources, the physical base,
or Mistaken proofs can change and `coordinate_valid` can remain true.

This does not refute use in a fused private pipeline where the retained
chronology component produces the value and passes it directly without an
external record seam. It does refute the README's standalone claim that the
surface authenticates all boundary/compiler coordinates. A flax dataclass type
does not authenticate its origin.

Patch options:

1. make the integrated selected path privately construct/update and immediately
   consume the compilation inside one JAX surface, exposing no arbitrary
   `ChronologicalKnowledgeCompilation` argument; or
2. carry a collision-free generation/request/state certificate covering the
   literal plan, every historical actor mask, current masks/hand, solver state
   fields that affect the plan, and invalidation epoch, and verify it without a
   lossy hash.

Add negatives that mutate one historical actor-domain bit and one semantically
live initial-plan row while leaving all currently checked fields unchanged.

## 4. Violation algebra, MCVP, Source chronology, and fixed point

### 4.1 Current emitted-writer mapping: PASS, conditional

The source census remains complete for historical Violation:

```text
ordinary positive Focused           -> family 0
negative guarded Finesse            -> family 1
negative guarded 2-Save             -> family 2
positive Good Touch                 -> family 3
ordinary Save Source                -> family 4
Play Response/MCVP/Early/Trash      -> scalar or sourced positive channel
```

Prompt Response, Finesse Response, and Save Principle do not currently write a
historical Violation. Follow is irrelevant to whether historical final
Violation is universal, but remains required in the separate current selected
path. The candidate must not be described as a full Follow/Violation engine.

The exact pointwise law is retained:

```text
focused = focused_positive AND NOT(finesse_negative OR two_save_negative)
final   = OR(scalar classifiers, focused, good_touch, active Source responses)
```

Universal containment is gated by a nonempty exact shared base and valid root,
so an inconsistent base is not vacuously universal (`factorized.py:277-310,
392-431`). Exact copy multiplicities remain in the shared base relation rather
than independent marginal domains.

### 4.2 MCVP: PASS, scoped

MCVP Violation is positive, physical-free, source-free classifier 6 and is an
allowed scalar route. The static request bit flows into every historical root
compiler. The corrected test record reports an MCVP-enabled B18 dense-row
differential. MCVP Follow is intentionally outside this historical Violation
fold and must still be checked in the integrated current classifier.

### 4.3 Rank dispatch: PASS

The family capacities remain source-proved: `1,1,5,34,1`. Per root, live
descriptors are compacted while retaining family IDs, and exact branches pad to
rank `2`, `8`, `16`, or `42` (`factorized.py:197-243`). False padding cannot
create a box. Integer dot products use int32 accumulation and no family can sum
above 34. The recorded suite covers counts around every boundary with sparse
cross-family arrangements.

`MEASURED compiler fact`: optimized HLO contains no all-root
`[72,42,625,625]` join. It contains root-local `[5,625,625]` shapes, consistent
with the required `lax.map` schedule.

### 4.4 Source chronology and two queries: PASS, conditional

The chronological scan queries a played Stable Card before adding the Source
born at that transition, checks bidirectional maps/availability/nonliteral
status, and ORs only enabled earlier Sources. There is no `[H,S,W]` retained
response tensor in optimized HLO.

For current emitted rows, disabling a Source can only remove positive
Play-Response Violation support. Therefore, if `P(D)` is the proven-root set,
`D` grows from `D0=empty` using `P(D0)`, and `P(D1) subseteq P(D0)`. Applying
the Source-transfer closure to `P(D1)` cannot add a Source not already admitted
from the superset `P(D0)`. The second query supplies the proof snapshot at the
stable cut. The implementation checks final cut equality before publication
(`adapter.py:804-859`). This is the narrow two-stage theorem; it is not a claim
about arbitrary future negative Source-sensitive rows.

## 5. Capacities and malformed behavior

`A_safe`, `A_complete`, shared-base validity, per-root `<=181` selected rows,
direct predicate width `<=4`, primitive family ranks, Source mapping, and root
frame uniqueness are retained as separate gates. The global physical
`T=89`/five-player logical `H=72` distinction is explicit: only the proved
logical transition prefix is passed while every live Source reverse mapping is
validated.

The recorded expanded suite materially improves the prior evidence: guarded
families, duplicate/order Source cases, MCVP on, empty base, row counts
180/181/182, coordinate mismatches, rank boundaries, B3/B18/B51 captures, and a
two-stage B51 result are represented. Its machine-readable log records all
intermediate failures and final `35 passed`; I did not rerun it.

Remaining material gaps are:

- the two guarded package counterexamples in §2;
- historical actor-mask and initial-plan provenance mutations in §3;
- no reachable captured Finesse/guarded-2-Save row (only synthetic packages);
- no direct protected exact-solver differential in this file; the oracle
  enumerates already-normalized rows under the shared-base theorem;
- one seed and only B3/B18/B51, not complete games or maximum history; and
- no exact bounded fallback when a specialization/capacity premise fails.

Invalid output is a rejected specialization, not a semantics-preserving
replacement for every represented state. The eventual qualification contract
must either prove such failures unreachable for every supported turn or supply
an exact sub-second fallback.

## 6. Complexity and Turn-0 work

For `A=25^4`, pair states `Q=25^2=625`, packed words `W=12,208`,
`H=S=72`, and `R=42`:

```text
pair-join envelope             H*R*Q^2 integer MACs
ordered response certificate  Theta(H*L + H*FI*d_payload)
Source/query work              Theta(2*(H+S)*W + 2*H*W)
retained families              H*5*W*4 = 17,579,520 bytes
retained Sources               S*W*4   =  3,515,904 bytes
root-local int32 join          5*Q^2*4 =  7,812,500 bytes
```

These are work/payload bounds, not latency. They remove the current nested
per-root exact solve and root-by-Source rectangle join from this seam. History
growth cannot raise the static root count, Source count, rank, or query count,
so the historical factor kernel does not become progressively unbounded.

The no-history control is in the wrong place for the user's established Turn-0
requirement. `resolve_atomic_factorized_mistaken_actions_bucketed` first calls
`compile_atomic_history_bucketed` (`adapter.py:878-886`); only afterward does
`_resolve_compiled` derive `violation_possible` (`804-859`). B0 and B51 lower
to the identical executable and B0 HLO retains all twelve pair-join dot sites.
At runtime empty roots choose the rank-2 bucket, but all 72 root-local rank-2
joins still execute before the no-pass result.

Patch the integrated historical entry point so a cheap, authenticated
no-history/no-positive-Violation predicate guards **family compilation**, not
only querying. Under outer batching, do not rely on `vmap(cond)` to skip work;
use an explicit scalar `lax.map`/compacted-lane schedule or separately compiled
static bucket so no-history lanes do not force join work for their peers.

## 7. JAX/HLO and memory diagnostic

### 7.1 Exact diagnostic boundary

One fresh Apple M3/TFRT CPU process using JAX/jaxlib `0.4.33` built the frozen
seed-0 B51 capture, then lowered and compiled without executing:

```text
adapter.resolve_atomic_factorized_mistaken_actions_bucketed_jit(
    case51.boundary, case51.compilation, case51.request)
```

This boundary includes activation-normalized accepted-history adaptation,
shared context construction, ordered/source/guarded certificates, rank-bucketed
family compilation, stage-0 query, on-device protected proof/Source transfer,
optional stage 1, stability, and compact Mistaken publication. Chronological
knowledge compilation and replay preparation are supplied inputs, as documented.

`MEASURED compiler diagnostic`:

```text
B51 capture/input construction     21.802952 s  (outside executable)
lowering                            1.951154 s
compilation                         8.212283 s
argument bytes                     8,217,771
output bytes                           1,406
temporary bytes                  124,408,952  (118.65 MiB)
generated code                    15,263,480
```

The fresh process's maximum RSS was `4,808,409,088` bytes with zero swaps. That
RSS includes two capture constructions, JAX caches, optimized-HLO extraction,
and compiler state; it is not executable peak or warmed turn memory.

The optimized runtime HLO was one 23,047,468-character module. Selected shape
findings:

```text
[72,19862,288]        absent
[19862,288]           absent
[72,42,625,625]       absent
[72,72,12208]         absent
[5,625,625]           present (root-local pair join)
[72,5,12208]          present (compiled family masks)
[72,19862]            present (ordered actual-row relation)
[72,9,19862]          present (scalar route scatter)
```

The compact 1.4-KiB result permits family/source payloads to remain temporary
rather than caller-visible output. This is a substantial memory improvement
and clears the prior adapter's hard scalar blocker.

### 7.2 Remaining batch and layout concerns

`INFERENCE`: `118.65 MiB` scalar temporary is plausible for isolated continued
integration on the 16-GiB reference host, but it is not evidence for width 8 or
training parallelism. Naive replication is about `949 MiB` of temporary before
the final classifier, retained chronology, framework buffers, and allocator
overhead. XLA may share or serialize buffers, so multiplication is not a
measurement.

The HLO exposes avoidable fixed tensors:

- `_scatter_scalar` broadcasts to `pred[72,9,19862]`; an O(`L`) typed scatter or
  segmented reduction can avoid it;
- normalization contains license-by-padded-field tensors, including shapes
  with about 7.9 million elements; and
- an outer `vmap` may predicate different rank/second-pass branches rather than
  preserving scalar short-circuit behavior.

No atomic resolver batch entry point, memory report, heterogeneous-state
result, `lax.map` chunk policy, or widths `1,2,4,8,...` exists. Batch suitability
therefore remains unproved. Measure the complete integrated candidate, report
whole-batch makespan and throughput, and inspect each compiled width's buffer
assignment; do not extrapolate or divide batch latency into a measured turn.

## 8. Benchmark and test evidence disposition

The saved pre-adapter benchmark remains methodologically sound for its stated
fixed-IR component: synchronization, lower/compile/first/warm separation, raw
samples, and whole-batch timing are present. Its scalar warmed maximum
`0.147015500 s` and width-four maximum `0.558805042 s` predate the atomic
adapter, rank buckets, ordered certificate, dynamic cut, and compact resolver.
They cannot be relabeled as corrected component or complete-turn measurements.

This re-review deliberately did not execute the compiled corrected resolver.
The lower/compile values above are compiler diagnostics, not first-call or
warmed latency. There is consequently no corrected p50/p95/p99/maximum, no
Turn-0 execution measurement, and no complete selected-action evidence.

## 9. Patch-ready re-review gate

Before integrating this component as the historical engine:

1. strengthen `_set_semantics` to one exact `PLAY`/`TWO_SAVE` FI/output owner
   per set and authenticate the guarded 2-Save direct/set gate equivalence;
2. fuse the retained chronological compilation into the private selected path
   or add a collision-free full provenance certificate; test actor-mask and
   literal-plan mutations;
3. move the no-history/no-positive guard outside family compilation and define
   explicit batched lane scheduling;
4. replace the `H*9*L` scalar broadcast with an exact linear scatter/segment
   reduction if fused memory or width scaling requires it;
5. run the corrected fused historical component with synchronized raw samples,
   including B0, B3, B18, B51, B72/max-history, guarded synthetic cases, repair/
   cache paths as applicable, and heterogeneous widths;
6. integrate the current Follow/Violation classifier, static MCVP true/false,
   final Source graph/current Play-Discard compile, and retained chronology;
7. perform direct protected-oracle differentials on bounded reachable cases and
   independent semantic/complexity/JAX/adversarial reviews of the complete path;
   and
8. qualify only from complete selected-action latency/memory, never this
   component's fixed-IR samples.

## Final assessment

`PASS` for the ordered response rewrite: it is exact, collision-free, and the
compiler evidence confirms the prior `H*L*FI` catastrophe is removed.

`PASS, conditional` for the historical factor algebra, rank buckets, Source
chronology, MCVP Violation, and two-query Mistaken reduction under current
canonical emitted writers and fit certificates.

`REVISE` for semantic promotion because guarded output/set Source reuse and
chronological-compilation provenance are not fully authenticated. `REVISE` for
systems integration because Turn 0 still compiles pair joins and no parallel
atomic schedule is demonstrated.

`REJECT` as a complete or qualifying selected-action result. The corrected
resolver has not been executed or timed, Follow/current classification remains
outside it, and no sub-second, batch-suitable, or all-supported-turn claim is
supported by this artifact alone.
