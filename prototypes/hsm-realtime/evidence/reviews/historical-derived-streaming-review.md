# Independent review: historical derived-relation streaming

Date: 2026-08-27

Reviewer: `/root/historical_streaming_review`, independent of the candidate
author.

Review target:
`prototypes/hsm-realtime/candidates/historical-derived-streaming/**`.

Execution boundary: static source, proof, test, and existing raw-evidence
inspection only. I did not run pytest, JAX, lowering, compilation, or a
benchmark. Raw measurements below were produced by the candidate author while
the four source/document files stayed frozen. I parsed and checked those JSON
records, but did not independently reproduce them.

## 1. Result first

**Semantic-kernel verdict: PASS, conditional on the declared private,
compiler-produced, capacity-fit `FactorizedHistory` contract.** The three
retained packed relations are an exact sufficient statistic for the current
historical physical Violation fragment. The implementation preserves the
pointwise union before universal quantification, strict Source
query-before-add, disabled-Source cuts, scalar classifier channels, empty-world
gating, no-positive zero-pass behavior, the optional second Mistaken pass, and
the final stability check. I found no static counterexample to scalar equality
with the frozen factorized evaluator on that contract.

**Compiler verdict: PASS for extensional scalar correctness; REVISE for the
adversarial performance envelope.** Both the axis-bitset and pair-join branches
compile the same exact rectangle unions, and compaction preserves family
identity. History work is statically capped at 72 roots and two Source cuts,
so the candidate removes the current history-dependent fixed-point/search
explosion inside this component. It retains, however, a rank-42 pair fallback
whose all-root envelope is about 5.91 billion multiply-accumulate cells. No
maximum-rank or legal high-scan-cost adversary has been timed.

**Current `vmap` batch exposure: REJECT for integration in its present form.**
The frozen B0+B71 width-two record is exact against sequential scalar frozen
oracles, but the complete component's warmed p50/p99/maximum are
`0.862808/0.892996/0.893909` seconds. The corresponding scalar records are
about 9--10 milliseconds. This is decisive negative evidence that naively
vmapping the per-root data-dependent `lax.cond` does not preserve the scalar
hybrid's performance. Widths four and eight were prudently not run. The
component alone consumes almost the complete one-second budget at width two,
before construction of `FactorizedHistory`, fixed-point transfer, current
classification, retained-state update, or selected-action synchronization.

**Candidate disposition: keep `VIABLE` only as a scalar historical component;
mark batch scheduling and promotion `REVISE`.** It is not a finalist and cannot
support a qualifying, parallel selected-action claim until the backend/rank
branches are scheduled in homogeneous static buckets (or another measured
bounded schedule), the trusted input is constructed inside the integrated
compiler-owned seam, and the missing adversarial and end-to-end evidence is
supplied.

## 2. Frozen review boundary and live evidence

The coordinator froze the following files before this review. Their hashes
were unchanged at final recheck:

| File | SHA-256 |
| --- | --- |
| `streaming.py` | `6c8abdb544ce98c1613ddaf5e53e70e844fd495d42a89314347abe9ea41f9993` |
| `test_streaming.py` | `1d011d8cfeea8cd9e3dbd1ce9dd20c2681f864f883a0f7eac936023edbedf4dd` |
| `benchmark_streaming.py` | `6174067ec328876675ff3b0ad7c55a85292480338cc791226eb7812cec1b94b2` |
| `README.md` | `514f7c3aeef82ebd0373571c352ba4c97dcb9bef3df472a7f0b71c80e5e59967` |

Decisive transitive inputs at review time were:

| Input | SHA-256 |
| --- | --- |
| frozen `historical-factorized/factorized.py` | `00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889` |
| frozen `historical-factorized/adapter.py` | `e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b` |
| frozen `historical-factorized/capture.py` | `a8be10f98de1a19b0e2a447326fa019ec910f82a5716d7d2669c40b9dd615d45` |
| `dense-physical-mask/dense_mask.py` | `180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476` |
| protected `history/fixed_point.py` | `907c68426f0262da4f03d45d942c863ece06fcc02d6b334d3db2b634f51b6945` |
| canonical `AUDIT` | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |
| factorization lemma | `4cc6876b32f9cc7f8f322c89b2a4b90ba49933010ca46ee425a3a23fcfba09aa` |
| two-pass lemma | `883b58154dec62e9703cb540bfd56082c8d1fe3314eeaf0a022dc74e9af69468` |
| semantic matrix review | `68175818f70dfc885f6d581fd579f24d98359b426db9e199977d480267d211cc` |

Raw result files were added while the source boundary stayed frozen. Their
final hashes are:

| Raw record | SHA-256 |
| --- | --- |
| `raw-streaming-b0-w1.json` | `d279d4ff13f0480bf2326efb6a1fbcbd934108c9626ba0ef2536fa8bb0af21fa` |
| `raw-streaming-b3-w1.json` | `f16c77208d12bc076b6563e9a3d9e14fad324d394b56261ccd8124fec92aa1b3` |
| `raw-streaming-b18-w1.json` | `f8a4175f0aa472021f2a3251660a10e8919be6d84fabbd9aa14a9ad2f430c925` |
| `raw-streaming-b51-w1.json` | `15e63b00376d13976286530886415aa9581e8940c9b014e005ad464e6710894d` |
| `raw-streaming-b71-w1.json` | `ff4fad40480279001af3f00cab4b280709cbbdc6bfe218686b41cd9e28cf7b12` |
| `raw-streaming-b0-b71-w2.json` | `0a9bff7f0554a77a28f97fe92814cb2e69a08f4c543754d415690a9b928e43c3` |

All six JSON files parse, declare schema
`hsm-historical-derived-streaming-component-v1`, contain twenty synchronized
warmed candidate samples per record, and report zero observed verifier
failures. That check establishes internal record consistency, not independent
execution.

## 3. Authorities and semantic boundary reviewed

I checked the candidate against:

- the reconciled 17-document semantic matrix, especially observer privacy,
  Stable Card continuity, exact copy constraints, Source/Mistaken semantics,
  MCVP's static profile, and the unresolved normative ambiguities that no
  optimizer may silently settle;
- `AUDIT` sections 7.5, 7.8, 8.5, 8.8, 9.3, 10, 11, 12, and 14;
- the protected fixed-point owners `_proven_historical_roots`,
  `_mistaken_actions_from_proofs`, `_disable_proven_sources`, and the current
  loop in `history/fixed_point.py`;
- the current exact-solver and replay/history dossiers and their independent
  reconciliation;
- the reviewed Violation-mask factorization, two-pass Source-antitone theorem,
  rectangle-rank audit, and final historical-factorized rereview;
- frozen `factorized.py`, `adapter.py`, `capture.py`, and the chronological
  packed-Source implementation in `dense_mask.py`; and
- the candidate implementation, test source, benchmark source, and all raw
  records listed above.

The convention matrix remains explicit that the intended full convention
contract contains unresolved authority questions. This candidate neither
chooses nor repairs those questions. It is an optimization below the frozen
current-writer/capacity-fit IR; its semantic claim is equality to that reviewed
fragment, not independent resolution of D01--D20 in the semantic matrix.

The public selected action still returns only `FollowViolation`. This component
returns internal historical universal arrays and Mistaken state for use by a
larger design. It neither implements current Follow classification nor changes
the public contract.

## 4. Claim-by-claim disposition

| Claim | Verdict | Finding |
| --- | --- | --- |
| Three-relation physical sufficiency | **PASS, conditional** | `focus`, `good`, and per-transition `source` recover every assignment-dependent historical Violation channel emitted by the reviewed fragment. |
| Pointwise final hierarchy | **PASS** | Physical relations are ORed before containment in the exact base; per-channel universality is not incorrectly substituted for final universality. |
| Scalar channels / MCVP | **PASS, conditional** | All nine output columns remain; only the reviewed scalar-capable columns may be true; Play Response combines scalar and Source evidence. MCVP stays an input-profile fact, not silently enabled. |
| Empty base and padded roots | **PASS by source** | `satisfiable = root_evaluable & any(base)` gates every universal result. |
| Source query-before-add | **PASS** | The play query occurs before the transition's Source update, exactly matching `chronological_source_masks`. |
| Source disabled cuts | **PASS** | Each cut independently masks the certified Source at insertion and reconstructs its accumulator from zero. |
| No-positive shortcut | **PASS** | The predicate and zero-pass result are line-for-line equivalent to the frozen adapter's reviewed path. |
| Two-stage Mistaken resolution | **PASS, conditional** | Stage zero is retained, stage one reuses derived rows, final Source equality is checked, and protected proof/transfer functions are called unchanged. |
| Exact deck-copy/cardinality semantics | **PASS only as an imported premise** | They are represented in authenticated `base_words`; this component does not independently rebuild or authenticate that relation. |
| Axis compiler | **PASS** | Smaller-side axis unions are exact because the 25 equality rows partition the assignment universe; four unions are intersected and family rows ORed. |
| Pair compiler and rank dispatch | **PASS** | Compact rank `2/8/16/42` joins exactly OR all live rectangles; count zero/one is safely padded in rank two. |
| Tail-bit behavior | **PASS by source** | Base tail is certified; axis and pair output packing mask the sole nonsemantic tail region; complement is only used under canonical packed relations. |
| Structural fail-closed behavior | **PASS, scoped** | A malformed `FactorizedHistory` reaching `compile_streaming_history` returns zero derived relations and invalid result status. |
| Adversarial authentication | **REVISE / out of contract** | Four major premises are Boolean certificate fields; a separately supplied `history` and prepared value are not cryptographically or structurally rejoined at this seam. |
| Scalar JAX transformability | **PASS by source and existing records** | Static pytrees, scans, conditionals, switches, and fixed arrays lower and execute without timed Python or callbacks. |
| Naive `vmap` suitability | **REJECT** | Width-two warmed maximum is 0.893909 s for this component alone, about two orders of magnitude over scalar. |
| History-growth bound | **PASS as a finite component envelope** | Work is fixed at `H=72`, at most two scans, and finite rank buckets; no search tree grows with turn number here. |
| Hard sub-second selected-action gate | **NOT TESTED / cannot qualify** | The benchmark excludes IR construction, fixed-point transfer, current action, state adoption, and all other selected-action work. |

## 5. Exact three-relation sufficiency

### 5.1 Physical channels

For one root, frozen `factorized._query` defines:

```text
effective_focus = FOCUSED & ~(FINESSE | TWO_SAVE)
good             = GOOD_TOUCH
response[D]      = chronological enabled Source union for the played card
```

The candidate stores those first two expressions and:

```text
source_transition = TWO_SAVE | SOURCE_ORDINARY
```

The last row is not itself the Play Response at the same transition. It is the
exact response payload that may be inserted for future roots only when the
transition is the canonical writer of an enabled Source. That distinction is
implemented correctly in `_add_source_after_query`.

Every other current historical Violation contribution is a scalar full-base
condition. Therefore, for base relation `B` and scalar disjunction `C`, the
candidate computes:

```text
physical = effective_focus | good | response[D]
final     = C | (B subset_of physical)
```

For individual classifiers, it installs the containment result only at
Focused Clue, Good Touch, and Play Response, while retaining each allowed
scalar bit in the full nine-column array. This is extensionally identical to
`factorized._query`.

The final relation is combined before containment. Consider two nonempty base
worlds where `focus` covers only the first and `good` covers only the second.
Neither channel is universal, but their final OR is universal. Candidate
`_evaluate_root` returns final true for this case. The reduced exhaustive test
source enumerates every two-world base/focus/good/response/scalar combination
and is correctly aimed at this counterexample class.

### 5.2 Satisfiability and exact physical feasibility

`_evaluate_root` makes every published universal bit false unless the root is
evaluable and `base_words` is nonempty. The base is a relation over all
`25^4=390,625` frontier assignments that have an exact supported extension
through current cardinality and deck-copy constraints. Consequently,
universality over this base is exact under the reviewed shared-ONTIC-base
theorem.

This component does not itself prove that a caller's arbitrary `base_words`
came from cardinality propagation and exact copy matching. It conjoins
`shared_base_valid`, a compiler-produced Boolean premise. Exact-copy language
must therefore stay conditional on the private atomic adapter, not be promoted
to an adversarial public-input guarantee.

### 5.3 Scalar and MCVP channels

Frozen status admits scalar rows only for Play Response, MCVP, Early Game, and
Trash Before Chop. Candidate `_evaluate_root` broadcasts all nine stored
columns, then ORs physical truth into the three physical-capable columns. This
preserves both a scalar Play Response and a Source-derived Play Response.

MCVP is not inferred from history or enabled by this optimizer. It is already
compiled into `scalar_violation` under the static request profile. The B18 MCVP
test source compares an enabled profile with the frozen evaluator, but there is
no candidate-local machine-readable test-run manifest for that node.

## 6. Chronological Source and Mistaken fixed point

### 6.1 Query-before-add proof

For every cut, the scan carry is `uint32[50,W]`, indexed by Stable Card ID.
Immediately before transition `r`, `_play_response` reads the played Stable
Card only when the root is evaluable, is a Play, and has canonical boundary
`r`. Only after `_evaluate_root` does `_add_source_after_query` inspect the
canonical Source mapping and OR the transition's retained Source row into the
focus-card accumulator.

The insertion gate requires:

```text
source in range
source valid and nonliteral
source_transition == r
source_available == r + 1
focus Stable Card in range
source not disabled in this cut
```

Those are the same conditions and order used by frozen
`dense_mask.chronological_source_masks`. Frozen status additionally proves a
one-to-one transition/Source mapping, canonical valid prefixes, root geometry,
and exact availability. Thus the induction in the README is sound: before
root `r`, each card accumulator is precisely the union of enabled earlier
Source rows focused on that Stable Card. The current/future Source cannot leak
into its own root.

The synthetic Source test is well chosen: it ORs a Two-Save rectangle and an
ordinary-Save rectangle, checks the same-transition miss, next-transition hit,
and disabled-cut removal. Additional multi-Source tests remain necessary, but
I found no source-level discrepancy.

### 6.2 Stage-zero fusion and retained stage one

Stage zero compiles one root, reduces it to three rows, queries the pre-root
accumulator, evaluates universality, then inserts its Source payload. The scan
returns only the three derived rows and stage-zero Boolean results. Stage one
starts from an empty accumulator and repeats only the query/evaluate/insert
scan over retained rows. It does not rebuild rectangles.

This is a valid change of lifetime, not a change of meaning. The response row
for a prior root is available exactly when stage zero needs to insert it, and
all rows are available before stage one begins.

### 6.3 No-positive and optional second pass

`resolve_prepared_streaming` repeats the frozen positive-history predicate over
the complete Action License table. On a valid no-positive history it returns
the canonical empty Mistaken result and pass count zero without compiling
families. This matches the protected current loop, which executes zero bodies
when no positive historical Violation exists.

On a positive history, the candidate:

1. compiles stage zero at the empty Source cut;
2. calls the protected proof and retraction transfer;
3. executes a retained second scan only when the first disabled set is
   nonempty;
4. recomputes proofs and disabled Sources at the final cut;
5. requires capacity/status agreement and exact disabled-set equality; and
6. publishes Mistaken rows only under that stability gate.

This is the reviewed two-stage Source-antitone algorithm. It correctly
publishes the final proof snapshot, not the potentially larger pass-zero proof
set. Its output and pass-count behavior match frozen adapter
`_resolve_positive_compiled`.

The component does not reproduce protected `KnowledgeWorkCounts` or rich
profiler diagnostics. That is acceptable only because its declared observable
component fields exclude them. Any integrated report must define diagnostic
equivalence separately and must not claim byte equality of discarded work
ledgers.

## 7. Rectangle compiler and fail-closed review

### 7.1 Compaction and family identity

`_compact_root` gathers all live descriptor indexes in original order and
derives each gathered row's family from its original fixed slot. Invalid
padding is masked. Global compaction therefore does not merge Focused,
Finesse, Two-Save, Good-Touch, or ordinary Source groups.

The pair route constructs the exact left and right `25^2` membership tables,
performs a family-specific Boolean-existence join using int8 products with
int32 accumulation, thresholds at positive, and packs the resulting
`25^4` rows. Rank buckets `2/8/16/42` only add invalid zero padding; they cannot
drop a live descriptor.

The axis route unions immutable equality rows for each allowed identity. When
more than twelve identities are allowed, it starts from the full relation and
removes the smaller excluded set. Axis identity rows are disjoint and cover
the exact assignment universe, so this complement construction is exact.
Intersecting four axis unions yields one rectangle; OR-scattering by family
yields the same family relation as the pair join.

The hybrid predicate is a cost choice only. Both branches are exact, so an
incorrect threshold would affect performance, not output. The test source
compares derived rows and queries at ranks 0, 2, 8, 16, and 42, and requires
both routes to appear. Boundary-adjacent counts and exact threshold 512/513 are
not directly covered.

### 7.2 Structural validation

Before compilation, `factorized_history_status` checks static shapes,
canonical base tail, low/nonempty live rectangle masks, zero padding,
per-family prefixes, allowed scalar columns, ordinary-Source guards, Source
mapping/chronology, root geometry, every root fit, and four imported premise
bits. Invalid values select `_empty_compilation`; subsequent pass results are
zero and `valid_input=false`.

The malformed test source covers false shared-base certificate, root fit,
forbidden scalar, unguarded ordinary Source, invalid Source reference, and a
noncanonical base tail. Those are useful representatives. The candidate relies
on the much broader frozen adapter/factorized test evidence for duplicate
writers, guarded ownership, exact Source payload, coordinate, accepted-plan,
and cardinality premises.

### 7.3 Trusted-IR boundary is not self-authentication

The implementation is safe only at its declared internal seam:

- `accepted_safe`, `accepted_complete`, `shared_base_valid`, and
  `primitive_ir_valid` are trusted Boolean certificate results, not rederived
  by `factorized_history_status`;
- `resolve_prepared_streaming(request, history, value)` accepts `history` and
  `value` separately and does not prove they share a coordinate;
- `query_derived_history` accepts an already constructed
  `StreamingCompilation` and trusts its stored `valid_input`; and
- `_empty_compilation` zeros derived/output rows but deliberately carries the
  malformed input metadata in its private record.

A structurally canonical hand-built value with all four certificate bits set
true can therefore pass status without ever running the atomic adapter. The
candidate's own synthetic `_empty_value` demonstrates that this is possible.
That does not refute the private compiler-owned contract; it refutes wording
that calls the record independently authenticated or implies arbitrary caller
forgery is rejected.

Promotion must construct the atomic accepted history, physical base,
rectangle IR, and `FactorizedHistory` inside one compiler-owned selected-action
entry point. The compiled/query helpers should remain private or explicitly
trusted. There is no need to add an expensive duplicate proof on the timed path
when architectural ownership closes the seam.

## 8. Complexity, history cap, and JAX behavior

### 8.1 Finite scalar envelope

Let `W=12,208`, `H=72`, maximum live descriptors `L=42`, and pair states
`P=625`. For an axis-routed root, the source bound is:

```text
O((4*L_r + scan_cost_r) * W),  scan_cost_r <= 512.
```

At the threshold and `L_r=42`, this is about 8.30 million packed-word element
operations for one root. This is a work envelope, not a timing prediction.

For a pair-routed root of bucket rank `R_r`, the dominant cell count is:

```text
5 * P^2 * R_r.
```

The all-root rank-42 envelope is:

```text
72 * 5 * 625^2 * 42 = 5,906,250,000
```

int8-product/int32-accumulation cells. The pair result is root-local, about
7.81 MB before packing, rather than an all-root `[H,5,625,625]` object. The
finite cap rules out the old Decision/Semantic/witness and repeated-pass
growth, but it does not prove a sub-second adversarial pair schedule.

The chronological scans have fixed 72 transitions and at most two cuts. The
logical selected row read is `O(W)` per root. A conservative functional-array
upper may include the fixed `50*W` accumulator update representation. Either
way, there is no parameter that grows past the audited history cap.

### 8.2 Retained and temporary memory

The three derived relation rows occupy exactly:

```text
3 * 72 * 12,208 * 4 = 10,547,712 bytes per lane.
```

One Source accumulator is 2,441,600 logical bytes. Immutable axis geometry is
4,932,032 bytes including the full row. The scalar raw records report
10,599,594 output bytes and 11,306,040 compiler temporary bytes. These are
compiler statistics for this return-heavy component harness, not integrated
peak memory.

An unchunked width 1,024 would have about 10.06 GiB of derived payload alone if
materialized. XLA may shorten, fuse, or alias lifetimes in an integrated
consumer, so that arithmetic is not a physical peak claim. It is nevertheless
a decisive design warning: the final design needs bounded chunks, donation or
short lifetimes, and measured whole-batch memory rather than a blanket outer
`vmap` over this returned state.

### 8.3 Scalar JAX transformability

The scalar timed path uses static arrays, `lax.scan`, `lax.fori_loop`,
`lax.while_loop`, `lax.cond`, and `lax.switch`. There is no Python loop, host
callback, dynamic allocation, or shape-dependent recompilation on an already
compiled path. Rank and axis/pair choice change values and device control, not
shapes.

Both conditional branches exist in the executable. Scalar records show the
conditional is effective in execution: captured hybrid paths take about 9--10
ms while the forced pair path takes about 203--213 ms p50.

### 8.4 Naive `vmap` branch explosion

The width-two B0+B71 record is the critical counterexample. It reports:

| Field | Width 2 |
| --- | ---: |
| lane boundaries | B0, B71 |
| axis-routed evaluable roots | 0, 53 |
| lowering | 0.214309 s |
| compilation | 0.453288 s |
| first execution | 0.860060 s |
| warmed p50 | 0.862808 s |
| warmed p99 | 0.892996 s |
| warmed maximum | 0.893909 s |
| warmed deadline exceedances | 0/20 at 1.0 s |
| output bytes | 21,199,020 |
| compiler temporary bytes | 34,525,816 |
| measured throughput | 2.3106 complete component lanes/s |

Both lanes matched sequential scalar frozen results. This is not a correctness
failure. It is a systems failure of the proposed outer batching surface.

`compile_streaming_history` contains a per-root `lax.cond` whose predicate
becomes lane-varying under `vmap`; the pair path also contains a rank switch.
The approximately 91-fold whole-batch increase over one scalar B71 p50, plus
the tripled compiler temporary size, is consistent with batching executing or
materializing expensive branch work that scalar control avoids. That causal
attribution is an **INFERENCE** from source and measurement, not an inspected
optimized-HLO fact.

A patch should compute backend/rank metadata first, compact root/lane tasks into
homogeneous axis and pair/rank buckets, execute branch-free bucket kernels, and
scatter the three derived rows back before per-lane chronological scans. A
bounded scalar `lax.map` is a useful exact fallback/diagnostic, but a serial map
alone is not proof of useful parallel training throughput. Whichever schedule
is chosen must be measured at widths 1/2/4/8 and at a declared production
chunk width, including mixed ranks and repair lanes.

## 9. Test and raw-evidence audit

### 9.1 Static test inventory

The frozen test source contains useful checks for:

- all 512 two-world base/focus/good/response/scalar combinations;
- exact derived rows and output at ranks 0/2/8/16/42;
- pair-versus-axis equality and both backend selections;
- Source family union, one disabled cut, query-before-add, and next-root use;
- six malformed input classes;
- frozen compiled differentials at B0/B3/B18/B51/B71;
- enabled MCVP at B18;
- one B51 prepared fixed-point comparison;
- the B0 zero-pass path; and
- heterogeneous width-two `vmap` equality on synthetic ranks.

I did not execute those tests. There is no candidate-local machine-readable
correctness manifest tying a pytest command, pass count, duration, and hashes
to the frozen source. The benchmark's internal verifier supplies measured
stage-zero checks, but not a substitute for the complete test file.

Important remaining cases are:

1. bucket boundary counts 1/3/7/9/15/17/41 and routing costs 511/512/513;
2. full input with empty exact base and a last semantic bit at the tail;
3. every allowed scalar channel individually and in combinations;
4. multiple Sources for one Stable Card and Sources for different cards;
5. a reachable second-pass case whose pass-zero proof disappears;
6. malformed duplicate Source writers, availability, focus, root geometry,
   coordinate mismatch, and forged compiled records at this new seam;
7. legal high-scan-cost/rank-42 roots and all-72-root hard envelope;
8. MCVP off/on across early, late, and max history;
9. Grounded Repair and exact-copy collision captures; and
10. branch-free scheduled batches at widths 2/4/8 and the intended chunk.

### 9.2 Scalar component evidence

All scalar records use Apple arm64 CPU `TFRT_CPU_0`, Python 3.11.15, and
JAX/jaxlib 0.4.33. Each has three warmups and twenty synchronized samples.

| Boundary | Axis evaluable roots | Compile | First | p50 | p99 | Max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0 | 0.280341 s | 9.628 ms | 9.617 ms | 10.306 ms | 10.431 ms |
| B3 | 3 | 0.279734 s | 9.759 ms | 9.701 ms | 10.190 ms | 10.200 ms |
| B18 | 18 | 0.282281 s | 9.824 ms | 9.681 ms | 10.287 ms | 10.339 ms |
| B51 | 51 | 0.293724 s | 9.184 ms | 9.404 ms | 10.154 ms | 10.298 ms |
| B71 | 53 | 0.293012 s | 9.626 ms | 9.471 ms | 10.067 ms | 10.166 ms |

Every record's internal verifier compares all three derived rows and stage-zero
observable fields against the frozen factorized evaluator on identical input.
The B71 record is particularly useful because eighteen evaluable roots take the
non-axis route while scalar latency remains flat on this capture.

Scope is essential:

- the timed boundary begins with an already prepared `FactorizedHistory`;
- it compiles relations and produces the empty-cut stage-zero result;
- it does not time arbitrary disabled cuts or the protected Mistaken transfer;
- it does not build accepted history, context, exact base, or descriptors;
- it does not compile/evaluate the current selected action; and
- B0's real resolver takes the no-positive zero-pass branch, so its forced
  compilation is a component experiment rather than real B0 work.

These are strong component measurements and no more.

### 9.3 Benchmark methodology and provenance

The harness correctly separates lowering, compilation, first execution, and
warmed synchronized executions; calls `block_until_ready`; records all raw
samples, p50/p95/p99/max/variance, deadline counts, compiler memory, environment
flags, whole-batch makespan, and throughput; and never divides batch latency
and labels it per-turn latency. It reports capture preprocessing outside the
component and labels the result nonqualifying.

Methodology revisions are still required:

1. The raw `source_hashes` include only `streaming.py`, the benchmark, and
   `factorized.py`. They omit dynamically loaded `dense_mask.py`, `capture.py`,
   integrated capture helpers, protected owners, repository commit/dirty state,
   and the environment lock. Mutating the frozen chronological oracle can
   change correctness while every recorded source hash remains unchanged.
2. The input tree digest identifies the exact array bytes but the arrays are
   not saved, so it cannot by itself reproduce a capture after helper drift.
3. `failure_count` and the total are hard-coded on the successful path. An
   exception, OOM, verifier mismatch, or hang exits without a raw record. A
   supervising manifest is needed to record attempted scenarios, exit status,
   timeout, and missing-output failures.
4. Width-one candidate, forced-pair, and frozen runs execute in fixed order in
   one process. This is acceptable for a diagnostic but can carry order,
   thermal, and allocator effects into speed ratios.
5. The frozen function returns retained compilation plus a pass whose payload
   repeats family/Source arrays, while the candidate returns only its reduced
   retained record. The raw file discloses the different output sizes, so the
   architectural comparison is honest, but it is not an isolated compiler-only
   A/B.
6. Process startup is explicitly unmeasured, and the platform string identifies
   arm64 rather than recording the Apple M3 model and physical memory. The
   final report must supply the declared hardware coordinate separately.

The README's measured section currently describes only B0 and calls the broader
suite planned, while five later scalar records and the decisive width-two
negative record now exist. The next frozen revision should summarize all of
them and retain their nonqualifying boundary.

## 10. Patch-ready counterexamples and gates

### 10.1 Heterogeneous outer `vmap`

Reproduction already exists: B0+B71 at width two. Correctness passes but warmed
maximum is 0.893909 s. Width four/eight would risk crossing the component
deadline and were not run.

Patch: separate backend and pair-rank dispatch from the lane `vmap`. Compact
homogeneous tasks, run branch-free kernels in bounded buckets, scatter derived
rows, then vmap only the cheap chronological scan. Retain a scalar exact
fallback with a hard measured bound.

### 10.2 All-root pair fallback

Construct a compiler-produced or source-faithful adversarial history with 72
live rank-42 roots and scan cost greater than 512, or establish a tighter legal
bound that proves this state unreachable. The current structural
`FactorizedHistory` validator accepts arbitrary low nonzero rectangle masks if
the four premise bits are asserted, so a synthetic counterexample is immediate
even if a reachable convention instance is harder to generate.

Patch: benchmark that envelope in a supervised fresh process. If it crosses the
budget, revise the route (for example, branch-free axis streaming, segmented
identity scans, or a new exact bucket) rather than treating finite `H` as a
latency proof.

### 10.3 Forged trusted input

Take the canonical synthetic `_empty_value`, alter its exact base or derived
descriptors while leaving all four certificate bits true, and pair it with an
unrelated `history`. `factorized_history_status` can remain true because this
seam consumes, rather than derives, those premises.

Patch: do not expose this as an authenticated public API. Build the value from
the same archive/request/compiler coordinate inside the integrated selected
entry. Rename documentation from independently authenticated to trusted
certificate-bearing IR where appropriate.

### 10.4 Forged compiled query

Construct `StreamingCompilation` directly with `valid_input=true` and arbitrary
derived rows or Source metadata. `query_derived_history` trusts the record and
publishes its result.

Patch: keep the constructor/query private, or wrap them in a compiler-owned
opaque type boundary. Do not spend timed work revalidating a value that cannot
be caller-supplied in the final architecture.

### 10.5 Incomplete evidence provenance

Change only `dense_mask.py` or a capture helper, rerun the existing harness,
and observe that the raw `source_hashes` still name the same three local files.

Patch: record the complete transitive manifest, repository snapshot, dirty
state, dependency lock hash, exact command, scenario status, and captured input
artifact or stable corpus identifier.

### 10.6 Stage-zero-only benchmark

Create a B51 dynamic-cut case where pass zero disables a Source and a later
proof disappears. The current benchmark validates only retained rows and the
empty-cut result; it never times or verifies the complete two-stage resolver.

Patch: add a synchronized complete-component executable from trusted
`FactorizedHistory` through final Mistaken result, then integrate and time the
entire selected-action path. Keep preprocessing and state adoption inside the
appropriate final timed boundary.

## 11. Promotion gates

Before this candidate can be integrated as the historical kernel:

1. freeze a private atomic adapter-to-streaming entry and rerun semantic review;
2. add a machine-readable correctness manifest for the frozen test suite;
3. exercise the missing scalar/Source/fixed-point/capacity cases in §9.1;
4. falsify or measure the legal and synthetic maximum pair envelope;
5. replace naive outer `vmap` with homogeneous static scheduling;
6. demonstrate scalar/batch equality and synchronized widths 1/2/4/8;
7. report whole-batch memory, makespan, throughput, failures, and timeouts;
8. integrate exact history construction, no-positive routing, current action,
   atomic retained-state adoption, and synchronization;
9. rerun protected/frozen differentials at early, middle, late, max-history,
   MCVP, and repair coordinates; and
10. obtain fresh independent semantic, complexity, JAX, benchmark, and
    adversarial approval on the integrated hash.

## 12. Final disposition

The core idea survives independent semantic review. For the reviewed current
writer fragment, three derived packed relations are sufficient, and streaming
them preserves exact chronological Source and two-stage Mistaken semantics.
The scalar captured component evidence is unusually strong and flat through
B71 at roughly ten milliseconds.

The current batch surface does not survive performance review. A single
heterogeneous width-two `vmap` expands the same component to roughly 0.9
seconds, with no room for the selected-action work the benchmark excludes.
That is an observed design failure, not a minor missing benchmark.

Keep the candidate **`VIABLE` as a conditional scalar component**. Mark its
naive `vmap` route **`REJECTED`** and its static bucket scheduler,
provenance-complete integration, and adversarial performance evidence
**`REVISE`**. It is neither `FINALIST` nor `QUALIFYING`, and no sub-second,
exact, or parallel-production claim should be made beyond the narrow evidence
boundaries stated here.
