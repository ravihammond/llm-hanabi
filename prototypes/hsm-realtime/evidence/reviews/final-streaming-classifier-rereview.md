# Independent rereview: frozen revised final streaming classifier

Date: 2026-08-26

Reviewer: `/root/final_streaming_rereview`, independent of the candidate author

Execution boundary: static source inspection and hashing only. Per the review
request, I did not run Python, pytest, JAX, lowering, HLO inspection, or any
benchmark.

## 1. Executive decision

The local rectangle evaluator is substantially better than the rejected first
revision. Its Boolean algebra, all-nine-classifier grouping, fail-closed removal
of generic Decision/Guard/Formula evaluation, scalar control flow, and compact
result schema pass static review.

The frozen component is nevertheless **REJECTED for integration**. Its public
`CurrentWriterProvenance` is a caller-populated collection of coordinates,
evidence arrays, Source state, and Boolean fit assertions. The certificate
mostly proves that those supplied values are mutually self-consistent; it does
not prove that they came from the current request's writers. This permits a
caller to choose a different physical relation or Source cut and receive a
valid semantic answer. The only producer included in the frozen component also
uses the known-inexact raw `history.within_capacity` bit for accepted-plan fit,
so it rejects an ordinary supported mixed history for which activation-
normalized `A_complete` is true.

Verdict meanings in this review are:

- **PASS**: no static counterexample was found within the expressly stated
  current-writer fragment;
- **REVISE**: the design is locally repairable, but its current claim or
  evidence is insufficient; and
- **REJECT**: a concrete semantic or integration counterexample exists.

| Component | Verdict | Static conclusion |
| --- | --- | --- |
| Stored-plan `A_safe` for narrow Follow/Violation | **PASS** | The revised imported structural certificate checks the material all-false/positive-Guard premises for the narrow observable. It is not `A_complete`. |
| Activation-normalized `A_complete` provenance | **REJECT** | Seven free Boolean fields are only ANDed; the bundled producer substitutes the raw false-on-Play/Discard history bit. |
| Request/stage coordinate comparison | **REVISE** | Field-by-field equality prevents accidental mismatch but does not authenticate any stage; a caller constructs all four coordinates. |
| Raw-to-prepared Source transformation | **PASS** | Given authentic raw Sources and an authentic disabled mask, the validity equation and payload/padding checks are exact. |
| Source inventory, graph, and final disabled-mask provenance | **REJECT** | Existing Source rows are checked, but missing clue Sources and a forged fixed-point cut are accepted. |
| Decision/Guard/required-Source fail-closed behavior | **PASS** | Selected rows with any such unsupported reference are rejected; guarded feasibility premises are structurally checked. |
| Formula fail-closed behavior | **PASS** | Both live Formula rows and stale Formula payload at count zero are rejected; there is no generic Formula evaluator. |
| Physical base and copy-count mathematics | **PASS** | `build_physical_base` is exact for an authentic canonical frontier/domain/copy input, including the empty relation. |
| Physical context/evidence provenance | **REJECT** | Evidence is caller-supplied and an arbitrary strict subdomain is accepted as “supported”; rebuilding proves only self-consistency. |
| Signed physical predicates and rectangle normalization | **PASS** | Conditional on an authentic base/context, direct conjunction plus expected-true signed DNF is normalized exactly and padding is checked. |
| Nine classifier IDs and positive-minus-negative hierarchy | **PASS** | The 36 collision-free groups, rule-local subtraction, Violation precedence, and existential/universal reductions are exact. |
| Current-writer route recognizer and MCVP demand | **REVISE** | Action/classifier routing is right, but row shapes are broader than every source writer and enabled MCVP permits zero rows. |
| Local rank/capacity/padding behavior | **PASS** | Rank above 180 fails closed, static shapes are fixed, and padded scatter IDs are dropped safely. Original raw count/fit provenance remains rejected above. |
| Scalar JAX structure | **PASS** | Static inspection finds fixed shapes, bounded loops, and scalar `lax.cond` dispatch with no callback or timed host loop. This is not compiler or runtime evidence. |
| Batch result compaction and scatter | **PASS** | Conditional on valid per-lane programs, lane order and padded-ID dropping are semantically exact. |
| Batch execution topology | **REVISE** | Pair work is chunked, but axis work still vmaps over the full batch, including every padded lane; validation also vmaps very large fixed-table scans. |
| Performance evidence | **REJECT** | No latency, compiler-memory, runtime-memory, makespan, throughput, or integrated measurement exists. |
| Benchmark readiness | **REVISE** | Kernel entry points exist, but there is no synchronized harness, workload matrix, memory protocol, or complete-component comparison. |
| Integration readiness | **REJECT** | The certificate is not an atomic current-writer proof and accepts forged semantic state. |

## 2. Review boundary and authorities

I read the root `AGENTS.md`, root `CONTEXT.md`, ADR-0024, canonical `AUDIT`
sections 6--12, and the relevant normative H-Group documents for clue focus,
Play/Delayed Play, 5/2/Critical Save, Good Touch, Save Principle, MCVP, Early
Game, Trash Before Chop, Prompt, and Finesse.

I also read the required current lemmas:

- `all-false-decision-quotient-lemma.md`;
- `license-rectangle-normal-form-lemma.md`; and
- `shared-ontic-base-lemma.md`.

The prior independent evidence reread was:

- `decision-source-collapse-review.md`;
- `integrated-classifier-rereview.md`;
- `final-streaming-classifier-review.md`; and
- `accepted-history-fit-certificate-review.md`.

The exact source-owner trace included projection/frame selection, plan
compilation, accepted-history interpretation, Source installation/graph/fixed
point, clue license writers, MCVP, play/discard response writers, action-license
compaction, activation/hierarchy/fold, and the imported dense mask, normalizer,
sparse pair backend, accepted-history, current-action, historical-certificate,
and selected-classifier prototypes. Authored tests were inspected as claims and
fixtures, not treated as independent proof.

## 3. Frozen artifacts and hashes

The candidate directory is untracked in the current worktree. No hash ledger for
this revised freeze is visible in its README, author notes, status, or the
required reviews. The earlier `final-streaming-classifier-review.md` hashes a
different revision. I therefore cannot match a current author-supplied ledger;
I independently recorded the following SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `README.md` | `5c17802cebb0dfa6e5f91a1b692da8e42457d00f655462043f74d829de4db999` |
| `author-review-notes.md` | `f8d219de72994e8a4b38f151a53f133c77e2e24a98f405ad48acbc546d832bfb` |
| `certificates.py` | `eb05019143a2eace8913b332611de7020fea542f52cab4ca4a9ec0f524c0ca67` |
| `streaming_classifier.py` | `1f389cc608efd59b8d086275e8d92b5aaf762dc81600ef6731b2f62530324bba` |
| `test_streaming_classifier.py` | `d06e06172ff5cebe4a2446cfbab7a6da83be7e6cd0bc7b3febf81d0a658b1cd1` |

Every candidate file is below the repository's 1,000-line final-file limit.
This review does not modify the frozen candidate or protected sources.

## 4. Blocking semantic findings

### 4.1 REJECT: `A_complete` is asserted, not certified

`CurrentWriterProvenance` exposes these public scalar inputs in
`certificates.py:100-106`:

```text
context_exact_fit
accepted_plan_fit
first_source_graph_fit
mistaken_fixed_point_fit
final_source_graph_fit
current_compile_fit
compaction_exact
```

`_source_preparation_certificate` merely conjoins them at
`certificates.py:383-396`. Coordinate equality proves that four caller-supplied
coordinate records have the same values. It does not prove that any Boolean was
computed by its named owner, that the Source mask is the fixed-point result, or
that selected compaction observed the untruncated input.

This is especially decisive for accepted history. The independent fit review
proved that raw `PreparedHistory.within_capacity` becomes false after the first
ordinary accepted Play or Discard because the masked clue branch writer returns
false when `clue.valid=false`. The required facts are instead:

```text
A_safe     = structural all-false/current-writer certificate on stored rows
A_complete = sources_fit
             AND every source-view/play-discard fit
             AND every ((NOT clue_active) OR raw_clue_fit)
```

`A_complete` cannot in general be reconstructed from a final table after an
atomic failed append writes no rows and discards its demand.

The frozen test producer demonstrates the mistake directly. At
`test_streaming_classifier.py:139-140`, both `accepted_plan_fit` and
`first_source_graph_fit` are populated with `history.within_capacity`. Its only
captured differentials are B0/B1 (`test_streaming_classifier.py:376-398`). The
trusted ordinary B3 prefix from the independent fit review is:

```text
accepted actions = [28, 6, 9]
action 6         = Play
raw history fit  = false
A_safe           = true
A_complete       = true
```

With the bundled producer, the frozen classifier returns
`valid_input=false` at this supported boundary. That is a false rejection, not
an overflow.

The converse can also be forged. Suppose an active writer demands rows, its
atomic append overflows, and the stored table is unchanged. A caller can supply
`accepted_plan_fit=true` or `current_compile_fit=true`; the certificate has no
demand artifact with which to contradict it. Likewise, if the raw selected row
count is 182 but compaction retains 181, a caller can set
`selected_raw_count=181` and `compaction_exact=true`; only the compact table is
available for comparison.

#### Patch-ready correction

1. Make the authoritative surface an atomic wrapper over boundary/request,
   accepted replay, and selected action. Do not expose caller-constructible fit
   booleans as semantic proof.
2. Use `integrated-dense-engine/accepted_history.py:115-169` and its
   `accepted_complete_fit`; do not use raw `history.within_capacity`.
3. Retain the stored-plan `A_safe` separately from `A_complete`.
4. Use `current_action.py:23-65` for activation-normalized current fit, and
   compute raw selected count, physical width, and compaction fit before the raw
   plan is discarded.
5. Model the composition on `selected_path.py:60-140`, which already owns the
   stages in one device call. Keep a low-level rectangle fold private if useful,
   but do not call a public NamedTuple a provenance certificate.

### 4.2 REJECT: Source preparation is self-consistent but not authentic

The raw-to-prepared content equation at `certificates.py:364-397` is correct:
given an authentic raw Source table and authentic final disabled mask, a valid
nonliteral Source survives exactly when its transition is before the root and
it is not disabled. Payload equality, chronology, availability, invalid-row
padding, and out-of-range selected Source rejection are all useful checks.

The inputs to that equation are not authenticated.

First, `_source_mapping_certificate` proves that every **existing** valid Source
is uniquely mapped and every non-null map names a valid Source. It never proves
that every accepted clue transition has a Source. An all-`-1` transition map
and a canonical zero-row Source table pass this function. The real source owner,
`history/source_graph.py:48-98`, derives the exact expected clue-transition mask
from accepted `REVEAL_COLOR`/`REVEAL_RANK` actions.

Missing a Source is semantically observable. `compile_source_graph` computes at
`source_graph.py:415-418`:

```text
active_source = past_clue AND NOT (source_in_range AND disabled[source])
```

Thus a prior clue with no in-range mapping is still compiled as active, but it
cannot be cut through the canonical Source row. The frozen certificate has no
accepted transition/action-kind axis with which to detect the omission.

Second, `disabled_sources` is supplied by the caller. The free
`mistaken_fixed_point_fit=true` bit does not prove that this is the fixed-point
output. Starting from an authentic case, set one valid Source's disabled bit,
set the prepared Source-valid bit false as the certificate expects, leave the
coordinate unchanged, and set all fit assertions true. The certificate accepts.
A Source-gated positive Play-response Violation can then disappear, changing
the selected answer. The authored Source-cut test at
`test_streaming_classifier.py:469-483` checks the evaluator under both masks;
it does not establish that either mask was produced by Mistaken resolution.

`source_graph_built_through` has the same issue: it is a supplied scalar checked
for equality to the root, not evidence about graph content or its producer.

#### Patch-ready correction

1. Derive Sources internally from accepted transition validity and action kind,
   or carry that exact transition mask and require
   `mapping[t] >= 0` iff `t < root` and transition `t` is an accepted clue.
2. Bind every Source row to that transition and require exact count equality,
   not only injectivity of rows that happen to exist.
3. Compute the Mistaken fixed point and final disabled mask in the same wrapper,
   or independently replay the proved roots plus fixed monotone Source graph.
   A Boolean labelled “fit” is not a mask proof.
4. Build the final Source graph/view from that mask in the same call before
   compiling current writers.

### 4.3 REJECT: the physical certificate authenticates a forgery against itself

`_context_certificate` reconstructs a packed relation exactly from
`context.identity_domains`, derives fixed singleton copy usage, and compares all
12,208 words. That catches corruption of a supplied base while holding its
domains fixed. It does not establish that the domains are the current request's
physical domains.

There are two independent holes:

1. `provenance.evidence_domains` and `evidence_card_valid` are public inputs;
   no prepared boundary is passed from which the certificate can recompute them.
   The nonzero generation/boundary coordinate is not a commitment to their
   contents.
2. Even relative to those supplied evidence domains,
   `certificates.py:426` requires only
   `context_domain subseteq evidence_domain`. It does not prove the exact
   supported-domain projection produced by matching.

A concrete counterexample needs one evidence-born card whose evidence mask is
`{R1,R2}`, with both identities copy-feasible. Forge its context domain to the
singleton `{R1}`, update the frontier, residual R1 count, and packed base from
that singleton, and copy the corresponding derived fields into provenance. All
current containment and bit-for-bit checks pass. A license requiring R2 is
existentially possible in the authentic relation and impossible in the forged
one, so final Follow/Violation can change.

This does not imply that an authentic solver's supported domains must literally
equal raw evidence domains. Exact matching can remove unsupported marginal
edges without changing the complete relation. The defect is that arbitrary
subsets are accepted without proving that exact support computation.

The shared-ONTIC lemma gives a simpler canonical seam: build the shared relation
directly from the birth-masked `E_B` domains and standard-copy residuals. Its
theorem is equality of complete correlated assignments, not permission to pick
any contained marginal domains.

#### Patch-ready correction

1. Pass the prepared boundary into the atomic wrapper and derive birth-masked
   `E_B` and `card_valid` inside it.
2. Prefer a canonical context whose domains are exactly `E_B`; derive the
   at-most-four frontier, residual counts, and base directly, as specified by
   `shared-ontic-base-lemma.md:175-201`.
3. If support-projected domains are retained, independently build the `E_B`
   base first, compute its exact per-axis support, and require the context to
   equal that derived projection. Mere containment is insufficient.
4. Remove caller-supplied evidence arrays from the authoritative public proof
   surface.

### 4.4 REVISE: writer routes recognize classifier families, not exact writers

The action/classifier partition at `certificates.py:523-571` matches the current
source census:

- clue actions: Focused Clue, Good Touch, Save Principle, optional MCVP;
- Play actions: Play, Prompt, Finesse responses plus Source-save Play
  Violations; and
- Discard actions: Early Game and Trash Before Chop.

The row-shape predicates are materially more permissive than those writers:

- any positive Focused-Clue row is accepted regardless of kind or direct/set
  shape, whereas `clues/licenses.py:36-111` emits one-card ordinary rows or
  exact guarded positive-Follow/negative-Violation set pairs;
- any positive Good-Touch row can carry a predicate set, although
  `clues/good_touch.py:397-408` always passes `set_id=-1`;
- a Save row may combine direct and set predicates, though its source writer
  emits an ordinary direct row or a guarded set row; and
- an enabled MCVP profile accepts `mcvp_count <= 1`.

For a concrete out-of-writer input, install a positive Good-Touch Follow with
one valid physical predicate set. The plan, physical-set, normalizer, and route
certificates accept it, but no current Good-Touch writer emits that shape. It
can make Follow world-dependent and change a universal result. The same issue
exists for several unpaired or mixed Focused/Save shapes.

`mcvp.py:43-61` emits exactly one positive scalar Follow **or** Violation when
`clue.valid & mcvp_enabled`; the frozen recognizer permits zero. Requiring one
unconditionally is also too broad unless clue activation is authenticated.
The exact rule is:

```text
mcvp_count == int(authenticated_clue_active AND mcvp_enabled)
```

The “all nine authentic writer route” test does not close this gap: at
`test_streaming_classifier.py:431-436` it replaces the plan with synthetic
`_install_rows` output.

#### Patch-ready correction

Encode each exact writer shape, including polarity/kind, direct-versus-set
exclusive shape, and required pairing where applicable. Better, retain a
compiler-owned fixed writer/demand tag and validate it against the row payload
inside the atomic wrapper. Derive MCVP cardinality from authenticated
`clue.valid`, not only the static option.

## 5. Semantic components that pass

### 5.1 Stored-plan all-false premise

The revised `historical_dense.plan_all_false_certificate` is materially stronger
than the version criticized by the accepted-fit review. It now checks all
counted prefixes, Boolean Branch domain size/mask, true-only Guard masks,
Source/Guard/Decision agreement, relationship parent slices, null selected
Decision/Guard/required-Source/Formula channels, and the sole positive
Source-sensitive Play-response Violation route.

For the explicitly narrow Follow/Violation theorem, omission of rich
relationship Output/Provenance integrity is acceptable only because those rows
are not feasibility or selected-license consumers. Prose should say “narrow
feasibility package,” not claim authentication of every rich output package.
This `A_safe` pass does not repair any `A_complete`, Source-inventory, or context
provenance failure above.

### 5.2 Decision, Guard, required Source, and Formula behavior

The old generic evaluator is gone. The normalizer requires every selected live
row to have null Decision, Guard, Formula, and required-Source fields and
canonical padding. `plan_all_false_certificate` supplies the current-writer
structural proof for the retained feasibility rows. `_canonical_empty_formulas`
requires count zero, no valid row, and canonical payload in every Formula slot.

Therefore a non-null selected Decision/Guard, a required-Source conjunction, a
live Formula, or stale Formula storage fails closed rather than returning the
old all-BRANCH-false wrong answer. **PASS.**

### 5.3 Nine-classifier fold algebra

`group_id = (kind * 2 + negative) * 9 + classifier` is collision-free over two
kinds, two polarities, and classifier IDs 0--8. Within each world the candidate
computes positive union minus negative union, applies Violation precedence per
classifier and globally, and retains the correct witnesses for:

- physical satisfiability;
- universal per-rule Violation;
- universal final Follow;
- existential final Violation; and
- universal final Violation.

Empty physical relations produce every semantic fact false. Scalar, tiled axis,
and pair paths implement the same reductions. No algebraic counterexample was
found. **PASS, conditional on authentic inputs.**

### 5.4 Physical predicates, capacity, and padding

For authentic domains, expected-true direct conjunctions and signed-DNF sets are
normalized into at most five exact rectangles per license. Atom/card/mask/
polarity/count/reference padding is checked. A selected Source must be exactly
`-1` or in range. Rank 181 nonconstant rectangles are computed only into an
invalid program and the public outer condition returns the all-false unsupported
record. There is no silent semantic truncation in that path.

Batch padded IDs use out-of-range target `batch_size` with `mode="drop"`; a
padded lane cannot overwrite lane zero. These local properties **PASS**. They do
not authenticate pre-compaction raw rank or count.

## 6. JAX scalar and batch review

### 6.1 Scalar structure: PASS by inspection only

The scalar callable uses fixed array geometry, bounded `fori_loop`/`while_loop`
work, and scalar `lax.cond` dispatch. Static-shape validation occurs while
tracing; there is no host callback, data-dependent output shape, timed Python
loop, or generic Formula branch. This is a static transformability pass, not a
claim about successful lowering, branch code retention, compile memory, or
latency; those checks were expressly prohibited in this rereview.

The axis kernel's smaller-side union and four-axis intersection are exact. The
pair kernel uses an int32-preferred 0/1 join over at most 180 rectangle rows, so
its arithmetic cannot overflow at the declared rank.

### 6.2 Batch semantic scatter: PASS, execution compaction: REVISE

The revised batch entry avoids vmapping the backend-polymorphic scalar callable.
Its scalar `any(axis)` and `any(pair)` conditions logically guard homogeneous
branches, and pair processing uses a static-shape device loop. Original lane
order is restored correctly.

Axis bucketing is not computationally compact. At
`streaming_classifier.py:480-486`:

```text
lane_ids = nonzero(axis_lane, size=batch_size)
live     = arange(batch_size) < axis_count
values   = vmap(_axis_stream_fold)(... batch_size gathered lanes ..., live)
```

`live` affects the returned validity; it does not prevent `_axis_stream_fold`
from executing. One live axis lane in a 1,024-lane batch therefore runs 1,024
axis folds, repeatedly gathering lane zero for padding. Axis temporary storage
and work also remain proportional to full batch width.

Patch axis bucketing to mirror the pair path: use a measured fixed axis chunk
width and a `lax.while_loop` over `ceil(axis_count/chunk)`, with out-of-range
scatter for only the final chunk's padding. A static maximum bucket capacity is
another option if it is proved against the training batch contract.

The pair path is genuinely bounded by `_PAIR_CHUNK_SIZE=2`, but the final odd
chunk still executes two pair folds because `live=false` does not suppress the
second vmapped kernel. A single pair join materializes a logical
`36 * 625 * 625` int32 result, about 56.25 MB; chunk two is therefore about
112.5 MB for that join alone, before left/right membership arrays, packing,
matmul workspace, inputs, and compiler scheduling. Chunk two and the dispatch
threshold 320 are unmeasured hypotheses.

### 6.3 Batch validation is a separate memory and work risk

`classify_streaming_batch` vmaps `_prepare_current_program` over every lane.
That includes base reconstruction and `plan_all_false_certificate`, not merely
the 181-row classifier fold. The five-player fixed plan has capacities including
77,098 Identity Restrictions, 1,825 Cardinalities, 288 Connections, 1,152
Prerequisites, 576 Witnesses, and 576 Obligations. The structural certificate
constructs relationship ownership comparisons such as Connection x
Prerequisite and Obligation x Witness, then batching maps those fixed scans over
the full game width.

This is JAX-compatible static work, but it is not shown to be affordable. The
input plan itself retains most full-capacity relations after selected-license
compaction. Hoist one-time certificates to the atomic producer where safe,
compact an authenticated proof IR, or redesign the certificate representation;
then measure the complete validation plus fold. Do not benchmark only the axis
or pair kernel and call that component latency.

The optimized executable may retain inactive branches as runtime conditionals,
but only HLO/compiler inspection can establish that and was not permitted here.

## 7. Performance evidence and benchmark gate

The README correctly states that no current latency or memory claim exists. The
reported 491-second whole pytest process is authored correctness execution, not
a benchmark, and it supplies neither peak RSS nor executable/device memory.

**Performance evidence: REJECT. Benchmark readiness: REVISE.** There is no
benchmark harness or result artifact in the frozen directory. Before a
performance verdict, add a synchronized harness that records:

1. lowering/compile time, first synchronized call, and warmed p50/p95/p99/max;
2. compiler-reported executable/temporary memory where available, process RSS,
   and device peak memory;
3. complete certificate-plus-normalization-plus-fold time, not only a kernel;
4. scalar, rank-1 axis, threshold-neighbor, Source-on/off, empty-base, and the
   rank-180 four-balanced-axis envelope;
5. forced axis versus pair for identical inputs and a pair chunk-width sweep
   including width one;
6. mixed batches with 1/B axis occupancy, 1/B pair occupancy, all-axis,
   all-pair, invalid lanes, and representative simultaneous-game widths;
7. makespan and throughput with every result synchronized; and
8. comparison against the protected-compatible dense candidate and, after
   integration, the complete selected-action path and training/profiler
   boundary.

Every result must record platform, JAX/JAXLIB/backend/device, compilation cache
state, batch width, rank/scan-cost distribution, and exact frozen hashes.

## 8. Integration disposition

The prior revision's generic Decision/Guard/Formula error is closed, out-of-
range Sources now fail closed, stale Formula storage is rejected, scalar and
pair/axis APIs are separated, and padded scatter collision is fixed. Those are
real improvements.

The current freeze cannot be integrated because its authority boundary remains
caller-asserted. The minimum promotion sequence is:

1. replace public provenance construction with one atomic boundary-to-result
   wrapper;
2. use activation-normalized accepted/current `A_complete` and separately
   retained `A_safe`;
3. derive exact accepted clue Sources, final fixed-point cut, final Source view,
   raw selected count, and compaction fit inside that wrapper;
4. derive the canonical shared physical base from current boundary evidence or
   independently prove the exact support projection;
5. tighten every current-writer route and MCVP demand;
6. add independent adversarial and reachable-history differentials, including
   B3 `[28,6,9]`, missing Source, forged disabled cut, strict-domain subset,
   out-of-writer Good-Touch set, enabled-MCVP deletion, and raw-rank overflow;
7. make axis execution truly compact and choose pair/threshold/chunk policy from
   synchronized memory and latency evidence; and
8. obtain an end-to-end integration rereview after the atomic API exists.

Until those gates close, the final decisions are:

```text
semantic evaluator algebra       PASS (conditional)
current-writer certificate       REJECT
JAX scalar structure             PASS (static only)
batch semantic scatter           PASS (conditional)
batch execution/performance      REVISE
performance evidence             REJECT
benchmark readiness              REVISE
integration readiness            REJECT
```
