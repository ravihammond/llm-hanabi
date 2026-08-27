# Independent review: final selected-action streaming classifier

Date: 2026-08-26

Reviewer: `/root/final_streaming_review`, independent of the candidate author

Status: frozen-source, proof, and compiler review. The candidate and protected
HSM sources were read only. No candidate test or latency benchmark was run by
this reviewer.

## 1. Executive verdict

The frozen candidate is **not ready for semantic promotion or finalist
integration**.

Its narrow, current-writer fast-kernel algebra is sound when it receives an
authentic capacity-fit compact plan and the exact same-request ONTIC physical
base. The scalar, tiled-axis, and pair backends then compute the same
positive-minus-negative classifier masks and selected-world quantifiers as the
protected fold.

The public executable does not establish those premises. More decisively, its
purported generic fallback is not exact: it evaluates one all-BRANCH-false
Solver State, whereas protected selected evaluation enumerates every relevant
Decision assignment. It can therefore return `valid_input=true` and miss a
Decision- or Guard-gated existential Violation. Current source emits no live
Predicate Formula and every current Action License has null Decision and Guard,
so formula-bearing or otherwise non-fast inputs should fail closed unless a
separately exact, hard-bounded fallback is implemented.

The existing `vmap` API is also unsuitable as the parallel current-writer path.
Official JAX semantics convert batched `cond` to `select`; optimized HLO for a
homogeneous width-two fast fixture contains zero conditionals and carries every
axis, pair, and generic-formula branch with a leading batch axis. Compiler
temporary memory doubles from 88,657,568 bytes at scalar width to 177,333,216
bytes at width two. The `lax.map` API retains scalar control and bounds peak
branch memory, but it is an elementwise map, not evidence of parallel game
execution.

| Review axis | Verdict | Reason |
| --- | --- | --- |
| Current-writer fast algebra | **PASS, conditional** | Rectangle normalization, polarity, hierarchy, Sources, and quantifiers agree pointwise with protected source when the imported plan/context proofs are authentic. |
| All nine classifier IDs and static MCVP | **PASS by source composition, conditional** | The collision-free 36-group key retains every classifier; current MCVP is one scalar positive Follow or Violation row. Coverage is incomplete. |
| Exact physical/copy relation | **PASS only for a trusted builder output** | The imported base builder is exact; the public context certificate cannot authenticate its supplied `base_words`. |
| Current selected rank bound | **PASS, capacity-fit current writer only** | The independently reviewed nonconstant rank is at most 180 and overflow invalidates rather than truncates the answer. |
| Generic Formula/Source pointwise evaluator | **PASS at one fixed complete physical world and fixed Solver State** | Signed DNF, Boolean formulas, expected polarity, and Source leaves are pointwise correct. |
| Generic selected-action semantics | **REJECT** | It omits Decision DFS and can miss results from non-false Decision leaves. |
| Public fail-closed certificate | **REJECT** | Context ownership/base integrity, ONTIC observer, fast Source range, Source-preparation provenance, and the all-false quotient certificate are missing. |
| Scalar JAX transformability | **PASS, memory-qualified** | Static shapes and device control compile; the general executable reserves an 84.55 MiB temporary allocation and contains all backend branches. |
| `vmap` parallel API | **REJECT as frozen** | Batched conditionals become selects and all heavy branches receive the game axis; width-two temporary memory is 169.12 MiB. |
| `lax.map` API | **PASS for bounded elementwise control only** | It can bound branch peak memory, but supplies no demonstrated simultaneous-game parallelism. |
| Benchmark/qualification | **REJECT: absent** | There is no candidate latency harness, raw sample file, end-to-end timing, batch scaling, or memory run. |

This candidate is not a `FINALIST` or `QUALIFYING` result and supports no
sub-second claim.

## 2. Frozen snapshot and method

### 2.1 Candidate hashes

The hashes supplied by the coordinator were independently reproduced before
and after compiler inspection:

| File | SHA-256 |
| --- | --- |
| `README.md` | `bb79272ca753e044a9f6caedff5883399f1e408119b0b57e52b991f931eaa652` |
| `author-review-notes.md` | `88679c77b4b20c8b3dc037b54bcb7bddf53d4c2b1c00df3ec6e625c32372b82d` |
| `streaming_classifier.py` | `3069e6a27c749e1a9bb2e9964149b552e09f03a1db71332df791d3ff86bc4026` |
| `test_streaming_classifier.py` | `90af9593bb665839751bfff9f1dd404994cb80f102413bede577ad104a861ec2` |

The directly imported prototype dependencies were also frozen for this review:

| File | SHA-256 |
| --- | --- |
| `integrated-dense-engine/normalizer.py` | `b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340` |
| `dense-physical-mask/dense_mask.py` | `180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476` |
| `sparse-rectangle-backend/backend.py` | `e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995` |

### 2.2 Authorities reread

`AUDIT` means `docs/reference/hsm-runtime-complexity-audit.md`. Decisive
anchors were:

- `AUDIT` §§4.1--4.2 for the observable selected-action sequence and fold;
- §§5.1--5.4 for fixed-shape versus scalar-work reasoning;
- §§7.6--7.8 for compaction, Decision DFS, Semantic Cells, physical witnesses,
  activation, hierarchy, and folding;
- §§8.7--8.9 for exact-solve work;
- §10 for `H=72`, `C=50`, `I=25`, `L_s=181`, Formula capacity 400, and table
  geometry; and
- §12 for `vmap`/`scan`/`pmap` interpretation and the distinction between lane
  latency, batch makespan, and throughput.

Protected source anchors were:

- `solver/solve.py:452-497,567-749`;
- `solver/decisions.py:55-286,390-652`;
- `solver/semantic_cells.py:320-660`;
- `solver/activation.py:421-507`;
- `solver/predicates.py:28-370`;
- `solver/hierarchy.py:22-41` and `solver/fold.py:42-91`;
- `solver/state.py:41-110`;
- `solver/plan_compilation.py:35-46,76-101`;
- all three Action License routes in `rules/clues/license_storage.py:11-101`,
  `solver/action_licenses.py:11-190`, and
  `rules/play_discard/plan.py:22-176,179-284`;
- `rules/clues/mcvp.py:16-62`; and
- `projections/selected.py:49-96,125-149`.

The review also recomposed the independent proofs in:

- `evidence/reviews/rectangle-rank-source-audit.md`;
- `evidence/current/all-false-decision-quotient-lemma.md`;
- `evidence/current/shared-ontic-base-lemma.md`;
- `evidence/current/license-rectangle-normal-form-lemma.md`; and
- `evidence/reviews/integrated-classifier-rereview.md`.

### 2.3 Execution boundary

No pytest command or latency sample was run. With an exclusive serialized JAX
window approved by the coordinator, this reviewer built one captured B0 input,
lowered and compiled the frozen scalar public callable and its homogeneous
width-two `vmap` callable, queried `memory_analysis()`, and inspected optimized
HLO shape/control tokens. Inputs were not timed. The backend was JAX/jaxlib
0.4.33 TFRT CPU on the declared Apple M3 host.

The candidate README reports `8 passed` and a 5,514,723,328-byte peak for the
whole multi-compilation pytest process. That is author execution evidence, not
an independently repeated result and not executable or warmed-runtime memory.

## 3. Observable algebra

Fix one authentic prepared root, final disabled-Source set, and exact feasible
physical-world relation `X`. For kind `k`, polarity `p`, classifier `c`, and
world `x`, protected activation is:

```text
G[k,p,c](x) = OR(active selected rows keyed by k,p,c at x)
R[k,c](x)   = G[k,positive,c](x) AND NOT G[k,negative,c](x)
RV[c](x)    = R[Violation,c](x)
RF[c](x)    = R[Follow,c](x) AND NOT RV[c](x)
V(x)        = OR_c RV[c](x)
F(x)        = (OR_c RF[c](x)) AND NOT V(x)
```

The protected selected fold returns:

```text
satisfiable               = X is nonempty
universal_rule_V[c]       = satisfiable AND FOR_ALL x in X: RV[c](x)
final_follow              = satisfiable AND FOR_ALL x in X: F(x)
final_violation           = EXISTS x in X: V(x)
universal_final_violation = satisfiable AND FOR_ALL x in X: V(x)
```

`streaming_classifier.py:388-427,525-546` implements those equations exactly.
It uses outside-counterexample bits for universals, an inside witness for
existential Violation, and an explicit satisfiable conjunct to prevent vacuous
truth on an empty base. This portion is a source proof, not merely agreement on
the two captured final Booleans.

Positive and negative rows remain distinct through the collision-free key

```text
(kind * 2 + negative) * 9 + classifier
```

at `streaming_classifier.py:321-374`. Retraction happens only after unioning
all rows in the same group. Rule-local Violation suppresses the matching
Follow, and any classifier Violation suppresses every final Follow. This agrees
with protected `activation.py:492-507` and `hierarchy.py:22-41`.

## 4. Current-writer fast lane

### 4.1 Complete classifier census

The implementation is classifier-agnostic after row compilation. The complete
current source census maps into it as follows:

| ID | Classifier | Current selected shape | Frozen handling |
| ---: | --- | --- | --- |
| 0 | Focused Clue | current clue predicates reduce to scalars; current guarded set is absent | scalar positive Follow/Violation groups; negative polarity is still representable |
| 1 | Play Response | resolved scalar row plus positive Source-gated Save rectangles on a Play | scalar plus exact direct/DNF rectangles and Source gate |
| 2 | Prompt Response | scalar Follow only | scalar group |
| 3 | Finesse Response | scalar Follow only | scalar group |
| 4 | Good Touch | current giver-visible direct predicates are scalar | scalar Follow/Violation groups |
| 5 | Save Principle | current giver-visible predicate is scalar | scalar Follow group |
| 6 | MCVP | when statically enabled, exactly one positive scalar Follow or Violation row | explicit classifier-six scalar group |
| 7 | Early Game | scalar discard Follow or Violation | scalar group |
| 8 | Trash Before Chop | scalar discard Follow or Violation | scalar group |

**SOURCE FACT.** Current Predicate Formula storage has no writer. All current
selected Action Licenses have null Decision and Guard. Clue rows have null
Source, required Sources, and Formula; resolved Play/Discard rows are positive
scalars; Source Save-response rows are positive `PLAY_RESPONSE` Violations and
copy null Decision/Guard/Formula fields from current writers. These are
snapshot facts, not schema invariants.

**SOURCE FACT.** Static MCVP does not require special reducer logic.
`mcvp.py:43-58` emits mutually exclusive scalar rows under classifier 6. The
candidate preserves either row without changing topology. Upstream integration
still needs two precompiled full static request profiles and a differential of
the same action with MCVP false and true; this component test covers only the
enabled row.

### 4.2 Rectangle normalization

Conditional on an authentic four-card frontier, the imported reviewed
normalizer turns each current row into an exact union of at most five boxes.
Direct MATCH predicates intersect unary axis masks. A signed DNF clause
intersects MATCH masks and low-25-bit EXCLUDE complements; OR across clauses is
represented by multiple boxes. Fixed singleton-card atoms reduce to true or
false constants. Exact copy correlation is not factorized: every resulting
condition is later intersected with the shared base relation.

Full-universe boxes may be collapsed into one scalar group bit. False fixed
clauses emit no box. Retaining redundant nonconstant clauses beside a scalar
true clause does not change semantics.

### 4.3 Tiled axis stream

For one axis mask, `_axis_allowed_tile` ORs allowed identity bitsets when the
allowed side is smaller, or removes excluded identities from the full tile when
the complement is smaller. Intersecting four such unions is exactly one box.
OR-scattering by the validated group ID preserves within-group existential
reduction.

The candidate consumes 128 packed words at a time and retains only compact
fold witnesses. With `R` live rectangles, `W=12,208`, and

```text
scan_cost = SUM_{r,a} min(popcount(mask[r,a]), 25-popcount(mask[r,a])),
```

its explicit axis work is

```text
Theta((R + scan_cost) * W)
```

up to the fixed tile width and four-axis constant. `R<=180` and
`scan_cost<=180*4*12=8,640`, so this component has a fixed hard envelope and no
history-length loop.

### 4.4 Exact pair branch

For `scan_cost>320`, `dense_mask.compile_rectangle_groups_matmul` forms left
and right 25-by-25 memberships and performs an integer pair join for every one
of 36 groups. A positive integer is exactly membership in at least one box;
packing preserves the same group union. Accumulation uses `int32`, so rank 180
cannot overflow.

Its work envelope is

```text
Theta(36 * R * 625^2), R<=180.
```

The joined `s32[36,625,625]` value is 56,250,000 logical bytes. It is fixed and
exact, but not a streaming-memory path. The threshold 320 is an unbenchmarked
hypothesis and cannot be retained as a performance decision without synchronized
backend comparison.

### 4.5 Rank 180 premise

The independent source audit proves the following capacity-fit five-player
cases:

- current clue and discard have zero nonconstant rectangles;
- a current Play by the outer observer has at least one resolved scalar base
  contribution, so the selected `L_s=181` raw-row bound leaves at most 180
  Source rectangles; and
- when actor differs from the outer observer, at most 72 Sources each
  contribute rank two, yielding at most 144.

The candidate counts normalized active nonconstant boxes and requires
`count<=180`. It does not publish a truncated semantic result on overflow.
This is exact as a specialization guard, but it is not an exact fallback for a
capacity-failing protected state.

### 4.6 Source gates

Conditional on canonical Source metadata, the intended logic is correct:

```text
literal OR (
    transition >= 0
    AND transition < root_boundary
    AND NOT disabled[source]
)
AND source.valid
AND available_from_boundary <= frame_boundary.
```

Literal Sources are immune to disabling, nonliteral Sources are chronological,
and availability is frame-local. Direct license Sources and conjunctive
required Sources use the same active vector. This agrees with protected
`_prepare_action_plan` followed by `source_is_active`.

The public certificate defects in §6 mean that this algebraic PASS does not
authenticate the supplied Source stage.

## 5. Generic lane semantic rejection

### 5.1 What is correct

At one fixed complete physical assignment and one fixed Solver State, the
generic tile evaluator is exact:

- direct predicates are MATCH conjunctions;
- Physical Predicate Sets are signed OR-of-AND DNF;
- expected-false set references use the exact complement;
- `PHYSICAL_SET`, `SOURCE_ACTIVE`, `NOT`, `AND`, and `OR` Formula nodes are
  evaluated topologically;
- expected-false Formulas use the exact complement;
- required Sources are conjunctive; and
- polarity, hierarchy, and cross-world quantifiers reuse the proved fold.

Because each set bit denotes one complete assignment, possible and proven
physical truth coincide pointwise. The Boolean Formula evaluation therefore
matches protected possible/proven truth after exact Semantic Cell refinement.

### 5.2 Decisive counterexample: omitted Decision leaves

`_all_false_state` at `streaming_classifier.py:210-225` forces every valid
`DecisionKind.BRANCH` domain to bit zero. `_license_gates` then enables a
license Decision only when that one state has domain exactly bit one and a
Guard only when that one state reports `TRUE`.

Protected `classify_action_plan` does something materially different. It finds
all relevant Decisions, enumerates every consistent value, traverses verified
Semantic Cells for every leaf, and folds Violation existentially across those
leaves (`AUDIT` §§7.6--7.8; `solve.py:567-749`).

A minimal schema-level counterexample is:

1. a valid BRANCH Decision with domain `0b11`;
2. no feasibility row or Guard constraining that branch;
3. a satisfiable exact physical base;
4. one selected positive scalar Violation license whose `decision_id` is that
   branch and whose remaining gates are null; and
5. canonical empty Predicate Formula and Physical Predicate Set tables.

The fast certificate rejects the non-null Decision, so the frozen code selects
the generic lane. Its false state makes the row inactive and returns
`final_violation=false` with `valid_input=true`. Protected Decision DFS visits
the true leaf, activates the row because its domain is `0b10`, and returns
existential `final_violation=true`.

The equivalent counterexample uses a true-only Guard on the branch and a
Guard-gated positive Violation row. A false-allowed feasibility Guard, a
negative Guarded row, or a positive-minimum Meaning Constraint also violates
the unvalidated all-false quotient.

This is a semantic mismatch, not missing test evidence. The generic lane is
**REJECTED** as frozen.

### 5.3 Required disposition

No formula-bearing input is produced by the current source snapshot. The
current-writer specialization should require canonical zero Formula count and
zero Formula-valid prefix. Any non-null license Decision or Guard must also
make that specialization false.

For all other inputs, choose exactly one of:

1. return `valid_input=false` and no semantic answer, while the integrated
   caller invokes a separately proved hard-bounded exact fallback; or
2. implement the complete protected Decision/Semantic Cell semantics with a
   demonstrated sub-second hard envelope.

Do not retain the current generic lane as an apparent exact fallback. Its
pointwise Formula evaluator may be reused inside a future exact algorithm, but
cannot replace the missing Decision quantifier.

## 6. Public certificate blockers

### 6.1 Context frame and ownership are unauthenticated

`DensePhysicalContext` carries `frame_id`, but `_context_certificate` never
requires `context.frame_id == frame_id`. The public entry point also never
requires the selected frame to be `KnowledgeFrameKind.ONTIC`, never checks its
observer against the request perspective, and receives no generation/evidence
boundary/outer-observer key.

An authentic context from another frame, observer, root, or request can
therefore be paired with selected rows at this frame whenever its superficial
card geometry passes.

**Patch-ready correction.** At minimum require scalar shape/dtype and equality
for `context.frame_id`, valid Frame kind ONTIC, frame boundary equal selected
root, and frame observer equal the authenticated outer observer. For reusable
state, carry and compare collision-free fields for generation, evidence
boundary, target boundary, perspective player, and topology. Do not use an
unchecked hash.

### 6.2 The packed base is not authenticated

The certificate checks shape, low tail bits, nonemptiness agreement, frontier
geometry, and singleton complement. It never proves that `base_words` was
built from those domains and the exact residual deck-copy counts.

Take an otherwise accepted context and set any in-range assignment bit whose
axis identity is outside a frontier domain or whose duplicate count exceeds
the residual deck capacity. The last-word and nonempty checks still pass, but
the extra world can change universal Follow or existential Violation.

**Patch-ready correction.** Keep the `with_context` entry private inside one
compiled function that constructs and consumes the base from the same
authenticated frame, or carry residual counts and compare `base_words`
bit-for-bit with a rebuilt exact base. If a retained base is used, its invalidation
key must include every field that determines the relation: generation,
boundary, observer, ONTIC frame, complete evidence domains/card-valid mask, and
copy maxima.

### 6.3 Fast Source-reference range is not fail closed

`_license_gates` computes `source_in_range`, and an out-of-range Source makes
that row inactive, but the range result is not included in
`gates.valid_input`. The generic license certificate later checks ranges; the
fast path does not. The imported normalizer only requires `source_id>=-1`.

Thus a fast-fragment row with `source_id == source_capacity` can be silently
ignored while `valid_input=true`, contrary to the README's claimed canonical
reference certificate.

**Patch-ready correction.** Require every active row Source to be exactly `-1`
or in range. Validate the canonical Source prefix/count and every Source field
used for chronology and availability before specialization.

### 6.4 Source-preparation provenance is missing

The candidate recomputes chronology and disabling, but cannot tell whether its
input plan's Source-valid vector was already destructively prepared for a
different root. It also cannot authenticate `disabled_sources` as the final
fixed-point result for this plan/generation.

**Patch-ready correction.** Consume raw canonical Source metadata plus the
authenticated final mask, or carry a structured Source-stage certificate
including generation, root, graph-built-through boundary, source-by-transition
mapping, and fixed-point capacity/status. Cross-root reuse must invalidate.

### 6.5 All-false quotient scope is not executable

Even the fast row reducer depends on the physical base being the exact
all-false projection. The frozen component does not validate the independently
reviewed `A_fit` premises:

- canonical Decision/Guard prefixes and nonempty-domain behavior;
- every Guard is true-only on a valid BRANCH;
- every relationship/feasibility consumer is inactive at all-false or
  Decision-independent;
- accepted relationship packages are atomic and retain their non-null Guard;
- no formula/Meaning Constraint/new writer defeats downward closure; and
- every selected license has null Decision and Guard.

Passing an arbitrary `context.valid_input=true` and `capacity_fit=true` is not
an executable proof of these facts.

### 6.6 Capacity proof is an unauthenticated scalar

The false-fit test proves only that a false scalar suppresses output. It does
not prove that a true scalar came from accepted-history fit, fixed-point fit,
current compiler fit, exact selected raw-row count, direct width, and compaction
fit for the same request.

Protected current `classify_action_plan` also discards its own selected
compaction capacity Boolean (`AUDIT` §7.6; `solve.py:734-749`). Therefore
returning no semantic answer on a capacity failure is a safe specialization
failure, not byte-for-byte parity with protected stored-prefix behavior. A
qualifying integrated replacement must either explicitly limit its supported
contract to proved capacity-fit reachable turns or supply an exact bounded
fallback for the documented partial/truncated cases.

### 6.7 Canonical Formula zero is incomplete on the fast path

The fast predicate checks `predicate_formulas.count==0` but not that the valid
axis is the canonical empty prefix. A stale valid Formula row can be ignored.
Current writers produce canonical empty storage, so this is a fail-closed
certificate defect rather than a reachable-source counterexample.

### 6.8 Static scalar input geometry is incomplete

`_check_shapes` validates major arrays but not scalar shape/dtype for
`context.valid_input`, `context.satisfiable`, `context.frame_id`, `frame_id`,
`selected_action_id`, or `capacity_fit`, and it does not validate the complete
Decision/Guard/Frame/Source table geometry used by the gates. The final
integrated boundary should reject incompatible static schemas at trace time and
malformed values on device.

## 7. Narrow fail-closed current-writer certificate

The following is the minimum coherent specialization boundary. It may be
computed by an integrated validator, but every field must be tied to the same
request rather than supplied as unrelated Boolean overrides.

```text
SUPPORTED_FAST(plan, request, context, final_disabled, proof):
    require five-player topology, live hand width 4
    require request generation/evidence/target/observer key is canonical
    require selected frame == context.frame_id
    require frame.valid
    require frame.kind == ONTIC
    require frame.boundary == request.target_boundary
    require frame.observer == request.perspective_player

    require proof.accepted_plan_fit
    require proof.guarded_relationship_packages_atomic
    require proof.first_source_graph_fit
    require proof.mistaken_fixed_point_fit
    require proof.final_source_graph_fit
    require proof.current_compile_fit
    require proof.selected_raw_count <= 181
    require proof.direct_predicate_width <= 4
    require proof.compaction_exact

    validate all-false quotient writer/consumer census on stored plan
    require every valid Decision domain is canonical
    require every Guard is valid-BRANCH, true-only
    require every feasibility consumer is all-false inactive or base-only
    require no positive-minimum Meaning Constraint or unknown writer

    require Formula count == 0 and Formula.valid is all false
    require compact licenses are one canonical prefix
    require every live row owns selected root/action
    require classifier in [0,8], kind in {Follow,Violation}
    require decision_id == guard_id == formula_id == -1
    require required_source_count == 0 and canonical padding
    require source_id == -1 or source_id is in range
    require direct count in [0,4], low-25-bit masks, valid cards, padding
    require set count in [0,1], expected true, valid canonical set reference
    require every referenced clause/atom count, card, mask, polarity canonical
    validate the three current Action-License writer routes or reject unknown row

    validate Source prefix/count, transition, availability, literal fields
    validate final_disabled belongs to this fixed point and graph coordinate
    validate context request key and exact base construction/invalidation key
    require context.satisfiable == any(context.base_words)
    require canonical packed tail and exact four-card frontier/singleton complement

    normalize enabled rows without truncation
    require nonconstant rectangle count <= 180
```

On this certificate, the formula branch is unreachable by construction. A
current-writer fast executable should not stage it.

## 8. JAX and memory review

### 8.1 Static transformability

The scalar timed body uses fixed-shape JAX arrays, `fori_loop`, `while_loop`,
`cond`, gathers/scatters, integer bitsets, reductions, and one integer dot. It
has no per-turn Python loop, host callback, data-dependent shape, or value-based
recompilation. Fixed topology and batch widths can be precompiled.

The public executable still traces every conditional branch. Scalar `cond`
normally executes one branch, subject to compiler rewrites, but its executable
contains the branch programs and reserves a substantial temporary envelope.

### 8.2 Compiler evidence

The approved compiler inspection produced:

| Frozen callable | Arguments | Output | Temporary | Generated code |
| --- | ---: | ---: | ---: | ---: |
| scalar B0 fixture | 3,199,159 B | 95 B | 88,657,568 B (84.55 MiB) | 5,158,832 B |
| homogeneous `vmap`, width 2 | 6,398,318 B | 118 B | 177,333,216 B (169.12 MiB) | 238,152 B |

These are XLA compiler buffer reports, not measured process RSS, device peak,
or latency.

The scalar optimized HLO has three `conditional` operations and contains:

```text
s32[36,180,625]
s32[36,625,625]
pred/u32[36,12208]
pred/u32[36,12208,32]
u32[36,128]
u32[400,128]
```

The first two are pair-join operands/result; the full 12,208-word group values
and 32-bit packing expansion remain in that branch; the 128-word group is the
axis tile; and the 400-by-128 carry is Formula truth.

The width-two optimized HLO has **zero** conditionals and 234 selects. Every
heavy shape above appears with a leading game axis, including
`s32[2,36,625,625]`, `pred/u32[2,36,12208,32]`,
`u32[2,36,128]`, and `u32[2,400,128]`. Temporary memory is exactly twice the
scalar report.

This agrees with the official
[JAX `lax.cond` documentation](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html):
under `vmap`, `cond` is converted to `select`. The official
[`lax.map` documentation](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html)
describes elementwise mapping as the reduced-memory alternative and reserves
parallel chunking for an explicit `batch_size`/`vmap` composition.

### 8.3 Consequence for batching

`classify_streaming_batch` is not merely divergent across heterogeneous lanes.
Even the homogeneous two-fast-lane fixture stages the generic Formula and pair
programs for both lanes. With runtime-valued plans, the compiler cannot value-
specialize the current-writer certificate. The frozen API therefore defeats
the intended fast seam and linearly replicates its largest buffers.

`classify_streaming_batch_map` avoids that batched-conditional rewrite because
the inner predicate is scalar. Without a batch size it applies the body
elementwise and may reuse scalar branch memory. That is useful as a safety
fallback, but it is not evidence of parallel execution across simultaneous
games and may make batch makespan approximately additive. Measurement is
required.

### 8.4 Patch-ready device bucket/compaction design

Use one top-level batch program, not `vmap` of the polymorphic public scalar:

```text
COMPILE_BATCH_FAST(plans, contexts, coordinates, proofs):
    validate SUPPORTED_FAST independently for every lane
    normalize and compile each lane's scalar groups + <=180 descriptors

    scalar_lane = valid AND rectangle_count == 0
    axis_lane   = valid AND rectangle_count > 0 AND scan_cost <= threshold
    pair_lane   = valid AND rectangle_count > 0 AND scan_cost > threshold

    produce scalar-lane folds directly

    axis_count, axis_ids = fixed_size_compact(axis_lane, batch_width)
    if ANY(axis_lane):                    # one non-batched scalar cond
        gather the live axis prefix
        run an AXIS-ONLY kernel with vmap over homogeneous compact lanes
        mask padded compact rows and scatter results by axis_ids

    pair_count, pair_ids = fixed_size_compact(pair_lane, batch_width)
    if ANY(pair_lane):                    # one non-batched scalar cond
        gather pair lanes
        process fixed static chunks of P lanes with scan/fori_loop
        within each chunk vmap only the PAIR-ONLY kernel
        mask padding and scatter results by pair_ids

    unsupported lanes return valid_input=false and invoke the separate exact
    fallback outside this current-writer executable
```

Critical properties:

1. `ANY(axis_lane)` and `ANY(pair_lane)` are scalar predicates outside `vmap`,
   so inactive backend programs can remain actual conditionals.
2. Compaction is collision-free: fixed-size `nonzero`, dynamic count, lane-ID
   gather, padded validity, and scatter back to the original lane axis.
3. Axis lanes run in parallel through a kernel containing no pair or formula
   branch. Optional rank/scan-cost sub-buckets can reduce masked-while-loop
   divergence without changing results.
4. Pair lanes use a declared small static chunk `P`; peak join memory scales
   with `P`, not the full game batch. `P` must be chosen by synchronized
   makespan/throughput/memory evidence.
5. Formula count is certified zero for the current writer, so no Formula
   program exists in this executable. A future general exact solver is a
   separate static profile.
6. Batch widths and pair chunk profiles are compiled before gameplay. No host
   bucketing, callback, Python timed loop, or data-dependent recompilation is
   needed.

This design supplies genuine parallel work for homogeneous axis lanes and
bounded parallel chunks for pair lanes. It should retain an elementwise
`lax.map` profile only as a bounded-memory comparison/control.

## 9. Test-evidence review

The frozen test file has eight test functions/parameter cases as reported by
the author. Its useful coverage is:

- protected final Follow/Violation differentials at captured B0 and B3;
- one enabled MCVP row;
- a synthetic positive/negative hierarchy case on the axis path;
- a ten-row synthetic high-scan pair case;
- a nine-world Formula/DNF/Source oracle with disabled Source;
- scalar/axis width-two `vmap` and `lax.map` agreement; and
- tail-bit and false-capacity rejection.

Important limitations:

1. The B0/B3 differentials compare only final Follow/Violation, not all compact
   fields. The same B3 fixture was previously documented with aggregate fit
   false; this test calls `_classify` with its default true fit and therefore
   proves stored-prefix reducer agreement, not capacity-contract parity.
2. No differential exercises a Source-gated current Play license enabled and
   disabled through the direct license Source field.
3. The generic Formula test has null Decision and Guard, so it cannot expose the
   omitted Decision leaves.
4. Only a subset of classifier IDs is reached through captured protected
   writers. There is no one-by-one current-source differential for all nine or
   the MCVP false/true pair on the same action.
5. The pair test has ten rows, not rank 180. No rank-overflow, maximum clause,
   maximum atom, or high-ambiguity exact-copy case is tested.
6. No test forges a legal in-range base bit, reuses a context across frame or
   observer, supplies an out-of-range fast Source, mutates Source preparation,
   installs a false-allowed Guard, or leaves stale Formula validity at count
   zero.
7. Empty-world universals, required Sources, Formula expected false, multiple
   Formula kinds in combination, and generic malformed Decision/Guard tables
   are not exhaustively differential-tested.
8. The batch test uses only scalar and axis lanes at width two. It does not
   measure or compare pair/generic branch work, meaningful widths, makespan,
   throughput, or peak memory.

The passing tests support the conditional kernel proof but cannot close any of
the blockers above.

## 10. Complexity, history growth, and qualification

For the accepted current-writer seam, every runtime loop is statically bounded
by `L_s=181`, rank 180, four axes, 25 identities, `W=12,208`, 36 groups, and 96
word tiles. This final fold component therefore does not recreate the current
Decision/Semantic Cell/witness explosion and cannot grow without bound as
history length increases.

That statement is deliberately narrow. The component consumes an already
prepared compact plan, exact physical context, and final disabled-Source mask.
It does not perform observer preparation, chronological Knowledge, accepted
history, Source graphs, Mistaken Action, current compilation, context
construction, repair/invalidation, or retained-state update. It cannot by
itself establish bounded complete-turn growth or latency.

The generic lane is also fixed-capacity, but its repeated per-tile Formula and
DNF evaluation is large and unbenchmarked. Worse, the frozen `vmap` causes that
lane to be present in the batched fast executable. Fixed `O(1)` capacity is not
enough to make it suitable for parallel training.

No benchmark file or raw results exist. The predecessor's reported 67--70 ms
is a different dense classifier and cannot be assigned to this candidate. The
HLO memory inspection is not a latency measurement. The candidate therefore
has no evidence for warmed p50/p95/p99/maximum, first call, compilation,
backend distribution, batch scaling, throughput, or runtime peak memory.

## 11. Required revision and final disposition

Before reuse in an integrated finalist:

1. delete or fail-close the generic semantic branch for the current-writer
   profile;
2. implement the full narrow `SUPPORTED_FAST` certificate or consume a
   structured, same-request proof from an independently validated integration;
3. authenticate the exact ONTIC context/base and Source/fixed-point coordinate;
4. add fast Source-range and canonical-empty Formula checks;
5. define exact behavior for capacity/fallback cases;
6. replace `vmap` of the polymorphic scalar with device bucket/compaction and
   axis-only/pair-only kernels;
7. differentially test every classifier, Source/polarity path, certificate
   failure, exact-copy adversary, rank boundary, and MCVP profile; and
8. benchmark the revised complete component and then the complete integrated
   selected-action path with synchronized scalar and batch statistics.

Final verdicts:

- **current-writer kernel algebra: conditional PASS;**
- **generic fallback semantics: REJECT;**
- **frozen public semantic component: REVISE/REJECT for integration;**
- **scalar JAX lowering: PASS with an 84.55 MiB temporary qualification;**
- **frozen `vmap` batching: REJECT;** and
- **benchmark/finalist/qualifying status: REJECT.**

No protected source was changed, and the four candidate hashes remained
unchanged throughout review.
