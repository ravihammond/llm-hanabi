# Superseding independent review: dense normalizer and selected classifier

Date: 2026-08-26

Reviewer: `/root/wave1_dynamic`, independent of the candidate author

This review supersedes the component verdict in
`integrated-normalizer-review.md` for the frozen files below. It does not edit
the candidate. Protected H-Group source was read only.

## 1. Verdicts

### Normalizer: PASS, narrow component only

**PASS** for the declared physical transform: on a canonical active selected
license containing one unsigned direct conjunction and zero or one
expected-true signed DNF, with a minimal at-most-four-card frontier and an
explicit exact-base satisfiability bit, `normalizer.py` produces an exact union
of at most five four-axis rectangles.

The corrected code closes the prior component defects:

- it rejects high bits in the original active direct, MATCH, and EXCLUDE masks
  before EXCLUDE complementing;
- it checks the complete fixed geometry of every license and physical-set
  payload used by the transform;
- it carries `card_valid`, requires every active frontier card to be genuinely
  ambiguous, and requires every other valid card to be singleton or absent;
- it treats an empty exact base as a valid empty-world semantic case rather
  than making validity depend on whether a license happens to name a card;
- it requires exact null Decision, Guard, required-Source, and Formula fields
  on active rows, and canonical metadata and physical padding on inactive rows;
  and
- the formerly confounded expected-false and omitted-frontier negative test now
  supplies the true license-valid prefix and an accepted control.

This is a component PASS, not an executable proof that a supplied plan came
from the reviewed current writers, retained every capacity-qualified row, or
uses the reviewed all-false ONTIC coordinate. Those are classifier/caller
obligations.

### Integrated classifier: REVISE before exact-fragment promotion

**REVISE.** Conditional on a correctly prepared compact plan and an authentic
canonical dense context from the same supported request, the physical mask,
Source gate, assertion/retraction grouping, Violation precedence, and five
selected/historical fold outputs match the protected algebra.

The current public boundary is not yet an executable fragment certificate. It
can return `valid_input=true` for a false-accepting Guard shape that invalidates
the all-false quotient; it accepts an arbitrary caller-supplied `capacity_fit`
and has no `disabled_sources`/prepared-Source provenance; and
`classify_dense_action_with_context` accepts a forged or cross-request base,
including noncanonical last-word bits. No exact fallback is present.

The two full-classifier differentials pass, but their coverage is much narrower
than the reducer: B0 has two positive direct-predicate rows and no Source, set,
or negative row; B3 has one positive scalar Violation row, no Source/set/
negative row, and the fixture's real aggregate fit is false but the test passes
`capacity_fit=true`. Neither test compares the historical universal outputs.

The integrated classifier therefore supplies promising runnable component
evidence, not exact selected/historical parity, a finalist, or a qualifying
sub-second result.

## 2. Frozen snapshot and execution

### Candidate targets

| File | SHA-256 |
| --- | --- |
| `normalizer.py` | `b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340` |
| `selected_classifier.py` | `c8b4121433a901a5936f4b991ceb1abcc9cdb6438ca31a2ce852400882f81f28` |
| `test_normalizer.py` | `fa34461c850226a49b302692d73bd817e478a085104f6bac2227778f0493ad86` |
| `test_selected_classifier.py` | `2e89cbb8d3241d0b76c0f1b239ecd4f191d5198fad958e09192ae749735812a3` |

The hashes were taken before execution and rechecked unchanged after both test
processes.

### Transitive prototype inputs inspected

| File | SHA-256 |
| --- | --- |
| `frame_solver.py` | `567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5` |
| `trusted_fixture.py` | `0c27a6046d21c85689841097cbbacaadeccd4dcf6da0e78b1ca2393b236dfa07` |
| `dense-physical-mask/dense_mask.py` | `180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476` |
| `frontier-subset-dp/frontier_dp.py` | `5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4` |

### Protected authorities inspected

| File | SHA-256 |
| --- | --- |
| `solver/activation.py` | `2209a8eced212829b7180810ab82d2ad26ab957229a321a3c4f80ccc49ea2153` |
| `solver/predicates.py` | `cbbe58e78855338a420481ee42425a842e6b9900348ee1afdf0a4ee5dd1e9dca` |
| `solver/hierarchy.py` | `28c69b469f48be2d59e0fdc15a58744137cf886641ed55f061b41424131744e9` |
| `solver/fold.py` | `fae04441a6584ba3a5bc59e92f69e8d91d41711235e336b692a7e837babef02e` |
| `solver/action_licenses.py` | `f51fef9f546df1a63d0597c6a8f0d52f89c1497482851b937cfcaa052453445e` |
| `solver/state.py` | `8f7fd4f01ad9b6b3b13a17c6392e2784f0ffa35f10fc901ae30fb312ea88c9cc` |
| `solver/propagation.py` | `3dd5e19ef327ba198cf6a6c6a49f30cfdc4f2cfa8c46b9c3ae55e0ab7995b5bb` |
| `solver/solve.py` | `2734083746c82c7ff19ed9ba3dc5aa6aa8a85f718831c4cbd8d002003162dc51` |

Review-note authorities were also frozen:

| File | SHA-256 |
| --- | --- |
| `license-rectangle-normal-form-lemma.md` | `7c0f8f35cdf95b09111ea06d928df59670c1bb98570d65c8a37dcac163da3225` |
| `decision-source-collapse-review.md` | `6843810bf216e39e75f02d488e74219e5e8838e9bffc93373c21cc14ab0f0a69` |
| `integrated-normalizer-review.md` | `991c121d6d467cad46b7ddffec41e6892f929d7d504687740a911be8f2123e4e` |

### Executed evidence

I ran exactly these prototype-local pytest processes, sequentially:

```text
uv run pytest prototypes/hsm-realtime/candidates/integrated-dense-engine/test_normalizer.py -q
uv run pytest prototypes/hsm-realtime/candidates/integrated-dense-engine/test_selected_classifier.py -q
```

Results: all six normalizer tests and both selected-classifier tests passed. No
protected H-Group test suite was run. A read-only fixture census was then run in
one `uv run python` process to classify the already-tested B0/B3 license rows;
it did not alter the candidate or execute another test suite.

## 3. Exact authority used

`AUDIT` §7.6 establishes that protected current and historical narrow solves
first activate Sources and compact the chosen root/action rows. `AUDIT` §7.7
establishes that every verified Semantic Cell contributes to the selected fold.
`AUDIT` §7.8 and the protected modules establish the exact reducer:

```text
POS[k,c](x) = OR active positive rows in kind k, classifier c
NEG[k,c](x) = OR active negative rows in kind k, classifier c
RULE[k,c](x) = POS[k,c](x) AND NOT NEG[k,c](x)

rule_violation[c,x] = RULE[VIOLATION,c](x)
rule_follow[c,x] = RULE[FOLLOW,c](x) AND NOT rule_violation[c,x]
hierarchy_violation[x] = OR_c rule_violation[c,x]
hierarchy_follow[x] = (OR_c rule_follow[c,x])
                        AND NOT hierarchy_violation[x]
```

For nonempty exact physical base `X`, protected `fold.py:56-91` returns:

```text
universal_rule_violation[c] = FOR_ALL x in X: rule_violation[c,x]
final_follow                 = FOR_ALL x in X: hierarchy_follow[x]
final_violation              = EXISTS x in X: hierarchy_violation[x]
universal_final_violation    = FOR_ALL x in X: hierarchy_violation[x].
```

All five outputs are false when `X` is empty because the protected fold count
remains zero. The candidate was checked against these definitions, not against
an informal interpretation of Follow or Violation.

## 4. Normalizer re-review

### 4.1 Original high-bit rejection: PASS

Direct active masks reach `_atom_rectangles`, whose `low_bits` check runs on the
stored direct mask (`normalizer.py:192-201`). Signed-set active masks are checked
separately in `_predicate_set_rows` before conversion
(`normalizer.py:245-261`). Only after that check does EXCLUDE become
`FULL25 & ~stored_mask` (`normalizer.py:375-390`).

The test mutates bit 31 independently in a direct mask, a MATCH atom, and an
EXCLUDE atom (`test_normalizer.py:238-264`). Each mutation now isolates and
passes the intended rejection. Inactive DNF suffix cells remain count-owned and
semantically ignored, as in the protected evaluator; this PASS is deliberately
for active stored atoms.

### 4.2 Static geometry: PASS for the transform seam

`_check_license_shapes` checks every scalar/vector and nested license field
against one row axis and the inferred direct/set widths
(`normalizer.py:61-102`). `_check_shapes` additionally fixes the frontier at
four slots, domains/card validity at 50 Stable Cards, and every physical-set
field at `[set,5,20]` (`normalizer.py:104-127`). Bit masks and Boolean fields
with bitwise semantics receive exact dtype checks; reference payloads and table
counts must be integral.

These are trace-time static checks. Different row or payload capacities still
produce different JAX executables; the five-player caller must keep the audited
topology fixed before play. The checker also assumes nonempty fixed Source/set
capacities supplied by the production schemas. It is not a generic arbitrary-
shape parser.

### 4.3 `card_valid` and minimal frontier: PASS

`_frontier_is_valid` now proves all of the needed local geometry
(`normalizer.py:129-170`):

- valid frontier slots form a prefix and padding cards are exactly `-1`;
- active card IDs are in range and pairwise distinct;
- every active frontier card is `card_valid` with domain width greater than one;
- every `card_valid` card outside the frontier has width at most one;
- every invalid card has a zero domain;
- a satisfiable base gives every valid card a nonzero domain; and
- every domain is confined to the low 25 identities.

Thus the previous singleton-frontier and stale-invalid-card ambiguity is closed.
The synthetic negative test covers one omitted nonsingleton card. Prefix,
duplicate, invalid-card, and singleton-frontier rejection are source-inspected
but do not yet have individual test cases.

### 4.4 Empty exact base: PASS in the integrated composition

`base_satisfiable=false` permits valid cards whose supported domains have become
zero, while still requiring every referenced card to be valid and in range
(`normalizer.py:157-159,193-201`). Such an atom has false fixed truth, so a
physical row emits no rectangle. A scalar row may still emit its full condition
rectangle, which is correct because a condition is not itself a feasible-world
relation.

The classifier intersects every grouped condition with `context.base_words`
before complement, hierarchy, or quantifier reduction
(`selected_classifier.py:231-238`). An empty base therefore produces no
verified worlds and all five fold outputs are false
(`selected_classifier.py:279-297`), matching protected empty-fold semantics.

`test_empty_base_has_shape_independent_validity` passes with physical rows and
zero domains. Its docstring says “scalar and physical rows”, but the fixture's
two rows both have `physical_predicate_count=1`; scalar empty-base behavior is
proved by the composition above but is not separately executed.

### 4.5 Canonical license metadata: PASS locally, plan certificate excluded

For every active row `_license_rows_are_canonical` requires:

- exact `decision_id=-1`, `guard_id=-1`, and `formula_id=-1`;
- `formula_expected=true`;
- zero required-Source count and `-1` in every required-Source slot;
- direct/set counts in range, at most one set, and canonical nested suffixes;
  and
- `source_id>=-1`, preserving legitimate Save rows.

Every inactive row must have false polarity, `-1` semantic IDs, zero counts,
true expected flags, kind zero, and canonical physical padding
(`normalizer.py:265-327`). The classifier separately checks every active row's
root/action, classifier, kind, and Source range
(`selected_classifier.py:166-196`).

This is enough for exact license reduction. It does not prove Source ownership,
accepted-plan atomicity, Guard writer shape, ONTIC observer ownership, or absence
of a new feasibility writer elsewhere in the plan. Those are the integrated
certificate blockers in §7.

### 4.6 Rectangle truth: PASS

For an active direct atom, `_atom_rectangles` either contributes its identity
mask to exactly one frontier axis or reduces it against one fixed singleton.
Repeated same-card atoms intersect. For each active DNF clause, MATCH contributes
the stored mask and EXCLUDE contributes its low-25-bit complement. The direct
box intersects every clause box, exactly distributing
`direct AND (clause_0 OR ... OR clause_m)`.

The 10,000-tuple synthetic differential covers direct predicates, two DNF
clauses, MATCH, EXCLUDE, fixed-card truth, and four frontier axes against the
protected predicate evaluators. The captured 4,096-draw differential remains a
sample of physical predicate truth for one B0 plan, not reachable-world or
selected-action parity.

## 5. Integrated reducer re-review

### 5.1 All-false base construction: conditionally PASS

`_all_false_state` fixes every valid `DecisionKind.BRANCH` domain to bit zero and
requires each original branch domain to be exactly `0b11`
(`selected_classifier.py:76-92`). `build_dense_physical_context` runs the exact
frame adapter once, requires its width-four specialization and nonnegative
residual copy capacities, and builds a copy-respecting `25^4` base
(`selected_classifier.py:129-163`). A valid empty Decision domain makes the
protected restored state inconsistent; the frame result becomes unsatisfiable
and the dense base becomes empty, preserving that edge case.

This is exact only under the reviewed all-false quotient preconditions. The
module checks branch domain shape and null license Decision/Guard fields, but it
does not execute the writer/consumer/capacity validator required by the proof.
That omission is a concrete semantic blocker, not merely missing documentation
(§7.1).

### 5.2 Source gate: algebra PASS on a prepared plan

For a license Source `s`, `_license_semantic_gate` implements precisely the
remaining protected gate on a plan already returned by `_prepare_action_plan`:

```text
s < 0 OR (s is in range
          AND plan.sources.valid[s]
          AND available_from_boundary[s] <= frame_boundary).
```

It rejects out-of-range non-null references and also verifies every valid
license belongs to the selected action and selected frame boundary. This agrees
with protected `source_is_active`; that protected helper currently does not read
any additional `SolverState` field.

The PASS is conditional on `plan.sources.valid` already incorporating literal
status, root chronology, and the requested `disabled_sources` mask. The public
candidate does not accept that mask or certify preparation, so Source-stage
integration remains REVISE (§7.2).

### 5.3 Polarity, retraction, and grouping: PASS by source proof

Every valid rectangle is grouped by
`(kind, negative, classifier_id)` into exactly `2*2*9=36` groups
(`selected_classifier.py:224-235`). The compiler ORs all rectangles within one
group. The candidate then computes positive union minus negative union for each
kind/classifier (`selected_classifier.py:236`). Because grouped masks were first
intersected with the exact base, bitwise complement cannot introduce an
out-of-base world.

This is the same `asserted & ~retracted` rule as protected
`activate_selected_action_licenses`. A negative row retracts the entire
classifier cell wherever its condition and Source gate hold; it is not treated
as a negative physical atom or as a row-order override.

No current classifier test contains a negative row. This PASS is a direct code
proof composed with the reviewed grouped-mask implementation, not differential
evidence for retraction.

### 5.4 Violation precedence: PASS by source proof

At classifier width, the candidate removes each classifier's Violation worlds
from its Follow worlds (`selected_classifier.py:237-238`), matching protected
activation. It then ORs all classifier Violation masks and suppresses the entire
hierarchy Follow union wherever any classifier violates
(`selected_classifier.py:281-284`), matching `hierarchy.py:22-41`.

This preserves cross-classifier precedence: a Violation in classifier `c1`
suppresses a Follow in `c2` for the same physical world.

### 5.5 Universal and existential folds: PASS by source proof

With `base=X`, the candidate computes:

- per-classifier universal Violation by testing that no base bit lies outside
  that classifier's Violation mask;
- final universal Follow by testing that no base bit lies outside hierarchy
  Follow;
- final existential Violation by testing whether `X` intersects hierarchy
  Violation; and
- final universal Violation by testing that no base bit lies outside hierarchy
  Violation.

The explicit satisfiable conjunct prevents vacuous truth on `X=empty`. These
are exactly the protected fold equations in §3.

The test suite asserts only final Follow and final Violation. It never compares
`universal_rule_violation` or `universal_final_violation`, so the historical
projection remains source-proved but not differentially exercised.

### 5.6 JAX/static path: PASS, unbatched and certificate-qualified

Both public entry points and the normalizer are JIT compiled. Their value path
uses fixed-shape array operations, `lax.cond` in the frame adapter, reductions,
`nonzero` with static sizes, and the fixed grouped matmul. There is no timed-path
Python loop or host callback in these modules. Both test files execute the JIT
entry points successfully.

There is no `vmap`/heterogeneous-batch classifier test, no lowering or memory
evidence here, and the public classifier does not validate scalar shapes/dtypes
for `frame_id`, `selected_action_id`, or `capacity_fit`. These do not refute the
conditional reducer algebra, but they prevent treating this review as batch or
latency qualification.

## 6. Exact scope of the passing differentials

The read-only census of the two classifier fixtures is:

| Fixture | Valid rows | Fit supplied by fixture | Positive / negative | Follow / Violation | Source rows | Direct rows | Set rows |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| seed 0, B0, selected clue 8 | 2 | true | 2 / 0 | 1 / 1 | 0 | 2 | 0 |
| seed 0, B3, selected play 4 | 1 | **false** | 1 / 0 | 0 / 1 | 0 | 0 | 0 |

Both fixtures also have zero license Decision, Guard, Formula, and required-
Source references and zero disabled Sources.

### B0 differential

The B0 test compares the candidate's final Follow and Violation against
protected `classify_action_plan` for one five-player seed-0 current clue. Its
aggregate capacity certificate is true. It exercises a current exact base, two
positive direct conditions, two license kinds, classifier reduction, hierarchy,
and the two public final Booleans.

It does not exercise accepted history, Source availability, Source disabling,
negative retraction, a physical set, a Formula, historical universal masks,
multiple roots, or a shared reused context.

### B3 differential

The B3 test compares final Follow/Violation for one current play after three
accepted actions. The compact selected prefix contains only one positive scalar
Violation row. The trusted fixture reports
`history.within_capacity & fixed_point_fit & finalized.within_capacity & compact_fit`
as false; the test explicitly replaces that evidence with
`capacity_fit=true` and describes itself as stored-prefix/truncated parity.

This is honest evidence that the candidate and the current protected classifier
agree on that stored truncated prefix. It is not evidence that the integrated
candidate preserves the accepted-plan capacity contract or that B3 is a
supported exact-fragment success.

### Missing differentials

No passing classifier test currently covers:

- a positive Source-gated Save-response Violation, either enabled or disabled;
- a negative Focused-Clue Violation paired with a positive Follow;
- any expected-true DNF set at the integrated grouped-mask boundary;
- all five clauses, twenty atoms, maximum selected rows, or four full 25-value
  axes;
- an empty base through `classify_dense_action_jit`;
- a false-accepting Guard or another quotient rejection trigger;
- a forged/cross-request `DensePhysicalContext`;
- per-classifier or universal-final historical outputs;
- any `solve_historical_action_plan` differential, Mistaken two-stage pass, or
  shared base across roots; or
- `vmap` and heterogeneous simultaneous-game behavior.

## 7. Patch-ready counterexamples and corrections

### 7.1 Blocker: false-accepting Guard passes `valid_input`

Construct a schema-valid reduced plan with:

1. one `BRANCH` Decision with domain `0b11`;
2. one valid Guard on that Decision whose `allowed_value_mask=0b01`;
3. one identity restriction on card `c`, guarded by that Guard, narrowing
   `{red,blue}` to `{red}`;
4. one selected positive Follow license with null Decision/Guard and direct
   predicate `c in {red}`; and
5. `capacity_fit=true`, an ONTIC frame, and feasible copies.

The candidate's branch-domain check passes. It fixes the branch false, activates
the restriction, sees only red worlds, and can return universal final Follow.
The protected search also evaluates branch true, where the false-accepting Guard
is inactive and a blue world survives; that world makes universal Follow false.
The candidate has no check for the Guard's accepted mask, so it can return
`valid_input=true` with the wrong observable result.

**Required correction:** before using the quotient, validate on device that
every valid Guard references an in-range valid `BRANCH` Decision with canonical
domain `0b11` and `allowed_value_mask=0b10`. Validate every relationship/
restriction/provenance consumer covered by the proof, accepted-clue package
atomicity, and absence of any all-false-active non-BRANCH feasibility gate.
Conjoin that `quotient_fragment_fit` with `valid_input`; dispatch every failure
to an exact bounded fallback. Branch-domain validation alone is insufficient.

### 7.2 Blocker: capacity and Source-stage provenance can be spoofed

`classify_dense_action` accepts a scalar named only `capacity_fit` and a plan
whose Sources are assumed already prepared. It cannot reconstruct whether the
accepted history fit, each guarded relationship package fit atomically, the
current compiler fit, selected compaction fit, or the requested Mistaken Source
stage was applied.

Two concrete cases pass the local shape checks:

- compact a raw over-capacity plan to a canonical prefix, then pass
  `capacity_fit=true`; and
- take a compact Save-response Violation row whose Source is valid and available,
  but evaluate a stage where `disabled_sources[source]=true` without first
  clearing that Source. The candidate has no disabled mask and keeps the
  Violation; protected `_prepare_action_plan` clears the Source.

The B3 test demonstrates the first seam directly: the fixture fit is false but
the candidate receives true.

**Required correction:** the integrated prototype must either receive the raw
plan plus `root_boundary`, `selected_action_id`, and `disabled_sources` and
perform the protected preparation itself, or receive a structured preparation
certificate whose fields separately carry accepted-history fit, fixed-point
fit, current-plan fit, compaction fit, root/action ownership, and the exact
Source-stage mask. A false field must select an exact documented fallback/
capacity result. Do not permit an arbitrary scalar override in parity tests.

### 7.3 Blocker: reusable context has no integrity or ownership certificate

`DensePhysicalContext` is a public `NamedTuple`. The
`classify_dense_action_with_context` entry point trusts its `base_words`,
domains, card validity, frontier, satisfiability flag, and plan ownership. The
normalizer checks the frontier/domain relationship, but nothing proves that the
packed base was built from those domains or from the supplied plan/frame.

A minimal executable counterexample is to add bit 1 to the last word of an
otherwise accepted base whose last word already contains real bit 0. `25^4 mod
32 = 1`, so only bit 0 of that word is a real assignment. No candidate check
rejects bit 1. A positive scalar Follow covers real bit 0 but not the phantom
bit, changing universal final Follow from true to false. With only bit 1 set,
`jnp.any(base_words != 0)` also reports a phantom satisfiable relation. Likewise,
a canonical context from another observer or request can be paired with this
plan if its card/frontier geometry happens to pass.

**Required correction:** validate the base shape and canonical last-word mask,
and require `context.satisfiable == any(context.base_words)`. More importantly,
make the reusable context carry and verify the exact shared-base key from the
reviewed theorem: generation, evidence boundary, outer observer, ONTIC kind,
complete evidence domains, `card_valid`, and copy maxima. Avoid unchecked hashes.
Alternatively keep `with_context` private inside one call that builds the
context and never accepts a caller-constructed value. Add negative tests for
tail bits, cross-plan/cross-observer reuse, and inconsistent context fields.

### 7.4 Blocker: ONTIC and complete writer-census scope is not executable

The classifier verifies that `frame_id` names a valid frame and that row
boundaries match it, but it does not require `KnowledgeFrameKind.ONTIC`, the
selected outer observer, or the current evidence boundary. It also does not
validate guarded relationship ownership, provenance inheritance, root-specific
Cardinality writers, or the absence of a new Predicate Formula/feasibility
writer outside the selected license fields.

**Required correction:** implement the complete specialization validator listed
in `all-false-decision-quotient-lemma.md` §8 and
`shared-ontic-base-lemma.md` §7. At minimum validate ONTIC kind/observer/key,
accepted-plan atomic fit, true-only branch Guards and all consumers, current
Cardinality-row shape, null selected Decision/Guard/Formula references, and the
reviewed writer census. Unknown or future shapes require exact fallback, not a
best-effort dense answer.

### 7.5 Evidence blocker: reducer branches lack differential tests

The algebra in §§5.2-5.5 is source-correct, but the passing corpus does not
execute Source gating, negative retraction, DNF grouping, or either historical
universal output. That is insufficient evidence for integrated promotion even
after the certificate code is added.

**Required correction:** add exhaustive reduced differentials against protected
activation/fold for all `(positive,kind,classifier,Source)` combinations,
overlapping positive/negative masks, cross-classifier Violation precedence,
empty/nonempty bases, and all five outputs. Add captured capacity-fit current
and historical roots with Save Sources and negative Focused rows. Independently
test every fallback trigger from §§7.1-7.4.

## 8. Superseding status of the prior review findings

| Prior finding | Current status |
| --- | --- |
| Original high-bit EXCLUDE mask escaped checking | **Closed**: original active signed masks checked before complement; three isolated tests pass |
| License/physical-set shape checks incomplete | **Closed for transform seam**: complete field geometry now traced |
| Singleton/stale-card frontier accepted | **Closed**: `card_valid` and width-greater-than-one active frontier required |
| Empty base validity depended on license shape | **Closed**: explicit `base_satisfiable` and downstream base intersection |
| Inactive/null metadata incomplete | **Closed locally**: canonical inactive rows and exact null active references |
| Expected-false/omitted-frontier negatives confounded | **Closed**: valid-prefix control is now accepted before mutations |
| Capacity loss not reconstructible from compact table | **Open at integrated boundary**: arbitrary `capacity_fit`; B3 overrides false evidence |
| All-false/shared-base premise external | **Open**: partial checks only, false-Guard counterexample accepted |
| Source ownership/stage external | **Open**: Source gate exact only after unverified preparation |
| Captured 4,096 tuples overclaimed | **Still narrowly scoped**: physical-gate sample only; no overclaim accepted here |
| Full classifier not independently reviewed | **Superseded by this review**: conditional reducer PASS, executable certificate REVISE |

## 9. Final disposition

The corrected normalizer is approved as a narrow physical-rectangle component.
The integrated classifier's core pointwise and quantifier algebra is also sound
when all imported proof premises are supplied authentically.

Promotion of the integrated classifier remains **REVISE** because the current
executable does not establish those premises and accepts concrete out-of-
fragment counterexamples. The next promotion gate is not another favorable B0
run: it is an on-device complete fragment validator or exact fallback, an
unforgeable same-request shared-context seam, exact Source/capacity provenance,
and differential coverage of every reducer branch and historical output.

No latency, batch-width, full-game, semantic-corpus, finalist, or qualifying
claim follows from this review.
