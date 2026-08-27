# Independent review: integrated Action-License normalizer

Date: 2026-08-26

Reviewer: `/root/wave1_dynamic`, independent of the candidate author

Execution boundary: protected source and tests were read only. I ran only:

```text
uv run pytest prototypes/hsm-realtime/candidates/integrated-dense-engine/test_normalizer.py -q
```

All four prototype-local tests passed. No protected H-Group test suite was run.

## Verdict

**REVISE before promotion into the integrated classifier.**

The core physical normalization is source-proved exact for its declared narrow
input fragment: a canonical active license contributes one direct unsigned
conjunction and zero or one expected-true signed DNF; every nonfrontier card is
fixed to a singleton; and every remaining nonsingleton card is one of four
frontier axes. Under those premises, each live DNF clause is exactly one
four-axis rectangle and the direct conjunction distributes into it without
increasing rank.

The implementation is not yet a sufficient executable fragment certificate on
its own. Four material gaps remain at its classifier boundary:

1. it cannot detect accepted-plan or selected-compaction capacity loss because
   neither fit bit nor the precompaction raw count is an input, so the caller
   must supply a separately validated certificate;
2. it does not validate all current-writer metadata/reference invariants, and
   it accepts high-bit EXCLUDE masks after stripping the high bits;
3. it has no explicit all-false/shared-base/satisfiability/card-valid contract,
   so the caller must own those premises and an unsatisfiable base is handled
   inconsistently depending on whether a selected row contains a physical atom;
   and
4. the captured test compares only physical gates for one seed-0 Turn-0 clue
   plan over 4,096 sampled Cartesian tuples. It is not selected-action,
   classifier, reachable-world, historical-DNF, Source, or corpus parity.

Two intended negative assertions are also confounded: they pass an activation
mask unequal to the license valid prefix, so rejection does not isolate the
expected-false or omitted-frontier mutation.

The adjacent `selected_classifier.py` already passes an external capacity bit,
builds an all-false dense base, applies Source gating, and performs classifier
and hierarchy reduction. I read that consumer only to audit this interface; it
is not one of the three frozen target files and its full correctness is a
separate review. Those caller steps mitigate but do not erase the normalizer's
certificate gaps or its empty-base behavior.

These are repairable boundary defects. No counterexample was found to the
rectangle algebra itself on canonical supported inputs. The normalizer must not
be promoted as exact integrated classification until the corrections and tests
below pass.

## 1. Reviewed snapshot and authorities

Candidate snapshot:

```text
normalizer.py
  04b5091ab9820a9599cd3989caeb39d306aa848d06c800ac6d6fbd6b3ac9ca73
test_normalizer.py
  7d4a4643097a53d3ce2c9a226938ad91109c8b68c6dea70b806bfafe3745e2dd
trusted_fixture.py
  0c27a6046d21c85689841097cbbacaadeccd4dcf6da0e78b1ca2393b236dfa07
```

The normalizer/fixture and adjacent selected-classifier consumer changed while
this review was in progress. The three hashes above are the superseding target
snapshot; I reread it and reran the single normalizer test after the change.
The concurrently changing selected classifier is deliberately not frozen or
given a verdict here. Its capacity/base/Source/reducer interface was inspected
only to identify what the normalizer must certify.

The decisive sources reread were:

- `AUDIT` §§7.6--7.8, especially selected compaction, physical-set truth,
  Semantic Cell evaluation, activation, and fold quantifiers;
- `evidence/current/license-rectangle-normal-form-lemma.md` and the
  superseding rectangle review in
  `evidence/reviews/decision-source-collapse-review.md`;
- `solver/license_schema.py`, `predicate_schema.py`, `predicates.py`,
  `action_licenses.py`, `activation.py`, `hierarchy.py`, and `fold.py`;
- every current clue-license writer and the play/discard/Save-response writer;
- `normalizer.py`, `test_normalizer.py`, `trusted_fixture.py`, the integrated
  README, and the adjacent frame/chronological tests; and
- the independent dense-mask review for the expected downstream base/mask
  boundary.

The relevant source facts are:

- current clue rows have null Decision, Guard, Source, required Sources, and
  Formula, with at most one true-expected physical-set reference;
- resolved play/discard rows are positive physical constants;
- Save-response rows have one Source, no Decision/Guard/Formula/required
  Sources, and at most one true-expected physical set;
- a physical set is an OR of at most five nonempty clause prefixes, each an AND
  of at most twenty signed unary identity atoms; and
- protected activation applies Decision, Guard, Source, required-Source,
  direct, set, Formula, polarity, classifier, and hierarchy gates. This module
  implements only the direct/set physical gate.

## 2. Evidence classification

| Claim | Evidence | Verdict |
| --- | --- | --- |
| Direct conjunction normalization | Source proof and exhaustive synthetic differential | **PASS, narrow fragment** |
| One expected-true signed DNF normalization | Source proof and a two-clause synthetic differential | **PASS, narrow fragment** |
| Repeated same-card atoms, five clauses, twenty atoms | Algebra covers them | **PROVED but untested at maxima** |
| Prefix/reference validation | Code inspection and negative tests | **REVISE** |
| Current-writer fragment/capacity certificate | Code inspection | **FAIL as an integrated certificate** |
| All-false/shared exact base composition | Imported proofs only | **NOT IMPLEMENTED here** |
| JIT/static execution | Code inspection plus JIT calls in tests | **PASS, unbatched** |
| Captured current-emitted gate parity | 4,096 sampled tuples, one plan | **PASS for that sample only** |
| Full classifier/final Follow/Violation parity | Adjacent implementation and one unexecuted Turn-0 test; outside normalizer test | **NOT REVIEWED HERE** |
| Complete selected-action latency | Outside module/test boundary | **NOT MEASURED** |

## 3. Core rectangle algebra

### 3.1 Direct predicates: PASS

`_atom_rectangles` maps each active atom to exactly one frontier axis or to one
fixed singleton card (`normalizer.py:106-136`). A frontier MATCH contributes
its allowed 25-bit mask to that axis. Repeated predicates on the same card are
bitwise-intersected. A fixed singleton contributes a Boolean membership truth.
An invalid active card, a nonsingleton omitted card, or a high-bit direct mask
makes the whole input invalid.

For a complete frontier assignment `x`, the resulting direct rectangle
contains `x` iff protected `physical_predicate_conjunction_holds` is true on
the corresponding singleton world. A declared zero mask correctly produces an
empty rectangle. An out-of-range declared card is rejected rather than
reproducing protected clipping, as required by the reviewed specialization.

### 3.2 Expected-true signed DNF: PASS

`_predicate_set_rows` validates one referenced valid set, one-to-five nonempty
active clauses, one-to-twenty active atoms, and MATCH/EXCLUDE polarity
(`normalizer.py:139-184`). The main function converts EXCLUDE mask `M` to
`FULL25 & ~M`, normalizes each clause, and intersects the direct rectangle into
each clause rectangle (`normalizer.py:267-295`). This is exactly:

```text
direct AND (clause_0 OR ... OR clause_m)
  = OR_j (direct AND clause_j).
```

No cross-card independence is introduced: a clause remains one correlated
four-axis box, while deck-copy correlation remains the responsibility of the
shared physical base. Empty or contradictory clauses become invalid
rectangles. The whole license still owns at most five rectangles.

### 3.3 Expected-false and multiple sets: correct rejection

Active rows with `physical_predicate_set_count > 1` are rejected, and every
declared expectation must be true (`normalizer.py:211-224,294-307`). This
matches the current writer fragment. It deliberately does not normalize the
general-schema complement of a DNF.

### 3.4 Whole-classifier semantics remain downstream

`RectangleIR` retains `rectangle_license_id`, so a later exact reducer can
rejoin polarity, kind, classifier, and Source metadata. This module does not
perform that reducer. The adjacent selected-classifier probe now attempts it;
its one Turn-0 test is not part of the normalizer execution reported here.
Exact integration must compute, pointwise within the shared base:

```text
RULE[c,k] = OR(positive row gates) AND NOT OR(negative row gates)
V          = OR_c RULE[c,Violation]
F          = OR_c RULE[c,Follow] AND NOT V.
```

The normalizer test never exercises these equations. Rectangle truth alone is
not selected-action truth; evidence from the separate selected-classifier test
must remain labelled separately.

## 4. Validation audit

### 4.1 Checks that pass

The implementation correctly checks:

- canonical counted prefixes for compact licenses and physical-set rows;
- equality of `license_active` and the license valid prefix;
- direct and set count ranges on active license rows;
- zero required-Source count and all-`-1` required-Source storage;
- canonical `(-1,0)` direct padding and `-1`/true set-reference padding;
- one active set reference, its range, and its row validity;
- nonempty clause/atom prefixes and legal active atom polarity;
- frontier true-prefix form, active-card range, uniqueness, and `-1` padding;
- nonempty active frontier domains, low-25-bit domains, and a singleton-or-zero
  complement outside the frontier; and
- active atom range plus fixed-singleton/frontier ownership.

These are meaningful checks, not merely comments. One malformed active row
sets the scalar `valid_input=false` and zeroes all emitted rectangle masks.

### 4.2 Blocker: lost capacity status cannot be reconstructed

`_prepare_action_plan` counts raw selected rows, compacts at most `L_s=181`,
narrows the direct predicate width to four, and returns a separate fit Boolean.
After compaction, the truncated table can still have a perfectly canonical
`count==181` prefix. `normalize_action_license_rectangles` receives only that
table, so it cannot tell an exact 181-row plan from a raw 182-row plan whose last
row was discarded.

The trusted fixture does the right thing externally: it returns
`history.within_capacity & fixed_point_fit & finalized.within_capacity &
compact_fit`, and the captured test asserts it (`trusted_fixture.py:94-109`;
`test_normalizer.py:226-227`). That certificate is not an argument to the
normalizer and is not represented in `RectangleIR`. The adjacent
`classify_dense_action` does accept a `capacity_fit` argument; its caller must
prove that the bit is this complete conjunction rather than only root-local fit.

**Required correction:** keep the integrated entry point's external bit, name
and type its complete provenance, and conjoin the accepted-plan fit `A_fit`,
current-plan fit, selected raw-count/width fit, and
every imported quotient/shared-base certificate before treating this IR as
exact. A false certificate must dispatch to a separately exact bounded path or
reproduce the documented capacity-failure result. A canonical compact prefix is
not a substitute.

### 4.3 Blocker: metadata/reference fragment is not certified

`_license_rows_are_canonical` now correctly requires zero required-Source count
on active rows and `-1` in every required-Source slot. It also checks
`decision_id < 0`, `guard_id < 0`, and `formula_id < 0`. It still does not
check:

- the canonical `-1` sentinel rather than any negative value;
- `formula_expected=true` for the null Formula;
- whether `source_id` is null or an in-range canonical Save Source;
- zero counts and canonical semantic references on inactive padding rows; or
- current-writer classifier/kind/polarity patterns needed by the later reducer.

This does not break physical-gate normalization, but it means `valid_input`
cannot be used as the integrated current-writer fragment certificate. The new
required-Source checks close that particular path; Source ownership and the
remaining canonical metadata still require the separate integrated validator.

**Required correction:** either add a separate fixed-shape license-fragment
validator or extend this validator. Preserve legitimate Save `source_id`
metadata for downstream activation, but validate its range, canonical Source
ownership, and row shape. Reject all current-fragment deviations or use the
declared exact fallback.

### 4.4 Blocker: high-bit EXCLUDE masks escape validation

For a signed set atom the code computes:

```text
allowed = where(EXCLUDE, FULL25 & ~stored_mask, stored_mask)
```

and then `_atom_rectangles` checks high bits on `allowed`, not on
`stored_mask`. Therefore an EXCLUDE atom with bit 31 set can still return
`valid_input=true`: `FULL25 & ~stored_mask` has already discarded bit 31.

This is not a pointwise truth mismatch while every physical domain is confined
to the low 25 bits; the protected evaluator also cannot observe a high mask bit
through a low-bit domain. It is nevertheless a concrete fragment-validation
counterexample and contradicts the reviewed requirement that every active
stored mask be confined to 25 bits.

**Required correction:** validate `(predicate_sets.identity_masks &
~FULL25)==0` on every active atom before converting EXCLUDE to an allowed mask.
Add separate MATCH and EXCLUDE high-bit rejection tests.

### 4.5 Shape validation is incomplete

`_check_shapes` validates only the row axis of direct card IDs, the row axis of
set IDs, and the complete physical-set card-ID geometry. It does not validate
the matching shapes of direct masks, counts, set expectations, clause counts,
atom counts, set masks, or polarities. Broadcast-compatible malformed arrays
can therefore be interpreted rather than rejected; incompatible arrays fail
during tracing instead of producing the promised fragment status.

Production dataclasses currently construct canonical static shapes, so this is
not a current-writer counterexample. It is a gap in a claimed executable IR
boundary.

**Required correction:** make all table-field geometry checks complete and
trace-time deterministic, including dtypes where bitwise semantics depend on
them. Keep fixed production topology shapes so these checks do not introduce
data-dependent recompilation.

### 4.6 Inactive and ignored padding is only partially canonical

The physical arrays of an inactive license must be padded, but inactive count,
Decision/Guard/Source/required-Source/Formula fields are not checked. Active
DNF atom and clause suffixes are correctly ignored, matching protected prefix
semantics; they need not be zeroed for pointwise truth. Distinguish those two
cases in the contract:

- ignored DNF suffix cells may contain arbitrary padding because counts own
  their semantics;
- compact invalid license rows should match the canonical empty-table padding
  if `valid_input` is advertised as a current-emitted storage certificate.

## 5. Frontier, shared base, and all-false coordinate

### 5.1 Four-axis/singleton premise: implemented, qualified

The validator rejects every nonsingleton `identity_domains` row not named by a
valid frontier axis. It allows zero outside the frontier because zero also
marks an absent Stable Card in a protected `FrameSolution`. It allows a
singleton active frontier card; this is pointwise exact but noncanonical for a
minimal ambiguity frontier. Requiring width greater than one on active axes
would make the IR certificate match the reviewed frontier definition.

The domain vector alone does not carry `card_valid`. The current protected
matching result zeroes invalid-card domains, but an integrated boundary should
still carry or validate `card_valid` so a stale singleton on a nonevidence card
cannot be mistaken for a grounded fixed card.

### 5.2 All-false Decision coordinate is an external premise

The captured test explicitly forces every valid BRANCH Decision to false and
restores the solver state (`test_normalizer.py:228-241`). The normalizer itself
cannot verify that coordinate: it receives no Decision state, accepted-plan fit,
or quotient certificate. Null license Decision/Guard fields show only that row
truth is branch-independent at fixed physical assignment; they do not prove
that the supplied domain vector is the reviewed all-false ONTIC base.

**Required correction:** the integrated caller must obtain domains and the
physical base from the validated all-false ONTIC coordinate and conjoin the
reviewed Decision-quotient/shared-base certificates. Do not label
`ir.valid_input` alone as proof of this premise. The adjacent
`build_dense_physical_context` performs the all-false construction, but its
certificate and the imported proof preconditions still need their own
independent integrated review.

### 5.3 Unsatisfiable base needs an explicit static branch

When exact copy matching itself is unsatisfiable, the protected matching result
zeros supported identity domains for every card. With only scalar licenses, the
normalizer can accept that vector and emit full-universe rectangles; with a
license that references a now-zero valid card, `_atom_rectangles` rejects the
input because the card is neither a frontier card nor a fixed singleton. Other
final inconsistency gates can set `FrameSolution.satisfiable=false` while
leaving nonzero domains. Thus domains alone cannot identify an empty semantic
base, and an empty base can look valid or invalid depending on license shape.

This does not refute the rectangle theorem: every row mask is ultimately
intersected with an empty exact base. It does show that this module is not a
complete base-aware classifier seam.

**Required correction:** pass `base_satisfiable`/`card_valid` explicitly. A
device-side static-shape branch should map an unsatisfiable base to zero verified
worlds, false existential and universal results, and the correct capacity
status without pretending that full rectangles are feasible. Alternatively,
the adjacent caller may bypass normalization on the empty base, but it must not
turn the license-shape-dependent `ir.valid_input` result into semantic failure.
Test both scalar and physically conditioned rows on an empty base.

## 6. JAX and repository guardrails

### Static/JIT behavior: PASS, limited

The normalizer uses fixed-shape array operations and reductions. There is no
Python data loop or host callback on the JIT execution path. `_check_shapes`
runs at tracing time from static geometry. Runtime values change without
recompilation; a different license/set capacity or direct width changes shape
and therefore compiles a different executable. That is acceptable only if the
declared five-player topology fixes every such shape before gameplay.

The prototype tests invoke the JIT normalizer on both synthetic and captured
inputs, so traceability is executed evidence. There is no explicit eager/JIT
tree-equivalence assertion, `vmap` test, heterogeneous-game batch test,
lowered-HLO inspection, compiled-memory record, or timed normalizer benchmark.
None is needed to prove the scalar algebra, but all are required before a JAX
batch/performance claim.

### File and callable limits: PASS

- `normalizer.py` is 323 lines; its longest public callable is lines 230--318,
  89 physical lines.
- `test_normalizer.py` is 300 lines; its longest top-level test is lines
  221--300, 80 physical lines.
- `trusted_fixture.py` is 110 lines; its callables are below 100 lines.

Every reviewed file is below 1,000 physical lines and every callable is below
the repository's 100-line limit.

## 7. Test evidence: honest scope

### 7.1 Synthetic exhaustive differential

`test_normalized_rectangles_match_protected_scalar_truth` enumerates all
`10^4=10,000` assignments for four synthetic ten-value frontier domains. It
compares two rows against the protected direct/set predicate evaluators. The
fixture includes one direct predicate, a two-clause DNF, MATCH and EXCLUDE
atoms, one fixed-card true atom, and one false no-set direct row.

This is exhaustive for that small table, not for the schema or emitted plan
space. It does not cover five clauses, twenty atoms, repeated same-card mixed
polarity, multiple active set rows, zero direct masks, maximum rows, or
classifier reduction.

### 7.2 Negative tests

The empty-clause and direct-padding assertions isolate and establish those two
rejections. The expected-false and omitted-nonsingleton assertions do **not**
isolate their named defects: both pass `license_active=[true,false]` while the
fixture license table has `valid=[true,true]`. The independent
`license_active==licenses.valid` check already makes `valid_input=false`, even
if the expected-false or nonsingleton mutation is removed. Source inspection
shows that the intended checks exist, but these two tests are false-positive
negative evidence.

Fix them by passing the full valid prefix or by changing the table's `valid`
and `count` consistently, and assert that the unmutated control is accepted
before applying each mutation.

The negative corpus still does not cover multiple sets, bad counts/prefixes/
references, malformed frontier prefix/range/duplicates, direct or signed high
bits, invalid polarity,
non-null Decision/Guard/Formula, required Sources, Source range/ownership,
capacity loss, empty base, or malformed shapes.

### 7.3 Captured 4,096-tuple differential

The captured test is precisely:

```text
five players; trusted seed 0; boundary 0; selected action 8;
MCVP disabled; current actor/outer observer; compact fit asserted;
four all-false ONTIC frontier cards; 4,096 RNG draws with replacement.
```

For every active compact license row, it compares normalized physical-gate
truth with the protected direct/set predicate evaluators. That is useful
current-emitted smoke evidence.

It is not 4,096 complete reachable HSM worlds:

- tuples are sampled independently from per-card supported domains and are not
  filtered by exact deck-copy feasibility;
- sampling is with replacement, so 4,096 is not a unique-world count;
- the test does not record Cartesian coverage or adversarially select boundary
  assignments;
- the frontier comes from the prototype fast frame solver; its separate
  Turn-0 test supplies only one-plan differential evidence for that input; and
- the reference checks physical predicates only, not Sources, polarity,
  classifier reduction, hierarchy, or selected fold quantifiers.

This Turn-0 action is a current clue with no accepted history. Under the
reviewed current-clue geometry, the giver is the outer observer and no guarded
physical set is emitted. Thus this captured case principally exercises direct
and scalar current-clue rows; it is not captured evidence for historical
Finesse/2-Save DNF sets or Save-response Sources. The test should assert and
report its actual row/set census so this scope is machine-visible.

No complete game, later boundary, historical actor, play/discard response,
maximum-history root, high-ambiguity state, capacity failure, or batch appears.

## 8. Concrete counterexamples and required corrections

| Counterexample | Current result | Required result |
| --- | --- | --- |
| Raw selected count 182 compacted to canonical 181-row prefix with `compact_fit=false` | Normalizer can return `valid_input=true` | External fit certificate rejects/dispatches exactly |
| Active EXCLUDE atom with stored bit 31 | High bit is stripped before validation; input can pass | Reject stored high-bit mask |
| Active row with out-of-range/noncanonical `source_id` | Physical rectangle can pass | Validate canonical Source metadata before classifier use |
| Inactive row with nonzero counts or noncanonical semantic fields | Can pass if physical arrays are padded | Reject if claiming current-emitted storage canonicality |
| Unsatisfiable base plus scalar row | Full rectangle can be emitted | Intersect with explicit empty base; no verified worlds |
| Unsatisfiable base plus physical row | Whole input may be rejected | Same empty-base semantic result, not shape-dependent behavior |
| Broadcast-compatible malformed mask geometry | May broadcast instead of reject | Complete static shape validation |

Patch-ready promotion sequence:

1. Add one explicit integrated fragment certificate carrying accepted/history
   fit, current compiler fit, selected raw-count/width fit, all-false quotient,
   shared-base validity, frame satisfiability, and frontier bound.
2. Complete table shape and current-writer metadata validation. Preserve
   Source IDs as downstream gates but validate their canonical fragment.
3. Check original signed masks for low-25-bit confinement before EXCLUDE
   complement; require canonical null/padding values where current writers own
   them.
4. Pass `card_valid` and handle the unsatisfiable shared base explicitly with
   static device control and exact empty-world folds.
5. Independently review and extend the adjacent row reducer for
   polarity/classifier/kind/Source activation, negative retraction,
   Violation-over-Follow hierarchy, base intersection, and current/historical
   quantifiers; do not infer those properties from this normalizer review.
6. Add exhaustive reduced property tests and captured tests for ordinary and
   guarded Focused Clue, Good Touch duplicates, Save Principle, MCVP,
   Save-response Sources, play/discard constants, and negative Focused rows.
7. Add malformed tests for every row in the counterexample table, plus all
   five clauses, twenty atoms, four axes, repeated-card MATCH/EXCLUDE, zero
   masks, last-word padding, and raw-capacity failure.
8. Compare full per-rule/final Follow and Violation outputs against the
   protected selected/historical solvers across early/middle/late/max-history
   captured plans before any end-to-end or latency promotion.
9. Exercise eager/JIT parity, `vmap` at meaningful batch widths, heterogeneous
   ranks, fixed-shape no-recompile behavior, optimized HLO, and peak memory.

## Final disposition

The normalizer is a sound runnable prototype of the canonical direct-plus-one-
expected-true-DNF rectangle transform. The four passing tests are useful but
narrow component evidence, and two intended negative assertions are confounded
by an independently invalid activation mask. The executable input certificate
remains incomplete. An adjacent classifier composition now exists, but it is
outside this target verdict and needs its own review; the 4,096-tuple captured
normalizer test must not be described as reachable-world or selected-action
parity.

**Promotion verdict: REVISE.** Retain the component, repair the validator and
base/capacity boundary, then independently review and differentially test the
full Follow/Violation integration. This review supplies no finalist,
sub-second, batch, or production-suitable claim.
