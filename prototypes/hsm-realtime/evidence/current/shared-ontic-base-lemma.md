# Source proof candidate: one shared ONTIC physical base per selected call

Status: coordinator derivation, independently source/proof reviewed and passed
for supported, capacity-fit current roots; not yet prototyped or executed. The
claim is limited to supported archives and the current emitted selected-action
call graph at the audited snapshot. It is not a latency measurement or a
general `KnowledgeFrameTable` theorem.

## Result in one sentence

For every historical Mistaken root and the current selected root within one
evaluation request, the all-false physical feasibility relation is identical:
all exact roots use the selected outer observer's ONTIC frame, whose historical
domain factor is a superset of that observer's evidence-boundary domain and
therefore vanishes under intersection. The standard-copy rows are identical as
well. A replacement may consequently build one exact at-most-`25^4` base
relation and reuse it across every root and both Mistaken stages; root-specific
work is classifier evaluation, not physical solving.

## Authority, imports, and boundary

Canonical anchors are:

- `AUDIT` §§7.2--7.3, 7.5--7.8, 8.7--8.9, and 11 for observer preparation,
  ONTIC frame compilation, historical/current exact roots, and retained state;
- `replay/archive.py:158-197,398-498,573-724,726-882` for initial memory,
  draws/reveals, clue intersections, and Grounded Repair accumulation;
- `replay/projection.py:132-181,228-358` for outer evidence domains and the
  historical observer-safe tensor;
- `solver/plan_compilation.py:76-159,162-267` for ONTIC restrictions and
  standard-copy Cardinality rows;
- `history/interpretation.py:161-314,423-431` and
  `history/fixed_point.py:250-318` for historical root observer coordinates;
- `projections/selected.py:55-92` for the current exact ONTIC coordinate; and
- `rules/clues/branch.py:17-136` plus `solver/propagation.py:236-551` for
  post-clue/relationship constraints that disappear in the reviewed all-false
  projection.

This note imports:

1. the independently reviewed ONTIC frontier and current Cardinality-row proof
   in `frontier-cardinality-lemma.md`;
2. the independently reviewed all-false branch projection in
   `decision-branch-collapse-lemma.md`; and
3. the independently reviewed, correction-pending non-BRANCH Decision quotient in
   `all-false-decision-quotient-lemma.md` only for the final `25^4` evaluator
   consequence, not for the domain-sharing theorem itself.

## 1. Domains at the two coordinates

Fix one selected request with evidence/target boundary `B` and outer observer
`o=request.perspective_player`. For an evidence-born Stable Card `k`, define:

```text
E_B(k) = projection.card_identity_mask[k]
         # o's literal-or-remembered domain at B, intersected with Repairs at B

E_r(k) = projection.observer_identity_mask_by_boundary[r,o,k]
         # privacy-safe historical domain for the same observer o at r <= B
```

For any compiler-created frame `(r,o,ONTIC)`, the base restriction is:

```text
D_r(k) = E_B(k) AND E_r(k).
```

Unlike a non-ONTIC frame, the ONTIC compiler includes every card born by `B`,
not merely by `r`.

## 2. Same-observer evidence domains only narrow

### Lemma 1: `E_B(k) subseteq E_r(k)` for every `r<=B`

The subset is bit-mask containment. The proof exhausts the supported card
lifecycle at `r`.

1. **Unborn at `r`.** Literal state before birth admits the standard identity
   universe, subject only to Repairs already available at `r`. Later birth,
   clue evidence, visibility memory, and later accumulated Repairs can only
   intersect or replace that universe with the card's singleton visible
   identity. Hence the evidence-`B` domain is a subset. This also covers cards
   born after the historical root but included by the ONTIC compiler.
2. **Owned by `o` at `r`.** `E_r` is `o`'s literal domain intersected with
   then-available Repairs. If the card remains in `o`'s hand, every clue copies
   then intersects literal state and Repair accumulation only narrows it. If it
   leaves, play/discard records its revealed singleton; that identity was in
   every consistent earlier literal domain. Supported Grounded Repairs reject
   an empty accumulated mask and exclusion of physical truth, so they only
   narrow this nonempty supported domain. A malformed direct projection with
   `E_B=0` still satisfies the defensive subset equality.
3. **Visible in another hand at `r`.** The projection uses `o`'s remembered
   singleton installed at initial deal or draw. Cards never transfer between
   hands. Later clues cannot change remembered identity, and public departure
   records the same singleton. Repairs may only narrow it.
4. **Already in discard/firework at `r`.** Public departure has installed the
   same revealed singleton for every later boundary; only Repair intersection
   can narrow it.

`CardZone` has no other born-card case. The archive transition writers never
widen literal domains, never replace one remembered singleton with a different
identity, and accumulate Repair allowed masks by intersection and excluded
masks by union. Therefore `E_B(k) & ~E_r(k) = 0`.

This is an observer-legal evidence argument. It does not consult archive
Physical Truth Overlay values except through the visible/revealed memory events
already authorized by the replay model.

### Corollary 1: every selected-call ONTIC base domain equals `E_B`

By Lemma 1:

```text
D_r(k) = E_B(k) AND E_r(k) = E_B(k)
```

for every evidence-born card and every `r<=B`. Thus the complete base domain
matrix is independent of historical root boundary.

If `E_B(k)=0`, every root has the same empty physical relation. This preserves
the current fixed-evidence failure behavior instead of treating the degenerate
case as a reusable satisfiable base.

## 3. Historical and current exact roots use the same observer

The current selected solve explicitly chooses
`knowledge_frame_id(B,o,ONTIC)`.

Historical root storage sets `roots.observer` to the selected outer perspective,
not to the historical acting player. Mistaken evaluation selects the matching
`(root_boundary, roots.observer, ONTIC)` frame. Consequently every exact root
used by this call is one of the `(r,o,ONTIC)` coordinates covered by Corollary
1. Other compiler-created ONTIC observers exist as table rows but are not used
by this selected/historical exact path.

## 4. Copy constraints are also root-invariant

The sole Cardinality writer emits, for every `r<=B` and identity `q`, one row on
`(r,o,ONTIC)` with:

```text
members       = every card born by evidence boundary B
identity_mask = singleton(q)
minimum       = 0
maximum       = standard deck copy count[q].
```

Only `frame_id` differs across root boundaries. Member cards, masks, and bounds
are identical. Exact matching sees the same `card_valid` set and same base
domains after Corollary 1, so its complete physical-model relation is identical
for every exact root.

At the reviewed all-false branch coordinate, every counterfactual Post-Clue
restriction and every relationship package is inactive under its true-only
clue Guard. Current Predicate Formulas have no writer. Therefore no
root-specific Source or relationship constraint changes this physical base.
This final all-false consequence assumes accepted-plan compiler fit: every
published relationship package has its non-null Guard. The domain and copy-row
equality itself does not depend on relationship rows, but the specialization
validator must reject a capacity-truncated orphan package before reusing the
base in an all-false evaluator.

### Theorem 1: shared all-false physical relation

Let `X_r` be the complete copy-respecting physical assignments feasible for
exact root `r` with every clue branch false. Then:

```text
X_0 = X_1 = ... = X_B = X_current =: X_shared.
```

The equality includes the empty relation. It is equality of complete correlated
physical models, not merely equality of independently supported domains.

## 5. Consequence for exact selected/historical evaluation

Root/action-specific Action Licenses still differ. Source activation also
changes between Mistaken stages, and Source-sensitive Save-response rows can
therefore change classifier truth. The theorem permits only this decomposition:

```text
once per selected evaluation:
    build X_shared from E_B domains and exact residual copy capacities

for each historical/current root and Source stage:
    evaluate that root/action's selected classifier formula over X_shared
    apply exact positive/negative classifier and Violation-over-Follow hierarchy
    reduce existential/universal output quantifiers.
```

It does not permit reusing a root's classifier result after its Source mask
changes, nor does it flatten the correlations inside license physical DNF.

After the non-BRANCH Decision quotient is independently confirmed, the reviewed
five-player frontier gives:

```text
|X_shared candidate universe| <= 25^4 = 390,625
packed universe width        = 12,208 uint32 words
one shared base mask         = 48,832 bytes.
```

This replaces up to `2B+1` repeated physical base solves under the two-stage
Mistaken specialization with one base construction. It does **not** by itself
bound the work to compile or evaluate all root-specific classifier formulas.

## 6. Cross-turn invalidation

The equality is within one fixed request. It is not a stale-cache theorem
across turns. A clue can narrow an outer-hand domain; play/discard can reveal a
card and shift the live frontier; a draw introduces a new Stable Card; a
Grounded Repair can narrow old evidence; generation/authority changes can
replace the request. Any of these changes `E_B`, residual copy capacities, or
the frontier mapping.

A retained implementation must either rebuild the small shared base each turn
inside the timed boundary or prove exact dependency-based invalidation for:

```text
(generation, outer observer, evidence boundary,
 all evidence-born E_B domains, card-valid set, copy maxima).
```

An unchecked hash or turn number alone is insufficient.

## 7. Schema and call-graph limits

The theorem does not cover:

- a low-level caller selecting an ONTIC observer other than `o`;
- non-ONTIC chronological Knowledge frames, whose reviewed ambiguity frontier
  can include two hands and whose base domains genuinely vary by boundary;
- arbitrary optional assumed-card domains that expand the valid-card set;
- a future Cardinality writer with different members/bounds by root;
- an all-false-active, Source-dependent, or Decision-dependent feasibility row;
- a positive-minimum Meaning Constraint excluding the all-false world; or
- `history.within_capacity=false`, a non-atomic accepted clue package, or any
  other malformed/capacity-truncated compiler output.

Every such shape needs explicit specialization rejection or an equally exact,
hard-bounded fallback. The general schemas are more expressive than the current
emitted fragment.

## 8. Required falsification and prototype gate

Before promotion beyond `CONCEPTUAL`:

1. independently re-trace root observer assignment and every exact frame lookup;
2. prove the domain-subset law from each archive transition writer, including
   pre-birth rows, failed plays, draw, final round, and late Repairs;
3. capture reachable five-player requests and compare all `(r,o,ONTIC)` base
   domain matrices, valid-card sets, residual capacities, satisfiability, and
   supported domains;
4. include rejected inconsistent Repairs plus malformed/direct empty outer
   domains, without describing the former as a supported transition;
5. compare one shared-base evaluator with separately solved protected roots for
   every boundary and both Mistaken Source stages;
6. inject other-observer frames, arbitrary assumptions, generalized
   Cardinalities, and all-false-active constraints and require rejection;
7. measure one base build, classifier-only root scans, complete two-stage
   history work, batch widths, and memory separately; and
8. preserve root-specific classifier, Source, capacity, Mistaken, and work
   outputs exactly where they are part of the declared contract.

## Present funnel verdict

`CONCEPTUAL`, independently source/proof reviewed for the capacity-fit current
fragment but pending runnable differential evidence. If validated, this is the
central reuse law for the proposed exact root evaluator: history grows the
number of classifier queries, but not the physical base relation or its
ambiguity width.
