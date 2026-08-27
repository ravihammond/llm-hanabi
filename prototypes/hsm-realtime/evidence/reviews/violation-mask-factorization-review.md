# Independent review: Violation-mask factorization

Date: 2026-08-26

Reviewer: `/root/causal_epoch_review`, independent of the coordinator author

Execution: protected-source and test inspection only. No Python, JAX, or tests
were run. No protected file was modified.

## Promotion verdict

**REVISE.** The central factorization is source-correct for the current,
capacity-fit, canonical selected/historical writer fragment at one fixed
observer/evidence coordinate. In particular:

- a clue root has at most the three Violation classifiers
  `FOCUSED_CLUE`, `GOOD_TOUCH`, and `MCVP`;
- a play/discard root has at most `PLAY_RESPONSE`, `EARLY_GAME`, and
  `TRASH_BEFORE_CHOP`;
- every current Source-sensitive Violation row is a positive
  `PLAY_RESPONSE` Save-response row;
- all Save-response rows owned by one canonical clue Source have the same
  Stable focus card and may be ORed into one root-independent physical mask;
  and
- the draft's pointwise classifier, hierarchy, and universal-mask algebra is
  correct.

The draft nevertheless needs four correctness corrections before it can serve
as an implementation specification:

1. reserve fixed action-kind channel IDs even when a base mask is zero;
2. gate padded/non-evaluable roots before publishing satisfiability or
   universal masks;
3. replace the generic capacity/orphan sentence with the concrete validator
   below and preserve the fixed-point no-positive/control branches; and
4. label the displayed bytes as logical retained-mask payload, not peak memory,
   and state how mask construction and compiled allocation avoid or detect a
   hidden `[H,S,W]` value.

These are specification defects, not a refutation of the narrow algebra. The
candidate remains **CONCEPTUAL**: this review is neither runnable differential
evidence nor performance approval.

## Authorities independently reread

I inspected the following current owners directly:

- classifier IDs and the complete rule call graph:
  `rules/meaning.py:11-22`, `rules/clues/action_plan.py:130-249`, and
  `rules/play_discard/plan.py:179-284`;
- clue Action License writers:
  `rules/clues/licenses.py:19-111`,
  `rules/clues/good_touch.py:21-32,262-408`,
  `rules/clues/save_principle.py:26-173`,
  `rules/clues/mcvp.py:16-62`, and
  `rules/clues/license_storage.py:11-101`;
- focused output and interpretation storage:
  `rules/clues/outputs.py:28-60,131-419,422-483` and
  `rules/clues/output_storage.py:12-179`;
- resolved play/discard and historical Save-response writing:
  `rules/play_discard/classification.py:48-145`,
  `rules/play_discard/plan.py:22-176,209-284`, and
  `solver/action_licenses.py:11-190`;
- canonical Source installation, chronological accepted-root emission, and
  Source availability:
  `history/source_graph.py:48-98`,
  `history/interpretation.py:317-436`,
  `solver/solve.py:452-497`, and `solver/predicates.py:48-68`;
- fixed-point control and publication:
  `history/fixed_point.py:82-239,242-469`;
- Source lifecycle geometry:
  `history/source_advancement.py:87-121,300-456`;
- row activation, retraction, hierarchy, and world folding:
  `solver/activation.py:421-507`, `solver/hierarchy.py:22-41`, and
  `solver/fold.py:42-91`; and
- the capacity and logical-memory qualifications in `AUDIT` §§7.5-7.6
  (`1960-2049`, `2194-2272`) and §§10.1-10.7 (`3594-3890`).

I also inspected the relevant source-level scenarios in
`test_workflow_scenarios.py:777-937,1250-1383,1430-1580,1720-1752` and the
five-player topology/capacity assertions in `test_capacity_proofs.py:18-100`.
Those scenarios cover representative direct clues, Saves, MCVP, Early Game,
Trash Before Chop, response output, and fixed-point parity. They do not prove
the factorization, maximum writer census, multiple Save rows per Source,
capacity-orphan behavior, streamed layout, or `H=S=72` behavior.

`AUDIT:137-140,4580-4586` is decisive for the boundary of every result below:
current exactness is conditional on represented capacities, while the public
selected result does not expose all internal capacity statuses. Logical array
payload is not XLA peak memory (`AUDIT:3594-3600,3881-3890`).

## Claim-by-claim disposition

| Claim | Verdict | Finding |
| --- | --- | --- |
| At most three nonzero Violation classifiers per clue root | **PASS** | The complete current clue license call graph emits Violation only for `FOCUSED_CLUE`, `GOOD_TOUCH`, and optional `MCVP`; `SAVE_PRINCIPLE` is Follow-only. |
| At most three nonzero Violation classifiers per play/discard root | **PASS** | The supplied five-family Violation vector is nonfalse only for `PLAY_RESPONSE`, `EARLY_GAME`, and `TRASH_BEFORE_CHOP`; Save responses add only positive `PLAY_RESPONSE`. |
| One root-independent `S_s(x)` per canonical clue Source | **PASS, qualified** | Exact at one fixed compiled observer/evidence coordinate when output/interpretation pairing and canonical nonliteral Source invariants fit. It is not cross-turn or cross-observer stable. |
| Stable Card, not slot, owns response eligibility | **PASS** | The writer locates the interpretation's Stable Card in the response hand and derives that turn's Play action. Slot identity alone is unsound after shifts. |
| Multiple focused interpretations/outputs for one Source combine by OR | **PASS, qualified** | Every focused interpretation from one clue shares that clue's Source and Stable focus card. Include only the three Save meanings and copy each paired output's exact gate. |
| Negative rows and per-classifier retraction are preserved | **PASS** | Current negative Violation rows occur only in `FOCUSED_CLUE`; `B=(OR positive) AND NOT (OR negative)` is exact. There is no negative `PLAY_RESPONSE` row. |
| Per-rule and final universal masks are exact | **PASS, with root gate correction** | Quantify over the shared exact feasible bitset, apply final OR pointwise before universal reduction, mask tail bits, and force non-evaluable roots to false. |
| `H=S=72` arithmetic | **PASS** | The stated mask payload and direct `H*S*W` arithmetic are numerically correct. They are not total work or peak memory. |
| No hidden `[H,S,W]` | **REVISE** | The proposed scan has no algorithmic need for that retained tensor, but mask construction and compiled allocation are unspecified; only HLO/buffer evidence can establish physical non-materialization. |
| Capacity-truncated/orphan cases are excluded exactly | **REVISE** | The draft names them but does not define a sufficient check. There are concrete partial-row and orphan-output behaviors below. |
| Chronological card-accumulator strengthening | **PASS, qualified** | It exactly removes the `H*S` eligibility product for any supplied fixed Source-cut stages, under the canonical invariants below. It does not prove that two Source cuts suffice for the whole fixed point. |

## 1. Complete Violation-writer census

### Clue roots: PASS

`compile_clue_action_plan` calls exactly four Action License families:

1. `append_focused_clue_licenses` emits ordinary positive Follow/Violation
   rows and guarded positive Follow/negative Violation rows, all under
   `FOCUSED_CLUE` (`licenses.py:36-111`).
2. `append_good_touch` emits one positive Follow family and positive Bad Touch
   or duplicate Violation rows, all under `GOOD_TOUCH`
   (`good_touch.py:329-408`).
3. `append_save_principle` emits only positive `SAVE_PRINCIPLE` Follow rows
   (`save_principle.py:97-132`).
4. `append_mcvp` emits one of a positive Follow or positive Violation under
   `MCVP` when the static option is enabled (`mcvp.py:36-62`).

Tempo writes output evidence, not an Action License. The clue context is valid
only for action IDs in the clue interval (`clues/context.py:153-192`), so these
rows cannot coexist at the selected root with a selected play/discard action.
The clue-side classifier bound is therefore exactly the stated three for the
current call graph.

### Play/discard roots: PASS

`append_play_discard_action_plan` supplies classifiers in this order:

```text
PLAY_RESPONSE, PROMPT_RESPONSE, FINESSE_RESPONSE,
EARLY_GAME, TRASH_BEFORE_CHOP
```

but its Violation vector is:

```text
play_violation, false, false, early_violation, trash_violation
```

(`play_discard/plan.py:243-276`). Prompt and Finesse can contribute Follow but
not Violation. `_append_source_save_response_licenses` emits only positive,
`PLAY_RESPONSE`, `VIOLATION` rows (`plan.py:83-104,171-175`). A clue action is
outside the play/discard ID interval, while Save-response validity requires its
derived Play action to equal the selected action (`plan.py:35-52`). Thus the
play/discard-side bound is also exactly three.

Repository-wide inspection found no fourth current Action License writer. This
is a current emitted-row theorem, not a theorem of the generic nine-classifier
schema.

### Required channel-layout correction

The sentence “retain actual classifier IDs so absent classifiers decode false”
is ambiguous in one correctness-critical case. Suppose a historical Play has
no Source-independent `PLAY_RESPONSE` Violation, but one active Save Source has
`S_s(x)=true`. If slots are allocated only from nonzero `B[r,c]`, there is no
`PLAY_RESPONSE` slot into which `source_v` can be installed, and the Source
violation is lost.

Use fixed action-kind channel identities, whether or not their base masks are
nonzero:

```text
clue root slots        = [FOCUSED_CLUE, GOOD_TOUCH, MCVP]
play/discard root slots= [PLAY_RESPONSE, EARLY_GAME, TRASH_BEFORE_CHOP]
```

Alternatively reserve a dedicated `PLAY_RESPONSE` slot before adding Source
contributions. Assert that the three IDs are distinct and scatter them back to
the nine-classifier public axis; every absent classifier decodes false.

## 2. Canonical Source mask and Stable-Card eligibility

### Source ownership and multiplicity: PASS under fit

`install_clue_sources` selects accepted clue transitions, compacts them once,
and writes one unique canonical Source ID per such transition. Every installed
row is nonliteral, with:

```text
source_transition_index = t
available_from_boundary  = t + 1
source_by_transition[t]  = s
```

(`source_graph.py:48-98`). No current transition owns two canonical Source
rows.

At a clue transition, `_append_focused_interpretations` may emit several rows:
ordinary Play/5-Save/2-Save/Critical-Save interpretations and guarded physical
variants. Every such row receives the same `source_by_transition[t]` and the
same `clue.focus_card_id`; its Decision and Guard are null
(`outputs.py:422-483`). The paired output writer also sets Formula and Guard to
null and stores at most one direct identity gate plus at most one referenced
physical predicate set (`output_storage.py:56-104`).

Define `I_s` to contain every valid focused interpretation for Source `s` whose
meaning is `FIVE_SAVE`, `TWO_SAVE`, or `CRITICAL_SAVE` and whose paired output
is valid. If `G_i(x)` is exactly the response gate constructed from that
interpretation/output pair, then:

```text
S_s(x) = OR_{i in I_s} G_i(x).
```

Several interpretations and several output rows do not invalidate this OR:
they all carry the same Source, classifier, license kind, positive polarity,
and Stable focus card. Ordinary and guarded Save conditions may overlap; OR is
idempotent. A Play focused interpretation is deliberately excluded even when
it shares the Source. A clue with no Save interpretation has `S_s=false`.

### There is no hidden root-local Save predicate: PASS

For each later root, `_append_source_save_response_licenses` tests only:

- focused interpretation validity and nonnegative Source;
- membership in the three Save meanings;
- presence of the Stable focus card in the current hand; and
- equality between the selected action and the Play action of that current
  focus slot (`play_discard/plan.py:31-52`).

It then copies the Source and physical payload into a positive
`PLAY_RESPONSE` Violation and adds no required Source, Decision, or new Formula
gate (`plan.py:83-175`). Under canonical unique Stable-Card hand geometry,
“selected root is a Play of this Stable Card” is equivalent to the final two
writer tests. There is no additional root-dependent semantic condition.

At solve time, `_prepare_action_plan` retains a canonical nonliteral Source only
when its transition is strictly before the root and it is not disabled
(`solve.py:467-475`). `source_is_active` also checks its
`available_from_boundary` against the root ONTIC frame boundary
(`predicates.py:55-68`); for the canonical `t+1` row this is the same `t<r`
condition. Consequently the exact contribution is:

```text
SRC_V(r,D,x) = OR_s(
    root_is_play[r]
    AND played_stable_card[r] == focus_stable_card[s]
    AND source_transition[s] < root_boundary[r]
    AND source_valid[s]
    AND NOT source_literal[s]
    AND NOT D[s]
    AND S_s(x)
).
```

The explicit `NOT source_literal` is a validator condition for this
specialization, not generic Source activation. Generic literal Sources ignore
the disabled mask in `_prepare_action_plan`; feeding one through the expression
above would be wrong. Current focused interpretations refer only to the
canonical nonliteral clue Sources.

### Stable Card versus slot: PASS

The current writer searches the response hand for the interpretation's Stable
Card and computes the response-time slot (`plan.py:33-40`). It never persists
the clue-time slot as response eligibility. An intervening play/discard and
draw can shift every slot while the Stable Card remains the same. Therefore an
`E[r,s]` keyed by clue-time or previously remembered slot is a direct
counterexample; Stable Card equality is required.

For malformed geometry containing the same nonnegative Stable Card twice in
one hand, equality alone differs from the writer, which selects the minimum
matching slot. Canonical replay uses unique physical Stable Card IDs. A robust
specialization should nevertheless validate unique in-hand Stable IDs or
derive the exact minimum-slot action as the writer does.

### Coordinate boundary

`S_s` is root-independent only after fixing generation, outer observer,
target/evidence boundary, topology/configuration, compiled plan, and the common
physical variable ordering. Later evidence can alter the old clue's domain,
focused output validity, and predicate sets. A different outer observer also
has a different projection. The draft correctly makes no append-stability
claim; this qualification must remain adjacent to every cache proposal.

## 3. Negative rows, hierarchy, and quantifiers

### Per-classifier retraction: PASS

For each Source-independent classifier, let `P[r,c](x)` be the OR of its active
positive Violation-row gates and `N[r,c](x)` the OR of its active negative
Violation-row gates. `activate_selected_action_licenses` computes exactly:

```text
B[r,c](x) = P[r,c](x) AND NOT N[r,c](x)
```

by separately scattering asserted and retracted rows and then taking
`asserted & ~retracted` (`activation.py:492-506`). The only current negative
Violation writer is the guarded `FOCUSED_CLUE` route. It is Source-independent.
No current negative `PLAY_RESPONSE` row exists, so:

```text
RULE_V[r,PLAY_RESPONSE] = B[r,PLAY_RESPONSE] OR SRC_V[r].
```

needs no subtraction term. Retraction must occur pointwise before world
quantification; subtracting a universal negative fact afterward is not exact.

### Hierarchy and universal reduction: PASS

The final hierarchy is pointwise OR over classifier Violation
(`hierarchy.py:22-40`). The selected world fold intersects each rule and final
Violation across every verified world, with empty folds initialized false
(`fold.py:42-91`). For a valid/evaluable root the bitset equations are therefore:

```text
sat = ANY(X_shared)
universal_rule[c] = sat AND NOT ANY(X_shared AND NOT RULE_V[c])
final_v = OR_c RULE_V[c]
universal_final = sat AND NOT ANY(X_shared AND NOT final_v)
```

The final universal cannot be replaced by OR of the per-rule universals. With
two feasible worlds, classifier `a` true only in the first and classifier `b`
true only in the second, final Violation is universal while neither classifier
is universal. The draft correctly performs the pointwise OR first.

### Required root and tail gates

`_evaluate_historical_roots` leaves a padded/invalid root or a root without its
ONTIC frame at all-false outputs (`fixed_point.py:256-333`). Because the static
representation retains all `H=72` slots, the draft's unqualified
`sat[r]=ANY(X_shared)` would mark such a slot satisfiable. Patch the equations:

```text
root_evaluable[r] = historical_root_valid[r] AND ontic_frame_exists[r]
sat[r] = root_evaluable[r] AND ANY(X_shared)
universal_*[r] = sat[r] AND ...
```

Also mask the last word after every complement. Here
`390625 = 12207*32 + 1`; only one bit in word 12,207 is semantic. The draft
already calls this out, and the implementation must make it an invariant.

### Preserve the no-positive-license control branch

`resolve_mistaken_actions` executes zero pass bodies when no valid positive
historical Violation license exists (`fixed_point.py:358-390,440-452`; `AUDIT`
`1960-1975`). In that branch it publishes empty disabled Sources and empty
Mistaken Actions with capacity true; it does not discover a latent selected-root
fit failure. An integrated mask evaluator may precompute inert data, but must
not publish a synthetic equality-pass proof or change this control/capacity
behavior. The factorization lemma should import this branch explicitly from the
reviewed causal-epoch result.

## 4. Concrete capacity and orphan attacks

The generic scope-validator bullets are directionally correct but not yet a
sufficient executable predicate.

### Counterexample A: valid interpretation with no output

`append_rule_outputs` is atomic: if either output or provenance capacity is
exceeded, it writes no output and returns output IDs `-1`
(`output_storage.py:38-50,164-179`). `_append_focused_interpretations` has a
separate capacity check and bases validity on the semantic opportunity, not on
the returned output ID. It can therefore write a valid Save interpretation
whose `output_start=-1` (`outputs.py:437-483`).

At a later matching Play, `_append_source_save_response_licenses` still regards
that interpretation as valid. `output_exists` is false, so it writes zero direct
predicates, zero predicate-set references, and null Formula, producing an
unconditional positive Source violation (`play_discard/plan.py:46-72,111-169`).

A factorizer that builds `S_s` only from valid outputs would omit this row and
differ from current capacity-failure behavior. A factorizer that treats the
orphan as a normal true gate would reproduce this accidental row but violate
the candidate's claimed fit-only proof. Reject the specialization before either
interpretation is possible.

### Counterexample B: partial resolved classification append

Clue `append_rule_licenses` is atomic on overflow, but
`append_classification_licenses` is not. Its `write` predicate checks remaining
destination slots without conjoining `within_capacity`; it can retain a prefix
of the true Follow/Violation contributions, saturate the count, and return false
(`solver/action_licenses.py:55-96`). The accepted-history fit bit records the
failure, but the malformed partial rows remain in the plan.

The classifier census still bounds the surviving IDs, but reconstructing the
intended full vector rather than the actually emitted prefix changes current
behavior. Reject on the accepted-plan fit bit or exactly replay partial writing
in a separately proved fallback.

### Counterexample C: root-local compact capacity

`_prepare_action_plan` independently checks selected raw row count against
`L_s=181` and direct physical width against four (`solve.py:477-497`; `AUDIT`
`3622-3636,3752-3760`). A play root can accumulate many historical Save-response
rows even though they collapse to one classifier mask. The replacement must
still preserve the documented current fixed-capacity qualification rather than
silently treating algebraic collapse as permission to accept an over-capacity
current plan.

Within a fixed-point pass, any evaluated root-fit failure globally gates the
proof mask empty and stops later passes; accepted-history `within_capacity` is
not conjoined into that state (`fixed_point.py:294-318,404-456`; `AUDIT`
`1964-1969,2005-2027`). These are distinct status channels.

### Minimum specialization validator

Before selecting the factorized path, require all of the following:

```text
accepted_fit := history.within_capacity

for every selected/evaluable root:
    raw selected Action License count <= 181
    every direct physical-predicate count <= 4

for every valid focused Save interpretation i:
    source_id is in range
    source is valid and nonliteral
    source_by_transition[source_transition] == source_id
    source_transition < evidence boundary
    available_from_boundary == source_transition + 1
    output_start is in range and points to a valid FOCUSED_MEANING output
    output Source, focus payload, and Save meaning agree with i
    Decision, Guard, required-Source count, and Formula are null as assumed

for every Source-sensitive selected row:
    classifier == PLAY_RESPONSE
    kind == VIOLATION
    positive == true
    its normalized physical gate belongs to exactly the corresponding S_s

writer census:
    no other Violation classifier, polarity, or dynamic gate is present
```

Also validate unique canonical Source ownership per clue transition and unique
Stable Card occupancy in each response hand. `accepted_fit` must include Source
installation, Source-view relationship fit, clue compiler fit, and play/discard
compiler fit as accumulated by `interpret_accepted_actions`
(`interpretation.py:338-435`).

If any check fails, use a separately qualifying exact fallback or reproduce the
documented capacity-failure branch. Merely returning “unsupported” is not exact
observable equivalence unless the final contract explicitly excludes that
represented state. A sub-second claim must include whichever fallback remains
reachable.

## 5. Five-player work and memory audit

The draft's arithmetic is correct:

```text
A = 25^4 = 390,625
W = ceil(A/32) = 12,208
H = S = 72

H*3*W*4 = 10,547,712 bytes
S*W*4   =  3,515,904 bytes
sum       = 14,063,616 bytes
five sums = 70,318,080 bytes

2*H*S*W = 126,572,544
```

`H=72`, five-player hand width four, `L_s=181`, and global card capacity 50
match `solver/capacities.py:110-115` and `AUDIT:3602-3636`. The displayed
14,063,616 bytes is only the logical payload of retained base and Source masks
at one coordinate. It excludes at least:

- channel IDs/validity, root geometry, Source metadata, and `E[H,S]`;
- `X_shared`, final/universal masks, construction workspaces, and any retained
  two-cut outputs;
- the `[H,W]` aggregation accumulator unless it aliases an output;
- compiler/runtime state and other HSM structures; and
- backend padding, liveness overlap, copies, and fragmentation.

Likewise 70,318,080 bytes is five times that mask subset, not a five-observer
cache peak. The wording must follow `AUDIT:3594-3600,3881-3890`: source shapes
establish logical payload, not XLA allocation or peak memory.

The `2*H*S*W` number is also not total kernel work. If the factor two counts a
select and an OR per `(r,s,word)`, say so; if it counts two Source cuts, name the
cuts. In either interpretation it excludes construction of `S_s` and `B`,
eligibility/active computation, hierarchy, universals, padding, and transfers.

### No hidden `[H,S,W]`

The algebra does not require a retained `[H,S,W]` tensor. A fixed Source scan
can update one `[H,W]` accumulator, and Source-mask construction can scatter or
segment rows directly into `[S,W]`. Base construction can similarly scatter
directly into `[H,3,W]`. A prototype must not form all root/Source broadcasts
while compiling those masks.

That is an algorithmic layout claim only. `source_mask[s,None,:]` inside an
unrolled/fused compiled loop does not by itself prove physical nonmaterialization.
Inspect optimized HLO/buffer assignment and measure peak device memory for the
actual batch to establish the systems claim.

## 6. Strengthening: chronological Stable-Card accumulator

### Verdict: PASS for supplied fixed cuts

The triangular eligibility matrix factors further in the current canonical
fragment. For any supplied `K` disabled-Source cuts, maintain:

```text
card_acc[K,50,W]
```

with this query-before-add scan over accepted transitions:

```text
card_acc = 0
for r in 0..H-1:
    # Query first: a Source born at r is unavailable to root r.
    played = played_stable_card[r]
    source_v[:,r,:] = WHERE(
        root_evaluable[r] AND root_is_play[r] AND 0 <= played < 50,
        card_acc[:,safe(played),:],
        0,
    )

    s = source_by_transition[r]
    add_ok = (
        s is in range
        AND source_valid[s]
        AND NOT source_literal[s]
        AND source_transition[s] == r
        AND available_from_boundary[s] == r + 1
        AND S_s has one validated focus Stable Card
    )
    for stage k:
        if add_ok AND NOT disabled[k,s]:
            card_acc[k,focus_stable_card[s],:] |= S_s
```

**Invariant.** Immediately before querying root `r`:

```text
card_acc[k,c] = OR S_s
  over canonical Sources s such that
      source_transition[s] < r,
      source_valid[s], not source_literal[s], not disabled[k,s],
      focus_stable_card[s] == c.
```

The empty accumulator establishes the base case. Query-before-add returns
exactly `SRC_V` for the Stable Card played by root `r`. The unique canonical
Source at transition `r`, if any, is then added to its one focus-card row and
establishes the invariant for `r+1`. Multiple Save interpretations are already
ORed inside `S_s`, and a clue Source with no Save mask adds zero. One Source per
transition follows from `install_clue_sources`; the `available_from=t+1`
relation makes the update order identical to current activation.

For `K=2`:

```text
K*(H+S)*W = 2*(72+72)*12,208 = 3,515,904
```

word-row gathers/updates, before predicate construction and reductions. The
carry payload is:

```text
K*50*W*4 = 2*50*12,208*4 = 4,883,200 bytes.
```

This removes the algorithmic `H*S` eligibility product and the separate
`E[H,S]` matrix. It trades the previous `[H,W]` accumulator for a 50-card carry
per supplied stage; live-output and aliasing still require compiled memory
evidence.

Two limitations must be written beside the strengthening:

1. It is exact for any already-specified fixed cuts. It does **not** prove that
   exactly two cuts suffice to resolve the nonmonotone Mistaken fixed point.
   The causal-epoch construction can request more cuts; its control theorem,
   not this mask lemma, owns that count.
2. A literal Source is a counterexample to the update gate because current
   literal activation does not obey the disabled mask or ordinary chronology.
   Malformed duplicate Source ownership or duplicate in-hand Stable IDs is also
   outside the induction. The validator above is mandatory.

## Patch-ready corrections

Apply these textual changes before prototype promotion:

1. In §3, replace dynamic/nonzero-derived channel allocation with the fixed
   clue and play/discard channel triples, or reserve `PLAY_RESPONSE` explicitly.
2. In §3, define `root_evaluable` and conjoin it into `sat` and every published
   universal result.
3. In §2, define `S_s` only from valid paired Save interpretations/outputs at a
   fixed coordinate; state the canonical nonliteral, unique transition,
   `available_from=t+1`, and Stable-Card-uniqueness assumptions.
4. In §6, replace “inspect emitted rows and explicit capacity status” with the
   minimum validator in this review. Import the no-positive and root-fit failure
   control branches explicitly.
5. In §4, rename “total masks” to “logical retained base-plus-Source mask
   payload,” list exclusions, and avoid any peak-memory implication.
6. In §§4-5, specify streaming construction of both `B` and `S`; require
   optimized-HLO/buffer evidence before claiming no materialized
   `[H,S,W]` allocation.
7. Add the chronological accumulator as an optional stronger aggregation
   corollary, parameterized by the number `K` of supplied Source cuts rather
   than assuming `K=2` globally.

## Required adversarial evidence before promotion

The existing prototype gate should additionally include:

- a Play with `B[PLAY_RESPONSE]=false` and only one active Save Source;
- ordinary and guarded 2-Save rows under the same Source, including overlapping
  and disjoint gates;
- positive and negative `FOCUSED_CLUE` rows active in the same world;
- the two-world hierarchy counterexample where final Violation is universal
  but no classifier is universal;
- padded roots, a missing ONTIC frame, empty `X_shared`, and the one-bit final
  word;
- source transition `r` queried at root `r` versus `r+1` to catch add-before-
  query errors;
- a Stable Card whose slot shifts before response;
- invalid and literal Source rows, duplicate/malformed Source mappings, and
  duplicate Stable-ID geometry as rejection tests;
- output/provenance overflow producing an orphan interpretation;
- partial `append_classification_licenses` overflow;
- selected raw row count 180, 181, and 182 and direct physical width four/five;
- no-positive-license history and a root-fit failure on the attempted-pass
  branch; and
- dense `E` versus chronological-scan differential checks for random reduced
  instances and the full `H=S=72` shape.

Final disposition: **REVISE, retain as CONCEPTUAL, then prototype and obtain
independent differential, HLO/memory, and benchmark evidence.**

## Superseding narrow re-review of the revised candidate

Date: 2026-08-26

Execution: changed-proof inspection only. No Python, JAX, or tests were run.

### Superseding verdict: PASS for source/proof promotion

The revised `violation-mask-factorization-lemma.md` incorporates every
correctness-bearing patch requested above. The original **REVISE** disposition
is superseded by **PASS** for the narrow source/proof claim. This does not
promote the candidate beyond `CONCEPTUAL`: its own prototype, differential,
compiled-memory, and latency gates remain outstanding.

| Re-review obligation | Verdict | Revised location and finding |
| --- | --- | --- |
| Fixed channel slots | **PASS** | Lines 154-167 reserve the exact clue and play/discard triples even when `B` is zero, explicitly cover the Source-only `PLAY_RESPONSE` case, and scatter absent classifiers false onto the nine-row public axis. |
| `root_evaluable` and padding tail | **PASS** | Lines 184-202 conjoin historical-root validity with ONTIC-frame existence, gate `sat` and both universal results, preserve empty/padded roots, and mask all 31 nonsemantic final-word bits after complements. |
| Paired output definition | **PASS** | Lines 101-115 define `I_s` only from valid paired Save interpretations/outputs and explicitly identify the orphan-to-unconditional-row overflow counterexample. |
| Capacity/orphan validator | **PASS** | Lines 320-357 require the accepted-history certificate, root count `<=181`, physical width `<=4`, valid in-range pairing, canonical nonliteral Source ownership/availability, payload agreement, null gates, row census, and unique Stable Card geometry. Partial resolved-row writes and orphan outputs are explicit fallback triggers. |
| No-positive/root-fit control | **PASS** | Lines 353-357 explicitly preserve zero-pass/empty-proof no-positive behavior and evaluated-root compact-fit failure behavior. Because the specialization is selected only on accepted and root-local fit, all failure behavior remains the responsibility of the separately qualifying exact path rather than being silently normalized away. |
| Logical memory language | **PASS** | Lines 215-244 call the figures logical payload, enumerate the excluded state/workspace/backend effects, deny a peak-memory inference, and require optimized-HLO/buffer plus measured-peak evidence for physical nonmaterialization. |
| `K`-cut qualification | **PASS** | Lines 256-291 parameterize the scan by already supplied cuts and explicitly deny that this lemma proves two cuts sufficient for Mistaken resolution. |
| Chronological scan proof | **PASS** | Lines 246-291 use canonical one-Source-per-transition metadata, query before add, validate nonliteral Source availability at `r+1`, index by Stable Card, and state the exact accumulator invariant. No additional root-local current Save-writer condition is missing. |
| Arithmetic | **PASS** | `A=390625`, `W=12208`, the three mask payloads, five-copy payload, `2*H*S*W=126572544`, `K*(H+S)*W=3515904`, and `K*50*W*4=4883200` for `K=2` are numerically correct. |
| Construction/no hidden `[H,S,W]` | **PASS as an algorithmic claim** | Lines 242-244 and 312-318 require direct streamed/segmented construction of `B` and `S_s` and retain compiled buffer inspection as a future evidence gate. |
| Adversarial test list | **PASS** | Lines 359-387 include every requested Source-only, negative-row, empty/padded, chronology, Stable-Card, malformed, capacity-boundary, no-positive, dense-versus-scan, HLO/memory, and integrated benchmark case. |

### Chronological-scan induction rechecked

For every supplied cut `k`, immediately before transition/root `r`, the revised
`card_acc[k,c]` contains exactly the OR of masks from valid, canonical,
nonliteral Sources born at transitions `<r`, active at cut `k`, and focused on
Stable Card `c`.

- The zero accumulator establishes the `r=0` case.
- The query is gated by `root_evaluable`, Play kind, and a valid played Stable
  Card, so gathering its card row is exactly the Source part of that root's
  `PLAY_RESPONSE` Violation.
- The update occurs after the query and admits only the unique canonical Source
  mapped from transition `r`, with `source_transition=r` and
  `available_from_boundary=r+1`; it therefore establishes the invariant for
  `r+1` without making the Source visible to its own root.
- Multiple Save interpretations are already ORed into `S_s`, repeated clues on
  the same Stable Card combine idempotently, and disabled/invalid/literal
  Sources contribute nothing under the specialization validator.

This proves the `O(K(H+S)W)` aggregation structure for supplied fixed cuts. It
does not establish the number of cuts required by another fixed-point
scheduler, mask-construction cost, compiled allocation, or wall-clock latency.

### Non-blocking notation corrections for the prototype owner

No proof blocker remains, but two illustrative lines should not be copied
literally into code:

1. `AGGREGATE_SOURCE_V` returns `source_v[K,H,W]` at lines 296-302, while
   `EVALUATE_HISTORICAL` accepts `source_v[H,W]` at lines 304-309. Either call
   the evaluator once per `k` with `source_v[k]`, or make its input/output carry
   the leading `K` axis explicitly.
2. Lines 229-236 use `2*H*S*W` for a two-cut comparison. Treat each counted item
   as a composite conditional select/OR update. If counting elementary select
   and OR instructions separately, an additional constant factor is required;
   this does not change the bound or any mask arithmetic.

Final superseding disposition: **PASS for the corrected narrow lemma; retain
`CONCEPTUAL` until the listed runnable and independent evidence gates pass.**
