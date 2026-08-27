# Source proof candidate: current Action Licenses normalize to four-axis boxes

Status: coordinator derivation, independently source/proof reviewed and passed
for capacity-fit current-emitted rows, with three nonblocking review
clarifications integrated; not yet prototyped or executed. This is a structural
statement about current selected/historical Action License rows after the
all-false/physical-frontier reductions. It is not a query algorithm, latency
result, or theorem about every schema-valid plan.

## Result in one sentence

Every current selected Action License condition is either constant or the union
of at most five Cartesian rectangles over the at-most-four ambiguous ONTIC
physical cards: direct license predicates are conjunctions of unsigned unary
membership tests, each license references at most one signed physical DNF set,
that set has at most five clauses, and Predicate Formulas are never emitted.
Clue rows are Source-independent; play/discard rows are constants except for
positive Source-sensitive Save-response Violations. The exact classifier can
therefore retain compact normalized rectangles instead of materializing one
`25^4` mask per license.

## Authority, imports, and scope

Canonical anchors are:

- `AUDIT` §§7.6--7.8 and §§8.7--8.9 for selected compaction, predicate-set
  evaluation, Action License activation, hierarchy, and folds;
- `rules/clues/license_storage.py:11-101` and its four callers for every clue
  license row;
- `solver/action_licenses.py:11-190` for resolved play/discard rows and narrow
  compaction;
- `rules/play_discard/plan.py:22-284` for Save-response rows;
- `rules/clues/output_storage.py:11-190`,
  `rules/clues/outputs.py:430-485`, and
  `rules/relationships/emission.py:510-772` for the fields copied by those Save
  rows;
- `rules/clues/physical.py:28-350` and
  `solver/predicate_schema.py:1-62` for canonical signed DNF construction;
- `solver/predicates.py:107-240` for direct conjunction and DNF truth; and
- `solver/activation.py:421-507`, `solver/hierarchy.py:22-41`, and
  `solver/fold.py:56-91` for exact classifier reduction.

The note imports the independently reviewed `n<=4` ONTIC frontier and branch
collapse. Its final four-axis specialization also depends on the unreviewed
non-BRANCH Decision quotient. The row-shape census itself does not.

## 1. Complete license-writer census

There are exactly three current routes.

### 1.1 Clue rule rows

`append_rule_licenses` is the only clue storage writer. Every caller supplies:

- a conjunction of at most the live/padded hand width of `(Stable Card,
  identity mask)` membership predicates;
- either no physical set or one `physical_predicate_set_id`;
- `physical_predicate_set_expected=true` whenever that set is present;
- no Decision, Guard, Source, required Source, or Predicate Formula reference.

The four caller families are:

| Family | Polarity and kind | Physical shape |
| --- | --- | --- |
| Focused Clue | ordinary positive Follow/Violation; per-DNF positive Follow paired with negative Violation | one focus-card mask or one DNF set |
| Good Touch | positive Follow/Violation | conjunction of at most five card masks, often one or two |
| Save Principle | positive Follow | one focus-card mask or one DNF set |
| MCVP | positive Follow or Violation | constant |

`append_focused_clue_licenses` is the only current negative-row producer. For
each physical-set row it emits a positive Follow and a negative Violation in
the same `FOCUSED_CLUE` classifier. No negative Follow is emitted.

### 1.2 Resolved play/discard rows

`append_classification_licenses` receives five already-resolved rule Follow
bits and five Violation bits. It stores only true contributions, all positive,
with canonical null references and no physical condition. These rows are
constants over physical worlds.

### 1.3 Historical Save-response rows

`_append_source_save_response_licenses` emits only positive
`PLAY_RESPONSE` Violation rows. A row has one historical Source and copies:

- at most one direct focus-card identity mask;
- the focused output's physical-set references; and
- the focused output's Formula reference.

The sole focused-interpretation writer stores `decision_id=-1` and
`guard_id=-1`. Every current output writer stores `formula_id=-1`. Focused
direct output storage accepts one predicate-set ID and writes count zero or one.
Therefore every current Save-response license has one Source, no Decision or
Guard, no Formula, and at most one true-expected physical DNF set.

## 2. Physical-set shape

A valid `PhysicalPredicateSetTable` row is:

```text
OR over at most MAX_PLAYERS=5 active clauses
    AND over at most (MAX_PLAYERS-1)*MAX_HAND_SIZE=20 active atoms.
```

Each atom names one Stable Card, one 25-bit identity mask, and polarity:

```text
MATCH:   identity(card) belongs to mask
EXCLUDE: identity(card) does not belong to mask.
```

`compile_clue_physical_semantics` and `_append_physical_predicate_sets` are the
only current physical-set writers. They pack exactly this signed DNF. No set
contains a cross-card primitive other than conjunction of its unary atoms;
correlation is retained by the common clause rather than by independent
supported-domain union.

## 3. Exact rectangle normalization

Fix the shared ONTIC base coordinate. Let the ambiguous frontier Stable Cards
be padded as `u[0..3]`; every other valid card has a singleton identity or the
base is empty.

Normalize one signed DNF clause as follows:

```text
allowed[j] = all 25 identities for j=0..3
clause_live = true

for each active atom (card c, mask M, polarity p):
    if c is frontier axis j:
        allowed[j] &= M                  if p=MATCH
        allowed[j] &= FULL25 XOR M       if p=EXCLUDE
    else:
        t = singleton_identity(c) in M
        t = NOT t                        if p=EXCLUDE
        clause_live &= t

drop clause if not clause_live or any allowed[j] is empty
otherwise emit rectangle allowed[0] x ... x allowed[3].
```

Repeated atoms on one card are exact intersections. Fixed-card atoms become
constants. Each surviving clause is therefore one Cartesian rectangle, and a
physical set is the union of at most five rectangles.

Normalize a license's direct predicate conjunction the same way, starting one
rectangle `direct[0..3]`. Traverse exactly the stored
`physical_predicate_count` prefix; do not reconstruct it by filtering zero
card/mask pairs. Every active card must be evidence-born and either fixed or a
frontier axis, and every mask must be confined to the low 25 bits. A zero mask
has current false behavior and makes the rectangle empty. An out-of-range active
card is clipped by the current evaluator rather than intrinsically false, so
the specialization must reject that malformed prefix. Fixed-card failure
likewise makes the license empty. If there is no
physical set, the license condition is that one rectangle. If it references a
true-expected set, intersect `direct[j]` into every normalized set clause. The
result remains a union of at most five rectangles.

### Lemma 1: normalization is pointwise exact

For every complete physical assignment `x` in the shared base:

```text
current_license_physical_gate(row,x)
  iff x belongs to at least one normalized rectangle for row.
```

**Proof.** On a complete assignment the current possible/proven DNF truth
coincides. MATCH and EXCLUDE have exactly the membership truth above. Grouping
same-card conjuncts by mask intersection preserves AND; converting fixed-card
atoms to constants preserves their truth; one rectangle is the Cartesian
semantics of the remaining per-axis conjunction; and retaining the clause list
preserves OR. Intersecting the direct conjunction into each clause is ordinary
distribution of `direct AND (clause_1 OR ... OR clause_m)`.

This proof assumes every referenced set has expected truth `true`, as all
current writers emit. A false-expected reference complements the entire DNF
and need not have a five-rectangle representation. This proof does not flatten
DNF clauses into independent marginal domains.
Each rectangle remains a complete correlated clause alternative.

## 4. Complete current row normal form

After Source activation at one root/stage, represent every selected row as:

```text
(valid, positive, kind, classifier_id,
 rectangle_count <= 5,
 rectangle_identity_masks[5,4]).
```

Rows with no physical condition use one full-universe rectangle. An inactive
Source gives zero rectangles. The current Predicate Formula table is empty, so
no residual Boolean formula field is required in this specialization.

At audited capacities:

```text
selected rows per root L_s <= 181
normalized rectangles per selected root <= 5*L_s = 905
rectangle payload at four uint32 masks <= 905*4*4 = 14,480 bytes
```

Metadata, validity, Source, classifier, and row offsets add bounded lower-order
storage. This compact relation describes conditions; it is not a materialized
truth mask for every rectangle.

The full plan's loose rectangle capacity is `5*L=99,310`. A practical evaluator
should normalize only valid rows or retain prefix offsets, but any compaction
or queue work required per turn remains inside the timed boundary.

## 5. Classifier algebra on rectangles

For classifier `c` and license kind `K`, define the union of its row conditions:

```text
POS[c,K](x) = OR condition(row,x) for positive rows
NEG[c,K](x) = OR condition(row,x) for negative rows
RULE[c,K](x) = POS[c,K](x) AND NOT NEG[c,K](x).
```

The current reducer is exactly this assertion/retraction rule. Hierarchy is:

```text
V(x) = OR_c RULE[c,VIOLATION](x)
F(x) = (OR_c RULE[c,FOLLOW](x)) AND NOT V(x).
```

Thus selected and historical outputs require existential/universal queries over
unions, differences, and complements of compact rectangle unions intersected
with the exact shared copy-respecting base. Rectangle normalization does not
by itself answer those queries; an exact dense bitset, MDD, frontier DP, or
bounded hybrid is still required.

The current fragment has additional exploitable structure:

- every clue row is Source-independent, so its classifier function is identical
  between Mistaken stages;
- play/discard constants are Source-independent; and
- only positive Save-response Violation rectangles disappear as Sources are
  disabled.

These facts explain the independently reviewed Source-antitone/two-pass result,
but do not license approximate deletion or independent per-card support.

## 6. JAX representation candidate

Use fixed arrays:

```text
rect_mask[L_s,5,4] uint32
rect_count[L_s] uint8
row_valid/positive/kind/classifier/source metadata
frontier_card_id[4] int32
fixed_identity[C] int8 plus fixed_valid[C].
```

Normalize with static scans over rows, five clauses, and 20 atoms. Mapping a
Stable Card to one of four axes can use four equality tests; no dynamic map or
host dictionary is required. `vmap` can batch games. Exact query backends may
stream rectangles, build root-level packed masks, or compile an MDD in a fixed
arena. Arena/queue overflow must choose another exact hard-bounded path, never
truncate clauses.

## 7. Schema and semantic limits

The specialization must reject or use an exact bounded fallback for:

- more than one referenced physical set per selected license;
- a physical-set reference whose expected truth is false;
- any non-null Predicate Formula;
- any non-null license Decision or Guard;
- required-Source conjunctions not reducible to a fixed row-enable bit;
- a physical primitive other than signed unary identity membership;
- more than five clauses or noncanonical atom prefixes;
- an active atom outside the evidence-born fixed/frontier cards or with bits
  above the 25-identity universe;
- an ambiguity frontier above four or a non-ONTIC selected root;
- capacity truncation; or
- any new Action License/output/predicate-set writer outside the census.

The general schemas admit multiple set references, formulas, and other gates
even though current writers do not emit them. Intended H-Group Meaning
Constraints also remain an unresolved authority gap. A compiler-fragment check
and a separately qualifying exact fallback are mandatory.

## 8. Required falsification and prototype gate

Before promotion beyond `CONCEPTUAL`:

1. independently repeat every license/output/predicate-set/formula writer and
   selected activation consumer census;
2. verify the sole negative-row and sole Source-sensitive-row claims;
3. exhaustively compare normalized rectangles with current direct/DNF truth on
   reduced complete assignments, including the exact declared direct-predicate
   prefix and repeated-card mixed-polarity atoms;
4. compare captured clue, play, discard, Save, Finesse, 2-Save, Good Touch,
   MCVP, and duplicate conditions at every root;
5. force all five clauses, all 20 atom slots, all four ambiguous axes, fixed
   true/false atoms, empty rectangles, and exactly 905 surviving rectangles;
6. inject formulas, multiple and false-expected set references, required
   Sources, non-null Decisions/Guards, invalid cards/masks, malformed prefixes,
   and overflow; require exact rejection/fallback;
7. compare dense-bitset, MDD, and exact frontier-query backends on the same
   rectangle IR; and
8. include normalization, compaction, Source-stage update, batch memory, and
   complete selected-path work in benchmarks.

## Present funnel verdict

`CONCEPTUAL`, independently source/proof reviewed for the capacity-fit current
fragment but pending runnable differential evidence. If validated, this normal
form is the compact semantic IR between incremental convention compilation and
the exact four-card query backend; it removes neither classifier quantifiers
nor the need for a complete physical witness by itself.
