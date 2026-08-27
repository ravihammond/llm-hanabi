# Source proof candidate: three-channel historical Violation masks

Status: coordinator derivation independently source/proof re-reviewed and
passed after the corrections below; not yet prototyped or timed. It is limited
to capacity-fit Action License rows emitted by the audited current
selected-action call graph after the reviewed all-false Decision quotients. It
is not a claim about arbitrary schema rows.

## Result in one sentence

For any historical action root, at most three fixed action-kind-specific
classifier-level Violation functions can be nonzero, and every Source-sensitive
contribution is a positive `PLAY_RESPONSE` Violation whose physical condition
can be compiled once per canonical clue Source. A chronological Stable-Card
accumulator then evaluates any supplied fixed Source cuts in `O(K(H+S)W)` word
gathers/updates rather than an `H*S` eligibility product.

## Authority and imports

Canonical anchors are:

- `AUDIT` §§7.5--7.8, §§8.7--8.9, and §§9.3--9.5 for selected compaction,
  historical solving, hierarchy, Mistaken stages, and capacity boundaries;
- `rules/meaning.py:8-23` for the nine stable classifier IDs;
- `rules/clues/action_plan.py:150-207`, `rules/clues/licenses.py:36-103`,
  `rules/clues/good_touch.py:262-418`,
  `rules/clues/save_principle.py:57-135`, and `rules/clues/mcvp.py:22-65`
  for every clue Action License family;
- `rules/play_discard/plan.py:22-176,179-284` and
  `solver/action_licenses.py:11-96` for resolved play/discard and historical
  Save-response rows;
- `solver/activation.py:421-507` and `solver/hierarchy.py:22-41` for exact
  assertion/retraction and Violation-over-Follow reduction; and
- `history/interpretation.py:317-436` and `history/fixed_point.py:242-333` for
  chronological root ownership and Source-cut evaluation.

The candidate imports four independently source/proof-reviewed results:

1. every current selected/historical license has null Decision and Guard;
2. the all-false projection and non-BRANCH quotient leave only physical `x`;
3. every root uses the same exact ONTIC physical base `X_shared`; and
4. every current license physical gate normalizes to at most five exact
   four-axis rectangles.

Those imports are recorded in `decision-source-collapse-review.md`. This note
adds only the classifier/Source factorization below.

## 1. Complete Violation-writer census

The nine classifiers are:

```text
FOCUSED_CLUE, PLAY_RESPONSE, PROMPT_RESPONSE, FINESSE_RESPONSE,
GOOD_TOUCH, SAVE_PRINCIPLE, MCVP, EARLY_GAME, TRASH_BEFORE_CHOP.
```

For a clue action, current writers can emit Violation rows only for:

```text
FOCUSED_CLUE  ordinary positive and physical-set negative rows
GOOD_TOUCH    positive Bad-Touch/duplicate rows
MCVP          one positive constant row when the option is enabled
```

`SAVE_PRINCIPLE` emits Follow only. A clue action cannot select a play/discard
classification or Save-response row because its canonical Action ID is outside
the play/discard range.

For a play or discard action, `append_classification_licenses` is called for
five families, but its supplied Violation vector can be true only for:

```text
PLAY_RESPONSE, EARLY_GAME, TRASH_BEFORE_CHOP.
```

The Prompt and Finesse Violation inputs are literal false. Historical
Save-response rows add only positive `PLAY_RESPONSE` Violations. A play/discard
action cannot select clue-owned rows at the same root because clue validity is
false for its Action ID. Therefore every root has at most three nonzero
classifier-level Violation functions.

This is a classifier-channel bound, not a three-license-row bound. Each channel
may still contain many positive rectangles, and `FOCUSED_CLUE` can contain
negative rows whose union retracts its positive union.

## 2. One physical condition per canonical Source

Fix one selected request coordinate, including outer observer and evidence
boundary. A historical clue transition owns at most one canonical nonliteral
Source row. Every Save-response license derived from one of that clue's focused
Save interpretations has:

- that same `source_id`;
- `PLAY_RESPONSE` and positive Violation polarity;
- the interpretation's deterministic Stable focus card;
- a null Decision, Guard, required-Source conjunction, and Formula; and
- a direct mask plus zero-or-one true-expected physical DNF set copied from the
  focused output.

Let `I_s` contain every valid focused interpretation for canonical Source `s`
whose meaning is Five-Save, Two-Save, or Critical-Save and whose paired output
is valid. Let `G_i(x)` be the exact direct-plus-predicate-set gate copied from
that pair. Define:

```text
S_s(x) = OR_{i in I_s} G_i(x).
```

Combining rows with OR is exact because they all assert the same
classifier/kind/polarity and have no other dynamic gate. If no paired focused
Save row belongs to `s`, then `S_s=false`. This definition applies only after
validating the capacity-fit pairing: current overflow can otherwise create a
valid Save interpretation with no output, which the response writer turns into
an unconditional row.

The response applies to root `r` exactly when all of these structural facts
hold:

```text
source transition(s) < root boundary(r)
root action is a Play
the Stable Card played by root r is source s's focused Stable Card
source s is active at the requested Source cut.
```

Encode the first three facts in a fixed Boolean eligibility matrix `E[r,s]`.
The last fact remains the dynamic disabled-Source mask. Stable Card equality,
not a hand-slot number, owns `E`: slots can shift between the clue and response.

### Lemma 1: Source response factorization

For any physical assignment `x` and disabled set `D`, the Source-sensitive
`PLAY_RESPONSE` assertion at root `r` is exactly:

```text
SRC_V(r,D,x) = OR_s (
    E[r,s] AND source_valid[s] AND NOT source_literal[s]
    AND NOT D[s] AND S_s(x)
).
```

**Proof.** `_append_source_save_response_licenses` filters focused
interpretations by historical Source, Save meaning, current hand membership,
and the play action for the focus slot. The writer copies the same Source and
physical payload into a positive `PLAY_RESPONSE` Violation. At solve time,
`_prepare_action_plan` additionally makes a Source active only before the root
boundary and when not disabled. OR-scattering positive rows is exactly the
expression above. Conversely every term comes from one current writer row, so
the expression invents no response.

## 3. Exact root factorization

For each root `r` and classifier `c`, compile `B[r,c](x)` from every
Source-independent positive and negative row through the current per-classifier
assertion/retraction rule. Reserve these fixed channel identities even when a
base mask is zero:

```text
clue root:         FOCUSED_CLUE, GOOD_TOUCH, MCVP
play/discard root: PLAY_RESPONSE, EARLY_GAME, TRASH_BEFORE_CHOP
```

This is correctness-critical: a Play root with no base `PLAY_RESPONSE`
Violation can still acquire that classifier from an active Save Source. Scatter
the fixed slots back to the nine-classifier public axis; all other classifiers
decode false.

Then:

```text
RULE_V(r,c,D,x) =
    B[r,c](x)                                      if c != PLAY_RESPONSE
    B[r,PLAY_RESPONSE](x) OR SRC_V(r,D,x)          otherwise

FINAL_V(r,D,x) = OR_c RULE_V(r,c,D,x).
```

No subtraction term is missing from the `PLAY_RESPONSE` equation: the complete
writer census contains no negative `PLAY_RESPONSE` row, and every
Source-sensitive row is positive. Other classifiers have no Source-dependent
row at all.

Define `root_evaluable[r]` as current historical-root validity conjoined with
the existence of its selected-observer ONTIC frame. For the common base
`X_shared`, the current historical outputs become:

```text
sat[r] = root_evaluable[r] AND ANY(X_shared)
universal_rule[r,c] = sat[r] AND NOT ANY(
    X_shared AND NOT RULE_V(r,c,D)
)
universal_final[r] = sat[r] AND NOT ANY(
    X_shared AND NOT FINAL_V(r,D)
).
```

This preserves empty-world and padded-root behavior, per-rule masks, negative
focused-clue retraction, Source activity, and final hierarchy. It is pointwise
mask algebra over complete correlated physical assignments, never a Cartesian
product of supported card domains. Mask the 31 nonsemantic bits in the last
word after every complement.

## 4. Fixed five-player representation envelope

For the reviewed padded physical universe:

```text
A = 25^4 = 390,625 assignments
W = ceil(A/32) = 12,208 uint32 words
H = S = 72 maximum historical roots/Sources
K_V = 3 stored Source-independent Violation channels per root.
```

If all root/source masks are retained, one observer/evidence coordinate has
this logical payload:

```text
base rule masks:   H*K_V*W*4 = 10,547,712 bytes
Source masks:      S*W*4     =  3,515,904 bytes
base-plus-Source masks:         14,063,616 bytes
```

Five copies of that payload are `70,318,080` bytes per game. Neither number is
peak memory: they exclude metadata, `X_shared`, aggregation/output buffers,
construction workspace, compiler state, backend padding, copies, and liveness
overlap. The integrated streaming design need not retain these arrays.

A direct two-cut triangular aggregation would perform at most:

```text
2*H*S*W = 126,572,544 uint32 select/OR updates
```

select/OR operations, plus `O(H*K_V*W)` hierarchy and universal reductions.
This is a comparison bound, not the preferred algorithm and not total work.

The bound eliminates neither mask construction nor semantic update work. In
particular, later observer evidence can change an old root's emitted conditions;
this note makes no cross-turn append-stability claim. A retained design must
either prove dependency-complete dirty recompilation or conservatively rebuild
affected masks inside the timed update boundary. Only optimized-HLO/buffer
inspection plus measured peak device memory can establish that compilation did
not materialize an `[H,S,W]` broadcast or other hidden temporary.

### Chronological Stable-Card aggregation

The independently reviewed Source writer gives the stronger exact structure:

```text
E[r,s] = root_is_play[r]
         AND played_stable_card[r] == focus_stable_card[s]
         AND source_transition[s] < root_boundary[r].
```

For any already supplied `K` Source-disabled cuts, scan accepted transitions in
chronological order with `card_acc[K,50,W]`. Query a root before adding the
Source born at that transition:

```text
card_acc = 0
for r in 0..H-1:
    played = played_stable_card[r]
    source_v[:,r,:] = WHERE(root_evaluable[r] AND root_is_play[r]
                                  AND 0 <= played < 50,
                              card_acc[:,safe(played),:], 0)

    s = source_by_transition[r]
    add_ok = valid canonical nonliteral s
             AND source_transition[s] == r
             AND available_from_boundary[s] == r+1
             AND one validated focus Stable Card
    for k in 0..K-1:
        if add_ok AND NOT disabled[k,s]:
            card_acc[k,focus_stable_card[s],:] |= S_s
```

Immediately before root `r`, the accumulator at `(k,c)` is exactly the OR of
`S_s` over active earlier Sources focused on Stable Card `c`. Query-before-add
enforces strict chronology. For `K=2`, the logical word-row bound and carry
payload are:

```text
K*(H+S)*W = 3,515,904 word gathers/updates
K*50*W*4  = 4,883,200 bytes of logical carry payload.
```

This removes the algorithmic `H*S` product. It does not itself prove that two
cuts resolve Mistaken Action; the separately reviewed Source-antitone theorem
owns that specialization and its preconditions. The scan works for any fixed
set of cuts supplied by another exact scheduler.

## 5. Static JAX dataflow candidate

```text
AGGREGATE_SOURCE_V(source_mask[S,W], source_metadata, root_metadata,
                   disabled[K,S]):
    card_acc[K,50,W] = 0
    for transition in fixed scan 0..H-1:
        query played Stable Card before adding this transition's Source
        conditionally dynamic-update one focus-card row for each cut
    return source_v[K,H,W]

EVALUATE_HISTORICAL(X[W], base_mask[H,3,W], channel_id[H,3], source_v[H,W]):
    install source_v into PLAY_RESPONSE channel by OR
    final_v = OR over the three valid channels
    universal channels/final = no X-bit outside each mask
    mask the 31 padding bits after every complement
    return exact root outputs
```

Both operations have fixed arrays and lower through `lax.scan`/reductions with
no Python or host control on the timed path. A game batch adds one leading axis
through `vmap`; whole-batch memory and makespan must be measured. Construction
must stream or segment rows directly into `B` and `S_s`, without explicitly
broadcasting an `[H,S,W]` tensor. A specialized layout may stream words or
roots, but it must reproduce the same algebra and include all
transfer/synchronization work.

## 6. Scope validator and counterexamples

Select this specialization only if the accepted-history capacity certificate
is true and every selected/evaluable root has at most 181 selected rows and
direct physical width at most four. Additionally require:

- each focused Save interpretation has an in-range valid paired
  `FOCUSED_MEANING` output;
- its Source is in range, valid, nonliteral, uniquely owned by one clue
  transition, mapped back by `source_by_transition`, and available exactly at
  `source_transition+1`;
- interpretation/output Source, focus, meaning, and physical payload agree;
- Decision, Guard, required-Source, and Formula gates are null as assumed;
- every Source-sensitive selected row is a positive `PLAY_RESPONSE` Violation
  and belongs to exactly its canonical `S_s`; and
- canonical response hands contain unique Stable Card IDs.

Reject this specialization or invoke a separately qualifying exact path if:

- output/provenance overflow can leave an interpretation without its output,
  resolved classification overflow can retain a partial prefix, or any other
  accepted-plan fit/orphan condition occurs;
- any Source-sensitive row is negative, is Follow, uses another classifier, or
  carries a nontrivial Decision/Guard/Formula/required-Source gate;
- a clue family emits another Violation classifier, or play/discard supplies a
  nonfalse Prompt/Finesse Violation;
- one canonical Source cannot be represented by the OR of its same-polarity
  response conditions;
- response eligibility depends on a slot without Stable Card continuity;
- the physical-only quotient, four-card frontier, shared base, or rectangle
  normal form validator fails; or
- a Meaning Constraint or future hierarchy changes the pointwise rule algebra.

Schema capacity alone does not guarantee the writer census. Preserve the
current no-positive-history branch (zero fixed-point passes and empty proofs)
and the evaluated-root compact-fit failure behavior. The prototype must inspect
emitted rows, reference pairing, and every explicit capacity status before
selecting the path.

## 7. Required independent review and prototype gate

Before promotion beyond `CONCEPTUAL`:

1. independently repeat every Violation writer and confirm the three channels
   for clue and play/discard roots;
2. repeat the Source-response writer/consumer census and prove or refute one
   canonical `S_s` mask plus Stable-Card eligibility;
3. exhaustively compare row-wise activation with the factorization on reduced
   plans containing positive/negative focused rows and multiple rows per Source;
4. differentially compare captured roots at both Mistaken stages, including a
   Source disabled after pass zero and a root whose final proof disappears;
5. include an empty base `PLAY_RESPONSE` slot supplied only by one Save Source,
   empty `X`, padded/missing-frame roots, all nine absent/present classifier
   slots, maximum `H=S=72`, maximum physical ambiguity, and the last-word mask
   of one;
6. test query-before-add at `r`/`r+1`, a shifted focus Stable Card, literal and
   malformed Sources, duplicate mappings/cards, orphan output/provenance,
   partial resolved-row writes, selected row counts 180/181/182, physical width
   four/five, no-positive history, and root-fit failure;
7. differentially compare dense `E[H,S]` aggregation with the chronological
   accumulator on reduced random instances and the full fixed shape;
8. inspect optimized HLO/buffer evidence and compare streamed,
   dense-broadcast, and any MDD implementation without algorithmically
   materializing `[H,S,W]` per game;
9. measure compilation, first call, warmed p50/p95/p99/max, five-observer cache
   memory, and batches `1,2,4,8,...`; and
10. integrate exact mask construction, evidence invalidation, current selected
    Follow masks, replay/update, and synchronization before any end-to-end claim.

## Present funnel verdict

`CONCEPTUAL`. If review and runnable evidence pass, this is the hard-bounded
historical classifier kernel for the integrated dense-mask candidate. It does
not by itself solve Turn-0 plan construction, old-root invalidation, current
Follow compilation, or the complete selected-action latency gate.
