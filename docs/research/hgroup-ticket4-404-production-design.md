# 4.04 production design: actor knowledge without world search

Design review, 2026-10-04. Requested scope: resolve the entire 4.04 design and
write the algorithm and code plan before further implementation.

**Status: the semantic contract and implementation decomposition are specified;
the general bounded evaluation kernel is not resolved. This is not a completed
production design or completion of 4.04.** In particular, an `EXISTS` node is
not an implementation of existential elimination. No implementation or tests
were run for this design review.

This document replaces scattered prototype next-step lists as the current
design synthesis. The master checklist remains authoritative. Work remains on
4.04; no later criterion or memory/speed gate is opened by this document.

## End-to-end implementation contract

The production interface should expose one calculation, with all semantic
preparation owned behind it:

```python
explain_discard(original_state, actor, receiver, action) -> Explanation
# Explanation.condition: exact predicate on the receiver's Stable Card IDs
# Explanation.complete: all required inputs and reductions were complete
# Explanation never uses the actor's actual hidden identities as knowledge.
```

The proposed execution is the following. These are module responsibilities,
not claims that the unresolved kernel already has an implementation:

```python
def explain_discard(original_state, actor, receiver, action):
    fields = actor_safe_conditional_view(original_state, actor, receiver)
    modes = prepare_original_S_P_N(fields)  # <= 11 modes per actor variant
    factors = compile_literal_copy_route_and_ledger_rules(modes)
    factors = add_deterministic_conditional_responses(factors)
    factors = add_retained_relationships(factors)

    # UNRESOLVED: exact allocated recurrence for all shared Route choices
    # and cross-identity constraints. No solver call or hand-world axis.
    knowledge = bounded_joint_projection(factors)

    inputs = derive_original_rule_inputs(knowledge, original_state, action)
    follow = apply_existing_complete_discard_rules(inputs)
    condition = nonempty_actor_knowledge(knowledge) & follow
    return Explanation(condition, complete=all_inputs_complete)

def retain_selected_discard(original_state, action):
    verdict = original_selected_verdict(original_state, action)
    for receiver in fixed_other_player_slots:
        explanation = explain_discard(original_state, action.actor,
                                      receiver, action)
        stage_receiver_condition(explanation, trusted=verdict.original_follow)
    condition_original_evidence_on_public_reveal()
    apply_real_public_transition()
    commit_atomically_with_original_verdict()
```

Independent receivers share the same original boundary. Deduction is enabled
only for accepted, originally trusted, complete actions. Public transition
semantics still apply to accepted convention violations. No staged deduction
may become an input to another receiver's explanation of this same action.

The architectural decisions are specific: conditional retained fields, one
original preparation, deterministic response compilation, common-choice joint
projection, existing rule composition, and one atomic selected update. The
missing item is also specific: the implementation of `bounded_joint_projection`
for the full supported grammar, plus a bounded lowering of the conditional
state it consumes. Giving that operation a name does not resolve it.

## The intended calculation

For each receiving player, derive one condition on that player's hidden cards:

```text
Original meanings + conditions under which those meanings hold
                         |
                         v
Actor knowledge as a function of the receiver's cards
                         |
                         v
Nonempty knowledge + existing complete discard rules
                         |
                         v
Condition on receiver cards under which the discard follows
                         |
                         v
Receiver's existing knowledge AND that condition
```

The receiver's cards remain symbolic throughout. We do not try candidate
receiver hands and run an actor solver for each. The actor's actual hidden
cards must not be used to establish what the actor knew.

The receiving player may see the actor's actual cards. That visibility belongs
to the receiver's own physical constraints, not to the actor-knowledge proof.

## 1. Retain conditional field values, not an opaque historical conjunction

The source audit refines the initial proposal. A single compatibility guard
attached to a raw meaning is insufficient. Model each retained semantic field
as a function of the actor-visible context. Call this structured conditional
state `Sigma`. For one symbolic receiver hand X, it includes:

```text
Sigma(X):
    variant owner and eligibility
    per-slot guard identity bits
    Good Touch membership, identity bits and evidence kind
    Route membership, focus identities and candidate eligibility
    original candidate IDs, order, windows and other retained payload
    retained relationship records
```

Unchanged values are constants. Context-dependent values refer to shared
Boolean/bitvector expressions over Stable Card identities. These are functions,
not an array indexed by complete receiver hands. Within a query, fix all outside
visible cards and leave the receiver's cards symbolic.

A false actual-view projection changes a field's value for that context. It
does not erase the expression for all other contexts. Conversely, retaining the
payload with unconditional membership would invent possibilities.

Two existing production controls demonstrate the distinction:

- A possible Alice R5 is excluded while Bob holds the sole R5. It must remain
  possible in an otherwise compatible context where Bob's card is B5.
- Two original strong promises exclude assigning R1 to both cards. When Bob
  publicly plays R1, that old exclusion must still exclude Alice's R1, even
  though R1 has become Trash and no longer consumes a useful-copy allowance.

For whole-variant cleanup, the exact update is receiver-dependent eligibility:

```text
eligible_new[v](X) = eligible_old[v](X)
                     AND exists A: ordinary_compatible_before_cleanup(v,X,A)
```

In the split R1/Y1 control, the R1 branch's eligibility is false when Bob holds
R1. Substituting Bob's public R1 reveal leaves that branch false after the useful
role expires. In the R5 control, the branch remains eligible when Bob's card is
B5. No joint historical actor-assignment constraint needs to be copied into
every future query to implement this particular cleanup operation.

Other fields need their own conditional values. `route_support` separately
narrows memberships, focus masks and candidate eligibility. Whole-variant
eligibility can remain true while one of those bits becomes false. Its Boolean
value cannot stand in for all these distinct updates.

The expression language needs constants, Stable-ID occurrence predicates,
Boolean/bitvector operations, and bounded mux/gather/scatter operations. Source
cohorts and old public parameters remain constants inside the expressions that
were derived from them. They are not recomputed from today's usefulness.
Intermediate quantified formulas require explicit scope and must lower through
the common exact kernel; retaining an `EXISTS` opcode does not implement it.

Use one retained relationship store, extended as necessary. Do not retain both
a dense occurrence table bank and an independent duplicate provenance store.
The node encoding and maximum pool size remain contingent on the kernel proof
in section 5; the existing four-word relationship records are not a proof that
this richer language fits.

### Why current-field omission is now unambiguous

Let `eval_x` evaluate all conditional fields at a fixed visible context x.
For a correctly lifted operation f, require the commutation property:

```text
eval_x(lift(f)(Sigma)) = f(eval_x(Sigma))
```

It follows by induction over ordinary Boolean/bitvector operations, muxes,
bounded loops, gathers and scatters. Exact semantic queries are prerequisites
of the induction, not supplied by the lemma. For the existing omission query Q:

```text
eval_x(lift(Q_omit_target)(Sigma)) = Q_omit_target(eval_x(Sigma))
```

Thus omission transforms **current retained output fields**. It never walks
inside a field's history expression to disable an old premise. Concretely:

```python
ordinary = prepare_original_conditional_fields(Sigma)
omitted = apply_existing_target_omission_to_current_fields(ordinary, target)
# Keep historical eligibility and unrelated field expressions unchanged.
# Replace the target guard with FULL and omit its own records where the
# existing promise/Route preparation prescribes that transformation.
```

This matches `promise_frames._frame_restrictions` replacing the target guard
and `promise_ledger` deriving omitted promises from the original current ledger.
Retained relationship records keep the same normal/omitted behavior as their
existing query consumers. There is no need to label every historical input
as causally omittable. Freezing the full old ordinary compatibility relation
into P/N, as the initial design contemplated, would impose extra restrictions.

This resolves the **omission specification** for a complete actor-safe
conditional state. It does not establish an allocated implementation of that
state, correctness of an incomplete producer, or the selector-elimination bound.

### Original producers and conditional allocation

Keeping old parent rows is insufficient if clue production already omitted a
child because it was impossible in the actual view. Preparation must turn that
feasibility test into a symbolic enabling condition on the child.

For each existing semantic recipe, derive its conditional validity and payload
from the original parent fields. Preserve overlapping valid alternatives. Do
not negate earlier alternatives merely to make them disjoint.

Clue fallback is **observer-wide**, matching
`clue_update.prepare_following_clue_variants`: if any participating parent has
a supported explanation, unsupported sibling parents are removed. Literal
fallback applies when that observer has no supported explanation. With parent
eligibility C, participation P and child validity V, the simultaneous update is:

```text
O[o] = OR_{u owned by o} (C[u] AND P[u] AND OR_g V[u,g])
child[v,g] = C[v] AND P[v] AND V[v,g]
carry[v] = C[v] AND NOT(P[v] AND O[owner[v]])
```

A separate fallback for every unsupported parent changes the convention.

Conditional allocation does not mean unioning all contexts' children into a
larger ordinary row bank. Lift the native fixed-row allocation itself:

```text
destination[i](X) = native_allocation_rank_and_free_slot(child[i](X))
output[k,field](X) = native_ordered_scatter_or_mux(
    child[i](X) AND destination[i](X)==k, payload[i,field](X))
```

One physical slot can denote different records in different contexts. Its owner,
payload, ancestry, membership and destination must move together. Variant merging
likewise needs pointwise equality of field values and the matching membership
remap; comparing expression-node IDs alone is not that operation. Native row
capacity bounds the number of outputs **per context**, not the expression size.

Admission and insertion must consume the same guarded child descriptions.
Failure must not publish a partially constructed family.

### Actor safety and what the lifting theorem does not prove

The invariant is about an actor-safe semantic record view, allowing consistent
row renaming. It is not equality of arbitrary shared-bank storage bytes. Two
underlying situations with the same public history and actor-visible cards must
produce equivalent actor knowledge even if other observers' private deductions
change global allocation or row sharing. Either prove that projection cancels
these storage dependencies, or construct the safe logical view before global
allocation. Substituting actual actor identities into leaked dependencies, or
existentially forgetting them without a knowledge proof, is not a solution.

Computational incompleteness is separate from impossibility. An incomplete
counterfactual query cannot make `eligible(X)` false and thereby become evidence
against X. Require a complete proof over the relevant domain; otherwise retain
the prior complete semantic state under the existing atomic failure policy and
apply the real public transition. This is failure handling, not permission to
claim an arbitrary truncation bound completes 4.04.

The safe direction of incomplete reasoning can be stated exactly. With
pointwise lower/upper bounds on actor nonemptiness H and counterexamples B:

```text
L_J = L_H AND NOT U_B
U_J = U_H AND NOT L_B
L_J <= (H AND NOT B) <= U_J
```

Receiver filtering could safely retain its prior possibilities intersected
with U_J; certifying Follow would require L_J. These are different operations.
In particular, broadening actor knowledge and then applying universal Follow
is unsafe for receiver filtering: an invented bad actor assignment can reject
a receiver possibility whose real actor knowledge fully justifies the action.
An unproved witness search failure also cannot prove actor knowledge empty.
Current overflow paths must preserve this unknown-versus-false distinction
when partial support arrays are cleared. A conservative inference feature
using these bounds is under discussion with the user; it is not authorized as
a replacement for the current exact acceptance criteria.

The lifting lemma preserves the specified state operations; it does not add
joint information those operations never retained. For example, two strong cards
with `{R1,Y1}` can have joint support `(R1,Y1) OR (Y1,R1)` in one unsplit variant.
Its eligibility and both marginals remain unchanged. Revealing the first as R1
requires the second to retain Y1 after R1 becomes Trash. Eligibility alone cannot
store that exclusion. This is a mathematical/source-level limitation, not an
executed reachable-history regression. Retained relationships still need their
own exact lifecycle; the conditional-field construction does not complete 4.05
or 4.06, or authorize silently assuming those inputs already exist.

## 2. Prepare the actor's knowledge once, symbolically

Let `X` denote receiver identities, `A` actor identities, and `z` original
Route/connector/outcome choices. Every output refers to the same X.

For each original actor variant v, prepare:

- **S:** ordinary semantic support, retaining the actor's meanings.
- **P[c]:** possible identities after the prescribed omission of card c's own
  meanings and local guard component.
- **N[c]:** identities in the corresponding original absence comparison, where
  no other independently positive source supplies that identity.

There is one ordinary mode and two modes per occupied actor slot: at most eleven
for a five-card hand. Each mode has its own complete witness; witnesses must not
be shared across independent modes or across different earlier-slot objections.
Within a mode, all constraints must use the same original choices z.

The input extractor belongs before `grouped_grounding._prepare_frame_choices`
and `_prepare_choice`. Their outputs have already selected or specialized
evidence. Actual-view SELF support is also too late to serve as the raw input.

Preparation order:

```text
literal actor domains + physical capacities excluding actor and receiver
    -> symbolic literal actor support L(X)
    -> original Route groups, candidate order and historical windows
    -> original selected-ledger restrictions and positive-source identities
    -> conditional-response restrictions, using L(X) where native rules do
    -> retained relationships and mode-specific omission constraints
```

Fixed outside hands contribute constants. Receiver contributions are occurrence
predicates. Raw strong flags, useful-copy floors, weak sources and original
eligibility must survive until the comparison is prepared. Reconstructing N
from already projected S is incorrect.

### Conditional responses are deterministic circuit operations

The independent source review resolves this part of preparation. Conditional
responses introduce no additional existential choices. All pending windows
read the same pre-response domains; newly imposed response restrictions do not
feed back into another window during this calculation.

For each retained response window r and original candidate position p:

```python
b[r,p] = retained[r,p] & possible_in_pre_response_domains(card[r,p], req[r])
a[r] = selected_and_present[r] & pending[r] & focus_compatible[r]
unique[r,p] = a[r] & b[r,p] & ~OR(b[r,q] for q != p)

required[c,j] = OR(unique[r,p] & req[r,j]
                  for r,p where card[r,p] == c)
enabled[c] = OR_j(required[c,j]) & (c != omitted_target)
local_after[c,j] = local_before[c,j] & (~enabled[c] | required[c,j])
strong_after[c] = strong_before[c] | enabled[c]
```

`possible_in_pre_response_domains` uses actor literal support with original raw
local restrictions for actor cards, symbolic actual identity for receiver
cards, and fixed visible identity for other cards. Preserve the native focus
compatibility and original membership gates. Multiple requirements for one
Stable Card are **unioned**, matching `conditional_finesse.required_card_masks`
and `promise_frames._frame_promises`; intersecting them changes semantics.

Prefix/suffix ORs compute uniqueness in linear window size. For R retained
windows this contributes O(R * H * 25) Boolean gates, with H <= 5. Ordered
waiting/blocker outputs retain their native candidate-order calculation.
The gates remain functions of the same original Route selectors. Projecting
each card's required mask independently would lose their correlation. This
bound removes a hypothetical response-choice product; it does not bound the
original Route-choice elimination.

## 3. Eliminate actor cards with fixed subset algebra

For the identity-local case, process the 25 identities. An occurrence U is the
subset of the actor's at most five slots carrying the current identity; M is
the subset already assigned by earlier identities. There are at most 32 subsets.

Every slot is absent, previously assigned, or assigned now, so there are at most
`3**H` pairs `(M,U)` per identity. This is 6,075 fixed transitions per mode at H=5.
These are slot subsets, not complete actor-hand assignments.

Each transition carries a Boolean formula in X and z. A forward tagged version
also obtains identity support without enumerating accepting paths:

```python
# E[M] is a formula for existence of a partial actor assignment.
# T[M,c,j] is a formula for such an assignment containing card c = identity j.
E[empty] = TRUE
T[:] = FALSE

for i in identities_0_to_24:
    next_E[:] = FALSE
    next_T[:] = FALSE
    for M, U in fixed_disjoint_subset_pairs:
        g = allowed_occurrence(mode, i, U, X, z)
        D = M | U
        edge = E[M] AND g
        next_E[D] |= edge
        next_T[D,:,:] |= T[M,:,:] AND g
        for c in fixed_actor_slots:
            if c in U:
                next_T[D,c,i] |= edge
    E, T = next_E, next_T

exists_root = eliminate_choices(E[occupied_actor_slots])
support_roots = eliminate_choices(T[occupied_actor_slots,:,:])
```

`allowed_occurrence` is a conjunction of explicitly prepared literal, physical,
useful-copy, supplier and relationship factors. Actor domains and occupied-slot
masks gate the fixed transitions. With nonlocal factors, M alone is insufficient:
their exact continuation state must also be carried. It is not justified to
reuse the 32-state bound for arbitrary retained Boolean conditions.

There is no hidden search inside the recurrence above. However,
**`eliminate_choices` is not yet an accepted implementation**. Section 5 spells
out the actual generic operation and why its current bound is inadequate.

## 4. Establish knowledge before applying priorities

For each v, let `active[v](X)` mean original eligibility AND nonempty ordinary
actor support. Empty actor knowledge must never prove anything by vacuity.

```python
has_actor = OR(active)

for v in original_actor_variants:
    for c in actor_slots:
        expendable[v,c] = public_trash OR (P[v,c] AND NOT N[v,c])
        known_in_v[v,c] = nonempty(S[v,c]) AND subset(S[v,c], expendable[v,c])

for c in actor_slots:
    known[c] = occupied[c] AND has_actor
    known[c] &= AND_v(NOT active[v] OR known_in_v[v,c])

preferred = lowest_slot_with(known)
if no_known_slot:
    preferred = existing_literal_chop

required_finesse = existing_same_card_universal_readiness_rule(...)

for a in fixed_canonical_play_and_clue_actions:
    established[a] = legal[a] AND admitted[a] AND NOT overflow[a]
    established[a] &= has_actor AND AND_v(NOT active[v] OR final_follow[v,a])
    if is_clue[a]:
        established[a] &= AND_v(NOT active[v] OR minimum_value[v,a])

actions_available = OR_a(established[a])
discard_result = existing_discard_rules_and_hierarchy(
    target, known, preferred, chop, required_finesse,
    early_game, actions_available, legality, overflow)
```

The reductions above are static Boolean reductions, not control-flow searches.
Any legitimate alternative reasons for one action are combined before reducing
its final Follow over interpretations. Early Game requires one fixed qualifying
action across interpretations, not a different action in each interpretation.

The readiness inputs need complete Route-candidate support and native readiness
composition. A raw Finesse flag is insufficient. Clue availability also includes
final admission and Minimum Value; actual-view availability cannot be broadcast
into the symbolic context. These input compilers remain necessary code work.

Preserve the native distinction between classification and diagnostics:
`known_trash_for_subject` establishes discardability within each variant, then
universally across active actor variants. Observer diagnostics instead union
comparison supports before computing diagnostic duplication. They must not be
collapsed into one indiscriminate reduction.

## 5. The remaining kernel problem, stated operationally

### Remove definitional choices before choosing an elimination scheme

The original symbolic prototype introduces more selector variables than the
native semantic problem always needs. Source review identifies the following
reductions. They are mathematical/source results, not executed compiler changes.

For a native Prompt stage with singleton required identity j, let C[p](X) be
original candidate eligibility, T[p](X) original attempt eligibility, and
M[p](A_j,X) mean that candidate p actually has identity j. Then:

```text
chosen[p] = C[p] AND M[p]
            AND AND_{q<p} NOT(T[q] AND M[q])
```

This chooses the first matching **attempt**, not the first eligible match. An
earlier matching position that has lost supplier eligibility blocks every later
choice; skipping it would change the native safe-prefix rule. Prefix playability,
historical distinctness and outcome restrictions still have to hold afterward.

The no-consumed-match premise has a native-chain derivation:
`connection_semantics.prerequisite_identities` creates singleton consecutive ranks
of one color. `route_prescriptions` copies those masks, and original Prompt
boards/windows are frozen before the next accepted transition. Earlier prescribed
ranks contribute to the stage board even when their stages are omitted. Before
each connector, the chain color's playable identity is that connector's required
identity, which the incidental prefix excludes. Thus earlier incidental cards
have other colors and earlier connectors have smaller ranks; neither can match
the current required identity. Arbitrary cross-color controlled Route records
do not acquire this invariant merely by fitting the storage format.

Further exact reductions with their premises are:

| Choice | Replacement and required premise |
| --- | --- |
| Historical prefix colors | The outcome is exactly the prefix's actual color set: m distinct played identities at one playable rank per color fill its size-m outcome. |
| Live prefix colors | The same reduction holds if every prefix card is promised and every allowed prefix identity is useful. Useful-copy uniqueness then supplies distinctness. Prompt kind alone does not prove this. |
| Designated Finesse / first visible supplier | Use the existing deterministic designation directly. |
| Auxiliary NAND selector | Use `NOT first_identity_present OR NOT second_identity_present`, retaining its cross-identity actor dependency. |
| Row selected by focus | Only when active row masks are disjoint and the focus restriction has not been omitted. |

The last restriction matters for P/N: omitting the focus permits different
connection rows for the same target assignment. Five Save and critical Save
can also overlap a connected Play at one focus identity. Hidden PLAY suppliers
need their own uniqueness proof; the word PLAY does not establish one.

Choosing Save everywhere is not a valid general replacement for those overlapping
rows. Conditional-response preparation is nonmonotone under domain widening:

```text
x literal identities: R1/G1
G2 focus alternatives: Play requiring Finesse x=G1, or critical Save
another conditional Finesse: sole original candidate x, requiring R1

choose Play: x's raw domain is G1; conditional response has zero candidates
             and adds no restriction; x=G1 is possible
choose Save: x's raw domain is R1/G1; conditional response has one candidate
             and requires x=R1; x=G1 is excluded
```

`group_choices` does not require a live nonhistorical conditional stage to have
a supplier. `conditional_finesse._compact_responses` imposes a requirement for
exactly one candidate, while `promise_frames._frame_promises` applies that
requirement. Thus removing the Play restriction can activate a new restriction.
Use a critical Save in this construction: Two Save excludes a delayed Play.

This is a source-aligned controlled-record construction, not an executed test
or a proved native-history example. Prior conditional knowledge may constrain
which rows native clue production creates. It rules out unrestricted operator
dominance; a native-only dominance theorem would need that additional producer
invariant. The common kernel cannot assume it without proving it.

There is a separate native lifecycle bound on Save alternatives. A Save must
focus literally unclued Chop (`save_semantics._save_clue_eligible` and
`hand_geometry.select_chop_slots`). The selected focus is a touched card, so
that clue positively marks it for the rest of its held lifetime. Therefore a
native observer interpretation has at most one Save-producing clue event per
held Stable Card. A subsequent accepted Play-only focus group replaces older
Save memberships with Play prescriptions. Repeated same-focus clues cannot
introduce arbitrarily many independent Save/Play flags for that card.

This bounds Save-bearing origins by held focus cards, not by the actor's own
five slots: a visible focus can constrain actor suppliers. Multiple Play
prescriptions still need exact treatment. Arbitrary synthetic Route banks do
not inherit this native-history invariant.

An actor-slot pin/positive flag is not a sufficient replacement for all these
choices. `_prepare_choice` computes `promise_frames.conditioned_frames`,
including conditional responses, before intersecting the decoder's `local`
connector/prefix restrictions. Conditional responses therefore observe raw
off-assignment domain bits that eventual connector pins do not preserve.
Finesse restrictions can enter earlier than those Prompt decoder pins. Two
choices with equal final actor identities and positive flags can consequently
have different response-relevant raw domains. The 125 actor domain bits are
a compact field representation, not a bound on distinct joint choice effects.

Weak live prefix duplicates leave real color choices. If two prefix cards both
have B1 and their incoming domains admit B1/G1/Y1, a size-two outcome may contain
B1+G1 or B1+Y1. Later domain/board readers can distinguish them. The historical
distinctness argument cannot be applied to that weak live predicate.

These replacements use **actor occurrences**, not the actor's marginal literal
support L(X). Replacing an actual occurrence test with a possibility test would
allow incompatible witnesses. Functional elimination reduces independent choices
but can introduce nonlocal actor factors; those still need exact continuation
state. It does not establish the 32-state local-actor bound for the general case.

### Bound fresh prefix freedom by its origin, not its stored group ID

Inspection of the native update paths supports a narrower structural invariant:
surviving unfrozen Prompt prescriptions originate in the most recent accepted
clue event. `route_constraints.freeze_before_transition` captures existing
Prompt stages before any subsequent accepted event. New clue prescriptions
are inserted afterward. Deferred preserved constraints are frozen, and ordinary
role replacement does not create a new Prompt prescription.

This does **not** mean there is one unfrozen group. In
`route_replacement._replace_saved_alternative`, incoming Play connections are
copied into older Save groups. Compaction removes equivalent groups, but groups
with different alternatives can remain. The origin prescription is the useful
candidate for sharing, not `route_group_id` alone.

For one selected fresh native prescription, visible-owned prefix domains are
singletons: a legal size-m color outcome is fixed, or no such outcome exists.
For actor-owned Prompt stages, original windows belong to the actor's hand.
Previously consumed cards do not contribute again; native chain ranks prevent
reusing an earlier connector as a later connector. If k stages have nonempty
actor prefixes of sizes m_i, then:

```text
sum(m_i) + k <= H <= 5
```

The connector's color is excluded from the incidental prefix. Thus each stage
has at most `comb(4,m_i)` color outcomes. The largest product allowed by the
hand bound is 24, at prefix sizes 2 and 1. This bounds choices **for one
selected prescription**; it is neither a runtime enumeration proposal nor a
whole-family Q bound. Existing arbitrary controlled storage records need not
satisfy the native producer premises.

Identical prescription copies can share a padding choice if they have identical
active stages, original windows/attempt flags, connector vectors, initial boards
and required masks. At the first copy, each prefix domain is restricted to its
chosen size-m set T. Intervening local restrictions only intersect domains.
Inducting over stages, the later copy's available colors are therefore a subset
of T; its legal size-m set must equal T. **Keep the later copy's safety tests:**
intervening restrictions can remove a padding color and make that copy fail.

Two issues prevent promoting this to the missing whole-family bound. Omitting
the common focus lets different groups choose different incoming identity lanes.
Also, `route_support` can narrow copies' supplier eligibility differently; omitting
one supplier may then disable different stages in those copies. Consumption
resets per group. Neither the disjoint-card argument nor identical-copy proof
can simply be multiplied away across those cases. A complete quotient must
represent their distinct effects while sharing the identical ones.

The independent prefix review specifies what an exact group-by-group summary
would have to retain: current actor domains; historical occurrence and count
restrictions; raw promises with Stable-ID source deduplication and useful-copy
floors; pending response windows and focus gates; output provenance; and shared
completed-color registers keyed by origin lane and enabled-stage pattern.
Consumption and stage completion reset at their native group boundaries.
Conditional-response narrowing occurs after complete choice decoding, not
between those original group transitions.

Equal complete summaries can merge by OR-ing their receiver conditions. This
gives an exact *equivalence rule*, but not a fixed capacity for the summary
array. Five incoming lanes times sixteen stage patterns bounds register names,
not combinations of register values and domain effects. Monotone domain
descent bounds changes along one path, not the number of distinct paths.
A maximal-domain antichain is also unsound because widening domains can create
a unique conditional supplier and activate a new restriction. Componentwise
unions lose the shared-choice provenance required by candidate outputs below.

The single omitted target sharpens the register inventory. Native Prompt and
established supplier windows exclude their fresh focus. Recipient-fallback
conditional Finesse can include it, but only for a one-gap prescription with
no paired Prompt padding. Thus the padding-bearing prescriptions split into:

| Mode | Simultaneous fresh padding families |
| --- | --- |
| Ordinary S | One identity lane per actor realization, one enabled-stage pattern. |
| Fresh focus omitted | Up to five identity lanes, one enabled-stage pattern each. |
| Different supplier omitted | One identity lane per actor realization, possibly several enabled-stage patterns. |

In the last case the nonomitted singleton focus mask prevents different lanes
from coexisting in one actor realization. Replacement copies preserve that
focus and only intersect its mask. Losing all eligible suppliers without an
omission rejects the stage; it does not disable it. With supplier omission,
eligibility differences can genuinely disable different stages in copies.
Only patterns with at least two enabled stages carry paired padding, giving
at most `C(4,2)+C(4,3)+C(4,4)=11` pattern names. This removes the simultaneous
five-lane by sixteen-pattern inventory. It does not bound the combinations of
their effects across actor realizations or yield a usable kernel capacity.

### Candidate support has its own quantifier contract

`grouped_grounding._supported_candidate_bits` reports every retained eligible
position with required-identity support under a complete Route choice. It does
not report only the connector selected by that choice. Its calling focus gate
uses the same choice's focus support. In full generality, the output is:

```text
Candidate[r,k,p](X) = exists z:
    selected_row[r](z)
    AND HasFocus[r](X,z)
    AND HasCandidateIdentity[r,k,p](X,z)
```

Each Has predicate has its own actor-assignment witness; z is common. Requiring
one actor assignment to witness both is stronger than the current projection.
Existentially eliminating z from each Has separately is weaker. Omitted-focus
queries make the difference particularly important.

Consequently, substituting a functional connector into each actor witness
independently can lose the common-choice requirement. In an output that really
needs both witnesses, their induced connector vectors must agree. Alternatively,
prove that the focus gate is redundant for the specific caller before simplifying
it. Readiness must consume the native candidate-support result, not a selected-
connector tag. This is an output requirement on the common kernel.

For the ordinary S interface specifically, the extra focus witness is
redundant. Every pending Route belongs to a complete conditional group;
`decode_choice` selects one member, and
`promise_ledger.prepare_choice_promises` supplies its own focus mask.
`_prepare_choice` enforces that mask in hidden domains or visible feasibility.
Every compatible ordinary assignment therefore already matches that focus:

```text
Candidate_S[r,k,p](X) = exists z,A:
    selected_row[r](z) AND S(X,z,A) AND candidate_matches(r,k,p,A)
```

This requires complete original groups, no partial forced selection and no
focus omission. It needs one witness per candidate-support proposition, not
one representative matching for the whole candidate mask. The owner-query
consumer uses normal-mode candidates for readiness; omitted modes contribute
only target possible/useful comparisons and overflow. Accordingly, the 4.04
interface needs candidate outputs only from S. General omitted callers still
retain the two-witness/common-choice contract above.

### The remaining generic operation and its missing bound

The same Route choice must justify a whole mode. The following is invalid:

```text
(exists z: factor_1) AND (exists z: factor_2)
```

It does not imply `exists z: factor_1 AND factor_2`. Taking `factor_1=z` and
`factor_2=NOT z` gives the smallest counterexample.

Generic Boolean variable elimination is a concrete exact candidate:

```python
factors = route_factors + actor_transition_factors + ledger_and_guard_factors
for variable in fixed_elimination_order:
    bucket = all_remaining_factors_containing(variable)
    separator = union_of_bucket_scopes - {variable}
    for assignment in separator_table_coordinates:
        output[assignment] = FALSE
        for value in variable_domain:
            output[assignment] |= AND(
                factor[assignment, value] for factor in bucket)
    replace_bucket_with(output)
```

Receiver conditions remain symbolic leaf values in these tables. A variable is
eliminated only after every factor that needs it has joined. This is dynamic
programming rather than backtracking, but that does not establish the requested
small bounded calculation: a Boolean separator of width w needs up to
`2**(w+1)` entries for its bucket. Multi-valued actor states multiply that bound.
Symbolic output circuit size also needs a bound.

If the separator contains all outstanding Route choices, its table represents
their Cartesian product. That fails the intended contract even though the code
has a fixed loop and no recursive search. It is therefore **not the approved
production solution**.

A smaller separator cannot discard:

- joint actor restrictions left by earlier groups;
- original Stable-ID source identity, because shared and distinct suppliers
  consume useful copies differently;
- consumed prefix positions and completed colors, including unused padding
  colors that later stages inspect;
- pending NAND/count effects and conditional-response domain predicates;
- candidate-support outputs needed for final readiness;
- residual historical compatibility conditions.

Four stages per Route and five actor cards bound individual pieces. They do not
prove a small number of combinations of those future effects across all groups.

The existing raw-domain laminarity result does not provide the missing theorem.
Consider older cards a with `{R1}` and c with `{G1}`, and a newer b with all
rank-one identities. Those domains are nested or disjoint, but identity-incidence
cohorts are `{a,b}` for R1 and `{b,c}` for G1. They cross. In the source,
`connection_semantics._prompt_options` selects candidates by identity possibility
and existing eligibility; `_ordered_candidates` sorts the selected positions.
Neither enforces nested cohorts across identities or groups. This rules out a
direct appeal to literal-domain laminarity, not every possible small separator.
It is not a claim that this isolated domain example proves complete history
reachability or a lower bound on all exact algorithms.

**Required lemma:** construct an exact equivalence on partial computations such
that equal summaries have identical effects on every remaining constraint and
output; prove the maximum number and size of those summaries for all supported
native inputs, including retained conditions. Supply a fixed transition table
or recurrence for that summary. This is the missing basis for an allocatable
production kernel. No impossibility theorem for the native grammar is claimed.

Other disguises do not resolve it: a compact quantified circuit still requires
quantifier evaluation; Shannon expansion can grow exponentially; streaming
selector assignments is search; a guessed node/frontier cap loses completeness.

## 6. Receiver projection and the real selected update

Once the kernel supplies an unquantified predicate on receiver occurrences, the
existing fixed-circuit prototype gives the intended consumer:

```python
frontier = {empty_used_slots_and_initial_predicate_residual}
for identity in identities_0_to_24:
    for entry in fixed_frontier_slots:
        for U in fixed_receiver_occurrence_subsets:
            if literal_and_copy_constraints_allow(entry, identity, U):
                residual = substitute_occurrence(entry.residual, identity, U)
                reject_if_false(residual)
                finish_zero_or_one_remaining_slot_bitwise_if_possible()
                otherwise_merge_only_equal_complete_residual_keys()
                retain_support_tags_and_one_coherent_witness()
```

Hash equality is not semantic equality: compare the complete keys after hash
lookup. Support unions are valid only after equal continuations are established.
The documented prototype bound at H=5 is
`Q = sum(comb(H,k) * 25**k, k=0..H-2) = 162626` interior entries. That is a
finite prefix bound, not a claim of small memory or fast production execution.
Its cost still multiplies the condition-program size; it cannot rescue an
exponential actor compiler. General guard lowering remains a prerequisite.

The selected path must freeze original trust before learning:

```python
trusted = accepted AND original_follow AND NOT original_overflow
condition = explain_discard(original_state, original_public_boundary)
stage_complete_receiver_deductions(condition, enabled=trusted)

# Applies to real public events, including convention violations.
own_reveal_membership &= original_support_for_revealed_identity
substitute_revealed_identity_in_retained_conditions()
then_remove_old_stable_card_reference()
then_add_fresh_draw_id_without_inherited_evidence()
advance_current_roles_and_public_phase()
commit_complete_semantic_update_or_apply_existing_atomic_overflow_policy()
return_original_action_verdict()
```

Cofactor identity atoms by membership, count atoms by subtracting the revealed
card's contribution, and occurrence tables by selecting its true/false slice.
Propagate the result through AND/OR/NOT. Freeze old capacity conventions to avoid
charging a reveal twice. Never replace complete joint feasibility by a raw
one-card guard check when conditioning an actor's own reveal.

The original support in that update is itself a receiver-dependent coefficient:
`RevealAllowed[v,c,j](X) = exists A: K_original(v,X,A) AND A[c]=j`.
Apply the native reveal gate to membership before compacting hand coordinates.
A receiver-card reveal instead substitutes its Stable-ID identity in all
conditional fields. A fresh draw creates a new symbolic visible coordinate only
for observers who can see that card; its owner receives literal uncertainty.

## 7. Code to write, by responsibility

All paths below are relative to `src/rl/conventions/h_group/`. Names of new files
are proposed; this is not a request to build a parallel inference subsystem.

| Area | Required implementation |
| --- | --- |
| New `actor_context.py` | Small interface preparing symbolic actor knowledge and deriving the selected discard condition; owns nonempty/universal reduction order. |
| Shared condition implementation, extending `identity_relationships.py` | Conditional field expressions, Stable-ID scope, exact Boolean/bitvector operations, public cofactors, and the bounded kernel once proved. Split internal files to meet repository size rules. |
| `hsm_types.py`, `observer_state.py` | Conditional retained field values; correlated owner/payload/membership movement through split, merge and allocation; actor-safe semantic projection. |
| `grouped_grounding.py`, `query_frames.py`, `promise_preparation.py` | Original-family extractor before choice specialization; prepare S/P/N from one source of raw constraints. |
| `promise_ledger.py`, `group_choices.py`, `dependent_prefix.py`, `conditional_finesse.py`, `promise_frames.py` | Symbolic original candidate, group, ordered-prefix, useful-source and deterministic response factors; preserve shared-choice dependence. Reuse rules rather than copying a second semantics into the actor module. |
| `grounding_support.py`, `copy_grounding.py` | Shared subset transitions and complete support propagation; explicit full continuation keys for nonlocal factors. |
| `clue_partition_search.py`, `clue_promises.py`, `clue_routes.py`, `clue_update.py`, `clue_storage.py` | Preserve symbolic enabling conditions at current actual-feasibility filters; observer-wide fallback; identical admission and insertion descriptions. |
| `belief_projection.py`, `route_support.py`, `relationship_lifecycle.py` | Keep conditional evidence when current support or usefulness disappears; expose transient activation and readiness separately. |
| `semantic_model.py`, `discard_semantics.py`, `rule_hierarchy.py`, `early_game_semantics.py` | Feed modeled knowledge to the existing complete rules; replace actual-actor broadcasting for explanations; symbolically derive full fixed-action availability. |
| `selected_evaluation.py`, `selected_actions.py`, `selected_update.py` | Share original preparation, freeze trust, retain the deduction, then condition and perform the one real public transition atomically. |

Runtime parameters remain JAX arrays. Static geometry may construct an operation
schedule during tracing; per-game cards, memberships, masks and records must
not be extracted to Python. The game axis remains independent and parallel.

Implement in this internal dependency order: prove the kernel and safe-view
lowering; define the retained encoding; fix complete conditional preparation;
integrate S/P/N support; integrate full rule inputs; connect selected updates.
This is the plan within 4.04, not permission to advance later checklist items.

## 8. Evidence required before calling 4.04 complete

Use production selected/grounding interfaces, not only standalone circuits:

- Nonempty actor knowledge and universal complete justification.
- Mixed receiver alternatives retain GB/BG and reject GG/BB in the existing RED.
- Dormant R5 survives the unrelated public action; excluded strong R1 does not
  revive when its supplier is played.
- Own-card reveal conditions joint evidence before removal.
- S/P/N retain distinct original constraints and correct omission provenance.
- Shared Route choices, ordered prefixes and conditional readiness remain exact.
- Earlier-slot objections may have different witnesses; Early Game alternatives
  must share one action ID across interpretations.
- Empty hands/slots, no actor interpretation, legality and overflow cannot create
  a vacuous proof or partially retained knowledge.

Run the smallest relevant production tests sequentially when implementation
resumes, followed by mandatory protected verification and the changed-size
check. No tests were run in this planning pass. Resource measurement and
optimization remain scheduled for 4.38–4.46.

## Design-review conclusion

The conditional-field refinement resolves how existing omission operations act
on retained provenance: evaluate the current fields pointwise, without deleting
historical premises inside their expressions. It also specifies correct
conditional allocation and own-reveal operations. Source review and independent
subagent derivations support this specification; it is not runtime validation.

The outstanding work is the actor-safe lowering, complete producer coverage and
one shared exact evaluation kernel with a proved usable bound. The available
generic elimination algorithms are exact but do not yet satisfy the complete
no-search, small bounded production contract. Marking this design resolved
would conceal that missing algorithm.
