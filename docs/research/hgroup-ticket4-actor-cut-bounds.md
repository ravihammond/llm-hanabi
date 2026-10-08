# Actor-cut bounds and the missing continuation proof

This source-only derivation was recorded on 2026-10-03. It complements
[predicate derivation](hgroup-ticket4-predicate-derivation.md) and
[the masked-count next step](hgroup-ticket4-masked-count-next-step.md).
It changes no runtime behavior and reports no new executed tests.

The result below bounds the number of count atoms needed for ordinary support
in one independent, physical-only actor model. It does **not** establish a
retained-state bound, a continuation-width bound, native-history reachability,
or complete actor elimination for Ticket 4.

## One fixed actor model needs at most 86 count atoms

Let A be the occupied actor slots, with a = |A| at most five. Let D_s be the
fixed allowed identities for actor slot s. There are 25 identities. An observer
possibility X assigns its original receiver cohort; n_j(X) counts its cards of
identity j. Let C_j be the physical copies available before assigning this
cohort and the actor, after accounting for every other fixed card and public
removal. The actor's residual capacity is c_j(X) = C_j - n_j(X).

The theorem requires all of the following:

- Actor restrictions are independent domains D_s and physical upper capacities.
  There are no additional positive-supplier minima, useful-copy quotas, Route
  choices, actor correlations, or omission-dependent domain changes.
- The domains D_s and capacities C_j are fixed with respect to X. Every effect
  of X on this actor model occurs through n_j(X).
- The physical accounting is valid: each C_j is a nonnegative integer and
  every c_j(X) is nonnegative. X must also satisfy its own applicable domain
  and physical constraints. Actor Hall cuts alone do not certify this.
- Every occupied actor slot must receive exactly one identity. Absent slots
  do not belong to A.

For T contained in A, write N(T) = union of D_s over s in T, and define
C_N = sum of C_j over j in N and n_N(X) similarly. Capacitated Hall matching
gives actor existence:

```text
H(X) = capacity_valid(X)
       AND, for every nonempty T contained in A,
           n_N(T)(X) <= C_N(T) - |T|.
```

This follows by replacing each identity j with c_j distinct available copies
and applying the ordinary matching condition to actor-slot subsets. Negative
capacities cannot be represented by such copies, hence the explicit validity
premise. In particular, an invalid capacity outside every actor domain need
not appear in any Hall sum.

Let S(s,j,X) mean that some complete actor matching gives slot s identity j.
Reserve one copy of j, remove s, and apply the same condition to A without s:

```text
S(s,j,X) = H(X)
           AND j belongs to D_s
           AND n_j(X) <= C_j - 1
           AND, for every nonempty T contained in A without s
                    such that j belongs to N(T),
               n_N(T)(X) <= C_N(T) - |T| - 1.
```

For subsets whose union excludes j, reserving j changes no capacity; their
Hall inequalities already occur in H. For subsets containing j in their
union, exactly one copy is removed, producing the tightened inequality.
The remaining actor subset must exclude the pinned slot s. Applying these
tightened inequalities to arbitrary subsets containing s would overconstrain
the pinned matching.

All 125 possible slot/identity support predicates share these count atoms:

| Atom family | Maximum for five actor slots |
| --- | ---: |
| Original Hall cut for each nonempty actor subset | 31 |
| Once-tightened cut for each nonempty proper actor subset | 30 |
| One-copy residual-capacity test for each identity | 25 |
| Total, before merging identical atoms | 86 |

The 30 tightened cuts are precisely the subsets T with
empty set != T != A. Each can exclude some pinned slot; the full A cannot.
The empty subset has no identity in its union and contributes no tightened
cut. For a nonempty actor hand of size a, the corresponding upper bound is
(2^a - 1) + (2^a - 2) + 25. An empty actor hand needs only the separate physical
validity handling and has no support queries.

The count excludes the external capacity-validity predicate, constant domain
membership tests, and Boolean gates combining atoms. If capacity validity is
stored as count atoms too, those are additional singleton thresholds.
Equal masks and thresholds can share an atom; tautologies and contradictions
can simplify. This is an upper bound on syntactic atoms, not a claim that all
86 are necessary or simultaneously realizable.

## Boolean discard priority must retain separate witnesses

In the physical-only model with no independent positive supplier making a
live card Duplicated, let L be the fixed set of non-Trash identities. Then
known Trash at slot s is

```text
K_s(X) = H(X) AND NOT (OR over j in L of S(s,j,X)).
```

Selecting a later known-discardable slot d requires K_d and the negation of
K_s for each earlier occupied slot, together with the actual response, action
legality, and other convention gates. Chop and Early Game remain separate
branches of the production predicate.

Under H, negating K_s asks for an existential live witness for that particular
slot. Two earlier slots can each have a live witness in different complete
matchings, even when one remaining live copy prevents both from being live
in the same matching. Combining their requirements into a single actor world
changes the predicate. A compact representation must retain this Boolean
quantifier structure.

When positive records exist, ordinary support and the independently repaired
omitted-target redundancy witness are separate predicates. The formula above
does not silently substitute ordinary support for that omission proof. Neither
the 86-atom count nor its proof covers the complete production discard model.

## A 495-state counterexample for unrestricted masked counts

Consider the proposed general grammar count_M(C) <= k, with a receiver cohort
C of five distinguishable current slots and unrestricted identity domains.
Partition the 25 identities into p_1 through p_12, q_1 through q_12, and one
filler z. Give each relevant identity available physical capacity one. Retain
these twelve constraints:

```text
count_{p_i, q_i}(C) <= 1, for i = 1, ..., 12.
```

Choose the identity order with all p identities before all q identities and
consider its intervening cut. Fix the same four already-used receiver slots
in every prefix. For every four-element subset S of {1, ..., 12}, assign its
four distinct p identities to those slots, using one fixed assignment order.
Each prefix obeys all twelve constraints and all physical capacities.

For S != T, choose i in S without T. Complete the remaining receiver slot
with q_i. The completion violates constraint i after prefix S. It satisfies
every constraint after prefix T, and its physical counts are valid. Thus the
two prefixes have different permitted continuations even though their used
receiver-slot subset is identical. There are

```text
choose(12, 4) = 495
```

pairwise distinct residual functions at this one used-slot subset. Permuting
the same four p identities does not supply additional states in this example;
the lower bound counts only distinct sets S.

The same construction at three used slots yields choose(12, 3) = 220 states:
complete with q_i and z to distinguish two subsets. The current small-domain
frontier bound gives 31 states at four used slots and 125 at three, so that
bound cannot be reused for this unrestricted grammar. In this example each
receiver domain is broad; the existing premise that incident domains have at
most five identities is unavailable.

This is a counterexample to a particular identity-sweep continuation bound.
It does not prove that every exact bounded algorithm fails. For example,
disjoint identity pairs admit an algorithm that processes each pair together.
It also does not establish that twelve native trusted actions can produce
this retained conjunction on one surviving cohort. No replay-reachability
claim is made, and the clauses are not asserted to be a single actor model's
Hall cuts. Syntactic membership in a proposed grammar, distinct continuation
functions, and native reachable histories are three different claims.

## What native literal domains do and do not restrict

The literal restrictions in
[clue_knowledge.py](../../src/rl/conventions/h_group/clue_knowledge.py)
intersect a touched card with one color or rank, and an untouched card with
its complement. Starting from unrestricted knowledge, this preserves the
form color-set times rank-set. A positive clue restricts at least one axis
to a singleton, but negative clues alone can leave a broad rectangle.

This restriction does not alone establish a small general masked-count
quotient. Even in the native color-major identity order, choose ten disjoint
two-identity rectangles: pair colors 0 and 3 at each rank, and colors 1 and 4
at each rank. All ten first endpoints precede their second endpoints at the
cut after colors 0 and 1. The analogous ten upper bounds have
choose(10, 4) = 210 distinguishable continuations at four used receiver slots.
The pairs are valid rectangle shapes, and capacities of one per identity
are compatible with the physical multiplicity upper bounds after public
removals. This still does not prove a native action history that generates
their conjunction or all the necessary clue histories simultaneously.

There is a stronger restriction within one native current hand: its raw
literal domains are **laminar**, meaning any two are nested or disjoint.
Initially every card has the universal domain; drawing a new card adds another
universal domain. A clue partitions the identity universe into its positive
and negative sides. For two present cards, receiving the same side preserves
their previous containment or disjointness; receiving opposite sides makes
their domains disjoint. Removing cards preserves the property. Induction over
draws, clues, and removals proves it for the ordinary full-hand literal-clue
lifecycle. Rectangular shape alone misses this shared-history restriction.

This theorem applies to raw literal masks, not arbitrary masks supplied to a
controlled fixture, convention restrictions, or independently repaired support
marginals. Production code accepting those more general inputs must not assume
laminarity without certifying its premises.

For laminar domains, Hall existence needs only one cut per distinct domain D:

```text
sum over j in D of c_j(X) >= m(D),
m(D) = number of actor slots t with D_t contained in D.
```

Necessity follows by choosing all those slots. Sufficiency follows because
the maximal domains of any actor-slot subset are disjoint, and each maximal
domain's cut supplies at least the subset's demand inside it. There are at
most five distinct domain nodes. After pinning s to j, an ancestor or equal
node of D_s loses one unit of both demand and capacity. A disjoint node is
unchanged. Only a strict descendant D of D_s containing j loses capacity
without losing demand and needs a tightened cut. There are at most four
non-root domain nodes in a five-node laminar forest. Thus this stronger
model has at most 5 + 4 + 25 = 34 ordinary-support count atoms, still excluding
separate physical validity. The general 86-atom theorem remains applicable
without this native-domain restriction.

Effective convention-supported domains can also be narrower than literal
rectangles: exhausted copies, retained relationships, positive records, and
Routes have their own effects. A proof about literal rectangle shape cannot
be applied to all those effective domains without an additional argument.

For one fixed actor-domain family, each identity has a five-bit incidence
signature specifying which actor slots admit it. Actor existence depends on
capacities summed within the at most 31 nonempty signature classes. This is
a useful exact simplification for that one model. It does not automatically
identify ordinary pinned-identity support, live versus Trash identity classes,
or omitted-target witnesses. Different retained actor models can refine the
signature partition differently.

## A structured quotient worth investigating

For a fixed receiver prefix and a fixed physical-only actor model, define I
as the family of actor-slot subsets matchable using the processed identities'
remaining copies. I is a transversal matroid independence family on at most
five actor slots: its right-hand vertices are physical copies, and edges are
fixed domain memberships. Its full Boolean table occupies at most 32 bits.

This statement has two constructive consequences. Adding another identity
with its residual capacity updates I through subset allocation without
enumerating complete actor hands. If two receiver prefixes produce the same
I and have the same used receiver slots, all future physical-only actor
existence calculations for this fixed model agree. Equality of this table is
therefore a sufficient exact merging criterion for those prefixes.

For physical-only known Trash, existence of a live witness at slot s is itself
a matching query obtained by restricting D_s to live identities. The base
model plus at most five such restricted models therefore suffice to compute
all K_s, preserving the separate witnesses required by priority. They can be
viewed as a tuple of at most six matching independence tables. This avoids
pretending that one complete actor assignment proves all earlier slots live.

Neither 32 bits per table nor six tables proves a small number of distinct
tables or table tuples across receiver prefixes. Nor does it bound their
products with already retained observer relations. This note supplies no
numerical continuation budget Q for that approach. A useful next proof would
characterize the reachable tuples jointly, including correlations between
the six models, rather than multiply unrelated worst-case state counts.

## A fixed visible matching gives stronger physical-only elimination

An additional observer-safe premise can remove the need to retain the actor
matching tables. Suppose the receiver's SELF feasibility certifies the actual
visible actor identities a_s as one complete allowed actor matching for every
receiver possibility X under consideration. This is stronger than assuming
some actor matching exists. It is appropriate only when the actor's fixed
domains admit those visible identities and all applicable accounting has been
certified. A different actor-private model need not admit that witness.

Let m_j count actual actor cards of identity j, V_j = C_j - m_j, and
d_j(X) = V_j - n_j(X). The SELF certificate gives d_j >= 0. These d_j are the
spare copies after assigning both the receiver and the fixed visible actor
hand. Unknown X affects this argument only through these spare amounts.

To support s = j, remove s from the fixed matching and reserve j. Starting
from j, one may displace an actor slot t other than s whose actual identity
is the currently needed identity, then reassign t to any identity in D_t.
Continue until reaching either the freed identity a_s or an identity k with
d_k > 0. This is an alternating path, or an alternating cycle through s when
it ends at a_s. A simple successful path uses at most four other actor slots.
Conversely, the difference between the fixed matching and any matching with
s = j contains such a path or cycle. Hence this test is necessary and
sufficient; it does not enumerate actor hands.

For live support of slot s, start from all identities in D_s intersect L and
repeatedly apply the static closure rule

```text
if a_t is reached, add every identity in D_t.
```

Call the resulting identity set R_s. If a_s is reached, a static cycle already
establishes live support for s. Otherwise s is never traversed, and the same
closure is exactly the union of the alternating paths excluding s. Only the
at most five identities actually held by actor slots can trigger expansion;
other identities are terminal endpoints. Duplicate actual identities simply
enable all slots holding that identity. Everything in this closure is fixed
before considering the receiver assignment X.

If there is no constant live cycle, then

```text
live_support_s(X) iff OR over k in R_s of d_k(X) > 0
                  iff count_R_s(X) <= sum over k in R_s of V_k - 1,

K_s(X) iff every d_k(X) in R_s equals zero
        iff count_R_s(X) = sum over k in R_s of V_k.
```

The equivalence between the OR and one count inequality uses nonnegativity
of every d_k. Without the SELF feasibility premise, cancellation of negative
and positive spare amounts would invalidate it. An empty R_s gives constant
known Trash; a constant live cycle gives constant not-known-Trash. Endpoints
need not themselves be live: an intermediate actor can move to a spare Trash
identity, freeing its live identity for s.

For a fixed known-Trash target branch, the target contributes its exhaustion
condition and each earlier slot contributes its separate live-support upper
cut. This uses at most five endpoint masks for one actor hand and preserves
Boolean priority without combining distinct existential witnesses. Physical
validity makes an exhaustion condition equivalent to exhausting each member
identity separately. Other discard branches and convention obligations still
need their own exact handling; this is not a derivation of all Follow logic.

With native laminar raw domains, the nonconstant endpoint masks R_s are also
laminar. To see why R_s stays inside D_s, suppose expansion first encounters a
domain D_t not contained in D_s. Since it intersects D_s at a_t, laminarity
makes it an ancestor of D_s; adding it therefore reaches a_s, producing a
constant live cycle. For nonconstant masks that cannot occur. Nested source
domains have nested live seed sets and hence nested closures. Disjoint source
domains keep their closures disjoint. Intersecting seed domains with the fixed
live set preserves the initial containment/disjointness relationships, even
though later closure can add Trash endpoints.

This is a stronger one-action native-family restriction than the 86-atom
general Hall formulation. The alternating-path theorem also holds for arbitrary
independent domains when the same fixed visible matching is certified; the
laminar endpoint-family conclusion needs laminar domains. Neither result
extends to positive useful-copy requirements, omission comparisons, or Route
alternatives merely because a physical matching happens to exist.

## Repeated actions remain a separate closure obligation

### Birth order strengthens the one-action restriction

Native current hand slots preserve birth order: the hand update in
[authority.py](../../src/rl/conventions/h_group/authority.py) shifts later
cards left after removal and appends a draw after the surviving cards.
For an older card s and newer card t, raw literal domains satisfy the stronger
alternative D_s contained in D_t or D_s disjoint from D_t. At t's birth its
domain is universal. Every later clue either intersects both with the same
side, preserving containment, or with opposite sides, making them disjoint.
Initial-hand cards have the same unrestricted starting boundary, so ties in
birth time do not invalidate the chosen slot order.

Consequently the oldest occupied card has no strict descendant actor domain.
If its live seed D_0 intersect L reaches another actor's actual identity a_t,
D_t overlaps D_0 and must contain it. Expanding D_t then reaches a_0 and
establishes a constant live cycle. If there is no constant cycle, its endpoint
mask is therefore exactly

```text
R_0 = D_0 intersect L.
```

This mask is independent of the newer cards' domains and actual identities.
The distinction between constant and nonconstant live support still depends
on those cards. The claim requires native slot order and raw literal domains;
it is not valid for arbitrary convention restrictions placed on those slots.

One tempting priority simplification is false: an older subset-domain card
having live support does not always establish live support for a newer card.
Take D_t = {j}, D_s = {j, k}, t older than s, j live, k Trash, actual cards
a_t = j and a_s = k, and only one available copy of j. Then t has constant
live support, while s is known Trash because t consumes that only j copy.
These domains obey the birth-oriented laminar condition. Requiring separate
witnesses does not permit stealing the older card's indispensable copy.

There is a valid narrower reduction. Discard constant-true earlier live
predicates. For the remaining nonconstant predicates, D_t contained in D_s
implies R_t contained in R_s, so a spare in R_t also proves a spare in R_s.
Keep only inclusion-minimal distinct nonempty endpoint masks; laminarity makes
them pairwise disjoint. An empty earlier endpoint mask makes the priority
branch impossible. A constant live target likewise prevents a known-Trash
target branch. If a nonconstant earlier mask is contained in the target's
exhaustion mask, its required spare contradicts target exhaustion, so that
branch is impossible too. These are Boolean implications between predicates,
not a demand that all witnesses coexist in one actor matching.

### Repeated requirements for the same oldest card

Keep one stable oldest actor card and the same receiver cohort. Permit newer
actor cards to leave and be replaced. Its raw literal domain D_0 only shrinks,
and the public live set L only shrinks. Thus the nonconstant mask D_0 intersect
L only shrinks even through newer-card turnover. The capacities V_j available
to the unchanged receiver cohort cannot increase: another player's removal
moves an already visible card into public accounting, and a replacement draw
can only remove a copy from the receiver's previously unknown pool.

Suppose an earlier trusted priority deduction required a spare in R_old,
and a later trusted deduction requires a spare in R_new. If both are
nonconstant, R_new is contained in R_old and V_new is no greater than V_old
identity by identity. The later upper cut therefore implies the earlier cut.
Only the latest nonconstant requirement for this same oldest card and cohort
is needed. Domain shrinkage alone does not authorize strengthening the old
cut; the later trusted action must actually establish the new requirement.

If the oldest live predicate instead becomes constant, either it was already
constant and supplied no old cut, or a newer draw has introduced an actual
identity in its current live mask. Such an identity also belongs to R_old.
That draw lowers the available capacity of R_old by at least one, making the
old upper cut follow from current physical feasibility. It can then retire.
Existing newer actual identities cannot newly enter a shrinking mask, and the
oldest actual identity cannot change from Trash to live, so those cases do not
provide another way to create a new constant cycle.

This domination result is restricted to the same stable oldest actor card,
the same receiver cohort, and the physical-only literal model. It does not
discard cuts merely because their original actor card leaves or because a
different actor card later occupies slot zero.

### What remains unbounded by these arguments

Repeated actions remain the harder obligation. Each action can have new actor
domains, capacity offsets, live classes, and original Stable Card ID cohorts.
Reveals remove old cohort members and draws do not join old cohorts. Even
though only 32 subsets of a current five-card hand exist, multiple predicates
can remain on the same subset with different identity masks and Boolean
structure. Bounding the number of cohort shapes does not bound those formulas.
Persisting an old actor-query snapshot for each action would also evade the
required current-state representation rather than prove it fits.

Whole-hand cuts have a stronger lifecycle property: at a later boundary, an
old cohort consists exactly of current cards drawn no later than its original
observation. Such cohorts form a nested chain with at most five nonempty
members. This follows because a current card already born at the earlier
observation was then in the same receiver hand and has not since left it.
It applies to whole-hand physical cuts, including the proposed singleton copy
limit, but not to independently selected positive-supplier cohorts.

Even this nested cohort structure does not make the identity masks from
different actor models laminar. Different hands receive different clues.
Within one hand, an old retained mask survives after its originating actor
cards leave; newer literal domains need only be laminar with the other current
domains, not all historical domains. Thus the one-action laminar proof has
no induction step establishing laminarity of the retained mask family.
Multiple non-nested masks can also constrain the very same unchanged receiver
cohort. This identifies the missing repeated-action proof rather than asserting
that a particular difficult family is reachable through trusted actions.

Source-card removal does not supply an automatic retirement rule: a
nonconstant R_s excludes the actual source identity a_s by construction.
Revealing that actor card therefore need not consume an identity in R_s, and
a replacement draw outside R_s need not lower its remaining allowance either.
The old upper cut can remain relevant after its originating domain leaves
the actor hand. This prevents deducing a retained-family bound merely from
the number of actor cards currently present.

For a fixed matching, unchanged actor slots, domains that only shrink, and a
live set that only shrinks, the static endpoint closures can only shrink.
If the receiver cohort also stays fixed and available capacities do not
increase, a later requirement for a spare copy in a smaller endpoint set
implies the earlier requirement. Such an earlier upper cut is redundant.
This gives an exact local simplification, but drawing replacement actor cards
changes both the matching and the domain graph, so it is not a bound over a
whole game. The oldest-card argument above handles newer-card replacements
in that specific case. Extending domination to replacement of the originating
card, other actor hands, and positive or conditional meanings remains open.

Native generation might force a stronger closure property, or another algebra
could combine the formulas compactly. Neither has been established here.
In particular, five actor slots, rectangular literal domains, a small one-action
atom count, and a finite deck do not separately prove the required persistent
bytes or compiled temporary-memory limits. The scoped singleton copy-limit
extension remains a valid smaller slice; its identity-local factor has no
additional cross-identity continuation state. It must not be presented as
completion of the general actor-elimination obligation.

## Extending the current producer to several live alternatives

The integrated singleton copy-limit producer has a particularly simple next
mathematical extension. Keep its other premises: a trusted known-Trash target,
one earlier occupied actor card, every other actor card fixed by literal
knowledge, no positive or conditional actor constraints, and the receiver SELF
certificate. Let J be the earlier card's live alternatives. When its actual
visible identity is Trash, a live witness exists exactly when some j in J has
a spare copy after the fixed visible hand and receiver possibility are assigned:

```text
OR over j in J of (V_j - n_j(X) >= 1)
iff count_J(X) <= sum over j in J of V_j - 1.
```

All spare amounts are nonnegative by the SELF certificate. If the earlier
actual identity is live, its fixed visible matching already witnesses the
needed live support and no count deduction is necessary. This is a pointwise
proof on feasible receiver possibilities, not a substitution of the receiver's
actual hidden cards. The other fixed actor slots cannot transfer their copies
to the earlier card, so no additional alternating-path choices arise.

Identities with V_j = 0 may be removed from J: physical feasibility already
forces their receiver count to zero. For a cohort of h at most five cards,
a nontrivial resulting upper cut must have

```text
sum over j in J of V_j <= h.
```

Otherwise its bound is at least h and it is a tautology. Every remaining V_j
is a positive integer, so every nontrivial mask produced by this derivation
has at most h identities. The empty-mask case has bound -1 and represents
contradiction; a trusted feasible original boundary cannot legitimately create
it. This at-most-five-identity result also applies to any nonconstant endpoint
upper cut of the same spare-capacity form after zero-capacity identities are
removed. It does not limit arbitrary masked-count clauses introduced through
some different proof.

For one retained nontrivial upper cut, an identity sweep needs only the running
count 0 through k, discarding prefixes that exceed k. Since k <= h-1, this gives
at most five counter values; after the last identity in the mask the counter
can be forgotten. Publicly revealing a cohort member decrements k precisely
when its identity belongs to the fixed mask. New draws never enter the original
cohort. These facts bound one operator's continuation and lifecycle exactly.
They do not bound a conjunction of such counters. The 495-state grammar
counterexample above already uses two-identity masks with k=1, so an
at-most-five-identity mask premise does not resolve that obstruction. Whether
such a family is generated by native trusted histories remains unproved.

## Finite residual bounds that do not imply a practical budget

A counting upper bound is possible without claiming a small native quotient.
Consider only the eliminated receiver predicate on five current card slots.
Fix the used-slot subset with t members and an identity-sweep cut after k of
the 25 identities. There are at most k^t prefix assignments. Every residual
predicate is a Boolean function on at most (25-k)^(5-t) future assignments.
Consequently

```text
Q(t,k) <= min(k^t, 2^((25-k)^(5-t))).
```

This counts possibilities for a proof; enumerating those assignments is not a
proposed runtime algorithm. It includes arbitrary retained receiver formulas,
and supplies no bound on a joint solver's other state components. At t=4,
the maximum of this bound over all cuts is 14,641: k=11 gives 11^4, while
k>=12 leaves at most 2^13 possible residual functions and k<=10 gives at most
10^4 prefixes. Thus finiteness alone is far weaker than a claim such as Q<=64.

When every retained clause is a count condition on the identical whole-hand
cohort, its prefix dependence is only on the identity histogram. The first
term improves to choose(k+t-1,t). At t=4 the resulting uniform upper bound is
2,048: k<=13 gives at most choose(16,4)=1,820 histograms; k>=14 gives at most
2^11 residual functions. Different nested cohorts distinguish which stable
card received an identity and do not generally permit this histogram merging.
The current literal domains may remove prefixes or future completions but do
not invalidate either upper bound. Neither bound proves that its maximum is
attained natively or fits the compiled-memory gate.

The stronger native facts established above are therefore useful reductions,
not a completed resource proof: one action has laminar endpoint masks, whole
receiver cohorts form a birth-time chain, and repeated requirements for the
same stable oldest card can dominate older cuts. None presently bounds the
combined residual family after originating cards and actor models change.

## Record bits and the three-word persistent-state option

The current relationship bank stores two uint32 words per coordinate, with
50 source-card bitmap bits, nine payload bits, and five combined observer/kind
bits. The four existing operator kinds across five observers plus the unused
code fit those five metadata bits. Generalizing the count kind to a 25-bit
identity mask and a three-bit bound, while keeping that bitmap and metadata,
requires

```text
50 + 25 + 3 + 5 = 83 bits.
```

Three uint32 words suffice. This is the minimum for those independent fields
in that unchanged bitmap layout, not an information-theoretic minimum over
all possible encodings. Contradictions and tautologies can retain their current
special handling. Coverage and NAND can use the same mask field for their
singleton or pair, and equality does not need an identity payload.

Using the existing 50*(P-1) coordinates, widening all records adds four bytes
per coordinate. Applied to the integrated persistent totals documented in
[the count-limit measurements](hgroup-ticket4-masked-count-next-step.md), the
resulting arithmetic is:

| Players | Current bytes | Added bytes | Projected three-word bytes |
| --- | ---: | ---: | ---: |
| 2 | 6,268 | 200 | 6,468 |
| 3 | 6,673 | 400 | 7,073 |
| 4 | 6,690 | 600 | 7,290 |
| 5 | 7,094 | 800 | 7,894 |

Every projected total is below 10,000 bytes. These are source-level arithmetic,
not new measurements. Executable arguments, outputs, temporary storage, and
runtime still require separate measurement. More than one independent cut at
an event/observer coordinate still needs a representation and allocation proof;
a third word does not turn one record into a complete Boolean predicate.

Two-word alternatives require changing the cohort representation. Five sorted
six-bit Stable Card IDs, using 63 for absent entries, need 30 bits. Together
with a full 25-bit mask, three-bit bound, and five combined metadata bits, that
is 63 bits. Every current insertion source is an original hand of at most five
cards, but this redesign would change all operators' codecs, lifecycle updates,
and query readers and would require explicit validation of that cohort bound.
It is not a width-only extension of the present source bitmap.

Further combinatorial compression is possible in principle: there are
2,369,936 subsets of at most five IDs from 50, requiring 22 bits to index.
There are 68,405 nonempty identity masks of size at most five from 25,
requiring 17 bits to index. The latter restriction belongs to the derived
nontrivial spare-capacity cuts, not arbitrary masked-count input. Such indexing
adds codec work and does not reduce the logical continuation quotient. Neither
compressed format has been implemented or benchmarked here.

## Two uncertain earlier cards: exact physical priority

The smallest next producer extension can preserve the current singleton-count
operator. Consider a target whose literal domain is a fixed Trash identity,
with exactly two occupied earlier actor slots u and v. Allow both earlier
domains to be uncertain, and keep every other actor slot fixed by its literal
domain. Retain the current fragment's other exclusions: no active positive
touch or Route records, no private actor guard restriction, and no actor-owned
relationship. Receiver-owned relationships can continue to restrict X.

For each receiving observer, require that the actor is another player and
that the receiver's safe view fixes the actor cards to allowed actual identities.
The existing SELF certificate must hold across every live receiver interpretation.
First consider the case where both earlier visible identities a and b are
Trash. These identities provide matching witnesses; they do not replace the
actor's uncertain knowledge domains or expose the receiver's hidden hand.

Let P_i be public remaining copies, O_i the visible cards outside both actor
and receiver, and F_i the fixed actor cards. Let n_i(X) count the receiver's
original hand. SELF feasibility certifies

```text
r_i(X) = P_i - O_i - F_i - [a=i] - [b=i] - n_i(X) >= 0
```

for every identity. To witness that u can be live identity j, keep v at b and
keep all fixed actor cards unchanged. The new residual is

```text
r_i(X) + [a=i] - [j=i].
```

Because a and b are Trash and j is live, this preserves nonnegativity at every
identity except possibly j. Exactly one spare j copy is necessary and
sufficient. The separate witness for v keeps u at a and has residual
`r_i(X) + [b=i] - [j=i]`, with the same condition on j.

This argument still holds when a=b or when fixed actor cards also consume a
or b: SELF paid for all those physical copies first, and each constructed
witness releases one Trash copy. Starting from a joint actor/receiver frame
whose capacity calculation removes the visible actor charges would not by
itself justify the argument; the fixed visible matching must be explicitly
accounted for as above.

Let J_u and J_v be the respective live alternatives and let
V_i = P_i - O_i - F_i - [a=i] - [b=i]. The exact earlier-slot priority condition
on this physical-only branch is

```text
(OR over j in J_u of V_j - n_j(X) >= 1)
AND
(OR over j in J_v of V_j - n_j(X) >= 1),
```

equivalently the conjunction of the two masked upper cuts with masks J_u and
J_v and bounds `sum(V over J_u)-1` and `sum(V over J_v)-1`. Necessity does not
assume that the other uncertain card stays parked: every matching assigning
u=j must at least pay for its one j copy and every fixed actor j copy. Parking
the other card is a constructive proof of sufficiency.

The witnesses are independent. For example, take equal earlier domains
`{a,b,j}`, with a and b Trash, j live, actual cards a and b, and only one spare j.
There is a complete witness with u=j and another with v=j. Neither card is
known Trash, even though no matching makes both live simultaneously. Reserving
two j copies would reject a valid explanation. Equal domains satisfy native
laminarity; this remains a source-level matching example, not a replay claim.

### A generalization using the existing two-word record

If **each** earlier live domain is the same singleton `{j}`, the two predicates
are identical and their conjunction is one existing count limit:

```text
count_j(receiver cohort) <= V_j - 1.
```

Thus two uncertain earlier cards can be handled without adding a relationship
kind, growing a record, or creating a cross-identity continuation state. Merely
testing that the union of the two live domains is singleton is insufficient:
one domain could be empty, making that earlier card already known Trash and
invalidating the proposed later-target priority branch. Both individual live
domains must equal the same nonempty singleton.

The current source in
[discard_semantics.py](../../src/rl/conventions/h_group/discard_semantics.py)
has independent one-earlier-card gates in `retain_discard_evidence` and
`_copy_limit_premises`. Both matter to any implementation. The current
`_receiver_copy_limits` accepts only one earlier Stable Card ID and checks only
that card's visible identity. A two-card producer needs an explicit per-receiver
certificate that both earlier cards are visible, literal-compatible, and Trash.
Their contribution to the j count is then zero, but that arithmetic fact is
not a substitute for the certificate.

The original trusted selected-action checks must remain: accepted discard,
Follow without Violation, no state/result/view overflow, consistent stable target
and reveal, and an active actor interpretation. Likewise retain the shared-bank
and public-actor-guard checks, no actor-owned relationship, no positive records,
and SELF feasibility for every live interpretation of each receiver. The
receiver's actual hidden identities never determine the count bound.

### Different live masks and mixed actual identities

With both actual earlier identities Trash, native birth-oriented laminar domains
make J_u and J_v nested or disjoint. If nested, the smaller spare-existence
condition implies the larger one under the nonnegative residual premise, so
one masked cut suffices. If disjoint, both conditions are generally necessary.
For arbitrary controlled-query domains they may overlap without containment;
retaining both cuts remains exact without assuming native laminarity.

If both earlier actual identities are live, the fixed matching itself witnesses
both requirements and there is no deduction. If only one is live, its own
requirement is constant and only the other slot needs a cut. Suppose v's actual
b is live and u's actual a is Trash. Starting from J_u, the only nontrivial
alternating expansion is through v: if b is reached, add D_v. Fixed actor
singletons add no new identities. If this reaches a, a constant swap witnesses
live support for u. Otherwise the endpoint mask is J_u, or J_u union D_v when
b belongs to J_u, and one spare-existence upper cut expresses u's requirement.
Endpoints added from D_v may be Trash; v can move to a spare Trash copy while
freeing b for u. This does not contradict v's separate live witness in the
original fixed matching.

Consequently this entire two-uncertain-card physical fragment needs at most
two count cuts, with the same SELF and trust premises. The shared-singleton,
both-actual-Trash case is the smallest extension expressible by today's retained
operator. These cases do not cover live identities established Duplicated by
positive suppliers. Such known-discardable predicates require ordinary and
omitted-target useful-copy witnesses separately; physical spare counts cannot
stand in for their useful-capacity or lower-bound constraints.

### Compact storage does not settle repeated-cut compilation

Two cuts share one original receiver cohort. Keeping its 50-bit bitmap and
two full 25-bit masks, two three-bit bounds, and five owner/kind bits uses
111 bits, fitting four uint32 words. Widening every current slot from two to
four words would project the five-player persistent total to 8,694 bytes.
Using five six-bit source IDs instead gives 91 bits and fits three words.

There is also a three-word option preserving the source bitmap for this derived
family: each nontrivial spare-capacity mask has at most five identities, as
proved above. A 17-bit index for each such mask gives
`50 + 2*17 + 2*3 + 5 = 95` bits. An unused bound code can mark an absent second
cut; contradiction can keep its canonical empty-coverage representation. Five
operator kinds across five owners plus unused still fit five metadata bits.
This option requires a new exact combinatorial mask codec and validation of its
size premise, not a truncation of larger masks.

One isolated two-cut predicate has at most `(k_u+1)*(k_v+1) <= 25` count-counter
combinations before forgetting completed masks. That is a bound for this one
operator, not for a game containing many retained operators. Even native
disjoint masks from one action may overlap masks learned at other actions.
No storage layout above proves the joint residual quotient, compiled temporary
memory, latency, or complete known-discardable semantics for repeated actions.
No implementation or tests of this extension were performed for this note.

## Cohesive singleton extension: every earlier occupied card

The shared-singleton proof is not specific to two earlier slots. Let E be
every occupied actor slot before the known-Trash discard target, with
1 <= |E| <= H-1. Require each earlier slot's live domain individually to equal
the same singleton `{j}`. Every target or later actor card remains fixed by
literal knowledge. For each receiving observer, every earlier actual identity
a_s must be a receiver-visible, literal-compatible Trash singleton. Preserve
all the original trust, SELF, no-positive, and no-private-actor premises above.

Writing F_i for the fixed target/later actor cards, SELF certifies

```text
r_i(X) = P_i - O_i - F_i - sum over s in E of [a_s=i] - n_i(X) >= 0.
```

For each s separately, replace a_s by j and leave every other earlier card at
its certified visible Trash identity. The residual becomes
`r_i(X) + [a_s=i] - [j=i]`. Thus that slot has a live witness exactly when
`r_j(X)>=1`. All the earlier known-Trash counterexamples are the same predicate,
and their conjunction remains

```text
count_j(receiver cohort) <= P_j - O_j - F_j - 1.
```

There is no factor of |E| in the reservation. Earlier cards may share the same
Trash identity: SELF accounts for all copies, and each independent witness
releases only its own copy. No actor assignment making all earlier cards live
is required. The result fits the existing singleton-count record and remains
identity-local under repeated actions. This is the cohesive proposed producer
generalization; an exactly-two case is a boundary test, not a special rule.

The all-earlier-actual-Trash guard is essential to this particular proof.
If an earlier actual card is live, other earlier cards may obtain that copy
through alternating reassignment, and the general endpoint analysis is needed.
Likewise, a slot with an empty live domain cannot be hidden by taking a
singleton union of all the earlier live domains.

### Preferred selected-turn fixture

Use two players and these physically realizable hands and public stacks:

```text
Alice: R1, R1, R2, Y3, G3       identities (0, 0, 1, 7, 12)
Bob:   B1, B1, Y1, G1, W1      identities (20, 20, 5, 10, 15)
fireworks: (2, 0, 0, 0, 0)
```

Alice's first two literal domains are both `{R1,B1}`; the remaining actor
domains are singleton actual identities. Bob's five literal domains remain
unrestricted with no positive clue markers. Keep the Route, Good Touch, and
relationship banks empty and use the existing trusted selected-turn setup.
The two uncertain domains are identical rank-one rectangles and satisfy the
native birth-oriented laminar property. The complete boundary is still
controlled input, not a claim that a native clue history reaches it with all
the required convention-bank premises.

Charge the publicly played R1 and R2 as in the existing copy-limit fixture:
increase dealt cards by two, decrease the remaining deck by two, and pass the
extra public identities `(0,1)` to the complete-deck helper. Played R1 plus
Alice's two R1 cards use exactly its three copies. Played R2 plus the target
use exactly its two copies. Bob's two B1 cards leave one spare B1. The sorted
remaining deck begins with R3, so the draw after the discard is R3, not R1.

Select discard slot two through the production `selected_turn` seam. The
singleton R2 target is known Trash. Each earlier card separately has a B1
witness, using the same one remaining physical B1 copy in different actor
assignments; therefore neither earlier card is known Trash and the target
Follows without Violation or overflow. No matching can make both earlier cards
B1 simultaneously, which is exactly the quantifier distinction being tested.

After the trusted action, use the existing joint-query seam on Bob's original
Stable Card IDs. Three hypothetical B1 cards are physically feasible before
learning the action relation but must be rejected afterward. Two hypothetical
B1 cards must remain feasible: they are Bob's actual count and satisfy the
derived bound `count_B1<=2`. Reserving two live copies would instead impose
`count_B1<=1` and wrongly reject this case. B1 should remain in every receiver
card's marginal support where the other cards admit a complete assignment;
the new information is a joint count limit, not five independent exclusions.

This fixture and generalized producer are proposed source-level work only;
no runtime implementation, JAX execution, or test result is reported here.

### Generalized-cohort implementation checkpoint

The parent subsequently executed the preferred R1/B1 fixture through the
production selected-turn and joint-query seams. The original discard Follows
without Violation or overflow; the test fails precisely because Bob's three-B1
alternative remains feasible afterward. The RED log is
`/private/tmp/hgroup-ticket4-earlier-cohort-red.log`.

An isolated one-file candidate in `/private/tmp/hgroup-ticket4-earlier-cohort/`
extends `discard_semantics.py` to any nonempty earlier cohort. Every earlier
live domain must equal the same nonempty singleton. The receiver's existing
SELF certificate and all-earlier visible-identity check establish the Trash
parking witnesses. Padded IDs are masked before the cohort reduction. Counting
all visible nonreceiver cards is exact because eligible earlier cards consume
none of the live identity. Existing equality/NAND branches retain their own
single-earlier premise; no relationship format or state field is added.
Independent source review found no concern. Runtime GREEN, compatibility,
compiled memory, and main integration remain pending at this checkpoint.

### Independent positive suppliers require an additional clause

For one feasible actor frame and earlier slot, let S be ordinary identity
support, M target-omitted possibility, and N target-omitted support with no
independent positive copy. Known discardability is nonempty S with every
supported identity either public Trash or in `M minus N`. Its negation is an
existential live j in S satisfying `not M_j or N_j`. Only where omission is
proved to relax the target's direct constraints may this simplify to
`exists live j: S_j and N_j`. Those two existential witnesses need not be the
same complete assignment. Different earlier slots also need not share one
actor assignment. Variant aggregation and final action reduction remain
separate: the current `known_trash_for_subject` establishes knowledge across
all active actor variants before discard priority consumes it.

For the certified single-live-j, fixed-rest, actual-Trash direct fragment,
independent positives yield the exact conjunction
`count_j(C) <= V_j-1` and `count_j(P_j) = 0`, provided no fixed visible positive
j supplier exists. C is the original receiver cohort and P_j its independent
positive sources for j. Physical availability and positive absence are distinct
requirements. Together they form one identity-local occurrence factor, but
generally need two clauses. They cannot be inserted as separate current records
at one removal/observer coordinate: different words conflict and set overflow.
A compound encoding or separately proved allocation scheme would be required;
reusing another event ID would falsify provenance. Some cases simplify to one
existing cut, but arbitrary repeated positives and multiple live alternatives
remain unsolved. The full source-only derivation is retained in
`/private/tmp/hgroup-ticket4-positive-supplier-priority.md`; no implementation
of this positive-supplier extension is claimed.

The generalized earlier-cohort candidate subsequently passed its production
regression: three B1s are excluded after the trusted discard while two remain
feasible. Three-player selected compilation also passes with 28,819 argument
bytes, 6,900 output bytes, 698,632 temporary bytes, zero aliases, and 2,797,744
generated-code bytes. Temporary memory is unchanged; generated code increases
by 128 bytes. The other seven resource cases and compatibility checks remain
pending before integration. Logs are `green.log` and `selected3-memory.log`
under `/private/tmp/hgroup-ticket4-earlier-cohort/`.

All remaining compiled cases subsequently passed, with these complete CPU
measurements (`XLA_FLAGS` unset):

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,202 | 6,495 | 656,056 | 0 | 2,790,824 |
| 3 | selected | 28,819 | 6,900 | 698,632 | 0 | 2,797,744 |
| 4 | selected | 29,288 | 6,917 | 601,608 | 0 | 2,539,096 |
| 5 | selected | 31,464 | 7,321 | 671,064 | 0 | 2,554,912 |
| 2 | catalogue | 13,797 | 28,213 | 524,752 | 0 | 1,910,032 |
| 3 | catalogue | 15,416 | 42,076 | 565,312 | 0 | 1,910,368 |
| 4 | catalogue | 15,685 | 55,401 | 435,344 | 0 | 1,672,704 |
| 5 | catalogue | 17,063 | 69,193 | 482,456 | 0 | 1,687,752 |

Persistent sizes remain 6,268 / 6,673 / 6,690 / 7,094 bytes. Selected and
catalogue temporary allocations are unchanged. The new log is
`/private/tmp/hgroup-ticket4-earlier-cohort/remaining-memory.log`.
These are memory measurements, not synchronized-call or GPU latency results.

All five selected compatibility cases pass: the original one-earlier inference,
matching/unrelated reveal conditioning, violating-discard factual-only behavior,
and synthetic allocation failure. The recorded base hash and patch check passed,
and only `discard_semantics.py` was integrated, byte-identical to the measured
candidate. Protected verifier paths have no new diff. Main-tree confirmation
and the required protected run follow this integration.

Main-tree confirmation passed, as did the fixed-revision changed-size check
over all 156 changed files. The protected verifier exited 1 with zero replay
errors and 8,803 differences. Its complete 17,160-line substantive report has
SHA256 `5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
The root and independent reviewer read the report and rechecked all 169 selected
verdicts, the 45 saved assignments across 23 choices, and all 43 side/value
contexts. Every difference is classified: 6,884 schema additions, 1,845 category
partitions, 17 witness-supported corrections, 14 other justified fields, 31
side warnings, and 12 Minimum Value changes. The sole changed catalogue verdict
is still the unselected seed-0 boundary-46 B4 action. Saved witnesses validate
their captured constraints, not an independent compilation of current records;
they do not cover nontrivial occurrence factors. A clean protected pass remains
unmet. The complete report is
`/private/tmp/hgroup-ticket4-earlier-cohort-verifier.log`; the row audit is
`/private/tmp/hgroup-ticket4-earlier-cohort-category-audit.json`.

## Direct actor contexts without a fixed-rest witness

For a no-Route direct ledger, keep every actor slot uncertain. For each actor
interpretation v, let H_v(X) be ordinary feasibility. Define E_v,s(X) by giving
target s its original domain intersected with live identities, promoting only
that target to a useful-copy claimant, and excluding every other positive source
of its chosen identity. Receiver cards remain symbolic. Actor guards and record
memberships belong to v; actual-receiver-grounded domains are not valid inputs.

`promise_ledger.derive_promises` gives zero supplier minima without Routes.
Omission changes only the target's direct fields. A promoted absence witness
inside the original target domain therefore satisfies the original semantic
constraints as well. Ordinary support also implies omission support. Thus:

```text
H(X) = OR_v H_v(X)
K_s(X) = H(X) AND NOT OR_v E_v,s(X).
```

This eliminates separate ordinary-support witnesses, without fixing the other
actor cards. Each E can lower into 25 target-identity queries: reserve one
physical and useful copy, exclude that identity from other positive sources,
and apply at most 16 remaining-actor subset cuts. These are identity queries,
not complete-hand trials. Earlier slots still need separate E predicates.

Each useful Hall cut also has nonnegative receiver exposure. For one identity,
use baseline C0,U0,L0 and receiver physical/strong counts n,p. Residual values
are C=C0-n, U=U0-p, L=max(0,L0-p). The upper-cut contribution f is respectively
C, C-L, min(C,U), or zero for both neighborhoods, weak-only, strong-only, or
neither. Its loss f(C0,U0,L0)-f(C,U,L) lies between zero and n. Lower-cut
exposure is min(L0,p) outside the strong neighborhood. Both sums are at most five.
Check residual validity separately; never clip baseline capacities before n.

A circuit must retain AND/OR/NOT over these threshold atoms. A failed atom
beneath NOT can accept a discard, so existing immediate counter rejection is
unsound. Saturated exposure vectors give a sufficient residual, but their loose
6^A bound for A atoms does not establish a practical complete-engine width.

Independent checking covered 3,000 three-identity models with 1–4 actor slots,
7,428 target comparisons, and 131 small valid exposure cases, with no disagreement:
`/private/tmp/hgroup-ticket4-direct-actor-reduction.py`. This validates the
algebra, not production integration, native history, Routes, or repeated closure.
