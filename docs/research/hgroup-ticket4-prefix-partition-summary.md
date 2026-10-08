# Sharing distinct-color factors through partitions

Source/mathematical follow-up only; no implementation, execution, or native
history claim. This considers the fixed-board mandatory-color factors in
`hgroup-ticket4-symbolic-prefix-obstruction.md`, not the full general decoder.

## A shared summary really exists

For a fixed factor s, let P_s be its prefix's current hidden slots, M_s its
mandatory completed colors (including fixed visible/removed contributions),
and m_s the selected prefix length. Static available/forbidden checks and
per-card playable identity restrictions remain separate. Its dynamic condition
is

    |M_s union colors(X restricted to P_s)| <= m_s.

At a color boundary, partition already assigned slots into blocks according to
their actual assigned color. Give each block its color label. Then for every
factor compute its residual used-color count as

    d_s = |M_s| + number of blocks B intersecting P_s
                       whose color is not in M_s.

This reconstructs every factor's counter simultaneously. A newly processed
color contributes its assigned-slot block; existing blocks do not change.
Thus a color-labeled partition replaces an arbitrarily long counter vector
for this restricted factor language, including arbitrary overlaps. It retains
at most five blocks, with an at-most-ten-slot mask and a three-bit color label
for each. This is a compact state *description*, not a small number of states.

One may identify colors that have the same membership signature across all
M_s. Blocks then need only that signature class, rather than the literal color.
Fixed forbidden memberships are checked on assignment; including them in the
signature is harmless if an implementation retains those checks later. With
arbitrary M_s, all five colors can have different signatures.

This summary is sufficient only after each factor's board, playable identity
per color, prefix positions, and M_s are fixed. General outcome-dependent
playable ranks and domain-union readers still need their separate state.

## Why Bell(5)=52 is not a general bound

Unlabeled blocks lose mandatory-color membership. Use the previously derived
factor P={x,y,z}, M={a}, m=3. After colors a,b,c have been processed and slots
x,y assigned, compare histories

    x=a, y=b                 x=b, y=c.

Both have occupied subset {x,y} and the same unlabeled partition
{{x},{y}}. A future assignment z=d is accepted by the first and rejected by the
second: the mandatory union has respectively three and four colors. The
remaining domain/capacity geometry can be identical. Thus occupancy plus an
unlabeled partition is not a sufficient continuation summary even for one
source-local three-card factor. These histories use no excessive copies.

If t slots have been assigned using k processed colors, labeled partitions are
in bijection with color maps from those slots to those k colors. The generic
bound is k^t, not Bell(t). At a nonfinal color boundary k can be four. Four
assigned cards can therefore have up to 4^4=256 raw labeled summaries. This is
a conservative state count, not a proof that all 256 are reachable or mutually
distinguishable under a native family. Conversely Bell(5) alone does not prove
that they merge to 52 or fewer.

Even partition counts should be conditioned on occupancy: if a hand has no
unassigned relevant slot and every hand-local factor has already passed, its
partition can be forgotten. In the entirely color-symmetric case M_s=empty
(or identical color-invariant membership for all processed colors), a hand
with at most five variable slots needs at most Bell(4)=15 *unlabeled*
partitions while a further relevant slot remains. The final partition is
replaced by acceptance. Two partly assigned hands can still require their
product, at most 225 in that restricted case, before other solver state.
This refinement does not apply to arbitrary mandatory sets.

## What source locality actually provides

The ordinary native Prompt producer uses a unique supplier owner.
`connection_semantics._clued_prerequisites` requires one proven owner for the
ordinary branch. The recipient-compatible Prompt branch in
`established_connections.recipient_suppliers` explicitly restricts attempts to
the selected Prompt owner. `_ordered_candidates` itself flattens all hands,
so its storage format is not an owner-locality invariant on arbitrary supplied
records; the producer's selection is the reason ordinary Prompt windows are
local. Conditional Finesse windows must not be assumed to share that rule.

Frozen original Prompt windows retain Stable Card IDs and their original
positions when roles or eligibility change. A surviving card does not change
owner. Visible or removed original cards contribute fixed identities. Subject
to this native-production invariant, each prefix factor touches hidden slots
in at most one hand. General `repair_query_frame` controlled records can lack
the invariant, and the decoder does not validate one owner for every window.

For proven hand-local factors one can store separate labeled partitions for
the observer hand and owner hand. There is no need to remember equality of
colors across those two partitions merely to check these factors; their actual
color labels already suffice. Physical/useful capacities and existing retained
cross-identity relationships still couple the shared query and carry their own
state. Independent local residual widths multiply at a shared cut unless a
separate decomposition argument removes that product.

## Fixed connectors help only under explicit conditions

A selected original connector has a fixed identity and is not one of its own
incidental prefix cards. If it is still an occupied hidden card in this hand,
the hand has at most H-1 variable cards. That card's known color can be compiled
into M_s for any other prefix that names it, after checking its ordinary
per-card constraints. Multiple fixed connectors can reduce the variable set
further. The reduction is relative to the complete fixed connector plan.

It is not universally one common removed degree of freedom for all records:
historical connectors may already be visible/removed constants, different
original windows can span different turnover cohorts, and generic controlled
records are not guaranteed owner-local. A remaining five-card hand can therefore
still contain five variable cards relevant to retained historical prefixes.

Even if a live-only owner-local plan proves at most four variable cards, labels
are still necessary. At a nonterminal local cut with three assigned variable
cards and four processed colors, the raw labeled bound is 4^3=64 per hand.
Two such hands can have 4096 pairs before physical pruning and other residuals.
This arithmetic is not a global Q<=64 proof or a lower-bound construction.
In the color-symmetric special case the corresponding unlabeled bound would
be Bell(3)=5 per hand, again only for this factor family and fixed plan.

## Consequence for the next algebra

The partition idea does improve the general independent-counter bound: a
shared labeled partition is bounded by the actual slot/color geometry, not
the number of retained factors. It is an exact sufficient summary for the
fixed-board distinct-color language and can evaluate all overlapping factors
from one state. It does not yet fit the required whole-query resource budget.

The most useful next mathematical task is minimizing these labeled partitions
under the actual future prefix subsets and mandatory-color signatures, then
proving a bound for their composition with retained NAND residuals. Equal
counter vectors can safely merge for this fixed language even when partitions
differ; equal unlabeled partitions cannot generally merge. Support recovery
must use the same accepted transitions in either representation. This remains
separate from full dynamic board/domain readers and nonlinear observer evidence.

## Stronger continuation-function bound for the five-color fragment

The preceding raw labeled-partition count is not the best residual bound.
Fix a hand of H=5 variable slots, a color boundary with c colors processed,
and the occupied-slot mask U of size k. There are at most c^k histories.
There are at most (5-c)^(5-k) possible future colorings of the remaining slots.
Any residual is a Boolean function on those futures, regardless of how many
overlapping factors or mandatory sets define it. Therefore

    Q(c,k) <= min(c^k, 2^((5-c)^(5-k))).

This is a bound on semantic continuation equivalence classes for fixed U, not
permission to enumerate hidden hands or an already constructed implementation.
The maxima by nontrivial color boundary are:

| Processed colors c | Largest bound including false | Where attained |
| --- | --- | --- |
| 1 | 1 | every realizable k |
| 2 | 8 | k=3 or k=4 |
| 3 | 16 | k=3 |
| 4 | 2 | k>=1 |

If the false residual is discarded, replace 2^f by 2^f-1. The maximum becomes
15, still at c=3,k=3. Using capacity 16 can be convenient if dead is explicit.

At c=0 only U=empty is reachable; interpret 0^0=1 for that unique history.
At k=5 the future is the singleton empty assignment, so there are only true
and false residuals, or one surviving class. At c=5 with k<5 there is no
future assignment and every history is false; with k=5 the usual terminal
true/false case applies. These edges must not be represented as extra live
classes. Empty/absent positions reduce H and do not increase the bound.

This result holds for arbitrary Boolean predicates on these five color
variables, so arbitrary fixed mandatory sets and arbitrary overlaps do not
break it. It supersedes the suggestion that raw labels alone force a width
above 64 for this restricted one-hand color-boundary relation. The label
counterexample still correctly refutes merging by *unlabeled partition*, not
the much stronger semantic quotient.

Conditioning on U matters: one hand's total classes across all occupancy masks
are bounded by 288 including dead, or 272 live, at c=3. These follow from the
per-k bounds [1,3,9,16,4,2] or [1,3,9,15,3,1], weighted by choose(5,k).
Thus Q<=16 does not mean the entire frontier contains only 16 entries.

If a fixed occupied connector genuinely leaves only H=4 variable slots, use
the same formula with 4-k in the exponent. Its maximum is nine, at c=3,k=2,
both including and excluding dead. Thus the semantic bound for that proved
four-variable fragment is substantially smaller than the earlier raw 4^3
count. Two such local diagrams may still contribute a 9*9 product.

## Constructive algebra to investigate, without assignment search

A reduced ordered decision diagram can use a color's OCCURRENCE SUBSET as its
transition label. At a node (c,U,q), choose S disjoint from U for the next
color and transition to (c+1,U union S,q'). The final accepted node requires
all occupied variable slots assigned. This is the same kind of subset algebra
used by grounding, not a loop selecting a complete card assignment.

Build each fixed distinct-color factor in this language. Conjoin two diagrams
by a pair-state apply operation, retain only pairs jointly reachable from the
root under the same occurrence-subset transitions, then minimize bottom-up: two states at the
same (c,U) merge exactly when their complete transition rows have the same
canonical successor IDs, including dead transitions. The bound above proves
that a fully reduced result needs at most 16 rows per (c,U), independent of
the number of factors already conjoined. Two previously reduced diagrams have
at most 16*16=256 temporary state pairs per (c,U). This is a principled capacity
bound for the pair stage, not an arbitrary residual truncation.

Joint reachability is essential: independently reachable nodes can form a pair
that no common history reaches. The c^k history bound applies only after those
pairs are removed. For example, at c=2,k=3 each input can have eight states,
but at most eight of their 64 pairs share a realizable history. Arbitrarily
minimizing all 64 synthetic pairs need not satisfy the local width bound.
A fixed forward subset sweep can establish joint reachability before the
bottom-up semantic reduction; its scratch and transition costs still need proof.

Important construction obligations remain: keep every reachable pair until it is
semantically interned or dead; canonically number successor rows before parents;
use the same complete occurrence-subset alphabet; and carry support/recovery
through accepted transitions. A proposed fixed-shape implementation must prove
that all intermediate tables respect these capacities, including its initial
factor compilation. Complexity is still proportional to retained factors,
occupancy masks and subset transitions; no timing or memory pass follows.

## Why this still is not a whole-query Q bound

Physical capacities of already processed identities are settled at a complete
color boundary; future colors use different identities. This lets them be
conjoined as fixed local constraints when their context is fixed. It does not
make two hidden hands independent: their physical/useful capacities and
cross-identity relationships couple them. Keeping two local diagrams gives a
possible 16*16 residual product per joint occupancy, before other residuals;
it is not Q<=16 for the joint query.

The five-label premise must also be proved. A sufficient condition is that
each relevant slot has at most one possible identity of any color, fixed before
this factor calculation. Then a color determines that slot's identity and
fixed physical checks can be compiled from the chosen occurrence subset. If
rank choices remain independent within a color, the full relation is not a
five-label-per-slot predicate. One can still project the color-only factors,
but must compose them with additional identity/rank state. Inside the existing
rank-by-rank identity scan, the current color's accumulated slot block may need
to be retained until the color boundary; the bound above does not cover that
temporary width automatically.

Outcome-dependent board ranks, weak-padding domain readers, complete Route and
connector choices, and per-outcome observer/deferred certificates remain outside
this fixed relation. The reduced diagram is therefore a credible next shared
algebra for the fixed-board distinct-color fragment, with a rigorous small
local quotient, not closure of general 4.24 or the full 4.25 representation.
