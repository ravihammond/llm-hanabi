# Ticket 4: discard predicates and bounded-representation obligations

The first implemented inference fragment and its limits are recorded in
[retained coverage](hgroup-ticket4-retained-coverage.md).

This is a source-grounded derivation, not a proof that the complete Ticket 4
algorithm is feasible within its resource limits. It supplements
`hgroup-tickets-4-5-bounded-inference.md`. The physical-only specialization is
now being integrated into the existing grounding modules. Executed checks and
their limits are recorded in [validation notes](hgroup-ticket4-validation.md).
The source was inspected on 2026-10-02.

The current objective requires exact observer-relative inference, no runtime
search, persistent state below 10,000 bytes/game, each selected and catalogue
temporary allocation below 700,000 bytes/game, and every synchronized call below
100 ms. The older search allowances and 600,000-byte wording in ADRs 0025,
0027, and 0029 describe the existing implementation; they are not the selected
design for Ticket 4. Those ADRs must be amended when a replacement is established.

## Evidence in the existing source

All source paths below are relative to `src/rl/conventions/h_group/`.

| Source | Observed behavior | Consequence |
| --- | --- | --- |
| `trash_semantics.py`, `known_trash_by_slot` | Nonempty convention support must be contained in Trash union Duplicated. | Broad Grounded diagnostics cannot substitute for the supported domain. |
| `trash_semantics.py`, `known_trash_for_subject` | Universally reduces occupied-card discardability over active actual-actor variants, with a nonempty-variant guard. | This is actual-actor knowledge, not its dependence on an observer's hidden cards. |
| `discard_semantics.py`, `discard_facts` | Chooses the lowest known-discardable slot; permits positional chop only when no card is known discardable. | Priority is a decision about established knowledge. |
| `semantic_model.py`, `_boundary_facts`, `_complete_action_classification`, `_expand_discard` | Calculates those actual-actor facts once and broadcasts them into observer rows. | Reusing this broadcast cannot teach observers why the actor knew a discard was permitted. |
| `semantic_model.py`, `_reduce_variants` | Now resolves hierarchy inside each actor interpretation before applying `all_actor_variants` to final Follow. | The [4.03 correction](hgroup-ticket4-discard-rule-composition.md) implements `forall interpretation, exists reason`; a production Early Game case failed under the old reverse order. |
| `early_game_semantics.py`, `actions_available` | Selects one action from final Follow classifications and Minimum Value. | The action identity must remain outside the universal interpretation reduction. |
| `trash_semantics.py`, `identity_categories` | Duplicated equals Grounded intersect possible support minus absence support minus public Trash. | Duplication itself depends on paired support calculations, not a visible supplier mask alone. |
| `identity_coverage.py`, `refine_absence` | Pins the target identity and excludes it from other positive suppliers, preserving original constraints. | Weak positive evidence adds identity-conditioned absence predicates. |
| `grouped_grounding.py`, `_repair_choice` and complete-choice traversal | Solves complete retained Route choices jointly, with ordinary and target-omission queries. | A replacement must retain the correlations that make those choices compatible. |
| `prompt_prefix.py`, `retained_prefix` | Enumerates compatible injective assignments of playable colours to original prefix positions. | A fixed upper bound of 120 permutations does not satisfy the new prohibition on permutation enumeration. |
| `clue_partition_search.py` | Uses a pending-work `while_loop`. | The retained width of 32 variants does not establish a bound on attempted guards. |

## Exact knowledge-level discard formula

Let X fix an observer possibility. Let A(X) be its compatible actor
interpretations, and define `H(X) = [A(X) is nonempty]`. A compatible actor
interpretation includes the retained relationships and the physical and useful
copy restrictions needed to establish the actor's knowledge. It is not merely a
concrete assignment of physical identities.

For an occupied actor slot s, let E_s(X,Y) mean that its nonempty
convention-supported identities are all Trash or Duplicated in interpretation
Y. Then the actor-established known-discardability predicate is

```text
K_s(X) = H(X) AND forall Y in A(X): E_s(X,Y).
```

Let c be the positional chop slot from literal positive clues, F(X) mean an
established required Finesse, and V(X) mean an available qualifying play or clue.
For a legal occupied discard target d, the knowledge-level condition is

```text
KnownChoice_d(X) = K_d(X) AND AND_{s < d} NOT K_s(X)

ChopChoice_d(X) = (d = c) AND AND_s NOT K_s(X)
                 AND (NOT EarlyGame OR NOT V(X))

DiscardFollows_d(X) = H(X) AND NOT F(X)
                     AND (KnownChoice_d(X) OR ChopChoice_d(X)).
```

Authority legality, acceptance, and original capacity handling remain external
gates. Empty support or an empty actor model cannot establish permission. A
known-discardable chop uses the first branch and remains exempt from the opening
restriction. Hand age and Stable Card IDs do not change c.

This formula follows the existing discard and opening rules. It is a local
predicate derivation, not yet a bounded algorithm for computing its terms.

### Lowest-slot priority requires separate counterexamples

For every earlier occupied slot s, `NOT K_s` means that some compatible actor
interpretation fails to establish its discardability. Those witnesses can differ
between slots:

```text
AND_{s < d} exists Y_s in A(X): NOT E_s(X,Y_s).
```

Consider two actor interpretations and three occupied slots:

| Interpretation | E_0 | E_1 | E_2 |
| --- | --- | --- | --- |
| Y1 | true | false | true |
| Y2 | false | true | true |

The resulting established facts are `K_0=false`, `K_1=false`, `K_2=true`.
Slot 2 is the first known-discardable card. Every individual interpretation has
an earlier expendable card, but neither earlier card is known discardable across
interpretations. Universally reducing a pointwise "first expendable slot" test
would reject slot 2 incorrectly. Requiring one interpretation where both earlier
slots are nonexpendable would also reject it incorrectly.

This table is a counterexample to that quantifier rewrite. It does not claim a
replayed, reachable Hanabi prefix realizing the table.

### Early Game requires one action established across interpretations

Let Q_a(X,Y) mean that action a follows the complete hierarchy in Y and is either
a play or a clue meeting Minimum Value. Then

```text
V(X) = exists action a: H(X) AND forall Y in A(X): Q_a(X,Y).
```

If Y1 permits only play a and Y2 permits only play b, each interpretation has an
alternative, but no particular action is established. Consequently V is false.
The substitution `forall Y exists a` incorrectly blocks chop.

The valid reason for a fixed action may differ between interpretations. With
reason bits R_r and all independent violation gates resolved, complete Follow
needs `forall Y: OR_r R_r(X,Y)`. It is not generally equivalent to
`OR_r forall Y: R_r(X,Y)`. The old per-rule universal reduction therefore needed
replacement, not reuse as a proof of the complete-explanation rule. The 4.03
correction now uses the required order; its ordinary-play/Prompt case demonstrates
the previous observable failure without claiming complete actor elimination.

## Duplication contains another quantified comparison

For a target slot and identity j, let P_j mean that an ordinary target-omission
comparison has a complete compatible explanation with that identity. Let N_j
mean that such an explanation exists without an independent useful supplier.
The existing category contract is

```text
Duplicated_j = Grounded_j AND P_j AND NOT N_j AND NOT PublicTrash_j.
```

Ordinary and absence supports are unioned across compatible alternatives before
their difference is taken. An impossible comparison does not prove duplication.
The target's own meaning is omitted consistently and cannot be its own supplier.
Strong useful-copy restrictions and weak positive exclusions remain distinct.

Therefore E_s is already a statement about complete supports and absence of
counterexamples. Treating it as a Boolean of one physical actor assignment loses
the counterfactual comparison. A purported actor-elimination algorithm must
specify which knowledge interpretation and which complete-assignment variables
each quantifier ranges over, including the target-omission query. Eliminating a
single independent-domain actor matching problem does not establish this full
predicate.

## A proven restricted actor-elimination calculation

Suppose actor slot domains are fixed independently of X, no retained correlation
or useful-copy restriction couples slots, and the only coupling to X is physical
upper capacity. Let c_j be capacity before assigning X, n_j(X) its identity
counts, and N(T) the union of actor domains in a subset T of actor slots. Given
that X respects its own physical capacities, an actor assignment exists exactly
when every actor-slot subset satisfies

```text
sum_{j in N(T)} (c_j - n_j(X)) >= |T|.
```

These are Hall inequalities for independent domains and identity capacities.
There are at most 31 nonempty subsets for five actor slots. If all bad actor
possibilities also form one independent-domain matching problem, their existence
is another conjunction of Hall inequalities; their nonexistence is the OR of
the corresponding violations. Baseline actor nonemptiness remains a separate
requirement.

This removes actor assignments in that specialization. It does not prove a
small relationship state: the resulting masked-count predicates still depend
on X. A conjunction of retained conditional Routes, omission comparisons,
historical Prompt constraints, or alternative action reasons is not generally
one independent-domain domain restriction. The whole bad-actor predicate needs
a derivation before the shortcut applies.

## Exact independent-domain algebra with useful-copy minima

The following stronger result replaces matching traversal for independent card
domains with physical capacities and nested useful-copy lower/upper capacities.
It does not yet handle correlated Routes or eliminate their actor dependence.

Let there be N occupied hidden cards. Each permitted card/identity edge is
classified as strong or weak: a strong edge consumes a useful-copy unit, and a
weak edge does not. Publicly dead assignments can therefore use weak edges even
when their card has strong positive evidence. Edge classes are fixed inputs to
this calculation. For identity j, let c_j be remaining physical capacity,
u_j remaining useful upper capacity, and l_j required useful minimum. Reject
invalid inputs with negative capacities, `l_j > u_j`, or `l_j > c_j`.

For a card subset T, define:

```text
A_j(T) = some card in T has a permitted weak edge to j
B_j(T) = some card in T has a permitted strong edge to j.
```

Define the local function g_j by this complete table:

| A_j | B_j | g_j(T) |
| --- | --- | --- |
| false | false | 0 |
| true | false | c_j - l_j |
| false | true | min(c_j, u_j) |
| true | true | c_j |

The independent assignment problem is feasible if and only if both slacks are
nonnegative for every subset T:

```text
S_0(T) = sum_j g_j(T) - |T|
S_1(T) = N - |T| - sum_{j: NOT B_j(T)} l_j.
```

There are exactly `2 * 2^N` inequalities before trivial cases are removed.
Five hidden cards require 64; a ten-card joint frame requires 2,048. This is
fixed algebra over subsets, not complete-card assignment enumeration.

### Proof by eliminating circulation-cut choices

Construct an integral circulation network with the following lower/upper edge
capacities:

```text
source -> card i                  [1, 1]
card i -> useful gateway j        [0, infinity] for strong permitted edges
card i -> physical gateway j      [0, infinity] for weak permitted edges
useful gateway j -> physical j    [l_j, u_j]
physical gateway j -> sink        [0, c_j]
sink -> source                   [N, N].
```

An integral feasible circulation is exactly a permitted assignment with the
specified physical and useful-copy limits. Feasibility requires every vertex
cut to have upper capacity leaving it at least lower capacity entering it;
the condition is also sufficient by the feasible-circulation theorem.

Fix the cards inside a cut to T. Let sigma and tau indicate whether source and
sink are inside. The contribution from source/card edges and the return edge is
`N*tau - |T|`; sigma cancels. For identity j, let alpha and beta indicate whether
its useful and physical gateways are inside. Infinite outgoing edges force
alpha true when B_j is true and beta true when A_j is true. The finite local cut
contribution is:

| alpha | beta | Local contribution |
| --- | --- | --- |
| false | false | 0 |
| true | false | u_j |
| false | true | c_j*(1-tau) - l_j |
| true | true | c_j*(1-tau) |

Minimize these four choices independently for each identity under the forced
gateway memberships. At tau=0 their minimum is g_j. At tau=1 it is zero if B_j
is true and `-l_j` otherwise. These give exactly S_0 and S_1 above. No infinite
numeric value is needed in an implementation: use the closed tables directly.

Mixed constraints matter. Suppose card p has strong edges to j or k, card q has
only a weak edge to j, `c_j=c_k=1`, and `l_j=1`. Ordinary physical matching is
feasible, and the useful minimum has an eligible card. Together they are
infeasible: T={q} gives `S_0 = c_j-l_j-1 = -1`. Testing physical Hall and useful
minimum coverage separately would miss this conflict.

### Obtain every edge's support from the same cut slacks

Assume the baseline assignment problem is feasible. Consider a permitted edge
from card i to identity j. Requiring that edge to carry one unit only raises its
lower bound from zero to one; its upper bound is unchanged. A cut's constraint
tightens by one exactly when card i is outside the cut and that edge's target
gateway is inside. All other cuts retain their baseline inequalities.

Consequently the edge is supported exactly when, for every T not containing i
and both tau values,

```text
S_tau(T) + delta_tau(T, j, edge_kind) >= 1.
```

Here delta is the increase in the minimized local cost when the target gateway
is required inside. For a weak edge, force A_j=true in the local minimization;
for a strong edge, force B_j=true. The closed deltas are:

| Edge kind | Existing A_j, B_j | delta_0 | delta_1 |
| --- | --- | --- | --- |
| weak | A_j=true | 0 | 0 |
| weak | A_j=false, B_j=false | c_j-l_j | 0 |
| weak | A_j=false, B_j=true | c_j-min(c_j,u_j) | 0 |
| strong | B_j=true | 0 | 0 |
| strong | B_j=false, A_j=false | min(c_j,u_j) | l_j |
| strong | B_j=false, A_j=true | l_j | l_j |

All deltas are nonnegative for valid capacities. Unsupported edges have a tight
baseline cut whose required gateway membership does not increase its cost.
This calculates feasibility and every marginal identity support from one shared
subset preparation and its local deltas. It does not perform a matching solve
per edge. Absent domain edges and infeasible baseline problems have no support.

Only tight cuts need support work. Integer nonnegative slacks mean that
`S_tau + delta_tau < 1` holds exactly when both quantities are zero. Represent
identity predicates below as packed masks, with complements limited to the 25
identities. An upper tight cut forbids these identities on cards outside T:

```text
weak_forbidden = A OR (B AND [c <= u])
                 OR (NOT(A OR B) AND [c = l])
strong_forbidden = B OR (A AND [l = 0])
                   OR (NOT(A OR B) AND [min(c,u) = 0]).
```

A lower tight cut forbids all weak edges and strong identities in `B OR [l=0]`.
Union forbidden masks across applicable tight cuts, then subtract them from
each card's actual strong or weak domain. This avoids a separate tensor of
per-edge deltas. Baseline infeasibility still clears all supports.

The slack sums also admit packed arithmetic. If `count_w(M)` sums identity
weights w selected by mask M, then

```text
sum g = count_c(A) + count_min(c,u)(B AND NOT A)
        - count_l(A AND NOT B)
S_1 = N - |T| - sum l + count_l(B).
```

Standard Hanabi's physical capacities are at most three. Valid nested useful
capacities and minima can be represented through masks for thresholds one,
two, and three after irrelevant excessive useful upper capacity is capped at
physical capacity. Weighted counts become sums of at most three popcounts.
This is an algebraic simplification, not permission to clamp contradictory
lower bounds or negative capacities.

An equivalent cross-check is to reserve the candidate edge, remove card i, lower
`c_j` by one, and, for a strong edge, lower `u_j` by one and replace `l_j` with
`max(0,l_j-1)`. Apply the same inequalities to remaining-card subsets. That form
is useful for proving or testing the delta formula; it need not be the runtime
schedule. Never silently clamp an invalid reserved upper capacity into a valid
problem.

Subset preparation can use packed unions of strong and weak identity masks.
S_0 and S_1 require reductions over 25 identities. Support extraction can reduce
over subset tiles while carrying only the final supported identity masks; it
need not materialize a `[subsets, cards, identities]` bank. This is a concrete
fixed algebra candidate, not a compiled memory or timing measurement.

For actor elimination, c, u, l, domains, and edge strengths may instead be
functions of observer possibility X. The formulas then describe exact
feasibility predicates of X without assigning actor cards. They do not prove
that their conjunctions, complements, or counterfactual comparisons have a
compact retained summary. Conditional Routes must first be accounted for rather
than replaced by independent marginal domains.

## Sufficient summaries and public transitions

At an identity cut, retain the used slot subset T and a summary q of processed
facts. The necessary merging criterion is exact equality of future behavior:
two prefixes can share `(q,T)` only if every remaining identity occupancy
continuation is either accepted by both or rejected by both, for every result
the shared calculation is required to return. Feasibility and marginal support
can then be propagated exactly; provenance unions are safe because every merged
prefix admits the same future continuations.

This continuation equivalence defines a sufficient summary in principle. It
does not provide a small encoding, transitions, or a resource bound. The number
of actor subset words can exceed the number of bits in one word. ORing different
words is not safe when the later query asks whether a particular observer
possibility has no bad actor completion.

Exact lifecycle operations on an already sufficient relation are:

1. A trusted action intersects it with its complete pre-action permission
   predicate. Freeze trust before adding that evidence.
2. A literal clue intersects card domains and the same relation; it does not
   replace the relation with narrowed marginal masks.
3. A public reveal first conditions every dependent relation on the revealed
   identity. Only then eliminate that Stable Card reference.
4. A removal remaps surviving cards and simplifies conditioned predicates.
5. A replacement draw introduces a fresh Stable Card ID with its new physical
   domain. It inherits no relation attached to the removed ID or old slot.
6. Rebuild temporary usefulness restrictions from the new public boundary.
   Permanent trusted identity evidence remains; a vanished supplier can restore
   usefulness, while successful public play makes another copy Trash.

These operations preserve exact relation semantics. Closure of a proposed small
record language and bounded summary under these operations remains unproved.
Conditioning can simplify a relation; repeated conjunction and actor elimination
can add dependencies. Neither effect alone proves a global width bound.

## Actual Route and historical Prompt structure

The next source audit examined `group_choices._route_candidate_choices`,
`group_choices._choose_stage`, `group_choices.decode_choice`,
`prompt_order.stage_attempts`, and `route_constraints`. It identifies a smaller
exact subproblem, but not a replacement for their complete joint calculation.

Once a Route's connector positions and incoming completed-identity facts are
fixed, a historical Prompt prefix P requires:

1. Every original prefix card receives an identity in that stage's historical
   playable set, excluding the connector identity.
2. The selected connector receives its required identity.
3. Every identity occurs at most once among P's original Stable Card IDs.

For an identity occupancy S_j, the third condition is simply
`popcount(S_j AND P) <= 1`, with visible original cards included as constants.
This is identity-local. It can be compiled into an allowed-occupancy mask
without carrying an additional relationship state or enumerating the injective
assignments visited by `prompt_prefix.retained_prefix`. Keeping this local
all-different constraint is essential after usefulness expires: remaining
physical copies can permit repeated identities even though two original
successful prefix plays could not have shared that identity.

This preserves the original relation only if the per-card domains and the local
all-different constraint remain part of the joint calculation. Returning the
prefix's unioned marginal masks would lose it. Other retained groups can still
restrict those same cards.

The fixed incoming facts are a substantive precondition. `_choose_stage` carries
both consumed Stable Card IDs and completed identities from earlier stages.
`stage_unavailable_mask` adds earlier required identities, and incidental prefix
plays change what is safe at the next stage. Historical constraints keep their
original candidate starts and Prompt flags even after live meanings change.
`test_retained_prefix_keeps_cross_stage_and_independent_group_conditions` covers
this dependence: independently fixing an earlier prefix as B2 restricts a later
prefix to B3 rather than G3 after the original red prerequisite expires. The
test was inspected, not executed for this audit.

One candidate for the remaining local calculation is to process each colour's
ranks in ascending order. For fixed played windows, successful cards of that
colour must appear in chronological order with consecutive ranks above the
original stack. Counts and original positions of previously assigned same-colour
cards can check that sequence. Remembering the used-slot subset at the start of
the colour would distinguish earlier-colour cards from those assigned during
this colour. This suggests a finite shared state for fixed windows, but has not
been proved equivalent for all live/retired mixed stages or costed across joint
frames.

The outstanding operation is to gate these constraints by each original focus
identity and select compatible original connectors without enumerating their
Cartesian product. A selected connector changes the prefix window itself;
overlapping Routes share cards and can disagree on their identities. Colour
ordering alone neither eliminates those choices nor proves a small summary.
The stored Route count and the five connection lanes do not bound intermediate
relationship states.

### Observer-safe actor inputs and independent comparison witnesses

The modeled actor must be reconstructed inside the outer observer's constraint
context. Importing actual-actor variant guards or actual-actor semantic masks
can reveal the outer observer's real hidden cards. The safe inputs are the outer
observer membership and complete relation, the actor's literal domains, public
facts, physical constants outside both hidden hands, and the original retained
record and omission selectors.

Ordinary support and target-omission comparison support require independent
witnesses. A compatible assignment establishing S_i need not be the assignment
establishing P_i, and an absence witness for U_i belongs to the corresponding
omission comparison. They share the fixed observer possibility X and the
appropriate retained constraints, not a single arbitrarily selected matching.
Their universal actor predicates must therefore retain their separate
quantification. The tight-cut solver above supplies each independent matching
predicate; combining their marginal outputs after existentially removing X
would still lose the required observer relation.

## Bounds that are established and bounds that are missing

Two additional bounds distinguish useful structure from an unsupported small-Q
assumption.

First, if every observer card has at most five remaining identities, fix an
identity cut and a used-slot subset T of size t. There are at most `5^t`
processed prefixes, and at most `5^(H-t)` remaining complete assignments.
Consequently any Boolean relation has at most

```text
min(5^t, 2^(5^(H-t)))
```

different residual continuation functions for that T. Maximizing over T gives
32 for four cards and 125 for five cards. Actor elimination cannot increase
this abstract bound on a final Boolean relation over those same card domains.
It is not yet a construction: deriving the quotient by enumerating `5^H` hands
would violate the objective. Labels are local to T, so transition routing can
depend on T as well as q and the next occupancy; cheap whole-word shift routing
does not follow automatically. Multiple required support outputs may require
a finer equivalence than Boolean feasibility alone.

Positive literal clues do restrict a card to one rank or colour, hence at most
five identities. Unclued cards can have broader domains, and required actor
copy dependencies explicitly include them. The theorem therefore does not
establish the bound for every observer hand.

Second, small factor count alone is insufficient. For a fixed identity order
`a1,...,a12,b1,...,b12`, consider only these twelve binary factors:

```text
NOT(Present(ai) AND Present(bi)), for i=1,...,12.
```

In a four-card hand, put any three distinct a identities in the same three
slots at the cut after a12. There are `choose(12,3)=220` distinct continuation
functions: the remaining slot may hold exactly the b identities whose partners
were not selected. Two different triples differ on an allowed b continuation,
so cannot merge. Five cards give `choose(12,4)=495` distinct functions. Physical
copy capacities permit these distinct-identity witnesses.

This falsifies Q<=64 for the unrestricted conjunction-of-binary-NAND language
under that fixed order. Any single universal identity order permits the same
construction by pairing identities across its midpoint. It does not prove a
reachable Hanabi history produces those factors. Processing each ai beside bi
also makes this particular matching example inexpensive, so it does not refute
a suitable per-instance ordering method. Such a method would still need an
allowed bounded construction and a proof for overlapping factors and actual
trusted-action histories.

| Quantity | Defensible conclusion |
| --- | --- |
| Card identity mask | 25 identities fit in one uint32. |
| One-hand slot subsets | Four slots have 16 subsets; five have 32. |
| Joint observer/actor frame | Up to ten slots need 1,024 subsets, not one uint32 subset word. |
| Independent actor Hall checks | At most 31 nonempty subset inequalities for five actor slots, under the premises above. |
| Independent physical/useful circulation checks | Exactly two subset-cut families: at most 64 inequalities for five cards or 2,048 for ten cards; all edge supports derive from the same tight cuts. |
| Summary width Q | No proved global bound of 16 or 64 for the actual full predicates. Hand subset count and observer-variant count do not supply it. |
| Retained records | No proved bound of 128 fixed-size sufficient records under repeated trusted observations and elimination. |
| Whole-turn expensive calculations | No proved bound of 32 across observers, owners, omissions, responses, and catalogue actions. |
| Compiled temporary memory | Planning additions are not allocation measurements; the actual replacement does not yet exist. |
| Batched GPU timing | Neither source operation counts nor single-game timings establish the 1,024-game requirement. |

Finite card count gives a coarse event observation: every play/discard removes a
physical card permanently, so at most 50 such removal events occur in standard
Hanabi. This does not prove a fixed-size record bound. One event can require
distinct observer-relative formulas, formulas can contain multiple factors, and
clues and retained connections add relationships. Storing one event identifier
does not store or cheaply solve its exact logical consequence.

The useful next proof obligation is a closed, explicit record grammar for these
knowledge-level predicates, together with its post-elimination continuation
summary and a worst-case record and caller count. A small-domain demonstration,
a Hall-only kernel, or the illustrative Alice/Bob narrowing case would not
complete that obligation. This analysis identifies concrete incorrect reductions
and unresolved bounds; it does not prove that the requested Hanabi algorithm is
impossible.

## Production replacement boundaries

`belief_projection.prepare_literal_boundary` is the only production caller of
`copy_grounding.ground_domains`. It supplies independent literal domains and
physical capacities, with no useful-copy arguments. Its `_literal_frame_grid`
has 2H coordinates. Diagonal observer/owner frames have H occupied slots;
off-diagonal frames can have all 2H occupied slots. Applying the independent
Hall calculation to these complete frames is sound. Treating the two hands as
separate calculations would lose their shared physical-copy restriction.

The returned `GroundedDomains.matching` is still consumed by query frames and
subsequent repairs. An exact replacement must supply a valid witness as well as
support masks. A fixed N-stage construction can choose the lowest supported
identity for the next occupied card, reserve its copy, and calculate support
on the remaining cards. Each chosen supported edge has a complete extension,
so no trial or backtracking is necessary. This constructs one witness rather
than enumerating all accepting assignments. However, it repeats the Hall
calculation up to N times per frame, and needs a whole-turn resource assessment.

All production `repair_grounding` callers pass useful-copy settings or minima;
some additionally refine retained group relationships. None automatically
satisfies the physical-only Hall premises. Leaving them intact during a literal
grounding slice would leave Ticket 4's search-removal criterion incomplete.

The following existing paths all require replacement before that criterion can
be marked complete:

| Mechanism | Production path |
| --- | --- |
| Guard branching | `selected_actions` to `clue_partition_search.initialize_search`, `next_request`, and `resume_search` |
| Complete Route combinations | `grouped_grounding._collect_support` to `group_choices.decode_choice` and `next_choice` |
| Historical Prompt permutations | `prompt_order` to `prompt_prefix.retained_prefix` |
| Matching augmentation | Removed: all independent queries now use fixed subset cuts. |
| Useful minimum assignment | Removed: lower-bound cut families enforce required suppliers. |

This is an inventory, not a second proposed solver or a completed removal.

### Independent useful-copy integration audit

Every production repair frame has at most 2H = 10 coordinates. Most callers
allow N ordinary repairs. `recipient_grounding` instead allows H, and
`good_touch_semantics` allows three. The old positive-minimum routine first
chooses a reversed-demand matching, then retains compatible old assignments;
only the remaining ordinary augmentations consume this repair allowance.
Consequently a new minimum witness can change limited-budget failure even when
complete assignment feasibility is unchanged. This is an internal search-budget
contract, not a Hanabi convention; removing it requires updating its callers
and tests explicitly rather than silently changing their interpretation.

For full-budget independent queries, the two cut families above suffice for
ordinary support and existing zero-or-one useful-copy duplication. For an
unpromised card, additional useful support consists of its live identities
outside the strong forbidden mask with positive useful upper capacity and
zero useful minimum, plus its dead identities outside the weak forbidden mask.
Duplicate support is ordinary support minus that additional useful support.
Promised cards publish no duplicate mask. The zero-minimum restriction preserves
the existing rule that a newly promoted target cannot replace a previously
required supplier. All results remain gated by occupied-card and baseline
feasibility flags.

A support-guided witness can reserve a supported identity at each fixed card
position, decrement its physical capacity, and decrement useful upper/minimum
bounds only for a live strong assignment. This has a complete extension at each
step and needs no backtracking. It repeats support preparation up to N times;
retaining witnesses throughout the pipeline may therefore become unnecessary
work once all consumers stop using augmenting repair.

Two packed subset-union banks, two slack banks, and two forbidden-mask banks
would require roughly 24–40 KB of source-level scratch at ten slots, excluding
compiler allocations. Stream this work within each game; these estimates do
not certify compiled memory. Ordinary and target-omission preparation alone
can reach V*P*(H+1) = 800 frames at five players with 32 variants. Complete Route
alternatives, proposed clues, and responses multiply that work further. Removing
matching traversal alone does not establish the requested whole-turn bound.


### Complete independent grounding without attempt limits

The integration now removes `max_repairs` from the internal public helper and
all production callers. `matching_paths.py` and `matching_minimums.py` are
deleted; alternating-path support and seeded matching are removed. Every
independent physical/useful query uses the same exact cut calculation. A valid
old witness is retained; otherwise fixed supported reservations construct one.
Prior failed contexts still cannot recover through repair.

The old H-recipient and three-copy attempt limits were insufficient in the
presence of required useful minima. A new supplier reservation can displace an
additional old assignment even when only H recipient domains changed or only
three physical copies were excluded. For example, two strong cards with domains
{j,k}, unit physical/useful capacities, and minimum j=1 can retain [k,j].
Reserving j for the first card moves the second card too. Two independently
changed recipient cards then need three ordinary repairs despite a valid full
assignment. An attempt count is not a constraint on valid Hanabi knowledge.

The new ten-slot regression combines this supplier ambiguity with five changed
recipient identities. It requires both supplier alternatives, a complete valid
witness, and absent-card sentinels without an attempt-budget argument. This
establishes the helper contract, not reachability of that particular setup in
a game and not the full trusted-discard inference criterion.

## Identity-local closure and an ordinary Route obstruction

The following identifies an exact restricted representation and a counterexample
to extending it by marginal projection. It is a derivation from the retained
record grammar, not an executed game or a claim that a particular history has
been reached through `HSM.step_selected`.

### A closed identity-local sublanguage with Q=1

For each identity j, let S_j be the subset of current hidden-card positions
assigned j. Every occupied position belongs to exactly one S_j. Store a factor
A_j containing the allowed subsets for that identity. A complete assignment
satisfies this representation exactly when every A_j(S_j) is true.

The following constraints are identity-local:

- A card's literal or retained unary domain determines whether it may belong to
  S_j. Absent positions may never belong to S_j.
- Physical capacity bounds the size of S_j. Useful-copy lower and upper bounds
  constrain its intersection with the cards whose assignment to j is strong
  and publicly useful. The strong-card subset may differ between identities.
- An independently required supplier of j in a fixed eligible set C requires
  `S_j intersect C` to be nonempty. Several such supplier clauses can overlap.
- An equality between cards x and y requires, for every j,
  `[x belongs to S_j] = [y belongs to S_j]`. This preserves equal identities
  without selecting either identity or narrowing either marginal in advance.
- A fixed historical successful Prompt prefix P requires
  `popcount(S_j intersect P) <= 1`, alongside its historical playable domains
  and the selected connector's identity restriction. Multiple fixed prefixes
  may overlap; their conjunction remains identity-local. Visible original cards
  contribute fixed counts to each affected identity's prefix bound.

Conjunction is closed: intersect the corresponding allowed-subset factors.
Literal clues are unary intersections. Public reveal and removal are closed
when performed in the required order: condition the removed position to belong
only to its revealed identity's subset, then delete its position from each
factor and remap surviving Stable Card IDs. A draw extends the position universe
with a fresh card and its independent domain; old factors ignore that new
position. Current physical and useful-copy bounds can be rebuilt as local
factors without erasing permanent evidence.

For this sublanguage, a fixed identity sweep needs only the used-card subset T.
A transition selects an allowed S_j disjoint from T and advances to T union S_j.
Prefixes sharing T have identical permitted future continuations because all
remaining restrictions concern only unprocessed identity factors and unused
positions. Consequently no additional relationship summary is needed: Q=1.
Two fixed sweeps can recover support for every card/identity edge without
enumerating complete assignments. For a ten-card observer/actor frame, T has
1,024 possible values, so its reachability table does not fit in one uint32.
The Q=1 claim does not remove that subset axis or establish compiled resources.

This closure statement excludes arbitrary disjunction, complement, conditional
factor activation, and actor elimination. It also assumes fixed prefix windows
and incoming historical board facts. Selecting a connector can change a prefix
window; earlier incidental plays can change the next stage's safe identities.
Those dependencies are not covered by the fixed-prefix factors above. A trusted
action preserves this sublanguage only if its complete permission predicate has
independently been proved expressible in it.

### One ordinary alternative Route group defeats identity-local projection

Consider three distinct stable cards with these domains:

```text
focus f:       R3 or B3
supplier x:    R2 or G2
supplier y:    B2 or G2
```

One clue group has two alternative Routes:

```text
(f = R3 AND x = R2) OR (f = B3 AND y = B2).
```

This relation is expressible by the existing Route grammar: two rows share the
focus and group identifier, carry their respective focus identity, and each
has one established-Play prerequisite naming its original supplier. It needs
neither a synthetic discard predicate nor a historical Prompt permutation.
Other constraints can leave the listed assignments physically feasible; their
identity multiplicities do not exceed standard copy capacities. This is a
source-representable relation, not a demonstrated reachable clue history.

The assignment `(f=R3, x=G2, y=B2)` is rejected: its red focus lacks the required
red supplier, while its blue supplier does not justify a red focus. Yet every
per-identity occupancy projection of that rejected assignment appears in an
accepted assignment:

| Identity projection in the rejected assignment | Accepted witness (f, x, y) |
| --- | --- |
| R3 occurs exactly at f | (R3, R2, B2) |
| B3 is absent | (R3, R2, B2) |
| G2 occurs exactly at x | (B3, G2, B2) |
| R2 is absent | (B3, G2, B2) |
| B2 occurs exactly at y | Either witness above |
| Every other identity is absent | Either witness above |

Any conjunction of factors depending on just one S_j must therefore admit the
rejected assignment if it admits both valid witnesses. Retaining all supported
occupancies separately for each identity is insufficient, just as retaining
unary card masks is insufficient. This obstruction applies before considering
overlapping groups; overlapping Routes add further shared dependencies.

A sufficient general summary can retain the residual conditional formula for
each group after processing an identity prefix. Two prefixes may merge only
when those residual formulas have the same allowed future continuations, with
all required provenance outputs preserved. Ordered stages additionally need
future-relevant consumed-card and completed-identity facts. Actor elimination
must preserve which residual actor possibilities belong to each observer
prefix. This describes an exact equivalence criterion, but supplies no small
bound on the number of distinct residual summaries. A bit mask of individually
possible Routes is not a proof that combinations of those Routes remain jointly
possible, and Q=1 for the restricted sublanguage does not establish Q<=64 for
the complete engine.

### Previous-rank occurrence state for fixed historical Prompt histories

This is a constructive extension for fixed complete Route and connector choices,
not an implementation or a solution to alternative Route selection or actor
elimination. Source inspection establishes the following geometry fact.
`group_choices._choose_stage` removes consumed Stable Card IDs from the prepared
attempt window. `prompt_order.attempt_masks` then plays the surviving positions
before the fixed connector, together with that connector. Neither operation
depends on prefix identities. Consequently the played and consumed card sets
at every stage are deterministic once active stages and connectors are fixed.
Preserve the existing rule that the selected connector itself is included even
when it is no longer in the attempted-position mask.

For each Route stage s, let E_s be the hidden positions in earlier successful
prefixes of that Route. Let B_s be the fixed unavailable identity set: the
stage's historical or current public base, every earlier prerequisite identity
added by `stage_unavailable_mask`, and the identities of earlier visible or
removed prefix cards. Earlier prerequisites are set facts, including omitted
stages; counting connector events would incorrectly count duplicate facts.
Current prefix public constants remain obligations to check, not earlier facts.
Each Route has its own E_s and B_s; histories from separate groups are not one
shared chronological play sequence.

Consider one colour in ascending rank order. Retain U, the positions assigned
lower ranks of this colour, and P, the positions assigned its immediately
preceding rank. A candidate S assigns the current rank r, with S disjoint from
U. For identity j=(colour,r), the exact source-level unavailable predicates are

```text
blocked_current(s) = [j in B_s] OR [S intersects E_s]
blocked_previous(s) = [j-1 in B_s] OR [P intersects E_s]
playable(j,s) = NOT blocked_current(s)
                AND (r is first rank OR blocked_previous(s)).
```

These equations reproduce `playable_mask` itself, rather than replacing it by
a count of earlier colour plays. That function tests only the current bit and
its immediate same-colour predecessor. Different historical/current bases at
different stages do not invalidate the equations. Fixed connector restrictions
remain their original required masks; do not introduce a new requirement that
the connector passes this prefix-playability predicate.

Define transition E_r(U,P,S) by conjoining the following constraints:

- S satisfies this identity's domains, physical capacity, useful lower/upper
  bounds, and existing identity-local occurrence factors.
- Every hidden or constant current-prefix occurrence of j passes the stage's
  playable predicate and excludes its connector's required identity.
- A historical prefix uses each colour at most once. Enforce this cumulatively
  using its intersection with U union S plus its visible/removed occurrences
  of that colour. Include all constant occurrences, regardless of their rank.
- Apply these conditions for every relevant stage of every selected Route.

Subject to the singleton-colour premise below, no other rank history is needed
for these historical-prefix conditions: the current-rank history is supplied
by S, predecessor history by P, colour distinctness by U, and all public facts
by B_s. Padding never belongs to any of these position sets.

The inner forward recurrence is

```text
F_0[empty,empty] = true
F_(r+1)[U union S,S] |= F_r[U,P] AND E_r(U,P,S).
AllowedColour[T] = OR_P F_5[T,P].
```

A disjoint-subset DP over the five resulting colour factors covers exactly the
occupied positions. Its forward/backward composition supplies globally supported
colour subsets G_c[T]. To recover card/rank support, stream one colour at a time
and initialize its inner backward boundary with H_5[T,P]=G_c[T]. Then

```text
H_r[U,P] = OR_S (E_r(U,P,S) AND H_(r+1)[U union S,S]).
```

A transition contributes its S to rank support exactly when its forward state,
transition predicate, and backward destination all hold. This does not need a
table indexed by both an outer global subset and an inner subset. For witness
construction, choose a suffix-supported outer colour subset and condition the
inner terminal boundary on exactly that subset. Additional useful-copy support
comes from supported transitions whose original useful load leaves room for the
unpromised target; original minimum suppliers remain enforced. These operations
do not enumerate complete hands or accepted prefix assignments.

For N<=10, P is a subset of U. A generic boundary therefore has at most
3**N=59,049 Boolean states: each position is outside U, in U minus P, or in P.
Bit packing takes 1,846 uint32 words, or 7,384 bytes, per ten-slot boundary.
Six forward and six backward boundaries would take 88,608 bytes before other
arrays and compiler allocations. Streaming or recomputation can reduce retained
boundaries; this is not a compiled-memory certification. A generic transition
sweep has at most 4**N quadruple-membership states (outside, U minus P, P, S)
per rank, so the time bound is materially larger than the identity-local DP.

Standard physical capacities give another layout bound: the previous rank has
at most three copies for rank one and at most two for ranks two through four.
There are at most 176 previous-rank subsets of size <=3 and 56 of size <=2 at
N=10. A dense 176-by-1,024 Boolean bank occupies 22,528 packed bytes. This bound
depends on real deck capacities; generic helper inputs with larger capacities
must retain the generic bound. Neither layout establishes Q<=64: for a fixed U,
the rank-one predecessor alone can have 176 possibilities. Route alternatives,
actor quantification, and full compiler resources remain separate obligations.

The remaining compatibility premise is explicit in `prompt_prefix._permutation`:
its input must have one playable identity bit per colour. The implementation
selects colours, places that colour's entire mask on its chosen prefix card,
and adds the entire mask to completed identities. On malformed unavailable facts
this differs from actual card occurrences. For example, mark R2 unavailable but
leave R1 and R3 available. `playable_mask` includes both R1 and R3. A one-card
red prefix receives restriction R1|R3 and marks both completed. A later stage
can then admit R4 even when that earlier card is assigned R1. An occurrence-based
P/S transition correctly sees no earlier R3 and would reject that explanation.
This is a source-level counterexample outside the documented singleton premise;
it is not evidence of a reachable accepted game history.

Thus the P extension removes the need for a monotone-count approximation, but
does not by itself prove compatibility with arbitrary malformed helper states.
Production adoption still requires establishing the singleton-colour premise
for every relevant stage. Replacing mixed live-prefix outcomes additionally
requires proving the existing live colour-set outcome has a bijection to actual
prefix assignments; the live helper currently relies on useful-copy uniqueness
for that property. The bit-level unavailable equations already accommodate mixed
base masks, but do not prove either of these caller invariants. No implementation
or compiled measurement is claimed by this derivation.

### Production invariant for singleton-colour historical prefixes

The following source induction establishes the preceding singleton premise for
Routes created and advanced through the normal production paths, starting from
an initialized state and consistent accepted public transitions. It does not
extend that premise to arbitrary helper inputs or manually assembled records.
References below identify the inspected functions and current source lines.

1. [prerequisite_identities](../../src/rl/conventions/h_group/connection_semantics.py#L801)
   creates singleton prerequisite masks in consecutive rank order, beginning at
   the creation boundary's firework height, all in one colour. The conditional
   successor case in `_plan_focus_prerequisites` uses the same constructor.
   Later lifecycle changes preserve these masks.
   [connection_fields](../../src/rl/conventions/h_group/route_prescriptions.py#L11)
   initializes the cursor and historical fields to zero. Prospective groups
   use this same constructor through
   [_write_meanings](../../src/rl/conventions/h_group/prospective_groups.py#L50).

2. [selected_lifecycle](../../src/rl/conventions/h_group/selected_update.py#L377)
   calls [freeze_before_transition](../../src/rl/conventions/h_group/route_constraints.py#L113)
   before advancing public Route lifecycle. A new row containing a Prompt
   therefore captures every remaining Prompt, including future stages, before
   its first accepted post-creation event advances the board or cursor. The
   saved public board is the creation board: a clue does not advance fireworks,
   and rejected events do not supply an intervening accepted board change.
   Prompt stages cannot already have passed the initial zero cursor before
   this capture. Saved availability and original Prompt flags are retained.

3. Role updates do not create a new Prompt in an old row.
   [retire_public_roles](../../src/rl/conventions/h_group/relationship_lifecycle.py#L29)
   adds identity-only flags or clears unsupported planning roles.
   [_split_response_candidates](../../src/rl/conventions/h_group/route_replacement.py#L219)
   changes a selected response to Play while preserving historical geometry.
   [_higher_record](../../src/rl/conventions/h_group/conditional_response.py#L46)
   changes a conditional response to Finesse. Save replacement copies a complete
   incoming connection rather than appending stages to an old connection.
   [insert_route](../../src/rl/conventions/h_group/route_store.py#L169) requires
   every field except membership and focus identity to agree before merging,
   so merging cannot splice different stage masks or historical bounds.

4. [_insert_supplier](../../src/rl/conventions/h_group/deferred_finesse.py#L135)
   can mark a previously unfrozen conditional stage historical without saving
   a public availability mask. This does not invalidate the prefix invariant:
   the certified stage is not a Prompt, and a row already containing any Prompt
   would have been captured by the preceding ordinary freeze. No subsequent
   updater introduces a Prompt into the otherwise prefix-free row.

Historical stage flags need not form a prefix or suffix: established Play and
conditional stages may interleave with Prompts. The relevant stronger invariant
is that every prefix-producing Prompt within one Route uses the same regime:
the creation/current base before capture, or the single saved historical base
after capture. Non-Prompt stages have no incidental prefix and contribute only
their fixed prerequisite identity. In
[decode_choice](../../src/rl/conventions/h_group/group_choices.py#L575), consumed
cards and completed identities start empty for each selected group's Route.
Thus an unrelated group's live prefix cannot contaminate a historical Route's
completed mask. An earlier live G4 prefix and later historical G1 prefix in one
Route is not produced by these creation and update paths.

The rank induction now follows. Per colour,
[unreachable_identity_mask](../../src/rl/conventions/h_group/trash_semantics.py#L156)
leaves one interval of useful ranks between the played prefix and blocked
suffix, possibly empty. In the prerequisite colour,
[stage_unavailable_mask](../../src/rl/conventions/h_group/prompt_order.py#L19)
adds every earlier consecutive required rank, including omitted stages. This
extends the played prefix without a hole. Its next rank is the current required
identity, which `attempt_masks` excludes from the incidental prefix. In every
other colour, the historical prefix permutation adds at most that colour's one
next playable identity. Adding that identity extends its played prefix by one.
Induction over the fixed stages preserves the interval and hence at most one
playable bit per colour before every historical prefix. Empty or infeasible
prefix outcomes do not introduce any additional identity bits.

This discharges the singleton premise for the inspected production historical
paths. It is a source proof, not a newly executed replay or invariant test.
Malformed helper states remain outside its scope, including the earlier R2-hole
counterexample. Equivalence between live colour-set outcomes and actual prefix
assignments remains unproved; the interval argument does not establish that
bijection. Route alternatives, actor quantification, constructive support and
witness integration, and compiled resource bounds also remain separate proof
and implementation obligations. No implementation change is justified solely
by this appendix beyond the stated historical singleton premise.

## Direct-record actor cuts: next representation obligation

With shared direct records, public actor guards, and no Routes, fix an observer
possibility X. Actor physical capacities are `c_j(X)=C_j-n_j(X)`; live useful
capacities are `u_j(X)=1-v_j-p_j(X)`, subtracting fixed visible and observer
strong suppliers. Preserve failures from negative capacities and incompatible
visible records. The existing upper subset cuts express actor existence H(X)
and ordinary supported bits S(s,j,X); at most 32 actor subsets are needed.

For each live j and actor slot s, derive a separate absence predicate N(s,j,X):
omit s's own direct restrictions and strong charge, pin s to j and reserve its
physical copy, reject visible/observer positive suppliers of j, exclude j from
other positive actor sources, and apply the same cuts to the remaining cards.
Do not combine the ordinary and omission witnesses into one matching problem.
In this no-Route fragment, omission only relaxes the target, so ordinary support
implies omission possibility. Thus
`K_s(X)=H(X) AND NOT OR_j_live(S(s,j,X) AND N(s,j,X))`.
Combine K using the existing priority formula above. Opening action availability
remains unresolved. A direct construction uses one ordinary support calculation
and at most 125 absence calculations with 16 subsets each; this is not a proven
whole-turn work or timing bound.

The retained grammar needs more than its current four operators. Consider an
earlier actor slot with Trash R2/live B2 support and a later known-Trash discard.
No positive suppliers exist; two B2 copies remain. The receiver sees the earlier
actual R2. Receiver assignments using both B2 copies force that earlier slot to
R2, contradicting the later discard's priority. Trusted compliance therefore
requires `count_B2(receiver hand)<=1`, even for completely unclued receiver cards.
Physical SELF feasibility alone permits both copies. Distinct-identity NAND,
equality, positive coverage, and exclusion cannot express this complete relation.
A Boolean DAG of shared masked-count cuts is sufficient symbolically, but its
small retained-size and continuation-width bounds under repeated actions remain
unproved. Persisting old actor-query snapshots would evade that obligation.
