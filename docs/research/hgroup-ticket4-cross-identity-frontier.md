# Cross-identity coverage exclusions: closure and frontier

This is a read-only design derivation for Ticket 4, not an implementation or
performance result. It concerns conjunctions of binary coverage exclusions,
alongside the existing identity-local occurrence factors. It does not establish
closure under arbitrary actor quantification or alternative Route groups.

## Exact binary reduction and history-independent storage

For distinct identities `i,j`, define `coverage_i(C)` as at least one original
card in cohort `C` having identity `i`. Boolean distributivity gives

```text
NOT(coverage_i(C) AND coverage_j(D))
  = AND over x in C, y in D: NOT(X_x=i AND X_y=j).
```

The requested same-cohort case is `D=C`. Terms with `x=y` are tautologies when
`i!=j`, since a card has one identity. If `i=j`, same-card terms instead forbid
that identity at the shared card and become unary exclusions.

Thus keep one incompatibility matrix `B_xy` for each unordered current-card
pair. Entry `(i,j)` forbids the two indicated identities. Different clauses
contribute entries by union, with transposition when the pair orientation is
reversed. This is exact conjunction, not a marginal approximation. A NAND does
not require its own persistent record once all its entries have been merged.
No number of repeated insertions increases the matrix dimensions.

Public reveal/removal is closed. Revealing `x=i` adds the corresponding forbidden
row of every `B_xy` to surviving card `y`'s unary exclusions, then removes `x`
and its matrices. Empty surviving domains remain contradictions. Remap matrices
with surviving Stable Card IDs on compaction; a fresh draw starts with zero
incident matrices. Unrevealed existential removal would generally create
higher-order constraints and is not covered by this closure proof.

A full 25-by-25 matrix needs 20 uint32 words, or 80 bytes. There is no small-domain
assumption in this storage calculation:

| Players | Hand size | Matrices across all observers | Bytes |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 20 | 1,600 |
| 3 | 5 | 30 | 2,400 |
| 4 | 4 | 24 | 1,920 |
| 5 | 4 | 30 | 2,400 |

For the root agent's current byte ledger, adding these matrices to base state
without the relation bank and then restoring the existing coverage bank gives
`5873+2400+800=9073` bytes at three players and
`5494+2400+1600=9494` at five players. Separate unary words, if needed, add at
most 60 and 80 bytes respectively. These are schema arithmetic, not new
measurements or permission to duplicate equivalent persistent facts. A compact
clause representation with transient matrix construction is another option,
but its record count would need a separate bound.

Coverage OR remains a higher-arity identity-local factor; it is not converted
to pairwise constraints by this argument. The full Route alternative relation
in the predicate derivation also remains outside this binary reduction.

## Constructive occurrence-sweep transition

The binary grammar admits an explicit sufficient summary, stronger than saying
only that some residual-function equivalence must exist. After processing an
identity prefix, retain the used-slot subset `T` and, for every unused slot `v`,
a mask `E_v` of its still-unprocessed identities forbidden by already assigned
slots. Intersect these masks with the slot's remaining domain and discard
processed identity bits. Clear fields for used slots. Use fixed per-card value
coordinates throughout the query, not coordinates renumbered after a prefix
changes its allowed domain. Equal tuples are one state, regardless of how the
processed assignments reached them.

For next identity `j`, choose its occurrence subset `S` using the existing
identity-local factor, physical capacity, and useful lower/upper constraints:

1. Require `S` disjoint from `T`, and `j` absent from every `E_s`, `s in S`.
2. Reject any pair within `S` for which `B_xy(j,j)` is forbidden.
3. For every slot `v` outside `T union S`, update
   `E'_v = E_v union UNION_{s in S} B_sv(j, remaining identities)`.
4. Remove `j` from these masks, clear newly used fields, and advance to
   `(T union S, E')`. Reject a state if an unused card has no remaining identity.

The update checks all incompatibilities involving newly assigned cards.
Unprocessed pairs remain in the fixed matrix bank. Therefore histories sharing
`(T,E)` have exactly the same allowed continuations. This proves exact merging
by an explicit constraint signature; neither complete hands nor accepting paths
are enumeration units. It is a genuine extension of the occurrence DP, but an
efficient bounded implementation of signature indexing is still required.

Concretely, fixed-capacity state banks can merge equal signatures and combine
reachability. Reverse co-reachability on the same identity-layer transitions
would recover all supported occupancies; a deterministic witness follows one
surviving transition per identity. Recomputing transitions avoids storing all
edges. A quadratic comparison of every old and new signature is not a cheap
lookup and must be charged if used. No implementation or runtime bound is
certified here.

Canonicalization must precede bounded compaction: remove candidates with zero
forward reachability and those leaving an unused card with an empty remaining
domain; clear used-slot and processed-identity fields; then merge identical
`(T,E)` keys by unioning their reachability words. The finite bound applies to
these distinct live keys, not to the unmerged transition-candidate list. An
implementation cannot truncate that larger list to the state-bank capacity.
The review confirmed this distinction and the bounds below.

## Small positive domains give a finite bound, not 64

Suppose every affected observer card has at most five identities. Fix a used
subset `T` of size `t`, and an identity cut. Each assigned slot has at most five
processed values, so at most `5^t` signatures can have been generated. For each
unused slot, a live signature leaves a nonempty subset of at most five remaining
values. Consequently the number of distinct live signatures is at most

```text
Q(T) <= min(5^t, 31^(H-t)).
```

This is constructive for the explicit forbidden-mask summary above, not a
promise of efficient canonical indexing. At `H=5`, the bounds by `t=0..5` are
`1,5,25,125,31,1`, so `Q<=125`. At `H=4`, they are `1,5,25,31,1`.
Summed across all used subsets, the five-card bound is
`1+5*5+10*25+10*125+5*31+1=1682` states per identity boundary.
Existing identity-local constraints can remove states but cannot increase this
count. The bound concerns observer slots; a joint actor/observer query adds
actor-used-slot state and is not covered by a five-card memory estimate.

One can encode each signature in at most 25 bits using fixed local identity
coordinates, since there are at most five values at each of five slots. This
does not justify direct addressing all `2^25` signatures. Nor does local
numbering supply common `q` labels across different used subsets. A layout with
125 states for every one of 32 subsets has 4,000 signature slots; using the
per-cardinality bounds needs 1,682. Retaining 26 four-byte key banks alone costs
174,928 bytes in the latter layout, before reachability, support extraction,
actor coordinates, and caller state. These costs must replace, not disappear
behind, the earlier optimistic `104Q` prefix formula.

For matrix-incident cards generated by the proposed weak-source NAND operator,
the five-value premise follows from the native source induction below. It does
not require every observer or actor card to have a small domain. Arbitrary
hand-constructed weak records and future operators with different source
constructors are outside that induction; the solver must not silently truncate
their domains or treat them as satisfying the bound.

### Native weak-source induction

These source facts establish the bound for states reached from normal
initialization through accepted production transitions, including previously
retained NAND sources whose positive roles later expire:

1. `authority.initialize_state` (`authority.py:166`) initializes the Good Touch
   bank with `observer_state.empty_good_touch_facts`. There are no initial weak
   records or inherited inferred source identities.
2. The sole native positive-record insertion path is
   `clue_update._insert_good_touch_facts` (`clue_update.py:81`, call at line 109),
   reached from `apply_following_clue` (line 279). It stores the prospective
   touch masks for the corresponding accepted clue group and child memberships.
   The other native caller of `insert_good_touch_facts`,
   `observer_state.retain_revealed_constant` (`observer_state.py:980`), explicitly
   creates `IDENTITY_ONLY` singleton public constants, not weak positives.
3. `clue_knowledge.prepare_clue_evidence` (`clue_knowledge.py:43–80`) constructs
   the clue identity mask and intersects touched recipient geometry with it.
   `identity_masks.clue_membership` (`identity_masks.py:102`) selects one rank or
   one color among 25 identities, hence exactly five identities for a valid
   standard clue. Both giver and recipient geometry are restricted accordingly.
4. `clue_promises._touch_identity_masks` (`clue_promises.py:81–90`) constructs the
   weak branch by intersecting that recipient geometry with repaired support
   and any focus filter, then gates insertion to newly touched cards. It never
   unions in another identity. `project_clue_promises` (lines 418–424) derives
   touch strength from the original `good_touch_trusted` flag, so this weak
   branch is exactly the source of newly created `WEAK_POSITIVE` facts.
   Therefore every native weak record begins with a mask of at most five bits
   on a card that has just received a positive literal clue.
5. `observer_state.insert_good_touch_facts` (lines 285–316) shares an existing
   row only when card, mask, and evidence kind match; it unions memberships,
   not identity masks. `retain_good_touch_identities` (lines 885–901) only
   intersects surviving masks and may demote an entirely dead record to
   `IDENTITY_ONLY`. It cannot widen an existing weak mask or turn a strong
   record into a new broad weak record. Membership remapping, row selection,
   and clearing likewise do not add identities to an individual retained fact.
6. `promise_ledger.prepare_good_touch` applies these exact records through
   `promise_records.apply_records` (`promise_records.py:175`), which intersects
   every applicable record into `local_masks`. With shared memberships, an
   active weak source therefore has `common_local` contained in at least one
   original at-most-five mask. Raw Good Touch reason masks may union several
   records, but that union does not undo the local intersections. Consequently
   `L=raw_literal intersect common_local` has at most five identities.

For omitted-source queries and later source-role retirement, use the stronger
literal anchor: the original positive clue already restricts that present
Stable Card to a rank or color. Later literal clues only intersect its knowledge;
omitting its convention records or retiring their useful roles does not undo
that public clue. `authority.py:896,907` supplies post-action and pre-action
owner masks directly from authority `card_knowledge`. Removal ends that card's
membership in the current hand; a replacement has a fresh Stable Card ID.
Thus a retained NAND's still-present incident cards remain at most five-valued
even if a target-omission query removes their only weak record. A fresh broad
draw is unconnected to the historical matrix and uses the physical-only path.

This is a production-history invariant, not a precondition checked by the
generic insertion helper. `insert_good_touch_facts` accepts any nonzero uint32
identity mask and does not enforce a five-bit limit. For example, a caller can
manually insert a weak six-identity mask on an unclued card with unrestricted
literal knowledge. Such a synthetic state is expressible by that helper but
cannot arise from the native weak constructors just traced. It is not a
counterexample to the induction. Generic backend behavior for such inputs must
be specified honestly; neither dropping the NAND deduction nor silently
compacting more than five values is justified.

## Two layouts for physical neighbors

These are alternative indexing strategies for the same constraint summary;
their key counts and reachability word counts must not be combined selectively.

### Affected-only subset with multiword reachability

If cross-identity matrices involve only `K<=5` observer cards with five-value
domains in an `N<=10` frame, broad-domain actor or observer cards need not
contribute forbidden-mask fields. Keep their assigned-slot subset as an
independent reachability axis. Each `(T,E)` state carries
`ceil(2^(N-K)/32)` uint32 words of reachable other-card subsets. This is one word
only when at most five other cards remain; fewer affected cards can leave more
physical-only cards. At identity `j`, choose observer occurrence `S` and other-card
occurrence `A`; validate their union with the existing occurrence factor and
copy/useful constraints. The signature update depends only on `S`, while the
reachability-word update consumes `A`. Identical signature keys share all the
reachable other-card subsets. This is occurrence-subset convolution, not a
loop over complete actor hands or receiver assignments.

Under those premises the per-affected-subset signature bound survives a ten-card
frame. Summing the signature bounds over affected subsets gives the following
worst-case key and reachability payloads at `N=10`:

| Affected K | Keys per boundary | Other cards | Words per key | 26 key + reach banks, bytes |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 10 | 32 | 3,432 |
| 1 | 2 | 9 | 16 | 3,536 |
| 2 | 12 | 8 | 8 | 11,232 |
| 3 | 92 | 7 | 4 | 47,840 |
| 4 | 296 | 6 | 2 | 92,352 |
| 5 | 1,682 | 5 | 1 | 349,856 |

The byte expression is `26 * keys * 4 * (1 + words)`. Thus five affected cards
still give the largest listed payload, 349,856 bytes, before reverse scratch,
factor data, support outputs, and caller state. This is a possible exact shared-DP
path, not a resource certification or a measurement of actual compiled scratch.
Actor guards or relations that introduce new cross-identity dependencies would
require new signature fields and a new bound.

### Fixed observer subset with one actor reachability word

Alternatively, keep `T` over **all** current observer positions, including broad
domains at cards with no binary-matrix neighbors. Such unconnected cards have
`E_v=0` identically and introduce no value-dependent signature fields. Only the
at-most-five actor slots remain on the separate reachability axis, so every key
uses one uint32 reachability word. Broad observer cards participate in the
observer occurrence subset `S`; actor cards participate in `A`.

The five-value premise is needed only for observer cards incident to a binary
matrix, not for unconnected physical-only observer cards. At fixed `T`, let `a`
be the number of used incident cards and `b` the number of unused incident
cards. Unconnected assigned values cannot affect any future `E_v`. Thus

```text
Q(T) <= min(5^a, 31^b) <= min(5^|T|, 31^(H-|T|)).
```

This retains the conservative 1,682-key five-observer-slot bound and the
349,856-byte 26-layer key-plus-reachability payload. It can avoid multiword
reachability when only a few observer cards are affected, at the cost of
explicitly indexing used subsets of the unconnected observer cards. For
example, with `K` incident cards the sum of the refined key bounds is
`2^(H-K)` times the affected-only key count, not just that affected-only count.
The all-incident `K=H=5` case is the same in both strategies. Neither strategy
establishes whole-caller memory or runtime compliance.

The one-word argument does not permit binary constraints on actor cards or
arbitrary cross-identity dependencies in their frame. Such constraints would
introduce additional future-relevant fields and require another proof. Ordinary
physical/useful counts and identity-local occurrence factors may still involve
both observer and actor positions because their checks finish at each identity.

### Exact reverse edges and support extraction

Save each forward layer's canonical keys and reachable actor-subset words.
In reverse, recompute each original transition and look up its destination in
that saved next-layer key bank. Use the same keys; independently canonicalizing
an unrelated suffix summary would not identify these graph vertices.

For an observer occurrence `S` and actor occurrence `A`, let `F_src` be the
forward actor-subset word of the source key and `B_dest` the backward
co-reachable word of the recomputed destination key. Let `M[A]` have bits for
actor used-subsets disjoint from `A`. If the identity-local factor accepts the
combined occurrence `S union A`, then the accepted edge witnesses are exactly

```text
F_src AND M[A] AND (B_dest >> numeric_slot_mask(A)).
```

The numeric shift is justified by disjointness: the destination subset index
is `U union A = U + A`. Merely intersecting the source and destination words
without this mapping is incorrect. Backward source words union the mapped
destination words over legal transitions, optionally intersecting saved forward
reachability. Start the final layer with only the complete valid observer and
actor subsets accepted, then walk toward the initial layer.

A nonempty edge-witness word certifies every card/identity occurrence on that
transition. Unioning those occurrences gives exact support without enumerating
accepting paths. A single deterministic complete witness follows one edge that
reaches a backward-live destination at each identity. For fewer than five valid
actor positions, the final accepted subset is their valid-position mask, not
an unconditional five-bit full mask.

This reverse method recomputes edges while retaining forward banks. Discarding
those banks too would require rebuilding the corresponding prefixes, increasing
work substantially; the 26-layer memory estimate and the one-reverse-pass work
description must not be combined with an uncharged recomputation strategy.

A loose transition bound also matters. For five affected observer cards, the
number of signature/next-subset pairs per identity is bounded by

```text
SUM_t choose(5,t) * Q_t * 2^(5-t) = 7743.
```

With five other cards, expanding their disjoint used/new subset combinations
adds a factor of at most `3^5=243`. Across 25 identities this bounds about
47 million elementary contributions per joint frame, before signature lookup
or a reverse sweep. Domain restrictions and packed operations can reduce actual
work, but this loose bound does not prove acceptable runtime. Sparse key
construction must merge equal forbidden-mask tuples during every layer, rather
than construct them by enumerating complete hands and grouping afterward.

Eliminating physical neighbors with Hall cuts instead is not automatically a
binary simplification. A neighbor whose only remaining copies are identities
`i,j,k` is impossible if the receiver consumes all three; its Hall condition is
the ternary exclusion `NOT(coverage_i AND coverage_j AND coverage_k)`.
Additional neighbors create overlapping count inequalities. The independent
Hall algebra certifies a fixed frame but does not supply a small residual
signature after symbolic observer-dependent capacities are introduced. Keeping
the extra assigned-slot reachability word avoids this unproved elimination.

## Explicit 125-state obstruction with color-clued cards

Take five observer cards `a,b,c,u,v`, each independently weak positive and
literally clued to a different color. Each has the five ranks of its color as
its domain. Sweep all identities of `a,b,c`'s colors before those of `u,v`.
At that cut consider the fixed used subset `{a,b,c}`.

Write the remaining values as `u1..u5` and `v1..v5`. For the five possible
values of `a`, forbid at `u` respectively

```text
{}, {u1}, {u2}, {u3}, {u1,u2}.
```

For the five values of `b`, forbid at `v` respectively

```text
{}, {v1}, {v2}, {v3}, {v1,v2}.
```

For the five values of `c`, forbid respectively

```text
{}, {u4}, {u5}, {v4}, {v5}.
```

Every forbidden entry is one NAND clause with cohort consisting of its source
card and its target card. Their distinct color domains make the opposite
coverage placements impossible, so the same-cohort NAND has exactly the desired
binary effect. There are 14 clauses in total.

The three chosen values produce `5*5*5=125` distinct forbidden-mask tuples.
Their varying coordinates are disjoint, so none coincide. Neither `u` nor `v`
loses all five values. The continuation relation is the nonempty rectangle
`allowed(u) cross allowed(v)`; distinct tuples give distinct rectangles and
therefore distinguishable future continuations. All assigned cards have
different colors, hence different identities, so every such complete observer
assignment respects standard physical multiplicities, including rank fives.
For a fixed physically compatible two-player outside hand, give the actor one
rank-one card of each color; every receiver choice still fits standard copies.
No strong useful-copy reservation is required. This physical completion is not
a derivation of the clauses from those actor cards' trusted actions.

This disproves `Q<=64` for this fixed-order NAND grammar even with five-value
positive color domains and physical-copy constraints. It strengthens the older
12-pair broad-domain obstruction. It does not prove that a trusted reachable
Hanabi history generates these 14 clauses, or that every adaptive identity
ordering has width above 64. Any ordering-based claim still requires its own
bounded construction and worst-case proof.

## Remaining completeness obligations

The matrix grammar is closed under repeated conjunction, public reveal, and
fresh draws. It is not closed under arbitrary existential or universal actor
elimination: eliminating a multi-valued actor variable can introduce higher-arity
conditions among its neighbors. The complete discard predicate also compares
independently quantified ordinary and omission witnesses, rather than a single
selected actor assignment. No matrix compilation theorem for that predicate is
claimed here.

An actionable next design step is to establish exactly which full actor-action
predicates reduce to these NANDs, then build bounded signature transitions and
account for actor coordinates and all caller-owned state. Adding a 64-state
truncation, enumerating complete receiver hands to construct signatures, or
retaining only projected matrices after a higher-order elimination would not
be justified by this derivation.

## Discard-order NAND retention

The necessary operator below is implemented through the selected transition and
shared occurrence solver. Its production-seam fixture passes in the frozen
validation copy; repository regression and resource validation remain in
progress. This is not complete actor elimination or a replay-proven history.
The query backend enforces the binary exclusions jointly with occurrence
factors, physical copies, and useful-copy bounds before projecting support.

### Necessary theorem with the existing SELF certificate

Keep the implemented discard trust premises: accepted original Follow without
Violation or overflow, publicly dead nonempty target domain, and exactly one
occupied earlier actor slot `e`. Keep shared direct-record membership, no active
Routes, public actor guards, and no actor-owned retained relationship. Let
`L_c = raw_literal_c intersect common_local_c` and require
`D=L_e={i,j}` with two distinct publicly live identities. Every receiving
`variant_live` row must pass the existing complete SELF feasibility and visible
actor-hand certificate, with at least one such row.

For each receiver, construct `C` from all occupied original weak-positive cards
whose `L_c` intersects `D` and for which every identity in `L_c intersect D` is
covered by the original Good Touch positive mask. A weak source has no strong
promise of its own. Crucially, `L_c` may also contain a third identity: do not
require `L_c` to be contained in `D`. The domain checks ignore private receiver
guards; later joint queries conjoin those guards and earlier relationships.
Keep the entire qualifying cohort rather than choosing two members. Cohorts
that cannot simultaneously cover both identities produce a tautology and need
no record.

For a complete receiver possibility `X`, suppose both `coverage_i(C)` and
`coverage_j(C)` hold. SELF feasibility with the fixed visible actor hand gives
a nonempty compatible actor context. Every supported identity of `e` lies in
`D`. Its ordinary assignment also supplies ordinary target-omission support:
with no Routes, omission removes only `e`'s direct fields and relaxes its own
constraints. It preserves the two distinct receiver supplier records. Compiling
the original ledger once therefore supplies the same source fields as the
omitted-earlier ledger.

Each identity in `D` now has a visible independent weak supplier. The absence
query cannot avoid that supplier; concretely, `identity_coverage.refine_absence`
removes the visible weak identity bits from absence support before any further
restricted solve. Thus every supported identity of `e` is Duplicated. The
earlier slot is known discardable, contradicting original Follow for the later
target. Therefore the trusted action necessarily implies

```text
NOT(coverage_i(C) AND coverage_j(C)).
```

Neither both actor identities being feasible nor the absence of other suppliers
is required for this implication. Other suppliers can make further assignments
invalid; this retained NAND alone is not the complete action predicate.
Unrelated strong facts need no new blanket rejection gate: the current SELF
certificate charges their useful-copy loads, and direct earlier-card omission
remains monotone without Routes. Any extension to conditional Route/minimum
dependencies needs a separate proof.

### Concrete fixture and distinguishing expectations

Adapt `_discard_order_equality_boundary(False)` in
`test_discard_inference.py`, retaining its physically completed deck, exact
hands, board, and controlled next two R2 draws:

| Player | Slot 0 | Slot 1 | Slot 2 | Slot 3 | Slot 4 |
| --- | --- | --- | --- | --- | --- |
| Alice, actor | R1 | B1 | R3 | Y3 | W3 |
| Bob, receiver | R1 (`x`) | R1 (`y`) | Y2 | W2 | B2 |

B1 is played and all other stacks are empty. Alice's earlier domain remains
R1/G1, mask `1025`. Widen only Bob's two original literal and weak Good Touch
domains to R1/G1/Y1, mask `1057` (identity indices 0, 10, and 5). The actual
physical cards remain R1/R1. Alice's actual R1 plus Bob's two copies use exactly
three R1s; played B1 and Alice's B1 use two copies. Both alternative actor
identities remain physically possible in this fixture.

Expected checks, not yet executed:

- Original discard of Alice slot 1 follows without overflow. Before and after
  the discard, each Bob source retains marginal mask `1057`.
- The retained pair permits RR, RY, YR, GG, GY, YG, YY and excludes RG and GR.
  A complete restricted query pinning RG must fail despite unchanged marginals.
- Each source's Duplicated mask remains zero: for every possible identity,
  another accepted assignment leaves it without a matching positive supplier.
  This distinguishes NAND from the stronger, incorrect equality operator.
- Bob's real slot-0 play reveals R1. The other original source becomes R1/Y1,
  mask **`33`**, excluding G1. Its R1 is public Trash and its Y1 remains useful
  Good Touch. The fresh R2 draw inherits no restriction or positive role.
- A physically completed mixed actual RG control makes Alice's earlier card
  known discardable. The later discard violates order and must insert no NAND.

The equality special case can remain a simplification when exactly two sources
are each confined to `D`. Equality and NAND insertion must be exclusive for
that removal/observer; emitting both would conflict in the existing fixed slot.
The live-target coverage branch remains disjoint from these dead-target cases.

### Two-word record with exact exclusion lifecycle

The replacement metadata layout fits the same 64 bits:

```text
50 source Stable Card bits
 9 identity payload bits
 5 combined observer/kind bits
```

Use kinds `1=coverage`, `2=equality`, `3=NAND`, `4=exclude`, and encode
`code = 1 + 4*observer + (kind-1)`. Codes 1 through 20 cover all five seats;
zero is unused. Decode `observer=(code-1)>>2` and
`kind=((code-1)&3)+1` only for active codes. For NAND, an unordered pair of
distinct identities has 300 possibilities and fits the nine-bit payload;
for example, sorted `i<j` can use `j*(j-1)/2+i`. Coverage and exclusion need
only a five-bit singleton identity within that payload. Equality ignores it.
Every codec writer, reader, active-membership check, and reveal handler must
use the new layout consistently; old encoded words cannot be reinterpreted
unchanged.

`EXCLUDE(j,C)` means `NOT coverage_j(C)`, equivalently that each original source
forbids `j`. It is identity-local but is not a positive coverage clause.
Condition records before stable-card compaction, through the existing real
public-reveal lifecycle:

- Revealing a source of `NAND(i,j,C)` as `i` yields
  `EXCLUDE(j,C minus revealed_card)`; revealing `j` is symmetric.
- Revealing a source as an identity outside the pair only removes its bit.
  A distinct-pair NAND with fewer than two remaining sources is a tautology
  unless it has already become exclusion; clear such a NAND.
- Revealing an excluded source as `j` is a contradiction. Retain an active
  contradiction, for example empty positive coverage, rather than clear the
  record. Any other source reveal removes its bit; empty exclusion is satisfied.
- Unrelated reveals leave the record unchanged. All conditioning requires an
  accepted removal. Replacement cards have fresh Stable Card IDs and are absent
  from the original cohort.

This explicit exclusion kind avoids mutating observer guards to encode a
historical unary consequence. The observer remains in the record metadata, so
the same all-interpretations query membership applies after conditioning. The
current `_advance_public_registry` conditions relations on both successful and
lifecycle-only rollback paths before compacting hands. Extending that handler
preserves the seam: rollback can reject newly allocated evidence while still
conditioning previously retained records on the real reveal. The actual codec
and atomic-path behavior still require targeted tests before implementation
claims.

The additional kind costs no record bytes, but the existing one-record-per-
removal-per-observer allocation bound depends on emitting only one of the
disjoint operators. It does not establish bounds for multiple earlier actor
slots or arbitrary complete action predicates. Full HSM resource usage remains
a separate obligation even after a small query benchmark passes.

The necessary-inference premises alone do not prove that every cohort member
has at most five identities: they constrain only `L_c intersect D`. The native
weak-source induction above supplies the missing literal-clue bound. Synthetic
broader incident domains are reported as overflow before support is published;
they are never truncated or silently treated as logically infeasible.

### Exact shortcuts and measured query cost

The implementation keeps the fixed observer subset and one actor-subset word
per signature. Two shortcuts
avoid work without changing the fixed structural bounds:

- A transition tile with no forward-reachable source cannot contribute any
  complete witness. Both sweeps leave the accumulator unchanged for that tile.
- An identity can copy the boundary unchanged only if its sole allowed
  occurrence is empty **and** it has no local identity field. The second
  condition ensures that normalization removes no forbidden field and does not
  merge distinct residual states or empty a remaining card's domain. The reverse
  sweep preserves its target and witness and records only the empty occurrence.

In the frozen CPU query workload, 24 small complete-assignment oracle cases
passed before and after these shortcuts. The ten-slot query fell from about
121–128 ms to 16–18 ms. Its compiled temporary allocation was 556,720 bytes;
arguments were 2,575 bytes, outputs 75 bytes, and aliases zero. These numbers
describe one query, not selected-step or catalogue compliance, and do not certify
GPU or mixed-batch latency. Per-game conditions may become selects under vmap.

The integrated checkpoint implementation retains boundaries
0, 5, 10, 15, 20, and 25, reconstructing one six-boundary block during reverse
recovery. Its source-level bank payload is 161,472 bytes rather than 349,856,
at the cost of one additional forward sweep. Canonical sorting reproduces the
original graph vertices exactly, allowing the same reverse edge lookup and
witness construction. The three parametrized complete-assignment oracle cases
pass, covering 24 frames including useful-copy minima and absent positions.
The ten-slot CPU query now compiles to 392,784 temporary bytes, with arguments
2,575, outputs 75, and aliases zero. Its measured calls take about 28–32 ms.
Logs are `/private/tmp/hgroup-ticket4-checkpoint/oracle.log` and `resources.log`.
These measurements still do not certify full selected/catalogue buffers or
mixed-batch performance. The five-player selected-step allocation test is the
next full-runtime measurement.
