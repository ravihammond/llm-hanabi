# Restricted equality learned from discard order

The necessary-only operator below is implemented in `discard_semantics.py`,
with pair equality represented by `identity_relationships.py` and the existing
identity-occurrence solver. The motivating production test passed after failing
on the absent equality. Both marginals remain R1/G1 after the trusted discard;
playing one member as R1 identifies the other original member as R1/Trash.
The draw inherits no evidence or response role. Logs are
`/private/tmp/hgroup-ticket4-discard-equality-red.log` and
`/private/tmp/hgroup-ticket4-discard-equality-green.log`. The implementation does not solve
general competing reasons, actor elimination, or cross-identity relationships.
The stronger two-direction theorem is separate from the implemented operator.

The mixed-source violation control also passes. A visible R1/G1 pair makes the
earlier actor card known discardable, so the later discard remains a violation
and creates no equality. All ten focused discard-inference cases pass, including
the equality case with an unrelated strong positive fact; protected
verification is unchanged at 8,803 individually reviewed differences and zero
replay errors. See [validation evidence](hgroup-ticket4-validation.md).

## Implemented necessary operator and structural gates

The implementation retains equality only under these original pre-action
conditions. They depend on positions, public identity masks, and original
records, never fixture IDs or the receiver's actual hidden identities.

1. `_trusted_discard` requires an accepted discard, original Follow true,
   Violation false, and no state, classification, or projection overflow. The
   original actor has an active interpretation; the removed slot and Stable
   Card ID match the original hand. The revealed identity belongs to the
   pre-action raw literal target mask. The reveal only verifies consistency.
2. The equality branch requires the target's raw literal domain to be nonempty
   and wholly publicly dead. Exactly one occupied actor slot `e` precedes it.
   These cheap checks occur before compiling the common ledger.
3. `_shared_direct_bank` requires each retained Good Touch and Route record to
   have either no membership or full membership across the stored active
   observer rows. The equality branch additionally permits no active Routes.
   There are therefore no Route prerequisites, Finesse roles, or conditional
   minima to change under omission. Strong direct facts remain permitted;
   the complete SELF certificate accounts for their useful-copy charges.
4. Every actor interpretation's hand guards are implied by the raw public
   literal masks; the actor has no retained relationship imposing an additional
   restriction. These are the same common actor premises used by coverage.
5. Compile the original common direct ledger once. For each occupied card `c`,
   define `L_c = raw_literal_c intersect common_local_c`. The earlier pair is
   **`D=L_e`**, required to contain exactly two publicly live identities. The
   raw literal mask of `e` itself need not have exactly two identities: a shared
   direct restriction may establish the pair.
6. In each receiver's own hand, a qualifying source has nonempty `L_c` contained
   in `D`, and its original Good Touch positive mask contains all of `L_c`.
   Exactly two distinct occupied cards must qualify. The implementation keeps
   both; it never selects two from a larger cohort. Source domains may be strict
   subsets of `D`. Additional positive suppliers elsewhere do not invalidate
   this necessary implication. Receiver guards and old relationships are not
   used to shrink this cohort; the query solver conjoins them with the equality.
7. `_receiver_actor_certificates` requires at least one `variant_live` row for
   the receiving seat and certifies **every** such row. Each must have
   `grounding.observer_feasible` true. Each occupied actor card must have a
   nonempty singleton in that row's safe `observer_identity_masks`, intersecting
   its `L_c`. Because it is a singleton, intersection certifies membership in
   both the raw literal and common local domains. An uncertified live row
   disables inference for that receiver; certification is not existential
   across interpretations. The actor's own receiving seat is excluded.

`grounding.observer_feasible` selects the SELF frame, whose modeled owner equals
the outer observer. This complete receiver baseline fixes the visible actor
hand and accounts for physical compatibility, visible local restrictions, and
all hidden and visible strong useful-copy charges.
It is not the joint modeled-actor frame, which can vary actor cards. The
certificate uses `variant_live`, not just `variant_active`: the latter also
requires modeled-actor feasibility and could omit a receiver baseline row.
Together with the shared-ledger and actor-guard premises, the fixed visible
actor hand supplies a compatible actor completion for each complete receiver
possibility. Nonempty marginals alone do not establish this fact.

Compiling the full ledger once is sufficient for source eligibility. With only
direct card-local records and no Routes, omitting
the earlier actor card removes only its own direct fields. It cannot remove or
alter either distinct receiver source's domain or positive mask. Thus the
source fields equal those obtained from the earlier-card-omitted ledger; an
extra compilation would not change the proof. Omission only relaxes the
earlier card's own local constraints and useful-copy promise, providing ordinary omission support for every
identity supported before omission. This argument would need revision before
allowing Route or conditional dependency records.

For mixed sources, a weak positive copy rules out an absence witness, while a
strong positive copy consumes the live identity's useful-copy capacity and
rules out promotion of the target. Either establishes duplication for every
supported earlier identity. Strong conflicts can exclude complete assignments
from the receiver baseline; they cannot invalidate the actor completion already
certified for an assignment in that baseline. Thus no global ban on strong
facts is needed. The initial implementation had such a restriction, and an
unrelated strong R3 fact exposed its unnecessary loss of equality inference.

The source pair therefore cannot be mixed after a trusted later discard, by
the necessary theorem below. `insert_equality` preserves that factor on the two
original Stable Card IDs. This does **not** assert that every equal assignment
explains the action. The existing live-target coverage branch retains its
singleton, live-identity, and non-Chop gates; the dead-target equality branch
is disjoint from it.

## Sufficient premises for the complete restricted predicate

Let `o` be the receiving observer, `a` the acting player, `d` the discarded
position, `e` the only occupied actor position before `d`, and `x,y` two distinct
Stable Card IDs in `o`'s hand. Let `D={i,j}` contain two distinct publicly live
identities. The following stronger premises establish the two-direction result
below. A necessary-only equality operator needs fewer assumptions, distinguished
in the next section. All premises concern the original pre-action state:

1. The accepted action is a discard, with original Follow true, Violation false,
   and no state, classification, or projection overflow. The actor has an active
   interpretation. The reveal agrees with the pre-action literal target facts.
2. Exactly one occupied actor slot precedes `d`. The target's nonempty raw public
   literal domain is contained in public Trash. No retained Finesse can apply.
   Consequently the target is known discardable whenever the actor context is
   nonempty; Chop and Early Game cannot provide a different explanation here.
3. Slot `e` has raw public literal domain exactly `D`. Its shared direct ledger
   leaves both identities available. Actor guards are implied by public literal
   knowledge, and the actor has no retained relationship imposing another
   restriction. Use the same shared-membership premise as the coverage fragment.
4. `x` and `y` have raw public literal domains exactly `D`, and their original
   target-omitted ledger domains are exactly `D`. Each is independently weak
   positive for both identities. Neither has a strong useful-copy reservation,
   minimum, or independent conditional role. Together they are the exhaustive
   positive suppliers of `i` and `j`, excluding `e` itself.
5. Every other occupied actor or observer slot has a public literal domain
   excluding `D`; all other hands visibly exclude `D`. No identity in `D` has
   been played or discarded, and each has at least three physical copies.
   More generally the required ceiling is at least the two supplier positions
   plus one actor position after all fixed outside loads are subtracted.
6. For this first operator, use no active Routes. Independent direct Good Touch
   and identity-only records may remain, subject to the preceding gates. This
   makes useful roles fixed and rules out alternative Route restrictions,
   Prompt minima, candidate-order dependencies, and required Finesse. A later
   extension must prove those cases separately rather than merely remove this
   gate.

These stronger gates use arbitrary positions, identities, and original record
membership; they do not recognize fixture card IDs. Supplier eligibility is
defined by the original direct ledger after omitting `e`; under the implemented
card-local fragment its source fields equal those of the full ledger, as shown
above. Never replace original masks by displayed useful-only Good Touch notes.
Empty domains or absent occupied positions fail the premises; they are not
evidence of truth.

## Smaller necessary-only equality operator

For a first **necessary inference**, neither uniform support for both actor
identities nor the three-copy availability premise is required. It suffices that:

- Actor knowledge is nonempty for each complete retained receiver possibility.
- In every applicable actor interpretation, the earlier card's nonempty support
  is contained in the same two-element set `D`.
- The receiver's two distinct independent positive sources have nonempty domains
  contained in `D`, and their source status applies throughout those actor
  interpretations. Shared direct records establish this without inspecting the
  receiver's physical hidden identities.
- Omitting the earlier card's own direct records preserves other source records
  and relaxes its constraints. There are no conditional group/minimum changes
  that could invalidate this monotonic omission premise.

Suppose a receiver assignment gives different identities to the two sources.
Then each member of `D` has an independently positive source visible to the
actor. Every convention-supported identity of the earlier card has ordinary
target-omission support: its ordinary assignment is also an assignment after
relaxing the target's own direct restrictions. No absence assignment can avoid
the visible source for that identity. Every supported identity is consequently
Duplicated, even if physical capacities exclude one member of `D` from the
earlier card's support. The earlier card is known discardable in every applicable
actor interpretation.

Every legitimate later-slot discard contradicts that known earlier discard:
the Known branch chooses the lowest known slot, and the Chop branch requires
that there be no known discardable card at all. Therefore a trusted later
discard rules out mixed source assignments and necessarily implies `x=y`.
Additional positive suppliers do not invalidate this implication; they might
also rule out some equal assignments. Equality alone is then a necessary factor,
**not** the complete action predicate. The chosen target need not logically be
public Trash for this implication, but retaining that gate for the first
operator keeps it disjoint from existing live-target coverage insertion.

Nonempty actor knowledge remains mandatory. A concrete sufficient certificate
is the visible actual actor hand satisfying the common raw ledger and public
literal masks, with a complete receiver baseline already accounting for that
hand's physical/useful loads. No private actor guards or actor relationships may
add an unexamined restriction. This uses actor physical cards only as a valid
existence witness visible to the receiver; it does not substitute their actual
identities for the actor's supported knowledge. A mere nonempty receiver
marginal or capacity for `i,j` is not that certificate.

The full two-direction derivation below retains the stronger gates to show
that equal assignments also have legitimate action explanations. The production
implementation uses the necessary-only theorem and does not claim full action
conditioning from it.

## Baseline compatibility and actor ignorance

Let `R(X)` denote a **complete** retained observer possibility, including physical
copy compatibility with the visible hands and the shared direct constraints.
It must not mean merely that every coordinate is in a supported marginal.
Actor nonemptiness `H(X)` is a separate proof obligation.

A sufficient construction under the gates above is:

- The visible actor cards satisfy their public literal and shared local record
  restrictions. Check this through the receiving observer's safe outside-hand
  information, not through that observer's actual hidden identities.
- `R(X)` includes the physical and useful-copy loads of these fixed visible
  actor cards and the other visible hands. Thus they form a compatible actor
  completion for each retained `X`.
- Hold all actor cards except `e` at that completion. Replace `e` by `i`, or by
  `j`. Only two observer positions can consume either identity, so at least one
  physical copy remains for either replacement. No other strong positive source
  can consume its useful-copy capacity: the only other sources are weak `x,y`.
- All other identities and their physical/useful constraints are unchanged.

This proves nonempty actor knowledge and support for **both** `i` and `j`, for
every `X` in the retained baseline. It also proves ordinary target-omission
support for each identity of `e`: removing `e`'s own local meanings cannot
invalidate either completion, and its raw literal domain remains `D`.

The baseline condition is essential. Copy availability for `i,j` alone does not
prove actor existence: the remaining actor cards could conflict with `X` on a
different identity. If a caller cannot establish the complete fixed-card
completion above, it must retain an exact `H(X)` condition through the shared
joint solver or decline this restricted operator. It must not insert equality
after silently assuming `H(X)` from nonempty marginals.

## Exact action predicate in this fragment

The actor sees the observer's actual assignment `X`; the observer must retain
all candidate assignments consistent with the action. Define

```text
C_i(X) = (x=i OR y=i)
C_j(X) = (x=j OR y=j).
```

For either `k` in `D`, ordinary omission support exists by the construction
above. If `C_k` holds, a visible independent positive source supplies `k`, so
there is no absence explanation. If `C_k` fails, the completion with `e=k`
has no other positive `k` source and respects physical and useful-copy bounds;
it is a complete absence witness. Therefore

```text
Duplicated_k(X) = C_k(X)
KnownDiscardable_e(X) = C_i(X) AND C_j(X).
```

This establishes the actor's knowledge across both possible identities, rather
than substituting the observer-visible physical identity of `e`. There are no
additional private actor interpretations under the structural gates. The chosen
target is known public Trash, and `e` is its only earlier occupied position, so
the original lowest-slot rule gives

```text
DiscardFollows_d(X) = H(X) AND NOT (C_i(X) AND C_j(X)).
```

Because `x,y` are both in the two-element set `D`, the rejected assignments are
exactly `(i,j)` and `(j,i)`. Among complete baseline possibilities, observing the
trusted discard therefore retains exactly `x=y`. It need not narrow either
individual identity mask.

An additional identity in either supplier domain invalidates this equivalence:
with domains `{i,j,k}`, `(i,k)` and `(k,j)` can follow while `(i,j)` cannot. That
is the documented cross-identity exclusion case, not equality. Additional
earlier occupied actor slots likewise require separate knowledge-counterexample
conditions and are outside this operator.

## Occurrence representation and lifecycle

For each identity `k`, let `S_k` be its assigned slot subset. With pair positions
`P={x,y}`, equality is exactly the identity-local factor

```text
F_k(S_k) = [(S_k intersect P) is empty OR (S_k intersect P)=P].
```

Each card receives exactly one identity in the existing partition solver, so
conjoining these factors for all 25 identities is equivalent to equality. No
extra relationship state dimension, actor-hand enumeration, or Cartesian
assignment enumeration is required. Intersect these factors with existing
coverage, physical/useful-copy constraints, and every complete choice. Ordinary,
target-omitted, promotion, and absence queries must all preserve the equality.

One new equality tag can use the existing two-word record format: its two
original Stable Card bits, receiving observer, and tag; its identity field is
unused until a reveal. The target is public-dead, whereas the existing coverage
operator requires a public-live target, so these two insertion cases are
disjoint. Each removal contributes at most one record per receiving observer;
the existing `50*(P-1)` record bound remains sufficient **for these two
restricted operators**, not for the full future predicate language.

When one equality member is publicly revealed as `k`, remove that Stable Card
bit and convert the same record into singleton coverage requiring the remaining
member to be `k`. If its current domain excludes `k`, retain the contradiction;
do not widen its domain or discard the relation. Subsequent matching reveal
satisfies the singleton coverage; a different reveal leaves an active empty
coverage clause. Revealing an unrelated card leaves equality unchanged.
Replacement draws have fresh Stable Card IDs and never inherit the relation.

Conjunctions of these equality and coverage records remain identity-local under
these reveal/removal operations. This proves local representation closure for
the stated operators, not closure under arbitrary future trusted actions.

The necessary argument also works for an entire cohort of at least two positive
sources with domains contained in `D`: any two differing members cover both
identities, so the cohort must be all-equal. Its occurrence factor permits
either none or all of the cohort at each identity. However, revealing one member
then requires **every** remaining member to equal the revealed identity. For
cohorts larger than two, converting to the existing OR-coverage tag would be
wrong. Such an extension needs a pinned-all-members mode/tag (or another proven
equivalent encoding); pair equality needs only singleton coverage.

Multiple earlier actor slots may independently generate different equalities.
One record per removal/observer does not hold all such conditions. The first
operator must therefore restrict itself structurally to exactly one earlier
occupied/relevant slot; it must not select the first available equality and
silently discard other deductions. Supporting multiple earlier slots requires
an explicit multi-clause encoding and revised per-removal storage proof. The
game's finite hand size bounds their count, but does not by itself establish
that the complete implementation meets the existing byte limit.

## Concrete production-seam fixture

Use the existing `test_discard_inference.py` style: a physically completed deck,
an initialized two-player HSM, explicit original weak facts, and real selected
advancement. This is a proposed focused state fixture, not a replay-proven full
history.

| Player | Slot 0 | Slot 1 | Slot 2 | Slot 3 | Slot 4 |
| --- | --- | --- | --- | --- | --- |
| Alice, actor | R1 | B1 | R3 | Y3 | W3 |
| Bob, observer | R1 (`x`) | R1 (`y`) | Y2 | W2 | B2 |

Public board: B1 played, all other stacks empty; no discards. Use fewer than
eight clue tokens so the discard is legal. Alice slot 0 and Bob slots 0–1 have
public literal domains `{R1,G1}`; all remaining cards have their displayed
singleton literal domains. Only Bob's two source cards need independent weak
Good Touch records, each retaining `{R1,G1}` with shared observer membership.
Use no Routes, no private guards, and no actor relationship. The three physical
R1 copies are exactly Alice's earlier card and Bob's pair; played B1 plus Alice's
B1 use only two of its three copies. All other listed identities are distinct.

Before Alice acts, Bob permits RR, RG, GR, and GG; both marginals are unchanged
two-identity masks. Alice sees RR but still considers her slot 0 to be R1 or G1.
The latter has no supplier, so slot 0 is not known discardable; public-dead B1
at slot 1 is the first known-discardable card. Selected discard of slot 1 must
have original Follow true and no overflow, then retain exactly RR or GG for Bob.
No Prompt, Finesse, or new useful-copy reservation is created.

Verify the relation through the production restricted-query seam by excluding
R1 from one source while pinning the other to R1: that complete assignment must
be infeasible although both marginal masks still contain R1/G1. Then publicly
reveal/remove `x` as R1, for example by its playable rank-one play. The retained
factor must identify original `y` as R1; it is now public Trash because R1 was
played. A replacement draw must receive no equality-derived identity evidence.
Finally, use the physically valid mixed-source RG control: Alice's earlier slot
is then known duplicated, so discarding slot 1 must not generate trusted equality.
