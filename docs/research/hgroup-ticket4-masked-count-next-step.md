# Masked-count retention: minimal extension and limits

Scheduling update (2026-10-03): follow the strict numeric order in the
[master checklist](hgroup-tickets-4-5-checklist.md), which names the current item.
This historical proposal is not a separate work queue; use it only as evidence
for the current criterion, without advancing later criteria in parallel.

This design began as a source-level investigation on 2026-10-03. The final
section records the subsequent production-seam RED and candidate work.
It addresses the unclued-observer example at the end of
[predicate derivation](hgroup-ticket4-predicate-derivation.md).

## Minimal operator within the current encoding

Retain `count_j(C) <= k`, where C is a cohort of original Stable Card IDs and j
is one identity. Generalize the existing exclusion operator: encode its nine-bit
payload as `j + 25*k`. Existing exclusion has k=0, so its bytes and the current
NAND-to-exclusion reveal conversion keep their meanings. Bounds 0 through 5
need at most payload 149. The fifty source bits and five-bit owner/kind code
remain unchanged; no additional persistent array or kind tag is necessary.

At insertion, reject malformed identity/bound inputs explicitly. An upper bound
at least the cohort size is a tautology and allocates nothing. A negative bound
is contradiction, represented by the existing active empty-coverage record.
The existing one-record-per-removal/observer allocation and conflict detection
remain necessary; this encoding does not allow several independent cuts to
silently share that coordinate.

For the selected query frame, map the cohort to its hidden position subset C.
Conjoin `popcount(S_j & C) <= k` with identity j's existing occurrence factor.
All other identity factors are unchanged. This requires no additional
continuation state: Q remains one for this operator. It accepts unclued domains
of all 25 identities and does not activate the cross-identity solver's
five-values-per-incident-card premise. Existing physical, useful-copy, and other
retained factors must still be checked jointly.

For an accepted revealed cohort member, first remove its Stable Card ID and
replace k by `k - [revealed identity == j]`. A negative result becomes active
empty coverage; a bound at least the surviving cohort size disappears as a
tautology. Otherwise retain the shortened cohort and adjusted payload. Reveals
outside the cohort and rejected actions leave it unchanged. Later draws do not
join the original cohort. Publicly playing j does not erase this learned
identity-count relation on the surviving original cards.

This changes no record size: the current five-player relationship bank still
uses `50 * 4 * 8 = 1,600` bytes. It adds only an occurrence-count comparison in
the existing record compiler. Neither compiled buffers nor latency have been
measured, and existing insertion capacity does not prove complete inference
fits the bank.

## General masks are a different extension

The operator above is masked count only for a singleton identity mask. An
arbitrary identity set A requires `sum_j_in_A count_j(C) <= k`. There are
`2^25` possible sets, so the current nine-bit payload cannot represent arbitrary
A. A width-preserving redesign is possible in principle: five six-bit Stable
Card IDs (30 bits, using 63 as absent), a 25-bit identity mask, a three-bit bound,
a three-bit observer, and a three-bit kind total 64 bits. This relies on every
cohort originating in one hand of at most five cards. It would replace the
shared bitmap encoding for all operators and their lifecycle/compiler readers;
it is not the minimal singleton extension.

An arbitrary-mask upper bound can express every physical-only independent-actor
existence cut. For actor-slot subset T with domain union N(T), fixed capacities
C_j before assigning observer cards, and observer occurrence counts n_j:

```text
sum_j_in_N(T) (C_j - n_j) >= |T|
iff count_N(T)(observer cohort) <= sum_j_in_N(T) C_j - |T|.
```

At most 31 nonempty actor subsets give a conjunction of such records. Negative
thresholds are contradictions and thresholds at least the hand size are
tautologies. This is exact only for independent domains with physical upper
capacities and the documented capacity-validity conditions. Useful-copy cuts
also contain terms such as `min(C_j-n_j, U_j-p_j)` and do not generally reduce
to one unweighted masked count. Ordinary/omission support combinations and
known-discard priority additionally require Boolean structure, not just a
conjunction of existence cuts.

Across an identity sweep, a general-mask record needs a residual count: add
`popcount(S_j & C)` when j belongs to A, reject above k, and forget the counter
after A's last identity. A nontrivial upper bound has at most k+1 live values;
a coarse hand-size bound is six including all possible counts. For m
overlapping records, multiplying these bounds is exponential. Neither a small
combined continuation quotient nor closure within the current record capacity
has been proved. Single-identity occurrence factors avoid this extra state
because the entire condition is evaluated at one identity.

## Production-seam test sequence

The next TDD slice should exercise the existing selected transition, not only
record insertion. Construct an actor whose first slot has literal R2/B2, with
R2 publicly Trash and B2 live, and whose second slot is established Trash.
The receiver sees the first card is R2; two B2 copies remain available before
assigning the receiver's unclued hand. Give the remaining actor cards fixed
non-B2 identities so they introduce no further matching obstruction, and omit
independent positive B2 suppliers and required Finesses. A known-Trash target
uses the existing priority branch rather than the Early Game chop exception.

Choose an actual receiver hand with at most one B2 so the original discard is
Follow, then run `selected_turn`. Through `repair_query_frame`, pin two original
receiver cards to B2 and require rejection despite physical feasibility; pin
only one and require a surviving complete explanation. Broad unpinned marginal
masks should remain broad where both identities still have complete witnesses.
This is the next proposed fixture, not an executed or proven reachable history.

Follow with accepted reveals of a counted B2 member and an unrelated-identity
member, checking the remaining allowance through the same query seam. Check a
replacement draw independently so it cannot inherit membership. Original
Violation/unclassified or overflowed discards must not insert the relation.
The discard-side derivation must establish the whole fixture predicate before
enabling this operator; observing the actual reveal is not permission to use
hidden receiver truth.

The singleton extension expresses the stated capacity-exhaustion fragment
exactly. It does not establish the full actor-knowledge discard predicate,
arbitrary masked-cut retention, repeated-action bounds, or Ticket 4 completion.

## Concrete selected-turn fixture

The original source-only fixture design below was subsequently exercised by
the production-seam test recorded at the end of this document. Reuse
`cases.authority_boundary`, `complete_deck`, `cases.selected_turn`, and
`_bob_source_assignment_is_feasible` from the existing discard-inference tests.
Follow `_discard_order_equality_boundary`'s construction pattern, with no Route
or Good Touch insertions:

```text
hands = {0: (1, 0, 7, 12, 17), 1: (21, 5, 10, 15, 20)}
Alice: R2, R1, Y3, G3, W3
Bob:   B2, Y1, G1, W1, B1
fireworks = (2, 0, 0, 0, 0)
```

Keep Bob's five `card_knowledge` rows fully unrestricted and all his positive
rank/colour markers zero. Set Alice's knowledge rows to singleton actual
identities, then widen slot zero to `(1<<1)|(1<<21)`, R2/B2. Mark Alice's slot
zero as rank two and slot one as rank one, so the intended target is positively
clued and cannot be Chop. Set five information-token bits. Add two to
`num_cards_dealt`, subtract two from `remaining_deck_size`, and call
`complete_deck(authority, {**hands, 2: (0, 1)})` to charge both publicly played
red cards as well as the ten held cards. Initialize the HSM and set
`early_game_active=False`; leave its Route, touch, and relationship banks empty.

This boundary respects physical multiplicities. The played R2 and Alice's R2
use exactly its two copies. Played R1 and Alice's target use two of three R1
copies; the sorted remaining deck's next draw is the third R1. Bob holds one
B2 and the other remains undrawn. There are 38 undrawn cards before the action.
As with the existing equality fixture, this is a controlled production seam,
not a replay-proven history of legal clues and convention transitions.

The real action is `cases.selected_turn(state, authority, 1, num_players=2)`.
This repo encodes discards as `0..H-1` and plays as `H..2H-1`:
`authority_actions.decode_actions` uses `action_ids < hand_size` for discards,
and the real-turn helper passes the ID unchanged to the engine. With H=5,
action 1 discards slot one; action 6 would play it.

Before acting, Alice sees one B2 in Bob's hand, leaving an ordinary B2 witness
for her R2/B2 slot zero. No positive B2 supplier is retained; omitting her slot
zero's own meanings leaves the same absence witness, so B2 is not Duplicated.
R2 is permanently Trash, but B2 is live and not playable at blue height zero.
Consequently slot zero is not Known Trash. Slot one's singleton R1 is permanent
Trash and is the first Known Trash. Alice's other three singleton rank threes
are live and nonplayable; there are no Route response obligations, and Early
Game is off. The original action should therefore be Follow, not Violation,
with no overflow. Those are fixture preconditions to assert before relying on
any learned relation, not results established by this source-only audit.

For a physically feasible Bob assignment X, his visible actual Alice hand
certifies actor existence. Her later three singleton cards introduce no B2
competition. Her earlier slot has a B2 witness exactly when X contains at most
one B2. At two B2 copies, that slot is forced to Trash R2 and precedes the
discarded R1, making action 1 a priority Violation. Thus the entire actor-action
predicate in this boundary is `count_B2(original Bob cohort)<=1`.

The first red test should assert:

1. Before the discard, the existing observer-guard query helper accepts first
   slots `(21,21)`. A physical completion is `(21,21,5,10,15)`; it does not alter
   the real authority hand. This rules out ordinary copy-count rejection.
2. The selected discard is Follow, not Violation, without overflow.
3. After it, the same helper rejects `(21,21)` but accepts `(21,5)` and `(5,10)`.
   It reaches the production owner-query/`repair_query_frame` path. Querying
   original slots three and four similarly should reject two B2 copies,
   ensuring the relation covers all five original IDs rather than two chosen
   test positions.
4. Each individual original Bob card still supports B2 and Y1. Do not assert
   the full 25-bit mask: ordinary physical knowledge already removes some
   identities, including exhausted R2 and the R1 drawn into Alice's visible hand.

Current `_equality_sources` requires both earlier identities to be live, so it
rejects this R2/B2 pair; it also requires positive supplier sources, which Bob
lacks. Its existing inference should therefore leave the two-B2 possibility
feasible, producing the intended failure at the post-discard joint query.
The expected RED is now confirmed below. As a later trust-gating control, changing
Bob's actual first two cards to B2/B2 should make the original discard violate
the earlier-slot priority and must not teach a relation.

## Generic derivation boundary for integration

The inference must come from actor-support predicates, not a check for these
particular ranks, colours, or physical receiver cards. For the independent
physical-only direct fragment, let C be capacities before assigning the receiver
cohort, let n(X) count that cohort, and let D_t be public actor domains. Pinning
actor slot s to live identity j reserves one copy. For every subset T of the
remaining actor slots, the exact matching condition is

```text
count_N(T)(X) <= sum_i_in_N(T) C_i - [j in N(T)] - |T|,
N(T) = union_t_in_T D_t,
```

together with `count_j(X)<=C_j-1` for the pinned card and the original capacity
validity conditions. These are the same subset cuts used for actor existence,
with the pin reservation accounted for. No actual hidden receiver identities
are substituted for n(X). Ordinary and omission predicates require separate
witnesses when positive records exist, as derived in the predicate document.

For a publicly Trash target at slot d, a physical-only fragment with no positive
suppliers requires each earlier slot s to retain at least one live support:
`H(X) AND AND_s<d OR_j_live S(s,j,X)`. Here H is actor existence and S is the
pinned support predicate above. This expresses the complete lowest-slot
priority rule for this fragment; it is not merely an existence check on the
discarded target. In the concrete fixture, SELF feasibility entails H and every
cut involving the other fixed actor cards. There is one earlier slot and one
live candidate, so simplification leaves exactly `count_B2(X)<=1`.

A general integration should construct shared actor predicate cuts, simplify
them, and lower a remaining supported singleton-count atom to the retained
operator. It must certify which cuts are implied by the receiver's SELF domain,
preserve distinct ordinary/omission witnesses, and identify unsupported lowering
rather than claim exact inference for those predicates. The current record layout
can encode one such atom at this event/observer coordinate; it cannot silently
encode multiple independent atoms there. General domain unions, disjunctions
over live identities, useful-copy capacities, and several earlier slots require
the broader Boolean predicate representation and bounds that remain open.
Recognizing this fixture by literal identity constants or relying on its actual
Bob cards would bypass that derivation and would not be a valid integration.

## Production RED and exact single-alternative fragment

The new production test
`test_trusted_discard_limits_unclued_copy_count_without_narrowing_each_card`
fails at the intended post-discard joint query. Bob is entirely unclued, the
two-B2 possibility is physically feasible before the action, and Alice's real
discard returns Follow=true, Violation=false, and no overflow. The same joint
possibility incorrectly survives afterward. Full output is retained in
`/private/tmp/hgroup-ticket4-unclued-copy-red.log`. No runtime source was changed
before observing that failure.

A general sufficient fragment admits exact elimination without constructing
the larger Hall predicate. Require no active Route or positive-touch records,
no private actor guard restriction or actor-owned relationship, a publicly
dead target, exactly one earlier occupied card, and a singleton literal domain
for every other actor card. The earlier domain can contain any number of dead
alternatives but must contain exactly one live identity j. These are semantic
premises independent of colours, ranks, receiver identities, or test values.

For each receiver possibility X, its feasible SELF frame and receiver-visible
actor hand establish nonempty actor knowledge. All actor cards except the
earlier card are fixed by literal knowledge. Replacing the earlier card's
visible dead identity by j frees one dead copy and consumes one j copy; all
other constraints remain unchanged. Thus a live witness exists exactly when
one j copy remains after assigning X and all other visible cards. The earlier
card is not Known Trash exactly under that condition, so the target remains
the first Known Trash precisely when the count cut holds.

The retained bound is public j capacity minus receiver-visible j cards outside
its hand (excluding the earlier card), minus one reserved copy. If the visible
earlier card is already j, the receiver's SELF frame already implies the cut;
no record is needed. The cohort contains every original receiver card, including
unclued cards. Existing receiver-owned relationships may restrict X: the proof
holds pointwise on that restricted SELF set. They are never replaced by
independent marginals or passed off as the actor's own knowledge.

The isolated implementation candidate is under
`/private/tmp/hgroup-ticket4-copy-quota/src/`. The original failing production
test now passes there (`green.log`), including rejection on original slots
three/four, acceptance of zero/one B2, and unchanged B2/Y1 support on each card.
Independent source reviews found no defect in the producer or record lifecycle
under the stated premises. Both reveal lifecycle cases pass (`lifecycle.log`):
a matching B2 consumes the allowance, an unrelated Y1 leaves it, and the new
draw receives no old membership. The unrelated reveal deliberately violates
Chop priority, confirming that prior evidence still conditions on public facts.
Original-violation trust, empty-bank atomic rollback, and the existing NAND
reveal lifecycle also pass (`trust-compatibility.log`, three tests). All eight
resource cases pass, and both reviewed runtime files are now integrated byte
for byte. This fragment does not establish the complete
discard predicate, arbitrary Boolean retention, or full repeated-action bounds.

Within this operator, repeated count cuts remain identity-local: their allowed
occurrence subsets intersect in the existing factor bank, without an additional
cross-identity continuation state. Every record references at most one original
hand. An accepted matching reveal removes its member and decrements the bound;
an unrelated reveal removes only membership. A bound covering all survivors
retires, while a negative bound becomes an active contradiction. New draws
cannot join the Stable Card cohort. These steps preserve the exact count
predicate after any sequence of public removals.

The representation adds no persistent arrays. Current native producers require
at most one record per removal/receiver: live-target coverage and dead-target
inference are disjoint; the new physical-only count fragment has no active
touches, whereas existing equality/NAND producers require positive sources.
The existing 50*(P-1) two-word coordinates therefore suffice for these current
producers over distinct physical removals. This observation does not prove
that every complete discard predicate fits one coordinate, nor bound the
broader Boolean language needed for remaining Ticket 4 behavior.

## Integrated compiler measurements

The three-player selected case was checked first (`selected3-memory.log`),
then the other seven cases ran in one serial pytest process
(`remaining-memory.log`). Both logs are under
`/private/tmp/hgroup-ticket4-copy-quota/`. These are the existing production
resource tests under ordinary CPU compiler settings, with no `XLA_FLAGS`.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Selected | 26,202 | 6,495 | 639,160 | 0 | 2,761,728 |
| 3 | Selected | 28,819 | 6,900 | 693,576 | 0 | 2,772,160 |
| 4 | Selected | 29,288 | 6,917 | 598,168 | 0 | 2,513,016 |
| 5 | Selected | 31,464 | 7,321 | 667,976 | 0 | 2,531,040 |
| 2 | Catalogue | 13,797 | 28,213 | 516,560 | 0 | 1,896,248 |
| 3 | Catalogue | 15,416 | 42,076 | 559,024 | 0 | 1,897,360 |
| 4 | Catalogue | 15,685 | 55,401 | 428,064 | 0 | 1,661,776 |
| 5 | Catalogue | 17,063 | 69,193 | 477,304 | 0 | 1,678,208 |

Persistent state remains 6,268 / 6,673 / 6,690 / 7,094 bytes for 2–5 players.
Selected temporary storage increases by 48 bytes in each geometry; catalogue
temporaries are unchanged. These checks do not certify per-call latency, cold
compilation, or the final implementation's resource requirements.

The ordinary main-tree pytest run also passes the new count-limit case and the
existing saved-two inference and weak-source equality/reveal cases (three tests,
`integrated-tests.log`). The integrated source files were byte-compared with
the tested candidate before this run.

## Protected verification and complete difference review

`uv run verify-hgroup` after integration exits 1: zero games pass, four fail,
8,803 differences, and zero replay errors. Its complete log is
`/private/tmp/hgroup-ticket4-copy-quota-verifier.log`. The substantive report
contains 17,160 lines and 442,997 characters and matches the memory checkpoint
byte for byte (SHA-256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`).

The fresh per-card audit checks all 3,442 cards and 6,884 field additions without
an audit failure. Independent review classifies all 8,803 keyed rows: 6,884
schema additions, 1,845 category partitions, 17 witness-supported corrections,
14 other justified fields, 31 side warnings, and 12 Minimum Value changes.
All 45 saved assignments across 23 choices and all 43 side/value contexts were
rechecked. All 169 selected actions retain Follow=true and Violation=false;
the sole changed catalogue verdict remains unselected B4 at seed 0 boundary 46
(action 5, while action 7 is selected).

No new issue was found in this review. Saved witnesses validate captured
constraints, not the whole current compiler. The protected clean-pass
requirement remains unmet. No approved bytes, comparison fields, or verifier
protections were changed. The fixed-revision size check passes 156 final-tree
files; both changed runtime files remain below the file and callable limits.
