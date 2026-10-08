# Dependent historical Prompt prefixes

The selected connector fixes the original prefix positions and consumed cards.
At a valid historical boundary, each colour contributes at most one playable
identity. Each successful prefix therefore assigns its cards bijectively to a
set of distinct playable identities excluding the connector. All permutations
onto the same set produce the same completed-identity mask, consumed-card mask,
and subsequent stage boundary.

`prompt_order` now selects these completed-identity sets using the existing
32-colour-subset calculation. It intersects each prefix card with the selected
set. `group_choices` conjoins the all-different occurrence factor for every
historical prefix, including prefixes with dependent later Prompts. Equal
prefix/set cardinality plus distinctness makes the assignment surjective onto
the selected set. The shared grounding calculation enforces the original card
domains, physical copies, and all other groups together. Thus it preserves
restrictions on a card shared between groups without selecting a permutation.

Visible and removed original cards count in the same distinctness factor.
Their known identities contribute to the prefix's identity occupancy before
hidden slots are assigned. Stable references and current frame coordinates
remain unchanged. Drawn replacements never join the original window.

For a historical prefix with no later identity-dependent consumer, its ordinary
playable domain union and all-different factor suffice. For a dependent prefix,
each alternative remains paired with its exact completed-identity set. No
complete card assignment is retained or traversed. The obsolete `prompt_prefix`
permutation module has no remaining caller and is removed.

## Focused evidence

`test_dependent_historical_prefixes_preserve_joint_support_without_overflow`
extends the existing two-hand, four-card historical prefix scenario. Each hand
has 24 valid rank-two bijections. Both include G2. Later original Prompts attempt
visible G3 before their R3 or Y3 connector. All 576 joint assignments are valid,
and every original hidden identity remains supported. The previous traversal
reports overflow; the new calculation returns complete support without overflow.

Red and green logs are `/private/tmp/hgroup-ticket4-dependent-prefix-red.log`
and `/private/tmp/hgroup-ticket4-dependent-prefix-green.log`.
The complete retained-prefix file also passes all ten cases on the integrated
source; its log is `/private/tmp/hgroup-ticket4-dependent-prefix-all.log`.
The five independent permutation-oracle cases now observe the production
`repair_query_frame` contract instead of helper permutation ordinals. All five
pass, covering two-colour, heterogeneous, empty, impossible, and partial windows.
Their log is `/private/tmp/hgroup-ticket4-prefix-oracle.log`.

This removes historical **permutation** traversal. It does not establish the
separate live-prefix equivalence, remove traversal of completed-set/Route
alternatives, solve actor elimination, or establish whole-turn resource bounds.
Those remain open Ticket 4 criteria.

## Live-prefix proof obligation for the next slice

The live success-set abstraction is exact under these sufficient conditions:
the stage has at most one playable identity per colour; every attempted prefix
card remains strongly promised in the particular ordinary or omission query;
and those identities remain publicly useful and subject to a total useful-copy
capacity of one, including visible cards. The resulting distinct assignments,
together with equal prefix/set cardinality, establish the required bijection.
Fresh Routes initialize all supplier eligibility bits, and the active Prompt
ledger promises those candidates. This explains the initial strong-promise
case, not every later query: omission and eligibility changes must be checked
separately.

There is a source-level counterexample outside those sufficient conditions.
Take a final live Prompt with original candidates `[x, y, z]`, selected R2
connector `z`, and supplier eligibility containing only `z`. Let the independent
and literal domains of `x` and `y` both be `{R2, G2}`, with only weak positive
evidence. Let R2 and G2 be playable and two physical G2 copies remain. Attempt
construction includes `x` and `y` independently of supplier eligibility. The
final live helper restricts both to G2 and returns one outcome. The supplier
ledger promises only `z`, so physical and useful-copy constraints admit
`x=y=G2`, although both attempts cannot succeed. This is a synthetic retained-
record/source calculation, not an executed regression or a claim that a played
game reaches the state.

The source permits the relevant distinction: `retain_supported_routes` removes
unsupported supplier eligibility while retaining original Prompt positions;
`supplier_frame` intersects that eligibility when constructing promises, whereas
`group_choices._route_candidate_choices` preserves earlier attempts separately.
Route support runs after new clue insertion, before that new Route's next
ordinary freeze. Whether reachable weak prefixes lose every independent strong
promise in this interval remains unproved. A production-seam test and a
reachability audit are needed before claiming live equivalence or changing its
semantics.

Adding live all-different factors alone would not remove completed-set traversal.
An earlier `{G2, B2}` prefix and later `{G3, B3}` prefix must retain matching
colours; separately supported identity-occurrence factors admit crossed pairs.
For fixed Route and connector choices, the previously derived per-colour
recurrence retains used positions and immediately preceding-rank positions.
Its generic ten-slot bounds are `3^10 = 59,049` Boolean states and at most
`4^10` transitions per rank. These are structural bounds, not compiled memory
or timing measurements. The recurrence must still compose with retained
cross-identity constraints and preserve ordinary support, omission support,
and witness outputs.

Criterion 4.24 therefore remains open. Fixed-connector prefix elimination is a
separable logical subproblem, but a complete production replacement must compose
with the shared relationship representation and Route alternatives still open
in 4.25. Neither this source audit nor the historical-prefix change establishes
that combined representation or its resource bounds.
