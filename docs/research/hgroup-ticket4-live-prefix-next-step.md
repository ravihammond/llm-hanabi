# Live Prompt prefix continuation: next proof and test

Scheduling update (2026-10-03): remaining live-prefix work belongs to 4.24 and
waits until every preceding criterion is complete and verified. The
[master checklist](hgroup-tickets-4-5-checklist.md) governs strict numeric order;
use its current criterion. The proposals and checkpoints below are historical evidence.

This began as a source audit on 2026-10-03. The initial proposal below precedes
the isolated implementation and execution checkpoint recorded at the end.
It refines the open live-prefix discussion in
[dependent historical prefixes](hgroup-ticket4-dependent-prefix.md).

## Sharing the historical factor

For fixed connectors, stage windows, and incoming completed identities, the
historical all-different factor expresses exactly the requirement that the
prefix cards successfully play distinct currently playable identities. The
same factor can express live successful attempts. In a live query where all
those cards remain strongly promised, publicly useful, and charged against a
useful-copy capacity of one, it is redundant. Equal prefix/set cardinality then
makes the existing completed-set restriction an exact bijection.

This sufficient condition must hold in the particular query, including its
target omission. It does not follow merely from the presence of a Prompt row.
`promise_records.supplier_frame` filters supplier promises by eligibility,
whereas `group_choices._route_candidate_choices` preserves earlier attempted
positions independently. Changing the historical factor's activation flag to
include live stages therefore needs a semantic test, not an unconditional
equivalence claim.

## What the pruning counterexample does and does not show

The previously described synthetic final Prompt has candidates `[x,y,z]`,
domains `{R2,G2}`, `{R2,G2}`, and `{R2}`, and only `z` retains supplier
eligibility. If `x,y` have no independent strong promises and two G2 copies
remain, the current live query can admit both attempted cards as G2.

The exact same domains cannot supply a feasible fresh predecessor with all
three eligibility bits set. All three candidates would then be strongly
promised and useful, while only two identities are available. Assigning R2 to
either prefix collides with `z`; assigning G2 to both prefixes also exceeds
useful capacity. `route_support._observer_support` preserves eligibility when
its entire query is infeasible, and a Route lacking support is otherwise
removed rather than converted into the claimed supported pruned Route.

Thus the example is not a reachable-state proof and cannot be reached simply
by one pruning pass from that unchanged fresh predecessor. This argument does
not cover a broader-domain predecessor or dependencies on alternative groups.
Those could affect supported eligibility without appearing as direct local
masks. No such complete gameplay construction has been established here.

## Exact continuation and provenance without prefix outcomes

Fix all Route and connector choices first. The consumed original-card sets are
then deterministic; prefix identities do not choose which cards are attempted.
For each stage `s`, retain its earlier-prefix positions `E_s` and fixed
unavailable identities `B_s`, including earlier prerequisite identities and
earlier visible or revealed prefix constants. Different Routes retain their
own histories.

Process one colour's ranks in order. Let `U` be positions already assigned a
lower rank of that colour, `P` positions assigned its immediate preceding rank,
and `S` positions assigned the current rank `j`. A current-prefix occurrence
is safe exactly when:

```text
j is not in B_s and S does not intersect E_s
and (j is rank one or j-1 is in B_s or P intersects E_s).
```

Exclude the stage's required connector identity from its incidental prefix.
Preserve the existing exact connector restriction independently; do not add a
new connector-playability rule. Apply physical, useful-copy, and retained
occurrence constraints to `S`, plus the prefix's colour-distinctness constraint
using `U union S` and its constants. Advance to `(U union S, S)` only if every
selected stage's conditions hold.

Merging equal `(U,P)` states is safe for these fixed prefix conditions. Other
retained cross-identity constraints require their residual signature `q` too;
merging `(U,P,q)` requires identical future continuations, not merely equal
current support masks. Forward reachability and backward accepted continuation
must meet on the same transition before its card/identity support is published.
Witness construction chooses a backward-supported transition at each layer.
Target omissions require their own compiled constraints and feasibility;
ordinary and omission witnesses cannot be assumed equal.

For ten hidden positions, the prefix-only state bound is `3^10 = 59,049` Boolean
states, and at most `4^10` structural transitions per rank. Bit-packing one
state boundary uses 7,384 bytes. These numbers exclude the residual signatures,
support recovery, visible constants, and compiler allocations. Multiplying an
existing cross-identity frontier by these dimensions is not a proved acceptable
resource plan. No small bound for the combined continuation quotient follows.

## Minimal next tests and remaining scope

The smallest semantic test uses the already authorized `repair_query_frame`
contract: construct the synthetic final live Prompt above, establish literal
physical feasibility, and require no successful-prefix support. Compare with
the same query retaining strong promises on both prefix cards. This isolates
the difference between physical duplicate copies and successful sequential
plays. It should explicitly remain a record-grammar regression, not a claim
about reachable histories or old/new equivalence.

The reachability follow-up should start through `selected_turn` using the
existing `_multistage_prompt_boundary(1, True)` setup, accept its red connection,
and inspect the resulting live Route before its next accepted transition.
Record whether original attempt cards actually lose supplier eligibility and
all independent strong promises. If that premise does not occur, do not alter
the fixture into the synthetic state and call it reachable. Existing crossed-
colour evaluation and retained cross-stage tests remain necessary for any
outcome-traversal replacement.

Adding the factor would address one semantic distinction, not remove outcome
traversal. The fixed-plan recurrence removes the need for completed-set choices
in principle, but must still integrate with retained cross-identity relations,
Route alternatives, omissions, and support provenance. Criterion 4.24 remains
open alongside the shared representation work in 4.25; neither resource limits
nor complete live-prefix equivalence have been proved.

## A smaller equivalence-preserving slice: isolated live prefixes

The following is a source-only proposal, not an implemented optimization or a
claim of native-history reachability. It preserves the current live predicate,
including its weak duplicate behavior; it does not add historical distinctness.

Fix a Route/connector choice and all earlier outcomes. Let `P` be the actual
unconsumed prefix, `m = |P|`, and `A` the colours present in the union of its
current domains intersected with the current playable mask, excluding the
required connector identity. These must be the existing `_stage_attempts`
inputs: `stable & owner_domains & local`, the applicable unavailable mask,
earlier completed identities, and earlier prerequisite identities. Earlier
group choices or prefix outcomes can change those inputs; no cached public-only
approximation is justified.

For a live stage that currently takes the paired branch, the union of its old
outcomes is exactly the ordinary playable prefix restrictions with the scalar
condition `|A| >= m`, provided the outcome has no subsequent set-valued consumer.
To prove this, take a complete assignment satisfying those restrictions and let
`U` be its prefix colours. Then `U` is a subset of `A` and `|U| <= m`. Extend `U`
to an `m`-element subset `T` of `A`. Every prefix card's assigned identity belongs
to `T`, so `_prefix_outcome` admits `T` and the same complete assignment. The
reverse implication follows directly from an old outcome's restrictions.
Repeated prefix identities are allowed by this argument, as they are by the
old weak live branch. No Hall or all-different constraint belongs in this slice.

The guard applies only when the old branch had a nonempty prefix and some later
active stage. A genuinely terminal live stage never had this colour-count test;
adding it there would change behavior. An empty prefix also keeps one outcome.
Zero domains still fail through the existing hidden matcher or visible-card
check. The safe branch returns one alternative if the guard passes and zero
otherwise, while retaining ordinary prefix/connector masks and the exact played
card set. Simply changing `later` to false loses the necessary guard.

### Necessary consumer boundaries

The smallest conservative sufficient conditions for using that identity-set
union are:

- No later active Prompt in the same Route can attempt an incidental prefix.
  A conservative test may retain traversal whenever a later Prompt has any
  attempted positions. Fixed Play/Finesse stages restrict their selected card
  to the prescribed identity and have no incidental playability test.
- The source's potential prefix cards are disjoint from every other retained
  group's original candidate windows and focus cards. Use the complete query
  bank, including prospective/forced members. A potential prefix is an attempted
  position before the last eligible connector position; shared final connector
  IDs therefore need not count as source prefix cards. Ignoring consumed-card
  pruning only makes this test more conservative. Alternatives of the same
  group cannot coexist; distinct group keys must be compared.
- Retain the old traversal when observer-Finesse certification or deferred-play
  certification is requested. Those modes consume support per outcome before
  intersecting certainty; their distributivity has not been established.
- Retain the old traversal for target-omitted queries. Omitting a focus can
  make its supported meaning vary between outcomes, and candidate projection
  gates on that meaning before the outcome union. Disjoint card IDs do not
  prevent physical-copy correlations from changing this gate.

The cross-group restriction matters even though boards do not cross Routes.
In `group_choices.decode_choice`, each selected Route starts with zero
`completed` and `consumed`; neither is returned to another Route or the caller.
However, narrowed `local` domains do cross groups and are read by their stage
decoders. A synthetic obstruction is an earlier two-card prefix `{x,y}` with
four available incidental colours, followed in another group by a three-card
prefix `{x,y,z}` with `z` restricted after attempts to colour `a`. An assignment
`x=y=z=a` can fit three physical rank-one copies. An old first outcome compatible
with that assignment has two colours including `a`; the second prefix then has
only two available colours and fails. Widening the first prefix admits at least
three colours and can remove that rejection. No native replay of this example
is asserted. Overlapping cases must retain their existing traversal.

The remaining consumer audit is in `grouped_grounding._repair_combination` and
`_repair_choice`. `local` is applied only after `card_notes.compile_promises` and
`promise_frames.conditioned_frames`; their conditional windows, required
suppliers, useful-copy flags and capacities therefore see unchanged inputs.
Ordinary matching, retained occurrence factors, pair incompatibilities, fixed
later connector masks, and physical capacities constrain each assignment, so
they commute with the proven union. This includes physical correlations between
disjoint source cards. In ordinary non-omitted queries, a selected pending
Route imposes its focus restriction, so every feasible outcome supports that
focus. Its candidate-projection gate is therefore constant; groups retaining
unconditional alternatives have no pending candidates to project. Focus and
candidate support then distribute over the assignment union. Responding-group
support also preserves the same selected Route membership. Useful support is an
existence question; `identity_coverage.refine_absence` excludes independent
positive sources and reruns the same exact constraints. Its strong/weak source
roles are compiled before `local`, so they do not acquire outcome-dependent
meaning. An arbitrary valid matching witness may change; preserving the exact
chosen witness bytes is not part of this equivalence claim.

There are two further unproved exceptions to regrouping: `finesse_observations.choice_masks`
tests supplier uniqueness and other supported duties, while
`deferred_finesse.choice_candidates` combines unique supplier support with
support for the answered prerequisite. `_union_choice` intersects their answers
over old outcomes. Equality of the union of assignments alone does not prove
equality of these computations. The initial implementation should leave these
existing query modes on their old path rather than silently broaden the proof.

### Why target omission must preserve the outcome partition

`grouped_grounding._route_support` first tests whether a selected Route's focus
has any supported meaning, then publishes that Route's candidate support only
when the focus test passes. Under target omission, those two existential
questions need not be witnessed by the same old prefix outcome. Joining the
outcomes before this gate can therefore add candidate bits.

A concrete source-derived boundary uses these distinct Stable Card IDs:

- An isolated source Route has one weak prefix card x with original domain
  `{r,a,b}`, required connector r, and a later fixed Finesse. Its attempt
  restriction leaves `{a,b}`, producing the two old outcomes x=a and x=b.
- Another Route has target-omitted focus f with domain `{a,t}` and meaning a.
  Its fixed PLAY stage has original eligible candidates `[c,e]`, with c's
  domain `{b,u}` and e a visible b. The existing first-visible connector rule
  selects e, while candidate support still projects both original positions.
- Physical capacity for a is one; capacity for b is two including visible e,
  leaving one hidden copy. Other identities and fixed suppliers are independent.
  Neither x nor c has a strong promise, and f's own promise is omitted. The
  fixed PLAY stage need not activate a supplier minimum when its original
  candidates are not all established positive suppliers.

In the x=a outcome, f must be t, so the focus gate fails even though c can be b.
In the x=b outcome, f can be a, but c must be u; only candidate e is supported.
Thus the old result has no candidate bit for c. The joined assignment family
supports f=a and c=b in different assignments, passes the focus gate, and adds
c's bit. Ordinary card marginals are unchanged, so a marginal-only comparison
would miss the difference. The source prefix is disjoint from the other
Route's focus and candidate window throughout.

This is a controlled record-grammar counterexample, not a claimed native
accepted history or an executed test. It motivates the conservative guard
`omitted_card_id < 0`, in addition to the two certainty-mode guards. A focused
regression should compare `candidate_bits`, not only grounding marginals, for
this omitted-focus boundary.

### Concrete production-seam capacity RED to prepare next

Add a fixture beside `_earlier_prefix_with_finesse_query` in
`tests/src/rl/conventions/h_group/test_retained_prompt_prefix.py`, invoking only
the existing default `grouped_grounding.repair_query_frame` seam. It is a
synthetic retained-record query, with physically realizable hands and no claim
that an accepted clue history generates this exact bank.

Reuse its three-player, five-card geometry and publicly completed rank ones.
Keep hidden physical hands `(6,11,16,21,1)` and `(1,11,16,21,6)` and visible hand
`(3,8,2,7,12)`. Identities are zero-based: these are R2/Y2/G2/W2/B2 in the hidden
frame, with R4/Y4/R3/Y3/G3 visible. Give the first four hidden cards in each hand
all five rank-two identities, and keep slot four fixed to R2 and Y2 respectively.
Recompute literal grounding against the helper's unchanged physical capacities.
The prefix domains must initially contain the required identity: live attempted
positions are selected by `owner_domains & required`, independently of later
candidate eligibility. Removing that bit upfront would erase the attempts.

Use four single-Route groups with these first-stage windows:

| Group | Owner | Original slot window | Required | Fixed second supplier | Focus |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0, 1, 4 | R2 | Visible R3 | Visible R4 |
| 1 | 0 | 2, 3, 4 | R2 | Visible R3 | Visible R4 |
| 2 | 1 | 0, 1, 4 | Y2 | Visible Y3 | Visible Y4 |
| 3 | 1 | 2, 3, 4 | Y2 | Visible Y3 | Visible Y4 |

For each row set membership bit one, distinct group IDs `0..3`, prerequisite
count two, cursor zero, stage-zero kind PROMPT, stage-one kind FINESSE, and final
kind PLAY. Stage-zero count is three with the listed Stable Card IDs followed
by absent entries; stage-one count is one with the designated visible ID.
Owners are `0,0,1,1` then `2,2,2,2`. Set packed eligibility to `4 | 32`: only
position two of stage zero and position zero of stage one are connectors. Clear
historical/frozen unavailable and start metadata, and set candidate indices to
zero. Replace all four rows' complete fields, avoiding stale helper metadata.
The unselected prefix cards consequently have no supplier strong promise.

Each pair has four incidental colours after excluding its connector, so the
old paired live branch has six two-colour outcomes. The pairs are disjoint;
shared connectors are fixed and lie outside every source prefix. Later fixed
Finesse stages consume no board-dependent prefix. Thus every stage retains its
six structural outcomes regardless of earlier group choices: the exhaustive
query visits `6^4 = 1296` combinations and exceeds the existing budget of 256.
The proposed branch has one connector combination and four passing guards.

Assert literal feasibility, no result overflow, complete grounding feasibility,
and exact marginal support: all rank twos except R2 at owner zero's first four
slots, all rank twos except Y2 at owner one's first four slots, and the unchanged
singletons at their connectors. The listed physical hands witness feasibility;
permuting each hand's first four identities witnesses every expected marginal.
This is an expected source-derived RED, not a test result obtained in this audit.

Two small controls are needed before the flag changes. First, a live pair whose
domains are `{R2,G2}` before an R2 connector and fixed later R3 Finesse has only
one available incidental colour. Even with two physical G2 copies it must fail
the original paired guard. Second, keep a broad pair and impose an existing
retained equality relation on its cards: duplicate incidental identities can
remain feasible under the old live outcome semantics. For example, the four
pairs `(G2,G2)`, `(Y2,W2)`, `(R2,W2)`, `(B2,B2)` plus the R2/Y2 connectors use
exactly two copies of every rank two. A historical all-different factor would
incorrectly reject this control. Pinning its unary domains before planning is
not equivalent, because it can remove the live attempted status.

This is partial progress on criterion 4.24 only. Later dependent Prompts,
overlapping groups, nonlinear certainty projections, and their common bounded
representation remain open. The proposal neither solves 4.25 nor establishes
any native gameplay reachability result.

## Isolated implementation checkpoint

The production `repair_query_frame` regression was executed against the main
runtime and failed at the intended no-overflow assertion. Literal feasibility
passed; the old live outcomes exceeded the 256-combination budget. Its log is
`/private/tmp/hgroup-ticket4-live-prefix-red.log`.

An isolated copy of the allowed `src/rl` tree implements the proved fold in
`group_choices.py`, `prompt_order.py`, and `grouped_grounding.py`. The plan
defaults to the old behavior. Only ordinary, non-omitted queries enable folds
after checking complete-bank original-card overlap and later Prompt consumers.
Observer-Finesse and deferred-play certification keep their original partition.
There is no test-only runtime branch or configurable external mode.

The first isolated run passed four selected cases: the 1,296-combination
regression, insufficient colours, weak equality/duplicate support, and the
overlapping-group rejection. The last three also passed the original runtime
before the change. The overlap case uses three physical G1 copies and retained
pair equalities: each Route separately permits the assignment, but the earlier
two-colour outcome makes the second group's three-colour guard impossible.
These are record-grammar tests, not native-history reachability claims.

The candidate and baseline hashes are under
`/private/tmp/hgroup-ticket4-live-prefix/`; `green.log` records the four passes.
Independent source review identified the omitted-focus exception documented
above before testing. Both subsequent source reviews found no additional
defect within the final conservative gates. Compiled resources, additional
compatibility checks, and main-runtime integration remain to be verified.

The first three-player selected compilation failed the hard temporary gate:
28,819 argument bytes, 6,900 output bytes, 703,608 temporary bytes, zero alias
bytes, and 2,794,688 generated-code bytes. The previous integrated count-limit
runtime uses 693,576 temporary bytes. The candidate remains isolated while its
complete-bank overlap preparation is reduced; semantic GREEN alone does not
authorize integration over the resource limit. The terminal/pair distinction
was also checked against the old runtime: both parameter cases pass.

The scratch revision streams original Route rows through the same two
50-entry min/max group-key tables. Associativity and idempotence preserve
exactly the same overlap result; no Route-by-window slots or repeated-key
tensor is needed simultaneously. Its eight selected prefix cases pass in
`compact-green.log`: the five live/control parameter cases and the terminal,
earlier-fixed, and dependent historical-prefix regressions. The repeated
three-player selected measurement passes: 698,472 temporary bytes, with
28,819 argument bytes, 6,900 output bytes, zero alias bytes, and 2,794,568
generated-code bytes. Other player/operation compilations remain pending.

All four selected compilations now pass, with unchanged argument/output sizes
and zero aliases. Temporary/generated-code bytes are respectively:
655,896 / 2,788,136 (two players), 698,472 / 2,794,568 (three),
601,448 / 2,536,672 (four), and 670,904 / 2,552,736 (five).
Catalogue measurements and the omitted-focus control remain pending.

All eight isolated resource cases subsequently passed with ordinary CPU
compilation. Complete categories are retained here; persistent state is
unchanged at 6,268 / 6,673 / 6,690 / 7,094 bytes for two through five players.
These are allocation measurements, not synchronized-call latency results.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,202 | 6,495 | 655,896 | 0 | 2,788,136 |
| 3 | selected | 28,819 | 6,900 | 698,472 | 0 | 2,794,568 |
| 4 | selected | 29,288 | 6,917 | 601,448 | 0 | 2,536,672 |
| 5 | selected | 31,464 | 7,321 | 670,904 | 0 | 2,552,736 |
| 2 | catalogue | 13,797 | 28,213 | 524,752 | 0 | 1,910,032 |
| 3 | catalogue | 15,416 | 42,076 | 565,312 | 0 | 1,910,368 |
| 4 | catalogue | 15,685 | 55,401 | 435,344 | 0 | 1,672,704 |
| 5 | catalogue | 17,063 | 69,193 | 482,456 | 0 | 1,687,752 |

The omitted-focus regression passes against both the old main runtime and the
candidate. It preserves both assignment alternatives while reporting only the
supplier whose support shares a focus-supporting outcome. Four existing
first-witness, response-filtered, and deferred query-mode cases also pass.
Those existing cases contain no fold-eligible prefix, so they are compatibility
checks rather than a complete outcome-dependent certainty proof.

The three reviewed runtime files were integrated byte for byte after checking
their original hashes and the complete allowed-source diff. The main import
path then passed the 1,296-combination and omitted-focus regressions. The
protected verifier finished with exit 1, 8,803 differences, and zero replay
errors. Its complete 17,160-line report is byte-identical to the reviewed
count-limit report (SHA-256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`).
All 169 selected verdicts remain Follow=true / Violation=false; the only
changed catalogue verdict remains the unselected B4 at seed 0 boundary 46.
The fresh category audit and saved-witness/context checks pass. Independent
complete-report review accounts for every row: 6,884 schema additions, 1,845
category partitions, 17 witness-supported corrections, 31 side warnings,
12 Minimum Value changes, and 14 other fields. The last group consists of
seven strict-playability corrections, six B4 fields, and one invalid delayed-Y2
connection removal. All 45 saved assignments across 23 choices and 43 side/value
contexts were rechecked. Saved assignments validate captured constraints, not
an independent recompilation of current records. This is not a protected clean pass.
Criterion 4.24 is still open for dependent, overlapping, omitted, and
certainty queries and their common bounded representation.
## Certainty continuation proof: visible actors and observer counterexamples

This is a source-only continuation after the independent-prefix integration.
No tests or compilation were run for this proof. Fix one complete Route and
connector choice, with no target omission, and let `t` range only over its
nonempty old prefix outcomes. Existing independence gates establish that the
folded assignment family is their union. Candidate support then unions as well:
the selected pending Route's focus restriction holds in every feasible outcome.
Route alternatives themselves remain separate choices throughout this argument.

### Deferred suppliers commute when the actor is visible

For one row in `deferred_finesse.choice_candidates`, define `A_t` as its supported
actor-owned, non-fallback candidates other than the played card. Define `Q_t` as
support for the played card in the current prerequisite. The returned bit is a
sole member `s` of `A_t`, provided `Q_t` holds and no competing candidate is
supported. With `s` fixed, a competitor is any supported non-supplied position
that is either outside the outer observer's hand or precedes `s`.

If every current actor-owned card and the played card are outside the hidden
frame, their physical identity masks are fixed. Therefore `A_t=A` and `Q_t=Q`
for every feasible outcome and their union. If `A` is not a singleton or `Q` is
false, every result is zero. Otherwise `s` is fixed and each competitor test is
an existential lookup in that outcome's support. There is no competitor in the
union exactly when there is no competitor in any outcome. Consequently:

```text
choice_candidates(union of supported assignments)
  = intersection over feasible outcomes of choice_candidates(outcome).
```

This holds per original row, which is precisely how deferred candidates are
intersected; there is no subsequent OR between different Route witnesses for
the same card. It also handles visible competitors, absent stages, and unselected
rows, whose support remains constant. Fallback and relative candidate positions
are fixed by the original record geometry.

A conservative production gate can require a valid actor seat, the played card
to be a member of that actor's current hand, and every occupied actor-hand ID to
be absent from the frame's valid hidden cards. Test Stable Card IDs, not seat
labels alone. Keep the no-omission and existing prefix independence gates. Keep
observer-Finesse projection disabled under its separate exception below.

Canonical deferred requests have this visibility: `response_queries._request_frame`
uses the saved observer self frame, and `_deferred_enabled` requires actor and
outer observer to differ. Combined response requests instead pass actor/card
`-1`, yielding zero deferred evidence; the proposed conservative gate need not
optimize that sentinel case. Generic public queries can hide the actor, so this
proof does not justify enabling every non-None `deferred_play` request.

The visibility premise matters. At the support-function level, consider two
outcomes with the current played card supported in both. In the first, future
support contains only actor supplier `s`; in the second it contains only a later
outer-hidden candidate `q`. The first returns `s` and the second zero. Their
union has sole actor supplier `s` and tolerates later hidden `q`, incorrectly
returning `s` instead of their intersection zero. This is a source-level
counterexample, not a native accepted-history assertion.

### Observer certification still does not generally commute

In a canonical self query, visible support is fixed. For one conditional Route
with exactly one visible supplier at position `s`, the requirement that every
hidden candidate have a later candidate is equivalent to having no supported
hidden position after `s`: any nonempty suffix of hidden candidates has a last
member which fails that requirement. If the conditional response is not current,
the code additionally requires no supported hidden candidate at all.

With fixed hidden duties, each Route's certification therefore tests absence of
support in a fixed forbidden set of positions. That per-Route predicate does
commute with support union and intersection. Two further operations prevent
extending this argument to `finesse_observations.choice_masks` generally.

First, `_frame_required_card` derives duties again from each outcome's supported
conditional windows. Those duties need not survive a union. Here is a concrete
source-level assignment family with all relevant copy constraints explicit:

```text
source prefix: x in {a,b}
other hidden cards: h in {a,j}, z in {b,j}
remaining hidden capacities: a=1, b=1, j=1
visible supplier: s=j, charged outside those remaining capacities

x=a outcome: h=j, z=b
x=b outcome: h=a, z=j
```

The source is a one-card incidental prefix after excluding its required
connector; a fixed later Finesse keeps the old paired branch. Its original
domain also includes the connector identity, retaining live attempted status.
Source card `x` is absent from the other groups' windows and foci. Taking
`a=Y2`, `b=B2`, and `j=G2`, with one visible copy of each, realizes the stated
physical capacities without extra logical relationships.

A current conditional Route has window `[h,s]`. Another current conditional
Route has window `[h,z]`, no visible supplier, and a non-fallback focus. In the
first outcome the second window uniquely requires `h`, so that derived duty
vetoes observation of `s`. In the second it requires `z`; `h` cannot supply `j`,
so the first Route certifies `s`. Their observational intersection is zero.
After union, `[h,z]` is ambiguous and contributes no duty; the supported `h` in
`[h,s]` can now defer to `s`. The joined calculation wrongly certifies `s=j`.
Unrelated fixed suppliers/foci can use other cards. This is a physically
consistent source-level record construction, not an executed production test or
a claim about a native clue history.

Second, even constant duties are insufficient: `choice_masks` ORs different
Route witnesses onto the same card/identity before `intersect_choice` intersects
outcomes. Reuse the same assignment family with two *future* conditional windows
`[h,s]` and `[z,s]`. Each has one fixed visible supplier and no hidden derived
duty. In the first outcome only the second Route certifies `s`; in the second
only the first does. Every old outcome therefore publishes `s=j`. Joined support
makes both hidden candidates possible, and the future-stage rule prevents both
Routes from certifying it. The joined result is zero. Thus joining can lose a
correct old certificate as well as invent one.

A sufficient observer extension would need both fixed hidden duties and a
certificate provenance condition. One simple duty condition is that every
selected pending conditional window has a visible supplier: any derived unique
duty then belongs to a visible card and cannot affect hidden deferral. One simple
provenance condition is that each output `(card, identity)` has at most one
possible Route witness, or that all its witnesses have identical certification
predicates. These conditions are additional proof obligations, not consequences
of disjoint source prefixes. The current observer-mode exclusion remains valid.

### Next visible-actor production-seam RED

Reuse `_four_live_pair_query`, changing visible slot four from G3 to R5 and
updating the corresponding visible physical masks and capacity charges. Add
independent group/row four with visible R5 as its PLAY focus. Its current stage
is PLAY R3 with the one-card window containing visible slot two; its second
stage is CONDITIONAL_FINESSE R4 with the one-card window containing visible slot
zero. Both owners are player two, cursor zero, prerequisite count two, packed
eligibility `1 | 32`, and historical metadata cleared. Disable unused positions.

Call the existing `repair_query_frame` seam with
`deferred_play=(2, original_visible_R3_card_id)`. The frame hides players zero and
one, so the actor's entire hand is visible. The new row has fixed answered support,
sole supplier R4, no competitor, and no recipient fallback. Its expected deferred
candidate bit is `1`; every other row contributes zero. Grounding marginals remain
those of the original four-prefix fixture. The old path still traverses `6^4`
prefix outcomes; the proposed visibility-gated extension should return complete
support without overflow. The original record fixture does not claim that R3 is
an accepted immediate play on the all-ones public board; this is a query-seam
capacity regression, not a selected-turn replay. No result is claimed here before
the parent executes the RED and subsequent implementation checks.

The parent subsequently executed this production-query test against the
integrated independent-prefix runtime. Literal feasibility passed and the test
failed at the intended no-overflow assertion. The complete log is
`/private/tmp/hgroup-ticket4-visible-deferred-red.log`. The visible-actor
extension is being implemented in an isolated candidate; it is not yet a main
runtime change or a completed criterion.

The isolated candidate adds only a Stable-Card visibility predicate and its
query-mode guard. Its visible-actor capacity regression passes and certifies
the expected sole supplier. A complementary hidden-actor test passes against
both the old main runtime and candidate: two physical prefix outcomes support
different future suppliers, and their deferred intersection must remain zero.
That control uses red fireworks at R2 so its provided R3 is playable, but still
makes no native clue-history claim. The omitted-focus and ordinary four-prefix
controls also pass with the candidate. Compiled memory remains to be measured
before integration; the checked-in runtime still has the earlier conservative
exclusion for all deferred requests.

Independent source review found no defect in the visibility gate or its
per-Route certificate proof. The first compiled resource case passes:
three-player selected arguments 28,819 bytes, outputs 6,900, temporaries
698,632, aliases zero, and generated code 2,797,616. Other standard
player/operation measurements remain pending before integration.

The remaining seven compiled cases subsequently passed with the ordinary CPU
compiler and `XLA_FLAGS` unset. The complete candidate measurements are:

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,202 | 6,495 | 656,056 | 0 | 2,790,912 |
| 3 | selected | 28,819 | 6,900 | 698,632 | 0 | 2,797,616 |
| 4 | selected | 29,288 | 6,917 | 601,608 | 0 | 2,539,032 |
| 5 | selected | 31,464 | 7,321 | 671,064 | 0 | 2,554,848 |
| 2 | catalogue | 13,797 | 28,213 | 524,752 | 0 | 1,910,032 |
| 3 | catalogue | 15,416 | 42,076 | 565,312 | 0 | 1,910,368 |
| 4 | catalogue | 15,685 | 55,401 | 435,344 | 0 | 1,672,704 |
| 5 | catalogue | 17,063 | 69,193 | 482,456 | 0 | 1,687,752 |

The logs are `selected3-memory.log` and `remaining-memory.log` under
`/private/tmp/hgroup-ticket4-visible-deferred/`. Selected temporaries increase
by 160 bytes in each configuration; catalogue allocations are unchanged.
Persistent state is unchanged at 6,268 / 6,673 / 6,690 / 7,094 bytes.
These measurements establish the current candidate's memory gates only;
synchronized latency, cold compilation, and GPU performance remain unverified.

The two existing selected-turn deferred-finesse regressions also passed: a
unique same-owner supplier stays established across intervening observers,
whereas a competing visible supplier keeps the obligation uncertain. Only
`deferred_finesse.py` and `grouped_grounding.py` were integrated after verifying
the recorded base hashes and applying the patch cleanly. Both integrated files
are byte-identical to the measured candidate. The visible capacity case and
hidden-actor negative control pass on the main tree, as do both sentinel-play
response/supplier query modes. The fixed-revision changed-size check passes
for all 156 changed files. Protected verifier paths have no new diff; the
mandatory post-integration verifier run is next.

That verifier run completed with exit 1, zero passed games, four failed games,
8,803 snapshot differences, and zero replay errors. The substantive report has
17,160 lines and 442,997 characters, SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`;
it equals the previous integrated report byte for byte. Separate selected-action
and individual-difference audits were rerun, with an independent source review.
All 169 selected actions still Follow without Violation. The current 8,803 rows
comprise 6,884 schema additions, 1,845 category partitions, 17 witness-supported
corrections, 14 other justified fields, 31 side warnings, and 12 Minimum Value
changes. All 45 saved assignments across 23 choices and all 43 side/value
contexts were rechecked. These assignments validate captured constraints rather
than independently compiling current records; the protected clean pass remains
unmet. The complete log is
`/private/tmp/hgroup-ticket4-visible-deferred-verifier.log`, with the fresh
category audit in `/private/tmp/hgroup-ticket4-visible-deferred-category-audit.json`.

## Boolean-only continuation proposal

An existence-only query returns before Route support and both certainty
projections. Its result is therefore insensitive to omission-related focus
gating, hidden deferred actors, and observer certificates. Those exclusions can
be bypassed for static `feasibility_only=True`, retaining every structural
independence gate and the ordinary matching/response constraints. This does not
apply to ordinary support queries using dynamic `stop_after_first=True`.

The proposed regression enables all three first-stage connector positions on
only row zero of the four-pair fixture. This gives three connector choices and
2,376 old structural outcomes. A concrete hidden-hand witness is
`(G2,W2,Y2,B2,R2)` and `(R2,G2,W2,B2,Y2)`: four strong cards use distinct useful
identities and physical capacities permit two of each rank two. Enabling all
positions on every row would instead overpromise useful copies and is not a
valid test. The source proof is retained in
`/private/tmp/hgroup-ticket4-visible-deferred/FEASIBILITY_FOLD_PROOF.md`.

The three proposed modes were executed against the integrated visible-deferred
runtime; each failed at the intended no-overflow assertion. The RED log is
`/private/tmp/hgroup-ticket4-boolean-prefix-red.log`. A one-file isolated
candidate in `/private/tmp/hgroup-ticket4-boolean-prefix/` then passed all three.
Its static Boolean specialization skips only the unused support-projection
exclusions. Ordinary support, dynamic first-witness mode, structural prefix
guards, and complete-plan overflow handling are unchanged. Independent source
review found no material defect, including omission-specific promises and
selected-Route response filtering; omitted-supplier and response-filter cases
have source evidence rather than new direct runtime coverage. Memory and
compatibility checks remain pending before integration.

All eight Boolean-candidate memory cases subsequently passed. Every measured
argument, output, temporary, alias, and generated-code byte count equals the
visible-deferred table above. Selected temporaries peak at 698,632 bytes and
catalogue temporaries at 565,312; persistent state is unchanged. The logs are
`/private/tmp/hgroup-ticket4-boolean-prefix/selected3-memory.log` and
`remaining-memory.log`. Source-only size inspection reports 752 code lines in
`grouped_grounding.py`, with its largest callable at 47. Existing alternative
feasibility and oversized-plan compatibility cases are being checked before
the one-file candidate is integrated.

Both compatibility cases passed. The recorded base hash and patch check passed,
and the integrated `grouped_grounding.py` matches the candidate byte for byte.
All three Boolean cases and the ordinary hidden-deferred/omitted-focus negative
controls pass on the main tree. The fixed-revision changed-size check passes
for 156 files, and protected verifier paths have no new diff. The mandatory
post-integration verifier is running before the next inference slice.

The Boolean-prefix verifier completed with exit 1, four failed games, 8,803
differences, and zero replay errors. Its complete 17,160-line substantive report
equals the visible-deferred report, retaining SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Separate current selected-action and individual-difference audits passed their
checks, and an independent reviewer read the full report and revalidated all
45 saved assignments and 43 side/value contexts. All 169 selected actions retain
Follow without Violation; the same 8,803 rows have their individual semantic
explanations. Saved witnesses still validate captured constraints rather than
independently recompiling records, and clean protected acceptance remains open.
Logs: `/private/tmp/hgroup-ticket4-boolean-prefix-verifier.log` and
`/private/tmp/hgroup-ticket4-boolean-prefix-category-audit.json`.

## Observer continuation: exact formula and remaining bound

For a fixed complete Route/connector choice and fixed remaining unfolded
outcomes, let T name a folded prefix outcome and W(T) its complete assignments.
A candidate support flag is existential over W(T); hidden required duties depend
on unique supported candidates. For each output card/identity, observer certainty
is the intersection over feasible T of the union of its Route certificates.
The marginal union of candidate support does not retain this quantifier order.

With fixed hidden duties, disproving one output requires independent assignment
witnesses for every candidate Route's failure, all sharing the same T. A single
common assignment is too strong; independently querying the already folded
union is too weak. Shared T can be expressed by bounding the union of source
colours used across those witnesses by each prefix's original length. Varying
duties additionally require absence proofs under that shared T, so positive
assignment witnesses alone are insufficient. No acceptable general implementation
or resource bound has been established for these compound queries.

For canonical self frames with distinct original prefix cards and singleton
nonhidden facts, a tighter counting bound is available. A prefix with h hidden
cards, n nonhidden cards, v distinct fixed colours, and k available colours has
at most `binomial(k-v, h+n-v)` compatible colour subsets. With k at most five,
this is at most `6^h`; disjoint hidden cohorts give at most `6^H <= 7776` possible
support signatures. If k is separately proved at most four, the bound becomes
`4^H <= 1024`. The runtime does not establish the latter premise solely from
self-frame geometry. Fully visible feasible prefixes contribute one family.
These bounds are per fixed remaining unfolded context, not across all such
contexts: earlier unfolded outcomes can change the incoming board and domains.

A 125-atom incidence table for 7,776 outcomes would alone use 121,500 bytes,
plus 972 feasibility bytes. This is a counting illustration, not a proposed
allocation, a no-search algorithm, or a measured memory pass. The full derivation
and counterexamples remain in
`/private/tmp/hgroup-ticket4-observer-certificate-summary.md`.

A nearer exact extension would permit normal non-self owner queries even when
observation output is requested: the existing observer projection returns zero
for those owners. Canonical report repair requests that mode for P owners, of
which P-1 are non-self, before cache and activity effects. Ordinary omission,
deferred, and structural guards would still apply. No implementation or measured
speedup of this separate extension is claimed here.

### Non-self observation-request extension

The next vertical slice parametrizes the existing four-independent-prefix
production query with observation output disabled and enabled. Its owner is
explicitly different from the outer observer. The enabled case failed on the
unchanged runtime because its 1,296 old outcomes exhausted traversal capacity;
the failure is recorded in `/private/tmp/hgroup-ticket4-nonself-prefix-red.log`.
Both settings then passed against an isolated one-file candidate under
`/private/tmp/hgroup-ticket4-nonself-prefix/`, retaining the independently
specified ordinary support and zero observation masks.

The proof is local to the existing observation contract: `choice_masks` returns
zero for every non-self owner, and the projection flag does not alter matching,
compiled promises, or ordinary support. Intersecting those zeros is unchanged
when independent prefix outcomes are merged. The candidate keeps the requested
output shape and dynamically disables folding for self queries. Ordinary
omitted-focus and deferred hidden-actor exclusions remain; Boolean-only queries
still bypass unused projection exclusions. Independent source review found no
concern. Memory checks, compatibility checks, and integration remain pending.

All eight isolated CPU resource cases subsequently passed with `XLA_FLAGS`
unset. The selected measurements are unchanged; catalogue temporary storage
increases by 600 bytes for 2–4 players and 584 bytes for five players.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,202 | 6,495 | 656,056 | 0 | 2,790,824 |
| 3 | selected | 28,819 | 6,900 | 698,632 | 0 | 2,797,744 |
| 4 | selected | 29,288 | 6,917 | 601,608 | 0 | 2,539,096 |
| 5 | selected | 31,464 | 7,321 | 671,064 | 0 | 2,554,912 |
| 2 | catalogue | 13,797 | 28,213 | 525,352 | 0 | 1,917,736 |
| 3 | catalogue | 15,416 | 42,076 | 565,912 | 0 | 1,919,144 |
| 4 | catalogue | 15,685 | 55,401 | 435,944 | 0 | 1,680,696 |
| 5 | catalogue | 17,063 | 69,193 | 483,040 | 0 | 1,696,896 |

Persistent sizes remain 6,268 / 6,673 / 6,690 / 7,094 bytes. Logs are
`selected3-memory.log` and `remaining-memory.log` in the candidate directory.
The latter run uses `/private/tmp/hgroup-ticket4-jax-cache` as its writable
persistent compilation cache; compiler flags and executable options are
unchanged. These are allocation results, not synchronized latency measurements.

Both existing observation-mode safeguards pass: first-witness queries publish
no certainty, and response-filtered queries omit observational output. The
four-prefix test also passes with exact expected focus masks and candidate
bits in both projection modes. The source base hash and patch check passed;
only `grouped_grounding.py` was integrated, byte-identical to the measured
candidate. Main-tree confirmation and protected verification follow.

Main-tree confirmation passes in both projection modes. The fixed-revision
changed-size check passes all 156 final-tree files, and protected verifier paths
have no new diff. The required run exits 1 with 8,803 differences and zero replay
errors. Its full 17,160-line substantive report has SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
All 169 selected verdicts remain Follow without Violation. Root and independent
reviews account for all rows: 6,884 schema additions, 1,845 category partitions,
17 witness-supported corrections, 14 other justified fields, 31 side warnings,
and 12 Minimum Value changes. They rechecked 45 saved assignments across 23
choices and all 43 side/value contexts. Saved witnesses validate captured
constraints, not independent current compilation or nontrivial occurrence
factors. The protected clean-pass requirement remains unmet.
Evidence: `/private/tmp/hgroup-ticket4-nonself-prefix-verifier.log` and
`/private/tmp/hgroup-ticket4-nonself-prefix-category-audit.json`.

### Nonfocus omission extension

After positive-priority occurrence-table integration, the next isolated slice
replaces the blanket ordinary-query exclusion of every omitted card. Folding
is permitted when the omitted card is not the focus of any active conditional
Route in the omission-prepared plan. The test covers all such Routes, including
unfolded groups and rows whose supplier candidate bits become zero. Existing
structural, self-observer, and hidden-deferred-actor exclusions remain intact.

Fix one complete Route/connector choice. Omission changes direct restrictions,
positive guarantees, supplier minima, candidate eligibility, and guard fields
before prefix outcomes are applied. Those fixed constraints distribute over
the existing exact assignment union. A selected conditional Route with a
non-omitted focus retains its focus identity in every feasible outcome, so
its focus-gated candidate projection also distributes. Nonconditional Routes
have no pending candidate projection. Useful-copy promotion and weak-source
absence use fixed constraints for each identity and complete choice; ordinary
and absence support must still be unioned separately before duplication is
computed. Response filtering depends on the fixed selected membership.
This proves support equivalence, not identical incidental matching witnesses.

An omitted conditional focus remains excluded even when its own prefix is not
folded: its identity may survive in only some other group's outcomes, which
must not donate candidate support. The existing omitted-focus negative case
continues to require only the fixed second B2 supplier. Source-only independent
review found no additional supplier-omission exclusion necessary.

The production-seam test
`test_nonfocus_omission_preserves_live_prefix_support_without_overflow` adds a
strong G3 record on an otherwise unused visible card, then omits it. Four
independent live pairs still have 1,296 old outcome combinations. Main runtime
fails at the intended overflow assertion in
`/private/tmp/hgroup-ticket4-nonfocus-red.log`. The isolated one-file candidate
passes, retaining exact ordinary support, useful support, focus masks, and
original candidate bits. Its omitted-focus negative control also passes
(`/private/tmp/hgroup-ticket4-nonfocus/green.log`). This controlled retained-bank
fixture does not claim a native clue history.

A second test keeps just two of those Routes and omits the original R2 Prompt
supplier. The old traversal completes its six remaining Y2 prefix outcomes,
providing an independent compatibility checkpoint: other cards regain useful
R2 support, while the surviving Y2 guarantee still excludes their useful Y2.
The omitted card remains literally R2 and retains its diagnostic candidate bit.
That test passes on both main and candidate. Candidate compatibility also
passes visible/hidden deferred controls and both ordinary/non-self observer
projection modes (five cases, `compatibility.log`). No runtime test branch or
additional persistent field is introduced. All eight compiled resource checks
subsequently passed, and the reviewed one-file patch is now integrated. The
main source matched its saved base hash before application and matches the
measured candidate byte for byte afterward. All three main-workspace omission
tests pass (`integrated-behavior.log`). After the size correction below, all
eight final-source memory cases also pass (`integrated-memory.log`), with every
reported field equal to the candidate table. The protected verifier completed
in `/private/tmp/hgroup-ticket4-nonfocus-verifier.log`; its fresh review is below.

Detailed source derivation: `/private/tmp/hgroup-ticket4-nonfocus-omission.md`.
Candidate: `/private/tmp/hgroup-ticket4-nonfocus/src/rl/`. Main source base hash
is retained in `base.sha256`; the candidate changes only the ordinary fold
guard in `grouped_grounding.py`. The final checker caught a 51-line decorated
callable that the preliminary undecorated AST count missed. Naming the existing
conditional-membership intermediate preserves the exact operations and brings
the final source to 755 code lines and its largest decorated callable to 49.
The test file has 643 code lines and a largest 37-line callable. The official
fixed-revision check now passes all 157 files; subsequent checks must include
decorators. Main-memory confirmation uses this final source.

All eight CPU measurements use the enabled shared JAX cache and unchanged
compiler flags. Arguments, outputs, temporaries, aliases, and persistent state
are unchanged from the positive-priority checkpoint; only generated code differs.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,402 | 6,695 | 644,136 | 0 | 2,801,856 |
| 3 | selected | 29,219 | 7,300 | 687,480 | 0 | 2,812,872 |
| 4 | selected | 29,888 | 7,517 | 603,736 | 0 | 2,548,744 |
| 5 | selected | 32,264 | 8,121 | 674,984 | 0 | 2,571,264 |
| 2 | catalogue | 13,997 | 28,213 | 505,656 | 0 | 1,925,648 |
| 3 | catalogue | 15,816 | 42,076 | 559,112 | 0 | 1,923,264 |
| 4 | catalogue | 16,285 | 55,401 | 435,272 | 0 | 1,684,800 |
| 5 | catalogue | 17,863 | 69,193 | 481,184 | 0 | 1,701,568 |

Persistent state remains 6,468 / 7,073 / 7,290 / 7,894 bytes. Resource log:
`/private/tmp/hgroup-ticket4-nonfocus/all8-memory.log`. No new synchronized
latency or cold-compilation result is claimed.

Protected verification exits 1 with zero games passed, four failed, 8,803
differences, and zero replay errors. The full 17,160-line substantive report
has 442,997 characters and SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Direct complete-body comparison confirms equality with the positive-priority
report. All 169 selected actions retain Follow=true and Violation=false. The
sole changed catalogue verdict remains unselected B4 at seed 0 boundary 46,
action 5; the selected action is 7.

Fresh root and independent reviews classify every row: 6,884 schema additions,
1,845 category partitions, 17 witnessed corrections, 14 other justified fields,
31 side warnings, and 12 Minimum Value changes. The new category audit checks
3,442 cards with zero failures and 17 nonpartition exceptions. Both reviews
recheck 23 ordinary plus 22 absence assignments across 23 choices and all 43
side/value contexts. The other fields remain seven strict-knowledge losses,
six independent B4 playability corrections, and one unsupported giver-owned
Y2 connector removal. No new incompatible result was found. Saved witnesses
validate captured constraints, not the current compiler, nontrivial occurrence
factors, or this new omission fold. The focused production tests separately
cover the latter. The clean protected-pass requirement remains unmet; neither
unchanged counts nor report equality is blanket semantic acceptance.

Fresh category artifact:
`/private/tmp/hgroup-ticket4-nonfocus-category-audit.json`.
