# Self-observer folding with fixed conditional windows

The isolated candidate passes the current and future visible-window cases.
All eight compiled resource cases and the hidden-duty semantic control pass;
the runtime change is now integrated as part of the combined reader-footprint checkpoint. This is a partial extension of Ticket
4.24: dependent Prompt prefixes and general outcome-dependent observer
certificates stay open.

## Exact gate and production seam

Keep the existing `group_choices.fold_independent_live_prefixes` checks:
potential prefixes are disjoint from every other group's original windows and
focus, no later attempted Prompt can consume their completed identities, and
the original live colour-count/existence guard and weak-duplicate behavior are
preserved. Keep the existing omitted-conditional-focus and deferred-actor
visibility gates in `grouped_grounding._repair_frame`.

Within that function's non-Boolean `project_observer_finesses` branch, replace
the current restriction `owner != state.variant_outer[0, 0]` with the disjunction
of that unchanged non-self case and the following whole-query certificate:

> No retained candidate of any member Route's first remaining exact
> CONDITIONAL_FINESSE window belongs to the valid hidden assignment frame.

Read the windows with `conditional_finesse.retained_window(state)`. It uses
`retained_response_stage` to select the first remaining exact conditional stage,
then `_response_window` applies its original candidate index, count, eligibility,
and `route_state.retained_candidates`. Do not substitute the current cursor's
window, all prerequisite windows, or `route_constraints.starts`.

Check every `plan.membership` row with `pending=True`, including currently
impossible or zero-weight rows. This is conservative and avoids using feasibility
or future Route selection to justify the certificate. Nonmember/nonpending rows
and candidate padding do not contribute. An empty set of pending windows passes
and produces the existing zero observations.

## Linear implementation geometry

The existing `plan.frame_positions[50]` already maps all valid hidden Stable
Card IDs to frame coordinates and everything else to -1. In
`_prepare_frame_constraints`, concatenated outer/owner IDs are first replaced by
-1 wherever `grid.valid` is false. Reuse this table rather than allocating a
Route-by-window-by-frame comparison.

For the retained `[R,W]` cards, safely gather `frame_positions` using clipped
IDs and require `cards>=0` before considering a hit. Reduce
`membership[:,None] & pending[:,None] & retained & hidden_hit` with `any`.
This needs one O(RW) Boolean lookup plus the helper's existing O(RK+RW) stage
selection arrays; there is no R-by-R provenance structure and no R-by-W-by-N
tensor. At R=64,W=5 the Boolean hit array is nominally 320 bytes. These source
sizes are not compiled memory evidence. A row scan is available if measurement
requires it, but would have to preserve exactly the retained-window semantics.

No additional canonical-self-geometry check is necessary. This certificate
excludes candidates from the entire valid frame, including non-outer cards in
a generic joint geometry. An outer-hand card outside that geometry may still
be called hidden by `_certified_suppliers`; its support is nevertheless fixed
by that query's unchanged outside-frame facts. Conversely, checking only
membership in the outer hand would be insufficient for a generic frame.

Removed candidate IDs are harmless: `_supports_required_identities` constructs
its visible table from CURRENT hands, so removed originals have fixed zero
support. Do not use `plan.stable` to claim they are current visible suppliers;
that table may retain public constants. The proposed gate need not count a
visible supplier at all; empty and unsupported windows are also constant.

## Proof over one complete choice

Fix Route alternatives, connector choices, and every still-unfolded outcome.
Let T vary over the nonempty feasible families of the prefixes being folded.
The existing independent-prefix proof gives W(*) = union_T W(T), preserving
physical matching, retained occurrence relations, and ordinary support.

For a selected pending Route, the ordinary complete choice imposes its focus
meaning, so its focus is compatible in every feasible W(T). A visible focus
has fixed compatibility; an absent current focus has fixed zero compatibility.
The unchanged omitted-conditional-focus gate prevents relaxing precisely this
premise. Unselected rows have zero membership in `choice_masks` in every T.

Every retained conditional supplier is outside the valid hidden frame under
the new certificate. Its support in `_supported_window` therefore depends only
on fixed current physical identity, required mask, eligibility, and the constant
focus/membership gate. The entire `possible` window is identical for every T
and for their union W(*).

Consequently `_frame_required_card` returns identical same-frame duties.
Independently established FINESSE masks are compiled before the decoded local
prefix restrictions and are likewise unchanged. `_certified_suppliers` now has
identical cards, required identities, possible candidates, duties, current/future
stage flags, and fallback classification. It returns exactly the same result
for every T and their union. This covers current and future response windows,
zero/one/multiple supported suppliers, and arbitrary required identity masks.

The row-wise OR and `intersect_choice` AND are thus applied to a constant result.
They commute without any uniqueness-of-provenance assumption. Different groups
may share a visible supplier; multiple alternative Routes in the same group are
also allowed. Different COMPLETE choices still undergo their original separate
projection and intersection. Infeasible families contribute no observation.

Cross-group prefix isolation does not imply the new certificate. It excludes
the varying prefix cards from other groups, but other hidden cards may have
support that changes indirectly through physical capacities. Nor does isolation
prevent shared output suppliers. The older visible-witness-plus-provenance
proposal remains a possible broader extension, not a requirement for this gate.

## Corrected canonical H5 overflow fixture

Adapt the existing `test_retained_prompt_prefix` helper machinery, not the old
ten-hidden-card fixture with only its owner flag changed. Use a three-player
bank and canonical SELF geometry for outer=owner=0: first five positions valid,
second five invalid, `distinct=False`, and matching original Stable Card IDs.
Charge both other hands in physical capacities. Use the all-ones public board
and physically valid hands:

- Outer: `(Y2,G2,W2,B2,R2)` = `(6,11,16,21,1)`.
- Owner 1: `(R3,Y3,G3,W3,B3)` = `(2,7,12,17,22)`.
- Owner 2: `(R4,Y4,G4,W4,B4)` = `(3,8,13,18,23)`.

Give outer slots 0..3 all five rank-two identities initially and fix slot4=R2.
Rows0..3 are separate groups0..3. Each row i has a live Prompt stage requiring
R2 on window `[outer[i], outer[4]]`, candidate count2, chosen-connector eligibility
bit2, and owner0. Its later FIXED FINESSE stage requires R3 at owner1slot0, count1,
eligibility bit32, owner1. Final PLAY focus is owner2slot0=R4. Set cursor0,
prerequisite_count2, and clear every historical flag/unavailable/start field.

Row4 is a second alternative in group0 with the same focus and Prompt geometry,
but its later R3 stage is PLAY rather than FINESSE. This is a distinct retained
record alternative, with the same concrete physical witness. Row5 is group4:
one current CONDITIONAL_FINESSE stage requiring R3, window
`[owner1slot0, owner2slot0]`, count2, eligibility3, owner -1, cursor0, and final
PLAY focus owner2slot0=R4. The second window card is the recipient fallback; its
physical R4 cannot supply R3. Clear all unused/history metadata in these rows.

The four one-card prefixes each have four original outcome colours, excluding
the fixed R2 connector. Group0 has two complete Route alternatives, giving
`2*4^4=512` old combinations. Physical matching rejects some duplicated-colour
combinations, but the traversal still visits their structural outcome choices.
The fold leaves two complete choices. Every colour in {Y2,G2,W2,B2} has a valid
physical witness at every prefix slot; rank-two capacities are two each.

Call `repair_query_frame(..., project_observer_finesses=True)` and require no
overflow, feasibility, those four occupied marginals, and R2 at slot4. Require
observation mask R3 at owner1slot0 and zero on every other card. The separate CF
group supplies this nonzero certificate in both group0 alternatives, so the
test cannot pass merely by suppressing observations. Compare padding with the
ordinary frame contract rather than changing its geometry to gain outcomes.

Two rejected earlier shortcuts matter: a future conditional stage alone has
zero required candidate bits and does not force old Prompt outcome pairing;
two visible later suppliers do not supply two connector choices because the
planner chooses the first visible non-Prompt supplier. The fixed later stage
and actual second Route alternative above are required for the 512 count.

This is a controlled retained-record grammar fixture, not a reconstruction of
native clue history. The all-visible-window guard itself has direct constructor
applicability: an observer outside a conditional response window sees all its
current suppliers. No saved-history frequency or measured speedup is claimed.

## Controls and proof limits

Keep existing observer, omitted-focus, hidden-deferred, and nonself controls.
Do not weaken either documented observer counterexample: varying hidden duties
and alternative Route witnesses require retained outcome traversal whenever
their conditional windows touch the hidden frame.

For a focused new negative control, replace a retained conditional supplier
with a valid hidden-frame card, including a non-outer hidden card in a generic
frame. The new certificate must reject that geometry; use an existing semantic
counterexample or preserved overflow rather than asserting an implementation
flag. A passed candidate before `route_candidate_indices`, an ineligible
candidate, inactive row, or nonconditional stage must not disable the guard.
Removed/noncurrent original candidates must never create an observation, even
if `plan.stable` remembers a compatible public identity.

The positive fixture already has cross-group reuse of a visible R3 card, though
only one group emits the observer certificate. To test the stronger claim about
multiple emitting groups, add a second all-visible CF row in another group on
the same R3 supplier; its one choice leaves the 512 count unchanged. Same-group
CF alternatives and current/future CF parametrization can separately confirm
that the proof does not depend on unique provenance or readiness.
Omitting a conditional focus remains excluded; a nonfocus omission keeps the
existing independently proved behavior. Deferred queries retain their separate
visible-actor gate. Full Ticket 4.24 remains open for dependent prefixes and
conditional windows whose support or duties genuinely vary with folded outcomes.


## Hidden-duty semantic control

`test_self_prefix_hidden_duties.py` constructs a canonical SELF frame with
outer `(Y2,G2,B2,R2,R5)`, first visible hand `(Y2,B2,G2,R3,R4)`, second visible
hand `(G3,W4,Y3,W3,B3)`, and all public ones. The visible copies leave exactly
one hidden copy each of Y2, B2, and G2. Hidden domains are
`x={R2,Y2,B2}`, `h={Y2,G2}`, `z={B2,G2}`, fixed R2, fixed R5.

One source Route has Prompt `[x,R2]`, followed by fixed visible R3 Finesse,
and fixed visible R4 focus. Its prefix excludes R2, leaving precisely two
physical outcomes: `x=Y2,h=G2,z=B2` and `x=B2,h=Y2,z=G2`.
Two other groups require G2 in current conditional windows `[h,visible G2]`
and `[h,z]`, respectively, sharing one fixed visible G3 focus.
The controlled hidden-only `[h,z]` window is a retained-grammar case;
no native clue-history reconstruction is claimed.

In the first outcome, `[h,z]` uniquely requires h, preventing h from deferring
to visible G2. In the second, h cannot respond and visible G2 is certified.
Their certificate intersection is empty. Folding first would make `[h,z]`
ambiguous, remove h's unique duty, and wrongly certify visible G2. The new
gate must preserve the original separate outcomes, even though x occurs in
neither conditional window. Expected ordinary marginals are the unions above,
with no overflow and zero observations everywhere.


## Isolated compiler measurements

All eight CPU resource cases pass with the enabled cache at
`/private/tmp/hgroup-ticket4-jax-cache` and ordinary compiler settings
(`XLA_FLAGS` absent). Log:
`/private/tmp/hgroup-ticket4-self-visible/all8-memory.log`.
Arguments, outputs, temporaries, and aliases equal the preceding
multiple-singleton checkpoint. Only catalogue generated-code sizes change.
The runtime patch adds no persistent fields. No new synchronized timing or
cold-compilation claim is made.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26602 | 6895 | 646024 | 0 | 2820928 |
| 3 | selected | 29619 | 7700 | 690200 | 0 | 2828776 |
| 4 | selected | 30488 | 8117 | 608248 | 0 | 2567128 |
| 5 | selected | 33064 | 8921 | 679304 | 0 | 2588936 |
| 2 | catalogue | 14197 | 28213 | 506440 | 0 | 1938512 |
| 3 | catalogue | 16216 | 42076 | 559896 | 0 | 1936360 |
| 4 | catalogue | 16885 | 55401 | 436056 | 0 | 1695816 |
| 5 | catalogue | 18663 | 69193 | 481968 | 0 | 1712992 |


The first version of the negative fixture used two distinct positive G3 foci.
Literal physical matching passed, but convention support correctly failed:
useful-copy promises allow one visible useful copy per identity. Sharing one
G3 focus preserves distinct groups and charges that card once. Replacing the
unused second G3 with W4 keeps the physical deck valid. The corrected fixture
passes separately; the failed first run is retained in
`/private/tmp/hgroup-ticket4-self-visible/hidden-duty-green.log`.


## Focused candidate validation

The original current-window positive case fails on the main implementation with
an intended overflow. The isolated candidate passes both current/future cases
in `test_self_prefix_observations.py`. Log:
`/private/tmp/hgroup-ticket4-self-visible/current-future-green.log`.

The corrected hidden-duty case passes. A separate deliberately unsafe candidate
that unconditionally enables the fold fails precisely at its observation
assertion: ordinary support remains feasible and exact, but visible seat 1 slot 2
incorrectly gains G2 (mask 2048). Logs are `hidden-duty-shared-focus-green.log`
and `hidden-duty-unsafe-red.log` in the same candidate directory. No mutation
was made to the tested safe candidate or main runtime.

Five selected existing retained-prefix controls pass in `compatibility.log`:
both non-self observation-request modes, omitted conditional focus, visible
deferred supplier, and hidden deferred supplier. The full changed-size check
passes for the current 162-file changed tree against
`92d21eab27306766ecbbb15759fffa30a67d9b66`.

The safe candidate's exact two-file patch and source hashes are retained in
`self-visible.patch`, `base.sha256`, and `candidate.sha256`. Integration includes the related
[prefix-reader overlap extension](hgroup-ticket4-prefix-reader-overlap.md),
whose combined candidate also passes all eight resource cases.
No general live-prefix or Route-alternative completion is claimed.
