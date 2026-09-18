---
status: accepted
amends:
  - "0028"
---

# HSM Keeps Convention Support Internal

The HSM separates literal knowledge from trusted convention inference.
`Grounded` contains exactly the identities supported by literal clues, negative
clues, public facts, and physical copy capacities. Accepted H-Group meanings
further restrict a transient exact joint assignment used only by semantic
rules.

One Observer Variant is a conjunction of trusted meanings; the live variant
set is their disjunction. The HSM retains every variant with a joint witness
and removes one only when observer-safe facts prove it impossible. It does not
rank variants, intersect alternatives, or reserve an identity in one variant
on behalf of another.

Within a variant, useful promised cards share a capacity of one per identity in
addition to physical copy capacities. This joint constraint carries duplicate
exclusions between cards without a persistent card-to-card matrix. Positive
meanings such as Good Touch and Play are existential across surviving variants.
Thus two promised cards may each retain marginal `{R2,Y2}` while every joint
witness assigns them different identities. An additional unpromised card is
redundant if it is R2 or Y2, even though neither supporting card is individually
identified.

Convention Trash is established by other cards' useful promises. For each
target, a comparison reconstructs literal domains and retained records while
omitting the target's local Good Touch, Play, Save, and Finesse restrictions
and semantic guard component. It preserves other cards' records, guards,
useful-promise status, public facts, and physical capacities.

A Prompt group containing the target contributes neither its minimum nor its
eligibility restrictions to this comparison; other candidates retain their
usefulness. Remaining groups are recompiled from records because overlapping
minimums combine through a maximum. Unrelated groups remain enforced, and
promoting the target cannot make it satisfy their obligations.

The shared matching implementation repairs the ordinary counterfactual
frame once, then projects physical-copy and additional-useful-copy support
from the same exact residual graph. Convention Trash is the first support
minus the second. This equivalence uses the zero-or-one useful-copy capacities
and excludes remaining positive-minimum identities from an unpromised
target's useful eligibility. Promotion cannot make an infeasible ordinary
frame feasible by satisfying an unrelated Prompt obligation. Starting from
literal domains, rather than already narrowed semantic marginals, removes
consequences of the target's own meaning consistently for direct Play, Prompt,
and Finesse. A supporting card never makes itself redundant; physical
impossibility alone establishes no duplicate deduction.

Across surviving variants, union ordinary comparison support and union useful
comparison support before taking their difference. An impossible comparison
variant contributes no counterexample; a possible useful variant vetoes Trash.
An identity impossible in every comparison gains no duplicate deduction.
Public or literal Trash remains independently reportable. Comparison masks
leave Grounded and actual positive meanings unchanged, cannot prune Observer
Variants, and are recomputed when cards or meanings change.

This decision amends its original otherwise-eligible baseline and prohibition
on additional matching passes. A fixed loop over hand slots reconstructs each
target's counterfactual frame and batches owners and variants through one
repair. The shared residual graph supplies both comparison supports without
a second ordinary/useful matching lane, per-identity solves, or persistent
matching state. Runtime and peak memory must be measured; the extra work is
not assumed negligible. The profiler still makes one classification call and
does not perform its own belief calculation.

Grounded masks, semantic support, matching witnesses, and correlation
constraints are transient outputs of one authority-safe projection. Runtime
semantics consume that projection directly. The profiler publishes Grounded
and concrete convention notes, not a generic convention-conditioned belief.
`HSMState` gains no belief, world, matching-cache, or correlation storage.

Execution uses the stored width of 32 Observer Variants and fixed-shape JAX
arrays. There is no data-dependent 10/32 dispatch; inactive rows remain masked.
Matching and alternative-action loops have fixed bounds. Conditional guard
exploration still uses a pending-work loop: the 32 retained-variant limit does
not bound how many rejected interpretations may be examined. Consequently,
fixed-bound execution of the entire update remains an unresolved limitation.

Guard exploration preserves each parent's traversal order while validating
independent outer observers together. Each observer retains its complete
same-observer variant bank during validation. Shared capacity accounting and
atomic overflow handling remain unchanged; scheduling does not truncate search
or change complete-meaning acceptance.

Streamed guard validation prepares ordinary and omitted-target raw promises
once, using the shared promise compiler. Those constraints depend on hands,
record memberships and Route cursors, which remain unchanged during that
search. Guard-dependent grounding and redundancy support are still recomputed.
The prepared bank is transient; allocated children and final projections
compile fresh constraints after record memberships may have changed.

Boundary output uses `hsm-profiler-boundary-v11`: `Grounded` keeps its
literal/copy-only meaning, and `result.snapshot` publishes explicit identity
sets for Grounded and the eight concrete convention meanings. The internal
note tensor is not serialized. Empty card meanings remain explicit, and no
compatibility alias or legacy schema path is retained.
