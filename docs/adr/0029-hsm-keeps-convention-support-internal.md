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

The shared matching implementation computes target support twice: as an
ordinary physical copy and as an additional useful copy. Convention Trash is
the first support minus the second. Starting from literal domains, rather than
already narrowed semantic marginals, removes consequences of the target's own
meaning consistently for direct Play, Prompt, and Finesse. A supporting card
never makes itself redundant; physical impossibility alone establishes no
duplicate deduction.

Across surviving variants, union ordinary comparison support and union useful
comparison support before taking their difference. An impossible comparison
variant contributes no counterexample; a possible useful variant vetoes Trash.
An identity impossible in every comparison gains no duplicate deduction.
Public or literal Trash remains independently reportable. Comparison masks
leave Grounded and actual positive meanings unchanged, cannot prune Observer
Variants, and are recomputed when cards or meanings change.

This decision amends its original otherwise-eligible baseline and prohibition
on additional matching passes. Paired comparisons add bounded transient work
through the existing matching implementation. A fixed loop over hand slots
can batch both comparison lanes without per-identity solves or persistent
matching state. Runtime and peak memory must be measured; the extra work is
not assumed negligible. The profiler still makes one classification call and
does not perform its own belief calculation.

Grounded masks, semantic support, matching witnesses, and correlation
constraints are transient outputs of one authority-safe projection. Runtime
semantics consume that projection directly. The profiler publishes Grounded
and concrete convention notes, not a generic convention-conditioned belief.
`HSMState` gains no belief, world, matching-cache, or correlation storage.

Execution always uses the stored width of 32 Observer Variants with fixed-bound
JAX control flow. There is no data-dependent 10/32 dispatch, although inactive
rows remain masked. This guarantees one static operation graph, not equal wall
clock time on every device.

Boundary output moves directly to `hsm-profiler-boundary-v6`: `Grounded` keeps
its literal/copy-only meaning, the public note tensor contains nine concrete
rows, and no compatibility alias or legacy schema path is retained.
