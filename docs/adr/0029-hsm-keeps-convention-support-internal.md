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

Convention Trash retains otherwise eligible promised identities excluded by
every surviving variant; alternatives excluded only by a focus card's own Play
meaning are not Trash. It also includes supported identities of unpromised
cards that cannot supply an additional useful copy while preserving all
existing promises. The matching support calculation derives this difference
from its existing residual reachability, including physical capacities, useful
copy capacities, and Prompt minimums. No additional solve or reachability pass
is required, and a useful supporting card never makes itself redundant.

Duplicate Trash is definite conditional on the target identity: it must be
redundant in every surviving variant where that identity is supported. A
variant where it is impossible does not defeat the deduction; one where it is
useful does. An identity impossible in every variant gains no new duplicate
deduction. These masks use the same observer-safe frames as semantic support,
leave Grounded unchanged, and are recomputed when cards or meanings change.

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
