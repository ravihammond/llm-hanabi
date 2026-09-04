---
status: accepted
amends:
  - "0028"
---

# HSM Separates Grounded and Posterior Beliefs

The HSM distinguishes physical knowledge from trusted convention inference.
`Grounded` contains exactly the identities supported by literal clues, negative
clues, public facts, and physical copy capacities. `Posterior` further requires
an exact joint assignment satisfying all accepted H-Group meanings.

One Observer Variant is a conjunction of trusted meanings; the live variant
set is their disjunction. The HSM retains every variant with a joint witness
and removes one only when observer-safe facts prove it impossible. It does not
rank variants, intersect alternatives, or reserve an identity in one variant
on behalf of another.

Within a variant, useful promised cards share a capacity of one per identity in
addition to physical copy capacities. This joint constraint carries duplicate
exclusions between cards without a persistent card-to-card matrix. Positive
meanings such as Good Touch and Play are existential across surviving variants.
Thus two promised cards may each retain marginal `{B4,B5}` while every joint
witness assigns them different identities.
Convention Trash is definite: an otherwise eligible promised identity is Trash
only when every surviving variant excludes it. Identities excluded only by a
focus card's own Play meaning are not Trash.

Grounded, Posterior, matching witnesses, and correlation constraints are
transient outputs of one authority-safe belief projection. Runtime semantics
and profiler notes consume that same projection. `HSMState` gains no belief,
world, matching-cache, or correlation storage.

Execution always uses the stored width of 32 Observer Variants with fixed-bound
JAX control flow. There is no data-dependent 10/32 dispatch, although inactive
rows remain masked. This guarantees one static operation graph, not equal wall
clock time on every device.

Boundary output moves directly to `hsm-profiler-boundary-v5`: `Grounded` is
redefined, `Posterior` follows it for every card, and no compatibility alias or
legacy schema path is retained. The desired sub-10-ms synchronized turn for
1,024 games remains a target-GPU benchmark requirement, not a claim established
by CPU timings.
