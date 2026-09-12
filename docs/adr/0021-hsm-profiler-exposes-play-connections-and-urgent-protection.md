---
status: accepted
amends: 0020
amended_by:
  - 0022
  - 0023
  - 0024
---

# HSM Profiler Exposes Play Connections and Urgent Protection

ADR 0024 retains zero-based HSM Hand Slots and compact explanations for Play
Connections and urgent protection only in Boundary Catalogue Inspection when
those facts are relevant to an action.

Discard, play, and clue-focus card coordinates use zero-based HSM Hand Slots;
rank clue values remain ordinary one-based card ranks. A clue explanation may
distinguish direct Play, Prompt, Finesse, Good Touch, Save Principle, and
supported focused-save meanings. Those facts come from the authoritative
action-local solve and do not create another evaluation pathway.

Under the forward classifier, BELIEF includes retained waiting meanings while
play-action explanations use current readiness. Direct clue evidence includes
delayed connections supplied entirely by established plays; connections that
also require a new Prompt report Prompt. Direct evidence for a play action
still requires current Play readiness. The existing mechanism labels and
clue explanations remain unchanged.

Save Principle represents urgent protection under the Level-1 hierarchy. Good
Touch independently evaluates newly touched cards. An urgent save with an
exact, valid focus may excuse side Bad Touch only when no clean opposite
color or rank clue protects the same focus. Focus Bad Touch is never excused,
and any remaining violation wins in the final classification.

Exact explanation rows, masks, colors, and tensor projections are private
presentation details. ADR 0022 limits the presented catalogue to legal actions.

## Amendment history

- ADR 0022 limited the presented catalogue to authority-legal actions.
- ADR 0023 removed tensor and presentation layout from the durable contract.
- ADR 0024 scopes these explanations to Boundary Catalogue Inspection and
  excludes them from selected-action training and Selected Rollout Timing.
