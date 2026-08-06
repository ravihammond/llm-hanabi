---
status: accepted
amends: 0020
amended_by:
  - 0022
  - 0023
---

# HSM Profiler Exposes Play Connections and Urgent Protection

ADR 0023 retains zero-based HSM Hand Slots and compact explanations for Play
Connections and urgent protection when those facts are relevant to an action.

Discard, play, and clue-focus card coordinates use zero-based HSM Hand Slots;
rank clue values remain ordinary one-based card ranks. A clue explanation may
distinguish direct Play, Prompt, Finesse, Good Touch, Save Principle, and
supported focused-save meanings. Those facts come from the authoritative
action-local solve and do not create another evaluation pathway.

Save Principle represents urgent protection under the Level-1 hierarchy. Good
Touch independently evaluates newly touched cards; Save Principle does not
erase a Good Touch violation, and the hierarchy remains violation-winning.

Exact explanation rows, masks, colors, and tensor projections are private
presentation details. ADR 0022 limits the presented catalogue to legal actions.
