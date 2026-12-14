---
status: accepted
amends: 0020
amended_by:
  - 0022
  - 0023
  - 0024
  - "0032"
---

# HSM Profiler Exposes Play Connections and Urgent Protection

ADR 0024 retains zero-based HSM Hand Slots and compact explanations for Play
Connections and chop protection only in Boundary Catalogue Inspection when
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

Save Principle independently records a supported Play or Save focused on chop.
Play protection requires the focus identity to have no other copy observable to
the giver, including another slot in the recipient's hand. Named Saves retain
their existing eligibility, including Two Save's double-chop exception.
Save Principle eligibility stays outside comparisons of stored clue meanings,
so it cannot split otherwise identical Play prescriptions.
Good Touch independently evaluates newly touched cards. Its rule-level Violation
remains true when Save Principle excuses a bad side touch; only the final verdict
applies that exception, separately within each interpretation. Valid chop protection
excuses side Bad Touch even when a clean opposite color or rank clue exists;
known Trash elsewhere does not disable a valid chop Play. Named Save subtypes
retain their own eligibility rules. Focus Bad Touch and unsafe connections are
never excused. A required finesse still overrides the clue, while its factual
Save Principle flag remains true. Every other remaining violation wins in the
final classification. This amends the previous urgent-only, clean-alternative
restriction without changing the profiler's fields or presentation.
Losing Save protection does not veto an independently valid clue. In particular,
the existing Good Touch exception for a sole useful focus identity and its
redundant side copy remains unchanged.

Exact explanation rows, masks, colors, and tensor projections are private
presentation details. ADR 0022 limits the presented catalogue to legal actions.

## Amendment history

- ADR 0022 limited the presented catalogue to authority-legal actions.
- ADR 0023 removed tensor and presentation layout from the durable contract.
- ADR 0024 scopes these explanations to Boundary Catalogue Inspection and
  excludes them from selected-action training and Selected Rollout Timing.
- ADR 0032 removes the Finesse action veto while retaining the clue's independent
  rule evidence and the single canonical snapshot path.
