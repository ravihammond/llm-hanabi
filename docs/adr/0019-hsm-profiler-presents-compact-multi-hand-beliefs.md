---
status: accepted
amends: 0016
amended_by:
  - 0023
  - 0024
---

# HSM Profiler Presents Compact Multi-Hand Beliefs

ADR 0024 scopes compact observer-relative HSM Card Beliefs, zero-based HSM Hand
Slots, exact Candidate Identity Masks, and display-only Physical Truth Overlay
to Boundary Catalogue Inspection.

The installed profiler may present each modeled player's knowledge of their own
current hand under the selected outer observer perspective. Every valid card
uses its zero-based HSM Hand Slot and displays its exact Candidate Identity
Mask with nonempty surviving convention reasons. These identities are exact
possibilities, not probabilities; relationships between cards need not be
independent.

Physical Card Identity may be shown only as a parenthesized display overlay
added after semantic calculation. It never changes Candidate Identity Masks,
historical knowledge, explanations, or classifications.

Beliefs are collected from the same completed solves as action classification.
The profiler does not materialize HSM Diagnosis worlds or run another semantic
calculation. Tensor shapes, work accounting, report rows, and renderer layout
remain private implementation details.

## Amendment history

- ADR 0023 removed tensor and renderer internals from the durable contract.
- ADR 0024 makes HSM Card Beliefs a Boundary Catalogue Inspection-only rich
  result and excludes them from both selected-action workflows.
