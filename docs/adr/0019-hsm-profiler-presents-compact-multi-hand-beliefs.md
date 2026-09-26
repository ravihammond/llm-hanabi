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

The canonical snapshot may separately record the selected observer's established
inference about a finesse connection on the card's optional `observed_finesse`
field. This observation belongs to a stable card and names its certified
identities; it does not change the modeled owner's knowledge,
readiness, required response, or hidden-card restrictions. For example,
Donald can identify Emily's W1 as the finesse supplier while his model of
Emily still retains a condition on Donald's original response card:

```text
Finesse (Donald’s observation): W1
Conditional Finesse: W1 if Donald does not play card 3
```

An observation requires agreement across complete feasible explanations and
the selected observer's active variants. A visible matching identity alone is
insufficient. The original boundary calculation supplies this evidence; neither
the renderer nor a hypothetical next action establishes it. ADR 0026 specifies
the optional canonical card field and its terminal and live-note presentation.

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
