---
status: accepted
amends:
  - 0016
  - 0017
---

# HSM Profiler Factors the Complete-Action Catalogue

The installed HSM profiler uses one parameterized implementation for every
standard Hanabi topology. `num_players` accepts 2, 3, 4, or 5. Hand size,
Canonical Action count including NOOP, and greatest reachable Replay Boundary
are generated topology consequences:

| Players | Hand size | Actions | Greatest boundary |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 89 |
| 3 | 5 | 31 | 80 |
| 4 | 4 | 39 | 79 |
| 5 | 4 | 49 | 72 |

One profiler calculation reconstructs the observer's grounded/public knowledge
and accepted historical meanings before considering possible next actions.
Candidate Identity Masks remain symbolic under exact card-count and matching
constraints. Exact identity distinctions are explored only when they can
change a relevant semantic predicate or action classification. Boundary 0 has
no accepted Canonical Transitions, historical semantic roots, or historical
Convention Applications.

The complete-action catalogue remains one fixed-shape public operation. Inside
that operation, every authority-legal Canonical Action ID is solved
independently through the selected-action relevance slice. The solver activates
only that candidate's counterfactual semantics, reuses the shared grounded
Knowledge Frame cache, retains only decisions and physical predicates capable
of changing that action, and exact-reduces its classification. It never forms
a Cartesian assignment across the semantics of mutually exclusive candidate
actions.

The action-local results are scattered back onto the existing complete action
axis. The catalogue retains legality, per-rule Follow and Violation,
hierarchy-resolved final Follow and Violation, action-indexed explanatory
evidence, shared grounded card beliefs, and saturating same-run work telemetry.
The exact-solver invocation count names the number of legal action-local
searches. Per-Decision counters are saturating sums across those searches,
relevance is their union, and peak active lanes is their maximum. Historical
Mistaken Action work remains one shared multi-root fixed point and is added
once.

This changes neither the read-only Replay Boundary contract nor ordinary
training's compact selected-action path. No HSM Diagnosis worlds or correlated
counterfactual action worlds are materialized by the profiler.
