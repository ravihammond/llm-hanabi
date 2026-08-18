---
status: accepted
amends:
  - 0016
  - 0017
amended_by:
  - 0023
  - 0024
---

# HSM Profiler Factors the Complete-Action Catalogue

ADR 0024 scopes this record to Boundary Catalogue Inspection. It retains
supported topologies, shared boundary preparation, independent action-local
solving, and bounded same-run profiler collection.

The installed HSM profiler supports every standard Hanabi topology:

| Players | Hand size | Actions including NOOP | Greatest boundary |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 89 |
| 3 | 5 | 31 | 80 |
| 4 | 4 | 39 | 79 |
| 5 | 4 | 49 | 72 |

One inspection prepares the observer's grounded/public knowledge, accepted
historical meanings, source dependencies, and Mistaken Action fixed point
before candidate actions are considered. Boundary zero has no accepted
Canonical Transitions or historical Convention Applications.

Every authority-legal Canonical Action ID is then compiled and solved
independently through the same action-local compiler, physical solver,
feasible-world enumerator, rules, and license reducer used by selected-action
training. The profiler never forms a Cartesian assignment across mutually
exclusive candidate actions and never uses a second semantic implementation
for explanation.

Profiler telemetry is fixed-shape, bounded, and retained from those same solves
for its compiled topology. Exact tensor axes, caches, schedules, counters, and
result types are private implementation details. The command-owned report, not
a public fixed-shape Python operation, is the durable profiler interface.

## Amendment history

- ADR 0023 removed the public fixed-shape operation and internal layout from
  the durable contract.
- ADR 0024 names `evaluate_profiled_catalogue` as the sole semantic operation
  for Boundary Catalogue Inspection and excludes Selected Rollout Timing and
  selected-action training from this catalogue contract.
