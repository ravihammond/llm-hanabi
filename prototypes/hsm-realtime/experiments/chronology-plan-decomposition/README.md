# Chronology literal-plan decomposition

Status: diagnostic only; this is not a candidate or a qualifying benchmark.

This experiment separates three exact five-player sub-stages on the same
captured legal states:

1. construction of the complete protected literal `ActionLocalPlan`;
2. exact current-actor physical projections without constructing that plan;
3. the existing direct chronological composition containing both.

It answers whether retaining only solved actor masks can remove the measured
late-turn chronology cost. It does not time accepted history, Mistaken Action,
current-action compilation, final Follow/Violation, state validation, or cache
maintenance, and therefore cannot establish the hard latency gate.

## Result

On the declared Apple M3 CPU/JAX 0.4.33 environment, the boundary-51 warmed
p50/max values were:

| Isolated stage | p50 | Maximum |
| --- | ---: | ---: |
| complete literal plan | 0.007781 s | 0.007862 s |
| actor projections without the plan | 0.625228 s | 0.626454 s |
| plan plus actor projections | 0.634594 s | 0.638836 s |

`MEASURED`: all statistics recompute from seven synchronized samples, and the
source hashes remained stable. The complete plan is an 8,208,713-byte output
in this deliberately materializing sub-stage. `INFERENCE`: the late-turn
direct-chronology curve is dominated by repeated actor-frame solving, not by
literal-plan construction. This supports retaining exact solved projections;
it says nothing yet about the cost of validation, invalidation, or a complete
turn.

Raw samples: [raw-results.json](raw-results.json).

Run from the repository root in one otherwise idle fresh process:

```bash
uv run python \
  prototypes/hsm-realtime/experiments/chronology-plan-decomposition/benchmark.py \
  --boundaries 18,33,51 \
  --warmups 2 \
  --repetitions 7 \
  --output \
  prototypes/hsm-realtime/experiments/chronology-plan-decomposition/raw-results.json
```
