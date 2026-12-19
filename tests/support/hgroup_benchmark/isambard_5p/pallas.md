# Five-player JAX + Pallas experiments

The performance goal is **under 1 ms of added wall time per synchronized
turn across 1,024 games** on one Isambard GH200. The laptop must remain able
to run the tracker on CPU. The [Pallas scorecard](pallas.csv) orders verified
runs by the mean on turns with all 1,024 games active. Check the worst turn
and counts below 1 ms as well. The [comparison](README.md#best-verified-fresh-deals)
retains the earlier JAX and CUDA results.

## Starting measurement on 19 December 2026

[Job 9583679](portable/pallasl40repeat.csv) measured 2.179 ms on 34 fully
active turns and 2.173 ms across all 57 turns. The fully active peak was
2.334 ms and the overall peak was 2.443 ms. All 54,308 live decisions and
all 67 public tracker fields, including the frozen lanes, matched the
independent replay. No turn met the goal. Reaching it requires removing
over 54% of the full-width time.

The [profile](portable/pallasl40repeat-events.csv) averaged 350.7 extra
events and peaked at 367. At the same mix, the 1 ms allowance is 161 events
on average, 150 at the slowest wall turn and 138 at the most expensive
observed mix. The [compiler counts](portable/pallasl40repeat-work.csv)
omit the bodies of custom kernels. On turn 40 the owner role kernel took
185 µs, the largest foreign deduction kernel 134 µs and response commit
65 µs. These are device durations. Only the separate, synchronized
plain and tracked runs establish wall time.

## How to reproduce the scorecard

From the repository root run the following command.

```sh
uv run python tests/support/hgroup_benchmark/isambard_5p/pallas_report.py
```

It checks the three paired deltas, turn numbers, activity and means against
the [per-job registry](portable/summary.csv). Each job draws a new block of
1,024 deals. Three rehearsed pairs alternate order with identical actions,
weights, deals and sampling keys within each comparison. The policy receives
ordinary Hanabi rewards. Each game freezes after its first terminal action.
Compilation, initialization, warm-up, profiling and result collection are
outside the timer. Each turn waits for all outputs, including HSM feedback.

A Pallas result requires the GPU executable check, the complete independent
replay and ordered tracker digests on the same deals. CPU correctness has a
separate check. The [JAX interpreter](https://docs.jax.dev/en/latest/_autosummary/jax.pallas.pallas_call.html)
can execute a Pallas grid on CPU with `interpret=True`. It runs grid entries
sequentially and serves as a correctness check. Laptop timings are excluded
from the GPU scorecard. Masked stores must keep unused addresses disjoint
from valid writes, even for repeated original cards, capped queues and empty
hands. Custom Triton reductions need equivalent JAX reductions in CPU mode.

## Integration experiments

The first combined trial, job 9627986, uses a shared dispatch function,
typed masked loads, CPU reductions and six corrected writers for physical
matches, clue choices, donor history and owner publication. Its 1,024-game
shape trace retained 173,883,392 bytes before and after the turn. The GPU
replay and end-to-end CPU check are pending. The earlier kernels passed
focused CPU comparisons after the corrections. A fresh repeat of the
starting measurement is job 9627914.
