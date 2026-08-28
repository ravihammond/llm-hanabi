# Selected Rollout Timing

Selected Rollout Timing measures the same forward selected-action HSM call
used by training while completing committed two-, three-, four-, or
five-player games. It does not load a policy or choose actions.

## Execution sequence

For `--num-games N`, the profiler loads corpus entries and Game Seeds
`0..N-1`, resets a raw JAXMARL batch, initializes one topology-specific
`HSMState`, and compiles `HSM.step_selected` for that player count and batch
width. Initialization and compilation are measured separately.

At each synchronized turn the profiler:

1. selects the next committed action for every active lane;
2. builds authority legality once and rejects an illegal corpus action;
3. steps raw JAXMARL outside the HSM timer;
4. times one compiled batched `step_selected` call using real pre/post states;
5. records Follow, Violation, and capacity-overflow counts; and
6. freezes lanes whose authority has terminated.

The HSM call is one host-observed synchronized makespan for the fixed-width
batch at that turn. It is neither per-game attribution nor pure device-kernel
time. Inactive lanes are masked and retain state while longer games continue.
The terminal selected action is included. Compilation is excluded from all
Timed Turns.

No callback protocol, worker supervisor, replay archive, search phase, or
candidate evaluation is part of this implementation.

## Output contract

The human report contains these sections:

- `TIMED TURNS`
- `TIMING SUMMARY`
- `GAME COMPLETION`
- `TECHNICAL APPENDIX`

The structured document has `schema: hsm-profiler-selected-rollout-v2`,
`workload: selected_rollout_timing`, and a `result` containing:

- topology, game count, HSM-enabled flag, and ordered Game Seeds;
- ordered `turn` and `duration_seconds` rows;
- terminal Game Seed, action count, and score rows;
- Follow, Violation, capacity-overflow, and HSM-call counts; and
- per-lane state bytes plus initialization and compilation seconds.

An illegal action, nonterminal final history, or other exception fails the
command; there is no successful partial-result schema.

With `--disable-hsm`, the profiler compiles a same-shape inert selected step.
The authority execution and per-turn timing brackets remain. These numbers are
an instrumentation floor and must not be subtracted as an exact HSM cost.

## Measured production baseline

Measurements below used an Apple M3 (`Mac15,3`, 16 GB), macOS 26.3.1, JAX
0.4.33 CPU/TFRT. Compilation was excluded and each standalone operation had
five warm-up calls.

One real accepted 5p clue through `step_selected`:

| Batch | Mean ms (30 calls) | Median ms | Persistent state bytes |
| ---: | ---: | ---: | ---: |
| 1 | 0.381483 | 0.377417 | 14,167 |
| 2 | 0.661258 | 0.658375 | 28,334 |
| 10 | 2.216660 | 2.220271 | 141,670 |
| 1,024 | 155.777433 | 153.875188 | 14,507,008 |

One warm complete legal-action catalogue call through `evaluate_actions`:

| Players | Action width | Legal actions | Mean ms (50 calls) | Median ms |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 21 | 12 | 1.160113 | 1.174250 |
| 3 | 31 | 19 | 1.716689 | 1.730083 |
| 4 | 39 | 23 | 1.275817 | 1.281230 |
| 5 | 49 | 26 | 1.621994 | 1.633021 |

The comparable prototype reported 0.420, 0.708, and 233.20 ms for selected
batch widths 1, 2, and 1,024, with 15,461 state bytes per lane. Production is
9.2%, 6.6%, and 33.2% faster at those widths and uses 8.4% less 5p state
memory. No comparable regression was observed. The 3p catalogue has more
Good-Touch card subsets than 4p because its hand size is five rather than four;
action width alone therefore does not order catalogue latency.

A two-game installed-command smoke for 2p through 5p measured mean Timed Turns
between 0.865 and 1.034 ms with zero capacity overflow. These are end-to-end
profiler observations and are not directly interchangeable with the isolated
microbenchmarks above.
