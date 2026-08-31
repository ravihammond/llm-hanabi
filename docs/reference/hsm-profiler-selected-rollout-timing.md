# Selected Rollout Timing

Selected Rollout Timing measures the same forward selected-action HSM call
used by training while completing committed two-, three-, four-, or
five-player games. It does not load a policy or choose actions.

## Execution sequence

For `--num-games N`, the profiler fills the requested batch from committed
corpus seed/history pairs, repeating the ten pairs in order for wider scaling
checks. It resets raw JAXMARL, initializes one topology-specific `HSMState`,
and compiles `HSM.step_selected` for that player count and batch width.
Initialization and compilation are measured separately.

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

Measurements below used the installed command on an Apple M3 CPU with JAX
0.4.33. Each width ran in a fresh process under `/usr/bin/time -l`:

```text
uv run hsm-profiler --time-rollout --num-players 5 --num-games WIDTH \
  --json-output RESULT.json
```

Compilation is excluded from every warm turn. Mean, p95, and maximum cover all
53 synchronized turns at widths 1 and 2 and all 56 turns at widths 10 and
1,024. Peak RSS includes Python, JAX, both exact compiled variant tiers, and
transient workspaces; it is not persistent HSM state.

| Games | Compile s | Warm mean ms | p95 ms | Max ms | Peak RSS bytes | Persistent bytes total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.452486 | 2.578285 | 3.308375 | 13.499667 | 1,751,203,840 | 5,013 |
| 2 | 11.980633 | 5.181804 | 6.294167 | 17.599625 | 1,834,942,464 | 10,026 |
| 10 | 12.402646 | 26.892511 | 27.487208 | 39.441458 | 1,776,238,592 | 50,130 |
| 1,024 | 12.479225 | 2,669.929377 | 2,742.491250 | 3,010.118542 | 2,673,934,336 | 5,133,312 |

Every run reported zero Capacity Overflow and exactly one HSM call per timed
turn. Persistent storage is exactly 5,013 bytes per 5p game and therefore
linear in batch width; it does not grow with turn count. The 1,024-game result
is 2.607 ms per game/turn, or about 384 game-turns/s on this CPU.
