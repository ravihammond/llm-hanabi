# Five-player HSM time on Isambard

The target is below 1 ms for the extra time spent on one turn across 1,024
simultaneous games. Each sample is a complete tracked production call minus
the corresponding plain call. There is no division by the number of games.

## Workload

On 17 December 2026 each job ran on one NVIDIA GH200 with JAX 0.4.33.
The direct MaxEnt IPPO configuration used five players, 1,024 environments,
5,120 actor rows, two 512-unit LSTM layers and the trained policy from seed 0
of the 14 December four-policy run. The checkpoint SHA-256 was
`66973f49767bbd7214a411d7a2e286638cfb129025bc6780188d244e46ea5239`.
Gameplay started from seed 10 with initial deals 10 through 1033. The
policy weights were fixed. Both conditions earned raw Hanabi rewards.
Tracking additionally consumed Follow, Violation, unresolved and overflow.

Each condition ran one synchronized JIT call per turn. Timing excluded tracing,
compilation, initialization, warm-up, host result collection and profiling.
The timer waited for device inputs before starting and for the complete result
before stopping. Measured play restarted from the initial state after warm-up.
The batch stayed at width 1,024 until the last first game ended. Ended games
became padding after the terminal action. All 1,024 were active on turns 1–49.
The 58 calls contained 54,313 live moves. The sum of call times is gameplay
time. It excludes optimizer updates, policy evaluation and checkpoint writes.

## Reference points

| Revision and job | Plain total | Tracked total | Added total | Mean added | Added when all active |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](initial.csv) 0a942757, 9529242 | 0.1091 s | 1,346.3386 s | 1,346.2295 s | 23,210.85 ms | 24,050.86 ms |
| [Full GPU axis](edf8ffe2.csv) edf8ffe2, 9533527 | 0.1116 s | 5.4670 s | 5.3554 s | 92.34 ms | 90.45 ms |

The original JAX environment advanced all games together. HSM internally
scheduled five games at a time, making 205 waves. The full GPU schedule uses
one game axis and maps the independent observer and owner work over it.
Order within an individual game still matters for responses and deductions.
The GPU trades extra temporary storage for parallelism. At edf8ffe2 XLA
reported 1,435,344,544 temporary bytes in the tracked turn and 125,839,672
in the plain turn. Logical HSM state occupied 390,830,080 bytes.

Each run checked active masks, legal moves, actions, raw rewards, scores and
terminal turns. Tracked outputs were compared with all live verdicts from
the original run. A separate replay compared a SHA-256 digest of all 67
state leaves, including shapes, dtypes, byte values and inactive slots, on
every turn against the initial full-width implementation. One set of deals
cannot establish equivalence on arbitrary game histories. The protected
approved replay suite is a separate correctness check.

## GPU event budget

The event CSV uses seconds. Each GPU event count comes from a separate
synchronized replay of the corresponding turn, counting complete device
events on GPU tracks. The event total includes kernels, copies and clears.
Some transfers appear under different labels after tracing starts, so the
total is the most useful comparison. CUDA graphs can submit many device
events together. Host submissions measure something different.

Job 9533527 measured 447 plain events every turn. HSM added an average of
22,683.71 and a maximum of 34,744. Dividing total added events by total
added milliseconds gives 245.67 events/ms. At this average cost, at most
245 added events would fit under 1 ms. The minimum per-turn rate was
162.91 on turn 1, giving a more conservative limit of 162. Including the
plain work gives 692 and 609 events, respectively. Both are estimates for
the observed mix. Kernel cost, memory movement and idle gaps change with
the algorithm. Only repeated paired elapsed time can establish the goal.

## What the algorithm spends time on

[Job 9533823](edf8ffe2-phases.csv) timed separately compiled, warmed parts
of edf8ffe2 against the same 58 original pre-action states. Columns from
`context` through `pass` are milliseconds. Calls cover overlapping work and
have different fusion boundaries from a production step. Do not sum them.

| Calculation | Mean | Turn 40 | Consequence |
| --- | ---: | ---: | --- |
| Prepare observer knowledge | 23.96 | 25.05 | Includes four rounds, physical frames, geometry and matching |
| Four rounds within preparation | 20.93 | 21.86 | Keep chronological dependencies and skip readers that already settled |
| Publish card knowledge | 14.02 | 17.80 | Includes role projection and supplier checks |
| Roles within publication | 12.16 | 15.96 | Only some old clues can still change a current response |
| Physical frames | 0.43 | 0.41 | A hypothetical pass does not change the physical deal |
| Prepare record positions | 1.13 | 1.12 | Reuse immutable positions across owners |
| Accumulate original touches | 1.01 | 1.24 | Later touches must respect earlier restrictions |
| Collective supplier evidence | 0.52 | 0.50 | Preserve the independent evidence for each identity |
| Observed suppliers | 0.57 | 0.61 | Retain SELF evidence before another owner borrows it |
| Pass an outstanding response | 1.42 | 1.38 | Only alive flags and cursors can change during a clue preview |

Across 19,781 chosen clues, the pass changed a prior response in 394 games
and 495 of the 98,905 corresponding observer readings. The maximum was 28
games and 35 observer readings on one turn. These are measured frequencies,
never caps. Any accelerated path must retain every affected reading on a
denser turn. Independent Early Game discard questions may require further
previews. The incidence calculation here covers chosen clues only.
