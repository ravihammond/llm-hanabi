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
| [Packed clue order](5524cce3.csv) 5524cce3, 9534169 | 0.1126 s | 3.4311 s | 3.3185 s | 57.22 ms | 59.67 ms |
| [Reuse physical hands](39e2ff76.csv) 39e2ff76, 9534847 | 0.1102 s | 3.0208 s | 2.9105 s | 50.18 ms | 51.99 ms |
| [Independent owners](09172b4b.csv) 09172b4b, 9535306 | 0.1114 s | 2.7653 s | 2.6539 s | 45.76 ms | 47.52 ms |
| [Response windows](b2bff2f1.csv) b2bff2f1, 9535578 | 0.1097 s | 2.6666 s | 2.5569 s | 44.08 ms | 45.84 ms |
| [Parallel clue laws](e110214e.csv) e110214e, 9535981 | 0.1127 s | 2.3666 s | 2.2539 s | 38.86 ms | 40.40 ms |
| [Experimental JAX with CUDA copy counting](copycuda.csv) 9536109 | 0.1127 s | 0.6181 s | 0.5054 s | 8.71 ms | 9.01 ms |

The CUDA experiment replaces several operations with custom GPU kernels,
including duplicate evidence shared across all four cards. Its timing covers
the whole production turn. The experimental kernels are saved separately
from the training code. Only the JAX path above is in the repository.
Job 9536109 matched the 58 GPU snapshots. The protected replay suite ran on
the production JAX implementation. The experimental archive SHA-256 is
`a4e1c5002d0cc15f0c5f8d652c838d1c37c076d699506cc90f110d6010fca570`.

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

Independent deals 4096 through 5119 produced 54,304 live decisions in 56
turns. Jobs 9535931 and 9535954 compared the initial full-width path and
b2bff2f1. All active outputs and 56 state digests agreed. The second job
measured 0.1074 s plain and 2.6605 s tracked, adding 45.59 ms per turn.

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

| Version | Mean added events | Maximum added events | Budget at mean rate | Budget at slowest rate |
| --- | ---: | ---: | ---: | ---: |
| 5524cce3 | 11,171 | 14,829 | 195 | 147 |
| 09172b4b | 10,142 | 13,146 | 221 | 151 |
| e110214e | 9,470 | 12,568 | 243 | 161 |
| CUDA job 9536109 | 1,209 | 1,311 | 138 | 108 |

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

[Job 9534514](5524cce3-phases.csv) measured 12.76 ms for deduction and
9.10 ms for roles. [Job 9536031](09172b4b-phases.csv) repeated this on
09172b4b and added the selected action. Deduction took 10.62 ms and roles
6.77 ms. Preview took 12.64 ms. Conditioning took 5.66 ms within the
7.83 ms interpretation. Public response handling took 2.98 ms. Even
selecting active rows of a complete state took 1.04 ms in isolation.
This points to avoiding repeated computations and full state copies.
Removing one entire phase would still leave several others above budget.
