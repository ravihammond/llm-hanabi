# Five-player HSM time on Isambard

Aim for **200 µs of added time** per synchronized turn across 1,024
simultaneous games. The first milestone is below 1 ms. Each sample is a complete tracked production call minus
the corresponding plain call. There is no division by the number of games.

## Best verified fresh deals

Updated 19 December 2026. **JAX + Pallas is the optimization target.**
All 1,024 games finished in the leading Pallas run. It took 56 synchronized
turns and recorded 54,270 live moves. The target metric was **1.426 ms added**
on average over all 32 turns starting with 1,024 active games.
The complete run averaged 1.584 ms added per turn, with 1 turns below 1 ms.
The [Pallas scorecard](pallas.csv) ranks checked runs by fully active latency.
[Implementation and verification notes](pallas.md) cover CPU execution, GPU
work and ongoing experiments. Pure JAX and CUDA provide comparison data.

**Timing anomaly in job 9634654.** The first plain call took 29.127 ms.
The fully active added means for the three pairs were 0.878, 1.726 and
1.674 ms. All samples remain in the table. Use [job 9634769](portable/pallasl39heir.csv)
for the integrated reader implementation, with 1.669 ms over 48 fully active
turns and 1.664 ms across all 58. The projections below inherit the anomaly.

Each row uses a different reserved block of 1,024 games on one GH200.
The same frozen MaxEnt IPPO policy played both conditions within a job.
After compilation and a complete rehearsal, three pairs alternated which
condition ran first. The reference replay matched all recorded outputs
and all 67 public tracker fields at every turn, including inactive lanes.
Differences between jobs also reflect the deals and sampling keys.

| Implementation and turn data | Job | Plain ms | Tracked ms | Added ms | Fully active added ms | Peak added ms |
|---|---:|---:|---:|---:|---:|---:|
| [Pallas](portable/pallasl40nativeshared.csv) | 9634654 | 2.150 | 3.734 | 1.584 | **1.426** | 2.471 |
| [Pure JAX](portable/l40portcompletion.csv) | 9600000 | 1.908 | 14.666 | 12.758 | **13.215** | 14.522 |
| [CUDA](portable/l40nativefocus.csv) | 9598517 | 1.913 | 2.861 | 0.947 | **0.979** | 1.127 |

Every GPU run continues through the last game, including profiling and
diagnostics. The [completion audit](pallas-completion.csv) checks every
lane and records terminal counts per turn. The added mean uses the entire run. Fully active
turns start with all 1,024 games live. Peak is the largest per-turn mean
over the three pairs. The [comparison CSV](comparison.csv) gives the
starting seeds, 95th percentiles, trial ranges, checksums and totals
recomputed from the per-turn CSVs. Those CSVs round times to nanoseconds.

| Implementation | Turns | Fully active | Live moves | Plain total s | Tracked total s | Added total s | Added mean range across pairs, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pallas | 56 | 32 | 54,270 | 0.120385 | 0.209110 | 0.088725 | 1.290–1.772 |
| Pure JAX | 60 | 48 | 54,293 | 0.114504 | 0.879986 | 0.765482 | 12.692–12.814 |
| CUDA | 58 | 49 | 54,288 | 0.110982 | 0.165911 | 0.054930 | 0.927–0.966 |

Two historical measurements used the same fixed set of 58 turns.
[CUDA job 9550877](observerwords.csv) added 1.008 ms overall and 1.037 ms
fully active in a single pair. [Pallas job 9557337](observeproof45.csv)
added 2.212 ms overall and 2.282 ms fully active over three pairs. Their
tracker digests agree on all 58 turns. Historical CSVs marked JAX include
Pallas experiments. Current records distinguish all three backends explicitly.

The [historical results](portable/README.md) detail the changes, failed
experiments and event budgets. The [Pallas trace](portable/pallasl40nativeshared-events.csv)
counts each GPU event, including graph launches. Timings come from the unprofiled paired runs.
The [matched profiles](portable/README.md#measured-events-and-work-inside-jax-kernels)
include the exact shared JAX implementation and a fresh Pallas repeat.

## Historical workload

On 17–18 December 2026 each job ran on one NVIDIA GH200 with JAX 0.4.33.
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

## Repeated timing after a complete rehearsal

Starting with job 9544983, the repeated measurements below discarded one
full replay of the trained policy in each mode. This also warms branches
that the initialization policy missed. Three timed replays start again from
the same deals. The middle replay uses the reverse order, HSM first.
Each file contains the three samples for every turn and their mean in
seconds. Each sample represents a single synchronized call across the whole
batch. No elapsed time is divided by the number of games. Earlier single-run
measurements are retained as historical results and can include a slower
first trained turn.

| Revision and job | Plain total | Tracked total | Added total | Mean added | Added when all active |
| --- | ---: | ---: | ---: | ---: | ---: |
| [909c1852](909c1852-warm.csv), 9544983 | 0.1077 s | 0.5312 s | 0.4235 s | 7.30 ms | 7.49 ms |
| [ccbb441b](ccbb441b.csv), 9545040 | 0.1098 s | 0.5106 s | 0.4008 s | 6.91 ms | 7.05 ms |
| [e31a0e48](e31a0e48.csv), 9545301 | 0.1086 s | 0.4908 s | 0.3822 s | 6.59 ms | 6.72 ms |
| [d2104f52](d2104f52.csv), 9545329 | 0.1073 s | 0.4717 s | 0.3644 s | 6.28 ms | 6.42 ms |
| [Independent d2104f52 deals](d2104f52-holdout.csv), 9545455 | 0.1047 s | 0.4642 s | 0.3595 s | 6.42 ms | 6.53 ms |
| [Ordinary JAX experiment](plainbarrier.csv), 9545128 | 0.1092 s | 1.4181 s | 1.3089 s | 22.57 ms | 23.00 ms |
| [JAX Pallas response reuse](barrierless.csv), 9545130 | 0.1071 s | 0.4731 s | 0.3661 s | 6.31 ms | 6.45 ms |
| [JAX Pallas shared eligibility](readerplan.csv), 9545512 | 0.1091 s | 0.4550 s | 0.3458 s | 5.96 ms | 6.10 ms |
| [9996c933](9996c933.csv), 9545700 | 0.1070 s | 0.4596 s | 0.3526 s | 6.08 ms | 6.20 ms |
| [Independent 9996c933 deals](9996c933-holdout.csv), 9545664 | 0.1030 s | 0.4477 s | 0.3447 s | 6.16 ms | 6.25 ms |
| [773eb5b3](773eb5b3.csv), 9545754 | 0.1070 s | 0.4316 s | 0.3246 s | 5.60 ms | 5.71 ms |
| [Independent 773eb5b3 deals](773eb5b3-holdout.csv), 9545752 | 0.1076 s | 0.4350 s | 0.3274 s | 5.85 ms | 5.94 ms |
| [Ordinary JAX receiver masks](plainreceiver.csv), 9545847 | 0.1084 s | 1.3923 s | 1.2839 s | 22.14 ms | 22.55 ms |
| [JAX Pallas packed records](tightjump.csv), 9545554 | 0.1087 s | 0.4349 s | 0.3262 s | 5.62 ms | 5.74 ms |
| [Independent packed records](tightjump-holdout.csv), 9545827 | 0.1047 s | 0.4279 s | 0.3232 s | 5.77 ms | 5.86 ms |
| [JAX Pallas owner scheduling](slotagenda.csv), 9545693 | 0.1084 s | 0.4229 s | 0.3145 s | 5.42 ms | 5.53 ms |
| [Independent owner scheduling](slotagenda-holdout.csv), 9545946 | 0.1043 s | 0.4118 s | 0.3075 s | 5.49 ms | 5.58 ms |
| [JAX Pallas shared stage tests](readgate.csv), 9545850 | 0.1089 s | 0.4182 s | 0.3093 s | 5.33 ms | 5.44 ms |
| [Independent shared stage tests](readgate-holdout.csv), 9545947 | 0.1052 s | 0.4097 s | 0.3045 s | 5.44 ms | 5.53 ms |
| [JAX Pallas direct matching](directmatch.csv), 9545915 | 0.1090 s | 0.4115 s | 0.3026 s | 5.22 ms | 5.33 ms |
| [428a776d](428a776d.csv), 9546022 | 0.1068 s | 0.4093 s | 0.3025 s | 5.22 ms | 5.33 ms |
| [Independent 428a776d deals](428a776d-holdout.csv), 9546023 | 0.1023 s | 0.4007 s | 0.2984 s | 5.33 ms | 5.41 ms |
| [JAX Pallas actual responses](freshpass.csv), 9546011 | 0.1074 s | 0.3878 s | 0.2804 s | 4.83 ms | 4.96 ms |
| [Independent actual responses](freshpass-holdout.csv), 9546262 | 0.1036 s | 0.3776 s | 0.2740 s | 4.89 ms | 5.00 ms |
| [JAX Pallas grouped fields](blockcarry.csv), 9546127 | 0.1100 s | 0.3678 s | 0.2578 s | 4.44 ms | 4.55 ms |
| [CUDA grouped fields after rehearsal](steadypackcarry.csv), 9546329 | 0.1092 s | 0.2057 s | 0.0965 s | 1.66 ms | 1.71 ms |
| [CUDA vector transfers after rehearsal](steadyvectorcarry.csv), 9546328 | 0.1101 s | 0.2044 s | 0.0943 s | 1.63 ms | 1.68 ms |
| [b5a75a1c](b5a75a1c.csv), 9546382 | 0.1072 s | 0.3924 s | 0.2852 s | 4.92 ms | 5.05 ms |
| [Independent b5a75a1c deals](b5a75a1c-holdout.csv), 9546380 | 0.1038 s | 0.3858 s | 0.2819 s | 5.03 ms | 5.16 ms |
| [60df1031](60df1031.csv), 9546391 | 0.1086 s | 0.3692 s | 0.2607 s | 4.49 ms | 4.62 ms |
| [Independent 60df1031 deals](60df1031-holdout.csv), 9546765 | 0.1047 s | 0.3565 s | 0.2519 s | 4.50 ms | 4.60 ms |
| [JAX Pallas direct field transfers](realwide.csv), 9546297 | 0.1088 s | 0.3590 s | 0.2503 s | 4.31 ms | 4.44 ms |
| [Independent direct transfers](realwide-holdout.csv), 9546592 | 0.1072 s | 0.3521 s | 0.2449 s | 4.37 ms | 4.48 ms |
| [Ordinary JAX grouped fields](plainblocks.csv), 9546316 | 0.1095 s | 1.3487 s | 1.2392 s | 21.36 ms | 21.79 ms |
| [JAX Pallas shared proofs and short donor hands](compactproof.csv), 9546922 | 0.1070 s | 0.3407 s | 0.2337 s | 4.03 ms | 4.15 ms |
| [Independent shared proofs](compactproof-holdout.csv), 9547134 | 0.1060 s | 0.3356 s | 0.2296 s | 4.10 ms | 4.20 ms |
| [JAX Pallas compact Play votes](slimvotes.csv), 9547003 | 0.1083 s | 0.3373 s | 0.2290 s | 3.95 ms | 4.06 ms |
| [CUDA shared actor facts](steadyactorready.csv), 9546663 | 0.1102 s | 0.2028 s | 0.0926 s | 1.60 ms | 1.66 ms |
| [CUDA present roles](steadypresentroles.csv), 9546846 | 0.1061 s | 0.1956 s | 0.0895 s | 1.54 ms | 1.60 ms |
| [CUDA occupancy adjustment](steadywarpbudget.csv), 9547170 | 0.1086 s | 0.1912 s | 0.0826 s | 1.42 ms | 1.47 ms |
| [2a2f4bdc](2a2f4bdc.csv), 9547267 | 0.1078 s | 0.3439 s | 0.2361 s | 4.07 ms | 4.19 ms |
| [eb21a232](eb21a232.csv), 9547449 | 0.1081 s | 0.3342 s | 0.2261 s | 3.90 ms | 4.01 ms |
| [2c4c97b6](2c4c97b6.csv), 9547552 | 0.1064 s | 0.3179 s | 0.2115 s | 3.65 ms | 3.75 ms |
| [Independent 2c4c97b6 deals](2c4c97b6-holdout.csv), 9547551 | 0.1023 s | 0.3087 s | 0.2065 s | 3.69 ms | 3.77 ms |
| [f2dcda5b](f2dcda5b.csv), 9547710 | 0.1084 s | 0.3128 s | 0.2044 s | 3.52 ms | 3.62 ms |
| [Independent f2dcda5b deals](f2dcda5b-holdout.csv), 9547775 | 0.1020 s | 0.3007 s | 0.1987 s | 3.55 ms | 3.63 ms |
| [JAX Pallas grouped stages](groundslim.csv), 9547186 | 0.1097 s | 0.3327 s | 0.2230 s | 3.85 ms | 3.95 ms |
| [JAX Pallas grouped repairs](carryrows.csv), 9547387 | 0.1055 s | 0.3161 s | 0.2106 s | 3.63 ms | 3.73 ms |
| [JAX Pallas stage words](twoplan.csv), 9547413 | 0.1104 s | 0.3169 s | 0.2065 s | 3.56 ms | 3.66 ms |
| [JAX Pallas shorter rank walk](simplesaves.csv), 9547538 | 0.1071 s | 0.3100 s | 0.2029 s | 3.50 ms | 3.59 ms |
| [JAX Pallas touch and Save](alltouch.csv), 9547659 | 0.1086 s | 0.3091 s | 0.2005 s | 3.46 ms | 3.55 ms |
| [JAX Pallas changed clues](sparselabel.csv), 9547674 | 0.1055 s | 0.3038 s | 0.1983 s | 3.42 ms | 3.52 ms |
| [Ordinary JAX hand reuse](purehands.csv), 9547416 | 0.1069 s | 1.3607 s | 1.2538 s | 21.62 ms | 22.07 ms |
| [CUDA split records](steadysplitbank.csv), 9547423 | 0.1077 s | 0.1871 s | 0.0794 s | 1.37 ms | 1.41 ms |
| [CUDA prefix counts](steadyrankprefix.csv), 9547661 | 0.1076 s | 0.1843 s | 0.0767 s | 1.32 ms | 1.36 ms |
| [5f62d2b6](5f62d2b6.csv), 9548102 | 0.1091 s | 0.3059 s | 0.1968 s | 3.39 ms | 3.49 ms |
| [Independent 5f62d2b6 deals](5f62d2b6-holdout.csv), 9548104 | 0.1045 s | 0.2973 s | 0.1928 s | 3.44 ms | 3.53 ms |
| [83691dc3](83691dc3.csv), 9548442 | 0.1084 s | 0.2976 s | 0.1892 s | 3.26 ms | 3.36 ms |
| [Independent 83691dc3 deals](83691dc3-holdout.csv), 9548443 | 0.1056 s | 0.2908 s | 0.1852 s | 3.31 ms | 3.39 ms |
| [JAX Pallas retained proofs](sparseproof.csv), 9547807 | 0.1069 s | 0.3032 s | 0.1963 s | 3.39 ms | 3.49 ms |
| [JAX Pallas shorter windows](deltaslots.csv), 9548026 | 0.1088 s | 0.2995 s | 0.1907 s | 3.29 ms | 3.38 ms |
| [Independent shorter windows](deltaslots-holdout.csv), 9548139 | 0.1055 s | 0.2913 s | 0.1858 s | 3.32 ms | 3.40 ms |
| [JAX Pallas grouped fields](allfields.csv), 9548074 | 0.1077 s | 0.2947 s | 0.1870 s | 3.22 ms | 3.32 ms |
| [JAX Pallas deferred history](lazyhistory.csv), 9548059 | 0.1071 s | 0.2955 s | 0.1885 s | 3.25 ms | 3.34 ms |
| [JAX Pallas grouped owners](togetherrows.csv), 9548095 | 0.1080 s | 0.2930 s | 0.1850 s | 3.19 ms | 3.29 ms |
| [JAX Pallas compact fields](compactfields.csv), 9548238 | 0.1063 s | 0.2908 s | 0.1845 s | 3.18 ms | 3.27 ms |
| [JAX Pallas direct readers](allreaders.csv), 9548234 | 0.1071 s | 0.2895 s | 0.1824 s | 3.14 ms | 3.24 ms |
| [Independent direct readers](allreaders-holdout.csv), 9548787 | 0.1039 s | 0.2812 s | 0.1773 s | 3.17 ms | 3.25 ms |
| [Ordinary JAX earlier slots](plaintriangle.csv), 9548188 | 0.1089 s | 1.3291 s | 1.2203 s | 21.04 ms | 21.45 ms |
| [CUDA compact history](steadydecodeledger.csv), 9548112 | 0.1083 s | 0.1807 s | 0.0724 s | 1.25 ms | 1.28 ms |
| [CUDA vote counts](steadycountballots.csv), 9548451 | 0.1048 s | 0.1780 s | 0.0731 s | 1.26 ms | 1.30 ms |
| [CUDA compact hands](steadycompacthands.csv), 9548779 | 0.1077 s | 0.1776 s | 0.0699 s | 1.21 ms | 1.24 ms |
| [CUDA restored compact hands](rehearsecompacthands.csv), 9548908 | 0.1101 s | 0.1812 s | 0.0711 s | 1.23 ms | 1.26 ms |
| [JAX Pallas shared permissions](selfgrants.csv), 9548594 | 0.1072 s | 0.2877 s | 0.1805 s | 3.11 ms | 3.21 ms |
| [Independent shared permissions](selfgrants-holdout.csv), 9548870 | 0.1052 s | 0.2823 s | 0.1771 s | 3.16 ms | 3.24 ms |
| [JAX Pallas clue qualification](readerqual.csv), 9548792 | 0.1098 s | 0.2858 s | 0.1759 s | 3.03 ms | 3.13 ms |
| [JAX Pallas combined permissions](grantreaders.csv), 9548878 | 0.1089 s | 0.2847 s | 0.1758 s | 3.03 ms | 3.12 ms |
| [JAX Pallas discard assignments](assignclues.csv), 9548906 | 0.1059 s | 0.2758 s | 0.1699 s | 2.93 ms | 3.01 ms |
| [e414d3d4](e414d3d4.csv), 9548993 | 0.1083 s | 0.2827 s | 0.1744 s | 3.01 ms | 3.10 ms |
| [Independent e414d3d4 deals](e414d3d4-holdout.csv), 9548994 | 0.1056 s | 0.2756 s | 0.1700 s | 3.04 ms | 3.11 ms |
| [11c4e656](11c4e656.csv), 9549631 | 0.1084 s | 0.2726 s | 0.1642 s | 2.83 ms | 2.92 ms |
| [Independent 11c4e656 deals](11c4e656-holdout.csv), 9549630 | 0.1039 s | 0.2652 s | 0.1613 s | 2.88 ms | 2.95 ms |
| [Independent discard assignments](assignclues-holdout.csv), 9549210 | 0.1044 s | 0.2725 s | 0.1681 s | 3.00 ms | 3.07 ms |
| [JAX Pallas prefix and commit](prefixcommit.csv), 9549113 | 0.1090 s | 0.2769 s | 0.1678 s | 2.89 ms | 2.98 ms |
| [JAX Pallas hand evidence](linehands.csv), 9549186 | 0.1070 s | 0.2698 s | 0.1628 s | 2.81 ms | 2.89 ms |
| [JAX Pallas parallel assignments](linequeue.csv), 9549214 | 0.1097 s | 0.2746 s | 0.1649 s | 2.84 ms | 2.93 ms |
| [JAX Pallas shared proofs](sharedsides.csv), 9549259 | 0.1067 s | 0.2682 s | 0.1615 s | 2.78 ms | 2.87 ms |
| [Independent shared proofs](sharedsides-holdout.csv), 9549666 | 0.1049 s | 0.2607 s | 0.1558 s | 2.78 ms | 2.85 ms |
| [JAX Pallas owner permissions](rolequeue.csv), 9549414 | 0.1082 s | 0.2671 s | 0.1589 s | 2.74 ms | 2.82 ms |
| [Independent owner permissions](rolequeue-holdout.csv), 9549760 | 0.1046 s | 0.2631 s | 0.1585 s | 2.83 ms | 2.90 ms |
| [JAX Pallas shared touch facts](touchlines.csv), 9549342 | 0.1072 s | 0.2680 s | 0.1607 s | 2.77 ms | 2.86 ms |
| [CUDA proof handoff](steadyproofrelay.csv), 9549454 | 0.1087 s | 0.1762 s | 0.0676 s | 1.17 ms | 1.19 ms |
| [CUDA paired decisions](steadynativepairs.csv), 9549596 | 0.1105 s | 0.1734 s | 0.0629 s | 1.08 ms | 1.11 ms |
| [CUDA restored paired decisions](rehearsenativepairs.csv), 9549761 | 0.1113 s | 0.1751 s | 0.0637 s | 1.10 ms | 1.12 ms |
| [CUDA merged publication](steadydelivery.csv), 9549892 | 0.1080 s | 0.1734 s | 0.0653 s | 1.13 ms | 1.17 ms |
| [JAX Pallas combined actor and proofs](sideactor.csv), 9549689 | 0.1068 s | 0.2654 s | 0.1586 s | 2.73 ms | 2.82 ms |
| [JAX Pallas combined actor and owner](roleactors.csv), 9549759 | 0.1066 s | 0.2621 s | 0.1555 s | 2.68 ms | 2.76 ms |
| [JAX Pallas direct actor evidence](directwitness.csv), 9549743 | 0.1075 s | 0.2629 s | 0.1554 s | 2.68 ms | 2.76 ms |
| [882736bc](882736bc.csv), 9549883 | 0.1064 s | 0.2675 s | 0.1611 s | 2.78 ms | 2.86 ms |
| [Independent 882736bc deals](882736bc-holdout.csv), 9549882 | 0.1033 s | 0.2654 s | 0.1621 s | 2.89 ms | 2.97 ms |
| [Repeat of independent 882736bc deals](882736bc-repeat.csv), 9550240 | 0.1046 s | 0.2633 s | 0.1587 s | 2.83 ms | 2.90 ms |
| [dd6f2506](dd6f2506.csv), 9550292 | 0.1069 s | 0.2621 s | 0.1552 s | 2.68 ms | 2.76 ms |
| [Independent dd6f2506 deals](dd6f2506-holdout.csv), 9550291 | 0.1040 s | 0.2583 s | 0.1542 s | 2.75 ms | 2.82 ms |
| [Independent direct actor evidence](directwitness-holdout.csv), 9549944 | 0.1044 s | 0.2583 s | 0.1539 s | 2.75 ms | 2.81 ms |
| [JAX Pallas direct hand inputs](roledual.csv), 9549948 | 0.1076 s | 0.2616 s | 0.1540 s | 2.65 ms | 2.73 ms |
| [Independent direct hand inputs](roledual-holdout.csv), 9550304 | 0.1033 s | 0.2543 s | 0.1510 s | 2.70 ms | 2.76 ms |
| [JAX Pallas early transfer exit](pathloop.csv), 9550184 | 0.1076 s | 0.2606 s | 0.1530 s | 2.64 ms | 2.71 ms |
| [Independent early transfer exit](pathloop-holdout.csv), 9550345 | 0.1039 s | 0.2522 s | 0.1483 s | 2.65 ms | 2.72 ms |
| [JAX Pallas accepted clues only](lineaxis.csv), 9550305 | 0.1071 s | 0.2582 s | 0.1511 s | 2.61 ms | 2.68 ms |
| [JAX Pallas flexible copy test](linesupply.csv), 9550327 | 0.1075 s | 0.2557 s | 0.1482 s | 2.55 ms | 2.63 ms |
| [JAX Pallas hand transfers and accepted clues](linepath36.csv), 9550340 | 0.1096 s | 0.2575 s | 0.1479 s | 2.55 ms | 2.63 ms |
| [JAX Pallas promised identities](usefulbits.csv), 9550344 | 0.1081 s | 0.2541 s | 0.1460 s | 2.52 ms | 2.60 ms |
| [JAX Pallas combined copy test](usefulflow36.csv), 9550350 | 0.1105 s | 0.2580 s | 0.1475 s | 2.54 ms | 2.62 ms |
| [JAX Pallas fused stage writes](jointstages.csv), 9550295 | 0.1077 s | 0.2662 s | 0.1585 s | 2.73 ms | 2.81 ms |
| [CUDA shared role flags](steadycallers.csv), 9550102 | 0.1073 s | 0.1726 s | 0.0653 s | 1.13 ms | 1.16 ms |
| [CUDA selective window clearing](steadywindowclear.csv), 9550559 | 0.1085 s | 0.1716 s | 0.0631 s | 1.09 ms | 1.12 ms |
| [82834322](82834322.csv), 9550525 | 0.1072 s | 0.2582 s | 0.1510 s | 2.60 ms | 2.69 ms |
| [a19a9a39](a19a9a39.csv), 9550457 | 0.1089 s | 0.2621 s | 0.1532 s | 2.64 ms | 2.72 ms |
| [Independent a19a9a39 deals](a19a9a39-holdout.csv), 9550456 | 0.1048 s | 0.2540 s | 0.1492 s | 2.66 ms | 2.73 ms |
| [Independent 82834322 deals](82834322-holdout.csv), 9550527 | 0.1043 s | 0.2528 s | 0.1485 s | 2.65 ms | 2.72 ms |
| [ba08ee5a](ba08ee5a.csv), 9550719 | 0.1064 s | 0.2575 s | 0.1511 s | 2.61 ms | 2.69 ms |
| [Independent ba08ee5a deals](ba08ee5a-holdout.csv), 9550722 | 0.1025 s | 0.2479 s | 0.1454 s | 2.60 ms | 2.66 ms |
| [JAX Pallas matching by slot](slotlabels40.csv), 9550782 | 0.1065 s | 0.2570 s | 0.1505 s | 2.60 ms | 2.68 ms |
| [Independent matching by slot](slotlabels40-holdout.csv), 9550783 | 0.1056 s | 0.2530 s | 0.1473 s | 2.63 ms | 2.71 ms |
| [dc1249f6](dc1249f6.csv), 9550810 | 0.1040 s | 0.2506 s | 0.1466 s | 2.53 ms | 2.60 ms |
| [Independent dc1249f6 deals](dc1249f6-holdout.csv), 9550806 | 0.1034 s | 0.2464 s | 0.1430 s | 2.55 ms | 2.62 ms |
| [Independent promised identities](usefulbits-holdout.csv), 9550565 | 0.1023 s | 0.2468 s | 0.1445 s | 2.58 ms | 2.65 ms |
| [Ordinary JAX transfer schedule](plainreach36.csv), 9550449 | 0.1100 s | 1.3403 s | 1.2304 s | 21.21 ms | 21.63 ms |
| [JAX Pallas direct transfer words](cardreach36.csv), 9550443 | 0.1059 s | 0.2552 s | 0.1493 s | 2.57 ms | 2.65 ms |
| [JAX Pallas inactive rows](livecarry36.csv), 9550562 | 0.1071 s | 0.2501 s | 0.1430 s | 2.47 ms | 2.53 ms |
| [Independent inactive rows](livecarry36-holdout.csv), 9550801 | 0.1044 s | 0.2444 s | 0.1400 s | 2.50 ms | 2.56 ms |
| [JAX Pallas striped rows](stripe36.csv), 9550563 | 0.1070 s | 0.2508 s | 0.1439 s | 2.48 ms | 2.55 ms |
| [JAX Pallas shared limits and inactive rows](carryreach40.csv), 9550802 | 0.1091 s | 0.2506 s | 0.1416 s | 2.44 ms | 2.51 ms |
| [JAX Pallas delayed observer expansion](leanpass43.csv), 9550835 | 0.1065 s | 0.2481 s | 0.1416 s | 2.44 ms | 2.51 ms |
| [CUDA restored selective clearing](rehearsewindowclear.csv), 9550659 | 0.1067 s | 0.1698 s | 0.0631 s | 1.09 ms | 1.12 ms |
| [CUDA observer permissions](steadyobserverwords.csv), 9550925 | 0.1092 s | 0.1739 s | 0.0646 s | 1.11 ms | 1.15 ms |
| [JAX Pallas active clue hands](cleanhands43.csv), 9550914 | 0.1088 s | 0.2469 s | 0.1382 s | 2.38 ms | 2.46 ms |
| [dc106dfe](dc106dfe.csv), 9551496 | 0.1073 s | 0.2504 s | 0.1431 s | 2.47 ms | 2.54 ms |
| [Independent dc106dfe deals](dc106dfe-holdout.csv), 9551852 | 0.1017 s | 0.2406 s | 0.1390 s | 2.48 ms | 2.54 ms |
| [Independent active clue hands](cleanhands43-holdout.csv), 9551276 | 0.1036 s | 0.2389 s | 0.1352 s | 2.42 ms | 2.48 ms |
| [JAX Pallas active questions](livequestions43.csv), 9551032 | 0.1062 s | 0.2425 s | 0.1364 s | 2.35 ms | 2.43 ms |
| [Independent active questions](livequestions43-holdout.csv), 9551605 | 0.1032 s | 0.2387 s | 0.1355 s | 2.42 ms | 2.48 ms |
| [JAX Pallas combined supplier permissions](allvotes43.csv), 9551604 | 0.1058 s | 0.2409 s | 0.1351 s | 2.33 ms | 2.40 ms |
| [JAX Pallas shared Prompt evidence](allwaiting43.csv), 9551606 | 0.1058 s | 0.2401 s | 0.1343 s | 2.31 ms | 2.38 ms |
| [JAX Pallas combined clue hands](mergedhands.csv), 9551614 | 0.1100 s | 0.2451 s | 0.1351 s | 2.33 ms | 2.40 ms |
| [JAX Pallas receiver hands](receiverhands.csv), 9551610 | 0.1064 s | 0.2419 s | 0.1355 s | 2.34 ms | 2.41 ms |
| [JAX Pallas on-demand proof checks](steadyproof.csv), 9551920 | 0.1072 s | 0.2427 s | 0.1355 s | 2.34 ms | 2.41 ms |
| [JAX Pallas masked votes](maskvote43.csv), 9551278 | 0.1067 s | 0.2429 s | 0.1362 s | 2.35 ms | 2.42 ms |
| [CUDA shared questions](steadysharedquestions.csv), 9551323 | 0.1068 s | 0.1734 s | 0.0666 s | 1.15 ms | 1.18 ms |
| [CUDA restored shared questions](rehearsesharedquestions.csv), 9551564 | 0.1081 s | 0.1750 s | 0.0669 s | 1.15 ms | 1.19 ms |
| [CUDA bounded joins](steadysizedjoins.csv), 9552081 | 0.1103 s | 0.1720 s | 0.0617 s | 1.06 ms | 1.10 ms |
| [CUDA restored bounded joins](rehearsesizedjoins.csv), 9552209 | 0.1089 s | 0.1713 s | 0.0624 s | 1.08 ms | 1.11 ms |

At dc106dfe the prefix check uses the positions of active suppliers and
keeps the original card IDs for publication. All 21 approved replays
passed. The two GPU runs matched every reference state and verdict.

Job 9551606 combined active questions, supplier votes, Prompt evidence
and matching changes in an experimental JAX build. Its 58 complete calls
averaged 1.825 ms plain and 4.140 ms tracked. All 49 turns with 1,024 live
players acting across the games exceeded the 1 ms budget for added time.
The worst three-run mean addition was 2.642 ms. Matching the replay
fingerprints here covers the sampled games only.

The separate CUDA experiment in job 9552081 averaged 1.064 ms extra. A
clean replay from the archived source averaged 1.076 ms. The archive has
SHA-256 `ca411368e8d135ba35a75b729eba7a002aa22a3edf7fe4a4bbae57207189385a`.
Both timings include synchronization and both exceed the target.

At dc1249f6 the GPU uses the four or eight occupied positions to propagate
matching support. Each game that finished early keeps its old state. The GPU
writes back those inactive rows only. The two changes together averaged
2.528 ms on the original deals and 2.553 ms on the independent deals.
Matching by slot alone showed mixed results across the two cohorts.
The production revision passed all 21 approved replays.

Job 9550914 combines experimental direct hand reads with a check that a
clue actually needs supplier and route work. It matched the original
54,313 live decisions and all 58 full tracker snapshots. The synchronized
turn cost averaged 1.875 ms plain and 4.258 ms tracked. Restricting the
estimate to full-width live play gives 2.456 ms added per turn, about
314 ms per 128-step rollout or 6.66 hours across 9,765,504 calls. The
estimate excludes training updates, evaluation and checkpointing.

The 882736bc layout stores ten sets of permissions in two words by using
the five identities that a clue can name. Its independent runs averaged
2.894 and 2.834 ms. In dd6f2506 one program now handles both hand checks
for each proposed discard clue. Its measured addition was 2.677 ms on
the original deals and 2.754 ms on the independent deals. Both commits
matched all public state fingerprints and all 21 approved game replays.

The promised identities trial used a membership bit whenever the only
question was whether a copy had already been promised. The full batch
took 0.1081 s plain and 0.2541 s with HSM. The 2.517 ms difference per
turn was 2.599 ms over the turns with all games live. That live rate
would add 0.333 s per 128-step rollout and roughly 7.05 hours for
9,765,504 synchronized turns. Adding the flexible copy check to this
configuration cost another 0.027 ms per turn on these deals.

Commit 11c4e656 assigns discard questions and repairs only the affected
observations. Its two deal sets averaged 2.831 and 2.880 ms added. Direct
reads of the actor's evidence in job 9549743 reduced this to 2.679 ms,
including the padded turns. While all games were live the mean was 2.760 ms.
At that rate 128 turns add 0.353 seconds. That is about 7.49 GPU hours
of extra gameplay for 9,765,504 synchronized calls. This projection excludes
the optimizer, resets between deals and evaluation.

The CUDA side experiment took 1.084 ms extra across three measured games
per environment. Restoring the archived source in a clean run gave 1.099 ms.
The archive for job 9549596 has SHA-256
`5ae66385acd650b8c507d4aa15c121ec4974d2ba357cdccaec56d17e0340124a`.
Both experiments matched the original decisions and public state on every
turn. Neither timing counts as a JAX result.

In 83691dc3 the tracker reads the short hand and clue fields together.
Its two deal sets averaged 3.262 and 3.307 ms added. In job 9548906 each
game reports the number of outstanding legal clue questions. A parallel
prefix sum gives each game its own range for the existing discard rule.
This saves the large intermediate ranking table and retains every question
that could still change a verdict. The average was 1.826 ms for the plain
turn and 4.755 ms with HSM. The extra 2.929 ms includes the tail of the
first deals. While all games were live it was 3.013 ms.

The separate CUDA compact hands archive from 9548779 has SHA-256
`2de1de924d6eec3355fd7fe03bce3ed8aae79321e1e4f1fa82b417c06f08bc06`.
Restoring the archive and replaying the games in 9548908 gave 1.226 ms
added. These timings include the same policy, physical step and final
mask as the JAX trials.

The JAX trials labelled by method are experimental combinations. The
shared proof trial included the acting-hand reuse and fused matching in
2a2f4bdc plus changes to how Play and Save stages are scheduled. It ran
one shared matching per required hand and kept only the four donor cards
needed by subsequent observers. Job 9547003 reused spare bits in each
ledger word to distinguish pending Play stages from historical roles.
The average plain and tracked times were 1.867 and 5.815 ms.

At f2dcda5b a turn averaged 1.868 ms plain and 5.392 ms tracked.
The approved replays passed for that revision. Both trained deal sets
also matched every public state digest at every turn. The shorter rank
walk stops at the actual prerequisite count. A blind proposal requires
exactly one remaining unsupported stage. Four positions and the response
flags share a word, so each reader can fetch just its original attempt.

The changed-clue experiment (9547674) reused indexed evidence and
recomputed groups with changed records. It averaged 1.818 ms plain and
5.238 ms tracked. This was a separate experiment from the fused touch
and Save jobs. A fresh replay of the CUDA prefix experiment (9547733)
added 1.322 ms. Both experiments still exceed the target.

A [separate trial](tworeaders.csv) had an isolated 596 ms tracked
call on turn 15 of its third replay. The first replay alone added
4.34 ms per turn. The mean including that spike was 7.78 ms. All three
samples are included so scheduling outliers remain visible.

The compact ledger at 428a776d uses a single word for each original
prerequisite and its response flags. A second word holds all five stable
candidate IDs. A standard five-player deal has at most 40 clues. Before
the last draw the original eight tokens and 29 earlier draws allow 37.
If the last five turns contain d plays or discards, at most 5 − d clues
fit after that draw. Token supply also caps the total at 38 + d. The two
limits intersect at 40. Public snapshots retain the 64-slot layout.

Job 9546011 reuses committed hands and recalculates deductions and
permissions together where a response actually changed a hand. Its mean
plain turn took 1.852 ms, compared with 6.686 ms tracked. The experimental
full-width difference of 4.963 ms still exceeds the target.

At d2104f52 the primary means were 1.850 ms plain and 8.133 ms with
tracking. The largest paired increase averaged over the three replays
was 7.798 ms. The [ccbb441b](ccbb441b-holdout.csv) and
[e31a0e48](e31a0e48-holdout.csv) independent replays averaged 6.97 and
6.63 ms extra. The [response reuse trial](barrierless-holdout.csv) added
6.63 ms on those deals. Public output checks passed for both sets of
deals, including inactive slots in all 67 tracker fields.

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
| [Count and geometry reuse](68cc97e2.csv) 68cc97e2, 9536611 | 0.1097 s | 2.2044 s | 2.0947 s | 36.12 ms | 37.57 ms |
| [Overlapping deductions](91aa8755.csv) 91aa8755, 9536578 | 0.1103 s | 2.1158 s | 2.0055 s | 34.58 ms | 35.91 ms |
| [Training evidence reuse](724f38fd.csv) 724f38fd, 9536788 | 0.1106 s | 1.9262 s | 1.8156 s | 31.30 ms | 32.79 ms |
| [Parallel owner proofs](ownerwave.csv) cd925554, 9537146 | 0.1103 s | 1.7351 s | 1.6248 s | 28.01 ms | 29.08 ms |
| [Experimental JAX response reuse](wholeturn.csv) 9537184 | 0.1102 s | 1.6735 s | 1.5633 s | 26.95 ms | 27.53 ms |
| [Response reuse](c4914e4f.csv) c4914e4f, 9537883 | 0.1106 s | 1.6856 s | 1.5750 s | 27.15 ms | 27.74 ms |
| [Identity words](8012a1cd-events.csv) 8012a1cd, 9538132 | 0.1127 s | 1.6114 s | 1.4987 s | 25.84 ms | 26.35 ms |
| [Lane membership](ebcce70e.csv) ebcce70e, 9538914 | 0.1100 s | 1.5076 s | 1.3976 s | 24.10 ms | 24.53 ms |
| [Experimental JAX shared ledger](aliasturn.csv) 9539151 | 0.1118 s | 1.4781 s | 1.3663 s | 23.56 ms | 24.12 ms |
| [JAX Pallas supplier and touch proofs](fastwaves.csv) 9538447 | 0.1119 s | 1.2383 s | 1.1264 s | 19.42 ms | 20.02 ms |
| [JAX Pallas ordered clues](chronochoice.csv) 9538467 | 0.1119 s | 1.1852 s | 1.0734 s | 18.51 ms | 18.98 ms |
| [JAX Pallas supplier votes](foldsupplier.csv) 9539300 | 0.1106 s | 0.7690 s | 0.6584 s | 11.35 ms | 11.62 ms |
| [JAX Pallas response attribution](foldprofile-events.csv) 9539823 | 0.1094 s | 0.7572 s | 0.6478 s | 11.17 ms | 11.45 ms |
| [JAX Pallas direct publication](folddirect.csv) 9539819 | 0.1096 s | 0.7527 s | 0.6432 s | 11.09 ms | 11.36 ms |
| [Shared ledger](c56e7945.csv) c56e7945, 9543570 | 0.1123 s | 0.7621 s | 0.6498 s | 11.20 ms | 11.47 ms |
| [Live response votes](74fb3a5c.csv) 74fb3a5c, 9544225 | 0.1111 s | 0.6515 s | 0.5404 s | 9.32 ms | 9.57 ms |
| [Shared indexing and duplicate proofs](82fa1df1.csv) 82fa1df1, 9544468 | 0.1108 s | 0.5665 s | 0.4556 s | 7.86 ms | 8.09 ms |
| [Settled hands](909c1852.csv) 909c1852, 9544585 | 0.1092 s | 0.5471 s | 0.4379 s | 7.55 ms | 7.76 ms |
| [Experimental JAX Pallas bounded propagation](countproof.csv) 9544357 | 0.1089 s | 0.5475 s | 0.4386 s | 7.56 ms | 7.79 ms |
| [Repeat with separate profiling](proofprofile-events.csv) 9544479 | 0.1088 s | 0.5436 s | 0.4348 s | 7.50 ms | 7.73 ms |
| [Experimental JAX Pallas supplier eligibility](countagenda.csv) 9544584 | 0.1113 s | 0.5344 s | 0.4231 s | 7.30 ms | 7.51 ms |
| [Experimental JAX with CUDA copy counting](copycuda.csv) 9536109 | 0.1127 s | 0.6181 s | 0.5054 s | 8.71 ms | 9.01 ms |
| [Experimental CUDA matching and finalization](bothfinish.csv) 9536911 | 0.1108 s | 0.4737 s | 0.3630 s | 6.26 ms | 6.49 ms |
| [Experimental CUDA connections](routecuda.csv) 9537681 | 0.1100 s | 0.4554 s | 0.3454 s | 5.96 ms | 6.14 ms |
| [Experimental CUDA shared preparation](publishcuda-events.csv) 9538580 | 0.1104 s | 0.4109 s | 0.3005 s | 5.18 ms | 5.35 ms |
| [Experimental CUDA supplier votes](votescuda-events.csv) 9543150 | 0.1130 s | 0.3797 s | 0.2667 s | 4.60 ms | 4.73 ms |
| [Experimental CUDA occupied clues](activecuda-events.csv) 9543306 | 0.1112 s | 0.3250 s | 0.2139 s | 3.69 ms | 3.86 ms |
| [Experimental CUDA overlapping owner passes](pipeblockcuda-events.csv) 9544355 | 0.1110 s | 0.2827 s | 0.1716 s | 2.96 ms | 3.08 ms |
| [Experimental CUDA card votes](votesweepcuda-events.csv) 9544577 | 0.1113 s | 0.2720 s | 0.1607 s | 2.77 ms | 2.89 ms |
| [CUDA copy limits](supplycuda-events.csv) 9545147 | 0.1103 s | 0.2517 s | 0.1413 s | 2.44 ms | 2.55 ms |
| [CUDA split projection](splitcommit-events.csv) 9545483 | 0.1129 s | 0.2413 s | 0.1285 s | 2.21 ms | 2.30 ms |
| [CUDA hand publication](directhands-events.csv) 9545528 | 0.1111 s | 0.2390 s | 0.1279 s | 2.21 ms | 2.28 ms |
| [CUDA unchanged rows](pairedrows-events.csv), 9545735 | 0.1103 s | 0.2276 s | 0.1173 s | 2.02 ms | 2.09 ms |
| [CUDA settled hands](fixedhands-events.csv), 9545910 | 0.1106 s | 0.2214 s | 0.1107 s | 1.91 ms | 1.96 ms |
| [CUDA settled hands repeat](fixedhands-repeat.csv), 9545968 | 0.1121 s | 0.2234 s | 0.1113 s | 1.92 ms | 1.98 ms |
| [CUDA settled hands independent](fixedhands-holdout.csv), 9545967 | 0.1091 s | 0.2152 s | 0.1061 s | 1.89 ms | 1.93 ms |
| [CUDA grouped fields](packcarry-events.csv), 9546032 | 0.1308 s | 0.2280 s | 0.0972 s | 1.68 ms | 1.73 ms |
| [CUDA grouped fields repeat](packcarry-repeat.csv), 9546104 | 0.1101 s | 0.2068 s | 0.0967 s | 1.67 ms | 1.72 ms |
| [CUDA grouped fields independent](packcarry-holdout.csv), 9546097 | 0.1069 s | 0.2014 s | 0.0944 s | 1.69 ms | 1.72 ms |

Revision labels identify the corresponding GPU algorithms. Measurements were
made from SHA-256 checked overlays on 0a942757 before commits. The later
cleanup preserves the GPU calculations. For example, the production CPU
code at 91aa8755 uses a bounded workspace for small owner queues. Repeated
times vary. Job 9536443 measured 40.12 ms on the same code as job 9536611,
with a 2.28 ms plain mean compared to 1.89 ms on the repeat.

The CUDA experiment replaces several operations with custom GPU kernels,
including duplicate evidence shared across all four cards. Its timing covers
the whole production turn. The experimental kernels are saved separately
from the training code. The production JAX path uses parallel owner proofs.
Job 9536109 matched the 58 GPU snapshots. The protected replay suite ran on
the production JAX implementation. The experimental archive SHA-256 is
`a4e1c5002d0cc15f0c5f8d652c838d1c37c076d699506cc90f110d6010fca570`.
Job 9536911 fused the physical match with the final hand calculation. Its
archive SHA-256 is
`1181ed3ff29bf099721228f39910d8baa3877d8504c9590fe4c45aed06fde90e`.
Job 9537681 kept five candidate readings together through qualification.
Its archive SHA-256 is
`9083c46e21721edf410c9622bc8445fb9bc8ea38f94e3fadc2cbf0f479f039d2`.

Job 9538467 uses JAX Pallas with the Triton backend. Each reader keeps
up to eight adjustable card domains and their evidence through the ordered
clues. The other games and readers run concurrently. Job 9538580 uses
separate CUDA source. Both carried a compact training history and expanded
the public fields for comparison. Each archive is stored under
`runs/hsm-5p-optimization-20261217/` in the measurement workspace.
The archive names use the pattern `isambard-hsm-<run>-<job>.tar.gz`.

| Run | Archive SHA-256 |
| --- | --- |
| chronochoice | `0394683450d2079460fe24cc13b5d08b8bf231def250e9a931ee8188aafec59b` |
| publishcuda | `03d80a90ed6aa20df1737b63f5bfbd0a2c8c16067c531e9be3f8878b9af83a0b` |
| foldprofile | `bbac0120a0a2a60cdce9c9da7e2a82b3b6f71df9da1c311d45716e145ffdfbf4` |
| folddirect | `79970918ef7881e7404c3dfadda12c6d715778768b7e458e8388279e35ed6fe2` |
| votescuda | `225362f774d3f6832b4973fce3d75dafbd7abf226175d5b29c529451c3016e90` |
| activecuda | `38e63e8b6b02c6826e2c88b8b7633d673395c054e489925cba0bdc214adde12f` |
| countproof | `2863742bb1758e453053160b0b3e5c96f7de4ac546e9f770c233207c8c438541` |
| proofprofile | `fefef19d134fa127723ea32be02d182ef7b9c5a4664cffe6d5bcd2f88d9541a5` |
| countagenda | `56976ca0f2654f41125ffad2a79b49d0488e9a64a7652128269be675f0d4bb10` |
| votesweepcuda | `71cf25004a8465c4da570f68d0e6a08d2be09d8298cf8e481a54d1f9686bad0a` |
| splitcommit | `2a073d42fef3834340c86e8ea6e3b9e3c9379068d4e82fbd2114d78e5f9bbf7b` |
| directhands | `e4986f8f04c2017fa036dd1eb6a2e9a376ce470c5d4b6ad0033872d77834faad` |
| fixedhands | `f050c3bfb51a42d73dc1d5c600994234995e5cec8e47da5b668480528c8e40c5` |
| packcarry | `9134fe9b965e8f91ebdb2470119a02dd1e638fe5f5fccf92a1ac50d62f7e5b0b` |
| vectorcarry | `245de92fada16d0ae11b823e0b772b04e6b8faa8c7b53c6c7ac840ae4ae82e3a` |

The [JAX](trials-jax.csv) and [CUDA](trials-native.csv) tables include slower trials. Each row reports
one job, using the first recorded trial for repeated jobs. `mean_ms` covers all paired turns and `full_ms` covers turns with
all 1,024 games active. A positive `difference_ms` means the job took longer
than its named comparator. Comparators may include several changes together.
The source identifier hashes the sorted overlay filenames, each followed by
a zero byte and the file contents. `native` identifies overlays containing
CUDA source. The JAX group includes Pallas experiments. `exact` means all
public state hashes matched the reference for the corresponding deals.
`mismatch` disqualifies a job from speed comparisons. Several variants
that kept only the earliest touch matched every action but changed public
tracker bytes starting on turn 3. `no digest` marks early timing trials
without that check. Rows starting with
`hold` use the independent deals. The table excludes compilation failures.
The `actorstripe` row is a forced-path correctness check and is excluded
from speed comparisons.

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
The same holdout also matched the [later JAX version](724f38fd-holdout.csv)
in job 9536907 and the [experimental CUDA version](bothfinish-holdout.csv)
in job 9537017. These added 31.73 and 6.32 ms per turn respectively.
Job 9537497 checked [parallel owner proofs](cd925554-holdout.csv) and
averaged 29.20 ms. Job 9537716 checked [CUDA connections](routecuda-holdout.csv)
and averaged 6.14 ms. Both matched every decision and state hash.

Independent deals added [28.29 ms with response reuse](c4914e4f-holdout.csv),
[26.06 ms with identity words](8012a1cd-holdout.csv) and
[5.15 ms with CUDA shared preparation](publishcuda-holdout.csv).
All three matched every decision and state hash. Jobs 9537679 and 9537895
tested identity words on the same first deals at 25.34 and 25.57 ms.

The same 56 independent turns matched for [lane membership](ebcce70e-holdout.csv)
at 24.19 ms and [shared JAX history](aliasturn-holdout.csv) at 23.68 ms.
The JAX Pallas runs reduced this to [18.54 ms](chronochoice-holdout.csv),
[11.68 ms](foldsupplier-holdout.csv) and [11.23 ms](folddirect-holdout.csv).
The [CUDA run](activecuda-holdout.csv) added 3.68 ms.

The production changes matched all 56 independent turns with
[11.19 ms](c56e7945-holdout.csv), [9.31 ms](74fb3a5c-holdout.csv)
and [7.94 ms](82fa1df1-holdout.csv) added per turn. The
[bounded propagation trial](countproof-holdout.csv) added 7.62 ms and
[CUDA card votes](votesweepcuda-holdout.csv) added 2.83 ms. Replaying
the CUDA archive in job 9544688 gave 2.83 ms on the original deals.

The [909c1852 independent run](909c1852-holdout.csv) added 7.59 ms.
The [CUDA hand publication holdout](directhands-holdout.csv) added
2.29 ms. CUDA job 9545576 repeated the original deals at 2.20 ms.

Two timing anomalies deserve attention. [CUDA job 9544630](warpsweepcuda-holdout.csv)
had several slow plain calls, including a 5.92 ms plain turn 33, which makes
its 2.22 ms difference misleading. [Job 9544575](xlagraph.csv) enabled extra
XLA command buffers. Its worst added turn took 48.61 ms despite warm-up.
Neither measurement is used for a speed claim.

JAX training at 8012a1cd carries 27.28 MiB of private evidence per 1,024
games. This includes the original 4.45 MiB plus response information.
The GPU calculates up to 96 alternate responses alongside real decisions.
If these guesses are insufficient or disagree with the public outcome, the
affected readers use the original calculation. All games still advance once.
The 67 fields compared above cover the public HSM state. The new cache is
checked through its effects on every subsequent decision and separately in
the [reset and refresh tests](../../../src/rl/conventions/h_group/test_preview_history.py).

## Cost of a training rollout

At the fully active rates above, 128 turns add 0.183 s for JAX + Pallas,
1.692 s for pure JAX and 0.125 s for CUDA. The 200 µs target allows 0.0256 s and the 1 ms milestone allows 0.128 s.
The Pallas projection for 9,765,504 batched turns is 3.87 extra hours.
These estimates exclude optimizer work and assume the same policy and turn
mix. Continuous resets still need a separate training measurement.

### Historical projections

Using the 49 fully live turns of the [shared Prompt
experiment](allwaiting43.csv), a 128-turn rollout takes an estimated
0.234 s plain and 0.539 s with tracking. The 0.305 s difference projects
to 6.47 extra hours for ten billion transitions, or 4.96 h plain and
11.42 h tracked for gameplay alone. The target allows 0.128 s per rollout.

For 128 steps with **all 1,024 games active**, the [discard assignment
experiment](assignclues.csv) implies 0.234 s plain and 0.620 s with
tracking. Its added cost of 0.386 s per rollout projects to 8.17 hours of
HSM per ten billion transitions, compared with a 2.71 hour target.
The three replays of
428a776d imply 0.236 s plain and 0.918 s with JAX tracking. The extra
0.682 s exceeds the target of 0.128 s.

The [training setup](../../../../src/rl/training/training_setup.py)
rounds ten billion transitions down to 76,293 whole updates, or 9,765,504
batched turns. At these rates, collecting those rollouts on one GH200
would take about 5.0 h plain and 19.5 h tracked at 428a776d. The actual-response
experiment projects to 18.5 h tracked, with 13.5 h due to HSM.
These are linear extrapolations of synchronized
steps with one frozen policy. Training uses a compiled scan, resets games,
changes policy and incurs optimization, evaluation and checkpoint costs.
Use the [shaping readiness notes](readiness.md) to interpret the signals.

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
| 68cc97e2 | 9,210 | 12,283 | 254 | 174 |
| [724f38fd](724f38fd-events.csv), job 9537178 | 7,397 | 9,752 | 233 | 154 |
| [cd925554](cd925554-events.csv), job 9537533 | 7,042 | 8,760 | 249 | 171 |
| [8012a1cd](8012a1cd-events.csv), job 9538132 | 5,236 | 7,583 | 202 | 153 |
| [JAX Pallas job 9539823](foldprofile-events.csv) | 996 | 1,543 | 89 | 46 |
| [JAX Pallas job 9544023](fullguard-events.csv) | 980 | 1,518 | 99 | 46 |
| [JAX Pallas job 9544271](maxplan-events.csv) | 973 | 1,514 | 120 | 51 |
| [JAX Pallas job 9544479](proofprofile-events.csv) | 954 | 1,490 | 127 | 52 |
| CUDA job 9536109 | 1,209 | 1,311 | 138 | 108 |
| CUDA job 9536911 | 857 | 935 | 136 | 113 |
| CUDA job 9537681 | 418 | 438 | 70 | 57 |
| [CUDA job 9538580](publishcuda-events.csv) | 212 | 223 | 40 | 26 |
| [CUDA job 9543306](activecuda-events.csv) | 105 | 110 | 28 | 12 |
| [CUDA job 9544355](pipeblockcuda-events.csv) | 48 | 48 | 16 | 11 |
| [CUDA job 9544577](votesweepcuda-events.csv) | 48 | 48 | 17 | 12 |
| [CUDA job 9545528](directhands-events.csv) | 48 | 48 | 21 | 13 |
| [CUDA job 9545910](fixedhands-events.csv) | 48 | 48 | 25 | 14 |
| [CUDA job 9546032](packcarry-events.csv) | 50 | 50 | 29 | 14 |
| [JAX Pallas job 9545945](readgate-events.csv) | 808 | 1,300 | 151 | 120 |
| [60df1031](60df1031-events.csv), job 9546783 | 829 | 886 | 184 | 144 |

The last row pairs the event trace with [three warmed runs](60df1031.csv).
On turn 40, 41 fused tracker operations took 1.75 ms on the device.
The two original clue indexes took 0.31 ms and owner decisions took
0.35 ms. Another 0.33 ms went to selecting updated rows across 27
operations. Holding that mix fixed, meeting the target would require
removing about 78% of the added events. Reducing only the launch count
cannot save the full cost of the large operations.

For job 9545945 the event estimates use [repeated timing](readgate.csv)
of the same JAX calculation. On turn 40, 33 fused tracker operations used
1.78 ms in total, including 0.34 ms for owner decisions and 0.35 ms for
two clue indexing passes. Even if every other event were free, these
operations would still exceed the budget. The separate
[actual response trace](freshpass-events.csv) averaged 809 added events
and peaked at 868. Grouped field trials reduce the number of returned
arrays and are measured separately from this trace.

The [active clue hands trace](cleanhands43-events.csv) from job 9550933
added 355.2 events per turn on average and peaked at 380. At the
[measured cost](cleanhands43.csv), the 1 ms allowance corresponds to
about 149 extra events on average or 115 at the slowest observed rate.

The [promised identity trace](usefulbits-events.csv) added 381.5 GPU events
per turn on average and peaked at 408. Dividing each turn's count by the
corresponding [warmed wall time](usefulbits.csv) in milliseconds gives
about 151 events at average cost and 115 at the slowest observed rate
for a 1 ms budget. These are planning estimates. Event durations, gaps
between launches and the host decisions vary across turns.

The [direct actor trace](directwitness-events.csv) added 433 events on
average and 465 at peak. The [paired measurements](directwitness.csv)
give a budget of 161 events at the mean cost and 119 at the highest
per-turn average cost. The directly measured time remains the criterion.

The [shared permissions trace](e414d3d4-events.csv) averaged 468 extra
events and the [discard trace](assignclues-events.csv) averaged 456. The
[shared proof trace](sharedsides-events.csv) averaged 462. In the
[owner trace](rolequeue-events.csv), HSM added 435 events on average
and 467 at peak. Relative to the [unprofiled calls](rolequeue.csv),
the estimated allowance for 1 ms is 158 events at the average cost and
116 at the most expensive turn's average event cost. These estimates
assume the same mix of work. On turn 40 the 58 named Pallas calls alone
used 1.49 ms. Fusing only the other operations would leave that work intact.

For the [direct readers](allreaders.csv), the [separate trace](allreaders-events.csv)
averaged 513 added events and peaked at 555. At those costs, a 1 ms
budget allows about 163 extra events at the mean or 118 on the most
expensive turn per event. The 53 Pallas kernels on turn 40 alone used
1.398 ms. The [retained proofs](sparseproof-events.csv) and
[shorter windows](deltaslots-events.csv) traces averaged 589 and 592
extra events respectively. Changes to the cost of a kernel move the budget.

Matching the [stage word replay](twoplan.csv) to its
[separate event counts](twoplan-events.csv) gives 589 added events on
average and a peak of 629. At those average and slowest costs, a 1 ms
budget allows 165 or 125 added events respectively. On turn 40 the 45
Pallas programs alone used 1.65 ms. Indexing twice used 0.32 ms,
projecting roles used 0.20 ms and the foreign passes used 0.26 ms.
The corresponding [grouped stages](groundslim-events.csv) and
[grouped repairs](carryrows-events.csv) traces averaged 672 and 592
added events. The plain call issued 447 events throughout.

Using all three warmed timings from [d2104f52](d2104f52.csv) and counts
from the [separate profile](d2104f52-events.csv) of the same code gives
833 extra events on average and 1,330 at peak. The ratios imply budgets
of 132 extra events at the average cost or 109 at the slowest cost.
The [response reuse profile](barrierprofile-events.csv) and
[three warmed runs](barrierless.csv) give 811 and 1,324 extra events and
budgets of 128 and 106. These are estimates at a fixed mix of costs.
In particular, merging the CUDA projection into the hand calculation made
it slower despite saving one launch. Splitting it again cut the time on
turn 40 from 738 to 585 microseconds for the two calculations combined.

Job 9544479 would allow 574 total events at the average rate and 499
at the slowest rate. The 30 HSM programs in its turn 40 trace used
2.87 ms of GPU time. Owner roles used 0.85 ms, the three foreign
passes used 0.52 ms and indexing used 0.38 ms. Even removing every
other operation would leave these three calculations above 1 ms.

Job 9538132 would need about 649 total events at its mean cost, or 600
at its most expensive per-event rate, including the 447 plain events.
The fused CUDA example shows why an event budget alone cannot guarantee
latency. It already averages 212 added events but takes 5.18 ms on average.

At job 9539823's rates, the corresponding total budgets are 536 and 493
events including the 447 plain events. In its turn 40 trace, 26 HSM
programs took 5.15 ms of GPU time. Foreign owner deductions consumed
1.86 ms, role projection 1.07 ms and committing responses 0.66 ms.
Removing launch overhead alone would leave these costs.

Combining eligible Play votes as each lane is read saved 3.35 ms against
the preceding JAX Pallas implementation. Other lanes still veto a claim.
The same change saved 0.52 ms in CUDA. Skipping unused clue records and
inactive questions saved another 0.91 ms there. Each comparison uses
one paired run per version, so small differences can reflect run variation.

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
