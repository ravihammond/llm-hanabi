# Trial archive for five-player HSM on fresh Isambard deals

The [comparison across all three implementations](../README.md#best-verified-fresh-deals)
separates fresh deals from the earlier fixed set. See the
[per-job summary](summary.csv) for failed checks and other trials.

The target is **less than 1 ms of added wall time per turn** with all 1,024
games scheduled together. [JAX + Pallas](../pallas.md) is the current target. Each run uses one GH200,
the [production MaxEnt IPPO policy](../README.md) and the same policy weights
for both conditions. The reward remains the ordinary Hanabi reward.

## How to read the results

[summary.csv](summary.csv) has one row per allocation, including failures.
Each successful row links by name to a turn CSV such as [sparse47.csv](sparse47.csv).
Each turn gives the active count, the plain and tracked means and their
difference in seconds, then the same three fields for each paired trial.

* Each job reserves its own randomly chosen block of 1,024 consecutive,
  non-overlapping seeds. The first seed is in the summary. Deals and sampling
  keys match within a job. Differences across jobs include variation in deals.
* Initialisation, compilation, first execution and a complete rehearsal precede
  timing. Three synchronised pairs alternate which condition runs first.
  Every turn includes the production step. Finished games retain their state
  and the scheduled width stays at 1,024 until the last game finishes.
* Totals average the three complete runs. The added mean divides the difference
  of totals by turns. The full mean selects turns starting with 1,024 active
  games. The peak is the largest three-pair turn mean. Trial bounds refer to
  the smallest and largest whole-game means across the three pairs.
* Matched rows agree with a separate replay of the original rules on that job's
  exact deals. Checks cover actions, legality, rewards, outcomes, scores, HSM
  feedback and the 67 public tracker leaves at every turn, including padding.
  The two SHA-256 values identify the input checksum manifest and the file
  of ordered per-turn tracker digests. The reference uses the scheduling
  changes needed for this batch size.
* JAX trials use ordinary CPU-compatible operations. Compiled production steps
  are checked for Pallas, explicit Triton kernel calls, FFI and CPU callbacks.
  Pallas runs require a positive kernel check and are ranked in the
  [current scorecard](../pallas.csv). CUDA and pure JAX remain historical controls.

## Original clues and repeated deductions

The fresh baseline [portable46](portable46.csv) added 20.597 ms per turn.
[forty46](forty46.csv) reduced the retained training ledger to 40 slots and
added 21.678 ms. The original public state still exposes 64 slots. With five
players the last draw follows 30 removals. Before that draw there can be at
most 8 + 29 clues. If the last five moves include d removals, at most
37 + 5 − d clues fit in the turn sequence and at most 8 + 30 + d can be
funded. Their smaller bound peaks at 40. Other configurations retain the
ordinary layout.

The [history audit](profile47-history.csv) records each turn of job 9559481.
There were on average 9,927 stored records across the batch and 488 pending
game and clue pairs after combining observers. The most in any game were 23
stored and six pending. Pending counts bound response work only. Earlier
records can still supply restrictions, witnesses or reservations.

[sparse47](sparse47.csv) visits original touches in order for each card and
reuses the previous unary facts and count certificates when the preview is
current. It added 19.478 ms over 58 turns, including 47 fully live turns
averaging 19.886 ms. Trial means ranged from 19.400 to 19.520 ms. The tracker
added 1.130 seconds to 0.109 seconds of plain play. The two failed matching
experiments, links47 and joined47, exhausted memory during compilation.

## Device work and wall time

The [profile47 stream trace](profile47-events.csv) covers the 40-slot version
in an untimed replay. Subtraction gives 5,061 extra events per turn on average
and 8,048 at peak. Extra event durations sum to 18.563 ms on average and
34.113 ms at peak. Synchronised wall time increased by 22.545 ms on average.

At that measured cost per event, 1 ms would allow about 224 extra events
on average and 214 on the slowest wall turn. These estimates divide extra
events by the corresponding wall delta in milliseconds. Using summed device
durations instead gives 273 on average and 211 on the most expensive turn
per event. Both are planning estimates. Fusion, overlap and the mix of work
can change the cost of an event.

The separate [CUDA trial](native47frozen.csv) added 1.011 ms overall and
0.989 ms on fully live turns. Its implementation and timing are excluded
from the portable JAX result.

## Packed response windows

[window48](window48.csv) completed 54,267 live moves in 57 turns on job
9561453. Plain play took 0.106950 seconds and tracked play took 1.158591
seconds. The added mean was **18.450 ms**, with three trial means of
18.456, 18.423 and 18.470 ms. Its 48 fully live turns averaged 18.869 ms
and the largest three-pair turn mean was 23.930 ms. These are measurements
of one deal set and the target remains open.

The original stage identities, membership, cursor, withdrawal and public
responses fit alongside the lane labels and five original IDs. Each group
looks up both current hand positions and revealed identities by stable ID.
Four current positions and their response flags fit in a single 32-bit word.
The fifth original still participates in reader evidence and public answers.
Owner votes separate the channels for Play, Prompt and Finesse. Preparing the
full public tracker recovers all original record fields and padding.

The later [sparse48](sparse48.csv) check of the sparse unary approach measured
20.275 ms. A [profile of the saved version](saved48-events.csv) measured
4,800 extra events per turn on average and 6,671 at peak. Its wall delta was
21.709 ms. The corresponding 1 ms estimates are 221 events on average and
195 at the slowest turn.

The [combined projection profile](merged48-events.csv) on job 9561205
measured 5,037 extra events per turn on average and 8,259 at peak. Its
22.746 ms wall delta implies about 221 events per millisecond. The turn 40
trace attributed 10.54 ms of device work to the dense projection branch.
The original compact branch can handle up to 12 contributing groups per
owner and at most 25/32 as many total groups as owner rows, rounded up.
Exceeding either bound moves every owner to the full walk. The trace
identified the branch but did not distinguish which limit triggered it.

Job 9561264 lost its Slurm allocation at step launch. Job 9561594 stopped
during staging because a local Python cache directory accompanied the
manifest files. Each retry received a new reservation. Neither failed job
contributed a timing.

## Short and long owner histories

[mux49run](mux49run.csv) on job 9562020 completed 54,329 live moves over
57 synchronised turns. Plain calls totalled 0.107318 s and tracked calls
totalled 1.120602 s. Their difference averaged **17.777 ms per turn**.
The three trial means were 17.589, 17.745 and 17.997 ms. The 38 fully live
turns averaged 18.085 ms added. The peak turn added 22.464 ms.

Each owner now keeps the same seat throughout the deduction. The four
foreign readers take the previous SELF result together. A hand can skip
a round once all its inputs settle. Physical matching retains the reachability
of each concealed card and reconstructs the 25 identity rows only for
collective certificates. Five packed integer sums count the physical copies
of all 25 identities. Each response window looks up a visible identity or
a concealed slot once. A later reply still sees all earlier changes to that
slot, including repeated attempts on one card.

Projection now evaluates each selected owner and clue together, then
combines short histories at width eight. Longer histories reuse the
calculated contributions in their original order. They have a separate
queue bounded by the number of available contributions divided by nine.
The complete walk remains available when total demand exceeds the shared
capacity. The [earlier layout](bank49-events.csv) reached 7,687 extra
events and 32.69 ms of added wall time on its most expensive turns.

The [profile before the window lookup change](blend49-events.csv) averaged
4,121 extra events and peaked at 5,631. Its [paired timings](blend49.csv)
averaged 17.862 ms added. The corresponding 1 ms estimates are 231 extra
events on average and 253 on its slowest turn. By the sum of event durations
the estimates are 281 on average and 235 on the most costly turn per event.
The 0.085 ms gap between these two jobs is smaller than the spread across
the three trials of job 9562020. The deals differ as well.

Reducing the common merge width to two added [18.887 ms](merge49run.csv).
Packing the original touched cards further added [18.066 ms](lines49run.csv).
Storing certificate priorities through all four stages added
[18.560 ms](score49run.csv). Job 9561468 ran out of memory at compile time.

The separate [CUDA focus trial](native49direct.csv) added 1.016 ms.
CUDA job 9562017 failed the reference comparison. Its first different
tracker digest occurred on turn 47. Four Follow and ten Violation outputs
differed later. Its timing is excluded.

## Original supplier selection

[Job 9567810](fold50run.csv) reads the eligible original cards once for
ordinary and Prompt evidence. Within each channel the last qualifying stage
wins. Between channels a cheaper proof wins, with the ordinary channel first
on ties. The selected address retrieves the entire proof including the
visible readers. A compatible reading without permission still vetoes a
unanimous claim. The run added 17.534 ms per turn over 57 turns and 17.945 ms
over 46 fully active turns. The three means ranged from 17.487 to 17.586 ms.
The shared CPU and GPU version also applies this agreement test to observed
suppliers. The run above used the new window calculation on the GPU only.

[Job 9567611](relay50.csv) kept observer imports while avoiding local work
on settled hands. It added 17.592 ms overall and 17.922 ms fully active.
The 0.058 ms overall difference from supplier selection is smaller than the
spread within either trial. [Direct focus votes](focus50run.csv) added
17.833 ms. Each used a different set of deals. None of these three jobs
recorded per-turn GPU events.

[Job 9567585](skip50run.csv) added 18.178 ms. Its [trace](skip50run-events.csv)
averaged 3,901 extra events per turn and peaked at 6,182. The 1 ms budget
at that observed wall cost is about 215 events on average or 252 at the
slowest turn's cost. Summing device durations instead gives 14.369 ms and
a budget of 271 events. Neither estimate guarantees a wall time.
Job 9567901 logged scope usage but its independent reference process
imported a candidate-only module. Its timing is excluded.

[CUDA job 9567894](native51select.csv) restored finished games at the correct
offset inside each field of the packed buffer. Its reference matched all
58 turns and 54,262 live moves. All three paired means fell below 1 ms.
The 48 fully live turns averaged 1.008 ms. Its [trace](native51select-events.csv)
averaged 43 additional kernels and 913 microseconds of extra device time.
At its measured wall cost that gives a budget of about 44 events. This is a
separate GPU implementation. This CUDA result is a historical comparison.

## Measured events and work inside JAX kernels

The [shared implementation](share51run.csv) at `2ae7ec2c` matched all 59
turns and 54,258 moves of job 9569619. Plain turns took 0.108861 s in total.
Tracked turns took 1.146396 s. The added mean was 17.585 ms overall, 17.979 ms
on 35 fully active turns and 21.845 ms on the slowest turn. The earlier
supplier-only timing remains the lowest recorded mean on fresh deals.
[Repeating that overlay](fold51rep.csv) added 17.832 ms. The variation
between draws exceeds the gap between the two implementations.

The [device summary](device-work.csv) links each allocation by name to three
tables. For example, the shared implementation has [paired wall times](share51run.csv),
[stream counts and durations](share51run-events.csv) and [fusion work](share51run-work.csv).
The event and fusion measurements use an extra untimed replay of the same
games. The table below subtracts plain from tracked in each column.

| Trial | Added ms | Mean events | Peak events | Events per ms | Mapped executions per turn | Array ops per mapped execution |
|---|---:|---:|---:|---:|---:|---:|
| [Shared JAX](share51run-work.csv) | 17.585 | 3,881 | 5,334 | 221 | 3,612 | 50.4 |
| [Supplier repeat](fold51rep-work.csv) | 17.832 | 3,859 | 5,400 | 216 | 3,599 | 50.8 |
| [Supplier and observer changes](union51-work.csv) | 17.873 | 3,923 | 5,437 | 219 | 3,648 | 50.0 |
| [Direct clue projection](direct51run-work.csv) | 17.841 | 3,951 | 5,591 | 221 | 3,678 | 50.5 |
| [Pallas repeat](pallas51rep-work.csv) | 2.231 | 347 | 367 | 155 | 277 | 20.5 |

Events count stream kernels, copies and clears, including individual kernels
inside a CUDA graph. One graph launch can account for many events. At the
shared JAX job's measured cost, 1 ms allows about 221 extra events on average
and 244 at the cost of its slowest turn. Holding 3,881 events fixed would
require about 0.258 microseconds of wall time per extra event. The cost
changes when kernels change.

For each replay, match kernel names to optimized XLA fusion bodies. Count
array-valued instructions with a parsed shape in that body, excluding
parameters, constants, bitcasts, reshapes and tuple projections. Multiply
by the dynamic execution count. Divide the net instruction count by the
net mapped executions to get the final column. Result elements sum the
logical sizes of those arrays, including broadcasts. Fusion can eliminate
intermediate storage. These are compiler estimates. They cannot measure
traffic or hardware instructions. Custom kernels, library routines and
unmapped events contribute to the wall and event totals only. In particular
the Pallas column omits the custom kernels' internal work.

The shared JAX job added 182,054 estimated array operations per turn across
the mapped kernels. At equal cost per operation the budget would be 10,353.
This budget and the event budget describe the same target. They cannot be
multiplied as independent speedups.

## Fixed concealed slots and restricted supplier packets

[Fixed-slot responses](slots50mix.csv) on job 9569928 precomputed a unique
address for each concealed slot and visible position. The four ordered
stages update the small hand directly, preserving cursor overrides, repeated
candidates and cards consumed by an earlier stage. All 54,260 active decisions,
padding and 67 public fields matched. The three paired means were 16.840,
16.874 and 16.884 ms. [Its parent](union51.csv) averaged 17.873 ms overall
and 18.424 ms fully active. The new trial averaged 16.866 and 17.267 ms.

[Stream events](slots50mix-events.csv) fell from 3,923 to 3,576 per turn.
[Matched compiler work](slots50mix-work.csv) averaged 3,306 additional
executions, 55.7 array operations per mapped execution and 35.37 billion
logical result elements per turn. At this mix a millisecond corresponds to
212 events or 10,916 mapped operations. These estimates depend on the
workload. Different deals, padding and launch costs affect both measures.
[Chronological prefixes](front50mix.csv) and [Prompt frontiers](frontier50mix.csv)
on the same parent cost 17.981 and 17.872 ms. The pivot matching trial
9570072 ran out of memory during compilation.

[CUDA job 9570470](native54sources.csv) limited supplier packets to four
concealed observer cards, retaining all twenty domains and proofs. It took
0.966 ms overall and 0.910 ms across 21 fully active turns. The next
[claim](native55claims.csv), [private geometry](native56ledger.csv) and
[write](native57write.csv) trials averaged 0.979, 0.983 and 1.142 ms.
All four launched 43 extra kernels per turn.

The [CUDA](cuda52inst.csv) and [Pallas](pallas52inst.csv) counter runs
passed independent checks of the complete timed replays. Both subsequent
Nsight Compute samples failed during the plain step with a driver launch
error. No hardware instruction difference can be inferred from those partial
samples. The status in the summary describes the replay.

## Sharing connection permissions

[Job 9570860](calls53run.csv) calculated permission votes once at each
original position for both possible frontiers. It added 16.963 ms per
turn and 17.252 ms over 48 fully active turns. All 54,305 live decisions,
padding and 67 tracker leaves agreed. The 0.015 ms full-turn gap to
[fixed slots](slots50mix.csv) is too small to rank these changes on separate
draws. [Its profile](calls53run-work.csv) averaged 3,658 additional events,
5,033 at peak, with 3,399 mapped executions per turn. Each mapped execution
averaged 51.6 array operations. At the same mix, a millisecond buys about
216 events or 10,344 mapped operations. The current mean is 175,458.

The [response filter](width52run.csv) and [narrow Prompt waits](delays53run.csv)
averaged 17.302 and 17.387 ms. [Restricted readers](read53.csv) cost 17.515 ms,
[combined conditioning](owners53.csv) 17.766 ms, [packed targets](packed52.csv)
17.592 ms, [chronological ordering](order53.csv) 17.428 ms and
[shared supplier geometry](cert53run.csv) 17.936 ms. The [JAX sample](jax52inst.csv)
matched the reference before the same Nsight launch error as the other two
backends. The event and HLO tables exclude the hardware sample.

[CUDA job 9571072](native58belief.csv) averaged 0.963 ms, with 0.993 ms over
48 fully active turns. [Job 9571211](native59ground.csv) took 0.972 and
0.996 ms over 44 fully active turns. Both added 43 kernels. Their summed
device durations were 910 and 903 microseconds. The fresh draws and different
padding make the small difference in wall time inconclusive.

## Reusing proof metadata and shortening Pallas packets

[CUDA job 9571974](l39physcudawords.csv) used one metadata word for repeated
proofs with an empty supplier packet. It added 0.960 ms overall and 0.986 ms
over 50 fully active turns. The three pairs averaged 0.939–0.981 ms and 28
of 57 turn means were below 1 ms. The measured difference from
[native58belief](native58belief.csv) is smaller than this variation.
On turn 40 the commit kernel fell from 143 to 136 microseconds while
restoration rose from 87 to 95. Both runs added 43 kernels per turn.
[Transposed histories](l39physcudaturn.csv) averaged 0.978 ms overall and
1.005 ms fully active. The custom kernel bodies are absent from the HLO
counts. Subtracting only mapped results can yield a negative difference.

[Four concealed donor packets in Pallas](pallasl39ledclaim2.csv) took
2.223 ms overall and 2.288 ms fully active, with [349 additional events
on average](pallasl39ledclaim2-events.csv) and 367 at peak. At the measured
cost per event the 1 ms budget is 157 events. All three replays matched
the original decisions, padding and per-turn digests.

## Limiting responses to relevant original clues

[Shared fixed-slot windows](l39slotsboth.csv) at revision `b493bc08` added
16.866 ms overall and 17.038 ms on 31 fully active turns. The earlier
[GPU schedule](l39slots.csv) took 17.308 and 16.418 ms, with only 19 full
turns before the first game ended. Early padding can change this comparison.

[Job 9572158](l39slotwidth.csv) kept those shared windows and selected only
groups with a pending response or a possible visible explanation. It checked
ordinary plays against the complete history. Rejected clues could still
advance. The original full calculation handled any temporary width overflow.
All 54,309 live decisions, padded rows and 67 leaves agreed. The pairs
averaged 16.014–16.083 ms. At **16.047 ms overall**, **16.638 ms over 48 full
turns** and a peak of 20.393 ms, zero of 58 turns met the 1 ms goal.

[Events](l39slotwidth-events.csv) averaged 3,539 extra per turn, peaking at
5,143. At the same costs the average, slowest-turn and minimum allowances
are 221, 242 and 187 events. [Mapped work](l39slotwidth-work.csv) averaged
3,273 net executions with 55.1 array operations each, 180,442 operations
and 31.14 billion result elements per turn. At 1 ms the corresponding
estimates are 11,244 operations or 1.94 billion elements. In the tracked
response stage, logical elements fell from 4.80 to 1.95 billion per turn
while events rose from 62 to 91. On turn 40 this stage took 427 microseconds
versus 863 on the shared fixed-slot draw. These are different deals.

The [shared address map](l39ledindex.csv) took 17.058 ms on the earlier
supplier baseline. [Split queues](l39wavefront.csv), [direct owners](l39projpin.csv),
[bank selection](l39ledbank.csv) and [simultaneous matching roots](l39physroots.csv)
measured 17.529, 17.797, 17.616 and 18.022 ms. Split queues reduced the
logical results of context preparation but increased its event count.

On the earlier fixed-slot schedule, [one preview](l39ledsingle.csv) and
[side proof reuse](l39projside.csv) took 17.151 and 16.946 ms.
[Packed duplicate counts](l39projbits.csv) reached 16.722 ms overall and
17.061 ms fully active. They removed the four-target by twenty-card by
twenty-five-identity expansion from that calculation. Combining these
changes requires another fresh replay. [Forced assignments in CUDA](l39physcudaunits.csv)
took 0.974 ms overall and 0.996 ms fully active with 43 extra kernels.

## Following the remaining work across rounds

[Count closure](l39settle.csv) on the shared fixed-slot source averaged
16.459 ms and 16.616 ms on 36 full turns. When the count pass had settled
and the ordered walk changed neither words nor proof, the next local pass
could offer only the same evidence. Foreign hands still received the
appropriate observer snapshot. The mean and peak added event counts were
3,502 and 4,751, with a mean of 180,015 mapped operations. On that same
cost mix 1 ms corresponds to about 213 events or 10,937 operations.

[Shared permission votes with fixed slots](l39votes.csv) took 16.936 ms
overall and 17.329 ms over 48 full turns. This combination saved launches
but did not improve the shared fixed-slot mean. Two changes to that source
warrant further study on independent deals.

| Change | Added ms | Fully active ms | Full turns | Extra events | Mapped array ops |
|---|---:|---:|---:|---:|---:|
| [Keep positions when an original card moves](l39ledanchor.csv) | 16.216 | 16.516 | 35 | 3,385 | 178,307 |
| [Read long owner histories at fixed strides](l39projfold2.csv) | 16.222 | 16.448 | 23 | 3,387 | 180,016 |
| [Pack geometry flags](l39ledpolicy.csv) | 16.566 | 16.969 | 49 | 3,408 | 181,035 |
| [Reserve copies by current position](l39physclaims.csv) | 16.768 | 17.184 | 29 | 3,544 | 191,481 |

The position cache adds 16,384,000 bytes of private carry. The fixed-stride
reduction publishes one summary for each owner, retaining the original
chronological winner. Its tracked projection events fell from 258 to 225
per turn. Both changes require fresh combined measurements.

On separate draws, [response packets](l39ledpacket.csv) cost 17.319 ms,
[direct hand projection](l39projhand.csv) 17.386 ms and [reversed proof
membership](l39physveto.csv) 17.001 ms. [Eight concealed slots](l39physhidden.csv)
cut mapped results to 32.45 billion per turn but took 17.126 ms. All ten
runs matched the original decisions, inactive rows and tracker digests.

## Selecting duties after independent evidence

On [the permission-vote source](l39votes.csv), the [Finesse observation
queue](l39physvis.csv) took 16.425 ms overall, 16.937 ms across 39 full
turns and 3,476 extra events per turn. On turn 40, the observed supplier
calculation went from 197 to 141 microseconds and from 31 to 24 launches.
The full tracked device difference averaged 13.531 ms, close to 13.566 ms
in the earlier experiment. A repeat is needed to separate host effects.

[Restricting the second supplier pass](l39active.csv) took 16.732 ms
overall and 16.759 ms on 25 full turns. Extra events rose to 3,548 and
mapped operations to 194,628. The mean alone does not justify adoption.
[CUDA record selection](l39physcudaselect.csv) took 0.997 ms overall and
0.981 ms over 31 full turns. All three jobs passed the independent checks.
Job 9571455 ran out of its 32-minute allocation compiling the tracked
matching experiment. It provided no gameplay timing.

### Instructions on one full turn

[Job 9573299](l39graph.csv) repeated the permission votes on 1,024 fresh
games. Both profiler replays matched through turn 40. Nsight Compute
measured the complete turn in separate processes with graph profiling,
natural clocks and no cache flush. The profile caught the same numbers of
graphs and direct launches as the independent [event trace](l39graph-events.csv).

| Turn 40 | Graphs | Direct launches | Warp instructions | Thread instructions |
|---|---:|---:|---:|---:|
| Plain | 52 | 12 | 153,625,472 | 4,575,618,454 |
| Tracked | 127 | 98 | 3,907,008,655 | 110,630,122,858 |
| Added | 75 | 86 | 3,753,383,183 | 106,054,504,404 |

Each row sums `smsp__inst_executed.sum` and `smsp__thread_inst_executed.sum`
over the profiler bracket. The [launch trace](l39graph-work.csv) counted
3,524 extra events and 190,086 extra mapped HLO operations. The three
unprofiled pairs averaged 16.821 ms added that turn. At the same rates,
1 ms allows about 210 events, 11,301 mapped operations, 223 million warp
instructions or 6.30 billion thread instructions. These budgets apply to
this turn alone. Hardware counters include work hidden from HLO inspection.

[Separating observer imports from local deductions](l39transfer.csv) left
3,286 extra events per turn. The trial added 16.084 ms overall and
16.158 ms for its 24 fully active turns. The unusually early first terminal
limits the full-turn comparison. [Forced assignments](l39physforced.csv)
added 16.652 ms overall and 17.108 ms across 41 fully active turns.

### Shared positions, copy counts and connection permissions

The [integrated sources at 6e61ad94](l39shared.csv) took 16.323 ms
overall and 16.669 ms on 48 fully active turns. [Packing the original
connection permissions](l39blend.csv) with those algorithms took
15.739 and 16.101 ms on another draw with 50 fully active turns.
It used 3,379 extra events per turn on average and 4,788 at peak.
The [mapped bodies](l39blend-work.csv) added 183,451 operations and
27.85 billion logical elements per turn. At these rates, a 1 ms turn
would allow about 215 events, 11,656 mapped operations or 1.77 billion
logical elements. No turn met the target.

On the permission branch, [shared preview indices](l39indexvotes.csv)
took 16.576 ms and [adding bitwise copy counts](l39bitvotes.csv) took
15.879 ms. The [Finesse eligibility filter](l39focus.csv) took 16.485 ms
on the earlier permission branch. In CUDA, [reading the original clues
through warp registers](l39physcudaread.csv) took 1.016 ms with 43 extra
launches. All six jobs matched every slot and all public state digests.
The draws differ, so the figures support testing the combinations together.

### Updating current positions on removals

[Job 9574952](l39shift.csv) moved original positions by the departing
slot and kept matching public reveals in the same word. This adds
16,384,000 bytes to the private carry across the batch. With packed
connection votes and count closure it averaged 14.657 ms over 58 turns
and 15.156 ms over 48 fully active turns. All three paired means were
between 14.601 and 14.721 ms. The 54,266 live decisions, padding and
public state digests matched. No turn met the 1 ms target.

The [profile](l39shift-work.csv) averaged 3,148 extra events, 170,303
mapped HLO operations and 26.24 billion logical results. At this mix the
1 ms allowances are about 215 events, 11,619 operations or 1.79 billion
logical results. The event allowance is 238 on the slowest turn and
181 at its minimum. On a different draw the [parent](l39steady.csv)
averaged 15.663 ms and 3,425 extra events. Adding [strided history
reduction](l39strides.csv) increased the measured mean to 15.286 ms.
[Rank permissions](l39ranks.csv) and [selective lane reads](l39streamq.csv)
averaged 15.123 and 15.346 ms on the parent. Their effects in combination
with moving positions need separate measurements.

### Hardware instruction comparison on turn 40

Each capture replayed through the sampled turn, checked the collected
outputs and matched the separate trace's graph and direct launch counts.
As with the JAX sample above, subtract the plain counters on the same draw.
The costs below come from the unprofiled pairs. The backends used different
deals. One Pallas lane had already finished.

| Implementation | Active | Extra warp instructions | Extra thread instructions | Added ms |
|---|---:|---:|---:|---:|
| [JAX permission votes](l39graph.csv) | 1,024 | 3,753,383,183 | 106,054,504,404 | 16.821 |
| [Pallas](pallasl39count.csv) | 1,023 | 347,501,377 | 10,918,524,536 | 2.428 |
| [CUDA](l39cudacount.csv) | 1,024 | 308,916,754 | 6,730,343,082 | 1.050 |

These counts cover one turn on the indicated builds. The current fastest
JAX implementation still needs its own hardware sample.

### Testing early exits in the custom kernels

The [CUDA votes](l40nativevotes.csv) and [Pallas votes](pallasl40votes.csv)
experiments skipped repeated closure for unchanged hands. All 67 fields
matched. They added 0.990 and 2.224 ms respectively. On turn 40 two Pallas
owner kernels saved about 14 µs together, but earlier kernels took longer.
The mean extra device time reached 1,861 µs against 1,846 µs for the parent.

[CUDA pending responses](l40nativepending.csv) skipped empty response blocks.
It averaged 0.987 ms across 57 turns. The 0.938 ms fully active mean covers
only 21 turns. On turn 40 the ledger took 191 µs against 206 µs previously,
while the hand calculation went from 171 to 186 µs. These different draws
give little evidence of a repeatable overall improvement.

### Gathering only the owners that still need deductions

[Job 9582077](l40dedrows.csv) used a single schedule for the first SELF
step and four overlapping stages. It packed active readers into one slot
per observer on average, with a complete path if the queue filled. All
54,320 decisions, padding and tracker fields matched. Added time was
14.564 ms against 15.138 for its [parent](l39wide.csv), or 14.857 against
15.510 on fully active turns. These were different draws with 28 and 46
fully active turns. The plain mean was 1.920 ms in the new run, higher
than the previous leader's 1.873 ms. Repeat before attributing the gap.

The [work trace](l40dedrows-work.csv) shows 3,224 extra events on average
and 4,421 at peak. About 92.5% of the event difference mapped to executable
bodies, with 178,548 array operations and 24.00 billion logical results per
turn. At the measured cost, 1 ms would allow about 221 events, 12,260
operations or 1.65 billion logical results. The slowest wall turn allows
251 events at its mix. The smallest allowance across turns was 193.

The [five-way position read](l39spread.csv) averaged 14.821 ms and
15.149 ms fully active. [Four-group projection](l39blocks.csv) averaged
15.207 and 15.422 ms. Both used the older parent. The reverse transfer of
[per-card histories to CUDA](l40nativetrail.csv) took 0.997 and 1.015 ms.
The turn 40 ledger still took 207 µs after adding the index writes.

### Which operations still need the original observer?

[Pallas job 9582562](pallasl40grants.csv) checked whether an observer could
explain the action or advance a response before constructing its proof.
It matched 54,291 moves and all tracker fields. Added time averaged 2.194 ms
across 58 turns, 2.199 ms across the 31 full turns and 2.179–2.205 ms
across the three pairs. The turn 40 explanation pass fell from 36 to 20 µs
while the actor witness grew from 17 to 27 µs. Its [profile](pallasl40grants-work.csv)
has 345 extra events on average and 367 at peak, with 5,644 visible operations.
The custom programs still hide work. The 1 ms event estimates are 157 at the
mean, 146 for the slowest turn and 126 at the smallest observed allowance.

The [JAX repair queue](l40carryrepair.csv) cut retained state but triggered
a recovery on 48 of 56 later turns, against 8 of 56 for its parent. Preparing
context grew from 1,132 to 1,927 launches and the overall added mean rose to
17.222 ms. [Shared reply windows](l40carryreply.csv) needed recovery on 10
of 56 turns and took 15.481 ms. [Saving witness positions](l39witness.csv)
took 15.096 ms, and [combining permission and projection](l39twin.csv)
raised the extra work to 196,610 visible operations and 15.441 ms.

[CUDA column writes](l40nativecolumns.csv) reduced local spill loads from
272 to 80 bytes per thread, but the turn 40 ledger grew from 191 to 263 µs
and the whole turn added 1.038 ms. Reducing spills alone did not save time.

### How much of each deduction round actually ran?

[Job 9583280](l39census.csv) replayed 57 committed boundaries after profiling.
The [per-turn counts](l39census-rounds.csv) cover the 1,024 actual games
including frozen lanes. They exclude extra hypothetical responses. Stage 0
is the initial SELF update. Stages 1 through 4 import that stage's snapshot
and overlap remaining SELF work with the foreign owners.

| Maximum per stage across 57 turns | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Active readers | 5,120 | 20,554 | 906 | 8 | 0 |
| Selected for additional work | 654 | 3,318 | 594 | 8 | 0 |
| Potential proof groups | 617 | 2,603 | 552 | 12 | 0 |
| Readers narrowed after the count | 74 | 770 | 4 | 0 | 0 |

At most three groups per reader needed a proof on these deals. A new queue
can use these counts to choose its initial allocation. Any excess still
requires the complete path, including later stages when needed. The replay
added 15.296 ms per turn. Its [source-equivalent repeat](l39moved.csv)
added 15.725 ms, with recovery code visible on 13 turns. The earlier
[l39shift](l39shift.csv) result had that marker on six turns.

[Validating responses per observer](l40carryscope.csv) removed later
recovery markers on this draw. Mean and peak were 14.794 and 16.558 ms.
[Skipping opening work](l40carryseed.csv) retained the low peak at 16.431 ms
but averaged 14.823 ms. [Deferring certificate offers](l40dedoffers.csv)
took 15.946 ms, with mean extra device time rising from 11.773 to 12.443 ms.

[Job 9582112](l39shiftcount.csv) repeated the moving-position implementation
at 14.807 ms overall and 15.180 ms fully active. Both Nsight samples matched
the independent replay through turn 40. The 52 plain graphs and 12 direct
launches used 153,627,724 warp and 4,575,733,700 thread instructions.
The tracked 131 graphs and 102 direct launches used 3,193,845,932 and
88,615,090,075 respectively. Across 1,024 active games the net was
3,040,218,208 warp and 84,039,356,375 thread instructions for a separate
15.445 ms wall sample. At that mix 1 ms corresponds to 196,841,478 warp
or 5,441,198,630 thread instructions. This is one turn on the earlier build.

### Repeating the Pallas eligibility check

[Job 9583679](pallasl40repeat.csv) ran the same Pallas proof checks on a
new draw. All 54,308 decisions and all 67 public fields matched over 57 turns.
The three added means were 2.195, 2.171 and 2.153 ms. Across the 34 fully
active turns the mean was 2.179 ms. The peak was 2.443 ms. Its
[work trace](pallasl40repeat-work.csv) averaged 351 extra events and 5,723
visible array operations. The mean, slowest and smallest wall-based event
allowances at 1 ms were 161, 150 and 138. The first draw had a slightly
higher added mean with fewer launches, so the event count alone cannot explain
the change.

In ordinary JAX [checking stability just once](l39first.csv) caused more
groups to run after a restriction. The mean rose to 16.732 ms with 274,736
extra mapped operations. [Five packed labels](l39five.csv) reduced the work
attributed to Finesse checks from 1,597 to 513 million logical elements
relative to [the integrated parent](l39moved.csv), but it used 24.4 launches
there against 10.9 previously. [Reusing observer geometry](l40carrycache.csv)
gave 14.726 ms overall and 15.154 ms fully active while adding 37,068,800
bytes to the carry. The separate draws also differed in how often a forecast
needed repair.

### Repeating the active-owner schedule

The [same source on new deals](l39rowsrep.csv) added 15.149 ms overall
and 15.605 ms with all games active. The [first draw](l40dedrows.csv)
had one post-opening forecast repair in the trace and the repeat had eight.
Their mean added times without those repairs were 14.522 and 14.698 ms
after the opening. The whole-run means retain every repair.

[The integrated source at cdb97df9](l39owners.csv) matched all 54,305 live
actions and all 67 tracker fields at 15.329 ms overall and 15.663 ms fully
active. [Selecting incoming proofs early](l40dedreceive.csv) measured
14.597 and 14.939 ms with two post-opening repairs. [Compressed forecast
geometry](l40carrycompact.csv) measured 14.605 and 15.253 ms with one.
These are separate draws. The matching trial `l40dedslack` ran out of
time during tracked compilation and contributes no timing.

### Checking observer forecasts independently

[Per-observer validation](l40carryscopeowners.csv) at `d7cbc627` kept
each usable forecast when another observer had a blocked response.
It matched all 54,324 decisions, padding and 67 tracker fields. The mean
was 14.844 ms, including 15.051 ms on 39 fully active turns. The peak was
16.772 ms, compared with 20.014 ms for [the previous checkout](l39owners.csv)
on a different draw. Across [the first](l40carryscope.csv),
[second](l40carryseed.csv) and integrated runs, the trace showed no
post-opening forecast repair. All three keep the full recovery path.
The protected replay passed 21 games with zero differences or replay errors.

[Tighter owner and proof limits](l39ranges.csv) triggered the full
chronological path in the smaller queue on 54 of 57 turns. The mean stayed
at 15.277 ms. The [eligibility check before Prompt proofs](l40dedgrants.csv)
reached 14.742 ms and 167,844 mapped array operations per turn. The
[conditioned owner schedule](l40dedcond.csv) reached 14.625 ms and
176,215 operations. Neither separate result measures their combination.
The `l40dedtrail` job hit its time limit during tracked compilation.

### Five original positions in one word

[The packed position trial](l39boards.csv) kept all five original candidates
in six-bit fields and examined competing conditional Finesse readings only
when they could change a reservation. It checked 54,269 actions across 58
turns. The three paired means were 14.451, 14.530 and 14.396 ms. Fully
active turns averaged 14.839 ms. The peak reached 16.733 ms. The trace
mapped 2,971 of 3,213 net events per turn to compiler bodies, with a mean
of 174,386 array operations and 22.62 billion logical results. At the observed
cost, 1 ms would allow about 222 events, 12,061 operations or 1.56 billion
logical results. These describe overlapping work on a single draw.

[A separate forecast audit](l40carryaudit-forecast.csv) replayed all 57
committed boundaries after profiling, including reset rows. Of 58,368 game
states, 1,304 had a proposed response. After priority checks 1,232 games had
a change. All 1,767 changed observer readings matched the forecast. A width
of 48 would have missed seven games on two turns. A width of 64 covered
this draw. The complete fallback remains necessary.

### Compressing the validated forecast

[Compressed forecast data](l40carryboth.csv) produced 14.222 ms over
58 turns, with 54,275 decisions and all 67 tracker fields checked. The
three pairs measured 14.203, 14.195 and 14.268 ms. Only 16 turns started
with all games active. Their mean was 14.094 ms. On turns 2 through 16,
this run averaged 14.119 ms versus 14.618 ms for [observer validation
alone](l40carryscopeowners.csv) and 14.688 ms for [packed positions](l39boards.csv).
There were no post-opening forecast repairs on these draws. The compressed
trial retained 234,049,536 bytes, up from 209,268,736. The 3,127 extra
events per turn imply a budget of about 220 events at 1 ms for this mix.

Two additional hardware samples matched the independent replays and the
graph and direct launch counts on turn 40 with 1,022 active games each.
[Active owner JAX](l39rowcount.csv) added 2,852,649,114 warp and
78,724,135,945 thread instructions at 15.180 ms. The [Pallas eligibility
check](pallasl39grantscount.csv) added 339,646,941 warp and 10,667,210,751
thread instructions at 2.376 ms. These samples cover different source
versions and draws from the compressed forecast result.

### Observer imports and response eligibility

All twelve fresh allocations through job 9585288 matched every slot, including
the inactive rows and the 67 tracker fields. The best two new means were very
close. [Incoming offers](l39incoming.csv) gave 14.142 ms over 58 turns,
14.606 ms over 47 fully active turns and a 15.841 ms peak. It combined
conditioned owner selection, a shared SELF offer, early Prompt checks and
response eligibility. [Progress before response](l40portincoming.csv)
kept the owner changes and evaluated the progress test first. It measured
14.134 ms over 57 turns and 14.422 ms over 36 fully active turns. Its peak
was 16.243 ms. Neither job needed a post-opening forecast repair.
The pair ranges overlap and the deals differ.

Incoming offers averaged 3,127 additional events with 2,896 mapped to bodies,
164,219 mapped array operations and 23.19 billion logical results. The second
job averaged 3,196 additional events, 2,956 mapped, 170,370 operations and
22.77 billion results. Its wall-based event budgets for a millisecond are
226 at the mean, 242 on the slowest turn and 189 at the lowest allowance.
These estimates hold the work mix fixed. The same mean rate gives 12,054
mapped operations or 1.61 billion logical results.

Keeping only four concealed positions in conditioned offers measured
14.393 ms overall in [the separate outer trial](l40dedouter.csv).
Deferring duty work until the ordinary winner was known proved expensive
at 15.206 ms in [the separate duty trial](l39demand.csv).
[Pallas response windows](pallasl40window.csv) averaged 2.199 ms.
The turn 40 response commit cost 71.5 µs against 65.2 µs on the earlier repeat.

### Packing and reservation checks

[Shared candidate positions](l39aligned.csv) ran the exact integrated code
from `8d5f61e6` in 14.677 ms overall and 14.994 ms over 42 fully active
turns. The earlier [packed trial](l39boards.csv) averaged 14.459 ms and
its [repeat](l39boardrep.csv) averaged 14.930 ms with only 15 fully active
turns. The direct [reservation reduction](l39reserve.csv) gave 14.644 ms
overall and 14.928 ms over 45 fully active turns. On turns 2 through 40
it averaged 15.003 ms against 14.849 and 15.276 ms on the two packed runs.
That spread leaves the change inconclusive.

[The matching trial](l40dedlayers.csv) cut the turn 40 matching operation
estimate from 42,056 to 17,845. Matching events rose from 188 to 590 and
the sum of attributed durations rose from 519 to 987 µs. The overall mean
was 15.734 ms. [The CUDA trial](l40nativetargets.csv) averaged 0.993 ms
and peaked at 1.196 ms. Both still used all 1,024 games together.

Job 9585260 exhausted memory in a separate projection diagnostic after
profiling. The independent replay did not run. Its summary row records the
failure and omits all timings. The eleven other new jobs passed the
same-deal replay, every slot and the ordered tracker hashes.

### Counts for packed candidates and shared permissions

Ten more trials passed the independent control, all 67 tracker fields and
inactive rows. The [compressed forecast repeat](l39bothrep.csv) measured
14.810 ms overall and 15.079 ms on 50 full turns. Its earlier 14.222 ms
mean came with only 16 full turns. On turns 2–16, the repeat measured
14.806 ms against 14.119 ms on the first draw. Both avoided post-opening
repairs. [Sharing confirmed observer jobs](l40carryobservers.csv) gave
14.315 ms overall and 14.545 ms on 48 full turns. [Earlier permissions](l40dedpermissions.csv)
gave 14.306 and 14.426 ms with 31 full turns. Turn 40 supplier work fell
from 412 events and 1,218 µs to 320 events and 1,027 µs. The
[projection combination](l40portboardmix.csv) measured 14.287 and
14.559 ms on 48 full turns at 3,359 extra events per turn.

[Job 9585514](l39boardcount.csv) supplied an independent hardware sample
of the original packed candidate trial. Both counter runs reproduced turn
40 with all 1,024 games active. The plain run recorded 52 graphs and 12
direct launches, 153,625,558 warp instructions and 4,575,630,211 thread
instructions. The tracked run recorded 141 graphs and 158 direct launches,
2,834,593,848 warp instructions and 78,741,469,912 thread instructions.

On that turn the paired wall difference was 15.498066 ms and the
[profile](l39boardcount-work.csv) showed 3,514 extra events. Net hardware
work was 2,680,968,290 warp instructions and 74,165,839,701 thread
instructions. At the observed cost per instruction, the corresponding
1 ms allowances are about 173 million and 4.79 billion respectively.
This sample describes one turn. The 188,540 mapped array operations on
the same turn count a different unit.

### Combined response checks and repeatability

The eleven trials through job 9586323 matched the full independent
reference, including padded lanes. The exact shared candidate and
forecast code from `6df51402` ran at [14.477 ms overall](l39combined.csv)
and 14.726 ms over 47 fully active turns. Adding early response checks
gave [14.201 ms overall](l39joint.csv), 14.492 ms on 50 full turns,
a 15.962 ms peak and 3,186 additional events on average.

[The observer import repeat](l39inrep.csv) gave 14.509 ms overall and
14.832 ms over 38 full turns. The original trial averaged 14.142 and
14.606 ms. The repeat used 23.16 billion logical results per turn
against 23.19 billion previously, with no post-opening repairs on either
draw. Differences of a few tenths of a millisecond between fresh draws
need further evidence.

[The direct role certificate trial](l40portcertified.csv) used 19.40
billion logical results and took 14.304 ms. [The packed permission
trial](l40dedpacked.csv) averaged 157,763 mapped operations and took
15.025 ms. Neither count alone predicts added wall time.

### Conditioned supplier questions and count thresholds

Job 9586817 (`l40dedlimited`) restricted the ordinary supplier path for
conditioned hands. All 54,238 actions and all 67 public fields agreed with
the independent replay. The three differences averaged 13.865, 13.837 and
13.893 ms. The 49 fully live turns averaged 14.117 ms. The comparison
with `l40dedcross` at 14.195 overall and 14.623 full uses different deals.
The fastest run still used 3,214 extra events per turn, 169,915 mapped
operations and 19.08 billion logical results. At its observed cost the
1 ms budget is about 232 events or 12,255 mapped operations.

Count thresholds improved 47 common full turns from 14.726 to 14.251 ms
in `l40portheldcount` with cached waits. The two other combinations
`l40portnewcount` and `l40portjointcount` both removed launches and had
higher full-turn costs than their parents on the common turns. The progress
filter itself repeated at 14.402 ms full in `l39portrep`, close to the
original 14.422 ms. Pallas `pallasl40noclaim` took 2.206 ms overall.
Sharing prerequisite checks increased owner projection time on turn 40.

### Reused Prompt permissions and active owner histories

`l40dedrights` checked 54,202 decisions with 40 full turns at 13.889 ms.
Its three whole-game means were 13.643, 13.598 and 13.612 ms. The direct
parent `l40dedfast` measured 14.495 overall and 14.856 full. The permission
variant used 3,136 added events, 154,814 mapped operations and 18.14 billion
logical results per turn. The observed wall budgets for 1 ms were 230 events
on average, 240 on the slowest turn and 207 at the most costly mix.
`l40portallmix` reached 13.635 overall and 13.953 full, including one
17.767 ms peak. Its turn 40 projection took 1,726 µs versus 2,212 µs on
`l39allow`. Exact repeats of both variants use separate deals.

The shorter 26-turn fully active window in `l40carrydirect` averaged 13.851 ms.
`l39limitrep` repeated the conditioned supplier change at 13.922 overall
and 13.965 over 30 full turns. The exact integrated response filter
`l39observers` averaged 13.922 overall and 14.028 over 22 full turns.
`l39nested` and `l39physicalsets` exhausted memory compiling the tracked
step. Neither produced a usable timing.

The [projection census](l39rolecopy-positions.csv) comes from a separate
diagnostic after the measured replay and independent check in job 9586757.
It covers all 1,024 committed games at each of 58 boundaries. Speculative
readers are outside this census. At most 19,095 active records contributed
to 14,147 active observer–owner pairs, using independent maxima. At most
11 pairs had over four records, five had over eight and one pair reached
13. No holder had over four live focus records. Longer histories remain
legal and require complete handling.

The two hardware samples for `l39portcount` agreed with the replay and event
counts on turn 40. All 1,024 games were active at 14.182165 ms added.
Plain used 52 graph and 12 direct launches with 153,626,701 warp and
4,575,659,700 thread instructions. Tracked used 138 and 178 with
2,649,218,805 warp and 74,756,753,170 thread instructions. The differences
were 2,495,592,104 warp and 70,181,093,470 thread instructions. At this
turn's mix, 1 ms corresponds to about 176 million and 4.95 billion.
Of the 3,153 additional stream events, 2,911 mapped to 166,850 compiler
operations with 22.986 billion logical results.

### Ordered histories and fresh repeats

The four-record owner layout in `l40portquarters` used one prefix count
and a separate pool for longer histories. Job 9597770 checked 54,265 actions
across 60 turns. The three pairs added 13.542, 13.437 and 13.482 ms.
The 43 full turns averaged 13.931 ms, with a whole-game mean of 13.487 ms.
Its direct parent `l40portallmix` measured 13.635 overall and 13.953 full.
The parent repeated at 13.572 and 13.929 in `l40portallrep`. The indistinguishable
full costs and differing game lengths make the short layout's benefit uncertain.
The newer layout averaged 3,272 extra events with 3,013 mapped to executable
bodies. Each mapped event represented 55.57 array operations. At this mix,
1 ms allows roughly 243 events, 12,415 mapped operations or 1.19 billion
logical results. The event budgets on the slowest turn and the most expensive
mix were 254 and 218 respectively.

The projection change in `l40portlimited` took 13.795 ms over 29 full turns,
compared to 14.043 and 13.958 on the same turn numbers in the two supplier
trials. It reduced the turn 40 projection from 2,106 to 1,722 µs but added
events elsewhere. `l39limitcount` regressed to 14.394 ms full. The separate
permission repeat `l39rightsrep` had just 16 full turns and measured 13.895 ms
overall. Its turns 2–40 averaged 14.297 ms compared to 13.911 in
`l40dedrights` and 14.900 in their parent. Pallas `pallasl40answer` used
341 extra events and increased the turn 40 response commit to 77 µs.

### Rejected focus and ordered grants

CUDA job 9598517 (`l40nativefocus`) uses a direct grounded focus when
a rejected clue has no applicable stage. The individual pairs added
0.927, 0.948 and 0.966 ms. All 54,288 live decisions and all public
state digests matched on 58 turns. The 49 fully active turns averaged
0.979 ms. The overall mean was 0.947 ms, P95 1.080 and peak 1.127.
Thirty-six turn means were below 1 ms. With 43 extra kernels per turn,
summed device time averaged 902 µs. Plain time averaged 1.913 ms,
higher than 1.890 on `l39physcudawords`. Comparing turns 2–40 gave
0.969 and 0.977 ms added respectively. A repeat matters at this scale.

The portable implementation at `f6d60ef8` was measured in job 9597917
(`l39waitmask`). It verified 54,249 live moves, averaged 13.867 ms and
took 14.128 ms over 40 full turns. On the experimental shared-grant path,
count thresholds in `l39rightcount` and projection in `l40portrights`
gave 14.015 and 14.002 ms full. The projection reduced mapped output
work to 15.55 billion logical elements but still used 3,333 extra events.

### Direct preview reads and proof labels

Job 9598047 combines direct preview reads with unsigned proof labels on the
shared Prompt permission trial. Its three paired means were 13.451, 13.410
and 13.468 ms. Across the first 34 fully active turns it added 13.668 ms.
The independent experiment with the same preview reads and ranked observer
addresses averaged 13.572 ms on those turns and 13.723 across its 45 full
turns. The permission parent gave 13.877 ms over the same first 34 turns.
Deals differ. A new draw with direct reads alone went from 13.736 to
14.387 ms overall. We need repeats before assigning a gain to either change.

The new overall minimum averaged 3,103 net events, 152,131 mapped HLO
operations and 17.71 billion logical results. At unchanged cost the mean,
peak latency turn and tightest per-turn allowances for 1 ms are about 231,
241 and 208 events. The mean corresponds to 11,317 mapped operations or
1.32 billion logical results. These are separate projections.

The smaller cohort graph finally compiled and passed the independent
comparison. Its mean was 13.910 ms, with 14.178 ms for the 50 full turns.
Narrow histories, hidden pair reduction and earlier reader permissions
all lost on their common 29 full turns, adding 14.376, 14.572 and 14.383 ms
against 14.028 for the parent. Narrow histories reduced the turn 40
projection attribution from 1,716 to 1,554 microseconds.

### Observer queues and fresh custom kernel draws

The shared queue in 9598196 reduced logical results from 18.94 to
17.82 billion per turn relative to 9597917. Extra launches increased from
3,088 to 3,186. The mean over turns 2 through 40 was 14.179 vs 14.165 ms.
A single winner per eligible duty and a combined supplier decision also
failed to improve full turn cost. Removing tentative cursor fields in
9598257 saved 14 response events on turn 40 but increased projection time.

CUDA focus handling did not repeat the fastest result. On the first 39
fully active turns, the original, repeat and instrumented draw averaged
0.962, 1.002 and 0.992 ms. In the independent instruction sample for
9598902, turn 40 had 1,023 live games and a paired delta of 1.047343 ms.
Plain used 52 graphs plus 12 direct launches, 153,623,721 warp instructions
and 4,575,546,825 thread instructions. Tracked used 54 plus 56,
461,636,872 and 11,279,991,380 respectively. Both samples matched replay.
The differences of 308,013,151 warp and 6,704,444,555 thread instructions
give a single-turn allowance of 294,090,046 and 6,401,383,840 at 1 ms.
The Pallas transfer averaged 2.181 ms overall. Over the first 31 turns
it took 2.209 vs 2.199 and 2.168 for the two prior grant measurements.

### Original clue order and direct owners

Job 9598469 indexed each observer's relevant records at width 16 with a
complete fallback. The overall mean increased from 13.932 to 14.225 ms.
The shorter plan still produced 18.02 billion mapped results per turn,
against 17.82 billion for its parent. Combining compact evidence and
ranked observation addresses in 9598466 reduced projection work but added
preparation work. Removing duplicate admission checks in 9598504 cut the
mean event count to 3,147 while the first 39 turns after opening averaged
14.256 ms against 14.179 for the parent.

The direct focus trial 9598555 measured 13.571 ms overall and 13.916 on
48 full turns. The sparse side reservation trial 9598436 measured 13.733
and 13.934 over only 17 full turns. Turn 40 projection accounted for
3.02 and 3.01 billion logical results, respectively. Its effect on the
rest of each turn needs a fresh measurement with direct preview reads.

### Delayed reads and matching compiler limits

Deferring actor history selection until an actual alternative was requested
gave 13.961 ms overall and 14.239 on 43 full turns. The sparse observer
trial and the settled focus trial added 14.060 and 14.025 ms overall.
Neither beat direct preview selection. Job 9598165 reached its time limit
during compilation of the tracked step. The smaller isolated graph for
moving a chain of cards did not yield a measurement in the full program.

### Direct owners and forecast packets on 19 December

Job 9600000 combined direct owner reads with sparse side evidence and
reduced the turn 40 projection attribution from 2,045 to 1,247 microseconds
relative to 9598047. Its three mean deltas were 12.692, 12.814 and 12.768 ms.
All 48 fully active turns averaged 13.215 ms. The mean, slowest turn and
tightest wall allowances are 244, 262 and 223 extra events at the observed
cost. The mapped mean of 150,719 HLO operations and 14.84 billion logical
results gives separate estimates of 11,814 operations or 1.16 billion
results per millisecond.

The forecast packet in 9599928 averaged 12.948 ms overall and 13.170 ms
across 37 full turns. Over those same first 37 turns 9600000 averaged
13.277 ms, and the packet parent averaged 13.528 ms. On turn 40,
preparation took 2,659 vs 3,109 microseconds for the parent while
projection stayed near 1,370. Fresh draws have different games and
different fallback rates. Both leaders warrant repeats.

The independent turn 40 hardware sample in 9598815 matched 1,024 active
games and took 14.816660 ms extra. Plain used 52 graph and 12 direct
launches, tracked used 160 and 168. Net instructions were 2,277,811,534
warp and 62,848,572,093 thread. That gives a same-mix allowance of
153,733,131 warp or 4,241,750,306 thread instructions in 1 ms on this turn.
The greedy matching trial 9599949 exhausted memory compiling the tracked
call. Its smaller isolated graph gave no end-to-end measurement.
