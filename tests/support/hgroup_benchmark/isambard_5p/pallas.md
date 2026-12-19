# Five-player JAX + Pallas experiments

Aim for **200 µs of added wall time per synchronized turn across 1,024 games**
on one Isambard GH200. The first milestone is below 1 ms.
See [algorithm experiments and sources](algorithms.md). The laptop must remain able
to run the tracker on CPU. The [Pallas scorecard](pallas.csv) orders verified
runs by the mean over every turn that starts with all 1,024 games active.
**Every GPU replay must finish all 1,024 games.** Each lane plays its first
game to its terminal action and then freezes. Keep the batch at width 1,024,
record every turn through the last game and report the entire run alongside
the all-active mean. This applies to timing, warm-up, profiling, hardware
counter collection and independent checks. An unfinished run has no score.
The [comparison](README.md#best-verified-fresh-deals)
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

The [completion record](pallas-completion.csv) lists how many games
ended at each step in chronological order. Rebuild it from the locally
retained raw job directories with
`uv run python tests/support/hgroup_benchmark/isambard_5p/pallas_completion.py runs/hsm-5p-optimization-20261217`.
The audit requires the same terminal action turn in every lane across the
independent reference, both rehearsals and all six measured runs. It also
checks that both profiles cover every turn. The current runner saves each
lane's active and terminal flags in both profiles after tracing, bringing
the number of recorded histories from nine to eleven per job. The audit
requires both files when the submitted runner records them. The scorecard
rejects any turn whose active count differs from the terminal record.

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
shape trace retained 173,883,392 bytes before and after the turn.
The follow-up uses explicit program coordinates inside nested loops and
preserves GPU barriers while allowing sequential CPU evaluation. The
[integration job 9628253](portable/pallasl39checked.csv) matched 54,308
moves and the 67 public leaves on all 58 turns, including the inactive
lanes. It added 2.233 ms overall, 2.247 ms across 32 fully active turns
and 2.691 ms at peak. CPU lowering passed for the packed 1,024-row step.
This checks the translation of the complete grid. The laptop replay below
only executes one game at a time.

## CPU and reference checks

The default CPU schedule keeps its bounded workspace. To exercise the
training schedule on CPU, start a fresh process with
`JAX_PLATFORMS=cpu HSM_PALLAS_INTERPRET=1`. On a GPU the same dispatcher
uses compiled Pallas programs. For a small CPU regression use the command
below from the repository root.

```sh
JAX_PLATFORMS=cpu uv run pytest -q tests/src/rl/conventions/h_group/test_pallas_cpu.py
```

The 1,024-row inactive selection and four- and eight-card matching checks
passed. A separate 12-turn single-game check matched the original CPU
control on all 138 returned arrays per turn, including repeated tracker
fields. The unchanged `uv run verify-hgroup` passed all 21 approved games
with zero differences and zero replay errors. These checks cover different
paths from the full GPU benchmark. Keep all verifier sources, comparisons,
replay support and approved data unchanged.

## New draws on 19 December

The [independent repeat](portable/pallasl39paired.csv) measured 2.194 ms
overall and 2.266 ms fully active. [Unique write addresses](portable/pallasl40nativealias.csv)
gave 2.221 and 2.216 ms. Keep that fix for CPU correctness. The donor reuse
trial 9627738 failed Triton lowering. [Corrected reuse](portable/pallasl40stationary.csv)
gave 2.173 and 2.231 ms and still needed repairs on 45 of 59 turns.
[Direct donor writes](portable/pallasl40carryrelay.csv) took 2.261 and
2.286 ms. Its turn 40 trace added 36 copy events, with copy duration rising
from 77 to 160 µs. None improved full-width latency.

## How to read the latest results

[Job 9628112](portable/pallasl39cpu.csv) completed 1,024 games in 59 turns
and 54,210 live moves. It averaged 2.129 ms added when all games were active
and 2.192 ms over the entire run. Different deals change how long every game
remains active. Check the turn counts and repeat on fresh deals before
attributing a difference to code. [Job 9628063](portable/pallasl40dedretire.csv)
skipped deductions for settled hands. It played all 58 turns, averaging
2.209 ms with all games active and 2.160 ms overall.

Several attempts to remove entire kernels moved their work elsewhere.
On turn 40, [combining matching with deduction](portable/pallasl40dedmerge-events.csv)
removed 51 µs of matching, while total SELF and foreign work grew from
294 to 388 µs. [Combining duplicate detection with owner decisions](portable/pallasl40nativefinal-events.csv)
removed 65 µs of copy projection and increased owner time from 205 to
337 µs. [Combined owner planning and publication](portable/pallasl40nativeend-events.csv)
reduced overall extra events from 351 to 323, yet its turn 40 owner kernel
took 387 µs. These changes remain experiments. Current trials target the
decisions that can safely reuse already computed results.

The historical ordinary JAX job 9627790 completed its regular replay,
timings and independent checks before an extra diagnostic failed on the
floating-point legal-action mask. Its scheduled timing is retained. There
is no usable reader census from that job.

## Cost of fallback

Restricting the second projection to eight spare games made the full
deduction branch run on 24 of 57 turns, including initialization. The
32-row integration used it on two of 58 turns. The [eight-row trial](portable/pallasl39skip.csv)
rose to 2.396 ms overall. Keep the complete overflow branch and pursue
eliminating repeated projection through exact reuse. [Reusing packed
decision fields](portable/pallasl40carryparent.csv) reached 2.174 ms
overall and 2.251 ms across 45 fully active turns.

### Eliminating the second preparation

On job 9628372, 64 additional prospective rows reduced sparse repairs to 12 of 58 turns. The integrated job 9628253 needed 48. The new projection still took 2.712 ms across its 26 fully active turns. The turn 40 profile showed about 380 µs spent joining arrays, including 82 µs for a single bank of 16-bit waits. Both jobs matched the independent control on active and frozen lanes. The next trial shares the original ledger by address.

The physical transition trial 9628433 averaged 2.152 ms over the 31 turns
when all games were active. All 1,024 games finished in 57 turns and the
whole-run mean was 2.177 ms. It needs a repeat on fresh deals.

### How often a second calculation was needed

The [forecast census](portable/pallasl39repairlog.csv) covered 54,285
live moves across 56 turns. There were 433 games with a changed response
across 48 turns. Forecasts supplied 428 of them. After the initial turn,
18 games still needed a repair. Forecasting was expensive, adding 2.680 ms
per all-active turn and 2.694 ms across all turns. The [separate question
trial](portable/pallasl39parallel.csv) also lost time. It averaged 2.541 ms
with all 1,024 active and 2.497 ms over all 57 turns.

Job 9628389 completed all timed games, independent checks and standard
profiles. A separate counter collection in this previously submitted job
covered only part of the replay. Its hardware counts are excluded.
Future counter runs collect their sample inside a complete game replay.

### Sharing the ledger between predictions and committed games

[Job 9628720](portable/pallasl39indexed.csv) used one set of immutable
records for both calculations. Joining the remaining arrays cost 213 µs
on the profiled turn, down from 380 µs in 9628372. The measured cost was
2.607 ms over all 41 all-active turns and 2.586 ms over 57 turns. Reject
this version. [Job 9628958](portable/pallasl40nativeclosed.csv) removed
repeated copy checks for an owner and reduced the sampled owner kernels
from 218 to 180 µs. It measured 2.190 ms on 35 all-active turns and 2.166
ms over 57 turns. An independent draw is needed to judge the difference.

### Independent physical transition run

[Job 9629002](portable/pallasl39public.csv) repeated the physical transition
trial on fresh games. The mean added time when all games were active rose
from 2.152 to 2.225 ms over 40 turns. The complete mean was 2.159 ms over 58
turns. [Job 9629012](portable/pallasl40carryanswers.csv) also shared the
response lookup and measured 2.192 ms over 36 all-active turns and 2.155 ms
over 58 total turns. The lower complete mean does not establish an
all-active improvement. The next test combines these changes with early
owner settlement and fewer repeated copy checks.

### Settling observer hands before publication

[Job 9629111](portable/pallasl40dedsettle.csv) handled the final matching
and withdrawal in one pass. Its 27 all-active turns averaged 2.144 ms.
The 58 turns through the last game averaged 2.156 ms, or 125.07 ms in
total. [Job 9629080](portable/pallasl40nativepost.csv) deferred reading
the fifth original card and carried the remaining evidence forward. It
averaged 2.186 ms on 40 all-active turns and 2.151 ms across all 58.
The draws differ, so repeat the faster all-active result independently.

[Job 9629081](portable/pallasl39fused.csv) shared the source addresses
for forecast and committed rows. It reduced sparse recomputation to 14
of 58 turns, yet took 2.466 ms on 45 all-active turns and 2.425 ms
overall. Input preparation still cost 107 µs in 13 operations following
the boundary expansion on the profiled turn. Jobs 9629532 and 9629562
failed to compile on GPU and have no timing.

### Hardware counts inside complete games

[Job 9628999](portable/pallasl39whole.csv) played all 59 turns on every
replay, including the two counter runs. Both matched the saved gameplay
through the final action. The all-active mean was 2.213 ms across 33 turns.
The mean across all turns was 2.198 ms, a total of 129.690 ms added over
54,248 live actions. The separate hardware sample on turn 40 had 1,023
games active. Tracking added 344,253,562 warp instructions and
10,813,862,362 thread instructions on that turn. Those counts describe
that one turn only.

## Full-game measurements and the 200 µs target

[Stripe](portable/pallasl40dedstripe.csv) averaged 2.106 ms while all 1,024
were active and 2.256 ms over 58 turns, 130.843 ms total added. The first
termination occurred on turn 14. The owner completion kernel took 226 µs
on turn 40 compared with 107 µs on the separate split draw.
[Combined deductions, public state and permissions](portable/pallasl39mix.csv)
averaged 2.144 ms over 38 fully active turns and 2.111 ms over all 58.
Both are being repeated. [Job 9629827](portable/pallasl39profiles.csv)
also passed both additional raw profile checks for 11 completed replays.

The scorecard adds the shortfall in µs, the required speedup and proportional
event and visible operation budgets based only on fully active turns.
The [algorithm experiments](algorithms.md) explain the replacements being tested.
Job 9629452 matched game outcomes but failed tracker state comparisons on
turns 4–55. Jobs 9630085 and 9630225 failed GPU lowering. All three are excluded.

### Which pairs does a selected action need?

[Job 9630197](portable/pallasl39demand.csv) used a 25-bit mask to request
the necessary observer and owner pairs. All 1,024 games finished. Its 41
fully active turns averaged 2.124 ms. All 58 turns averaged 2.082 ms,
120.749 ms added over the complete run. It matched every tracker field and
54,202 live actions, including 11 independent or paired terminal schedules.
The turn 40 profile measured 86 µs for the main foreign hand pass and 130 µs
for main role assignment. Its parent 9630102 differed from the independent
tracker on turns 18 and 31 despite matching all live moves. We excluded
the parent and are checking the family for intermittent differences.

The [stripe repeat](portable/pallasl39stripes.csv) cost 2.276 ms on 38
fully active turns and 2.255 ms over 57. The [combined repeat](portable/pallasl39repeatmix.csv)
cost 2.187 ms on 39 fully active turns and 2.164 ms over 57.
Neither reproduced the original low fully active mean. The first
[Hall decomposition](portable/pallasl40dedcores.csv) cost 2.203 ms fully
active and 2.147 ms overall. Jobs 9630472 and 9630630 failed GPU lowering.

## Using a discard's free clue row

[Job 9630578](portable/pallasl39offer.csv) tested a promising legal clue in
the row that a discard leaves free. Only a settled Follow with the required
value can supply a positive answer. Fallback questions still run otherwise.
The extra wave ran on 32 of 57 turns, compared with 46 of 58 on the
[earlier draw](portable/pallasl39mix.csv). The full-width mean was 2.062 ms
over 41 turns, with 2.038 ms over all 57 turns and 116.153 ms total. Its
three all-active paired differences were 2.138, 2.151 and 1.896 ms. In the
third pair the plain mean rose to 2.146 ms from about 1.89 ms, while
the tracked mean stayed close to 4.04 ms. Repeat before drawing conclusions.

[Job 9630416](portable/pallasl40nativerequest.csv) limited role and copy
work to requested hands. It measured 2.107 ms over 43 fully active turns,
2.060 ms over all 59 turns and 121.513 ms total. Its all-active pairs were
2.131, 2.075 and 2.116 ms. All 1,024 games finished with exact replay on
both jobs. The packed-record trial 9630366 changed 499 Follow and 495
Violation decisions, first on turn 6 in lane 896. It has no qualifying time.

## Pre-action calculation and prior physical support

[Job 9630626](portable/pallasl39previous.csv) restored the preceding
Grounded masks and card positions as upper bounds when solving the new
physical boundary. The all-active mean of 2.042 ms covered 47 turns,
with pair means of 2.066, 2.017 and 2.041 ms. All 1,024 games ended by
turn 58. The complete mean was 2.0004 ms, totalling 116.022 ms.
It passed all 67 state comparisons including frozen games.

The earlier version without these bounds failed a second independent
draw. Job 9630627 differed on support in turn 36, lane 273, and on support
and Good Touch in turn 40, lane 517. The physical Grounded masks matched.
The discrepancy is still under investigation. Passing a different draw
does not establish its cause.

## Combining the physical prior with the shorter deduction schedule

[Job 9630749](portable/pallasl39zip.csv) combines the preceding physical
bounds, selected reader masks, early settlement of unchanged scopes, and a
shared projection of visible evidence. The 50 all-active turns averaged
2.0082 ms added, with 2.0134, 1.9817 and 2.0293 ms in the three pairs.
All 58 turns averaged 1.9582 ms added and totalled 113.578 ms. The complete
draw averaged 302 extra events and peaked at 329. All 54,392 live decisions
and the frozen lanes matched the independent replay. The 200 µs target
would require another 10.04× speedup at this all-active mean.

## Independent checks on dispatch and stored evidence

The [second discard trial](portable/pallasl39second.csv) averaged 2.151 ms
over 41 turns with every lane active and 2.097 ms over all 58 turns. The
earlier 2.062 ms result did not repeat. Keeping that shortcut separate
avoids assigning its outlier to the main implementation. Two independent
runs of the compact reader calculation measured 2.1072 and 2.1073 ms with
all games active. [Job 9630822](portable/pallasl39united.csv) added the
shared physical solve and reached 2.065 ms across 43 all-active turns
and 2.023 ms over all 57 turns.

A corrected [packed record trial](portable/pallasl40carryguarded.csv)
bounded the unused shift counts that exceeded the width of an integer.
This draw passed all checks but cost 2.202 ms with all games active.
Another [trial](portable/pallasl40carrywitnesses.csv) without the stage
encoding also passed. That narrows the cause of job 9630366's failure
without proving it on the same hands.

## How the combined changes held up on fresh games

[Job 9630935](portable/pallasl39ziptwo.csv) repeated job 9630749's source
on new deals. All 1,024 games finished. Across 31 all-active turns the
three paired means were 1.946, 1.919 and 1.948 ms, averaging **1.938 ms**.
The complete run averaged 1.965 ms across 58 turns, 113.96 ms total.
The original had 50 all-active turns averaging 2.008 ms. Different game
lengths change which turns contribute. The result needs another 9.69×
for 200 µs. At the measured mix this would correspond to about 33 extra
events or 486 visible compiler operations per fully active turn. The
compiler counts exclude the bodies of the Pallas calls.

[Job 9630940](portable/pallasl39zipoffer.csv) added the discard shortcut.
It averaged 1.957 ms over 48 all-active turns and 1.919 ms over all 57.
The [previous approach](portable/pallasl39again.csv) repeated at 1.968 ms
over 48 all-active turns. Restricting owner reads in that approach gave
[1.971 ms](portable/pallasl39prior.csv) over 47 all-active turns. Neither
comparison isolates a gain from the extra shortcut. The alternative
[decision kernel](portable/pallasl39ruling.csv) reduced the number of
events after deciding hypothetical clues from 22 to 11 on turn 40, yet
still averaged 2.107 ms across 50 all-active turns.

## Integrated on-demand readers

Commit `eacd5ccb` combines retained physical bounds and observer requests
with public card updates. The verifier passed all 21 games without
differences or replay errors. [Job 9631061](portable/pallasl39candidate.csv)
matched the independent reference on 54,269 actions and all 67 state
fields, frozen games included. The 40 all-active turns averaged **1.921 ms**
added across the three paired means of 1.927, 1.922 and 1.916 ms.
The complete 57-turn run added 108.916 ms, or 1.911 ms per turn.
An earlier version of the same algorithm measured 2.008 and 1.938 ms
on two draws. This is the current integration point. The 200 µs goal
still requires eliminating about 90% of its wall time.

An independent [observer experiment](portable/pallasl40nativetarget.csv)
measured 1.935 ms over 46 fully active turns and 1.905 ms across 58 turns.
The active means are close enough to warrant fresh repetitions of both.

## How game length changes the comparison

[Job 9631076](portable/pallasl40nativeclaims.csv) reworked which original
claims each owner reads. Its all-active mean was **1.863 ms** over 26 turns
with paired means of 1.869, 1.843 and 1.878 ms. Across all 57 turns,
54,236 actions and 1,024 finished games it added 109.696 ms, or 1.924 ms
per turn. All checks passed. For 200 µs at this mix, the estimates are
35 events or 503 visible operations, about 9.32× less wall time.

The columns below use complete paired recordings. The shared turns column
is a sensitivity check on the same turn numbers for all three draws.
The ranking uses **all** turns starting with 1,024 active games.

| Job | All active turns | Plain ms on those turns | Tracked ms on those turns | Added ms | Added ms on shared turns 1–26 | Complete mean added ms |
|---|---:|---:|---:|---:|---:|---:|
| [9631076](portable/pallasl40nativeclaims.csv) | 26 | 1.966 | 3.829 | 1.863 | 1.863 | 1.924 |
| [9631061](portable/pallasl39candidate.csv) | 40 | 1.943 | 3.864 | 1.921 | 1.848 | 1.911 |
| [9630996](portable/pallasl40nativetarget.csv) | 46 | 1.920 | 3.854 | 1.935 | 1.831 | 1.905 |

The ordering reverses on shared turn numbers. Repeat each implementation
before attributing its observed lead to a source change.

## Address only the giver of a discard question

[Job 9631155](portable/pallasl39addressed.csv) indexes the source observer
when a question is scheduled. It removes the full intermediate actor bank.
The [terminal counts](pallas-completion.csv) show the first game finished
on turn 14 and the last two on turn 57. All 11 replays completed all 1,024
games. The reference matched on 54,179 live actions and every public field.

The all-active mean was **1.708 ms** (1.709, 1.697 and 1.716 ms by pair).
The full run averaged 1.920 ms, adding 109.418 ms in total. On the same
turn numbers when all games were active in this run, job 9631061 averaged
1.734 ms. Its full run was 1.911 ms. This is a benchmark lead on a short
all-active interval. The size of the apparent gain does not carry through
the rest of the game. At the same all-active cost mix, 200 µs allows about
38 extra events or 534 visible operations. The observed wall time still
needs an 8.54× speedup.

The separate singleton projection trial 9631586 failed GPU lowering on a
mismatch between a Boolean and a 32-bit integer. It has no score.

## Parallel changes to the four deduction rounds

The [new clue calculation](portable/pallasl40dedpairs.csv) uses the five
physical pairs containing the recipient to answer nine directed hand
questions. It averaged 1.985 ms across 44 fully active turns and 1.943 ms
over all 58 turns. [Suppressing unused observer work](portable/pallasl40nativereaders.csv)
averaged 1.983 ms over 48 fully active turns and 1.936 ms over 57 turns.
The [ledger](portable/pallasl40carryledger.csv) and [two-plane response](portable/pallasl40carryplanes.csv)
experiments also matched every game. Both exceeded 1.97 ms on the
all-active measure. None of these four draws establishes a new lead.

## First complete run with two-word scheduling

[Job 9631528](portable/pallasl39segments.csv) matched on 54,267 actions
over 58 turns. It added 109.802 ms in total and averaged 1.893 ms over
the complete batch. The 48 all-active turns averaged 1.938 ms, with
1.964, 1.892 and 1.959 ms by pair. On pair two, plain was slightly slower
and tracked slightly faster. The largest spike was in the *tracked* call
on turn 41 of pair one at 5.455 ms. All samples are retained. The
[profile](portable/pallasl39segments-events.csv) recorded 300 extra
events per turn on average and 323 at peak. To reach 200 µs, the observed
all-active mix would allow about 33 extra events.

[Demand through settlement](portable/pallasl40nativeneeded.csv) took
1.943 ms on 48 all-active turns. The [idle reader trial](portable/pallasl40nativeidle.csv)
averaged 1.989 ms over 49 all-active turns. GPU lowering failed for job
9631896 before a usable run. It retains no score.

## Independent repeats of the deployed calculation and owner projection

The [integrated source repeat](portable/pallasl39replica.csv) measured
1.806 ms over 20 all-active turns and 1.927 ms across all 57. The first
draw measured 1.921 ms across 40 and 1.911 ms across 57. The all-active
plain means were 2.045 and 1.943 ms. Tracked means were 3.852 and 3.864 ms.
Most of the difference in reported overhead is therefore in the baseline.

The [second observer trial](portable/pallasl40nativetargetrep.csv)
averaged 1.925 ms over 41 turns and 1.916 ms over all 57, compared with
1.935 and 1.905 ms on the first draw. Both versions require much larger
algorithm changes to reach 200 µs.

## Combining ordinal scheduling with direct decisions

The [combined trial](portable/pallasl39panel.csv) scheduled only the
requested giver reads and decided the results in the admission program.
It averaged 1.922 ms on 49 all-active turns and 1.894 ms over all 57.
The [sparse update](portable/pallasl39patch.csv) used an inverse map to
select either the original or revised facts directly. It averaged 1.915 ms
over 39 all-active turns and 1.916 ms over 58 turns. The
[repeat of the original-claims trial](portable/pallasl40nativeclaimsrep.csv)
averaged 1.784 ms over 19 all-active turns but 1.926 ms over all 57,
nearly the same complete cost as the first run. The [parallel votes](portable/pallasl40dedballot.csv)
and [shared hand calculation](portable/pallasl40deddirect.csv) both matched
independent replay. Their complete means were 1.934 and 1.991 ms.

The direct-address repeat averaged 1.8073 ms over 23 fully active turns and 1.9269 ms over 57 complete turns. The joint version averaged 1.9312 ms over 45 fully active and 1.9123 ms complete. The frontier scheduler averaged 1.9428 ms over 47 fully active and 1.9129 ms complete. That evidence does not establish a speedup for the new schedule. The rank-slot experiment matched this draw but its initial all-zero header can exceed the valid word shift range. Exclude that encoding from integration.

A four-way test of hand publication, history traversal and ledger encoding finished another 4,096 games. Island measured 1.8957 ms over 34 fully active turns and 1.9040 ms over 59 complete turns. Compact measured 1.9494 and 1.9274 ms, respectively. Weave and FIFO both exceeded 2 ms on fully active turns. Reducing the cost of named kernels did not establish a repeatable reduction in the production step.

The laptop interpreter had a masked-write collision in three clue and witness operations. Padding now writes beyond the valid range under a false mask. Five focused tests and the unchanged verifier passed. A separate CPU replay compared all 71 fields over 256 lanes and twelve physical transitions. The same three changes in [job 9632426](portable/pallasl39lanes.csv) matched 54,268 moves and frozen lanes, with 1.9753 ms added across 30 fully active turns and 116.959 ms added over all 58 turns.

[Woven](portable/pallasl40nativewoven.csv) measured 1.8960 ms fully active and 1.8596 ms complete. Its active pairs ranged from 1.851 to 1.974 ms, so it needs a fresh repeat. The extra census in job 9631957 failed during GPU lowering after its ordinary reference matched 54,274 moves. The diagnostic job is excluded from ranking.

The draw certificate matched all 54,273 moves. It took 1.9810 ms fully active and 1.9465 ms over the complete game batch. The first physical-pair kernel on turn 40 took 17.8 µs compared with 18.5 µs in the interpreter-fix run. At this scale extracting a useful matching fact cannot by itself recover a millisecond. The revision experiment cut several observer passes but added another response and extra copies. Its complete average rose to 2.0610 ms.

The observer rewrite repeated at 1.8901 ms over 45 fully active turns and 1.8543 ms over 58 complete turns. All 54,276 moves matched. **Integration hold for Woven and Wovenrep.** The selected path could read an earlier source mask or its old dependencies for a card without a marked touch. The correction carries the final observed source alongside the original proof. Any descendant needs this correction before promotion, even with exact results on the measured draw. The sparse response job 9633129 encountered an unsupported GPU slice during lowering.

The extra pass for a discard disappeared on 18 of the 41 fully active turns when a spare worker evaluated a promising clue with the selected actions. In the interpreter-fix draw it disappeared on 1 of 30. Different draws give different questions. The new run averaged 1.9328 ms fully active and 1.9085 ms complete. The direct SELF shortcut failed during lowering in job 9633152 and has no measured time.

A separate instrumented replay of [job 9632411](portable/pallasl40nativeimpact.csv) verified every revision over 57 turns. Across 51,200 decisions before the first terminal action, 461 observer revisions affected 374 games. Only 332 revisions changed either the prepared decisions or donor evidence. A sparse algorithm must still handle the peak and preserve any changed proof. The dense response combination in job 9632973 removed the named commit kernel, but its fully active mean rose to 2.0826 ms.

### Sharing observer work and response history

Six fresh draws completed every replay. The quickest fully active mean in this group was 1.765 ms for the scoped reader over 24 turns, with 1.867 ms over 57 turns. The older observer family could substitute a pooled supplier proof for an unmarked visible card. The dedicated CPU case caught this even though the random GPU states agreed. Keep these as measurements only. The corrected reader keeps both the visible and the pooled proof.

The joint update avoided many separate repairs, from 46 of 57 turns for the scoped draw to 9 of 58 for the joint draw. Its wider addressing cost outweighed the savings. The response timeline lowered the sampled commit from 65.3 to 54.3 µs, but left 1.959 ms across 48 fully active turns. These samples do not establish a repeatable whole-turn improvement.

### Corrected observer selection on the training branch

Job 9633288 runs the implementation in `bbcf2bad`. Keep every observer for a real clue. A card play or discard asks for the acting hand from each observer, plus the giver's row when alternative clues matter. A visible card keeps its own evidence even when no role was requested. The CPU interpreter agreed on 256 local games over 12 transitions, all seven focused tests passed and the unchanged verifier passed all 21 approved games.

The 18 turns starting with 1,024 active games averaged 1.996 ms plain and 3.719 ms tracked. The added means of 1.700, 1.710 and 1.760 ms give 1.723 ms overall for this interval. All 54,240 moves finished across 57 turns. The complete run averaged 1.854 ms added or 105.67 ms total. This agrees more closely with the earlier whole-game results than the different lengths of the opening intervals suggest.

In the separate diagnostic job 9632964 the first round left 207,402 of 209,920 SELF requests and 438,481 of 450,880 foreign requests idle over 41 fully active turns. Later rounds still changed support in 10 and 25 cases respectively. Any approach that collapses stages must continue on those cases and preserve changes to evidence even when the final support stays the same.

### How much history is still relevant

Job 9633308 recorded 58 complete turns. Over the 28 fully active turns an average of 30,170 of 32,792 original observer records retained either a factual or an interpreted meaning. Only 769 accepted records had a pending named stage on a surviving Play. Job 9633347 on another draw found 733 over 31 fully active turns. An old reading may still supply evidence for a new one.

Using one free clue slot per discard in 9633347 reduced secondary witness launches to 38 in 56 turns. The corrected parent used 47 in 57. The added means were 1.805 ms over the 31 fully active turns and 1.844 ms over all 56. The uncorrected multi-change trial 9633138 took 2.122 ms over 38 fully active turns and 2.081 ms over 58 total. The turn-40 foreign reader reached 251 µs. Keep the changes separate.

### Update only the observers whose answers changed

The sparse reader in job 9633380 handled 45 updates over 57 turns without using the dense fallback. The fully active interval averaged 1.783 ms added over 38 turns. Its whole-game mean was 1.810 ms, with 103.14 ms total. Job 9633451 also restricted the original inputs. Its 37 fully active turns averaged 1.804 ms added and the 58-turn mean was 1.811 ms. Neither draw establishes a win from the extra input change.

Packing the immutable response labels in job 9633434 saved 5,120,000 bytes of state. The sampled read and write savings were about 8 µs together. Reconstructing the fields cost approximately 24 µs. Its 31 fully active turns averaged 1.954 ms and the whole run averaged 1.926 ms over 59 turns.

### Two full replays of the response queue

The sampled commit cost was 52.6 and 52.1 µs in jobs 9633292 and 9633470, down from 65.2 µs on the corrected observer implementation. The repeat averaged 1.875 ms over 44 fully active turns and 1.842 ms over all 58. It spent 106.85 ms on the tracker. More expensive preparation offset some of that reduction.

A separate index trial in 9633490 computed ten eligibility masks together. Each stage voted for active, historical and provisional permissions in one word. The five alternatives then voted on two independent five-by-five identity grids. That preserved the veto from a Save sharing an identity with a Play. The sampled index work fell from 73.7 to 66.0 µs. Across 48 fully active turns it averaged 1.850 ms added, with 1.831 ms over all 56 turns. The test covered 54,304 live moves.

The joined numerical trial 9633368 passed its random draw, but an independent local comparison found 16 changed deferred support entries on partial queries when the same shortcut was reused. Keep the complete assignment for those entries.

### Borrowing selected clue rows

When a game has no selected clue, its vacant row can answer a question for a different game. Restore only that answer to the original discard. All 57 turns finished in job 9633498. It needed the separate witness program on two turns, down from 47 in 57 for 9633288. But the cost of gathering extra observer information left it at 1.902 ms over 48 fully active turns, with 1.887 ms over the whole run. This motivates using original game addresses for every historical lookup.

Sharing permission tests for revealed cards in 9633564 kept all 54,226 moves correct. Its fully active interval averaged 1.817 ms over 30 turns, with 1.852 ms over all 57. Its whole-game performance was close to the parent. Job 9633338 reached its scheduler limit during rehearsal and has no eligible timing.

### Revising individual observers

A response can change one observer's view while all other readers still agree with their stored results. Job 9633724 recalculated only the changed observers, retaining each physical seat's original evidence and deductions. It used this path on 43 of 58 turns. Above 40 readers or with stale premises, the complete calculation remains available. At 1,024 active games it averaged 1.808 ms over 44 turns. The complete run averaged 1.796 ms. The earlier version and its repeat measured 1.783 and 1.823 ms over 38 active turns each. A separate combination in 9633725 brought the active event count down to 275.5 on average but still cost 1.815 ms over 46 active turns and 1.797 ms across all 57. All matched the independent reference.

Judging all five clue interpretations together in 9633711 took 1.851 ms over 48 fully active turns and 1.813 ms over 58 turns. Counting just the programs with an HSM name on turn 40 already gives 1,083 µs. A 200 µs budget requires changes to the owner and deduction passes too.

### Full-width ranking and wait evidence

[Job 9633773](portable/pallasl40nativecharged.csv) averaged 1.700 ms over all 20 turns starting with 1,024 active games. It finished 54,193 decisions in 57 turns. The added total was 103.900 ms and the complete mean was 1.823 ms. It used 294.3 additional events per fully active turn. At that mix, 200 µs would buy about 35 events. On the same turn numbers in a different completed draw, [the parent reader](portable/pallasl40nativecleanreader.csv) averaged 1.653 ms. The new ranking alone does not establish a faster implementation.

[Job 9633789](portable/pallasl39fifo.csv) measured the demand for wait evidence during an untimed full replay. Of 47,374 stored observer records on an average fully active turn, 21.8 contained a supplier or a waiting attempt. The maximum was 53 records across all games and two in one reader. Keep a complete path for longer histories. These observations only guide the common storage size.

### Using the original ledger to answer hypothetical questions

[Job 9633997](portable/pallasl39directrows.csv) kept actual clues at their original positions and filled spare rows with the questions needed for discards. Every question used the original game address for clue history and retained its own working evidence. It averaged 1.704 ms over 26 fully active turns and 1.778 ms over all 57, with all 54,223 decisions matched. The earlier version that gathered the ledger averaged 1.902 ms on 48 fully active turns and 1.887 ms overall. These are different draws.

[Job 9633895](portable/pallasl39epoch.csv) avoided a ledger write when all incoming waits agreed with the stored values. A single changed observer still triggered a full copy. The two writes took 42 µs on turn 40. Fully active timing was 1.896 ms across 48 turns and whole-game timing was 1.879 ms over 56.

### Share observer hands until the final reader is known

[Job 9634059](portable/pallasl40nativesplice.csv) selected prior and revised evidence at the final handoff. On turn 40 a single 33 µs program replaced three donor gathers and a patch that together took 60 µs. The 45 fully active turns averaged 1.782 ms and all 57 averaged 1.769 ms. The 1,024-game path needs an independent repeat. Small batches that split across tiles must keep their original dimensions.

[Job 9634098](portable/pallasl39ranks.csv) tested the [rank-prefix method](algorithms.md#which-readings-can-consume-an-entire-side-card). All 54,330 decisions and their states matched. Its 1.859 ms over 49 active turns and 1.820 ms over the full 58 were slightly slower than the original judge on a different cohort. Leave this variant experimental.

### How often does a reader need a full history?

[Job 9634264](portable/pallasl40carrycandidatepages.csv) counted an average of 50,097 stored observations per turn with all games active. Only 34 were waiting for a response. A reader could still have three waits, so a two-entry queue needs a way to handle overflow. Fully active timing was 1.812 ms over 47 turns and whole-game timing was 1.784 ms over 57.

[Job 9634270](portable/pallasl39directrepeat.csv) repeated direct question rows, with 50 fully active turns averaging 1.816 ms. The mean over all 57 was 1.796 ms. Both runs spent about 1.49 ms in extra device work per complete turn. Different first terminal times account for part of the gap between their fully active figures.

[Job 9634258](portable/pallasl40nativebraid.csv) reduced sparse repairs to three turns. Preparing the version information consumed the savings on this draw. Mean added wall time was 1.796 ms over 42 fully active turns and 1.807 ms over all 57.

### Spend unused clue rows and defer copying until the recipient is known

[Job 9634513](portable/pallasl40nativetransfer.csv) resolved each observer's source before moving its evidence. The 29 fully active turns averaged 1.697 ms added. The complete 56 averaged 1.778 ms, totalling 99.592 ms. It checked 54,211 decisions and the frozen padding. At this workload, 290 extra events per fully active turn would have to fall to about 34 at unchanged cost to meet 200 µs.

[Job 9634523](portable/pallasl39duet.csv) assigned unused rows to hypothetical questions without copying the observer ledger. It averaged 1.735 ms added over 44 fully active turns and 1.734 ms across all 58. The 258 extra events per fully active turn still consumed 1,472 µs of device time. Reducing the number of launches alone gives an incomplete picture of the cost.

### Reuse the selected observer directly in spare clue rows

[Job 9634528](portable/pallasl39inheritance.csv) combined the deferred donor handoff with spare question rows. Mean added wall time was 1.7085 ms across 45 fully active turns and 1.7066 ms across all 57. All 54,247 live decisions and the frozen states matched. Added GPU work averaged 251 events and 1,444 µs with all games active. The [earlier version](portable/pallasl40nativecleanreader.csv) used 295 events and 1,542 µs with all games active on a separate draw.

[Job 9634524](portable/pallasl39cold.csv) used two frequently accessed wait entries with a complete fallback. It added 1.887 ms over 31 fully active turns and 1.895 ms over all 57. [Job 9634525](portable/pallasl39vectors.csv) used bit scans instead of a donor matrix. It added 1.847 ms over 45 fully active turns and 1.826 ms over all 57. Both lost time despite reducing the amount of work in their target routines.

### Evaluate a hypothetical clue for the observer asking it

[Job 9634570](portable/pallasl39arrow.csv) kept all nine conditioned views for real clues. For discard alternatives it computed the changed recipient hand for the giver and kept the immutable evidence from the original readers. All 54,274 live decisions and the frozen states matched. Fully active timing was 1.643 ms across 28 turns. The complete 57 averaged 1.718 ms and added 97.898 ms in total. Device work averaged 254 extra events and 1,406 µs over the 28 fully active turns. The earlier handoff combination spent slightly less device time averaged over its entire run. Repeat the experiment before attributing the ranking to the change.

### Test whether less matching work improves the whole turn

[Job 9634573](portable/pallasl39core.csv) matched only the prefix that lacked a spare-copy guarantee. It averaged 1.804 ms over 43 fully active turns and 1.792 ms over 57 complete turns. The fully active mean was close to the previous implementation. [Job 9634618](portable/pallasl39summons.csv) repeated the early exclusion of uncontested readers. The repeat averaged 1.839 ms over 48 fully active turns and 1.819 ms over all 57, with 54,259 decisions matched. Neither result supports changing production matching on wall time alone.

[Job 9634661](portable/pallasl40carryindexhandoff.csv) combined focus movement and certificate comparisons across five independent sections of eight records each. The 44 fully active turns averaged 1.723 ms and all 57 averaged 1.734 ms.

## Choosing which hands need chronological reasoning

[Job 9634851](portable/pallasl39arc.csv) restricted the changed donor proof to the giver. The batch averaged **1.504 ms added on 16 fully active turns** and **1.675 ms over all 57** (95.474 ms added). The independent replay matched all 54,187 decisions. An early first terminal makes this a weak basis for comparing late turns. The fully active device profile averaged 252 extra events and 1,327 µs. Scaling that same mix to 200 µs would leave about 34 events. Individual event costs vary substantially.

[Job 9634769](portable/pallasl39heir.csv) resolved owner addresses at the point of use and skipped a foreign reader's chronological walk when no local support, duplicate, supplier, withdrawal or focus ambiguity could change the first import. This averaged 1.669 ms over **48** fully active turns and 1.664 ms over all 58. The profile charged 1,391 µs and 225 extra events per turn across the entire batch. [Job 9634682](portable/pallasl39jointproof.csv) showed a similar result over 45 fully active turns at 1.665 ms. These longer runs support keeping the reader change.

[Job 9634741](portable/pallasl39hall.csv) used nested card sets to settle more exact matching cases. It averaged 1.797 ms over 31 fully active turns and 1.840 ms over all 57. The extra tests cost more than the work they removed.

## A spurious lead from the first plain call

[Job 9634654](portable/pallasl40nativeshared.csv) completed 56 turns and 54,270 legal decisions with matching feedback and state. Its raw 1.426 ms across 32 fully active turns and 1.584 ms over the complete run include **29.127 ms on the first plain call**. The three fully active added means were 0.878, 1.726 and 1.674 ms. The profile measured 1,461 µs of extra device work during fully active play. The timing remains in the scorecard, with no evidence here for promoting the change.

The same job checked which owner views could share a result. Of 447,852 fully active requests, 328,232 repeated an earlier set of roles and focus outputs. Requiring matching claims, receiver, touches and copies left 270,002 requests. Requiring matching support and ground evidence left 29,919. Sharing the smaller answer is a more promising direction.

[Job 9634855](portable/pallasl40dedchronicle.csv) measured 1.626 ms over 35 fully active turns and 1.663 ms over 58 in total. Its three fully active pairs ranged from 1.612 to 1.647 ms. Job 9634854 was excluded after the independent replay found a disagreement in play route identities on turn 2, lane 717.

## Combining giver-only questions with indexed responses

[Job 9634981](portable/pallasl39cross.csv) combined the giver-only clue calculation, prefix ranks for spare workers, response votes and reuse of the previous index. Across 46 fully active turns the three pairs added 1.600, 1.608 and 1.649 ms. Their mean was **1.619 ms added**, with 1.905 ms plain and 3.524 ms tracked. Across all 57 turns the batch took 107.868 ms plain and 200.108 ms tracked, a 92.240 ms difference or 1.618 ms per turn. All 54,335 decisions matched.

The profile averaged 245 extra GPU events and 1,358 µs of extra device work on fully active turns. [Job 9634769](portable/pallasl39heir.csv) averaged 228 events and 1,406 µs. Fewer events alone would have predicted the wrong winner. At the current cost per event the 200 µs target allows about 30 extra events.
