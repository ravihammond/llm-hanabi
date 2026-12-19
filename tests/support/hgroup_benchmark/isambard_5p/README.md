# Five-player HSM time on Isambard

## JAX and Pallas on `train`

Five-player GPU training keeps a compact clue ledger between moves. The
selected action determines which hands need deductions. A real clue can
require every observer, while a hypothetical clue can ask just the giver.
Unoccupied rows in the batch take alternative clue questions. The tracker
shares response evidence between the preview and the actual move, then
publishes the full ledger and all observer fields on request.

On a CPU laptop, run `uv run verify-hgroup` without any extra flags. Each
standard five-player move rebuilds the private index from the public state
and runs the training transition with Pallas interpretation. The first
compilation can take several minutes. Other player counts and general CPU
batches keep the bounded JAX implementation.

### Selected measurement on 19 December 2026

[Isambard job 9635912](pallasl40dedchronocross.csv) ran the selected implementation
on one GH200 with JAX 0.4.33 and a fixed five-player MaxEnt IPPO policy. The
1,024 random deals used seeds 239983616 through 239984639. All games
finished once, with 54,271 live moves. Finished games stayed frozen.
The independent replay matched the actions, outcomes, feedback and all
67 public tracker fields on every turn, including frozen games.

| Synchronized turns | Count | Mean plain | Mean tracked | Mean added |
| --- | ---: | ---: | ---: | ---: |
| All 1,024 games active at the start | 27 | 1.944 ms | 3.417 ms | 1.473 ms |
| Complete batch through the final move | 59 | 1.882 ms | 3.415 ms | 1.534 ms |

The complete batch took 111.014 ms plain and 201.513 ms tracked, adding
90.499 ms. The CSV records seconds for all three alternating pairs after
full rehearsals. Each difference covers the entire synchronized call.
The all-active means for the three pairs were 1.471, 1.462 and 1.486 ms.
The number of all-active turns depends on the deals. Close results on
different deals do not establish a repeatable speed difference.

Selection used the mean added time while all games were active. Job
9634654 had a lower apparent mean of 1.426 ms because a plain call took
29.127 ms. Its other two pairs added 1.725 and 1.674 ms.
The slowest plain call during all-active play in job 9635912 took 2.073 ms.

## Reproducing the comparison

The policy used seed 0 of the 14 December four-policy run, with two
512-unit LSTM layers, 5,120 actor rows and raw Hanabi rewards. Its
checkpoint SHA-256 was
`66973f49767bbd7214a411d7a2e286638cfb129025bc6780188d244e46ea5239`.
The tracked call also consumed Follow, Violation, unresolved and overflow.
Each replay restarted from the same deals and action keys. The first and
third pairs ran plain first. The second ran tracked first. Compilation,
warm-up, host collection and profiling were outside the timed calls.

To calculate the all-active overhead in milliseconds, take the mean of
`increment_s` across all rows with `active == 1024` and multiply by 1,000.
Use every row for the complete batch. Times already cover the full batch.

## Archived research

[Earlier timings and readiness reports](https://github.com/ravihammond/llm-hanabi/tree/dd1b45d6f3e7dd8bed010ea22ae6eb140d063ec0/tests/support/hgroup_benchmark/isambard_5p)
remain available in Git history. The research tips are preserved under
the tags `archive/hsm-5p-20261219/train-jax-pallas` and
`archive/hsm-5p-20261219/train-pure-jax`. The production integration
and its timing data are in commit `dd1b45d6`.
