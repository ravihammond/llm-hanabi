# H-Group runtime contract

The production H-Group Semantic Model (HSM) is a topology-specialized,
batch-native, bounded forward classifier. [ADR 0025](../adr/0025-forward-hsm-replaces-replay-and-solve-runtime.md),
as amended by [ADR 0026](../adr/0026-profiler-retains-forward-explanation-evidence.md),
governs this contract.

## Interface and shapes

`HSM.initialize(authority_state)` creates one `HSMState` lane from each reset
authority lane.

`HSM.evaluate_actions(state, authority_state, action_ids, legal_mask)` accepts
action IDs and legality with shape `[B,A]`. It returns `HSMClassification` with
three Boolean masks of the same shape:

- `follows`
- `violations`
- `capacity_overflow`

The narrow candidate interface returns masks only. It creates no candidate
authority state, candidate `HSMState`, witness, or search result. The installed
profiler may retain bounded explanation evidence from the same private
classification call; that projection is not a training or package result.

`HSM.step_selected(state, authority_before, authority_after,
selected_action_ids, selected_legal, reset_mask)` accepts one real selected
action per lane and returns `HSMUpdate`:

- `next_state`
- selected `follows[B]`
- selected `violations[B]`
- selected `capacity_overflow[B]`

Training and profiler call this same classifier. The selected classification
uses only the pre-action HSM and authority state. The post-action authority
state is used only to advance persistent convention state after the real
transition.

## Classification rules

The public classification has no `Unknown` value:

| Follow | Violation | Meaning |
| --- | --- | --- |
| true | false | follows the active Level-1 hierarchy |
| false | true | violates the active Level-1 hierarchy |
| false | false | implicitly unclassified |

Both true is invalid. An authority-illegal or masked action always returns
`False/False`, cannot report a new capacity overflow, and cannot advance HSM
state. A classification is advisory: it never changes authority legality,
the selected action, reward, or environment transition.

## Forward state advancement

`HSMState` contains bounded current facts rather than a history:

- public tokens, fireworks, discards, and Early Game status;
- stable card locations and literal/meaning identity masks;
- clue sources and their card notes; and
- active Save, Play, Prompt, and Finesse routes with bounded prerequisites.

For a legal real action, `step_selected` first computes its classification from
the pre-action state and then folds the real post-action consequences into the
next state. Illegal lanes retain their current state. A terminal auto-reset
lane is initialized directly from its returned reset authority state. Lanes
are independent.

No replay history or search exists in the runtime HSM. There are no archive
generations, replay checkpoints, retrospective solves, feasible-world tables,
hypothetical candidate steps, backtracking, diagnostic snapshots, or
verification passes. Runtime HSM code has no deck/seat verification, action
chronology verifier, corpus validator, or semantic parity harness. Those
checks belong to tests and the external corpus-validation script.

MCVP is absent. It is not a configuration field, stored bit, semantic branch,
or classifier output. Stale configuration input cannot enable it.

## Capacity contract

All persistent storage is fixed-capacity and JAX-compatible. Source and route
capacity exhaustion is explicit:

- the action that would require unavailable storage returns
  `capacity_overflow=True` and `False/False`;
- accepted state records a sticky lane-level overflow bit; and
- subsequent classifications cannot silently treat the lost state as valid
  semantics.

Overflow is operational evidence, not an `Unknown` semantic category. Normal
corpus and training validation requires zero overflow.

## Static topologies

Standard Hanabi compiles separately for each player count:

| Players | Hand size | Action count | NOOP ID |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 20 |
| 3 | 5 | 31 | 30 |
| 4 | 4 | 39 | 38 |
| 5 | 4 | 49 | 48 |

The action count is `2 * hand_size + 10 * (players - 1) + 1`. Code must not
reuse a compiled executable across topologies.

## Training integration

`HGroupTrainingState` pairs the logged environment state with one batched
`HSMState`. `HGroupRuntime.step_selected` makes one batch-level HSM call for
the real selected actions. Its stopped-gradient acting-roster projection
publishes only:

- `is_acting_player`
- `hsm_follow`
- `hsm_violation`
- `hsm_capacity_overflow`

Only the acting roster-player coordinate receives the selected classification.
RCPO consumes `hsm_violation`; no replay, search, profiler report, or diagnostic
state enters the training carry.

## Profiler integration

`uv run hsm-profiler` owns two small workflows.

Boundary Catalogue Inspection resets one Game Seed, advances an explicit real
action prefix through raw JAXMARL and `step_selected`, builds the acting
player's legal mask once, and makes exactly one `[1,A]` profiled classifier
call. The report contains current game state, card-belief meanings, legal
action descriptions, retained rule evidence, classification masks, overflow,
and measured phases. It contains no replay solve, search, hypothetical state,
or candidate transition. Host-only physical card labels are display overlays
and cannot affect classification.

Selected Rollout Timing loads complete committed histories, steps raw
JAXMARL outside the timer, and times one compiled batched `step_selected` call
per synchronized turn. Completed lanes freeze while longer lanes continue.
Compilation is reported separately and excluded from every Timed Turn.

The structured schemas are `hsm-profiler-boundary-v3` and
`hsm-profiler-selected-rollout-v2`. The installed command writes JSON only
when `--json-output PATH` is supplied and always prints the human report.

## Exactness boundary

The HSM trusts the raw authority inputs supplied at its interface. Correct
Game Seed layout, seat mapping, action legality, terminal chronology, and
physical score are independently checked when corpora are authored or
validated. Runtime execution must not duplicate that verification machinery.

The committed 2–5-player profiler corpora have zero observed divergence and
zero HSM capacity overflow. See the [corpus contract](hsm-profiler-preset-game-corpus.md)
for the seed-parity and terminal-tail rules.

## Measured state and latency

The bounded persistent state per lane is 10,789 bytes (2p), 12,194 bytes (3p),
12,763 bytes (4p), and 14,167 bytes (5p). All are below the 15,461-byte
prototype baseline.

On an Apple M3 CPU with JAX 0.4.33, warm selected-action means for batch widths
1, 2, 10, and 1,024 were 0.381, 0.661, 2.217, and 155.777 ms. The directly
comparable 5p accepted-clue measurements improved on the prototype by 9.2%,
6.6%, and 33.2% at widths 1, 2, and 1,024. No comparable latency or memory
regression was observed. Measurement details are in the [timing contract](hsm-profiler-selected-rollout-timing.md).
