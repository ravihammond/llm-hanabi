---
status: accepted
supersedes:
  - "0024"
amended_by:
  - "0026"
  - "0027"
amends:
  - "0018"
  - "0019"
  - "0020"
  - "0021"
  - "0022"
---

# Forward HSM Replaces Replay-and-Solve Runtime

The production H-Group Semantic Model is a bounded forward convention
transducer. Training and profiler share one classifier over current
`HSMState`; a real selected transition advances that state once.

## Context

ADR 0024 made training and profiler thin clients of a replay-and-solve engine.
That engine retained archive history, reconstructed observer boundaries,
compiled action-local constraint programs, searched feasible worlds, and
projected rich diagnostic evidence. Its runtime and memory cost made the HSM
impractical in the constrained-RL training loop.

The supported workflows need a smaller semantic seam: classify current legal
actions, advance convention state after the one real action, and expose an
explicit signal if bounded state cannot represent the update.

## Decision

`HSMState` stores bounded current card IDs, observer variants, Good Touch facts,
Routes, a public Early Game bit per game, and Capacity Overflow. Literal
knowledge and current board facts are projected from authority. No replay
history or search exists in the runtime HSM.

The HSM has three operations:

1. `initialize` creates current state from reset authority buffers.
2. `evaluate_actions` classifies `[B,A]` action catalogues and returns only
   Follow, Violation, and capacity-overflow masks. Candidate inspection does
   not create hypothetical states or transitions.
3. `step_selected` uses the same classifier for one real action per lane, then
   advances from real pre/post authority states or initializes a terminal reset.

Training and profiler share that forward classifier. `False/False` is the
implicit unclassified result; there is no `Unknown` field. Capacity overflow
is explicit, sticky in persistent state, and cannot be converted into a
semantic classification.

Two-, three-, four-, and five-player standard Hanabi compile separately with
their own hand size and action width. MCVP has no configuration switch or
global clue-classification rule. A private Minimum Value Boolean independently
records whether a clue gets a new useful card in every surviving interpretation.
The transient `actions_available` Boolean is true when any authority-legal
action has final Follow and is either a play or a clue meeting Minimum Value.
This includes Prompt and Finesse plays, Save Principle clues, and pure Saves.
One action must qualify across all surviving actor interpretations. Availability
uses the complete current catalogue after hierarchy and capacity handling,
independently of the requested action IDs, public phase, and discard target.
Low-value clues retain their existing Follow/Violation classification.
Minimum Value adds no persistent state or public classification mask.

Discard targets and checks use one shared calculation. Chop is the occupied
slot with the lowest number among cards without positive literal clues;
Stable Card ID, age, Trash, and retained meanings do not alter it. Known Trash
is a separate knowledge predicate and may overlap chop. A discard follows
only when it targets Known Trash or Chop and respects Trash Before Chop,
subject to authority legality and Capacity Overflow. During Early Game,
`actions_available` also blocks non-known-Trash chop discards. Known-Trash
discards remain exempt, and available actions do not block discards after
Early Game.

Early Game is a public `early_game_active` bit, initially true. Any accepted
discard of a literally unclued card ends it, including known-Trash, non-chop,
and convention-violating discards. Clued-card discards do not end it. The
opening restriction is `early_game_active & chop & ~known_trash &
actions_available`; candidate inspection cannot change the phase. This public
lifecycle replaces the former observer-relative non-Trash-chop boundary.
Other observer knowledge remains private.

Runtime HSM code performs no corpus, deck, seat, legality, chronology, or
semantic-parity verification. Tests and offline validation own those proofs.
The profiler may traverse a real prefix to reconstruct current state, but the
HSM never stores or searches that history.

## Consequences

Selected-action training carries only environment state plus bounded
`HSMState`, makes one batch-native HSM call, and exposes acting-player Follow,
Violation, and overflow metrics. RCPO consumes the violation mask.

Boundary inspection advances its supplied prefix as real transitions, then
makes one `[1,A]` call. ADR 0026 amends the original masks-only report wording
to permit profiler-only explanation evidence retained from that same forward
classification. It still contains no search or explanation solve.

Selected Rollout Timing steps authority outside the timer and measures one
compiled HSM call per synchronized turn. Compilation remains separate.

The CPU performance gate uses ten parallel games: total synchronized compiled
HSM time divided by the sum of their actual action counts must be below
100 milliseconds per game-turn; below 50 milliseconds is preferred. Padded
inactive slots do not increase that denominator. Report batch-call latency
separately, and compare repeated identical workloads with the fixed baseline.
Optimizations must preserve fixed-shape parallel JAX execution without
per-game early exits. Persistent state and compiled scratch-buffer memory
are measured separately from Python and compiler process memory.

Committed profiler corpora map entry `N` to Game Seed `N` for each topology.
They must match plain Hanabi.live Deck Order, initial hands, Seat Order, and
Willflame action prefix. Any suffix required solely to reach raw JAXMARL
terminal must consist of genuine continued Willflame Level-1 actions and be
validated offline.

ADR 0024 remains a historical record of the replay-and-solve architecture and
is superseded by this decision. ADRs 0018 through 0022 apply only where their
presentation choices remain compatible with this forward boundary and ADR
0026's same-call profiler evidence amendment.
