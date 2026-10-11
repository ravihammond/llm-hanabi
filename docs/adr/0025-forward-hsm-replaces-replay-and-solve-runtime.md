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

The bounded-propagation kernel runs four fixed simultaneous passes. The shared
selected path first conditions public reveals and moves Stable Card IDs, retains
the existing exact Route-support cleanup, and then propagates compact
relationships and necessary Route conditions. Completed connections are retired
and variants merged afterward, as described in ADR 0027.

The 2026-10-09 performance-refactor clarification preserves both operations:
exact cleanup reclaims unsupported retained explanations, while propagation
adds bounded consequences. The earlier proposal to replace cleanup with
propagation is superseded; four incomplete propagation passes cannot establish
the complete-support result required by the current cleanup contract. Cleanup
overflow retains its existing atomic rollback behaviour.

The propagation kernel itself retains unresolved alternatives and allocates no
hidden-hand or Route-combination axis. It uses eight-observer and eight-record
tiles while keeping games parallel. This is an intentionally incomplete
inference calculation, not a claim that the exact classifier, query traversal,
or support cleanup described below has been removed.

`HSMState` stores bounded current card IDs, observer variants, Good Touch facts,
Routes, a public Early Game bit per game, and Capacity Overflow. Literal
knowledge and current board facts are projected from authority. No replay
history or persistent search state exists in the runtime HSM. Temporary repair
of conditional Clue Groups has the narrow allowance described below.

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
their own hand size and action width. Within one topology and batch shape,
compiled operations must be reusable across every game identity and action
history. Game Seed keys, Deck Order, Seat Order, current state and selected
actions are runtime inputs; they must never specialize an executable through
static arguments or captured configuration values. Host code chooses initial
game keys before invoking compiled training or evaluation. The initializer,
selected-action update and optional diagnostic catalogue remain distinct
operations, with the catalogue excluded from training.

MCVP has no configuration switch or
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
subject to response priority, authority legality, and Capacity Overflow.
During Early Game, `actions_available` also blocks non-known-Trash chop
discards. Known-Trash
discards remain exempt from that opening restriction, and available actions
alone do not block discards after Early Game.

A finesse response established from the acting player's information overrides
every competing action, including discards, known-Trash discards, urgent saves,
and unrelated Prompts, without urgency or endgame exceptions. Among required
finesse cards, only playing the card in the highest current hand slot Follows.
Stable Card IDs
retain obligations through hand movement; no timestamp orders responses.
Refusal alone preserves the obligation, and selecting one required finesse
preserves the others. Prompt-before-Finesse interpretation for the same
missing connector remains unchanged.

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

## Conditional established Play repair

Recipient meanings can include a delayed focus identity only when an earlier
established Play supplies its matching prerequisite identity. Independent card
masks lose this relationship: two individually possible clue groups may demand
different identities from the same connector and have no joint explanation.

The shared promise compiler may therefore traverse a fixed-capacity set of
temporary combinations of retained Clue Group alternatives. Each complete
combination selects one compatible alternative per conditional group, keeps its
focus restriction paired with every remaining prerequisite, and reuses the
existing capacitated matching repair. Candidate choices refer only to original
eligible Stable Card IDs. All prerequisite stages and candidate dimensions
remain represented. Unconditional alternatives retain their inexpensive union.
The same pairing applies to supported Prompt suppliers: a recipient-possible
focus cannot impose its Prompt requirement in an owner frame where that focus
identity is impossible. This reuses the existing Prompt supplier constraints
and candidate order without adding a convention or response obligation.

Semantic Support is the union of support from complete feasible combinations
that satisfy every retained group jointly. Later literal clues, observer guards,
prospective promises, collective identity proofs, and omitted-target redundancy
comparisons must use the same relationships. Independently repairing each group
and unioning its marginals does not establish joint support. A representative
matching is a reusable repair seed, not a replacement for those relationships.

These choices describe retained Route alternatives, not assignments of hidden
Physical Card Identities. They are transient and cannot create Observer
Variants, hypothetical transitions, replay history, a separate belief engine,
or persistent search state. Exhausting the combination capacity reports Capacity
Overflow and must not publish or commit partial support as complete. The
training classifier, selected advancement, owner-frame projection, and profiler
consume the same machinery; presentation performs no additional inference.

Recipient possibilities remain separate from giver proof. In particular, a
possibly matching established card in the giver's own hand cannot establish
Follow unless the giver's knowledge guarantees the required support or an
independent valid meaning justifies the clue. Accepting recipient alternatives
does not waive existing giver evidence or create new Prompt/Finesse obligations.

## Consequences

Selected-action training carries only environment state plus bounded
`HSMState`, makes one batch-native HSM call, and exposes acting-player Follow,
Violation, and overflow metrics. RCPO consumes the violation mask.

Boundary inspection advances its supplied prefix as real transitions, then
makes one `[1,A]` call. ADR 0026 amends the original masks-only report wording
to permit profiler-only explanation evidence retained from that same forward
classification. It adds no explanation solve; any conditional repair is the
same bounded semantic calculation described above.

Selected Rollout Timing steps authority outside the timer and measures one
compiled HSM call per synchronized turn. Compilation remains separate.

For the semantic-correction goal of 2026-10-07, the user waived speed and memory
gates and the associated profiling workloads. That waiver was specific to that
goal. The subsequent performance refactor has its own explicit measurement and
acceptance requirements in
[the performance contract](../research/hsm-performance-contract.md).
The targets in the following paragraphs record the older resource policy.

The previous user-approved target was approximately 30 milliseconds or less per
synchronized HSM turn, especially throughout the complete five-player seed-9
game. This is a soft target: report slower turns individually without blocking
acceptance solely on timing. Retain the mean as additional evidence.
Verify seeds 0 through 9 separately with
`uv run hsm-profiler --num-players 5 --num-games 1 --seed X`, sequentially and
without concurrent heavy workloads. Measure both selected-action and catalogue
calls with all inputs ready before starting and all outputs ready before stopping.
Compilation, raw authority advancement, and host report formatting are
separate measurements. Include the fixed corpus workloads and focused cases
for conditional responses, recipient inference, refusals, and simultaneous
obligations. Report the maximum call duration; a mean over turns or games
cannot conceal a slow turn. Ten-game corpus throughput remains a useful
comparison, using only actual actions in its denominator.

Persistent HSM state must remain strictly below 10,000 bytes per game, and each
selected-action and catalogue executable's temporary runtime buffers must
remain below 600,000 bytes per game. Report actual persistent bytes and
compiled argument, output, temporary, and alias buffer bytes separately from
Python and compiler process memory. Compare identical workloads against the
fixed baseline. Optimizations preserve fixed-shape parallel JAX execution
without per-game early exits. These are acceptance requirements, not a claim
that unmeasured changes satisfy them.

Cold HSM compilation targets approximately 30–40 seconds, measured with
caching enabled and a fresh empty cache directory so no cached executable can
satisfy the measurement. Normal runs retain their shared compilation cache.
Report timing and memory independently for every seed from 0 through 9.
Persistent-state and temporary-buffer limits remain hard gates for every code
change and refactor. Individual-turn and average timing targets are soft.
Cold compilation remains a soft target; report slower compilations without
blocking acceptance. Retain complete timing records and execution-success checks.

Committed profiler corpora map entry `N` to Game Seed `N` for each topology.
They must match plain Hanabi.live Deck Order, initial hands, Seat Order, and
Willflame action prefix. Any suffix required solely to reach raw JAXMARL
terminal must consist of genuine continued Willflame Level-1 actions and be
validated offline.

ADR 0024 remains a historical record of the replay-and-solve architecture and
is superseded by this decision. ADRs 0018 through 0022 apply only where their
presentation choices remain compatible with this forward boundary and ADR
0026's same-call profiler evidence amendment.
