---
status: accepted
supersedes:
  - "0024"
amended_by:
  - "0026"
  - "0027"
  - "0031"
  - "0032"
amends:
  - "0018"
  - "0019"
  - "0020"
  - "0021"
  - "0022"
---

# Forward HSM Replaces Replay-and-Solve Runtime

Training and profiler share a forward classifier over bounded current
`HSMState`. A real selected transition advances that state once. Reconstructing
constraint programs and searching feasible worlds from replay history made the
previous runtime impractical for constrained-RL training. The durable boundary
is current classification, real advancement and explicit operational failure.
[ADR 0032](0032-hsm-uses-a-small-jax-convention-tracker.md) defines the current
array storage, deduction schedule and supplier rules. ADR 0031 forbids complete
interpretation search; four deduction rounds do not certify exact joint cleanup.

## Shared semantic operations

1. `initialize` creates state from real reset authority buffers.
2. `evaluate_actions` classifies requested `[B,A]` actions without creating
   hypothetical persistent states or transitions.
3. `step_selected` freezes the original action verdict, then advances from real
   pre/post authority buffers or initializes an explicitly reset lane.

Training and inspection use these same calculations. Neither Follow nor
Violation denotes an unclassified action; explicit unresolved and capacity
signals cannot become a semantic verdict. Required state insertion is atomic
and capacity failure remains explicit until reset. Public facts still update
when an action violates conventions. New trusted convention evidence requires
the original observer-safe following verdict.

Two-, three-, four- and five-player standard topologies compile with their own
hand sizes and action widths. Within a topology and batch shape, operations
must be reusable across all game identities and histories. Seeds, deck order,
seat order, current arrays and selected actions remain runtime inputs rather
than static arguments or captured configuration. Host code chooses initial
game keys. Initialization, selected updates and diagnostic inspection remain
separate; training does not receive rich inspection results.

The HSM retains current original-card evidence, not replay history or search
state. The profiler may advance a real prefix to reconstruct a boundary. Tests
and offline validation own corpus/deck/seat/chronology and semantic-parity
checks; recorded answers never enter production reasoning.

## Action priorities and Early Game

Minimum Clue Value is a private property independent of final Follow: the clue
gets a new useful card in every surviving local interpretation. There is no
global Minimum Value switch or additional public classification mask. The
transient `actions_available` predicate is true if an authority-legal following
play or a following clue meeting Minimum Value exists. This includes Prompt and
Finesse plays, Save Principle clues and pure Saves. The same action must qualify
across the actor's supported alternatives. Availability uses the complete
relevant catalogue after priority and failure handling, independently of which
actions the caller requested, the public phase or the discard target. Low-value
clues retain their independent Follow/Violation result.

Chop is the occupied lowest-numbered slot without a positive literal clue.
Stable Card ID, age, Trash and retained meanings do not change Chop. Ordinary
public-Trash discard priority remains Trash before Chop, with its established
slot order. Independent duplicate discards are unordered and do not block
ordinary Trash or an otherwise permitted Chop, as distinguished in ADR 0029.
Authority legality, required responses and explicit failure signals still apply.
During Early Game, `actions_available` additionally blocks ordinary Chop
unless the card is already known discardable. Available actions alone do not
block ordinary discards after Early Game.

A required Finesse known by the acting player overrides every competing action,
including ordinary and duplicate discards, known-Trash discards, urgent Saves
and unrelated Prompts, without urgency or endgame exceptions. Among required
Finesse cards, only the highest current hand slot follows. Stable Card IDs carry
obligations through hand movement; timestamps do not order responses. Refusal
preserves the duty and playing one required card preserves other duties.
Prompt-before-Finesse interpretation for one missing connector is unchanged.

Early Game is one public phase bit, initially true. A real discard of a
literally unclued card ends it, including known-Trash, non-Chop and violating
discards. Discarding a positively clued card does not end it; reset restores the
phase. Candidate inspection cannot change it. This lifecycle is public and
survives semantic failure without transferring private knowledge.

## Conditional knowledge and reporting

A delayed focus can depend on an earlier established Play with the required
identity. Retain that focus/supplier relationship and original eligible Stable
Card IDs; independent marginals cannot certify every joint explanation.
Bounded rules preserve unresolved alternatives rather than traversing products
of clue groups. A recipient-possible focus cannot impose a Prompt in an owner
frame where that focus is impossible.

Recipient possibilities remain distinct from giver proof. A potentially matching
card hidden in the giver's hand does not establish Follow without an independent
identity guarantee or another valid clue meaning. Accepting a recipient
alternative neither waives giver evidence nor creates new response obligations.

Selected training carries environment state plus bounded HSM state, calls the
batch-native selected operation once and exposes acting-player Follow,
Violation, unresolved and overflow metrics. RCPO consumes the violation mask.
Boundary inspection advances its real prefix, then makes one shared catalogue
call. ADR 0026 permits an explicit rich projection of evidence already computed
there; presentation adds no inference.

Profiler selected-rollout timing measures the synchronized HSM call with
physical advancement outside its timer. Complete-turn benchmarks separately
include physical advancement and next-boundary preparation. Compilation and
formatting remain separate measurements. Current timing/memory requirements
and their exact scopes live in the
[benchmark guide](../../tests/support/hgroup_benchmark/README.md); older tiny
state and workspace caps do not apply to the accepted array tracker.

Committed profiler corpus entry N denotes seed N for each topology. Offline
validation checks deck order, initial hands, seat order and the Willflame action
prefix against the actual physical environment. Required terminal suffixes are
genuine continued actions, never supplied semantic answers.
