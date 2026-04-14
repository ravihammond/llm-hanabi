# H-Group Hidden-Information Requirements

## Purpose

This document defines what the final H-Group implementation plan must explicitly include in order to handle hidden information correctly.

The goal is not to forbid all internal use of full state. The goal is to ensure that the final learning-facing outputs for each agent are observation-sound.

For this project, the hidden-information issue is resolved only if the implementation plan makes it impossible for the final per-agent convention signals to depend on information that the receiving agent could not observe or infer.

At minimum, this applies to:

- convention legal-action masks
- convention action-loss masks
- convention reward shaping
- convention annotations or injected convention state if they are later consumed by training or policy logic

## Core Requirement

The final plan must state this invariant explicitly:

> For any agent `p`, if two full game states are indistinguishable under `p`'s observation/history, then every convention-derived signal delivered to `p` must be identical across those states.

This is the required observation-soundness boundary.

Using full state internally is allowed only if this invariant still holds at the final agent-facing boundary.

## What The Final Plan Must Distinguish

The final implementation plan must separate these two ideas clearly:

1. internal use of full state for bookkeeping
2. final agent-facing signals that influence learning

The first can be acceptable. The second must be observation-sound.

The plan must not treat these as equivalent.

## Relevant Codebase Facts The Plan Must Respect

The final plan must be grounded in the current repo and must explicitly respect the existing truth/observation boundary.

- Full game truth exists in the Hanabi state object, including true hands, deck, discard pile, fireworks, and knowledge tensors: [env/hanabi_game.py](/Users/ravi/Documents/research/llm-hanabi/env/hanabi_game.py:16)
- Per-agent observations already hide self-hand truth and expose visible/public features through the observation path: [env/hanabi.py](/Users/ravi/Documents/research/llm-hanabi/env/hanabi.py:202)
- Base legal moves are ordinary environment legality, not convention legality: [env/hanabi.py](/Users/ravi/Documents/research/llm-hanabi/env/hanabi.py:239)
- Convention masks already shape learning through the current training path: [src/obl/obl_train/train.py](/Users/ravi/Documents/research/llm-hanabi/src/obl/obl_train/train.py:444), [src/obl/obl_train/train.py](/Users/ravi/Documents/research/llm-hanabi/src/obl/obl_train/train.py:537), [src/obl/obl_train/train.py](/Users/ravi/Documents/research/llm-hanabi/src/obl/obl_train/train.py:969)
- Convention rewards and metrics are currently computed from raw env state and broadcast across agents in the existing wrapper: [src/obl/obl_train/conventions/base.py](/Users/ravi/Documents/research/llm-hanabi/src/obl/obl_train/conventions/base.py:319)

The final plan must take these current realities into account rather than assuming a blank-slate architecture.

## What The H-Group Semantics Require

The final plan must reflect the epistemic target defined by the H-Group docs:

- notes are owner-facing interpretations, not omniscient truth: [docs/h-group/figure-layout.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/figure-layout.md:287)
- notes are updated after each observed action and must remain current: [docs/h-group/figure-layout.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/figure-layout.md:308)
- notes must be filtered through grounded belief, not hidden truth: [docs/h-group/figure-layout.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/figure-layout.md:350)
- clue interpretation must preserve ambiguity where the docs preserve ambiguity: [docs/h-group/clue-interpretation.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/clue-interpretation.md:19)
- Save Principle can intentionally create wrong side notes under Good Touch pressure: [docs/h-group/save-principle.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/save-principle.md:12)
- prompt, finesse, early-game, and tempo behavior depend on evolving note state rather than one-step truth predicates: [docs/h-group/prompt.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/prompt.md:1), [docs/h-group/finesse.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/finesse.md:1), [docs/h-group/early-game.md](/Users/ravi/Documents/research/llm-hanabi/docs/h-group/early-game.md:113)

The final plan must therefore treat the main semantic object as:

- what the owner of a card should currently infer from observation/history

and not:

- what the card actually is in the full state

## Required Architectural Boundary

The final plan must define an explicit information boundary in the architecture.

An equivalent split to the following is required:

- `TruthState`
  - raw env state
  - deck, true hands, fireworks, discard pile
  - stable card identities
  - physical environment bookkeeping
- `PublicState`
  - public board state
  - visible hands
  - clue history / touched structure / public exhaustions
  - other genuinely public consequences
- `OwnerInferenceState`
  - owner-facing grounded possibilities
  - owner-facing convention clauses
  - unresolved ambiguity that the owner must still preserve
- `LearningFacingOutputs`
  - legal mask
  - loss mask
  - reward shaping
  - annotations visible to training or policy code

If different names are used, the same separation must still be present.

The final plan must make clear that `LearningFacingOutputs` for agent `p` are derived from an observation-sound projection, not directly from omniscient truth.

## What Full State May Be Used For

The final plan may allow full state for:

- environment stepping
- card identity allocation and continuity tracking
- public-card visibility bookkeeping
- physical legality that is already part of the base env
- diagnostics, debugging, and offline validation

The final plan must not allow full state to directly determine owner-facing note meaning, final legality classification for an agent, or convention reward shaping for an agent unless the result is provably invariant under hidden-state counterfactuals for that agent.

## Grounded Knowledge Requirements

The final plan must state that the grounded layer is dangerous if it scalarizes hidden truth.

For unknown self-cards, the plan must forbid truth-scalarized fields such as:

- `card_is_playable`
- `card_is_critical`
- `card_is_trash`

when those values are functions of the actual hidden identity of the card.

Instead, the plan must require grounded representations of the form:

- possibility masks
- identity-conditioned public properties
- possibility-set queries
- note-preserving ambiguity structures

The final plan must be explicit that grounded knowledge for unknown self-cards must remain epistemic rather than omniscient.

## Note-State Requirements

The final plan must require that owner-facing notes are functions of:

- public action/history
- visible cards
- clue structure on the card
- publicly derivable eliminations
- other inferences the owner could actually ground

The final plan must explicitly forbid resolving a note from the true hidden identity of the owner's card unless that identity is already justified by the owner's information.

The final plan must also require that ambiguity be preserved wherever the docs require it, including but not limited to:

- `2 Save or Play`
- `Critical Save or Play`
- delayed-play ambiguity
- prompt/finesse ambiguity
- any still-live multi-interpretation clue meaning

A safe plan must treat unresolved ambiguity as part of the intended note state, not as something to collapse using truth.

## Good Touch / Save Principle Requirements

The final plan must explicitly preserve the docs' requirement that Save Principle can create wrong side notes.

The plan must require:

- provisional Good Touch side clauses when the docs call for current wrong side notes
- no permanent collapse of grounded belief from provisional clauses
- later removal of provisional clauses only when public evidence or owner-available inference justifies removal

The plan must explicitly forbid using omniscient truth to clean up provisional notes early.

## Prompt / Finesse / Connection Requirements

The final plan must treat prompt, self-prompt, finesse, and waiting-connection logic as high-risk hidden-information areas.

It must require that:

- current/waiting connection state is updated from justified inference
- unresolved connection ambiguity is preserved when the owner would still be uncertain
- impossibility pruning is based on public contradiction or owner-available inference, not hidden truth

The plan must not allow prompt/finesse state machines to silently use full truth to decide which branch is really intended.

## Final Learning-Signal Boundary

The final plan must name the final leak boundary explicitly.

`legal_actions.py`, `reward.py`, and any wrapper methods that expose convention state must be treated as learning-facing interfaces.

The plan must require that these interfaces consume actor-view-safe inputs.

It is not sufficient for `legal_actions.py` to avoid directly reading `player_hands` if it consumes earlier note state or grounded state that already encoded hidden truth.

The final plan must therefore describe how information is kept observation-sound all the way to:

- legal mask extraction
- loss-mask extraction
- reward shaping
- convention annotations exposed to training/eval

## Reward Delivery Requirements

The final plan must explicitly address reward delivery semantics.

The current code path repeats convention reward and convention metrics across agents. The final plan must not leave this behavior implicit.

The plan must either:

- prove that any convention reward or metric delivered to multiple agents is public-sound for every recipient

or:

- switch convention shaping to actor-only delivery

If the plan cannot justify shared convention shaping rigorously, actor-only shaping is the safer default and should be the default plan.

The same requirement applies to any convention metrics or annotations that are exposed broadly.

## Required Failure Modes The Final Plan Must Guard Against

The final plan must explicitly account for at least these concrete failure modes:

- collapsing chop-focused play/save ambiguity to the true card
- grounded booleans silently encoding actual hidden identity
- prompt/finesse waiting state choosing a branch from omniscient truth
- provisional Good Touch notes being removed because the engine knows the real card, rather than because public evidence justified removal
- convention reward or metrics acting as a side-channel for non-acting agents

A plan that does not explicitly guard these cases is incomplete on hidden information.

## Required Milestone Changes

The final implementation plan must reflect this issue in the milestone structure, not just in general prose.

At minimum:

- the grounded-knowledge milestone must explicitly forbid truth-scalarized hidden-card fields
- clue-interpretation milestones must explicitly require ambiguity preservation and must forbid resolving owner notes from hidden truth
- prompt/finesse milestones must explicitly require inference-safe connection updates
- the legality/reward integration milestone must explicitly define actor-view-safe extraction and reward delivery semantics
- the testing milestone must explicitly add hidden-state invariance coverage

## Required Testing

The final plan must add a dedicated hidden-information test layer.

That test layer must:

1. hold agent `p`'s observation/history fixed
2. vary hidden full-state facts that `p` cannot distinguish
3. assert that every convention-derived signal delivered to `p` is unchanged

The final plan must require this for:

- legal masks
- loss masks
- convention reward shaping
- convention annotations visible to training or policy logic

Representative test families that must be included:

- ambiguous save/play cases
- delayed-play ambiguity cases
- prompt/finesse ambiguity cases
- Save Principle provisional wrong-side-note cases
- early-game forced-tempo cases
- reward delivery / broadcast cases

## Required Relationship To Existing Code

The final plan must acknowledge that the current codebase already computes convention masks and rewards from raw state in the legacy path.

That existing behavior is part of the reason this issue must be made explicit in the new plan.

The rewritten plan must therefore say how the unified path improves or constrains this boundary rather than silently inheriting the same risk.

## Final Standard

The final implementation plan is acceptable on hidden information only if it does all of the following:

- states the observation-soundness invariant explicitly
- defines a clear truth/public/inference/final-output boundary
- forbids hidden-truth collapse of owner-facing ambiguity
- prevents grounded-state scalarization from encoding hidden identity
- treats legal masks, loss masks, rewards, and annotations as learning-facing leak boundaries
- defines safe reward delivery semantics
- adds explicit milestone changes for these requirements
- adds hidden-state invariance tests that can actually catch violations

If any of those are missing, then the plan is still incomplete on the H-Group hidden-information issue.
