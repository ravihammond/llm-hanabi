# H-Group Convention Injection Audit

## Purpose

This document audits the H-Group convention-injection pipeline in this repository and answers four separate questions in one place:

1. What the current convention system in `src/obl/obl_train` actually does.
2. What the H-Group Level 1 docs in `docs/h-group/*.md` say the system should do.
3. How the `third_party/willflame-bot` reference implements H-Group Level 1-style reasoning.
4. What needs to change to move this repo from the current system to a doc-faithful H-Group Level 1 implementation.

This is intentionally an audit, not an implementation proposal disguised as a summary. The goal is that someone new to this codebase can read this file and understand:

- the current end-to-end pipeline,
- why the current design is not a true H-Group engine,
- what the desired target state really is,
- and what architecture and test strategy are required to get there.

## Scope And Source Of Truth

The scope is deliberately split three ways.

- Current-code truth: `src/obl/obl_train` only. This document treats that folder as the authoritative source for how your code currently works.
- Desired semantic truth: `docs/h-group/*.md`. These docs are treated as the target behavior, exactly as written, with no intentional simplifications.
- Reference architecture: `third_party/willflame-bot`. This is used to understand how a real hand-coded H-Group engine maintains notes, interprets clues, updates state, chooses actions, and tests itself. It is not treated as a code style to copy verbatim.

Target convention scope is H-Group Level 1 only.

## Executive Summary

The current `obl_train` convention system is not an H-Group engine. It is a verifier-and-wrapper system that sits around the Hanabi environment and does three things:

- it classifies the current acting player’s action against one or more small convention-specific predicates,
- it optionally shapes reward from those predicates,
- and it optionally masks the policy or action loss toward those predicates.

That is materially different from what H-Group Level 1 requires.

H-Group Level 1, as documented in `docs/h-group`, is a persistent shared-reasoning system. It requires all players to maintain evolving card notes on all cards in all hands. Those notes must be updated after every observed action, not just when a clue is being selected. Notes must preserve semantic reasons such as `Play`, `Delayed Play`, `5 Save`, `2 Save`, `Critical Save`, `Prompt`, `Finesse`, `Good Touch`, and status fields such as prompt-chain state. The interpretation of one clue depends on prior notes, visible cards, waiting connections, early-game status, chop structure, and future obligation propagation.

The current code does not model that. It has no persistent note state, no per-card semantic memory, no waiting prompt/finesse structure, no turn-by-turn note update pass, no ambiguity preservation, and no general 3/4/5-player reasoning model. Most of the current H-Group-named verifiers are 2-player-only heuristics hard-coded around one recipient, 5-card hands, and a 21-action layout.

If the goal is “every single true convention exactly as documented, without exceptions”, then the current verifier composition model is the wrong semantic center. A correct implementation needs one unified H-Group Level 1 engine with persistent per-card note state and event-driven updates after clues, plays, discards, draws, and turn advances. The existing wrapper/mask/reward hooks can still exist, but only as adapters around that engine.

## Part I: The Current `obl_train` Convention Pipeline

### The actual top-level shape

The current pipeline is built around a small number of files:

- `src/obl/obl_train/conventions/utils.py`
- `src/obl/obl_train/conventions/base.py`
- `src/obl/obl_train/conventions/play.py`
- `src/obl/obl_train/conventions/chop.py`
- `src/obl/obl_train/conventions/gtp.py`
- `src/obl/obl_train/conventions/prompt.py`
- `src/obl/obl_train/conventions/save.py`
- `src/obl/obl_train/train.py`
- `src/obl/obl_train/eval.py`
- `src/obl/obl_train/pipeline_train.py`
- `src/obl/obl_train/proxy_eval/sample_crossplay.py`
- `src/obl/obl_train/proxy_eval/manual_game.py`

The core design is:

1. Build a base Hanabi environment.
2. Build one or more convention verifiers from config.
3. Wrap the environment in `BaseConventionRewardWrapper`.
4. Use the verifier to:
   - shape reward,
   - log convention metrics,
   - optionally mask legal actions before policy sampling,
   - optionally mask action loss targets.

This means conventions currently live at the edge of the RL loop, not at the semantic center of the game state.

### How config flows into the system

The relevant config knobs are:

- `VERIFIER_TYPE`
- `CONVENTIONS`
- `R_MIX`
- `CONV_PI_INJECTION`
- `CONV_ACTION_LOSS_MASKS`

The pipeline layer in `src/obl/obl_train/pipeline_train.py` maps higher-level pipeline YAML fields into those train-time config keys. In practice this is how pipeline experiments decide which convention verifiers are active and how they influence training.

`src/obl/obl_train/train.py` then normalizes the per-convention lists:

- `R_MIX`
  - one tuple per active verifier: `(applies_reward, played_reward, broken_reward)`
- `CONV_PI_INJECTION`
  - one mask mode per verifier for policy action selection
- `CONV_ACTION_LOSS_MASKS`
  - one mask mode per verifier for action-loss masking

If the config provides only one entry but multiple conventions are active, `train.py` repeats that entry across all active verifiers.

### `get_verifier`: what “injecting conventions” means today

`src/obl/obl_train/conventions/utils.py` contains `get_verifier(config)`.

For H-Group-style configs, `get_verifier` does not build one integrated H-Group program. It does this instead:

- reads `config["CONVENTIONS"]`,
- instantiates one independent verifier object per string,
- stores them in a list,
- returns `UnionConventionVerifier(verifiers)`.

For H-Group verifier types, the recognized convention names are:

- `chop`
- `play`
- `critical_save`
- `5save`
- `2save`
- `gtp`
- `prompt`

This is the first major architectural fact of the current system:

- conventions are independent verifier objects,
- they are combined by union,
- and there is no shared H-Group state object that represents notes, waiting connections, clue interpretations, or cross-convention dependencies.

There is also a second architectural consequence:

- if two verifiers conceptually disagree, the current system does not resolve that disagreement semantically,
- it only resolves it operationally through mask composition and final legal-action fallback.

That is good enough for RL steering, but it is not good enough for exact convention meaning.

### `BaseConventionVerifier`: the base contract

`src/obl/obl_train/conventions/base.py` defines `BaseConventionVerifier`.

The contract is action-local:

- `check_convention_applies(state)`
  - returns whether this convention is relevant in the current acting state.
- `get_conv_action_idxs(state)`
  - returns a boolean action mask for the convention’s “core” actions.
- `convention_action_taken(state, actions)`
  - checks whether the acting player selected one of those actions.
- `verify(state, actions)`
  - returns four booleans:
    - `convention_applies`
    - `convention_played`
    - `convention_broken`
    - `convention_action_taken`

The default `verify` meaning is:

- `played = applies AND action_taken`
- `broken = NOT applies AND action_taken`

Several H-Group-named verifiers override this because their authors wanted “wrong hint family” or “wrong discard target” to count as broken even when the base convention technically applies.

That inconsistency matters. The current system does not have one universal meaning for `broken`; it depends on the verifier.

### Action masks: what `IF`, `FI`, `IN`, `IFF` do

The masking system in `BaseConventionVerifier.get_available_actions` and `UnionConventionVerifier.get_available_actions` is a training hook, not a semantic engine.

The practical meaning is:

- `IF`
  - “if this convention applies, remove actions that would violate it”
- `FI`
  - “if this convention applies, restrict to this convention’s action set”
- `IN`
  - “if this convention applies, re-add this convention’s actions”
- `IFF`
  - special union wrapper handling intended for “cannot be broken” style constraints

`UnionConventionVerifier` applies these sequentially across verifiers, then calls `valid_avail_actions` to ensure:

- all remaining actions are still legal actions from the environment,
- and if masking empties the action set, it falls back to the original legal actions.

This is important:

- masking here is a soft RL steering mechanism,
- not a proof that the convention semantics are represented correctly.

### `BaseConventionRewardWrapper`: where the verifier enters the environment loop

`BaseConventionRewardWrapper` in `src/obl/obl_train/conventions/base.py` wraps the Hanabi environment.

On every `step`:

1. It extracts the joint action array.
2. It calls `self.verifier.verify(state.env_state, actions_array)`.
3. It computes one convention reward per verifier from `R_MIX`.
4. It steps the real Hanabi environment.
5. It writes both environment reward and convention metrics into `info`.
6. It returns shaped reward equal to environment reward plus the sum of convention rewards.

Two consequences are easy to miss:

- convention verification happens before the environment transitions,
- the wrapper never mutates or augments the underlying Hanabi state with H-Group notes or memory.

The wrapper records only step-local metrics. It does not maintain a convention state machine.

### Training-time usage in `train.py`

The training loop uses the verifier in two distinct places.

#### 1. Policy-time action masking

Before sampling the actor’s action, `train.py` computes legal moves from the environment and then applies:

- `verifier.get_available_actions(... masks=config["CONV_PI_INJECTION"])`

This means the verifier can prune or bias the policy support before sampling.

#### 2. Action-loss masking

After the step, `train.py` separately computes:

- `verifier.get_available_actions(... masks=config["CONV_ACTION_LOSS_MASKS"])`

This produces a mask used for action-loss logic, separate from the mask used during action sampling.

So the same verifier family affects training in two different ways:

- action-generation support,
- and supervised-style policy loss masking.

### Evaluation and proxy evaluation

`src/obl/obl_train/eval.py` mirrors the same wrapper construction, mainly to get convention-aware evaluation metrics.

`src/obl/obl_train/proxy_eval/sample_crossplay.py` can infer convention settings from policy configs and reconstruct the same verifier/wrapper behavior for cross-play experiments.

`RLConvPolicy` in proxy eval uses the verifier to mask available actions during inference, just like training does.

### Manual game support

`src/obl/obl_train/proxy_eval/manual_game.py` can optionally wrap the environment with convention metrics, but it explicitly errors unless `num_players == 2`.

That is a concrete current limitation, not just an inferred one.

## Part II: File-By-File Audit Of The Current Convention Code

### `conventions/base.py`

This file defines the entire operating model of the current convention system.

What it does well:

- provides a clean verifier abstraction,
- supports multiple conventions at once,
- supports reward shaping and action masking,
- preserves per-verifier stats in `info["all_info"]`.

What it does not do:

- store semantic note state,
- perform post-action updates to belief/notes,
- allow conventions to cooperate through shared persistent state,
- represent ambiguous interpretations,
- model obligations that persist across turns.

This file is the strongest evidence that the current system is a verifier layer, not a H-Group reasoning engine.

### `conventions/utils.py`

This file hardcodes the mapping from config strings to verifier classes.

Architecturally it assumes:

- each convention can be represented by an independent verifier,
- the correct way to combine conventions is union,
- and the right boundary is “which actions count for which convention”.

That assumption is compatible with simple local conventions. It is not compatible with H-Group Level 1, because H-Group conventions interact continuously:

- focus choice affects play/save meaning,
- save meaning affects later prompt/finesse possibilities,
- good-touch constraints affect which clues are valid,
- early-game rules affect whether saves should happen yet,
- prompt/finesse obligations must survive across turns,
- and clue interpretation frequently has to preserve multiple simultaneous meanings.

### `conventions/unit.py`

This is an older convention system unrelated to the H-Group target. It matters only because:

- the base wrapper and union design were clearly built to support small independent conventions of this older style,
- and the current H-Group-named verifiers were plugged into that same framework rather than replacing it with a truly H-Group-specific state model.

### `conventions/play.py`

This verifier is the clearest example of the gap between current behavior and target behavior.

#### What it actually checks

- It assumes one “coplayer”: `(cur_player_idx + 1) % 2`.
- It assumes `HAND_SIZE = 5`.
- It derives focus from the recipient hand by inspecting newly touched cards and chop-like logic.
- It marks a clue as a valid play clue if the focused card is immediately playable on the fireworks.

#### What “applies” means here

`check_convention_applies` means:

- there exists at least one color or rank clue to the other player such that,
- under this file’s focus heuristic,
- the focused card is immediately playable,
- and clue tokens are available.

This is not “play clue” in the doc sense. It is “there exists an immediately playable focused clue right now”.

#### What counts as action taken

In `verify`, any clue action counts as `convention_action_taken`.

Then:

- `played` means “the clue was one of this verifier’s play clues”.
- `broken` means “the acting player gave some clue, but not one of this verifier’s play clues”.

That is much narrower than H-Group semantics. In H-Group, many legal clues are neither “broken play clues” nor “non-play clues”; they might be saves, delayed plays, prompts, or ambiguous play/save interpretations.

#### Main divergences from the docs

- No delayed play clue reasoning.
- No note preservation.
- No ambiguity preservation.
- No integration with save semantics.
- No cross-player reasoning beyond one recipient.
- No multi-turn waiting structure.
- No 3/4/5-player target logic.
- No 4-card hand support.

This file is a direct-play clue detector, not an H-Group play-clue interpreter.

### `conventions/chop.py`

This file models chop as a discard preference for the acting player.

#### What it actually checks

- It looks only at the acting player’s own hand.
- It computes which cards have received any clue.
- It defines chop as the first unclued card under the current hand indexing convention.
- It also computes “known discardable” cards using `state.card_knowledge` and discard/play stack information.

#### What “applies” means here

`check_convention_applies` is true if either:

- the acting player has a chop,
- or the acting player has at least one card whose current `card_knowledge` possibilities are all discardable.

#### What counts as played/broken

Only discard actions matter.

- `played`
  - player discarded either chop or a guaranteed discardable card.
- `broken`
  - player discarded some other slot.

#### What it captures correctly

- “trash before chop” is approximated by allowing known discardables in addition to chop.
- “no chop when everything is clued” is partially reflected because `get_chop_action_idxs` returns no chop slot when all cards are clued.

#### What it misses

- H-Group chop semantics are note-based, not only clue-presence-based.
- The docs define chop as part of a larger shared reasoning system where chop movement, saves, and note state interact.
- This file only reasons from the acting player’s local `card_knowledge`.
- It has no notion of chop movement caused by clues, prompt/finesse side effects, or team-wide save obligations.

So this file is a discard policy constraint, not a full chop model.

### `conventions/gtp.py`

This file models a narrow version of the Good Touch Principle.

#### What it actually checks

For the other player only, it marks clues as “good touch” if:

- none of the touched cards are already played trash,
- and none of the touched cards are duplicates either:
  - elsewhere in the recipient’s hand,
  - or as a fully-clued copy in the current player’s own hand.

#### What “applies” means here

It applies when:

- hint tokens are available,
- and at least one clue is a good-touch clue under this local duplicate/trash test.

#### Main limitations

- It is 2-player-only.
- It does not model the doc-level meaning that all non-focused touched cards should receive `Good Touch` notes and continue to affect future interpretations.
- It does not integrate with save overrides.
- It does not enforce the minimum-clue-value principle.
- It does not represent cases where violating strict good-touch is necessary because save principle overrides it.

It is useful as a filter, but it is not the full Good Touch Principle as documented.

### `conventions/prompt.py`

This file is trying to detect prompt-style clues, but it is built on a 2-player simplification.

#### What it actually checks

- The target is `(cur_player_idx + 1) % 2`.
- Focus is derived from the same basic touched-card/chop heuristic.
- The focused card must be above immediately playable.
- Every connecting lower-rank card must already exist either:
  - as a previously hinted card in the receiver’s hand,
  - or as a fully-clued card in the giver’s own hand.

The file even states the simplification explicitly in code comments:

- in 2P at level 1, there is no player “between” giver and target,
- therefore no finesse logic is considered here,
- only prompted cards qualify.

#### What “applies” means here

A prompt applies if there exists a color/rank clue whose focused card is above playable and whose full connection chain is already supported by prompted or giver-known cards.

#### Why this is not enough

The docs require prompt semantics to carry persistent promise state:

- the team must know which prompted card is current,
- which prompted cards are waiting,
- how the chain progresses after each action,
- what to do if the expected prompted identity turns out different but still compatible,
- how self-prompts behave,
- and how prompts interact with finesse precedence.

This file does none of that. It detects one-step prompt-likeness of a clue. It does not maintain a prompt program.

### `conventions/save.py`

This file contains three independent save verifiers:

- `CriticalSaveConventionVerifier`
- `FiveSaveConventionVerifier`
- `TwoSaveConventionVerifier`

They all share the same structural assumptions:

- only the next coplayer matters,
- `HAND_SIZE = 5`,
- save logic is evaluated locally on that one chop card,
- save meaning is encoded as allowed or forbidden clue actions, not as note evolution.

#### `CriticalSaveConventionVerifier`

What it does:

- finds the other player’s chop,
- checks if it is the last remaining copy,
- excludes rank 5 from this class,
- excludes currently playable chop cards,
- allows either the chop color or chop rank clue as a critical save.

What it misses:

- ambiguity preservation when a chop-focused clue could also be a play clue,
- team-wide save reasoning,
- multi-player target choice,
- note updates for everyone else.

#### `FiveSaveConventionVerifier`

What it does:

- applies only when the other player’s chop is an unplayable 5.
- considers both the chop color clue and rank-5 clue as “save-family” actions.
- counts only rank-5 as `played`.
- counts chop-color as `broken`.

This is closer to the docs, because the docs say 5s must be saved with rank 5. But the representation is still too shallow:

- it judges clue legality,
- it does not create or propagate `5 Save` notes,
- it does not update all players’ notes after the clue,
- it does not handle multi-player strategic interactions.

#### `TwoSaveConventionVerifier`

What it does:

- applies only when the other player’s chop is an unplayable, not-already-played, non-critical 2,
- and that 2 is treated as the only visible copy under the file’s current visibility logic.
- considers both the chop color clue and rank-2 clue as “2-save-family” actions.
- counts only rank-2 as `played`.
- counts chop-color as `broken`.

The biggest semantic mismatch here is with the docs:

- the docs explicitly require preserving ambiguity when a chop-focused clue could mean `Play` or `2 Save`,
- but this verifier has no way to represent “both”.
- it only produces local action classification.

The same problem exists conceptually for critical-save ambiguity.

### Summary of the current convention files

Taken together, `play.py`, `chop.py`, `gtp.py`, `prompt.py`, and `save.py` are not implementing one H-Group system. They are implementing independent local filters that answer questions of this form:

- “does this convention apply right now?”
- “is this clue/discard one of the actions associated with this convention?”

That is a very different problem from:

- “what does the whole table now believe about every card?”

## Part III: How The Current System Connects To Training

### What the RL loop gets from conventions today

From the perspective of PPO/IPPO/OBL training, the convention system currently provides four things:

- extra reward,
- extra logging,
- optional legal-action pruning before sampling,
- optional masking for action loss.

That is all.

It does not currently provide:

- richer observations containing H-Group notes,
- hidden state initialized from note structures,
- convention-state transitions as part of the environment state,
- belief targets derived from H-Group notes,
- or action labels derived from an integrated H-Group engine.

### Why this matters

If the future design aims to “inject” H-Group by shaping the policy while leaving the raw Hanabi state untouched, then the system must still compute the full H-Group semantics somewhere. Right now there is nowhere for that computation to live.

The current wrapper can only score actions against the raw Hanabi state. That is enough for local heuristics. It is not enough for note-driven semantics.

## Part IV: The H-Group Level 1 Behavior The Docs Actually Specify

The docs in `docs/h-group` are not just strategy notes. Taken together, they imply an operational state machine.

### The most important hidden requirement: notes exist on every card

The single biggest requirement comes from `figure-layout.md` and the note-oriented explanations across the docs:

- players maintain notes on every card in every hand,
- notes are semantic, not just identity sets,
- notes update after every observed action,
- notes preserve reasons, not just possibilities.

This implies the target state representation is not optional. H-Group Level 1 requires at least:

- per-card semantic note state,
- per-player perspective state,
- and a post-action update pipeline.

### Focus is a first-class rule

`single-card-focus.md` defines one focused card per clue.

Operationally the focus algorithm is:

1. If no new cards were touched, focus the leftmost re-touched card.
2. If exactly one new card was touched, focus that card.
3. If multiple new cards were touched and one was on chop, focus chop.
4. Otherwise focus the leftmost newly touched card.

This focus is not just a helper for current-step legality. It is the anchor for note interpretation.

### Clues are interpreted semantically, not just syntactically

`play-clues.md`, `5-save.md`, `2-save.md`, `critical-save.md`, `delayed-play-clues.md`, and `clue-interpretation.md` together imply:

- every legal clue has a semantic meaning,
- the primary meanings are play clue or save clue,
- some clues preserve multiple meanings simultaneously,
- and the note written on the focused card must preserve those meanings.

Examples:

- A focused card can be `Play`.
- A focused card can be `Delayed Play`.
- A focused card can be `5 Save`, `2 Save`, or `Critical Save`.
- A focused card can sometimes need to preserve both play and save interpretations.

The current verifier model has no place to store that.

### Delayed play clues are mandatory semantics

The docs say all play clues are potential delayed play clues.

This means the system must track:

- what lower-rank connections are already accounted for,
- whether the target should wait,
- when the delayed clue becomes actionable,
- and when the reasoning should be revised after later actions.

That is already enough to rule out a stateless verifier design.

### Good Touch is note-producing, not just a clue filter

Under the docs:

- non-focused touched cards receive `Good Touch` notes,
- those notes remain relevant for later reasoning,
- save principle can override pure good-touch restrictions,
- and good-touch interacts with focus and clue meaning.

A valid implementation therefore needs to remember which cards were touched for good-touch reasons and let that affect future note updates.

### Save principle and minimum-clue-value principle are global constraints

`save-principle.md` and `minimum-clue-value-principle.md` are not one-step legality tests. They are strategic constraints over the whole table.

The system must know:

- which cards must not be lost,
- whether a clue newly saves or newly plays something,
- whether a seemingly “good” clue is still invalid because it fails minimum value,
- and whether a save should happen now or later.

Again, this requires a global convention state, not just local action classification.

### Early game is a phase, not a one-off predicate

`early-game.md` defines early game as lasting until someone discards chop, and it imposes phase-specific behavior:

- available play/save clues should be exhausted before exiting early game.

That is a persistent game-phase flag. The current system does not track anything analogous.

### Prompts and finesses are multi-turn obligations

`prompt.md` and `finesse.md` require:

- waiting connections,
- leftmost prompt resolution,
- prompt status tracking,
- self-prompt support,
- finesse precedence relative to prompts,
- finesse position tracking as hands evolve,
- and blind-play obligations that survive multiple turns.

This is the strongest evidence that H-Group Level 1 needs an event-driven turn update system.

### Multiplayer is part of the spec

The docs explicitly imply support for:

- 2 players,
- 3 players,
- 4 players,
- 5 players.

And `overview.md` matters here because it reminds us:

- 2P and 3P use 5-card hands,
- 4P and 5P use 4-card hands.

So correct H-Group Level 1 support requires:

- variable hand size,
- variable player-between relationships,
- target selection across multiple teammates,
- and clue semantics that account for who is between whom.

## Part V: What The Willflame Reference Reveals About A Real H-Group Engine

The willflame bot is useful because it shows what an actual H-Group reasoning system needs to look like internally.

### The core architectural shape

The central game object is `third_party/willflame-bot/src/conventions/h-group.js`.

`HGroup` is not a collection of verifier filters. It is a specialized game class with H-Group-specific behavior wired directly into the game lifecycle:

- `interpret_clue`
- `interpret_discard`
- `interpret_play`
- `take_action`
- `update_turn`

It also stores H-Group-specific state:

- `moveHistory`
- `finesses_while_finessed`
- `level`
- H-Group-specialized `players`
- H-Group-specialized `common`

That is already the right high-level shape: the convention semantics live inside the game program, not outside it.

### Player state is note-aware

`third_party/willflame-bot/src/conventions/h-player.js` extends the base player model with H-Group helpers such as:

- `chopIndex`
- `chop`
- `chopValue`
- `chopDistance`
- `thinksPlayables`
- `find_clued`
- `find_prompt`
- `find_finesse`

This is important because it means H-Group reasoning is performed from player-perspective state, not only from raw environment tensors.

### Card state is persistent and semantic

`third_party/willflame-bot/src/basics/Card.js` is the strongest single reference point for the missing structure in this repo.

Its `Card` object carries persistent reasoning state such as:

- `possible`
- `inferred`
- `finesse_ids`
- `rewind_ids`
- `old_inferred`
- `info_lock`
- `status`
- `focused`
- `trash`
- `uncertain`
- `known`
- `chop_when_first_clued`
- `reasoning_turn`

This is not identical to the note format in your docs, but it demonstrates the same core architectural truth:

- a proper H-Group engine needs persistent per-card reasoning state,
- not just one-step action filters.

### Clue interpretation is a full subsystem

`third_party/willflame-bot/src/conventions/h-group/clue-interpretation/interpret-clue.js` shows that clue interpretation is not a small predicate.

It performs tasks such as:

- applying good-touch updates,
- determining focus,
- generating possible clue interpretations,
- resolving connections,
- assigning waiting connections,
- updating focused-card inferences,
- setting information locks,
- and recording whether the move was interpreted as play or save.

The key idea is not “copy this exact code”. The key idea is:

- clue interpretation is a state transition over a persistent reasoning model.

That is exactly what the current verifier system does not have.

### Turn update is a full subsystem too

`third_party/willflame-bot/src/conventions/h-group/update-turn.js` is equally important.

After every turn it:

- walks waiting connections,
- removes impossible ones,
- resolves demonstrated prompts/finesses,
- handles retained or played connecting cards,
- removes stale finesse state,
- rewinds reasoning when necessary,
- recomputes eliminations and hypothetical stacks,
- and then returns updated convention state.

This is nearly a direct answer to the concern in your prompt about “after each action all players update all card notes about all cards”.

That concern is correct. A real implementation needs exactly this kind of phase.

### Clue finding is simulation-based, not static

`third_party/willflame-bot/src/conventions/h-group/clue-finder/clue-finder.js` evaluates candidate clues by simulating their interpretations and valuing their results.

It reasons about:

- save clue value,
- play clue expectations,
- safety,
- focus,
- touch quality,
- clue value,
- early-game behavior.

That is much closer to the documented H-Group semantics than the current repo’s action masks, because it reasons over semantic outcomes, not only action families.

### Testing is scenario-driven and multi-player aware

The test structure in `third_party/willflame-bot/test/h-group/level-1.js` and `third_party/willflame-bot/test/test-utils.js` is especially relevant.

The test design has three strong properties:

- it is scenario-based rather than micro-predicate-only,
- it supports multiple player counts naturally,
- it verifies both interpretation and action choice.

The setup helper builds custom game states, takes explicit turns, and then checks:

- resulting inferences,
- resulting statuses,
- resulting save/play choices,
- and safety constraints.

For your future implementation, this style is exactly what you want.

## Part VI: Current State Versus Desired State

This is the core gap analysis.

### 1. Stateless action verification vs persistent note state

Current:

- verifiers inspect the raw Hanabi state on one acting step,
- classify the chosen action,
- and discard their reasoning immediately.

Target:

- every action must update persistent notes on all cards for all players,
- including focused-card reasons, non-focused good-touch notes, waiting prompts, finesses, save meanings, and ambiguity.

Why this is blocking:

- without persistent notes, delayed play, prompt, finesse, and ambiguity semantics cannot be represented correctly.

### 2. Independent convention objects vs one interacting H-Group system

Current:

- `play`, `chop`, `gtp`, `prompt`, `critical_save`, `5save`, `2save` are independent objects combined by union.

Target:

- H-Group Level 1 is one reasoning system whose sub-conventions constantly interact.

Why this is blocking:

- the meaning of a clue cannot be computed by asking unrelated local verifiers and OR-ing their answers.
- focus, save meaning, good touch, early game, prompt/finesse obligations, and ambiguity must all be resolved inside one stateful interpreter.

There is also a practical training problem here:

- when multiple verifiers apply at once, the current action-mask composition is only a mask-algebra result,
- not a semantically justified merged interpretation.

In other words, the current system can tell the policy “these actions survive all masks”, but it cannot tell you “this is the correct H-Group interpretation of the situation”.

### 3. Action-family masks vs clue interpretation

Current:

- the main outputs are boolean masks over actions.

Target:

- the main output should be updated semantic note state, from which legal/preferred actions can then be derived.

Why this is blocking:

- H-Group is fundamentally a note-and-interpretation system.
- action masks are downstream consequences, not the core semantics.

### 4. No ambiguity preservation

Current:

- a clue is effectively classified as valid or invalid for one verifier.
- there is no state representation for “this note is both play and 2-save” or “this note is delayed play with multiple surviving identities”.

Target:

- the docs explicitly require preserving multiple surviving interpretations when appropriate.

Why this is blocking:

- several H-Group rules depend on not prematurely collapsing possibilities.

### 5. No waiting connection state

Current:

- there is no persistent prompt chain or finesse queue.

Target:

- prompt and finesse semantics require waiting status, current/waiting progression, and turn-by-turn resolution.

Why this is blocking:

- prompt/finesse are not properties of one clue. They are obligations over future turns.

### 6. 2-player assumptions throughout the current H-Group-named code

Current:

- most files use `(cur_player_idx + 1) % 2`.
- prompt code explicitly assumes 2P no-between-player logic.
- manual game hardcodes `num_players == 2`.

Target:

- H-Group Level 1 must support 2P, 3P, 4P, and 5P.

Why this is blocking:

- prompts, finesses, and save choices behave differently when there are players between giver and target.

### 7. 5-card hand assumptions throughout the current H-Group-named code

Current:

- `HAND_SIZE = 5` is hardcoded across the convention files.

Target:

- 4P and 5P require 4-card hands.

Why this is blocking:

- chop position, focus indexing, action indexing, and clue selection all change.

### 8. Hard-coded 21-action assumption

Current:

- convention files assume the 2P/5-card action layout in comments and indices.

Target:

- a multi-player H-Group implementation needs action handling that is parameterized by player count and target seat structure.

Why this is blocking:

- even if the training stack can batch more players, the convention code itself is not generalized.

### 9. No all-player note update after each action

Current:

- the environment transitions,
- but convention logic does not perform a post-action note update.

Target:

- after clue, play, discard, draw, and turn advance, all players’ notes about all cards must update.

Why this is blocking:

- this is the operational heart of the docs.

### 10. No doc-level testing surface

Current:

- there is no exhaustive spec-driven H-Group test suite in `src/obl/obl_train`.

Target:

- the new implementation should be tested against:
  - every relevant doc example,
  - willflame Level 1 scenario categories,
  - 2P/3P/4P/5P variants,
  - and invariants after every action.

Why this is blocking:

- a system this semantic cannot be trusted without scenario tests.

## Part VII: Recommended Target Architecture

### The central recommendation

Do not keep H-Group Level 1 as a loose collection of separate verifiers.

Instead, implement one unified H-Group Level 1 engine and treat the current verifier wrapper as an adapter layer around it if needed.

### Recommended core objects

The exact class names can vary, but the architecture should include objects of this shape:

- `HGroupConventionEngine`
- `HGroupConventionState`
- `CardNote`
- `PlayerPerspectiveState`
- `ConventionFlags` or `HGroupLevelConfig`

At minimum, `CardNote` should be able to represent:

- possible identities,
- inferred identities,
- a stable card id or order that survives slot movement,
- reason-labelled note clauses,
- focus state,
- prompt/finesse/save status,
- delayed-play status,
- good-touch/trash/save annotations,
- timestamps or turn counters for reasoning updates.

That stable card-id point is important. The engine should not treat “slot index” as the primary identity of a card, because:

- clues are interpreted relative to current slot positions,
- but cards move when plays/discards/draws happen,
- and prompt/finesse obligations often need to stay attached to the same physical card across those shifts.

So the engine should track both:

- stable per-card identity inside the hand/deck history,
- and current slot position as a derived view.

### Recommended event pipeline

The engine should own a turn-by-turn update pipeline roughly like this:

1. Initialize convention state from raw Hanabi state.
2. On each observed action, interpret the action semantically.
3. Update focused-card notes and touched-card notes.
4. Update waiting prompt/finesse structures.
5. Update chop/chop-move/save state.
6. Update derived playable/trash/save views for all players.
7. Recompute action recommendations or masks from that updated convention state.

The important part is the order:

- action interpretation first,
- note updates second,
- derived policy outputs last.

I would also strongly recommend splitting updates into explicit action handlers:

- `on_clue`
- `on_play`
- `on_discard`
- `on_draw`
- `on_turn_advance`

That makes testing much easier, because you can verify the note transition caused by each event independently before combining them into full game traces.

### Recommended clue interpretation flow

The clue interpreter should explicitly implement:

1. Determine touched cards.
2. Determine focus using the doc algorithm.
3. Generate surviving play/save interpretations from current note state and visible state.
4. Preserve ambiguity when more than one interpretation survives.
5. Write the focused-card note.
6. Write non-focused touched-card good-touch notes where appropriate.
7. Add prompt/finesse waiting state if the clue creates those obligations.

### Recommended convention flags

Your instinct in the prompt is correct: H-Group conventions should probably be one engine with feature flags, not separately merged semantic objects.

For example:

- `enable_prompt`
- `enable_finesse`
- `enable_good_touch`
- `enable_save_principle`
- `enable_minimum_clue_value`
- `enable_early_game_rules`

That keeps one shared reasoning state while still allowing ablations or training experiments.

### How this should connect back to RL

Once the unified engine exists, the RL-facing outputs can be adapters:

- preferred or legal action mask,
- convention reward features,
- debug metrics,
- note inspection tensors or strings,
- possible training targets for imitation or auxiliary losses.

This keeps the current train/eval plumbing usable without making `get_verifier` the semantic core anymore.

### What `get_verifier` should become

If you want backward compatibility, `get_verifier` can become a thin adapter:

- it creates one unified H-Group engine object,
- and exposes wrapper methods compatible with the existing reward/mask API.

But semantically:

- the engine should own the truth,
- and the verifier interface should become legacy glue.

## Part VIII: Multi-Player Audit

### What appears reusable

The broader training loop in `src/obl/obl_train/train.py` looks much more generic than the current convention modules.

At a high level it already handles:

- `env.num_agents`,
- batched actor dimensions,
- batched environment stepping,
- observation reshaping by `num_agents`.

So the RL infrastructure itself does not look fundamentally 2-player-only.

### What is not reusable as-is

The current convention layer is not multi-player-ready.

The blockers are:

- hardcoded `coplayer = (cur_player_idx + 1) % 2`,
- hardcoded `HAND_SIZE = 5`,
- action indexing assuming 2-player clue targets,
- prompt logic that explicitly assumes no between-player reasoning,
- no general target-selection logic,
- no state model for multi-player note propagation,
- manual game tool hardcoded to 2 players.

### Practical conclusion

The training stack may be salvageable for 3P/4P/5P.

The current H-Group convention code is not.

If H-Group Level 1 is implemented correctly, the new engine should be designed from day one to support:

- 2P and 3P with 5-card hands,
- 4P and 5P with 4-card hands,
- arbitrary giver/target relationships,
- player-between reasoning for prompts/finesses,
- and multi-player clue choice.

## Part IX: Testing Blueprint

This part is just as important as the architecture.

### Testing philosophy

Do not treat this as “write a few unit tests for helpers”.

Treat this as a spec-driven scenario engine and test it like one.

You want four layers of tests.

### 1. Pure state-transition unit tests

These should test isolated note updates and helper logic:

- focus selection
- chop detection
- chop movement
- good-touch marking
- delayed-play note construction
- 5-save/2-save/critical-save note construction
- prompt status transitions
- finesse position detection
- visible-copy checks
- ambiguity preservation and collapse

These tests should not depend on the whole RL loop.

### 2. Scenario tests derived from the docs

Every relevant example, question, and answer in `docs/h-group/*.md` should become a concrete test scenario.

At minimum, create scenario suites for:

- `chop.md`
- `play-clues.md`
- `delayed-play-clues.md`
- `5-save.md`
- `2-save.md`
- `critical-save.md`
- `single-card-focus.md`
- `clue-interpretation.md`
- `good-touch-principle.md`
- `save-principle.md`
- `minimum-clue-value-principle.md`
- `early-game.md`
- `prompt.md`
- `finesse.md`

For each scenario, test both:

- the note state after the action,
- and the next-action implication where applicable.

### 3. Regression tests modeled after willflame Level 1

Willflame’s `test/h-group/level-1.js` is a strong template for scenario breadth.

Mirror that style for categories such as:

- save clue choice
- inferences produced by a save clue
- avoiding 2-save when a visible duplicate exists
- preferring play over save in the right situations
- avoiding unsafe saves
- early-game behavior
- multi-player save interactions

You do not need to copy the test harness verbatim, but you should aim for the same scenario density.

There is one additional high-value option here:

- differential scenario testing against willflame for Level 1-only cases.

That does not mean coupling your implementation to their internals. It means selecting shared scenarios and asserting that both systems produce the same externally visible interpretation or action choice where the docs are unambiguous. That is a very effective regression tool while your implementation is still stabilizing.

### 4. Multi-player matrix tests

Every major convention category should be tested across:

- 2 players
- 3 players
- 4 players
- 5 players

Not every scenario needs all four counts, but every major semantic feature does.

The minimum matrix should include:

- chop semantics
- focus semantics
- save clues
- prompt
- finesse
- early game
- delayed play

### Required invariant tests

After every action, assert invariants such as:

- every card has a valid note object,
- no note contains impossible identities outside the raw information constraints,
- focused-card notes are consistent with the clue that created them,
- waiting prompt/finesse structures reference real cards and legal future obligations,
- no two contradictory terminal statuses coexist on one card,
- chop is undefined only when the hand is truly fully saved/clued per your state model,
- multi-player target and between-player reasoning stay consistent after draws and hand shifts.

### High-value edge cases to explicitly include

You asked for exhaustive edge-case thinking. These are the categories that must be explicitly covered.

- all cards clued so no chop exists
- trash-before-chop with known trash ahead of chop
- 5-save with color clue incorrectly attempted
- 2-save with visible duplicate elsewhere
- double-chop-2 cases
- critical-save versus playable ambiguity
- play clue versus save clue ambiguity on chop-focused cards
- delayed play that becomes live only after later actions
- prompt chains with multiple previously clued candidates
- self-prompt
- prompt continuation after the first expected identity turns out differently than first guessed
- finesse precedence over alternative explanations
- finessed cards not counting as “new” for later focus
- early-game save suppression except where docs allow/require otherwise
- multi-player cases where the identity of the player between giver and target matters
- 4-card hand indexing correctness

### Recommended test harness shape

The willflame harness suggests the right direction:

- construct exact hands,
- pre-apply clues where necessary,
- take explicit turns in sequence,
- inspect note state after each turn,
- inspect chosen action where relevant.

That is much better than only testing helper functions in isolation.

## Part X: Recommended Migration Plan

### Phase 1: Build the semantic engine without RL coupling

Implement:

- `HGroupConventionState`
- `CardNote`
- focus logic
- clue interpretation
- save/play ambiguity handling
- note update pipeline after each action

Do this in isolation first, with heavy scenario tests.

### Phase 2: Add prompt/finesse waiting logic

Implement:

- prompt status tracking
- finesse tracking
- waiting connection resolution after plays/discards/draws/turn advance

This should also be validated by scenario tests before any RL integration.

### Phase 3: Add action generation adapters

From the unified engine, derive:

- preferred clue set
- preferred discard/play set
- optional hard legality mask
- debugging/inspection output

Only after this exists should you decide how aggressively to use masking in training.

### Phase 4: Reconnect to `BaseConventionRewardWrapper`

At this stage you can either:

- replace the current verifier classes entirely,
- or keep a compatibility adapter that exposes:
  - `check_convention_applies`
  - `get_available_actions`
  - `verify`

But those should now be projections of the unified engine, not independent logic.

### Phase 5: Extend to 3/4/5 players

Do not leave this for later if Level 1 correctness across player counts is a hard requirement.

Make hand size, target structure, and between-player reasoning core engine parameters from the start.

### Phase 6: Add exhaustive regression coverage

Before relying on the engine for training:

- finish doc-derived scenarios,
- finish willflame-inspired scenario suites,
- finish player-count matrix tests,
- and add regression tests for any bug found during implementation.

## Final Verdict

The current H-Group convention injection pipeline in `src/obl/obl_train` is best understood as a reward-shaping and action-masking layer built from independent local verifiers. It is useful for nudging RL agents toward a few convention-shaped behaviors, but it is not capable of implementing the H-Group Level 1 docs exactly.

The blocker is not one missing feature. The blocker is the whole semantic model.

To match the docs exactly, the system needs:

- persistent per-card notes,
- all-player note updates after every action,
- one unified clue-interpretation engine,
- explicit prompt/finesse waiting state,
- ambiguity preservation,
- multi-player support including 4-card hands,
- and a scenario-driven test suite that treats the docs as executable specification.

The current verifier system can still be reused as an integration shell, but it should no longer be treated as the place where H-Group semantics live.
