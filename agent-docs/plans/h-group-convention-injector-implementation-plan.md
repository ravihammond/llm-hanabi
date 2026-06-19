# H-Group Convention Injector Implementation Plan

## Executive Summary

The current repository does not contain an H-Group convention engine. It contains a set of stateless, mostly two-player, 21-action verifiers in `src/obl/obl_train/conventions/` that classify single actions against narrow rule fragments such as play clues, saves, Good Touch, and prompts. That design is fundamentally insufficient for the semantics defined in `docs/h-group/`, for the architectural gaps documented in `docs/h-group-audit.md`, and for the memory / contradiction / repair model required by the H-Group Semantic Memory subsystem design.

The target system in this plan is a fully integrated H-Group convention injector for reinforcement learning. The RL policy remains the only action selector. The injector provides convention-derived semantics through observation-sound actor-facing outputs:

- action classification and mask surfaces
- reward shaping terms
- note projections and diagnostics
- explicit waiting / obligation state for prompt, finesse, and delayed-play structures
- current-state semantic reconciliation after contradictions

The core architectural shift is that notes are no longer primary state. The source of truth is H-Group Semantic Memory, or HSM: a bounded, JAX-native, current-state semantic store composed of public state, per-observer semantic state, positive semantic families, reversible exclusions, support-token provenance, and obligation records. Notes are derived views projected from active HSM state. Contradictions are handled by local invalidation and reconciliation against the current state, not by replaying or restoring historical checkpoints.

This plan intentionally does not port WillFlame action choice logic, clue ranking, urgency ordering, or handcrafted policy behavior. It ports only the semantic machinery required to inject H-Group convention structure into the RL loop while preserving hidden-information safety and repository integration constraints.

The implementation is structured as nine milestones. Each milestone defines implementation scope, files, tests, success criteria, and dependencies. Testing is not deferred. Each milestone introduces unit tests, scenario tests, invariance tests, and integration tests appropriate to that layer, so future implementation agents can ship and validate the system incrementally.

## Introduction And Context

The repository currently integrates conventions through `BaseConventionVerifier`, `UnionConventionVerifier`, and `BaseConventionRewardWrapper` in `src/obl/obl_train/conventions/base.py`. Those surfaces are action-local. They inspect raw environment state, derive a set of allowed or disallowed actions, and optionally add convention rewards. They do not maintain persistent convention state across turns.

That architecture conflicts with the H-Group documentation in several important ways:

- `docs/h-group/figure-layout.md` defines notes as current semantic summaries that must update after every observed action.
- `docs/h-group/clue-interpretation.md`, `docs/h-group/delayed-play-clues.md`, `docs/h-group/prompt.md`, and `docs/h-group/finesse.md` require ambiguity preservation, waiting behavior, and multi-turn semantic obligations.
- `docs/h-group/save-principle.md` explicitly allows Good Touch to be broken when saving valuable cards, which means the implementation must support defeasible inference and later reconciliation.
- `docs/h-group-audit.md` demonstrates that a stateless verifier cannot express persistent notes, waiting connections, contradiction repair, multiplayer hand-size variance, or actor-safe output derivation.

The HSM design further changes the required implementation shape. The repository cannot solve the problem by adding more verifier branches to the current flat modules. It needs a stateful semantic subsystem with stable card identities, per-observer inference state, provenance-bearing supports, and local invalidation.

The environment adds additional implementation constraints:

- `env/hanabi.py` uses dynamic action encodings based on player count and hand size, so the current `N_ACTIONS = 21` convention code is not general enough.
- `env/hanabi_game.py` mutates hand slots with `jnp.delete(...); jnp.append(...)`, so semantic state cannot key card meaning only by slot index. A stable card registry is required.
- RL training and proxy evaluation currently query legal moves from raw environment state, so the injector must provide integration surfaces that fit the existing training loop without leaking hidden information.

The result must be a coherent H-Group semantic engine with RL adapters, not a collection of independent rule checkers.

## Scope, Goals, And Non-Goals

### Scope

This plan covers the implementation of a canonical H-Group convention injector for the Hanabi RL codebase. The injector will:

- maintain HSM across the full game
- interpret clues, plays, discards, draws, and turn progression under H-Group semantics
- represent play clues, delayed-play clues, saves, Good Touch, prompt, finesse, and contradiction handling in current-state memory
- derive actor-safe action masks, reward terms, note views, and diagnostics
- integrate with training, evaluation, manual play tooling, and proxy evaluation

### Goals

- Match the semantics defined in `docs/h-group/` before using any external reference behavior.
- Replace stateless convention verification with a persistent HSM-centered architecture.
- Make notes derived views rather than stored semantic truth.
- Unify play clues and delayed play clues under one play-clue system while still exposing delayed-play waiting semantics explicitly.
- Support prompt and finesse style waiting structures as semantic obligations without importing handcrafted action selection.
- Make actor-facing outputs observation-sound for the acting player.
- Support 2-5 players and 4-card / 5-card hand sizes using the real environment action encoding.
- Make contradiction handling local, bounded, explainable, and replay-free as the semantic core.
- Deliver milestone-by-milestone test coverage strong enough for separate implementation and validation agents.

### Non-Goals

- Porting WillFlame move choice logic.
- Porting clue utility ranking, urgency ordering, or hand-authored best action selection.
- Recreating the entire WillFlame game engine.
- Introducing hidden-information-unsafe reward terms or action masks.
- Rebuilding the base JAX Hanabi environment.
- Supporting undocumented H-Group variants that are not required by `docs/h-group/`.

## Evidence Reviewed / Materials Inspected

This plan is derived from direct inspection of the repository and relevant references, not from generic H-Group assumptions. The key materials reviewed were:

- Core planning and gap-analysis documents:
  - `docs/h-group-audit.md`
  - `docs/h-group-convention-injector-implementation-plan.md`
  - `docs/h-group-semantic-memory-subsystem-replacement-plan.md`
- Semantic source documents under `docs/h-group/`, including:
  - `overview.md`
  - `figure-layout.md`
  - `chop.md`
  - `play-clues.md`
  - `delayed-play-clues.md`
  - `single-card-focus.md`
  - `clue-interpretation.md`
  - `5-save.md`
  - `2-save.md`
  - `critical-save.md`
  - `good-touch-principle.md`
  - `save-principle.md`
  - `minimum-clue-value-principle.md`
  - `early-game.md`
  - `prompt.md`
  - `finesse.md`
  - `other-general-strategy.md`
- Current convention implementation surfaces:
  - `src/obl/obl_train/conventions/base.py`
  - `src/obl/obl_train/conventions/utils.py`
  - `src/obl/obl_train/conventions/chop.py`
  - `src/obl/obl_train/conventions/play.py`
  - `src/obl/obl_train/conventions/save.py`
  - `src/obl/obl_train/conventions/gtp.py`
  - `src/obl/obl_train/conventions/prompt.py`
  - `src/obl/obl_train/conventions/unit.py`
- RL integration and tooling surfaces:
  - `src/obl/obl_train/train.py`
  - `src/obl/obl_train/eval.py`
  - `src/obl/obl_train/manual_game.py`
  - `src/obl/obl_train/proxy_eval/sample_crossplay.py`
  - `src/obl/obl_train/proxy_eval/manual_game.py`
- Environment state and action interfaces:
  - `env/hanabi.py`
  - `env/hanabi_game.py`
- WillFlame / hanabi-bot structural references:
  - `third_party/willflame-bot/src/basics/Card.js`
  - `third_party/willflame-bot/src/conventions/h-group.js`
  - `third_party/willflame-bot/src/conventions/h-player.js`
  - `third_party/willflame-bot/src/conventions/h-group/hanabi-logic.js`
  - `third_party/willflame-bot/src/conventions/h-group/clue-interpretation/interpret-clue.js`
  - `third_party/willflame-bot/src/conventions/h-group/interpret-discard.js`
  - `third_party/willflame-bot/src/conventions/h-group/interpret-play.js`
  - `third_party/willflame-bot/src/conventions/h-group/update-turn.js`
  - `third_party/willflame-bot/src/conventions/h-group/update-wcs.js`
  - selected tests under `third_party/willflame-bot/test/h-group/`, including level-1 play-clue and Good Touch tests and higher-level hidden / queued / layered finesse tests used as structural scenario references

The plan also accounts for the concrete repository constraints that emerged from inspection:

- the current convention modules are mostly two-player and five-card specific
- the current flat modules hard-code `N_ACTIONS = 21`
- training and proxy code presently call into convention masking using raw environment state
- manual proxy tooling currently includes two-player assumptions
- the environment mutates slot positions, so stable card identity must be added at the convention layer

## Semantic Authority And Decision Rules

The implementation must follow these decision rules whenever there is ambiguity:

1. `docs/h-group/` is the semantic source of truth.
2. `docs/h-group-audit.md` is the authoritative statement of why the current verifier design is insufficient and which architectural gaps must be closed.
3. `docs/h-group-semantic-memory-subsystem-replacement-plan.md` is the authoritative source for memory, note derivation, contradiction handling, provenance, and reconciliation design.
4. The existing implementation plan is useful as a quality and decomposition reference, but it is not authoritative where it conflicts with HSM.
5. If HSM guidance and older replay-centered planning assumptions differ, HSM wins.
6. The repository code is the source of truth for actual integration boundaries, naming constraints, wrapper behavior, and environment state transitions.
7. WillFlame is a structural and behavioral reference only when it does not contradict the docs.
8. If the H-Group docs and WillFlame differ, the docs win.
9. If the docs are silent and the repository requires a design choice, choose the smallest observation-sound design that preserves current-state reconciliation and record the choice explicitly in tests and discrepancy notes.

Additional terminology rules:

- Use “H-Group Semantic Memory” or “HSM”.
- Do not use “Justified Semantic Memory” or “JSM” in implementation-facing interfaces or planning language.
- Treat “play clues” and “delayed play clues” as one play-clue system with immediate and delayed branches.

Repository naming discrepancy:

- The repository’s HSM subsystem document is named `docs/h-group-semantic-memory-subsystem-replacement-plan.md`. Any external reference to `docs/h-semantic-memory-subsystem-replacement-plan.md` should be interpreted as referring to that repository file.

## Key Invariants

### Hidden-Information And Observation-Soundness Invariants

- The acting player’s action masks, reward terms, auxiliary features, and diagnostics must depend only on information available from that player’s observation plus public action history.
- The true identities of the acting player’s unrevealed cards must never affect actor-facing outputs before those identities become public through play, discard, or explicit clue semantics.
- Two game states that are observation-equivalent for the acting player must produce identical actor-facing H-Group outputs, even if the hidden identities of that player’s own cards differ.
- Per-observer semantic state may differ across seats because each seat has different hidden cards; that is allowed. What is forbidden is emitting seat-unsafe outputs from another observer’s state.
- Reward shaping may use public outcomes of the chosen action after the step, but it may not retroactively use hidden pre-action truth that the actor could not have known.

### Current-State Semantic Invariants

- HSM is the source of truth. Notes are projections.
- The implementation must never require replaying the full historical action sequence to understand the current meaning of a card.
- Every active semantic claim must have live support tokens.
- Invalidating one support token must only retract the families, exclusions, or obligations that depend on it.
- Contradiction handling must reconcile the current semantic state directly, not restore earlier snapshots as the main mechanism.

### Public-State And Perspective-State Invariants

- Public state contains only information that is identical for all observers: board state, discard counts, fireworks, info / life tokens, turn index, stable card locations, public action metadata, and other purely public facts.
- Per-observer state contains visibility-sensitive identity domains, semantic families, exclusions, obligations, and contradiction records as inferred by that observer.
- A card’s public physical identity record and its observer-specific semantic meaning are separate objects.
- Visible cards may collapse to singleton identity domains for some observers and not for others; this is expected and must not be “repaired” into a single global semantic note.

### Structural And JAX Invariants

- All core HSM data must fit in bounded, static-shape JAX arrays or pytrees suitable for `jit`, `vmap`, and rollout use.
- Stable card identity must be decoupled from hand slot index.
- Action classification must use the real environment action encoding, not hard-coded 21-action assumptions.
- The injector must support 2-5 players and both 4-card and 5-card hand sizes.

### Convention-Semantic Invariants

- Focus determination must follow `docs/h-group/single-card-focus.md` and `docs/h-group/clue-interpretation.md`.
- Chop determination must follow `docs/h-group/chop.md`.
- Non-chop clues are always play-clue interpretations.
- Chop-focused clues may carry play and save branches simultaneously when the docs allow ambiguity.
- Delayed play remains an active branch until satisfied or contradicted.
- Prompt and finesse waiting structures are explicit obligations, not implicit comments on notes.
- Save Principle may override Good Touch. The implementation must represent that override without corrupting unrelated semantics.

## Overall System Architecture

The target system is a stateful H-Group semantic engine embedded inside the environment wrapper stack and exposed to training and evaluation through narrow actor-facing adapter surfaces.

High-level flow:

1. The environment resets or steps.
2. A transition extractor compares pre-step and post-step environment state and emits a typed public transition.
3. The stable card registry updates card identifiers, locations, and draw bookkeeping.
4. Public HSM state updates from the transition.
5. Each observer’s HSM state updates from the same transition using that observer’s visibility.
6. Reducers create or update semantic families, exclusions, obligations, and contradictions.
7. Note projection derives current card notes from active HSM state.
8. Actor-view projection derives action classifications, masks, reward terms, and diagnostics for the current player.
9. Training, evaluation, manual tooling, and proxy evaluation consume only the projected actor-facing outputs they are allowed to see.

Architectural layers:

- Transition layer:
  - action decoding
  - pre/post transition extraction
  - stable card identity maintenance
- Public HSM layer:
  - board state
  - public card movement
  - action / turn bookkeeping
  - early-game / save-pressure summaries
- Observer HSM layer:
  - visibility-sensitive identity domains
  - positive semantic families
  - reversible exclusions
  - obligations
  - support-token provenance
  - contradiction records
- Projection layer:
  - note views
  - action analysis
  - reward analysis
  - diagnostics
- Adapter layer:
  - environment wrapper
  - training mask injection
  - reward wrapper integration
  - evaluation and manual diagnostics exports

The core architectural rule is that semantics move from reducer logic into HSM state first. Masks and rewards are downstream consequences of that state, not the semantic core.

## Proposed HSM-Centered State Model And Data Model

### Root Convention State

The wrapper state should contain both the environment state and HSM state:

```text
HGroupConventionState
- env_state
- hgroup_state
```

`env_state` remains the raw JAX Hanabi state used by the environment. `hgroup_state` is the semantic layer. This keeps environment dynamics and convention semantics separate and allows training code to continue using raw legal move generation when needed while routing convention analysis through HSM.

### Stable Card Identity And Card Registry

The semantic layer must introduce stable card identifiers because hand slots are not stable in `env/hanabi_game.py`.

The card registry should track:

- a unique `card_id` for every dealt card
- owner seat
- current hand slot or public destination
- lifecycle status: in hand, played, discarded, undealt, exhausted
- public reveal status
- draw order / deal index

Required design decisions:

- `card_id` must survive slot shifts caused by `jnp.delete` and `jnp.append`.
- Registry updates must be driven by public transitions, not by ad hoc slot inference in downstream modules.
- The registry must be available to both public and observer reducers so semantic claims can be attached to stable cards instead of unstable slots.

### Public State Layer

The public layer should contain only seat-invariant information:

- `turn_index`
- `cur_player_idx`
- `info_tokens`
- `life_tokens`
- `fireworks`
- discard counts by identity
- remaining deck size
- terminal / bomb / score metadata
- stable card locations
- last public action summary
- early-game phase flags
- save-pressure summary flags
- public clue-touch metadata
- public reveal metadata from plays and discards

The public layer should not store semantic notes about hidden cards. It is a physical and public-convention scaffold, not a card-meaning store.

### Per-Observer HSM Layer

Each seat needs its own observer state because each seat has a different visibility boundary over its own hand. The simplest correct model is one observer state per seat.

Each `HGroupObserverState` should contain:

- base identity domains for every live card from that observer’s perspective
- active positive semantic families
- active reversible exclusions
- active obligations
- support tokens and provenance links
- contradiction records
- optional derived caches for notes and actor projections

This design has two important consequences:

- The system may hold more semantic information globally than any single player may act on. That is allowed because the wrapper stores all observer states. Safety comes from only exposing the current actor’s observer projection.
- Card notes are not globally unique. A card can have different projected semantics for different observers, especially when it is hidden to one observer and visible to another.

### Base Card Envelope

Every card record within an observer state should be reducible from a stable envelope:

- `card_id`
- owner seat
- current slot
- visible-to-observer flag
- if visible, singleton identity
- clue touch status by color / rank
- focus metadata if relevant
- chop-at-clue metadata if relevant
- whether the card was newly clued, reclued, or side-touched on the most recent relevant action

This envelope is not a note. It is the observer-visible substrate from which semantic families are derived.

### Positive Semantic Families

Positive semantic families represent active meanings assigned to a card or a small set of cards. They are additive semantic claims, not destructive overwrites.

Minimum family types required:

- play-clue family
- 5-save family
- 2-save family
- critical-save family
- Good Touch family
- prompt family
- finesse family
- trash family where docs require it
- tempo / special-status family when needed for diagnostics

Each family record should include:

- family identifier
- observer scope
- target card id
- semantic type
- candidate identity mask
- readiness or status fields where relevant
- support token references
- source action index
- active / resolved / invalidated status

Families must be able to coexist. A focused chop clue may legitimately produce simultaneous play and save families. A side-touched card may simultaneously have Good Touch-derived narrowing and later contradiction records.

### Unified Play-Clue System

Play clues and delayed-play clues must be stored as one semantic system.

The implementation should represent a play-clue family as:

- a promise that the focused card will eventually be played without needing a further clue to that card
- one or more candidate branches
- each branch tagged as immediate or delayed relative to the current state
- references to prerequisite support tokens or obligations for delayed branches

Derived note projection then splits the branches into:

- `Play: {...}` for identities whose prerequisites are already satisfied
- `Delayed Play: {...}` for identities whose prerequisites are not yet satisfied but are still supported

Required semantics:

- If a card has both immediate and delayed branches, the card owner must wait until the ambiguity resolves; the system must expose that waiting requirement as an obligation.
- Delayed-play branches are only legal when the intervening cards are already present and accounted for under the docs.
- Prompt or finesse chains that justify a delayed branch are stored as obligations and support tokens, not as ad hoc comments.
- Side-touched playable cards do not become focus or automatically collapse the clue into a direct play clue.

### Reversible Exclusions

Reversible exclusions are the HSM mechanism for elimination-style reasoning that may later need to be retracted.

Examples include:

- Good Touch elimination
- duplicate invalidation
- trash elimination
- public count elimination
- save-pressure-driven removal of an overconfident Good Touch branch

Each exclusion record should contain:

- exclusion identifier
- observer scope
- target card id
- excluded identity mask
- support token references
- strength or defeasibility class
- active / invalidated status

Exclusions must not mutate identity domains destructively without provenance. They are overlays on top of the base domain so they can be invalidated locally.

### Obligations And Waiting Structures

Obligations are first-class current-state objects. They replace replay-era “waiting connection” logic.

Minimum obligation types required:

- wait-before-play obligation on a focused card when immediate and delayed branches coexist
- prompt response obligation for the prompted player
- waiting-prompt obligation when the prompt is not yet current
- finesse response obligation for the finessed player
- delayed-branch prerequisite obligation linking connection cards to the focused card’s eventual play promise
- optional save-pressure obligation summaries for diagnostics and reward shaping

Each obligation should include:

- obligation id
- semantic type
- actor seat
- subject card id
- optional focus card id
- source action index
- support token references
- state: current, waiting, resolved, failed, invalidated
- satisfaction condition
- failure condition

Prompt and finesse status projection in notes should be derived from these obligation states. `Prompt Status: Current` and `Prompt Status: Waiting` must be projections, not stored free text.

### Support Tokens And Provenance

Every family and exclusion must be justified by support tokens.

A support token should capture:

- token id
- observer scope or public scope
- rule kind, such as focus, clue legality, Good Touch, visible duplicate, save-pressure override, prompt chain, finesse chain, public reveal, or discard contradiction
- source action index
- referenced cards, seats, or identities
- strength class:
  - hard support for directly public facts
  - defeasible support for inference that may later be invalidated
- dependency token references if this token is derived from earlier supports

Support tokens make the system explainable and repairable. They tell the reconciliation engine exactly which semantic claims must retract when a premise fails.

### Contradiction Records

Contradiction records are not repairs by themselves. They are durable explanations of why supports were invalidated and what changed.

Each contradiction record should include:

- contradiction id
- observer scope
- contradiction class
- source public event
- target family / exclusion / obligation ids
- invalidated support token ids
- resulting reconciliation action summary

Required contradiction classes:

- public reveal mismatch
- public count invalidation
- duplicate invalidation
- failed prompt demonstration
- failed finesse demonstration
- delayed branch became impossible
- save-pressure override invalidated Good Touch implication
- actor performed a convention-breaking action while other branches remained valid

### Derived Note Views

Notes must be projected from active families and exclusions after grounded belief has been applied.

Projection order:

1. Start from the observer’s visibility-consistent identity domain.
2. Apply public count constraints and other grounded belief reductions.
3. Apply active positive families.
4. Apply active reversible exclusions.
5. Partition the resulting state into note categories in the documented order.

Projected note categories should support at least:

- `Play`
- `Delayed Play`
- `5 Save`
- `2 Save`
- `Critical Save`
- `Prompt`
- `Prompt Status`
- `Finesse`
- `Finesse Status`
- `Good Touch`
- `Trash`
- `Tempo` where diagnostics require it

Projection must be deterministic and explainable. The same HSM state must always project the same note view.

### Actor-Facing Outputs

The actor-facing projection is the only part of the semantic system that the policy and reward path may consume directly.

It should produce:

- action classification over legal moves
- mask views for policy injection and action-loss masking
- reward event features
- structured diagnostics

The classification should distinguish at least:

- convention-consistent legal actions
- current obligations
- forced-violation actions when no consistent action remains
- convention-inconsistent actions
- ambiguous but allowed actions where the docs permit multiple readings

The actor projection must be derived exclusively from the current actor’s observer state plus public information.

### Capacity And Shape Planning

HSM must be statically shaped for JAX execution. The exact constants should be set during implementation, but the design must provision conservative fixed capacities based on the standard Hanabi environment:

- up to 5 players
- up to 5 cards per hand
- up to 50 dealt cards
- enough active family, exclusion, obligation, support, and contradiction slots to cover full-game trajectories without dynamic allocation

Capacity validation is a first-class milestone requirement. If the selected capacities are insufficient, that must fail tests early rather than degrading silently at runtime.

## Proposed File And Folder Structure

The implementation should move canonical H-Group logic into a dedicated package instead of extending the current flat rule files.

```text
src/obl/obl_train/conventions/
  base.py
  utils.py
  h_group/
    __init__.py
    config.py
    types.py
    action_codec.py
    transition.py
    card_registry.py
    public_state.py
    semantic_memory.py
    families.py
    exclusions.py
    obligations.py
    support.py
    contradictions.py
    reconciliation.py
    notes.py
    actor_view.py
    rewards.py
    diagnostics.py
    wrapper.py
    adapter.py
    rules/
      __init__.py
      focus.py
      chop.py
      clues.py
      saves.py
      good_touch.py
      save_principle.py
      prompt_finesse.py
      turns.py
      projections.py

tests/
  obl/
    obl_train/
      conventions/
        h_group/
          fixtures/
            doc_cases.py
            willflame_cases.py
            hidden_info_cases.py
            integration_cases.py
          test_action_codec.py
          test_card_registry.py
          test_transition.py
          test_hsm_types.py
          test_public_state.py
          test_focus_and_chop.py
          test_play_save_interpretation.py
          test_good_touch_and_exclusions.py
          test_prompt_finesse_obligations.py
          test_reconciliation.py
          test_actor_view.py
          test_wrapper_integration.py
          test_multiplayer_matrix.py
          test_hidden_info_invariance.py
          test_willflame_reference_cases.py
```

Additional planning notes on structure:

- Existing flat files such as `play.py`, `save.py`, `gtp.py`, `prompt.py`, and `chop.py` should remain available as audit baselines until the integrated injector is validated.
- The new canonical path should be `conventions/h_group/`.
- `utils.py` should become the entry point that routes H-Group configuration to the new package.
- The new test tree should live under `tests/obl/obl_train/conventions/h_group/` so H-Group tests are not mixed into unrelated utility tests.

## Module Responsibilities

### `action_codec.py`

- Encode and decode environment actions using `env/hanabi.py` rules.
- Remove all dependency on `N_ACTIONS = 21`.
- Expose stable typed action records to transition reducers.

### `transition.py`

- Compare pre-step and post-step environment state.
- Emit typed public transitions for clue, play, discard, draw, and turn advancement.
- Record touched slots, revealed identities, fireworks changes, info token changes, and deck changes.

### `card_registry.py`

- Maintain stable `card_id` assignment.
- Track slot movement, plays, discards, and draws.
- Provide `card_id` lookup by seat and slot for semantic reducers.

### `public_state.py`

- Maintain public, seat-invariant board and action metadata.
- Track early-game and save-pressure summary flags.

### `semantic_memory.py`

- Own the main HSM pytree.
- Coordinate public state and per-observer state updates.
- Expose init, reset, and reducer entry points.

### `families.py`

- Define family schemas and helper logic for active semantic claims.

### `exclusions.py`

- Define reversible exclusion records and reduction helpers.

### `obligations.py`

- Define waiting structures and obligation state transitions.

### `support.py`

- Define support-token provenance and dependency graph helpers.

### `contradictions.py`

- Define contradiction classes and persistence schema.

### `reconciliation.py`

- Perform local invalidation and current-state reconciliation.
- Re-run reductions only for affected neighborhoods.

### `rules/focus.py` And `rules/chop.py`

- Implement doc-faithful focus and chop logic.

### `rules/clues.py`

- Enumerate valid play and save branches from a clue.
- Build family records and support tokens from clue interpretation.

### `rules/saves.py`

- Implement 5-save, 2-save, and critical-save semantics.

### `rules/good_touch.py`

- Implement Good Touch inference and side-touch narrowing.

### `rules/save_principle.py`

- Compute save-pressure constraints and override eligibility.

### `rules/prompt_finesse.py`

- Build and advance prompt and finesse obligations.
- Handle delayed waiting semantics linked to play-clue branches.

### `notes.py`

- Project HSM state into note views.
- Never mutate semantic truth.

### `actor_view.py`

- Produce action analysis, mask surfaces, and observation-safe features for the acting player.

### `rewards.py`

- Produce reward terms from actor-safe pre-action state and public post-action outcome.

### `diagnostics.py`

- Export human-readable note and contradiction summaries for manual tools and evaluation.

### `wrapper.py`

- Embed HSM into the environment wrapper state.
- Route reset and step through the semantic update path.

### `adapter.py`

- Preserve external interfaces used by training, evaluation, and proxy code.
- Map HSM action classifications to current mask configuration conventions.

## Public Interfaces, Adapter Surfaces, And Integration Boundaries

The integrated injector must provide stable external surfaces even if internal HSM evolves.

Recommended public interfaces:

### Environment Wrapper Surface

- `reset(...) -> HGroupConventionState`
- `step(state, action) -> (HGroupConventionState, obs, reward, done, info)`
- `unwrap_env_state(state) -> raw_env_state`

The wrapper must keep raw environment state accessible for legal move generation and observation emission while preserving HSM alongside it.

### Semantic Update Surface

- `init_hgroup_state(raw_env_state, config) -> hgroup_state`
- `update_hgroup_state(prev_hgroup_state, pre_env_state, action, post_env_state) -> next_hgroup_state`

This surface is the core reducer boundary and should stay pure and testable.

### Actor Analysis Surface

- `get_actor_analysis(hgroup_state, actor_seat, legal_moves) -> ConventionActionAnalysis`
- `get_actor_notes(hgroup_state, actor_seat) -> structured note projection`
- `get_actor_diagnostics(hgroup_state, actor_seat) -> debug projection`

### Compatibility Surface For Existing Training Code

The current training and proxy code expects a verifier-like object. The new system should provide a compatibility adapter that can satisfy the present call sites while transitioning them to explicit HSM use.

Required compatibility functions:

- `get_available_actions(...)` backed by actor analysis rather than rule-local heuristics
- reward mix support compatible with `R_MIX`
- mask mode handling compatible with `CONV_PI_INJECTION` and `CONV_ACTION_LOSS_MASKS`

### Integration Boundaries By Existing File

`src/obl/obl_train/train.py`

- Must stop assuming that convention masking can be computed from raw environment state alone.
- Must query the wrapper / adapter using HSM state.
- Must preserve current legal move generation from the raw environment.

`src/obl/obl_train/eval.py`

- Must support HSM-driven evaluation metrics and diagnostics.
- Must keep configuration loading aligned with training.

`src/obl/obl_train/manual_game.py`

- Should expose projected notes, obligations, and contradiction summaries for debugging.
- Must stop relying on flat convention strings as the semantic core.

`src/obl/obl_train/proxy_eval/sample_crossplay.py`

- Must infer H-Group configuration in a way compatible with the new adapter.
- Must route action masking through actor-safe HSM outputs.

`src/obl/obl_train/proxy_eval/manual_game.py`

- Must handle wrapped HSM state and surface diagnostics.
- Current two-player assumptions should either be generalized or explicitly marked as tooling limitations until the final multiplayer milestone.

## Architectural Consequences Of HSM

HSM changes the system architecture in ways that affect every major subsystem.

### Notes Become Projections

Old note-centric approaches are insufficient because:

- they do not preserve provenance
- they are hard to repair locally
- they conflate semantic meaning with display format

Under HSM:

- semantic commitments live in families, exclusions, obligations, and supports
- notes are derived views
- note projection happens after grounded belief and current-state reconciliation

### Replay Stops Being The Core Repair Mechanism

Replay-centered repair is not the semantic core because:

- it forces repair logic to reason through historical checkpoints instead of current support structure
- it is difficult to bound cleanly in JAX
- it makes explanation of active meaning harder

Under HSM:

- contradictions invalidate support tokens locally
- affected families and exclusions retract
- current state is re-reduced from surviving supports
- optional debug provenance may still retain action indices, but semantic repair does not depend on historical restoration

### Waiting Connections Become Obligations

Prompt, finesse, and delayed-play waiting cannot be stored as free-form connection metadata. They need first-class current-state objects that can:

- advance with turns
- be invalidated independently
- project status strings deterministically
- feed actor action classification

### Public And Observer State Must Be Explicitly Separate

The current repository often inspects omniscient raw environment state directly. HSM requires a stricter boundary:

- public board facts in one layer
- observer-specific hidden-card inference in another
- actor-facing projections only from the current actor’s observer layer

### Play-Clue Semantics Must Be Branch-Oriented

The docs do not support a simple “play clue versus delayed play clue” boolean split. A focus clue may simultaneously sustain:

- immediate play branches
- delayed play branches
- save branches

That requires branch-oriented family storage and explicit waiting obligations.

### Good Touch Must Become Defeasible

Good Touch cannot be implemented as a one-way elimination pass because Save Principle can temporarily justify what would otherwise be a bad touch. HSM must therefore store Good Touch-derived eliminations as reversible exclusions with provenance and relative strength.

### Stable Card Identity Becomes Mandatory

Current flat slot-based logic is not strong enough for:

- contradiction repair
- prompt / finesse chains
- support-token references
- cross-turn note projection

Stable card identity is a prerequisite, not an optimization.

## Safe Derivation Of Actor-Facing Outputs

Actor-facing outputs must be treated as a separate projection problem, not a direct readout of internal state.

### Actor Projection Pipeline

For the current actor:

1. Select that actor’s observer state.
2. Combine it with public state and legal moves from the raw environment.
3. Project current note meanings and active obligations relevant to the actor.
4. Classify legal actions against those obligations and semantic branches.
5. Emit masks, reward features, and diagnostics derived from that classification.

### Required Actor-Facing Products

#### Action Classification

The classification layer should at minimum distinguish:

- explicitly required actions under current prompt / finesse / wait resolution
- convention-consistent actions
- convention-inconsistent actions
- forced-violation actions where no convention-consistent action exists
- ambiguous but allowed actions when the actor still has multiple supported interpretations

#### Mask Surfaces

The adapter must support the mask modes already expected by the training loop. The exact mapping should be made explicit in code and tests, but the underlying semantic source should be the actor analysis object, not ad hoc rule-specific arrays.

#### Reward Surfaces

Reward shaping should use:

- actor-safe pre-action classification
- public post-action outcome

Allowed reward examples:

- satisfying a current prompt or finesse obligation
- respecting an explicit waiting requirement
- executing a valid save under save pressure
- violating an active convention promise

Forbidden reward examples:

- rewarding the actor for correctly playing an unrevealed self-card because it happened to be playable if that play was not justified from the actor’s observation
- penalizing the actor using hidden truth that was not publicly or observationally available at action time

#### Diagnostics

Diagnostics may expose:

- projected notes for the current actor
- active obligations
- contradiction summaries
- reasons an action was masked or not masked

Diagnostics for non-acting seats are allowed only in manual tooling or debug surfaces that are clearly separated from actor-facing policy inputs.

### Observation-Soundness Test Rule

Every actor-facing surface must satisfy this test:

- if two game states are identical from the current actor’s observation and public action history, then `get_actor_analysis`, `get_actor_notes`, and reward preconditions must produce identical outputs

This rule must be enforced continuously in milestone tests, not only at the end.

## Contradiction Handling, Invalidation, And Reconciliation

HSM contradiction handling is current-state reconciliation driven by support invalidation.

### Reconciliation Algorithm

The semantic update path after each public event should follow this sequence:

1. Apply the physical transition to public state and card registry.
2. Update observer visibility and grounded identity domains.
3. Evaluate active obligations against the new event.
4. Detect contradictions produced by the event.
5. Invalidate support tokens implicated by those contradictions.
6. Retract only the families, exclusions, and obligations that depend on invalidated supports.
7. Re-run local reductions for affected cards and obligations.
8. Re-project notes and actor outputs.
9. Persist contradiction records for diagnostics and tests.

### Contradiction Classes To Support

#### Public Reveal Mismatch

A play or discard reveals a card identity inconsistent with an active play, save, prompt, finesse, or Good Touch branch.

Expected reconciliation:

- retract only incompatible branches
- preserve unrelated supported branches
- update note projection immediately

#### Public Count Invalidation

A discard or play changes public card counts so that a previously supported branch is no longer possible.

Expected reconciliation:

- invalidate branches or exclusions that depended on outdated count assumptions
- preserve supports that remain valid under new counts

#### Duplicate Invalidation

A visible duplicate or newly public duplicate makes a 2-save or Good Touch narrowing branch impossible.

Expected reconciliation:

- retract the duplicate-dependent branch
- leave remaining branches intact

#### Save-Pressure Override

Save Principle justifies a clue that violates Good Touch expectations.

Expected reconciliation:

- invalidate the affected Good Touch-derived exclusions or low-strength branches
- preserve the saving clue’s supported branch
- record an explicit contradiction reason so diagnostics explain why the earlier Good Touch implication vanished

#### Failed Prompt Or Finesse Demonstration

A player fails to make the promised action within the supported window, or another public event makes the promised chain impossible.

Expected reconciliation:

- fail or invalidate the obligation
- retract the dependent delayed-play branch if unsupported
- preserve any still-supported non-dependent branches

#### Forced-Violation Action

The RL policy may choose an action that breaks active H-Group expectations.

Expected reconciliation:

- do not retroactively pretend the convention was satisfied
- record a contradiction or violation event
- continue from the public outcome into a coherent current state
- avoid cascading deletions not justified by actual support loss

### Locality Requirement

Reconciliation must be local in semantic dependency space, not global in event-history space. The engine should touch only:

- the cards directly affected by the event
- obligations whose windows or supports are affected
- branches reachable through support-token dependencies

### No-Replay Invariant

The semantic implementation must not require:

- restoring historical note snapshots
- restoring prior inferred sets
- replaying the full game to recover current notes

Optional debug tools may store provenance history or emit explanations, but the semantic core must remain fully current-state.

## Testing Philosophy And Cross-Cutting Test Strategy

Testing is a primary design axis. The implementation is not complete at any milestone until the milestone’s tests are present and passing.

### Test Categories

#### Unit Tests

Unit tests validate pure components in isolation:

- action codec
- transition extraction
- card registry
- family creation
- exclusion application
- obligation state transitions
- contradiction classification
- actor analysis mapping

#### Scenario Tests

Scenario tests validate doc-faithful semantic behavior against concrete multi-turn examples. These should be derived directly from `docs/h-group/` first, and then supplemented by structurally aligned WillFlame cases where the docs are compatible.

#### Invariance Tests

Invariance tests validate architectural rules:

- observation-soundness under hidden-card permutations
- no-replay behavior
- local invalidation instead of global reset
- stable card id persistence across slot shifts
- identical actor outputs for observationally equivalent states

#### Integration Tests

Integration tests validate wrapper and rollout surfaces:

- environment wrapper reset and step
- training mask injection path
- action-loss mask path
- reward surface integration
- proxy evaluation masking path
- manual-game diagnostics

### Mandatory Scenario Sources

The test corpus should explicitly include:

- doc-derived scenarios from focus, play clues, delayed play clues, saves, Good Touch, save principle, prompt, finesse, and clue interpretation
- audit-derived failure cases showing why stateless verification fails
- selected WillFlame reference cases for hidden, queued, and layered waiting behavior only where they reflect documented semantics

### Hidden-Information Safety Testing

The hidden-information boundary must be tested continuously.

Required tests:

- twin-state actor equivalence tests where the acting player’s hidden card identities differ but the observation is unchanged
- reward projection equivalence tests for observation-equivalent pre-action states
- negative tests proving that non-actor observer state can differ without changing actor outputs

### Multiplayer And Hand-Size Matrix

Every milestone that touches action encoding, slot tracking, focus, chop, or integration should run across:

- 2 players, 5-card hands
- 3 players, 5-card hands
- 4 players, 4-card hands
- 5 players, 4-card hands

Not every semantic scenario must be ported to every player count immediately, but the infrastructure must be validated across the full matrix from early milestones onward.

### Validation Workflow

Each milestone should support a two-agent workflow:

- one implementation agent lands the milestone code
- one validation agent lands or reviews the milestone tests and confirms behavior

A milestone is incomplete if its tests are missing, weak, or not tied to the milestone’s acceptance criteria.

## Milestone-By-Milestone Implementation Plan

## Milestone 1: Action Codec, Transition Extraction, And Stable Card Registry

### What Gets Implemented

- Dynamic Hanabi action codec aligned with `env/hanabi.py`
- Typed public transition extraction from pre-step and post-step raw environment state
- Stable card registry with deal-order card ids and slot-movement tracking
- Minimal fixture and scenario harness for constructing public transitions and comparing registry state

### Why This Happens At This Stage

Every later semantic feature depends on two missing primitives in the current codebase:

- a correct action model for 2-5 players and 4-card / 5-card hands
- stable card identity across slot mutation

Without these, HSM provenance, obligations, and contradictions cannot be attached to the right card over time.

### Design Decisions That Matter

- The registry must track card ids independently of slot index from the first reset.
- The action codec must become the only allowed path for interpreting convention-relevant actions.
- Transition extraction should be public-event oriented, not semantic. It describes what happened, not what it means.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/__init__.py`
- `src/obl/obl_train/conventions/h_group/config.py`
- `src/obl/obl_train/conventions/h_group/action_codec.py`
- `src/obl/obl_train/conventions/h_group/transition.py`
- `src/obl/obl_train/conventions/h_group/card_registry.py`
- `tests/obl/obl_train/conventions/h_group/test_action_codec.py`
- `tests/obl/obl_train/conventions/h_group/test_transition.py`
- `tests/obl/obl_train/conventions/h_group/test_card_registry.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py`

Do not yet modify training or wrapper code beyond isolated scaffolding helpers.

### Tests Required

Unit tests:

- action encoding and decoding across 2, 3, 4, and 5 players
- correct hint target decoding under relative-target action encoding
- registry updates for play, discard, clue-only, and draw transitions
- slot-shift correctness after `jnp.delete` / `jnp.append` style hand mutation

Scenario tests:

- full single-turn traces showing that the right card id is associated with the played or discarded slot after draw replacement

Invariance tests:

- stable card ids survive arbitrary legal slot movement patterns
- action decode results are independent of unrelated hand contents

Integration tests:

- stepping the raw environment and extracting a typed public transition produces deterministic, reproducible event records

### What These Tests Prove

- HSM will not attach future semantics to unstable slot indices
- the new system can reason about the actual environment action space
- later semantic bugs will not be confounded with card-tracking errors

### Success Criteria

- The codec passes against the real environment action encoding for all supported player counts.
- The registry preserves card identity correctly through plays, discards, draws, and reclues.
- Transition extraction is stable enough to serve as the only semantic update input in later milestones.

### Risks And Failure Modes

- Mis-decoding relative clue actions, especially in 3-5 player games
- Incorrect draw-slot bookkeeping after hand compaction
- Hidden information accidentally leaking into transition records that should remain purely public

### Later Milestones That Depend On This

- All later milestones

## Milestone 2: HSM Core Types, Public State, And Per-Observer Memory Skeleton

### What Gets Implemented

- HSM pytree schemas and fixed-capacity configuration
- public state layer
- per-observer semantic state scaffolding
- base identity-domain computation by observer
- support-token, family, exclusion, obligation, and contradiction record schemas
- semantic reducer entry points without full clue logic yet

### Why This Happens At This Stage

The project needs a state container before it can implement any rule semantics. This milestone creates the current-state semantic substrate and the public / observer separation that hidden-information safety depends on.

### Design Decisions That Matter

- HSM state must be fully bounded and static-shape at this stage.
- Per-observer state is required immediately; retrofitting it later would be error-prone.
- Notes are still out of scope as a semantic source of truth; only minimal projection stubs should appear.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/types.py`
- `src/obl/obl_train/conventions/h_group/public_state.py`
- `src/obl/obl_train/conventions/h_group/semantic_memory.py`
- `src/obl/obl_train/conventions/h_group/families.py`
- `src/obl/obl_train/conventions/h_group/exclusions.py`
- `src/obl/obl_train/conventions/h_group/obligations.py`
- `src/obl/obl_train/conventions/h_group/support.py`
- `src/obl/obl_train/conventions/h_group/contradictions.py`
- `src/obl/obl_train/conventions/h_group/notes.py`
- `tests/obl/obl_train/conventions/h_group/test_hsm_types.py`
- `tests/obl/obl_train/conventions/h_group/test_public_state.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/hidden_info_cases.py`

### Tests Required

Unit tests:

- HSM init and reset across player counts
- observer visibility initialization for own versus visible opponent cards
- base identity-domain correctness under visibility
- support-token, family, exclusion, obligation, and contradiction record allocation behavior

Scenario tests:

- reset-state scenarios in 2-player and 5-player games showing correct per-observer visibility differences

Invariance tests:

- observation-equivalent hidden-card permutations leave actor base domains unchanged
- HSM state shape and padding remain static across resets and steps
- no-replay invariant at the schema level: the state contains provenance and current structures, not note checkpoints or inferred-set restore snapshots

Integration tests:

- registry + public state + observer state can be initialized together from a raw reset state

### What These Tests Prove

- the hidden-information boundary is explicit in the data model
- the semantic substrate is JAX-compatible and bounded
- later rule logic can be added without changing the root state contract

### Success Criteria

- A complete HSM state can be initialized for any supported standard Hanabi game size.
- Each observer has distinct visibility-correct identity domains.
- The core state contains no replay-first fields.

### Risks And Failure Modes

- choosing capacities that are too small
- accidentally collapsing observer-specific state into one global note view
- smuggling semantic meaning into note caches instead of families and supports

### Later Milestones That Depend On This

- Milestones 3 through 9

## Milestone 3: Focus, Chop, Unified Play-Clue Semantics, And Save Families

### What Gets Implemented

- doc-faithful focus determination
- doc-faithful chop logic
- clue interpretation for play-clue family creation
- immediate versus delayed branch partitioning inside the unified play-clue system
- 5-save, 2-save, and critical-save family creation
- first complete note projection for play and save categories

### Why This Happens At This Stage

These are the baseline semantic families required before Good Touch, prompt, finesse, or contradiction handling can be layered on top. They define what a clue can mean at all.

### Design Decisions That Matter

- Delayed play must be represented as a branch inside the play-clue family, not as a disconnected side system.
- Focus and chop must be implemented directly from the docs, not inferred from existing flat verifier heuristics.
- Chop-focused clues must preserve ambiguity when both play and save readings remain live.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/rules/__init__.py`
- `src/obl/obl_train/conventions/h_group/rules/focus.py`
- `src/obl/obl_train/conventions/h_group/rules/chop.py`
- `src/obl/obl_train/conventions/h_group/rules/clues.py`
- `src/obl/obl_train/conventions/h_group/rules/saves.py`
- `tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py`
- `tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py`

Modify:

- `src/obl/obl_train/conventions/h_group/notes.py`
- `src/obl/obl_train/conventions/h_group/semantic_memory.py`

### Tests Required

Unit tests:

- focus resolution for all cases in `single-card-focus.md`
- chop resolution including trash-before-chop behavior
- play-clue family branch creation for non-chop and chop-focused clues
- save-family creation for 5-save, 2-save, and critical save

Scenario tests:

- doc-derived cases from:
  - `play-clues.md`
  - `delayed-play-clues.md`
  - `5-save.md`
  - `2-save.md`
  - `critical-save.md`
  - `clue-interpretation.md`

Invariance tests:

- note projection matches the same underlying family state regardless of unrelated visible card order
- cards with simultaneous play and save branches retain both meanings until contradicted

Integration tests:

- full clue transition updates HSM and note projection correctly across multiple observers

### What These Tests Prove

- the semantic engine can create current-state play and save meanings directly from clue events
- delayed play is properly integrated into the play-clue family
- note projection now reflects the documented note language for baseline clue semantics

### Success Criteria

- Focus and chop outputs match the docs on all explicit examples.
- Play, delayed-play, and save note categories project correctly on documented clue cases.
- No part of the implementation still depends on the old flat `play.py` or `save.py` heuristics for canonical behavior.

### Risks And Failure Modes

- incorrectly splitting play and delayed-play into disjoint systems
- mishandling chop-focused ambiguity
- prematurely collapsing ambiguous branches because a visible side card is playable

### Later Milestones That Depend On This

- Milestones 4 through 9

## Milestone 4: Good Touch, Grounded Belief, Reversible Exclusions, And Save-Pressure Overrides

### What Gets Implemented

- Good Touch inference as families plus reversible exclusions
- grounded-belief ordering for note projection
- duplicate and trash eliminations tied to support tokens
- save-pressure override logic so Good Touch eliminations can be retracted when Save Principle requires it
- contradiction handling for public-count and duplicate invalidation that does not yet depend on prompt or finesse

### Why This Happens At This Stage

Play and save families exist now, so the implementation can add the major elimination mechanism that narrows notes and creates the contradiction-sensitive cases that HSM is designed to handle.

### Design Decisions That Matter

- Good Touch must be modeled as defeasible inference, not a one-way destructive filter.
- Save Principle overrides need explicit support strength so later contradictions are explainable.
- Grounded belief must be applied before note projection exactly as required by `figure-layout.md`.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/rules/good_touch.py`
- `src/obl/obl_train/conventions/h_group/rules/save_principle.py`
- `tests/obl/obl_train/conventions/h_group/test_good_touch_and_exclusions.py`

Modify:

- `src/obl/obl_train/conventions/h_group/exclusions.py`
- `src/obl/obl_train/conventions/h_group/support.py`
- `src/obl/obl_train/conventions/h_group/notes.py`
- `src/obl/obl_train/conventions/h_group/semantic_memory.py`

### Tests Required

Unit tests:

- Good Touch side-touch family generation
- reversible exclusion application and invalidation
- duplicate and trash elimination
- save-pressure override precedence

Scenario tests:

- doc-derived cases from:
  - `good-touch-principle.md`
  - `save-principle.md`
  - `minimum-clue-value-principle.md`
- audit-derived cases where a stateless verifier would misclassify a save-driven bad touch

Invariance tests:

- invalidating a Good Touch support retracts only dependent exclusions
- unrelated play or save families survive Good Touch override cases
- note projection changes only after grounded-belief and exclusion recomputation, not by ad hoc mutation

Integration tests:

- clue followed by public-count-changing discard updates notes without replay

### What These Tests Prove

- HSM can represent reversible elimination cleanly
- Save Principle pressure can coexist with Good Touch without global semantic corruption
- current-state reconciliation starts working for nontrivial contradiction-sensitive cases

### Success Criteria

- Good Touch projections match the docs on level-appropriate cases.
- Save Principle overrides invalidate only the expected branches.
- No test relies on historical state restoration to recover correct notes.

### Risks And Failure Modes

- treating Good Touch as irreversible
- letting Save Principle erase too much state
- mixing grounded-belief filtering with hidden-information-unsafe knowledge

### Later Milestones That Depend On This

- Milestones 5 through 9

## Milestone 5: Obligation Engine For Delayed Play, Prompt, And Finesse

### What Gets Implemented

- general obligation engine
- wait-before-play obligations for ambiguous immediate versus delayed play branches
- prompt family creation and prompt status projection
- finesse family creation and finesse status projection
- self-prompt handling where required by the docs
- linkage from prompt and finesse obligations back into play-clue delayed branches

### Why This Happens At This Stage

The basic clue and elimination semantics now exist. The next missing capability is multi-turn waiting behavior, which the audit identifies as a core gap and the docs treat as first-class semantics.

### Design Decisions That Matter

- Obligations must be generic enough to represent delayed-play waiting, prompt, and finesse without creating parallel state machines.
- Status labels such as `Current` and `Waiting` must be projected from obligation state, not stored manually.
- Prompt precedence over finesse must be encoded in the semantic creation rules because the docs require it.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/rules/prompt_finesse.py`
- `tests/obl/obl_train/conventions/h_group/test_prompt_finesse_obligations.py`

Modify:

- `src/obl/obl_train/conventions/h_group/obligations.py`
- `src/obl/obl_train/conventions/h_group/families.py`
- `src/obl/obl_train/conventions/h_group/notes.py`
- `src/obl/obl_train/conventions/h_group/semantic_memory.py`

### Tests Required

Unit tests:

- obligation creation for wait-before-play, prompt, and finesse
- status advancement from waiting to current
- resolution and failure transitions

Scenario tests:

- doc-derived cases from:
  - `delayed-play-clues.md`
  - `prompt.md`
  - `finesse.md`
- selected WillFlame structural cases for hidden, queued, and layered waiting only where doc semantics align

Invariance tests:

- prompt or finesse status changes only in response to supported public events
- delayed-play ambiguity preserves waiting until it resolves
- actor note projection updates without rewriting unrelated families

Integration tests:

- multi-turn clue and response sequences update obligations correctly across the acting seat rotation

### What These Tests Prove

- the engine can carry H-Group promises across turns
- prompt and finesse waiting semantics are explicit and testable
- play-clue and delayed-play behavior are genuinely unified

### Success Criteria

- Prompt and finesse notes project with correct status labels on documented cases.
- Wait-before-play obligations prevent immediate collapse of ambiguous play meanings.
- No waiting behavior depends on replay-era connection snapshots.

### Risks And Failure Modes

- creating one-off prompt logic that does not generalize to delayed play
- letting obligation state depend on actor-unsafe truth
- importing undocumented WillFlame finesse variants beyond the doc-backed scope

### Later Milestones That Depend On This

- Milestones 6 through 9

## Milestone 6: Contradiction Detection And Local Reconciliation

### What Gets Implemented

- contradiction classifier across reveals, duplicates, public count changes, save-pressure overrides, and failed obligations
- dependency-based local invalidation
- current-state re-reduction for affected cards and obligations
- contradiction diagnostics with support-token lineage
- optional lightweight provenance export for debugging only

### Why This Happens At This Stage

The engine now has enough semantic structure for contradictions to matter. This milestone is where HSM most clearly diverges from replay-centered approaches and where the replacement subsystem design must become the actual architecture.

### Design Decisions That Matter

- Reconciliation must be local in dependency space.
- Contradictions must preserve enough explanation to debug failures.
- Debug provenance is allowed; replay as the semantic repair mechanism is not.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/reconciliation.py`
- `tests/obl/obl_train/conventions/h_group/test_reconciliation.py`

Modify:

- `src/obl/obl_train/conventions/h_group/contradictions.py`
- `src/obl/obl_train/conventions/h_group/support.py`
- `src/obl/obl_train/conventions/h_group/semantic_memory.py`
- `src/obl/obl_train/conventions/h_group/notes.py`
- `src/obl/obl_train/conventions/h_group/obligations.py`

### Tests Required

Unit tests:

- contradiction classification by event type
- dependency lookup from support token to families, exclusions, and obligations
- local invalidation behavior

Scenario tests:

- failed prompt cases
- failed finesse cases
- save-pressure override cases
- duplicate invalidation cases
- public reveal mismatch cases
- delayed-play branch collapse after prerequisite becomes impossible

Invariance tests:

- no-replay invariant: reconciliation succeeds with current state only
- local invalidation invariant: unrelated cards retain their meanings
- contradiction logs are explainable and deterministic

Integration tests:

- multi-turn sequences that previously would have required repair checkpoints reconcile correctly inside one stateful HSM path

### What These Tests Prove

- the semantic engine can recover from broken expectations without historical restore logic
- contradiction handling is bounded and explainable
- forced violations and failed promises do not corrupt unrelated semantic state

### Success Criteria

- All contradiction-sensitive doc cases and selected structural reference cases pass without replay.
- The engine can explain which supports were invalidated and why.
- No implementation path restores prior note snapshots as part of semantic correctness.

### Risks And Failure Modes

- over-invalidating on contradiction and erasing too much semantic state
- under-invalidating and leaving dead branches active
- secretly reintroducing replay through hidden “restore previous inferred state” helpers

### Later Milestones That Depend On This

- Milestones 7 through 9

## Milestone 7: Actor Analysis, Mask Projection, Reward Shaping, And Diagnostics

### What Gets Implemented

- `ConventionActionAnalysis` for the current actor
- mapping from actor analysis to mask modes used in training and policy injection
- actor-safe reward event generation
- structured diagnostics for manual play and evaluation

### Why This Happens At This Stage

Only after the semantic engine can create, narrow, wait on, and reconcile meaning should the RL-facing surfaces be derived. Doing this earlier would hard-code unstable semantics into the training loop.

### Design Decisions That Matter

- Actor analysis must read only the current actor’s observer state.
- Reward surfaces must separate pre-action actor semantics from public post-action outcomes.
- Diagnostics should explain action classification in terms of HSM families, obligations, and contradictions.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/actor_view.py`
- `src/obl/obl_train/conventions/h_group/rewards.py`
- `src/obl/obl_train/conventions/h_group/diagnostics.py`
- `tests/obl/obl_train/conventions/h_group/test_actor_view.py`
- `tests/obl/obl_train/conventions/h_group/test_hidden_info_invariance.py`

Modify:

- `src/obl/obl_train/conventions/h_group/adapter.py`
- `src/obl/obl_train/conventions/h_group/semantic_memory.py`

### Tests Required

Unit tests:

- action classification for obligated, consistent, inconsistent, and forced-violation actions
- mask projection for each supported mask mode
- reward event creation using actor-safe inputs

Scenario tests:

- actor response to prompt, finesse, delayed-play wait, and save-pressure situations
- clue and discard cases where multiple legal actions exist but only some are convention-consistent

Invariance tests:

- twin-state hidden-information equivalence for action masks
- twin-state hidden-information equivalence for reward preconditions
- diagnostics do not expose other observers’ hidden-state-only information on actor surfaces

Integration tests:

- HSM state to mask surface end-to-end on real legal move dictionaries from the environment

### What These Tests Prove

- RL-facing outputs are observation-sound
- masks and rewards are now consequences of the semantic engine, not the semantic engine itself
- the training loop can consume convention information without hidden leaks

### Success Criteria

- Actor-facing outputs remain identical across observation-equivalent hidden states.
- Reward shaping never depends on hidden pre-action self-card truth.
- Diagnostics are rich enough to explain every masked action in milestone scenarios.

### Risks And Failure Modes

- leaking other observers’ certainty into the actor view
- collapsing “forced violation” into “broken convention” and mis-shaping rewards
- producing mask modes that do not align with current training config expectations

### Later Milestones That Depend On This

- Milestones 8 and 9

## Milestone 8: Training, Evaluation, Manual, And Proxy Integration

### What Gets Implemented

- environment wrapper carrying HSM state
- compatibility adapter for existing convention calls
- integration into training mask injection and action-loss masking
- integration into evaluation and proxy-eval policy masking
- manual tooling support for notes, obligations, contradictions, and action explanations

### Why This Happens At This Stage

The semantic core is now stable enough to wire into rollout code. Earlier integration would have forced training-time interfaces to chase architectural churn.

### Design Decisions That Matter

- The wrapper should be the canonical way to carry HSM through reset and step.
- Training and proxy evaluation must stop treating raw env state as sufficient convention input.
- Existing flat verifiers may remain for baseline comparison, but the integrated H-Group path must route through HSM only.

### Files And Folders Created Or Modified

Create:

- `src/obl/obl_train/conventions/h_group/wrapper.py`
- `tests/obl/obl_train/conventions/h_group/test_wrapper_integration.py`

Modify:

- `src/obl/obl_train/conventions/utils.py`
- `src/obl/obl_train/train.py`
- `src/obl/obl_train/eval.py`
- `src/obl/obl_train/manual_game.py`
- `src/obl/obl_train/proxy_eval/sample_crossplay.py`
- `src/obl/obl_train/proxy_eval/manual_game.py`
- `src/obl/obl_train/conventions/base.py` only if a thin compatibility shim is still required

### Tests Required

Unit tests:

- wrapper reset and step preserve both raw env state and HSM state
- compatibility adapter returns the same action mask sets as direct actor analysis

Scenario tests:

- end-to-end masked action selection in manual and proxy flows
- reward injection on representative clue, play, discard, prompt, and contradiction cases

Invariance tests:

- wrapper integration does not change raw legal move availability
- actor-facing outputs remain observation-sound after wrapper serialization / deserialization steps if such paths exist

Integration tests:

- `train.py` mask injection path
- `train.py` action-loss masking path
- `sample_crossplay.py` masking path
- `manual_game.py` diagnostics path
- `proxy_eval/manual_game.py` diagnostics path

### What These Tests Prove

- HSM can drive the actual RL surfaces in the repository
- the wrapper and adapter boundaries are correct
- the integrated injector coexists with the existing environment and policy stack

### Success Criteria

- Training and proxy evaluation can run with HSM-backed masking and rewards.
- Manual tooling can render projected notes and contradiction explanations.
- No remaining canonical H-Group path depends on the old stateless verifier modules.

### Risks And Failure Modes

- training code still unwrapping raw env state too aggressively
- proxy evaluation missing HSM state propagation between steps
- manual tooling retaining two-player assumptions longer than intended

### Later Milestones That Depend On This

- Milestone 9

## Milestone 9: Multiplayer Hardening, Reference Corpus Expansion, Performance Validation, And Final Acceptance

### What Gets Implemented

- full multiplayer and hand-size regression matrix
- expanded doc-derived corpus
- curated WillFlame-aligned structural reference corpus where docs agree
- performance and compilation validation for rollout use
- cleanup of temporary compatibility shims and explicit deprecation of any old flat H-Group path that remains only for comparison

### Why This Happens At This Stage

The system must be hardened only after the canonical end-to-end path exists. This milestone turns a semantically correct prototype into a source-of-truth production architecture for future RL experiments.

### Design Decisions That Matter

- The final acceptance corpus must prioritize doc fidelity over reference-implementation parity.
- Performance validation must use realistic rollout shapes, not only isolated unit tests.
- Any compatibility shims retained after this milestone must be explicitly documented as non-canonical.

### Files And Folders Created Or Modified

Create:

- `tests/obl/obl_train/conventions/h_group/test_multiplayer_matrix.py`
- `tests/obl/obl_train/conventions/h_group/test_willflame_reference_cases.py`

Modify:

- `tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/willflame_cases.py`
- relevant integration tests added in prior milestones

Potential cleanup modifications:

- `src/obl/obl_train/conventions/utils.py`
- any temporary compatibility shims introduced in milestone 8

### Tests Required

Unit tests:

- capacity exhaustion guards
- actor-analysis performance-stability helpers if needed

Scenario tests:

- expanded corpus across:
  - early-game clue exhaustion
  - mid-game save pressure
  - double-chop 2 behavior
  - prompt and finesse multi-turn chains
  - contradiction-heavy save-principle cases

Invariance tests:

- multiplayer matrix across 2-5 players and both hand sizes
- observation-soundness across the matrix
- no-replay invariant across the matrix

Integration tests:

- smoke rollout through training and proxy entry points using the canonical H-Group path
- manual diagnostics rendering across representative multiplayer cases
- compile / runtime sanity for JAX execution with HSM state present

### What These Tests Prove

- the implementation is not secretly specialized to the original 2-player, 5-card, 21-action assumptions
- doc semantics remain stable under the full standard Hanabi matrix
- HSM is practical enough to serve as the canonical injector architecture

### Success Criteria

- Full acceptance corpus passes.
- Training and proxy smoke tests run on the canonical H-Group path.
- No unresolved hidden-information leaks remain in actor-facing outputs.
- The codebase has a single canonical H-Group injector path rooted in HSM.

### Risks And Failure Modes

- performance regressions from over-large semantic state
- multiplayer edge cases exposing hidden 2-player assumptions
- reference-implementation drift being mistaken for doc violations

### Later Milestones That Depend On This

- None. This milestone closes the plan.

## Risks, Assumptions, And Discrepancy Notes

### Risks

- The biggest technical risk is hidden-information leakage from current repository patterns that directly inspect omniscient raw environment state. This must be controlled through actor-view projection and continuous invariance testing.
- Prompt and finesse semantics can expand quickly if WillFlame-specific variants are imported indiscriminately. The implementation must stay doc-led.
- Static HSM capacities may be undersized initially. Capacity validation is required early.
- Reward shaping can distort policy training if convention-inconsistent forced-violation states are not separated from avoidable breaks.
- Manual and proxy tools currently include two-player assumptions that may mask multiplayer integration bugs if not addressed directly.

### Assumptions

- The target environment remains standard Hanabi as implemented in `env/hanabi.py` and `env/hanabi_game.py`, with 5 colors, 5 ranks, and the current action encoding scheme.
- The RL policy remains the only action-selection mechanism.
- H-Group semantics are sourced from the docs, not inferred from legacy flat verifier behavior.
- Optional debug provenance may exist, but it is not semantically required for correctness.

### Discrepancy Notes

- The current repository’s flat convention modules encode a small, stateless subset of H-Group and should be treated as baseline comparison aids, not as semantic references.
- The environment exposes omniscient raw state to the training loop. The new injector must treat that as an integration fact, not as permission to use hidden self-card truth in actor projections.
- `docs/h-group-semantic-memory-subsystem-replacement-plan.md` is the repository file that defines the HSM replacement design, even if outside references omit `h-group-` in the filename.
- WillFlame uses replay and restore-style mechanisms in several H-Group paths. Those implementations are useful for scenario discovery, but they must not dictate the semantic repair architecture here.
- Some WillFlame hidden, queued, or layered finesse scenarios go beyond the explicit text in `docs/h-group/`. They may be used only when the semantics are compatible with the docs and the RL-injector scope.
- `src/obl/obl_train/proxy_eval/manual_game.py` currently contains two-player assumptions. Those are integration constraints, not semantic authority.

## Final Acceptance Criteria

The H-Group convention injector is complete only when all of the following are true:

- The canonical H-Group path is rooted in HSM and uses notes only as derived views.
- The injector supports 2-5 players and both 4-card and 5-card hands.
- Stable card identities are used throughout semantic state and contradiction handling.
- Play clues and delayed-play clues are implemented as one play-clue system with explicit waiting semantics.
- Prompt and finesse waiting structures are represented as obligations, not implicit comments or replay-era links.
- Good Touch eliminations are reversible and can be overridden by Save Principle without semantic corruption.
- Contradictions are handled by local invalidation and current-state reconciliation, not by replay as the core repair mechanism.
- Actor-facing masks, rewards, and diagnostics are observation-sound for the acting player.
- Training, evaluation, manual tooling, and proxy evaluation all operate through the canonical HSM-backed integration path.
- The doc-derived semantic corpus passes.
- The hidden-information invariance corpus passes.
- The multiplayer and hand-size regression matrix passes.
- Selected WillFlame structural reference cases that are compatible with the docs pass.
- The implementation is strong enough that later milestone-specific coding agents can use this document as the source of truth without needing a separate architectural rewrite.
