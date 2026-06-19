# H-Group Semantic Memory Subsystem Replacement Plan

## Executive Summary

This document replaces the note / memory / storage / repair portion of the current H-group implementation plan with a different core design.

The current plan improves on WillFlame's mutable `rewind(...)` approach by proposing checkpointed public replay, but it still treats contradiction handling as a past-state restoration problem. That is the wrong center of gravity for this subsystem.

The replacement proposed here is a **Justified Semantic Memory (JSM)** subsystem:

- human-readable "notes" become a derived view, not the primary stored state,
- each step stores the active semantic commitments that currently justify those notes,
- every narrowing decision is stored with provenance and reversibility,
- prompt / finesse / save-related waiting state is stored as first-class obligations,
- contradictions are handled by **local invalidation and re-reduction of current memory**, not by restoring historical snapshots.

The key design move is simple:

1. never destructively overwrite semantic deductions without keeping their support,
2. never encode repair as "go back and try again",
3. instead, store enough structure in the current-step memory model that later public evidence can directly deactivate only the assumptions that failed.

This matches the H-group docs more closely, fits JAX better, and makes the resulting engine easier to test, batch, and reason about.

## Scope And Replacement Boundary

This document is intentionally narrow. It does **not** rewrite the full H-group convention injector plan. It replaces only the subsystem that the current plan describes as:

- note representation,
- waiting-connection storage,
- contradiction and repair,
- checkpointed replay,
- and the parts of the root state / module layout that exist only to support that replay-centered design.

This document is intended to supersede or materially revise the following parts of `docs/h-group-convention-injector-implementation-plan.md`:

- `Note Representation`
- `Waiting Connections`
- `Contradiction And Repair Model`
- the `event_log`, `checkpoint_index`, and related replay fields in `HGroupPublicState`
- the `previous_inferred`, `repair_epoch`, and replay-oriented restoration fields in `HGroupPlayerState`
- the file responsibilities currently assigned to `history.py`, `notes.py`, `repair.py`, and `debug_replay.py`
- `Milestone 6 - Contradiction Handling, Save Overrides, Forced Violations, And Repair`

Everything else in the broader plan should be treated as still in scope unless this document explicitly says otherwise.

## Evidence And Grounding

This replacement plan is based on direct inspection of the repo, the H-group docs, and the WillFlame reference implementation. The most important materials reviewed were:

| Area | Files inspected | Why they matter |
| --- | --- | --- |
| Current repo gap analysis | `docs/h-group-audit.md` | Defines the architectural gap between the current stateless verifier system and a real H-group engine. |
| Current implementation plan | `docs/h-group-convention-injector-implementation-plan.md` | Defines the current replay-centered design being replaced here. |
| H-group semantic source docs | `docs/h-group/figure-layout.md`, `clue-interpretation.md`, `delayed-play-clues.md`, `good-touch-principle.md`, `save-principle.md`, `2-save.md`, `critical-save.md`, `prompt.md`, `finesse.md`, `chop.md`, `single-card-focus.md`, `early-game.md` | Define what notes mean, when ambiguity must be preserved, how prompt/finesse waiting state behaves, and how Save Principle overrides other principles. |
| Current repo convention code | `src/obl/obl_train/conventions/base.py`, `utils.py`, `play.py`, `prompt.py`, `gtp.py`, `chop.py`, `save.py` | Shows the current stateless masking/verifier architecture and its 2-player / 5-card assumptions. |
| Current repo integration points | `src/obl/obl_train/train.py`, `eval.py`, `proxy_eval/sample_crossplay.py`, `manual_game.py`, `env/hanabi.py`, `env/hanabi_game.py` | Shows how convention state must fit into the JAX env, wrappers, training loop, and eval / proxy tools. |
| WillFlame persistent card and game state | `third_party/willflame-bot/src/basics/Card.js`, `basics/Game.js`, `basics/helper.js`, `conventions/h-player.js`, `conventions/h-group.js` | Shows the real persistent semantic structures used by a working H-group implementation. |
| WillFlame clue / turn / repair logic | `third_party/willflame-bot/src/conventions/h-group/clue-interpretation/interpret-clue.js`, `connection-helper.js`, `update-turn.js`, `update-wcs.js`, `interpret-play.js`, `interpret-discard.js` | Shows where waiting connections, local invalidation, note restoration, and rewinds are currently used. |
| WillFlame behavior tests | `third_party/willflame-bot/test/h-group/level-1/play-clues.js`, `good-touch-principle.js`, `special-moves.js` | Provides concrete failure and repair scenarios that the new subsystem must support. |

The most important evidence that drives this redesign is:

- `docs/h-group/figure-layout.md` explicitly states that a note is a summary of the **current** interpretation and that a player should **not** need to rewind the game to understand what a card currently means.
- `docs/h-group-audit.md` identifies persistent per-card notes, waiting connections, and all-player updates after every action as the hidden requirements missing from the current repo.
- the WillFlame code already contains substantial local invalidation machinery such as `remove_finesse(...)`, `reset_inferences()`, `checkFix(...)`, and waiting-connection cleanup. Rewind remains necessary there mostly because the stored state is not fully factored into reversible current commitments.

## Why The Current Notes / Replay Design Should Be Replaced

### 1. The H-group docs already define notes as current-state summaries

The docs do not treat notes as historical logs. They treat notes as the current semantic meaning of cards after all public evidence so far.

That implies the primary problem is:

- storing the right current commitments,
- not storing enough historical snapshots to restore an older interpretation.

### 2. Checkpointed replay stores too much of the wrong thing

The current plan proposes:

- a public event log,
- sparse checkpoints of `HGroupState`,
- bounded replay from the nearest checkpoint,
- and restoration fields analogous to `old_inferred` / `info_lock`.

That is mechanically safer than unrestricted mutable rewind, but architecturally it is still a rewind system. It stores whole prior states because the current state does not explicitly preserve enough reversible structure.

The design question should be reversed:

- instead of storing old whole states so they can be revisited,
- store the current semantic deductions in a form that can be selectively retracted.

### 3. WillFlame's rewinds are largely compensating for destructive note mutation

The WillFlame implementation already hints at the better design:

- `old_inferred`
- `info_lock`
- `waiting_connections`
- `remove_finesse(...)`
- `reset_inferences()`
- `checkFix(...)`

These are all local repair concepts. Rewind appears when those local repair fields are insufficient to reconstruct alternate surviving branches after prior destructive updates.

The right JAX adaptation is therefore **not** "checkpoint the destruction and replay it." The right adaptation is to stop making irreversible semantic mutations in the first place.

### 4. Replay-centric repair is a poor fit for batched JAX rollouts

Replay introduces:

- irregular work proportional to contradiction depth,
- heavy memory cost from sparse checkpoints of large pytrees,
- awkward batching when different environments rewind by different amounts,
- and correctness logic that is split between normal forward updates and exceptional replay paths.

For this subsystem, the JAX-native ideal is:

- one current state,
- fixed-size provenance-bearing memory arrays,
- a bounded local reconciliation pass,
- and no dependence on full-state restoration.

### 5. The current plan does not fully solve ambiguity storage

H-group Level 1 frequently requires one card to carry simultaneous meanings:

- `Play` and `Delayed Play`
- `Play` and `2 Save`
- `Play` and `Critical Save`
- prompt / finesse statuses layered onto cards touched earlier
- Good Touch assumptions on side-touched cards that may later prove impure due to Save Principle

If the system stores one mutable "best current note" and plans to repair later via replay, it is encoding ambiguity too late. The ambiguity needs to be first-class state from the moment the clue is interpreted.

## Design Goals

The replacement subsystem must satisfy all of the following.

### Primary goals

1. **Current-step completeness**
   - At any turn, the current memory representation must be sufficient to explain the current note state without consulting prior full states.

2. **Reversible deductions**
   - No major semantic narrowing should require snapshot restore in order to be undone.

3. **First-class ambiguity**
   - Multiple surviving clue interpretations must be stored concurrently, not reconstructed after failure.

4. **First-class obligations**
   - Prompt and finesse waiting state must be represented as explicit ongoing obligations, not as loose card flags.

5. **Actor-safe semantics**
   - The subsystem must never use hidden self-card truth to repair or reinterpret notes.

6. **JAX-native structure**
   - The storage model must use immutable pytrees, static shapes, bounded per-game memory, and predictable per-step work.

7. **Integration friendliness**
   - The subsystem must fit the broader engine / wrapper / outputs / RL integration proposed in the main implementation plan.

### Secondary goals

1. Debuggability: contradictions should be attributable to specific prior assumptions.
2. Testability: unit tests should be able to assert local invalidation behavior directly.
3. Memory efficiency: avoid storing full checkpoints of the entire semantic state.

## Non-Goals

This subsystem plan does **not** attempt to:

1. redesign the full H-group clue-finding / action-selection stack,
2. implement Level 2 fix clues or non-Level-1 conventions,
3. remove all event provenance from the engine,
4. eliminate optional offline replay-style debug tooling for manual diagnosis,
5. fully optimize memory layout before the semantic model is proven correct.

## Semantic Constraints From The H-Group Docs

The replacement design must respect the following documented facts.

### Notes are current semantic summaries

From `docs/h-group/figure-layout.md`:

- notes are not permanent historical records,
- notes are updated after every observed action,
- clue information can stay the same while note meaning narrows,
- and a player should not need to rewind the game to understand what a card currently means.

### Every card can carry convention semantics

From the docs and the audit:

- focus cards carry play / delayed-play / save ambiguity,
- side-touched cards carry Good Touch semantics,
- cards in prompt chains carry prompt status fields,
- and these semantics matter even when the card is not immediately actionable.

### Ambiguity must be preserved, not prematurely collapsed

Examples required by the docs include:

- `Play: {y2}, Delayed Play: {r2,b2,w2}, 2 Save: {r2,b2,w2}`
- `Play: {b2}, Critical Save: {b4}`
- `Play: {y3}, Delayed Play: {r3}, Critical Save: {g3}`

These are not debugging comments. They are operational note states.

### Prompt and finesse are multi-turn and ordered

From `prompt.md` and `finesse.md`:

- the engine must track current and waiting prompted cards,
- prompt order can change as cards are played or ruled out,
- prompt / finesse failure changes the meaning of other cards,
- and these obligations can span several turns.

### Save Principle can override Good Touch

From `save-principle.md`:

- some side touches are intentionally impure,
- the clue is still correct because saving is more important than pure Good Touch behavior,
- so the subsystem must preserve the semantic consequences of that forced clue without treating side-touch deductions as irreversible truth.

### Chop is semantic, not just raw clue-state

The docs and WillFlame both require chop to depend on convention state:

- clued but semantically "saved" cards can move chop,
- trash-before-chop matters,
- and a note-aware chop model is required.

## Repo And Integration Constraints

### Current repo architecture

The current repo does not have a persistent H-group engine. It has:

- `BaseConventionVerifier` and `UnionConventionVerifier` in `src/obl/obl_train/conventions/base.py`,
- stateless per-step verifiers such as `play.py`, `prompt.py`, `gtp.py`, `save.py`, `chop.py`,
- and `BaseConventionRewardWrapper`, which currently stores only `env_state`.

The replacement subsystem must therefore fit into the broader stateful engine architecture already proposed in the main plan.

### Hanabi env constraints

From `env/hanabi.py` and `env/hanabi_game.py`:

- hand size is 5 in 2P/3P and 4 in 4P/5P,
- action dimensions vary by player count, hand size, clue target count, and clue dimensions,
- slot arrays shift on play / discard because the env uses `jnp.delete` and appends a new draw,
- `num_cards_dealt` is available and can support stable draw-order card ids.

This subsystem therefore must:

- use stable card ids independent of slot movement,
- never hardcode 2 players, 5-card hands, or 21 actions,
- and attach all long-lived semantics to stable card ids.

### Training / eval / proxy constraints

The eventual engine still needs to expose:

- actor-facing action masks,
- reward features,
- debug summaries for manual tools,
- and a pure pytree state that can live beside `env_state` in the wrapper.

This subsystem should therefore maintain **derived caches** that downstream modules can read cheaply, even though the deeper source of truth is richer than a simple note mask.

## Replacement Architecture: Justified Semantic Memory

### Core idea

Replace the current "note state plus replay repair" model with a **Justified Semantic Memory (JSM)** model.

In JSM, the current state is decomposed into six layers:

1. **Base visibility envelope**
   - what a player could know from raw env observation and public state even without H-group semantics.

2. **Positive semantic families**
   - active convention meanings attached to cards such as `PLAY`, `DELAYED_PLAY`, `2_SAVE`, `CRITICAL_SAVE`, `GOOD_TOUCH`, `PROMPT`, `FINESSE`, or `TRASH`.

3. **Reversible exclusions**
   - reasons certain identities are currently ruled out.

4. **Obligations**
   - active waiting structures for prompt / finesse style commitments.

5. **Support tokens**
   - the assumptions or dependency handles that justify families and exclusions.

6. **Derived note views**
   - the current note masks, statuses, chop/saved/trash caches, and manual-tool strings derived from the active layers above.

The crucial rule is:

- the engine stores **why** a deduction exists,
- not just the post-deduction mask.

When later public evidence breaks that reason, the engine invalidates the affected support token and recomputes the current note view from whatever justified structure remains active.

No full-state rewind is required.

### Notes are derived, not primary

Under this design:

- a human-readable note string is a projection,
- `possible_identities` is a derived cache,
- `inferred_identities` is a derived cache,
- prompt status is a projection of obligation state,
- and "reset" means removing broken supported families and exclusions, not restoring a prior snapshot.

This is a better match for both the H-group docs and the needs of a JAX rollout engine.

### Action bundles, not checkpoints

The subsystem still needs per-action provenance, but not for replay.

Each public action produces an **Action Bundle**:

- the bundle records which semantic families, exclusions, obligations, and support tokens were created by that action,
- later contradictions can target those exact structures,
- and manual tooling can inspect the bundle graph for diagnosis.

An action bundle is a provenance container, not a replay record.

## Proposed State And Data Model

This section describes what the subsystem should store per public state, per player, per card, per action, per obligation, and per contradiction.

### 1. Public memory layer

The public layer stores only objective game facts and provenance counters.

Recommended fields:

| Field | Purpose |
| --- | --- |
| `turn_index` | Current convention turn count. |
| `current_player` | Seat to act. |
| `early_game_active` | Early-game phase tracking. |
| `slot_card_ids[num_players, hand_size]` | Stable card ids in current slots. |
| `card_owner[deck_size]` | Owner of each stable card id. |
| `card_slot[deck_size]` | Current slot index or inactive sentinel. |
| `card_active[deck_size]` | Whether card is still in a hand. |
| `revealed_identity_mask[deck_size, num_identities]` | Public singleton identity for played/discarded/revealed cards. |
| `discard_counts[num_identities]` | Public discard multiplicities. |
| `fireworks[num_colors]` | Public stack heights. |
| `info_tokens`, `life_tokens` | Public resources. |
| `next_bundle_id`, `next_support_id`, `next_obligation_id` | Monotonic provenance allocators. |
| `action_trace[max_turns]` | Optional lightweight action metadata for diagnostics only. |

Fields explicitly removed from the current plan:

- `event_log` as a replay substrate,
- `checkpoint_index`,
- `checkpoint_valid`,
- sparse `HGroupState` checkpoint storage.

### 2. Per-player semantic memory layer

Each player needs a perspective-local semantic memory store because own-hand uncertainty differs by player.

Recommended top-level fields:

| Field | Purpose |
| --- | --- |
| `base_possible[deck_size, num_identities]` | Actor-safe base envelope before convention deductions. |
| `active_possible_cache[deck_size, num_identities]` | Derived current possible identities after active exclusions and locks. |
| `active_inferred_cache[deck_size, num_identities]` | Derived current semantic note union for the card. |
| `note_kind_masks[deck_size, num_note_kinds, num_identities]` | Derived per-kind note projection. |
| `status_cache[deck_size]` | Derived current status enum. |
| `focused_card_id` | Derived focus cache for the most recent clue context when needed. |
| `chop_card_id` | Derived current chop cache. |
| `saved_mask[deck_size]` | Derived saved/chop-moved cache. |
| `trash_mask[deck_size]` | Derived trash cache. |
| `contradiction_mask[deck_size]` | Whether any contradiction currently touches the card's active memory. |
| `families[...]` | Positive semantic family slots. |
| `exclusions[...]` | Reversible exclusion slots. |
| `obligations[...]` | Active prompt/finesse obligation slots visible to this player. |
| `supports[...]` | Support token slots. |
| `contradictions[...]` | Contradiction ledger slots. |

The derived caches above are preserved because the broader engine, outputs, and tests need cheap current-state reads. The source of truth, however, is the deeper memory store.

### 3. Per-card base envelope

Every stable card id should carry, per player:

| Field | Purpose |
| --- | --- |
| `base_possible_mask` | Actor-safe identity mask from raw observation and public knowledge. |
| `clue_color_mask`, `clue_rank_mask` | Direct clue history constraints from the env. |
| `first_touch_bundle_id` | Which action bundle first touched this card. |
| `last_touch_bundle_id` | Most recent touching clue bundle. |
| `newly_touched_on_last_clue` | Needed for focus and note-update logic. |
| `chop_when_first_clued` | Doc-required metadata for future interpretation. |
| `public_reveal_state` | Whether the card identity has become public. |

This is the "raw envelope" on top of which semantic memory is layered.

### 4. Positive semantic family record

A **semantic family** is one currently active interpretive branch attached to a card.

Recommended fields:

| Field | Purpose |
| --- | --- |
| `family_id` | Stable slot-local id for diagnostics and references. |
| `card_id` | Stable card id. |
| `family_kind` | Example values: `PLAY`, `DELAYED_PLAY`, `TWO_SAVE`, `FIVE_SAVE`, `CRITICAL_SAVE`, `GOOD_TOUCH`, `PROMPT_TARGET`, `PROMPT_CONNECTOR`, `FINESSE_TARGET`, `FINESSE_CONNECTOR`, `TRASH`, `PUBLIC_LOCK`. |
| `identity_mask[num_identities]` | Which identities this family currently supports. |
| `source_bundle_id` | Action bundle that created the family. |
| `support_token_ids[max_support_refs]` | Which assumptions justify this family. |
| `obligation_id` | Optional obligation dependency. |
| `strength` | `HARD`, `SOFT`, `PROVISIONAL`, or `FORCED`. |
| `display_priority` | Controls note rendering order only. |
| `active` | Whether the family currently participates in note reduction. |
| `resolved_state` | `ACTIVE`, `SATISFIED`, `INVALIDATED`, `SUPERSEDED`, or `CONSUMED`. |
| `visibility_scope` | Public/common vs perspective-local. |

Important rule:

- chop-focused clues that can legally mean both play and save create **multiple active families immediately**,
- they are not collapsed to one mutable note and later "recovered" by repair.

### 5. Reversible exclusion record

An **exclusion** is any reason an identity should currently be removed from a card's possible set.

Examples:

- Good Touch elimination,
- duplicate elimination,
- public count elimination,
- prompt/finesse consequence elimination,
- lock-induced narrowing,
- contradiction-induced identity removal.

Recommended fields:

| Field | Purpose |
| --- | --- |
| `card_id` | Stable card id. |
| `identity_mask[num_identities]` | Identities excluded by this record. |
| `reason_kind` | `GOOD_TOUCH_ELIM`, `DUPLICATE_ELIM`, `PUBLIC_COUNT_ELIM`, `PROMPT_ELIM`, `SAVE_OVERRIDE_ELIM`, etc. |
| `source_bundle_id` | Action bundle that created the exclusion. |
| `support_token_ids[max_support_refs]` | Dependencies required for the exclusion to remain active. |
| `strength` | `HARD` for public facts, `SOFT` or `PROVISIONAL` for semantics that can later fail. |
| `active` | Whether this exclusion currently contributes to `active_possible_cache`. |

This exclusion ledger is the central replacement for `old_inferred`-style restoration.

If an exclusion is later invalidated, the corresponding identities simply re-enter the derived possible set. No rewind is needed because the exclusion was never applied irreversibly.

### 6. Action bundle record

Every public clue / play / discard / draw-related convention transition should allocate one **Action Bundle**.

Recommended fields:

| Field | Purpose |
| --- | --- |
| `bundle_id` | Provenance key. |
| `turn_index` | Turn when created. |
| `actor`, `target` | Public action seats. |
| `action_kind` | `CLUE_COLOR`, `CLUE_RANK`, `PLAY`, `DISCARD`, `TURN_UPDATE`, `DRAW_UPDATE`, etc. |
| `touched_card_ids[max_touched]` | Cards directly touched by the action. |
| `focus_card_id` | Focus card if the action was a clue. |
| `created_family_refs[...]` | Slots allocated by the action. |
| `created_exclusion_refs[...]` | Exclusion slots allocated by the action. |
| `created_obligation_refs[...]` | Obligation slots allocated by the action. |
| `created_support_refs[...]` | Support tokens allocated by the action. |
| `force_flags` | `SAVE_OVERRIDE`, `FORCED_VIOLATION`, `TEMPO`, etc. |
| `active` | For diagnostics and possible compaction. |

An action bundle is not a checkpoint and not a replay event source. It exists so the engine can say, later:

- "this contradiction invalidated the side-touch purity assumption created by bundle 17,"
- not "restore turn 14 and replay forward."

### 7. Obligation record

Waiting connections should be redesigned as **obligations**, not just waiting note fragments.

Recommended fields:

| Field | Purpose |
| --- | --- |
| `obligation_id` | Stable id. |
| `obligation_kind` | `PROMPT`, `FINESSE`, or future related kinds. |
| `source_bundle_id` | Clue/action that created the obligation. |
| `focus_card_id` | Card whose meaning depends on the chain. |
| `focus_family_id` | Family that this obligation helps justify. |
| `reacting_player` | Current seat expected to act. |
| `chain_card_ids[max_chain_len]` | Ordered connecting cards. |
| `chain_identity_masks[max_chain_len, num_identities]` | What each step is expected to be. |
| `current_index` | Current step in the chain. |
| `state` | `ACTIVE`, `WAITING`, `SATISFIED`, `FAILED`, `INVALIDATED`, `AMBIGUOUS_PASSBACK`, `SELF_PASSBACK`. |
| `support_token_ids[max_support_refs]` | Dependencies for the obligation itself. |
| `prompt_status_projection[max_chain_len]` | `CURRENT`, `WAITING`, or `NONE` for note rendering. |
| `active` | Whether the obligation is still live. |

This record is the source of truth for prompt/finesse waiting behavior. The per-card note status is derived from it.

### 8. Support token record

A **support token** is the explicit handle for anything that may later break.

Examples:

- "this side-touch Good Touch elimination assumes the clue was purity-preserving,"
- "this focus family depends on a live prompt obligation,"
- "this delayed play branch depends on the stack eventually making these ranks connectable,"
- "this family is only valid if this clue remains interpretable as a 2-save."

Recommended fields:

| Field | Purpose |
| --- | --- |
| `support_id` | Stable token id. |
| `support_kind` | `CLUE_BRANCH`, `GOOD_TOUCH_PURITY`, `OBLIGATION_STEP`, `STACK_DEPENDENCY`, `SAVE_OVERRIDE`, `PUBLIC_REVEAL`, etc. |
| `source_bundle_id` | Action bundle that created the token. |
| `parent_support_ids[max_parent_refs]` | Optional support ancestry. |
| `state` | `ACTIVE`, `SATISFIED`, `BROKEN`. |
| `break_reason` | Contradiction category if broken. |
| `active` | Slot use flag. |

Support tokens are the mechanism that turns contradiction repair into local invalidation instead of replay.

### 9. Contradiction record

Contradictions should be stored explicitly rather than hidden inside a replay path.

Recommended fields:

| Field | Purpose |
| --- | --- |
| `contradiction_id` | Stable diagnostics id. |
| `trigger_turn` | Turn when contradiction became public. |
| `contradiction_kind` | `PUBLIC_IDENTITY_CONTRADICTION`, `BROKEN_PROMPT`, `BROKEN_FINESSE`, `FORCED_SIDE_TOUCH_FAILURE`, `DUPLICATE_INVALIDATION`, `EMPTY_INTERSECTION`, etc. |
| `trigger_bundle_id` | Which new action exposed the contradiction. |
| `affected_card_ids[max_affected_cards]` | Cards touched by the invalidation. |
| `affected_support_ids[max_affected_supports]` | Support tokens broken by the contradiction. |
| `affected_obligation_ids[max_affected_obligations]` | Waiting chains impacted. |
| `resolution_kind` | `INVALIDATE_FAMILIES`, `DROP_EXCLUSIONS`, `CLOSE_OBLIGATION`, `DOWNGRADE_TO_BASE_ENVELOPE`, etc. |
| `active` | Diagnostics slot flag. |

These records are useful for tests, manual tools, and reward / telemetry features, but they are not used to reconstruct past state.

## What The System Stores At Each Step

This subsection answers the design question directly.

At each step, the system should preserve:

1. **Base actor-safe identity envelopes**
   - what the player knows from raw env observation and public state.

2. **Current positive semantic families**
   - every surviving play / save / Good Touch / prompt / finesse interpretation branch.

3. **Current negative semantic deltas**
   - every exclusion currently narrowing a card, with provenance.

4. **Current obligation state**
   - every live prompt/finesse chain and its current expected step.

5. **Current support dependencies**
   - exactly which assumptions must remain true for each family and exclusion.

6. **Current contradiction ledger**
   - which assumptions have already broken and what cleanup they caused.

7. **Current derived view**
   - the current note masks, statuses, chop, saved, trash, and actor-facing outputs.

That combination is what allows future repair to happen from the present state instead of from historical snapshots.

## Update Rules In The New Model

### 1. Clue interpretation

When a clue is observed, the engine should:

1. decode touched cards and focus from current note-aware state,
2. create one action bundle,
3. allocate support tokens for each legal clue interpretation branch,
4. create all focus-card families that are currently legal,
5. create side-touch families and exclusions with the correct purity / override support,
6. create obligations for prompt/finesse chains when applicable,
7. update derived caches by reducing the now-active memory store.

Important behavioral rule:

- **all legal ambiguity branches are stored immediately**.

For example, a chop-focused rank-2 clue that can mean both play and 2-save creates:

- one or more `PLAY` / `DELAYED_PLAY` families,
- one `TWO_SAVE` family,
- associated support tokens for each branch,
- and any prompt / finesse obligations implied by the play branch.

The subsystem does **not** commit to one branch and rely on later replay to recover the other.

### 2. Good Touch and side-touch handling

Good Touch is the hardest part to store correctly without replay.

The replacement rule is:

- Good Touch consequences should be stored as reversible exclusions and positive side-touch families,
- and those deltas must be tied to explicit purity / override support tokens.

That means:

- pure side-touch eliminations can stay active as long as their support stays active,
- forced save-side touches can still create semantic consequences,
- but those consequences are tagged as dependent on a support token that can later break,
- and breaking that token simply removes the deltas.

This directly replaces the current need to "rewind to before the clue and reinterpret the clue differently."

### 3. Play and discard updates

When a play or discard reveals public identity, the engine should:

1. create a reveal bundle,
2. write a hard `PUBLIC_LOCK` family for that card,
3. invalidate any incompatible semantic families,
4. invalidate any exclusions that depended on assumptions now broken,
5. update public discard/firework counts,
6. resolve affected obligations,
7. rerun note reduction to a fixpoint.

This is the primary replacement for WillFlame's "card revealed wrong, rewind to drawn index and identify."

### 4. Prompt / finesse turn update

At turn update, the engine should examine each live obligation and classify the new action relative to the current expected step:

- satisfied,
- retained,
- passback,
- self-passback,
- invalidated by discard,
- invalidated by contradictory play,
- or still waiting.

The obligation record is updated directly. If an obligation fails:

- its support tokens break,
- dependent connector and focus families deactivate,
- dependent exclusions drop,
- derived note views are recomputed.

No historical restore occurs.

### 5. Draw and slot movement

Stable card ids are the anchor.

On draw / slot shift:

- update `slot_card_ids`, `card_owner`, and `card_slot`,
- do not move semantic memory between cards,
- initialize a blank per-player memory envelope for the new stable card id,
- recompute derived chop and focus caches from current semantic memory.

Because semantics are attached to stable card ids, slot movement does not require special repair logic.

## Contradiction Handling Without Rewind

### The new repair model

The new model replaces replay with **local reconciliation**:

1. detect newly broken support,
2. invalidate affected families / exclusions / obligations,
3. recompute derived current-state caches,
4. iterate until no new family becomes empty or unsupported.

This is a fixpoint over the **current memory store**, not a traversal of historical states.

### Contradiction categories

The engine should classify contradictions at least into these categories:

1. **Public identity contradiction**
   - A play/discard reveal is incompatible with an active family.

2. **Broken prompt**
   - The expected prompted card was not played and no legal passback/self-passback rule preserves the branch.

3. **Broken finesse**
   - The expected finesse did not occur or became impossible.

4. **Forced side-touch failure**
   - A side-touch interpretation depended on purity but later public evidence shows the clue was functioning as a forced save / override.

5. **Duplicate / count invalidation**
   - Public counts make an active family or exclusion impossible.

6. **Empty intersection**
   - A family's identity mask no longer intersects the active possible set.

Each contradiction should break support tokens, not restore checkpoints.

### Repair boundaries

The support-token design provides precise repair boundaries:

- only the deltas that depended on broken support are removed,
- unaffected clue interpretations remain active,
- unrelated card notes do not get recomputed from older historical states,
- and ambiguity that was already stored continues to survive.

This is especially important for scenarios where one branch of a clue fails but another remains valid.

### Reset semantics in the new model

In the replay-centered plan, "reset" means something close to "rebuild a prior state and replay."

In the new model, "reset" means:

- deactivate broken families and exclusions,
- keep all still-supported families,
- reduce the card back to the remaining supported interpretation,
- or, if no interpretation remains, fall back to the base actor-safe envelope plus a contradiction flag.

That is the correct current-state definition of reset for this subsystem.

### Worked failure modes

The table below shows how key failure cases should work under the new design.

| Scenario | Replay-centered behavior | Justified semantic memory behavior |
| --- | --- | --- |
| Chop-focused clue is both play and 2-save | Keep one mutable note, later replay if branch fails | Store both families immediately; public evidence later invalidates one support branch |
| Save Principle side-touch violates pure Good Touch reading | Create side-touch deductions, later replay / restore when contradiction appears | Store side-touch deltas with purity support tokens; if purity breaks, drop only those deltas |
| Prompt later proven false | Rewind to earlier clue interpretation and ignore a connection | Break the obligation's support token, remove prompt-dependent families/exclusions, keep alternate surviving families |
| Own play/discard reveals card inconsistent with prior self-inference | Rewind to drawn index and identify | Add hard public reveal lock, invalidate incompatible families, re-reduce current memory |
| Duplicate reveal invalidates prior narrowing | Replay from earlier point before duplicate assumption | Invalidate the exclusion / family support that depended on the old uniqueness assumption |

## Why This Avoids Rewind As The Central Mechanism

This design avoids rewind because it changes what is stored.

The subsystem no longer relies on:

- old whole-state snapshots,
- restoring the nearest checkpoint,
- or replaying public actions to reconstruct alternate surviving interpretations.

Instead, it relies on:

1. storing **all current surviving semantic branches** at creation time,
2. storing every narrowing step as a **reversible delta**,
3. storing prompt/finesse chains as **explicit current obligations**,
4. storing broken assumptions as **support-token invalidations**,
5. deriving notes from active memory rather than mutating notes directly.

That is the correct first-principles replacement for rewind thinking.

## Public State vs Actor-Visible State vs Internal Representation

The subsystem must maintain a strict visibility boundary.

### Public layer

Public state contains only:

- slot/card ownership,
- public reveals,
- discard/firework counts,
- action provenance ids,
- and other rollout-structural facts.

### Player-perspective layer

Each player's semantic memory is built from:

- their own actor-safe base envelope,
- public action bundles,
- public outcomes,
- and convention deductions that do not use hidden self-card truth.

### Internal representation rule

The engine may internally keep richer provenance than what a player would verbally say, but it may **not**:

- shortcut contradiction resolution with hidden actual card identity,
- or use private truth to decide which clue branch "must have been intended."

The current memory representation can be richer than the note string, but it must remain actor-safe.

## JAX And Rollout Design Constraints

### Static shape strategy

All memory stores should be fixed-capacity arrays with configuration bounds such as:

- `max_turns`
- `max_families_per_card`
- `max_exclusions_per_card`
- `max_obligations`
- `max_support_tokens`
- `max_contradictions`

These should be treated as part of `HGroupConfig`.

The important JAX property is not minimality. It is predictability:

- fixed shapes,
- pure updates,
- bounded passes,
- and no full-state rewind branch.

### Recommended update pattern

Per step:

1. apply public env transition,
2. emit new action bundle data,
3. run a bounded `lax.scan` or equivalent reduction over:
   - support invalidation,
   - family survivorship,
   - exclusion survivorship,
   - obligation progression,
   - derived cache rebuild,
4. emit the updated `HGroupState`.

This is much cleaner for batching than checkpoint restore plus replay.

### Memory cost tradeoff

The new model stores:

- one current semantic ledger,
- one bounded provenance ledger,
- no periodic full-state checkpoints.

That is a better tradeoff than checkpointing `possible_identities`, `inferred_identities`, waiting structures, and caches for every replay stride.

### Optional debug replay

A debug-only replay or trace inspector may still exist for developer tooling if useful.

However:

- it must not be part of the semantic correctness path,
- it must not be required for contradiction repair,
- and the engine must be fully correct when only the current memory store is available.

## Integration With The Rest Of The Existing Plan

### What stays the same

The broader implementation plan should still keep:

- a dedicated `hgroup/` package,
- stable card ids,
- actor projection from env state,
- focus and chop modules,
- clue / play / discard / turn-update modules,
- a wrapper that stores `env_state` beside convention state,
- actor-facing outputs derived from convention state.

### What changes

The following design directions from the current plan should change:

1. **Replace checkpoint replay with current-state reconciliation**
   - The engine should not repair by restoring a checkpoint and replaying public events.

2. **Replace note-as-state with memory-as-state**
   - "Notes" become a rendered view of semantic memory.

3. **Replace restoration snapshots with reversible deltas**
   - `previous_inferred` / `old_inferred` analogs should not be the primary restoration strategy.

4. **Replace waiting_connections-as-loose-records with obligations**
   - Prompt/finesse logic should hang off obligation records with support refs.

5. **Retain provenance, but downgrade history to diagnostics**
   - Per-action provenance remains important, but not as a replay substrate.

### Recommended module changes

The existing plan's file structure should be revised as follows.

| Module | Replacement responsibility |
| --- | --- |
| `types.py` | Add JSM data types: action bundles, semantic families, exclusions, obligations, support tokens, contradictions, and derived caches. |
| `history.py` | Narrow to action provenance metadata and optional diagnostics. Remove checkpoint indexing and replay responsibilities. |
| `notes.py` | Repurpose as note projection / derived cache helpers only, or split into `memory.py` plus `note_view.py`. It should no longer be the semantic source of truth. |
| `connections.py` | Become obligation creation / update helpers with support refs. |
| `repair.py` | Replace with local invalidation / reconciliation logic. Prefer renaming to `reconcile.py`, or keep `repair.py` only as a compatibility filename. |
| `interpret_clue.py` | Emit action bundles, families, exclusions, supports, and obligations instead of mutating note masks directly. |
| `interpret_play.py` | Resolve reveal bundles and obligation fallout through reconciliation rather than replay. |
| `interpret_discard.py` | Same as play, including side-touch contradiction handling. |
| `turn_update.py` | Advance obligations and trigger reconciliation passes. |
| `outputs.py` | Read only derived caches; do not reconstruct semantic meaning ad hoc. |

Preferred additional files if the code split should be explicit:

- `memory.py`
- `provenance.py`
- `reconcile.py`
- `note_view.py`
- `obligations.py`

If filename churn is undesirable, those roles can instead be absorbed into the current planned filenames. The architectural shift is more important than the exact filenames.

### Root-state schema revisions

The current conceptual root-state types should be revised in these ways:

### `HGroupPublicState`

Remove replay fields:

- `event_log`
- `event_log_valid`
- `checkpoint_index`
- `checkpoint_valid`

Add provenance counters and lightweight action-trace diagnostics only.

### `HGroupPlayerState`

Replace replay-oriented fields such as:

- `previous_inferred`
- `repair_epoch`
- `last_recomputed_turn`

with:

- semantic family store,
- exclusion store,
- obligation store,
- support-token store,
- contradiction store,
- and derived note/status caches.

The existing `possible_identities` and `inferred_identities` concepts should survive only as derived caches unless later implementation experience proves otherwise.

## Milestone-By-Milestone Implementation Plan For This Subsystem

This sequence is intended to replace the current replay-oriented subsystem milestones inside the broader implementation plan.

### Milestone A - Semantic memory schema and derived caches

#### Objective

Define the JSM data model and build the reduction path from memory store to current note/status caches.

#### Scope

- Add JSM types to `types.py`.
- Implement stable current-state caches:
  - `active_possible_cache`
  - `active_inferred_cache`
  - `note_kind_masks`
  - `status_cache`
  - `saved_mask`
  - `trash_mask`
- Define support-token and contradiction enums in `spec.py`.

#### Exit criteria

- Empty memory reduces to the actor-safe base envelope.
- A manually inserted family/exclusion set produces the expected derived note projection.

### Milestone B - Action bundle and provenance layer

#### Objective

Introduce action bundles and support tokens as the only required provenance substrate.

#### Scope

- Repurpose `history.py` or add `provenance.py`.
- Allocate one bundle per public action.
- Wire monotonic bundle/support/obligation ids into the public state.
- Ensure bundle creation does not depend on replay machinery.

#### Exit criteria

- Clue / play / discard actions can allocate bundles and attach references to stored semantic records.
- Manual tools can inspect per-action provenance without replay.

### Milestone C - Clue-time family and exclusion emission

#### Objective

Emit complete semantic families and reversible exclusions directly from clue interpretation.

#### Scope

- Update `interpret_clue.py`.
- Create all currently legal focus-card families immediately.
- Store side-touch Good Touch consequences as reversible exclusions and side-touch families with purity/override support tokens.
- Preserve ambiguity families for play/save cases from the moment the clue is interpreted.

#### Exit criteria

- Doc cases that require `Play + Delayed Play + 2 Save` or `Play + Critical Save` notes render correctly without any repair pass.

### Milestone D - Obligation store for prompt and finesse

#### Objective

Replace loose waiting-connection note state with a first-class obligation subsystem.

#### Scope

- Redesign `connections.py` around obligations.
- Store prompt/finesse chain order, current step, and support refs.
- Derive prompt `CURRENT` / `WAITING` note projections from the obligation store.
- Update `turn_update.py` to advance or fail obligations directly.

#### Exit criteria

- Prompt and finesse chains update correctly across multiple turns.
- The current expected prompted/finessed card is derivable from current obligation state alone.

### Milestone E - Local contradiction reconciliation

#### Objective

Implement contradiction handling with support invalidation and fixpoint re-reduction only.

#### Scope

- Replace replay semantics in `repair.py` with local reconciliation, or rename to `reconcile.py`.
- Implement contradiction detection categories.
- Break support tokens, invalidate dependent families/exclusions/obligations, and rebuild derived caches.
- Ensure no semantic path depends on checkpoint restore.

#### Exit criteria

- Broken-prompt, broken-finesse, and public-reveal contradiction cases repair correctly without replay.
- A contradiction only invalidates the structures that depended on broken support.

### Milestone F - Integration, overflow policy, and diagnostics

#### Objective

Finish subsystem integration with the broader engine plan.

#### Scope

- Wire derived caches into `outputs.py`.
- Add overflow handling for bounded family/exclusion/obligation capacities.
- Add contradiction diagnostics for tests and manual inspection.
- Ensure train / eval / proxy paths can consume the new current-state semantics.

#### Exit criteria

- The wrapper and actor-output path read only current-state caches.
- Overflow is explicit and testable, not silent.

## Testing Strategy For This Subsystem

This subsystem requires both unit-level and scenario-level tests.

### 1. Reducer and store tests

Add direct tests for:

- family activation and invalidation,
- exclusion activation and restoration,
- support-token break propagation,
- contradiction ledger creation,
- derived note projection from stored families.

These tests should not go through full gameplay if the logic under test is purely local.

### 2. Doc-derived semantic tests

Create scenario tests derived from the H-group docs for:

- delayed play ambiguity,
- 2-save ambiguity,
- critical-save ambiguity,
- save-principle side touches,
- prompt current/waiting progression,
- finesse precedence and failure behavior,
- chop movement under semantic saves.

The doc note examples should be treated as direct assertions on the derived note view.

### 3. WillFlame parity tests for repair-sensitive cases

Mirror high-value scenarios from:

- `play-clues.js`
- `good-touch-principle.js`
- `special-moves.js`

especially:

- prompt proven false,
- fake finesse not connecting,
- missed finesse not over-eliminating,
- duplicate reveal invalidation,
- clue-induced reset behavior that previously required rewind.

### 4. Hidden-information invariance tests

The subsystem must explicitly test that:

- changing the actual identity of an unseen self card does not change current semantic memory unless public evidence changes,
- contradiction resolution follows public evidence and stored support, not hidden truth.

These are mandatory because replay-style implementations often accidentally leak truth during repair.

### 5. No-replay invariant tests

Add tests that assert:

- the subsystem can resolve contradiction-sensitive scenarios when only the current memory store is available,
- no semantic function requires prior full-state reconstruction,
- and the derived final note view is a function of current active bundles/families/exclusions/obligations only.

## Risks, Tradeoffs, And Open Questions

### Tradeoffs

1. **More explicit state upfront**
   - This design requires more careful schema design than a checkpoint-replay fallback.

2. **More local bookkeeping**
   - Families, exclusions, bundles, obligations, and supports are more numerous than a single mutable note mask.

3. **Simpler runtime control flow**
   - In exchange, the forward semantic path becomes much cleaner and more JAX-friendly.

### Risks

1. **Capacity planning risk**
   - Conservative bounds for families / exclusions / obligations must be chosen and tested.

2. **Reducer complexity risk**
   - The derived-cache reduction path must be carefully staged to avoid accidental order dependence.

3. **Over-generalization risk**
   - A fully generic dependency graph would be unnecessary. The implementation should stay as structured and typed as possible.

### Open questions

1. Should delayed-play branches be modeled as obligations or as stack-dependency support tokens only?
2. Should common/public semantic memory be stored once and overlaid with per-player hidden-hand deltas, or should each player own a full independent store?
3. What is the best bounded capacity for side-touch exclusion slots in long 4P/5P games?

These questions do not block adopting the replacement architecture. They only affect the final code shape.

## Explicit Replacement Notes For The Existing Implementation Plan

When integrating this document into the broader plan, later work should make the following substitutions explicitly.

| Current plan item | Replace with |
| --- | --- |
| "checkpointed public replay" as the JAX replacement for rewind | current-state semantic memory plus local reconciliation |
| `HGroupPublicState.event_log` and checkpoint fields | lightweight action provenance only |
| `previous_inferred` / restoration snapshots as the main repair support | reversible exclusions plus support-token invalidation |
| `waiting_connections` as the main waiting-state structure | obligation store with chain order and support refs |
| `notes.py` as mutation-heavy semantic state | memory-source-of-truth plus note projection |
| `repair.py` as replay engine | contradiction classification and local reconciliation |
| `debug_replay.py` as part of the semantic story | optional offline tooling only |
| Milestone 6 replay tests | contradiction/invalidation tests that never depend on replay |

## Final Recommendation

The broader implementation plan should adopt the following subsystem-level decision:

- **Do not build H-group Level 1 note repair around checkpointed replay.**

Instead:

- build a **Justified Semantic Memory** subsystem whose current state stores semantic families, reversible exclusions, obligations, support tokens, and contradiction records,
- derive notes from that current memory,
- and repair contradictions by invalidating only the assumptions that failed.

That is the right replacement for the notes / memory / storage / repair subsystem because it is:

- more faithful to the H-group docs,
- more aligned with the real semantic load visible in the WillFlame code,
- more natural for immutable JAX state,
- and more appropriate for a batched RL environment than a replay-centered design.
