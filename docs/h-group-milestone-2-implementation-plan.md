# H-Group Milestone 2 Implementation Plan

## Executive Summary

Milestone 2 is the first point where the H-Group work stops being a collection of Milestone 1 public-transition primitives and becomes a real semantic-memory subsystem. This milestone does **not** implement clue interpretation, Good Touch, prompt, finesse, or contradiction repair logic. It defines the **state contract** that those later milestones must use.

The central requirement is to establish a bounded, JAX-compatible, observer-safe semantic-memory root state with a strict separation between:

- shared public state,
- per-observer hidden-information-sensitive state,
- record stores for future semantic reasoning,
- and derived note-projection stubs that are explicitly not the semantic source of truth.

This document is intentionally written as a **contract-first, tests-first** implementation plan. Later agents must be able to reset context between slices, read only `AGENTS.md`, this document, and the docstring standard, and still implement Milestone 2 without inventing APIs, drifting into Milestone 3 semantics, or reintroducing replay-centered architecture.

## Purpose Of This Document

This document is the canonical Milestone 2 contract for the H-Group implementation. It exists to make later execution safe under context resets and multi-agent handoff.

Its job is to remove ambiguity in advance by fixing:

- the exact module responsibilities,
- the exact file layout,
- the exact state schemas,
- the exact fixed-capacity policy,
- the exact overflow behavior,
- the exact API entry points,
- the exact reset and update invariants,
- the exact hidden-information boundaries,
- the exact forbidden replay-era fields,
- and the exact test plan that must be written before implementation.

Later implementation prompts at the end of this document should be treated as execution slices for another Codex agent, not as brainstorming notes.

## Scope, Goals, And Non-Goals

### In Scope

Milestone 2 scope is exactly:

- HSM pytree schemas and fixed-capacity configuration
- public state layer
- per-observer semantic state scaffolding
- base identity-domain computation by observer
- support-token, family, exclusion, obligation, and contradiction record schemas
- semantic reducer entry points without full clue logic yet
- minimal note-projection stub derived from current state

### Goals

- Preserve Milestone 1 as the foundation.
- Lock a static-shape, observer-safe root state before any rule semantics are implemented.
- Make the separation between public state and per-observer state explicit and testable.
- Ensure later clue logic can be added without changing the Milestone 2 state contract.
- Prevent replay-first design drift.
- Provide a test plan with the same rigor as Milestone 1.

### Non-Goals

Milestone 2 must **not** implement:

- focus computation
- chop semantics beyond raw public clue bookkeeping
- play clue semantics
- delayed play semantics
- 5-save, 2-save, or critical-save family emission
- Good Touch or duplicate elimination logic
- prompt or finesse obligation creation or progression
- contradiction detection beyond schema-level and overflow signaling
- action masks, reward shaping, or actor-action analysis
- human-readable semantic note text

Those belong to Milestone 3 and later.

## Source Documents And Decision Rules

The following are binding for Milestone 2:

1. `docs/h-group/*.md` are the semantic source of truth.
2. `docs/h-group-audit.md` is the authoritative explanation of the architectural gaps and hidden requirements.
3. `docs/h-group-semantic-memory-subsystem-replacement-plan.md` is authoritative for the memory model:
   - notes are derived views, not source of truth
   - current-state memory, not replay-first repair
   - local invalidation via support/provenance, not checkpoint replay as the semantic core
   - first-class obligations
   - per-observer state
4. Milestone 1 is already the foundation and must be preserved.
5. Milestone 2 must not drift into Milestone 3 clue semantics beyond minimal interfaces and stubs required by the contract.

Additional Milestone 2 decision rules:

- Stable card identity comes from Milestone 1 `CardRegistry` deal-order ids. Milestone 2 must build on those ids rather than inventing a second identity system.
- `PublicTransition` is the only public step record Milestone 2 may consume.
- Per-observer state may differ. That is correct. A single global note view is forbidden.
- Notes are projections over current state only. They are never stored as the primary semantic truth.
- Any design choice left open by prior docs is fixed by this document. Later agents must not “fill in” contract details differently unless this document is updated first.

## Why Milestone 2 Must Be Contract-First And Tests-First

### Formal Contract Before Tests: Yes

Milestone 2 requires a formal contract **before** tests are written.

That is not optional. The tests for this milestone must encode:

- exact field sets,
- exact shapes,
- exact sentinels,
- exact ownership boundaries,
- exact overflow behavior,
- exact observer-difference behavior,
- and exact forbidden replay-era structures.

Those are not the kind of details that can be safely discovered by “write a few tests and iterate.” If the contract is vague, the first test author will silently choose an API, the next agent will harden against that accidental API, and Milestone 3 will inherit the wrong state model.

### Tests Before Implementation: Yes

Once the contract below is fixed, tests should be written first.

The intended workflow is:

1. Read `AGENTS.md`, this document, and `docs/standards/python-docstrings.md`.
2. Convert the relevant contract slice into schema-lock, invariance, negative, and integration tests.
3. Run those tests and confirm they fail for the expected reasons.
4. Implement only enough code to satisfy the tests for that slice.
5. Re-run the focused tests and the required full-suite regression command.

### Why This Is Different From “Write Some Tests And Iterate”

This is not vague test-first advice. It is stricter:

- the contract is fixed first,
- the test categories are pre-specified,
- field sets and shapes are locked,
- forbidden shortcuts are enumerated,
- and later slices are prevented from changing the root contract casually.

Milestone 2 is especially sensitive because any mistake here propagates into every later milestone:

- public vs observer ownership,
- slot-based vs stable-card-id indexing,
- singleton visible identities vs hidden self domains,
- notes-as-cache vs notes-as-source-of-truth,
- and replay-free provenance structure

all depend on this milestone’s schemas.

### Why This Document Is The Canonical Contract

Later agents will work under context resets. They may not remember the reasoning that led to a given field or invariant. This document is therefore intended to be the canonical contract they can rely on after a reset.

If future work needs to change the contract, the correct process is:

1. update this document first,
2. update the relevant tests,
3. then update code.

Code must not silently outrun the document.

## Milestone 2 Architectural Role

Milestone 1 already established three critical foundations:

- dynamic action encoding aligned with the real environment
- typed public transition extraction
- stable deal-order card ids independent of slot compaction

Milestone 2 builds directly on those foundations and introduces the first real H-Group semantic-memory root.

Milestone 2 is the milestone that establishes:

- what the engine stores publicly,
- what it stores per observer,
- how stable card ids are indexed inside semantic memory,
- how hidden self-cards are represented differently from visible opponent cards,
- how future semantic families, exclusions, obligations, supports, and contradictions will be stored,
- and how current-state note projection will eventually be derived.

It deliberately stops **before** clue interpretation. That boundary matters. Milestone 2 is about the substrate, not the semantics layered on top of it.

## Detailed Module And File Plan

### Production File Layout

Milestone 2 should create the following files and only these files in `src/obl/obl_train/conventions/h_group/`:

| File | Responsibility | Must Not Do |
| --- | --- | --- |
| `types.py` | Define enums, sentinels, config, root-state pytrees, store schemas, projection schemas, and fault schemas. | Must not inspect raw env state or interpret clues. |
| `public_state.py` | Initialize and update the shared public memory layer from raw reset state, `CardRegistry`, and `PublicTransition`. | Must not compute observer-specific hidden-card domains or semantic meaning. |
| `semantic_memory.py` | Orchestrate root initialization, observer initialization, base identity-domain recomputation, reducer stubs, and cache recomputation. | Must not implement full clue semantics in Milestone 2. |
| `families.py` | Allocate, validate, and query family-store rows. | Must not interpret clues. |
| `exclusions.py` | Allocate, validate, and query exclusion-store rows. | Must not perform Good Touch logic yet. |
| `obligations.py` | Allocate, validate, and query obligation-store rows. | Must not create prompt/finesse semantics yet. |
| `support.py` | Allocate, validate, and query support-token rows. | Must not perform contradiction repair. |
| `contradictions.py` | Allocate, validate, and query contradiction rows. | Must not implement contradiction detection logic yet. |
| `notes.py` | Provide Milestone 2 note-projection stubs from current caches only. | Must not become a semantic source of truth. |

### Test File Layout

Milestone 2 should create the following tests:

| File | Responsibility |
| --- | --- |
| `tests/obl/obl_train/conventions/h_group/test_hsm_types.py` | Schema-lock tests, enum locks, sentinel locks, capacity tests, overflow-policy tests, and forbidden-replay tests. |
| `tests/obl/obl_train/conventions/h_group/test_public_state.py` | Reset and transition-update tests for the shared public layer. |
| `tests/obl/obl_train/conventions/h_group/test_identity_domains.py` | Observer-specific base-domain tests, observer-difference tests, and observation-equivalence tests. |
| `tests/obl/obl_train/conventions/h_group/test_semantic_memory_init.py` | Root initialization, derived-cache invariants, and reducer-stub invariants. |
| `tests/obl/obl_train/conventions/h_group/test_note_projection_stub.py` | Milestone 2 note projection tests proving the stub remains derived and semantics-free. |
| `tests/obl/obl_train/conventions/h_group/test_hsm_integration.py` | Registry + public state + observer batch integration tests over reset and basic public transitions. |
| `tests/obl/obl_train/conventions/h_group/fixtures/hidden_info_cases.py` | Deterministic fixture builders for observer-difference, observation-equivalence, and topology-matrix cases. |

### Module Boundary Rules

These boundaries are part of the contract:

- `public_state.py` owns shared clue-mask bookkeeping and stable card-location bookkeeping.
- `semantic_memory.py` owns observer-specific recomputation and cache orchestration.
- The store modules (`families.py`, `exclusions.py`, `obligations.py`, `support.py`, `contradictions.py`) own row schemas and allocation helpers only.
- `notes.py` can read derived caches and public slot layout, but it cannot create or mutate semantic meaning.
- No Milestone 2 module may require a replay log, checkpoint store, or previous inferred note snapshot.

## Full Milestone 2 Contract

## Proposed State Model

### Core Design Choice

The Milestone 2 root state is a pure pytree with four top-level components:

1. `config`
2. `public`
3. `observers`
4. `fault`

The exact root type should be:

```text
HGroupState
  config: HGroupConfig
  public: HGroupPublicState
  observers: HGroupObserverBatchState
  fault: HGroupFaultState
```

`HGroupObserverBatchState` is batched on the observer axis. Milestone 2 should not use a Python list of per-observer objects. The leading observer axis is part of the static-shape contract.

### Identity Representation

Milestone 2 uses two identity axes:

- `card_id`: stable physical card id from Milestone 1 `CardRegistry`
- `identity_index`: semantic identity index for `(color, rank)`

The exact identity encoding contract is:

- `identity_index = color * num_ranks + rank`
- `num_identities = num_colors * num_ranks`
- identity sets are stored as boolean masks of shape `[num_identities]`
- singleton identity masks are the only allowed exact-identity representation
- no free-form strings, tuples, or Python sets are allowed inside semantic state

Required sentinels:

- `NULL_CARD_ID = -1`
- `NULL_SLOT = -1`
- `NULL_OWNER = -1`
- `NULL_BUNDLE_ID = -1`
- `NULL_RECORD_ID = -1`
- `NULL_DESTINATION_INDEX = -1`

### Empty Slot Representation

Milestone 2 must preserve hand shape even when the real deck is empty.

The contract is:

- empty hand slots in semantic memory are represented by `slot_card_ids[player, slot] == NULL_CARD_ID`
- empty slots must project all-zero identity masks
- empty slots must project note status `EMPTY`
- empty slots must not allocate semantic families, exclusions, obligations, supports, or contradictions

### Card Visibility By Observer

For an observer `o` and stable card id `c`:

- if `c` is unassigned, the observer domain is all-zero
- if `c` is in `discard` or `fireworks`, the observer domain is the public singleton reveal
- if `c` is in another player’s live hand, the observer domain is the true singleton identity visible to observer `o`
- if `c` is in observer `o`’s own live hand, the observer domain is a masked set derived from:
  - public clue-consistent color and rank masks
  - public reveals in discard/fireworks
  - observer-visible live cards in other players’ hands
  - physical-copy multiplicity limits

The observer’s own hidden domain must **not** depend on the true hidden identity of that card.

### Public State Versus Per-Observer State

#### Public State Must Contain Only Shared Facts

`HGroupPublicState` must contain only information that is identical for all observers:

- shared resources and board state
- stable card locations
- explicit public clue history attached to stable card ids
- public reveal state for played/discarded cards
- public discard counts by identity
- early-game phase flag
- public provenance counters and lightweight action trace

#### Per-Observer State Must Contain Hidden-Information-Sensitive Semantics

`HGroupObserverBatchState` must contain:

- base identity domains by observer
- visible-card singleton masks by observer
- derived caches based on current observer-local state
- future semantic stores for families, exclusions, obligations, supports, and contradictions

It must not collapse those observer-local views into one global note projection.

### HGroupConfig Contract

`HGroupConfig` must be a frozen pytree-compatible dataclass created from the Milestone 1 layout plus the deck size from raw state or env.

Required fields:

| Field | Value / Formula |
| --- | --- |
| `num_players` | From `HanabiGameLayout`. |
| `hand_size` | From `HanabiGameLayout`. |
| `num_colors` | From `HanabiGameLayout`. |
| `num_ranks` | From `HanabiGameLayout`. |
| `deck_size` | `int(raw_state.deck.shape[0])`. Standard Hanabi should be 50. |
| `num_identities` | `num_colors * num_ranks`. |
| `max_turns` | `(2 * deck_size) + max_info_tokens`. This intentionally over-bounds clue-heavy trajectories. |
| `max_families_per_card` | `12`. |
| `max_exclusions_per_card` | `24`. |
| `family_capacity` | `deck_size * max_families_per_card`. |
| `exclusion_capacity` | `deck_size * max_exclusions_per_card`. |
| `max_support_refs` | `4`. |
| `max_parent_support_refs` | `4`. |
| `max_chain_len` | `hand_size`. |
| `max_obligations` | `deck_size`. |
| `max_support_tokens` | `8 * deck_size`. |
| `max_contradictions` | `2 * deck_size`. |
| `max_touched_cards` | `hand_size`. |
| `max_affected_cards` | `num_players * hand_size`. |

These defaults are part of the contract. They are not “reasonable guesses.” Tests must lock them.

### Why These Capacities Are Fixed This Way

- `max_families_per_card = 12` is intentionally large enough to cover future `PLAY`, `DELAYED_PLAY`, `TWO_SAVE`, `FIVE_SAVE`, `CRITICAL_SAVE`, `GOOD_TOUCH`, prompt/finesse connector families, `TRASH`, and `PUBLIC_LOCK` without immediate schema churn.
- `max_exclusions_per_card = 24` leaves room for future reversible Good Touch, duplicate, public-count, prompt/finesse, and contradiction-driven eliminations.
- `max_obligations = deck_size` allows one live obligation per physical card, which is conservative for Level 1.
- `max_support_tokens = 8 * deck_size` is intentionally generous because support-token fan-out is the safer thing to over-provision early.
- `max_contradictions = 2 * deck_size` is conservative and easy to reason about in tests.

If these capacities ever need to change, the plan and schema-lock tests must change first.

### Overflow Policy

Milestone 2 must **not** use silent saturation. It also must not rely on Python exceptions as the semantic correctness path inside future JAX reducers.

The exact policy is:

- capacity overflow records a **sticky explicit fault** in `HGroupFaultState`
- the attempted allocation does **not** mutate the target store
- subsequent reducer entry points must short-circuit and preserve the first overflow fault
- tests must assert that overflow is explicit and deterministic

Required `HGroupFaultState` fields:

| Field | Purpose |
| --- | --- |
| `has_capacity_fault` | Sticky overflow flag. |
| `overflow_store_kind` | Enum naming which store overflowed first. |
| `overflow_observer` | Observer index or `-1` for public/action-trace overflow. |
| `overflow_card_id` | Related card id when applicable, else `-1`. |
| `overflow_turn_index` | Turn when the fault first occurred. |
| `overflow_requested_count` | Requested row count or attempted allocation count. |

This is the required answer to “raise, saturate, or record an error”: **record an explicit sticky error**.

## Public State Contract

`HGroupPublicState` must contain the following fields and only these fields in Milestone 2:

| Field | Shape | Meaning |
| --- | --- | --- |
| `turn_index` | scalar | Current public turn count. |
| `current_player` | scalar | Absolute seat to act. |
| `early_game_active` | scalar bool | `True` until the first real discard action occurs. |
| `info_tokens` | scalar | Current info-token count, stored as count, not thermometer. |
| `life_tokens` | scalar | Current life-token count, stored as count, not thermometer. |
| `fireworks` | `[num_colors]` | Current stack heights by color. |
| `discard_counts` | `[num_identities]` | Public discard multiplicities by exact identity. |
| `slot_card_ids` | `[num_players, hand_size]` | Stable card ids in current slots, `NULL_CARD_ID` for empty slots. |
| `card_owner` | `[deck_size]` | Owner seat for in-hand cards, else `NULL_OWNER`. |
| `card_slot` | `[deck_size]` | Current slot for in-hand cards, else `NULL_SLOT`. |
| `card_zone` | `[deck_size]` | Enum: `UNASSIGNED`, `HAND`, `DISCARD`, `FIREWORKS`. |
| `card_destination_index` | `[deck_size]` | Discard index or firework rank when public, else `NULL_DESTINATION_INDEX`. |
| `card_has_positive_clue` | `[deck_size]` | Whether the card has ever been positively touched by any clue still on the card. |
| `card_color_possible_mask` | `[deck_size, num_colors]` | Public clue-consistent color domain attached to stable card ids. |
| `card_rank_possible_mask` | `[deck_size, num_ranks]` | Public clue-consistent rank domain attached to stable card ids. |
| `first_touch_bundle_id` | `[deck_size]` | First clue bundle that positively touched the card, else `NULL_BUNDLE_ID`. |
| `last_touch_bundle_id` | `[deck_size]` | Most recent clue bundle that positively touched the card, else `NULL_BUNDLE_ID`. |
| `touch_count` | `[deck_size]` | Count of positive clue touches on that card id. |
| `touched_this_turn_mask` | `[deck_size]` | Positive touches from the most recent transition only. |
| `newly_touched_this_turn_mask` | `[deck_size]` | Positive touches on cards that were previously unclued. |
| `chop_when_first_touched` | `[deck_size]` | Whether the card was on raw public chop when first positively touched. |
| `revealed_identity_mask` | `[deck_size, num_identities]` | Public singleton reveal for discard/fireworks cards, else all-zero. |
| `next_bundle_id` | scalar | Monotonic public provenance counter. |
| `action_trace_valid` | `[max_turns]` | Valid rows in the lightweight trace. |
| `action_trace_bundle_id` | `[max_turns]` | Bundle id per trace row. |
| `action_trace_actor` | `[max_turns]` | Actor per trace row. |
| `action_trace_action_kind` | `[max_turns]` | Public action enum per trace row. |
| `action_trace_target` | `[max_turns]` | Absolute clue target or `-1`. |
| `action_trace_focus_card_id` | `[max_turns]` | Focused card id or `NULL_CARD_ID`. |
| `action_trace_touched_card_ids` | `[max_turns, max_touched_cards]` | Stable touched-card ids padded with `NULL_CARD_ID`. |

### Public-State Update Rules

The public layer must obey these exact update rules:

- On reset:
  - `slot_card_ids` must exactly match `CardRegistry.hand_card_ids` translated from `None` to `NULL_CARD_ID`.
  - assigned live dealt cards must have `card_zone=HAND`, owner and slot populated, and `revealed_identity_mask` all-zero.
  - unassigned future card ids must have `card_zone=UNASSIGNED`.
  - live dealt cards must initialize `card_color_possible_mask` and `card_rank_possible_mask` to all-ones.
  - `card_has_positive_clue=false`, `touch_count=0`, `first_touch_bundle_id=-1`, `last_touch_bundle_id=-1`.
  - `early_game_active=true`.

- On clue transition:
  - the targeted hand’s stable card ids are determined from `slot_card_ids` before mutation.
  - positively touched cards intersect their public clue masks with the hinted attribute.
  - untouching targeted cards intersect their public clue masks with the complement of the hinted attribute.
  - only positively touched cards set `card_has_positive_clue=true`.
  - `touched_this_turn_mask` marks positively touched cards only.
  - `newly_touched_this_turn_mask` marks the subset that were not previously positively clued.
  - `first_touch_bundle_id` is set only on newly touched cards.
  - `last_touch_bundle_id` is updated on all positively touched cards.

- On play or discard transition:
  - stable card ids move according to `CardRegistry.apply_transition`.
  - surviving in-hand cards retain their clue masks and touch metadata by `card_id`, not by slot.
  - drawn cards initialize to all-ones clue masks, no positive clue, no touch history.
  - removed cards receive public singleton `revealed_identity_mask`.
  - `touched_this_turn_mask` and `newly_touched_this_turn_mask` are fully cleared.
  - `early_game_active` flips to `false` on the first discard action and never returns to `true`.

## Per-Observer Semantic State Contract

`HGroupObserverBatchState` must be batched on the observer axis and contain:

| Field | Shape | Meaning |
| --- | --- | --- |
| `observer_index` | `[num_players]` | Absolute seat id for each observer row. |
| `visible_to_observer` | `[num_players, deck_size]` | Whether observer can directly see the live card identity. |
| `visible_identity_mask` | `[num_players, deck_size, num_identities]` | Singleton visible identities for live opponent cards, else all-zero. |
| `base_possible` | `[num_players, deck_size, num_identities]` | Base identity domain before semantic families/exclusions. |
| `active_possible_cache` | `[num_players, deck_size, num_identities]` | Derived current possible identities after exclusions. In Milestone 2 this equals `base_possible`. |
| `active_inferred_cache` | `[num_players, deck_size, num_identities]` | Derived current semantic-note union. In Milestone 2 this equals `base_possible`. |
| `note_kind_masks` | `[num_players, deck_size, num_note_kinds, num_identities]` | Derived note projection by reason kind. In Milestone 2 this is all-zero. |
| `note_status` | `[num_players, deck_size]` | Stub status enum for empty, hidden-base-only, visible-exact, and public-revealed cases. |
| `families` | store | Batched family store. |
| `exclusions` | store | Batched exclusion store. |
| `obligations` | store | Batched obligation store. |
| `supports` | store | Batched support-token store. |
| `contradictions` | store | Batched contradiction store. |

### Base Identity-Domain Rules

Base domains are computed independently for each observer and each stable card id.

For each observer `o` and card `c`:

1. If `card_zone[c] == UNASSIGNED`, `base_possible[o, c]` is all-zero.
2. If `card_zone[c] in {DISCARD, FIREWORKS}`, `base_possible[o, c] = revealed_identity_mask[c]`.
3. If `card_zone[c] == HAND` and `card_owner[c] != o`, `base_possible[o, c]` is the true singleton identity visible to observer `o`.
4. If `card_zone[c] == HAND` and `card_owner[c] == o`, `base_possible[o, c]` is:
   - all identities consistent with `card_color_possible_mask[c]`
   - intersected with all identities consistent with `card_rank_possible_mask[c]`
   - intersected with the observer-visible physical-copy envelope after subtracting:
     - public discards
     - played cards on fireworks
     - visible live cards in other players’ hands
   - and never intersected with the true hidden identity of card `c`

### Identity-Domain Rules For Visible Opponent Cards Versus Own Hidden Cards

This contract must be locked by tests:

- visible opponent cards collapse to singleton domains for the observing player
- the same cards remain non-singleton for their owners unless public clue information and copy counts force singleton
- two observers may therefore have different `base_possible` masks for the same `card_id`
- that difference is correct and must not be normalized away

## Record Store Schemas

Milestone 2 must define the record stores now even though most rows stay unused until later milestones.

All store arrays are dense static arrays. Unused rows must be represented by:

- `active=false`
- ids set to `NULL_RECORD_ID`
- referenced ids padded with `NULL_RECORD_ID`
- masks all-zero unless the field is explicitly defined as a default all-ones domain

### Support Token Store

Required fields:

| Field | Shape |
| --- | --- |
| `active` | `[num_players, max_support_tokens]` |
| `support_id` | `[num_players, max_support_tokens]` |
| `support_kind` | `[num_players, max_support_tokens]` |
| `source_bundle_id` | `[num_players, max_support_tokens]` |
| `parent_support_ids` | `[num_players, max_support_tokens, max_parent_support_refs]` |
| `state` | `[num_players, max_support_tokens]` |
| `break_reason` | `[num_players, max_support_tokens]` |
| `next_support_id` | `[num_players]` |

Required enum members:

- `SupportKind`: `NONE`, `CLUE_BRANCH`, `FOCUS_RULE`, `GOOD_TOUCH_PURITY`, `SAVE_OVERRIDE`, `STACK_DEPENDENCY`, `OBLIGATION_STEP`, `PUBLIC_REVEAL`, `PUBLIC_COUNT`, `DUPLICATE_VISIBILITY`
- `SupportState`: `INACTIVE`, `ACTIVE`, `SATISFIED`, `BROKEN`

### Semantic Family Store

Required fields:

| Field | Shape |
| --- | --- |
| `active` | `[num_players, family_capacity]` |
| `family_id` | `[num_players, family_capacity]` |
| `card_id` | `[num_players, family_capacity]` |
| `family_kind` | `[num_players, family_capacity]` |
| `identity_mask` | `[num_players, family_capacity, num_identities]` |
| `source_bundle_id` | `[num_players, family_capacity]` |
| `support_token_ids` | `[num_players, family_capacity, max_support_refs]` |
| `obligation_id` | `[num_players, family_capacity]` |
| `strength` | `[num_players, family_capacity]` |
| `display_priority` | `[num_players, family_capacity]` |
| `resolved_state` | `[num_players, family_capacity]` |
| `visibility_scope` | `[num_players, family_capacity]` |
| `next_family_id` | `[num_players]` |

Required enum members:

- `FamilyKind`: `NONE`, `PLAY`, `DELAYED_PLAY`, `TWO_SAVE`, `FIVE_SAVE`, `CRITICAL_SAVE`, `GOOD_TOUCH`, `PROMPT_TARGET`, `PROMPT_CONNECTOR`, `SELF_PROMPT_TARGET`, `FINESSE_TARGET`, `FINESSE_CONNECTOR`, `TRASH`, `PUBLIC_LOCK`
- `SemanticStrength`: `NONE`, `HARD`, `SOFT`, `PROVISIONAL`, `FORCED`
- `ResolvedState`: `INACTIVE`, `ACTIVE`, `SATISFIED`, `INVALIDATED`, `SUPERSEDED`, `CONSUMED`
- `VisibilityScope`: `PUBLIC_COMMON`, `OBSERVER_LOCAL`

### Exclusion Store

Required fields:

| Field | Shape |
| --- | --- |
| `active` | `[num_players, exclusion_capacity]` |
| `exclusion_id` | `[num_players, exclusion_capacity]` |
| `card_id` | `[num_players, exclusion_capacity]` |
| `identity_mask` | `[num_players, exclusion_capacity, num_identities]` |
| `reason_kind` | `[num_players, exclusion_capacity]` |
| `source_bundle_id` | `[num_players, exclusion_capacity]` |
| `support_token_ids` | `[num_players, exclusion_capacity, max_support_refs]` |
| `strength` | `[num_players, exclusion_capacity]` |
| `next_exclusion_id` | `[num_players]` |

Required enum members:

- `ExclusionReasonKind`: `NONE`, `GOOD_TOUCH_ELIM`, `DUPLICATE_ELIM`, `PUBLIC_COUNT_ELIM`, `PROMPT_ELIM`, `FINESSE_ELIM`, `SAVE_OVERRIDE_ELIM`, `PUBLIC_LOCK_ELIM`, `CONTRADICTION_ELIM`

### Obligation Store

Required fields:

| Field | Shape |
| --- | --- |
| `active` | `[num_players, max_obligations]` |
| `obligation_id` | `[num_players, max_obligations]` |
| `obligation_kind` | `[num_players, max_obligations]` |
| `source_bundle_id` | `[num_players, max_obligations]` |
| `focus_card_id` | `[num_players, max_obligations]` |
| `focus_family_id` | `[num_players, max_obligations]` |
| `reacting_player` | `[num_players, max_obligations]` |
| `chain_card_ids` | `[num_players, max_obligations, max_chain_len]` |
| `chain_identity_masks` | `[num_players, max_obligations, max_chain_len, num_identities]` |
| `current_index` | `[num_players, max_obligations]` |
| `state` | `[num_players, max_obligations]` |
| `support_token_ids` | `[num_players, max_obligations, max_support_refs]` |
| `prompt_status_projection` | `[num_players, max_obligations, max_chain_len]` |
| `next_obligation_id` | `[num_players]` |

Required enum members:

- `ObligationKind`: `NONE`, `WAIT_BEFORE_PLAY`, `PROMPT`, `SELF_PROMPT`, `FINESSE`, `DELAYED_BRANCH`
- `ObligationState`: `INACTIVE`, `ACTIVE`, `WAITING`, `SATISFIED`, `FAILED`, `INVALIDATED`, `AMBIGUOUS_PASSBACK`, `SELF_PASSBACK`
- `PromptStatus`: `NONE`, `CURRENT`, `WAITING`

### Contradiction Store

Required fields:

| Field | Shape |
| --- | --- |
| `active` | `[num_players, max_contradictions]` |
| `contradiction_id` | `[num_players, max_contradictions]` |
| `trigger_turn` | `[num_players, max_contradictions]` |
| `contradiction_kind` | `[num_players, max_contradictions]` |
| `trigger_bundle_id` | `[num_players, max_contradictions]` |
| `affected_card_ids` | `[num_players, max_contradictions, max_affected_cards]` |
| `affected_support_ids` | `[num_players, max_contradictions, max_support_refs]` |
| `affected_obligation_ids` | `[num_players, max_contradictions, max_support_refs]` |
| `resolution_kind` | `[num_players, max_contradictions]` |
| `next_contradiction_id` | `[num_players]` |

Required enum members:

- `ContradictionKind`: `NONE`, `PUBLIC_IDENTITY_CONTRADICTION`, `BROKEN_PROMPT`, `BROKEN_FINESSE`, `FORCED_SIDE_TOUCH_FAILURE`, `DUPLICATE_INVALIDATION`, `PUBLIC_COUNT_INVALIDATION`, `EMPTY_INTERSECTION`
- `ResolutionKind`: `NONE`, `INVALIDATE_FAMILIES`, `DROP_EXCLUSIONS`, `CLOSE_OBLIGATION`, `DOWNGRADE_TO_BASE_DOMAIN`

## Proposed API Surface

Milestone 2 must expose the following minimal API and nothing more ambitious.

### Initialization Entry Points

| Function | Module | Contract |
| --- | --- | --- |
| `HGroupConfig.from_layout(layout, deck_size, max_info_tokens)` | `types.py` | Build the fixed-capacity config from Milestone 1 layout and deck size. |
| `initialize_public_state(raw_state, registry, config)` | `public_state.py` | Validate reset-time inputs and return a fully initialized `HGroupPublicState`. |
| `initialize_observer_batch(raw_state, public_state, registry, config)` | `semantic_memory.py` | Build all per-observer base domains and empty stores. |
| `initialize_hgroup_state(raw_state, registry, config)` | `semantic_memory.py` | Orchestrate full root-state initialization. |

### Base-Domain Entry Points

| Function | Module | Contract |
| --- | --- | --- |
| `compute_base_identity_domain_for_observer(observer_index, raw_state, public_state, registry, config)` | `semantic_memory.py` | Return `[deck_size, num_identities]` base domains for one observer. |
| `compute_base_identity_domains(raw_state, public_state, registry, config)` | `semantic_memory.py` | Return `[num_players, deck_size, num_identities]` batched domains for all observers. |

### Reducer Entry Points

| Function | Module | Contract |
| --- | --- | --- |
| `apply_public_transition(public_state, transition, registry, raw_post_state, config)` | `public_state.py` | Update only shared public facts and action trace. |
| `apply_transition_stub(hgroup_state, transition, registry, raw_post_state)` | `semantic_memory.py` | Update public state, recompute observer base domains and derived caches, and preserve empty semantic stores. |
| `recompute_derived_caches(hgroup_state)` | `semantic_memory.py` | Rebuild `active_possible_cache`, `active_inferred_cache`, `note_kind_masks`, and `note_status` from current state only. |

### Minimal Note Projection Stub

Milestone 2 must define:

| Function | Module | Contract |
| --- | --- | --- |
| `project_notes_stub(hgroup_state, observer_index)` | `notes.py` | Return a stable slot-ordered machine-readable projection derived from current caches only. |

The projection stub must include:

- `slot_card_ids[hand_size]` for each player, ordered by public slot
- `possible_identities_by_card[deck_size, num_identities]`
- `note_kind_masks_by_card[deck_size, num_note_kinds, num_identities]`
- `note_status_by_card[deck_size]`

Milestone 2 projection rules:

- `note_kind_masks` are all-zero
- `possible_identities_by_card == active_inferred_cache`
- `active_inferred_cache == active_possible_cache == base_possible`
- `note_status` is limited to:
  - `EMPTY`
  - `HIDDEN_BASE_ONLY`
  - `VISIBLE_EXACT`
  - `PUBLIC_REVEALED`

That stub is intentionally austere. It exists to lock the data-flow contract, not to encode semantics early.

## Hidden-Information And Observer-Safety Invariants

Milestone 2 must satisfy the following invariants:

1. The base domain of an observer’s own hidden card must never depend on that card’s true identity.
2. Visible opponent cards must collapse to exact singleton domains for the observer who can see them.
3. The owner of a live hidden card may have a different domain than another observer for the same `card_id`.
4. Observation-equivalent states for an acting player must produce identical base domains and identical note-projection stubs for that acting player.
5. Changing hidden state that is invisible to observer `o` must not change observer `o`’s `base_possible`, `active_possible_cache`, `active_inferred_cache`, or note stub.
6. No public-state field may contain true identities of live in-hand cards.
7. No observer projection may read another observer’s cached inference as a substitute for the observer’s own base domain.

## Static-Shape And Capacity Invariants

Milestone 2 must satisfy the following shape rules:

1. Every root-state field has a fixed shape determined entirely by `HGroupConfig`.
2. The leading observer axis is always `num_players`.
3. Store capacities are fixed from config and never resized dynamically.
4. Unused rows are padded, not omitted.
5. Empty hand slots are padded with `NULL_CARD_ID`, not deleted.
6. Draw/no-draw transitions must preserve all state-array shapes.
7. Action trace arrays must remain fixed-shape even when few turns have occurred.

## Invariants After Reset

After `initialize_hgroup_state(raw_state, registry, config)` from a valid reset state:

1. `public.turn_index == 0`
2. `public.current_player == 0`
3. `public.early_game_active is True`
4. `public.info_tokens` equals the env reset count
5. `public.life_tokens` equals the env reset count
6. `public.fireworks` is all-zero
7. `public.discard_counts` is all-zero
8. `public.slot_card_ids` exactly matches the seeded `CardRegistry`
9. assigned dealt cards occupy the first `registry.next_card_id` ids
10. unassigned future ids are `UNASSIGNED`
11. public clue-consistent masks are all-ones for live dealt cards
12. `revealed_identity_mask` is all-zero for live dealt cards
13. every semantic store row is inactive
14. `base_possible` is singleton for visible opponent cards and non-singleton for hidden self cards unless public clue/copy facts force singleton
15. `active_possible_cache == active_inferred_cache == base_possible`
16. `note_kind_masks` are all-zero
17. `note_status` matches only empty/visible/public/base-only categories
18. `fault.has_capacity_fault is False`

## Invariants After A Generic Update

After `apply_transition_stub(...)`:

1. `public` matches the updated `CardRegistry` and the `PublicTransition`.
2. All root-state shapes are unchanged.
3. `slot_card_ids` reflect slot compaction and no-draw empties with `NULL_CARD_ID`.
4. Clue-consistent masks remain attached to `card_id`, not to old slot positions.
5. Newly drawn cards start with all-ones public clue masks and no positive clue metadata.
6. `touched_this_turn_mask` and `newly_touched_this_turn_mask` represent only the most recent clue transition and are all-zero for non-clue transitions.
7. Per-observer `base_possible` is recomputed from current public state plus current raw post-state visibility only.
8. `active_possible_cache`, `active_inferred_cache`, and `note_kind_masks` are rebuilt from current stores only.
9. Because semantic stores remain empty in Milestone 2, `active_possible_cache == active_inferred_cache == base_possible`.
10. The reducer stub must not create families, exclusions, obligations, supports, or contradictions.

## Forbidden Replay-First Structures

Milestone 2 must explicitly reject replay-first architecture.

### What “No Replay-First Fields” Means

The root state must not contain any field whose correctness depends on replaying historical actions to reconstruct current meaning.

That forbids, at minimum:

- `event_log`
- `replay_log`
- `checkpoint_index`
- `checkpoint_valid`
- checkpoint arrays containing prior semantic states
- `previous_inferred`
- `old_inferred`
- `previous_possible`
- `repair_epoch`
- `rewind_turn`
- `restore_snapshot`
- `note_history`
- `semantic_history`
- `recompute_from_turn`
- any stored free-text note string as primary semantic state

### Behavioral Replay Prohibitions

Milestone 2 code must also avoid replay-first behavior:

- no reducer entry point may require a historical action stream to compute current caches
- `project_notes_stub` must read only current state
- overflow handling must not use replay or rollback
- observer base-domain computation must be a function of current public state, current raw visible state, and config only

## What Is Explicitly Out Of Scope Until Milestone 3

Milestone 2 must not accidentally implement:

- focus computation
- semantic chop computation
- clue-type classification
- `PLAY`/`DELAYED_PLAY`/save family emission
- Good Touch exclusions
- prompt/finesse obligation creation
- contradiction detection from public reveals
- support invalidation logic
- any actor-action analysis or RL mask generation
- any reward shaping logic

Milestone 2 may define the record schemas and reducer entry points required for those later milestones, but those entry points must remain semantic stubs.

## Detailed Test Strategy

Milestone 2 tests must be written in the same spirit as Milestone 1: exact, adversarial, and exhaustive.

The tests must be “excruciatingly exhaustive” in the Milestone 1 sense:

- exact field-set assertions
- exact payload/schema checks
- exact state-shape assertions
- malformed-input rejection
- deterministic fixtures
- topology matrices
- hidden-information boundary tests
- observation-equivalence tests
- no-replay schema locks
- capacity-boundary tests

### 1. Unit Tests

Unit tests must cover:

- `HGroupConfig` formulas and exact default capacities
- enum membership and sentinel values
- empty-store initialization
- fixed-shape store allocation helpers
- sticky overflow-fault behavior
- note-projection stub behavior on empty semantic stores

### 2. Contract / Schema-Lock Tests

Schema-lock tests must assert:

- exact field sets for `HGroupState`, `HGroupConfig`, `HGroupPublicState`, `HGroupFaultState`, `HGroupObserverBatchState`, and every record store
- exact enum names and integer ordering
- exact default capacities
- exact status enum members for the Milestone 2 note stub
- exact absence of forbidden replay-field names

These tests must fail if later code adds even one extra replay-oriented field.

### 3. Negative Tests

Negative tests must reject:

- initialization from non-reset raw states
- mismatched registry/layout/public-state dimensions
- invalid store allocations
- malformed sentinel use
- bad observer indices
- invalid identity-mask shapes
- bad clue-mask shapes
- invalid transition-to-registry/public-state mismatches

### 4. Invariance Tests

Invariance tests must prove:

- reset initialization is deterministic on repeated identical env setups
- repeated public updates with identical inputs produce identical `HGroupState`
- semantic stores remain empty under reducer stubs
- cache recomputation is idempotent when stores are unchanged
- slot compaction does not change stable-card semantics attached to surviving card ids

### 5. Hidden-Information Boundary Tests

These are mandatory.

They must prove:

- public state contains no live in-hand identity truth
- own hidden-card domains do not depend on hidden truth
- visible opponent cards do depend on visible truth
- different observers may hold different correct domains for the same `card_id`
- actor-facing note-projection stubs do not change when only invisible hidden truth changes

### 6. Static-Shape / Padding Tests

These tests must assert:

- all arrays keep exact shapes across 2P, 3P, 4P, and 5P
- 5-card and 4-card layouts produce the correct hand-axis sizes
- no-draw states still preserve hand shape with `NULL_CARD_ID`
- unassigned future card ids remain padded, not omitted
- inactive store rows remain present and padded

### 7. Capacity / Overflow Tests

These tests must fill each store exactly to capacity, then attempt one more allocation and assert:

- `fault.has_capacity_fault` flips exactly once
- the overflow metadata identifies the correct store and observer
- the attempted store row is not partially written
- later reducer calls short-circuit without mutating state further

### 8. Scenario / Reset-State Tests

These tests must use deterministic real-env reset cases to prove:

- observer visibility differences in 2-player and 5-player games
- 4-card versus 5-card topology handling
- clue-mask persistence across later play/discard compaction
- empty-deck no-draw slot padding
- early-game flag transitions on first discard

### 9. Integration Tests

Integration tests must prove:

- Milestone 1 `CardRegistry`, `PublicTransition`, and Milestone 2 public/observer state initialize together correctly
- clue transitions update public clue masks by `card_id`
- play/discard transitions preserve card-id-based clue metadata on surviving cards
- root initialization and reducer stubs remain deterministic
- note-projection stub remains a pure projection over current state

## Exact Test File Plan

### `test_hsm_types.py`

Coverage intent:

- exact field-set assertions for all Milestone 2 pytrees
- enum locks
- sentinel locks
- config formula locks
- store-capacity locks
- overflow-policy locks
- forbidden-replay-field locks

Failure modes to cover:

- extra fields added
- missing fields
- changed capacity formulas
- changed sentinel values
- silent saturation instead of sticky fault
- replay-first fields introduced

### `test_public_state.py`

Coverage intent:

- reset initialization of public state
- clue-time positive and negative clue-mask updates by stable `card_id`
- play/discard/no-draw updates
- early-game phase transitions
- action-trace updates

Failure modes to cover:

- slot-based instead of card-id-based clue bookkeeping
- drawn card not reset to all-ones clue masks
- surviving card masks lost on compaction
- touched/newly-touched masks not cleared correctly
- early-game flag toggled incorrectly

### `test_identity_domains.py`

Coverage intent:

- singleton visible-opponent domains
- non-singleton hidden-self domains
- observer-difference by seat
- observation-equivalence for hidden permutations
- empty-slot all-zero domains
- physical-copy count filtering

Failure modes to cover:

- own hidden truth leakage
- global-note collapse across observers
- failure to filter impossible identities by visible copy counts
- incorrect handling of public reveal cards

### `test_semantic_memory_init.py`

Coverage intent:

- root initialization
- cache recomputation
- empty semantic-store invariants
- reducer-stub invariants

Failure modes to cover:

- non-empty families/exclusions/obligations created by stub reducer
- cache mismatch
- shape drift after update
- incorrect batched observer axis handling

### `test_note_projection_stub.py`

Coverage intent:

- projection is current-state derived only
- slot ordering comes from public slot layout
- empty slots project `EMPTY`
- visible opponent cards project `VISIBLE_EXACT`
- public reveal cards project `PUBLIC_REVEALED`
- hidden own cards project `HIDDEN_BASE_ONLY`

Failure modes to cover:

- note projection depending on action trace or hidden truth
- note projection storing semantics instead of deriving them
- slot ordering drift

### `test_hsm_integration.py`

Coverage intent:

- registry + public state + observer batch reset integration
- repeated deterministic init/update traces
- clue/play/discard/no-draw integration across supported topologies

Failure modes to cover:

- public and observer layers desynchronizing
- registry mismatch leaking through initialization
- topology-specific shape bugs
- four-card hand indexing regressions

### `fixtures/hidden_info_cases.py`

Required fixture families:

- observation-equivalent actor states that differ only in the actor’s true hidden cards
- observer-difference cases for 2P, 3P, 4P, 5P
- 4-card and 5-card topologies
- no-draw states with semantic empty slots
- repeated identical env-reset traces for determinism

## Exhaustive Test Matrix

### Topology Matrix

Every relevant Milestone 2 test category must be matrixed across:

- `num_players = 2`
- `num_players = 3`
- `num_players = 4`
- `num_players = 5`

and must explicitly cover:

- 5-card hands for 2P and 3P
- 4-card hands for 4P and 5P

### Transition Matrix

Integration tests must cover at least:

- clue transition
- successful play transition
- failed play transition
- discard transition
- no-draw play transition
- no-draw discard transition

### Observer Matrix

Identity-domain and hidden-information tests must cover:

- observer equals owner
- observer sees opponent card
- far-seat observers in 3P, 4P, and 5P
- actor later than seat 0

### Static-Shape Matrix

For every supported topology, assert exact shapes for:

- `slot_card_ids`
- public clue masks
- revealed identity masks
- observer visibility masks
- base domains
- note caches
- every store
- action trace

### Capacity Matrix

For each store:

- allocate `capacity - 1`
- allocate `capacity`
- allocate `capacity + 1`

and assert exact behavior at each boundary.

### Observation-Equivalence Matrix

At minimum, test:

- two reset states with identical visible opponent hands and identical public clues but different actor hidden-card identities
- two later states after one or more public transitions with the same observation for the actor but different hidden truth

The actor’s base domains and note-projection stub must match exactly.

## Recommended Implementation Order

Recommended implementation order is:

1. Fixtures and schema-lock tests
2. `types.py` and store schemas
3. `public_state.py`
4. observer base-domain computation
5. note-projection stub
6. root initialization and transition reducer stubs
7. final integration hardening

This order is deliberate:

- schema tests must exist before code
- public/shared facts must be stable before observer logic
- observer base domains must be correct before note projection
- note projection must be a stub before later semantics tempt the implementation to leak Milestone 3 logic

## Risks And Failure Modes

The highest-risk failures in Milestone 2 are:

1. **Global-note collapse**
   - Accidentally storing one global inferred set instead of per-observer state.
2. **Replay drift**
   - Smuggling in checkpoint or “previous inferred” fields because they feel convenient.
3. **Slot-based semantics**
   - Attaching clue masks or future semantic meaning to slots instead of stable `card_id`s.
4. **Hidden self-truth leakage**
   - Using the owner’s actual hidden card identity while building their base domain.
5. **Silent saturation**
   - Hitting capacity and continuing as if nothing happened.
6. **Milestone 3 drift**
   - Implementing clue meaning, focus, Good Touch, or prompt/finesse behavior too early.

## Acceptance Criteria

Milestone 2 is complete only when all of the following are true:

- the full Milestone 2 root state exists with exact schema-lock coverage
- public state and observer state are clearly separated
- stable-card-id indexing is used throughout
- observer base domains are correct and hidden-information-safe
- the state is fully bounded and static-shape
- overflow is explicit and sticky
- no replay-first fields exist
- note projection exists only as a derived stub
- reducer entry points exist but do not implement Milestone 3 semantics
- integration tests prove reset and basic public updates work end-to-end with Milestone 1 primitives

## Implementation Prompt Set

```text
You are implementing Milestone 2 slice 1: fixture and contract-test scaffolding only.

Read these files first and use them directly:
- AGENTS.md
- docs/h-group-milestone-2-implementation-plan.md
- docs/standards/python-docstrings.md

Mandatory workflow:
1. Follow a contract-first, tests-first approach for this slice.
2. Run `uv sync`.
3. Run `uv run python -c "import jax; print('JAX:', jax.__version__)"`.
4. Run the full baseline suite with `uv run pytest tests/ -q`.
5. Implement only the fixture and test scaffolding for Milestone 2. Do not implement production HSM logic in this slice.
6. Re-run the relevant focused tests and then `uv run pytest tests/ -q`.
7. Report the exact commands run, exact passed/failed/skipped counts, full failure output if any, JAX status, and whether results changed from baseline.

Files owned by this slice:
- tests/obl/obl_train/conventions/h_group/fixtures/hidden_info_cases.py
- tests/obl/obl_train/conventions/h_group/test_hsm_types.py

Slice constraints:
- Keep this slice limited to fixture builders, schema-lock tests, sentinel tests, enum locks, and forbidden-replay-field tests.
- Do not drift into Milestone 3 semantics.
- Do not edit unrelated production files except the minimum scaffolding needed to make the tests importable.
```

```text
You are implementing Milestone 2 slice 2: core HSM types, config, sentinels, fault schema, and record-store schemas.

Read these files first and use them directly:
- AGENTS.md
- docs/h-group-milestone-2-implementation-plan.md
- docs/standards/python-docstrings.md

Mandatory workflow:
1. Follow a contract-first, tests-first approach for this slice.
2. Run `uv sync`.
3. Run `uv run python -c "import jax; print('JAX:', jax.__version__)"`.
4. Run the full baseline suite with `uv run pytest tests/ -q`.
5. Write or update the relevant Milestone 2 tests for this slice before implementing code.
6. Implement only the exact schemas and helpers required by the contract.
7. Re-run the relevant focused tests and then `uv run pytest tests/ -q`.
8. Report the exact commands run, exact passed/failed/skipped counts, full failure output if any, JAX status, and whether results changed from baseline.

Files owned by this slice:
- src/obl/obl_train/conventions/h_group/types.py
- src/obl/obl_train/conventions/h_group/families.py
- src/obl/obl_train/conventions/h_group/exclusions.py
- src/obl/obl_train/conventions/h_group/obligations.py
- src/obl/obl_train/conventions/h_group/support.py
- src/obl/obl_train/conventions/h_group/contradictions.py
- tests/obl/obl_train/conventions/h_group/test_hsm_types.py

Slice constraints:
- Implement exact schema contracts, capacity formulas, sentinels, enums, store allocation helpers, and sticky overflow fault behavior.
- Do not implement clue semantics, Good Touch, prompt/finesse logic, or contradiction detection.
- Do not change Milestone 1 APIs.
```

```text
You are implementing Milestone 2 slice 3: public-state initialization and public-transition updates.

Read these files first and use them directly:
- AGENTS.md
- docs/h-group-milestone-2-implementation-plan.md
- docs/standards/python-docstrings.md

Mandatory workflow:
1. Follow a contract-first, tests-first approach for this slice.
2. Run `uv sync`.
3. Run `uv run python -c "import jax; print('JAX:', jax.__version__)"`.
4. Run the full baseline suite with `uv run pytest tests/ -q`.
5. Write or update the public-state tests before implementing code.
6. Implement only the Milestone 2 public layer.
7. Re-run the relevant focused tests and then `uv run pytest tests/ -q`.
8. Report the exact commands run, exact passed/failed/skipped counts, full failure output if any, JAX status, and whether results changed from baseline.

Files owned by this slice:
- src/obl/obl_train/conventions/h_group/public_state.py
- tests/obl/obl_train/conventions/h_group/test_public_state.py

Slice constraints:
- Use Milestone 1 `CardRegistry` and `PublicTransition` directly.
- Preserve clue masks by stable `card_id`, not by slot.
- Implement the public action trace as diagnostics only, never as replay substrate.
- Do not implement semantic families or note meaning.
- Do not drift into Milestone 3 focus/chop/clue classification logic.
```

```text
You are implementing Milestone 2 slice 4: per-observer base identity domains and observer-batch initialization.

Read these files first and use them directly:
- AGENTS.md
- docs/h-group-milestone-2-implementation-plan.md
- docs/standards/python-docstrings.md

Mandatory workflow:
1. Follow a contract-first, tests-first approach for this slice.
2. Run `uv sync`.
3. Run `uv run python -c "import jax; print('JAX:', jax.__version__)"`.
4. Run the full baseline suite with `uv run pytest tests/ -q`.
5. Write or update the identity-domain and observer-difference tests before implementing code.
6. Implement only observer-batch initialization and base-domain recomputation.
7. Re-run the relevant focused tests and then `uv run pytest tests/ -q`.
8. Report the exact commands run, exact passed/failed/skipped counts, full failure output if any, JAX status, and whether results changed from baseline.

Files owned by this slice:
- src/obl/obl_train/conventions/h_group/semantic_memory.py
- tests/obl/obl_train/conventions/h_group/test_identity_domains.py
- tests/obl/obl_train/conventions/h_group/test_semantic_memory_init.py

Slice constraints:
- Hidden own-card domains must not depend on true hidden identity.
- Visible opponent cards must collapse to singleton domains.
- Preserve exact per-observer differences.
- Do not create semantic families, exclusions, or obligations yet.
- Do not drift into Milestone 3 clue interpretation.
```

```text
You are implementing Milestone 2 slice 5: derived-cache recomputation and minimal note-projection stub.

Read these files first and use them directly:
- AGENTS.md
- docs/h-group-milestone-2-implementation-plan.md
- docs/standards/python-docstrings.md

Mandatory workflow:
1. Follow a contract-first, tests-first approach for this slice.
2. Run `uv sync`.
3. Run `uv run python -c "import jax; print('JAX:', jax.__version__)"`.
4. Run the full baseline suite with `uv run pytest tests/ -q`.
5. Write or update the cache and note-projection tests before implementing code.
6. Implement only derived caches and the Milestone 2 notes stub.
7. Re-run the relevant focused tests and then `uv run pytest tests/ -q`.
8. Report the exact commands run, exact passed/failed/skipped counts, full failure output if any, JAX status, and whether results changed from baseline.

Files owned by this slice:
- src/obl/obl_train/conventions/h_group/notes.py
- src/obl/obl_train/conventions/h_group/semantic_memory.py
- tests/obl/obl_train/conventions/h_group/test_note_projection_stub.py
- tests/obl/obl_train/conventions/h_group/test_semantic_memory_init.py

Slice constraints:
- `active_possible_cache == active_inferred_cache == base_possible` in Milestone 2.
- `note_kind_masks` must remain all-zero.
- The projection must be derived from current state only.
- Do not implement semantic note reasons, focus, or clue logic.
```

```text
You are implementing Milestone 2 slice 6: root-state integration, reducer stubs, and end-to-end Milestone 2 integration tests.

Read these files first and use them directly:
- AGENTS.md
- docs/h-group-milestone-2-implementation-plan.md
- docs/standards/python-docstrings.md

Mandatory workflow:
1. Follow a contract-first, tests-first approach for this slice.
2. Run `uv sync`.
3. Run `uv run python -c "import jax; print('JAX:', jax.__version__)"`.
4. Run the full baseline suite with `uv run pytest tests/ -q`.
5. Write or update the integration tests before implementing code.
6. Implement only the Milestone 2 root initialization path and public-transition reducer stubs needed by the tests.
7. Re-run the relevant focused tests and then `uv run pytest tests/ -q`.
8. Report the exact commands run, exact passed/failed/skipped counts, full failure output if any, JAX status, and whether results changed from baseline.

Files owned by this slice:
- src/obl/obl_train/conventions/h_group/__init__.py
- src/obl/obl_train/conventions/h_group/semantic_memory.py
- tests/obl/obl_train/conventions/h_group/test_hsm_integration.py
- tests/obl/obl_train/conventions/h_group/test_semantic_memory_init.py

Slice constraints:
- Keep changes within Milestone 2 integration only.
- Reducer stubs may update public state and recompute observer caches, but must not emit clue semantics.
- Do not drift into Milestone 3 families, Good Touch, prompt/finesse behavior, or contradiction repair.
```
