# H-Group Milestone 1 Audit

## Scope Of This Audit
- This audit reviewed the current working-tree implementation of Milestone 1 for scope compliance, action-codec correctness, transition extraction correctness, stable-card-registry correctness, test quality, public-vs-hidden information handling, scope discipline, and code quality.
- The authoritative source of truth was `docs/h-group-convention-injector-implementation-plan.md`, specifically the Milestone 1 contract at `docs/h-group-convention-injector-implementation-plan.md:1123-1205`.
- Exact files inspected:
- `docs/h-group-convention-injector-implementation-plan.md`
- `src/obl/obl_train/conventions/h_group/__init__.py`
- `src/obl/obl_train/conventions/h_group/config.py`
- `src/obl/obl_train/conventions/h_group/action_codec.py`
- `src/obl/obl_train/conventions/h_group/transition.py`
- `src/obl/obl_train/conventions/h_group/card_registry.py`
- `tests/obl/obl_train/conventions/h_group/__init__.py`
- `tests/obl/obl_train/conventions/h_group/test_action_codec.py`
- `tests/obl/obl_train/conventions/h_group/test_transition.py`
- `tests/obl/obl_train/conventions/h_group/test_card_registry.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/__init__.py`
- `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py`
- `env/hanabi.py`
- `env/hanabi_game.py`
- `src/obl/obl_train/conventions/base.py`
- `src/obl/obl_train/conventions/play.py`
- `src/obl/obl_train/conventions/save.py`
- `src/obl/obl_train/conventions/prompt.py`
- `pyproject.toml`
- Exact tests run:
- `pytest tests/obl/obl_train/conventions/h_group/test_action_codec.py tests/obl/obl_train/conventions/h_group/test_transition.py tests/obl/obl_train/conventions/h_group/test_card_registry.py -q`
- Result: `39 passed in 0.13s`
- Additional manual probe attempted:
- A direct `python` probe against `env.HanabiEnv` was attempted to validate the codec and transition extraction against the real runtime environment, but local execution failed before env import because the shell interpreter has a `jaxlib` build compiled against NumPy 1.x while the active interpreter has NumPy 2.3.4. Because of that, real-env behavior in this audit was validated by static code inspection, not by dynamic env execution.

## Executive Verdict
Milestone 1 is incomplete. The implementation is mostly on-plan and notably disciplined about not drifting into later milestones, but it does not satisfy the plan's acceptance bar because the required real-environment validation is missing, the transition extractor does not truly validate pre-step versus post-step hand/zone deltas, and the transition/registry test matrix is still too thin to rule out the exact multiplayer and slot-compaction failure modes the plan calls out.

## Milestone 1 Plan-Compliance Matrix
| Milestone 1 requirement | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Create the nine planned Milestone 1 files | Satisfied | `src/obl/obl_train/conventions/h_group/*`; `tests/obl/obl_train/conventions/h_group/*` | All planned files exist. |
| Do not modify training or wrapper code yet | Satisfied | No `train.py`, wrapper, or integration path changes in the Milestone 1 surface | Scope discipline is good here. |
| Dynamic action codec aligned with `env/hanabi.py` | Partially satisfied | `src/obl/obl_train/conventions/h_group/action_codec.py:32-200`; `env/hanabi.py:58-91`; `env/hanabi_game.py:65-81, 467-515` | The formula looks correct by static inspection, but the plan required proof against the real env, and that proof is not present in repo tests. |
| Typed public transition extraction from pre-step and post-step raw env state | Partially satisfied | `src/obl/obl_train/conventions/h_group/transition.py:80-164` | A typed public record exists, but the implementation infers key facts from the action and counters more than it validates pre/post state deltas. |
| Stable card registry with deal-order ids and slot-movement tracking | Partially satisfied | `src/obl/obl_train/conventions/h_group/card_registry.py:25-147` | Core behavior is present, but transition-metadata validation and broader matrix coverage are incomplete. |
| Minimal fixture and scenario harness | Partially satisfied | `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py:70-320` | A harness exists, but it is not minimal; it duplicates substantial env behavior and becomes a second spec. |
| Unit tests for action encoding/decoding across 2/3/4/5 players | Partially satisfied | `tests/obl/obl_train/conventions/h_group/test_action_codec.py:14-27` | Coverage exists, but it checks a duplicated fixture model rather than the actual env. |
| Unit tests for relative-target hint decoding | Satisfied | `tests/obl/obl_train/conventions/h_group/test_action_codec.py:45-75` | Good direct coverage of relative-target decoding. |
| Registry tests for play, discard, clue-only, draw, and slot shift | Partially satisfied | `tests/obl/obl_train/conventions/h_group/test_card_registry.py:54-165` | Core cases exist, but almost entirely in the 2-player 5-card configuration. |
| Scenario tests for card-id stability after draw replacement | Satisfied | `tests/obl/obl_train/conventions/h_group/test_card_registry.py:146-165` | The required single-turn trace exists. |
| Invariance tests for arbitrary legal slot movement patterns | Partially satisfied | `tests/obl/obl_train/conventions/h_group/test_card_registry.py:123-144` | Only a short 2-turn trace is covered; this is not close to "arbitrary legal slot movement patterns." |
| Invariance tests for action decode independence from unrelated hand contents | Not satisfied | `tests/obl/obl_train/conventions/h_group/test_action_codec.py:78-85` | The current test is tautological and does not vary state contents at all. |
| Integration tests stepping the raw environment and extracting deterministic typed transitions | Not satisfied | No test instantiates `HanabiEnv` or `HanabiGame`; `tests/.../fixtures/integration_cases.py` uses `FakeHanabiState` and `step_fake_state` | This is the biggest gap against the plan. |
| Success criteria met | Not satisfied | Plan success criteria at `docs/h-group-convention-injector-implementation-plan.md:1191-1195` | The milestone cannot be called complete while the real-env acceptance bar is still unproven and key failure modes remain open. |

## Findings Summary
- Critical: 1
- High: 3
- Medium: 4
- Low: 1
- Missing implementation: 1
- Incorrect implementation: 1
- Weak or missing tests: 4
- Hidden-information boundary issues: 1
- Overbuilt / off-scope design: 1
- Cleanup / maintainability issues: 1

## Detailed Findings
### M1-AUDIT-001 — Required real-environment validation is absent
- Severity: Critical
- Category: Weak or missing tests
- Affected files: `tests/obl/obl_train/conventions/h_group/test_action_codec.py`, `tests/obl/obl_train/conventions/h_group/test_transition.py`, `tests/obl/obl_train/conventions/h_group/test_card_registry.py`, `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1163-1184` and `:1191-1195`
- Problem: The repo tests never instantiate `env.HanabiEnv` or step `env.HanabiGame`. Action-layout assertions are checked against `expected_action_encoding()` in the fixture layer, and transition/registy behavior is checked against `FakeHanabiState` plus `step_fake_state()`, not against the actual environment state machine.
- Why this matters: The plan explicitly says the codec must pass against the real environment action encoding and that stepping the raw environment must produce deterministic, reproducible typed transitions. Without that, the milestone's main success claim is unproven.
- Evidence: `tests/obl/obl_train/conventions/h_group/test_action_codec.py:18-27`; `tests/obl/obl_train/conventions/h_group/test_transition.py:27-30, 149-152`; `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py:32-57, 70-105, 223-305`
- Required change: Add deterministic, real-env integration tests that build actual `HanabiEnv` states, compare `HanabiActionCodec.action_encoding()` against `env.action_encoding`, and verify `extract_public_transition()` against genuine pre/post env states.
- Required tests: Real env codec comparison across 2, 3, 4, and 5 players; real env transition extraction for play, discard, color hint, rank hint, and no-draw cases; deterministic-deck reproducibility tests.
- Acceptance criteria: The repo contains passing tests that directly exercise `HanabiEnv`/`HanabiGame`, and those tests prove the Milestone 1 surfaces against the authoritative env implementation rather than a duplicated fixture model.

### M1-AUDIT-002 — The fixture harness duplicates authoritative env behavior and becomes a second spec
- Severity: High
- Category: Overbuilt / off-scope design
- Affected files: `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1129-1130`
- Problem: The supposed "minimal fixture and scenario harness" contains a full shadow action-label generator and a substantial shadow step engine for discards, plays, fireworks, info tokens, life tokens, deck updates, hand compaction, and turn rotation.
- Why this matters: This is not a minimal harness anymore. It is a second behavior specification that can drift from `env/hanabi.py` and `env/hanabi_game.py`, and it lets tests pass against the shadow model even if the real env contract changes.
- Evidence: `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py:32-57, 223-305`; compare against `env/hanabi.py:58-91` and `env/hanabi_game.py:196-328, 467-515`
- Required change: Reduce the fixture layer to deterministic deck builders and expected public-record helpers, then drive state transitions through the real env for integration assertions.
- Required tests: Keep pure unit fixtures if helpful, but route all contract-level action-layout and transition tests through the actual environment.
- Acceptance criteria: The fixture layer no longer re-implements the env step contract in detail, and the authoritative source of behavior is the env itself.

### M1-AUDIT-003 — Transition extraction is not a real pre/post state diff
- Severity: High
- Category: Missing implementation
- Affected files: `src/obl/obl_train/conventions/h_group/transition.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1128, 1145, 1194-1201`
- Problem: `extract_public_transition()` synthesizes key event fields from the action id and aggregate counters more than it validates actual state deltas. It assumes the removed card is at `pre_state.player_hands[actor, slot]`, assumes draw insertion is always at `hand_size - 1`, infers play success from `fireworks_total_after > fireworks_total_before`, and never checks that post-state hand compaction or zone placement actually matches those assumptions.
- Why this matters: The plan identifies incorrect draw-slot bookkeeping after hand compaction as a primary risk. Later milestones are supposed to treat transition extraction as the only semantic update input. That requires a transition layer that is robust to mismatches, not just one that emits a plausible record if pre/post states happen to follow current assumptions.
- Evidence: `src/obl/obl_train/conventions/h_group/transition.py:98-126, 128-140`
- Required change: Derive or validate the card-removal event, post-compaction hand geometry, discard/fireworks placement, and draw slot by comparing pre-state and post-state arrays, or fail loudly if the state delta does not match the inferred event.
- Required tests: Negative tests with intentionally inconsistent pre/post states; real-env tests for play, discard, failed play, successful rank-5 play, and no-draw turns.
- Acceptance criteria: The extractor either computes event facts from actual pre/post deltas or asserts those deltas explicitly before emitting a `PublicTransition`.

### M1-AUDIT-004 — Multiplayer and 4-card transition/registry coverage is far below the plan
- Severity: High
- Category: Weak or missing tests
- Affected files: `tests/obl/obl_train/conventions/h_group/test_transition.py`, `tests/obl/obl_train/conventions/h_group/test_card_registry.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1136-1137, 1167-1184, 1193-1195`
- Problem: The codec gets a 2/3/4/5-player matrix, but transition extraction and card tracking do not. Transition tests are almost entirely 2-player 5-card cases, with one 4-player assertion that only checks `draw.to_slot == 3`. Registry tests only matrix-check initial allocation; all meaningful mutation tests stay in the 2-player configuration.
- Why this matters: Milestone 1 exists specifically to break hidden 21-action, 2-player, and 5-card assumptions. The current test surface does not meaningfully exercise the transition or registry layers where those assumptions are most likely to survive.
- Evidence: `tests/obl/obl_train/conventions/h_group/test_transition.py:24-170` uses `make_two_player_step_case()` throughout; only `:173-183` touches 4 players. `tests/obl/obl_train/conventions/h_group/test_card_registry.py:54-165` uses `make_two_player_step_case()` for all mutation coverage.
- Required change: Add play, discard, color-hint, and rank-hint transition tests plus registry mutation tests for 3-player, 4-player, and 5-player cases, especially in 4-card hands.
- Required tests: 3-player relative-target-2 clue; 5-player far-target clue; repeated compaction in 4-card hands; no-draw turns in 4-card hands; multi-turn registry traces where different seats act consecutively.
- Acceptance criteria: Transition and registry behavior are covered across the full supported matrix, not just codec initialization.

### M1-AUDIT-005 — The codec invariance test is tautological and does not vary hand contents
- Severity: Medium
- Category: Weak or missing tests
- Affected files: `tests/obl/obl_train/conventions/h_group/test_action_codec.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1176-1179`
- Problem: `test_codec_decode_is_topology_dependent_but_state_independent()` creates two codecs from the same `HanabiGameLayout` and compares them. It never varies hand contents, never varies deck contents, and never exercises `HanabiActionCodec.from_state()`.
- Why this matters: The plan's invariance target is independence from unrelated hand contents. The current test proves only that a pure function of the same arguments returns the same result.
- Evidence: `tests/obl/obl_train/conventions/h_group/test_action_codec.py:78-85`
- Required change: Build distinct raw states with the same topology but different hand/deck contents, construct codecs from those states, and assert identical encode/decode/render tables.
- Required tests: At least one 3-player pair and one 5-player pair of different states that share topology.
- Acceptance criteria: The invariance test fails if action decoding starts depending on irrelevant state content.

### M1-AUDIT-006 — The transition determinism test is equally weak
- Severity: Medium
- Category: Weak or missing tests
- Affected files: `tests/obl/obl_train/conventions/h_group/test_transition.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1181-1184`
- Problem: `test_extract_transition_is_deterministic_for_same_pre_post_and_action()` calls the same pure function twice on the same fake objects and checks equality. That is not the integration proof the plan asked for.
- Why this matters: The milestone is supposed to prove that stepping the raw environment and then extracting a typed public transition yields deterministic, reproducible records. The current test does not touch the real env and does not exercise reproducibility across repeated env steps from the same deterministic deck.
- Evidence: `tests/obl/obl_train/conventions/h_group/test_transition.py:146-155`
- Required change: Use deterministic real-env resets and repeated env steps to prove reproducibility at the env boundary.
- Required tests: Repeat the same deterministic-deck play, discard, and hint step multiple times and compare the resulting `PublicTransition` dataclasses.
- Acceptance criteria: Determinism is demonstrated at the actual env interface, not by re-calling a pure helper on the same objects.

### M1-AUDIT-007 — The registry trusts transition metadata instead of validating it
- Severity: Medium
- Category: Incorrect implementation
- Affected files: `src/obl/obl_train/conventions/h_group/card_registry.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1129, 1143, 1194-1200`
- Problem: `CardRegistry.apply_transition()` pops the hand row based on `transition.action.slot`, ignores `transition.card_move.source_slot`, ignores `transition.draw.to_slot`, and always appends a new card id to the end of the row.
- Why this matters: The transition record already carries redundant metadata precisely because later reducers will rely on it. If the transition layer is ever wrong or extended, the registry will silently keep going instead of rejecting inconsistent input.
- Evidence: `src/obl/obl_train/conventions/h_group/card_registry.py:70-79, 107-127`
- Required change: Validate `transition.action.slot == transition.card_move.source_slot`, validate draw placement against `transition.draw.to_slot`, and reject malformed transitions explicitly.
- Required tests: Negative tests with mismatched source slot and mismatched draw slot; positive tests that still preserve stable ids on valid transitions.
- Acceptance criteria: Registry updates fail loudly on inconsistent transition metadata and remain stable on valid input.

### M1-AUDIT-008 — The public-vs-hidden boundary is only implicitly protected
- Severity: Medium
- Category: Hidden-information boundary issues
- Affected files: `src/obl/obl_train/conventions/h_group/transition.py`, `tests/obl/obl_train/conventions/h_group/test_transition.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1145, 1197-1201`
- Problem: The extractor reads omniscient `player_hands` directly and the tests only assert that replacement draw identity is omitted. There are no negative regression guards proving that clue events stay limited to target/attribute/touched-slot geometry and do not start leaking target-card identity, card-knowledge state, or other observer-unsafe data.
- Why this matters: Hidden-information leakage is explicitly called out as a Milestone 1 risk. Right now that boundary is a convention, not a test-enforced contract.
- Evidence: `src/obl/obl_train/conventions/h_group/transition.py:98-140, 171-203`; `tests/obl/obl_train/conventions/h_group/test_transition.py:66-90`
- Required change: Add schema-surface tests that enumerate the allowed public fields and fail if hidden-state-only data enters the transition types.
- Required tests: Negative leak tests for hints, plays, discards, and no-draw turns; assertions that no draw identity or target-card identity appears anywhere in the public transition surface.
- Acceptance criteria: Future hidden-information leaks on the Milestone 1 public-transition surface are caught by tests immediately.

### M1-AUDIT-009 — Location terminology is inconsistent and destination indexing is overloaded
- Severity: Low
- Category: Cleanup / maintainability issues
- Affected files: `src/obl/obl_train/conventions/h_group/transition.py`, `src/obl/obl_train/conventions/h_group/card_registry.py`
- Related plan requirement: `docs/h-group-convention-injector-implementation-plan.md:1129, 1145`
- Problem: `PublicCardMove.destination_zone` uses `"fireworks"` while `TrackedCard.zone` uses `"play"` for the same logical end state, and `public_destination_index` means discard-pile position for discards but firework-rank position for successful plays.
- Why this matters: These records are the substrate for Milestone 2+. Inconsistent naming and overloaded indexing create unnecessary translation logic and invite interpretation bugs.
- Evidence: `src/obl/obl_train/conventions/h_group/transition.py:39-41, 103-110`; `src/obl/obl_train/conventions/h_group/card_registry.py:19-23, 98-105`
- Required change: Use one location vocabulary across transition and registry surfaces, and either split destination metadata by zone or document one explicit contract.
- Required tests: Construction tests that assert consistent semantic location naming between `PublicCardMove` and `TrackedCard`.
- Acceptance criteria: Later reducers can consume location metadata without zone-specific reinterpretation hacks.

## Missing Test Coverage
- Real `HanabiEnv` action-encoding parity tests across 2, 3, 4, and 5 players.
- Real `HanabiEnv` transition-extraction tests using deterministic decks for play, discard, reveal-color, and reveal-rank actions.
- Real-env deterministic reproducibility tests for `extract_public_transition()` from identical deterministic decks and actions.
- 3-player and 5-player clue tests where `relative_target` is greater than `1`, not just the immediate next player.
- Registry mutation tests in 4-card hands over multiple consecutive turns, not just one `draw.to_slot == 3` assertion.
- Transition tests for successful rank-5 plays that recover an info token, because that is a public resource delta that later reducers will consume.
- Registry negative tests for malformed transition metadata, especially mismatched source-slot and draw-slot fields.
- Boundary tests proving clue transitions never surface target-card identity, `card_knowledge`, or other hidden-state-only data.
- Invariance tests that construct codecs from different raw states with identical topology and prove decode results stay identical.
- No-draw last-round tests against the real env, not only an exhausted fake deck.

## Overbuild / Off-Scope Items
- `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py:32-57` duplicates the env action-label spec via `expected_action_encoding()`. That should be simplified or replaced by direct env comparison.
- `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py:223-305` duplicates the env step semantics in `step_fake_state()`. That is unnecessary complexity for a milestone whose canonical authority is `env/hanabi.py` and `env/hanabi_game.py`.

## Prompt 7 Implementation Checklist
### P0 — Must fix before Milestone 1 can be considered complete
- Add real-environment integration tests that compare `HanabiActionCodec` against `env.HanabiEnv.action_encoding` across 2, 3, 4, and 5 players.
- Add real-environment transition-extraction tests using deterministic decks for play, discard, color hint, rank hint, and no-draw turns.
- Harden `extract_public_transition()` so it validates or derives card-removal, compaction, draw placement, and destination-zone facts from actual pre/post state deltas instead of trusting fixed mechanics silently.
- Expand transition and registry mutation coverage across the full supported matrix, especially 3-player/5-player relative hints and 4-card repeated compaction traces.

### P1 — Strongly recommended fixes
- Replace the tautological codec invariance test with state-content invariance coverage using `HanabiActionCodec.from_state()`.
- Replace the tautological transition determinism test with deterministic real-env reproducibility tests.
- Make `CardRegistry.apply_transition()` validate `card_move.source_slot` and `draw.to_slot` instead of ignoring those fields.
- Add schema-level non-leak tests for the public transition surface.
- Demote the fixture layer from a shadow env to a small deterministic deck/helper layer.

### P2 — Nice-to-have cleanup
- Unify zone vocabulary across `PublicCardMove` and `TrackedCard`.
- Split or better document destination metadata so discard-pile index and fireworks position are not overloaded under one field name.
- Tighten minor type surfaces such as using a literal type for hint attribute values.

## Final Recommendation
First run a fix prompt for Milestone 1. The current implementation is close enough to the plan that a full rework is not necessary, but it is not yet defensible as complete because the milestone's required real-environment validation is missing and the transition/registry surfaces are not yet hardened enough to serve as the sole semantic substrate for Milestone 2.
