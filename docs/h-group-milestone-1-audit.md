# H-Group Milestone 1 Audit

## Scope Of This Audit
- This audit evaluates the current Milestone 1 implementation against the canonical Milestone 1 plan, the current repository test-harness rules, the concrete implementation claims listed in the audit prompt, and the future semantic pressure implied by the H-Group Level 1 docs.
- This was an audit-only pass. No implementation, test, config, lockfile, or build-file changes were made. The only file written by this audit is this report.
- Authoritative sources used:
  - `AGENTS.md`
  - `docs/h-group-convention-injector-implementation-plan.md`
  - `docs/h-group/overview.md`
  - `docs/h-group/figure-layout.md`
  - `docs/h-group/chop.md`
  - `docs/h-group/play-clues.md`
  - `docs/h-group/delayed-play-clues.md`
  - `docs/h-group/single-card-focus.md`
  - `docs/h-group/clue-interpretation.md`
  - `docs/h-group/5-save.md`
  - `docs/h-group/2-save.md`
  - `docs/h-group/critical-save.md`
  - `docs/h-group/good-touch-principle.md`
  - `docs/h-group/save-principle.md`
  - `docs/h-group/minimum-clue-value-principle.md`
  - `docs/h-group/early-game.md`
  - `docs/h-group/prompt.md`
  - `docs/h-group/finesse.md`
  - `docs/h-group/other-general-strategy.md`
- Exact implementation and supporting files inspected:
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

| Command | Result |
| --- | --- |
| `UV_CACHE_DIR=.uv-cache uv run pytest tests/ -q` | Passed. Baseline full-suite pass/fail confirmed; the exact pass count was captured by the immediately repeated `-ra` run below. |
| `UV_CACHE_DIR=.uv-cache uv run pytest tests/ -ra` | `120 passed, 1 warning in 37.44s` |
| `UV_CACHE_DIR=.uv-cache uv run pytest tests/obl/obl_train/conventions/h_group/ -ra` | `58 passed, 1 warning in 32.77s` |
| `UV_CACHE_DIR=.uv-cache uv run pytest tests/obl/obl_train/conventions/h_group/test_action_codec.py tests/obl/obl_train/conventions/h_group/test_transition.py -ra -m jax` | `28 passed, 14 deselected, 1 warning in 22.02s` |
- Additional targeted verification commands run:
  - malformed hint transition with corrupted score: accepted
  - malformed failed-play transition with corrupted score: accepted
  - malformed play transition with unrelated non-actor hand mutation: accepted
  - malformed registry update with contradictory `destination_zone`: accepted
- Exact commands run:

```bash
uv sync
UV_CACHE_DIR=.uv-cache uv run python -c "import jax; print('JAX:', jax.__version__)"
UV_CACHE_DIR=.uv-cache uv run pytest tests/ -q
UV_CACHE_DIR=.uv-cache uv run pytest tests/ -ra
UV_CACHE_DIR=.uv-cache uv run pytest tests/obl/obl_train/conventions/h_group/ -ra
UV_CACHE_DIR=.uv-cache uv run pytest tests/obl/obl_train/conventions/h_group/test_action_codec.py tests/obl/obl_train/conventions/h_group/test_transition.py -ra -m jax
XDG_CACHE_HOME=.cache MPLCONFIGDIR=.mplconfig UV_CACHE_DIR=.uv-cache uv run python -c "from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_two_player_step_case; from src.obl.obl_train.conventions.h_group.transition import extract_public_transition; case=make_two_player_step_case(); action=case.codec.encode_color_hint(relative_target=1, color_index=0); next_case,_=case.step(action); broken=next_case.state.replace(score=next_case.state.score+5); t=extract_public_transition(case.state, action, broken, case.codec); print('accepted', t.score_before, t.score_after, t.hint.attribute, t.hint.touched_slots)"
MPLCONFIGDIR=.mplconfig UV_CACHE_DIR=.uv-cache uv run python -c "from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_step_case; from src.obl.obl_train.conventions.h_group.transition import extract_public_transition; custom_hands=(((0,2),(1,0),(2,0),(3,0),(4,0)),((0,1),(0,2),(2,1),(0,3),(4,1))); case=make_step_case(num_players=2, hand_cards=custom_hands); action=case.codec.encode_play(0); next_case,_=case.step(action); broken=next_case.state.replace(score=next_case.state.score+7); t=extract_public_transition(case.state, action, broken, case.codec); print('accepted', t.score_before, t.score_after, t.card_move.play_successful, t.card_move.destination_zone)"
XDG_CACHE_HOME=.cache MPLCONFIGDIR=.mplconfig UV_CACHE_DIR=.uv-cache uv run python -c "import numpy as np; from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_two_player_step_case; from src.obl.obl_train.conventions.h_group.transition import extract_public_transition; case=make_two_player_step_case(); action=case.codec.encode_play(1); next_case,_=case.step(action); broken_hands=np.asarray(next_case.state.player_hands).copy(); broken_hands[1,0]=broken_hands[1,1]; broken=next_case.state.replace(player_hands=broken_hands); t=extract_public_transition(case.state, action, broken, case.codec); print('accepted', t.card_move.source_slot, t.card_move.destination_zone, t.draw.to_slot if t.draw else None)"
XDG_CACHE_HOME=.cache MPLCONFIGDIR=.mplconfig UV_CACHE_DIR=.uv-cache uv run python -c "from dataclasses import replace; from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_two_player_step_case; from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry; case=make_two_player_step_case(); registry=CardRegistry.from_initial_state(case.state); _, transition=case.step(case.codec.encode_play(1)); broken=replace(transition, card_move=replace(transition.card_move, destination_zone='discard')); updated=registry.apply_transition(broken); tracked=updated.tracked_card(1); print('accepted', tracked.zone, tracked.public_destination_index)"
```

- JAX availability result:

```text
JAX: 0.4.33
```

## Executive Verdict
Milestone 1 is incomplete. The core primitives exist, the headline test counts are real, and the work is broadly on-plan, but the transition extractor and registry are still not strict enough to be trusted as the sole semantic-update substrate promised by the plan; the config surface is under-specified and untested; and the current tests materially overstate how exhaustive the coverage really is.

## Current Implementation Claim Verification Matrix

| Claim summary | Status | Evidence | Notes |
| --- | --- | --- | --- |
| A strengthened hardening pass has already been applied | Partially supported | The current worktree contains the claimed touched files and stronger tests than a minimal Milestone 1 skeleton. | This audit did not reconstruct history. It only verified current state. |
| The result is ready for an independent audit | Not supported | This report found 3 High, 4 Medium, and 1 Low finding. | The code is auditable, but not Milestone-1-complete. |
| The hardening pass modified `transition.py`, `card_registry.py`, `fixtures/integration_cases.py`, and the three H-Group test files | Fully supported | `git status --short` showed exactly those files modified in the current worktree. | This matches the prompt’s modified-file list. |
| Major gap around real-environment validation is fixed | Fragile support | Real env is used in the H-Group suite; codec parity and transition tests do step `HanabiEnv`. | The fixtures still use illegal deck tails and direct state patching, so the proof is not as strong as claimed. |
| Fixture overbuild was reduced | Fully supported | `tests/.../fixtures/integration_cases.py` is a thin env helper, not a shadow game engine. | This claim is real. The remaining weakness is fidelity, not overbuild. |
| Transition pre/post-state validation is fixed | Partially supported | `transition.py` validates actor hand compaction, discard placement, fireworks deltas, and some resource changes. | It still accepts score-corrupted hint and failed-play states and unrelated non-actor hand mutation. |
| Multiplayer and 4-card coverage is fixed | Partially supported | There is explicit 4/5-player codec coverage and some 4-card transition/registry tests. | Coverage is still sampled, not exhaustive. Mixed-action and sequential multi-seat cases remain thin. |
| Codec invariance testing is fixed | Fragile support | `test_codec_from_state_is_invariant_to_unrelated_hand_and_deck_contents` exists. | It uses two sampled alternate states, not a broad invariance matrix. |
| Transition determinism testing is fixed | Fragile support | Determinism tests exist for play, discard, and hint. | They only compare repeated identical one-step traces. They do not cover multi-step, multi-player, last-round, or mixed-action trajectories. |
| Registry validation of transition metadata is fixed | Partially supported | The registry validates actor/source-slot and draw-slot consistency. | It still ignores contradictory `destination_zone` and does not validate full destination metadata coherence. |
| Public-surface non-leak testing is fixed | Fragile support | A non-leak regression test exists. | The test only checks top-level keys and selected nested structures. It does not prove robust hidden-information safety. |
| `extract_public_transition()` is now a validated pre/post-state layer rather than an action-shaped emitter | Partially supported | It consumes `pre_state`, `post_state`, and decoded action; it is no longer a pure action formatter. | The validation layer is incomplete enough that the claim is overstated. |
| `CardRegistry.apply_transition()` validates redundant transition metadata instead of trusting it | Partially supported | It validates `card_move.player`, `card_move.source_slot`, and `draw.to_slot`. | It still trusts other redundant fields and can accept contradictory transition metadata. |
| The fixture layer is lightweight real-env helpers instead of a shadow environment | Fully supported | `StepCase` is a thin `HanabiEnv` wrapper around `reset_from_deck_of_pairs` and `step_env`. | This is true. |
| Real-env codec parity coverage exists across 2/3/4/5 players | Fully supported | `test_codec_round_trips_every_real_environment_action_and_matches_labels` exercises `HanabiEnv` for 2, 3, 4, and 5 players. | This is the strongest part of the Milestone 1 suite. |
| Real-env transition tests exist for play, discard, color hint, rank hint, failed play, rank-5 recovery, no-draw, and far-target hint cases | Fully supported | All named tests are present in `test_transition.py`. | The issue is completeness, not existence. |
| Env-boundary determinism tests exist for play/discard/hint transitions | Fully supported | `test_extract_transition_is_deterministic_*` covers those three kinds. | Again, narrow support, but the claim of existence is true. |
| Topology invariance tests using `HanabiActionCodec.from_state()` exist | Fully supported | `test_codec_from_state_is_invariant_to_unrelated_hand_and_deck_contents` exists. | Narrow, but real. |
| Explicit public-surface non-leak regression tests exist | Fully supported | `test_public_transition_surface_does_not_expose_hidden_state_payloads` exists. | Existence is true; sufficiency is not. |
| Registry validation tests exist for malformed transition metadata | Fully supported | `test_registry_validates_card_move_source_slot_metadata` and `test_registry_validates_draw_slot_metadata` exist. | Coverage is incomplete relative to the claim of hardening. |
| Expanded registry/transition mutation coverage exists across 2p/3p/4p/5p layouts | Partially supported | Initial-state and selected action-path tests touch all supported layout sizes. | The suite does not yet justify “expanded coverage” as “exhaustive coverage.” |

## Milestone 1 Plan-Compliance Matrix

| Milestone 1 requirement from the plan | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Dynamic Hanabi action codec aligned with `env/hanabi.py` | Satisfied | `action_codec.py` mirrors `env/hanabi.py` ranges and action strings; env parity test passes for 2-5 players. | This is the most complete Milestone 1 requirement. |
| Typed public transition extraction from pre-step and post-step raw environment state | Partially satisfied | `extract_public_transition(pre_state, action_id, post_state, codec)` exists and produces typed dataclasses. | Validation holes prevent this from being production-grade. |
| Stable card registry with deal-order card ids and slot-movement tracking | Partially satisfied | `CardRegistry.from_initial_state()` and `apply_transition()` exist and preserve ids through compaction/draw. | Metadata validation and non-hand location clarity are still incomplete. |
| Minimal fixture and scenario harness for constructing public transitions and comparing registry state | Satisfied | `fixtures/integration_cases.py` provides lightweight env-backed helpers. | Fidelity is imperfect, but the harness is minimal. |
| Registry must track card ids independently of slot index from first reset | Satisfied | Initial registry ids are deal-order ids; compaction tests show survivor ids persist across slot movement. | Core design decision respected. |
| Action codec must become the only allowed path for interpreting convention-relevant actions | Partially satisfied | The new H-Group package consistently uses `HanabiActionCodec`. | The wider repo still contains old `N_ACTIONS = 21` logic, and nothing yet enforces H-Group-only use outside the package. |
| Transition extraction should be public-event oriented, not semantic | Satisfied | `PublicTransition`, `PublicHintEvent`, `PublicCardMove`, and `PublicDrawEvent` describe public facts, not H-Group semantics. | The abstraction boundary is correct. |
| Unit tests: action encoding/decoding across 2,3,4,5 players | Satisfied | `test_codec_round_trips_every_real_environment_action_and_matches_labels` covers all supported player counts. | Good. |
| Unit tests: correct hint target decoding under relative-target encoding | Partially satisfied | There are relative-target tests. | The current matrix is sampled, not full actor/target coverage. |
| Unit tests: registry updates for play, discard, clue-only, and draw transitions | Satisfied | Tests exist for play, discard, clue-only, and no-draw. | Coverage depth is still uneven. |
| Unit tests: slot-shift correctness after `delete/append` hand mutation | Satisfied | Play/discard and repeated-compaction tests cover this. | Good baseline. |
| Scenario tests: full single-turn traces tie removed slot to correct card id after draw replacement | Satisfied | `test_single_turn_trace_keeps_the_played_card_id_attached_to_the_removed_slot_not_the_replacement` exists. | Good. |
| Invariance tests: stable ids survive arbitrary legal slot movement patterns | Partially satisfied | There is a repeated-compaction invariance test. | It does not yet cover a broad enough range of legal movement patterns to justify the word “arbitrary.” |
| Invariance tests: action decode independent of unrelated hand contents | Satisfied | `test_codec_from_state_is_invariant_to_unrelated_hand_and_deck_contents` exists. | Narrow but materially on-plan. |
| Integration tests: env stepping plus transition extraction yields deterministic public records | Partially satisfied | Determinism tests exist for hint/play/discard. | Single-step only. |
| Do not yet modify training or wrapper code beyond isolated scaffolding helpers | Satisfied | The audit found new work isolated under `conventions/h_group/` and its tests. | This is on-plan. |
| Success criterion: codec passes against the real env action encoding for all supported player counts | Satisfied | Verified independently. | Fully met. |
| Success criterion: registry preserves card identity through plays, discards, draws, and reclues | Partially satisfied | Verified for plays, discards, draws, and clue-only no-op transitions. | The contract is not yet hardened strongly enough against contradictory transition metadata. |
| Success criterion: transition extraction is stable enough to be the only semantic-update input later | Not satisfied | Multiple malformed public-state corruptions are still accepted. | This is the main reason Milestone 1 remains incomplete. |

## Findings Summary

Severity counts:
- Critical: 0
- High: 3
- Medium: 4
- Low: 1

Category counts:
- Missing implementation: 1
- Incorrect implementation: 3
- Weak or missing tests: 4
- Hidden-information boundary issues: 1
- Overbuilt / off-scope design: 0
- Cleanup / maintainability issues: 1
- Exhaustiveness gaps: 4

## Detailed Findings

### M1-AUDIT-001 — Hint and failed-play transitions accept public score corruption
- Severity: High
- Category: Incorrect implementation
- Affected files: `src/obl/obl_train/conventions/h_group/transition.py`, `tests/obl/obl_train/conventions/h_group/test_transition.py`
- Related plan requirement: Typed public transition extraction from pre-step and post-step raw env state; success criterion that transition extraction is stable enough to be the only semantic update input later.
- Problem: `extract_public_transition()` validates some public deltas, but not all of them. The hint path does not assert that `score_after == score_before`. The failed-play path does not assert that score stayed unchanged. Both malformed states are currently accepted.
- Why this matters: The Milestone 1 plan explicitly positions transition extraction as the sole semantic-update substrate for later milestones. A substrate that can silently accept contradictory public counters is not strong enough for that role. Later reducers would be forced either to trust bad data or to re-validate the raw env states themselves, which defeats the milestone’s stated purpose.
- Evidence:
  - `transition.py:306-321` validates hint info-token and hand/discard/fireworks/life invariants, but not score invariants.
  - `transition.py:367-380` validates failed-play fireworks/discard/life/info invariants, but not score invariants.
  - Reproduction: the targeted hint command returned `accepted 0 5 color (0, 1, 3)`.
  - Reproduction: the targeted failed-play command returned `accepted 0 7 False discard`.
  - No negative-path tests cover either corruption path.
- Required change: Add exhaustive public-counter validation per action kind. Hint transitions should assert no score, discard-count, deck-size, or fireworks drift. Failed plays should assert score remains unchanged.
- Required tests:
  - Hint transition with mutated `score` should raise.
  - Failed-play transition with mutated `score` should raise.
  - Hint transition with mutated `remaining_deck_size` or deck depletion should raise.
  - Hint transition with unexpected discard-count change should raise.
- Acceptance criteria: Any public counter drift inconsistent with the action kind raises a `ValueError`, and the new negative-path tests pass.

### M1-AUDIT-002 — Play/discard transition validation ignores unrelated public state mutation
- Severity: High
- Category: Incorrect implementation
- Affected files: `src/obl/obl_train/conventions/h_group/transition.py`, `tests/obl/obl_train/conventions/h_group/test_transition.py`
- Related plan requirement: Compare pre-step and post-step state correctly; reject malformed or inconsistent pre/post states loudly enough.
- Problem: The play/discard extraction path validates only the acting player’s hand geometry plus selected discard/fireworks/resource deltas. It does not assert that non-acting players’ hands stayed unchanged. A malformed post-state with unrelated non-actor hand mutation is currently accepted.
- Why this matters: The transition layer is supposed to be a validated boundary between raw env state and future semantics. If unrelated public state corruption can slip through, downstream HSM code will inherit a false world-state while still believing it has passed through a strict validator.
- Evidence:
  - `transition.py:170-209` validates the actor hand only.
  - There is no corresponding `non_actor_hands_unchanged` assertion anywhere in `transition.py`.
  - Reproduction: the targeted command that duplicated another player’s hand slot returned `accepted 1 fireworks 4`.
  - Existing malformed-state tests only cover actor-hand geometry on play and target-hand mutation on hint (`test_transition.py:276-302`).
- Required change: On play/discard transitions, validate that every non-actor hand is byte-for-byte unchanged and that only the expected public zones mutated.
- Required tests:
  - Play transition with unrelated non-actor hand mutation should raise.
  - Discard transition with unrelated non-actor hand mutation should raise.
  - Play transition with extra discard-pile mutation outside the expected insertion point should raise.
  - Play transition with unexpected deck mutation beyond the drawn card slot should raise.
- Acceptance criteria: The extractor rejects any play/discard post-state in which public state changed outside the action’s expected footprint.

### M1-AUDIT-003 — Card registry still trusts contradictory destination metadata
- Severity: High
- Category: Incorrect implementation
- Affected files: `src/obl/obl_train/conventions/h_group/card_registry.py`, `tests/obl/obl_train/conventions/h_group/test_card_registry.py`
- Related plan requirement: Stable card registry with deal-order card ids and slot-movement tracking; claim that registry validation of transition metadata was hardened.
- Problem: `CardRegistry.apply_transition()` validates only a subset of redundant metadata. It ignores `transition.card_move.destination_zone`, does not require consistent `play_successful` versus zone semantics, and does not enforce that destination indices are present and coherent. This is materially weaker than the hardening claim.
- Why this matters: Stable ids are only useful if lifecycle transitions are trustworthy. A registry that silently accepts contradictory transition metadata can mis-track card lifecycle while still appearing to succeed, which is exactly the kind of latent corruption that later semantic reducers will struggle to debug.
- Evidence:
  - `card_registry.py:93-109` decides the destination zone solely from `action.kind` and `play_successful`; it never checks `destination_zone`.
  - Existing registry hardening tests only cover source-slot and draw-slot mismatches (`test_card_registry.py:186-208`).
  - Reproduction: the targeted command with `destination_zone='discard'` on a successful play returned `accepted fireworks 0`.
- Required change: Validate full coherence among `action.kind`, `card_move.destination_zone`, `card_move.play_successful`, `card_move.destination_index`, and `draw`.
- Required tests:
  - Successful play with `destination_zone='discard'` should raise.
  - Failed play with `destination_zone='fireworks'` should raise.
  - Discard action with `play_successful=True` should raise.
  - Play/discard move with `destination_index=None` should raise.
  - No-draw transition with a spurious `draw` payload should raise.
- Acceptance criteria: Any contradictory or incomplete transition metadata raises a `ValueError`, and the registry’s location updates are fully metadata-consistent.

### M1-AUDIT-004 — The Milestone 1 config surface is effectively unvalidated and untested
- Severity: Medium
- Category: Missing implementation
- Affected files: `src/obl/obl_train/conventions/h_group/config.py`
- Related plan requirement: Config correctness and completeness; minimal and correct surface for the supported matrix.
- Problem: `HanabiGameLayout` has no invariant enforcement for player-count range, hand-size correctness, positive color/rank counts, or `color_map` length. There are no direct config tests. `from_state()` also defaults to `DEFAULT_COLOR_MAP`, so label rendering can diverge from a non-default environment color map.
- Why this matters: Milestone 1 is supposed to establish the stable substrate that later milestones build on. If the layout object is under-specified now, later static-shape HSM, adapters, and diagnostics will be forced to either duplicate validation or assume fragile invariants that were never enforced.
- Evidence:
  - `config.py:12-50` contains no `__post_init__` or equivalent validation.
  - `HanabiGameLayout.from_state()` cannot recover env-specific color labels unless explicitly passed one.
  - `rg -n "HanabiGameLayout|DEFAULT_COLOR_MAP|config" tests/obl/obl_train/conventions/h_group` showed only fixture references and no config-specific tests.
- Required change: Add explicit layout validation and a clear policy on `color_map` provenance.
- Required tests:
  - Reject invalid `num_players` values.
  - Reject invalid `hand_size` for the supported 2-5 player matrix, or explicitly document why arbitrary hand sizes are allowed.
  - Reject mismatched `color_map` length.
  - Verify `from_env()` and `from_state()` parity under the supported default env.
  - Decide and test custom `color_map` behavior.
- Acceptance criteria: Invalid layouts fail fast, and config behavior is directly tested instead of only being exercised indirectly.

### M1-AUDIT-005 — The “real-environment” fixture layer still relies on impossible decks and patched public state
- Severity: Medium
- Category: Weak or missing tests
- Affected files: `tests/obl/obl_train/conventions/h_group/fixtures/integration_cases.py`
- Related plan requirement: Real-environment validation; minimal fixture and scenario harness.
- Problem: The fixture layer does step the real environment, but it does so with deck builders that can create impossible Hanabi decks and with helper flows that rewrite public tokens directly between turns. That means the suite is only partially “real-environment” in the sense that matters for future H-Group semantics.
- Why this matters: Future H-Group logic depends on public copy counts, criticality, early-game pressure, and save legality. Illegal decks and patched state make it easier for the current suite to miss bugs that only appear under legal copy distributions and organically reached token/deck states.
- Evidence:
  - `integration_cases.py:116-120` pads the deck with unlimited `filler_card=(0, 0)` copies.
  - `integration_cases.py:179-186` repeatedly rewrites info tokens in `advance_until_deck_empty()`.
  - The no-draw tests therefore prove env-boundary mechanics, but not a realistic legal-game trajectory.
- Required change: Introduce legal-deck fixture builders and reserve direct state patching for clearly labeled negative-path helpers only.
- Required tests:
  - Full legal-deck exhaustion in 4-player and 5-player layouts.
  - Last-card-draw plus no-draw follow-up on legal decks.
  - Critical/duplicate-sensitive deck constructors for future pressure tests.
- Acceptance criteria: Key integration tests use legal deck multiplicities and do not need token surgery to reach their target states.

### M1-AUDIT-006 — Coverage claims materially overstate multiplayer, clue-geometry, and sequential-mutation exhaustiveness
- Severity: Medium
- Category: Exhaustiveness gaps
- Affected files: `tests/obl/obl_train/conventions/h_group/test_action_codec.py`, `tests/obl/obl_train/conventions/h_group/test_transition.py`, `tests/obl/obl_train/conventions/h_group/test_card_registry.py`
- Related plan requirement: Exhaustive enough matrix coverage for player-count, hand-size, action-kind, and mutation behavior.
- Problem: The current suite covers the right areas, but not at the depth implied by the prompt’s claims. Relative-target decoding is sampled rather than cross-product tested. Transition coverage across 3/4/5-player tables is thin. Registry mutation coverage does not yet cover mixed play/discard/hint/no-draw sequences across all supported layouts.
- Why this matters: The H-Group docs put heavy pressure on exactly these combinations. Focus rules, chop semantics, delayed-play waiting, prompt chains, finesse position shifts, and save legality all rely on precise touched-slot geometry and stable card identity under repeated cross-seat mutation.
- Evidence:
  - `test_action_codec.py:48-79` uses only four sampled actor/relative-target tuples.
  - `test_transition.py:65-88` covers only two far-target clue cases.
  - `test_transition.py:246-272` covers no-draw only for play actions in 4- and 5-player cases.
  - `test_card_registry.py:121-182` lacks broad mixed-action multi-seat sequences, especially at 5 players.
- Required change: Expand the suite from representative sampling to coverage matrices and long-form sequential scenarios.
- Required tests:
  - Full actor x relative-target x player-count codec matrix.
  - Mixed play/discard/hint/no-draw transition sequences across 2/3/4/5-player layouts.
  - Re-clue plus subsequent compaction scenarios that stress future prompt/finesse substrate requirements.
- Acceptance criteria: The suite directly covers the combinatorial axes the milestone claims to harden, rather than sampling a few examples.

### M1-AUDIT-007 — The hidden-information boundary claim is only weakly supported by current tests
- Severity: Medium
- Category: Hidden-information boundary issues
- Affected files: `tests/obl/obl_train/conventions/h_group/test_transition.py`
- Related plan requirement: Hidden-information safety and explicit public-surface non-leak testing.
- Problem: The current non-leak test checks only top-level keys of `asdict(transition)` and selected nested hint/draw keys. It does not recurse through the full payload and does not verify observation-equivalent stability or future-proof against newly added nested dataclass fields.
- Why this matters: Milestone 1 is foundational. If hidden-information safety is going to be treated as a serious invariant later, the earliest public substrate should already have stronger regression guards than “top-level keys do not include obvious forbidden names.”
- Evidence:
  - `test_transition.py:307-334` checks `payload.keys()` rather than recursively inspecting the serialized structure.
  - The test does not inspect nested `card_move` payloads.
  - There are no observation-equivalent or schema-regression tests for public transition serialization.
- Required change: Replace shallow key checks with recursive payload inspection and explicit schema freezing for public transition objects.
- Required tests:
  - Recursive forbidden-key walk across the entire serialized payload.
  - A regression test that adding a nested hidden-state field anywhere in the transition tree fails.
  - Observation-equivalent public-output tests for hint transitions where hidden state outside the public footprint changes.
- Acceptance criteria: Hidden-information regressions fail even when they appear in nested dataclasses or future schema extensions.

### M1-AUDIT-008 — Location terminology and destination indexing remain ambiguous
- Severity: Low
- Category: Cleanup / maintainability issues
- Affected files: `src/obl/obl_train/conventions/h_group/transition.py`, `src/obl/obl_train/conventions/h_group/card_registry.py`, `src/obl/obl_train/conventions/h_group/__init__.py`
- Related plan requirement: Stable card registry with unambiguous public locations; noted cleanup area around location terminology and destination-indexing consistency.
- Problem: The current API mixes `source_slot`, `to_slot`, `destination_zone`, `destination_index`, and `public_destination_index` without a single clear location vocabulary. `destination_index` means discard order in one branch and firework rank index in another. The registry stores only the bare index.
- Why this matters: Later public-state and diagnostic layers will need a location model that is explicit enough to support reconciliation, debugging, and reducer logic without special-case interpretation at every callsite.
- Evidence:
  - `transition.py:33-41` and `card_registry.py:15-23` show the current naming split.
  - The prompt itself flagged this as the one partially addressed cleanup area.
- Required change: Normalize the vocabulary now or explicitly document the current meaning and add tests that freeze it.
- Required tests:
  - A documentation-backed location-schema test for discard versus fireworks moves.
  - A registry test that proves the chosen location representation is unambiguous.
- Acceptance criteria: Non-hand locations are consistently named and unambiguous to later milestone code.

## Exhaustiveness Audit
- What test dimensions are already covered:
  - `action_codec.py` has strong default-env parity coverage across 2, 3, 4, and 5 players.
  - `transition.py` has happy-path coverage for color hint, rank hint, play, discard, failed play, rank-5 recovery, no-draw, and three single-step determinism checks.
  - `card_registry.py` covers initialization, clue-only no-op updates, basic play/discard compaction, no-draw hand padding, and selected repeated-compaction cases.
- What dimensions are only partially covered:
  - Relative-target decoding: sampled, not exhaustive.
  - Multiplayer transition behavior: sampled by case, not by full matrix.
  - No-draw behavior: covered only for play transitions, not discard and failed-play variants.
  - Registry mutation: covered for several useful cases, but not mixed sequential trajectories across all table sizes.
  - Negative-path hardening: present, but still sparse and visibly incomplete.
  - Determinism: one-step only.
- What dimensions are not covered:
  - Dedicated config tests.
  - Recursive non-leak tests.
  - Full actor x relative-target x player-count codec matrix.
  - Score corruption on hint/failed-play.
  - Non-actor hand mutation rejection on play/discard.
  - Contradictory transition metadata rejection in the registry beyond two sampled fields.
  - Legal full-deck integration trajectories.
  - Re-clue and tempo-like clue geometry that future focus/save/prompt logic will rely on.
- Which files are best-tested:
  - `action_codec.py` is best-tested relative to its size and complexity.
  - `transition.py` has the broadest scenario coverage.
- Which files are under-tested:
  - `config.py` is severely under-tested.
  - `card_registry.py` is under-tested for negative paths and mixed long-form sequences.
  - `fixtures/integration_cases.py` is under-tested for legality/fidelity assumptions.
- Where the test suite is strong:
  - Proving default action-space parity against the real env.
  - Proving basic hand-compaction behavior through play/discard.
  - Showing that the current implementation is not still hard-coded to the old two-player `21`-action assumption.
- Where the test suite still leaves plausible edge cases untested:
  - Multi-seat, multi-step scenarios that mix hints, plays, discards, and no-draw transitions.
  - Score/token/public-counter corruption paths.
  - Contradictory transition metadata reaching the registry.
  - Re-clue geometry and focus-related touched-slot patterns.
  - Legal deck-multiplicity behavior that later save/critical logic will depend on.
- Whether “100% edge-case confidence” is justified:
  - No. The suite is meaningfully improved, but it is not close to “100% edge-case confidence.”

## Missing Test Coverage

**`config.py`**
- No tests for invalid `num_players`.
- No tests for invalid or unsupported `hand_size`.
- No tests for invalid `num_colors` / `num_ranks`.
- No tests for `color_map` length mismatches.
- No direct parity tests between `from_env()` and `from_state()`.

**`action_codec.py`**
- No full actor x relative-target x player-count decoding matrix.
- No tests that every possible hint action decodes to the expected absolute target for every actor seat.
- No tests for `from_state()` on late-game states with partially empty hands.
- No tests freezing custom-color-map behavior.
- No tests for invalid layouts supplied through `HanabiGameLayout`.

**`transition.py`**
- No negative-path tests for hint score mutation.
- No negative-path tests for failed-play score mutation.
- No negative-path tests for non-actor hand mutation on play/discard.
- No negative-path tests for extra deck mutation on hint/play/discard.
- No negative-path tests for extra discard-pile mutation outside the expected insertion point.
- No no-draw discard-path test.
- No no-draw failed-play test.
- No rank-5-at-max-info-token saturation test.
- No re-clue/tempo-style multi-touch hint geometry tests.
- No sequential multi-turn transition extraction tests.

**`card_registry.py`**
- No tests for contradictory `destination_zone`.
- No tests for contradictory `play_successful`.
- No tests for missing or malformed `destination_index`.
- No mixed sequential play/discard/hint/no-draw traces across all supported table sizes.
- No 5-player multi-seat mutation trace.
- No tests proving clue-only transitions remain safe after prior compactions.

**Cross-file / integration**
- No legal full-deck exhaustion test using correct Hanabi multiplicities.
- No legal last-card-draw plus final-round no-draw sequence.
- No integration tests that compare extracted transitions with registry updates over long sequences.
- No regression that verifies stable card ids remain aligned with touched slots after re-clues and later compactions.

**Public-boundary / non-leak**
- No recursive serialized-payload non-leak test.
- No observation-equivalent public-output regression tests.
- No schema-freeze test preventing future nested hidden-state leakage.

**Determinism / reproducibility**
- No multi-step determinism tests.
- No determinism tests across 3/4/5-player layouts.
- No last-round determinism test.
- No determinism tests on re-clue-heavy sequences.

**Malformed-input / negative-path tests**
- No tests for malformed `cur_player_idx` encodings.
- No tests for malformed non-one-hot card identities.
- No tests for impossible `num_cards_dealt` jumps larger than one outside the one draw-path check.
- No tests for registry behavior on malformed actor indices or out-of-range slots.

**Matrix coverage**
- No full matrix of `num_players x hand_size x action_kind x draw/no-draw`.
- No full matrix of `num_players x actor x relative_target x hint_attribute`.
- No full matrix of `play/discard slot x hand_size x draw/no-draw`.

**Future-pressure tests inspired by `docs/h-group/*.md`**
- No substrate tests around chop-focused multi-touch clues.
- No substrate tests around re-clues and tempo-style “no new cards” touched-slot geometry.
- No substrate tests around prompt-style repeated compaction of multiple same-rank clued cards.
- No substrate tests around finesse-position shifts after earlier cards become clued.
- No substrate tests around duplicate-copy visibility pressure that will matter for `2-save`, `critical-save`, and `save-principle`.

## Exhaustive Test Expansion Plan

### `config.py`

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `CFG-01 Reject invalid player counts` | The supported matrix is 2-5 players only. | Constructing `HanabiGameLayout(num_players=1/6, ...)` fails fast. | Unit | No | P1 |
| `CFG-02 Reject inconsistent standard hand sizes` | Later milestones will assume the 5-card/4-card split. | If arbitrary hand sizes are not intentionally supported, invalid `(num_players, hand_size)` pairs are rejected. | Unit | No | P1 |
| `CFG-03 Reject impossible color-map lengths` | `render()` depends on color labels. | `color_map` shorter or longer than `num_colors` raises. | Unit | No | P1 |
| `CFG-04 Freeze `from_env` / `from_state` parity` | Prevent silent topology drift. | For default envs, `from_env(env)` and `from_state(state)` produce the same layout. | Unit | Yes | P1 |
| `CFG-05 Decide custom color-map policy` | Current behavior is implicit. | Either custom color maps round-trip through supported constructors, or unsupported use is rejected/documented. | Unit | Maybe | P2 |

### `action_codec.py`

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `CODEC-01 Full actor-relative-target matrix` | Sampled target tests are not enough. | Every hint action decodes to the correct absolute target for every actor in 2/3/4/5-player games. | Unit | No | P1 |
| `CODEC-02 Color and rank hint cross-product parity` | Prevent one attribute family from drifting. | All color-hint and rank-hint IDs encode/decode identically to env action strings across the full matrix. | Integration | Yes | P1 |
| `CODEC-03 Noop parity across layouts` | The noop boundary matters in env stepping helpers. | `encode_noop`, `decode`, `render`, and env labels match in all supported layouts. | Unit | Yes | P2 |
| `CODEC-04 Late-game topology parity` | Future code may call `from_state()` on partially empty hands. | `from_state()` action decoding/rendering remains topology-only even when some hand slots are empty. | Invariance | Yes | P1 |
| `CODEC-05 Invalid layout propagation` | Config bugs should not surface as silent codec bugs. | Codec construction fails cleanly when given invalid layouts. | Negative-path | No | P1 |
| `CODEC-06 Custom color-map label behavior` | Current policy is implicit. | If custom color maps are allowed, `render()` and `action_encoding()` honor them consistently. | Unit | Maybe | P2 |

### `transition.py`

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `TRANS-01 Hint score mutation rejection` | Concrete current bug. | A hint post-state with changed score raises. | Negative-path | Yes | P0 |
| `TRANS-02 Failed-play score mutation rejection` | Concrete current bug. | A failed-play post-state with changed score raises. | Negative-path | Yes | P0 |
| `TRANS-03 Non-actor hand mutation rejection on play` | Concrete current bug. | A play post-state that mutates another player’s hand raises. | Negative-path | Yes | P0 |
| `TRANS-04 Non-actor hand mutation rejection on discard` | Same class of integrity gap. | A discard post-state that mutates another player’s hand raises. | Negative-path | Yes | P0 |
| `TRANS-05 Hint deck drift rejection` | Public deck state must stay coherent. | A hint post-state with changed deck size or `remaining_deck_size` raises. | Negative-path | Yes | P1 |
| `TRANS-06 Extra discard mutation rejection` | Public discard pile must change in only one expected place. | Play/discard post-states with extra discard-pile edits raise. | Negative-path | Yes | P1 |
| `TRANS-07 No-draw discard path` | Current no-draw coverage is play-only. | Discard after deck exhaustion yields `draw is None`, correct compaction, and correct token delta. | Scenario | Yes | P1 |
| `TRANS-08 No-draw failed-play path` | Same gap for failed plays. | Failed play after deck exhaustion yields `draw is None`, discard placement, and life loss with no deck change. | Scenario | Yes | P1 |
| `TRANS-09 Rank-5 saturation path` | Current test only covers `7 -> 8`, not `8 -> 8`. | Completing a rank-5 firework when clue tokens are already full does not change info tokens. | Scenario | Yes | P1 |
| `TRANS-10 Re-clue multi-touch geometry` | Future focus logic depends on this substrate. | Re-clues touching a mix of new and previously clued cards report the correct touched slots without mutating any non-public footprint. | Scenario | Yes | P1 |
| `TRANS-11 Multi-step deterministic trace` | One-step determinism is too weak. | Repeating the same 3-5 step action sequence on identical env setups yields identical transition tuples step-for-step. | Determinism | Yes | P1 |
| `TRANS-12 Legal-deck final-round trace` | Future early-game/save logic will depend on legal deck counts. | A fully legal deck reaches last-card draw and final no-draw turns with consistent public transitions. | Integration | Yes | P1 |

### `card_registry.py`

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `REG-01 Reject contradictory destination zone` | Concrete current bug. | A successful play claiming `destination_zone='discard'` raises. | Negative-path | No | P0 |
| `REG-02 Reject contradictory play_successful flag` | Registry should not infer lifecycle from one inconsistent bit. | A play transition with impossible `play_successful`/zone combinations raises. | Negative-path | No | P0 |
| `REG-03 Reject missing destination index` | Later reducers need coherent public locations. | Play/discard transitions with `destination_index=None` raise. | Negative-path | No | P1 |
| `REG-04 Mixed play-discard-hint sequence` | Survivor-id stability must hold across different action kinds. | A long sequence mixing hint, play, discard, and no-draw preserves surviving ids and correct lifecycle states. | Scenario | Yes | P1 |
| `REG-05 Five-player multi-seat sequence` | Current multi-seat coverage is thin. | In a 5-player, 4-card game, consecutive different-seat actions preserve ids and hand-slot mapping. | Scenario | Yes | P1 |
| `REG-06 Re-clue after compaction` | Later prompt/finesse logic will depend on this. | After compaction, a clue-only transition does not disturb remapped card ids or slot ownership. | Scenario | Yes | P1 |
| `REG-07 Failed-play no-draw lifecycle` | Edge case still untested. | After a failed play with empty deck, the removed id goes to discard and no new id is allocated. | Scenario | Yes | P1 |
| `REG-08 Destination schema freeze` | Prevent future ambiguity creep. | The registry’s stored non-hand location representation matches the chosen destination semantics exactly. | Unit | No | P2 |

### Cross-file / integration

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `INT-01 Transition-registry lockstep trace` | These modules are meant to compose. | Over a multi-step trace, each extracted transition yields a registry state that matches the actual post-step slot geometry exactly. | Integration | Yes | P1 |
| `INT-02 Legal full-deck exhaustion` | Current no-draw proof uses impossible decks. | A legal 50-card Hanabi deck can be stepped to deck exhaustion and final round with consistent transition and registry state. | Integration | Yes | P1 |
| `INT-03 2-player long compaction trace` | Prompt-like left-to-right action pressure is strongest here. | Multiple consecutive same-seat actions preserve id stability and public transitions. | Integration | Yes | P1 |
| `INT-04 4-player mixed-seat trace` | 4-card hands change compaction shape. | Cross-seat mixed actions in 4-player games preserve draw slot `3`, touched-slot geometry, and stable ids. | Integration | Yes | P1 |
| `INT-05 5-player far-target clue trace` | Future multiplayer clue interpretation needs this. | Repeated far-target hints from different actors decode to consistent targets and registry no-op behavior. | Integration | Yes | P1 |
| `INT-06 Re-clue then discard` | Future tempo/save logic needs re-clue stability through later compaction. | A card that was touched multiple times and later discarded keeps the same stable id through to discard. | Scenario | Yes | P1 |
| `INT-07 Re-clue then prompt-like chain` | H-Group prompt pressure should not break the substrate. | Multiple same-rank clued cards compact correctly across repeated plays while stable ids remain tied to the right physical cards. | Scenario | Yes | P2 |
| `INT-08 Finesse-position shift substrate trace` | Finesse docs explicitly stress moving unclued-leftmost position. | After earlier cards become clued and the finesse position shifts, subsequent transitions and registry updates still align. | Scenario | Yes | P2 |

### Public-boundary / non-leak

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `BOUND-01 Recursive forbidden-key walk` | Current test is shallow. | No forbidden hidden-state keys appear anywhere in the recursively serialized transition payload. | Boundary | No | P1 |
| `BOUND-02 Schema freeze for transition dataclasses` | Future refactors may add fields casually. | The public transition schema remains limited to explicitly approved public fields. | Regression | No | P1 |
| `BOUND-03 Observation-equivalent hint states` | Public transitions must not depend on irrelevant hidden state. | Changing hidden state outside the public hint footprint does not change the extracted public hint record. | Invariance | Yes | P1 |
| `BOUND-04 Registry no-hidden-state coupling` | Stable ids should be physical, not semantic. | Registry updates do not depend on hidden card identities beyond publicly revealed move outcomes. | Invariance | Maybe | P2 |

### Determinism / reproducibility

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `DET-01 Multi-step play trace determinism` | One-step equality is weak. | Repeating an identical multi-step play-heavy trace yields identical transitions and registry states. | Determinism | Yes | P1 |
| `DET-02 Mixed-action trace determinism` | Hint/play/discard interactions matter. | Repeating the same mixed trace yields identical public transitions and id evolution. | Determinism | Yes | P1 |
| `DET-03 Final-round determinism` | Last-round logic is a common edge case. | Last-card draw plus no-draw remainder is reproducible. | Determinism | Yes | P1 |
| `DET-04 5-player determinism` | The largest topology is least covered. | Identical 5-player traces produce identical public outputs. | Determinism | Yes | P1 |

### Malformed-input / negative-path

| Test idea title | Why it matters | Exact behavior it should prove | Type | Real env | Priority |
| --- | --- | --- | --- | --- | --- |
| `NEG-01 Multi-hot current-player rejection` | Current player must be well-defined. | A malformed `cur_player_idx` with multiple active players fails loudly. | Negative-path | No | P1 |
| `NEG-02 Empty current-player rejection` | Same issue in the opposite direction. | A malformed `cur_player_idx` with no active player fails loudly. | Negative-path | No | P1 |
| `NEG-03 Non-one-hot removed card rejection` | Current extraction assumes legal one-hot cards. | A removed actor card with invalid encoding raises, rather than silently choosing an argmax. | Negative-path | No | P2 |
| `NEG-04 Impossible draw-count jump rejection` | Deck bookkeeping is core Milestone 1 state. | Any `num_cards_dealt` jump larger than one raises for card-removal actions. | Negative-path | No | P1 |

## Overbuild / Off-Scope Items
- No material Milestone 2+ architectural drift is present in the implementation itself. The current package is still small and Milestone-1-scoped.
- The one area trending toward unnecessary complexity is the fixture layer. It is still acceptable today, but it should not grow into a semantic test DSL built on illegal decks and patched token state.
- The location model should also not become more elaborate inside `card_registry.py` before Milestone 2 introduces the public-state layer. The right move is to normalize and document the vocabulary, not to pre-emptively build a larger state model here.

## Prompt 9 Implementation Checklist

### P0 — Must fix before Milestone 1 can be considered complete
- Tighten `extract_public_transition()` so hint and failed-play paths validate every public counter they emit, including score.
- Tighten `extract_public_transition()` so play/discard paths reject unrelated non-actor hand mutation and other public-footprint corruption.
- Tighten `CardRegistry.apply_transition()` so contradictory `destination_zone` / `play_successful` / `destination_index` combinations are rejected.
- Add focused negative-path tests for all three concrete acceptance holes above.

### P1 — Strongly recommended fixes
- Add direct `config.py` validation and dedicated config tests.
- Replace illegal-deck padding and token-surgery fixtures for core integration paths with legal-deck builders and organic trajectories.
- Expand codec relative-target coverage to the full actor/target/player-count matrix.
- Expand transition and registry coverage to mixed multi-step traces across 2/3/4/5-player layouts.
- Add recursive non-leak regression tests and schema-freeze checks for public transition payloads.
- Add no-draw discard and no-draw failed-play scenarios.
- Add rank-5 saturation tests at full clue-token capacity.

### P2 — Nice-to-have cleanup
- Normalize location terminology and explicitly document the meaning of every destination field.
- Add late-game `from_state()` codec tests on partially empty hands.
- Add prompt/finesse-pressure substrate tests that stress repeated compaction and shifting leftmost-unclued positions.

## Final Recommendation
First run a fix prompt for Milestone 1. Do not proceed to Milestone 2 yet. The implementation is much stronger than a naive first pass, but the transition and registry layers still have enough hardening and exhaustiveness gaps that Milestone 2 would be built on a substrate that is not yet trustworthy enough.

## Audit Confidence And Residual Uncertainty
- High confidence:
  - The current headline test counts are real.
  - The action codec is broadly correct for the supported default env matrix.
  - The transition and registry validation gaps documented in Findings 001-003 are real and reproducible.
  - The config surface is under-tested.
- Medium confidence:
  - The exact best shape of the long-form future-pressure tests, because Milestone 2 public-state and HSM types are not implemented yet.
  - The precise boundary between “should be fixed now” versus “can wait until public-state types exist” for the location vocabulary cleanup.
- Residual uncertainty:
  - This audit evaluated the current working tree, which is already dirty outside this report file. I did not modify those source/test files, but I also did not reconstruct or verify their commit history.
  - I did not exhaustively brute-force every malformed-state combination. I tested targeted representative failures that were sufficient to prove the validation claims are overstated.
- Unverified assumptions:
  - I assumed standard H-Group Milestone 1 is only required to support the repository’s default 5-color, 5-rank Hanabi environment, not arbitrary color/rank variants.
  - I assumed the plan’s “only semantic update input” language means the transition layer is expected to reject inconsistent public pre/post states rather than merely format clean env outputs.
