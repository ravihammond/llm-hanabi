"""Cross-authority normalization tests through repository-owned adapters."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from types import SimpleNamespace

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    FullDiagnosticMode,
    GroundedRepair,
    SelectedActionMode,
)


def _standard_deck() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


def _bomb_deck() -> list[tuple[int, int]]:
    """Put unplayable high ranks in every initial slot."""

    return sorted(_standard_deck(), key=lambda card: card[1], reverse=True)


def _explicit_color_translation_deck() -> list[tuple[int, int]]:
    deck = _standard_deck()
    color_three = deck.index((3, 0))
    deck[5], deck[color_three] = deck[color_three], deck[5]
    return deck


def test_authority_adapter_preserves_complete_mode_specific_outcomes() -> None:
    """Authority adapters do not collapse full diagnostics to aggregate results."""

    full_outcome = object()
    selected_outcome = object()

    class OutcomeSpy:
        def __init__(self) -> None:
            self.calls = []

        def evaluate_hsm(
            self,
            archive,
            request,
            *,
            output_mode,
            selected_action_id,
        ):
            self.calls.append((archive, request, output_mode, selected_action_id))
            if isinstance(output_mode, FullDiagnosticMode):
                return full_outcome
            return selected_outcome

    implementation = OutcomeSpy()
    adapter = h_group.JAXMARLHSMAdapter(implementation)
    archive = SimpleNamespace(
        num_players=jnp.asarray(2, dtype=jnp.int8),
        hand_size=jnp.asarray(5, dtype=jnp.int8),
    )
    history = h_group.NormalizedHSMHistory(
        archive=archive,
        provenance=h_group.ArchiveProvenance(
            authority="jaxmarl",
            source_id="lane",
        ),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)
    profile = semantic_profile_from_config({})

    actual_full = adapter.evaluate_full_diagnostic(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=profile,
    )
    actual_selected = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=profile,
        selected_action_id=5,
    )

    assert actual_full is full_outcome
    assert actual_selected is selected_outcome
    assert isinstance(implementation.calls[0][2], FullDiagnosticMode)
    assert implementation.calls[0][3] is None
    assert isinstance(implementation.calls[1][2], SelectedActionMode)
    assert int(implementation.calls[1][3]) == 5


def test_jaxmarl_and_live_actions_produce_identical_hsm_histories() -> None:
    """Equivalent authority actions expose one physical and semantic history."""

    deck = _explicit_color_translation_deck()
    jaxmarl = h_group.JAXMARLHSMAdapter()
    live = h_group.HanabiLiveHSMAdapter()
    jax_history = jaxmarl.initialize_history(
        generation_id=17,
        deck_order=deck,
        num_players=2,
        source_id="jax-lane-0",
    )
    live_history = live.initialize_history(
        generation_id=17,
        deck_order=deck,
        num_players=2,
        source_id="live-game-9",
    )

    # JAXMARL color clue 3 to the next player is action 13. Hanabi.live uses
    # absolute seats and a distinct suit enum, so it must translate explicitly.
    jax_history = jaxmarl.record_action(jax_history, action_id=13)
    live_history = live.consume_public_event(
        live_history,
        {
            "type": "action_applied",
            "turn_index": 0,
            "action": {"type": 2, "target": 1, "value": 4},
        },
    )
    # JAXMARL play slot zero is action 5; Hanabi.live names the physical card
    # by its Deck Order, which is also the generation-local Stable Card ID.
    jax_history = jaxmarl.record_action(jax_history, action_id=5)
    live_history = live.consume_public_event(
        live_history,
        {
            "type": "action_applied",
            "turn_index": 1,
            "action": {"type": 0, "target": 5, "value": 0},
        },
    )

    h_group.assert_hsm_archives_equal(jax_history.archive, live_history.archive)
    assert jax_history.provenance.authority == "jaxmarl"
    assert live_history.provenance.authority == "hanabi_live"

    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[jnp.asarray([0, 5, 10])].set(True)
    )
    profile = semantic_profile_from_config({})
    jax_result = jaxmarl.evaluate(
        jax_history,
        target_boundary=2,
        evidence_boundary=2,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=profile,
    )
    live_result = live.evaluate(
        live_history,
        target_boundary=2,
        evidence_boundary=2,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=profile,
    )
    live_outcome = live.evaluate_full_diagnostic(
        live_history,
        target_boundary=2,
        evidence_boundary=2,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=profile,
    )
    h_group.assert_hsm_results_equal(jax_result, live_result)
    assert bool(live_outcome.success_valid)
    assert int(live_outcome.success.diagnoses.count) == 1
    h_group.assert_hsm_results_equal(live_result, live_outcome.success.result)
    selected_outcome = live.evaluate_selected_action(
        live_history,
        target_boundary=2,
        evidence_boundary=2,
        perspective_player=0,
        legal_action_mask=legal,
        selected_action_id=5,
        semantic_profile=profile,
    )
    assert bool(selected_outcome.success_valid)
    assert not bool(selected_outcome.failure_valid)
    assert int(selected_outcome.success.selected_action_id) == 5
    assert bool(selected_outcome.success.final_follow) == bool(
        live_result.action_classification.final_follow_mask[5]
    )
    assert bool(selected_outcome.success.final_violation) == bool(
        live_result.action_classification.final_violation_mask[5]
    )


def test_jaxmarl_action_normalization_composes_with_jit() -> None:
    """The archive-only adapter path is usable by compiled training loops."""

    adapter = h_group.JAXMARLHSMAdapter()
    history = adapter.initialize_history(
        generation_id=31,
        deck_order=_explicit_color_translation_deck(),
        num_players=2,
        source_id="lane",
    )

    archive = jax.jit(adapter.record_action_archive)(
        history.archive,
        jnp.asarray(13, dtype=jnp.int32),
    )

    assert int(archive.transition_count) == 1
    assert int(archive.transition_action_kind[0]) == 2
    assert int(archive.transition_target_player[0]) == 1
    assert int(archive.transition_clue_value[0]) == 3


def test_jaxmarl_compiled_padding_never_becomes_a_transition() -> None:
    """A padded action-axis entry cannot advance a compiled archive."""

    adapter = h_group.JAXMARLHSMAdapter()
    history = adapter.initialize_history(
        generation_id=32,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="lane",
    )
    action_count = h_group.canonical_action_count(num_players=2, hand_size=5)
    padded_action_id = action_count + 6

    archive = jax.jit(adapter.record_action_archive)(
        history.archive,
        jnp.asarray(padded_action_id, dtype=jnp.int32),
    )

    assert int(archive.transition_count) == 0


@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
def test_legal_actions_share_canonical_geometry_for_every_topology(
    num_players: int,
) -> None:
    """Authority legal actions map explicitly onto one fixed canonical axis."""

    hand_size = 5 if num_players <= 3 else 4
    action_count = h_group.canonical_action_count(num_players, hand_size)
    jaxmarl = h_group.JAXMARLHSMAdapter()
    live = h_group.HanabiLiveHSMAdapter()
    jax_history = jaxmarl.initialize_history(
        generation_id=1,
        deck_order=_standard_deck(),
        num_players=num_players,
        source_id="lane",
    )
    live_history = live.initialize_history(
        generation_id=2,
        deck_order=_standard_deck(),
        num_players=num_players,
        source_id="game",
    )

    far_target = num_players - 1
    color_action = 2 * hand_size + (num_players - 2) * 5 + 3
    rank_action = 2 * hand_size + (num_players - 1) * 5 + 1
    authority_mask = (
        jnp.zeros((action_count,), dtype=jnp.bool_)
        .at[jnp.asarray([hand_size + hand_size - 1, color_action, rank_action])]
        .set(True)
    )
    live_actions = [
        {"type": 0, "target": hand_size - 1, "value": 0},
        # JAXMARL color 3 is Hanabi.live suit 4.
        {"type": 2, "target": far_target, "value": 4},
        {"type": 3, "target": 1, "value": 2},
    ]

    jax_projection = jaxmarl.project_legal_actions(jax_history, authority_mask)
    live_projection = live.project_legal_actions(live_history, live_actions)

    assert jax_projection.shape == (MAX_ACTIONS,)
    assert jnp.array_equal(jax_projection, live_projection)
    assert not bool(jax_projection[action_count - 1])
    assert not bool(jnp.any(jax_projection[action_count:]))


def test_live_non_actions_never_become_transitions_or_shared_terminal_state() -> None:
    """Only complete action_applied events can advance a Replay Boundary."""

    adapter = h_group.HanabiLiveHSMAdapter()
    history = adapter.initialize_history(
        generation_id=3,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="game",
    )
    for event in (
        {"type": "action_attempted", "action": {"type": 0}},
        {"type": "action_rejected"},
        {"type": "turn_started"},
        {"type": "noop"},
        {"type": "padding"},
    ):
        history = adapter.consume_public_event(history, event)

    assert int(history.archive.transition_count) == 0
    assert not bool(history.archive.terminal[0])
    with pytest.raises(ValueError, match="incomplete"):
        adapter.consume_public_event(
            history,
            {"type": "action_applied", "turn_index": 0},
        )
    with pytest.raises(ValueError, match="mismatches"):
        adapter.consume_public_event(
            history,
            {
                "type": "action_applied",
                "turn_index": 7,
                "action": {"type": 0, "target": 0, "value": 0},
            },
        )
    history = adapter.consume_public_event(
        history,
        {"type": "game_finished", "terminal_reason": "terminated_by_vote"},
    )
    assert history.provenance.terminal_reason == "terminated_by_vote"
    assert not bool(history.archive.terminal[0])


def test_live_authority_ending_rejects_later_accepted_actions() -> None:
    """An ended live generation cannot be mutated by stale accepted traffic."""

    adapter = h_group.HanabiLiveHSMAdapter()
    history = adapter.initialize_history(
        generation_id=4,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="game",
    )
    history = adapter.consume_public_event(
        history,
        {"type": "game_finished", "terminal_reason": "terminated_by_vote"},
    )

    with pytest.raises(ValueError, match="already ended"):
        adapter.consume_public_event(
            history,
            {
                "type": "action_applied",
                "turn_index": 0,
                "action": {"type": 0, "target": 0, "value": 0},
            },
        )


@pytest.mark.parametrize(
    "adapter",
    (h_group.JAXMARLHSMAdapter(), h_group.HanabiLiveHSMAdapter()),
)
def test_authority_adapters_admit_only_validated_physical_repairs(adapter) -> None:
    """Both repository authority boundaries submit the same grounded restriction."""

    history = adapter.initialize_history(
        generation_id=6,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="authority",
    )
    identity = int(history.archive.card_identity[5])
    repair = GroundedRepair(
        generation_id=jnp.asarray(6, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(5, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1 << identity, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    repaired = adapter.admit_grounded_repair(history, repair)

    assert bool(repaired.archive.grounded_repair_valid[0, 5])
    with pytest.raises(ValueError, match="inconsistent empty domain"):
        adapter.admit_grounded_repair(
            history,
            repair.replace(
                allowed_identity_mask=jnp.asarray(
                    1 << ((identity + 1) % 25), dtype=jnp.uint32
                )
            ),
        )


def test_jaxmarl_auto_reset_retains_terminal_action_before_replacement() -> None:
    """Auto-reset cannot erase the pre-reset terminal transition or consequences."""

    adapter = h_group.JAXMARLHSMAdapter()
    history = adapter.initialize_history(
        generation_id=8,
        deck_order=_bomb_deck(),
        num_players=2,
        source_id="lane",
    )
    history = adapter.record_action(history, action_id=5)
    history = adapter.record_action(history, action_id=5)

    step = adapter.record_step(
        history,
        action_id=5,
        auto_reset_generation_id=9,
        auto_reset_deck_order=_standard_deck(),
    )

    assert step.did_reset
    assert step.completed_history is not None
    assert int(step.completed_history.archive.transition_count) == 3
    assert bool(step.completed_history.archive.terminal[3])
    assert int(step.completed_history.archive.life_tokens[3]) == 0
    assert int(step.active_history.archive.generation_id) == 9
    assert int(step.active_history.archive.transition_count) == 0


def test_willflame_comparison_uses_only_a_synthetic_chronological_contract() -> None:
    """The deferred partner seam translates and invokes a stub without runtime code."""

    scenario = h_group.translate_willflame_comparison_scenario(
        {
            "schema_version": 1,
            "scenario_id": "synthetic-color-clue",
            "generation_id": 23,
            "num_players": 2,
            "deck_order": _standard_deck(),
            "canonical_action_ids": [10],
            "target_boundary": 1,
            "evidence_boundary": 1,
            "perspective_player": 1,
            "legal_action_ids": [0, 5, 10],
            "enable_mcvp": False,
        }
    )
    received: list[dict] = []

    def synthetic_partner(request: dict) -> dict:
        received.append(request)
        return {
            "schema_version": 1,
            "scenario_id": "synthetic-color-clue",
            "follow_action_ids": [10],
            "violation_action_ids": [],
        }

    record = h_group.run_willflame_comparison(
        h_group.ArchiveReplaySpine(),
        scenario,
        synthetic_partner,
    )

    assert received == [
        {
            "schema_version": 1,
            "scenario_id": "synthetic-color-clue",
            "num_players": 2,
            "hand_size": 5,
            "target_boundary": 1,
            "evidence_boundary": 1,
            "perspective_player": 1,
            "transitions": [
                {
                    "action_kind": 2,
                    "card_id": -1,
                    "target_player": 1,
                    "clue_value": 0,
                    "clue_is_color": True,
                }
            ],
            "legal_action_ids": [0, 5, 10],
        }
    ]
    assert bool(record.partner_follow_mask[10])
    assert not bool(jnp.any(record.partner_violation_mask))
    assert int(record.hsm_result.target_boundary) == 1
