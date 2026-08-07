"""First boundary-zero behavior through both retained H-Group workflows."""

from __future__ import annotations

import re
import subprocess

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import MAX_ACTIONS


def _standard_deck() -> list[tuple[int, int]]:
    """Return a complete standard Deck Order for Boundary 0."""

    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


@pytest.mark.jax
def test_boundary_zero_blind_play_violates_in_selected_action_training() -> None:
    """Classify an authority-legal blind play as a training violation."""

    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=195,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="shared-core-tracer",
    )
    legal = jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 20

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_boundary_zero_grounded_selected_card_remains_physically_feasible() -> None:
    """Preserve the selected card's copy while solving its grounded identity."""

    deck = _standard_deck()
    rank_five_index = deck.index((0, 4))
    deck[0], deck[rank_five_index] = deck[rank_five_index], deck[0]
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )
    history = adapter.initialize_history(
        generation_id=195,
        deck_order=deck,
        num_players=2,
        source_id="shared-core-grounded-tracer",
    )
    history = adapter.admit_grounded_repair(
        history,
        h_group.GroundedRepair(
            generation_id=jnp.asarray(195, dtype=jnp.uint32),
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=jnp.asarray(0, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(1 << 4, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
        selected_action_id=5,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.success.final_follow)
    assert bool(outcome.success.final_violation)


@pytest.mark.jax
def test_compaction_chronology_does_not_expose_current_actors_hidden_truth() -> None:
    """Stable IDs survive a draw and hidden self truth cannot change meaning."""

    left_deck = _standard_deck()
    right_deck = left_deck.copy()
    right_deck[0], right_deck[3] = right_deck[3], right_deck[0]
    adapter = h_group.JAXMARLHSMAdapter(
        h_group.ArchiveReplaySpine(selected_action_num_players=2)
    )

    def classify(deck: list[tuple[int, int]]) -> tuple[bool, bool]:
        history = adapter.initialize_history(
            generation_id=196,
            deck_order=deck,
            num_players=2,
            source_id="boundary-plan-chronology-privacy",
            first_player=1,
        )
        history = adapter.record_action(history, action_id=5)
        assert history.archive.hand_card_ids[1, 1].tolist() == [6, 7, 8, 9, 10]
        legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)
        outcome = adapter.evaluate_selected_action(
            history,
            target_boundary=1,
            evidence_boundary=1,
            perspective_player=0,
            legal_action_mask=legal,
            semantic_profile=semantic_profile_from_config({}),
            selected_action_id=5,
        )
        assert bool(outcome.success_valid)
        return (
            bool(outcome.success.final_follow),
            bool(outcome.success.final_violation),
        )

    assert classify(left_deck) == (False, True)
    assert classify(right_deck) == (False, True)


@pytest.mark.jax
def test_compaction_chronology_blind_play_violates_in_installed_profiler() -> None:
    """Report the same post-compaction classification from the profiler."""

    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--seed",
            "0",
            "--turn",
            "1",
            "--preset-actions",
            "5",
            "--num-players",
            "2",
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode == 0, completed.stderr
    assert re.search(r"^Play card 0 \(5\).*VIOLATES$", completed.stdout, re.MULTILINE)
