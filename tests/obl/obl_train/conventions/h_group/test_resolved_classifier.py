"""Regression tests for the resolved convention classifier.

This slice covers the combined action diagnostics used by the constrained-RL
work: compatible actions, violating actions, followed / not_followed, and the
discard priority rules. The tests stay at the pre-action state surface and use
real environment legal-action masks.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import jax.numpy as jnp

from src.obl.obl_train.conventions.h_group.resolved import ResolvedConventionClassifier
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    current_player,
    make_step_case,
)


def _legal_moves(case) -> np.ndarray:
    """Return the current actor's legal actions as a NumPy boolean mask."""

    actor = current_player(case.state)
    return np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[actor]])


def _classifier() -> ResolvedConventionClassifier:
    """Return the default resolved classifier used by the v1 slice."""

    return ResolvedConventionClassifier()


def test_compatible_play_clue_is_followed() -> None:
    """A main-compatible clue should be classified as followed, not violated."""

    case = make_step_case(
        num_players=2,
        hand_cards=(
            ((0, 4), (1, 4), (2, 4), (3, 4), (4, 4)),
            ((1, 1), (0, 1), (3, 1), (2, 1), (4, 1)),
        ),
    )
    fireworks = jnp.array((5, 3, 2, 2, 1), dtype=jnp.int32)
    state = replace(case.state, fireworks=fireworks)
    action_id = case.codec.encode_color_hint(relative_target=1, color_index=4)
    legal_moves = np.asarray(case.env.get_legal_moves(state)[case.env.agents[current_player(state)]])

    classification = _classifier().classify(state, legal_moves, chosen_action=action_id)

    assert bool(classification.compatible_actions[action_id]) is True
    assert bool(classification.violating_actions[action_id]) is False
    assert classification.followed is True
    assert classification.not_followed is False
    assert classification.explicit_violation is False
    assert classification.convention_available is True
    assert classification.opportunity is True


def test_legal_non_convention_action_becomes_not_followed_when_a_convention_exists() -> None:
    """A legal play/discard action should be marked not_followed when a clue exists."""

    case = make_step_case(
        num_players=2,
        hand_cards=(
            ((0, 4), (1, 4), (2, 4), (3, 4), (4, 4)),
            ((1, 1), (0, 1), (3, 1), (2, 1), (4, 1)),
        ),
    )
    fireworks = jnp.array((5, 3, 2, 2, 1), dtype=jnp.int32)
    state = replace(case.state, fireworks=fireworks)
    legal_moves = np.asarray(case.env.get_legal_moves(state)[case.env.agents[current_player(state)]])
    chosen_action = case.codec.encode_play(0)

    classification = _classifier().classify(state, legal_moves, chosen_action=chosen_action)

    assert classification.convention_available is True
    assert classification.followed is False
    assert classification.not_followed is True
    assert classification.explicit_violation is False


def test_gtp_bad_play_clue_is_an_explicit_violation() -> None:
    """A clue that touches trash should be vetoed even if it is otherwise playable."""

    case = make_step_case(
        num_players=2,
        hand_cards=(
            ((1, 0), (1, 1), (2, 2), (3, 3), (4, 4)),
            ((0, 0), (0, 1), (1, 2), (2, 3), (3, 4)),
        ),
    )
    fireworks = jnp.array((1, 0, 0, 0, 0), dtype=jnp.int32)
    state = replace(case.state, fireworks=fireworks)
    legal_moves = np.asarray(case.env.get_legal_moves(state)[case.env.agents[current_player(state)]])
    action_id = case.codec.encode_color_hint(relative_target=1, color_index=0)

    classification = _classifier().classify(state, legal_moves, chosen_action=action_id)

    assert bool(classification.compatible_actions[action_id]) is False
    assert bool(classification.violating_actions[action_id]) is True
    assert classification.followed is False
    assert classification.not_followed is False
    assert classification.explicit_violation is True
    assert classification.convention_available is True
    assert classification.explicit_violation_available is True
    assert classification.opportunity is True


def test_known_trash_discard_takes_priority_over_chop_discard() -> None:
    """If a known-trash discard exists, other legal discards are explicit violations."""

    case = make_step_case(
        num_players=2,
        hand_cards=(
            ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4)),
            ((1, 0), (2, 1), (3, 2), (4, 3), (0, 4)),
        ),
    )
    card_knowledge = np.asarray(case.state.card_knowledge).copy()
    card_knowledge[0, 0] = 0
    card_knowledge[0, 0, 0] = 1

    colors_revealed = np.asarray(case.state.colors_revealed).copy()
    colors_revealed[0, 0, 0] = 1

    fireworks = jnp.array((1, 0, 0, 0, 0), dtype=jnp.int32)

    info_tokens = jnp.array((1, 1, 1, 1, 1, 1, 1, 0), dtype=jnp.int32)

    state = replace(
        case.state,
        card_knowledge=jnp.asarray(card_knowledge),
        colors_revealed=jnp.asarray(colors_revealed),
        fireworks=fireworks,
        info_tokens=info_tokens,
    )
    legal_moves = np.asarray(case.env.get_legal_moves(state)[case.env.agents[current_player(state)]])
    known_trash_action = case.codec.encode_discard(0)
    chop_action = case.codec.encode_discard(1)

    classification = _classifier().classify(state, legal_moves, chosen_action=chop_action)

    assert bool(classification.compatible_actions[known_trash_action]) is True
    assert bool(classification.compatible_actions[chop_action]) is False
    assert bool(classification.violating_actions[chop_action]) is True
    assert classification.followed is False
    assert classification.not_followed is False
    assert classification.explicit_violation is True
    assert classification.convention_available is True
    assert classification.explicit_violation_available is True


def test_disabled_families_leave_clue_and_discard_actions_neutral() -> None:
    """Turning off the clue and chop families should suppress all diagnostics."""

    case = make_step_case(
        num_players=2,
        hand_cards=(
            ((0, 4), (1, 4), (2, 4), (3, 4), (4, 4)),
            ((1, 1), (0, 1), (3, 1), (2, 1), (4, 1)),
        ),
    )
    info_tokens = jnp.array((1, 1, 1, 1, 1, 1, 1, 0), dtype=jnp.int32)
    state = replace(case.state, info_tokens=info_tokens)
    legal_moves = np.asarray(case.env.get_legal_moves(state)[case.env.agents[current_player(state)]])
    clue_action = case.codec.encode_color_hint(relative_target=1, color_index=4)
    discard_action = case.codec.encode_discard(0)
    assert bool(legal_moves[discard_action]) is True

    classifier = ResolvedConventionClassifier(
        clue_conventions_enabled=False,
        gtp_enabled=False,
        chop_enabled=False,
    )
    clue_result = classifier.classify(state, legal_moves, chosen_action=clue_action)
    discard_result = classifier.classify(state, legal_moves, chosen_action=discard_action)

    for result, action in ((clue_result, clue_action), (discard_result, discard_action)):
        assert np.count_nonzero(result.compatible_actions) == 0
        assert np.count_nonzero(result.violating_actions) == 0
        assert result.followed is False
        assert result.not_followed is False
        assert result.explicit_violation is False
        assert result.convention_available is False
        assert result.explicit_violation_available is False
        assert result.opportunity is False
        assert bool(legal_moves[action]) is True
