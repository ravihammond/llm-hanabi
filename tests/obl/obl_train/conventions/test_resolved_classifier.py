from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import pytest

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from conventions.resolved import ResolvedConventionClassifier


class _PlayVerifier:
    def __init__(self, applies: bool, actions: set[int]) -> None:
        self.applies = applies
        self.actions = actions

    def check_convention_applies(self, state) -> jnp.ndarray:
        return jnp.array(self.applies)

    def get_play_hint_action_idxs(self, state) -> jnp.ndarray:
        return _mask(self.actions)


class _CriticalSaveVerifier:
    def __init__(self, applies: bool, actions: set[int]) -> None:
        self.applies = applies
        self.actions = actions

    def check_convention_applies(self, state) -> jnp.ndarray:
        return jnp.array(self.applies)

    def get_critical_save_hint_action_idxs(self, state) -> jnp.ndarray:
        return _mask(self.actions)


class _GTPVerifier:
    def __init__(self, good_touch_actions: set[int]) -> None:
        self.good_touch_actions = good_touch_actions

    def get_good_touch_clue_action_idxs(self, state) -> jnp.ndarray:
        return _mask(self.good_touch_actions)


class _ChopVerifier:
    def __init__(
        self,
        *,
        applies: bool,
        known_trash_actions: set[int],
        chop_actions: set[int],
    ) -> None:
        self.applies = applies
        self.known_trash_actions = known_trash_actions
        self.chop_actions = chop_actions

    def check_convention_applies(self, state) -> jnp.ndarray:
        return jnp.array(self.applies)

    def get_discardable_cards_action_idxs(self, state) -> jnp.ndarray:
        return _mask(self.known_trash_actions)

    def get_chop_action_idxs(self, state):
        return _mask(self.chop_actions), jnp.array(0)

    def get_discard_action_idxs(self, state) -> jnp.ndarray:
        return _mask(set(range(5)))


def _mask(actions: set[int]) -> jnp.ndarray:
    out = jnp.zeros(21, dtype=jnp.bool_)
    for action in actions:
        out = out.at[action].set(True)
    return out


def _all_legal() -> jnp.ndarray:
    return jnp.ones(21, dtype=jnp.bool_)


def test_main_clue_union_prevents_false_cross_family_violation() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlayVerifier(applies=True, actions={10}),
        critical_save_verifier=_CriticalSaveVerifier(applies=True, actions={15}),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=15)

    assert bool(result.compatible_actions[10])
    assert bool(result.compatible_actions[15])
    assert not bool(result.violating_actions[15])
    assert bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_gtp_bad_main_clue_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlayVerifier(applies=True, actions={10}),
        gtp_verifier=_GTPVerifier(good_touch_actions={11}),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert not bool(result.followed)
    assert not bool(result.not_followed)


def test_gtp_bad_clue_is_violation_even_without_positive_clue_convention() -> None:
    classifier = ResolvedConventionClassifier(
        gtp_verifier=_GTPVerifier(good_touch_actions={11}),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert not bool(result.convention_available)
    assert bool(result.opportunity)


def test_masks_are_intersected_with_environment_legal_actions() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlayVerifier(applies=True, actions={10}),
        gtp_verifier=_GTPVerifier(good_touch_actions={11}),
        chop_verifier=_ChopVerifier(
            applies=True,
            known_trash_actions={2},
            chop_actions={0},
        ),
    )
    legal = _all_legal().at[10].set(False).at[2].set(False)

    result = classifier.classify(None, legal, chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[2])
    assert not bool(result.violating_actions[10])
    assert not bool(result.violating_actions[2])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)


def test_legal_neutral_action_becomes_not_followed_when_convention_available() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlayVerifier(applies=True, actions={10}),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=5)

    assert not bool(result.compatible_actions[5])
    assert not bool(result.violating_actions[5])
    assert bool(result.convention_available)
    assert bool(result.not_followed)


def test_no_clue_conventions_leave_legal_clues_neutral() -> None:
    result = ResolvedConventionClassifier().classify(None, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.violating_actions[10])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_known_trash_discard_has_priority_over_chop_discard() -> None:
    classifier = ResolvedConventionClassifier(
        chop_verifier=_ChopVerifier(
            applies=True,
            known_trash_actions={2},
            chop_actions={0},
        )
    )

    result = classifier.classify(None, _all_legal(), chosen_action=0)

    assert bool(result.compatible_actions[2])
    assert not bool(result.compatible_actions[0])
    assert bool(result.violating_actions[0])
    assert bool(result.explicit_violation)


def test_chop_discard_is_compatible_when_no_known_trash_is_legal() -> None:
    classifier = ResolvedConventionClassifier(
        chop_verifier=_ChopVerifier(
            applies=True,
            known_trash_actions={2},
            chop_actions={0},
        )
    )
    legal = _all_legal().at[2].set(False)

    result = classifier.classify(None, legal, chosen_action=0)

    assert bool(result.compatible_actions[0])
    assert not bool(result.violating_actions[0])
    assert bool(result.followed)


def test_no_chop_configured_leaves_discard_neutral() -> None:
    result = ResolvedConventionClassifier().classify(None, _all_legal(), chosen_action=0)

    assert not bool(result.compatible_actions[0])
    assert not bool(result.violating_actions[0])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_prompt_is_rejected_for_v1() -> None:
    with pytest.raises(ValueError, match="prompt"):
        ResolvedConventionClassifier(conventions=("prompt",))
