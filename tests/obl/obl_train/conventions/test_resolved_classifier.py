from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import pytest
from flax import struct

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from conventions.resolved import ResolvedConventionClassifier
from conventions.semantic import ConventionSemanticProviderResult
from conventions.chop import ChopConventionVerifier
from conventions.gtp import GTPConventionVerifier
from conventions.play import PlayConventionVerifier
from conventions.save import (
    CriticalSaveConventionVerifier,
    FiveSaveConventionVerifier,
    TwoSaveConventionVerifier,
)


@struct.dataclass
class _PlayState:
    cur_player_idx: jnp.ndarray
    player_hands: jnp.ndarray
    colors_revealed: jnp.ndarray
    ranks_revealed: jnp.ndarray
    fireworks: jnp.ndarray
    info_tokens: jnp.ndarray


@struct.dataclass
class _CriticalSaveState:
    cur_player_idx: jnp.ndarray
    player_hands: jnp.ndarray
    colors_revealed: jnp.ndarray
    ranks_revealed: jnp.ndarray
    fireworks: jnp.ndarray
    discard_pile: jnp.ndarray
    info_tokens: jnp.ndarray


@struct.dataclass
class _ChopState:
    cur_player_idx: jnp.ndarray
    colors_revealed: jnp.ndarray
    ranks_revealed: jnp.ndarray
    card_knowledge: jnp.ndarray
    fireworks: jnp.ndarray
    discard_pile: jnp.ndarray


class _PlayVerifier:
    def __init__(self, applies: bool, actions: set[int]) -> None:
        self.applies = applies
        self.actions = actions

    def check_convention_applies(self, state) -> jnp.ndarray:
        return jnp.array(self.applies)

    def get_play_hint_action_idxs(self, state) -> jnp.ndarray:
        return _mask(self.actions)


class _PlaySemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        return ConventionSemanticProviderResult(
            action_domain=_mask(set(range(10, 20))),
            compatible_actions=_mask(self.compatible_actions),
            candidate_violation_actions=_mask(self.candidate_violation_actions),
            convention_available=jnp.array(self.available),
            diagnostics={
                "play_compatible_actions": _mask(self.compatible_actions),
            },
        )

    def check_convention_applies(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved play classification must use semantic_provider_result"
        )

    def get_play_hint_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved play classification must use semantic_provider_result"
        )


class _InspectablePlayVerifier(PlayConventionVerifier):
    def __init__(
        self,
        *,
        hint_actions: set[int],
        play_actions: set[int],
        applies: bool,
    ) -> None:
        super().__init__()
        self.hint_actions = hint_actions
        self.play_actions = play_actions
        self.applies = applies

    def get_hint_action_idxs(self, state, **kwargs) -> jnp.ndarray:
        return _mask(self.hint_actions)

    def get_play_hint_action_idxs(self, state, **kwargs) -> jnp.ndarray:
        return _mask(self.play_actions)

    def check_convention_applies(self, state, **kwargs) -> jnp.ndarray:
        return jnp.array(self.applies)


class _CriticalSaveSemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        return ConventionSemanticProviderResult(
            action_domain=_mask(set(range(10, 20))),
            compatible_actions=_mask(self.compatible_actions),
            candidate_violation_actions=_mask(self.candidate_violation_actions),
            convention_available=jnp.array(self.available),
            diagnostics={
                "critical_save_compatible_actions": _mask(self.compatible_actions),
            },
        )

    def check_convention_applies(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved critical-save classification must use semantic_provider_result"
        )

    def get_critical_save_hint_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved critical-save classification must use semantic_provider_result"
        )


class _FiveSaveSemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        return ConventionSemanticProviderResult(
            action_domain=_mask(set(range(10, 20))),
            compatible_actions=_mask(self.compatible_actions),
            candidate_violation_actions=_mask(self.candidate_violation_actions),
            convention_available=jnp.array(self.available),
            diagnostics={
                "five_save_compatible_actions": _mask(self.compatible_actions),
            },
        )

    def check_convention_applies(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved 5-save classification must use semantic_provider_result"
        )

    def get_5save_hint_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved 5-save classification must use semantic_provider_result"
        )


class _TwoSaveSemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        return ConventionSemanticProviderResult(
            action_domain=_mask(set(range(10, 20))),
            compatible_actions=_mask(self.compatible_actions),
            candidate_violation_actions=_mask(self.candidate_violation_actions),
            convention_available=jnp.array(self.available),
            diagnostics={
                "two_save_compatible_actions": _mask(self.compatible_actions),
            },
        )

    def check_convention_applies(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved 2-save classification must use semantic_provider_result"
        )

    def get_2save_hint_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved 2-save classification must use semantic_provider_result"
        )


class _GTPSemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        return ConventionSemanticProviderResult(
            action_domain=_mask(set(range(10, 20))),
            compatible_actions=_mask(self.compatible_actions),
            candidate_violation_actions=_mask(self.candidate_violation_actions),
            convention_available=jnp.array(self.available),
            diagnostics={
                "gtp_compatible_actions": _mask(self.compatible_actions),
            },
        )

    def get_good_touch_clue_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved GTP classification must use semantic_provider_result"
        )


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

    def semantic_provider_result(
        self,
        state,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        legal_action_mask = kwargs.get(
            "legal_action_mask",
            jnp.ones(21, dtype=jnp.bool_),
        ).astype(jnp.bool_)
        action_domain = self.get_discard_action_idxs(state)
        legal_discards = jnp.logical_and(action_domain, legal_action_mask)
        known_trash_actions = jnp.logical_and(
            self.get_discardable_cards_action_idxs(state),
            legal_discards,
        )
        known_trash_available = jnp.any(known_trash_actions)
        chop_actions, chop_index = self.get_chop_action_idxs(state)
        chop_actions = jnp.logical_and(chop_actions, legal_discards)
        chop_available = jnp.logical_and(
            self.check_convention_applies(state),
            jnp.any(chop_actions),
        )
        compatible_actions = jnp.where(
            known_trash_available,
            known_trash_actions,
            jnp.where(chop_available, chop_actions, jnp.zeros(21, dtype=jnp.bool_)),
        )
        discard_rule_available = jnp.logical_or(known_trash_available, chop_available)
        candidate_violation_actions = jnp.where(
            discard_rule_available,
            jnp.logical_and(action_domain, jnp.logical_not(compatible_actions)),
            action_domain,
        )
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=jnp.any(compatible_actions),
            diagnostics={
                "chop_compatible_actions": compatible_actions,
                "chop_known_trash_available": known_trash_available,
                "chop_index": chop_index,
            },
        )


class _ChopSemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
        diagnostics: dict | None = None,
    ) -> None:
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available
        self.diagnostics = diagnostics

    def semantic_provider_result(self, state, **kwargs) -> ConventionSemanticProviderResult:
        return ConventionSemanticProviderResult(
            action_domain=_mask(set(range(5))),
            compatible_actions=_mask(self.compatible_actions),
            candidate_violation_actions=_mask(self.candidate_violation_actions),
            convention_available=jnp.array(self.available),
            diagnostics=self.diagnostics
            or {
                "chop_compatible_actions": _mask(self.compatible_actions),
                "chop_known_trash_available": jnp.array(self.available),
            },
        )

    def check_convention_applies(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )

    def get_discardable_cards_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )

    def get_chop_action_idxs(self, state):
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )

    def get_discard_action_idxs(self, state) -> jnp.ndarray:
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )


def _mask(actions: set[int]) -> jnp.ndarray:
    out = jnp.zeros(21, dtype=jnp.bool_)
    for action in actions:
        out = out.at[action].set(True)
    return out


def _all_legal() -> jnp.ndarray:
    return jnp.ones(21, dtype=jnp.bool_)


def _play_state(
    *,
    coplayer_cards: dict[int, tuple[int, int]],
    fireworks_played: tuple[int, int, int, int, int],
) -> _PlayState:
    hands = jnp.zeros((2, 5, 5, 5), dtype=jnp.int32)
    for slot, (color, rank) in coplayer_cards.items():
        hands = hands.at[1, slot, color, rank].set(1)

    fireworks = jnp.zeros((5, 5), dtype=jnp.int32)
    for color, played_count in enumerate(fireworks_played):
        fireworks = fireworks.at[color, :played_count].set(1)

    return _PlayState(
        cur_player_idx=jnp.array([1, 0]),
        player_hands=hands,
        colors_revealed=jnp.zeros((2, 5, 5), dtype=jnp.int32),
        ranks_revealed=jnp.zeros((2, 5, 5), dtype=jnp.int32),
        fireworks=fireworks,
        info_tokens=jnp.ones(8, dtype=jnp.int32),
    )


def _critical_save_state(
    *,
    chop_card: tuple[int, int],
    extra_cards: dict[int, tuple[int, int]] | None = None,
    current_player_cards: dict[int, tuple[int, int]] | None = None,
    fireworks_played: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0),
    discard_count: int = 1,
    discarded_cards: list[tuple[int, int]] | None = None,
    clued_slots: set[int] | None = None,
    current_player_clued_slots: set[int] | None = None,
) -> _CriticalSaveState:
    hands = jnp.zeros((2, 5, 5, 5), dtype=jnp.int32)
    chop_color, chop_rank = chop_card
    hands = hands.at[1, 0, chop_color, chop_rank].set(1)
    for slot, (color, rank) in (extra_cards or {}).items():
        hands = hands.at[1, slot, color, rank].set(1)
    for slot, (color, rank) in (current_player_cards or {}).items():
        hands = hands.at[0, slot, color, rank].set(1)

    fireworks = jnp.zeros((5, 5), dtype=jnp.int32)
    for color, played_count in enumerate(fireworks_played):
        fireworks = fireworks.at[color, :played_count].set(1)

    discard_pile = jnp.zeros((50, 5, 5), dtype=jnp.int32)
    discard_pile = discard_pile.at[:discard_count, chop_color, chop_rank].set(1)
    for index, (color, rank) in enumerate(discarded_cards or [], start=discard_count):
        discard_pile = discard_pile.at[index, color, rank].set(1)

    colors_revealed = jnp.zeros((2, 5, 5), dtype=jnp.int32)
    ranks_revealed = jnp.zeros((2, 5, 5), dtype=jnp.int32)
    for slot in clued_slots or set():
        color, rank = chop_card if slot == 0 else (extra_cards or {})[slot]
        colors_revealed = colors_revealed.at[1, slot, color].set(1)
        ranks_revealed = ranks_revealed.at[1, slot, rank].set(1)
    for slot in current_player_clued_slots or set():
        color, rank = (current_player_cards or {})[slot]
        colors_revealed = colors_revealed.at[0, slot, color].set(1)
        ranks_revealed = ranks_revealed.at[0, slot, rank].set(1)

    return _CriticalSaveState(
        cur_player_idx=jnp.array([1, 0]),
        player_hands=hands,
        colors_revealed=colors_revealed,
        ranks_revealed=ranks_revealed,
        fireworks=fireworks,
        discard_pile=discard_pile,
        info_tokens=jnp.ones(8, dtype=jnp.int32),
    )


def _chop_state(
    *,
    known_trash_slot: int | None = None,
    clued_slots: set[int] | None = None,
    fireworks_played: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0),
) -> _ChopState:
    colors_revealed = jnp.zeros((2, 5, 5), dtype=jnp.int32)
    ranks_revealed = jnp.zeros((2, 5, 5), dtype=jnp.int32)
    for slot in clued_slots or set():
        colors_revealed = colors_revealed.at[0, slot, 0].set(1)

    card_knowledge = jnp.ones((2, 5, 5, 5), dtype=jnp.int32)
    if known_trash_slot is not None:
        card_knowledge = card_knowledge.at[0, known_trash_slot].set(
            jnp.zeros((5, 5), dtype=jnp.int32)
        )
        card_knowledge = card_knowledge.at[0, known_trash_slot, 0, 0].set(1)

    fireworks = jnp.zeros((5, 5), dtype=jnp.int32)
    for color, played_count in enumerate(fireworks_played):
        fireworks = fireworks.at[color, :played_count].set(1)

    return _ChopState(
        cur_player_idx=jnp.array([1, 0]),
        colors_revealed=colors_revealed,
        ranks_revealed=ranks_revealed,
        card_knowledge=card_knowledge,
        fireworks=fireworks,
        discard_pile=jnp.zeros((50, 5, 5), dtype=jnp.int32),
    )


def test_main_clue_union_prevents_false_cross_family_violation() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={15},
            available=True,
        ),
        critical_save_verifier=_CriticalSaveSemanticProvider(
            compatible_actions={15},
            candidate_violation_actions={10},
            available=True,
        ),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=15)

    assert bool(result.compatible_actions[10])
    assert bool(result.compatible_actions[15])
    assert not bool(result.violating_actions[15])
    assert bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_all_main_clue_families_resolve_as_one_compatible_union() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10, 14},
            candidate_violation_actions={15, 16, 19},
            available=True,
        ),
        critical_save_verifier=_CriticalSaveSemanticProvider(
            compatible_actions={14, 15},
            candidate_violation_actions={10, 16, 19},
            available=True,
        ),
        five_save_verifier=_FiveSaveSemanticProvider(
            compatible_actions={15, 19},
            candidate_violation_actions={10, 14, 16},
            available=True,
        ),
        two_save_verifier=_TwoSaveSemanticProvider(
            compatible_actions={16, 19},
            candidate_violation_actions={10, 14, 15},
            available=True,
        ),
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=19)
    violation = classifier.classify(None, _all_legal(), chosen_action=11)

    for action in {10, 14, 15, 16, 19}:
        assert bool(followed.compatible_actions[action])
        assert not bool(followed.violating_actions[action])
    assert bool(followed.followed)
    assert not bool(followed.explicit_violation)
    assert bool(followed.diagnostics["play_compatible_actions"][14])
    assert bool(followed.diagnostics["critical_save_compatible_actions"][14])
    assert bool(followed.diagnostics["five_save_compatible_actions"][19])
    assert bool(followed.diagnostics["two_save_compatible_actions"][19])
    assert not bool(violation.compatible_actions[11])
    assert bool(violation.violating_actions[11])
    assert bool(violation.explicit_violation)


def test_configured_main_clue_provider_domain_is_strict_even_when_unavailable() -> None:
    classifier = ResolvedConventionClassifier(
        critical_save_verifier=_CriticalSaveSemanticProvider(
            compatible_actions=set(),
            candidate_violation_actions=set(),
            available=False,
        ),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=11)

    assert not bool(result.convention_available)
    assert bool(result.violating_actions[11])
    assert bool(result.explicit_violation)
    assert bool(result.opportunity)


def test_play_verifier_exposes_semantic_provider_result() -> None:
    verifier = _InspectablePlayVerifier(
        hint_actions={10, 11, 12},
        play_actions={10},
        applies=True,
    )

    result = verifier.semantic_provider_result(None)

    assert bool(result.action_domain[10])
    assert bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[11])
    assert bool(result.candidate_violation_actions[11])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["play_compatible_actions"][10])


def test_resolved_classifier_rejects_main_clue_verifier_without_semantic_provider() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlayVerifier(applies=True, actions={10}),
    )

    with pytest.raises(TypeError, match="semantic_provider_result"):
        classifier.classify(None, _all_legal(), chosen_action=10)


def test_play_semantic_provider_drives_play_only_followed_and_violation_masks() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11, 12},
            available=True,
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=10)
    violation = classifier.classify(None, _all_legal(), chosen_action=11)

    assert bool(followed.compatible_actions[10])
    assert bool(followed.followed)
    assert not bool(followed.explicit_violation)
    assert followed.raw_explicit_violation_cost == 0.0
    assert bool(violation.violating_actions[11])
    assert bool(violation.explicit_violation)


def test_configured_main_clue_domain_is_strict_even_without_provider_candidate_mask() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions=set(),
            available=True,
        )
    )

    result = classifier.classify(None, _all_legal(), chosen_action=11)

    assert bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[11])
    assert bool(result.violating_actions[11])
    assert bool(result.explicit_violation)
    assert result.raw_explicit_violation_cost == 1.0


def test_play_semantic_provider_marks_non_clue_as_missed_opportunity() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        )
    )

    result = classifier.classify(None, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_resolved_classifier_preserves_play_semantic_provider_diagnostics() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        )
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert bool(result.diagnostics["play_compatible_actions"][10])


def test_real_play_semantic_provider_matches_focused_card_playability() -> None:
    state = _play_state(
        coplayer_cards={
            0: (4, 1),
            1: (0, 4),
        },
        fireworks_played=(0, 0, 0, 0, 1),
    )

    result = PlayConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[14])
    assert not bool(result.compatible_actions[10])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.convention_available)


def test_gtp_verifier_exposes_semantic_provider_result() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        extra_cards={
            1: (0, 3),
            2: (0, 3),
        },
        fireworks_played=(1, 0, 0, 0, 0),
        discard_count=0,
    )

    result = GTPConventionVerifier().semantic_provider_result(state)

    assert bool(result.action_domain[10])
    assert bool(result.compatible_actions[16])
    assert not bool(result.compatible_actions[10])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["gtp_compatible_actions"][16])


def test_gtp_provider_marks_already_played_touched_card_as_bad_touch() -> None:
    state = _critical_save_state(
        chop_card=(0, 0),
        fireworks_played=(1, 0, 0, 0, 0),
        discard_count=0,
    )

    result = GTPConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[15])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[15])


def test_gtp_provider_marks_duplicate_touched_card_as_bad_touch() -> None:
    state = _critical_save_state(
        chop_card=(0, 3),
        extra_cards={1: (0, 3)},
        discard_count=0,
    )

    result = GTPConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[18])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[18])


def test_gtp_provider_marks_already_clued_duplicate_as_bad_touch() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        current_player_cards={0: (0, 1)},
        current_player_clued_slots={0},
        discard_count=0,
    )

    result = GTPConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[16])


def test_gtp_provider_marks_partially_clued_duplicate_as_bad_touch() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        current_player_cards={0: (0, 1)},
        discard_count=0,
    )
    state = state.replace(
        colors_revealed=state.colors_revealed.at[0, 0, 0].set(1),
    )

    result = GTPConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[16])


def test_gtp_provider_marks_blocked_lower_rank_card_as_bad_touch() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        discard_count=0,
        discarded_cards=[(0, 0), (0, 0), (0, 0)],
    )

    result = GTPConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[16])


def test_critical_save_provider_accepts_playable_critical_chop_card() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        fireworks_played=(1, 0, 0, 0, 0),
    )

    result = CriticalSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[10])
    assert bool(result.compatible_actions[16])
    assert not bool(result.candidate_violation_actions[10])
    assert not bool(result.candidate_violation_actions[16])
    assert bool(result.convention_available)


def test_critical_save_provider_accepts_nonplayable_critical_color_and_rank_clues() -> (
    None
):
    state = _critical_save_state(chop_card=(0, 1))

    result = CriticalSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[10])
    assert bool(result.compatible_actions[16])
    assert not bool(result.candidate_violation_actions[10])
    assert not bool(result.candidate_violation_actions[16])
    assert bool(result.convention_available)


def test_critical_save_provider_excludes_rank_five_chop_card() -> None:
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = CriticalSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[19])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[19])
    assert not bool(result.convention_available)


def test_five_save_provider_accepts_rank_five_chop_clue() -> None:
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = FiveSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.action_domain[19])
    assert bool(result.compatible_actions[19])
    assert not bool(result.candidate_violation_actions[19])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["five_save_compatible_actions"][19])


def test_five_save_only_color_clue_to_chop_five_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        five_save_verifier=FiveSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert bool(result.diagnostics["five_save_chop_focused_actions"][10])


def test_five_save_only_non_five_clue_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        five_save_verifier=FiveSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=18)

    assert not bool(result.compatible_actions[18])
    assert bool(result.violating_actions[18])
    assert bool(result.explicit_violation)


def test_five_save_non_clue_action_is_missed_opportunity() -> None:
    classifier = ResolvedConventionClassifier(
        five_save_verifier=FiveSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_five_save_provider_ignores_already_clued_chop_five() -> None:
    state = _critical_save_state(
        chop_card=(0, 4),
        extra_cards={1: (1, 0)},
        discard_count=0,
        clued_slots={0},
    )

    result = FiveSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[19])
    assert bool(result.candidate_violation_actions[19])
    assert not bool(result.convention_available)


def test_play_and_five_save_overlap_is_followed() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=PlayConventionVerifier(),
        five_save_verifier=FiveSaveConventionVerifier(),
    )
    state = _critical_save_state(
        chop_card=(0, 4),
        fireworks_played=(4, 0, 0, 0, 0),
        discard_count=0,
    )

    result = classifier.classify(state, _all_legal(), chosen_action=19)

    assert bool(result.compatible_actions[19])
    assert not bool(result.violating_actions[19])
    assert bool(result.followed)
    assert bool(result.diagnostics["play_compatible_actions"][19])
    assert bool(result.diagnostics["five_save_compatible_actions"][19])


def test_critical_save_semantic_provider_drives_resolved_masks() -> None:
    classifier = ResolvedConventionClassifier(
        critical_save_verifier=_CriticalSaveSemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=10)
    violation = classifier.classify(None, _all_legal(), chosen_action=11)

    assert bool(followed.compatible_actions[10])
    assert bool(followed.followed)
    assert bool(followed.diagnostics["critical_save_compatible_actions"][10])
    assert bool(violation.violating_actions[11])
    assert bool(violation.explicit_violation)


def test_five_save_semantic_provider_drives_resolved_masks() -> None:
    classifier = ResolvedConventionClassifier(
        five_save_verifier=_FiveSaveSemanticProvider(
            compatible_actions={19},
            candidate_violation_actions={10},
            available=True,
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=19)
    violation = classifier.classify(None, _all_legal(), chosen_action=10)

    assert bool(followed.compatible_actions[19])
    assert bool(followed.followed)
    assert bool(followed.diagnostics["five_save_compatible_actions"][19])
    assert bool(violation.violating_actions[10])
    assert bool(violation.explicit_violation)


def test_two_save_provider_accepts_rank_two_chop_clue() -> None:
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.action_domain[16])
    assert bool(result.compatible_actions[16])
    assert not bool(result.candidate_violation_actions[16])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["two_save_compatible_actions"][16])


def test_two_save_only_color_clue_to_valid_chop_two_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        two_save_verifier=TwoSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert bool(result.diagnostics["two_save_chop_focused_actions"][10])


def test_two_save_only_non_two_clue_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        two_save_verifier=TwoSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=18)

    assert not bool(result.compatible_actions[18])
    assert bool(result.violating_actions[18])
    assert bool(result.explicit_violation)


def test_two_save_visible_copy_invalidates_rank_two_chop_clue() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        extra_cards={1: (0, 1)},
        discard_count=0,
    )

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[16])
    assert not bool(result.convention_available)
    assert not bool(result.diagnostics["two_save_is_only_visible_copy"])


def test_two_save_visible_non_chop_copy_in_other_hand_invalidates_rank_two_chop_clue() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        current_player_cards={1: (0, 1)},
        discard_count=0,
    )

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[16])
    assert not bool(result.convention_available)
    assert not bool(result.diagnostics["two_save_is_only_visible_copy"])


def test_two_save_visible_double_chop_copy_keeps_rank_two_chop_clue_compatible() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        current_player_cards={0: (0, 1)},
        discard_count=0,
    )

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[16])
    assert not bool(result.candidate_violation_actions[16])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["two_save_is_only_visible_copy"])


def test_two_save_fully_clued_own_copy_invalidates_rank_two_chop_clue() -> None:
    state = _critical_save_state(
        chop_card=(0, 1),
        current_player_cards={0: (0, 1)},
        current_player_clued_slots={0},
        discard_count=0,
    )

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[16])
    assert not bool(result.convention_available)
    assert not bool(result.diagnostics["two_save_is_only_visible_copy"])


def test_two_save_discarded_other_copy_invalidates_rank_two_chop_clue() -> None:
    state = _critical_save_state(chop_card=(0, 1), discard_count=1)

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[16])
    assert not bool(result.convention_available)


def test_two_save_non_clue_action_is_missed_opportunity() -> None:
    classifier = ResolvedConventionClassifier(
        two_save_verifier=TwoSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_play_and_two_save_overlap_is_followed() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=PlayConventionVerifier(),
        two_save_verifier=TwoSaveConventionVerifier(),
    )
    state = _critical_save_state(
        chop_card=(0, 1),
        fireworks_played=(1, 0, 0, 0, 0),
        discard_count=0,
    )

    result = classifier.classify(state, _all_legal(), chosen_action=16)

    assert bool(result.compatible_actions[16])
    assert not bool(result.violating_actions[16])
    assert bool(result.followed)
    assert bool(result.diagnostics["play_compatible_actions"][16])
    assert bool(result.diagnostics["two_save_compatible_actions"][16])


def test_two_save_semantic_provider_drives_resolved_masks() -> None:
    classifier = ResolvedConventionClassifier(
        two_save_verifier=_TwoSaveSemanticProvider(
            compatible_actions={16},
            candidate_violation_actions={10},
            available=True,
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=16)
    violation = classifier.classify(None, _all_legal(), chosen_action=10)

    assert bool(followed.compatible_actions[16])
    assert bool(followed.followed)
    assert bool(followed.diagnostics["two_save_compatible_actions"][16])
    assert bool(violation.violating_actions[10])
    assert bool(violation.explicit_violation)


def test_critical_save_only_non_save_clue_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        critical_save_verifier=CriticalSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1))

    result = classifier.classify(state, _all_legal(), chosen_action=11)

    assert not bool(result.compatible_actions[11])
    assert bool(result.violating_actions[11])
    assert bool(result.explicit_violation)
    assert bool(result.opportunity)


def test_critical_save_only_non_chop_clue_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        critical_save_verifier=CriticalSaveConventionVerifier()
    )
    state = _critical_save_state(
        chop_card=(0, 1),
        extra_cards={4: (1, 0)},
    )

    result = classifier.classify(state, _all_legal(), chosen_action=11)

    assert not bool(result.compatible_actions[11])
    assert bool(result.violating_actions[11])
    assert bool(result.explicit_violation)
    assert not bool(result.diagnostics["critical_save_chop_focused_actions"][11])


def test_critical_save_non_clue_action_is_missed_opportunity() -> None:
    classifier = ResolvedConventionClassifier(
        critical_save_verifier=CriticalSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1))

    result = classifier.classify(state, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_play_and_critical_save_overlap_is_followed() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=PlayConventionVerifier(),
        critical_save_verifier=CriticalSaveConventionVerifier(),
    )
    state = _critical_save_state(
        chop_card=(0, 1),
        fireworks_played=(1, 0, 0, 0, 0),
    )

    result = classifier.classify(state, _all_legal(), chosen_action=10)

    assert bool(result.compatible_actions[10])
    assert not bool(result.violating_actions[10])
    assert bool(result.followed)
    assert bool(result.diagnostics["play_compatible_actions"][10])
    assert bool(result.diagnostics["critical_save_compatible_actions"][10])


def test_play_only_non_play_clue_violates_even_when_no_play_clue_available() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions=set(),
            candidate_violation_actions=set(range(10, 20)),
            available=False,
        )
    )

    result = classifier.classify(None, _all_legal(), chosen_action=11)

    assert not bool(result.convention_available)
    assert bool(result.violating_actions[11])
    assert bool(result.explicit_violation_available)
    assert bool(result.explicit_violation)
    assert bool(result.opportunity)


def test_gtp_bad_main_clue_is_explicit_violation() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        ),
        gtp_verifier=_GTPSemanticProvider(
            compatible_actions={11},
            candidate_violation_actions={10},
            available=True,
        ),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert not bool(result.followed)
    assert not bool(result.not_followed)


def test_gtp_bad_clue_is_violation_even_without_positive_clue_convention() -> None:
    classifier = ResolvedConventionClassifier(
        gtp_verifier=_GTPSemanticProvider(
            compatible_actions={11},
            candidate_violation_actions={10},
            available=True,
        ),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert bool(result.compatible_actions[11])
    assert bool(result.convention_available)
    assert bool(result.opportunity)


def test_gtp_semantic_provider_drives_gtp_only_followed_and_violation_masks() -> None:
    classifier = ResolvedConventionClassifier(
        gtp_verifier=_GTPSemanticProvider(
            compatible_actions={11},
            candidate_violation_actions={10, 12},
            available=True,
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=11)
    violation = classifier.classify(None, _all_legal(), chosen_action=10)

    assert bool(followed.compatible_actions[11])
    assert bool(followed.followed)
    assert bool(followed.convention_available)
    assert bool(followed.diagnostics["gtp_compatible_actions"][11])
    assert bool(violation.violating_actions[10])
    assert bool(violation.explicit_violation)


def test_gtp_semantic_provider_vetoes_bad_touch_play_clue() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        ),
        gtp_verifier=_GTPSemanticProvider(
            compatible_actions={11},
            candidate_violation_actions={10},
            available=True,
        ),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert result.raw_explicit_violation_cost == 1.0


def test_gtp_only_non_clue_action_is_missed_opportunity_when_good_touch_available() -> None:
    classifier = ResolvedConventionClassifier(
        gtp_verifier=_GTPSemanticProvider(
            compatible_actions={11},
            candidate_violation_actions={10},
            available=True,
        )
    )

    result = classifier.classify(None, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_masks_are_intersected_with_environment_legal_actions() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        ),
        gtp_verifier=_GTPSemanticProvider(
            compatible_actions={11},
            candidate_violation_actions={10},
            available=True,
        ),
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
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        ),
    )

    result = classifier.classify(None, _all_legal(), chosen_action=5)

    assert not bool(result.compatible_actions[5])
    assert not bool(result.violating_actions[5])
    assert bool(result.convention_available)
    assert bool(result.not_followed)


def test_no_clue_conventions_leave_legal_clues_neutral() -> None:
    result = ResolvedConventionClassifier().classify(
        None, _all_legal(), chosen_action=10
    )

    assert not bool(result.compatible_actions[10])
    assert not bool(result.violating_actions[10])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_chop_semantic_provider_drives_resolved_masks() -> None:
    classifier = ResolvedConventionClassifier(
        chop_verifier=_ChopSemanticProvider(
            compatible_actions={2},
            candidate_violation_actions={0, 1, 3, 4},
            available=True,
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=2)
    violation = classifier.classify(None, _all_legal(), chosen_action=0)

    assert bool(followed.compatible_actions[2])
    assert bool(followed.followed)
    assert bool(followed.known_trash_available)
    assert bool(followed.diagnostics["chop_compatible_actions"][2])
    assert bool(violation.violating_actions[0])
    assert bool(violation.explicit_violation)


def test_resolved_chop_uses_provider_masks_not_diagnostics_as_semantics() -> None:
    classifier = ResolvedConventionClassifier(
        chop_verifier=_ChopSemanticProvider(
            compatible_actions={2},
            candidate_violation_actions={0},
            available=True,
            diagnostics={
                "chop_known_trash_actions": _mask({0}),
                "chop_actions": _mask({1}),
                "chop_available": jnp.array(True),
                "chop_known_trash_available": jnp.array(False),
            },
        )
    )

    followed = classifier.classify(None, _all_legal(), chosen_action=2)
    violation = classifier.classify(None, _all_legal(), chosen_action=0)

    assert bool(followed.compatible_actions[2])
    assert bool(followed.followed)
    assert not bool(followed.compatible_actions[0])
    assert bool(violation.violating_actions[0])
    assert bool(violation.explicit_violation)


def test_chop_provider_prefers_known_trash_over_chop() -> None:
    state = _chop_state(
        known_trash_slot=2,
        clued_slots={2},
        fireworks_played=(1, 0, 0, 0, 0),
    )

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert bool(result.action_domain[0])
    assert bool(result.compatible_actions[2])
    assert not bool(result.compatible_actions[0])
    assert bool(result.candidate_violation_actions[0])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["chop_known_trash_available"])


def test_chop_provider_ignores_unclued_known_trash_for_trash_before_chop() -> None:
    state = _chop_state(known_trash_slot=2, fireworks_played=(1, 0, 0, 0, 0))

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[0])
    assert not bool(result.compatible_actions[2])
    assert not bool(result.candidate_violation_actions[0])
    assert bool(result.candidate_violation_actions[2])
    assert not bool(result.diagnostics["chop_known_trash_available"])


def test_chop_provider_accepts_chop_when_no_known_trash_exists() -> None:
    state = _chop_state()

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[0])
    assert not bool(result.candidate_violation_actions[0])
    assert bool(result.candidate_violation_actions[1])
    assert bool(result.convention_available)
    assert not bool(result.diagnostics["chop_known_trash_available"])


def test_chop_provider_marks_discards_violating_when_all_cards_are_clued() -> None:
    state = _chop_state(clued_slots={0, 1, 2, 3, 4})

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[0])
    assert bool(result.candidate_violation_actions[0])
    assert not bool(result.convention_available)
    assert not bool(result.diagnostics["chop_available"])


def test_chop_only_non_discard_action_is_missed_opportunity_and_not_a_violation() -> None:
    classifier = ResolvedConventionClassifier(chop_verifier=ChopConventionVerifier())
    state = _chop_state()

    result = classifier.classify(state, _all_legal(), chosen_action=10)

    assert bool(result.compatible_actions[0])
    assert not bool(result.compatible_actions[10])
    assert not bool(result.violating_actions[10])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_chop_and_clue_conventions_keep_action_domains_separate() -> None:
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlaySemanticProvider(
            compatible_actions={10},
            candidate_violation_actions={11},
            available=True,
        ),
        chop_verifier=_ChopSemanticProvider(
            compatible_actions={2},
            candidate_violation_actions={0},
            available=True,
        ),
    )

    followed_clue = classifier.classify(None, _all_legal(), chosen_action=10)
    followed_discard = classifier.classify(None, _all_legal(), chosen_action=2)
    violating_clue = classifier.classify(None, _all_legal(), chosen_action=11)
    violating_discard = classifier.classify(None, _all_legal(), chosen_action=0)

    assert bool(followed_clue.followed)
    assert bool(followed_discard.followed)
    assert bool(violating_clue.explicit_violation)
    assert bool(violating_discard.explicit_violation)
    assert not bool(violating_clue.compatible_actions[11])
    assert bool(violating_clue.violating_actions[11])
    assert not bool(violating_discard.compatible_actions[0])
    assert bool(violating_discard.violating_actions[0])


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
    result = ResolvedConventionClassifier().classify(
        None, _all_legal(), chosen_action=0
    )

    assert not bool(result.compatible_actions[0])
    assert not bool(result.violating_actions[0])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_prompt_is_rejected_for_v1() -> None:
    with pytest.raises(ValueError, match="prompt"):
        ResolvedConventionClassifier(conventions=("prompt",))
