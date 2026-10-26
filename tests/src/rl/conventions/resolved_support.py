"""Shared state builders and semantic providers for classifier scenarios."""

from __future__ import annotations


import jax.numpy as jnp
import pytest
from flax import struct


from rl.conventions.resolved import ResolvedConventionClassifier
from rl.conventions.semantic import ConventionSemanticProviderResult
from rl.conventions.chop import ChopConventionVerifier
from rl.conventions.gtp import GTPConventionVerifier
from rl.conventions.play import PlayConventionVerifier
from rl.conventions.save import (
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            applies: Predetermined convention-availability flag.
            actions: Action IDs selected by the scenario.
        """

        # Store scenario values so classification can be checked independently.
        self.applies = applies
        self.actions = actions

    def check_convention_applies(self, state) -> jnp.ndarray:
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            The fixture’s fixed convention-applicability result."""

        # Keep availability access consistent with this provider’s declared contract.
        return jnp.array(self.applies)

    def get_play_hint_action_idxs(self, state) -> jnp.ndarray:
        """Expose play-clue IDs or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            The fixture’s configured play-hint action IDs."""

        # Use the scenario’s clue IDs only when its provider supports legacy access.
        return _mask(self.actions)


class _PlaySemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        """Retain the explicit masks and availability for this scenario.

        Args:
            compatible_actions: Predetermined convention-compatible action IDs.
            candidate_violation_actions: Predetermined explicit-violation candidates.
            available: Predetermined provider availability.
        """

        # Store scenario values so classification can be checked independently.
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep availability access consistent with this provider’s declared contract.
        raise AssertionError(
            "resolved play classification must use semantic_provider_result"
        )

    def get_play_hint_action_idxs(self, state) -> jnp.ndarray:
        """Expose play-clue IDs or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Use the scenario’s clue IDs only when its provider supports legacy access.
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            hint_actions: Available clue IDs reported by the inspectable play provider.
            play_actions: Play-compatible clue IDs reported by the inspectable provider.
            applies: Predetermined convention-availability flag.
        """

        # Store scenario values so classification can be checked independently.
        super().__init__()
        self.hint_actions = hint_actions
        self.play_actions = play_actions
        self.applies = applies

    def get_hint_action_idxs(self, state, **kwargs) -> jnp.ndarray:
        """Return the inspectable provider’s predetermined clue mask.

        Args:
            state: Scenario state accepted by the provider interface.
            **kwargs: Optional provider inputs, including the environment-legal action mask.

        Returns:
            The fixture’s configured hint action IDs."""

        # Convert the supplied clue IDs to the same fixed action width.
        return _mask(self.hint_actions)

    def get_play_hint_action_idxs(self, state, **kwargs) -> jnp.ndarray:
        """Expose play-clue IDs or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
            **kwargs: Optional provider inputs, including the environment-legal action mask.

        Returns:
            The fixture’s configured play-hint action IDs."""

        # Use the scenario’s clue IDs only when its provider supports legacy access.
        return _mask(self.play_actions)

    def check_convention_applies(self, state, **kwargs) -> jnp.ndarray:
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
            **kwargs: Optional provider inputs, including the environment-legal action mask.

        Returns:
            The fixture’s fixed convention-applicability result."""

        # Keep availability access consistent with this provider’s declared contract.
        return jnp.array(self.applies)


class _CriticalSaveSemanticProvider:
    def __init__(
        self,
        *,
        compatible_actions: set[int],
        candidate_violation_actions: set[int],
        available: bool,
    ) -> None:
        """Retain the explicit masks and availability for this scenario.

        Args:
            compatible_actions: Predetermined convention-compatible action IDs.
            candidate_violation_actions: Predetermined explicit-violation candidates.
            available: Predetermined provider availability.
        """

        # Store scenario values so classification can be checked independently.
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep availability access consistent with this provider’s declared contract.
        raise AssertionError(
            "resolved critical-save classification must use semantic_provider_result"
        )

    def get_critical_save_hint_action_idxs(self, state) -> jnp.ndarray:
        """Reject legacy critical-save access in a semantic-provider scenario.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Fail if classification bypasses the semantic provider contract.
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            compatible_actions: Predetermined convention-compatible action IDs.
            candidate_violation_actions: Predetermined explicit-violation candidates.
            available: Predetermined provider availability.
        """

        # Store scenario values so classification can be checked independently.
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep availability access consistent with this provider’s declared contract.
        raise AssertionError(
            "resolved 5-save classification must use semantic_provider_result"
        )

    def get_5save_hint_action_idxs(self, state) -> jnp.ndarray:
        """Reject legacy rank-five-save access in a semantic-provider scenario.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Fail if classification bypasses the semantic provider contract.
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            compatible_actions: Predetermined convention-compatible action IDs.
            candidate_violation_actions: Predetermined explicit-violation candidates.
            available: Predetermined provider availability.
        """

        # Store scenario values so classification can be checked independently.
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep availability access consistent with this provider’s declared contract.
        raise AssertionError(
            "resolved 2-save classification must use semantic_provider_result"
        )

    def get_2save_hint_action_idxs(self, state) -> jnp.ndarray:
        """Reject legacy rank-two-save access in a semantic-provider scenario.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Fail if classification bypasses the semantic provider contract.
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            compatible_actions: Predetermined convention-compatible action IDs.
            candidate_violation_actions: Predetermined explicit-violation candidates.
            available: Predetermined provider availability.
        """

        # Store scenario values so classification can be checked independently.
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available

    def semantic_provider_result(self, state) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Reject legacy good-touch access in a semantic-provider scenario.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Fail if classification bypasses the semantic provider contract.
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            applies: Predetermined convention-availability flag.
            known_trash_actions: Discard IDs identifying known-trash cards.
            chop_actions: Discard IDs identifying chop cards.
        """

        # Store scenario values so classification can be checked independently.
        self.applies = applies
        self.known_trash_actions = known_trash_actions
        self.chop_actions = chop_actions

    def check_convention_applies(self, state) -> jnp.ndarray:
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            The fixture’s fixed convention-applicability result."""

        # Keep availability access consistent with this provider’s declared contract.
        return jnp.array(self.applies)

    def get_discardable_cards_action_idxs(self, state) -> jnp.ndarray:
        """Expose known-trash discards or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            The fixture’s configured discardable-card action IDs."""

        # Keep direct discard access limited to the legacy scenario provider.
        return _mask(self.known_trash_actions)

    def get_chop_action_idxs(self, state):
        """Expose chop discards or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            The fixture’s configured chop action IDs."""

        # Keep direct chop access limited to the legacy scenario provider.
        return _mask(self.chop_actions), jnp.array(0)

    def get_discard_action_idxs(self, state) -> jnp.ndarray:
        """Expose the discard domain or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.

        Returns:
            The fixture’s configured discard action IDs."""

        # Keep direct domain access limited to the legacy scenario provider.
        return _mask(set(range(5)))

    def semantic_provider_result(
        self,
        state,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.
            **kwargs: Optional provider inputs, including the environment-legal action mask.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Retain the explicit masks and availability for this scenario.

        Args:
            compatible_actions: Predetermined convention-compatible action IDs.
            candidate_violation_actions: Predetermined explicit-violation candidates.
            available: Predetermined provider availability.
            diagnostics: Optional diagnostic values deliberately independent of masks.
        """

        # Store scenario values so classification can be checked independently.
        self.compatible_actions = compatible_actions
        self.candidate_violation_actions = candidate_violation_actions
        self.available = available
        self.diagnostics = diagnostics

    def semantic_provider_result(
        self, state, **kwargs
    ) -> ConventionSemanticProviderResult:
        """Return scenario masks and diagnostics through the semantic interface.

        Args:
            state: Scenario state accepted by the provider interface.
            **kwargs: Optional provider inputs, including the environment-legal action mask.

        Returns:
            Configured semantic masks and diagnostic evidence for this fixture."""

        # Assemble provider fields before the classifier combines convention domains.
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
        """Expose scenario availability or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep availability access consistent with this provider’s declared contract.
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )

    def get_discardable_cards_action_idxs(self, state) -> jnp.ndarray:
        """Expose known-trash discards or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep direct discard access limited to the legacy scenario provider.
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )

    def get_chop_action_idxs(self, state):
        """Expose chop discards or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep direct chop access limited to the legacy scenario provider.
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )

    def get_discard_action_idxs(self, state) -> jnp.ndarray:
        """Expose the discard domain or reject unsupported legacy access.

        Args:
            state: Scenario state accepted by the provider interface.
        """

        # Keep direct domain access limited to the legacy scenario provider.
        raise AssertionError(
            "resolved chop classification must use semantic_provider_result"
        )


def _mask(actions: set[int]) -> jnp.ndarray:
    """Construct a fixed-width action mask from explicit IDs.

    Args:
        actions: Action IDs selected by the scenario.

    Returns:
        Boolean mask with the requested action positions enabled."""

    # Start with no actions and enable only the IDs supplied by the scenario.
    out = jnp.zeros(21, dtype=jnp.bool_)
    for action in actions:
        out = out.at[action].set(True)
    return out


def _all_legal() -> jnp.ndarray:
    """Return a scenario mask in which every action is legal.

    Returns:
        Mask marking every action as legal."""

    # Allow every action unless a test supplies a narrower authority mask.
    return jnp.ones(21, dtype=jnp.bool_)


def _play_state(
    *,
    coplayer_cards: dict[int, tuple[int, int]],
    fireworks_played: tuple[int, int, int, int, int],
) -> _PlayState:
    """Construct physical hands and fireworks for play-clue scenarios.

    Args:
        coplayer_cards: Receiver slots mapped to zero-based color and rank pairs.
        fireworks_played: Number of played ranks for each color.

    Returns:
        Fixture state with the supplied play clues and card knowledge."""

    # Place receiver cards before marking the already played ranks.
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
    """Construct hands, discards, and clues for save scenarios.

    Args:
        chop_card: Zero-based color and rank of the receiver chop card.
        extra_cards: Additional receiver slots mapped to color and rank pairs.
        current_player_cards: Giver slots mapped to color and rank pairs.
        fireworks_played: Number of played ranks for each color.
        discard_count: Number of discarded copies matching the chop card.
        discarded_cards: Additional discarded color and rank pairs.
        clued_slots: Slots whose existing clues should be marked in the scenario.
        current_player_clued_slots: Giver slots with complete color and rank clues.

    Returns:
        Fixture state whose cards and clues exercise critical saves."""

    # Place visible copies and discards before recording each player’s clues.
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
    """Construct clue knowledge and fireworks for discard scenarios.

    Args:
        known_trash_slot: Optional giver slot whose identity is known to be trash.
        clued_slots: Slots whose existing clues should be marked in the scenario.
        fireworks_played: Number of played ranks for each color.

    Returns:
        Fixture state with the original chop candidates and clue information."""

    # Mark clued slots before narrowing any known-trash card identity.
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
