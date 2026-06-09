"""Resolved convention classifier for 2-player Hanabi.

This module combines the existing play/save/GTP/chop pre-action verifiers into
a single action-level classification surface. The result is intentionally
small: it exposes the compatible and violating legal actions plus the chosen
action diagnostics needed by the constrained-RL slices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..chop import ChopConventionVerifier
from ..gtp import GTPConventionVerifier
from ..play import PlayConventionVerifier
from ..save import CriticalSaveConventionVerifier, FiveSaveConventionVerifier, TwoSaveConventionVerifier


_EXPECTED_NUM_AGENTS = 2


@dataclass(frozen=True)
class ResolvedConventionClassification:
    """Combined action diagnostics for one pre-action decision point."""

    compatible_actions: np.ndarray
    violating_actions: np.ndarray
    followed: bool
    not_followed: bool
    explicit_violation: bool
    convention_available: bool
    explicit_violation_available: bool
    opportunity: bool


class ResolvedConventionClassifier:
    """Classify legal actions under the resolved 2-player convention slice."""

    def __init__(
        self,
        *,
        clue_conventions_enabled: bool = True,
        gtp_enabled: bool = True,
        chop_enabled: bool = True,
    ) -> None:
        """Create a classifier with the requested convention families enabled."""

        self.clue_conventions_enabled = bool(clue_conventions_enabled)
        self.gtp_enabled = bool(gtp_enabled)
        self.chop_enabled = bool(chop_enabled)
        self._play_verifier = PlayConventionVerifier()
        self._critical_save_verifier = CriticalSaveConventionVerifier()
        self._two_save_verifier = TwoSaveConventionVerifier()
        self._five_save_verifier = FiveSaveConventionVerifier()
        self._gtp_verifier = GTPConventionVerifier()
        self._chop_verifier = ChopConventionVerifier()

    def classify(
        self,
        state,
        legal_moves: np.ndarray,
        *,
        chosen_action: int,
    ) -> ResolvedConventionClassification:
        """Classify the legal actions and the selected action for one turn."""

        if int(np.asarray(state.player_hands).shape[0]) != _EXPECTED_NUM_AGENTS:
            raise ValueError("Resolved convention classification currently supports 2-player Hanabi only.")

        legal_mask = np.asarray(legal_moves, dtype=bool)
        if legal_mask.ndim != 1:
            raise ValueError("legal_moves must be a one-dimensional action mask.")
        if not 0 <= int(chosen_action) < int(legal_mask.shape[0]):
            raise ValueError(f"chosen_action out of range: {chosen_action}")

        compatible_actions = self._compatible_action_mask(state, legal_mask)
        violating_actions = self._violating_action_mask(state, legal_mask)

        convention_available = bool(np.any(compatible_actions))
        explicit_violation_available = bool(np.any(violating_actions))
        followed = bool(compatible_actions[int(chosen_action)])
        explicit_violation = bool(violating_actions[int(chosen_action)])
        not_followed = convention_available and not followed and not explicit_violation
        opportunity = convention_available or explicit_violation_available

        return ResolvedConventionClassification(
            compatible_actions=compatible_actions,
            violating_actions=violating_actions,
            followed=followed,
            not_followed=not_followed,
            explicit_violation=explicit_violation,
            convention_available=convention_available,
            explicit_violation_available=explicit_violation_available,
            opportunity=opportunity,
        )

    def _compatible_action_mask(self, state, legal_mask: np.ndarray) -> np.ndarray:
        """Return the legal actions that satisfy the resolved convention slice."""

        compatible = np.zeros_like(legal_mask, dtype=bool)
        if self.clue_conventions_enabled:
            clue_mask = self._compatible_clue_actions(state)
            compatible |= clue_mask
        if self.chop_enabled:
            discard_mask = self._compatible_discard_actions(state)
            compatible |= discard_mask
        return compatible & legal_mask

    def _violating_action_mask(
        self,
        state,
        legal_mask: np.ndarray,
    ) -> np.ndarray:
        """Return the legal actions that explicitly violate the resolved slice."""

        violating = np.zeros_like(legal_mask, dtype=bool)
        if self.clue_conventions_enabled and self.gtp_enabled:
            violating |= self._gtp_bad_clue_actions(state)
        if self.chop_enabled:
            violating |= self._non_priority_discard_actions(state)
        return violating & legal_mask

    def _compatible_clue_actions(self, state) -> np.ndarray:
        """Return clue actions that match the main union and pass GTP."""

        main_clue_actions = (
            np.asarray(self._play_verifier.get_play_hint_action_idxs(state), dtype=bool)
            | np.asarray(self._critical_save_verifier.get_critical_save_hint_action_idxs(state), dtype=bool)
            | np.asarray(self._two_save_verifier.get_2save_hint_action_idxs(state), dtype=bool)
            | np.asarray(self._five_save_verifier.get_5save_hint_action_idxs(state), dtype=bool)
        )
        if not self.gtp_enabled:
            return main_clue_actions
        return main_clue_actions & np.asarray(self._gtp_verifier.get_good_touch_clue_action_idxs(state), dtype=bool)

    def _gtp_bad_clue_actions(self, state) -> np.ndarray:
        """Return legal clue actions that fail the GTP veto."""

        all_clue_actions = self._clue_action_mask(state)
        good_touch = np.asarray(self._gtp_verifier.get_good_touch_clue_action_idxs(state), dtype=bool)
        return all_clue_actions & ~good_touch

    def _compatible_discard_actions(self, state) -> np.ndarray:
        """Return discard actions that are convention-compatible."""

        known_trash_actions = np.asarray(self._chop_verifier.get_discardable_cards_action_idxs(state), dtype=bool)
        chop_actions, _ = self._chop_verifier.get_chop_action_idxs(state)
        chop_actions = np.asarray(chop_actions, dtype=bool)

        if np.any(known_trash_actions):
            return known_trash_actions
        if np.any(chop_actions):
            return chop_actions
        return np.zeros_like(known_trash_actions, dtype=bool)

    def _non_priority_discard_actions(self, state) -> np.ndarray:
        """Return discard actions that lose the discard priority race."""

        legal_discards = self._discard_action_mask(state)
        if not self.chop_enabled:
            return np.zeros_like(legal_discards, dtype=bool)

        known_trash_actions = np.asarray(self._chop_verifier.get_discardable_cards_action_idxs(state), dtype=bool)
        chop_actions, _ = self._chop_verifier.get_chop_action_idxs(state)
        chop_actions = np.asarray(chop_actions, dtype=bool)

        if np.any(known_trash_actions):
            return legal_discards & ~known_trash_actions
        if np.any(chop_actions):
            return legal_discards & ~chop_actions
        return np.zeros_like(legal_discards, dtype=bool)

    def _clue_action_mask(self, state) -> np.ndarray:
        """Return the legal clue action range for the current layout."""

        mask = np.zeros(self._action_count(state), dtype=bool)
        hand_size = int(np.asarray(state.player_hands).shape[1])
        mask[(2 * hand_size) : (mask.shape[0] - 1)] = True
        return mask

    def _discard_action_mask(self, state) -> np.ndarray:
        """Return the legal discard action range for the current layout."""

        mask = np.zeros(self._action_count(state), dtype=bool)
        hand_size = int(np.asarray(state.player_hands).shape[1])
        mask[:hand_size] = True
        return mask

    def _action_count(self, state) -> int:
        """Return the flat action-space size used by the current state."""

        num_players = int(np.asarray(state.player_hands).shape[0])
        hand_size = int(np.asarray(state.player_hands).shape[1])
        num_colors = int(np.asarray(state.player_hands).shape[2])
        num_ranks = int(np.asarray(state.player_hands).shape[3])
        return (2 * hand_size) + ((num_players - 1) * (num_colors + num_ranks)) + 1


__all__ = [
    "ResolvedConventionClassification",
    "ResolvedConventionClassifier",
]
