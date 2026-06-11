from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
from flax import struct

from conventions.chop import ChopConventionVerifier
from conventions.gtp import GTPConventionVerifier
from conventions.play import PlayConventionVerifier
from conventions.save import (
    CriticalSaveConventionVerifier,
    FiveSaveConventionVerifier,
    TwoSaveConventionVerifier,
)
from conventions.semantic import ConventionSemanticProviderResult

N_ACTIONS = 21
CLUE_START = 10
CLUE_STOP = 20


@struct.dataclass
class ResolvedConventionClassification:
    """Resolved convention masks and chosen-action diagnostics."""

    compatible_actions: jnp.ndarray
    violating_actions: jnp.ndarray
    followed: jnp.ndarray
    not_followed: jnp.ndarray
    explicit_violation: jnp.ndarray
    convention_available: jnp.ndarray
    explicit_violation_available: jnp.ndarray
    opportunity: jnp.ndarray
    raw_explicit_violation_cost: jnp.ndarray
    main_clue_available: jnp.ndarray
    gtp_configured: jnp.ndarray
    chop_configured: jnp.ndarray
    known_trash_available: jnp.ndarray
    diagnostics: dict[str, Any]


class ResolvedConventionClassifier:
    """Resolve legacy convention verifier action masks into one classification."""

    def __init__(
        self,
        *,
        conventions: Sequence[str] | None = None,
        play_verifier: Any | None = None,
        critical_save_verifier: Any | None = None,
        five_save_verifier: Any | None = None,
        two_save_verifier: Any | None = None,
        gtp_verifier: Any | None = None,
        chop_verifier: Any | None = None,
    ) -> None:
        if conventions is not None:
            (
                play_verifier,
                critical_save_verifier,
                five_save_verifier,
                two_save_verifier,
                gtp_verifier,
                chop_verifier,
            ) = self._verifiers_from_conventions(
                conventions,
                play_verifier=play_verifier,
                critical_save_verifier=critical_save_verifier,
                five_save_verifier=five_save_verifier,
                two_save_verifier=two_save_verifier,
                gtp_verifier=gtp_verifier,
                chop_verifier=chop_verifier,
            )

        self.play_verifier = play_verifier
        self.critical_save_verifier = critical_save_verifier
        self.five_save_verifier = five_save_verifier
        self.two_save_verifier = two_save_verifier
        self.gtp_verifier = gtp_verifier
        self.chop_verifier = chop_verifier

    def classify(
        self,
        state: Any,
        legal_action_mask: jnp.ndarray,
        *,
        chosen_action: int | jnp.ndarray | None = None,
        actions: jnp.ndarray | None = None,
    ) -> ResolvedConventionClassification:
        """Classify legal actions and the acting player's chosen action.

        Args:
            state: Pre-action Hanabi state.
            legal_action_mask: Environment-legal action mask for the acting player.
            chosen_action: Optional scalar action id for the acting player.
            actions: Optional per-player action array. When supplied without
                ``chosen_action``, the acting player's action is selected from
                ``state.cur_player_idx``.

        Returns:
            Resolved action masks and mutually exclusive chosen-action flags.
        """

        legal_action_mask = legal_action_mask.astype(jnp.bool_)
        compatible_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        violating_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

        clue_actions = _range_mask(CLUE_START, CLUE_STOP)
        legal_clue_actions = jnp.logical_and(legal_action_mask, clue_actions)

        (
            main_clue_actions,
            main_clue_candidate_violations,
            main_clue_available,
            diagnostics,
        ) = self._main_clue_semantics(state)
        main_clue_actions = jnp.logical_and(main_clue_actions, legal_clue_actions)
        main_clue_candidate_violations = jnp.logical_and(
            main_clue_candidate_violations,
            legal_clue_actions,
        )
        main_clue_available = jnp.any(main_clue_actions)

        gtp_configured = self.gtp_verifier is not None
        if gtp_configured:
            gtp_result = _gtp_semantic_provider_result(self.gtp_verifier, state)
            diagnostics.update(gtp_result.diagnostics)
            gtp_compatible_actions = jnp.logical_and(
                gtp_result.compatible_actions.astype(jnp.bool_),
                legal_clue_actions,
            )
            gtp_candidate_violations = jnp.logical_and(
                gtp_result.candidate_violation_actions.astype(jnp.bool_),
                legal_clue_actions,
            )
            main_clue_configured = self._main_clue_configured()
            compatible_clues = jnp.where(
                main_clue_configured,
                jnp.logical_and(main_clue_actions, gtp_compatible_actions),
                gtp_compatible_actions,
            )
            gtp_violations = gtp_candidate_violations
        else:
            compatible_clues = main_clue_actions
            gtp_violations = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

        main_clue_violations = jnp.logical_and(
            main_clue_candidate_violations,
            jnp.logical_not(compatible_clues),
        )
        compatible_actions = jnp.logical_or(compatible_actions, compatible_clues)
        violating_actions = jnp.logical_or(
            violating_actions,
            jnp.logical_or(main_clue_violations, gtp_violations),
        )

        (
            compatible_discards,
            violating_discards,
            known_trash_available,
            chop_diagnostics,
        ) = self._discard_actions(state, legal_action_mask)
        diagnostics.update(chop_diagnostics)
        compatible_actions = jnp.logical_or(compatible_actions, compatible_discards)
        violating_actions = jnp.logical_or(violating_actions, violating_discards)

        compatible_actions = jnp.logical_and(compatible_actions, legal_action_mask)
        violating_actions = jnp.logical_and(
            violating_actions,
            jnp.logical_and(legal_action_mask, jnp.logical_not(compatible_actions)),
        )

        convention_available = jnp.any(compatible_actions)
        explicit_violation_available = jnp.any(violating_actions)
        opportunity = jnp.logical_or(convention_available, explicit_violation_available)

        if chosen_action is None and actions is not None:
            cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
            chosen_action = actions[cur_player_idx]

        followed = jnp.array(False, dtype=jnp.bool_)
        explicit_violation = jnp.array(False, dtype=jnp.bool_)
        if chosen_action is not None:
            chosen_action = jnp.asarray(chosen_action, dtype=jnp.int32)
            followed = compatible_actions[chosen_action]
            explicit_violation = jnp.logical_and(jnp.logical_not(followed), violating_actions[chosen_action])

        not_followed = jnp.logical_and(
            convention_available,
            jnp.logical_and(jnp.logical_not(followed), jnp.logical_not(explicit_violation)),
        )

        return ResolvedConventionClassification(
            compatible_actions=compatible_actions,
            violating_actions=violating_actions,
            followed=followed,
            not_followed=not_followed,
            explicit_violation=explicit_violation,
            convention_available=convention_available,
            explicit_violation_available=explicit_violation_available,
            opportunity=opportunity,
            raw_explicit_violation_cost=explicit_violation.astype(jnp.float32),
            main_clue_available=main_clue_available,
            gtp_configured=jnp.array(gtp_configured, dtype=jnp.bool_),
            chop_configured=jnp.array(self.chop_verifier is not None, dtype=jnp.bool_),
            known_trash_available=known_trash_available,
            diagnostics=diagnostics,
        )

    def _main_clue_semantics(
        self,
        state: Any,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, Any]]:
        """Combine configured main-clue semantic masks before GTP resolution."""

        compatible = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        candidate_violations = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        available = jnp.array(False, dtype=jnp.bool_)
        diagnostics: dict[str, Any] = {}
        if self.play_verifier is not None:
            result = _play_semantic_provider_result(self.play_verifier, state)
            compatible = jnp.logical_or(compatible, result.compatible_actions.astype(jnp.bool_))
            candidate_violations = jnp.logical_or(
                candidate_violations,
                result.candidate_violation_actions.astype(jnp.bool_),
            )
            available = jnp.logical_or(available, result.convention_available.astype(jnp.bool_))
            diagnostics.update(result.diagnostics)
        if self.critical_save_verifier is not None:
            result = _critical_save_semantic_provider_result(self.critical_save_verifier, state)
            compatible = jnp.logical_or(compatible, result.compatible_actions)
            candidate_violations = jnp.logical_or(candidate_violations, result.candidate_violation_actions)
            available = jnp.logical_or(available, result.convention_available)
            diagnostics.update(result.diagnostics)
        if self.five_save_verifier is not None:
            result = _five_save_semantic_provider_result(self.five_save_verifier, state)
            compatible = jnp.logical_or(compatible, result.compatible_actions)
            candidate_violations = jnp.logical_or(candidate_violations, result.candidate_violation_actions)
            available = jnp.logical_or(available, result.convention_available)
            diagnostics.update(result.diagnostics)
        if self.two_save_verifier is not None:
            result = _two_save_semantic_provider_result(self.two_save_verifier, state)
            compatible = jnp.logical_or(compatible, result.compatible_actions)
            candidate_violations = jnp.logical_or(candidate_violations, result.candidate_violation_actions)
            available = jnp.logical_or(available, result.convention_available)
            diagnostics.update(result.diagnostics)
        return compatible, candidate_violations, available, diagnostics

    def _main_clue_configured(self) -> bool:
        return (
            self.play_verifier is not None
            or self.critical_save_verifier is not None
            or self.five_save_verifier is not None
            or self.two_save_verifier is not None
        )

    def _discard_actions(
        self,
        state: Any,
        legal_action_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, Any]]:
        compatible = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        violating = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        known_trash_available = jnp.array(False, dtype=jnp.bool_)
        diagnostics: dict[str, Any] = {}

        if self.chop_verifier is None:
            return compatible, violating, known_trash_available, diagnostics

        result = _chop_semantic_provider_result(self.chop_verifier, state)
        diagnostics.update(result.diagnostics)
        action_domain = result.action_domain.astype(jnp.bool_)
        legal_discards = jnp.logical_and(legal_action_mask, action_domain)
        known_trash_actions = diagnostics.get("chop_known_trash_actions")
        chop_actions = diagnostics.get("chop_actions")
        if known_trash_actions is not None and chop_actions is not None:
            legal_known_trash_actions = jnp.logical_and(
                jnp.asarray(known_trash_actions, dtype=jnp.bool_),
                legal_discards,
            )
            legal_chop_actions = jnp.logical_and(
                jnp.asarray(chop_actions, dtype=jnp.bool_),
                legal_discards,
            )
            known_trash_available = jnp.any(legal_known_trash_actions)
            chop_available = jnp.logical_and(
                jnp.asarray(
                    diagnostics.get("chop_available", jnp.array(False)),
                    dtype=jnp.bool_,
                ),
                jnp.any(legal_chop_actions),
            )
            compatible = jnp.where(
                known_trash_available,
                legal_known_trash_actions,
                jnp.where(chop_available, legal_chop_actions, compatible),
            )
            discard_rule_available = jnp.logical_or(
                known_trash_available,
                chop_available,
            )
            violating = jnp.where(
                discard_rule_available,
                jnp.logical_and(legal_discards, jnp.logical_not(compatible)),
                jnp.logical_and(
                    result.candidate_violation_actions.astype(jnp.bool_),
                    legal_discards,
                ),
            )
        else:
            compatible = jnp.logical_and(
                result.compatible_actions.astype(jnp.bool_),
                legal_discards,
            )
            violating = jnp.logical_and(
                result.candidate_violation_actions.astype(jnp.bool_),
                legal_discards,
            )
            known_trash_available = jnp.asarray(
                diagnostics.get("chop_known_trash_available", jnp.array(False)),
                dtype=jnp.bool_,
            )
        violating = jnp.logical_and(violating, jnp.logical_not(compatible))
        return compatible, violating, known_trash_available, diagnostics

    @staticmethod
    def _verifiers_from_conventions(
        conventions: Sequence[str],
        *,
        play_verifier: Any | None,
        critical_save_verifier: Any | None,
        five_save_verifier: Any | None,
        two_save_verifier: Any | None,
        gtp_verifier: Any | None,
        chop_verifier: Any | None,
    ) -> tuple[Any | None, Any | None, Any | None, Any | None, Any | None, Any | None]:
        for convention in conventions:
            if convention == "prompt":
                raise ValueError("prompt is out of scope for resolved convention classifier v1")
            if convention == "play":
                play_verifier = play_verifier or PlayConventionVerifier()
            elif convention == "critical_save":
                critical_save_verifier = critical_save_verifier or CriticalSaveConventionVerifier()
            elif convention == "5save":
                five_save_verifier = five_save_verifier or FiveSaveConventionVerifier()
            elif convention == "2save":
                two_save_verifier = two_save_verifier or TwoSaveConventionVerifier()
            elif convention == "gtp":
                gtp_verifier = gtp_verifier or GTPConventionVerifier()
            elif convention == "chop":
                chop_verifier = chop_verifier or ChopConventionVerifier()
            else:
                raise ValueError(f"Invalid resolved convention: {convention}")
        return (
            play_verifier,
            critical_save_verifier,
            five_save_verifier,
            two_save_verifier,
            gtp_verifier,
            chop_verifier,
        )


def _play_semantic_provider_result(verifier: Any, state: Any) -> ConventionSemanticProviderResult:
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    compatible = verifier.get_play_hint_action_idxs(state).astype(jnp.bool_)
    if hasattr(verifier, "get_hint_action_idxs"):
        domain = verifier.get_hint_action_idxs(state).astype(jnp.bool_)
    else:
        domain = _range_mask(CLUE_START, CLUE_STOP)
    return ConventionSemanticProviderResult(
        action_domain=domain,
        compatible_actions=compatible,
        candidate_violation_actions=jnp.logical_and(domain, jnp.logical_not(compatible)),
        convention_available=verifier.check_convention_applies(state).astype(jnp.bool_),
        diagnostics={},
    )


def _critical_save_semantic_provider_result(verifier: Any, state: Any) -> ConventionSemanticProviderResult:
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    return _legacy_main_clue_result(
        state,
        verifier.check_convention_applies(state),
        verifier.get_critical_save_hint_action_idxs(state),
    )


def _five_save_semantic_provider_result(verifier: Any, state: Any) -> ConventionSemanticProviderResult:
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    return _legacy_main_clue_result(
        state,
        verifier.check_convention_applies(state),
        verifier.get_5save_hint_action_idxs(state),
    )


def _two_save_semantic_provider_result(verifier: Any, state: Any) -> ConventionSemanticProviderResult:
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    return _legacy_main_clue_result(
        state,
        verifier.check_convention_applies(state),
        verifier.get_2save_hint_action_idxs(state),
    )


def _gtp_semantic_provider_result(verifier: Any, state: Any) -> ConventionSemanticProviderResult:
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    compatible = verifier.get_good_touch_clue_action_idxs(state).astype(jnp.bool_)
    clue_domain = _range_mask(CLUE_START, CLUE_STOP)
    return ConventionSemanticProviderResult(
        action_domain=clue_domain,
        compatible_actions=compatible,
        candidate_violation_actions=jnp.logical_and(
            clue_domain,
            jnp.logical_not(compatible),
        ),
        convention_available=jnp.any(compatible),
        diagnostics={},
    )


def _chop_semantic_provider_result(verifier: Any, state: Any) -> ConventionSemanticProviderResult:
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    discard_domain = verifier.get_discard_action_idxs(state).astype(jnp.bool_)
    known_trash_actions = jnp.logical_and(
        discard_domain,
        verifier.get_discardable_cards_action_idxs(state).astype(jnp.bool_),
    )
    known_trash_available = jnp.any(known_trash_actions)
    chop_actions, chop_index = verifier.get_chop_action_idxs(state)
    chop_actions = jnp.logical_and(discard_domain, chop_actions.astype(jnp.bool_))
    chop_available = jnp.logical_and(
        verifier.check_convention_applies(state).astype(jnp.bool_),
        jnp.any(chop_actions),
    )
    compatible_actions = jnp.where(
        known_trash_available,
        known_trash_actions,
        jnp.where(
            chop_available,
            chop_actions,
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
        ),
    )
    discard_rule_available = jnp.logical_or(known_trash_available, chop_available)
    candidate_violation_actions = jnp.where(
        discard_rule_available,
        jnp.logical_and(discard_domain, jnp.logical_not(compatible_actions)),
        discard_domain,
    )
    return ConventionSemanticProviderResult(
        action_domain=discard_domain,
        compatible_actions=compatible_actions,
        candidate_violation_actions=candidate_violation_actions,
        convention_available=jnp.any(compatible_actions),
        diagnostics={
            "chop_action_domain": discard_domain,
            "chop_compatible_actions": compatible_actions,
            "chop_candidate_violation_actions": candidate_violation_actions,
            "chop_known_trash_actions": known_trash_actions,
            "chop_known_trash_available": known_trash_available,
            "chop_actions": chop_actions,
            "chop_available": chop_available,
            "chop_index": chop_index,
        },
    )


def _legacy_main_clue_result(
    state: Any,
    applies: jnp.ndarray,
    compatible_actions: jnp.ndarray,
) -> ConventionSemanticProviderResult:
    """Adapt legacy save verifiers without expanding their availability scope."""

    del state
    applies = applies.astype(jnp.bool_)
    compatible = jnp.logical_and(applies, compatible_actions.astype(jnp.bool_))
    clue_domain = _range_mask(CLUE_START, CLUE_STOP)
    return ConventionSemanticProviderResult(
        action_domain=clue_domain,
        compatible_actions=compatible,
        candidate_violation_actions=jnp.logical_and(
            applies,
            jnp.logical_and(clue_domain, jnp.logical_not(compatible)),
        ),
        convention_available=jnp.any(compatible),
        diagnostics={},
    )


def _range_mask(start: int, stop: int) -> jnp.ndarray:
    return jnp.zeros(N_ACTIONS, dtype=jnp.bool_).at[start:stop].set(True)
