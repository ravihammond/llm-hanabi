from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
from flax import struct

from rl.conventions.chop import ChopConventionVerifier
from rl.conventions.gtp import GTPConventionVerifier
from rl.conventions.play import PlayConventionVerifier
from rl.conventions.save import (
    CriticalSaveConventionVerifier,
    FiveSaveConventionVerifier,
    TwoSaveConventionVerifier,
)
from rl.conventions.semantic import ConventionSemanticProviderResult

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
        """Retain explicit providers and fill configured convention defaults.

        Args:
            conventions: Optional ordered convention names used to fill missing providers.
            play_verifier: Optional provider of play-clue semantics.
            critical_save_verifier: Optional provider of critical-save semantics.
            five_save_verifier: Optional provider of rank-five save semantics.
            two_save_verifier: Optional provider of rank-two save semantics.
            gtp_verifier: Optional provider of good-touch semantics.
            chop_verifier: Optional provider of discard semantics.
        """

        # Fill only missing providers, then retain each provider under its convention owner.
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

        # Resolve clue and discard masks before interpreting the selected action.
        legal_action_mask = legal_action_mask.astype(jnp.bool_)
        (
            compatible_actions,
            violating_actions,
            main_clue_available,
            gtp_configured,
            known_trash_available,
            diagnostics,
        ) = self._resolved_action_masks(state, legal_action_mask)

        convention_available = jnp.any(compatible_actions)
        explicit_violation_available = jnp.any(violating_actions)
        opportunity = jnp.logical_or(convention_available, explicit_violation_available)

        followed, explicit_violation, not_followed = _chosen_action_flags(
            state,
            compatible_actions,
            violating_actions,
            convention_available,
            chosen_action,
            actions,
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

    def _resolved_action_masks(self, state, legal_action_mask):
        """Combine legal clue and discard classifications.

        Args:
            state: Pre-action Hanabi state.
            legal_action_mask: Boolean legal-action mask for the acting player.

        Returns:
            Compatible and violating masks, availability flags, and diagnostics.
        """
        # Accumulate each domain in order, then remove illegal or compatible violations.
        compatible_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        violating_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

        (
            compatible_clues,
            main_clue_violations,
            gtp_violations,
            main_clue_available,
            gtp_configured,
            diagnostics,
        ) = self._resolved_clue_actions(state, legal_action_mask)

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

        return (
            compatible_actions,
            violating_actions,
            main_clue_available,
            gtp_configured,
            known_trash_available,
            diagnostics,
        )

    def _resolved_clue_actions(self, state, legal_action_mask):
        """Resolve main-clue meanings and the optional good-touch restriction.

        Args:
            state: Pre-action Hanabi state.
            legal_action_mask: Boolean legal-action mask for the acting player.

        Returns:
            Clue masks, main-clue availability, good-touch presence, and diagnostics.
        """
        # Restrict provider masks to legal clues before applying good-touch requirements.
        clue_actions = _range_mask(CLUE_START, CLUE_STOP)
        legal_clue_actions = jnp.logical_and(legal_action_mask, clue_actions)

        (
            main_clue_actions,
            main_clue_domain,
            main_clue_candidate_violations,
            main_clue_available,
            diagnostics,
        ) = self._main_clue_semantics(state)
        main_clue_actions = jnp.logical_and(main_clue_actions, legal_clue_actions)
        main_clue_domain = jnp.logical_and(main_clue_domain, legal_clue_actions)
        main_clue_candidate_violations = jnp.logical_and(
            main_clue_candidate_violations,
            legal_clue_actions,
        )
        main_clue_available = jnp.any(main_clue_actions)

        compatible_clues, gtp_violations, gtp_configured = self._apply_good_touch(
            state, main_clue_actions, legal_clue_actions, diagnostics
        )

        strict_main_clue_violations = jnp.where(
            self._main_clue_configured(),
            jnp.logical_and(main_clue_domain, jnp.logical_not(compatible_clues)),
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
        )
        main_clue_violations = jnp.logical_and(
            jnp.logical_or(main_clue_candidate_violations, strict_main_clue_violations),
            jnp.logical_not(compatible_clues),
        )
        return (
            compatible_clues,
            main_clue_violations,
            gtp_violations,
            main_clue_available,
            gtp_configured,
            diagnostics,
        )

    def _apply_good_touch(
        self, state, main_clue_actions, legal_clue_actions, diagnostics
    ):
        """Intersect configured main clues with good-touch compatibility.

        Args:
            state: Pre-action Hanabi state.
            main_clue_actions: Compatible legal clues from play and save providers.
            legal_clue_actions: Environment-legal clue mask.
            diagnostics: Provider diagnostics updated in their existing order.

        Returns:
            Compatible clues, good-touch violations, and provider presence.
        """
        # Without a good-touch provider, retain the main clue masks directly.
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

        return compatible_clues, gtp_violations, gtp_configured

    def _main_clue_semantics(
        self,
        state: Any,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, Any]]:
        """Combine configured main-clue semantic masks before GTP resolution.

        Args:
            state: Pre-action Hanabi state.

        Returns:
            Compatible and domain masks, candidate violations, availability, and
            diagnostics.
        """

        # Accumulate play first, then critical, five, and two saves in the established order.

        compatible = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        domain = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        candidate_violations = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        available = jnp.array(False, dtype=jnp.bool_)
        diagnostics: dict[str, Any] = {}
        if self.play_verifier is not None:
            result = _play_semantic_provider_result(self.play_verifier, state)
            domain = jnp.logical_or(domain, result.action_domain.astype(jnp.bool_))
            compatible = jnp.logical_or(
                compatible, result.compatible_actions.astype(jnp.bool_)
            )
            candidate_violations = jnp.logical_or(
                candidate_violations,
                result.candidate_violation_actions.astype(jnp.bool_),
            )
            available = jnp.logical_or(
                available, result.convention_available.astype(jnp.bool_)
            )
            diagnostics.update(result.diagnostics)
        for verifier, provider in (
            (self.critical_save_verifier, _critical_save_semantic_provider_result),
            (self.five_save_verifier, _five_save_semantic_provider_result),
            (self.two_save_verifier, _two_save_semantic_provider_result),
        ):
            if verifier is not None:
                result = provider(verifier, state)
                domain = jnp.logical_or(domain, result.action_domain.astype(jnp.bool_))
                compatible = jnp.logical_or(compatible, result.compatible_actions)
                candidate_violations = jnp.logical_or(
                    candidate_violations, result.candidate_violation_actions
                )
                available = jnp.logical_or(available, result.convention_available)
                diagnostics.update(result.diagnostics)
        return compatible, domain, candidate_violations, available, diagnostics

    def _main_clue_configured(self) -> bool:
        """Return whether a play or save convention is configured.

        Returns:
            Whether a play or save convention is configured.
        """

        # Treat configured providers as active domains even when no compatible clue exists.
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
        """Resolve legal discard compatibility and known-trash diagnostics.

        Args:
            state: Pre-action Hanabi state.
            legal_action_mask: Environment-legal action mask for the acting player.

        Returns:
            Compatible and violating discard masks, known-trash availability, and
            diagnostics.
        """

        # Leave discards neutral without chop; otherwise restrict provider masks to legal discards.
        compatible = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        violating = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        known_trash_available = jnp.array(False, dtype=jnp.bool_)
        diagnostics: dict[str, Any] = {}

        if self.chop_verifier is None:
            return compatible, violating, known_trash_available, diagnostics

        result = _chop_semantic_provider_result(
            self.chop_verifier,
            state,
            legal_action_mask=legal_action_mask,
        )
        diagnostics.update(result.diagnostics)
        action_domain = result.action_domain.astype(jnp.bool_)
        legal_discards = jnp.logical_and(legal_action_mask, action_domain)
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
        """Fill missing providers for the ordered convention names.

        Args:
            conventions: Optional ordered convention names used to fill missing providers.
            play_verifier: Optional provider of play-clue semantics.
            critical_save_verifier: Optional provider of critical-save semantics.
            five_save_verifier: Optional provider of rank-five save semantics.
            two_save_verifier: Optional provider of rank-two save semantics.
            gtp_verifier: Optional provider of good-touch semantics.
            chop_verifier: Optional provider of discard semantics.

        Returns:
            Play, critical-save, five-save, two-save, good-touch, and chop providers in that
            order.
        """

        # Walk names in configuration order and preserve explicitly supplied providers.
        for convention in conventions:
            if convention == "prompt":
                raise ValueError(
                    "prompt is out of scope for resolved convention classifier v1"
                )
            if convention == "play":
                play_verifier = play_verifier or PlayConventionVerifier()
            elif convention == "critical_save":
                critical_save_verifier = (
                    critical_save_verifier or CriticalSaveConventionVerifier()
                )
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


def _chosen_action_flags(
    state,
    compatible_actions,
    violating_actions,
    convention_available,
    chosen_action,
    actions,
):
    """Classify one selected action using the already resolved masks.

    Args:
        state: Pre-action Hanabi state containing the acting-player indicator.
        compatible_actions: Resolved legal convention-compatible action mask.
        violating_actions: Resolved legal explicit-violation action mask.
        convention_available: Whether any compatible action exists.
        chosen_action: Optional scalar action supplied by the caller.
        actions: Optional per-player actions used when no scalar is supplied.

    Returns:
        Followed, explicit-violation, and missed-opportunity flags.
    """
    # Prefer the explicit scalar; otherwise select the acting player's array entry.
    if chosen_action is None and actions is not None:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        chosen_action = actions[cur_player_idx]

    followed = jnp.array(False, dtype=jnp.bool_)
    explicit_violation = jnp.array(False, dtype=jnp.bool_)
    if chosen_action is not None:
        chosen_action = jnp.asarray(chosen_action, dtype=jnp.int32)
        followed = compatible_actions[chosen_action]
        explicit_violation = jnp.logical_and(
            jnp.logical_not(followed), violating_actions[chosen_action]
        )

    not_followed = jnp.logical_and(
        convention_available,
        jnp.logical_and(jnp.logical_not(followed), jnp.logical_not(explicit_violation)),
    )

    return followed, explicit_violation, not_followed


def _play_semantic_provider_result(
    verifier: Any, state: Any
) -> ConventionSemanticProviderResult:
    """Read the play provider through its semantic contract.

    Args:
        verifier: Configured provider exposing semantic_provider_result.
        state: Pre-action Hanabi state.

    Returns:
        Play convention semantic-provider result.
    """

    # Require the semantic interface before consuming provider masks and diagnostics.
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    raise TypeError("play verifier must expose semantic_provider_result()")


def _critical_save_semantic_provider_result(
    verifier: Any, state: Any
) -> ConventionSemanticProviderResult:
    """Read the critical-save provider through its semantic contract.

    Args:
        verifier: Configured provider exposing semantic_provider_result.
        state: Pre-action Hanabi state.

    Returns:
        Critical-save semantic-provider result.
    """

    # Require the semantic interface before consuming provider masks and diagnostics.
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    raise TypeError("critical-save verifier must expose semantic_provider_result()")


def _five_save_semantic_provider_result(
    verifier: Any, state: Any
) -> ConventionSemanticProviderResult:
    """Read the five-save provider through its semantic contract.

    Args:
        verifier: Configured provider exposing semantic_provider_result.
        state: Pre-action Hanabi state.

    Returns:
        Five-save semantic-provider result.
    """

    # Require the semantic interface before consuming provider masks and diagnostics.
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    raise TypeError("5-save verifier must expose semantic_provider_result()")


def _two_save_semantic_provider_result(
    verifier: Any, state: Any
) -> ConventionSemanticProviderResult:
    """Read the two-save provider through its semantic contract.

    Args:
        verifier: Configured provider exposing semantic_provider_result.
        state: Pre-action Hanabi state.

    Returns:
        Two-save semantic-provider result.
    """

    # Require the semantic interface before consuming provider masks and diagnostics.
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    raise TypeError("2-save verifier must expose semantic_provider_result()")


def _gtp_semantic_provider_result(
    verifier: Any, state: Any
) -> ConventionSemanticProviderResult:
    """Read the good-touch provider through its semantic contract.

    Args:
        verifier: Configured provider exposing semantic_provider_result.
        state: Pre-action Hanabi state.

    Returns:
        Good-touch semantic-provider result.
    """

    # Require the semantic interface before consuming provider masks and diagnostics.
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state)

    raise TypeError("GTP verifier must expose semantic_provider_result()")


def _chop_semantic_provider_result(
    verifier: Any,
    state: Any,
    **kwargs: Any,
) -> ConventionSemanticProviderResult:
    """Read the chop provider through its semantic contract.

    Args:
        verifier: Configured provider exposing semantic_provider_result.
        state: Pre-action Hanabi state.
        **kwargs: Additional provider inputs, including the legal-action mask.

    Returns:
        Chop semantic-provider result.
    """

    # Require the semantic interface before consuming provider masks and diagnostics.
    if hasattr(verifier, "semantic_provider_result"):
        return verifier.semantic_provider_result(state, **kwargs)

    raise TypeError("chop verifier must expose semantic_provider_result()")


def _range_mask(start: int, stop: int) -> jnp.ndarray:
    """Construct a fixed-width mask for a half-open action interval.

    Args:
        start: First action ID included in the mask.
        stop: First action ID excluded from the mask.

    Returns:
        Boolean action mask for the requested half-open interval.
    """

    # Start with no selected actions and enable only the requested interval.
    return jnp.zeros(N_ACTIONS, dtype=jnp.bool_).at[start:stop].set(True)
