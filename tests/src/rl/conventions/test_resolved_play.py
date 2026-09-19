"""Existing resolved-convention play scenarios."""

from __future__ import annotations


from .resolved_support import (
    _InspectablePlayVerifier,
    _PlaySemanticProvider,
    _all_legal,
    _play_state,
)

from rl.conventions.resolved import (
    ResolvedConventionClassifier,
)
from rl.conventions.play import (
    PlayConventionVerifier,
)


def test_play_verifier_exposes_semantic_provider_result() -> None:
    """Expose play compatibility and violations through the provider contract."""

    # Build the stated hand or provider scenario before checking its semantic result.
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


def test_play_semantic_provider_drives_play_only_followed_and_violation_masks() -> None:
    """Resolve play choices directly from provider masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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


def test_play_semantic_provider_marks_non_clue_as_missed_opportunity() -> None:
    """Report a non-clue choice as a missed available play clue."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Carry play-provider diagnostics through classification."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Base real play-clue compatibility on the focused card."""

    # Build the stated hand or provider scenario before checking its semantic result.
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


def test_play_only_non_play_clue_violates_even_when_no_play_clue_available() -> None:
    """Keep the play-clue domain strict without an available play clue."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
