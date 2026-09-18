"""Existing resolved-convention classifier scenarios."""

from __future__ import annotations

import pytest

from .resolved_support import (
    _ChopVerifier,
    _CriticalSaveSemanticProvider,
    _FiveSaveSemanticProvider,
    _GTPSemanticProvider,
    _PlaySemanticProvider,
    _PlayVerifier,
    _TwoSaveSemanticProvider,
    _all_legal,
)

from rl.conventions.resolved import (
    ResolvedConventionClassifier,
)


def test_main_clue_union_prevents_false_cross_family_violation() -> None:
    """Accept a clue supported by either configured main-clue family."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Combine all four main-clue families before judging violations."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Keep a configured clue domain strict when its provider is unavailable."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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


def test_resolved_classifier_rejects_main_clue_verifier_without_semantic_provider() -> (
    None
):
    """Reject a verifier that lacks the required semantic interface."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(
        play_verifier=_PlayVerifier(applies=True, actions={10}),
    )

    with pytest.raises(TypeError, match="semantic_provider_result"):
        classifier.classify(None, _all_legal(), chosen_action=10)


def test_configured_main_clue_domain_is_strict_even_without_provider_candidate_mask() -> (
    None
):
    """Reject incompatible main clues even without provider violation candidates."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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


def test_masks_are_intersected_with_environment_legal_actions() -> None:
    """Exclude illegal actions from both resolved masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Report a neutral choice as a missed available convention."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Leave clues neutral when no clue convention is configured."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    result = ResolvedConventionClassifier().classify(
        None, _all_legal(), chosen_action=10
    )

    assert not bool(result.compatible_actions[10])
    assert not bool(result.violating_actions[10])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)


def test_prompt_is_rejected_for_v1() -> None:
    """Reject prompt in the legacy resolved-classifier configuration."""

    # Ask the public constructor for an unsupported convention and check its diagnostic.
    with pytest.raises(ValueError, match="prompt"):
        ResolvedConventionClassifier(conventions=("prompt",))
