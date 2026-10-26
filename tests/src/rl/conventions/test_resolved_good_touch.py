"""Existing resolved-convention good touch scenarios."""

from __future__ import annotations


from .resolved_support import (
    _GTPSemanticProvider,
    _PlaySemanticProvider,
    _all_legal,
    _critical_save_state,
)

from rl.conventions.resolved import (
    ResolvedConventionClassifier,
)
from rl.conventions.gtp import (
    GTPConventionVerifier,
)


def test_gtp_verifier_exposes_semantic_provider_result() -> None:
    """Expose good-touch compatibility through the semantic contract."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject touching a card whose rank has already been played."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject a clue that touches duplicate card identities."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject touching a duplicate of an already clued card."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject touching a duplicate of a partially clued card."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject touching a card blocked by a missing lower rank."""

    # Build the stated hand or provider scenario before checking its semantic result.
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


def test_gtp_bad_main_clue_is_explicit_violation() -> None:
    """Reject a main clue that fails good-touch requirements."""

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
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert not bool(result.followed)
    assert not bool(result.not_followed)


def test_gtp_bad_clue_is_violation_even_without_positive_clue_convention() -> None:
    """Reject bad touch even when no positive clue family is configured."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Resolve good-touch-only choices directly from provider masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Let good-touch incompatibility veto an otherwise valid play clue."""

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
    )

    result = classifier.classify(None, _all_legal(), chosen_action=10)

    assert not bool(result.compatible_actions[10])
    assert bool(result.violating_actions[10])
    assert bool(result.explicit_violation)
    assert result.raw_explicit_violation_cost == 1.0


def test_gtp_only_non_clue_action_is_missed_opportunity_when_good_touch_available() -> (
    None
):
    """Report a non-clue choice as a missed available good-touch clue."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
