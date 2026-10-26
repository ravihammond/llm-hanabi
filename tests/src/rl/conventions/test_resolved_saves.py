"""Existing resolved-convention saves scenarios."""

from __future__ import annotations


from .resolved_support import (
    _CriticalSaveSemanticProvider,
    _FiveSaveSemanticProvider,
    _TwoSaveSemanticProvider,
    _all_legal,
    _critical_save_state,
)

from rl.conventions.resolved import (
    ResolvedConventionClassifier,
)
from rl.conventions.play import (
    PlayConventionVerifier,
)
from rl.conventions.save import (
    CriticalSaveConventionVerifier,
    FiveSaveConventionVerifier,
    TwoSaveConventionVerifier,
)


def test_critical_save_provider_accepts_playable_critical_chop_card() -> None:
    """Allow a critical save when the chop card is already playable."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Allow color and rank saves of a nonplayable critical chop card."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _critical_save_state(chop_card=(0, 1))

    result = CriticalSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[10])
    assert bool(result.compatible_actions[16])
    assert not bool(result.candidate_violation_actions[10])
    assert not bool(result.candidate_violation_actions[16])
    assert bool(result.convention_available)


def test_critical_save_provider_excludes_rank_five_chop_card() -> None:
    """Keep rank-five cards outside the critical-save provider."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = CriticalSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[10])
    assert not bool(result.compatible_actions[19])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.candidate_violation_actions[19])
    assert not bool(result.convention_available)


def test_five_save_provider_accepts_rank_five_chop_clue() -> None:
    """Allow a rank-five clue that saves the chop card."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = FiveSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.action_domain[19])
    assert bool(result.compatible_actions[19])
    assert not bool(result.candidate_violation_actions[19])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["five_save_compatible_actions"][19])


def test_five_save_only_color_clue_to_chop_five_is_explicit_violation() -> None:
    """Reject a color clue under the rank-five-save-only convention."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Reject a non-five clue when only rank-five saves are configured."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(
        five_save_verifier=FiveSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=18)

    assert not bool(result.compatible_actions[18])
    assert bool(result.violating_actions[18])
    assert bool(result.explicit_violation)


def test_five_save_non_clue_action_is_missed_opportunity() -> None:
    """Report a non-clue choice as a missed available rank-five save."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(
        five_save_verifier=FiveSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 4), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_five_save_provider_ignores_already_clued_chop_five() -> None:
    """Do not offer a new save for an already clued chop five."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Accept a clue shared by play and rank-five-save conventions."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Resolve critical-save choices directly from provider masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Resolve rank-five-save choices directly from provider masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Allow a rank-two clue that saves the chop card."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert bool(result.action_domain[16])
    assert bool(result.compatible_actions[16])
    assert not bool(result.candidate_violation_actions[16])
    assert bool(result.candidate_violation_actions[10])
    assert bool(result.convention_available)
    assert bool(result.diagnostics["two_save_compatible_actions"][16])


def test_two_save_only_color_clue_to_valid_chop_two_is_explicit_violation() -> None:
    """Reject a color clue under the rank-two-save-only convention."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Reject a non-two clue when only rank-two saves are configured."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(
        two_save_verifier=TwoSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=18)

    assert not bool(result.compatible_actions[18])
    assert bool(result.violating_actions[18])
    assert bool(result.explicit_violation)


def test_two_save_visible_copy_invalidates_rank_two_chop_clue() -> None:
    """Reject a rank-two save when another copy is visible."""

    # Build the stated hand or provider scenario before checking its semantic result.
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


def test_two_save_visible_non_chop_copy_in_other_hand_invalidates_rank_two_chop_clue() -> (
    None
):
    """Reject a rank-two save with a visible non-chop copy in the other hand."""

    # Build the stated hand or provider scenario before checking its semantic result.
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


def test_two_save_visible_double_chop_copy_keeps_rank_two_chop_clue_compatible() -> (
    None
):
    """Allow a rank-two save when both visible copies occupy chop."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject a rank-two save with a fully clued copy in the giver hand."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Reject a rank-two save when the other copy is discarded."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _critical_save_state(chop_card=(0, 1), discard_count=1)

    result = TwoSaveConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[16])
    assert bool(result.candidate_violation_actions[16])
    assert not bool(result.convention_available)


def test_two_save_non_clue_action_is_missed_opportunity() -> None:
    """Report a non-clue choice as a missed available rank-two save."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(
        two_save_verifier=TwoSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1), discard_count=0)

    result = classifier.classify(state, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_play_and_two_save_overlap_is_followed() -> None:
    """Accept a clue shared by play and rank-two-save conventions."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Resolve rank-two-save choices directly from provider masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Reject a non-save clue when only critical saves are configured."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Reject a critical-save clue that does not focus chop."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Report a non-clue choice as a missed available critical save."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(
        critical_save_verifier=CriticalSaveConventionVerifier()
    )
    state = _critical_save_state(chop_card=(0, 1))

    result = classifier.classify(state, _all_legal(), chosen_action=5)

    assert not bool(result.violating_actions[5])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_play_and_critical_save_overlap_is_followed() -> None:
    """Accept a clue shared by play and critical-save conventions."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
