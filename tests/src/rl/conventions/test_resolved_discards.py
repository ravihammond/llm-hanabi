"""Existing resolved-convention discards scenarios."""

from __future__ import annotations

import jax.numpy as jnp

from .resolved_support import (
    _ChopSemanticProvider,
    _ChopVerifier,
    _PlaySemanticProvider,
    _all_legal,
    _chop_state,
    _mask,
)

from rl.conventions.resolved import (
    ResolvedConventionClassifier,
)
from rl.conventions.chop import (
    ChopConventionVerifier,
)


def test_chop_semantic_provider_drives_resolved_masks() -> None:
    """Resolve discard choices directly from chop-provider masks."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Treat provider masks as authoritative when diagnostics disagree."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Prefer discarding clued known trash over chop."""

    # Build the stated hand or provider scenario before checking its semantic result.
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
    """Keep unclued known trash outside the trash-before-chop rule."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _chop_state(known_trash_slot=2, fireworks_played=(1, 0, 0, 0, 0))

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[0])
    assert not bool(result.compatible_actions[2])
    assert not bool(result.candidate_violation_actions[0])
    assert bool(result.candidate_violation_actions[2])
    assert not bool(result.diagnostics["chop_known_trash_available"])


def test_chop_provider_accepts_chop_when_no_known_trash_exists() -> None:
    """Allow chop when no known-trash discard is available."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _chop_state()

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert bool(result.compatible_actions[0])
    assert not bool(result.candidate_violation_actions[0])
    assert bool(result.candidate_violation_actions[1])
    assert bool(result.convention_available)
    assert not bool(result.diagnostics["chop_known_trash_available"])


def test_chop_provider_marks_discards_violating_when_all_cards_are_clued() -> None:
    """Reject every discard when all cards are clued and none is known trash."""

    # Build the stated hand or provider scenario before checking its semantic result.
    state = _chop_state(clued_slots={0, 1, 2, 3, 4})

    result = ChopConventionVerifier().semantic_provider_result(state)

    assert not bool(result.compatible_actions[0])
    assert bool(result.candidate_violation_actions[0])
    assert not bool(result.convention_available)
    assert not bool(result.diagnostics["chop_available"])


def test_chop_only_non_discard_action_is_missed_opportunity_and_not_a_violation() -> (
    None
):
    """Treat a non-discard choice as a missed chop opportunity."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    classifier = ResolvedConventionClassifier(chop_verifier=ChopConventionVerifier())
    state = _chop_state()

    result = classifier.classify(state, _all_legal(), chosen_action=10)

    assert bool(result.compatible_actions[0])
    assert not bool(result.compatible_actions[10])
    assert not bool(result.violating_actions[10])
    assert not bool(result.explicit_violation)
    assert bool(result.not_followed)


def test_chop_and_clue_conventions_keep_action_domains_separate() -> None:
    """Resolve clue and discard domains without cross-domain violations."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Prefer a legal known-trash discard over a legal chop discard."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Allow chop when known-trash discards are illegal."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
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
    """Leave discards neutral when no chop convention is configured."""

    # Set up this convention scenario, then check the public classifier’s masks and flags.
    result = ResolvedConventionClassifier().classify(
        None, _all_legal(), chosen_action=0
    )

    assert not bool(result.compatible_actions[0])
    assert not bool(result.violating_actions[0])
    assert not bool(result.followed)
    assert not bool(result.explicit_violation)
    assert not bool(result.not_followed)
