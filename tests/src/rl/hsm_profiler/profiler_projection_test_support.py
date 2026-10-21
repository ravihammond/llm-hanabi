# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Supply typed completed diagnostics to the canonical snapshot projection."""

import numpy as np

from rl.conventions.h_group import hsm_types, profiler_evidence, rule_hierarchy
from rl.conventions.h_group.inspection_boundary import BoundaryCompleteness


def _boundary_fields(topology) -> dict:
    """Supply broad card possibilities without inventing convention meanings.

    Args:
        topology: Standard player and hand geometry for this projection fixture.

    Returns:
        Declared boundary diagnostic fields containing no conditional evidence.
    """
    # Original occupied cards can be unknown without carrying a positive role.
    shape = (1, topology.num_players, topology.hand_size)
    notes = np.zeros(shape + (hsm_types.NUM_CARD_NOTES,), np.uint32)
    notes[..., int(hsm_types.CardNoteKind.GROUNDED)] = hsm_types.FULL_IDENTITY_MASK
    pair_shape = shape + shape[1:]
    return {
        "card_note_masks": notes,
        "ready_masks": np.zeros(shape + (3,), np.uint32),
        "known_trash_by_card": np.zeros(shape, bool),
        "note_identities": np.zeros(shape, np.uint32),
        "predicted_note_masks": np.zeros(shape, np.uint32),
        "predicted_note_kinds": np.zeros(shape, np.uint8),
        "observer_sees_trash": np.zeros(shape, bool),
        "observed_finesse_masks": np.zeros(shape, np.uint32),
        "conditional_finesses": hsm_types.ConditionalFinesseProjection(
            np.full(pair_shape, -1, np.int32),
            np.zeros(pair_shape, np.uint32),
            np.full(pair_shape, -1, np.int32),
        ),
        "early_game_active": np.asarray([True]),
        "actions_available": np.asarray([False]),
        "required_finesse_card_ids": np.full((1, topology.hand_size), -1, np.int32),
        "prioritized_finesse_card_id": np.asarray([-1], np.int32),
    }


def _complete_fields(topology) -> profiler_evidence.ProfileCompleteness:
    """Supply complete status separately from empty convention categories.

    Args:
        topology: Standard player, hand and full action geometry.

    Returns:
        Actual completeness records certifying every supplied projection field.
    """
    # Empty meanings here are explicit adapter inputs, not failed calculations.
    cards = np.ones((1, topology.num_players, topology.hand_size), bool)
    boundary = BoundaryCompleteness(
        np.ones(cards.shape + (hsm_types.NUM_CARD_NOTES,), bool),
        np.ones(cards.shape + (3,), bool), cards, cards, cards, cards,
        np.ones(1, bool),
    )
    rules = np.ones((1, topology.action_count, len(rule_hierarchy.RuleKind)), bool)
    return profiler_evidence.ProfileCompleteness(
        rules, rules,
        np.ones((1, topology.action_count, len(profiler_evidence.ACTION_FACT_NAMES)), bool),
        np.ones((1, topology.action_count, 5), bool),
        np.ones((1, topology.action_count, 3), bool), boundary, np.ones(1, bool),
    )


def projection_profile(topology) -> profiler_evidence.ProfiledClassification:
    """Build declared diagnostics for adapter tests without invoking an HSM solver.

    Args:
        topology: Standard player, hand and full action geometry.

    Returns:
        Actual current result and evidence records with empty supplied meanings.
    """
    # Each action field owns its own array so changing one premise cannot alter another.
    actions = np.zeros((1, topology.action_count), bool)
    rules = np.zeros(actions.shape + (len(rule_hierarchy.RuleKind),), bool)
    references = np.full(actions.shape + (1,), -1, np.int32)
    evidence = profiler_evidence.ProfilerEvidence(
        **{name: actions.copy() for name in profiler_evidence.ACTION_FACT_NAMES},
        rule_follows=rules, rule_violations=rules.copy(),
        focus_card_ids=references, focus_bad_touch_card_ids=references.copy(),
        side_bad_touch_card_ids=np.full(actions.shape + (topology.hand_size,), -1, np.int32),
        meaning_identities=profiler_evidence.ClueMeaningMasks(*(
            np.zeros(actions.shape, np.uint32) for _ in range(5)
        )),
        capacity_overflow=actions.copy(), completeness=_complete_fields(topology),
        **_boundary_fields(topology),
    )

    # Classification values are supplied premises; projection must preserve them.
    result = hsm_types.HSMClassification(*(
        actions.copy() for _ in range(4)
    ))
    return profiler_evidence.ProfiledClassification(result, evidence)
