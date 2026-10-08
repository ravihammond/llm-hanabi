# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build completed HSM focus calculations shared with snapshot rendering tests."""

from types import SimpleNamespace
import jax.numpy as jnp
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import rule_hierarchy


def _boundary_views() -> SimpleNamespace:
    """Build actor alternatives alongside foreign and inactive interpretations.

    Returns:
        Current card evidence for one game with four observer interpretations.
    """
    # The two actor alternatives disagree about focus, not physical hand order.
    hand_shape = (1, 4, 2, 5)
    empty_hands = jnp.zeros(hand_shape, dtype=jnp.uint32)
    conditions = hsm_types.ConditionalFinesseProjection(
        card_ids=jnp.full((1, 4, 2, 1), -1, dtype=jnp.int8),
        identity_masks=jnp.zeros((1, 4, 2, 1), dtype=jnp.uint32),
        blocker_card_ids=jnp.full((1, 4, 2, 1), -1, dtype=jnp.int8),
    )
    notes = SimpleNamespace(
        masks=jnp.zeros((*hand_shape, hsm_types.NUM_CARD_NOTES), jnp.uint32),
        ready_masks=jnp.zeros((*hand_shape, 3), dtype=jnp.uint32),
        redundancy_possible_masks=empty_hands,
        redundancy_useful_masks=empty_hands,
        supported_positive_masks=empty_hands,
    )
    # These empty conditions have no supplying route or recipient focus.
    route_state = SimpleNamespace(
        route_focus_card_id=jnp.full((1, 1), -1, dtype=jnp.int8)
    )
    return SimpleNamespace(
        grounding=SimpleNamespace(program=SimpleNamespace(state=route_state)),
        variant_active=jnp.array([[True, True, True, False]]),
        outer_observer=jnp.array([[0, 0, 1, 0]], dtype=jnp.int8),
        subject_player=jnp.zeros((1, 4), dtype=jnp.int8),
        hand_card_ids=jnp.broadcast_to(
            jnp.array([[[9, 2, 0, 1, 3], [4, 5, 6, 7, 8]]], jnp.int8), hand_shape
        ),
        gotten=jnp.zeros((1, 4, hsm_types.MAX_CARDS), dtype=jnp.bool_),
        literal_grounded_masks=empty_hands,
        semantic_identity_masks=empty_hands,
        literal_trash_masks=empty_hands,
        card_notes=notes,
        conditional_finesses=conditions,
        early_game=jnp.ones((1, 4), dtype=jnp.bool_),
        observation_masks=None,
    )


def _completed_clue_analysis() -> SimpleNamespace:
    """Supply completed clue checks without inventing connection meanings.

    Returns:
        Empty clue outcomes for the four synthetic observer interpretations.
    """
    # Focus reporting does not require any Play or Save interpretation to win.
    identities = jnp.zeros((4, 25), dtype=jnp.bool_)
    plan = SimpleNamespace(
        valid=identities,
        prerequisite_kinds=jnp.zeros((4, 25, 1), dtype=jnp.int8),
        prerequisite_count=jnp.zeros((4, 25), dtype=jnp.int8),
    )
    return SimpleNamespace(
        connection_plan=plan,
        direct_play_lanes=identities,
        connection_lanes=identities,
        good_touch=SimpleNamespace(
            focus_good=jnp.zeros((4,), dtype=jnp.bool_),
            focus_bad=jnp.zeros((4,), dtype=jnp.bool_),
            side_bad_by_card=jnp.zeros((4, 5), dtype=jnp.bool_),
        ),
        side_bad_save_override=jnp.zeros((4,), dtype=jnp.bool_),
        save=SimpleNamespace(
            five_save=identities, two_save=identities, critical_save=identities
        ),
    )


def _completed_focus_work() -> SimpleNamespace:
    """Assemble completed checks whose focus IDs run opposite to hand slots.

    Returns:
        Work accepted by the production profiler evidence projection.
    """
    views = _boundary_views()

    # IDs nine and two occupy slots zero and one, respectively. Taking maxima
    # independently would incorrectly attach ID nine to slot one.
    pre = SimpleNamespace(
        active=views.variant_active.reshape(4),
        focus_card_id=jnp.array([9, 2, 6, 4], dtype=jnp.int8),
        action_kind=jnp.full((4,), int(hsm_types.ActionKind.REVEAL_COLOR)),
        card_id=jnp.full((4,), -1, dtype=jnp.int8),
        target_player=jnp.zeros((4,), dtype=jnp.int8),
        view=SimpleNamespace(
            outer_observer=views.outer_observer.reshape(4),
            subject_player=views.subject_player.reshape(4),
            hand_card_ids=views.hand_card_ids.reshape(4, 2, 5),
        ),
    )
    rules = jnp.zeros((4, len(rule_hierarchy.RuleKind)), dtype=jnp.bool_)
    actions = jnp.zeros((1, 1), dtype=jnp.bool_)
    return SimpleNamespace(
        views=views,
        shape=(1, 1, 4),
        variants=SimpleNamespace(
            pre=pre,
            analysis=_completed_clue_analysis(),
            rule_follows=rules,
            rule_violations=rules,
            play_reasons=SimpleNamespace(
                good_touch_playable=jnp.zeros((4,), dtype=jnp.bool_),
                known_playable=jnp.zeros((4,), dtype=jnp.bool_),
            ),
        ),
        result=hsm_types.HSMClassification(actions, actions, actions),
        discard=SimpleNamespace(
            known_trash=actions,
            chop=actions,
            known_trash_by_card=jnp.zeros((1, 2, 5), dtype=jnp.bool_),
            trash_before_chop=actions,
        ),
        minimum_value=actions,
        actions_available=jnp.zeros((1,), dtype=jnp.bool_),
        response=SimpleNamespace(
            required_finesse_card_ids=jnp.full((1, 4, 5), -1, dtype=jnp.int8),
            finesse_card_id=jnp.full((1, 4), -1, dtype=jnp.int8),
        ),
    )
