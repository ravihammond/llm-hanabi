"""Doc-derived scenario builders for Milestone 3 H-Group tests.

Each builder here produces a ready-to-assert result from a single clue
transition driven through the real env and the full ``update_hgroup_state``
path. Scenarios are grounded in actual env states; any semantic-state mutation
needed to set up a particular doc case is applied explicitly and annotated.

All helpers return named tuples or dataclasses whose fields document what is
expected. Tests should assert directly on these expected values rather than
re-deriving them from the scenario state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    initialize_hgroup_state,
    update_hgroup_state,
)
from src.obl.obl_train.conventions.h_group.transition import extract_public_transition
from src.obl.obl_train.conventions.h_group.types import (
    FamilyKind,
    HGroupConfig,
    HGroupState,
    NULL_CARD_ID,
    ResolvedState,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    StepCase,
    build_legal_deck_from_prefix,
    choose_first_legal_hint_action,
    current_player,
    make_step_case,
)


@dataclass(frozen=True)
class CluedScenario:
    """A fully resolved clue scenario ready for assertion.

    Attributes:
        pre_case: The ``StepCase`` immediately before the clue action.
        post_case: The ``StepCase`` immediately after the clue action.
        pre_registry: The ``CardRegistry`` before the clue.
        post_registry: The ``CardRegistry`` after the clue.
        pre_hgroup: The ``HGroupState`` before the clue.
        post_hgroup: The ``HGroupState`` after the clue (with family rows).
        config: The ``HGroupConfig`` for this scenario.
        clue_action_id: The encoded clue action that was taken.
        clue_target: The seat that received the clue.
        focus_card_id: The stable card id of the focused card, or
            ``NULL_CARD_ID`` if focus could not be resolved.
    """

    pre_case: StepCase
    post_case: StepCase
    pre_registry: CardRegistry
    post_registry: CardRegistry
    pre_hgroup: HGroupState
    post_hgroup: HGroupState
    config: HGroupConfig
    clue_action_id: int
    clue_target: int
    focus_card_id: int


def _make_hgroup_config(case: StepCase, deck_size: int = 50) -> HGroupConfig:
    """Return the H-Group config for a ``StepCase``."""
    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def _active_family_kinds_for_card(
    hgroup_state: HGroupState,
    observer_index: int,
    card_id: int,
) -> list[FamilyKind]:
    """Return a list of active FamilyKind values for a given card and observer."""
    families = hgroup_state.observers.families
    active = np.asarray(families.active[observer_index])
    resolved = np.asarray(families.resolved_state[observer_index]) == int(ResolvedState.ACTIVE)
    keep = active & resolved
    kinds = np.asarray(families.family_kind[observer_index])
    card_ids_arr = np.asarray(families.card_id[observer_index])
    result: list[FamilyKind] = []
    for row_idx in range(hgroup_state.config.family_capacity):
        if not keep[row_idx]:
            continue
        if int(card_ids_arr[row_idx]) == card_id:
            result.append(FamilyKind(int(kinds[row_idx])))
    return result


def make_first_hint_scenario(*, num_players: int) -> CluedScenario:
    """Return a clue scenario where the first actor gives the first legal hint.

    The hint is issued before any play, discard, or semantic state is present,
    so the resulting state is the minimal focused-card clue scenario.

    Args:
        num_players: Number of players at the table (2–5).

    Returns:
        A ``CluedScenario`` ready for note-projection and family-row assertions.
    """
    case = make_step_case(num_players=num_players)
    config = _make_hgroup_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    pre_hgroup = initialize_hgroup_state(case.state, registry, config)

    clue_action_id = choose_first_legal_hint_action(case)
    post_case, transition = case.step(clue_action_id)
    post_registry = registry.apply_transition(transition)
    post_hgroup = update_hgroup_state(
        pre_hgroup,
        registry,
        transition,
        post_case.state,
        post_registry,
    )

    # Read the focus card id from the action trace (set during public-state update).
    turn_index = int(pre_hgroup.public.turn_index)
    focus_card_id = int(np.asarray(post_hgroup.public.action_trace_focus_card_id)[turn_index])
    clue_target = int(np.asarray(post_hgroup.public.action_trace_target)[turn_index])

    return CluedScenario(
        pre_case=case,
        post_case=post_case,
        pre_registry=registry,
        post_registry=post_registry,
        pre_hgroup=pre_hgroup,
        post_hgroup=post_hgroup,
        config=config,
        clue_action_id=clue_action_id,
        clue_target=clue_target,
        focus_card_id=focus_card_id,
    )


def make_rank5_chop_clue_scenario(*, num_players: int) -> CluedScenario:
    """Return a scenario where a rank-5 clue is given on the target's chop card.

    Uses a deck where player 1's slot-0 card (the chop) is a 5, and player 0
    gives a rank-5 hint targeting player 1. This is the canonical 5-save setup.

    Args:
        num_players: Number of players at the table.

    Returns:
        A ``CluedScenario`` where the focused card should receive a
        ``FamilyKind.FIVE_SAVE`` family row.
    """
    layout = make_step_case(num_players=num_players).layout
    # Build a deck where player 1's first card (slot 0, the chop) is a rank-4 card
    # (rank index 4 = rank 5 in human display). Player 0's cards are arbitrary.
    p1_chop_5 = (0, 4)   # color=0 rank=4 → Red 5
    if num_players == 2:
        # P0 hand: 5 cards with various identities; P1 slot-0 must be a 5.
        hand_cards = [
            [(1, 0), (2, 0), (3, 0), (4, 0), (0, 1)],  # player 0
            [p1_chop_5, (1, 1), (2, 1), (3, 1), (4, 1)],  # player 1: chop = slot 0 = Red 5
        ]
    elif num_players == 3:
        hand_cards = [
            [(1, 0), (2, 0), (3, 0), (4, 0), (0, 1)],
            [p1_chop_5, (1, 1), (2, 1), (3, 1), (4, 1)],
            [(0, 2), (1, 2), (2, 2), (3, 2), (4, 2)],
        ]
    else:
        # 4/5 players: 4 cards per hand
        hand_cards = [
            [(1, 0), (2, 0), (3, 0), (4, 0)],
            [p1_chop_5, (1, 1), (2, 1), (3, 1)],
        ] + [[(0, i), (1, i), (2, i), (3, i)] for i in range(2, num_players)]

    case = make_step_case(num_players=num_players, hand_cards=hand_cards)
    config = _make_hgroup_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    pre_hgroup = initialize_hgroup_state(case.state, registry, config)

    # Player 0 is the current player. Find the rank-5 hint action targeting player 1.
    codec = case.codec
    legal_moves = np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[0]])

    rank5_action: Optional[int] = None
    for relative_target in range(1, num_players):
        action_id = codec.encode_rank_hint(relative_target=relative_target, rank_index=4)
        if legal_moves[action_id]:
            rank5_action = action_id
            break

    if rank5_action is None:
        raise ValueError("Could not find a legal rank-5 hint action for this scenario.")

    post_case, transition = case.step(rank5_action)
    post_registry = registry.apply_transition(transition)
    post_hgroup = update_hgroup_state(
        pre_hgroup,
        registry,
        transition,
        post_case.state,
        post_registry,
    )

    turn_index = int(pre_hgroup.public.turn_index)
    focus_card_id = int(np.asarray(post_hgroup.public.action_trace_focus_card_id)[turn_index])
    clue_target = int(np.asarray(post_hgroup.public.action_trace_target)[turn_index])

    return CluedScenario(
        pre_case=case,
        post_case=post_case,
        pre_registry=registry,
        post_registry=post_registry,
        pre_hgroup=pre_hgroup,
        post_hgroup=post_hgroup,
        config=config,
        clue_action_id=rank5_action,
        clue_target=clue_target,
        focus_card_id=focus_card_id,
    )
