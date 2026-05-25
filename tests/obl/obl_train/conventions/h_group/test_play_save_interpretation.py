"""Pure Milestone 3 play-clue and save-family interpretation tests.

This suite drives the new pure rule modules from real environment transitions
and small amounts of explicit preloaded semantic state. It deliberately limits
itself to focused-card semantics and grounded delayed-play branches, matching
the requested Milestone 3 scope.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.families import append_family_row
from src.obl.obl_train.conventions.h_group.rules.focus import resolve_clue_focus
from src.obl.obl_train.conventions.h_group.rules.play_clues import derive_play_clue_masks
from src.obl.obl_train.conventions.h_group.rules.save_clues import derive_save_family_masks
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    initialize_hgroup_state,
    update_hgroup_state,
)
from src.obl.obl_train.conventions.h_group.types import (
    FamilyKind,
    HGroupConfig,
    HGroupState,
    ResolvedState,
    SemanticStrength,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_step_case


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the H-Group config for a deterministic StepCase."""

    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def _identity_index(config: HGroupConfig, color: int, rank: int) -> int:
    """Return the flat identity index for one ``(color, rank)`` pair."""

    return (color * config.num_ranks) + rank


def _mask_from_pairs(config: HGroupConfig, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Return a flat identity mask for the given ``(color, rank)`` pairs."""

    mask = np.zeros(config.num_identities, dtype=bool)
    for color, rank in pairs:
        mask[_identity_index(config, color, rank)] = True
    return mask


def _append_family(
    hgroup_state: HGroupState,
    *,
    observer_index: int,
    card_id: int,
    family_kind: FamilyKind,
    identities: list[tuple[int, int]],
) -> HGroupState:
    """Return a copy of ``hgroup_state`` with one active family row appended."""

    families, fault, _ = append_family_row(
        hgroup_state.observers.families,
        observer=observer_index,
        fault=hgroup_state.fault,
        turn_index=int(hgroup_state.public.turn_index),
        card_id=card_id,
        family_kind=int(family_kind),
        identity_mask=_mask_from_pairs(hgroup_state.config, identities),
        source_bundle_id=0,
        strength=int(SemanticStrength.HARD),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    observers = replace(hgroup_state.observers, families=families)
    return replace(hgroup_state, observers=observers, fault=fault)


def _with_public_board(
    hgroup_state: HGroupState,
    *,
    fireworks: tuple[int, ...],
    discard_counts: np.ndarray | None = None,
) -> HGroupState:
    """Return a copy of ``hgroup_state`` with the requested public board state."""

    public = replace(
        hgroup_state.public,
        fireworks=np.asarray(fireworks, dtype=np.int32),
        discard_counts=(
            np.asarray(discard_counts, dtype=np.int32)
            if discard_counts is not None
            else hgroup_state.public.discard_counts
        ),
    )
    return replace(hgroup_state, public=public)


def _with_positive_clues(
    hgroup_state: HGroupState,
    *,
    player_index: int,
    slots: tuple[int, ...],
) -> HGroupState:
    """Return a copy of ``hgroup_state`` with specific slots marked as clued."""

    clue_mask = np.asarray(hgroup_state.public.card_has_positive_clue).copy()
    for slot in slots:
        card_id = int(hgroup_state.public.slot_card_ids[player_index, slot])
        clue_mask[card_id] = True
    return replace(
        hgroup_state,
        public=replace(hgroup_state.public, card_has_positive_clue=clue_mask),
    )


def _step_hint(case, registry, hgroup_state, action_id):
    """Step one hint and return pre-state focus metadata plus the post-state."""

    next_case, transition = case.step(action_id)
    next_registry = registry.apply_transition(transition)
    next_state = update_hgroup_state(
        hgroup_state,
        registry,
        transition,
        next_case.state,
        next_registry,
    )
    focus = resolve_clue_focus(hgroup_state.public, transition.hint)
    observer_index = transition.hint.target_player
    focused_base_domain = np.asarray(
        next_state.observers.base_possible[observer_index, focus.focus_card_id]
    )
    return next_case, next_registry, next_state, focus, observer_index, focused_base_domain


def test_direct_play_color_clue_matches_play_clues_doc_example() -> None:
    """A simple color play clue should emit only the directly playable identity."""

    hand_cards = (
        ((0, 4), (1, 4), (2, 4), (3, 4), (4, 4)),
        ((1, 1), (0, 1), (3, 1), (2, 1), (4, 1)),
    )
    case = make_step_case(
        num_players=2,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_public_board(hgroup_state, fireworks=(5, 3, 2, 2, 1))

    action_id = case.codec.encode_color_hint(relative_target=1, color_index=4)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "color",
        4,
        focused_base_domain,
    )

    assert np.array_equal(
        interpretation.direct_play_mask,
        _mask_from_pairs(config, [(4, 1)]),
    )
    assert np.count_nonzero(interpretation.delayed_play_mask) == 0


def test_direct_rank_play_clue_matches_play_clues_doc_example() -> None:
    """A rank clue should emit all directly playable matching identities."""

    hand_cards = (
        ((0, 4), (1, 4), (2, 4), (3, 4), (4, 4)),
        ((0, 3), (1, 3), (2, 3), (3, 3), (4, 3)),
    )
    case = make_step_case(
        num_players=2,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_public_board(hgroup_state, fireworks=(3, 4, 3, 2, 3))

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=3)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        3,
        focused_base_domain,
    )

    assert np.array_equal(
        interpretation.direct_play_mask,
        _mask_from_pairs(config, [(0, 3), (2, 3), (4, 3)]),
    )
    assert np.count_nonzero(interpretation.delayed_play_mask) == 0


def test_delayed_play_color_clue_matches_delayed_play_doc_example() -> None:
    """A grounded delayed-play clue should emit only the delayed identity."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((4, 0), (4, 1), (4, 2), (4, 3)),
        ((4, 0), (0, 2), (1, 2), (2, 2)),
        ((3, 4), (4, 4), (0, 1), (1, 1)),
    )
    case = make_step_case(
        num_players=4,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_public_board(hgroup_state, fireworks=(1, 4, 4, 3, 2))

    action_id = case.codec.encode_color_hint(relative_target=2, color_index=0)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )
    support_card_id = int(next_state.public.slot_card_ids[3, 2])
    next_state = _append_family(
        next_state,
        observer_index=observer_index,
        card_id=support_card_id,
        family_kind=FamilyKind.PLAY,
        identities=[(0, 1)],
    )

    interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "color",
        0,
        focused_base_domain,
    )

    assert np.count_nonzero(interpretation.direct_play_mask) == 0
    assert np.array_equal(
        interpretation.delayed_play_mask,
        _mask_from_pairs(config, [(0, 2)]),
    )
    assert interpretation.delayed_support_card_ids == (support_card_id,)


def test_incomplete_delay_chain_does_not_emit_delayed_play() -> None:
    """A missing connecting rank must suppress the delayed branch."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
        ((0, 0), (2, 0), (4, 4), (1, 4), (3, 4)),
    )
    case = make_step_case(
        num_players=3,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_public_board(hgroup_state, fireworks=(0, 1, 0, 2, 2))

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=2)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )
    support_card_id = int(next_state.public.slot_card_ids[2, 0])
    next_state = _append_family(
        next_state,
        observer_index=observer_index,
        card_id=support_card_id,
        family_kind=FamilyKind.PLAY,
        identities=[(0, 0), (2, 0)],
    )

    interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        2,
        focused_base_domain,
    )

    assert np.array_equal(
        interpretation.direct_play_mask,
        _mask_from_pairs(config, [(4, 2), (3, 2)]),
    )
    assert np.count_nonzero(interpretation.delayed_play_mask) == 0


def test_mixed_direct_and_delayed_rank_clue_matches_delayed_play_doc_example() -> None:
    """A rank clue can simultaneously carry direct and delayed play branches."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 3), (1, 3), (2, 3), (3, 3)),
        ((0, 0), (1, 1), (1, 2), (2, 4)),
        ((4, 4), (2, 1), (3, 0), (4, 2)),
    )
    case = make_step_case(
        num_players=4,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_public_board(hgroup_state, fireworks=(3, 1, 0, 3, 2))

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=3)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )
    next_state = _append_family(
        next_state,
        observer_index=observer_index,
        card_id=int(next_state.public.slot_card_ids[2, 1]),
        family_kind=FamilyKind.PLAY,
        identities=[(1, 1)],
    )
    next_state = _append_family(
        next_state,
        observer_index=observer_index,
        card_id=int(next_state.public.slot_card_ids[2, 2]),
        family_kind=FamilyKind.DELAYED_PLAY,
        identities=[(1, 2)],
    )
    next_state = _append_family(
        next_state,
        observer_index=observer_index,
        card_id=int(next_state.public.slot_card_ids[3, 3]),
        family_kind=FamilyKind.PLAY,
        identities=[(4, 2)],
    )

    interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        3,
        focused_base_domain,
    )

    assert np.array_equal(
        interpretation.direct_play_mask,
        _mask_from_pairs(config, [(0, 3), (3, 3)]),
    )
    assert np.array_equal(
        interpretation.delayed_play_mask,
        _mask_from_pairs(config, [(1, 3), (4, 3)]),
    )


def test_rank_five_clue_on_chop_emits_pure_five_save() -> None:
    """A rank-5 chop clue should emit only the 5-save family."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 4), (1, 1), (2, 1), (3, 1), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=4)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    interpretation = derive_save_family_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        4,
        focused_base_domain,
    )

    assert np.array_equal(
        interpretation.five_save_mask,
        _mask_from_pairs(config, [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]),
    )
    assert np.count_nonzero(interpretation.two_save_mask) == 0
    assert np.count_nonzero(interpretation.critical_save_mask) == 0


def test_rank_two_chop_clue_preserves_play_and_two_save_ambiguity() -> None:
    """A chop-focused rank-2 clue can simultaneously mean play, delay, and 2-save."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((1, 1), (1, 4), (2, 4), (3, 4), (4, 0)),
        ((0, 4), (3, 2), (2, 3), (1, 3), (3, 3)),
    )
    case = make_step_case(
        num_players=3,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_public_board(hgroup_state, fireworks=(0, 1, 2, 0, 0))
    play_card_id = int(hgroup_state.public.slot_card_ids[1, 4])
    hgroup_state = _append_family(
        hgroup_state,
        observer_index=1,
        card_id=play_card_id,
        family_kind=FamilyKind.PLAY,
        identities=[(0, 0), (3, 0), (4, 0)],
    )

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=1)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    play_interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        1,
        focused_base_domain,
    )
    save_interpretation = derive_save_family_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        1,
        focused_base_domain,
    )

    assert np.array_equal(
        play_interpretation.direct_play_mask,
        _mask_from_pairs(config, [(1, 1)]),
    )
    assert np.array_equal(
        play_interpretation.delayed_play_mask,
        _mask_from_pairs(config, [(0, 1), (3, 1), (4, 1)]),
    )
    assert np.array_equal(
        save_interpretation.two_save_mask,
        _mask_from_pairs(config, [(0, 1), (3, 1), (4, 1)]),
    )


def test_visible_duplicate_two_invalidates_two_save_until_double_chop_exception() -> None:
    """Visible duplicate 2s must block 2-save unless the duplicate is also on chop."""

    blocked_hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 1), (1, 4), (2, 4), (3, 4), (4, 4)),
        ((1, 0), (0, 1), (2, 1), (3, 1), (4, 1)),
    )
    case = make_step_case(num_players=3, hand_cards=blocked_hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=1)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    blocked = derive_save_family_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        1,
        focused_base_domain,
    )
    assert not bool(blocked.two_save_mask[_identity_index(config, 0, 1)])

    double_chop_case = make_step_case(
        num_players=3,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (1, 4), (2, 4), (3, 4), (4, 4)),
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
        ),
    )
    double_chop_registry = CardRegistry.from_initial_state(double_chop_case.state)
    double_chop_state = initialize_hgroup_state(double_chop_case.state, double_chop_registry, config)
    clue_other_chop = double_chop_case.codec.encode_rank_hint(relative_target=2, rank_index=1)
    _, _, next_state_2, focus_2, observer_index_2, focused_base_domain_2 = _step_hint(
        double_chop_case,
        double_chop_registry,
        double_chop_state,
        clue_other_chop,
    )
    allowed = derive_save_family_masks(
        next_state_2,
        observer_index_2,
        focus_2,
        "rank",
        1,
        focused_base_domain_2,
    )
    assert bool(allowed.two_save_mask[_identity_index(config, 0, 1)])


def test_chop_focused_rank_three_clue_preserves_play_delay_and_critical_save() -> None:
    """A chop-focused clue can simultaneously mean play, delay, and critical save."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
        ((0, 4), (1, 4), (2, 2), (3, 4), (4, 3)),
        ((0, 1), (4, 4), (1, 0), (1, 1), (1, 3)),
    )
    case = make_step_case(
        num_players=3,
        hand_cards=hand_cards,
    )
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    hgroup_state = _with_positive_clues(hgroup_state, player_index=1, slots=(0, 1))
    discard_counts = np.zeros(config.num_identities, dtype=np.int32)
    discard_counts[_identity_index(config, 2, 2)] = 1
    hgroup_state = _with_public_board(
        hgroup_state,
        fireworks=(1, 2, 0, 3, 0),
        discard_counts=discard_counts,
    )
    support_card_id = int(hgroup_state.public.slot_card_ids[2, 0])
    hgroup_state = _append_family(
        hgroup_state,
        observer_index=1,
        card_id=support_card_id,
        family_kind=FamilyKind.PLAY,
        identities=[(0, 1)],
    )

    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=2)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    play_interpretation = derive_play_clue_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        2,
        focused_base_domain,
    )
    save_interpretation = derive_save_family_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        2,
        focused_base_domain,
    )

    assert np.array_equal(
        play_interpretation.direct_play_mask,
        _mask_from_pairs(config, [(1, 2)]),
    )
    assert np.array_equal(
        play_interpretation.delayed_play_mask,
        _mask_from_pairs(config, [(0, 2)]),
    )
    assert np.array_equal(
        save_interpretation.critical_save_mask,
        _mask_from_pairs(config, [(2, 2)]),
    )


def test_non_chop_clue_never_emits_save_families_in_four_player_layout() -> None:
    """Non-chop clues must never emit save families, including 4-card layouts."""

    hand_cards = (
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 1), (1, 1), (2, 1), (3, 1)),
        ((4, 1), (4, 4), (2, 4), (3, 4)),
        ((0, 4), (1, 4), (2, 3), (3, 3)),
    )
    case = make_step_case(num_players=4, hand_cards=hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    action_id = case.codec.encode_rank_hint(relative_target=2, rank_index=4)
    _, _, next_state, focus, observer_index, focused_base_domain = _step_hint(
        case,
        registry,
        hgroup_state,
        action_id,
    )

    interpretation = derive_save_family_masks(
        next_state,
        observer_index,
        focus,
        "rank",
        4,
        focused_base_domain,
    )

    assert focus.focus_slot != focus.chop_slot_before_clue
    assert np.count_nonzero(interpretation.five_save_mask) == 0
    assert np.count_nonzero(interpretation.two_save_mask) == 0
    assert np.count_nonzero(interpretation.critical_save_mask) == 0
