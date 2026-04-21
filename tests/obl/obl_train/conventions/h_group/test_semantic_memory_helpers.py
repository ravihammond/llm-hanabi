"""Direct unit tests for hidden-information boundary helpers in semantic_memory.py.

This suite covers the seven private helpers that implement the observer-safe
hidden-information boundary:

- ``_deck_copy_counts``
- ``_identity_grid``
- ``_identity_index``
- ``_live_hand_identity_mask``
- ``_remaining_identity_counts_for_observer``
- ``_hidden_domain_mask_for_observer``
- ``_compute_visible_to_observer``
- ``_compute_visible_identity_mask``
- ``_initialize_note_status``

Tests verify contract behavior, edge cases, and negative paths. The helpers
are private but are the most critical boundary-safety layer in Milestone 2.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.config import HanabiGameLayout
from src.obl.obl_train.conventions.h_group.public_state import (
    apply_public_transition,
    initialize_public_state,
)
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    _compute_visible_identity_mask,
    _compute_visible_to_observer,
    _deck_copy_counts,
    _hidden_domain_mask_for_observer,
    _identity_grid,
    _identity_index,
    _initialize_note_status,
    _live_hand_identity_mask,
    _remaining_identity_counts_for_observer,
    compute_base_identity_domain_for_observer,
)
from src.obl.obl_train.conventions.h_group.types import CardZone, HGroupConfig, NoteStatus
from tests.obl.obl_train.conventions.h_group.fixtures.hidden_info_cases import (
    make_observation_equivalent_reset_pair,
    make_observer_visibility_reset_case,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    choose_first_legal_hint_action,
    make_step_case,
)


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the Milestone 2 config for a deterministic StepCase."""

    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


# ---------------------------------------------------------------------------
# _identity_grid
# ---------------------------------------------------------------------------


def test_identity_grid_shape_and_mapping() -> None:
    """_identity_grid must return arrays of shape [num_identities] with correct mappings."""
    case = make_step_case(num_players=2)
    config = _make_config(case)

    colors, ranks = _identity_grid(config)

    assert colors.shape == (config.num_identities,)
    assert ranks.shape == (config.num_identities,)
    # Identity 0 is color 0, rank 0.
    assert int(colors[0]) == 0
    assert int(ranks[0]) == 0
    # Identity num_ranks is color 1, rank 0.
    assert int(colors[config.num_ranks]) == 1
    assert int(ranks[config.num_ranks]) == 0
    # Last identity is color num_colors-1, rank num_ranks-1.
    assert int(colors[-1]) == config.num_colors - 1
    assert int(ranks[-1]) == config.num_ranks - 1


# ---------------------------------------------------------------------------
# _identity_index
# ---------------------------------------------------------------------------


def test_identity_index_matches_identity_grid() -> None:
    """_identity_index must be the inverse of the identity_grid mapping."""
    case = make_step_case(num_players=2)
    config = _make_config(case)

    colors, ranks = _identity_grid(config)
    for idx in range(config.num_identities):
        c = int(colors[idx])
        r = int(ranks[idx])
        assert _identity_index(c, r, config) == idx


# ---------------------------------------------------------------------------
# _deck_copy_counts
# ---------------------------------------------------------------------------


def test_deck_copy_counts_standard_deck_total_matches_50() -> None:
    """Standard 5-color 5-rank deck must have exactly 50 total copies."""
    case = make_step_case(num_players=2)
    config = _make_config(case)

    counts = _deck_copy_counts(config)

    assert counts.shape == (config.num_identities,)
    assert int(counts.sum()) == 50


def test_deck_copy_counts_rank_zero_has_three_copies_per_color() -> None:
    """Every color's rank-0 identity must have 3 copies in the standard deck."""
    case = make_step_case(num_players=2)
    config = _make_config(case)

    counts = _deck_copy_counts(config)

    for color in range(config.num_colors):
        idx = _identity_index(color, 0, config)
        assert int(counts[idx]) == 3


def test_deck_copy_counts_rank_four_has_one_copy_per_color() -> None:
    """Every color's rank-4 identity must have exactly 1 copy in the standard deck."""
    case = make_step_case(num_players=2)
    config = _make_config(case)

    counts = _deck_copy_counts(config)

    for color in range(config.num_colors):
        idx = _identity_index(color, 4, config)
        assert int(counts[idx]) == 1


def test_deck_copy_counts_raises_for_nonstandard_rank_count() -> None:
    """_deck_copy_counts must raise ValueError for a non-5-rank layout."""
    layout = HanabiGameLayout(
        num_players=2,
        hand_size=5,
        num_colors=3,
        num_ranks=4,
        color_map=("R", "Y", "G"),
    )
    config = HGroupConfig.from_layout(layout, deck_size=30, max_info_tokens=8)

    with pytest.raises(ValueError, match="standard 5-rank"):
        _deck_copy_counts(config)


# ---------------------------------------------------------------------------
# _live_hand_identity_mask
# ---------------------------------------------------------------------------


def test_live_hand_identity_mask_singleton_for_each_live_card() -> None:
    """Each live hand card must have exactly one True entry in its identity row."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)

    mask = _live_hand_identity_mask(case.state, registry, config)

    assert mask.shape == (config.deck_size, config.num_identities)
    num_players = config.num_players
    hand_size = config.hand_size
    # All dealt cards (num_players * hand_size) must have exactly one True.
    for card_id in range(num_players * hand_size):
        assert int(mask[card_id].sum()) == 1, f"Card {card_id} must have singleton identity."
    # Undealt future cards must be all False.
    for card_id in range(num_players * hand_size, config.deck_size):
        assert int(mask[card_id].sum()) == 0, f"Undealt card {card_id} must have no identity."


def test_live_hand_identity_mask_is_zero_for_undealt_cards() -> None:
    """Future card ids beyond the dealt prefix must have all-False identity rows."""

    case = make_step_case(num_players=5)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)

    mask = _live_hand_identity_mask(case.state, registry, config)
    undealt_start = registry.next_card_id

    assert undealt_start < config.deck_size
    assert not np.any(mask[undealt_start:])


# ---------------------------------------------------------------------------
# _remaining_identity_counts_for_observer
# ---------------------------------------------------------------------------


def test_remaining_counts_sum_correct_after_opponent_visibility() -> None:
    """Remaining counts must be reduced by visible opponent cards."""
    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    live_mask = _live_hand_identity_mask(case.state, registry, config)
    counts = _remaining_identity_counts_for_observer(
        reset_case.observer, public_state, live_mask, config
    )

    assert counts.shape == (config.num_identities,)
    assert np.all(counts >= 0)
    # All visible opponent cards must reduce the remaining counts by their identity.
    # Total remaining must be < total deck copies (some are visible to observer).
    total_deck = int(_deck_copy_counts(config).sum())
    total_remaining = int(counts.sum())
    assert total_remaining < total_deck


def test_remaining_identity_counts_subtracts_public_zone_cards() -> None:
    """Publicly discarded cards must reduce the remaining-copy counts."""

    hand_cards = (
        ((0, 4), (1, 3), (2, 3), (3, 3), (4, 3)),
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    hint_action = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    case1, transition1 = case.step(hint_action)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(public_state, transition1, registry, case1.state, config)

    reply_hint = case1.codec.encode_color_hint(relative_target=1, color_index=0)
    case2, transition2 = case1.step(reply_hint)
    registry2 = registry1.apply_transition(transition2)
    ps2 = apply_public_transition(ps1, transition2, registry1, case2.state, config)

    discard_action = case2.codec.encode_discard(0)
    case3, transition3 = case2.step(discard_action)
    ps3 = apply_public_transition(ps2, transition3, registry2, case3.state, config)
    registry3 = registry2.apply_transition(transition3)

    live_mask = _live_hand_identity_mask(case3.state, registry3, config)
    counts = _remaining_identity_counts_for_observer(0, ps3, live_mask, config)
    identity = transition3.card_move.revealed_card
    identity_idx = _identity_index(identity.color, identity.rank, config)

    assert int(counts[identity_idx]) == 0


def test_remaining_identity_counts_subtracts_visible_opponent_cards() -> None:
    """Visible opponent cards must be removed from the observer's remaining counts."""

    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)
    live_mask = _live_hand_identity_mask(case.state, registry, config)

    counts = _remaining_identity_counts_for_observer(
        reset_case.observer, public_state, live_mask, config
    )
    visible_card = np.asarray(case.state.player_hands[reset_case.owner, reset_case.slot])
    identity_idx = _identity_index(*np.argwhere(visible_card == 1)[0], config)

    assert int(counts[identity_idx]) < int(_deck_copy_counts(config)[identity_idx])


def test_remaining_identity_counts_does_not_subtract_own_hidden_cards() -> None:
    """Own hidden cards must remain in the observer's candidate-copy counts."""

    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)
    live_mask = _live_hand_identity_mask(case.state, registry, config)

    owner = reset_case.owner
    own_hidden_card = np.asarray(case.state.player_hands[owner, reset_case.slot])
    identity_idx = _identity_index(*np.argwhere(own_hidden_card == 1)[0], config)

    counts = _remaining_identity_counts_for_observer(owner, public_state, live_mask, config)

    assert int(counts[identity_idx]) == int(_deck_copy_counts(config)[identity_idx])


def test_remaining_counts_never_go_negative() -> None:
    """Remaining counts must be clipped to 0 and never be negative."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    live_mask = _live_hand_identity_mask(case.state, registry, config)
    for observer_index in range(config.num_players):
        counts = _remaining_identity_counts_for_observer(
            observer_index, public_state, live_mask, config
        )
        assert np.all(counts >= 0)


def test_remaining_identity_counts_floors_at_zero() -> None:
    """Corrupted over-subtraction must be clipped at zero rather than going negative."""

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)
    live_mask = _live_hand_identity_mask(case.state, registry, config)

    revealed = np.ones((config.deck_size, config.num_identities), dtype=bool)
    card_zone = np.full((config.deck_size,), int(CardZone.DISCARD), dtype=np.int32)
    corrupted_public = replace(
        public_state,
        revealed_identity_mask=revealed,
        card_zone=card_zone,
    )

    counts = _remaining_identity_counts_for_observer(0, corrupted_public, live_mask, config)

    assert np.all(counts == 0)


# ---------------------------------------------------------------------------
# _hidden_domain_mask_for_observer
# ---------------------------------------------------------------------------


def test_hidden_domain_mask_respects_public_clue_masks() -> None:
    """Hidden domain must only include identities consistent with public clue masks."""
    from src.obl.obl_train.conventions.h_group.public_state import apply_public_transition
    from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
        choose_first_legal_hint_action,
    )

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    ps_after = apply_public_transition(public_state, transition, registry, next_case.state, config)

    live_mask = _live_hand_identity_mask(next_case.state, registry.apply_transition(transition), config)
    domain_mask = _hidden_domain_mask_for_observer(0, ps_after, live_mask, config)

    assert domain_mask.shape == (config.deck_size, config.num_identities)
    # No entry in the domain can conflict with the public clue masks.
    colors, ranks = _identity_grid(config)
    color_mask = np.asarray(ps_after.card_color_possible_mask)
    rank_mask = np.asarray(ps_after.card_rank_possible_mask)
    for card_id in range(config.deck_size):
        for identity_idx in range(config.num_identities):
            if domain_mask[card_id, identity_idx]:
                # Must be consistent with color and rank public masks.
                assert bool(color_mask[card_id, int(colors[identity_idx])])
                assert bool(rank_mask[card_id, int(ranks[identity_idx])])


# ---------------------------------------------------------------------------
# _compute_visible_to_observer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_compute_visible_to_observer_correct_across_topologies(num_players: int) -> None:
    """visible_to_observer must be True exactly for live opponent hand cards."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    visible = np.asarray(_compute_visible_to_observer(public_state, config))

    assert visible.shape == (num_players, config.deck_size)
    hand_size = config.hand_size

    for observer in range(num_players):
        for player in range(num_players):
            for slot in range(hand_size):
                card_id_val = int(np.asarray(public_state.slot_card_ids)[player, slot])
                if card_id_val < 0:
                    continue
                if player != observer:
                    # Opponent hand cards are visible.
                    assert bool(visible[observer, card_id_val]) is True
                else:
                    # Own hand cards are NOT visible.
                    assert bool(visible[observer, card_id_val]) is False


def test_compute_visible_to_observer_excludes_non_hand_zones() -> None:
    """Cards that leave hands must become invisible to every observer."""

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    case1, transition1 = case.step(hint_action)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(public_state, transition1, registry, case1.state, config)

    reply_hint = case1.codec.encode_rank_hint(relative_target=1, rank_index=0)
    case2, transition2 = case1.step(reply_hint)
    registry2 = registry1.apply_transition(transition2)
    ps2 = apply_public_transition(ps1, transition2, registry1, case2.state, config)

    discard_action = case2.codec.encode_discard(0)
    case3, transition3 = case2.step(discard_action)
    ps3 = apply_public_transition(ps2, transition3, registry2, case3.state, config)

    removed_card_id = registry2.card_at(transition3.actor, transition3.action.slot)
    assert removed_card_id is not None

    visible = np.asarray(_compute_visible_to_observer(ps3, config))
    assert not np.any(visible[:, removed_card_id])


# ---------------------------------------------------------------------------
# _compute_visible_identity_mask
# ---------------------------------------------------------------------------


def test_compute_visible_identity_mask_singleton_for_all_visible_cards() -> None:
    """Every visible card must have a singleton identity row; non-visible must be all-False."""
    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    visible_mask = np.asarray(
        _compute_visible_identity_mask(case.state, public_state, registry, config)
    )

    visible_to_observer = np.asarray(_compute_visible_to_observer(public_state, config))

    assert visible_mask.shape == (config.num_players, config.deck_size, config.num_identities)
    for observer in range(config.num_players):
        for card_id in range(config.deck_size):
            row = visible_mask[observer, card_id]
            if visible_to_observer[observer, card_id]:
                assert int(row.sum()) == 1, (
                    f"Observer {observer} visible card {card_id} must have singleton identity."
                )
            else:
                assert int(row.sum()) == 0, (
                    f"Observer {observer} non-visible card {card_id} must have all-False identity."
                )


def test_compute_visible_identity_mask_is_zero_for_non_visible_cards() -> None:
    """Non-visible cards must keep all-False visible-identity rows."""

    pair = make_observation_equivalent_reset_pair(num_players=2)
    case = pair.case_a
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    visible_identity = np.asarray(
        _compute_visible_identity_mask(case.state, public_state, registry, config)
    )
    actor_card_id = registry.card_at(pair.actor, pair.varied_card_slots[0])
    assert actor_card_id is not None

    assert not np.any(visible_identity[pair.actor, actor_card_id])


# ---------------------------------------------------------------------------
# _initialize_note_status
# ---------------------------------------------------------------------------


def test_initialize_note_status_assigns_correct_status_per_zone() -> None:
    """Note status must map zones and visibility to the correct NoteStatus values."""
    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    visible_to_observer = np.asarray(_compute_visible_to_observer(public_state, config))
    note_status = np.asarray(_initialize_note_status(public_state, visible_to_observer, config))

    card_zone = np.asarray(public_state.card_zone)
    for observer in range(config.num_players):
        for card_id in range(config.deck_size):
            zone = int(card_zone[card_id])
            status = int(note_status[observer, card_id])
            if zone == int(CardZone.UNASSIGNED):
                assert status == int(NoteStatus.EMPTY)
            elif zone in (int(CardZone.DISCARD), int(CardZone.FIREWORKS)):
                assert status == int(NoteStatus.PUBLIC_REVEALED)
            elif visible_to_observer[observer, card_id]:
                assert status == int(NoteStatus.VISIBLE_EXACT)
            else:
                assert status == int(NoteStatus.HIDDEN_BASE_ONLY)


def test_initialize_note_status_assigns_public_revealed_for_public_zone_cards() -> None:
    """Discarded cards must be PUBLIC_REVEALED for every observer."""

    hand_cards = (
        ((0, 4), (1, 3), (2, 3), (3, 3), (4, 3)),
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    hint_action = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    case1, transition1 = case.step(hint_action)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(public_state, transition1, registry, case1.state, config)

    reply_hint = case1.codec.encode_color_hint(relative_target=1, color_index=0)
    case2, transition2 = case1.step(reply_hint)
    registry2 = registry1.apply_transition(transition2)
    ps2 = apply_public_transition(ps1, transition2, registry1, case2.state, config)

    discard_action = case2.codec.encode_discard(0)
    case3, transition3 = case2.step(discard_action)
    ps3 = apply_public_transition(ps2, transition3, registry2, case3.state, config)

    removed_card_id = registry2.card_at(transition3.actor, transition3.action.slot)
    assert removed_card_id is not None
    visible = np.asarray(_compute_visible_to_observer(ps3, config))
    note_status = np.asarray(_initialize_note_status(ps3, visible, config))

    assert np.all(note_status[:, removed_card_id] == int(NoteStatus.PUBLIC_REVEALED))


def test_initialize_note_status_assigns_visible_exact_for_visible_cards() -> None:
    """Visible opponent cards must be exact for the viewer and hidden for the owner."""

    reset_case = make_observer_visibility_reset_case(num_players=5)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)
    visible_to_observer = np.asarray(_compute_visible_to_observer(public_state, config))
    note_status = np.asarray(_initialize_note_status(public_state, visible_to_observer, config))

    card_id = registry.card_at(reset_case.owner, reset_case.slot)
    assert card_id is not None
    assert int(note_status[reset_case.observer, card_id]) == int(NoteStatus.VISIBLE_EXACT)
    assert int(note_status[reset_case.hidden_observer, card_id]) == int(NoteStatus.HIDDEN_BASE_ONLY)


def test_initialize_note_status_assigns_empty_for_undealt_cards() -> None:
    """Future undealt cards must stay EMPTY for every observer."""

    case = make_step_case(num_players=4)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)
    visible_to_observer = np.asarray(_compute_visible_to_observer(public_state, config))
    note_status = np.asarray(_initialize_note_status(public_state, visible_to_observer, config))

    assert np.all(note_status[:, registry.next_card_id:] == int(NoteStatus.EMPTY))


# ---------------------------------------------------------------------------
# compute_base_identity_domain_for_observer (negative paths)
# ---------------------------------------------------------------------------


def test_compute_base_identity_domain_rejects_negative_observer_index() -> None:
    """compute_base_identity_domain_for_observer must raise ValueError for negative index."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    with pytest.raises(ValueError, match="observer_index"):
        compute_base_identity_domain_for_observer(
            -1, case.state, public_state, registry, config
        )


def test_compute_base_identity_domain_rejects_out_of_range_observer_index() -> None:
    """compute_base_identity_domain_for_observer must raise ValueError for index >= num_players."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    with pytest.raises(ValueError, match="observer_index"):
        compute_base_identity_domain_for_observer(
            3, case.state, public_state, registry, config
        )


def test_hidden_domain_excludes_identities_with_no_remaining_copies() -> None:
    """An identity that has been fully revealed publicly must not appear in hidden domains.

    Verifies that once the public copy count for a specific identity is exhausted
    (i.e. all copies are in discard/fireworks), that identity is absent from
    the hidden domain for any observer.
    """
    from src.obl.obl_train.conventions.h_group.public_state import apply_public_transition
    from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
        first_legal_discard_action,
        choose_first_legal_hint_action,
    )

    # Use a hand where all rank-4 copies of one color are in the dealt hands.
    # There is only 1 copy of each rank-4 identity.  After that card is
    # discarded its identity should not appear in any hidden domain.
    hand_cards = (
        ((0, 4), (1, 3), (2, 3), (3, 3), (4, 3)),   # player 0: slot 0 is rank-4 color-0
        ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),   # player 1
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    # Turn 0 – player 0 hints (tokens 8 → 7).  Discarding is now legal for
    # player 1, and after player 1's reply it will be player 0's turn with
    # tokens < max.
    hint0_action = choose_first_legal_hint_action(case)
    next_case1, transition1 = case.step(hint0_action)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(public_state, transition1, registry, next_case1.state, config)

    # Turn 1 – player 1 hints (tokens 7 → 6).  Now it is player 0's turn and
    # tokens < max, so a discard is legal.
    hint1_action = choose_first_legal_hint_action(next_case1)
    next_case2, transition2 = next_case1.step(hint1_action)
    registry2 = registry1.apply_transition(transition2)
    ps2 = apply_public_transition(ps1, transition2, registry1, next_case2.state, config)

    # Turn 2 – player 0 discards slot 0 (the rank-4 color-0 card, only 1 copy
    # in the deck).
    discard_p0_action = next_case2.codec.encode_discard(0)
    next_case3, transition3 = next_case2.step(discard_p0_action)
    ps3 = apply_public_transition(ps2, transition3, registry2, next_case3.state, config)
    registry3 = registry2.apply_transition(transition3)

    # Rename for clarity with the rest of the test body.
    next_case4, transition4 = next_case3, transition3
    ps4 = ps3
    registry4 = registry3

    revealed = transition4.card_move.revealed_card
    discarded_identity_idx = revealed.color * config.num_ranks + revealed.rank

    # That identity should now have 0 remaining copies.
    live_mask = _live_hand_identity_mask(next_case4.state, registry4, config)
    for observer in range(config.num_players):
        remaining = _remaining_identity_counts_for_observer(
            observer, ps4, live_mask, config
        )
        assert int(remaining[discarded_identity_idx]) == 0, (
            f"Observer {observer}: exhausted identity must have 0 remaining copies."
        )
        domain_mask = _hidden_domain_mask_for_observer(observer, ps4, live_mask, config)
        # The exhausted identity must not appear in any card's hidden domain.
        assert not np.any(domain_mask[:, discarded_identity_idx]), (
            f"Observer {observer}: exhausted identity must be absent from hidden domains."
        )
