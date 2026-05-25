"""Pure unified play-clue interpretation helpers for Milestone 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import FamilyKind, HGroupState, ResolvedState
from .focus import FocusResolution


@dataclass(frozen=True)
class PlayClueInterpretation:
    """Pure play-clue interpretation for one focused clue and one observer."""

    direct_play_mask: np.ndarray
    delayed_play_mask: np.ndarray
    delayed_support_card_ids: tuple[int, ...]


def _identity_grid(hgroup_state: HGroupState) -> tuple[np.ndarray, np.ndarray]:
    """Return color and rank arrays aligned with flat identity indices."""

    num_identities = hgroup_state.config.num_identities
    identity_indices = np.arange(num_identities, dtype=np.int32)
    return (
        identity_indices // hgroup_state.config.num_ranks,
        identity_indices % hgroup_state.config.num_ranks,
    )


def _attribute_match_mask(hint_attribute: str, attribute_index: int, hgroup_state: HGroupState) -> np.ndarray:
    """Return the clue-attribute filter over flat identity indices."""

    identity_colors, identity_ranks = _identity_grid(hgroup_state)
    if hint_attribute == "color":
        return identity_colors == attribute_index
    return identity_ranks == attribute_index


def _active_family_rows(hgroup_state: HGroupState, observer_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return active family kinds, card ids, and masks for one observer."""

    families = hgroup_state.observers.families
    active = np.asarray(families.active[observer_index])
    resolved = np.asarray(families.resolved_state[observer_index]) == int(ResolvedState.ACTIVE)
    keep = active & resolved
    return (
        np.asarray(families.family_kind[observer_index])[keep],
        np.asarray(families.card_id[observer_index])[keep],
        np.asarray(families.identity_mask[observer_index])[keep],
    )


def _claimed_play_identity_mask(
    hgroup_state: HGroupState,
    observer_index: int,
    excluded_card_id: int | None = None,
) -> np.ndarray:
    """Return identities already claimed by other active play/delay families."""

    family_kinds, family_card_ids, family_masks = _active_family_rows(hgroup_state, observer_index)
    claimed = np.zeros(hgroup_state.config.num_identities, dtype=bool)
    for family_kind, card_id, identity_mask in zip(family_kinds, family_card_ids, family_masks, strict=False):
        if excluded_card_id is not None and int(card_id) == excluded_card_id:
            continue
        if int(family_kind) not in (int(FamilyKind.PLAY), int(FamilyKind.DELAYED_PLAY)):
            continue
        claimed |= identity_mask
    return claimed


def compute_direct_play_mask(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_card_id: int,
    focused_base_domain: np.ndarray,
    hint_attribute: str,
    attribute_index: int,
) -> np.ndarray:
    """Return focused identities that are immediately playable right now."""

    identity_colors, identity_ranks = _identity_grid(hgroup_state)
    fireworks = np.asarray(hgroup_state.public.fireworks)
    attribute_mask = _attribute_match_mask(hint_attribute, attribute_index, hgroup_state)
    directly_playable = fireworks[identity_colors] == identity_ranks
    claimed_elsewhere = _claimed_play_identity_mask(
        hgroup_state,
        observer_index,
        excluded_card_id=focus_card_id,
    )
    return focused_base_domain & attribute_mask & directly_playable & ~claimed_elsewhere


def find_grounded_delay_connections(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_card_id: int,
    color: int,
    rank: int,
) -> tuple[bool, tuple[int, ...]]:
    """Return whether all lower-rank connections are already semantically grounded."""

    next_needed_rank = int(hgroup_state.public.fireworks[color])
    if rank <= next_needed_rank:
        return False, ()

    family_kinds, family_card_ids, family_masks = _active_family_rows(hgroup_state, observer_index)
    supporting_cards: list[int] = []
    for needed_rank in range(next_needed_rank, rank):
        matched_card_id = None
        for family_kind, card_id, identity_mask in zip(family_kinds, family_card_ids, family_masks, strict=False):
            if int(card_id) == focus_card_id:
                continue
            if int(family_kind) not in (int(FamilyKind.PLAY), int(FamilyKind.DELAYED_PLAY)):
                continue
            identity_index = (color * hgroup_state.config.num_ranks) + needed_rank
            if bool(identity_mask[identity_index]):
                matched_card_id = int(card_id)
                break
        if matched_card_id is None:
            return False, ()
        supporting_cards.append(matched_card_id)
    return True, tuple(supporting_cards)


def compute_delayed_play_mask(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_resolution: FocusResolution,
    focused_base_domain: np.ndarray,
    hint_attribute: str,
    attribute_index: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return delayed-play identities grounded by existing play/delay families."""

    identity_colors, identity_ranks = _identity_grid(hgroup_state)
    attribute_mask = _attribute_match_mask(hint_attribute, attribute_index, hgroup_state)
    direct_mask = compute_direct_play_mask(
        hgroup_state,
        observer_index,
        focus_resolution.focus_card_id,
        focused_base_domain,
        hint_attribute,
        attribute_index,
    )

    delayed_mask = np.zeros_like(focused_base_domain, dtype=bool)
    support_card_ids: set[int] = set()
    for identity_index, is_candidate in enumerate(focused_base_domain & attribute_mask & ~direct_mask):
        if not is_candidate:
            continue
        color = int(identity_colors[identity_index])
        rank = int(identity_ranks[identity_index])
        grounded, support_cards = find_grounded_delay_connections(
            hgroup_state,
            observer_index,
            focus_resolution.focus_card_id,
            color,
            rank,
        )
        if grounded:
            delayed_mask[identity_index] = True
            support_card_ids.update(support_cards)

    return delayed_mask, tuple(sorted(support_card_ids))


def derive_play_clue_masks(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_resolution: FocusResolution,
    hint_attribute: str,
    attribute_index: int,
    focused_base_domain: np.ndarray,
) -> PlayClueInterpretation:
    """Return the unified direct-play and delayed-play masks for one clue."""

    direct_play_mask = compute_direct_play_mask(
        hgroup_state,
        observer_index,
        focus_resolution.focus_card_id,
        focused_base_domain,
        hint_attribute,
        attribute_index,
    )
    delayed_play_mask, delayed_support_card_ids = compute_delayed_play_mask(
        hgroup_state,
        observer_index,
        focus_resolution,
        focused_base_domain,
        hint_attribute,
        attribute_index,
    )
    delayed_play_mask = delayed_play_mask & ~direct_play_mask
    return PlayClueInterpretation(
        direct_play_mask=direct_play_mask,
        delayed_play_mask=delayed_play_mask,
        delayed_support_card_ids=delayed_support_card_ids,
    )
