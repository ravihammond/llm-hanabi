"""Pure focused save-family interpretation helpers for Milestone 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import CardZone, HGroupState
from .chop import resolve_public_chop
from .focus import FocusResolution


@dataclass(frozen=True)
class SaveInterpretation:
    """Pure focused save-family masks for one clue and one observer."""

    five_save_mask: np.ndarray
    two_save_mask: np.ndarray
    critical_save_mask: np.ndarray


def _identity_grid(hgroup_state: HGroupState) -> tuple[np.ndarray, np.ndarray]:
    """Return color and rank arrays aligned with flat identity indices."""

    num_identities = hgroup_state.config.num_identities
    identity_indices = np.arange(num_identities, dtype=np.int32)
    return (
        identity_indices // hgroup_state.config.num_ranks,
        identity_indices % hgroup_state.config.num_ranks,
    )


def is_focus_card_on_chop(focus_resolution: FocusResolution) -> bool:
    """Return whether the focused card was on actual chop before the clue."""

    return focus_resolution.focus_slot == focus_resolution.chop_slot_before_clue


def compute_five_save_mask(
    hgroup_state: HGroupState,
    focus_resolution: FocusResolution,
    hint_attribute: str,
    attribute_index: int,
    focused_base_domain: np.ndarray,
) -> np.ndarray:
    """Return 5-save identities for a chop-focused rank-5 clue."""

    if not is_focus_card_on_chop(focus_resolution):
        return np.zeros_like(focused_base_domain, dtype=bool)
    if hint_attribute != "rank" or attribute_index != 4:
        return np.zeros_like(focused_base_domain, dtype=bool)

    _, identity_ranks = _identity_grid(hgroup_state)
    return focused_base_domain & (identity_ranks == 4)


def _visible_duplicate_two_filter(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_resolution: FocusResolution,
    identity_index: int,
) -> bool:
    """Return whether a candidate 2-save identity survives visible-copy rules."""

    visible_identity_mask = np.asarray(hgroup_state.observers.visible_identity_mask[observer_index])
    hand_zone = np.asarray(hgroup_state.public.card_zone) == int(CardZone.HAND)
    card_owner = np.asarray(hgroup_state.public.card_owner)

    duplicates: list[int] = []
    for card_id, is_hand_card in enumerate(hand_zone):
        if not is_hand_card:
            continue
        if card_id == focus_resolution.focus_card_id:
            continue
        owner = int(card_owner[card_id])
        if owner == observer_index:
            continue
        if bool(visible_identity_mask[card_id, identity_index]):
            duplicates.append(card_id)

    if not duplicates:
        return True

    identity_colors, _ = _identity_grid(hgroup_state)
    color = int(identity_colors[identity_index])
    for duplicate_card_id in duplicates:
        owner = int(card_owner[duplicate_card_id])
        chop_resolution = resolve_public_chop(hgroup_state.public, owner)
        if chop_resolution.chop_card_id != duplicate_card_id:
            return False
        duplicate_identity_mask = visible_identity_mask[duplicate_card_id]
        if not bool(duplicate_identity_mask[identity_index]):
            return False
        if int(hgroup_state.public.fireworks[color]) >= 1:
            return False
    return True


def compute_two_save_mask(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_resolution: FocusResolution,
    hint_attribute: str,
    attribute_index: int,
    focused_base_domain: np.ndarray,
) -> np.ndarray:
    """Return 2-save identities that survive visible-copy and playability rules."""

    if not is_focus_card_on_chop(focus_resolution):
        return np.zeros_like(focused_base_domain, dtype=bool)
    if hint_attribute != "rank" or attribute_index != 1:
        return np.zeros_like(focused_base_domain, dtype=bool)

    identity_colors, identity_ranks = _identity_grid(hgroup_state)
    candidate_mask = focused_base_domain & (identity_ranks == 1)
    save_mask = np.zeros_like(candidate_mask, dtype=bool)
    for identity_index, is_candidate in enumerate(candidate_mask):
        if not is_candidate:
            continue
        color = int(identity_colors[identity_index])
        if int(hgroup_state.public.fireworks[color]) >= 1:
            continue
        if _visible_duplicate_two_filter(
            hgroup_state,
            observer_index,
            focus_resolution,
            identity_index,
        ):
            save_mask[identity_index] = True
    return save_mask


def critical_identity_mask_from_discards(hgroup_state: HGroupState) -> np.ndarray:
    """Return which flat identities are currently critical from public discards."""

    config = hgroup_state.config
    identity_colors, identity_ranks = _identity_grid(hgroup_state)
    discard_counts = np.asarray(hgroup_state.public.discard_counts)
    copy_counts = np.array([3, 2, 2, 2, 1], dtype=np.int32)
    remaining_copies = copy_counts[identity_ranks] - discard_counts
    return remaining_copies == 1


def compute_critical_save_mask(
    hgroup_state: HGroupState,
    focus_resolution: FocusResolution,
    hint_attribute: str,
    attribute_index: int,
    focused_base_domain: np.ndarray,
) -> np.ndarray:
    """Return critical-save identities for chop-focused non-5 clues."""

    if not is_focus_card_on_chop(focus_resolution):
        return np.zeros_like(focused_base_domain, dtype=bool)

    identity_colors, identity_ranks = _identity_grid(hgroup_state)
    if hint_attribute == "color":
        attribute_mask = identity_colors == attribute_index
    else:
        attribute_mask = identity_ranks == attribute_index
    critical_mask = critical_identity_mask_from_discards(hgroup_state)
    not_five_mask = identity_ranks != 4
    return focused_base_domain & attribute_mask & critical_mask & not_five_mask


def derive_save_family_masks(
    hgroup_state: HGroupState,
    observer_index: int,
    focus_resolution: FocusResolution,
    hint_attribute: str,
    attribute_index: int,
    focused_base_domain: np.ndarray,
) -> SaveInterpretation:
    """Return the focused save-family masks for one clue and one observer."""

    return SaveInterpretation(
        five_save_mask=compute_five_save_mask(
            hgroup_state,
            focus_resolution,
            hint_attribute,
            attribute_index,
            focused_base_domain,
        ),
        two_save_mask=compute_two_save_mask(
            hgroup_state,
            observer_index,
            focus_resolution,
            hint_attribute,
            attribute_index,
            focused_base_domain,
        ),
        critical_save_mask=compute_critical_save_mask(
            hgroup_state,
            focus_resolution,
            hint_attribute,
            attribute_index,
            focused_base_domain,
        ),
    )
