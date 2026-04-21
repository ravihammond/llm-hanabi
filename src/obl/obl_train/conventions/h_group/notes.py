"""Milestone 2 note-projection stubs for H-Group semantic memory.

This module exposes the minimal machine-readable projection required by the
Milestone 2 contract. The projection is intentionally austere: it reads only
the current public slot order and the selected observer's current derived
caches, and it does not synthesize clue meaning, note reasons, or replay-based
history.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from .types import HGroupState


@dataclass(frozen=True)
class NoteProjectionStub:
    """A stable slot-ordered Milestone 2 note projection for one observer.

    Attributes:
        slot_card_ids: Public slot-to-card-id mapping with shape
            ``[num_players, hand_size]``.
        possible_identities_by_card: Observer-local inferred identity domains,
            shape ``[deck_size, num_identities]``.
        note_kind_masks_by_card: Observer-local note-kind masks, shape
            ``[deck_size, 0, num_identities]`` in Milestone 2.
        note_status_by_card: Observer-local ``NoteStatus`` values with shape
            ``[deck_size]``.
    """

    slot_card_ids: jnp.ndarray
    possible_identities_by_card: jnp.ndarray
    note_kind_masks_by_card: jnp.ndarray
    note_status_by_card: jnp.ndarray


def project_notes_stub(hgroup_state: HGroupState, observer_index: int) -> NoteProjectionStub:
    """Project the current observer-local note view from current caches only.

    Args:
        hgroup_state: The current Milestone 2 semantic-memory root state.
        observer_index: The absolute observer seat whose projection is needed.

    Returns:
        A slot-ordered projection that exposes the public slot layout and the
        selected observer's current derived cache tensors.

    Raises:
        ValueError: If ``observer_index`` is outside the configured seat range.
    """

    if not 0 <= observer_index < hgroup_state.config.num_players:
        raise ValueError(
            f"Expected observer_index in [0, {hgroup_state.config.num_players}), got {observer_index}."
        )

    return NoteProjectionStub(
        slot_card_ids=hgroup_state.public.slot_card_ids,
        possible_identities_by_card=hgroup_state.observers.active_inferred_cache[observer_index],
        note_kind_masks_by_card=hgroup_state.observers.note_kind_masks[observer_index],
        note_status_by_card=hgroup_state.observers.note_status[observer_index],
    )
