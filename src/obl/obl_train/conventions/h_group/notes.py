"""Note projection for H-Group semantic memory, Milestone 3.

The Milestone 2 stub (``NoteProjectionStub`` / ``project_notes_stub``) is kept
for backward compatibility. Milestone 3 adds a structured projection
(``ProjectedCardNote`` / ``ProjectedObserverNotes`` / ``project_notes``) that
reads active family rows and populates one note-kind mask per focused-card
semantic category. ``render_note_string`` converts a ``ProjectedCardNote`` into
a human-readable summary for diagnostics and doc-case assertions.

Notes are derived views, not semantic source of truth. No function here may
mutate family rows or support tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import jax.numpy as jnp

from .types import (
    FamilyKind,
    HGroupState,
    NoteStatus,
    ProjectedNoteKind,
    ResolvedState,
    NULL_CARD_ID,
    CardZone,
)


# ---------------------------------------------------------------------------
# Milestone 2 stub — preserved for backward compatibility
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoteProjectionStub:
    """A stable slot-ordered Milestone 2 note projection for one observer.

    Attributes:
        slot_card_ids: Public slot-to-card-id mapping with shape
            ``[num_players, hand_size]``.
        possible_identities_by_card: Observer-local inferred identity domains,
            shape ``[deck_size, num_identities]``.
        note_kind_masks_by_card: Observer-local note-kind masks, shape
            ``[deck_size, num_projected_note_kinds, num_identities]``.
            Populated from active families after Milestone 3 reducer wiring.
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
        hgroup_state: The current semantic-memory root state.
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


# ---------------------------------------------------------------------------
# Milestone 3 structured projection
# ---------------------------------------------------------------------------

# Map from FamilyKind integer value to ProjectedNoteKind integer value for
# the five Milestone 3 focused-card categories.
_FAMILY_TO_NOTE_KIND: dict[int, int] = {
    int(FamilyKind.PLAY): int(ProjectedNoteKind.PLAY),
    int(FamilyKind.DELAYED_PLAY): int(ProjectedNoteKind.DELAYED_PLAY),
    int(FamilyKind.FIVE_SAVE): int(ProjectedNoteKind.FIVE_SAVE),
    int(FamilyKind.TWO_SAVE): int(ProjectedNoteKind.TWO_SAVE),
    int(FamilyKind.CRITICAL_SAVE): int(ProjectedNoteKind.CRITICAL_SAVE),
}

# Human-readable labels for each ProjectedNoteKind, used in render_note_string.
_NOTE_KIND_LABELS: dict[int, str] = {
    int(ProjectedNoteKind.PLAY): "Play",
    int(ProjectedNoteKind.DELAYED_PLAY): "Delayed Play",
    int(ProjectedNoteKind.FIVE_SAVE): "5 Save",
    int(ProjectedNoteKind.TWO_SAVE): "2 Save",
    int(ProjectedNoteKind.CRITICAL_SAVE): "Critical Save",
    int(ProjectedNoteKind.GOOD_TOUCH): "Good Touch",
    int(ProjectedNoteKind.PROMPT): "Prompt",
    int(ProjectedNoteKind.FINESSE): "Finesse",
    int(ProjectedNoteKind.TRASH): "Trash",
}

# Canonical color letter names for identity display.
_COLOR_LETTERS = ("R", "Y", "G", "B", "P")


@dataclass(frozen=True)
class ProjectedCardNote:
    """Projected semantic note for one card from one observer's perspective.

    All mask arrays have shape ``[num_identities]`` and dtype ``bool``. A True
    entry at index ``i`` means that identity ``(i // num_ranks, i % num_ranks)``
    is in that semantic category for this card.

    Attributes:
        card_id: Stable ``card_id`` for this card.
        note_status: ``NoteStatus`` integer value for this card.
        base_domain: Observer-safe base identity domain.
        play_mask: Direct-play identity mask (``ProjectedNoteKind.PLAY``).
        delayed_play_mask: Delayed-play identity mask.
        five_save_mask: 5-save identity mask.
        two_save_mask: 2-save identity mask.
        critical_save_mask: Critical-save identity mask.
        num_ranks: Rank count used for identity display; typically 5.
    """

    card_id: int
    note_status: int
    base_domain: np.ndarray
    play_mask: np.ndarray
    delayed_play_mask: np.ndarray
    five_save_mask: np.ndarray
    two_save_mask: np.ndarray
    critical_save_mask: np.ndarray
    num_ranks: int


@dataclass(frozen=True)
class ProjectedObserverNotes:
    """All projected card notes for one observer seat.

    Attributes:
        observer_index: The observer seat whose projection this is.
        slot_card_ids: Public slot-to-card-id mapping, shape
            ``[num_players, hand_size]``.
        card_notes: Mapping from stable ``card_id`` to its ``ProjectedCardNote``.
            Only live (non-UNASSIGNED) cards appear here.
        note_kind_masks: Full note-kind mask tensor from the observer batch
            store, shape ``[deck_size, num_note_kinds, num_identities]``.
    """

    observer_index: int
    slot_card_ids: jnp.ndarray
    card_notes: dict[int, ProjectedCardNote]
    note_kind_masks: np.ndarray


def project_notes(hgroup_state: HGroupState, observer_index: int) -> ProjectedObserverNotes:
    """Project structured card notes for one observer from current HSM state.

    Reads active family rows for the given observer and returns per-card
    ``ProjectedCardNote`` objects containing the five Milestone 3 note-kind
    masks plus the base identity domain. This is a pure read; no family rows or
    support tokens are mutated.

    Args:
        hgroup_state: The current root semantic-memory state. Must have had
            ``recompute_derived_caches`` called after the most recent store
            mutation.
        observer_index: Absolute observer seat index.

    Returns:
        A ``ProjectedObserverNotes`` with a ``ProjectedCardNote`` for every live
        card, keyed by stable ``card_id``.

    Raises:
        ValueError: If ``observer_index`` is outside the configured seat range.
    """
    config = hgroup_state.config
    if not 0 <= observer_index < config.num_players:
        raise ValueError(
            f"Expected observer_index in [0, {config.num_players}), got {observer_index}."
        )

    num_note_kinds = len(ProjectedNoteKind)
    num_identities = config.num_identities

    # Pull the full note-kind mask tensor for this observer from the store.
    note_kind_masks_arr = np.asarray(hgroup_state.observers.note_kind_masks[observer_index])
    note_status_arr = np.asarray(hgroup_state.observers.note_status[observer_index])
    base_possible_arr = np.asarray(hgroup_state.observers.base_possible[observer_index])
    card_zone_arr = np.asarray(hgroup_state.public.card_zone)

    # Build per-card notes for every live card.
    card_notes: dict[int, ProjectedCardNote] = {}
    for card_id in range(config.deck_size):
        zone = int(card_zone_arr[card_id])
        if zone == int(CardZone.UNASSIGNED):
            continue

        masks = note_kind_masks_arr[card_id]  # shape [num_note_kinds, num_identities]

        card_notes[card_id] = ProjectedCardNote(
            card_id=card_id,
            note_status=int(note_status_arr[card_id]),
            base_domain=base_possible_arr[card_id].copy(),
            play_mask=masks[int(ProjectedNoteKind.PLAY)].copy(),
            delayed_play_mask=masks[int(ProjectedNoteKind.DELAYED_PLAY)].copy(),
            five_save_mask=masks[int(ProjectedNoteKind.FIVE_SAVE)].copy(),
            two_save_mask=masks[int(ProjectedNoteKind.TWO_SAVE)].copy(),
            critical_save_mask=masks[int(ProjectedNoteKind.CRITICAL_SAVE)].copy(),
            num_ranks=config.num_ranks,
        )

    return ProjectedObserverNotes(
        observer_index=observer_index,
        slot_card_ids=hgroup_state.public.slot_card_ids,
        card_notes=card_notes,
        note_kind_masks=note_kind_masks_arr,
    )


def _identity_label(identity_index: int, num_ranks: int) -> str:
    """Return a compact ``'C#'`` label for one flat identity index."""
    color = identity_index // num_ranks
    rank = identity_index % num_ranks
    color_letter = _COLOR_LETTERS[color] if color < len(_COLOR_LETTERS) else f"C{color}"
    return f"{color_letter}{rank + 1}"


def render_note_string(card_note: ProjectedCardNote) -> str:
    """Return a compact human-readable note string for one ``ProjectedCardNote``.

    Produces one line per active note category in the form ``Label: [ids]``.
    Categories with empty masks are omitted. Empty cards with no active
    category return ``"(no note)"``.

    Args:
        card_note: The ``ProjectedCardNote`` to render.

    Returns:
        A newline-joined string of active note categories, or ``"(no note)"``
        when all masks are empty.
    """
    parts: list[str] = []

    mask_attrs: list[tuple[int, np.ndarray]] = [
        (int(ProjectedNoteKind.PLAY), card_note.play_mask),
        (int(ProjectedNoteKind.DELAYED_PLAY), card_note.delayed_play_mask),
        (int(ProjectedNoteKind.FIVE_SAVE), card_note.five_save_mask),
        (int(ProjectedNoteKind.TWO_SAVE), card_note.two_save_mask),
        (int(ProjectedNoteKind.CRITICAL_SAVE), card_note.critical_save_mask),
    ]

    for note_kind_idx, mask in mask_attrs:
        if not np.any(mask):
            continue
        label = _NOTE_KIND_LABELS.get(note_kind_idx, f"NoteKind{note_kind_idx}")
        ids = [
            _identity_label(i, card_note.num_ranks)
            for i, active in enumerate(mask)
            if active
        ]
        parts.append(f"{label}: [{', '.join(ids)}]")

    return "\n".join(parts) if parts else "(no note)"
