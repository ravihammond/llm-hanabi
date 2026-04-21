"""Observer-batched semantic-memory initialization for Milestone 2.

This module owns the slice-4 semantic-memory orchestration that sits on top of
Milestone 1 public transitions and card ids. It computes per-observer base
identity domains, initializes the observer-batched semantic stores, and builds
the root ``HGroupState`` without introducing clue semantics, note reasons, or
any replay-centered reconstruction.
"""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from .card_registry import CardRegistry
from .contradictions import allocate_contradiction_store
from .exclusions import allocate_exclusion_store
from .families import allocate_family_store
from .obligations import allocate_obligation_store
from .public_state import apply_public_transition, initialize_public_state
from .support import allocate_support_store
from .transition import PublicTransition
from .types import (
    CardZone,
    HGroupConfig,
    HGroupObserverBatchState,
    HGroupPublicState,
    HGroupState,
    NoteStatus,
    initialize_fault_state,
)

_STANDARD_RANK_COPY_COUNTS = (3, 2, 2, 2, 1)
_NUM_NOTE_KINDS = 0


def _identity_grid(config: HGroupConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return per-identity color and rank lookup tables.

    Produces two parallel arrays of length ``num_identities`` that map each
    flat identity index to its color and rank. Identity index ``i`` corresponds
    to color ``i // num_ranks`` and rank ``i % num_ranks``.

    Args:
        config: The fixed-capacity game configuration.

    Returns:
        A tuple ``(identity_colors, identity_ranks)`` where each array has
        shape ``[num_identities]`` and dtype ``int32``.
    """

    identity_indices = np.arange(config.num_identities, dtype=np.int32)
    return (
        identity_indices // config.num_ranks,
        identity_indices % config.num_ranks,
    )


def _identity_index(color: int, rank: int, config: HGroupConfig) -> int:
    """Return the flat semantic identity index for one ``(color, rank)`` pair.

    The index is computed as ``color * num_ranks + rank``, matching the layout
    produced by ``_identity_grid``.

    Args:
        color: Integer color index in ``[0, num_colors)``.
        rank: Integer rank index in ``[0, num_ranks)``.
        config: The fixed-capacity game configuration.

    Returns:
        The flat identity index in ``[0, num_identities)``.
    """

    return (int(color) * config.num_ranks) + int(rank)


def _deck_copy_counts(config: HGroupConfig) -> np.ndarray:
    """Return the total physical-copy count for each identity in standard Hanabi.

    Only supports the standard 5-rank Hanabi deck where rank 0 has 3 copies,
    ranks 1–3 have 2 copies each, and rank 4 has 1 copy. Raises if the
    config uses a non-standard rank count.

    Args:
        config: The fixed-capacity game configuration.

    Returns:
        An array of shape ``[num_identities]`` and dtype ``int32`` giving the
        total copy count for each ``(color, rank)`` identity.

    Raises:
        ValueError: If ``config.num_ranks`` does not equal 5 (standard deck).
    """

    if config.num_ranks != len(_STANDARD_RANK_COPY_COUNTS):
        raise ValueError(
            "Milestone 2 semantic memory currently assumes the standard 5-rank Hanabi deck."
        )

    counts = np.zeros(config.num_identities, dtype=np.int32)
    for color in range(config.num_colors):
        for rank, copies in enumerate(_STANDARD_RANK_COPY_COUNTS):
            counts[_identity_index(color, rank, config)] = copies
    return counts


def _live_hand_identity_mask(raw_state, registry: CardRegistry, config: HGroupConfig) -> np.ndarray:
    """Return visible true singleton masks for all currently live hand cards.

    Iterates over the registry's tracked cards and reads each card's true
    ``(color, rank)`` from the raw env state. This is the only function in this
    module that reads a true card identity from the raw env. Its output must
    only be used in observer-safe ways: visible opponent cards may use the
    singleton directly, but an observer must never see the singleton for their
    own hand cards.

    Args:
        raw_state: The raw env state from which to read ``player_hands``.
        registry: A ``CardRegistry`` consistent with ``raw_state``.
        config: The fixed-capacity game configuration.

    Returns:
        A boolean array of shape ``[deck_size, num_identities]`` where row
        ``card_id`` is a singleton True at the card's true identity if the
        card is currently in a hand, or all-False otherwise.
    """

    mask = np.zeros((config.deck_size, config.num_identities), dtype=bool)
    player_hands = np.asarray(raw_state.player_hands)

    for tracked_card in registry.cards:
        if tracked_card.zone != "hand":
            continue
        assert tracked_card.owner is not None
        assert tracked_card.slot is not None
        card_tensor = np.asarray(player_hands[tracked_card.owner, tracked_card.slot])
        if not np.any(card_tensor):
            continue
        color, rank = np.argwhere(card_tensor == 1)[0]
        mask[tracked_card.card_id, _identity_index(color, rank, config)] = True

    return mask


def _remaining_identity_counts_for_observer(
    observer_index: int,
    public_state: HGroupPublicState,
    live_identity_mask: np.ndarray,
    config: HGroupConfig,
) -> np.ndarray:
    """Return unseen copy counts after subtracting public and visible live cards.

    Computes the number of remaining unseen copies of each identity from this
    observer's perspective. Subtracts:

    1. Publicly revealed cards (discard and fireworks zones) using
       ``public_state.revealed_identity_mask``.
    2. Visible live opponent hand cards (cards not owned by ``observer_index``
       that are currently in a hand) using ``live_identity_mask``.

    The observer's own hand cards are explicitly NOT subtracted here. Their
    true identities are unknown to the observer, so they remain in the pool
    of candidate counts that constrains the hidden domain.

    Args:
        observer_index: Seat index of the observer whose perspective to compute.
        public_state: The current shared public-memory layer.
        live_identity_mask: True singleton masks for all live hand cards from
            ``_live_hand_identity_mask``.
        config: The fixed-capacity game configuration.

    Returns:
        An array of shape ``[num_identities]`` giving non-negative remaining
        copy counts after all public and visible opponent subtractions.
    """

    remaining_counts = _deck_copy_counts(config)
    public_zone_mask = np.isin(
        np.asarray(public_state.card_zone),
        [int(CardZone.DISCARD), int(CardZone.FIREWORKS)],
    )
    revealed_identity_mask = np.asarray(public_state.revealed_identity_mask)

    if np.any(public_zone_mask):
        remaining_counts -= revealed_identity_mask[public_zone_mask].sum(axis=0, dtype=np.int32)

    hand_zone_mask = np.asarray(public_state.card_zone) == int(CardZone.HAND)
    # Only subtract opponent hand cards; own hand true identities are unknown.
    opponent_visible_mask = hand_zone_mask & (np.asarray(public_state.card_owner) != observer_index)
    if np.any(opponent_visible_mask):
        remaining_counts -= live_identity_mask[opponent_visible_mask].sum(axis=0, dtype=np.int32)

    return np.maximum(remaining_counts, 0)


def _hidden_domain_mask_for_observer(
    observer_index: int,
    public_state: HGroupPublicState,
    live_identity_mask: np.ndarray,
    config: HGroupConfig,
) -> np.ndarray:
    """Return the observer-safe hidden-card domain mask for own-hand cards.

    For each card id in the deck, returns the set of identities consistent with:

    1. The card's public clue masks (color and rank possible masks).
    2. The observer's remaining copy counts (from
       ``_remaining_identity_counts_for_observer``).

    This function is observer-safe because it uses only public clue masks and
    the remaining-count vector derived from public/visible information. It never
    reads true identities for own-hand cards.

    The returned mask is suitable for all cards in the observer's own hand.
    For visible opponent cards, use ``live_identity_mask`` directly instead.

    Args:
        observer_index: Seat index of the observer.
        public_state: The current shared public-memory layer.
        live_identity_mask: True singleton masks for all live hand cards.
        config: The fixed-capacity game configuration.

    Returns:
        A boolean array of shape ``[deck_size, num_identities]`` where each
        row is the public-clue-consistent, copy-count-constrained identity
        domain for that card from this observer's perspective.
    """

    remaining_counts = _remaining_identity_counts_for_observer(
        observer_index,
        public_state,
        live_identity_mask,
        config,
    )
    identity_colors, identity_ranks = _identity_grid(config)
    card_color_possible_mask = np.asarray(public_state.card_color_possible_mask)
    card_rank_possible_mask = np.asarray(public_state.card_rank_possible_mask)

    hidden_domain_mask = np.zeros((config.deck_size, config.num_identities), dtype=bool)
    for card_id in range(config.deck_size):
        color_mask = card_color_possible_mask[card_id]
        rank_mask = card_rank_possible_mask[card_id]
        # Intersect the public clue domain with the remaining-copy constraint.
        hidden_domain_mask[card_id] = (
            color_mask[identity_colors]
            & rank_mask[identity_ranks]
            & (remaining_counts > 0)
        )

    return hidden_domain_mask


def compute_base_identity_domain_for_observer(
    observer_index: int,
    raw_state,
    public_state: HGroupPublicState,
    registry: CardRegistry,
    config: HGroupConfig,
):
    """Return the observer-specific base identity domains for all stable card ids.

    Returns a domain array that encodes the correct information boundary for
    this observer:

    - ``UNASSIGNED`` cards: all-False (not yet in play).
    - ``DISCARD`` and ``FIREWORKS`` zone cards: the public revealed singleton.
    - Visible opponent hand cards (cards not owned by ``observer_index``):
      the exact true singleton from ``_live_hand_identity_mask``.
    - Own hand cards (owned by ``observer_index``): the observer-safe hidden
      domain from ``_hidden_domain_mask_for_observer``, which uses only public
      clue masks and remaining copy counts.

    This function reads true card identities from ``raw_state`` via
    ``_live_hand_identity_mask``, but the true identities are only placed in
    the domain for visible opponent cards, never for own-hand cards.

    Args:
        observer_index: Seat index of the observer; must be in
            ``[0, config.num_players)``.
        raw_state: The raw env state. Read only to resolve live hand identities.
        public_state: The current shared public-memory layer.
        registry: A ``CardRegistry`` consistent with ``raw_state``.
        config: The fixed-capacity game configuration.

    Returns:
        A JAX boolean array of shape ``[deck_size, num_identities]`` giving the
        base identity domain for each stable card id from this observer's view.

    Raises:
        ValueError: If ``observer_index`` is outside ``[0, config.num_players)``.
    """

    if not 0 <= observer_index < config.num_players:
        raise ValueError(
            f"Expected observer_index in [0, {config.num_players}), got {observer_index}."
        )

    card_zone = np.asarray(public_state.card_zone)
    card_owner = np.asarray(public_state.card_owner)
    revealed_identity_mask = np.asarray(public_state.revealed_identity_mask)
    live_identity_mask = _live_hand_identity_mask(raw_state, registry, config)
    hidden_domain_mask = _hidden_domain_mask_for_observer(
        observer_index,
        public_state,
        live_identity_mask,
        config,
    )

    base_possible = np.zeros((config.deck_size, config.num_identities), dtype=bool)
    for card_id in range(config.deck_size):
        zone = int(card_zone[card_id])
        if zone == int(CardZone.UNASSIGNED):
            continue
        if zone in (int(CardZone.DISCARD), int(CardZone.FIREWORKS)):
            base_possible[card_id] = revealed_identity_mask[card_id]
            continue
        if int(card_owner[card_id]) != observer_index:
            base_possible[card_id] = live_identity_mask[card_id]
            continue
        base_possible[card_id] = hidden_domain_mask[card_id]

    return jnp.asarray(base_possible)


def compute_base_identity_domains(
    raw_state,
    public_state: HGroupPublicState,
    registry: CardRegistry,
    config: HGroupConfig,
):
    """Return the full observer-batched base identity-domain tensor.

    Calls ``compute_base_identity_domain_for_observer`` for each seat and
    stacks the results into a single batched JAX array.

    Args:
        raw_state: The raw env state.
        public_state: The current shared public-memory layer.
        registry: A ``CardRegistry`` consistent with ``raw_state``.
        config: The fixed-capacity game configuration.

    Returns:
        A JAX boolean array of shape ``[num_players, deck_size, num_identities]``
        containing each observer's base identity domain.
    """

    domains = [
        np.asarray(
            compute_base_identity_domain_for_observer(
                observer_index,
                raw_state,
                public_state,
                registry,
                config,
            )
        )
        for observer_index in range(config.num_players)
    ]
    return jnp.asarray(np.stack(domains, axis=0))


def _compute_visible_to_observer(public_state: HGroupPublicState, config: HGroupConfig) -> jnp.ndarray:
    """Return whether each observer can directly see a live card identity.

    An observer can see a card if and only if it is currently in a hand zone
    and is owned by a different player. Own-hand cards are hidden.

    Args:
        public_state: The current shared public-memory layer.
        config: The fixed-capacity game configuration.

    Returns:
        A JAX boolean array of shape ``[num_players, deck_size]`` where entry
        ``[observer, card_id]`` is True when ``observer`` can directly see
        ``card_id``'s true identity.
    """

    hand_zone_mask = np.asarray(public_state.card_zone) == int(CardZone.HAND)
    card_owner = np.asarray(public_state.card_owner)

    visible_to_observer = np.zeros((config.num_players, config.deck_size), dtype=bool)
    for observer_index in range(config.num_players):
        visible_to_observer[observer_index] = hand_zone_mask & (card_owner != observer_index)
    return jnp.asarray(visible_to_observer)


def _compute_visible_identity_mask(
    raw_state,
    public_state: HGroupPublicState,
    registry: CardRegistry,
    config: HGroupConfig,
) -> jnp.ndarray:
    """Return exact visible singleton identities for live opponent cards.

    For each observer, fills in the true singleton identity for every card
    visible to that observer (i.e. live opponent hand cards). Non-visible cards
    and public-zone cards receive all-False rows.

    This function reads true card identities from ``raw_state`` (via
    ``_live_hand_identity_mask``) and scatters them into the observer-batched
    output only for positions where ``visible_to_observer`` is True.

    Args:
        raw_state: The raw env state. Read to resolve live hand card identities.
        public_state: The current shared public-memory layer.
        registry: A ``CardRegistry`` consistent with ``raw_state``.
        config: The fixed-capacity game configuration.

    Returns:
        A JAX boolean array of shape
        ``[num_players, deck_size, num_identities]`` where
        ``result[observer, card_id]`` is a singleton True at the card's true
        identity when the observer can see it, and all-False otherwise.
    """

    visible_to_observer = np.asarray(_compute_visible_to_observer(public_state, config))
    live_identity_mask = _live_hand_identity_mask(raw_state, registry, config)
    visible_identity_mask = np.zeros(
        (config.num_players, config.deck_size, config.num_identities),
        dtype=bool,
    )

    for observer_index in range(config.num_players):
        visible_identity_mask[observer_index, visible_to_observer[observer_index]] = live_identity_mask[
            visible_to_observer[observer_index]
        ]

    return jnp.asarray(visible_identity_mask)


def _initialize_note_status(
    public_state: HGroupPublicState,
    visible_to_observer: np.ndarray,
    config: HGroupConfig,
) -> jnp.ndarray:
    """Return the Milestone 2 note-status projection stub for all observers.

    Assigns ``NoteStatus`` values per ``(observer, card_id)`` pair based on
    zone and visibility:

    - ``EMPTY``: card is in ``UNASSIGNED`` zone (not yet in play).
    - ``PUBLIC_REVEALED``: card is in ``DISCARD`` or ``FIREWORKS`` zone.
    - ``VISIBLE_EXACT``: card is a live hand card visible to this observer
      (i.e. an opponent card).
    - ``HIDDEN_BASE_ONLY``: card is a live hand card hidden from this observer
      (i.e. an own-hand card).

    Args:
        public_state: The current shared public-memory layer.
        visible_to_observer: Boolean array of shape ``[num_players, deck_size]``
            from ``_compute_visible_to_observer``.
        config: The fixed-capacity game configuration.

    Returns:
        A JAX int32 array of shape ``[num_players, deck_size]`` giving the
        ``NoteStatus`` value for each (observer, card) pair.
    """

    card_zone = np.asarray(public_state.card_zone)
    note_status = np.full(
        (config.num_players, config.deck_size),
        int(NoteStatus.EMPTY),
        dtype=np.int32,
    )

    for observer_index in range(config.num_players):
        for card_id in range(config.deck_size):
            zone = int(card_zone[card_id])
            if zone == int(CardZone.UNASSIGNED):
                continue
            if zone in (int(CardZone.DISCARD), int(CardZone.FIREWORKS)):
                note_status[observer_index, card_id] = int(NoteStatus.PUBLIC_REVEALED)
                continue
            if visible_to_observer[observer_index, card_id]:
                note_status[observer_index, card_id] = int(NoteStatus.VISIBLE_EXACT)
                continue
            note_status[observer_index, card_id] = int(NoteStatus.HIDDEN_BASE_ONLY)

    return jnp.asarray(note_status)


def recompute_derived_caches(hgroup_state: HGroupState) -> HGroupState:
    """Rebuild the Milestone 2 derived caches from current root-state inputs only.

    This function rebuilds ``active_possible_cache``, ``active_inferred_cache``,
    ``note_kind_masks``, and ``note_status`` from the values already stored in
    ``hgroup_state``. It is safe to call after corrupting those cache fields to
    restore the Milestone 2 contract.

    **Important contract boundaries:**

    - This function trusts ``visible_to_observer``, ``visible_identity_mask``,
      and ``base_possible`` as already-authoritative inputs. It reads them
      directly from ``hgroup_state.observers``.
    - It does NOT recompute ``visible_to_observer``, ``visible_identity_mask``,
      or ``base_possible`` from the raw env state or registry. If those fields
      are stale or corrupted, this function will produce incorrect caches.
    - It is NOT a full recompute from raw env inputs. To advance the full root
      state by one real environment transition (including updating visibility
      and base domains), use ``update_hgroup_state`` instead.
    - In Milestone 2, ``active_possible_cache`` and ``active_inferred_cache``
      collapse to ``base_possible`` because no semantic families or exclusions
      are active yet.
    """

    note_kind_masks = jnp.zeros_like(hgroup_state.observers.note_kind_masks, dtype=bool)
    note_status = _initialize_note_status(
        hgroup_state.public,
        np.asarray(hgroup_state.observers.visible_to_observer),
        hgroup_state.config,
    )
    observers = replace(
        hgroup_state.observers,
        active_possible_cache=hgroup_state.observers.base_possible,
        active_inferred_cache=hgroup_state.observers.base_possible,
        note_kind_masks=note_kind_masks,
        note_status=note_status,
    )
    return replace(hgroup_state, observers=observers)


def initialize_observer_batch(
    raw_state,
    public_state: HGroupPublicState,
    registry: CardRegistry,
    config: HGroupConfig,
) -> HGroupObserverBatchState:
    """Build the observer-batched semantic-memory state for a reset snapshot.

    Computes all per-observer visibility, base domains, and derived caches
    from scratch using the current raw env state and public layer. All
    semantic record stores are initialized empty.

    This function is appropriate only at reset time (turn 0). For advancing
    the state by one env transition after the game has started, use
    ``update_hgroup_state`` instead.

    Args:
        raw_state: The raw env reset state.
        public_state: The initialized ``HGroupPublicState`` for the same state.
        registry: A ``CardRegistry`` seeded from ``raw_state``.
        config: The fixed-capacity game configuration.

    Returns:
        A fully initialized ``HGroupObserverBatchState`` with correct visibility
        flags, base domains, and derived caches for every observer seat, and
        all record stores empty.
    """

    visible_to_observer = _compute_visible_to_observer(public_state, config)
    visible_identity_mask = _compute_visible_identity_mask(
        raw_state,
        public_state,
        registry,
        config,
    )
    base_possible = compute_base_identity_domains(raw_state, public_state, registry, config)
    note_kind_masks = jnp.zeros(
        (config.num_players, config.deck_size, _NUM_NOTE_KINDS, config.num_identities),
        dtype=bool,
    )

    observers = HGroupObserverBatchState(
        observer_index=jnp.arange(config.num_players, dtype=jnp.int32),
        visible_to_observer=visible_to_observer,
        visible_identity_mask=visible_identity_mask,
        base_possible=base_possible,
        active_possible_cache=base_possible,
        active_inferred_cache=base_possible,
        note_kind_masks=note_kind_masks,
        note_status=jnp.zeros((config.num_players, config.deck_size), dtype=jnp.int32),
        families=allocate_family_store(config),
        exclusions=allocate_exclusion_store(config),
        obligations=allocate_obligation_store(config),
        supports=allocate_support_store(config),
        contradictions=allocate_contradiction_store(config),
    )
    hgroup_state = HGroupState(
        config=config,
        public=public_state,
        observers=observers,
        fault=initialize_fault_state(),
    )
    return recompute_derived_caches(hgroup_state).observers


def initialize_hgroup_state(
    raw_state,
    registry: CardRegistry,
    config: HGroupConfig,
) -> HGroupState:
    """Initialize the full Milestone 2 root state from a reset-time env state.

    Composes public-state initialization, observer-batch initialization, and
    fault-state initialization into a single root ``HGroupState``.

    This function must only be called at reset time (turn 0). The resulting
    state has all semantic stores empty, no active faults, and all observer
    caches computed from authoritative reset-time inputs.

    For advancing the root state after a real env step, use
    ``update_hgroup_state`` instead.

    Args:
        raw_state: The raw env state at turn 0.
        registry: A ``CardRegistry`` seeded from the same reset state.
        config: The fixed-capacity Milestone 2 configuration.

    Returns:
        A fully initialized ``HGroupState`` ready for the first real transition.
    """

    public_state = initialize_public_state(raw_state, registry, config)
    observers = initialize_observer_batch(raw_state, public_state, registry, config)
    return HGroupState(
        config=config,
        public=public_state,
        observers=observers,
        fault=initialize_fault_state(),
    )


def update_hgroup_state(
    prev_hgroup_state: HGroupState,
    prev_registry: CardRegistry,
    transition: PublicTransition,
    post_raw_state,
    post_registry: CardRegistry,
) -> HGroupState:
    """Advance the full Milestone 2 root state by one real environment transition.

    This is the canonical entry point for advancing HSM state after a real env
    step. It threads the public-state update, observer visibility recompute,
    base-domain recompute, and derived-cache recompute together in the correct
    order.

    The update proceeds in three stages:

    1. Apply the public transition to produce the new ``HGroupPublicState``.
    2. Recompute ``visible_to_observer``, ``visible_identity_mask``, and
       ``base_possible`` from the post-transition raw env state and registry.
    3. Rebuild derived caches (``active_possible_cache``,
       ``active_inferred_cache``, ``note_kind_masks``, ``note_status``) from
       the updated observer inputs via ``recompute_derived_caches``.

    Semantic stores (families, exclusions, obligations, supports, contradictions)
    are carried forward unchanged in Milestone 2. Later milestones will add
    semantic update logic here.

    This function does not depend on any historical snapshots. All new state is
    derived purely from the previous state, the transition record, and the
    post-transition env inputs (no-replay invariant).

    Args:
        prev_hgroup_state: The full root semantic-memory state before this
            transition.
        prev_registry: The ``CardRegistry`` state **before** this transition.
            Required by ``apply_public_transition`` to look up the new card id
            on a draw.
        transition: The typed public transition record extracted from the env
            step by Milestone 1.
        post_raw_state: The raw env state **after** the transition. Used to
            recompute visibility and base identity domains.
        post_registry: The ``CardRegistry`` state **after** the transition.
            Used to resolve live hand card identities in the post-transition
            state.

    Returns:
        A new ``HGroupState`` reflecting the full post-transition semantic
        memory. Array shapes and dataclass field sets are identical to the
        input state (static-shape invariant).
    """

    config = prev_hgroup_state.config

    # Stage 1: apply the public transition.
    new_public = apply_public_transition(
        prev_hgroup_state.public,
        transition,
        prev_registry,
        post_raw_state,
        config,
    )

    # Stage 2: recompute visibility and base domains from the post-transition
    # raw state. These depend on who can see which live cards after the move.
    new_visible_to_observer = _compute_visible_to_observer(new_public, config)
    new_visible_identity_mask = _compute_visible_identity_mask(
        post_raw_state, new_public, post_registry, config
    )
    new_base_possible = compute_base_identity_domains(
        post_raw_state, new_public, post_registry, config
    )

    prev_obs = prev_hgroup_state.observers
    updated_observers = replace(
        prev_obs,
        visible_to_observer=new_visible_to_observer,
        visible_identity_mask=new_visible_identity_mask,
        base_possible=new_base_possible,
    )

    # Assemble an intermediate state with updated public and observer fields
    # before rebuilding derived caches.
    intermediate_state = replace(
        prev_hgroup_state,
        public=new_public,
        observers=updated_observers,
    )

    # Stage 3: rebuild derived caches from the now-authoritative visibility and
    # base-domain fields. In Milestone 2, this collapses caches to base_possible.
    return recompute_derived_caches(intermediate_state)
