# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare bounded clue meanings from original facts and conditioned support."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority as public_authority
from . import (
    card_rules,
    conditioning,
    connection_rules,
    hsm_types,
    prospective,
    provenance,
    records,
    save_rules,
    support_lanes,
)


class ClueContext(NamedTuple):
    """Share original permissions and candidate recipient domains."""

    clue: hsm_types.PublicClue
    conditioned: object
    gotten: jax.Array
    known_trash: jax.Array
    sources: jax.Array
    witnesses: jax.Array
    focus_slots: jax.Array
    dead: jax.Array
    observer_ids: jax.Array


class TouchFacts(NamedTuple):
    """Keep clean-touch trust distinct from a named Save's side exception."""

    new: jax.Array
    useful: jax.Array
    clean: jax.Array
    known_side: jax.Array
    focus_bad: jax.Array
    side_bad: jax.Array
    outside: jax.Array
    valid: jax.Array
    side_bad_slots: jax.Array


class TouchInputs(NamedTuple):
    """Share original touch premises before and after recognizing clue meanings."""

    known: jax.Array
    new: jax.Array
    useful: jax.Array
    reserved: jax.Array
    side: jax.Array
    redundant: jax.Array
    source_valid: jax.Array


class ClueJudgement(NamedTuple):
    """Keep actor rule reasons before final precedence and evidence admission."""

    visible: jax.Array
    recognized: jax.Array
    raw_touch: jax.Array
    required: jax.Array
    connection_bad: jax.Array
    protection: jax.Array
    exception: jax.Array
    focused_follow: jax.Array
    focused_violation: jax.Array
    good_touch: jax.Array
    bad_touch: jax.Array


class Interpretation(NamedTuple):
    """Share one local rule result between retention and availability consumers."""

    context: ClueContext
    touch: TouchFacts
    connected: connection_rules.Result
    saved: save_rules.SaveResult
    classification: hsm_types.HSMClassification
    trusted: jax.Array
    minimum_value: jax.Array
    judgement: ClueJudgement


def _contained(values, allowed):
    """Require nonempty identity words wholly covered by a predicate.

    Args:
        values: Identity words to test.
        allowed: Broadcastable allowed identity words.

    Returns:
        Boolean subset proofs with empty evidence excluded.
    """
    # An empty failed domain never becomes proof by vacuous containment.
    return (values != 0) & ((values & ~allowed) == 0)


def _singleton(values):
    """Recognize one independently supported identity without choosing it.

    Args:
        values: Packed identity words.

    Returns:
        Boolean words containing exactly one set bit.
    """
    # Removing the lowest set bit empties exactly the singleton words.
    return (values != 0) & ((values & (values - jnp.uint32(1))) == 0)


def _target(values, clue):
    """Read recipient hand values from every observer's original scope.

    Args:
        values: Card values with game, observer, owner and hand axes.
        clue: Public clue with one recipient per game.

    Returns:
        Values with the owner axis replaced by each game's recipient.
    """
    # Every observer keeps a separate interpretation of the same recipient hand.
    games = jnp.arange(values.shape[0])[:, None]
    observers = jnp.arange(values.shape[1])[None, :]
    return values[games, observers, clue.target[:, None]]


def _chop_slots(state, clue):
    """Find the first occupied recipient card without a positive literal clue.

    Args:
        state: Original public positive-clue ledger.
        clue: Public recipient hand geometry.

    Returns:
        Chop slots [B], or the hand size when every card is protected.
    """
    # Named roles affect focus newness, but only literal touch moves Chop.
    return _all_chop_slots(state)[jnp.arange(clue.target.shape[0]), clue.target]


def _all_chop_slots(state):
    """Read each owner's first occupied card without a positive literal clue."""
    # All named Save rules use this same public ordering of original cards.
    ids = state.hand_card_ids
    positive = state.literal_positive[jnp.arange(ids.shape[0])[:, None],
                                      jnp.maximum(ids.reshape((ids.shape[0], -1)), 0)]
    positive = positive.reshape(ids.shape)
    slots = jnp.arange(ids.shape[-1])
    return jnp.min(jnp.where((ids >= 0) & ~positive, slots, ids.shape[-1]), axis=-1)


def _focus_slots(state, clue, gotten):
    """Choose Chop for multiple new touches, otherwise the newest new card.

    Args:
        state: Original literal positive flags.
        clue: Original public recipient and touched slots.
        gotten: Original positive or established-role flags [B, O, P, H].

    Returns:
        Observer-specific focus slots [B, O], or -1 for empty clues.
    """
    # Chop depends on literal protection; named roles separately affect newness.
    ids = clue.recipient_card_ids
    slots = jnp.arange(ids.shape[-1])
    chop = _chop_slots(state, clue)
    touched = clue.touched[:, None, :]
    new = touched & ~_target(gotten, clue)
    newest_new = jnp.max(jnp.where(new, slots, -1), axis=-1)
    newest_touch = jnp.max(jnp.where(touched, slots, -1), axis=-1)
    chop_new = jnp.any(new & (slots == chop[:, None, None]), axis=-1)
    multiple = (jnp.sum(new, axis=-1) >= 2) & chop_new

    return jnp.where(multiple, chop[:, None],
                     jnp.where(newest_new >= 0, newest_new, newest_touch))


def _sources(state, authority, clue, dead, readers, support, observer_ids):
    """Restore original giver visibility without revealing an observer's hand.

    Args:
        state: Original ordinary support and useful permissions.
        authority: Physical cards, read only outside the concealed reader hands.
        clue: Original giver seats.
        dead: Public permanent Trash words [B].
        readers: Supplier-reader masks [B, O, P, H, giver], or None for the
            actor-only profile whose giver consumes owner support directly.
        support: Original or candidate owner support [B, O, P, H].

    Returns:
        Source domains and independently guaranteed identity witnesses.
    """
    # A supplied reader frame preserves the original semantic-versus-ordinary
    # dispatch; SELF numerical knowledge cannot silently cross hidden readers.
    seats = jnp.arange(support.shape[2])
    owner = seats[None, None, :, None]
    observer = observer_ids[:, :, None, None]
    giver = clue.giver[:, None, None, None]
    visible = (owner != observer) & (owner != giver)
    physical = public_authority.pack_identities(authority.player_hands)
    physical = public_authority.legacy_visible_source_masks(state.hand_card_ids, physical)
    sources = support
    if readers is not None:
        selected = jnp.take_along_axis(readers, clue.giver[:, None, None, None, None], axis=-1)[..., 0]
        sources = jnp.where(owner == observer, selected, support)
        sources = jnp.where(owner == giver, support, sources)
    sources = jnp.where(visible, sources & physical[:, None, :, :], sources)

    # Foreign hidden possibilities do not establish what the giver actually saw.
    live = sources & ~dead[:, None, None, None]
    positive = (state.ready.good_touch_masks != 0)
    positive |= jnp.any(state.ready.role_masks[..., :3] != 0, axis=-1)
    witness = jnp.where(visible | _singleton(sources), sources,
                        jnp.where(positive & _singleton(live), live, 0))
    return sources, witness


def _context(state, authority, clue, topology, prepared):
    """Prepare a narrow conditioned frame without manufacturing permissions.

    Args:
        state: Original immutable ready boundary.
        authority: Original physical authority with masked frame access.
        clue: Public selected clue.
        topology: Static player and hand dimensions.
        prepared: Shared original observer frames for this operation.

    Returns:
        Shared candidate facts retaining all original permission references.
    """
    # Literal conditioning changes both touched and untouched recipient cards.
    conditioned = conditioning.condition_prepared(state, authority, clue, topology, prepared)
    ids = state.hand_card_ids
    positive = state.literal_positive[jnp.arange(ids.shape[0])[:, None, None],
                                      jnp.maximum(ids, 0)]
    gotten = positive[:, None, :, :] | jnp.any(state.ready.role_masks != 0, axis=-1)
    gotten &= (ids >= 0)[:, None, :, :]
    dead = card_rules.dead_mask(authority)
    trash = _contained(state.ready.support_masks,
                       dead[:, None, None, None] | state.ready.duplicated_masks)
    sources, witnesses = _sources(state, authority, clue, dead,
                                  conditioned.original_supplier_readers,
                                  state.ready.support_masks, prepared.observer_ids)

    return ClueContext(clue, conditioned, gotten, trash, sources, witnesses,
                       _focus_slots(state, clue, gotten), dead, prepared.observer_ids)


def _existing_counts(context):
    """Count original useful-source possibilities with foreign hidden proof.

    Args:
        context: Original giver-safe sources and observer-local protection.

    Returns:
        Original possible useful-copy counts [B, O, 25].
    """
    # A hidden foreign possibility contributes only its independent witness.
    seats = jnp.arange(context.gotten.shape[2])
    hidden = (context.observer_ids[:, :, None, None] == seats[None, None, :, None])
    hidden &= seats[None, None, :, None] != context.clue.giver[:, None, None, None]
    evidence = jnp.where(hidden, context.witnesses, context.sources)
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    return jnp.sum(context.gotten[..., None] & ((evidence[..., None] & bits) != 0),
                    axis=(2, 3))


def _recipient_useful(state, context):
    """Read recipient useful words without borrowing the giver's protected copy.

    Args:
        state: Original role, support and independent duplicate facts.
        context: Shared candidate frame.

    Returns:
        Useful recipient identities before masking known or excused side cards.
    """
    # The giver's own protected uncertainty survives every observer's learning.
    clue = context.clue
    games = jnp.arange(context.gotten.shape[0])[:, None]
    observers = jnp.arange(context.gotten.shape[1])[None, :]
    giver_support = state.ready.support_masks[games, observers, clue.giver[:, None]]
    giver_gotten = context.gotten[games, observers, clue.giver[:, None]]
    giver_possible = provenance.union(jnp.where(giver_gotten, giver_support, 0), axis=-1)
    useful = _target(context.conditioned.support_masks, clue)
    useful &= clue.identity_mask[:, None, None] & ~context.dead[:, None, None]
    return useful & ~_target(state.ready.duplicated_masks, clue) & ~giver_possible[..., None]


def _useful(context, new, known_side):
    """Calculate final bad-copy words after the side exception is established.

    Args:
        context: Shared original sources and candidate recipient domains.
        new: Original newly touched card flags [B, O, H].
        known_side: Original or independently redundant side cards [B, O, H].

    Returns:
        Bad identity words and unexcused outside-bad identity words.
    """
    # Count original protected sources once before adding this clue's new touches.
    clue = context.clue
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    counts = _existing_counts(context)
    new_useful = new & ~known_side
    sources = _target(context.sources, clue) & clue.identity_mask[:, None, None]
    present = (sources[..., None] & bits) != 0
    added = jnp.sum(new_useful[..., None] & present, axis=2)
    duplicated = counts[:, :, None, :] + added[:, :, None, :] - new_useful[..., None] >= 1
    bad_bits = present & duplicated
    bad = provenance.union(jnp.where(bad_bits, bits, 0), axis=-1)
    bad |= sources & context.dead[:, None, None]
    outside = sources & ~bad
    return bad, jnp.where(known_side, 0, outside)


def _focus_has_pending_finesse(state, context):
    """Check original Finesse membership before sharing a new focus reservation.

    Args:
        state: Original retained groups and observer-specific supported words.
        context: Original clue geometry and actual observer IDs.

    Returns:
        Whether an eligible old Finesse could already protect the chosen focus.
    """
    # Read the existing original registry once. Its extra sentinel row keeps
    # absent cards outside every candidate without overwriting original card0.
    batch, observers = context.focus_slots.shape
    games = jnp.arange(batch)[:, None]
    columns = jnp.arange(observers)[None, :]
    cards = state.hand_card_ids.reshape((batch, -1))
    positions = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    lookup = jnp.zeros((batch, observers, hsm_types.MAX_CARDS + 1), jnp.uint32)
    words = state.ready.support_masks.reshape((batch, observers, -1))
    lookup = lookup.at[games[..., None], columns[..., None], positions[:, None]].set(words)
    bank = state.clues
    routes = jax.tree.map(lambda value: value[games, context.observer_ids], bank.play_routes)
    old_focus = bank.focus_card_ids[games, context.observer_ids]
    old_words = jnp.take_along_axis(lookup, jnp.maximum(old_focus, 0), -1)
    alive = bank.accepted[games, context.observer_ids][..., None] & routes.alive
    alive &= (old_focus >= 0)[..., None] & ((old_words[..., None] & routes.identity_masks) != 0)

    # Disabled, passed, removed and incompatible originals cannot change
    # newness. A conditional window names a role only with one eligible card.
    ids = routes.candidate_ids
    # Candidate axes are just a list of original IDs for each observer. Gather
    # that list directly instead of constructing coordinates for every axis.
    requested = jnp.maximum(ids, 0).reshape((batch, observers, -1))
    original = jnp.take_along_axis(lookup, requested, -1).reshape(ids.shape)
    position = jnp.arange(ids.shape[-1])
    valid = ((routes.candidate_enabled[..., None] >> position) & 1) != 0
    valid &= (ids >= 0) & (position >= routes.cursor[..., None])
    valid &= (original & routes.stage_identity_masks[..., None]) != 0
    valid &= ~routes.conditional[..., None] | (valid.sum(-1) == 1)[..., None]
    stage = (routes.stage_roles == 3) & ~routes.done & ~routes.stage_retired
    focus = jnp.take_along_axis(context.clue.recipient_card_ids[:, None],
        jnp.maximum(context.focus_slots, 0)[..., None], -1)[..., 0]
    member = (ids == focus[..., None, None, None, None])
    member &= ids != old_focus[..., None, None, None]
    return jnp.any(alive[..., None, None] & stage[..., None] & valid & member,
                   axis=(2, 3, 4, 5))


def _prepare_touch_inputs(state, context):
    """Prepare original recipient words and the possible side waiver once.

    Args:
        state: Original prepared facts.
        context: Shared original and candidate facts.

    Returns:
        Shared touch premises without calculating provisional bad-copy words.
    """
    # A singleton useful focus may cover sides that are already expendable.
    clue = context.clue
    known = _target(context.known_trash, clue)
    new = clue.touched[:, None, :] & ~_target(context.gotten, clue)
    useful = _recipient_useful(state, context)
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    reserved = jnp.take_along_axis(jnp.where(known, 0, useful), focus, axis=-1)[..., 0]
    source = jnp.take_along_axis(_target(context.sources, clue), focus, axis=-1)[..., 0]
    side = clue.touched[:, None, :] & (jnp.arange(known.shape[-1]) != focus)
    covered = _contained(_target(context.conditioned.support_masks, clue),
                         context.dead[:, None, None] | reserved[..., None]
                         | _target(state.ready.duplicated_masks, clue))
    redundant = (_singleton(reserved) & ((source & reserved) != 0)
                 & jnp.any(side, axis=-1) & jnp.all(~side | covered, axis=-1))
    # Reserving the focus can excuse another possible copy of that identity.
    # It cannot turn unrelated Trash first learned from this clue into old Trash.
    eligible = (_target(state.ready.support_masks, clue) & reserved[..., None]) != 0
    redundant &= jnp.all(~side | ~new | known | eligible, axis=-1)
    # An optional old duty can make this original already gotten in one local
    # meaning, changing the focus. Such a clue has no shared fresh reservation.
    changing_focus = (new.sum(-1) >= 2) & _focus_has_pending_finesse(state, context)
    redundant &= ~changing_focus
    source_valid = jnp.all(~clue.touched[:, None, :]
                           | (_target(context.sources, clue) != 0), axis=-1)
    return TouchInputs(known, new, useful, reserved, side, redundant, source_valid)


def _touch_sides(prepared, recognized=None):
    """Read the provisional or recognized side waiver from shared premises.

    Args:
        prepared: Original touch words and possible independently redundant side.
        recognized: Established Play and Save words, or None before building them.

    Returns:
        Known or excused side flags and the remaining useful recipient words.
    """
    # A final Five needs its completion or Save meaning before excusing a dead
    # side. Other unique useful touches keep their independent Good Touch rule.
    redundant = prepared.redundant
    if recognized is not None:
        final_five = (prepared.reserved & jnp.uint32(support_lanes.FIVES)) != 0
        redundant &= ~final_five | _contained(prepared.reserved, recognized)
    known_side = prepared.known | (prepared.side & redundant[..., None])
    return known_side, jnp.where(known_side, 0, prepared.useful)


def _touch_values(state, context, recognized=None, *, prepared=None):
    """Apply the final side waiver before checking original touch risks.

    Args:
        state: Original prepared facts for direct component callers.
        context: Shared original and candidate facts.
        recognized: Established meanings, or None for the provisional side rule.
        prepared: Shared touch premises, or None to prepare them for this caller.

    Returns:
        Shared touch evidence with separate focus and side violations.
    """
    # Production reuses the premises that supplied its provisional connection
    # inputs. Direct component callers still receive the same complete result.
    if prepared is None:
        prepared = _prepare_touch_inputs(state, context)
    known_side, useful = _touch_sides(prepared, recognized)
    new, side = prepared.new, prepared.side
    bad, outside = _useful(context, new, known_side)

    # Only newly promised cards are checked; focus never receives a side waiver.
    checked = new & (~known_side | ~side)
    source_valid = prepared.source_valid
    clean = source_valid & ~jnp.any(checked & (bad != 0), axis=-1)
    clean &= jnp.all(~checked | (outside != 0) | known_side, axis=-1)
    focus_bad = source_valid & jnp.any(checked & ~side & (bad != 0), axis=-1)
    side_bad_slots = source_valid[..., None] & checked & side & (bad != 0)
    side_bad = jnp.any(side_bad_slots, axis=-1)
    return TouchFacts(new, useful, clean, known_side, focus_bad, side_bad, outside,
                       source_valid, side_bad_slots)


def _direct_masks(state, authority, context):
    """Separate immediate identities from higher-rank focus possibilities.

    Args:
        state: Original independent duplicate and positive evidence.
        authority: Original public board.
        context: Shared candidate recipient domains and focus geometry.

    Returns:
        Immediate identities and future focus identities [B, O], before routes.
    """
    # Exclude original independent useful copies only for a newly focused card.
    clue = context.clue
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    domains = _target(context.conditioned.support_masks, clue)
    domain = jnp.take_along_axis(domains, focus, axis=-1)[..., 0]
    domain &= clue.identity_mask[:, None] & ~context.dead[:, None]
    duplicates = jnp.take_along_axis(_target(state.ready.duplicated_masks, clue),
                                     focus, axis=-1)[..., 0]
    ids = state.hand_card_ids[:, None, :, :]
    focus_ids = jnp.take_along_axis(clue.recipient_card_ids[:, None, :], focus, axis=-1)
    independent = context.gotten & (ids != focus_ids[..., None])
    # Other cards in the recipient's hand stay hidden when interpreting their
    # new focus. Scoped duplicates and conditioned counts already exclude
    # proved copies; an outside viewer's physical witness cannot choose which
    # of the recipient's ambiguous cards holds an identity.
    owners = jnp.arange(ids.shape[2])[None, None, :, None]
    independent &= owners != clue.target[:, None, None, None]
    guarantees = provenance.union(jnp.where(independent, context.witnesses, 0), axis=(2, 3))
    games = jnp.arange(domain.shape[0])[:, None]
    observers = jnp.arange(domain.shape[1])[None, :]
    guarantees |= context.conditioned.original_required_masks[games, observers, clue.giver[:, None]]
    gotten = jnp.take_along_axis(_target(context.gotten, clue), focus, axis=-1)[..., 0]
    domain &= ~jnp.where(gotten, 0, duplicates | guarantees)
    playable = card_rules.playable_mask(authority)[:, None]

    return domain & playable, domain & ~playable


def _possible_save_masks(state, authority, context, future_masks, useful):
    """Keep only future identities that meet necessary named Save conditions.

    Args:
        state: Original public positive flags and card facts.
        authority: Original public stacks and discarded copies.
        context: Candidate recipient domains and original Chop geometry.
        future_masks: Live focus identities above the currently playable rank.
        useful: Observer-local useful touch possibilities [B, O, H].

    Returns:
        Possible Five, Two or Critical Save identity words [B, O]. These are
        remaining questions, not admitted Saves; later source tests may reject.
    """
    # All named Saves require Chop and a recipient with no known expendable card.
    clue = context.clue
    on_chop = context.focus_slots == _chop_slots(state, clue)[:, None]
    available = ~jnp.any(_target(context.known_trash, clue), axis=-1)
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    useful_focus = jnp.take_along_axis(useful, focus, axis=-1)[..., 0]

    # Public copy counts rule out entire Save classes before any supplier work.
    played = authority.fireworks.reshape((-1, 25)).astype(jnp.int32)
    discarded = authority.discard_pile.sum(axis=1).reshape((-1, 25)).astype(jnp.int32)
    remaining = jnp.asarray([3, 2, 2, 2, 1] * 5) - discarded - played
    identities = jnp.arange(25)
    rank = identities % 5
    heights = authority.fireworks.sum(axis=-1).astype(jnp.int32)
    five = (clue.kind[:, None] == 1) & (clue.value[:, None] == 4) & (rank == 4)
    two = (clue.kind[:, None] == 1) & (clue.value[:, None] == 1) & (rank == 1)
    two &= (remaining == 2) & (heights[:, identities // 5] == 0)
    critical = (rank != 4) & (remaining == 1)
    candidates = public_authority.pack_identities(five | two | critical)
    save = future_masks & useful_focus & candidates[:, None]
    return jnp.where(on_chop & available, save, 0), remaining


def _card_words(values):
    """Flatten only current owner and hand axes for bounded connection workers.

    Args:
        values: Card arrays beginning with game, observer, owner and hand axes.

    Returns:
        The same card values with owner and hand replaced by one original slot.
    """
    # Stable IDs stay in a parallel array; flattening never changes their order.
    return values.reshape(values.shape[:2] + (-1,) + values.shape[4:])


def _connection_inputs(state, authority, context, domain, known_side):
    """Pair original permissions with only the candidate's identity deductions.

    Args:
        state: Frozen original ready facts and stable-card map.
        authority: Public stacks and observer-visible physical identities.
        context: Original and candidate reader frames.
        domain: Complete live focus possibilities before route interpretation.
        known_side: Original expendable or redundant side slots [B, O, H].

    Returns:
        Shared array inputs for one bounded job per game and observer.
    """
    # The new clue may change identity support, but not original permissions.
    clue = context.clue
    batch, players, hand = state.hand_card_ids.shape
    shape = context.gotten.shape
    owner = jnp.arange(players)[None, None, :, None]
    observer = context.observer_ids
    is_target = owner == clue.target[:, None, None, None]
    touched = is_target & clue.touched[:, None, None, :]
    restriction = jnp.where(touched, clue.identity_mask[:, None, None, None],
                            ~clue.identity_mask[:, None, None, None])
    restriction = jnp.where(is_target, restriction, jnp.uint32((1 << 25) - 1))
    conditioned_sources, _ = _sources(state, authority, clue, context.dead,
                                       context.conditioned.supplier_readers,
                                       context.conditioned.support_masks, observer)
    physical = public_authority.pack_identities(authority.player_hands)
    visible = jnp.where(owner != observer[:, :, None, None], physical[:, None], 0)
    cards = jnp.broadcast_to(state.hand_card_ids[:, None], shape)
    owners = jnp.broadcast_to(owner, shape)
    scalar = (clue.giver, clue.target, clue.kind, card_rules.playable_mask(authority), context.dead)
    giver, target, kind, playable, dead = [jnp.broadcast_to(value[:, None], domain.shape) for value in scalar]
    heights = jnp.broadcast_to(authority.fireworks.sum(axis=-1)[:, None], domain.shape + (5,))
    focus = clue.target[:, None] * hand + jnp.maximum(context.focus_slots, 0)
    return connection_rules.Inputs(
        _card_words(cards), _card_words(owners), observer, giver, target, kind, focus, domain,
        _card_words(state.ready.support_masks), _card_words(context.conditioned.support_masks),
        _card_words(context.sources), _card_words(conditioned_sources), _card_words(visible),
        _card_words(context.gotten), _card_words(state.ready.good_touch_masks),
        _card_words(state.ready.role_masks), _card_words(state.ready.ready_masks),
        _card_words(state.ready.condition_flags), _card_words(jnp.broadcast_to(restriction, shape)),
        _card_words(jnp.broadcast_to(touched, shape)), _card_words(jnp.broadcast_to(is_target & known_side[:, :, None], shape)),
        _card_words(state.ready.duplicated_masks), context.conditioned.original_required_masks,
        playable, dead, heights.astype(jnp.int32), _existing_counts(context))


def _complete_touch(context, connected, touch):
    """Apply the complete-stack side waiver before the shared touch judgement."""
    # Completion reserves every useful side identity through original suppliers.
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    source = jnp.take_along_axis(_target(context.sources, context.clue), focus, -1)[..., 0]
    completed = _contained(source, connected.completed_masks)
    sides = context.clue.touched[:, None] & (jnp.arange(touch.new.shape[-1]) != focus)
    known = touch.known_side | (sides & completed[..., None])
    side_bad = touch.side_bad & ~completed
    checked = touch.new & (~touch.known_side | ~sides)
    clean = touch.valid & ~touch.focus_bad & ~side_bad
    clean &= jnp.all(~checked | (touch.outside != 0) | known, -1)
    return touch._replace(clean=clean, known_side=known, side_bad=side_bad,
        side_bad_slots=touch.side_bad_slots & ~completed[..., None])


def _protective_masks(state, context, connected, saved):
    """Recognize named Saves and independently unique useful Plays on Chop."""
    # A second exact original giver source prevents a Play from protecting Chop.
    focus = context.clue.target[:, None] * state.hand_card_ids.shape[-1]
    focus += jnp.maximum(context.focus_slots, 0)
    source = _card_words(context.sources)
    others = jnp.arange(source.shape[-1]) != focus[..., None]
    repeated = provenance.union(jnp.where(others & _singleton(source), source, 0), -1)
    play = connected.recognized_masks & ~repeated
    on_chop = context.focus_slots == _chop_slots(state, context.clue)[:, None]
    return jnp.where(on_chop, saved.masks | play, 0)


def _actor_column(context):
    """Locate the actual giver in either the full or one-observer profile."""
    # Array columns are workspace positions; the giver remains a physical seat.
    return jnp.argmax(context.observer_ids == context.clue.giver[:, None], axis=-1)


def _classification(state, authority, context, connected, saved, touch, original_ready):
    """Freeze actual giver rules using original priority and shared local facts."""
    # Only the actual actor can publish Follow and clean-touch trust.
    clue = context.clue
    games, columns = jnp.arange(clue.giver.shape[0]), _actor_column(context)
    focus = jnp.maximum(context.focus_slots[games, columns], 0)
    visible = _target(context.sources, clue)[games, columns, focus]
    recognized = (connected.recognized_masks | saved.masks)[games, columns]
    raw_touch = touch.clean[games, columns]
    required = jnp.any(original_ready.ready_masks[games, columns, clue.giver, :, 2] != 0, -1)
    connection_bad = (visible & connected.unsafe_masks[games, columns] & ~recognized) != 0
    protection = (visible & _protective_masks(state, context, connected, saved)[games, columns]) != 0
    protection &= ~touch.focus_bad[games, columns]
    exception = protection & touch.side_bad[games, columns] & ~connection_bad

    # Missing source evidence supplies neither a Follow nor a Violation. Keep
    # independent raw rules so neutral adapter cases remain settled neutral.
    focused_follow = _contained(visible, recognized)
    focused_violation = (visible != 0) & ((visible & recognized) == 0)
    good_touch = raw_touch & ~connection_bad
    bad_touch = touch.focus_bad[games, columns] | touch.side_bad[games, columns] | connection_bad
    violation = focused_violation | required | (bad_touch & ~exception)
    follow = focused_follow | good_touch | protection

    # A failed numerical frame never publishes convention evidence.
    incomplete = jnp.any(saved.pending_masks != 0, axis=-1)
    feasible = jnp.all(context.conditioned.feasible, axis=(1, 2))
    overflow = clue.active & (state.capacity_overflow | (state.clues.count >= hsm_types.MAX_CLUES))
    unresolved = clue.active & (state.unresolved | incomplete | ~feasible)
    resolved = clue.active & ~overflow & ~unresolved
    classification = hsm_types.HSMClassification(resolved & follow & ~violation,
                                                 resolved & violation, overflow, unresolved)
    judgement = ClueJudgement(visible, recognized, raw_touch, required,
        connection_bad, protection, exception, focused_follow, focused_violation,
        good_touch, bad_touch)
    return classification, resolved & raw_touch, judgement


def _minimum_value(context, connected, touch):
    """Require useful new information or an original concrete Finesse route."""
    # Tempo-only clues may Follow, but cannot forbid an Early Game discard.
    new_value = jnp.any(touch.new & ~touch.known_side & (touch.outside != 0), -1)
    routes = connected.routes
    concrete = jnp.any((routes.stage_roles == 3) & ~routes.conditional, -1)
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    visible = jnp.take_along_axis(_target(context.sources, context.clue), focus, -1)[..., 0]
    bits = jnp.uint32(1) << jnp.maximum(routes.identities, 0).astype(jnp.uint32)
    finesse = jnp.any(routes.alive & concrete & ((bits & visible[..., None]
                       & connected.recognized_masks[..., None]) != 0), -1)
    minimum = touch.valid & (new_value | finesse)
    games = jnp.arange(minimum.shape[0])
    return minimum[games, _actor_column(context)]


def _interpret(state, authority, clue, topology, prepared, original_ready):
    """Run the same bounded clue rules for selected and hypothetical questions."""
    # Permission and duplicate facts remain those of the shared original bank.
    context = _context(state, authority, clue, topology, prepared)
    touch_inputs = _prepare_touch_inputs(state, context)
    known_side, useful = _touch_sides(touch_inputs)
    immediate, future = _direct_masks(state, authority, context)
    inputs = _connection_inputs(state, authority, context, immediate | future, known_side)
    connected = connection_rules.build(inputs)
    candidates, remaining = _possible_save_masks(state, authority, context, future, useful)
    saved = save_rules.build(candidates, clue, inputs, original_ready,
                             _all_chop_slots(state), remaining)
    touch = _touch_values(state, context, connected.recognized_masks | saved.masks,
                          prepared=touch_inputs)
    touch = _complete_touch(context, connected, touch)
    classification, trusted, judgement = _classification(state, authority, context, connected,
                                                          saved, touch, original_ready)
    return Interpretation(context, touch, connected, saved, classification, trusted,
                           _minimum_value(context, connected, touch), judgement)


def evaluate_prepared(state, authority, action_ids, legal, topology, prepared, original_ready):
    """Answer one clue per actor using a shared prospective context."""
    # Availability consumes only compact verdicts, never retained record copies.
    clue = public_authority.decode_clue(state, authority, action_ids, legal, topology)
    result = _interpret(state, authority, clue, topology, prepared, original_ready)
    return result.classification, result.minimum_value


def inspect_prepared(state, authority, action_ids, legal, topology, prepared, original_ready):
    """Keep diagnostic facts from the same candidate calculation as its verdict."""
    # The inspection-only import keeps the training result path deliberately
    # narrow while sharing every semantic producer and preparation phase.
    from . import action_diagnostics

    clue = public_authority.decode_clue(state, authority, action_ids, legal, topology)
    result = _interpret(state, authority, clue, topology, prepared, original_ready)
    diagnostics = action_diagnostics.clue(result, topology.hand_size)
    return result.classification, result.minimum_value, diagnostics


def _reservation(routes, saves, focus_ids):
    """Intersect reserved identities and collect their original supplier proof."""
    # Every admitted interpretation must reserve the same identity before a
    # side card can exclude it. Save alternatives reserve only their focus.
    identity = jnp.maximum(routes.identities, 0).astype(jnp.uint32)
    words = jnp.uint32(1) << identity
    prefix = ((jnp.uint32(1) << (identity % 5 + 1)) - 1) << (5 * (identity // 5))
    chained = jnp.any(routes.stage_roles != 0, -1)
    play = jnp.where(routes.alive, jnp.where(chained, prefix, words),
                     jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
    saved = jnp.uint32(1) << jnp.maximum(saves.identities, 0).astype(jnp.uint32)
    saved = jnp.where(saves.alive, saved, jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
    options = jnp.concatenate((play, saved), -1)
    reserved = jax.lax.reduce(options, jnp.uint32(hsm_types.FULL_IDENTITY_MASK),
                              jax.lax.bitwise_and, (options.ndim - 1,))

    # Dependencies retain the entire original supplier set, not a narrowed side
    # card or a replacement draw. A true side supplier remains a dependency.
    candidates = routes.candidate_ids
    member = routes.alive[..., None, None] & (routes.stage_roles[..., None] != 0)
    bits = provenance.card_bits(jnp.where(member, candidates, -1))
    dependencies = provenance.union(bits, axis=(-4, -3, -2))
    dependencies |= provenance.card_bits(focus_ids)
    return reserved, dependencies


def _touch_strengths(context, masks, is_focus, trusted):
    """Keep an uncertain old supplier from forcing another useful side copy.

    Args:
        context: Original observer-masked source domains and protected cards.
        masks: Compatible newly learned touch identities [B, O, H].
        is_focus: Original focus positions in those recipient hands.
        trusted: Frozen clean-touch trust of the actual giver [B].

    Returns:
        Zero, weak positive evidence, or a mandatory useful-copy touch strength.
    """
    # A waiting higher-rank source can follow an independently known owned
    # predecessor. Keep that original possibility beside a new side touch;
    # unrelated protected uncertainty must not weaken a fresh useful promise.
    games = jnp.arange(masks.shape[0])[:, None]
    columns = jnp.arange(masks.shape[1])[None, :]
    index = (games, columns, context.observer_ids)
    original = jnp.where(context.gotten[index], context.sources[index], 0)
    possible = provenance.union(original, axis=-1) & ~context.dead[:, None]
    certain = provenance.union(jnp.where(_singleton(original), original, 0), -1)
    certain &= ~context.dead[:, None]
    waiting = (certain & ~jnp.uint32(support_lanes.FIVES)) << jnp.uint32(1)
    possible &= waiting
    # Only the observer's permitted side reader can overlap the pending rank.
    # A broader recipient note never substitutes for a visible card identity.
    sources = _target(context.sources, context.clue) & masks
    overlapping_side = ~is_focus & ((sources & possible[..., None]) != 0)
    strong = trusted[:, None, None] & ~overlapping_side
    return jnp.where(masks != 0, jnp.where(strong, 2, 1), 0).astype(jnp.uint8)


def _retained_touches(context, new, useful, focus_masks, trusted, accepted,
                      routes, saves, completed):
    """Retain each observer's compatible touch identities under frozen trust.

    Args:
        context: Original recipient and observer focus geometry.
        new: Original newly touched flags [B, O, H].
        useful: Candidate useful identities [B, O, H].
        focus_masks: Accepted Play and Save focus alternatives [B, O].
        trusted: Original giver clean-touch trust [B].
        accepted: Frozen Follow admission flags [B, O].
        routes: Accepted original Play alternatives and supplier reservations.
        saves: Accepted original stage-free Save alternatives.
        completed: Whether an original complete-stack meaning remains [B, O].

    Returns:
        Touch masks, strengths, dependencies, reservations, and side predictions.
    """
    # Clean touches narrow side cards independently of the focus's Play role.
    slots = jnp.arange(new.shape[-1])
    is_focus = slots == context.focus_slots[..., None]
    domains = _target(context.conditioned.support_masks, context.clue)
    domains &= jnp.where(is_focus, focus_masks[..., None], jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
    domains = jnp.where(trusted[:, None, None], domains & useful,
                        jnp.where((domains & context.dead[:, None, None]) != 0, 0, domains))
    focus_ids = jnp.take_along_axis(context.clue.recipient_card_ids[:, None],
        jnp.maximum(context.focus_slots, 0)[..., None], -1)[..., 0]
    reserved, reserved_proof = _reservation(routes, saves, focus_ids)
    reserving = new & accepted[..., None] & ~is_focus
    reserving &= trusted[:, None, None] & completed[..., None]
    reserved_masks = jnp.where(reserving, domains & reserved[..., None], 0)
    domains &= ~jnp.where(reserving, reserved[..., None], 0)
    reserved_proof = jnp.where((reserved_masks != 0)[..., None], reserved_proof[..., None, :], 0)
    # Completion can waive a possibly dead side, so its direct sibling cannot
    # promise that side unconditionally. Independently safe sides keep their touch.
    original = _target(context.sources, context.clue) & context.clue.identity_mask[:, None, None]
    possibly_dead = (original & context.dead[:, None, None]) != 0
    waived = ~is_focus & completed[..., None] & (context.clue.kind == 0)[:, None, None]
    waived &= possibly_dead
    # Trust in the giver cannot override this observer's permitted evidence.
    # A compatible word stays broad instead of copying the visible identity.
    compatible = is_focus | ((domains & original) != 0)
    eligible = new & accepted[..., None] & ~waived
    masks = jnp.where(
        eligible & compatible, domains, 0
    ).astype(jnp.uint32)
    strength = _touch_strengths(context, masks, is_focus, trusted)

    # A foreign observer can predict a mistaken interpretation without storing
    # it as physical evidence. Missing source information proves no such mistake.
    foreign = context.observer_ids != context.clue.target[:, None]
    predicted = jnp.where(
        eligible & ~compatible & (original != 0) & foreign[..., None], domains, 0)

    # Dependencies name original cards, so replacement draws cannot inherit them.
    ids = jnp.maximum(context.clue.recipient_card_ids, 0)
    bits = jnp.left_shift(jnp.uint32(1), (ids % 32).astype(jnp.uint32))
    dependencies = jnp.stack((jnp.where(ids < 32, bits, 0),
                              jnp.where(ids >= 32, bits, 0)), axis=-1)
    dependencies = jnp.where((masks != 0)[..., None], dependencies[:, None, :, :], 0)
    return masks, strength, dependencies, reserved_masks, reserved_proof, predicted


def empty_plan(batch_size, topology):
    """Allocate neutral compact outputs for inactive clue worker jobs.

    Args:
        batch_size: Number of worker or destination game rows.
        topology: Static player and hand geometry.

    Returns:
        Empty declared CluePlan with no permissions or retained evidence.
    """
    # Queue padding carries no event, no trust and no stable-card references.
    games = (batch_size,)
    observed = games + (topology.num_players,)
    touched = observed + (topology.hand_size,)
    inactive = jnp.zeros(games, jnp.bool_)
    classification = hsm_types.HSMClassification(inactive, inactive, inactive, inactive)
    return hsm_types.CluePlan(
        giver=jnp.full(games, -1, jnp.int32), target=jnp.full(games, -1, jnp.int32),
        kind=jnp.zeros(games, jnp.int8), value=jnp.zeros(games, jnp.int8),
        touched_card_ids=jnp.full(games + (topology.hand_size,), -1, jnp.int32),
        focus_card_ids=jnp.full(observed, -1, jnp.int32),
        accepted=jnp.zeros(observed, jnp.bool_), play_routes=records.empty_play_routes(observed),
        save_routes=records.empty_save_routes(observed),
        touch_masks=jnp.zeros(touched, jnp.uint32), touch_strength=jnp.zeros(touched, jnp.uint8),
        predicted_touch_masks=jnp.zeros(touched, jnp.uint32),
        touch_dependencies=jnp.zeros(touched + (2,), jnp.uint32),
        side_reserved_masks=jnp.zeros(touched, jnp.uint32),
        side_reserved_dependencies=jnp.zeros(touched + (2,), jnp.uint32),
        classification=classification, trusted_touch=inactive)


def analyze(state, authority, action_ids, legal, topology):
    """Classify compact selected-clue jobs and plan their observer-local records.

    Args:
        state: Original ready states for a compact homogeneous worker tile.
        authority: Original authorities for those same independent jobs.
        action_ids: One selected clue action per worker [B].
        legal: Authority legality [B], false for padded jobs.
        topology: Static standard game dimensions.

    Returns:
        Frozen actual-giver classification and each observer's retained meanings.
        Unsupported calculation families set unresolved and cannot create trust.
    """
    # Decode public geometry once, then share one candidate support preparation.
    clue = public_authority.decode_clue(state, authority, action_ids, legal, topology)
    shared = prospective.prepare(state, authority, clue.active, topology)
    result = _interpret(shared.state, authority, clue, topology,
                         shared.prepared, shared.original_ready)
    context, touch, connected, saved = result[:4]
    classification, trusted = result.classification, result.trusted
    # Shared Follow admits independent touches even when an observer has no
    # surviving focus lane. Admission and named Play alternatives stay separate.
    accepted = jnp.broadcast_to(classification.follows[:, None], connected.play_masks.shape)
    # A repeat clue may follow without promising another useful copy. Read the
    # original independent duplicate facts before learning anything from it.
    duplicates = _target(shared.original_ready.duplicated_masks, clue)
    duplicates = jnp.take_along_axis(
        duplicates, jnp.maximum(context.focus_slots, 0)[..., None], -1)[..., 0]
    routes = connected.routes.replace(alive=connected.routes.alive & accepted[..., None]
        & ((connected.routes.identity_masks & duplicates[..., None]) == 0))
    save_routes = saved.routes.replace(alive=saved.routes.alive & accepted[..., None]
        & ((saved.routes.identity_masks & duplicates[..., None]) == 0))
    focus_masks = routes.masks | save_routes.masks
    masks, strength, dependencies, reserved, reserved_proof, predicted = _retained_touches(
        context, touch.new, touch.useful, focus_masks, trusted, accepted,
        routes, save_routes, connected.completed_masks != 0)
    focus = jnp.take_along_axis(clue.recipient_card_ids[:, None, :],
                                jnp.maximum(context.focus_slots, 0)[..., None], axis=-1)[..., 0]
    focus = jnp.where(clue.active[:, None], focus, -1)

    return hsm_types.CluePlan(
        giver=clue.giver, target=clue.target, kind=clue.kind, value=clue.value,
        touched_card_ids=clue.touched_card_ids, focus_card_ids=focus,
        accepted=accepted, play_routes=routes, save_routes=save_routes,
        touch_masks=masks, touch_strength=strength, touch_dependencies=dependencies,
        predicted_touch_masks=predicted,
        side_reserved_masks=reserved, side_reserved_dependencies=reserved_proof,
        classification=classification, trusted_touch=trusted)
