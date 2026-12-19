# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare bounded clue meanings from original facts and conditioned support."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority as public_authority
from . import duplicates as duplicate_rules
from . import (
    card_rules,
    conditioning,
    connection_rules,
    hsm_types,
    identity_witness,
    storage,
    prospective,
    provenance,
    receiver_decisions,
    records,
    save_rules,
    scope_recovery,
    support_lanes,
    support_rules,
    touch_retention,
    wait_sources,
    prompt_waits,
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
    remaining: jax.Array
    observer_ids: jax.Array
    ready: hsm_types.ReadyFacts
    original_ready: hsm_types.ReadyFacts
    outside_guarantees: jax.Array
    decisions: receiver_decisions.DecisionFacts | None = None
    conditioned_sources: jax.Array | None = None
    existing: jax.Array | None = None
    prepared_waits: tuple | None = None
    prepared_touch: tuple | None = None

    @property
    def recipient_trash(self):
        """Return Trash for the only hand inspected by the clue rules."""
        # The training kernel already knows the recipient while reading each card.
        if self.known_trash.ndim == 3:
            return self.known_trash
        return _target(self.known_trash, self.clue)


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
    last_useful: jax.Array
    source_valid: jax.Array


class ClueJudgement(NamedTuple):
    """Keep actor rule reasons before final precedence and evidence admission."""

    visible: jax.Array
    recognized: jax.Array
    raw_touch: jax.Array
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
    witness = identity_witness.witnessed(
        sources, visible, dead[:, None, None, None],
        state.ready.useful_copy_guaranteed)
    return sources, witness


def _candidate_facts(state, conditioned, original_ready, giver):
    """Withdraw original permissions rejected by the candidate calculation.

    Args:
        state: Original passed-response boundary with compact knowledge.
        conditioned: Candidate support and its observer/owner simplifications.
        original_ready: Frozen pre-pass knowledge used for priorities and Saves.
        giver: Physical seats reading this clue for suppliers.

    Returns:
        Candidate state, frozen priorities, and coherent original source readers.
    """
    # A simplified candidate already contains its conditioned Grounded hand.
    # Healthy scopes keep their original permissions and pre-pass priorities.
    ground = jnp.where(conditioned.simplified[..., None],
                       conditioned.support_masks, state.ready.grounded_masks)
    ready = scope_recovery.ready(state.ready.replace(
        grounded_masks=ground, receiver=conditioned.receiver),
                                  conditioned.simplified)
    # Withdrawing old meanings does not move new literal deductions backward
    # in time: original readiness must retain the pre-clue Grounded domain.
    original = scope_recovery.ready(original_ready, conditioned.simplified)
    readers = conditioned.original_supplier_readers
    if conditioned.recipient_readers is not None:
        # Compact candidates carry the giver separately from the recipient.
        failed = jnp.take_along_axis(ready.simplified, giver[:, None, None], axis=2)
        mask = failed if readers.ndim == 3 else failed[..., None]
        readers = jnp.where(mask, conditioned.supplier_readers, readers)
        conditioned = conditioned._replace(original_supplier_readers=readers)
    elif readers is not None:
        # The final reader axis names the modeled owner whose old semantic
        # traversal produced this packet. Replace that packet atomically.
        readers = jnp.where(ready.simplified[:, :, None, None, :],
                             conditioned.supplier_readers, readers)
        conditioned = conditioned._replace(original_supplier_readers=readers)
    return state.replace(ready=ready), original, conditioned


def _outside_guarantees(clue, gotten, witnesses, required):
    """Collect independent useful copies before interpreting the new clue.

    Args:
        clue: Public giver and recipient seats.
        gotten: Cards already clued or carrying an established role.
        witnesses: Original identities established in each observer's scope.
        required: Original useful identities guaranteed by each owner's cohort.

    Returns:
        One packed identity word per game and observer.
    """
    # The recipient cannot see their own hand. Let their existing duplicate
    # and copy checks handle it instead of using the giver's view of a side.
    owners = jnp.arange(gotten.shape[2])[None, None, :, None]
    independent = gotten & (owners != clue.target[:, None, None, None])
    supplied = provenance.union(jnp.where(independent, witnesses, 0), axis=(2, 3))

    # The giver may also know a copy exists without knowing which card it is.
    cohort = jnp.take_along_axis(required, clue.giver[:, None, None], axis=2)
    return supplied | cohort[..., 0]


def _context(state, authority, clue, topology, prepared, original_ready):
    """Prepare a narrow conditioned frame without manufacturing permissions.

    Args:
        state: Original immutable ready boundary.
        authority: Original physical authority with masked frame access.
        clue: Public selected clue.
        topology: Static player and hand dimensions.
        prepared: Shared original observer frames for this operation.
        original_ready: Frozen pre-pass priorities and Save readiness.

    Returns:
        Shared candidate facts retaining all original permission references.
    """
    # Literal conditioning changes both touched and untouched recipient cards.
    conditioned = conditioning.condition_prepared(state, authority, clue, topology, prepared)
    state, original_ready, conditioned = _candidate_facts(state, conditioned, original_ready, clue.giver)
    dead = card_rules.dead_mask(authority)
    remaining = card_rules.remaining_copies(authority)
    bank = state.clues.original if isinstance(state.clues, storage.History) else state.clues
    if storage.packed(bank) and state.ready.receiver is not None:
        from . import clue_hand_kernel
        # Hand-local receiver reservations matter only at the clue recipient.
        # The same observer reads original and conditioned suppliers together.
        observers = prepared.observer_ids
        hands = clue_hand_kernel.prepare(
            state, authority, clue, conditioned, observers, dead, remaining, prepared)
        sources, after, witnesses, gotten, trash, focus, guarantees, existing, touch, waits = hands
        return ClueContext(clue, conditioned, gotten != 0, trash != 0, sources, witnesses,
                           focus, dead, remaining, observers, state.ready, original_ready,
                           guarantees, conditioned_sources=after, existing=existing, prepared_waits=waits,
                           prepared_touch=touch)
    ids = state.hand_card_ids
    positive = state.literal_positive[jnp.arange(ids.shape[0])[:, None, None],
                                      jnp.maximum(ids, 0)]
    decisions = receiver_decisions.current(state.ready, dead, card_rules.playable_mask(authority),
                                            remaining, clued=positive[:, None])
    sources, witnesses = _sources(state, authority, clue, dead,
                                  conditioned.original_supplier_readers,
                                  state.ready.support_masks, prepared.observer_ids)
    # A waiting role protects its original only where the observer can still
    # support that identity. A literal touch always protects the whole card.
    protected = (provenance.union(decisions.role_masks, -1) & sources) != 0
    gotten = (positive[:, None] | protected) & (ids >= 0)[:, None]
    trash = decisions.known_trash & ~decisions.incomplete
    guarantees = _outside_guarantees(clue, gotten, witnesses, conditioned.original_required_masks)

    return ClueContext(clue, conditioned, gotten, trash, sources, witnesses,
                       _focus_slots(state, clue, gotten), dead,
                       remaining, prepared.observer_ids,
                       state.ready, original_ready, guarantees, decisions)


def _existing_promises(context):
    """Collect original useful-source possibilities with foreign hidden proof.

    Args:
        context: Original giver-safe sources and observer-local protection.

    Returns:
        One identity word per observer naming every existing promise.
    """
    # A hidden foreign possibility contributes only its independent witness.
    if context.existing is not None:
        return context.existing
    seats = jnp.arange(context.gotten.shape[2])
    hidden = (context.observer_ids[:, :, None, None] == seats[None, None, :, None])
    hidden &= seats[None, None, :, None] != context.clue.giver[:, None, None, None]
    evidence = jnp.where(hidden, context.witnesses, context.sources)
    active = jnp.where(context.gotten, evidence, 0)
    return provenance.union(provenance.union(active, -1), -1)


def _recipient_useful(state, context):
    """Read recipient useful words without borrowing the giver's protected copy.

    Args:
        state: Original role, support and independent duplicate facts.
        context: Shared candidate frame.

    Returns:
        Useful recipient identities before masking known or excused side cards.
    """
    # An ambiguous protected card can collide with another useful copy only
    # when two physical copies remain. A last copy instead resolves that old
    # ambiguity; an independently certain protected identity remains excluded.
    clue = context.clue
    games = jnp.arange(context.gotten.shape[0])[:, None]
    observers = jnp.arange(context.gotten.shape[1])[None, :]
    giver_support = state.ready.support_masks[games, observers, clue.giver[:, None]]
    giver_gotten = context.gotten[games, observers, clue.giver[:, None]]
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    multiple = provenance.union(jnp.where(context.remaining > 1, bits, 0), -1)
    excluded = jnp.where(duplicate_rules.singleton(giver_support), giver_support,
                         giver_support & multiple[:, None, None])
    giver_possible = provenance.union(jnp.where(giver_gotten, excluded, 0), axis=-1)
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
    # A promised card needs a second new touch to collide with its own
    # promise. One new promise is enough for any untouched card. A previous
    # promise or a dead identity always counts independently of this clue.
    clue = context.clue
    sources = _target(context.sources, clue) & clue.identity_mask[:, None, None]
    fresh = new & ~known_side
    promised = jnp.where(fresh, sources, 0)
    donors = tuple(promised[..., i] for i in range(promised.shape[-1]))
    seen, repeated = support_rules._repeated_donors(donors)
    collision = jnp.where(fresh, repeated[..., None], seen[..., None])
    existing = _existing_promises(context) | context.dead[:, None]
    bad = sources & (existing[..., None] | collision)
    outside = sources & ~bad
    return bad, jnp.where(known_side, 0, outside)


def _focus_has_pending_finesse(state, context, multiple):
    """Check original Finesse membership before sharing a new focus reservation.

    Args:
        state: Original retained groups and observer-specific supported words.
        context: Original clue geometry and actual observer IDs.
        multiple: Whether two new cards can affect the side reservation.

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
    # Retained original routes cannot revive a focus or supplier whose owner
    # scope withdrew its convention assumptions during this candidate query.
    words = jnp.where(state.ready.simplified[..., None], 0, state.ready.support_masks)
    words = words.reshape((batch, observers, -1))
    lookup = lookup.at[games[..., None], columns[..., None], positions[:, None]].set(words)
    bank = state.clues
    if isinstance(bank, storage.History):
        # The new lookup belongs to the question and the old records to its game.
        games = bank.rows[games]
        bank = bank.original
    focus = jnp.take_along_axis(context.clue.recipient_card_ids[:, None],
        jnp.maximum(context.focus_slots, 0)[..., None], -1)[..., 0]
    if storage.packed(bank):
        from . import pending_kernel
        selected = jnp.where(multiple, focus, -1)
        return pending_kernel.pending(bank, games, context.observer_ids, selected, lookup)
    routes = jax.tree.map(lambda value: value[games, context.observer_ids], bank.play_routes)
    old_focus = bank.focus_card_ids[games, context.observer_ids]
    old_words = jnp.take_along_axis(lookup, jnp.maximum(old_focus, 0), -1)
    alive = bank.accepted[games, context.observer_ids][..., None] & routes.alive
    # Only established connecting evidence can protect an old Finesse from a
    # fresh focus; a possible receiver reading creates no response duty.
    alive &= routes.evidence_allowed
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
    known = context.recipient_trash
    new = clue.touched[:, None, :] & ~_target(context.gotten, clue)
    useful = _recipient_useful(state, context)
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    reserved = jnp.take_along_axis(jnp.where(known, 0, useful), focus, axis=-1)[..., 0]

    # An optional old duty can change which new card is the focus. Neither
    # a side waiver nor a giver Prompt can rely on that reservation.
    multiple = new.sum(-1) >= 2
    changing_focus = multiple & _focus_has_pending_finesse(state, context, multiple)
    reserved = jnp.where(changing_focus, 0, reserved)
    source = jnp.take_along_axis(_target(context.sources, clue), focus, axis=-1)[..., 0]
    side = clue.touched[:, None, :] & (jnp.arange(known.shape[-1]) != focus)
    covered = _contained(_target(context.conditioned.support_masks, clue),
                         context.dead[:, None, None] | reserved[..., None]
                         | _target(state.ready.duplicated_masks, clue))
    redundant = (duplicate_rules.singleton(reserved) & ((source & reserved) != 0)
                 & jnp.any(side, axis=-1) & jnp.all(~side | covered, axis=-1))

    # Usually a fresh side must have been able to hold the reserved identity.
    # If the entire colour or rank has only that identity left, a recognized
    # focus can also explain a side that the clue itself reveals as Trash.
    eligible = (_target(state.ready.support_masks, clue) & reserved[..., None]) != 0
    prior = jnp.all(~side | ~new | known | eligible, axis=-1)
    remaining = (clue.identity_mask & ~context.dead)[:, None] & ~context.outside_guarantees
    last_useful = redundant & (remaining == reserved)
    source_valid = jnp.all(~clue.touched[:, None, :]
                           | (_target(context.sources, clue) != 0), axis=-1)
    return TouchInputs(known, new, useful, reserved, side, redundant & prior,
                       last_useful, source_valid)


def _touch_sides(prepared, recognized=None):
    """Read the provisional or recognized side waiver from shared premises.

    Args:
        prepared: Original touch words and possible independently redundant side.
        recognized: Established Play and Save words, or None before building them.

    Returns:
        Known or excused side flags and the remaining useful recipient words.
    """
    # Keep the original side checks while building connections. A new Play
    # or Save must earn its meaning before it can excuse a newly revealed side.
    redundant = prepared.redundant
    if recognized is not None:
        final_five = (prepared.reserved & jnp.uint32(support_lanes.FIVES)) != 0
        established = _contained(prepared.reserved, recognized)
        redundant &= ~final_five | established
        redundant |= prepared.last_useful & established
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
    gotten = jnp.take_along_axis(_target(context.gotten, clue), focus, axis=-1)[..., 0]
    domain &= ~jnp.where(gotten, 0, duplicates | context.outside_guarantees)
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
    # All named Saves protect Chop; unrelated Trash affects discard order only.
    clue = context.clue
    on_chop = context.focus_slots == _chop_slots(state, clue)[:, None]
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    useful_focus = jnp.take_along_axis(useful, focus, axis=-1)[..., 0]

    # Public copy counts rule out entire Save classes before any supplier work.
    remaining = context.remaining
    identities = jnp.arange(25)
    rank = identities % 5
    heights = authority.fireworks.sum(axis=-1).astype(jnp.int32)
    five = (clue.kind[:, None] == 1) & (clue.value[:, None] == 4) & (rank == 4)
    two = (clue.kind[:, None] == 1) & (clue.value[:, None] == 1) & (rank == 1)
    two &= (remaining == 2) & (heights[:, identities // 5] == 0)
    critical = (rank != 4) & (remaining == 1)
    candidates = public_authority.pack_identities(five | two | critical)
    save = future_masks & useful_focus & candidates[:, None]
    return jnp.where(on_chop, save, 0), remaining


def _card_words(values):
    """Flatten only current owner and hand axes for bounded connection workers.

    Args:
        values: Card arrays beginning with game, observer, owner and hand axes.

    Returns:
        The same card values with owner and hand replaced by one original slot.
    """
    # Stable IDs stay in a parallel array; flattening never changes their order.
    return values.reshape(values.shape[:2] + (-1,) + values.shape[4:])


def _connection_inputs(state, authority, context, domain, known_side, original):
    """Pair original permissions with only the candidate's identity deductions.

    Args:
        state: Frozen original ready facts and stable-card map.
        authority: Public stacks and observer-visible physical identities.
        context: Original and candidate reader frames.
        domain: Complete live focus possibilities before route interpretation.
        known_side: Original expendable or redundant side slots [B, O, H].
        original: Prepared pre-clue scopes and their existing source evidence.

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
    if context.prepared_touch is not None:
        restriction = context.prepared_touch[2]
    else:
        restriction = jnp.where(touched, clue.identity_mask[:, None, None, None],
                                ~clue.identity_mask[:, None, None, None])
        restriction = jnp.where(is_target, restriction, jnp.uint32((1 << 25) - 1))
    conditioned_sources = context.conditioned_sources
    if conditioned_sources is None:
        conditioned_sources, _ = _sources(
            state, authority, clue, context.dead, context.conditioned.supplier_readers,
            context.conditioned.support_masks, observer)
    physical = public_authority.pack_identities(authority.player_hands)
    visible = jnp.where(owner != observer[:, :, None, None], physical[:, None], 0)
    cards = jnp.broadcast_to(state.hand_card_ids[:, None], shape)
    owners = jnp.broadcast_to(owner, shape)
    scalar = (clue.giver, clue.target, clue.kind, card_rules.playable_mask(authority), context.dead)
    giver, target, kind, playable, dead = [jnp.broadcast_to(value[:, None], domain.shape) for value in scalar]
    heights = jnp.broadcast_to(authority.fireworks.sum(axis=-1)[:, None], domain.shape + (5,))
    focus = clue.target[:, None] * hand + jnp.maximum(context.focus_slots, 0)
    waits = context.prepared_waits
    if waits is None:
        waits = wait_sources.prepare(state, context, original, playable)
    return connection_rules.Inputs(
        _card_words(cards), _card_words(owners), observer, giver, target, kind, focus, domain,
        _card_words(state.ready.support_masks), _card_words(context.conditioned.support_masks),
        _card_words(context.sources), _card_words(conditioned_sources), _card_words(visible),
        _card_words(context.gotten), _card_words(state.ready.good_touch_masks),
        _card_words(state.ready.role_masks), _card_words(state.ready.ready_masks),
        _card_words(state.ready.condition_flags), _card_words(state.ready.useful_copy_guaranteed),
        _card_words(jnp.broadcast_to(restriction, shape)),
        _card_words(jnp.broadcast_to(touched, shape)), _card_words(jnp.broadcast_to(is_target & known_side[:, :, None], shape)),
        _card_words(state.ready.duplicated_masks), context.conditioned.original_required_masks,
        playable, dead, heights.astype(jnp.int32), _existing_promises(context)[..., None], *waits)


def _receiver_connections(inputs, reserved, remaining):
    """Resolve a protected giver card when the receiver accounts for a last copy.

    Args:
        inputs: Original connection facts for each game and observer.
        reserved: Independently useful focus identities in each healthy scope.
        remaining: Public copy counts for each game and identity.

    Returns:
        Connection inputs with the receiver's local giver restrictions refined.
    """
    # The whole focus domain must agree before we try any connection. Choosing
    # one possible route here would let that route supply its own evidence.
    fresh = jnp.take_along_axis(
        inputs.touched & ~inputs.gotten, inputs.focus[..., None], axis=-1
    )[..., 0]
    last = public_authority.pack_identities(remaining == 1)
    certain = fresh & (inputs.observer == inputs.target)
    certain &= duplicate_rules.singleton(reserved) & (inputs.domain == reserved)
    certain &= (reserved & last[:, None]) != 0

    # The giver can see the focus. Remove its sole copy only where the
    # receiver sees a compatible live original. The usual witness check
    # still decides whether the remaining possibilities identify that card.
    protected = inputs.gotten & (inputs.owners == inputs.giver[..., None])
    other = inputs.sources & ~reserved[..., None] & ~inputs.dead[..., None]
    compatible = protected & ((other & inputs.visible) != 0)
    excluded = jnp.where(certain[..., None] & compatible, reserved[..., None], 0)
    return inputs._replace(restriction=inputs.restriction & ~excluded)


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
    repeated = provenance.union(jnp.where(others & duplicate_rules.singleton(source), source, 0), -1)
    play = connected.recognized_masks & ~repeated
    on_chop = context.focus_slots == _chop_slots(state, context.clue)[:, None]
    return jnp.where(on_chop, saved.masks | play, 0)


def _actor_column(context):
    """Locate the actual giver in either the full or one-observer profile."""
    # Array columns are workspace positions; the giver remains a physical seat.
    return jnp.argmax(context.observer_ids == context.clue.giver[:, None], axis=-1)


def _classification(state, context, connected, saved, touch, alternatives=None):
    """Freeze the giver's verdict using the shared clue facts.

    Args:
        state: Original tracker with operational failure flags.
        context: Prepared clue scopes and the actual giver.
        connected: Existing connection meanings and safety evidence.
        saved: Existing named Save meanings.
        touch: Shared focus and side Good Touch evidence.

    Returns:
        The frozen verdict, clean-touch trust and independent rule reasons.
    """
    # Only the actual actor can publish Follow and clean-touch trust.
    clue = context.clue
    games, columns = jnp.arange(clue.giver.shape[0]), _actor_column(context)
    focus = jnp.maximum(context.focus_slots[games, columns], 0)
    visible = _target(context.sources, clue)[games, columns, focus]
    recognized = (connected.recognized_masks | saved.masks)[games, columns]
    raw_touch = touch.clean[games, columns]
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
    violation = focused_violation | (bad_touch & ~exception)
    follow = focused_follow | good_touch | protection

    # A failed numerical frame never publishes convention evidence.
    incomplete = jnp.any(saved.pending_masks != 0, axis=-1)
    feasible = jnp.all(context.conditioned.feasible, axis=(1, 2))
    if alternatives is not None:
        # A discard asks only whether the giver has a useful clue. Other
        # observers can neither veto nor establish this hypothetical answer.
        pending = saved.pending_masks[games, columns] != 0
        valid = jnp.all(context.conditioned.feasible[games, columns], axis=-1)
        incomplete = jnp.where(alternatives, pending, incomplete)
        feasible = jnp.where(alternatives, valid, feasible)
    overflow = clue.active & (state.capacity_overflow | (state.clues.count >= hsm_types.MAX_CLUES))
    unresolved = clue.active & (state.unresolved | incomplete | ~feasible)
    resolved = clue.active & ~overflow & ~unresolved
    classification = hsm_types.HSMClassification(resolved & follow & ~violation,
                                                 resolved & violation, overflow, unresolved)
    judgement = ClueJudgement(visible, recognized, raw_touch,
        connection_bad, protection, exception, focused_follow, focused_violation,
        good_touch, bad_touch)
    return classification, resolved & raw_touch, judgement


def _minimum_value(context, connected, touch):
    """Require useful new information or an original concrete Finesse route."""
    # Tempo-only clues may Follow, but cannot forbid an Early Game discard.
    new_value = jnp.any(touch.new & ~touch.known_side & (touch.outside != 0), -1)
    routes = connected.routes
    concrete = jnp.any((routes.stage_roles == 3) & ~routes.conditional, -1)
    concrete &= routes.evidence_allowed
    focus = jnp.maximum(context.focus_slots, 0)[..., None]
    visible = jnp.take_along_axis(_target(context.sources, context.clue), focus, -1)[..., 0]
    bits = jnp.uint32(1) << jnp.maximum(routes.identities, 0).astype(jnp.uint32)
    finesse = jnp.any(routes.alive & concrete & ((bits & visible[..., None]
                       & connected.recognized_masks[..., None]) != 0), -1)
    minimum = touch.valid & (new_value | finesse)
    games = jnp.arange(minimum.shape[0])
    return minimum[games, _actor_column(context)]


def _receiver_save_sources(context):
    """Select existing recipient readers without exposing an observer's hand.

    Args:
        context: Shared candidate scopes and the public clue recipient.

    Returns:
        Flattened recipient-reader words, or None for the actor-only profile.
    """
    # The prepared final axis names the modeled reader. Selecting it preserves
    # both hidden hands; copying the recipient's SELF result would not.
    if context.conditioned.recipient_readers is not None:
        return _card_words(context.conditioned.recipient_readers)
    readers = context.conditioned.supplier_readers
    if readers is None:
        return None
    selected = jnp.take_along_axis(
        readers, context.clue.target[:, None, None, None, None], axis=-1)[..., 0]
    return _card_words(selected)


def _prefer_ordinary_plays(saved, connected):
    """Resolve new focus meanings after retaining factual Save justification.

    Args:
        saved: Provisional named Save eligibility used by factual clue checks.
        connected: Safe, qualified connections in the same observer scopes.

    Returns:
        Save meanings with newly resolved ordinary identities retired.
    """
    # The builder resolves only newly established recipient dependencies. Old
    # overlaps and unknown connectors of a different colour retain their Saves.
    words = connected.established_masks
    # Retire the named Save, not its independent identity evidence. Its original
    # alternative still prevents a conditional Play from identifying suppliers
    # or erasing the protected identity when a possible connector proves wrong.
    retired = saved.routes.retired | ((saved.routes.identity_masks & words[..., None]) != 0)
    return saved._replace(routes=saved.routes.replace(retired=retired), masks=saved.masks & ~words)


def _interpret(state, authority, clue, topology, prepared, original_ready, alternatives=None):
    """Run the same bounded clue rules for selected and hypothetical questions.

    Args:
        state: Original tracker records and current observer knowledge.
        authority: Matching physical boundary, read through masked scopes.
        clue: Decoded actual or prospective public clue.
        topology: Static standard game dimensions.
        prepared: Existing shared inference context for this operation.
        original_ready: Frozen pre-clue permissions and priority facts.

    Returns:
        One interpretation containing factual checks and resolved meanings.
    """
    # Permission and duplicate facts remain those of the shared original bank.
    context = _context(state, authority, clue, topology, prepared, original_ready)
    state = state.replace(ready=context.ready)
    original_ready = context.original_ready
    if context.prepared_touch is not None:
        touch_inputs, domain = context.prepared_touch[:2]
    else:
        touch_inputs = _prepare_touch_inputs(state, context)
        immediate, future = _direct_masks(state, authority, context)
        domain = immediate | future
    known_side, useful = _touch_sides(touch_inputs)
    inputs = _connection_inputs(state, authority, context, domain, known_side, prepared)
    remaining = context.remaining
    if context.conditioned_sources is not None:
        from . import save_kernel
        saved = save_kernel.settle(state, context, inputs, useful)
    else:
        candidates, remaining = _possible_save_masks(state, authority, context, future, useful)
        saved = save_rules.build(candidates, clue, inputs, original_ready,
                                 _all_chop_slots(state), remaining,
                                 receiver_sources=_receiver_save_sources(context))
    # Actor-only previews have no receiving observer. In a selected clue,
    # a simplified giver scope has already withdrawn its supplier evidence.
    if context.prepared_touch is None and context.conditioned.supplier_readers is not None:
        simplified = jnp.take_along_axis(
            context.ready.simplified, inputs.giver[..., None], axis=-1
        )[..., 0]
        reserved = jnp.where(simplified, 0, touch_inputs.reserved)
        inputs = _receiver_connections(inputs, reserved, remaining)

    # Empty training rows will never publish a record or a verdict.
    active = clue.active if context.conditioned_sources is not None else None
    if active is not None and alternatives is not None:
        # Only the factual giver of a discard can use a borrowed answer.
        keep = (context.observer_ids == clue.giver[:, None]) | ~alternatives[:, None]
        active = active[:, None] & keep
    connected = connection_rules.build(inputs, saved.masks, active=active)
    touch = _touch_values(state, context, connected.recognized_masks | saved.masks,
                          prepared=touch_inputs)
    touch = _complete_touch(context, connected, touch)
    classification, trusted, judgement = _classification(state, context, connected, saved, touch, alternatives)
    saved = _prefer_ordinary_plays(saved, connected)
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
        touch_belief_masks=jnp.zeros(touched, jnp.uint32),
        touch_dependencies=jnp.zeros(touched + (2,), jnp.uint32),
        side_reserved_masks=jnp.zeros(touched, jnp.uint32),
        side_reserved_dependencies=jnp.zeros(touched + (2,), jnp.uint32),
        classification=classification, trusted_touch=inactive,
        interpreted=jnp.zeros(observed, jnp.bool_),
        unresolved_focus_masks=jnp.zeros(observed, jnp.uint32),
        prompt_waits=prompt_waits.empty(observed, topology.num_players * topology.hand_size))


def _retained_meanings(state, authority, result):
    """Admit receiver readings without changing the giver's factual verdict.

    Args:
        state: Original state carrying physical failure and retained records.
        authority: Physical hands for checking each observer's visible focus.
        result: The existing single clue interpretation and its prepared scopes.

    Returns:
        Acceptance, receiver admission, Play/Save routes and unresolved identities.
    """
    # A violated promise can still be understood. Failed physical preparation
    # or storage cannot create either an interpretation or factual evidence.
    context, connected, saved = result.context, result.connected, result.saved
    clue, classification = context.clue, result.classification
    accepted = jnp.broadcast_to(classification.follows[:, None], connected.play_masks.shape)
    operational = clue.active & ~state.unresolved & ~classification.capacity_overflow
    operational &= jnp.all(context.conditioned.feasible, axis=(1, 2))
    # Unsupported geometry is no meaning, rather than an incomplete instruction.
    unresolved = jnp.zeros_like(connected.play_masks)
    meanings = connected.play_masks | saved.masks | unresolved
    interpreted = accepted | (operational[:, None] & (meanings != 0))

    # Existing duplicate exclusions still apply to the original receiver frame.
    duplicates = _target(context.original_ready.duplicated_masks, clue)
    focus = jnp.maximum(context.focus_slots, 0)
    duplicates = jnp.take_along_axis(
        duplicates, focus[..., None], -1)[..., 0]

    # A lower reading can explain the receiver's decision even when it misses
    # the visible focus. Keep that reading without making it a physical fact.
    games = jnp.arange(focus.shape[0])[:, None]
    physical = public_authority.pack_identities(authority.player_hands)
    visible = jnp.where(context.observer_ids != clue.target[:, None],
                        physical[games, clue.target[:, None], focus], 0)
    surviving = (connected.play_masks | saved.routes.masks) & ~duplicates
    incompatible = (surviving != 0) & (visible != 0) & ((surviving & visible) == 0)
    accepted &= ~incompatible
    routes = connected.routes.replace(
        alive=connected.routes.alive & interpreted[..., None]
        & ((connected.routes.identity_masks & duplicates[..., None]) == 0),
        evidence_allowed=connected.routes.evidence_allowed & accepted[..., None])
    blocked = (jnp.zeros_like(saved.masks) if saved.receiver_blocked_masks is None
               else saved.receiver_blocked_masks)
    receiver_save = (saved.routes.kinds != 4) | accepted[..., None]
    receiver_save |= (saved.routes.identity_masks & blocked[..., None]) == 0
    saves = saved.routes.replace(alive=saved.routes.alive & interpreted[..., None]
        & receiver_save & ((saved.routes.identity_masks & duplicates[..., None]) == 0))
    unresolved &= ~duplicates
    interpreted &= accepted | ((routes.masks | saves.masks | unresolved) != 0)
    return accepted, interpreted, routes, saves, unresolved


def _combined(shared, authority, clue, topology, actors, schedule, plan):
    """Settle selected plans and answer multiple independent questions per donor."""
    # Only the stage histories have a leading time axis.
    rows, codes, used = schedule
    batch = used.size
    state, original, board = jax.tree.map(
        lambda x: x[rows], (shared.state.replace(clues=None), shared.original_ready, authority))
    # All nine conditioned readers refer to the untouched original ledger.
    # Only the new question and the responding hands use the borrowed row.
    bank = shared.state.clues
    witness = jnp.where(used, jnp.argmax(board.cur_player_idx, -1), -1)
    state = state.replace(clues=storage.History(bank.count[rows], rows, bank, witness))
    without = shared.prepared._replace(geometry=None)
    prepared = prospective._refresh_context(without, rows)
    prepared = prepared._replace(geometry=shared.prepared.geometry)
    current = prospective.PreparedClues(state, prepared, original)
    alternate = public_authority.decode_clue(state, board, codes + 8, used, topology)

    def merge(real, extra):
        """Keep selected questions in their original unpermuted slots."""
        # Padding remains inactive and cannot create a judgement.
        gate = used.reshape((batch,) + (1,) * (real.ndim - 1))
        return jnp.where(gate, extra, real)

    question = jax.tree.map(merge, clue, alternate)
    retained, answer = plan(current, board, question, used)
    flags = jnp.stack(answer, axis=1) & used[:, None]
    totals = jnp.zeros((batch, 2), jnp.int32).at[rows].add(flags.astype(jnp.int32))
    return actors._replace(first=(totals[:, 0] > 0, totals[:, 1] > 0)), retained


def analyze(state, authority, action_ids, legal, topology, *, actor_mask=None,
            history=None, schedule=None):
    """Classify compact selected-clue jobs and plan their observer-local records.

    Args:
        state: Original ready states for a compact homogeneous worker tile.
        authority: Original authorities for those same independent jobs.
        action_ids: One selected clue action per worker [B].
        legal: Authority legality [B], false for padded jobs.
        topology: Static standard game dimensions.
        actor_mask: Optional games asking about discard alternatives.
        history: Optional training donors from the committed pre-clue boundary.

    Returns:
        Frozen actual-giver classification and each observer's retained meanings.
        Unrecognized meanings retain literal knowledge; physical input failure
        remains unresolved and cannot create trust. A shared batch also
        returns the acting observer's original context for discard questions.
    """
    # Decode public geometry once, then share one candidate support preparation.
    clue = public_authority.decode_clue(state, authority, action_ids, legal, topology)
    selected = jnp.where(clue.active, clue.target, -1)
    first = schedule is not None
    if first:
        selected = jnp.where(actor_mask, -1, selected)
    shared = prospective.prepare(
        state, authority, clue.active, topology, actor_mask=actor_mask, history=history,
        selected=selected)

    def plan(current, physical, question, extras=None):
        """Interpret each selected clue against its original observer facts."""
        # Discard questions still need the original unconditioned reading.
        result = _interpret(current.state, physical, question, topology,
                            current.prepared, current.original_ready, extras)
        retained = _retain_plan(current.state, physical, question, result)
        if first:
            facts = result.classification
            answer = facts.follows & result.minimum_value, facts.capacity_overflow | facts.unresolved
            return retained, answer
        return retained

    if actor_mask is None:
        return plan(shared, authority, clue)
    if first:
        # The actor projection will be needed only if the remaining questions
        # outnumber the free rows and none of the first answers suffices.
        return _combined(shared, authority, clue, topology, shared, schedule, plan)
    actors = prospective.select_actor(shared, authority)
    if storage.packed(state.clues):
        return actors, plan(shared, authority, clue)
    return actors, _shared_plan(shared, authority, clue, topology, plan)


def _shared_plan(shared, authority, clue, topology, evaluate):
    """Build all selected clue plans in one parallel reading.

    Args:
        shared: Prepared observer premises for every game.
        authority: Original unmodified game state.
        clue: Selected public clue per game.
        topology: Standard physical game dimensions.
        evaluate: Shared selected-clue interpretation and retention.

    Returns:
        The plans restored to the original batch of games.
    """
    # Sizing affects only temporary storage. A busy turn always uses the
    # full owner axis and still evaluates every selected action in one pass.
    width = (clue.active.size + 1) // 2
    empty = empty_plan(clue.active.size, topology)

    def narrow():
        """Read all clue givers together without copying unrelated histories."""
        # Padded indices have no destination when the result is restored.
        games = jnp.nonzero(clue.active, size=width, fill_value=clue.active.size)[0]
        source = jnp.minimum(games, clue.active.size - 1)
        def choose(values):
            """Select the original physical games in order."""
            # Every array here starts with the full physical game axis.
            return values[source]

        def restore(old, new):
            """Scatter the selected plan without overwriting inactive rows."""
            # Drop padding outside the original array.
            return old.at[games].set(new, mode="drop")

        current = prospective.PreparedClues(
            jax.tree.map(choose, shared.state),
            prospective._refresh_context(shared.prepared, source),
            jax.tree.map(choose, shared.original_ready))
        plan = evaluate(current, jax.tree.map(choose, authority),
                        jax.tree.map(choose, clue))
        return jax.tree.map(restore, empty, plan)

    return jax.lax.cond(clue.active.sum() <= width, narrow,
                        lambda: evaluate(shared, authority, clue))


def _retain_plan(state, authority, clue, result):
    """Retain observer-local records without revising the original judgement.

    Args:
        state: Passed tracker paired with the original observer evidence.
        authority: Physical game before the selected action.
        clue: Public clue for each requested game.
        result: Frozen interpretation of the selected clue.

    Returns:
        The retained clue records and the original giver classification.
    """
    # Keep separate masks for accepted meanings and recipient beliefs.
    context, touch, connected, saved = result[:4]
    classification, trusted = result.classification, result.trusted
    accepted, interpreted, routes, save_routes, unresolved = _retained_meanings(
        state, authority, result)
    # Unknown connections retain their independent side history without gaining
    # a named role or a factual restriction on the focus.
    focus_masks = routes.masks | save_routes.masks | unresolved
    evidence = touch_retention.retain(
        context, touch, focus_masks, trusted, accepted, routes, save_routes,
        connected.completed_masks, _target(context.original_ready.duplicated_masks, clue),
        interpreted=interpreted)
    evidence = wait_sources.attach_touch_proof(
        evidence, connected.prompt_waits, routes, context.focus_slots)
    masks, strength, dependencies, reserved, reserved_proof, beliefs = evidence
    focus = jnp.take_along_axis(clue.recipient_card_ids[:, None, :],
                                jnp.maximum(context.focus_slots, 0)[..., None], axis=-1)[..., 0]
    focus = jnp.where(clue.active[:, None], focus, -1)

    plan = hsm_types.CluePlan(
        giver=clue.giver, target=clue.target, kind=clue.kind, value=clue.value,
        touched_card_ids=clue.touched_card_ids, focus_card_ids=focus,
        accepted=accepted, play_routes=routes, save_routes=save_routes,
        touch_masks=masks, touch_strength=strength, touch_dependencies=dependencies,
        touch_belief_masks=beliefs,
        side_reserved_masks=reserved, side_reserved_dependencies=reserved_proof,
        classification=classification, trusted_touch=trusted,
        interpreted=interpreted, unresolved_focus_masks=unresolved,
        prompt_waits=connected.prompt_waits)
    return plan
