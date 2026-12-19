"""Fuse original response attribution, progress and retirement for five seats."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend
from . import duplicates, hsm_types, storage
from .matching_kernel import union


class _Event(NamedTuple):
    """Read one public response under one observer's frozen permissions."""

    game: jax.Array
    observer: jax.Array
    actor: jax.Array
    card: jax.Array
    identity: jax.Array
    successful: jax.Array
    play: jax.Array
    active: jax.Array
    usable: jax.Array
    playable: jax.Array
    priority: jax.Array


class _Ledger(NamedTuple):
    """Keep all original records in the shared physical observer layout."""

    play: object
    save: object
    focus: jax.Array
    accepted: jax.Array
    touched: jax.Array
    masks: jax.Array
    strength: jax.Array
    beliefs: jax.Array
    count: jax.Array
    agenda: object = None


class _Evidence(NamedTuple):
    """Keep independent action explanations separate from convention support."""

    dead: jax.Array
    ground: jax.Array
    support: jax.Array
    duplicated: jax.Array
    receiver: object
    cards: jax.Array
    capacity: jax.Array
    visible: jax.Array
    readers: jax.Array


class _Window(NamedTuple):
    """Retain original answers and ordered literal compatibility together."""

    position: jax.Array
    card: jax.Array
    count: jax.Array
    length: jax.Array
    member: jax.Array
    late: jax.Array
    owned: jax.Array
    answered: jax.Array
    original: jax.Array


class _Explanation(NamedTuple):
    """Separate possible, demonstrated and unconditional explanations."""

    support: jax.Array
    demonstrated: jax.Array
    concrete: jax.Array
    matching: jax.Array
    mistaken: jax.Array
    required: jax.Array
    role: jax.Array
    answered: jax.Array


def _any(flags, axis):
    """Combine one ordered stage or alternative axis."""
    # Use the same native bitset reduction as owner projection.
    return union(flags.astype(jnp.uint32), axis) != 0


def _bit(index):
    """Represent a nonnegative identity, slot or stage by one bit."""
    # Empty original positions use a safe index and lose their vote separately.
    return jnp.uint32(1) << jnp.maximum(index, 0).astype(jnp.uint32)


def _event(events, lookup, simplified, game, observer):
    """Read one observer's action and the actor's original SELF permission."""
    # An operational withdrawal disables nonresponse learning on either side.
    actor = events.actor[game].astype(jnp.int32)
    usable = ~simplified[game, observer, actor] & ~simplified[game, actor, actor]
    return _Event(game, observer, actor, events.card_id[game].astype(jnp.int32),
                  events.identity[game].astype(jnp.int32), events.successful[game],
                  events.is_play[game], events.active[game], usable,
                  lookup.playable[game], lookup.priority[game, observer])


def _rows(play, event):
    """Locate original groups and lanes using only safe input addresses."""
    # Padded registers read the last existing row and never own an output.
    groups, lanes = jnp.arange(64)[:, None], jnp.arange(8)[None, :]
    count = play.alive.shape[-2]
    key = event.game, event.observer, jnp.minimum(groups, count - 1), jnp.minimum(lanes, 4)
    valid = (groups < count) & (lanes < 5)
    return key, valid


def _stages(key):
    """Address all four stages in the original rank order."""
    # Single-row and single-column indices broadcast over the stage axis.
    game, observer, groups, lanes = key
    return game, observer, groups[..., None], lanes[..., None], jnp.arange(4)[None, None, :]


def _pending(play, key):
    """Freeze every pending role and the first remaining stage before action."""
    # An exhausted lane uses a safe fourth position and never votes as current.
    index = _stages(key)
    pending = (play.stage_roles[index] != 0) & ~play.done[index] & ~play.stage_retired[index]
    first = jnp.min(jnp.where(pending, jnp.arange(4), 4), axis=2)
    return pending, first


def _window(play, key, enabled, lookup, event, focus):
    """Read one or all four response windows from their original candidates.

    Args:
        play: Frozen observer Play routes.
        key: Actual game, observer, group, lane and stage coordinates.
        enabled: Current original membership with any deferred restriction.
        lookup: Stable-card ownership and original literal domains.
        event: Actual selected public action or proposed silence.
        focus: Original stable focus ID per group.

    Returns:
        First remaining candidate and all response attribution gates.
    """
    # Literal compatibility controls responses. Historical answers and the
    # lower focus fallback instead use the existing original enabled mask.
    required = play.stage_identity_masks[key]
    cursor = play.cursor[key].astype(jnp.int32)
    prior = play.fulfilled_by[key].astype(jnp.int32)
    zero = jnp.zeros_like(required, jnp.int32)
    absent = jnp.zeros_like(required, jnp.bool_)
    length = position = count = zero
    first = zero - 1
    original = member = blocked = fallback = answered = passed = absent
    # Four hand positions bound a Prompt. A blind window has at most
    # three intervening seats plus the focus in standard five-seat play.
    for attempt in range(4 if isinstance(play.candidate_ids, storage._Candidates) else 5):
        card = play.candidate_ids[(*key, attempt)].astype(jnp.int32)
        safe = jnp.maximum(card, 0)
        length = jnp.where(card >= 0, attempt + 1, length)
        present = (card >= 0) & ((enabled & (1 << attempt)) != 0)
        original |= present & (card == event.card)
        answered |= present & (card == prior)
        fallback |= present & (card == focus)

        # A passed card can still complete a lower fallback after the cursor.
        compatible = present & ((lookup.literal[event.game, safe] & required) != 0)
        passed |= compatible & (attempt < cursor) & (card == event.card)
        responding = compatible & (attempt >= cursor)
        member |= responding & (card == event.card)
        blocked |= responding & (lookup.owners[event.game, safe] != event.observer)
        earliest = responding & (count == 0)
        position = jnp.where(earliest, attempt, position)
        first = jnp.where(earliest, card, first)
        count += responding.astype(jnp.int32)
    late = passed & fallback & play.conditional[key] & (play.stage_roles[key] == 3)
    return _Window(position, first, count, length, member, late, (count > 0) & ~blocked,
                   answered & play.done[key], original)


def _ready(lookup, event, card):
    """Read an original readiness judgement at its current physical slot."""
    # Absent stable IDs have no vote, even if the first slot is ready.
    game, observer = event.game, event.observer
    if len(lookup.ready.shape) == 3:
        return lookup.ready[game, observer, card]
    owner = lookup.owners[game, card].astype(jnp.int32)
    slot = jnp.maximum(lookup.slots[game, card].astype(jnp.int32), 0)
    current = lookup.ready[game, observer, jnp.maximum(owner, 0), slot, 2]
    return jnp.where(owner >= 0, current, jnp.uint32(0))


def _shown(evidence, lookup, event, card, owner, *, reader=False):
    """Conceal actor and observer evidence according to the requested vote."""
    # An independent focus explanation needs an actually visible identity.
    # A delayed supplier instead uses the original reader's own support.
    game, observer = event.game, event.observer
    if evidence.readers is not None:
        field = evidence.readers if reader else evidence.visible
        return field[game, observer, card]

    seat = jnp.maximum(owner, 0)
    slot = jnp.maximum(lookup.slots[game, card].astype(jnp.int32), 0)
    face = evidence.visible[game, seat, slot]
    if reader:
        support = evidence.support[game, observer, seat, slot]
        options = jnp.where(owner == observer, support, face)
        return jnp.where(owner >= 0, options, jnp.uint32(0))
    hidden = (seat == observer) | (seat == event.actor)
    return jnp.where(hidden, jnp.uint32(0), face)


def _silence(play, key, enabled, window, lookup, event, allowed, focus):
    """Read silence without counting a newly completed stage as an earlier answer.

    Args:
        play: Original response records.
        key: Current original stage coordinates.
        enabled: Current, alive, compatible and active stage flags.
        window: Original attempts after literal and cursor filtering.
        lookup: Frozen Finesse priority and readiness by stable card ID.
        event: Public action.
        allowed: Permission to learn from silence.
        focus: Stable original focus ID.

    Returns:
        Tentative refusal, possible conditional pass, delayed refusal gate,
        ready identity word and current hand slot.
    """
    # An older duty can wait for a newer card. A conditional window instead
    # checks only its own first remaining original.
    card = jnp.maximum(window.card, 0)
    ready = _ready(lookup, event, card)
    slot = lookup.slots[event.game, card].astype(jnp.int32)
    owns = lookup.owners[event.game, card] == event.actor
    current = enabled & owns
    playable = (play.stage_identity_masks[key] & ~event.playable) == 0
    missed = current & (window.card != event.card) & (slot >= event.priority)
    missed &= playable & (play.stage_roles[key] == 3)
    tentative = missed & allowed & ~play.conditional[key] & (ready == 0)
    passing = current & allowed & play.conditional[key] & (window.card != focus)
    return tentative, passing & (ready == 0), missed, ready, slot


def _write(output, event, value):
    """Write one owner field without clamping or aliasing padded destinations."""
    # Padded coordinates point at distinct, fully masked out-of-range addresses.
    groups, lanes = jnp.arange(64)[:, None], jnp.arange(8)[None, :]
    valid = (groups < output.shape[2]) & (lanes < 5)
    offset = jnp.where(valid, groups * 5 + lanes, 320 + groups * 8 + lanes)
    key = event.game, event.observer, offset // 5, offset % 5
    if value.ndim == 3:
        key = _stages(key)
        valid = valid[:, :, None]
    pl.store(output, key, value.astype(output.dtype), mask=valid)


def _pass(play, focus_ids, lookup, events, simplified, alive, cursor, *guards):
    """Apply a proposed clue's only possible changes in one observer program.

    Args:
        play: Original Play alternatives.
        focus_ids: Stable original focus IDs.
        lookup: Current literal evidence and readiness.
        events: Silence response for each game.
        simplified: Current actor and observer operational flags.
        alive: Output survival flags.
        cursor: Output original response cursors.
        *guards: Optional readiness blockers for simultaneous pass prediction.
    """
    # Independent alternatives occupy adjacent threads. Every original
    # observer keeps its physical address even when no question was asked.
    play = storage.read_routes(play)
    game, observer = pl.program_id(1), pl.program_id(2)
    event = _event(events, lookup, simplified, game, observer)
    offsets = (pl.program_id(0) * 32 + jnp.arange(32))[:, None]
    groups = play.alive.shape[2]
    key = game, observer, jnp.minimum(offsets // 5, groups - 1), offsets % 5
    valid = offsets < groups * 5
    live = play.alive[key]
    old = play.cursor[_stages(key)].astype(jnp.int32)
    _, first = _pending(play, key)
    awake = valid & (first < 4) & event.active & live

    def respond():
        """Read only the first pending stage of this active response."""
        # Neither a public answer nor a delayed refusal occurs during a pass.
        index = (*key, jnp.minimum(first, 3))
        focus = focus_ids[key[:3]]
        window = _window(play, index, play.candidate_enabled[index], lookup, event, focus)
        active = awake & (window.count > 0)
        allowed = event.usable & play.evidence_allowed[key]
        missed, passing, _, _, slot = _silence(
            play, index, active, window, lookup, event, allowed, focus)
        exhausted = passing & (window.position + 1 == window.length)
        advance = passing[:, :, None] & (jnp.arange(4) == first[:, :, None])
        updated = jnp.where(advance, window.position[:, :, None] + 1, old)
        bit = _bit(slot)
        blocked = jnp.where(missed, jnp.uint32(0) - bit, jnp.where(passing, bit, 0))
        return live & ~missed & ~exhausted, updated, blocked

    pending = jnp.max(awake.astype(jnp.int32)) != 0
    unchanged = live, old, jnp.zeros_like(live, jnp.uint32)
    values = jax.lax.cond(pending, respond, lambda: unchanged)
    dest = game, observer, offsets // 5, offsets % 5
    for output, value in zip((alive, cursor, *guards), values):
        index = _stages(dest) if value.ndim == 3 else dest
        mask = valid[:, :, None] if value.ndim == 3 else valid
        pl.store(output, index, value.astype(output.dtype), mask=mask)


def _count_veto(evidence, event, blockers):
    """Veto attribution if the unseen hand could exhaust unsafe alternatives.

    Args:
        evidence: Existing concealed count budgets and Grounded domains.
        event: Frozen actor and observer.
        blockers: Independent live alternatives that cannot be played.

    Returns:
        The existing marginal exhaustion bound, without assigning cards.
    """
    # Count only original hidden positions and the remaining physical copies.
    game, actor, observer = event.game, event.actor, event.observer
    slots = jnp.arange(4)
    occupied = evidence.cards[game, observer, slots] >= 0
    domains = evidence.ground[game, actor, observer, slots]
    ids = jnp.arange(32)
    if len(evidence.capacity.shape) == 4:
        capacity = evidence.capacity[game, actor, observer, jnp.minimum(ids, 24)]
    else:
        capacity = evidence.capacity[game, observer, jnp.minimum(ids, 24)]
    bits = _bit(ids)
    needed = jnp.where((blockers & bits) != 0, capacity, 0)
    possible = occupied[:, None] & ((domains[:, None] & bits) != 0)
    coverable = ~_any(needed > jnp.sum(possible.astype(jnp.int32), axis=0), 0)
    fits = jnp.sum(needed) <= jnp.sum(occupied.astype(jnp.int32))
    return (observer != actor) & coverable & fits


def _ordinary(bank, evidence, lookup, event):
    """Withhold response learning whenever a play has an independent reason.

    Args:
        bank: Frozen touch and belief records.
        evidence: Original literal, receiver and physical domains.
        lookup: Current stable-card ownership and readiness.
        event: Actor and original answering card.

    Returns:
        Whether an ordinary explanation remains possible.
    """
    # Ignore optional touch masks that the original current support rejected.
    game, observer, actor = event.game, event.observer, event.actor
    groups = jnp.arange(64)[:, None]
    positions = jnp.minimum(groups, bank.accepted.shape[2] - 1)
    slots = jnp.arange(4)[None, :]
    key = game, observer, positions, slots
    original = (groups < bank.accepted.shape[2]) & bank.accepted[game, observer, positions]
    original &= (event.card >= 0) & (bank.touched[game, positions, slots] == event.card)
    slot = jnp.maximum(lookup.slots[game, jnp.maximum(event.card, 0)].astype(jnp.int32), 0)
    card = game, observer, actor, slot
    masks = bank.masks[key]
    touched = original & ((masks & evidence.support[card]) != 0)
    excluded = union(union(jnp.where(touched, ~masks, 0), 1), 0)
    domain = evidence.ground[card] & ~excluded

    # Beliefs can explain a choice but cannot narrow its physical identity.
    factual = touched & (bank.strength[key] != 0)
    positive = jnp.where(factual, masks, 0) | jnp.where(original, bank.beliefs[key], 0)
    positive = union(union(positive, 1), 0)
    dead = evidence.dead[game]
    focus = jnp.uint32(0)
    if evidence.receiver is not None:
        receiver = evidence.receiver
        positive |= receiver.side_beliefs[card]
        meanings = union(receiver.focus_roles[(*card, jnp.arange(4))], 0)
        focus = domain & ~dead & receiver.focus_domains[card] & meanings
    known = (domain != 0) & ((domain & ~event.playable) == 0)
    known |= (focus != 0) & ((focus & ~event.playable) == 0)
    useful = domain & positive & ~(dead | evidence.duplicated[card])
    blockers = useful & ~event.playable
    veto = _count_veto(evidence, event, blockers)
    return known | (((useful & event.playable) != 0) & ((blockers == 0) | veto))


def _explain(bank, key, first, lookup, event, valid, source=None):
    """Collect original current explanations before completing any response.

    Args:
        bank: Original response records.
        key: Physical observer and original group and lane coordinates.
        first: First pending original stage per lane.
        lookup: Current stable card membership.
        event: Original event and frozen permissions.
        valid: In-range original group and lane flags.
        source: Optional actor certificate for a passed lower Finesse.

    Returns:
        Compatible, demonstrated and concrete original explanations.
    """
    # A current Play can use any remaining original. A Prompt or Finesse
    # instead asks the first surviving candidate to supply this response.
    play = bank.play
    index = (*key, jnp.minimum(first, 3))
    focus = bank.focus[key[:3]]
    required = play.stage_identity_masks[index]
    role = play.stage_roles[index]
    window = _window(play, index, play.candidate_enabled[index], lookup, event, focus)
    late = jnp.zeros_like(valid)
    if source is not None:
        group, card, mask, enabled = source
        same = enabled & (group == key[2]) & (focus == card)
        late = same & (mask == required) & window.late
    current = valid & play.alive[key] & (first < 4)
    matches = (required & _bit(event.identity)) != 0
    responding = jnp.where(role == 1, window.member, window.card == event.card)
    matching = current & (window.count != 0) & matches
    support = (matching & responding) | (current & matches & late)
    demonstrated = support & ((role == 2) | (role == 3)) & play.evidence_allowed[key]
    concrete = demonstrated & ~play.conditional[index]
    mistaken = current & (role == 2) & window.owned & ~window.member
    answered = current & (role == 1) & window.original & matches
    return _Explanation(support, demonstrated, concrete, matching, mistaken,
                        required, role, answered)


def _candidate(bank, event, key, valid, first, actor):
    """Require an original pending identity matching the observed public play.

    Args:
        bank: Original observer records.
        event: Public actor, played identity and current permissions.
        key: Original physical group and lane addresses.
        valid: Unpadded alternative flags.
        first: First original pending stage, or four for an empty lane.
        actor: Whether the result must certify the actor's own Finesse.

    Returns:
        Whether an explanation could change this observer's records.
    """
    # A matching original is needed even for a private withdrawal. A deferred
    # Finesse can be proved only by an earlier accepted ordinary answer.
    slot = (*key, jnp.minimum(first, 3))
    needed = bank.play.stage_identity_masks[slot]
    matches = (needed & _bit(event.identity)) != 0
    live = valid & bank.play.alive[key] & (first < 4) & bank.accepted[key[:3]]
    if actor:
        live &= (bank.play.stage_roles[slot] == 3) & bank.play.evidence_allowed[key]
    return _any(_any(live & matches, 1), 0)


def _actor(bank, evidence, lookup, events, simplified, group, focus, required, enabled):
    """Ask for hidden actor evidence only after a successful public play."""
    # No other action can consume a private Finesse explanation.
    game = pl.program_id(0)

    def certify():
        """Compare every viable original explanation of the real play."""
        # Successful plays keep the original observer-specific evidence.
        current = bank._replace(play=storage.read_routes(bank.play))
        actor = events.actor[game].astype(jnp.int32)
        event = _event(events, lookup, simplified, game, actor)
        key, valid = _rows(current.play, event)
        _, first = _pending(current.play, key)
        active = _candidate(current, event, key, valid, first, True)
        calculate = lambda: _certify(
            game, bank, evidence, lookup, events, simplified, group, focus, required, enabled)
        jax.lax.cond(active, calculate, absent)

    def absent():
        """Mark the actor evidence as unusable for every other action."""
        # These four fields become inaccessible when the flag is zero.
        group[game] = jnp.int32(0)
        focus[game] = jnp.int32(-1)
        required[game] = jnp.uint32(0)
        enabled[game] = jnp.int32(0)

    jax.lax.cond(events.successful[game], certify, absent)


def _certify(game, bank, evidence, lookup, events, simplified, group, focus, required, enabled):
    """Certify a unique original actor Finesse without exporting hidden faces.

    Args:
        game: Game coordinate captured before entering the conditional.
        bank: Shared original response and touch records.
        evidence: Existing independent action evidence.
        lookup: Current stable card membership and readiness.
        events: Actual selected actions.
        simplified: Observer and owner flags.
        group: Output original group label.
        focus: Output original focus card ID.
        required: Output unanimous required identity word.
        enabled: Output actor proof permission.
    """
    # Ordinary responses also count as explanations of the same action.
    bank = bank._replace(play=storage.read_routes(bank.play))
    actor = events.actor[game].astype(jnp.int32)
    event = _event(events, lookup, simplified, game, actor)
    key, valid = _rows(bank.play, event)
    _, first = _pending(bank.play, key)
    answer = _explain(bank, key, first, lookup, event, valid)
    accepted = bank.accepted[key[:3]]
    groups = _any(accepted & answer.support, 1)
    stages = accepted & answer.demonstrated & (answer.role == 3)
    index = jnp.min(jnp.where(_any(stages, 1), jnp.arange(64), 64))
    selected = jnp.where(index < 64, index, 0)
    identity = union(union(jnp.where(stages, answer.required, 0), 1), 0)
    conflict = stages & (answer.required != identity)
    unanimous = ~_any(_any(conflict, 1), 0)
    card = bank.focus[game, actor, selected].astype(jnp.int32)
    present = (card >= 0) & (lookup.owners[game, jnp.maximum(card, 0)] >= 0)

    # The original focus survives privately, the action is public.
    unique = jnp.sum(groups.astype(jnp.int32)) == 1
    allowed = event.active & event.play & event.successful & present & (card != event.card)
    allowed &= (index < 64) & unique & unanimous & ~_ordinary(bank, evidence, lookup, event)
    group[game] = selected
    focus[game] = card
    required[game] = identity
    enabled[game] = allowed.astype(jnp.int32)


def _matching(routes, labels, key, valid, identity):
    """Retain equivalent original prescriptions rather than single identities."""
    # Play record IDs and Save kinds occupy separate equivalence classes.
    card = routes.identities[key].astype(jnp.int32)
    matching = valid & routes.alive[key] & (card >= 0) & ((_bit(card) & identity) != 0)
    bits = _bit(jnp.minimum(labels[key].astype(jnp.int32), 31))
    accepted = union(jnp.where(matching, bits, 0), 1)
    return (bits & accepted[:, None]) != 0


def _retain(bank, evidence, lookup, event, source, key, valid, answer, trusted):
    """Retain only trusted explanations and exact mistaken Prompt stages.

    Args:
        bank: Frozen observer records.
        evidence: Independent ordinary and visible identity permissions.
        lookup: Current stable-card ownership.
        event: Public selected response.
        source: Original actor certificate.
        key: Current original group and lane coordinates.
        valid: In-range original flags.
        answer: Current responses before any learning.
        trusted: Frozen affirmative actor verdict and operational permission.

    Returns:
        Retained Play and Save alternatives and permitted Prompt withdrawal.
    """
    # Count every plausible group, including earlier ordinary dependencies.
    enabled = trusted & event.successful & ~_ordinary(bank, evidence, lookup, event)
    focus = bank.focus[key[:3]].astype(jnp.int32)
    accepted = bank.accepted[key[:3]]
    original = _any(_any(accepted & answer.concrete, 1), 0)
    safe = jnp.maximum(focus, 0)
    owner = lookup.owners[event.game, safe].astype(jnp.int32)
    present = (focus >= 0) & (owner >= 0)
    visible = present & (owner != event.observer) & (owner != event.actor)
    known = enabled & accepted & original & visible
    identity = _shown(evidence, lookup, event, safe, owner)
    keep = _matching(bank.play, bank.play.record_ids, key, valid, identity)
    save = _matching(bank.save, bank.save.kinds, key, valid, identity)
    alive = bank.play.alive[key] & (~known | keep)
    saved = bank.save.alive[key] & (~known | save)

    # Only a unique group can select among alternative focus interpretations.
    support = answer.support
    choices = _any(accepted & support, 1)
    unique = enabled & (jnp.sum(choices.astype(jnp.int32)) == 1)
    select = unique & _any(accepted & answer.demonstrated, 1)[:, None]
    consumed = answer.demonstrated & (bank.play.identities[key] == event.identity)
    consumed &= event.card != focus
    survivor = _any(support & ~consumed, 1)
    retained = support & ~(consumed & survivor[:, None])
    alive &= ~select | retained
    saved &= ~select

    # A competing current stage vetoes a private Prompt correction.
    group, card, mask, certified = source
    possible = _any(accepted & (support | answer.matching), 1)
    precise = enabled & certified & (event.observer != event.actor)
    precise &= jnp.sum(possible.astype(jnp.int32)) == 1
    same = (key[2] == group) & (focus == card) & present & accepted
    withdrawn = answer.mistaken & precise & same & possible[:, None] & (answer.required == mask)
    return alive, saved, withdrawn


def _defer(bank, evidence, lookup, event, key, focus, permitted, future):
    """Certify a unique same-owner original in the first later Finesse.

    Args:
        bank: Original observer records.
        evidence: Existing visible and observer-safe candidate readers.
        lookup: Current card membership.
        event: Actual earlier Play answer.
        key: Original current group and lane.
        focus: Stable original focus IDs.
        permitted: Trusted earlier answer and accepted group flags.
        future: Later pending conditional Finesse stages.

    Returns:
        A nonzero stage and original membership vote when narrowing is allowed.
    """
    # The first later stage wins even if it is already playable.
    play = bank.play
    selected = jnp.min(jnp.where(future, jnp.arange(4), 4), axis=2)
    index = (*key, jnp.minimum(selected, 3))
    enabled = play.candidate_enabled[index]
    required = play.stage_identity_masks[index]
    cursor = play.cursor[index].astype(jnp.int32)
    possible = supplied = hidden = jnp.zeros_like(required)
    # Four hand positions bound a Prompt. A blind window has at most
    # three intervening seats plus the focus in standard five-seat play.
    for attempt in range(4 if isinstance(play.candidate_ids, storage._Candidates) else 5):
        card = play.candidate_ids[(*index, attempt)].astype(jnp.int32)
        safe = jnp.maximum(card, 0)
        owner = lookup.owners[event.game, safe].astype(jnp.int32)
        available = _shown(evidence, lookup, event, safe, owner, reader=True)
        valid = (card >= 0) & (owner >= 0) & (attempt >= cursor)
        valid &= ((enabled & (1 << attempt)) != 0) & ((available & required) != 0)
        position = jnp.where(valid, jnp.uint32(1 << attempt), 0)
        possible |= position
        hidden |= jnp.where(owner == event.observer, position, 0)
        owns = (owner == event.actor) & (card != event.card) & (card != focus)
        supplied |= jnp.where(owns, position, 0)

    # A repeated occurrence is still a separate supply vote. Only a later
    # hidden attempt may defer to the one certified original.
    earlier = supplied - jnp.uint32(1)
    competing = (possible & ~supplied & (~hidden | earlier)) != 0
    allowed = permitted & ((required & ~event.playable) != 0)
    allowed &= duplicates.singleton(supplied) & ~competing
    # A nonzero membership distinguishes a real deferral at stage zero
    # from the no-change vote, without allocating a four-stage record.
    code = (supplied << jnp.uint32(2)) | selected.astype(jnp.uint32)
    return jnp.where(allowed & (selected < 4), code, jnp.uint32(0))


def _refusal(play, index, window, required, ready, meaning):
    """Recognize delayed responses with only recorded ordinary predecessors.

    Args:
        play: Original Play routes.
        index: Coordinates of all four original stages.
        window: Response records before any stage was fulfilled.
        required: Exact identities requested by the current roles.
        ready: Ready words for the first original candidates.
        meaning: Focus identity for this retained route.

    Returns:
        Earlier ordinary history and current mandatory permission gates.
    """
    # A public answer on this turn cannot establish a delayed duty on the same turn.
    role = play.stage_roles[index]
    ordinary = (role == 1) & ~play.conditional[index] & window.answered
    bit = _bit(jnp.arange(4))
    blocked = (role != 0) & ~ordinary
    valid = union(jnp.where(ordinary, bit, 0), 2)
    veto = union(jnp.where(blocked, bit, 0), 2)
    earlier = bit - jnp.uint32(1)
    prefix = ((valid[:, :, None] & earlier) != 0) & ((veto[:, :, None] & earlier) == 0)
    required_here = (required != 0) & ((required & ~ready) == 0)
    return prefix & required_here & ((required & meaning[:, :, None]) == 0)


def _respond(play, key, membership, lookup, event, frozen, allowed, refusal):
    """Advance every stage against one original current-response position.

    Args:
        play: Original retained Play routes.
        key: Physical observer and lane coordinates.
        membership: Original enabled windows after trusted deferral.
        lookup: Frozen stable-card facts.
        event: Actual public move.
        frozen: Retained alternatives, focus, original pending and first stages.
        allowed: Permission for nonresponse evidence.
        refusal: Observer's original refusal authority.

    Returns:
        Survival flags, cursors, completions and identities of real answers.
    """
    # A lower fallback may still complete after its original window passed.
    alive, focus, pending, first, meaning = frozen
    index = _stages(key)
    focus = focus[:, :, None]
    window = _window(play, index, membership, lookup, event, focus)
    pending &= alive[:, :, None] & event.active
    active = pending & (window.count > 0)
    current = active & (first[:, :, None] == jnp.arange(4))
    missed, passing, delayed, ready, _ = _silence(
        play, index, current, window, lookup, event, allowed[:, :, None], focus)
    active &= ~missed
    required = play.stage_identity_masks[index]
    matches = (active | (pending & window.late)) & event.successful
    matches &= (required & _bit(event.identity)) != 0
    present = (focus >= 0) & (lookup.owners[event.game, jnp.maximum(focus, 0)] >= 0)
    refused = active & ~matches & delayed & refusal[:, :, None] & present
    refused &= (window.card != focus) & _refusal(play, index, window, required, ready, meaning)

    # An incidental Prompt play can spend the first original and leave another.
    selected = active & ~matches & ~refused & event.play & (window.card == event.card)
    prompt = selected & (play.stage_roles[index] == 2)
    finesse = selected & (play.stage_roles[index] == 3)
    prefix = prompt & event.successful & (window.count > 1)
    passing &= active & ~matches & ~refused & ~prompt & ~finesse
    cursor = jnp.where(prefix | passing, window.position + 1, play.cursor[index].astype(jnp.int32))
    lost = missed | refused | (prompt & ~prefix) | finesse | (passing & (cursor == window.length))
    answer = jnp.where(matches, event.card, play.fulfilled_by[index].astype(jnp.int32))
    return alive & ~_any(lost, 2), cursor, play.done[index] | matches, answer


def _meaning(routes, key):
    """Read an identity bit without letting padding masquerade as rank one."""
    # A route can be retired while its original identity remains valid.
    identity = routes.identities[key].astype(jnp.int32)
    return jnp.where(identity >= 0, _bit(identity), 0)


def _pass_vote(bank, key, valid, event, lookup):
    """Encode a possible silence once for the frozen original observer."""
    # The low two bits always name live interpretations. A real discard
    # of the very card being solicited exempts it from a mistaken refusal.
    play = bank.play
    flags = play.alive[key].astype(jnp.uint32) | (bank.save.alive[key].astype(jnp.uint32) << 1)
    _, first = _pending(play, key)
    awake = valid & (first < 4) & event.active & ~event.play & play.alive[key]

    def candidate():
        """Read one current position and keep the delayed-refusal guard."""
        focus = bank.focus[key[:3]]
        index = (*key, jnp.minimum(first, 3))
        window = _window(play, index, play.candidate_enabled[index], lookup, event, focus)
        allowed = event.usable & play.evidence_allowed[key]
        absent = event._replace(card=jnp.int32(-1))
        missed, passing, _, _, _ = _silence(
            play, index, awake & (window.count > 0), window, lookup, absent, allowed, focus)
        exhausted = passing & (window.position + 1 == window.length)
        actual = (missed & (window.card != event.card)) | exhausted
        delayed = awake & allowed & (first > 0) & (play.stage_roles[index] == 3)
        delayed &= (event.observer != event.actor) & bank.accepted[key[:3]]
        change = jnp.where(passing, (window.position + 1) * 4 + first, 0)
        result = flags | (actual.astype(jnp.uint32) << 2)
        result |= (missed | exhausted).astype(jnp.uint32) << 3
        result |= change.astype(jnp.uint32) << 4
        return result | (delayed.astype(jnp.uint32) << 9)

    any_awake = jnp.max(awake.astype(jnp.int32)) != 0
    return jax.lax.cond(any_awake, candidate, lambda: flags)


def apply_pass(state, proposed, enabled):
    """Apply only the turn's hypothetical pass effects to requested games."""
    # No actual-play or discard attribution enters the prospective state.
    active = enabled[:, None, None, None]
    bank = state.clues
    play = bank.play_routes
    next_position = (proposed >> 6).astype(jnp.uint8)
    section = (proposed >> 4) & 3
    update = active & (next_position != 0)
    mask = update[..., None] & (section[..., None] == jnp.arange(4))
    cursor = jnp.where(mask, next_position[..., None], play.cursor)
    alive = play.alive & ~(active & ((proposed & 8) != 0))
    return state.replace(clues=bank.replace(play_routes=play.replace(cursor=cursor, alive=alive)))


def _with_pass(*arguments):
    """Share each original observer vote with its hypothetical silence."""
    _attribution(*arguments, forecast=True)


def _direct(bank, lookup, event, key, flags, trusted, complete, preview, originals, stable):
    """Update a physical block once using either public bits or a genuine response."""
    # Only a surviving pending role or a selected supplier can require the
    # full actual play. Delayed refusals require checking older answers.
    play = bank.play
    stage = _stages(key)
    alive = (flags & jnp.uint32(1)) != 0

    def answer():
        """Use the original attempted supplier and any delayed permission."""
        actual = jnp.where(event.play, flags, flags & jnp.uint32(3))
        settled, cursor, done, cards, membership = _progress(
            bank, lookup, event, key, actual, trusted, complete, preview)
        words = storage.progress(originals, membership, done, play.stage_retired[stage], cards)
        return settled, cursor.astype(jnp.int32), words

    def silent():
        """Apply the single unsolicited silence already read by this observer."""
        settled = alive & ~(trusted & ((flags & jnp.uint32(4)) != 0))
        position = (flags >> jnp.uint32(6)) & jnp.uint32(7)
        number = (flags >> jnp.uint32(4)) & jnp.uint32(3)
        changed = (position != 0) & trusted
        on_stage = number[:, :, None] == jnp.arange(4, dtype=jnp.uint32)
        cursor = jnp.where(changed[:, :, None] & on_stage, position[:, :, None],
                           play.cursor[stage].astype(jnp.uint32))
        return settled, cursor.astype(jnp.int32), originals

    return silent() if stable else answer()


def _attribution(bank, evidence, lookup, events, simplified, trusted, sources, output, *, forecast=False):
    """Apply cross-group authority once and retain one vote per original lane.

    Args:
        bank: Frozen observer ledger before the actual public event.
        evidence: Independent action and deferral evidence.
        lookup: Immutable original membership and readiness.
        events: Public selected actions.
        simplified: Operational withdrawal flags.
        trusted: Already frozen Follow judgments.
        sources: Actor's four-field independent attribution.
        output: Per-lane survival, withdrawal and optional deferral.
    """
    # Every interpretation reads the same original groups. Only a successful
    # trusted play can remove explanations or change the supplier list.
    bank = bank._replace(play=storage.read_routes(bank.play))
    game = pl.program_id(0)
    event = _event(events, lookup, simplified, game, pl.program_id(1))
    key, valid = _rows(bank.play, event)
    allowed = trusted[game] & event.usable

    def inspect(pending, first):
        """Check the entire observer's explanations before advancing responses."""
        # Keep actor evidence frozen, including any mistaken earlier pass.
        group, card, mask, certified = (field[game] for field in sources)
        source = group, card, mask, certified != 0
        explanation = _explain(bank, key, first, lookup, event, valid, source)
        alive, saved, withdrawn = _retain(
            bank, evidence, lookup, event, source, key, valid, explanation, allowed)

        # A real earlier answer can change only the first later Finesse.
        index = _stages(key)
        future = pending & (jnp.arange(4) > first[:, :, None])
        future &= bank.play.conditional[index] & (bank.play.stage_roles[index] == 3)
        answered = alive & bank.play.evidence_allowed[key] & bank.accepted[key[:3]]
        answered &= explanation.answered
        focus = bank.focus[key[:3]].astype(jnp.int32)
        # A later Finesse can only be narrowed by a trusted earlier answer.
        revisit = jnp.max((answered[:, :, None] & future).astype(jnp.int32)) != 0
        later = jax.lax.cond(
            revisit, lambda: _defer(bank, evidence, lookup, event, key, focus, answered, future),
            lambda: jnp.zeros_like(alive, jnp.uint32))
        flags = alive.astype(jnp.uint32) | (saved.astype(jnp.uint32) << jnp.uint32(1))
        flags |= withdrawn.astype(jnp.uint32) << jnp.uint32(2)
        return flags | (later << jnp.uint32(3))

    def unchanged():
        """Keep both original alternatives without withdrawal or deferral."""
        # A later public completion remains possible under this original vote.
        alive = bank.play.alive[key].astype(jnp.uint32)
        return alive | (bank.save.alive[key].astype(jnp.uint32) << jnp.uint32(1))

    def successful():
        """Avoid the observer proof pass unless a current role could match."""
        # An empty authority still preserves all original Play and Save flags.
        pending, first = _pending(bank.play, key)
        active = _candidate(bank, event, key, valid, first, False)
        return jax.lax.cond(active, lambda: inspect(pending, first), unchanged)

    def other():
        """Reuse the same original observer for any needed silent reply."""
        if forecast:
            return _pass_vote(bank, key, valid, event, lookup)
        return unchanged()

    votes = jax.lax.cond(allowed & event.successful, successful, other)
    _write(output, event, votes)


def _progress(bank, lookup, event, key, votes, trusted, complete, preview):
    """Advance only original lanes with a pending response in this block.

    Args:
        bank: Original stage and focus permissions.
        lookup: Frozen literal and membership facts.
        event: Actual public action.
        key: Original game, observer, group and lane coordinates.
        votes: Equal-priority alternatives from the whole observer.
        trusted: Frozen usable Follow verdict.
        complete: Frozen resolved permission for real refusals.
        preview: Previous survival and cursor answers for the proposed clue.

    Returns:
        Progress for every retained lane, including any corrected supplier.
    """
    # A zero deferral leaves every original attempt in place.
    play = bank.play
    stage = _stages(key)
    original = play.candidate_enabled[stage].astype(jnp.uint32)
    selected = (votes >> jnp.uint32(3)) & jnp.uint32(3)
    changed = votes >> jnp.uint32(5)
    later = (jnp.arange(4, dtype=jnp.uint32) == selected[:, :, None])
    membership = jnp.where(later & (changed[:, :, None] != 0), changed[:, :, None], original)
    alive = (votes & jnp.uint32(1)) != 0
    pending, first = _pending(play, key)
    refusal = complete & event.usable & (event.observer != event.actor)
    refusal &= bank.accepted[key[:3]] & play.evidence_allowed[key]
    # A proposed pass already covered every legal clue. Only a delayed
    # Finesse after a fulfilled prefix can add a new refusal on commitment.
    delayed = refusal & alive & (first > 0) & (first < 4)
    delayed &= play.stage_roles[(*key, jnp.minimum(first, 3))] == 3
    reuse = event.active & (event.card < 0) & ~_any(_any(delayed, 1), 0)
    reuse &= jnp.bool_(preview is not None)

    def respond():
        """Preserve every possible completion, including a lower fallback."""
        # The current stage is frozen before any response changes the route.
        focus = bank.focus[key[:3]].astype(jnp.int32)
        allowed = trusted & play.evidence_allowed[key]
        frozen = alive, focus, pending, first, _meaning(play, key)
        return _respond(play, key, membership, lookup, event, frozen, allowed, refusal)

    def unchanged():
        """Retain physical progress and reuse a permitted silence if available."""
        # An untrusted clue cannot justify an ordinary missed response.
        prior, start = alive, play.cursor[stage]
        if preview is not None:
            prior = jnp.where(reuse & trusted, preview[0][key], prior)
            start = jnp.where(reuse & trusted, preview[1][stage], start)
        return (prior, start.astype(jnp.int32), play.done[stage],
                play.fulfilled_by[stage].astype(jnp.int32))

    # Only an actual answer, a selected Prompt or Finesse candidate or a
    # silence on the current stage can change a live response field.
    role = play.stage_roles[stage]
    answers = event.successful & ((play.stage_identity_masks[stage] & _bit(event.identity)) != 0)
    selected = event.play & ((role == 2) | (role == 3))
    allowed = trusted & play.evidence_allowed[key]
    silence = (allowed | refusal)[:, :, None] & (role == 3)
    silence |= allowed[:, :, None] & play.conditional[stage]
    silence &= first[:, :, None] == jnp.arange(4)
    active = pending & alive[:, :, None] & (answers | selected | silence)
    enabled = event.active & ~reuse & (jnp.max(active.astype(jnp.int32)) != 0)
    alive, cursor, done, cards = jax.lax.cond(enabled, respond, unchanged)
    current = jnp.arange(4) == first[:, :, None]
    withdrawn = (votes & jnp.uint32(4)) != 0
    release = (withdrawn & alive)[:, :, None] & current & done & (cards == event.card)
    membership = jnp.where(release, jnp.uint32(hsm_types.SUPPLIER_WITHDRAWN), membership)
    return alive, cursor, done, cards, membership


def _commit(bank, lookup, events, simplified, decisions, votes, preview, *outputs):
    """Revisit only original lanes that can hold a response in this game.

    Args:
        bank: Original observer ledger with the live prefix length.
        lookup: Public hand, current identity and response information.
        events: Real selected actions for the parallel game batch.
        simplified: Decisions removed after earlier contradictions.
        decisions: Public response permission and retirement facts.
        votes: Already selected Play or Save explanations.
        preview: Predicted pass for the same observer when present.
        *outputs: Mutable original fields and optional progress.
    """
    # In a standard private bank every unused response byte is zero,
    # including the one-based answer encoded in an empty stage.
    game, observer = pl.program_id(1), pl.program_id(2)
    start = pl.program_id(0) * 32

    def retire():
        """Apply the ordinary response sequence to this populated block."""
        # Keep the full original branch at the edge of the live prefix.
        _retire((game, observer, start), bank, lookup, events, simplified, decisions,
                votes, preview, *outputs)

    def empty():
        """Fill an untouched suffix without consulting any clue premise."""
        # All original fields keep their public shape and unused sentinel.
        offsets = (start + jnp.arange(32))[:, None]
        dest = game, observer, offsets // 5, offsets % 5
        valid = offsets < votes.shape[2] * 5
        for output in outputs:
            stages = len(output.shape) == 5
            shape = (32, 1, 4) if stages else (32, 1)
            mask = valid[:, :, None] if stages else valid
            index = _stages(dest) if stages else dest
            pl.store(output, index, jnp.zeros(shape, output.dtype), mask=mask)

    if bank.play.stage_roles is None:
        jax.lax.cond(start < bank.count[game] * 5, retire, empty)
    else:
        retire()


def _scheduled(agenda, key):
    """Test for any possibly open response on the original frozen boundary."""
    # A conditional entry without a role can only overestimate the work.
    return ((agenda[key].astype(jnp.uint32) >> jnp.uint32(11)) & jnp.uint32(15)) != 0


def _public(bank, lookup, events, simplified, decisions, votes, preview, *fields):
    """Route each pending response to the worker at its address modulo 32."""
    # Five lanes times 40 clues fit in 256 positions. Pending alternatives
    # occupy separate bits in each worker's eight-bit work list. Conflicts
    # become a second parallel iteration, never an arbitrary capacity cut.
    game, observer = pl.program_id(0), pl.program_id(1)
    all_rows = jnp.arange(256)[:, None]
    limit = bank.play.alive.shape[2] * 5
    key = game, observer, jnp.minimum(all_rows // 5, limit // 5 - 1), all_rows % 5
    flags = votes[key].astype(jnp.uint32)
    used = ((all_rows // 32)*32 < bank.count[game]*5) & (all_rows < limit)
    waiting = _scheduled(bank.agenda, key) & ((flags & jnp.uint32(1)) != 0)
    active = waiting | (flags >= jnp.uint32(4)) | (events.card_id[game] < 0)
    delayed = ((flags & jnp.uint32(512)) != 0) & decisions[1][game]
    selected = jnp.where(events.is_play[game], active, delayed) & used
    # Give each lane a deterministic initial version. Only the temporary
    # version for a genuine answer will need replacement in the next pass.
    outputs, lists = fields[:-1], fields[-1]
    args = bank, lookup, events, simplified, decisions, votes, preview, *outputs
    initial = game, observer, all_rows, jnp.ones_like(used), ~used
    _retire(initial, *args, stable=True)
    bits = jnp.uint32(1) << (all_rows.reshape((256,)) // 32).astype(jnp.uint32)
    packed = jnp.where(selected.reshape((256,)), bits, jnp.uint32(0)).reshape((8, 32))
    queue = jnp.sum(packed, axis=0, dtype=jnp.uint32)

    lists[game, observer, jnp.arange(32)] = queue.astype(jnp.uint8)


def _replies(_, lists, inputs, *outputs):
    """Patch the aliased results in a small warp for actual responses only."""
    # The lists are disjoint by residue. A missing item cannot conflict with
    # a real update through a second masked write to the same physical slot.
    game, observer = pl.program_id(0), pl.program_id(1)
    queue = lists[game, observer, jnp.arange(32)].astype(jnp.uint32)
    args = *inputs, *outputs

    def ready(mask):
        """Stop only after all 32 work lists have been drained."""
        return jnp.max(mask.astype(jnp.int32)) != 0

    def visit(mask):
        """Take one disjoint row from every occupied list."""
        top = 31 - jax.lax.clz(jnp.maximum(mask.astype(jnp.int32), 1))
        offset = (jnp.arange(32) + top * 32)[:, None]
        occupied = mask[:, None] != 0
        _retire((game, observer, offset, occupied, None), *args)
        return mask & ~(jnp.uint32(1) << top.astype(jnp.uint32))

    jax.lax.while_loop(ready, visit, queue)


def _publication(outputs, *inputs):
    """Publish ordinary retirements and patch only genuine reply events."""
    # Only the temporary output is aliased. The pre-action bank stays
    # immutable for every permission and real supplier decision.
    grid = outputs[0].shape[:2]
    addresses = jax.ShapeDtypeStruct((*grid, 32), jnp.uint8)
    ordinary = pallas_backend.call(
        _public, out_shape=outputs + (addresses,), grid=grid, name="hsm_retired",
        compiler_params={"triton": {"num_warps": 4, "num_stages": 1}})
    prior = ordinary(*inputs)
    patches = pallas_backend.call(
        _replies, out_shape=outputs, grid=grid, name="hsm_pending_updates",
        input_output_aliases={i: i for i in range(len(outputs))},
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    return patches(prior[:-1], prior[-1], inputs)


def _updated(outputs, *inputs):
    """Choose one exact publication schedule for this history layout."""
    # The private format admits at most forty groups of five lanes.
    bank = inputs[0]
    if bank.agenda is not None and bank.play.alive.shape[2] <= 40 and bank.play.stage_roles is None:
        return _publication(outputs, *inputs)
    shape = bank.play.alive.shape
    run = pallas_backend.call(
        _commit, out_shape=outputs, grid=((shape[2] * 5 + 31) // 32,) + shape[:2],
        name="hsm_commit_response",
        compiler_params={"triton": {"num_warps": 2, "num_stages": 1}})
    return run(*inputs)


def _retire(position, bank, lookup, events, simplified, decisions, votes, preview, *outputs, stable=False):
    """Commit independent lane results without a second cross-group reduction.

    Args:
        position: Game, observer and physical lane or masked row addresses.
        stable: Whether the caller has certified no response is pending.
        bank: Original observer ledger.
        lookup: Frozen literal and readiness tables.
        events: Public moves for every physical game.
        simplified: Observer permissions before the response.
        decisions: Frozen trust, completion, departure and retirement flags.
        votes: Whole-observer authority for each original Play and Save.
        preview: Optional already-indexed survival and cursor fields.
        *outputs: Original mutable fields in physical observer order.
    """
    # Map consecutive original lanes onto one block of threads. Input padding
    # borrows a real address but has no vote or write in the resulting ledger.
    original = bank.play
    bank = bank._replace(play=storage.read_routes(original))
    game, observer, start, *masks = position
    event = _event(events, lookup, simplified, game, observer)
    trusted, complete, departed, dead = (field[game] for field in decisions[:4])
    offsets = start if masks else (start + jnp.arange(32))[:, None]
    groups = votes.shape[2]
    key = game, observer, jnp.minimum(offsets // 5, groups - 1), offsets % 5
    flags = votes[key].astype(jnp.uint32)
    saved = (flags & jnp.uint32(2)) != 0
    stage = _stages(key)
    direct = original.stage_roles is None and len(decisions) == 5
    if direct:
        prior = original.stage_identity_masks[stage]
        alive, cursor, words = _direct(
            bank, lookup, event, key, flags, trusted & event.usable, complete, preview, prior, stable)
    else:
        alive, cursor, done, cards, membership = _progress(
            bank, lookup, event, key, flags, trusted & event.usable, complete, preview)

    # A real departure can disprove a focus. Ordinary exhaustion ends only
    # the original duty and the prerequisite stages that depend on it.
    gone = departed & (bank.focus[key[:3]] == event.card)
    alive &= ~gone | (bank.play.identities[key] == event.identity)
    saved &= ~gone | (bank.save.identities[key] == event.identity)
    exhausted = (_meaning(bank.play, key) & dead) != 0
    retired = bank.play.retired[key] | gone | exhausted
    protected = bank.save.retired[key] | gone | ((_meaning(bank.save, key) & dead) != 0)
    if direct:
        # A zero label is empty. Shifting the public mask by one maps
        # identities zero through 24 directly to the one-based stage labels.
        rank = prior & jnp.uint32(31)
        spent = ((dead << jnp.uint32(1)) & (jnp.uint32(1) << rank)) != 0
        words |= (spent | exhausted[:, :, None]).astype(jnp.uint32) << jnp.uint32(23)
    else:
        ranks = bank.play.stage_identity_masks[stage]
        spent = (ranks != 0) & ((ranks & ~dead) == 0)
        finished = bank.play.stage_retired[stage] | spent | exhausted[:, :, None]
        if original.stage_roles is None:
            words = storage.progress(original.stage_identity_masks[stage], membership,
                                     done, finished, cards)
    if original.stage_roles is None:
        fields = alive, cursor, words, retired, saved, protected
        if len(outputs) > len(fields):
            # Compare progress in its producing warp. Later indexing never
            # needs a second read of all the old and new response operands.
            expected_alive, expected_cursor = preview
            changed = (alive != expected_alive[key]) | (retired != original.retired[key])
            changed |= (saved != bank.save.alive[key]) | (protected != bank.save.retired[key])
            stage_changed = (cursor != expected_cursor[stage]) | (
                words != original.stage_identity_masks[stage])
            fields += (changed | _any(stage_changed, 2),)
    else:
        fields = alive, cursor, done, cards, membership, retired, finished, saved, protected
    _store_reply(game, observer, offsets, groups, outputs, fields, stable, masks)


def _store_reply(game, observer, offsets, groups, outputs, fields, stable, masks):
    """Write each public response at the original disjoint lane address."""
    # Select live storage only after computing the final role and answer.
    dest = game, observer, offsets // 5, offsets % 5
    valid = offsets < groups * 5
    if masks:
        valid &= masks[0]
    for output, value in zip(outputs, fields, strict=True):
        if stable:
            empty = masks[1][:, :, None] if value.ndim == 3 else masks[1]
            value = jnp.where(empty, jnp.zeros_like(value), value)
        index = _stages(dest) if value.ndim == 3 else dest
        mask = valid[:, :, None] if value.ndim == 3 else valid
        pl.store(output, index, value.astype(output.dtype), mask=mask)


def _shape(reference):
    """Describe a mutable field in its original unexpanded record layout."""
    # The program drops every padded register before writing the physical row.
    return jax.ShapeDtypeStruct(reference.shape, reference.dtype)


def passed(state, lookup, events, capture):
    """Advance a prospective clue across all current observer histories.

    Args:
        state: Exact retained history and observer permissions.
        lookup: Stable-card membership, readiness and public playable words.
        events: Proposed clue actions with no card reveal.
        capture: Return readiness blockers for boundary prediction.

    Returns:
        The projected observer bank and optional original response guards.
    """
    # Only survival and the first response position can change in a pass.
    bank = state.clues
    play = bank.play_routes
    outputs = _shape(play.alive), _shape(play.cursor)
    if capture:
        outputs += (jax.ShapeDtypeStruct(play.alive.shape, jnp.uint8),)
    grid = ((play.alive.shape[2] * 5 + 31) // 32,) + play.alive.shape[:2]
    run = pallas_backend.call(
        _pass, out_shape=outputs, grid=grid, name="hsm_pass_response",
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    alive, cursor, *guards = run(
        play, bank.focus_card_ids, lookup, events, state.ready.simplified)
    play = play.replace(alive=alive, cursor=cursor)
    updated = state.replace(clues=bank.replace(play_routes=play))
    return (updated, guards[0]) if capture else updated


def _bank(state):
    """Select just the immutable ledger fields used by response rules."""
    history = state.clues
    play = history.play_routes
    save = history.save_routes
    bank = _Ledger(play, save, history.focus_card_ids, history.accepted,
                   history.touched_card_ids, history.touch_masks, history.touch_strength,
                   history.touch_belief_masks, history.count)
    return bank


def attribute(state, tables, lookup, events, trusted, *, forecast=False):
    """Resolve trusted plays and record possible passes before any clue verdict."""
    # The actor produces just one four-field certificate before every observer
    # independently resolves its retained alternatives for this public move.
    bank = _bank(state)
    play = bank.play
    visible, readers, inactive, _, capacity = tables
    ready = state.ready
    evidence = _Evidence(inactive, ready.grounded_masks, ready.support_masks, ready.duplicated_masks,
                         ready.receiver, state.hand_card_ids, capacity, visible, readers)
    shared = bank, evidence, lookup, events, state.ready.simplified
    shape = jax.ShapeDtypeStruct
    batch = events.actor.shape
    integer = shape(batch, jnp.int32)
    source = pallas_backend.call(
        _actor, out_shape=(integer, integer, shape(batch, jnp.uint32), integer),
        grid=batch, name="hsm_actor_response",
        compiler_params={"triton": {"num_warps": 4, "num_stages": 1}})(*shared)
    kernel = _with_pass if forecast else _attribution
    return pallas_backend.call(
        kernel, out_shape=shape(play.alive.shape, jnp.uint16),
        grid=play.alive.shape[:2], name="hsm_attribution",
        compiler_params={"triton": {"num_warps": 4, "num_stages": 1}})(
            *shared, trusted, source)


def advance(state, tables, lookup, events, trusted, complete, departed, dead, *, track=False):
    """Resolve each actor certificate and commit all observer changes together.

    Args:
        state: Original immutable convention tracking state.
        tables: Frozen counts and physical evidence supplied to each observer.
        lookup: Original literal, owner and readiness tables.
        events: Selected public actions.
        trusted: Frozen original Follow decisions.
        complete: Operationally resolved actual actions.
        departed: Whether an original card left the current hand.
        dead: Public identities permanently unusable after this action.
        track: Optional predicted survival and cursor fields of the indexed preview.

    Returns:
        Updated tracker and optional changed-lane flags for the compact index.
    """
    bank = _bank(state)
    history = state.clues
    play, save = bank.play, bank.save
    batch = events.actor.shape
    votes = tables[5] if len(tables) == 7 else attribute(state, tables, lookup, events, trusted)
    bank = bank._replace(agenda=tables[6] if len(tables) == 7 else None)
    fields = (play.alive, play.cursor, play.done, play.fulfilled_by, play.candidate_enabled,
              play.retired, play.stage_retired, save.alive, save.retired)
    if play.stage_roles is None:
        fields = (play.alive, play.cursor, play.stage_identity_masks,
                  play.retired, save.alive, save.retired)
    outputs = tuple(_shape(field) for field in fields)
    if track:
        outputs += (_shape(play.alive),)
    decisions = (trusted, jnp.broadcast_to(complete, batch), departed, dead)
    if len(tables) == 7:
        decisions += (None,)
    result = _updated(
        outputs, bank, lookup, events, state.ready.simplified, decisions, votes, track or None)
    if play.stage_roles is None:
        alive, cursor, words, retired, saved, protected = result[:6]
        play = play.replace(alive=alive, cursor=cursor, stage_identity_masks=words,
                            retired=retired)
    else:
        alive, cursor, done, cards, enabled, retired, finished, saved, protected = result
        play = play.replace(alive=alive, cursor=cursor, done=done, fulfilled_by=cards,
                            candidate_enabled=enabled, retired=retired, stage_retired=finished)
    save = save.replace(alive=saved, retired=protected)
    updated = state.replace(clues=history.replace(play_routes=play, save_routes=save))
    return (updated, result[-1]) if track else updated
