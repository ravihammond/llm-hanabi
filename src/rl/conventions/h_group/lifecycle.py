# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Advance original response windows without discarding their identity evidence."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority, card_rules, hsm_types, literal, provenance, record_geometry
from . import anchor_slots, response_jobs, response_width, workers


class ResponseEvent(NamedTuple):
    """Keep one real or prospective response separate from physical authority."""

    actor: jax.Array
    card_id: jax.Array
    identity: jax.Array
    successful: jax.Array
    is_play: jax.Array
    active: jax.Array


class ResponseLookup(NamedTuple):
    """Read original stable cards without comparing every candidate to a hand."""

    owners: jax.Array
    slots: jax.Array
    literal: jax.Array
    ready: jax.Array
    priority: jax.Array
    playable: jax.Array


class FirstCandidate(NamedTuple):
    """Name the first surviving original position of every response stage."""

    position: jax.Array
    card: jax.Array
    owner: jax.Array
    slot: jax.Array
    ready: jax.Array
    count: jax.Array


class ResponseProgress(NamedTuple):
    """Return only the original route fields changed by a response."""

    alive: jax.Array
    cursor: jax.Array
    done: jax.Array
    fulfilled_by: jax.Array
    candidate_enabled: jax.Array


class ResponseExplanations(NamedTuple):
    """Share frozen response support and its original stage membership."""

    support: jax.Array
    demonstrated: jax.Array
    concrete: jax.Array
    current: jax.Array
    originals: jax.Array
    candidate_ids: jax.Array


class ResponseSource(NamedTuple):
    """Name a demonstrated original response without exporting hidden faces."""

    group: jax.Array
    focus: jax.Array
    required: jax.Array
    enabled: jax.Array


def _response_lookup(state, before, actors):
    """Index current membership and frozen readiness by stable card ID.

    Args:
        state: Original cards, literal ledger and already prepared facts.
        before: Original authority supplying only public stack information.
        actors: Acting seats [B].

    Returns:
        Compact lookup arrays; absent original cards have owner and slot -1.
    """
    # Invert the physical slot map once. Padding scatters outside the ledger,
    # so an empty slot cannot overwrite another original card's membership.
    batch, players, hand = state.hand_card_ids.shape
    cards = state.hand_card_ids.reshape((batch, -1))
    indices = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    games = jnp.arange(batch)[:, None]
    # Seats and hand slots range from -1 through 4. Signed bytes preserve the
    # absent-card sentinel while keeping repeated prospective reads compact.
    owners = jnp.full((batch, hsm_types.MAX_CARDS), -1, jnp.int8)
    slots = jnp.full_like(owners, -1)
    owners = owners.at[games, indices].set(
        jnp.repeat(jnp.arange(players, dtype=jnp.int8), hand), mode="drop")
    slots = slots.at[games, indices].set(
        jnp.tile(jnp.arange(hand, dtype=jnp.int8), players), mode="drop")

    # Each observer keeps their own readiness judgement about every owner.
    ready = state.ready.ready_masks[..., 2]
    priority = jnp.max(jnp.where(ready != 0, jnp.arange(hand), -1), axis=-1)
    priority = priority[jnp.arange(batch)[:, None], jnp.arange(players), actors[:, None]]
    stored = jnp.zeros((batch, players, hsm_types.MAX_CARDS), jnp.uint32)
    stored = stored.at[games[:, :, None], jnp.arange(players)[None, :, None],
                        indices[:, None, :]].set(ready.reshape((batch, players, -1)), mode="drop")

    # A departed original cannot answer again. Clear its local membership
    # once here so every window needs only the literal lookup to check it.
    literals = jnp.where(owners >= 0, state.literal_masks, jnp.uint32(0))
    return ResponseLookup(owners, slots, literals, stored, priority,
                          card_rules.playable_mask(before))


def _original_candidates(routes, lookup):
    """Read enabled original candidates using only current literal evidence.

    Args:
        routes: One observer's original group and lane arrays.
        lookup: Stable-card membership and frozen observer readiness.

    Returns:
        Compatible original membership after public removals and literal clues.
    """
    # A passed opportunity does not remove a still-compatible original supplier.
    ids = routes.candidate_ids
    safe = jnp.maximum(ids, 0)
    positions = jnp.arange(hsm_types.MAX_CANDIDATES)
    enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
    original = (ids >= 0) & enabled
    original &= (lookup.literal[safe] & routes.stage_identity_masks[..., None]) != 0
    return original


def _remaining_candidates(routes, lookup):
    """Read original candidates whose response opportunities remain.

    Args:
        routes: One observer's original group and lane arrays.
        lookup: Stable-card membership and frozen observer readiness.

    Returns:
        Compatible original membership filtered by the response cursor.
    """
    # Duties retain their order even when passed originals still support meaning.
    return record_geometry.response_membership(
        _original_candidates(routes, lookup), routes.cursor)


def _passed_finesse(routes, originals, remaining, event, focus):
    """Recognize a passed original while its lower focus fallback stays enabled.

    Args:
        routes: Original alternatives and their conditional response windows.
        originals: Enabled, present and literally compatible original membership.
        remaining: The same membership filtered by the response cursor.
        event: Actual public response under consideration.
        focus: Original focus IDs for the observer's clue groups.

    Returns:
        Fallback Finesse stages containing the answering passed original.
    """
    # Only the old physical card can answer; its replacement inherits no window.
    passed = originals & ~remaining & (routes.candidate_ids == event.card_id)
    retry = record_geometry.has_enabled_focus_fallback(
        routes.candidate_ids, routes.candidate_enabled, routes.stage_roles,
        routes.conditional, focus[:, None, None])
    return retry & jnp.any(passed, -1)


def _first_candidates(routes, lookup, remaining=None):
    """Read the first candidate in each ordered original response window.

    Args:
        routes: One observer's original group and lane arrays.
        lookup: Stable-card membership and frozen observer readiness.
        remaining: Already prepared original membership, or None to read it.

    Returns:
        The first compatible original candidate and remaining count per stage.
    """
    # Keep the original response order after absent or incompatible cards leave.
    ids = routes.candidate_ids
    if remaining is None:
        remaining = _remaining_candidates(routes, lookup)
    # The window has one membership bit per slot, including repeated cards.
    # Extract the first position and count from the same small reduction.
    bits = jnp.uint32(1) << jnp.arange(ids.shape[-1], dtype=jnp.uint32)
    members = provenance.union(jnp.where(remaining, bits, 0), -1)
    lowest = (members & -members) | jnp.uint32(1)
    first = (jnp.uint32(31) - jax.lax.clz(lowest)).astype(jnp.int32)
    count = jax.lax.population_count(members).astype(jnp.int32)
    card = jnp.take_along_axis(
        ids, first[..., None], -1, mode="promise_in_bounds")[..., 0]
    safe_card = jnp.maximum(card, 0)

    return FirstCandidate(first, card, lookup.owners[safe_card],
                           lookup.slots[safe_card], lookup.ready[safe_card],
                           count)


def _missed_finesse(routes, first, current, lookup, event):
    """Refute a tentative current duty only when no established duty defers it.

    Args:
        routes: Original response kinds, windows and required identities.
        first: First remaining original candidates for these stages.
        current: Stage flags frozen before this event changes any completion.
        lookup: Original readiness and public playable identities.
        event: Actual or prospective public response.

    Returns:
        Boolean refutation flags per original stage.
    """
    # Tentative meanings learn only from an otherwise permitted pass. A newer
    # required Finesse can explain why its owner passed this earlier card.
    tentative = (routes.stage_roles == 3) & ~routes.conditional & current
    playable = (routes.stage_identity_masks & ~lookup.playable) == 0
    owns = (first.owner == event.actor) & (first.card != event.card_id)
    deferred = lookup.priority > first.slot

    return tentative & playable & owns & (first.ready == 0) & ~deferred


def _missed_delayed_finesse(routes, focus, first, current, lookup, event):
    """Withdraw a required delayed interpretation after its real opportunity.

    Args:
        routes: Original response stages and their recorded completion.
        focus: Original focus IDs for these groups.
        first: First surviving original candidate in every stage.
        current: Pending stage selected before this event changes completion.
        lookup: Frozen original membership, readiness and public playability.
        event: Actual public event whose original verdict remains unchanged.

    Returns:
        Per-stage refusal flags, before actual-event and evidence gates.
    """
    # Every earlier prerequisite must have received its own recorded ordinary
    # answer. Public retirement or another copy cannot manufacture that history.
    ordinary = (routes.stage_roles == 1) & ~routes.conditional
    ordinary &= record_geometry.answered(routes)
    blocked = (routes.stage_roles != 0) & ~ordinary
    # Four stages fit twice in one word. Bits strictly below this stage
    # answer both prefix questions without accumulating counts.
    stages = jnp.uint32(1) << jnp.arange(hsm_types.MAX_STAGES, dtype=jnp.uint32)
    offset = jnp.uint32(hsm_types.MAX_STAGES)
    flags = jnp.where(ordinary, stages, jnp.where(blocked, stages << offset, 0))
    history = provenance.union(flags, -1)[..., None]
    earlier = stages - jnp.uint32(1)
    delayed = ((history & earlier) != 0) & ((history & (earlier << offset)) == 0)

    # The lower focus's conditional fallback is still an ordinary alternative.
    # Only a genuine higher interpretation loses its prerequisite response.
    required = routes.stage_identity_masks
    delayed &= (required & routes.identity_masks[..., None]) == 0
    ready = (required != 0) & ((required & ~first.ready) == 0)
    ready &= (required & ~lookup.playable) == 0
    present = (focus >= 0) & (lookup.owners[jnp.maximum(focus, 0)] >= 0)
    owns = (first.owner == event.actor) & (first.card != focus[:, None, None])
    owns &= first.card != event.card_id
    deferred = lookup.priority > first.slot
    return (delayed & current & (routes.stage_roles == 3) & ready & owns
            & present[:, None, None] & ~deferred)


def _pending_stage(routes):
    """Freeze each lane's current response before observing the action.

    Args:
        routes: An observer's original Play alternatives and stage progress.

    Returns:
        Pending stages, the first position or zero, and its membership flag.
    """
    # Taking the least pending index preserves gaps between retired stages.
    # Exhausted lanes read position zero but have no current membership.
    pending = response_width.pending(routes)
    count = pending.shape[-1]
    positions = jnp.arange(count)
    first = jnp.min(jnp.where(pending, positions, count), -1)
    current = positions == first[..., None]
    return pending, jnp.where(first == count, 0, first), current


def _current_window(routes, first):
    """Restrict a current-response question to its one original window.

    Args:
        routes: Original Play alternatives before answering the clue.
        first: The first pending stage or zero for each original alternative.

    Returns:
        Original Play records restricted to the requested stage on GPU.
    """
    # The CPU retains the wider reference views. Callers keep the original
    # current-stage flags to restore the right position after a compact read.
    if not workers.parallel_tiles():
        return routes

    def read(field):
        """Read the selected stage while keeping its singleton stage axis."""
        # Keeping the axis lets the same response rules handle both widths.
        return jnp.take_along_axis(
            field, first[..., None], -1, mode="promise_in_bounds")

    # For a private training record, select its two stage words before reading
    # response fields. Only one original window can explain the current move.
    if hasattr(routes, "stages"):
        return routes._replace(stages=read(routes.stages), originals=read(routes.originals))
    ids = jnp.take_along_axis(
        routes.candidate_ids, first[..., None, None], -2, mode="promise_in_bounds")
    return routes.replace(
        stage_identity_masks=read(routes.stage_identity_masks),
        stage_roles=read(routes.stage_roles), candidate_ids=ids,
        candidate_enabled=read(routes.candidate_enabled), cursor=read(routes.cursor),
        conditional=read(routes.conditional), done=read(routes.done),
        stage_retired=read(routes.stage_retired), fulfilled_by=read(routes.fulfilled_by))


def _clue_progress(routes, focus, lookup, event, usable, *, capture=False):
    """Advance only the window a prospective clue can actually pass.

    Args:
        routes: Original Play alternatives before answering the clue.
        focus: Stable original focus IDs for this observer's clue groups.
        lookup: Current card membership and frozen observer readiness.
        event: Prospective clue with no public play or revealed identity.
        usable: Whether this observer and actor retain convention evidence.
        capture: Include the hand positions that would block this pass.

    Returns:
        Original lane survival, response cursors and optional blocking slots.
    """
    # A clue cannot complete a later rank or reveal a played card. The only
    # possible changes are a missed current Finesse and a conditional pass.
    _, first, current = _pending_stage(routes)
    selected = _current_window(routes, first)
    progress = _advance_routes(selected, focus, lookup, event, usable, None, capture=capture)
    if capture:
        progress, blockers = progress
    cursor = jnp.where(current, progress.cursor, routes.cursor)
    return (progress.alive, cursor, blockers) if capture else (progress.alive, cursor)


def _advance_routes(routes, focus, lookup, event, allow_nonresponse, allow_refusal,
                    *, capture=False):
    """Advance all independent original lanes from the same frozen response.

    Args:
        routes: One observer's group and lane records.
        focus: Original focus IDs for those groups.
        lookup: Original stable-card and permission facts.
        event: Public response, with no identity for a prospective clue pass.
        allow_nonresponse: Trusted actual action or assumed prospective clue.
        allow_refusal: Actual refusal flags per group, or None for a clue preview.
        capture: Save readiness gates for a prospective pass before preparation.

    Returns:
        Original response progress and, when requested, its blocking slots.
    """
    # Freeze the original current stage; answering one rank cannot create a
    # second response opportunity during the same selected action.
    pending, _, current = _pending_stage(routes)
    originals = _original_candidates(routes, lookup)
    remaining = record_geometry.response_membership(originals, routes.cursor)
    first = _first_candidates(routes, lookup, remaining)
    active = pending & routes.alive[..., None] & (first.count > 0) & event.active
    # Only an established prescription can interpret silence as a refusal.
    # Public reveals still refine every route, including receiver hypotheses.
    response_allowed = allow_nonresponse & routes.evidence_allowed[..., None]
    missed = active & response_allowed & _missed_finesse(
        routes, first, current, lookup, event)
    active &= ~missed

    # A prospective clue reveals no card and supplies no real refusal. It can
    # still miss a tentative Finesse or pass a conditional reply below.
    if allow_refusal is None:
        matches = selected = jnp.zeros_like(active)
    else:
        # A later matching original still completes its public prerequisite,
        # even when literal clues have excluded every card beyond the cursor.
        identity = jnp.uint32(1) << jnp.maximum(event.identity, 0).astype(jnp.uint32)
        completion = pending & routes.alive[..., None] & event.active
        completion &= _passed_finesse(routes, originals, remaining, event, focus)
        matches = (active | completion) & event.successful
        matches &= (routes.stage_identity_masks & identity) != 0

        # A skipped reply can withdraw a delayed interpretation. Successful
        # public completion wins, and the original verdict stays frozen.
        refused = _missed_delayed_finesse(routes, focus, first, current, lookup, event)
        refused &= allow_refusal[:, None, None] & routes.evidence_allowed[..., None]
        refused &= active & ~matches
        missed |= refused
        active &= ~refused
        selected = active & ~matches & event.is_play & (first.card == event.card_id)

    # A matching public copy fulfills a stage even outside its original window.
    # The answering ID later distinguishes discharge from identity-only evidence.
    prompt = selected & (routes.stage_roles == 2)
    finesse = selected & (routes.stage_roles == 3)
    prefix = prompt & event.successful & (first.count > 1)
    passing = active & response_allowed & ~matches & ~prompt & ~finesse
    passing &= routes.conditional & current
    passing &= (first.card != focus[:, None, None]) & (first.owner == event.actor) & (first.ready == 0)
    cursor = jnp.where(prefix | passing, first.position + 1, routes.cursor).astype(jnp.uint8)
    length = jnp.max(jnp.where(routes.candidate_ids >= 0, jnp.arange(5) + 1, 0), axis=-1)
    refuted = missed | (prompt & ~prefix) | finesse | (passing & (cursor == length))
    # Public completion alone does not disprove the original identity relation.
    # The caller separately applies any demonstrated conflicting response.
    progress = ResponseProgress(routes.alive & ~jnp.any(refuted, axis=-1),
                             cursor, routes.done | matches,
                             jnp.where(matches, event.card_id, routes.fulfilled_by)
                             .astype(routes.fulfilled_by.dtype),
                             routes.candidate_enabled)
    if not capture:
        return progress

    # A conditional pass checks only its own slot. A tentative Finesse also
    # waits for every later slot, exactly the suffix represented by -bit.
    bit = jnp.uint8(1) << jnp.maximum(first.slot, 0).astype(jnp.uint8)
    guards = jnp.where(missed, -bit, jnp.where(passing, bit, 0))
    return progress, provenance.union(guards, -1)


def _possible_count_exhaustion(state, before, game, observer, actor, blockers):
    """Check whether unseen outer cards could remove unsafe actor alternatives.

    Args:
        state: Frozen literal possibilities and occupied original cards.
        before: Pre-response authority, masked before counting visible copies.
        game: Game index of this response.
        observer: Observer whose hand the actor can see.
        actor: Player whose possible ordinary explanation is being considered.
        blockers: Independently supported but nonplayable identity word.

    Returns:
        A conservative possibility used only to withhold response learning.
    """
    # The actor sees the observer's hand, but this observer cannot read its
    # actual faces. Keep both hands concealed while counting remaining copies.
    seats = jnp.arange(state.hand_card_ids.shape[1])
    hidden = (seats == observer) | (seats == actor)
    current = jax.tree.map(lambda value: value[game][None], before)
    capacity = literal.remaining_copies(current, hidden[None, None])[0, 0]
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    needed = jnp.where((blockers & bits) != 0, capacity, 0)

    # Pair-scoped Grounded keeps the actor's hand hidden too. Each unsafe
    # identity needs all its remaining copies outside the actor's hand.
    domains = state.ready.grounded_masks[game, actor, observer]
    occupied = state.hand_card_ids[game, observer] >= 0
    candidates = occupied[:, None] & ((domains[:, None] & bits) != 0)
    coverable = jnp.all(needed <= jnp.sum(candidates, axis=0))
    fits = jnp.sum(needed) <= jnp.sum(occupied)

    # These marginal bounds may overestimate joint compatibility. That is safe
    # only as a veto on attribution: they never establish an action permission,
    # identity or supplier, and require no additional matching calculation.
    return (observer != actor) & coverable & fits


def _independent_play(state, before, game, observer, lookup, event, dead):
    """Keep possible ordinary explanations separate from the explained response.

    Args:
        state: Original prepared facts, touch restrictions and receiver beliefs.
        before: Public piles and permitted visible hands before the response.
        game: Game index of this response job.
        observer: Original observer whose explanation is being evaluated.
        lookup: Current card slots and public playable identity word.
        event: Public selected play; inactive events have no revealed card.
        dead: Original publicly dead identities.

    Returns:
        Whether ordinary evidence prevents attributing the play to a response.
    """
    # Full semantic support can contain the very Finesse being explained. Start
    # instead with Grounded, then meet only retained factual touch restrictions.
    slot = jnp.maximum(lookup.slots[jnp.maximum(event.card_id, 0)], 0)
    domain = state.ready.grounded_masks[game, observer, event.actor, slot]
    bank = state.clues
    masks = bank.touch_masks[game, observer]
    original = bank.accepted[game, observer, :, None]
    original &= bank.touched_card_ids[game] == event.card_id
    original &= event.card_id >= 0

    # Optional touches rejected during preparation remain in the original
    # records. They cannot erase an independently retained play explanation.
    retained = state.ready.support_masks[game, observer, event.actor, slot]
    touched = original & ((masks & retained) != 0)
    excluded = provenance.union(jnp.where(touched, ~masks, jnp.uint32(0)), (0, 1))
    domain &= ~excluded
    factual_positive = touched & (bank.touch_strength[game, observer] != 0)
    positive = provenance.union(jnp.where(factual_positive, masks, 0), (0, 1))

    # Beliefs justify an ordinary play without restricting physical identity.
    # Retain their original alternatives, rather than borrowing a narrowing
    # from the very Prompt or Finesse whose necessity is being considered.
    beliefs = bank.touch_belief_masks[game, observer]
    positive |= provenance.union(jnp.where(original, beliefs, 0), (0, 1))

    # A rejected clue can independently explain this play. Its current focus
    # stays separate from older broad touches; neither supplier roles nor
    # response-narrowed support may make that explanation look certain.
    receiver_focus = jnp.uint32(0)
    if state.ready.receiver is not None:
        receiver = state.ready.receiver
        position = game, observer, event.actor, slot
        positive |= receiver.side_beliefs[position]
        receiver_focus = receiver.focus_domains[position]
        receiver_focus &= provenance.union(receiver.focus_roles[position], 0)
        receiver_focus &= domain & ~dead

    # Duplicate alternatives can be ignored only after independent positivity
    # exists; identity knowledge by itself never manufactures that permission.
    known = (domain != 0) & ((domain & ~lookup.playable) == 0)
    known |= (receiver_focus != 0) & ((receiver_focus & ~lookup.playable) == 0)
    duplicated = state.ready.duplicated_masks[game, observer, event.actor, slot]
    useful = domain & positive & ~(dead | duplicated)
    blockers = useful & ~lookup.playable
    uncertain_counts = _possible_count_exhaustion(
        state, before, game, observer, event.actor, blockers)

    # A positive card may already be safely playable to its owner even when
    # this observer cannot see the cards that exclude its unsafe alternatives.
    return known | (((useful & lookup.playable) != 0)
                    & ((blockers == 0) | uncertain_counts))


def _explaining_lanes(routes, lookup, event, focus=None, source=None):
    """Recognize original current prescriptions before any stage is advanced.

    Args:
        routes: Original observer-specific alternatives and response geometry.
        lookup: Frozen literal compatibility and Finesse readiness.
        event: Actual successful response under consideration.
        focus: Original focus IDs when reading another observer's response.
        source: Existing actor certificate, or None for strict actor attribution.

    Returns:
        Prescription support, demonstrated duties and shared original geometry.
    """
    # A future stage cannot explain an early answer. An original conditional
    # window can explain its actual matching response without changing provenance.
    _, index, current = _pending_stage(routes)
    routes = _current_window(routes, index)
    responding = current.any(-1, keepdims=True) if workers.parallel_tiles() else current
    originals = _original_candidates(routes, lookup)
    remaining = record_geometry.response_membership(originals, routes.cursor)
    first = _first_candidates(routes, lookup, remaining)
    late = jnp.zeros_like(responding)
    if source is not None:
        # The actor certifies their own current duty. Another observer may have
        # passed this same original while retaining a lower focus interpretation.
        group = (jnp.arange(focus.shape[0]) == source.group) & (focus == source.focus)
        late = _passed_finesse(routes, originals, remaining, event, focus)
        late &= (source.enabled & group)[:, None, None]
        late &= routes.stage_identity_masks == source.required
    identity = jnp.left_shift(jnp.uint32(1), jnp.maximum(event.identity, 0).astype(jnp.uint32))
    supports = responding & routes.alive[..., None] & ((first.count > 0) | late)
    # Established Plays retain alternative originals, not a first-card duty.
    # Either can explain the reply; ordered Prompts and Finesses still cannot.
    member = jnp.any(remaining & (routes.candidate_ids == event.card_id), axis=-1)
    responds = jnp.where(routes.stage_roles == 1, member, first.card == event.card_id)
    responds |= late
    supports &= responds & ((routes.stage_identity_masks & identity) != 0)
    named = (routes.stage_roles == 2) | (routes.stage_roles == 3)
    # A hypothetical route remains a competing explanation without proving
    # that the player answered a Prompt or Finesse established by this clue.
    demonstrated = supports & named & routes.evidence_allowed[..., None]
    concrete = demonstrated & ~routes.conditional

    return ResponseExplanations(jnp.any(supports, -1), jnp.any(demonstrated, -1),
                                jnp.any(concrete, -1), current, remaining,
                                routes.candidate_ids)


def _finesse_source(routes, accepted, focus, lookup, event):
    """Identify one original clue behind the actor's demonstrated blind reply.

    Args:
        routes: Acting player's frozen original Play alternatives.
        accepted: Accepted original clue groups in that same scope.
        focus: Original focus stable IDs for these groups.
        lookup: Frozen membership, literal information and response readiness.
        event: Actual public response before any original stage advances.

    Returns:
        One original group, focus ID and unanimous required identity word.
    """
    # Count ordinary dependencies too: an older Play can explain the same move
    # without confirming the newer Finesse. Several lanes of one clue are fine.
    explanations = _explaining_lanes(routes, lookup, event)
    groups = accepted & jnp.any(explanations.support, -1)
    stages = explanations.current & (routes.stage_roles == 3)
    stages &= (accepted[:, None] & explanations.demonstrated)[..., None]
    group = jnp.argmax(jnp.any(stages, axis=(-1, -2)))
    required = provenance.union(jnp.where(stages, routes.stage_identity_masks, 0),
                                axis=(0, 1, 2))

    # Export no focus identity: the observer keeps every admitted focus reading.
    # Different required words cannot become one certificate through overlap.
    unanimous = jnp.all(~stages | (routes.stage_identity_masks == required))
    original_focus = focus[group]
    present = (original_focus >= 0) & (lookup.owners[jnp.maximum(original_focus, 0)] >= 0)
    enabled = event.active & event.is_play & event.successful & present
    enabled &= original_focus != event.card_id
    enabled &= (jnp.sum(groups) == 1) & jnp.any(stages) & unanimous
    return ResponseSource(group, original_focus, required, enabled)


def _observer_facts(lookup, game, seat):
    """Select public membership and one observer's private response permissions."""
    # Only readiness and priority depend on whose explanation is being tested.
    return ResponseLookup(
        lookup.owners[game], lookup.slots[game], lookup.literal[game],
        lookup.ready[game, seat], lookup.priority[game, seat], lookup.playable[game])


def _ordinary_plays(state, before, lookup, event):
    """Check ordinary explanations against all touches before filtering duties.

    Args:
        state: Unabridged original tracker, including rejected clues.
        before: Authority immediately before the selected response.
        lookup: Public positions and each observer's response facts.
        event: Publicly selected plays in this batch.

    Returns:
        One permission per observer, shared with their own actor certificate.
    """
    # A clue with no remaining stages can still explain an ordinary play.
    # Test that evidence once, before selecting the smaller response bank.
    dead = card_rules.dead_mask(before)
    shape = state.hand_card_ids.shape[:2]
    games, seats = jnp.indices(shape)

    def ordinary(game, seat):
        """Test this observer's evidence without borrowing another hand."""
        # The actor reads the same ordinary explanation as their own observer.
        facts = _observer_facts(lookup, game, seat)
        selected = jax.tree.map(lambda value: value[game], event)
        return _independent_play(state, before, game, seat, facts, selected, dead[game])

    return workers.map_jobs(ordinary, games.reshape(-1), seats.reshape(-1)).reshape(shape)


def _response_sources(state, lookup, event, ordinary):
    """Prepare the actor's small response certificate once for every game.

    Args:
        state: Frozen original clue records and current card membership.
        lookup: Shared public lookups with observer-specific response readiness.
        event: Batched public responses before original records advance.
        ordinary: Independently justified plays from the full clue bank.

    Returns:
        Batched certificates shared by the existing observer response jobs.
    """
    # Each game supplies only its actor bank. This fixed reduction adds neither
    # observer jobs nor a comparison between independent clue groups.
    def source(game):
        """Read one actor's unchanged originals for the public response.

        Args:
            game: Original game index in this response batch.

        Returns:
            The original response certificate without hidden identity domains.
        """
        # Keep identity domains inside the original inference machinery; only
        # the named response and its public identity leave this small frame.
        actor = event.actor[game]
        routes = jax.tree.map(lambda value: value[game, actor], state.clues.play_routes)
        facts = _observer_facts(lookup, game, actor)
        selected = jax.tree.map(lambda value: value[game], event)
        certificate = _finesse_source(routes, state.clues.accepted[game, actor],
            state.clues.focus_card_ids[game, actor], facts, selected)
        # Private ordinary knowledge can explain the play even when another
        # observer cannot see that reason. It withholds attribution, never faces.
        return certificate._replace(enabled=certificate.enabled & ~ordinary[game, actor])

    # Large training batches reuse the existing bounded workspace; only the
    # four scalar certificate fields accumulate across these source tiles.
    return workers.map_jobs(source, jnp.arange(state.hand_card_ids.shape[0]))


def _withdrawn_prompts(routes, accepted, focus, lookup, event, source,
                       explanations, observer):
    """Release only the observer's mistaken stage of one explained response.

    Args:
        routes: Observer's original alternatives before response learning.
        accepted: Accepted original clue groups in this observer's scope.
        focus: Original focus stable IDs in the same group order.
        lookup: Frozen original membership and public literal evidence.
        event: Actual successful response with its public identity.
        source: Actor's original response certificate without hidden faces.
        explanations: Already prepared local support and original membership.
        observer: Observer whose own Prompt assumption may be corrected.

    Returns:
        Matching original Prompt stages, before the frozen trust gate applies.
    """
    # Another clue may have the same hidden-Prompt disagreement. Count its
    # matching current prerequisite even when the played card is not a member.
    originals = explanations.originals
    current = explanations.current & routes.alive[..., None]
    matching = current & jnp.any(originals, -1)
    identity = jnp.uint32(1) << jnp.maximum(event.identity, 0).astype(jnp.uint32)
    matching &= (routes.stage_identity_masks & identity) != 0
    alternatives = accepted & (jnp.any(explanations.support, -1)
                               | jnp.any(matching, axis=(-1, -2)))
    unique = (jnp.sum(alternatives) == 1) & alternatives[source.group]

    # The certificate changes only this observer's own supplier assumption.
    # Focus identities and independent stages remain in their original records.
    ids = explanations.candidate_ids
    owners = lookup.owners[jnp.maximum(ids, 0)]
    owned = jnp.any(originals, -1) & jnp.all(~originals | (owners == observer), -1)
    outside = ~jnp.any(originals & (ids == event.card_id), -1)
    group = (jnp.arange(focus.shape[0]) == source.group) & (focus == source.focus)
    present = (focus >= 0) & (lookup.owners[jnp.maximum(focus, 0)] >= 0)
    enabled = source.enabled & unique & (observer != event.actor)
    stage = current & (routes.stage_roles == 2) & owned & outside
    stage &= routes.stage_identity_masks == source.required
    return stage & (enabled & group & accepted & present)[:, None, None]


def _matching_records(routes, labels, identities):
    """Keep whole original prescriptions matching a permitted focus identity.

    Args:
        routes: Original Play or Save alternatives for every local group.
        labels: Original equivalence labels within this one meaning family.
        identities: Permitted visible focus identity words per group.

    Returns:
        Per-alternative compatibility with an original matching prescription.
    """
    # A Play record and a Save kind use separate calls, so an empty Play chain
    # cannot accidentally become equivalent to a stage-free Save prescription.
    matching = routes.alive & ((routes.identity_masks & identities[:, None]) != 0)
    # Original Play labels are 0 through 4 and Save kinds are 3 through 5.
    # Give unused labels their own bit so they cannot alias a real record.
    bits = jnp.uint32(1) << jnp.minimum(labels, 31).astype(jnp.uint32)
    accepted = provenance.union(jnp.where(matching, bits, 0), -1)
    return (accepted[:, None] & bits) != 0


def _retain_visible_records(routes, saves, focus, accepted, lookup, physical,
                             observer, actor, enabled):
    """Retain permitted visible focus records within a demonstrated response.

    Args:
        routes: Original alternatives with frozen record-equivalence labels.
        saves: Stage-free alternatives whose kinds define their own equivalence.
        focus: Original focus IDs, one per local group.
        accepted: Original accepted-group flags.
        lookup: Current stable-card owner and slot maps.
        physical: Acting game's authority hand indicators [P, H, 5, 5].
        observer: Observer whose concealed hand must remain hidden.
        actor: Responding owner, also hidden in this response scope.
        enabled: Whether an originally concrete duty enabled this evidence.

    Returns:
        Play and Save routes narrowed by their separate original prescriptions.
    """
    # Mask both concealed hands before reading identities. This permission is
    # event-specific; ordinary later projections never inherit a visibility veto.
    seats = jnp.arange(physical.shape[0])
    permitted = (seats != observer) & (seats != actor)
    visible = authority.pack_identities(jnp.where(permitted[:, None, None, None], physical, 0))
    safe = jnp.maximum(focus, 0)
    owners, slots = lookup.owners[safe], lookup.slots[safe]
    known = enabled & accepted & (focus >= 0) & (owners >= 0)
    known &= (owners != observer) & (owners != actor)
    identities = visible[jnp.maximum(owners, 0), jnp.maximum(slots, 0)]
    # Several identity alternatives can be one original prescription. Keep the
    # whole matching record, rather than pinning every visible focus to a card.
    retained = _matching_records(routes, routes.record_ids, identities)
    saved = _matching_records(saves, saves.kinds, identities)

    return (routes.replace(alive=routes.alive & (~known[:, None] | retained)),
            saves.replace(alive=saves.alive & (~known[:, None] | saved)))


def _retain_explanations(state, before, game, observer, routes, saves, lookup,
                          event, trusted_follow, ordinary, source):
    """Retain only evidence enabled by a trusted nonordinary original response.

    Args:
        state: Original boundary records and cached facts.
        before: Pre-action authority, masked before any focus identity read.
        game: Current response job's game index.
        observer: Current response job's observer index.
        routes: Their original local alternatives.
        saves: Their original stage-free alternatives from the same groups.
        lookup: Original stable-card and readiness lookup.
        event: Real response whose verdict is already frozen.
        trusted_follow: Independently frozen actor Follow verdict.
        ordinary: Independent ordinary permission from all retained touches.
        source: Shared actor certificate naming no hidden focus identities.

    Returns:
        Retained alternatives and independently withdrawn supplier stages.
    """
    # Ordinary safe plays communicate no choice between existing explanations.
    enabled = trusted_follow & event.successful & ~ordinary
    focus = state.clues.focus_card_ids[game, observer]
    explanations = _explaining_lanes(routes, lookup, event, focus, source)
    support, demonstrated, concrete = explanations[:3]
    accepted = state.clues.accepted[game, observer]
    explains = accepted & jnp.any(demonstrated, axis=-1)
    original = jnp.any(concrete & accepted[:, None])
    withdrawn = enabled & _withdrawn_prompts(
        routes, accepted, focus, lookup, event, source, explanations, observer)
    routes, saves = _retain_visible_records(routes, saves, focus, accepted, lookup,
        before.player_hands[game], observer, event.actor, enabled & original)

    # An older Play can explain the same card without issuing a new duty.
    # Count it before claiming one Prompt or Finesse uniquely explains the move.
    alternatives = accepted & jnp.any(support, axis=-1)
    unique = enabled & explains & (jnp.sum(alternatives) == 1)
    # A necessary original response can select the higher clue meaning. Keep
    # a lower identity when no other supported meaning survives that deduction.
    consumed = demonstrated & (routes.identities == event.identity)
    consumed &= event.card_id != focus[:, None]
    survivor = jnp.any(support & ~consumed, axis=-1)
    retained = support & ~(consumed & survivor[:, None])

    return (routes.replace(alive=routes.alive & (~unique[:, None] | retained)),
            saves.replace(alive=saves.alive & ~unique[:, None]), withdrawn)


def _deferred_readers(state, before, game, observer, lookup):
    """Read future suppliers without exposing the observer's concealed cards.

    Args:
        state: Frozen pre-response card knowledge.
        before: Original physical authority, masked before identity reads.
        game: Response job's game index.
        observer: Observer whose original clue is being updated.
        lookup: Current stable-card owners and slots.

    Returns:
        Identity domains indexed by the fifty original stable card IDs.
    """
    # Other hands are visible to this observer. Their own candidates instead
    # use the already prepared owner support from before the answering play.
    physical = before.player_hands[game]
    permitted = jnp.arange(physical.shape[0]) != observer
    visible = authority.pack_identities(jnp.where(permitted[:, None, None, None], physical, 0))
    owners, slots = jnp.maximum(lookup.owners, 0), jnp.maximum(lookup.slots, 0)
    hidden = state.ready.support_masks[game, observer, owners, slots]
    domains = jnp.where(lookup.owners == observer, hidden, visible[owners, slots])

    return jnp.where(lookup.owners >= 0, domains, jnp.uint32(0))


def _deferred_stage(routes, event, playable):
    """Select the first later conditional stage after an original Play answer.

    Args:
        routes: Original alive alternatives, after permitted explanation evidence.
        event: Trusted successful play under consideration.
        playable: Original public playable identity word.

    Returns:
        Selected future stage and its original-chain eligibility per lane.
    """
    # The actual answer must belong to the old first pending Play. Matching the
    # rank on an unrelated card does not establish this chain's future supplier.
    pending, first, current = _pending_stage(routes)
    stages = jnp.arange(hsm_types.MAX_STAGES)
    window = _current_window(routes, first)
    positions = jnp.arange(hsm_types.MAX_CANDIDATES)
    enabled = ((window.candidate_enabled[..., None] >> positions) & 1) != 0
    member = jnp.any(enabled & (window.candidate_ids == event.card_id), axis=-1)
    identity = jnp.left_shift(jnp.uint32(1), jnp.maximum(event.identity, 0).astype(jnp.uint32))
    answered = current & (routes.stage_roles == 1) & member
    answered &= (routes.stage_identity_masks & identity) != 0

    # Select before checking playability: an already playable first conditional
    # stage cannot be skipped to establish some more distant response instead.
    future = pending & (stages > first[..., None])
    future &= (routes.stage_roles == 3) & routes.conditional
    selected = jnp.argmax(future, axis=-1)
    masks = jnp.take_along_axis(routes.stage_identity_masks, selected[..., None], axis=-1)[..., 0]
    # A public response can discharge any hypothesis, but only an eligible
    # original prescription may establish a new deferred supplier obligation.
    allowed = routes.alive & routes.evidence_allowed
    allowed &= jnp.any(answered, -1) & jnp.any(future, -1)

    return selected, allowed & ((masks & ~playable) != 0)


def _deferred_candidate(routes, stage, focus, readers, lookup, event, observer):
    """Certify the answering owner's unique original future supplier.

    Args:
        routes: Original stage membership and cursor records.
        stage: Selected future stage for every original lane.
        focus: Original group focus IDs.
        readers: Observer-safe frozen candidate domains by stable ID.
        lookup: Current original card ownership.
        event: Successful original Play answer.
        observer: Observer whose hidden alternatives may defer.

    Returns:
        Original candidate position and whether no competing supplier remains.
    """
    # Gather one bounded original window. Later replacement draws cannot join it.
    groups, lanes = jnp.indices(stage.shape)
    ids = routes.candidate_ids[groups, lanes, stage]
    mask = routes.stage_identity_masks[groups, lanes, stage]
    enabled = routes.candidate_enabled[groups, lanes, stage]
    cursor = routes.cursor[groups, lanes, stage]
    positions = jnp.arange(hsm_types.MAX_CANDIDATES)
    safe = jnp.maximum(ids, 0)
    owners = lookup.owners[safe]
    possible = (ids >= 0) & (owners >= 0) & (positions >= cursor[..., None])
    possible &= ((enabled[..., None] >> positions) & 1) != 0
    possible &= (readers[safe] & mask[..., None]) != 0
    supplied = possible & (owners == event.actor) & (ids != event.card_id)
    supplied &= ids != focus[:, None, None]
    chosen = jnp.argmax(supplied, axis=-1)
    card = jnp.take_along_axis(ids, chosen[..., None], axis=-1)[..., 0]

    # Earlier hidden candidates still block this inference. Only a later card
    # in the observer's own hand may defer to the owner who supplied this rank.
    competing = possible & (ids != card[..., None])
    competing &= (owners != observer) | (positions < chosen[..., None])

    return chosen, (jnp.sum(supplied, axis=-1) == 1) & ~jnp.any(competing, axis=-1)


def _establish_deferred(state, before, game, observer, routes, lookup,
                         event, trusted_follow):
    """Retain a later same-owner duty after its trusted original Play response.

    Args:
        state: Original records and frozen card facts.
        before: Original authority supplying permitted visible candidate reads.
        game: Current observer job's game index.
        observer: Current observer seat.
        routes: Alternatives after original explanation retention.
        lookup: Original card geometry and public playable identities.
        event: Actual selected response, with its identity publicly revealed.
        trusted_follow: Independently frozen actor Follow verdict.

    Returns:
        Routes with only the certified stage's enabled membership narrowed.
    """
    # This evidence is learned before completing the old Play stage. It keeps
    # every original ID and record label, including the conditional flag itself.
    stage, allowed = _deferred_stage(routes, event, lookup.playable)
    allowed &= trusted_follow & event.successful
    allowed &= state.clues.accepted[game, observer, :, None]
    readers = _deferred_readers(state, before, game, observer, lookup)
    focus = state.clues.focus_card_ids[game, observer]
    position, certified = _deferred_candidate(routes, stage, focus, readers,
                                              lookup, event, observer)
    selected = jnp.arange(hsm_types.MAX_STAGES) == stage[..., None]
    change = selected & (allowed & certified)[..., None]
    membership = jnp.left_shift(jnp.uint8(1), position.astype(jnp.uint8))

    return routes.replace(candidate_enabled=jnp.where(
        change, membership[..., None], routes.candidate_enabled))


# A clue preview has no successful play to explain. Keep that fact static so
# its observer jobs can skip all play-specific fields in the original bank.
@partial(jax.jit, static_argnames=("hypothetical", "capture"))
def _advance_responses(state, before, event, trusted_follow, *, hypothetical=False,
                       actual_complete=False, capture=False):
    """Run independent observer response jobs in bounded worker tiles.

    Args:
        state: Original immutable tracker records and prepared card facts.
        before: Pre-action public authority.
        event: Batched actual or prospective responses.
        trusted_follow: Frozen actual actor Follow flags, false for clue passes.
        hypothetical: Assume a candidate clue follows while preparing its context.
        actual_complete: Frozen resolved verdict flags, false for prospective passes.
        capture: Return blocking hand slots for a prospective boundary pass.

    Returns:
        State with changed original response progress and optional blockers.
    """
    # Each job owns one observer's small local bank. The lookup avoids a dense
    # comparison between every candidate and every card in the game.
    lookup = _response_lookup(state, before, event.actor)
    ordinary = None if hypothetical else _ordinary_plays(state, before, lookup, event)

    def update(bank):
        """Compute response progress in the supplied chronological view."""
        # Actor and all observers see exactly the same original group order.
        return _response_fields(state.replace(clues=bank), before, event, trusted_follow,
                                hypothetical, actual_complete, capture, lookup, ordinary)

    routes, alive, blockers = response_width.visit(
        state.clues, lookup, event, trusted_follow, update, hypothetical, capture, ordinary)
    saves = state.clues.save_routes
    if alive is not None:
        saves = saves.replace(alive=alive)
    result = state.replace(clues=state.clues.replace(play_routes=routes, save_routes=saves))
    return (result, blockers) if capture else result


def _response_fields(state, before, event, trusted_follow, hypothetical, actual_complete,
                     capture, lookup, ordinary):
    """Advance the original response rules over one shared set of groups.

    Args:
        state: Original tracker with the selected response groups.
        before: Original public authority before the response.
        event: Actual or hypothetical events across all games.
        trusted_follow: Actual Follow verdict, or false for a preview.
        hypothetical: Whether this is a prospective clue pass.
        actual_complete: Whether each actual verdict was resolved.
        capture: Whether the preview must retain its readiness blockers.
        lookup: Original physical membership and observer readiness.
        ordinary: Ordinary plays supported independently of any response.

    Returns:
        Updated Play routes and optional Save flags or readiness blockers.
    """
    # Actor certificates can refer to any of these same selected ordinals.
    if not hypothetical:
        sources = _response_sources(state, lookup, event, ordinary)
    batch, players = state.hand_card_ids.shape[:2]
    games, observers = jnp.indices((batch, players))
    actual_complete = jnp.broadcast_to(actual_complete, (batch,))

    def advance(game, observer):
        """Advance one observer with their original readiness and public event.

        Args:
            game: Original game index in the captured batch.
            observer: Actual observer seat whose original records are being read.

        Returns:
            Updated Play fields with Save flags or prospective blocking slots.
        """
        # Only readiness has an observer axis; membership and literals are public.
        routes = jax.tree.map(lambda value: value[game, observer], state.clues.play_routes)
        focus = state.clues.focus_card_ids[game, observer]
        facts = _observer_facts(lookup, game, observer)
        selected = jax.tree.map(lambda value: value[game], event)

        # A Grounded-safe action can Follow without confirming withdrawn
        # conventions in either the actor's SELF view or this observer's model.
        usable = ~state.ready.simplified[game, observer, selected.actor]
        usable &= ~state.ready.simplified[game, selected.actor, selected.actor]
        if hypothetical:
            # A pass can close a route or move its cursor. Every other field
            # stays in the original bank, including completions and Save claims.
            result = _clue_progress(routes, focus, facts, selected, usable, capture=capture)
            return {"alive": result[0], "cursor": result[1]}, result[2] if capture else None

        # Only a trusted play can distinguish explanations or defer a supplier.
        saves = jax.tree.map(lambda value: value[game, observer], state.clues.save_routes)
        source = jax.tree.map(lambda value: value[game], sources)
        trusted = trusted_follow[game] & usable
        routes, saves, withdrawn = _retain_explanations(
            state, before, game, observer, routes, saves, facts, selected,
            trusted, ordinary[game, observer], source)
        routes = _establish_deferred(state, before, game, observer, routes, facts,
                                      selected, trusted)

        # Other observers may read refusal even when the chosen action violates.
        # The owner keeps their supported response until new evidence changes it.
        refusal = actual_complete[game] & usable & state.clues.accepted[game, observer]
        refusal &= observer != selected.actor
        progress = _advance_routes(routes, focus, facts, selected, trusted, refusal)
        # Complete the public rank against the original window first. Only then
        # release its disproved supplier requirement, retaining the real answer.
        withdrawn &= progress.done & progress.alive[..., None]
        withdrawn &= progress.fulfilled_by == selected.card_id
        progress = progress._replace(candidate_enabled=jnp.where(
            withdrawn, jnp.uint8(hsm_types.SUPPLIER_WITHDRAWN),
            progress.candidate_enabled))
        return progress._asdict(), saves.alive

    if not hypothetical and workers.parallel_tiles():
        updates, extra = response_jobs.schedule(state.clues, event, advance)
    else:
        updates, extra = workers.map_jobs(advance, games.reshape(-1), observers.reshape(-1))
    fields = {name: value.reshape((batch, players) + value.shape[1:])
              for name, value in updates.items()}
    routes = state.clues.play_routes.replace(**fields)
    alive = None if hypothetical else extra.reshape(state.clues.save_routes.alive.shape)
    blockers = extra.reshape(routes.alive.shape) if capture else None
    return routes, alive, blockers


def pass_clue_response(state, authority_state, active, topology, *, capture=False):
    """Prepare the one shared old-record bank after a prospective clue pass.

    Args:
        state: Original tracker, whose records and ready facts remain unchanged.
        authority_state: Original public boundary before any candidate clue.
        active: Games with an actual prospective clue question [B].
        topology: Standard game geometry, shared with the actual event caller.
        capture: Include readiness blockers while preparing a training boundary.

    Returns:
        New original-record bank and optional hand slots that can veto the pass.
    """
    # Every clue passes the same response without revealing or removing a card.
    del topology
    actor = jnp.argmax(authority_state.cur_player_idx, axis=-1).astype(jnp.int32)
    absent = jnp.full(actor.shape, -1, jnp.int32)
    false = jnp.zeros(actor.shape, jnp.bool_)
    event = ResponseEvent(actor, absent, absent, false, false,
                           active & ~authority_state.terminal)

    return _advance_responses(
        state, authority_state, event, false, hypothetical=True, capture=capture)


def _retire_focus_roles(routes, departed, identity, dead):
    """Apply public focus reveals and retirement to either original role family.

    Args:
        routes: Retained Play or Save alternatives with batch/observer/group axes.
        departed: Original focus-removal flags [B, O, G].
        identity: Publicly revealed identity per game, or -1 for a non-card move.
        dead: Publicly dead identity masks after the actual selected move [B].

    Returns:
        Original alternatives with compatible identities and retired role flags.
    """
    # A reveal can remove an incompatible interpretation even after a violation.
    # Retirement alone never discards the identity restriction it once supplied.
    matching = routes.identities == identity[:, None, None, None]
    alive = routes.alive & (~departed[..., None] | matching)
    retired = (routes.retired | departed[..., None]
               | ((routes.identity_masks & dead[:, None, None, None]) != 0))

    return routes.replace(alive=alive, retired=retired)


def advance_public_duties(state, before, after, action_ids, legal, topology,
                           *, trusted_follow, response_complete):
    """Retire public duties and condition a departed focus on its real reveal.

    Args:
        state: Original convention records after the selected verdict is frozen.
        before: Authority before the actual selected action.
        after: Authority after the same action, supplying the new public board.
        action_ids: Selected canonical action IDs [B].
        legal: Original authority legality [B].
        topology: Static standard player and hand geometry.
        trusted_follow: Original actor Follow verdict, frozen before learning.
        response_complete: Whether the frozen actual verdict is operationally resolved.

    Returns:
        State with public role retirement retained separately from original
        identity compatibility. Original touched cards and suppliers are intact.
    """
    # A focus reveal refutes incompatible identities even when the move was an
    # untrusted play or a discard. Its original group and side evidence survive.
    event = authority.project_card_event(state, before, after, action_ids, legal,
                                         topology)
    actual = legal & ~before.terminal & (action_ids >= 0) & (action_ids < topology.noop_action_id)
    is_play = event.active & (action_ids >= topology.hand_size)
    response = ResponseEvent(event.actor, event.card_id, event.identity,
                              event.successful, is_play, actual)
    state = _advance_responses(state, before, response, trusted_follow,
                               actual_complete=response_complete)
    bank, routes = state.clues, state.clues.play_routes
    departed = event.active[:, None, None] & (bank.focus_card_ids
                                              == event.card_id[:, None, None])
    # A publicly dead rank ends its role, not the original identity restriction.
    # Only actual legal events can borrow the supplied after-board here.
    dead = jnp.where(actual, card_rules.dead_mask(after), jnp.uint32(0))
    routes = _retire_focus_roles(routes, departed, event.identity, dead)
    saves = _retire_focus_roles(bank.save_routes, departed, event.identity, dead)
    required = routes.stage_identity_masks
    exhausted = (required != 0) & ((required & ~dead[:, None, None, None, None]) == 0)
    # A dead focus ends its whole plan, even when a prerequisite remains live.
    # Existing certified identities survive; an unresolved window cannot learn
    # a new supplier merely because another candidate departs after this point.
    exhausted |= ((routes.identity_masks & dead[:, None, None, None]) != 0)[..., None]
    updated = routes.replace(stage_retired=routes.stage_retired | exhausted)
    if hasattr(updated, "frame"):
        updated = anchor_slots.move(updated, event)

    return state.replace(clues=bank.replace(play_routes=updated, save_routes=saves))
