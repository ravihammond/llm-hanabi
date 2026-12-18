"""Admit all five original connection readings before final qualification."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import connection_rules, duplicates, hsm_types, identity_witness, prompt_waits
from . import provenance
from .matching_kernel import union


class _Routes(NamedTuple):
    """Hold the four named prerequisites beside the ordinary backup."""

    identity: jax.Array
    valid: jax.Array
    giver: jax.Array
    possible: jax.Array
    masks: jax.Array
    roles: jax.Array
    windows: jax.Array
    conditional: jax.Array
    independent: jax.Array
    assumed: jax.Array
    certified: jax.Array
    proposed: jax.Array
    old: jax.Array
    attempts: jax.Array
    original: jax.Array
    structural: jax.Array


class _Progress(NamedTuple):
    """Carry ordered Prompt consumption without revisiting a previous rank."""

    used: jax.Array
    completed: jax.Array
    safe: jax.Array
    promises: jax.Array
    waits: tuple


def _any(flags, axis):
    """Reduce Boolean votes across a single register dimension."""
    # Original identities or candidates often share a permission.
    return union(flags.astype(jnp.uint32), axis) != 0


def _bit(index):
    """Keep each original identity or position in one membership bit."""
    # Every nonnegative index is within the existing 25-identity table.
    return jnp.uint32(1) << index.astype(jnp.uint32)


def _column(words, stage):
    """Read the requested rank without indexing a register-local table."""
    # Exactly one of the four original rank positions supplies a word.
    return union(jnp.where(jnp.arange(4) == stage, words.astype(jnp.uint32), 0), 1)


def _member(windows, card):
    """Check all five ordered six-bit physical slots for membership."""
    # A zero field represents padding, preserving every real original ID.
    result = jnp.zeros_like(windows, jnp.bool_)
    for index in range(5):
        candidate = (windows >> jnp.uint32(index * 6)) & jnp.uint32(63)
        result = result | (candidate == (card + 1).astype(jnp.uint32))
    return result


def _routes(facts, row, identities, saved, votes):
    """Reconstruct both the proposed and ordinary connection permissions.

    Args:
        facts: Original observer inputs.
        row: Current flattened observer.
        identities: Ascending focus alternatives.
        saved: Independent named Save masks.
        votes: Packed clued and blind response results.

    Returns:
        Complete original routes with their single possible replacement.
    """
    # Read at most five real alternatives. Padded lanes can never survive.
    lanes = jnp.arange(8)
    original_lane = jnp.minimum(lanes, 4)
    index = row, original_lane[:, None], jnp.arange(4)[None, :]
    old, attempts, chosen, windows = (value[index] for value in votes)
    candidate = identities[row, original_lane]
    identity = jnp.minimum(candidate, 24)
    height = facts.heights[row, identity // 5].astype(jnp.int32)
    rank = identity % 5
    ranks = height[:, None] + jnp.arange(4)
    active = ranks < rank[:, None]
    bits = _bit((identity // 5)[:, None] * 5 + jnp.minimum(ranks, 4))
    masks = jnp.where(active, bits, 0)
    roles = jnp.where(active, chosen & 3, 0)
    giver = ~_any(active & ((chosen & 8) == 0), 1)
    present = (lanes < 5) & (candidate < 25) & (rank >= height)
    save = (saved[row] & _bit(identity)) != 0

    # A saved focus cannot depend on any fresh response.
    admitted = present & ~(save & _any(active & (roles != 1), 1))
    valid = admitted & ~_any(active & (roles == 0), 1)
    possible = admitted & ~_any(active & ((chosen & 32) == 0), 1)
    ordinary = old & 3
    allowed = present & ~(save & _any(active & (ordinary != 1), 1))
    original = allowed & ~_any(active & (ordinary == 0), 1)
    structural = allowed & ~_any(active & ((old & 32) == 0), 1)
    missing = jnp.sum((active & ((old & 4) == 0)).astype(jnp.int32), axis=1)
    proposed = active & ((chosen & 65536) != 0) & (missing[:, None] != 1)
    assumed = ((chosen & 16) != 0) & (roles == 2)
    return _Routes(identity, valid, giver, possible, masks, roles,
                   jnp.where(active, windows, 0), active & ((chosen & 64) != 0),
                   active & ((chosen & 4) != 0), assumed, active & ((old & 128) != 0),
                   proposed, old, attempts, original, structural)


def _fallback(routes, focus):
    """Attach a lower fallback only when all higher original windows agree.

    Args:
        routes: Independent proposed ordinary and blind readings.
        focus: Physical position of the original focus.

    Returns:
        Immediate links and the original matching higher lanes for later use.
    """
    # All earlier ranks require the same original ordered windows and evidence.
    length = jnp.sum((routes.roles != 0).astype(jnp.int32), axis=1)
    same = jnp.ones((8, 8, 4), jnp.bool_)
    for value in (routes.roles, routes.masks, routes.conditional,
                  routes.assumed, routes.independent, routes.windows):
        same &= value[:, None, :] == value[None, :, :]
    earlier = jnp.arange(4) < length[:, None, None]
    prefix = ~_any(earlier & ~same, 2)
    next_slot = jnp.arange(4) == length[:, None, None]
    bit = _bit(routes.identity)
    targets = routes.valid[:, None] & (routes.roles == 3)
    targets &= _member(routes.windows, focus)
    linked = targets[None, :, :] & next_slot & (routes.masks[None, :, :] == bit[:, None, None])
    matching = _any(linked, 2)
    windows = union(jnp.where(linked, routes.windows[None, :, :], 0), 2)
    common = union(windows, 1)
    agree = ~_any(matching & (~prefix | (windows != common[:, None])), 1)
    authorized = ((routes.roles == 1) & routes.independent) | routes.certified
    ordinary = ~_any((routes.roles != 0) & ~authorized, 1)
    use = routes.valid & ordinary & _any(matching, 1) & agree

    # A lower reading with predecessors waits for the higher lane's admission.
    append = (use & (length == 0))[:, None] & (jnp.arange(4) == 0)
    delayed = (use & (length > 0))[:, None] & matching
    changed = routes._replace(
        masks=jnp.where(append, bit[:, None], routes.masks),
        roles=jnp.where(append, jnp.uint32(3), routes.roles),
        conditional=routes.conditional | append,
        windows=jnp.where(append, common[:, None], routes.windows))
    return changed, union(jnp.where(delayed, _bit(jnp.arange(8)), 0), 1)


def _completed(routes, condition):
    """Keep a complete-stack exemption only for a recognized connection."""
    # A proposal and its restored ordinary route have independent eligibility.
    return condition & routes.valid & routes.giver & _any(routes.roles != 0, 1)


def _completion(facts, row, routes, slots, cards, sources):
    """Identify fully accounted colours with no additional useful side card.

    Args:
        facts: Original public, source and side evidence.
        row: Current observer.
        routes: Current original alternatives.
        slots: Register positions, including padding.
        cards: Clamped current-card indices.
        sources: Independent source domains.

    Returns:
        Public completion condition for each original focus identity.
    """
    # Existing singleton sources account for previously established ranks.
    owner = facts.owners[row, cards]
    visible = (owner != facts.giver[row]) & (owner != facts.observer[row])
    dead = facts.dead[row]
    witness = identity_witness.witnessed(
        sources, visible, dead, facts.useful_copy_guaranteed[row, cards])
    known = (slots < 20) & facts.gotten[row, cards] & ~facts.conditions[row, cards]
    accounted = union(jnp.where(known & duplicates.singleton(witness), witness, 0), 0)
    remaining = jnp.uint32(hsm_types.FULL_IDENTITY_MASK) & ~dead & ~accounted
    reserved = prompt_waits.completed_prefix(_bit(routes.identity))
    color = jnp.uint32(31) << (5 * (routes.identity // 5)).astype(jnp.uint32)
    exhausted = (remaining & color & ~reserved) == 0
    side = (slots < 20) & facts.touched[row, cards] & (slots != facts.focus[row])
    extra = facts.conditioned[row, cards] & ~dead & ~facts.duplicate[row, cards]
    additional = union(jnp.where(side, extra, 0), 0)
    return exhausted & _any(side, 0) & ((additional & ~reserved) == 0)


def _safe(facts, row, routes, focus):
    """Reject a new blind promise already spent by an existing original.

    Args:
        facts: Current observer inputs.
        row: Numerical observer.
        routes: Original proposed suppliers and masks.
        focus: Physical position of the original focus.

    Returns:
        Eligible blind stages and their independent public completion test.
    """
    # Existing useful claims and newly touched side promises consume copies.
    slots = jnp.arange(32)
    cards = jnp.minimum(slots, 19)
    sources = facts.sources[row, cards]
    condition = _completion(facts, row, routes, slots, cards, sources)
    completed = _completed(routes, condition)
    owners = facts.owners[row, cards]
    visible = (owners != facts.giver[row]) & (owners != facts.observer[row])
    witness = identity_witness.witnessed(
        sources & facts.restriction[row, cards], visible, facts.dead[row],
        facts.useful_copy_guaranteed[row, cards])
    eligible = (slots < 20) & (slots != facts.focus[row]) & ~facts.gotten[row, cards]
    side = eligible & facts.touched[row, cards] & ~facts.known_side[row, cards]
    side_uses = union(jnp.where(side, witness, 0), 0)
    if facts.counts.shape[-1] == 1:
        existing = facts.counts[row, 0]
    else:
        counts = facts.counts[row, jnp.minimum(slots, 24)]
        existing = union(jnp.where((slots < 25) & (counts > 0), _bit(slots), 0), 0)

    # The blind proposal only enters a single missing rank. An immediate
    # lower fallback starts with no roles, and a delayed one waits until
    # after this test. Each reading therefore has at most one blind window.
    blind = routes.roles == 3
    required = union(jnp.where(blind, routes.masks, 0), 1)
    windows = union(jnp.where(blind, routes.windows, 0), 1)
    ids = jnp.where(facts.cards[row, cards] >= 0, cards, -1)
    member = _member(windows[:, None], ids)
    supplied = _any(member & eligible & ((sources & required[:, None]) != 0), 1)
    self_supply = (required == _bit(routes.identity)) & _member(windows, focus)
    spent = existing | jnp.where(completed, 0, side_uses)
    return ~supplied | self_supply | ((required & spent) == 0), condition


def _restore(routes, rejected):
    """Restore the sole ordinary supplier displaced by a failed proposal."""
    # No other stage changes when the provisional Finesse is rejected.
    stage = rejected[:, None] & routes.proposed
    restore = _any(stage, 1)
    original = routes.old & 3
    valid = jnp.where(restore, routes.original, routes.valid)
    possible = jnp.where(restore, routes.structural, routes.possible)
    giver = routes.giver & ~_any(stage & ((routes.old & 8) == 0), 1)
    return routes._replace(
        valid=valid, giver=giver, possible=possible,
        roles=jnp.where(stage, original, routes.roles),
        windows=jnp.where(stage, routes.attempts, routes.windows),
        conditional=routes.conditional & ~stage,
        independent=jnp.where(stage, (routes.old & 4) != 0, routes.independent),
        assumed=jnp.where(stage, ((routes.old & 16) != 0) & (original == 2), routes.assumed),
        proposed=routes.proposed & ~stage)


def _response(facts, row, encoded, required, used):
    """Find ordinary and Prompt evidence for the same original position.

    Args:
        facts: Frozen evidence for every current card.
        row: Original game and observer.
        encoded: Physical positions plus one, or zero for no supplier.
        required: Identity needed at the current rank.
        used: Slots consumed by previous ranks.

    Returns:
        Candidate position bits, source identities and unused ordinary choices.
    """
    # The giver keeps its own support. The recipient uses the candidate
    # domain, and other owners are limited to the conditioned source.
    slot = jnp.maximum(encoded.astype(jnp.int32) - 1, 0)
    bit = jnp.where(encoded != 0, _bit(slot), 0)
    actual = facts.conditioned_sources[row, slot]
    owner = facts.owners[row, slot]
    other = jnp.where(owner == facts.target[row], facts.conditioned[row, slot], actual)
    restored = jnp.where(owner == facts.giver[row], facts.support[row, slot], other)
    available = ((restored & required) != 0) & ((used & bit) == 0)
    return bit, actual, jnp.where(available, bit, 0)


def _ordinary(facts, row, window, required, role, progress):
    """Consume the first matching ordinary supplier without a Prompt prefix.

    Args:
        facts: Frozen evidence for all possible suppliers.
        row: Physical game and current observer.
        window: Ordered original attempts at this rank.
        required: Current rank requirement.
        role: Ordinary or blind stage roles.
        progress: Earlier consumed slots and rejected routes.

    Returns:
        Progress including the same first original and ordinary failure flag.
    """
    # No harmless attempt can consume a card or advance a rank here.
    # Inspect all five candidates together and choose the first eligible one.
    attempts = jnp.arange(8)
    shifts = (6 * jnp.minimum(attempts, 4)).astype(jnp.uint32)
    encoded = (window[:, None] >> shifts[None, :]) & 63
    _, _, eligible = _response(facts, row, encoded, required[:, None], progress.used[:, None])
    first = jnp.min(jnp.where(eligible != 0, attempts[None, :], 8), 1)
    chosen = union(jnp.where(first[:, None] == attempts[None, :], eligible, 0), 1)
    safe = progress.safe & ((role != 1) | (chosen != 0))
    return progress._replace(used=progress.used | chosen, safe=safe,
                             completed=progress.completed | required)


def _rank(facts, row, routes, outside, guaranteed, stage, progress):
    """Consume original responses under the ordinary and Prompt rules.

    Args:
        facts: Existing observer readings.
        row: Current observer.
        routes: Routes after any immediate proposal withdrawal.
        outside: Previously established outside predecessor identities.
        guaranteed: Current positions with an independent useful promise.
        stage: Original rank currently being admitted.
        progress: Earlier position consumption, rank availability and waits.

    Returns:
        Updated position and rank history plus the original wait evidence.
    """
    # A certified prerequisite can temporarily use its earlier ordinary Play.
    required = _column(routes.masks, stage)
    window = _column(routes.windows, stage)
    certified = _any(routes.proposed, 1) & (_column(routes.certified, stage) != 0)
    role = jnp.where(certified, jnp.uint32(1), _column(routes.roles, stage))
    prompt = (role == 2) | (_column(routes.assumed, stage) != 0)
    return jax.lax.cond(
        _any(prompt, 0),
        lambda: _ordered(facts, row, routes, outside, guaranteed, stage, progress,
                         role, required, window),
        lambda: _ordinary(facts, row, window, required, role, progress))


def _ordered(facts, row, routes, outside, guaranteed, stage, progress, role, required, window):
    """Keep every original Prompt attempt in order at a shared rank."""
    # A harmless earlier try can advance a different color for the next one.
    used, completed = progress.used, progress.completed
    ordinary = jnp.zeros_like(used)
    matched = jnp.zeros_like(progress.safe)
    safe = jnp.ones_like(matched)
    waits = []
    here = jnp.arange(4) == stage
    for index, prior in enumerate(progress.waits):
        encoded = (window >> jnp.uint32(index * 6)) & 63
        bit, actual, eligible = _response(facts, row, encoded, required, progress.used)
        ordinary = jnp.where(ordinary == 0, eligible, ordinary)

        # Every harmless earlier attempt consumes its own physical original.
        active = (bit != 0) & ((used & bit) == 0) & ~matched
        frontier = connection_rules._next_playable(completed)
        allowed, _, waiting = prompt_waits.admit(actual, required, frontier, outside)
        correct = (actual & required) != 0
        harmless = (allowed & ~required) != 0
        safe &= ~active | correct | harmless
        used |= jnp.where(active, bit, 0)
        advances = active & ~correct & harmless & duplicates.singleton(actual)
        future = actual | prompt_waits.completed_prefix(waiting)
        completed |= jnp.where(advances, future, 0)
        matched |= active & correct
        term = jnp.where(active & (role == 2), waiting, 0)
        waits.append(jnp.where(here, term[:, None], prior))

    return _commit(routes, progress, role, ordinary, here, required, guaranteed,
                   used, completed, matched & safe, tuple(waits))


def _commit(routes, progress, role, ordinary, here, required, guaranteed,
            used, completed, safe, waits):
    """Publish one rank and withdraw only promises covered by old guarantees.

    Args:
        routes: Original permission flags.
        progress: Earlier rank and consumption facts.
        role: Actual role used for the safety test.
        ordinary: First unconsumed ordinary supplier.
        here: Current rank selector.
        required: Identity required by the current stage.
        guaranteed: Original positions with useful-copy certificates.
        used: Positions consumed along the Prompt prefix.
        completed: Future ranks after harmless incidental attempts.
        safe: Whether the Prompt matched and every earlier reply was safe.
        waits: Per-candidate predecessor evidence.

    Returns:
        The position, permission and rank carry for the next stage.
    """
    # A proposed ordinary dependency still needs its original useful proof.
    fresh = used & ~progress.used
    covered = safe & (fresh != 0) & ((fresh & ~guaranteed) == 0)
    promises = progress.promises | (here & routes.assumed & ~covered[:, None])
    prompt = role == 2
    positions = jnp.where(prompt, used, progress.used | ordinary)
    ranks = jnp.where(prompt, completed, progress.completed)
    allowed = jnp.where(prompt, safe, (role != 1) | (ordinary != 0))
    return _Progress(positions, ranks | required, progress.safe & allowed,
                     promises, waits)


def _consume(facts, row, routes):
    """Carry the fixed four-rank admission chain in register-local words."""
    # Only real positions can justify an old promise or an outside wait.
    slots = jnp.arange(32)
    cards = jnp.minimum(slots, 19)
    strong = facts.useful_copy_guaranteed[row, cards]
    guaranteed = union(jnp.where((slots < 20) & strong, _bit(slots), 0), 0)
    outside = union(jnp.where(slots < 20, facts.wait_sources[row, cards], 0), 0)
    initial = _Progress(jnp.zeros((8,), jnp.uint32),
                        jnp.full((8,), facts.dead[row], jnp.uint32),
                        jnp.ones((8,), jnp.bool_), jnp.zeros((8, 4), jnp.bool_),
                        (jnp.zeros((8, 4), jnp.uint32),) * 5)

    def advance(stage, current):
        """Check this rank before making it available to a later stage."""
        # Earlier ranks own their consumed slots until this route ends.
        return _rank(facts, row, routes, outside, guaranteed, stage, current)

    # An ordinary Play can reject a route and a Prompt can also leave a
    # wait. Later inactive or blind ranks affect only temporary counters
    # that no remaining stage reads. Keep every earlier original rank.
    ordinary = (routes.roles == 1) | (routes.roles == 2)
    ordinary |= routes.certified & _any(routes.proposed, 1)[:, None]
    stop = jnp.max(jnp.where(_any(ordinary, 0), jnp.arange(4) + 1, 0))
    return jax.lax.fori_loop(0, stop, advance, initial)


def _promises(facts, row, routes, flags):
    """Read each original response once to find recipient-owned promises."""
    # A missing attempt is padding. A live one must refer to an older card
    # already protected by the recipient for the whole promise to count.
    found = jnp.zeros_like(flags, jnp.bool_)
    outside = found
    ordinary = found
    for attempt in range(5):
        label = (routes.windows >> jnp.uint32(attempt * 6)) & 63
        place = label.astype(jnp.int32)
        position = jnp.maximum(place - 1, 0)
        present = (label != 0) & (place != 0)
        known = facts.gotten[row, position] & (position != facts.focus[row])
        target = facts.owners[row, position] == facts.target[row]
        active = facts.roles[row, position, 2] & facts.playable[row]
        named = ~facts.conditions[row, position] & ((active & routes.masks) != 0)
        found |= present
        outside |= present & ~(known & target)
        ordinary |= present & ~named

    # Only an unconditional Prompt or a reused Finesse reserves an identity.
    role = flags & 3
    allowed = (role == 2) | ((role == 1) & ~ordinary)
    reserve = found & ~outside & allowed & ((flags & 4) == 0)
    enabled = routes.giver & ~facts.gotten[row, facts.focus[row]]
    return jnp.where(enabled, union(jnp.where(reserve, routes.masks, 0), 1), 0)


def _reserve(bits, eligible, promises, claimed, protected):
    """Resolve the original five ranks from highest to lowest."""
    # Higher meanings can reserve a lower card, so each accepted rank
    # contributes before the next original rank is considered.
    keep = jnp.zeros_like(eligible)
    for index in range(4, -1, -1):
        take = (jnp.arange(8) == index) & eligible & ((bits & claimed) == 0)
        take &= (promises & protected) == 0
        keep |= take
        claimed |= union(jnp.where(take, promises, 0), 0)
    return keep, claimed


def _prefixes(routes, flags, waits, sources):
    """Compare the original windows, including all delayed wait conditions."""
    # Every stage up to the last assumed one must agree with every source.
    same = routes.masks[:, None, :] == routes.masks[None, :, :]
    same &= (flags[:, None, :] & 7) == (flags[None, :, :] & 7)
    same &= routes.windows[:, None, :] == routes.windows[None, :, :]
    for wait in waits:
        same &= wait[:, None, :] == wait[None, :, :]
    mismatch = _any(~same & sources[None, :, None], 1)
    assumed = (flags & 8) != 0
    ranks = jnp.arange(4)
    last = jnp.max(jnp.where(assumed, ranks, -1), 1)
    earlier = ranks < last[:, None]
    unresolved = ((flags & 3) != 0) & ((flags & 16) == 0)
    established = ~_any(unresolved & earlier, 1)
    shared = ~_any(mismatch & (ranks <= last[:, None]), 1)
    return shared & _any(sources, 0), established


def _qualifications(facts, row, routes, flags, valid, saved, waits):
    """Resolve original readings and qualify assumptions in the same warp."""
    # A third-party observer may retain a hypothetical reading. The giver
    # and receiver take only the first pass through the original ranks.
    external = (facts.observer[row] != facts.giver[row]) & (
        facts.observer[row] != facts.target[row])
    visible = facts.visible[row, facts.focus[row]]
    bits = _bit(routes.identity)
    actual = (bits & visible) != 0
    original = ~external | ~_any((flags & 8) != 0, 1) | actual
    promises = _promises(facts, row, routes, flags)
    zero = jnp.uint32(0)
    retained, claimed = _reserve(bits, valid & original, promises, zero, zero)
    shared, established = _prefixes(routes, flags, waits, retained & actual)
    shared &= (saved[row] & visible) == 0
    protected = union(jnp.where(retained, bits, 0), 0)
    eligible = valid & ~original & (shared | established)
    accepted, _ = _reserve(bits, eligible, jnp.where(shared, promises, 0), claimed, protected)
    return retained | accepted, retained | (accepted & shared)


def _attach(status, delayed, masks, flags, windows, waits):
    """Copy the chosen higher reading only through the shared response."""
    # The first qualified source supplies the original lower attachment.
    valid = (status & 1) != 0
    eligible = valid & _any((flags & 3) == 3, 1)
    lane = _bit(jnp.arange(8))
    sources = delayed & union(jnp.where(eligible, lane, 0), 0)
    first = sources & (jnp.uint32(0) - sources)
    select = first[:, None, None] == lane[None, :, None]
    steps = jnp.sum(((flags & 3) != 0).astype(jnp.int32), axis=1)
    use = (valid & (first != 0))[:, None] & (jnp.arange(4) <= steps[:, None])

    def take(field):
        """Give each lower lane its selected original response."""
        # Every matched source carries the same window for this prefix.
        accepted = union(jnp.where(select, field[None, :, :], 0), 1)
        return jnp.where(use, accepted, field)

    return take(masks), take(flags), take(windows), tuple(take(value) for value in waits)


def _established(facts, row, masks, flags, windows):
    """Restore stable supplier IDs while checking final Save displacement."""
    # Each current position is unique throughout this clue. Store its
    # stable card ID only at publication, before any real card can move.
    matched = jnp.zeros_like(flags, jnp.bool_)
    originals = jnp.zeros_like(windows)
    for slot in range(5):
        name = (windows >> jnp.uint32(slot * 6)) & 63
        position = name.astype(jnp.int32)
        index = row, jnp.maximum(position - 1, 0)
        encoded = jnp.where(position > 0, facts.cards[index] + 1, 0)
        originals |= encoded.astype(jnp.uint32) << jnp.uint32(slot * 6)
        known = identity_witness.witnessed(
            facts.conditioned[index], jnp.bool_(False), facts.dead[row],
            facts.useful_copy_guaranteed[index])
        eligible = (facts.owners[index] != facts.target[row]) | ((known & masks) != 0)
        matched |= (name != 0) & (position != 0) & eligible & ~facts.conditions[index]

    # Missing stages carry no obligations. All remaining stages need a Play.
    ordinary = ((flags & 3) == 1) & ((flags & 16) != 0) & matched
    return ~_any((masks != 0) & ~ordinary, 1), originals


def _final_answers(lanes, bits, status, unsafe):
    """Return the recognized masks and keep all independent rejection reasons."""
    # Recognition and completed routes both require retained evidence.
    evidence = lanes.valid & lanes.evidence_allowed
    approved = evidence & lanes.giver_valid
    unresolved = lanes.structural_possible & ~lanes.valid
    established = evidence & lanes.refined & ((status & 2048) != 0)
    completed = evidence & ((status & 8) != 0)

    def mask(enabled):
        """Collapse just the surviving identity bits."""
        # A word per decision is enough for every later judgement.
        return provenance.union(jnp.where(enabled, bits, 0), 1)

    return lanes, mask(approved), unsafe, mask(completed), mask(unresolved), mask(established)


def _kernel(facts, identities, saved, votes, active, *outputs):
    """Skip all original admission work for an inactive question.

    Args:
        facts: Frozen observer inputs.
        identities: Original ascending focus alternatives.
        saved: Independent Save masks.
        votes: Original proposals.
        active: Optional game mask with one flag per current question.
        *outputs: Status, ordered stages, candidates and wait words.
    """
    # Public component calls still expose every original alternative.
    if active is None:
        return _resolve(facts, identities, saved, votes, *outputs)
    row = pl.program_id(0)
    columns = identities.shape[0] // active.shape[0]
    enabled = active[row // columns]
    if columns == 1:
        enabled &= facts.domain[row] != 0

    def unused():
        """Leave inactive observations with no accepted readings."""
        # These placeholders supply neither a retained meaning nor a verdict.
        outputs[0][row, jnp.arange(8)] = jnp.zeros(8, jnp.uint32)
        index = row, jnp.arange(8)[:, None], jnp.arange(4)[None, :]
        for output in outputs[1:]:
            output[index] = jnp.zeros((8, 4), jnp.uint32)

    jax.lax.cond(enabled, lambda: _resolve(facts, identities, saved, votes, *outputs),
                 unused)


def _resolve(facts, identities, saved, votes, status, masks, stages, cards, *waits):
    """Admit all original response windows under one observer program.

    Args:
        facts: Original connection evidence.
        identities: Selected original focus identities.
        saved: Independently available Save masks.
        votes: Packed ordinary and proposed supplier windows.
        status: Output lane permissions and pending links.
        masks: Output required identities.
        stages: Output roles, temporary assumptions and independence.
        cards: Output packed candidate windows.
        *waits: Output wait words in original candidate order.
    """
    # First restore unavailable proposals. Earlier independent qualifications
    # never let a rejected blind response survive its actual safety test.
    row = pl.program_id(0)
    routes = _routes(facts, row, identities, saved, votes)
    slot = facts.focus[row].astype(jnp.int32)
    focus = jnp.where(facts.cards[row, slot] >= 0, slot, -1)
    routes, delayed = _fallback(routes, focus)
    eligible, condition = _safe(facts, row, routes, focus)
    rejected = _any(routes.proposed, 1) & (~eligible | ~routes.valid)
    routes = _restore(routes, rejected)
    progress = _consume(facts, row, routes)
    routes = _restore(routes, ~progress.safe)
    safe = (eligible | rejected) & progress.safe
    valid = routes.valid & safe
    completed = _completed(routes, condition)
    unsafe = routes.valid & ~safe

    # A valid connection can reuse established prerequisites as ordinary Plays.
    connected = valid & _any(routes.roles == 3, 1)
    normalize = connected[:, None] & routes.certified
    flags = jnp.where(normalize, jnp.uint32(1), routes.roles)
    flags |= routes.conditional.astype(jnp.uint32) << jnp.uint32(2)
    flags |= (progress.promises & ~normalize).astype(jnp.uint32) << jnp.uint32(3)
    flags |= (routes.independent | normalize).astype(jnp.uint32) << jnp.uint32(4)
    valid, evidence = _qualifications(facts, row, routes, flags, valid, saved,
                                      progress.waits)
    summary = valid.astype(jnp.uint32) | (routes.giver.astype(jnp.uint32) << jnp.uint32(1))
    summary |= routes.possible.astype(jnp.uint32) << jnp.uint32(2)
    summary |= completed.astype(jnp.uint32) << jnp.uint32(3)
    summary |= unsafe.astype(jnp.uint32) << jnp.uint32(4)
    summary |= evidence.astype(jnp.uint32) << jnp.uint32(10)
    required, flags, windows, waiting = _attach(
        summary, delayed, routes.masks, flags, routes.windows, progress.waits)
    established, windows = _established(facts, row, required, flags, windows)
    summary |= established.astype(jnp.uint32) << jnp.uint32(11)

    # Output register padding has unique private positions, never aliases.
    index = row, jnp.arange(8)[:, None], jnp.arange(4)[None, :]
    status[row, jnp.arange(8)] = summary
    masks[index] = required
    stages[index] = flags
    cards[index] = windows
    for output, value in zip(waits, waiting):
        output[index] = value


def admit(facts, identities, saved, votes, refined, active=None):
    """Apply original safety, then reuse the ordinary qualification producer.

    Args:
        facts: Existing immutable observer inputs.
        identities: Original ascending selected identities.
        saved: Existing Save masks.
        votes: Clued and blind flags plus ordered candidate windows.
        refined: New ordinary permission flags from those same windows.
        active: Optional game mask for training questions.

    Returns:
        The existing final routes and all permission summaries.
    """
    # All original cards keep the same position through admission.
    rows = identities.shape[0]
    summary = jax.ShapeDtypeStruct((rows, 8), jnp.uint32)
    stage = jax.ShapeDtypeStruct((rows, 8, 4), jnp.uint32)
    run = pl.pallas_call(
        _kernel, out_shape=(summary,) + (stage,) * 8,
        grid=(rows,), name="hsm_route_admission",
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    outputs = run(facts, identities, saved, votes, active)
    status, masks, flags, windows, *waiting = (value[:, :5] for value in outputs)
    identity = jnp.minimum(identities, 24).astype(jnp.int8)
    bits = jnp.uint32(1) << identity.astype(jnp.uint32)
    unsafe = provenance.union(jnp.where((status & 16) != 0, bits, 0), 1)
    order = jnp.arange(5, dtype=jnp.uint32)
    candidates = ((windows[..., None] >> (order * 6)) & 63).astype(jnp.int32) - 1
    empty = jnp.zeros_like(identity, jnp.bool_)
    lanes = connection_rules.Lane(
        identity, (status & 1) != 0, (status & 2) != 0, masks,
        (flags & 3).astype(jnp.uint8), candidates.astype(facts.cards.dtype),
        (flags & 4) != 0, (flags & 8) != 0, (status & 1024) != 0,
        (flags & 16) != 0, (status & 4) != 0, refined != 0,
        empty, jnp.full_like(identity, -1, jnp.int32), None, empty, empty,
        jnp.stack(waiting, axis=-1))
    return _final_answers(lanes, bits, status, unsafe)
