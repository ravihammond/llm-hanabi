"""Project all compatible original readings in one GPU program per owner."""

from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import pallas_backend
from . import duplicates, hsm_types, owner_stage, record_geometry, round_kernel
from .matching_kernel import union


class _Frame(NamedTuple):
    """Give each numerical owner a private, immutable reader frame."""

    targets: jax.Array
    support: jax.Array
    cards: jax.Array
    bits: jax.Array
    owned: jax.Array
    hidden: jax.Array
    ground: jax.Array
    original: jax.Array
    dead: jax.Array
    playable: jax.Array
    qualified: tuple
    raw: jax.Array
    dependencies: jax.Array
    proof: jax.Array
    closure: object
    slots: jax.Array
    occupied: jax.Array
    strong: jax.Array


class _Ledger(NamedTuple):
    """Keep shared physical records in their original observer frame."""

    focus: jax.Array
    accepted: jax.Array
    interpreted: jax.Array
    retired: jax.Array
    labels: jax.Array
    saves: object
    geometry: object
    touches: jax.Array
    beliefs: jax.Array
    strength: jax.Array
    masks: jax.Array
    reserved: jax.Array
    members: jax.Array


class _Queue(NamedTuple):
    """Locate an owner's original groups and closed local alternatives."""

    games: jax.Array
    observers: jax.Array
    keep: jax.Array
    counts: jax.Array
    settled: jax.Array | None
    feasible: jax.Array
    order: jax.Array | None = None
    withheld: jax.Array | None = None


class _Hand(NamedTuple):
    """Expose just the four positions requested from the full reader frame."""

    positions: jax.Array
    cards: jax.Array
    support: jax.Array
    ground: jax.Array
    owned: jax.Array
    pair: jax.Array
    repeated: jax.Array
    last_copy: jax.Array


class _Group(NamedTuple):
    """Read the original five Plays followed by the five stage-free Saves."""

    index: tuple
    local: tuple
    focus: jax.Array
    present: jax.Array
    ground: jax.Array
    accepted: jax.Array
    play: jax.Array
    alive: jax.Array
    retired: jax.Array
    allowed: jax.Array
    identity: jax.Array
    kind: jax.Array
    labels: jax.Array
    possible: jax.Array
    domains: jax.Array
    pending: jax.Array
    historical: jax.Array


class _Evidence(NamedTuple):
    """Separate hidden membership from the complete transitive reader proof."""

    low: jax.Array
    high: jax.Array
    hidden: jax.Array


class _Stages(NamedTuple):
    """Keep the current stage and all original requirements of each Play."""

    role: jax.Array
    mask: jax.Array
    conditional: jax.Array
    pending: jax.Array
    current: jax.Array
    flags: jax.Array
    cursor: jax.Array


class _Votes(NamedTuple):
    """Share remaining response positions and qualification across the laws."""

    names: jax.Array
    ready: jax.Array
    certain: jax.Array
    covered: jax.Array
    target: jax.Array
    blocker: jax.Array


class _Certificate(NamedTuple):
    """Hold the cheapest original reader proof for every claimed identity."""

    word: jax.Array
    low: jax.Array
    high: jax.Array


class _Result(NamedTuple):
    """Carry the owner's accumulated permissions in original record order."""

    roles: jax.Array
    ready: jax.Array
    conditions: jax.Array
    certificate: _Certificate
    factual: tuple
    domains: jax.Array
    meanings: jax.Array
    withdrawn: jax.Array
    receiver: tuple
    beliefs: jax.Array
    excluded: jax.Array
    permitted: jax.Array


def _any(flags, axis):
    """Check whether any original lane passed its gate."""
    # The pinned Triton backend supports integer reductions over register lanes.
    return union(flags.astype(jnp.uint32), axis) != 0


def _bit(index):
    """Represent a current position or identity by its single membership bit."""
    # A padded lane cannot use its arbitrary in-range bit to claim an identity.
    return jnp.uint32(1) << (index & 31).astype(jnp.uint32)


def _pin_domains(frame, ledger, row, hand, group):
    """Apply all consequences of a direct pin after ruling out propagation.

    Args:
        frame: Original capacity and strong usefulness facts.
        ledger: Stable focus positions shared by all owners.
        row: Current modeled owner.
        hand: The four cards receiving owner roles.
        group: Original alternatives compatible with the focus.

    Returns:
        Exact target words after the one possible exclusion.
    """
    # Independent receiver interpretations never publish nonfocus permissions.
    focus = hand.cards == group.focus
    words = jnp.where(group.accepted, hand.support, hand.ground)
    # The focus's physical position is shared between its compatible readings.
    card = jnp.maximum(ledger.geometry.focus_position[group.index].astype(jnp.int32), 0)
    fresh = group.accepted & ~duplicates.singleton(frame.support[row, card])
    strong = frame.strong[row, hand.positions] & frame.strong[row, card]
    charge = jnp.where(strong, ~frame.dead[row], 0)
    qualified = jnp.where(group.allowed, group.identity, 0)
    denied = qualified[:, None] & (hand.last_copy | charge)
    changed = jnp.where(fresh & ~duplicates.singleton(words), words & ~denied, words)
    return jnp.where(focus, words & group.identity[:, None], changed)


def _group(frame, ledger, queue, row, hand, slot):
    """Gather one chronological group's lane facts and current focus.

    Args:
        frame: Immutable owner premises.
        ledger: Original physical records and packed route geometry.
        queue: Original owner and observer positions.
        row: Numerical owner being projected.
        hand: Four requested positions.
        slot: Original chronological group number.

    Returns:
        Ten original readings and a flag for an exact direct answer.
    """
    # Every padded register reads a real position, then loses its vote.
    key = queue.games[row], queue.observers[row], slot
    lanes = jnp.arange(16)
    play = lanes < 5
    original = jnp.minimum(jnp.where(play, lanes, lanes - 5), 4)
    index = (*key, original)
    packed = ledger.geometry.program.lane_words[index].astype(jnp.uint32)
    saved = ledger.saves.identities[index].astype(jnp.int32)
    identity = jnp.where(play, (packed & 255).astype(jnp.int32), saved)
    identity = jnp.where((identity >= 0) & (identity < 25), _bit(identity), 0)
    alive = jnp.where(play, (packed & 256) != 0, ledger.saves.alive[index])
    retired = jnp.where(play, (packed & 512) != 0, ledger.saves.retired[index])
    allowed = ~play | ((packed & 1024) != 0)
    kind = jnp.where(play, 0, ledger.saves.kinds[index].astype(jnp.int32))

    # Original presence and owned focus are separate. A present foreign focus
    # can still authorize a connection, but never grants this hand a focus role.
    focus = ledger.focus[key].astype(jnp.int32)
    position = ledger.geometry.focus_position[key].astype(jnp.int32)
    ground = jnp.where(position >= 0, frame.ground[row, jnp.maximum(position, 0)], 0)
    accepted = ledger.accepted[key]
    card = jnp.maximum(position, 0)
    word = jnp.where(accepted, frame.support[row, card], ground)
    word = jnp.where(position >= 0, word, ledger.geometry.focus_public[key])
    possible = alive & (lanes < 10) & ((identity & word) != 0)
    # Only a possible Play can contribute a duty or a response. A prior
    # retired stage still names its original prefix for a side reservation.
    stages = (packed >> jnp.uint32(11)) & jnp.uint32(15)
    pending = jnp.where(play & possible, stages, 0)
    historical = play & ((packed & 32768) != 0)
    group = _Group(key, None, focus, position >= 0, ground, accepted,
                   play, alive & (lanes < 10), retired, allowed, identity, kind,
                   ledger.labels[index].astype(jnp.int32), possible, None, pending, historical)
    # A pin of a fixed accepted focus changes no card in a settled hand.
    # Rejected groups need only the focus itself. Each Grounded identity
    # already has a full physical matching that witnesses this exact pin.
    if queue.settled is None:
        return group, jnp.bool_(False)
    _, prefix, _ = record_geometry.lane_schedule(ledger.geometry, key, original)
    stage = possible & play & ((prefix > 0) | (pending != 0))
    stable = queue.settled[row]
    # Exclude the focus itself when it is the only two-choice card with
    # these faces. A different pair could start a further mandatory move.
    pair = jax.lax.population_count(word.astype(jnp.int32)) == 2
    hazard = jnp.where(pair, hand.repeated, hand.pair)
    choices = union(jnp.where(possible, identity, 0), 0)
    local = duplicates.singleton(word) | ((hazard & choices) == 0)
    simple = queue.feasible[row] & (position >= 0) & (~accepted | (stable & local))
    return group, (simple & ~_any(stage, 0)) | ~_any(possible, 0)


def _visit(frame, ledger, queue, row, hand, slot, previous):
    """Resolve only groups whose alternative interpretations can change a hand.

    Args:
        frame: Original physical and semantic support.
        ledger: Shared original clue history.
        queue: Current numerical owners and fixed-hand certificates.
        row: Owner processed by this program.
        hand: Four requested positions.
        slot: Original group index.
        previous: Chronological accumulation before this group.

    Returns:
        Updated roles, certificates and receiver decisions.
    """
    # Direct groups can bypass the full responder and local deduction pass.
    group, simple = _group(frame, ledger, queue, row, hand, slot)

    def direct():
        """Reuse the exact supported hand for a certified direct focus."""
        # Rejected readings cannot supply facts for other hand positions.
        domains = _pin_domains(frame, ledger, row, hand, group)
        resolved = group._replace(domains=domains)
        laws = _direct_laws(frame, ledger, row, hand, resolved, previous)
        return _merge(frame, ledger, row, hand, resolved, previous, laws)

    def connected():
        """Run every original restriction when a pin may change another card."""
        # A rejected reading starts again from Grounded support.
        current = frame
        if frame.closure is None:
            # Only a stage or an uncertified pin needs both concealed hands.
            scope = frame.qualified[0]
            reader = SimpleNamespace(scope=scope, support=frame.support, observer=queue.observers)
            levels = round_kernel._capacities(scope, row)
            closure = round_kernel._closure(reader, row, levels)
            current = frame._replace(closure=closure, occupied=closure.valid)
        local, possible = owner_stage.close(
            current, ledger, row, group.index, group.focus, group.accepted)
        pending = jnp.where(possible, group.pending, 0)
        resolved = group._replace(local=local, possible=possible, pending=pending)
        domains = owner_stage.domains(frame, row, resolved, hand.positions[None, :])
        resolved = resolved._replace(domains=domains)
        laws = _laws(frame, ledger, row, hand, resolved, previous)
        return _merge(frame, ledger, row, hand, resolved, previous, laws)

    return jax.lax.cond(simple, direct, connected)


def _proof(frame, ledger, row, key):
    """Retain every supplier's direct and transitive dependency words.

    Args:
        frame: Immutable owner reader and visibility facts.
        ledger: Original supplier membership, including passed candidates.
        row: Current owner index.
        key: Original game, observer and clue index.

    Returns:
        Two complete reader words and the all-hidden qualification.
    """
    # A replacement card cannot contribute to the original proof.
    slots = jnp.arange(32)
    position = jnp.minimum(slots, 19)
    low = ledger.geometry.supplier_bits[(*key, 0)]
    high = ledger.geometry.supplier_bits[(*key, 1)]
    first = frame.bits[row, position, 0]
    second = frame.bits[row, position, 1]
    member = (slots < 20) & (((first & low) | (second & high)) != 0)
    readers = _lookup(frame, row, position)[0][3]
    low |= union(jnp.where(member, _half(readers, 0), 0), 0)
    high |= union(jnp.where(member, _half(readers, 1), 0), 0)

    # A transitive visible reader also disqualifies hidden-copy guarantees.
    involved = ((first & low) | (second & high)) != 0
    visible = (frame.cards[row, position] >= 0) & ~frame.hidden[row, position]
    return _Evidence(low, high, ~_any((slots < 20) & involved & visible, 0))


def _stages(ledger, group):
    """Read the original four stages and the first still pending stage."""
    # Only the five Play alternatives can have suppliers or conditional pairs.
    key = (*group.index, jnp.minimum(jnp.arange(8), 4)[:, None], jnp.arange(4)[None, :])
    code = ledger.geometry.program.stage_words[key].astype(jnp.uint32)
    play = jnp.arange(8)[:, None] < 5
    role = jnp.where(play, (code & 255).astype(jnp.int32), 0)
    conditional = play & ((code & 256) != 0)
    pending = play & ((code & 1536) == 0)
    current = jnp.min(jnp.where(pending & (role != 0), jnp.arange(4), 4), axis=1)
    flags = ledger.geometry.routes.flags[key].astype(jnp.uint32)
    cursor = ledger.geometry.program.window_words[key].astype(jnp.uint32) >> jnp.uint32(8)
    return _Stages(role, ledger.geometry.program.stage_identity_masks[key], conditional,
                   pending, current, flags, cursor)


def _half(words, index):
    """Select one of the two evidence words already held in registers."""
    # The pinned GPU backend supports this vote on arbitrary register axes.
    return union(jnp.where(jnp.arange(2) == index, words, 0), words.ndim - 1)


def _lookup(frame, row, position):
    """Qualify only the cards requested by this particular supplier test.

    Args:
        frame: Current owner evidence and immutable source facts.
        row: Numerical owner position.
        position: Card slots from the original response or proof program.

    Returns:
        Permissions for those specific cards and their unconditioned words.
    """
    # Ordinary direct foci never consult a supplier qualification at all.
    if len(frame.qualified) == 2:
        from . import projection_gate
        return projection_gate.qualify(frame, row, position)

    def select(field):
        """Project the existing fallback qualifications into card order."""
        # Dependencies and masks use the same original coordinate.
        if field.ndim == 2:
            return field[row, position]
        return field[row, position[..., None], jnp.arange(2)]

    return tuple(select(field) for field in frame.qualified), frame.original[row, position]


def _qualified(group, stages, evidence, facts):
    """Test the independent supplier and visible-copy rules for an attempt.

    Args:
        group: This clue's original focus.
        stages: Original requirements.
        evidence: Dependencies of this group's proposed useful guarantee.
        facts: Qualified supplier and visible copy evidence for the attempt.

    Returns:
        Qualification for hidden supply and coverage by a visible copy.
    """
    # A lane's own focus-dependent Finesse pin cannot supply its prerequisite.
    known, promised, playable, _, pooled, footprint, visible, dependencies = facts
    low = _half(footprint, 0)
    high = _half(footprint, 1)
    dependent = jnp.where(group.focus < 32, low, high) & _bit(group.focus)
    independent = (group.focus < 0) | (dependent == 0)
    certain = known | jnp.where(independent, pooled, 0)
    qualified = ((certain & stages.mask) != 0) | promised
    qualified |= ((stages.role == 1) & playable) | (stages.role == 2)

    # A copy credited to an outside target cannot be charged twice.
    outside = _half(dependencies, 0) & ~evidence.low
    outside |= _half(dependencies, 1) & ~evidence.high
    return qualified, (outside == 0) & ((visible & stages.mask) != 0)


def _first(words):
    """Extract the first eight lane registers while preserving each word."""
    # The original Plays are in the first five slots. All remaining votes
    # in this half are masked by stage membership before leaving the warp.
    lanes = words.reshape((2, 8) + words.shape[1:])
    first = (jnp.arange(2) == 0).reshape((2,) + (1,) * words.ndim)
    return jnp.max(jnp.where(first, lanes.astype(jnp.int32), 0), axis=0).astype(words.dtype)


def _extend(values, empty=0):
    """Rejoin the stage-free Save lanes for cross-alternative votes."""
    # Every stage calculation occupies a single warp. Later unanimity and
    # useful promises also depend on the five surviving Save alternatives.
    active = (jnp.arange(2) == 0).reshape((2,) + (1,) * values.ndim)
    return jnp.where(active, values[None], empty).reshape((16,) + values.shape[1:])


def _votes(frame, ledger, row, group, stages, evidence):
    """Share all remaining attempt checks between duties and conditions.

    Args:
        frame: Original owner premises.
        ledger: Prepared physical candidate positions.
        row: Numerical owner for this program.
        group: Original compatibility and focus identity.
        stages: Original roles, masks and lifetimes.
        evidence: Readers behind this group's useful-copy promise.

    Returns:
        Position bits for duties, first responses, pair witnesses and supply.
    """
    # Preserve the original response order even when there are holes.
    lanes = jnp.minimum(jnp.arange(8), 4)[:, None]
    local = tuple(_first(words) for words in group.local)
    key = (*group.index, lanes, jnp.arange(4)[None, :])
    names = ready = jnp.zeros_like(stages.mask)
    last = previous = jnp.full_like(stages.role, -1)
    invalid = covered = jnp.zeros_like(stages.pending)
    # Only occupied positions can affect current stage votes. A single
    # survivor after a passed response still uses its original slot.
    active = stages.pending & ((stages.role != 0) | stages.conditional)
    active &= _first(group.possible)[:, None]
    members = union(union(jnp.where(active, stages.flags & 15, 0), 1), 0)

    def cast(_, ballots):
        """Vote once for the next original position in every live window."""
        # Reuse each supplier's proof and readiness before moving forward.
        remaining, names, ready, last, previous, invalid, covered = ballots
        bit = remaining & (jnp.uint32(0) - remaining)
        attempt = jax.lax.population_count((bit - jnp.uint32(1)).astype(jnp.int32))
        position = ledger.geometry.routes.positions[(*key, attempt)].astype(jnp.int32)
        # A Save has no active supplier. Only the five Plays can ask for
        # candidate evidence, and their visible domains have no focus pin.
        slot = frame.slots[row, position]
        domain = jnp.where(group.accepted, frame.support[row, position],
                           frame.ground[row, position])
        for index, words in enumerate(local):
            domain = jnp.where(slot == index, words[:, None], domain)
        outer = frame.hidden[row, position] & ~frame.owned[row, position]
        outer &= frame.cards[row, position] != group.focus
        facts, prior = _lookup(frame, row, position)
        original = jnp.where(outer & stages.conditional, prior, domain)
        member = (stages.flags & bit) != 0
        matches = member & ((original & stages.mask) != 0)
        qualified, visible = _qualified(group, stages, evidence, facts)
        covered |= matches & visible

        # A passed original still counts toward an already covered copy.
        # Only the remaining window contributes names and readiness.
        responding = matches & (stages.cursor <= attempt)
        invalid |= responding & ~qualified
        names |= jnp.where(responding, _bit(position), 0)
        safe = (domain != 0) & ((domain & ~stages.mask) == 0)
        ready |= jnp.where(responding & (last < 0) & safe, _bit(position), 0)
        previous = jnp.where(responding, last, previous)
        last = jnp.where(responding, position, last)
        return remaining ^ bit, names, ready, last, previous, invalid, covered

    count = jax.lax.population_count(members.astype(jnp.int32))
    initial = members, names, ready, last, previous, invalid, covered
    _, names, ready, last, previous, invalid, covered = jax.lax.fori_loop(0, count, cast, initial)

    # An open conditional window still contributes its ordered blocker pair.
    active = stages.pending & (stages.role != 0)
    valid = active & (~stages.conditional | (previous < 0))
    current = stages.current[:, None] == jnp.arange(4)
    certain = valid & (last >= 0) & ~invalid
    return _Votes(jnp.where(valid, names, 0), jnp.where(valid & current, ready, 0),
                  certain, covered, last, previous)


def _conditions(frame, row, hand, group, stages, votes):
    """Keep conditional pairs unanimous across every compatible original.

    Args:
        frame: Immutable support and visible facts.
        row: Current owner.
        hand: Requested card positions.
        group: Playing and saving alternatives.
        stages: Pending conditional windows.
        votes: Last two compatible positions per original stage.

    Returns:
        The four final existence flags for this group.
    """
    # A conditional pair needs a surviving blocker and an actual supplier.
    active = stages.pending & stages.conditional & (votes.blocker >= 0)
    active &= group.present & _first(group.allowed & group.possible)[:, None]
    active &= frame.cards[row, jnp.maximum(votes.target, 0)] != group.focus
    active &= group.accepted

    # Each valid pair originated in one of the first twenty Play stages.
    # Iterate exactly those positions that can affect this particular hand.
    # There are no current stages in Save alternatives or register padding.
    positions = jnp.arange(8)[:, None] * 4 + jnp.arange(4)[None, :]
    active &= _any(votes.target[:, :, None] == hand.positions, 2)
    slots = union(union(jnp.where(active, _bit(positions), 0), 1), 0)

    def pairs(_, carry):
        """Check the exact target and blocker against every possible sibling."""
        # This stage contributes one candidate pair. Retain the original
        # universal condition across sibling domains, including empty claims.
        remaining, result = carry
        bit = remaining & (jnp.uint32(0) - remaining)
        here = active & (_bit(positions) == bit)
        target = jnp.max(jnp.max(jnp.where(here, votes.target, 0), 1), 0)
        blocker = jnp.max(jnp.max(jnp.where(here, votes.blocker, 0), 1), 0)
        same = active & (votes.target == target) & (votes.blocker == blocker)
        words = _extend(union(jnp.where(same, stages.mask, 0), 1))
        bad = jnp.where(group.possible[:, None], group.domains & ~words[:, None], 0)
        live = hand.support & ~frame.dead[row] & ~union(bad, 0)
        paired = (union(words, 0) != 0) & (live != 0)
        return remaining ^ bit, result | ((hand.positions == target) & paired)

    count = jax.lax.population_count(slots.astype(jnp.int32))
    initial = slots, jnp.zeros((4,), jnp.bool_)
    return jax.lax.fori_loop(0, count, pairs, initial)[1]


def _claims(frame, row, group, stages, votes, evidence):
    """Intersect useful-copy promises while retaining visible fallbacks.

    Args:
        frame: Current publicly retired identities.
        row: Current numerical owner.
        group: Compatible Play and Save readings.
        stages: Original supplier identities.
        votes: Qualified candidates and pre-cursor visible coverage.
        evidence: Full certificate and hidden membership.

    Returns:
        Common surviving useful-copy identity word.
    """
    # A visible fallback is the sole exception to an all-hidden proof.
    dead = frame.dead[row]
    active = stages.pending & (stages.role != 0) & ~_first(group.retired)[:, None]
    active &= duplicates.singleton(stages.mask) & ((stages.mask & dead) == 0)
    active &= group.present
    named = active & votes.certain & evidence.hidden
    fallback = active & ((stages.flags & 128) != 0) & ~votes.covered
    fallback &= stages.mask < _first(group.identity)[:, None]
    fallback &= _first(group.possible & group.allowed & group.accepted)[:, None]
    lower = union(jnp.where(fallback, stages.mask, 0), 1)
    promised = _extend(lower | union(jnp.where(named, stages.mask, 0), 1))
    promised |= jnp.where(~group.retired & group.present, group.identity, 0)

    # A possible unqualified Play is still a counterexample to unanimity.
    words = jnp.where(group.allowed, promised & ~dead, 0)
    common = ~union(jnp.where(group.possible, ~words, 0), 0)
    allowed = jnp.where(evidence.hidden, jnp.uint32(hsm_types.FULL_IDENTITY_MASK), union(lower, 0))
    return jnp.where(_any(group.possible, 0) & group.accepted, common & allowed, 0)


def _merge_claim(previous, claim, evidence):
    """Keep the first shortest proof in original SIDE then GROUP order.

    Args:
        previous: Earlier guarantees including independent reservations.
        claim: New common guarantee for this original group.
        evidence: Complete original reader proof.

    Returns:
        The same identities and proof words as the ordered reduction.
    """
    # Count both words as signed operands for the pinned Triton instruction.
    bits = _bit(jnp.arange(32))
    cost = jax.lax.population_count(evidence.low.astype(jnp.int32))
    cost += jax.lax.population_count(evidence.high.astype(jnp.int32))
    prior = jax.lax.population_count(previous.low.astype(jnp.int32))
    prior += jax.lax.population_count(previous.high.astype(jnp.int32))
    take = ((claim & bits) != 0) & (((previous.word & bits) == 0) | (cost < prior))
    return _Certificate(previous.word | claim,
                        jnp.where(take, evidence.low, previous.low),
                        jnp.where(take, evidence.high, previous.high))


def _focus_plays(group, stages, ready, focus, playable):
    """Classify ready, blocking and optional waiting focus interpretations.

    Args:
        group: Original Play and Save compatibility.
        stages: Original first pending stages.
        ready: Local ready Play words before the universal check.
        focus: Requested positions naming this focus.
        playable: Currently playable public ranks.

    Returns:
        Three separate four-card permission words.
    """
    # Pair a higher conditional Finesse with a ready lower reading using
    # the original record label and pending stage.
    active = group.play & ~group.retired
    ready = group.domains & jnp.where(active[:, None], ready & playable, 0)
    current = jnp.arange(4) == stages.current[:, None]
    conditional = current & (stages.role == 3) & stages.conditional
    required = _extend(union(jnp.where(conditional, stages.mask, 0), 1))
    qualified = group.possible & group.allowed & active & (required != 0)
    responding = union(jnp.where(focus[None, :], ready, 0), 1)
    lower = qualified & (group.identity == required) & ((responding & required) != 0)
    key = _bit(jnp.minimum(group.labels * 4 + _extend(stages.current, 4), 31))
    paired = union(jnp.where(lower, key, 0), 0)
    retry = qualified & (group.identity != required) & ((paired & key) != 0)
    prompt = _extend(_any(stages.pending & (stages.role == 2), 1), False)
    waiting = active & (retry | prompt)

    # Retired readings and Saves remain blockers within a current group.
    current_group = _any(group.alive & ~group.retired, 0)
    include = group.possible[:, None] & focus[None, :] & current_group
    unready = group.domains & ~ready
    return (union(jnp.where(include, ready, 0), 0),
            union(jnp.where(include & ~waiting[:, None], unready, 0), 0),
            union(jnp.where(include & waiting[:, None], unready, 0), 0))


def _focus_roles(group, focus, only, support):
    """Collapse each surviving role onto its single requested focus position.

    Args:
        group: Compatible and retired readings for this focus.
        focus: Requested physical slots holding this focus.
        only: Factual alternative domains, zero on incompatible readings.
        support: Original hand words when a factual alternative survived.

    Returns:
        All focus roles plus unopposed alternatives on every other position.
    """
    # Each surviving focus was pinned before closure. Closure can reject it,
    # but any surviving pin still has exactly that one original identity.
    live = group.possible & group.accepted & ~group.retired
    named = jnp.where(live, group.identity, 0)
    channels = jnp.arange(8)
    roles = union(jnp.where(group.kind[:, None] == channels, named[:, None], 0), 0)
    absent = support & ~union(only, 0)
    return jnp.where(focus[:, None], roles, absent[:, None])


def _role_words(group, kind, names, focus, only, support):
    """Read the three possible stage roles without expanding all eight channels.

    Args:
        group: Current original focus and all sibling readings.
        kind: Play, Prompt or Finesse per stage and owner slot.
        names: Identities named by the current stage and slot.
        focus: Slots holding the original focus.
        only: Domain contributed by every surviving accepted alternative.
        support: Current owner support if any accepted reading survives.

    Returns:
        Eight padded role words for each requested position.
    """
    # Direct focus facts include Saves. No supplier stage can name a Save.
    # A nonfocus identity absent from all readings still passes every veto,
    # including a channel with no original stage. Preserve that case first.
    channels = jnp.arange(8)
    roles = _focus_roles(group, focus, only, support)

    # A focus combines all positive readings. Elsewhere a single negative
    # reading is enough to veto a role for that specific supported identity.
    for channel in range(3):
        local = _extend(union(jnp.where(kind == channel, names, 0), 1))
        positive = union(only & local, 0)
        common = support & ~union(only & ~local, 0)
        accepted = jnp.where(focus, positive, common)
        roles |= jnp.where(channels[None, :] == channel, accepted[:, None], 0)
    return roles


def _ready_words(kind, replies, immediate, possible, only, support):
    """Qualify the unique current duty before publishing its response channel.

    Args:
        kind: Named channel per original stage.
        replies: Playable identities from first compatible responses.
        immediate: Focused Play identities with no pending stage.
        possible: Surviving accepted alternative flags.
        only: Domains of surviving accepted alternatives.
        support: Supported owner words if an accepted reading survives.

    Returns:
        Unanimous responses and the original pre-unanimity Play identities.
    """
    # A reply comes from one current stage or an immediate Play after every
    # stage. These cases are disjoint, so each sibling votes for at most one
    # channel. A silent or differently named sibling vetoes the entire vote.
    voted = _extend(union(jnp.where(replies != 0, _bit(kind), 0), 1))
    voted |= (immediate != 0).astype(jnp.uint32)
    common = ~union(jnp.where(possible[:, None], ~voted, 0), 0)
    local = immediate | _extend(union(replies, 1))
    allowed = support & ~union(only & ~local, 0)
    ready = (common[:, None] & _bit(jnp.arange(4))[None, :]) != 0
    play = jnp.where((voted & 1) != 0, local, 0)
    return jnp.where(ready, allowed[:, None], 0), play


def _roles(frame, row, hand, group, stages, votes, previous):
    """Apply the original per-lane role, response and replacement laws.

    Args:
        frame: Immutable owner premises and playable ranks.
        row: Current numerical owner.
        hand: Requested card positions and support words.
        group: Original alternative domains and roles.
        stages: Pending stage roles.
        votes: Compatible and immediately ready original candidates.
        previous: Contributions from earlier original groups.

    Returns:
        Updated roles, responses and this group's original focus permissions.
    """
    # A focus card always names a Play even when it serves as a fallback.
    focus = hand.cards == group.focus
    kind = jnp.where(focus, 0, stages.role[:, :, None] - 1)
    enabled = group.present & _first(group.allowed)[:, None, None]
    member = enabled & ((votes.names[:, :, None] & _bit(hand.positions)) != 0)
    first = enabled & ((votes.ready[:, :, None] & _bit(hand.positions)) != 0)
    names = jnp.where(member, stages.mask[:, :, None], 0)
    replies = jnp.where(first, stages.mask[:, :, None] & frame.playable[row], 0)

    # A current Play names the original focus, and a Save its own class.
    active = group.possible & ~group.retired
    original = jnp.where(active[:, None] & focus, group.identity[:, None], 0)
    now = group.play & (_extend(stages.current, 4) == 4)
    immediate = jnp.where(now[:, None], original, 0)
    possible = group.possible & group.accepted
    only = jnp.where(possible[:, None], group.domains, 0)
    support = jnp.where(_any(possible, 0), hand.support, 0)
    roles = _role_words(group, kind, names, focus, only, support)
    ready, play = _ready_words(kind, replies, immediate, possible, only, support)
    plays = _focus_plays(group, stages, play, focus, frame.playable[row])

    # An accepted focused Play clears only older Prompt and Finesse entries.
    replaced = union(jnp.where(jnp.arange(8) == 0, roles, 0), 1)
    clear = jnp.where(focus, replaced, 0)[:, None]
    roles |= previous.roles & ~jnp.where((jnp.arange(8) == 1) | (jnp.arange(8) == 2), clear, 0)
    ready |= previous.ready & ~jnp.where((jnp.arange(4) == 1) | (jnp.arange(4) == 2), clear, 0)
    return roles, ready, plays

def _meaning(frame, row, group):
    """Collect original receiver words, roles and common side reservations.

    Args:
        frame: Publicly dead identities.
        row: Current numerical owner.
        group: Surviving original meanings.

    Returns:
        Surviving domain, four focus roles and one common reservation.
    """
    # Keep rejected Play meanings even if their suppliers cannot prove a copy.
    words = union(jnp.where(group.possible, group.identity, 0), 0) & group.ground
    active = group.possible & ~group.retired
    kind = jnp.where(group.play, 0, group.kind - 2)
    named = active[:, None] & (kind[:, None] == jnp.arange(4))
    roles = union(jnp.where(named, group.identity[:, None], 0), 0)
    roles &= group.ground & ~frame.dead[row]

    # Prefix reservations span exactly the same color through the focus.
    ordinal = jax.lax.population_count((group.identity - jnp.uint32(1)).astype(jnp.int32))
    prefix = (group.identity << jnp.uint32(1)) - _bit(5 * (ordinal // 5))
    accounted = jnp.where(group.historical, prefix, group.identity)
    accounted = jnp.where(group.allowed, accounted, 0)
    surviving = group.alive & group.possible
    full = jnp.uint32(hsm_types.FULL_IDENTITY_MASK)
    common = full & ~union(jnp.where(surviving, ~accounted, 0), 0)
    reserve = group.accepted & group.present & (union(roles, 0) != 0)
    return words, roles, jnp.where(reserve & (common != full), common, 0)


def _sides(ledger, hand, key, reservation):
    """Retain independent touched-card identities beside reversible exclusions.

    Args:
        ledger: The physical group's touch strength and belief history.
        hand: Current owner slots and Grounded identities.
        key: Original game, observer and group.
        reservation: Common identities from the current accepted focus.

    Returns:
        Beliefs, proposed exclusions and independent permitted identities.
    """
    # A replacement draw never inherits a removed card's positive touch.
    accepted = ledger.accepted[key]
    indices = jnp.arange(4)
    touched = ledger.touches[key[0], key[2], indices].astype(jnp.int32)
    here = hand.owned[:, None] & (hand.cards[:, None] == touched) & (touched >= 0)
    interpreted = ledger.interpreted[key]
    beliefs = ledger.beliefs[(*key, indices)]
    strength = ledger.strength[(*key, indices)]
    masks = ledger.masks[(*key, indices)]
    positive = jnp.where(accepted | interpreted, beliefs, 0)
    positive |= jnp.where(accepted & (strength != 0), masks, 0)
    positive = union(jnp.where(here, positive, 0), 1)

    # Only independent positive contributions can release an exclusion.
    added = jnp.where(interpreted & ~accepted, positive & hand.ground, 0)
    reserved = jnp.where(hand.cards != ledger.focus[key], reservation, 0)
    return added, positive & reserved, positive & ~reserved


def _merge(frame, ledger, row, hand, group, previous, laws):
    """Keep factual and rejected readings separate in chronological order.

    Args:
        frame: Immutable owner premises.
        ledger: Original retained clues.
        row: Numerical owner.
        hand: Requested positions.
        group: Current clue and possible alternatives.
        previous: Earlier owner results.
        laws: Current updated roles, conditions, proof and focus plays.

    Returns:
        Accumulated owner facts after this group.
    """
    # A conflicting intersection permanently withdraws a receiver meaning.
    words, meanings, reservation = _meaning(frame, row, group)
    live = ledger.interpreted[group.index] & ~group.accepted & ~ledger.retired[group.index]
    here = live & hand.owned & (hand.cards == group.focus) & (words != 0)
    before = previous.domains
    joined = jnp.where(before != 0, before & words, words)
    conflict = here & (before != 0) & (joined == 0)
    withdrawn = previous.withdrawn | conflict
    domains = jnp.where(withdrawn, 0, jnp.where(here, joined, before))
    meanings = (previous.meanings | jnp.where(here[:, None], meanings, 0)) & domains[:, None]

    # The latest rejection owns its own play permission. Accepted facts
    # accumulate separately and never borrow a rejected group's evidence.
    roles, ready, conditions, certificate, plays = laws
    factual = tuple(old | jnp.where(group.accepted, new, 0)
                    for old, new in zip(previous.factual, plays))
    receiver = tuple(jnp.where(here, new, old) & domains
                     for old, new in zip(previous.receiver, plays))
    added, exclude, allow = _sides(ledger, hand, group.index, reservation)
    sides = previous.beliefs | added, previous.excluded | exclude, previous.permitted | allow
    return _Result(roles, ready, previous.conditions | conditions, certificate,
                   factual, domains, meanings, withdrawn, receiver, *sides)


def _shared_side(frame, ledger, row, key, previous):
    """Evaluate every positive reservation under one original witness pair.

    Args:
        frame: Final numerical hand and original literal domains.
        ledger: Shared original side reservations and their single proof.
        row: Current owner receiving the reservation.
        key: Game, observer and original clue.
        previous: Cheapest earlier proof per identity.

    Returns:
        Updated reservation certificates.
    """
    # All four slots name exactly the same original cards, so visibility
    # and eligible domains are properties of this group as a whole.
    low, high = (ledger.members[(*key, half)] for half in range(2))
    cards, real = round_kernel._coordinates()
    selected = low & frame.bits[row, cards, 0]
    selected |= high & frame.bits[row, cards, 1]
    member = real & (selected != 0) & (frame.cards[row, cards] >= 0)
    eligible = ~_any(member & ~frame.hidden[row, cards], 0)
    original = frame.raw[row, cards] & frame.ground[row, cards]
    possible = union(jnp.where(member, original, 0), 0)
    low |= union(jnp.where(member, frame.dependencies[row, cards, 0], 0), 0)
    high |= union(jnp.where(member, frame.dependencies[row, cards, 1], 0), 0)
    masks = union(ledger.reserved[(*key, jnp.arange(4))], 0)
    words = jnp.where(eligible, masks & possible & ~frame.dead[row], 0)
    return _merge_claim(previous, words, _Evidence(low, high, True))


def _reserved(frame, ledger, row, key, previous):
    """Compare all side proofs from this clue in the original touch order.

    Args:
        frame: Owner visibility, literal domains and original dependencies.
        ledger: Frozen side reservations and original members.
        row: Numerical owner.
        key: Shared game, observer and group.
        previous: Earliest least-dependent proof per identity so far.

    Returns:
        Side coverage with the best independent proof of each identity.
    """
    # All reserved sides share one proof, so test the physical hand once.
    if len(ledger.members.shape) == 4:
        return _shared_side(frame, ledger, row, key, previous)
    touches = jnp.arange(4)
    low = ledger.members[(*key, touches, 0)]
    high = ledger.members[(*key, touches, 1)]
    slots = jnp.arange(32)
    positions = jnp.minimum(slots, 19)
    member = low[:, None] & frame.bits[row, positions, 0]
    member |= high[:, None] & frame.bits[row, positions, 1]
    held = (slots < 20) & (frame.cards[row, positions] >= 0)
    member = (member != 0) & held
    eligible = _any(member, 1) & ~_any(member & ~frame.hidden[row, positions], 1)
    original = frame.raw[row, positions] & frame.ground[row, positions]
    possible = union(jnp.where(member, original, 0), 1)
    low |= union(jnp.where(member, frame.dependencies[row, positions, 0], 0), 1)
    high |= union(jnp.where(member, frame.dependencies[row, positions, 1], 0), 1)
    masks = ledger.reserved[(*key, touches)]
    words = jnp.where(eligible, masks & possible & ~frame.dead[row], 0)

    # At equal reader counts a lower original slot wins within one group.
    cost = jax.lax.population_count(low.astype(jnp.int32))
    cost += jax.lax.population_count(high.astype(jnp.int32))
    priority = cost * 4 + touches
    use = (words[:, None] & _bit(slots)) != 0
    first = jnp.min(jnp.where(use, priority[:, None], 512), axis=0)
    chosen = first == priority[:, None]
    low = union(jnp.where(chosen, low[:, None], 0), 0)
    high = union(jnp.where(chosen, high[:, None], 0), 0)
    return _merge_claim(previous, union(words, 0), _Evidence(low, high, True))


def _initial(frame, ledger, queue, row, hand, side):
    """Read each independent side packet once before the first group claim.

    Args:
        frame: Owner's immutable current cards and reader support.
        ledger: Shared original touch and reservation evidence.
        queue: Location of each job in the original batch.
        row: Numerical owner.
        hand: Requested targets.
        side: Two chronological bitsets of owner-specific contributions.

    Returns:
        Initial projection including the original SIDE priority.
    """
    # Each owner traverses only the independent groups it can actually use.
    reserve, touch = side
    low = reserve[row, 0] | touch[row, 0]
    high = reserve[row, 1] | touch[row, 1]
    size = jax.lax.population_count(low.astype(jnp.int32))
    size += jax.lax.population_count(high.astype(jnp.int32))
    empty = jnp.zeros((4,), jnp.uint32)
    zero = jnp.zeros((32,), jnp.uint32)
    start = _Certificate(jnp.uint32(0), zero, zero)

    def collect(_, carry):
        """Consume the earliest remaining group in either side channel."""
        # Group 32 follows group 31 even when only one word has any entries.
        low, high, proof, beliefs, permitted = carry
        upper = low == 0
        remaining = jnp.where(upper, high, low)
        lowest = remaining & (jnp.uint32(0) - remaining)
        slot = jax.lax.population_count((lowest - jnp.uint32(1)).astype(jnp.int32))
        word = upper.astype(jnp.int32)
        key = queue.games[row], queue.observers[row], word * 32 + slot
        supplied = (jnp.where(upper, reserve[row, 1], reserve[row, 0]) & lowest) != 0
        touched = (jnp.where(upper, touch[row, 1], touch[row, 0]) & lowest) != 0
        proof = jax.lax.cond(supplied, partial(_reserved, frame, ledger, row, key),
                             lambda prior: prior, proof)
        added, _, allow = _sides(ledger, hand, key, jnp.uint32(0))
        beliefs |= jnp.where(touched, added, 0)
        permitted |= jnp.where(touched, allow, 0)
        following = remaining ^ lowest
        return (jnp.where(upper, low, following), jnp.where(upper, following, high),
                proof, beliefs, permitted)

    _, _, certificate, beliefs, permitted = jax.lax.fori_loop(
        0, size, collect, (low, high, start, empty, empty))
    flags = jnp.zeros((4,), jnp.bool_)
    columns = jnp.zeros((4, 4), jnp.uint32)
    plays = empty, empty, empty
    return _Result(jnp.zeros((4, 8), jnp.uint32), columns, flags, certificate,
                   plays, empty, columns, flags, plays, beliefs, empty, permitted)


def _store(row, result, outputs):
    """Publish one row, dropping only the padded register coordinates.

    Args:
        row: Original numerical owner.
        result: Complete projection with the final chronological permissions.
        outputs: Original unpadded roles, copies, receivers and focus facts.
    """
    # Keep the original public ordering. No two programs write the same owner.
    (roles, ready, conditions, word, proof, domains, meanings,
     beliefs, withdrawn, excluded, *plays) = outputs
    slots = jnp.arange(4)
    channels = jnp.arange(8)
    pl.store(roles, (row, slots[:, None], channels[None, :]), result.roles,
             mask=jnp.broadcast_to(channels[None, :] < 6, result.roles.shape))
    pl.store(ready, (row, slots[:, None], slots[None, :]), result.ready,
             mask=jnp.broadcast_to(slots[None, :] < 3, result.ready.shape))
    conditions[row, slots] = result.conditions.astype(jnp.uint32)
    word[row] = result.certificate.word
    identities = jnp.arange(32)
    pl.store(proof, (row, identities, 0), result.certificate.low, mask=identities < 25)
    pl.store(proof, (row, identities, 1), result.certificate.high, mask=identities < 25)

    # A reservation is reversible if another group supplied a positive word.
    domains[row, slots] = result.domains
    meanings[row, slots[:, None], slots[None, :]] = result.meanings
    beliefs[row, slots] = result.beliefs
    withdrawn[row, slots] = result.withdrawn.astype(jnp.uint32)
    excluded[row, slots] = result.excluded & ~result.permitted
    for output, value in zip(plays, result.factual + result.receiver):
        output[row, slots] = value


def _direct_laws(frame, ledger, row, hand, group, previous):
    """Resolve the focus when no possible interpretation has an open stage."""
    # Only the focus can gain a new role. Other positions still retain every
    # bit unsupported by any sibling, just as in the general intersection.
    focus = hand.cards == group.focus
    possible = group.possible & group.accepted
    live = group.possible & ~group.retired
    only = jnp.where(possible[:, None], group.domains, 0)
    support = jnp.where(_any(possible, 0), hand.support, 0)
    uncovered = support & ~union(only, 0)
    roles = _focus_roles(group, focus, only, support)

    # Every surviving focus domain is a singleton of the original label.
    # A direct Play votes for all of that singleton and no other hand slot.
    # Consequently a single non-Play vetoes readiness for the entire focus.
    active = live & group.play
    unanimous = ~_any(possible & ~active, 0)
    channels = jnp.arange(4)
    ready = jnp.where((channels == 0) & unanimous & focus[:, None], support[:, None], 0)
    clear = jnp.where(focus, union(jnp.where(jnp.arange(8) == 0, roles, 0), 1), 0)[:, None]
    roles |= previous.roles & ~jnp.where((jnp.arange(8) == 1) | (jnp.arange(8) == 2), clear, 0)
    ready |= previous.ready & ~jnp.where((channels == 1) | (channels == 2), clear, 0)

    # Play and Save siblings may name the same identity. Preserve both the
    # positive and blocking vote, including any withdrawn interpretation.
    current = _any(group.alive & ~group.retired, 0)
    here = focus & current
    reply = jnp.where(active, group.identity & frame.playable[row], 0)
    veto = jnp.where(group.possible, group.identity & ~reply, 0)
    plays = (jnp.where(here, union(reply, 0), 0),
             jnp.where(here, union(veto, 0), 0), hand.support & jnp.uint32(0))

    # With no active supplier, only the common focus identity can be promised.
    allowed = ~group.retired & group.present & group.allowed
    claims = jnp.where(allowed, group.identity & ~frame.dead[row], 0)
    common = ~union(jnp.where(group.possible, ~claims, 0), 0)
    def certify():
        """Retain the cheapest certificate for the shared focus identity."""
        # Only a shared, still-useful identity can consume a transitive proof.
        evidence = _proof(frame, ledger, row, group.index)
        claim = jnp.where(evidence.hidden, common, 0)
        return _merge_claim(previous.certificate, claim, evidence)

    shared = _any(possible, 0) & (common != 0)
    certificate = jax.lax.cond(shared, certify, lambda: previous.certificate)
    return roles, ready, previous.conditions, certificate, plays


def _laws(frame, ledger, row, hand, group, previous):
    """Read candidate evidence only for surviving Play stages."""
    # Every current role is already indexed in the high four schedule bits.
    required = union(group.pending, 0) != 0

    def direct():
        """Combine the focus and reservations without a candidate table."""
        # No pending supplier can admit a Prompt or Finesse reply.
        return _direct_laws(frame, ledger, row, hand, group, previous)

    def connected():
        """Evaluate each original commitment against all of its siblings."""
        # Conditional replies and obligations still need every retained lane.
        evidence = _proof(frame, ledger, row, group.index)
        stages = _stages(ledger, group)
        votes = _votes(frame, ledger, row, group, stages, evidence)
        paired = stages.conditional & stages.pending & (votes.blocker >= 0)
        paired &= _first(group.possible & group.allowed)[:, None]
        needed = group.present & group.accepted & _any(_any(paired, 1), 0)
        conditions = jax.lax.cond(
            needed, lambda: _conditions(frame, row, hand, group, stages, votes),
            lambda: jnp.zeros((4,), jnp.bool_))
        claim = _claims(frame, row, group, stages, votes, evidence)
        certificate = _merge_claim(previous.certificate, claim, evidence)
        roles, ready, plays = _roles(frame, row, hand, group, stages, votes, previous)
        return roles, ready, conditions, certificate, plays

    return jax.lax.cond(required, connected, direct)


def _kernel(frame, ledger, queue, side, *outputs):
    """Project one owner's actual chronological history in a single program.

    Args:
        frame: Frozen numerical owner premises.
        ledger: Physical observer records without an owner axis.
        queue: Closed local alternatives and compact group positions.
        side: Initial independent side reservations and contributions.
        *outputs: Final unpadded owner facts.
    """
    # Each program has exclusive access to one output hand. Empty queues
    # publish the independent side information without reading padded groups.
    if queue.order is None:
        return _project(pl.program_id(0), frame, ledger, queue, side, outputs)
    from . import requested_owner

    row, active = requested_owner.position(queue.order)
    frame = requested_owner.bind(frame, row, queue.order.shape[0])
    pl.when(active)(lambda: _project(row, frame, ledger, queue, side, outputs))

    @pl.when(~active)
    def defer():
        """Leave no stale role, belief or proof in an unconsumed hand."""
        # Every consumer sees deterministic zeros outside the requested rows.
        card = jnp.zeros((4,), jnp.uint32)
        labels = jnp.zeros((32,), jnp.uint32)
        words = jnp.zeros((4, 4), jnp.uint32)
        proof = _Certificate(jnp.uint32(0), labels, labels)
        plays = (card,) * 3
        empty = _Result(jnp.zeros((4, 8), jnp.uint32), words, card != 0,
                        proof, plays, card, words, card != 0, plays, card, card, card)
        _store(row, empty, outputs)


def _project(row, frame, ledger, queue, side, outputs):
    """Evaluate the entire original projection in one selected physical row."""
    # Original addresses preserve the same hand, observer and ledger history.
    positions = frame.targets[row, jnp.arange(4)].astype(jnp.int32)
    # The scheduling warp already counted all pin hazards. A fallback
    # reader without a plan always runs the full local closure instead.
    limits = (jnp.uint32(0),) * 3
    if queue.settled is not None:
        limits = tuple(field[row] for field in side[2])
        side = side[:2]
    hand = _Hand(positions, frame.cards[row, positions].astype(jnp.int32),
                 frame.support[row, positions], frame.ground[row, positions],
                 frame.owned[row, positions], *limits)
    low, high = queue.keep[row, 0], queue.keep[row, 1]

    def visit(_, carry):
        """Apply the next original group to the ordered permissions."""
        # All roles and conditions share one set of original attempt votes.
        low, high, previous = carry
        upper = low == 0
        remaining = jnp.where(upper, high, low)
        lowest = remaining & (jnp.uint32(0) - remaining)
        offset = jax.lax.population_count((lowest - jnp.uint32(1)).astype(jnp.int32))
        slot = offset | (upper.astype(jnp.int32) << 5)
        current = _visit(frame, ledger, queue, row, hand, slot, previous)
        following = remaining ^ lowest
        return jnp.where(upper, low, following), jnp.where(upper, following, high), current

    initial = _initial(frame, ledger, queue, row, hand, side)
    _, _, result = jax.lax.fori_loop(0, queue.counts[row], visit, (low, high, initial))
    if queue.withheld is not None:
        result = _withdraw(result, queue.withheld[row])
    _store(row, result, outputs)


def _withdraw(result, muted):
    """Suppress failed factual evidence without losing receiver permissions."""
    # Preserve the original proof pair together or clear both words.
    def filter_words(words):
        """Clear exactly this hand's result when the scope was withdrawn."""
        # The current owner has already completed its chronological walk.
        return jnp.where(muted, jnp.zeros_like(words), words)

    return result._replace(
        roles=filter_words(result.roles), ready=filter_words(result.ready),
        conditions=filter_words(result.conditions),
        certificate=jax.tree.map(filter_words, result.certificate),
        factual=jax.tree.map(filter_words, result.factual),
        excluded=filter_words(result.excluded))


def project(bank, geometry, owners, initial, keep, counts, feasible, order=None, withheld=None):
    """Project all local alternative facts in one GPU launch per physical batch.

    Args:
        bank: Existing original clue bank.
        geometry: Prepared numerical geometry.
        owners: All numerical owners in their original layout.
        initial: Independent side contributions.
        keep: Exact chronological membership words per owner.
        counts: Number of participating local groups per owner.
        feasible: Which owners have certified physical support.
        order: Optional owner publication demand in physical coordinates.
        withheld: Optional suppressed factual publications for requested rows.

    Returns:
        Roles, responses, condition flags, guarantees and receiver permissions.
    """
    # The existing membership words suffice to read every eligible clue.
    queue = _Queue(owners.game, owners.observer, keep, counts, owners.settled, feasible,
                   order, withheld)
    scope = owners.scope
    closure = owners.closure
    # The original seats already determine both halves of the adjustable
    # hand. Apply the same inverse used by all four chronological rounds.
    slots = round_kernel._Slots(scope)[:, jnp.arange(20)]
    occupied = None if closure is None else closure.valid
    frame = _Frame(owners.targets, owners.support, scope.cards, scope.bits, scope.owned,
                   scope.hidden, scope.ground, owners.original, scope.dead,
                   scope.playable, owners.qualified, scope.raw, scope.original_dependencies,
                   owners.proof, closure, slots, occupied, scope.strong)
    ledger = _Ledger(bank.focus_card_ids, bank.accepted, bank.interpreted,
                     bank.belief_retired, bank.play_routes.record_ids, bank.save_routes,
                     geometry, bank.touched_card_ids,
                     bank.touch_belief_masks, bank.touch_strength, bank.touch_masks,
                     bank.side_reserved_masks, bank.side_reserved_dependencies)
    side = initial

    # All register padding remains private, including the two proof halves.
    def shape(*axes):
        """Describe an output in the original numerical owner order."""
        # Every field is represented by words until the two final flag casts.
        return jax.ShapeDtypeStruct((counts.size, *axes), jnp.uint32)

    field = shape(4)
    outputs = (shape(4, 6), shape(4, 3), field, shape(), shape(25, 2),
               field, shape(4, 4), field, field, field) + (field,) * 6
    kernel = pallas_backend.call(
        _kernel, out_shape=outputs, grid=(counts.size,), name="hsm_owner_roles",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    (roles, ready, conditions, word, proof, domains, meanings, beliefs,
     withdrawn, excluded, *plays) = kernel(frame, ledger, queue, side)
    receiver = hsm_types.ReceiverOverlay(
        domains, meanings, beliefs, withdrawn != 0,
        hsm_types.FocusPlayFacts(*plays[3:]), excluded)
    return (roles, ready, conditions != 0, word, proof,
            hsm_types.FocusPlayFacts(*plays[:3]), receiver)
