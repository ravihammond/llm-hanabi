"""Check live Finesse membership at the original game coordinates."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend
from . import record_geometry, storage
from .matching_kernel import union


def _eligible(routes, key, focus, words):
    """Check all four stage windows for the new focus and conditional rivals."""
    # The cursor and enabled mask decide which original candidates remain.
    routes = storage.read_routes(routes)
    stages = (*key[:2], key[2][:, None], key[3][:, None], jnp.arange(4)[None, :])
    active = (routes.stage_roles[stages] == 3) & ~routes.done[stages]
    active &= ~routes.stage_retired[stages]
    masks = routes.stage_identity_masks[stages]
    active &= (masks & words(focus)) != 0
    enabled = routes.candidate_enabled[stages].astype(jnp.int32)
    cursor = routes.cursor[stages].astype(jnp.int32)
    total = jnp.zeros(masks.shape, jnp.int32)
    member = jnp.zeros(masks.shape, jnp.bool_)
    for attempt in range(5):
        card = routes.candidate_ids[(*stages, attempt)].astype(jnp.int32)
        live = (cursor <= attempt) & ((enabled & (1 << attempt)) != 0) & (card >= 0)
        live &= (words(jnp.maximum(card, 0)) & masks) != 0
        total += live.astype(jnp.int32)
        member |= live & (card == focus)
    # A conditional answer must be unique even when two positions name one card.
    return active & member & (~routes.conditional[stages] | (total == 1))


def _check(game, seat, focus, accepted, old, routes, words):
    """Inspect all pending original Finesses against one source of support.

    Args:
        game: Game whose earlier clue records are being inspected.
        seat: Original physical observer.
        focus: Stable ID of the potential new focus or minus one.
        accepted: Original group approvals.
        old: Original focus IDs.
        routes: Original Play and Finesse candidates.
        words: Reader from stable card IDs to the current supported identities.

    Returns:
        A vote indicating whether an earlier Finesse can move this focus.
    """
    # Only an occupied focus can be challenged by an earlier duty.
    def absent():
        """Supply a scalar zero on the inactive branch of this GPU program."""
        # Triton's conditional expects a register value on both branches.
        return game & jnp.int32(0)

    def check():
        """Ask only the older clues whose meanings still have support."""
        # The last 36 lanes read a valid placeholder and cannot vote.
        lane = jnp.arange(256)
        group = jnp.minimum(lane // 5, storage.GROUPS - 1)
        key = game, seat, group, lane % 5
        original = old[game, seat, group].astype(jnp.int32)
        identity = routes.identities[key].astype(jnp.int32)
        mask = jnp.uint32(1) << jnp.maximum(identity, 0).astype(jnp.uint32)
        valid = (lane < storage.GROUPS * 5) & (original >= 0) & (original != focus)
        valid &= accepted[game, seat, group] & routes.alive[key] & routes.evidence_allowed[key]
        valid &= (identity >= 0) & ((words(jnp.maximum(original, 0)) & mask) != 0)

        def stages():
            """Read ordered candidates only if an older focus survived."""
            # Check new membership and the old meaning in the same lane.
            found = _eligible(routes, key, focus, words)
            return jnp.max((found & valid[:, None]).astype(jnp.int32))

        return jax.lax.cond(jnp.max(valid.astype(jnp.int32)) != 0, stages, absent)

    return jax.lax.cond(focus >= 0, check, absent)


class Questions(NamedTuple):
    """Reference the existing observer history and physical card positions."""

    accepted: jax.Array
    focus: jax.Array
    routes: object
    table: jax.Array
    position: jax.Array
    cards: jax.Array
    seats: jax.Array
    rows: jax.Array | None


def questions(state, observers, geometry):
    """Reuse the immutable game coordinates while reading hypothetical clues.

    Args:
        state: Original tracker or a queued actor view of the same tracker.
        observers: Physical observer IDs for each question.
        geometry: Existing original positions for the public hand registry.

    Returns:
        The shared question inputs or None for a non-indexed reader.
    """
    # Only the full physical index restores all five observer addresses.
    if not isinstance(geometry, record_geometry.PackedGroups):
        return None
    positions = geometry.routes.positions
    if not isinstance(positions, record_geometry.OriginalPositions):
        return None
    bank, rows = state.clues, None
    if isinstance(bank, storage.History):
        bank, rows = bank.original, bank.rows
    if geometry.focus_position.shape != bank.accepted.shape:
        return None
    return Questions(bank.accepted, bank.focus_card_ids, bank.play_routes, geometry.table,
                     positions.lookup, state.hand_card_ids, observers, rows)


def _scheduled(question, game, seat, card, words, eligible):
    """Inspect the candidate windows of each eligible old group in one warp.

    Args:
        question: Physical registry and original permissions.
        game: Index of the game owning those original groups.
        seat: Original observer reading this clue.
        card: Proposed focus card ID.
        words: Current permission mask for one or more stable IDs.
        eligible: Original groups with both a pending Finesse and this supplier.

    Returns:
        Whether any of these living duties can already protect the focus.
    """
    # Each group contains five Play alternatives with four ranks each. All
    # twenty stay in one warp, so even a conditional answer sees every rival.
    lanes = jnp.arange(64)
    bits = jnp.uint32(1) << (lanes & 31).astype(jnp.uint32)
    low = union(jnp.where(eligible & (lanes < 32), bits, 0), 0)
    high = union(jnp.where(eligible & (lanes >= 32), bits, 0), 0)

    def pending(carry):
        """Stop when a live duty protects the focus or none remain."""
        # The original schedule bounds the entire ordered replay.
        first, last, found = carry
        return ((first | last) != 0) & (found == 0)

    def visit(carry):
        """Apply the full prior answer test to one scheduled group."""
        # Remove just this record from the immutable eligibility vote.
        first, last, _ = carry
        lower = first != 0
        block = jnp.where(lower, first, last)
        selected = block & (jnp.uint32(0) - block)
        index = 31 - jax.lax.clz(selected.astype(jnp.int32))
        group = jnp.where(lower, index, index + 32)
        lane = jnp.arange(8)
        key = game, seat, jnp.full((8,), group), jnp.minimum(lane, 4)
        original = question.focus[game, seat, group].astype(jnp.int32)
        routes = question.routes
        identity = routes.identities[key].astype(jnp.int32)
        mask = jnp.uint32(1) << jnp.maximum(identity, 0).astype(jnp.uint32)
        valid = (lane < 5) & (original >= 0) & (original != card)
        valid &= routes.alive[key] & routes.evidence_allowed[key] & (identity >= 0)
        valid &= (words(jnp.maximum(original, 0)) & mask) != 0
        member = _eligible(routes, key, card, words)
        found = jnp.max((member & valid[:, None]).astype(jnp.int32))
        return (jnp.where(lower, first ^ selected, first),
                jnp.where(lower, last, last ^ selected), found)

    return jax.lax.while_loop(pending, visit, (low, high, game & 0))[2]


def inspect(question, ready, key, target, focus, new):
    """Read a possible Finesse only where the new focus could move.

    Args:
        question: Shared original group fields and card positions.
        ready: Current permissions after withdrawing any failing scope.
        key: Current question and observer coordinates.
        target: Physical recipient.
        focus: Current recipient focus slot.
        new: Fresh public touches on the recipient.

    Returns:
        Whether an earlier duty could change this focus.
    """
    # A queued question can refer to an earlier game row. Keep its current
    # observer support local even though it reads shared original records.
    row, column = key
    game = row if question.rows is None else question.rows[row]
    seat = question.seats[key]
    card = question.cards[row, target, focus].astype(jnp.int32)

    def words(original):
        """Read the current slot without making an observer scatter table."""
        # An absent original or a withdrawn owner contributes no identities.
        place = question.position[game, original].astype(jnp.int32)
        position = jnp.maximum(place - 1, 0)
        owner = position // 4
        valid = (place > 0) & ~ready.simplified[row, column, owner]
        support = ready.support_masks[row, column, owner, position % 4]
        return jnp.where(valid, support, 0)

    def earlier():
        """Use the existing eligibility and supplier bits as a negative proof."""
        # No accepted duty outside this supplier's group can move the focus.
        groups = jnp.arange(64)
        labels = game, seat, jnp.minimum(groups, storage.GROUPS - 1)
        schedule = record_geometry._Column(question.table, 14)[labels]
        has_duty = (schedule & jnp.uint32(record_geometry.FINESSE_BLOCKER)) != 0
        membership = record_geometry._Column(question.table, 12)[(*labels, card >> 5)]
        supplied = (membership & (jnp.uint32(1) << (card & 31).astype(jnp.uint32))) != 0
        eligible = (groups < storage.GROUPS) & question.accepted[labels] & has_duty & supplied
        return _scheduled(question, game, seat, card, words, eligible)

    multiple = jnp.sum(new.astype(jnp.int32)) >= 2
    return jax.lax.cond(multiple & (card >= 0), earlier, lambda: game & 0) != 0


def _kernel(games, seats, chosen, lookup, accepted, old, routes, output):
    """Eliminate inactive questions and unrelated old meanings before reading stages."""
    # Every question retains its own support and reads only its source observer.
    job = pl.program_id(0)
    game, seat, focus = games[job], seats[job], chosen[job]

    def words(card):
        """Read this question's original support by stable card ID."""
        # Non-indexed readers still have a full observer table.
        return lookup[job, card]

    output[job] = _check(game, seat, focus, accepted, old, routes, words)


def pending(bank, games, seats, focus, lookup):
    """Map each question to its game without gathering a clue bank.

    Args:
        bank: Immutable physical records before the prospective question.
        games: Source game of each candidate.
        seats: Observer columns for each question.
        focus: Proposed stable focus, or minus one for a single new touch.
        lookup: Current observer support by original card ID.

    Returns:
        Whether an earlier living Finesse can change the proposed focus.
    """
    # Multiple alternative questions may reuse one immutable observer history.
    shape = focus.shape
    owners = jnp.broadcast_to(games, shape).reshape(-1).astype(jnp.int32)
    seats = seats.reshape(-1).astype(jnp.int32)
    focus = focus.reshape(-1).astype(jnp.int32)
    words = lookup.reshape((focus.size, -1))
    call = pallas_backend.call(_kernel, out_shape=jax.ShapeDtypeStruct(focus.shape, jnp.int32),
                          grid=(focus.size,), name="hsm_finesse_membership",
                          compiler_params={"triton": {"num_warps": 4}})
    result = call(owners, seats, focus, words, bank.accepted, bank.focus_card_ids, bank.play_routes)
    return result.reshape(shape) != 0
