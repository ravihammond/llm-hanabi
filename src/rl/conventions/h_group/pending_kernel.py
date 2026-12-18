"""Check live Finesse membership at the original game coordinates."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import storage


def _eligible(routes, key, focus, words, job):
    """Check all four stage windows for the new focus and conditional rivals."""
    # The cursor and enabled mask decide which original candidates remain.
    routes = storage.read_routes(routes)
    stages = (*key[:2], key[2][:, None], key[3][:, None], jnp.arange(4)[None, :])
    active = (routes.stage_roles[stages] == 3) & ~routes.done[stages]
    active &= ~routes.stage_retired[stages]
    masks = routes.stage_identity_masks[stages]
    active &= (masks & words[job, focus]) != 0
    enabled = routes.candidate_enabled[stages].astype(jnp.int32)
    cursor = routes.cursor[stages].astype(jnp.int32)
    total = jnp.zeros(masks.shape, jnp.int32)
    member = jnp.zeros(masks.shape, jnp.bool_)
    for attempt in range(5):
        card = routes.candidate_ids[(*stages, attempt)].astype(jnp.int32)
        live = (cursor <= attempt) & ((enabled & (1 << attempt)) != 0) & (card >= 0)
        live &= (words[job, jnp.maximum(card, 0)] & masks) != 0
        total += live.astype(jnp.int32)
        member |= live & (card == focus)
    # A conditional answer must be unique even when two positions name one card.
    return active & member & (~routes.conditional[stages] | (total == 1))


def _kernel(games, seats, chosen, lookup, accepted, old, routes, output):
    """Eliminate inactive questions and unrelated old meanings before reading stages."""
    # Every question retains its own support and reads only its source observer.
    job = pl.program_id(0)
    game, seat, focus = games[job], seats[job], chosen[job]

    def absent():
        """Supply a scalar zero on the inactive branch of this GPU program."""
        # Triton's conditional expects a register value on both branches.
        return job & jnp.int32(0)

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
        valid &= (identity >= 0) & ((lookup[job, jnp.maximum(original, 0)] & mask) != 0)

        def stages():
            """Read ordered candidates only if an older focus survived."""
            # Check new membership and the old meaning in the same lane.
            found = _eligible(routes, key, focus, lookup, job)
            return jnp.max((found & valid[:, None]).astype(jnp.int32))

        return jax.lax.cond(jnp.max(valid.astype(jnp.int32)) != 0, stages, absent)

    output[job] = jax.lax.cond(focus >= 0, check, absent)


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
    call = pl.pallas_call(_kernel, out_shape=jax.ShapeDtypeStruct(focus.shape, jnp.int32),
                          grid=(focus.size,), name="hsm_finesse_membership",
                          compiler_params={"triton": {"num_warps": 4}})
    result = call(owners, seats, focus, words, bank.accepted, bank.focus_card_ids, bank.play_routes)
    return result.reshape(shape) != 0
