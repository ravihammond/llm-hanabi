"""Share original two-stage Prompt records and immutable scoped readers."""

import jax.numpy as jnp

from rl.conventions.h_group import provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology


def _original_conditioned_prefix_readers(rank, groups):
    """Declare shared original readers and separate ordered two-stage groups.

    Args:
        rank: First required supplier rank, one or two.
        groups: Number of independent original Red/Yellow focus groups.

    Returns:
        Native records, immutable scoped premises and later weak restrictions.
    """
    # This source supplies component records, rather than a captured admission.
    # Both groups can use one G/B incidental sequence, then their own suppliers.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    identities, alive = old.identities, old.alive
    masks, roles, candidates = (
        old.stage_identity_masks, old.stage_roles, old.candidate_ids)
    for group in range(groups):
        required = group * 5 + rank - 1
        identities = identities.at[0, :, group, 0].set(jnp.int8(required + 2))
        alive = alive.at[0, :, group, 0].set(True)
        masks = masks.at[0, :, group, 0, :2].set(
            jnp.asarray((1 << required, 1 << (required + 1)), jnp.uint32))
        roles = roles.at[0, :, group, 0, :2].set(jnp.uint8(2))
        candidates = candidates.at[0, :, group, 0, 0, :3].set(
            jnp.asarray((0, 1, 4 + group), jnp.int32))
        candidates = candidates.at[0, :, group, 0, 1, 0].set(6 + group)
    bank = bank.replace(
        count=bank.count.at[0].set(groups), giver=bank.giver.at[0, :groups].set(0),
        target=bank.target.at[0, :groups].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, :, :groups].set(
            jnp.arange(8, 8 + groups, dtype=jnp.int32)),
        accepted=bank.accepted.at[0, :, :groups].set(True),
        play_routes=records.make_play_routes(
            identities, alive, masks, roles, candidates, old.conditional))

    # The two other weak cards never belong to either response window. Public
    # lower ranks are already played; remaining physical copies stay standard.
    red, yellow, green, white, blue = (
        1 << (colour * 5 + rank - 1) for colour in range(5))
    words = jnp.asarray((green | blue, green | blue, white | blue, white | blue,
                         red, yellow, red << 1, yellow << 1,
                         red << 2, yellow << 2), jnp.uint32)
    cards = jnp.arange(10, dtype=jnp.int32)
    past = jnp.arange(25) % 5 < rank - 1
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32) - past.astype(jnp.int32)
    revealed = jnp.full(50, -1, jnp.int32)
    if rank == 2:
        revealed = revealed.at[10:15].set(jnp.arange(5, dtype=jnp.int32) * 5)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=revealed, raw=words, ground=words,
        positive=jnp.zeros(10, jnp.uint32), strong=jnp.zeros(10, jnp.bool_),
        original_dependencies=jnp.zeros((10, 2), jnp.uint32),
        hidden=jnp.ones(10, jnp.bool_), owned=cards >= 5, capacity=capacity,
        dead=provenance.union(jnp.where(past, jnp.uint32(1) << jnp.arange(25), 0), 0),
        playable=jnp.uint32(red | yellow | green | white | blue),
        bits=provenance.card_bits(cards))
    return bank, scope, words.at[:2].set(green).at[2:4].set(white)
