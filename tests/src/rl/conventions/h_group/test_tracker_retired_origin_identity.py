"""Preserve certified original identities independently of their retired roles."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    provenance, records, role_projection, scope_records,
)
from rl.conventions.h_group.game_topology import Topology


def _retired_origin_records(origin):
    """Declare one current retired origin without claiming its public producer.

    Args:
        origin: Original Play, named Two Save, Prompt, Fin or unresolved window.

    Returns:
        Native original bank with the same target0 R1/R2 literal uncertainty.
    """
    # The generic SaveR1 cannot be a current named Save. Current R2/Two
    # grammar preserves the local identity-versus-role law for all four origins.
    # Separate lifecycle tests establish retirement through actual public actions.
    bank = records.empty(1, Topology.standard(2))
    routes, saves = records.empty_play_routes(()), records.empty_save_routes(())
    connection = origin in ("prompt", "finesse", "unresolved-deferred")
    focus = 5 if connection else 0
    if origin == "two-save":
        saves = records.make_save_routes(
            saves.identities.at[0].set(1), saves.kinds.at[0].set(4),
            saves.alive.at[0].set(True))
        saves = saves.replace(retired=saves.retired.at[0].set(True))
    else:
        unresolved = origin == "unresolved-deferred"
        routes = records.make_play_routes(
            routes.identities.at[0].set(2 if connection else 1),
            routes.alive.at[0].set(True),
            routes.stage_identity_masks.at[0, 0].set(2 if connection else 0),
            routes.stage_roles.at[0, 0].set(
                2 if origin == "prompt" else 3 if connection else 0),
            routes.candidate_ids.at[0, 0, 0].set(0 if connection else -1)
            .at[0, 0, 1].set(1 if unresolved else -1),
            routes.conditional.at[0, 0].set(unresolved))
        routes = routes.replace(
            retired=routes.retired.at[0].set(not connection),
            done=routes.done.at[0, 0].set(connection),
            stage_retired=routes.stage_retired.at[0, 0].set(connection),
            fulfilled_by=routes.fulfilled_by.at[0, 0].set(18 if connection else -1))
    stored_routes = jax.tree.map(lambda old, new: old.at[0, 0, 0].set(new),
                                 bank.play_routes, routes)
    stored_saves = jax.tree.map(lambda old, new: old.at[0, 0, 0].set(new),
                                bank.save_routes, saves)
    return bank.replace(
        count=bank.count.at[0].set(1), accepted=bank.accepted.at[0, 0, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(focus),
        play_routes=stored_routes, save_routes=stored_saves)


@jax.jit
def _retired_origin_facts(bank):
    """Apply actual scoped identity, certificate and role consumers once.

    Args:
        bank: Declared original records after their supplied role retirement.

    Returns:
        Semantic identity, live roles and responses of the still-held original0.
    """
    # Public R1/R2 are already played in this component input; one physical R2
    # remains available. A broad R1/R2 literal does not itself identify card0.
    cards = jnp.asarray((0, 1, 5), jnp.int32)
    raw = jnp.asarray((3, 3, 4), jnp.uint32)
    proof = jnp.zeros((3, 2), jnp.uint32)
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[:2].add(-1)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), raw, raw,
        jnp.zeros(3, jnp.uint32), jnp.zeros(3, jnp.bool_), proof,
        jnp.ones(3, jnp.bool_), jnp.ones(3, jnp.bool_), capacity,
        jnp.uint32(3), jnp.uint32(1082404), provenance.card_bits(cards))
    support, dependencies, sources = scope_records.advance(raw, proof, bank, 0, 0, scope)
    roles, ready, _ = scope_records.project_clues(
        support, dependencies, sources, bank, 0, 0, scope)
    roles, ready = role_projection.finish(
        roles, ready, support, jnp.zeros(3, jnp.uint32), scope.playable, scope.dead)
    return support[0], roles[0], ready[0]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("origin", "identity"),
    (("play", 2), ("two-save", 2), ("prompt", 2), ("finesse", 2),
     ("unresolved-deferred", 3)),
    ids=("play", "named-two-save", "prompt", "ordinary-finesse", "unresolved-negative"))
def test_retired_origin_keeps_only_its_previously_certified_identity(origin, identity):
    """Retain four independent identities without inventing a deferred proof.

    Args:
        origin: Every distinct current original evidence kind and negative window.
        identity: R2 when independently established, literal R1/R2 if unresolved.
    """
    # Only current records and supported domains enter the producer. The result
    # is not supplied as a note, role, matching assignment or learned singleton.
    bank = _retired_origin_records(origin)
    support, roles, ready = _retired_origin_facts(bank)
    assert int(support) == identity
    assert roles.tolist() == [0] * 6
    assert ready.tolist() == [0] * 3
