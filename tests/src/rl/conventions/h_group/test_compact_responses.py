"""Exercise original group addresses and packed physical copy limits."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_words, game_topology, records
from rl.conventions.h_group import response_jobs, response_width, stage_words, workers


def _bank(selected):
    """Build a private bank with one genuine response stage per selected group."""
    # Mark a pending original even if its interpretation was rejected.
    topology = game_topology.Topology.standard(5)
    bank = records.empty(selected.shape[0], topology, width=40)
    play = bank.play_routes
    play = play.replace(
        alive=play.alive.at[:, 2, :, 0].set(selected),
        evidence_allowed=play.evidence_allowed.at[:, 2, :, 0].set(selected),
        stage_identity_masks=play.stage_identity_masks.at[:, 2, :, 0, 0].set(jnp.uint32(16)),
        stage_roles=play.stage_roles.at[:, 2, :, 0, 0].set(3),
        identities=play.identities.at[:, 2, :, 0].set(4),
    )
    return bank.replace(play_routes=stage_words.pack(play))


@pytest.mark.jax
def test_visible_focus_and_rejected_duties_both_survive():
    """Keep a nonpending visible explanation only for a trusted successful play."""
    # Group 39 is rejected but still awaiting a response. Only group zero
    # can supply the concrete evidence that makes group 31 relevant.
    selected = jnp.zeros((3, 40), bool).at[:, [0, 39]].set(True)
    bank = _bank(selected)
    bank = bank.replace(
        accepted=bank.accepted.at[:, 2, [0, 31, 32]].set(True),
        focus_card_ids=bank.focus_card_ids.at[:, 2, 31].set(49).at[:, 2, 32].set(32),
    )
    owners = jnp.full((3, 50), -1).at[:, 49].set(4).at[:, 32].set(2)
    lookup = SimpleNamespace(owners=owners)
    event = SimpleNamespace(
        actor=jnp.ones(3, int), successful=jnp.array([True, False, True]),
        active=jnp.ones(3, bool), is_play=jnp.ones(3, bool), identity=jnp.full(3, 4),
    )
    trusted = jnp.array([True, True, False])
    actual = response_width._eligible(bank, lookup, event, trusted, False)
    preview = response_width._eligible(bank, lookup, event, trusted, True)
    np.testing.assert_array_equal(actual, selected.at[0, 31].set(True))
    np.testing.assert_array_equal(preview, selected)


@pytest.mark.jax
@pytest.mark.parametrize("count", [0, 1, 4, 5, 8, 9, 40])
def test_sparse_and_full_preview_restore_original_positions(monkeypatch, count):
    """Test empty, full and overflowing queues alongside one unrelated game."""
    # The last original in the first game must never move or receive padding.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    selected = jnp.arange(40)[None] >= jnp.array([39, 40 - count, 40])[:, None]
    bank = _bank(selected)

    def advance(view):
        """Retire each live stage and return its own previous membership."""
        # Blockers and state changes must both use the same inverse position.
        routes = view.play_routes
        return routes.replace(alive=jnp.zeros_like(routes.alive)), None, routes.alive

    event = SimpleNamespace(active=jnp.ones(3, bool))
    after, _, blockers = response_width.visit(bank, None, event, None, advance, True, True)
    np.testing.assert_array_equal(blockers, bank.play_routes.alive)
    np.testing.assert_array_equal(after.alive, jnp.zeros_like(blockers))
    np.testing.assert_array_equal(after.stages, bank.play_routes.stages)
    np.testing.assert_array_equal(after.originals, bank.play_routes.originals)


@pytest.mark.jax
def test_eight_slot_repeated_domains_spend_exact_stock():
    """Check every physical count and all four possible independent charges."""
    # Each bit represents a different identity. A repeated domain can need
    # eight occupants even though only three copies of one identity exist.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    demand = jnp.arange(25) % 9
    slots = jnp.sum(jnp.where(jnp.arange(8)[:, None] < demand, bits, 0), -1)
    extra = jnp.arange(25) % 4
    charges = tuple(jnp.sum(jnp.where((extra & n) != 0, bits, 0)) for n in (1, 2))
    stock = jnp.arange(-1, 20)
    result = jax.vmap(lambda n: copy_words._starved(slots, charges, n))(stock)
    np.testing.assert_array_equal((result[:, None] & bits) != 0, demand + extra > stock[:, None])


@pytest.mark.jax
def test_observer_response_keeps_late_originals_and_public_answers():
    """Retain a fifth-slot refusal, a public completion and a silent Finesse."""
    # Each observer gets one possible reason to change. Only the last two
    # have a real answer or an outstanding named obligation without a play.
    bank = _bank(jnp.zeros((4, 40), bool).at[:, 39].set(True))
    play = bank.play_routes
    stages = play.stages.at[:, 2, 39, 0, 0].set(jnp.uint32(5 | (2 << 5)))
    stages = stages.at[3, 2, 39, 0, 0].set(jnp.uint32(5 | (3 << 5)))
    originals = play.originals.at[:, 2, 39, 0, 0].set(jnp.uint32(50 << 24))
    play = play._replace(stages=stages, originals=originals)
    event = SimpleNamespace(
        successful=jnp.array([False, False, True, False]),
        identity=jnp.array([2, 2, 4, -1]), is_play=jnp.array([True, True, True, False]),
        card_id=jnp.array([49, 32, 32, -1]),
    )
    expected = jnp.zeros((4, 5), bool).at[:, 2].set(jnp.array([True, False, True, True]))
    np.testing.assert_array_equal(response_jobs._affected(play, event), expected)
