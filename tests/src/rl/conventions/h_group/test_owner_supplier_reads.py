"""Compare packed five-player owner reads with the original evidence rules."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    clue_sources,
    owner_kernel,
    projection_gate,
    provenance,
    role_projection,
    scope_records,
    support_rules,
)


def _owner():
    """Build one owner whose hand includes cards in both dependency words.

    Returns:
        A packed owner row and full reference permissions for the same slots.
    """
    # The first four cards belong to the observer. The next four are the
    # modeled owner, including two draws with stable IDs above 31.
    slots = jnp.arange(20)
    cards = slots.at[6:8].set(jnp.array([32, 49]))
    bits = provenance.card_bits(cards)
    hidden = slots < 8
    own = jnp.arange(4, 8)
    raw = jnp.full(20, 7, jnp.uint32)
    ground = jnp.where(hidden, raw, jnp.uint32(1))
    zero = jnp.zeros_like(raw)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1), raw, ground, zero, zero != 0, bits, hidden,
        (slots >= 4) & hidden, jnp.ones(25, jnp.int32), jnp.uint32(0), jnp.uint32(1), bits)

    # A certificate for the observer's first card is independent. The next
    # two saw different owner cards. The final certificate was never proved.
    readers = jnp.zeros_like(bits).at[1:3].set(bits[jnp.array([4, 7])])
    sources = clue_sources.SourceProofs(
        (slots < 4).astype(jnp.uint32), bits, readers, slots < 3)
    visible = (slots == 8).astype(jnp.uint32), jnp.zeros_like(bits)
    proof = jnp.roll(bits, 1, axis=0)
    full = role_projection._group_supplier_inputs(proof, sources, scope, visible)
    original = scope_records.window_readers(ground, sources, scope)

    # Real owner programs receive flattened rows, while the reference
    # projection reads one complete scope before selecting card positions.
    qualified = jax.tree.map(lambda x: x[None], (scope, (sources, visible)))
    frame = SimpleNamespace(
        targets=own[None], support=ground[None], proof=proof[None], original=None,
        qualified=qualified, cards=cards[None], hidden=hidden[None], ground=ground[None],
        owned=scope.owned[None], slots=jnp.where(hidden, slots, 8)[None])
    return frame, full, original


@pytest.mark.jax
def test_supplier_lookups_keep_all_reader_dependencies(monkeypatch):
    """Compare a repeated response window and a padded proof with full reads.

    Args:
        monkeypatch: Use the ordinary bitwise reduction outside a GPU kernel.
    """
    # Both proof and attempt lookups can revisit the same physical card.
    monkeypatch.setattr(projection_gate, "union", provenance.union)
    frame, full, original = _owner()
    np.testing.assert_array_equal(original[:4], [1, 7, 7, 7])
    expanded = SimpleNamespace(
        qualified=tuple(x[None] for x in full), original=original[None])
    positions = jnp.arange(32)
    for slots in (jnp.minimum(positions, 19), ((positions * 7) % 20).reshape(8, 4)):
        expected = tuple(value[slots] for value in full), original[slots]
        for reader in (frame, expanded):
            actual = projection_gate.lookup(reader, 0, slots)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)


@pytest.mark.jax
def test_passed_attempt_covers_a_copy_but_cannot_reply(monkeypatch):
    """Keep the original order and both conditional witnesses across a gap.

    Args:
        monkeypatch: Run the warp's ordinary union on JAX arrays.
    """
    # Only original positions zero and three are eligible. The first Play
    # has already passed its visible supplier. The other can still name both.
    monkeypatch.setattr(projection_gate, "union", provenance.union)
    monkeypatch.setattr(owner_kernel, "union", provenance.union)
    frame, _, _ = _owner()
    lane = jnp.arange(8)[:, None]
    active = (lane < 2) & (jnp.arange(4) == 0)
    stages = owner_kernel._Stages(
        active.astype(jnp.int32) * 2, active.astype(jnp.uint32), active & (lane == 1),
        active, jnp.zeros(8, jnp.int32), active.astype(jnp.uint32) * 9,
        (active & (lane == 0)).astype(jnp.uint32))
    positions = jnp.broadcast_to(jnp.array([8, 0, 0, 9]), (1, 1, 1, 5, 4, 4))
    routes = SimpleNamespace(positions=positions)
    ledger = SimpleNamespace(geometry=SimpleNamespace(routes=routes))
    group = SimpleNamespace(
        index=(0, 0, 0), local=(), focus=jnp.int32(4), accepted=jnp.bool_(True),
        possible=jnp.arange(16) < 2)
    evidence = owner_kernel._Evidence(jnp.uint32(0), jnp.uint32(0), jnp.bool_(True))

    # The conditional pair cannot promise a single unambiguous response.
    votes = owner_kernel._votes(frame, ledger, 0, group, stages, evidence)
    np.testing.assert_array_equal(votes.covered[:2, 0], [True, True])
    np.testing.assert_array_equal(votes.target[:2, 0], [9, 9])
    np.testing.assert_array_equal(votes.blocker[:2, 0], [-1, 8])
    np.testing.assert_array_equal(votes.names[:2, 0], [1 << 9, 0])
    np.testing.assert_array_equal(votes.ready[:2, 0], [1 << 9, 0])


@pytest.mark.jax
def test_visible_duplicate_prevents_direct_pin_even_if_hand_is_settled(monkeypatch):
    """Separate a settled concealed hand from duplicate visible promises.

    Args:
        monkeypatch: Use ordinary JAX reductions for the two warp operations.
    """
    # Identical visible singletons count separately while they remain useful.
    monkeypatch.setattr(projection_gate, "union", provenance.union)
    monkeypatch.setattr(
        projection_gate, "copy_limits",
        lambda words, three=False: support_rules._donor_thresholds(words)[:3 if three else 2])
    frame, _, _ = _owner()
    scope = frame.qualified[0]
    zero = jnp.uint32(0)
    capacity = zero, zero, zero, jnp.uint32(7)
    for strength, available in ((1, True), (2, False)):
        strong = scope.strong.at[0, 8:8 + strength].set(True)
        owner = SimpleNamespace(scope=scope._replace(strong=strong), support=frame.support)
        settled, _, direct = projection_gate._limits(owner, 0, capacity)
        assert bool(settled)
        assert bool(direct) == available


@pytest.mark.jax
def test_departed_focus_keeps_both_independent_touch_orders(monkeypatch):
    """Keep accepted permissions and rejected beliefs on the original cards.

    Args:
        monkeypatch: Run the two chronological bitset reductions outside a warp.
    """
    # Group zero is accepted, and group 32 was only interpreted. Neither
    # focus remains held. An inactive group past the count must stay absent.
    monkeypatch.setattr(projection_gate, "union", provenance.union)
    frame, _, _ = _owner()
    frame.bits = frame.qualified[0].bits
    frame.dead = frame.qualified[0].dead
    groups = jnp.arange(36)[None, None, :]
    empty = jnp.zeros_like(groups, dtype=jnp.uint32)
    masks = SimpleNamespace(possible=empty, active=empty, linked=empty, writers=empty)
    geometry = SimpleNamespace(
        projections=masks, focus_position=jnp.full_like(groups, -1),
        focus_public=empty + 1, supplier_bits=jnp.stack((empty, empty), -1), stage_plan=empty)
    ledger = projection_gate._Ledger(
        geometry, (groups == 0) | (groups == 33), groups == 32, empty != 0,
        empty != 0, empty, jnp.ones((1, 36), jnp.int32))
    readers = projection_gate._Readers(
        jnp.array([0]), jnp.array([0]), frame.targets, jnp.array([33]))

    # The two records straddle the boundary between chronological words.
    order, (reserved, touches) = projection_gate._schedule(
        frame, ledger, readers, 0, jnp.ones(4, dtype=bool), jnp.bool_(True))
    np.testing.assert_array_equal(order, [0, 0])
    np.testing.assert_array_equal(reserved, [0, 0])
    np.testing.assert_array_equal(touches, [1, 1])
