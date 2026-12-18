# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep the original evidence tests intact in the five-player hand program."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_hand_kernel, clue_rules, clue_sources
from rl.conventions.h_group import connection_rules, pending_kernel, provenance
from rl.conventions.h_group import record_geometry, records, storage, touch_kernel, wait_sources
from tests.src.rl.conventions.h_group.test_connection_chain_policy import _empty_facts


def _store(output, index, value, *, mask):
    """Collect the physical writes of a single warp without a GPU allocation.

    Args:
        output: Destination array in the original physical order.
        index: Physical seat, card and optional proof coordinates.
        value: Words computed by the production register program.
        mask: Membership of real positions in this padded warp.
    """
    # The last twelve lanes can alias a real slot. Inactive lanes must never
    # overwrite the useful word that an earlier active lane just supplied.
    selected = np.asarray(mask)
    keys = tuple(np.broadcast_to(item, selected.shape)[selected] for item in index)
    output[keys] = np.asarray(value)[selected]


def _waiting_hand(focus_dependency, withdrawn):
    """Arrange a hidden Red One, two higher Red helpers and a Yellow One.

    Args:
        focus_dependency: Give the hidden Red One a proof citing the new focus.
        withdrawn: Withdraw the giver scope that justified this concealed card.

    Returns:
        A card registry, original reader facts, candidate and playable ranks.
    """
    # A high stable focus ID and a lower witness ID occupy different halves.
    cards = jnp.arange(20).reshape(1, 5, 4).at[0, 4, 0].set(39)
    state = SimpleNamespace(hand_card_ids=cards)
    words = jnp.zeros((1, 2, 5, 4), jnp.uint32)
    words = words.at[0, :, 1].set(jnp.array([1, 2, 4, 0], jnp.uint32))
    words = words.at[0, :, 3].set(jnp.array([32, 4096, 0, 0], jnp.uint32))
    words = words.at[0, :, 4, 0].set(1024)
    flags = jnp.zeros_like(words, dtype=jnp.bool_)
    ready = SimpleNamespace(
        support_masks=words, good_touch_masks=words, ready_masks=words[..., None],
        role_masks=words[..., None], condition_flags=flags, useful_copy_guaranteed=flags)
    reset = jnp.zeros((1, 2, 5), bool).at[0, 1, 0].set(withdrawn)
    clue = SimpleNamespace(giver=jnp.array([0]), recipient_card_ids=cards[:, 4])
    context = SimpleNamespace(
        clue=clue, ready=ready, dead=jnp.zeros(1, jnp.uint32), sources=words,
        focus_slots=jnp.zeros((1, 2), jnp.int32), conditioned=SimpleNamespace(simplified=reset))

    # This donor cites card 33 in every case. Only the negative control also
    # cites the focus itself. No higher Red can survive losing this predecessor.
    hidden = jnp.zeros((1, 2, 4, 2), jnp.uint32)
    proof = hidden.at[0, 1, 0, 1].set(2 | (128 if focus_dependency else 0))
    claims = clue_sources.SourceProofs(words[:, :, 1], hidden, hidden, flags[:, :, 1])
    concealed = SimpleNamespace(support=words[:, :, 1], dependencies=proof, sources=claims)
    bits = provenance.card_bits(cards.reshape(1, 1, 1, 20))
    original = SimpleNamespace(
        observer_ids=jnp.array([[0, 1]]), concealed=concealed,
        dependencies=jnp.zeros(words.shape + (2,), jnp.uint32),
        inputs=SimpleNamespace(bits=jnp.broadcast_to(bits, (1, 2, 5, 20, 2))))
    playable = jnp.full((1, 2), sum(1 << rank for rank in range(0, 25, 5)), jnp.uint32)
    return state, original, context, playable


@pytest.mark.jax
@pytest.mark.parametrize("dependent, withdrawn", [(False, False), (True, False), (False, True)])
def test_waits_require_an_independent_healthy_lower_rank(monkeypatch, dependent, withdrawn):
    """Compare the shared hand program with the standalone Prompt proof rule.

    Args:
        monkeypatch: Supply portable word reductions and masked register stores.
        dependent: Whether the hidden witness depends on the new focus.
        withdrawn: Whether the giver can still justify the hidden witness.
    """
    # The same physical hand has a giver and an independent observing seat.
    state, original, context, playable = _waiting_hand(dependent, withdrawn)
    expected = wait_sources.prepare(state, context, original, playable)
    monkeypatch.setattr(clue_hand_kernel, "union", provenance.union)
    monkeypatch.setattr(clue_hand_kernel.pl, "store", _store)
    monkeypatch.setattr(clue_hand_kernel.card_rules, "playable_mask", lambda _: playable[:, 0])
    history = clue_hand_kernel._history(original, context.clue, context.conditioned, None)
    result = tuple(np.zeros_like(value) for value in expected)
    lanes = jnp.arange(32)
    key = 0, 1, jnp.minimum(lanes // 4, 4), lanes % 4
    clue_hand_kernel._waits(
        context.ready, key, (1, 0, 4, 0), state.hand_card_ids,
        context.sources[key], context.dead[0], history, result)

    # Compare every word of the foreign observer, including rejected helpers.
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual[0, 1], reference[0, 1])
    allowed = not (dependent or withdrawn)
    np.testing.assert_array_equal(result[0][0, 1, 4:7], [1, 2, 4] if allowed else [0] * 3)
    np.testing.assert_array_equal(result[1][0, 1, 4], [16, 2] if allowed else [0, 0])
    assert result[0][0, 1, 12] == 32
    assert result[0][0, 1, 13] == result[0][0, 1, 16] == 0


@pytest.mark.jax
@pytest.mark.parametrize("observer, failed, copies, narrow", [
    (4, False, 1, True), (4, True, 1, False), (1, False, 1, False), (4, False, 2, False)])
def test_last_copy_restriction_stays_local(monkeypatch, observer, failed, copies, narrow):
    """Compare receiver-only exclusions with the independent connection rule.

    Args:
        monkeypatch: Supply portable word reductions and masked register stores.
        observer: Actual reader of this clue.
        failed: Whether the giver had to withdraw its semantic claims.
        copies: Remaining physical copies of Red Three.
        narrow: Whether this giver card may lose its Red Three reading.
    """
    # The protected giver can be Red Two or Red Three. Its actual Red Two
    # permits a last-copy deduction only in the receiver's healthy reading.
    values = _empty_facts(3, observer)
    values["sources"][0] = 6
    values["visible"][0] = 2
    values["gotten"][0] = True
    values["restriction"][16] = 31
    values["restriction"][17:] = ~np.uint32(31)
    inputs = connection_rules.Inputs(**{
        key: jnp.asarray(value)[None, None] for key, value in values.items()})
    stock = jnp.full((1, 25), 2).at[0, 2].set(copies)
    reserved = jnp.uint32(4)
    expected = clue_rules._receiver_connections(
        inputs, jnp.array([[0 if failed else 4]], jnp.uint32), stock)

    # The hand program sees position words before any receiver narrowing.
    monkeypatch.setattr(touch_kernel, "union", provenance.union)
    monkeypatch.setattr(touch_kernel.pl, "store", _store)
    lanes = jnp.minimum(jnp.arange(32), 19)
    clues = jnp.array([0]), jnp.array([4]), jnp.array([31], jnp.uint32), inputs.touched[:, 0, 16:]
    source = (observer, inputs.sources[0, 0, lanes], inputs.gotten[0, 0, lanes],
              inputs.visible.reshape(1, 5, 4))
    ready = SimpleNamespace(simplified=jnp.full((1, 1, 5), failed))
    result = np.zeros((1, 1, 5, 4), np.uint32)
    touch_kernel._restriction(ready, (0, 0), clues, source, (reserved, reserved, jnp.bool_(True)),
                              stock, inputs.dead[0, 0], result)
    np.testing.assert_array_equal(result.reshape(1, 1, 20), expected.restriction)
    assert bool(result[0, 0, 0, 0] & 4) != narrow


@pytest.mark.jax
@pytest.mark.parametrize("rival", [False, True])
def test_pending_finesse_keeps_high_groups_and_conditional_rivals(monkeypatch, rival):
    """Require a unique eligible answer in the upper half of the old schedule.

    Args:
        monkeypatch: Use JAX word reductions for the original schedule.
        rival: Whether the second original conditional answer still qualifies.
    """
    # The latest retained group names Red One and has Red Four as a pending
    # conditional answer. Both the group's index and card 41 use high bits.
    monkeypatch.setattr(pending_kernel, "union", provenance.union)
    shape = (1, 1, storage.GROUPS)
    group = (0, 0, storage.GROUPS - 1)
    lane = (*group, 4)
    stage = (*lane, 0)
    routes = records.empty_play_routes(shape)
    routes = routes.replace(
        identities=routes.identities.at[lane].set(0),
        alive=routes.alive.at[lane].set(True),
        evidence_allowed=routes.evidence_allowed.at[lane].set(True),
        stage_roles=routes.stage_roles.at[stage].set(3),
        stage_identity_masks=routes.stage_identity_masks.at[stage].set(8),
        conditional=routes.conditional.at[stage].set(True),
        candidate_enabled=routes.candidate_enabled.at[stage].set(3),
        candidate_ids=routes.candidate_ids.at[(*stage, 0)].set(41).at[(*stage, 1)].set(13))
    table = jnp.zeros(shape + (8,), jnp.uint32)
    table = table.at[(*group, 6)].set(record_geometry.FINESSE_BLOCKER)
    table = table.at[(*group, 5)].set(1 << 9)
    cards = jnp.full((1, 5, 4), -1).at[0, 1, 0].set(41)
    lookup = jnp.zeros((1, 50), jnp.int32).at[0, 41].set(5).at[0, 13].set(2).at[0, 5].set(1)
    accepted = jnp.zeros(shape, bool).at[group].set(True)
    focus = jnp.full(shape, -1).at[group].set(5)
    question = pending_kernel.Questions(
        accepted, focus, routes, table, lookup, cards, jnp.zeros((1, 1), jnp.int32), None)
    words = jnp.zeros((1, 1, 5, 4), jnp.uint32).at[0, 0, 1, 0].set(8)
    words = words.at[0, 0, 0, 0].set(1).at[0, 0, 0, 1].set(8 if rival else 0)
    ready = SimpleNamespace(simplified=jnp.zeros((1, 1, 5), bool), support_masks=words)
    fresh = jnp.array([True, True, False, False])
    changing = pending_kernel.inspect(question, ready, (jnp.int32(0), 0), 1, 0, fresh)
    assert bool(changing) != rival
