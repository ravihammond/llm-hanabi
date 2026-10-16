"""Preserve ordinary readers beneath declared local connection alternatives."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle


def _original_literal_group(scenario):
    """Declare the original alternative or prefix in the current record grammar.

    Args:
        scenario: Alternative R1/R2 suppliers or the ordered R2/R3 prefix.

    Returns:
        One accepted native group with the original focus and supplier order.
    """
    # The archive installs these records directly. Keep that component premise:
    # both alternatives share Bob's focus5 and Alpha's original candidates0/1.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    count = 1 if scenario == "prefix" else 2
    masks = old.stage_identity_masks.at[0, 0, 0, :count, 0].set(
        jnp.asarray((2,) if scenario == "prefix" else (1, 2), jnp.uint32))
    roles = old.stage_roles.at[0, 0, 0, :count, 0].set(jnp.uint8(2))
    candidates = old.candidate_ids.at[0, 0, 0, :count, 0, :2].set(
        jnp.asarray((0, 1), jnp.int32))
    if scenario == "prefix":
        # R3 follows the original R2 attempt; it cannot reuse either earlier
        # candidate or reorder card2 before the original pair0/1.
        masks = masks.at[0, 0, 0, 0, 1].set(jnp.uint32(4))
        roles = roles.at[0, 0, 0, 0, 1].set(jnp.uint8(2))
        candidates = candidates.at[0, 0, 0, 0, 1, 0].set(jnp.int32(2))
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, :count].set(jnp.int8(3 if scenario == "prefix" else 5)),
        old.alive.at[0, 0, 0, :count].set(True), masks, roles, candidates, old.conditional)
    return bank.replace(count=bank.count.at[0].set(1),
        giver=bank.giver.at[0, 0].set(0), target=bank.target.at[0, 0].set(1),
        accepted=bank.accepted.at[0, 0, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(5), play_routes=routes)


def _original_literal_renaming_scopes(scenario):
    """Keep identical original readers while reversing every stable registry ID.

    Args:
        scenario: Original alternative or ordered-prefix component control.

    Returns:
        Original and relabeled native group/scope pairs with unchanged slots.
    """
    # The synthetic physical palettes are the source component's own inputs,
    # not altered authority counts. Only five tiny hidden domains are enumerated;
    # the other five cards remain visible readers in this SELF frame.
    bank = _original_literal_group(scenario)
    cards = jnp.arange(10, dtype=jnp.int32)
    first = (7, 7, 7)
    shown = (32, 64, 128, 256, 512)
    capacity = (2, 2, 2, 1, 1) + (0,) * 20
    dead = 0
    playable = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    if scenario == "prefix":
        rank_twos = (1 << 1) | (1 << 11) | (1 << 21)
        first, shown = (rank_twos, rank_twos, 4), (8, 64, 128, 256, 512)
        capacity = (2,) * 25
        dead = (1 << 0) | (1 << 10) | (1 << 20)
        playable = rank_twos | (1 << 5) | (1 << 15)
    words = jnp.asarray(first + (8, 16) + shown, jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32), raw=words, ground=words,
        positive=jnp.zeros(10, jnp.uint32), strong=jnp.zeros(10, jnp.bool_),
        original_dependencies=jnp.zeros((10, 2), jnp.uint32),
        hidden=cards < 5, owned=cards < 5, capacity=jnp.asarray(capacity, jnp.int32),
        dead=jnp.uint32(dead), playable=jnp.uint32(playable), bits=provenance.card_bits(cards))

    # Preserve positional order and the absent sentinel while moving each
    # original registry reference. New bit words must name the moved IDs too.
    old = bank.play_routes
    moved_candidates = jnp.where(old.candidate_ids >= 0, 49 - old.candidate_ids, -1)
    moved_bank = bank.replace(
        focus_card_ids=jnp.where(bank.focus_card_ids >= 0, 49 - bank.focus_card_ids, -1),
        play_routes=old.replace(candidate_ids=moved_candidates))
    moved_cards = 49 - cards
    moved = scope._replace(cards=moved_cards, revealed=scope.revealed[::-1],
                           bits=provenance.card_bits(moved_cards))
    return (bank, scope), (moved_bank, moved)


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("alternatives", "prefix"))
def test_original_literal_readers_survive_stable_card_id_renaming(scenario):
    """Keep both original local supplier controls under a registry relabeling.

    Args:
        scenario: Original alternative suppliers or the ordered Prompt prefix.
    """
    # Its original records are supplied
    # component premises, so this does not claim that a public clue admitted
    # them. Reversing labels changes every reference, not the original order.
    original, renamed = _original_literal_renaming_scopes(scenario)
    bank, scope = original
    moved_bank, moved = renamed
    assert scope.cards.tolist() == list(range(10))
    assert moved.cards.tolist() == list(range(49, 39, -1))
    assert scope.hidden.tolist() == moved.hidden.tolist() == [True] * 5 + [False] * 5
    assert scope.owned.tolist() == moved.owned.tolist() == scope.hidden.tolist()
    assert int(bank.focus_card_ids[0, 0, 0]) == 5
    assert int(moved_bank.focus_card_ids[0, 0, 0]) == 44
    candidates = bank.play_routes.candidate_ids[0, 0, 0]
    changed = moved_bank.play_routes.candidate_ids[0, 0, 0]
    np.testing.assert_array_equal(changed, np.where(candidates >= 0, 49 - candidates, -1))
    assert candidates[0, 0, :2].tolist() == [0, 1]
    if scenario == "prefix":
        assert candidates[0, 1, :2].tolist() == [2, -1]
        assert bank.play_routes.stage_identity_masks[0, 0, 0, 0, :2].tolist() == [2, 4]
    else:
        assert candidates[1, 0, :2].tolist() == [0, 1]
        assert bank.play_routes.stage_identity_masks[0, 0, 0, :2, 0].tolist() == [1, 2]

    # The independent ordinary oracle checks the same hidden physical frame.
    # Neither relabeling nor local interpretation may mutate its raw readers.
    raw = np.asarray(scope.raw).copy()
    oracle = matching_oracle.support(tuple(raw), tuple(scope.hidden.tolist()),
                                     tuple(scope.capacity.tolist()))
    assert oracle.feasible
    outputs = []
    for current_bank, current in (original, renamed):
        words, proof, sources = scope_records.advance(
            current.raw & current.ground, current.original_dependencies,
            current_bank, jnp.int32(0), jnp.int32(0), current)
        laws = scope_records.project_clues(
            words, proof, sources, current_bank, jnp.int32(0), jnp.int32(0), current)
        outputs.append((words, *laws))
        np.testing.assert_array_equal(current.raw, raw)
    for actual, expected in zip(outputs[1], outputs[0], strict=True):
        np.testing.assert_array_equal(actual, expected)

    # Keep the original prefix's exact three physical possibilities, rather
    # than accepting two equally over-narrowed answers after the rename.
    if scenario == "prefix":
        rank_twos = (1 << 1) | (1 << 11) | (1 << 21)
        assert outputs[0][0][:3].tolist() == [rank_twos, rank_twos, 4]
        assert raw[:3].tolist() == [rank_twos, rank_twos, 4]
    else:
        assert raw[:3].tolist() == [7, 7, 7]
    assert int(outputs[0][0][5]) == (8 if scenario == "prefix" else 32)
