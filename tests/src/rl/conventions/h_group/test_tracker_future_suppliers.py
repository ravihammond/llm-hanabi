"""Keep established future suppliers separate from unrelated local uncertainty."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete, runtime_for)


@pytest.mark.jax
def test_seed_three_white_focus_reuses_the_original_clued_two_without_a_blind_finesse():
    """Keep the incoming meanings and the actual White response."""
    # Both archived functions use this same public boundary. One genuine replay
    # checks the incoming W3 Play/B3 Save and the selected supplier consequence.
    runtime = runtime_for(5)
    runtime.reset(3)
    for action in (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    assert int(runtime.authority.cur_player_idx.argmax()) == 3
    before = runtime.snapshot()
    assert before["hands"][4]["cards"][1]["physical_identity"] == "W2"
    assert before["hands"][4]["cards"][1]["meanings"]["good_touch"] == ["W2", "B2"]
    assert [before["hands"][2]["cards"][slot]["physical_identity"] for slot in (1, 0)] == ["Y2", "G2"]
    for slot in (0, 1):
        assert before["hands"][2]["cards"][slot]["meanings"]["good_touch"] == ["Y2", "G2", "B2"]
    clue = next(row for row in before["actions"] if row["action_id"] == 40)
    assert (clue["follows"], clue["violations"]) == (True, False)
    assert not clue["prompt_route"] and not clue["finesse_route"]
    assert clue["meaning_identities"] == {"delayed_play": ["W3"], "critical_save": ["B3"]}
    source, focus = (int(runtime.state.hand_card_ids[0, owner, slot])
                     for owner, slot in ((4, 1), (1, 0)))
    literal = int(runtime.state.literal_masks[0, source])
    assert literal & ((1 << 16) | (1 << 21)) == (1 << 16) | (1 << 21)
    assert runtime.advance(40) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)

    # The actual next observer is Emily, whose clued original supplies White2.
    # Literal W2/B2 information stays distinct from any new semantic deduction.
    after = runtime.snapshot()
    assert after["observer_seat"] == 4
    assert int(runtime.state.hand_card_ids[0, 4, 1]) == source
    assert int(runtime.state.hand_card_ids[0, 1, 0]) == focus
    assert int(runtime.state.literal_masks[0, source]) == literal
    assert "W3" in after["hands"][1]["cards"][0]["meanings"]["play"]
    connector, blind = (after["hands"][4]["cards"][slot] for slot in (1, 3))
    assert connector["literal_clued"] is True
    assert connector["meanings"]["good_touch"] == ["W2"]
    assert "W2" in connector["meanings"]["play"]
    assert "B2" not in connector["meanings"]["play"]
    assert blind["literal_clued"] is False
    assert "W2" not in blind["meanings"]["finesse"]
    assert "W2" not in blind["ready"]["finesse"]
    play = next(row for row in after["actions"] if row["action_id"] == 5)
    assert (play["follows"], play["violations"]) == (True, False)


def _visible_future_scope():
    """Declare the public Red3 and visible original Red4 supplier.

    Returns:
        Current original scope with an independent hidden Green/Blue prefix pair.
    """
    # Cathy originals10/14 are visible R4/R5. Original12 really denotes the
    # earlier revealed R3 component premise, while Alpha0/4 remain concealed.
    cards = jnp.asarray((10, 0, 14, 4), jnp.int32)
    words = jnp.asarray((8, 2099200, 16, 4198400), jnp.uint32)
    counts = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32)
    counts = counts.at[jnp.asarray((0, 1, 2, 10, 20, 3, 4))].add(-1)
    hidden = jnp.asarray((False, True, False, True))
    return scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32).at[12].set(2),
        raw=words, ground=words, positive=jnp.zeros(4, jnp.uint32),
        strong=jnp.zeros(4, jnp.bool_),
        original_dependencies=jnp.zeros((4, 2), jnp.uint32), hidden=hidden,
        owned=jnp.zeros(4, jnp.bool_), capacity=counts,
        dead=jnp.uint32(7 | (1 << 10) | (1 << 20)),
        playable=jnp.uint32(8 | 32 | 2048 | 32768 | 2097152),
        bits=provenance.card_bits(cards))


def _visible_future_groups(unrelated):
    """Declare the sole original Red4 beside two unrelated local prefix meanings.

    Args:
        unrelated: Also accept the independent Green3/Blue3 prefix group.

    Returns:
        Current native records, with original Red3 fulfillment retained.
    """
    # This fixture supplies original relationships directly. The component retains
    # that seam without reinstating its four-prefix Cartesian interpretation bank.
    bank = records.empty(1, Topology.standard(3))
    empty = bank.play_routes
    routes = records.make_play_routes(
        empty.identities.at[0, 0, 0, 0].set(4)
            .at[0, 0, 1, :2].set(jnp.asarray((12, 22), jnp.int8)),
        empty.alive.at[0, 0, 0, 0].set(True).at[0, 0, 1, :2].set(True),
        empty.stage_identity_masks.at[0, 0, 0, 0, :2].set(jnp.asarray((4, 8), jnp.uint32))
            .at[0, 0, 1, :2, 0].set(jnp.asarray((2048, 2097152), jnp.uint32)),
        empty.stage_roles.at[0, 0, 0, 0, :2].set(jnp.asarray((1, 3), jnp.uint8))
            .at[0, 0, 1, :2, 0].set(1),
        empty.candidate_ids.at[0, 0, 0, 0, :2, 0].set(jnp.asarray((12, 10), jnp.int32))
            .at[0, 0, 1, :2, 0, 0].set(0),
        empty.conditional.at[0, 0, 0, 0, 1].set(True))
    routes = routes.replace(done=routes.done.at[0, 0, 0, 0, 0].set(True),
        fulfilled_by=routes.fulfilled_by.at[0, 0, 0, 0, 0].set(12))
    return bank.replace(count=bank.count.at[0].set(2),
        accepted=bank.accepted.at[0, 0, :2].set(jnp.asarray((True, unrelated))),
        focus_card_ids=bank.focus_card_ids.at[0, 0, :2].set(jnp.asarray((14, 4))),
        play_routes=routes)


@jax.jit
def _project_future_group(bank, scope):
    """Read the real current local meanings and resulting original duties.

    Args:
        bank: Supplied original local groups with no cached expected outputs.
        scope: Independently specified visible, hidden and public card readers.

    Returns:
        Production support, semantic roles and response words.
    """
    # The same bounded reducers serve actual convention knowledge. They never
    # enumerate pairs of meanings from the two separate original clue groups.
    support, proof, sources = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    roles, ready, _ = scope_records.project_clues(support, proof, sources, bank, 0, 0, scope)
    return support, roles, ready


@pytest.mark.jax
@pytest.mark.parametrize("unrelated", (False, True), ids=("sole-group", "independent-prefix"))
def test_visible_original_future_supplier_survives_unrelated_local_prefix_ambiguity(unrelated):
    """Keep the sole visible supplier without an unrelated-prefix product.

    Args:
        unrelated: Retain both Green/Blue prefix alternatives in a separate group.
    """
    # Original12 already supplied R3. Its next and sole original supplier10 is
    # visible R4, regardless of the unrelated hidden Green2/Blue2 response pair.
    bank, scope = _visible_future_groups(unrelated), _visible_future_scope()
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 1)
    local = scope_records.views(routes, saves, focus, scope.raw,
                                scope.original_dependencies, scope)
    assert bool(accepted) is unrelated
    assert local.possible[:2].tolist() == [True, True]
    assert int(bank.play_routes.fulfilled_by[0, 0, 0, 0, 0]) == 12
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, :2, 0].tolist() == [12, 10]
    assert int(scope.revealed[12]) == 2
    assert scope.hidden.tolist() == [False, True, False, True]
    support, roles, ready = _project_future_group(bank, scope)
    assert support.tolist() == [8, 2099200, 16, 4198400]
    assert int(roles[0, 2]) == int(ready[0, 2]) == 8
    assert int(roles[2, 0]) == 16
    assert int(ready[2, 0]) == 0
    assert scope.raw.tolist() == [8, 2099200, 16, 4198400]
