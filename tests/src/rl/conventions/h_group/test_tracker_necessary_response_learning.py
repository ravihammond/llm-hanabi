"""Learn an original focus only when its own response supplies necessary evidence."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, provenance
from rl.conventions.h_group.game_topology import Topology
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.conventions.h_group.response_learning_test_support import (
    original_response_boundary)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete, runtime_for)


PREFIXES = {
    3: (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13),
    0: (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
        31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20),
}
_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(5)))


def _independent_weak_touch(runtime, supplier, actor, identity):
    """Declare the source's independent weak note through current original inputs.

    Args:
        runtime: Actual public replay retaining its authority and original tracker.
        supplier: Stable original responding card, still in actor slot3.
        actor: Actual physical owner of that original response card.
        identity: Independently supplied weak identity from the original control.
    """
    # This is the archive's explicit independent-evidence premise. Weak1 avoids
    # creating a second useful-copy promise, and no focus response is supplied.
    state, bank = runtime.state, runtime.state.clues
    group = int(bank.count[0])
    bank = bank.replace(count=bank.count.at[0].add(1),
        giver=bank.giver.at[0, group].set((actor + 1) % 5),
        target=bank.target.at[0, group].set(actor),
        kind=bank.kind.at[0, group].set(1),
        value=bank.value.at[0, group].set(identity % 5),
        touched_card_ids=bank.touched_card_ids.at[0, group, 3].set(supplier),
        accepted=bank.accepted.at[0, :, group].set(True),
        touch_masks=bank.touch_masks.at[0, :, group, 3].set(1 << identity),
        touch_strength=bank.touch_strength.at[0, :, group, 3].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, :, group, 3].set(
            provenance.card_bits(jnp.int32(supplier))))
    state = state.replace(clues=bank)
    prepared = _prepare(state, boundary_inspection.batch(runtime.authority))
    assert prepared.unresolved.tolist() == [False]
    runtime.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)


def _response_boundary(seed, independent):
    """Reuse the real Red or Green response history and its original weak control.

    Args:
        seed: Original Red3 or protected Green0 regression history.
        independent: Whether the responding original also receives the weak input.

    Returns:
        Runtime, recipient/slot, lower identity, focus original and supplier original.
    """
    # The production runtime owns every deal, clue, turn and replacement draw.
    # Reusing its executables across reset does not reuse facts between games.
    runtime = runtime_for(5)
    runtime.reset(seed)
    for action in PREFIXES[seed]:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    actor, owner, slot, lower, focus, supplier = (
        (2, 4, 1, 11, 18, 32) if seed == 0 else (1, 2, 2, 1, 23, 26))
    assert int(runtime.authority.cur_player_idx.argmax()) == actor
    assert int(runtime.state.hand_card_ids[0, owner, slot]) == focus
    assert int(runtime.state.hand_card_ids[0, actor, 3]) == supplier
    assert not bool(runtime.state.literal_positive[0, supplier])
    assert int(runtime.state.ready.good_touch_masks[0, actor, actor, 3]) == 0
    if independent:
        _independent_weak_touch(runtime, supplier, actor, lower)
        assert int(runtime.state.ready.good_touch_masks[0, actor, actor, 3]) == 1 << lower
    return runtime, owner, slot, lower, focus, supplier


@pytest.mark.jax
@pytest.mark.parametrize("seed, independent", ((3, False), (0, False), (3, True)),
                         ids=("red-necessary", "green-necessary", "red-independent-weak"))
def test_original_response_learns_the_higher_focus_only_when_its_meaning_is_necessary(
        seed, independent):
    """Keep all Red, Green and independent-weak response controls.

    Args:
        seed: Actual original Red or Green history.
        independent: Independent weak permission prevents choosing the focus meaning.
    """
    # Each original focus starts with adjacent lower/higher identities. The
    # actual responding card can resolve it only without another play reason.
    runtime, owner, slot, lower, focus, supplier = _response_boundary(seed, independent)
    pair = (1 << lower) | (1 << (lower + 1))
    assert int(runtime.state.ready.support_masks[0, owner, owner, slot]) == pair
    before = runtime.snapshot()
    play = next(row for row in before["actions"] if row["action_id"] == 7)
    assert play["rules"]["finesse_response"]["follows"] is True
    assert (play["follows"], play["violations"]) == (True, False)
    assert runtime.advance(7) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, supplier]) == lower
    assert int(runtime.state.hand_card_ids[0, owner, slot]) == focus
    expected = pair if independent else 1 << (lower + 1)
    assert int(runtime.state.ready.support_masks[0, owner, owner, slot]) == expected
    if independent:
        return

    # The retained higher identity supplies the next real connected clue. The
    # Green history first takes Donald's recorded unrelated discard opportunity.
    if seed == 0:
        assert runtime.advance(2) == {"follows": True, "violations": False}
        assert_runtime_complete(runtime)
    action, identity = (25, "G4") if seed == 0 else (8, "R4")
    clue = next(row for row in runtime.snapshot()["actions"] if row["action_id"] == action)
    assert (clue["follows"], clue["violations"]) == (True, False)
    assert clue["meaning_identities"]["delayed_play"] == [identity]


@pytest.mark.jax
def test_later_local_green_clue_does_not_reconstruct_a_cross_group_response_choice():
    """Keep the real response and local reclue without a cross-group theorem."""
    # The source explicitly supplies two original Prompt groups on the same R2.
    # A real public response cannot select an explanation that neither local
    # group requires. The original older/newer focus IDs remain8 and10.
    # Leave the second R4 in the deck. Drawing it here would independently
    # identify the older G4 before the later literal Green clue can do so.
    game = original_response_boundary("none", unrelated=True, response_draw=6)
    before = game.state.clues.play_routes
    assert game.state.clues.focus_card_ids[0, 2, jnp.asarray([6, 8])].tolist() == [8, 10]
    assert int(game.state.hand_card_ids[0, 0, 2]) == 3
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 8200
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076
    assert before.candidate_ids[0, 2, jnp.asarray([6, 8]), 0, 0, 0].tolist() == [3, 3]
    assert before.stage_roles[0, 2, jnp.asarray([6, 8]), 0, 0].tolist() == [2, 2]
    preview = game.evaluate((6,))
    selected = game.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2
    assert int(game.authority.player_hands[0, 0, -1].argmax()) == 6
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 8200
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076

    # The later actual Green clue now directly identifies Cathy's older G4.
    # The separate R3/W3 group retains its ambiguity: inferring newer R3 from
    # an earlier OR between different groups is the retired source assertion.
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    preview = game.evaluate((10,))
    selected = game.advance(10)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.state.hand_card_ids[0, 2, jnp.asarray([0, 2])].tolist() == [8, 10]
    assert int(game.state.ready.support_masks[0, 2, 2, 0]) == 8192
    assert int(game.state.ready.role_masks[0, 2, 2, 0, 0]) == 8192
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076
    after = game.state.clues.play_routes
    assert after.candidate_ids[0, 2, jnp.asarray([6, 8]), 0, 0, 0].tolist() == [3, 3]
    assert after.done[0, 2, jnp.asarray([6, 8]), 0, 0].tolist() == [True, True]
    assert after.fulfilled_by[0, 2, jnp.asarray([6, 8]), 0, 0].tolist() == [3, 3]
