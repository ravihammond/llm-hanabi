"""Interpret duplicate twos using what the clue giver can know."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority, game_topology, hsm_types, semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases


@pytest.fixture(scope="module")
def evaluator():
    """Compile selected clues and observer notes once for the scenario matrix."""
    topology = game_topology.Topology.standard(3)
    machine = semantic_model.HSM(topology)
    initialize = jax.jit(machine.initialize)
    step = jax.jit(machine.step_selected)
    project = jax.jit(lambda state, boundary: authority.project_safe_actions(
        state, boundary, jnp.asarray([[0]]), topology, all_outer=True,
    )[0])
    return initialize, step, project


def duplicate_position(color, giver, duplicate):
    """Build a two clue with one duplicate and explicit giver knowledge.

    Args:
        color: Color whose two appears twice.
        giver: Acting seat, rotated together with the other roles.
        duplicate: Location and knowledge of the duplicate card.

    Returns:
        Authority before the clue and the recipient seat.
    """
    identity = color * 5 + 1
    hands = [[3, identity, 12, 22, 4], [identity, 7, 13, 23, 9],
             [2, 8, 14, 24, 18]]
    if duplicate.startswith("third"):
        slot = 0 if duplicate == "third_chop" else 1
        hands[0][1], hands[2][slot] = hands[2][slot], hands[0][1]
    if duplicate == "giver_chop":
        hands[0][0], hands[0][1] = hands[0][1], hands[0][0]
    before = cases.authority_boundary(3, {
        (giver + role) % 3: tuple(hand) for role, hand in enumerate(hands)
    }, fireworks=(0, 0, 0, 0, 0))
    before = before.replace(cur_player_idx=jax.nn.one_hot(jnp.asarray([giver]), 3))
    if duplicate in {"known", "rank_only"}:
        knowledge = jax.nn.one_hot(identity, 25) if duplicate == "known" else (
            jnp.arange(25) % 5 == 1
        ).astype(jnp.float32)
        # These domains can follow from negative clues; the card has no
        # positive touch that would independently promise its usefulness.
        before = before.replace(
            card_knowledge=before.card_knowledge.at[0, giver, 1].set(knowledge),
        )
    return before, (giver + 1) % 3


@pytest.mark.jax
@pytest.mark.parametrize("color", range(5))
@pytest.mark.parametrize("giver", range(3))
@pytest.mark.parametrize("duplicate", [
    "hidden", "rank_only", "known", "third", "third_chop", "giver_chop",
])
def test_two_save_respects_giver_knowledge(evaluator, color, giver, duplicate):
    """Retain hidden-duplicate Saves without admitting known off-chop duplicates."""
    initialize, step, project = evaluator
    before, target = duplicate_position(color, giver, duplicate)
    after = cases.after_clue(before, target=target, rank=1, next_player=target)
    update = step(initialize(before), before, after, jnp.asarray([21]),
                  jnp.asarray([True]), jnp.asarray([False]))
    views = project(update.next_state, after)
    allowed = duplicate not in {"known", "third"}
    save = int(hsm_types.CardNoteKind.TWO_SAVE)
    identity = 1 << (color * 5 + 1)

    assert update.follows.tolist() == [allowed]
    assert not bool(update.capacity_overflow[0])
    for observer in range(3):
        assert bool(views.variant_live[0, observer])
        mask = int(views.card_notes.masks[0, observer, target, 0, save])
        assert bool(mask & identity) == allowed
