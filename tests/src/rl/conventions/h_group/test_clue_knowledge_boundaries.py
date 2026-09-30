"""Keep giver evidence distinct from recipient interpretation of a clue."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, game_topology, hsm_types, semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases


@pytest.fixture(scope="module")
def operations():
    """Reuse compiled selected updates, action evidence, and observer projections."""
    topology = game_topology.Topology.standard(3)
    machine = semantic_model.HSM(topology)
    return (
        jax.jit(machine.initialize),
        jax.jit(machine.step_selected),
        jax.jit(lambda state, boundary: authority.project_safe_actions(
            state, boundary, jnp.asarray([[0]]), topology, all_outer=True,
        )[0]),
        jax.jit(lambda state, boundary, actions, legal: semantic_model.evaluate_actions_profiled(
            state, boundary, actions, legal, topology,
        )),
    )


def giver_one_position(color, giver, known):
    """Build a playable giver one with either certain or uncertain color.

    Args:
        color: Color of the one and the two to be clued.
        giver: Acting seat; other roles rotate with this seat.
        known: Whether the giver knows the one's color.

    Returns:
        Authority state and recipient seat.
    """
    hands = ((0, 7, 13, 18, 22), (1, 8, 12, 17, 23), (2, 9, 14, 19, 24))
    before = cases.authority_boundary(3, {
        (giver + role) % 3: tuple(((i // 5 + color) % 5) * 5 + i % 5 for i in hand)
        for role, hand in enumerate(hands)
    }, fireworks=(0, 0, 0, 0, 0))
    knowledge = jax.nn.one_hot(color * 5, 25) if known else (
        jnp.arange(25) % 5 == 0
    ).astype(jnp.float32)
    before = before.replace(
        cur_player_idx=jnp.zeros_like(before.cur_player_idx).at[0, giver].set(1),
        card_knowledge=before.card_knowledge.at[0, giver, 0].set(knowledge),
        ranks_revealed=before.ranks_revealed.at[0, giver, 0, 0].set(1),
    )
    return before, (giver + 1) % 3


@pytest.mark.jax
@pytest.mark.parametrize("color", range(5))
@pytest.mark.parametrize("giver", range(3))
@pytest.mark.parametrize("known", [False, True])
def test_giver_one_knowledge_controls_two_save(operations, color, giver, known):
    """Seeing the giver's physical one must not manufacture giver certainty."""
    initialize, step, project, _ = operations
    before, target = giver_one_position(color, giver, known)
    after = cases.after_clue(before, target=target, rank=1, next_player=target)
    update = step(initialize(before), before, after, jnp.asarray([21]),
                  jnp.asarray([True]), jnp.asarray([False]))
    views = project(update.next_state, after)
    assert update.follows.tolist() == [True]
    assert not bool(update.capacity_overflow[0])
    for observer in range(3):
        notes, _ = cases.observer_card_notes(views, observer)
        save = int(notes[target, 0, hsm_types.CardNoteKind.TWO_SAVE])
        assert bool(save & (1 << (color * 5 + 1))) == (not known), observer
        if known:
            assert int(notes[target, 0, hsm_types.CardNoteKind.PLAY]) & (1 << (color * 5 + 1))


def catalogue_position(kind):
    """Create an active example of each clue-check family.

    Args:
        kind: Direct Play, connection, Save, or bad-touch scenario.

    Returns:
        A three-player boundary with an unknown card in giver slot zero.
    """
    if kind == "giver_one":
        return giver_one_position(0, 0, False)[0]
    hands = {0: (5, 10, 15, 20, 6), 1: (7, 11, 16, 21, 1),
             2: (2, 8, 12, 17, 22)}
    heights = (2 if kind == "direct" else 1, 0, 0, 0, 0)
    if kind == "five":
        hands[2] = (4, 8, 12, 17, 22)
    if kind == "two":
        hands[1], hands[2] = (7, 11, 16, 21, 3), (1, 8, 12, 17, 22)
        heights = (0, 0, 0, 0, 0)
    if kind == "bad_touch":
        hands[1] = (7, 11, 16, 21, 0)
    before = cases.authority_boundary(3, hands, fireworks=heights)
    if kind in {"prompt", "established"}:
        knowledge = (jnp.arange(25) < 5).astype(jnp.float32) if kind == "prompt" else (
            jax.nn.one_hot(1, 25)
        )
        before = before.replace(
            card_knowledge=before.card_knowledge.at[0, 1, 4].set(knowledge),
            colors_revealed=before.colors_revealed.at[0, 1, 4, 0].set(1),
        )
    if kind == "critical":
        before = before.replace(discard_pile=before.discard_pile.at[0, 0, 0, 2].set(1))
    if kind == "known_trash":
        before = before.replace(
            fireworks=before.fireworks.at[0, 2, 0].set(1),
            score=before.score + 1,
            info_tokens=before.info_tokens.at[0, -1].set(0),
            card_knowledge=before.card_knowledge.at[0, 0, 1].set(jax.nn.one_hot(10, 25)),
        )
    return before


def catalogue_legality(before):
    """Build the legal non-noop catalogue from public tokens and visible hands.

    Args:
        before: Boundary where seat zero gives clues to seats one and two.

    Returns:
        One row of legal action flags in canonical three-player order.
    """
    identities = np.argmax(np.asarray(before.player_hands).reshape(3, 5, 25), axis=-1)
    legal = np.ones((1, 30), dtype=bool)
    tokens = int(jnp.sum(before.info_tokens))
    legal[0, :5] = tokens < 8
    for target in (1, 2):
        for value in range(5):
            legal[0, 10 + 5 * (target - 1) + value] = tokens > 0 and value in identities[target] // 5
            legal[0, 20 + 5 * (target - 1) + value] = tokens > 0 and value in identities[target] % 5
    return jnp.asarray(legal)


def assert_following_clue_survives(operations, state, before, action, focus):
    """Check that all observers retain an accepted clue's actual focus meaning.

    Args:
        operations: Compiled HSM operations shared by these cases.
        state: HSM state before the clue.
        before: Matching game boundary.
        action: Legal clue classified FOLLOWS by the giver.
        focus: Stable focus ID selected by the giver.
    """
    _, step, project, _ = operations
    color = action < 20
    base = 10 if color else 20
    target, value = (action - base) // 5 + 1, (action - base) % 5
    after = cases.after_clue(before, target=target, next_player=target,
                             **{"color" if color else "rank": value})
    update = step(state, before, after, jnp.asarray([action]),
                  jnp.asarray([True]), jnp.asarray([False]))
    assert update.follows.tolist() == [True]
    assert not bool(update.capacity_overflow[0])
    views = project(update.next_state, after)
    slot = focus % 5
    identity = int(jnp.argmax(before.player_hands[0, target, slot]))
    for observer in range(3):
        notes, _ = cases.observer_card_notes(views, observer)
        meanings = int(jnp.bitwise_or.reduce(
            notes[target, slot, int(hsm_types.CardNoteKind.PLAY):-1]
        ))
        assert meanings & (1 << identity), (action, observer, focus)


@pytest.mark.jax
@pytest.mark.parametrize("kind, check, action", [
    ("direct", "direct_route", 15), ("finesse", "finesse_route", 15),
    ("prompt", "prompt_route", 15), ("established", "direct_route", 15),
    ("five", "five_save_meaning", 29), ("two", "two_save_meaning", 26),
    ("critical", "critical_save_meaning", 15), ("bad_touch", "focus_bad_touch", 10),
    ("giver_one", "two_save_meaning", 21), ("known_trash", "known_trash", 1),
])
def test_all_checks_ignore_hidden_giver_truth(operations, kind, check, action):
    """Check every output and observer update across indistinguishable giver deals."""
    initialize, _, _, profile = operations
    before = catalogue_position(kind)
    changed = before.replace(player_hands=before.player_hands.at[0, 0, 0].set(cases.card(15)))
    actions = jnp.arange(30, dtype=jnp.int32)[None]
    legal = catalogue_legality(before)
    state = initialize(before)
    original = profile(state, before, actions, legal)
    swapped = profile(initialize(changed), changed, actions, legal)
    assert bool(getattr(original.evidence, check)[0, action])
    assert not bool(jnp.any(original.result.capacity_overflow))
    for (path, value), (_, other) in zip(
        jax.tree_util.tree_flatten_with_path(original)[0],
        jax.tree_util.tree_flatten_with_path(swapped)[0],
    ):
        np.testing.assert_array_equal(value, other, err_msg=str(path))
    follows = np.asarray(original.result.follows[0]) & np.asarray(legal[0])
    for clue in np.flatnonzero(follows & (np.arange(30) >= 10)):
        focuses = np.asarray(original.evidence.focus_card_ids[0, clue])
        focus = int(focuses[focuses >= 0][0])
        assert_following_clue_survives(operations, state, before, int(clue), focus)
