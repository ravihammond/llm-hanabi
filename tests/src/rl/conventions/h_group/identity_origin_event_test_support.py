"""Compose declared original identity meanings with genuine public retirements."""

import jax.numpy as jnp

from rl.conventions.h_group import records
from tests.src.rl.conventions.h_group import retained_clue_test_support, scenario_support


def _declare_original_red_unaries(game, unresolved):
    """Supply the original broad Red knowledge before a separate public event.

    Args:
        game: Actual Alice boundary after Cathy's genuine Red1 play.
        unresolved: Keep two original Red candidates in the tentative control.
    """
    # Alice independently knows the R2 she will play. Bob's original5 remains
    # broadly Red, so later retention cannot pass by reading his literal alone.
    unaries = [(0, 0, 2), (1, 0, 31), (2, 0, 4)]
    if unresolved:
        unaries.append((1, 1, 31))
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    for owner, slot, word in unaries:
        allowed = ((bits & jnp.uint32(word)) != 0).astype(
            game.authority.card_knowledge.dtype)
        game.authority = game.authority.replace(card_knowledge=
            game.authority.card_knowledge.at[0, owner, slot].set(allowed))
        original = game.state.hand_card_ids[0, owner, slot]
        game.state = game.state.replace(literal_masks=
            game.state.literal_masks.at[0, original].set(jnp.uint32(word)))
    game.authority = game.authority.replace(colors_revealed=
        game.authority.colors_revealed.at[0, 1, 0, 0].set(1))
    game.state = game.state.replace(literal_positive=
        game.state.literal_positive.at[0, 5].set(True))


def _original_origin_records(origin):
    """Declare four current origins and the unresolved original-window control.

    Args:
        origin: Play, named Two Save, Prompt, ordinary Fin or tentative window.

    Returns:
        Native Play/Save inputs and their original focus and recipient.
    """
    # The approved current component uses named Two Save R2 for the archive's
    # generic SaveR1. This is an explicit prior, never a claim of Save admission.
    routes = records.empty_play_routes((1, 3))
    saves = records.empty_save_routes((1, 3))
    connection = origin in ("prompt", "finesse", "unresolved-deferred")
    if origin == "two-save":
        saves = records.make_save_routes(
            saves.identities.at[..., 0].set(1), saves.kinds.at[..., 0].set(4),
            saves.alive.at[..., 0].set(True))
    else:
        routes = records.make_play_routes(
            routes.identities.at[..., 0].set(2 if connection else 1),
            routes.alive.at[..., 0].set(True),
            routes.stage_identity_masks.at[..., 0, 0].set(2 if connection else 0),
            routes.stage_roles.at[..., 0, 0].set(
                2 if origin == "prompt" else 3 if connection else 0),
            routes.candidate_ids.at[..., 0, 0, 0].set(5 if connection else -1)
                .at[..., 0, 0, 1].set(6 if origin == "unresolved-deferred" else -1),
            routes.conditional.at[..., 0, 0].set(origin == "unresolved-deferred"))
    return routes, saves, 11 if connection else 5, 2 if connection else 1


def original_identity_before_public_completion(origin):
    """Build a real Red1 board before supplying the original identity premise.

    Args:
        origin: Current evidence origin used by this independent event control.

    Returns:
        Actual Alice boundary and the declared original group's ordinal.
    """
    # A genuine Rank1 identifies Cathy's R1; the intervening Green clue is real.
    # Its later play consumes that card and the actual first replacement draw.
    game = scenario_support.Scenario(3, {
        0: (1, 5, 10, 15, 20), 1: (1, 2, 12, 17, 22),
        2: (0, 2, 13, 18, 23)}, draws=(14, 9, 8))
    for action in (25, 12, 5):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    _declare_original_red_unaries(game, origin == "unresolved-deferred")
    routes, saves, focus, target = _original_origin_records(origin)
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, routes, saves, focus, 0, target)
    retained_clue_test_support.refresh(game)
    return game, group


def complete_red_two_from_the_other_original(game):
    """Publicly play Alice's independent known R2 without moving Bob's original.

    Args:
        game: Actual Alice boundary with the separately declared original meaning.
    """
    # Frozen permission comes from Alice's independent unary, before the public
    # reveal retires any useful role or supplies another observer with evidence.
    assert int(game.state.hand_card_ids[0, 0, 0]) == 0
    assert int(game.state.ready.support_masks[0, 0, 0, 0]) == 2
    preview = game.evaluate((5,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[2, 0, 0, 0, 0]]
    assert int(game.state.revealed_identities[0, 0]) == 1
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
