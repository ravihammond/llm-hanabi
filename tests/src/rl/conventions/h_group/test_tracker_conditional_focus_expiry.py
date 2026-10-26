"""Retire a blocked focus without learning a new live conditional prerequisite."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import card_rules, records
from tests.src.rl.conventions.h_group import retained_clue_test_support, scenario_support


def _original_red_prefix_before_a_trusted_response():
    """Supply the original conditional prefix beside both real R3 copies.

    Returns:
        Genuine Alice boundary and the native original component group.
    """
    # R1 has three physical copies: two are held, and one stays in the deck.
    # Even after one plays, original0 can still physically be R1 or R2.
    game = scenario_support.Scenario(3, {
        0: (1, 0, 0, 6, 11), 1: (3, 2, 7, 12, 17),
        2: (2, 8, 13, 18, 23)}, draws=(9, 14, 19))
    words = jnp.asarray((3, 1, 1), jnp.uint32)
    allowed = ((words[:, None] >> jnp.arange(25, dtype=jnp.uint32)) & 1) != 0
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, 0, :3].set(
            allowed.astype(game.authority.card_knowledge.dtype))
        .at[0, 1, 0].set((jnp.arange(25) == 3).astype(
            game.authority.card_knowledge.dtype)))
    game.state = game.operations.initialize(game.authority)
    for action in (28, 14, 11):
        filler = game.advance(action)
        assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]

    # This is the archive's prior component relation, not a clue-admission
    # claim. A real trusted first response must still certify its later R2.
    old = records.empty_play_routes((1, 3))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(3), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, :2].set(jnp.asarray((1, 2), jnp.uint32)),
        old.stage_roles.at[..., 0, :2].set(jnp.asarray((1, 3), jnp.uint8)),
        old.candidate_ids.at[..., 0, 0, 0].set(1)
            .at[..., 0, 1, :2].set(jnp.asarray((0, 10), jnp.int32)),
        old.conditional.at[..., 0, 1].set(True))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 3)), 5, 2, 1)
    retained_clue_test_support.refresh(game)
    assert int(game.state.ready.grounded_masks[0, 2, 0, 0]) == 3
    assert int(game.state.ready.support_masks[0, 2, 0, 0]) == 3
    return game, group


def _play_the_original_or_other_known_red_one(game, original_response):
    """Use actual frozen permission before learning the later conditional card.

    Args:
        game: Genuine Alice boundary with the separately declared original prefix.
        original_response: Answer with named original1, or independent original2.
    """
    # Both R1 cards are independently known and playable. Only the named old
    # prefix response may certify the answering owner's later original0 R2.
    action = 6 if original_response else 7
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.fireworks[0, 0].sum()) == 1
    assert int(game.state.ready.support_masks[0, 2, 0, 0]) == (2 if original_response else 3)
    assert int(game.state.ready.ready_masks[0, 2, 0, 0, 2]) == (2 if original_response else 0)


@pytest.mark.jax
@pytest.mark.parametrize("original_response", (False, True),
                         ids=("uncertified-other-r1", "certified-original-r1"))
def test_publicly_blocked_focus_preserves_only_the_previously_learned_live_red_two(
        original_response):
    """Exhaust R3 without manufacturing a new R2 identity for an expired R4.

    Args:
        original_response: Whether the real old R1 response certified original0.
    """
    # The conditional control keeps R2 LIVE while its R4 focus dies.
    # The unrelated-copy control must retain its physically possible R1 sibling.
    game, group = _original_red_prefix_before_a_trusted_response()
    original_candidates = game.state.clues.play_routes.candidate_ids[0, :, group].tolist()
    _play_the_original_or_other_known_red_one(game, original_response)
    for action in (1, 0):
        preview = game.evaluate((action,))
        selected = game.advance(action)
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.discard_pile[0, :, 0, 2].sum()) == 2
    assert game.state.revealed_identities[0, (6, 10)].tolist() == [2, 2]
    assert int(game.state.hand_card_ids[0, 0, 0]) == 0
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert int(game.authority.player_hands[0, 0, 0].argmax()) == 1
    dead = int(card_rules.dead_mask(game.authority)[0])
    assert dead & 8 and not dead & 2

    # Public death ends the response. Its already certified identity survives;
    # merely removing the other candidate after expiry cannot certify a new one.
    assert int(game.state.literal_masks[0, 0]) == 3
    assert int(game.state.ready.grounded_masks[0, 2, 0, 0]) == 3
    assert int(game.state.ready.support_masks[0, 2, 0, 0]) == (2 if original_response else 3)
    assert game.state.ready.role_masks[0, 2, 0, 0].tolist() == [0] * 6
    assert game.state.ready.ready_masks[0, 2, 0, 0].tolist() == [0] * 3
    assert game.state.clues.play_routes.candidate_ids[0, :, group].tolist() == original_candidates
