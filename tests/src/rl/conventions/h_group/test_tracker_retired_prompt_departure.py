"""Keep an original Prompt's identity separate from its later replacement draw."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import records
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import retained_clue_test_support, scenario_support


def _original_red_one_prompt_before_external_completion():
    """Supply the original prior Prompt beside a physically independent R1.

    Returns:
        Genuine Alice boundary carrying the original Bob5 Prompt component.
    """
    # The archive supplies these prior unaries and the Prompt relation. Keep
    # all three R1 copies physical while real clues fund the later discard.
    game = scenario_support.Scenario(3, {
        0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
        2: (1, 8, 13, 18, 23)}, draws=(2, 8))
    identities = jnp.arange(25, dtype=jnp.uint32)
    words = jnp.asarray((1, 31, 2), jnp.uint32)
    allowed = ((words[:, None] >> identities) & 1) != 0
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, :, 0].set(
            allowed.astype(game.authority.card_knowledge.dtype)),
        colors_revealed=game.authority.colors_revealed.at[0, 1, 0, 0].set(1))
    game.state = game.operations.initialize(game.authority)
    for action in (28, 26, 21):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    old = records.empty_play_routes((1, 3))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(1), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1),
        old.stage_roles.at[..., 0, 0].set(2),
        old.candidate_ids.at[..., 0, 0, 0].set(5), old.conditional)
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 3)), 10, 0, 2)
    retained_clue_test_support.refresh(game)
    return game


def _play_independent_red_one_and_retain_the_original_prompt_identity(game):
    """Retire Bob's R1 obligation through Alice's genuine other-copy play.

    Args:
        game: Actual Alice boundary before her independently known R1 play.
    """
    # Public success changes usefulness while Bob5's broader literal Red stays.
    assert int(game.state.literal_masks[0, 5]) == 31
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 1
    preview = game.evaluate((5,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.fireworks[0, 0].sum()) == 1
    assert int(game.state.literal_masks[0, 5]) == 31
    assert int(game.state.ready.support_masks[0, 1, 1, 0]) == 1
    assert game.state.ready.role_masks[0, 1, 1, 0].tolist() == [0] * 6
    assert game.state.ready.ready_masks[0, 1, 1, 0].tolist() == [0] * 3


@pytest.mark.jax
def test_removed_retired_prompt_identity_cannot_identify_its_unrelated_draw():
    """Discard the original R1 while leaving its fresh replacement unknown."""
    # This fixture first retires the original Prompt, then removes that same card.
    # Both events use real authorities and the carried returned tracker state.
    game = _original_red_one_prompt_before_external_completion()
    _play_independent_red_one_and_retain_the_original_prompt_identity(game)
    replacement = int(game.authority.num_cards_dealt[0])
    assert bool(game.inspect_cards().known_trash_by_card[0, 1, 0])
    preview = game.evaluate((0,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(0)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert not bool((game.state.hand_card_ids == 5).any())
    assert int(game.state.revealed_identities[0, 5]) == 0
    assert int(game.state.hand_card_ids[0, 1, 4]) == replacement

    # The unrelated Y4 draw has a fresh ID and broad knowledge, including live
    # R2. It inherits none of the removed original's identity or response meaning.
    assert int(game.authority.player_hands[0, 1, 4].argmax()) == 8
    assert int(game.state.literal_masks[0, replacement]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, replacement])
    assert game.state.ready.role_masks[0, :, 1, 4].tolist() == [[0] * 6] * 3
    assert game.state.ready.ready_masks[0, :, 1, 4].tolist() == [[0] * 3] * 3
    assert not bool(game.state.ready.condition_flags[0, :, 1, 4].any())
    assert not bool((game.state.clues.play_routes.candidate_ids == replacement).any())
    report = game.inspect_cards()
    assert bool(report.complete.card_notes.all())
    assert int(report.card_note_masks[0, 1, 4, CardNoteKind.GROUNDED]) & 2
    assert not bool(report.known_trash_by_card[0, 1, 4])
    assert report.card_note_masks[0, 1, 4, 1:CardNoteKind.TRASH].tolist() == [0] * 7
