"""Keep complete public action reports faithful to native response obligations."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import retained_clue_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def _original_blue_response_boundary(response):
    """Produce the original B1 response from current native records.

    Args:
        response: Current Prompt2 or Finesse3 stage kind on Alice's original4.

    Returns:
        Copy-valid game with the actual prepared original response facts.
    """
    # The source declares this prior relationship directly. Current records
    # preserve the same B1original4 before Bob's B2focus9 without claiming that
    # an actual public clue admitted a giver's own hidden connector.
    game = scenario_support.Scenario(2, {
        0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    game.authority = game.authority.replace(info_tokens=jnp.zeros_like(game.authority.info_tokens))
    if response == 2:
        # The original Blue clue also excludes Blue from all four untouched
        # originals. Keep those ordinary negatives beside its positive mark.
        blue = 31 << 20
        words = jnp.full((5,), ((1 << 25) - 1) & ~blue, jnp.uint32).at[4].set(blue)
        bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, 0].set(
                ((bits & words[:, None]) != 0).astype(game.authority.card_knowledge.dtype)),
            colors_revealed=game.authority.colors_revealed.at[0, 0, 4, 4].set(1))
        game.state = game.state.replace(literal_masks=game.state.literal_masks.at[0, :5].set(words),
            literal_positive=game.state.literal_positive.at[0, 4].set(True))
    old = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(21), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1 << 20),
        old.stage_roles.at[..., 0, 0].set(response),
        old.candidate_ids.at[..., 0, 0, 0].set(4), old.conditional)
    state, group = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 2)), 9, 0, 1)
    bank = state.clues.replace(value=state.clues.value.at[0, group].set(4))
    game.state = state.replace(clues=bank, early_game=jnp.zeros((1, 2), jnp.bool_))
    retained_clue_test_support.refresh(game)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("response", (2, 3), ids=("prompt", "finesse"))
@pytest.mark.parametrize("overflow", (False, True), ids=("complete", "stored-overflow"))
def test_full_catalogue_preserves_original_response_priority_and_failure(response, overflow):
    """Keep both original response kinds and both persistent failure controls.

    Args:
        response: Native original Prompt2 or compulsory Finesse3.
        overflow: Original explicit persistent capacity-failure premise.
    """
    # The actual producer first establishes original4's response. Only then is
    # the source's independent stored-failure flag supplied to the public paths.
    game = _original_blue_response_boundary(response)
    assert int(game.state.ready.role_masks[0, 0, 0, 4, response - 1]) == 1 << 20
    assert int(game.state.ready.ready_masks[0, 0, 0, 4, response - 1]) == 1 << 20
    game.state = game.state.replace(capacity_overflow=jnp.asarray([overflow]))
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    profile = catalogue_for(2)(game.state, game.authority, legal[None].astype(jnp.bool_))
    candidate = game.evaluate(tuple(range(Topology.standard(2).action_count)))
    for wanted, observed in zip(jax.tree.leaves(candidate), jax.tree.leaves(profile.result), strict=True):
        assert jnp.array_equal(wanted, observed)
    if overflow:
        assert not bool(candidate.follows.any())
        assert not bool(candidate.violations.any())
        assert candidate.capacity_overflow.tolist() == legal[None].astype(jnp.bool_).tolist()
    else:
        assert not bool(candidate.capacity_overflow.any())
        assert not bool(candidate.unresolved.any())
        assert bool(candidate.follows[0, 9])
        assert bool(candidate.follows[0, 0]) is (response == 2)
        assert bool(candidate.violations[0, 0]) is (response == 3)
        assert profile.evidence.rule_violations[0, :5, RuleKind.FINESSE_RESPONSE].tolist() == [
            response == 3] * 5
