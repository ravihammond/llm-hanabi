"""Require one certified action rather than different possible local replies."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    card_rules, discard_rules, knowledge, records, role_projection, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    discard_history_test_support, matching_test_support,
    retained_clue_test_support, scenario_support,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


_TOPOLOGY = Topology.standard(2)
_CONTEXT = jax.jit(partial(knowledge.prepare_context, topology=_TOPOLOGY))


def _original_local_reply_boundary(common):
    """Declare two compatible original lanes and derive their native facts.

    Args:
        common: Both lanes prescribe the same original, or different originals.

    Returns:
        Genuine deal and the actual shared context for its component records.
    """
    # This fixture supplied original alternatives directly. These current records
    # are likewise component premises, without a public-admission claim. The
    # R2/Y2 focus and both possible lower replies are concealed in Alice's hand.
    game = scenario_support.Scenario(2, {
        0: (0, 5, 1, 12, 17), 1: (2, 7, 10, 15, 20)})
    game.authority = game.authority.replace(info_tokens=jnp.zeros_like(game.authority.info_tokens))
    first = 2081 if common else 2049
    discard_history_test_support.set_literal_hand(
        game, 0, (first, 2080, 66, 4096, 131072), (2,))
    empty = records.empty_play_routes((1, 2))
    candidates = jnp.asarray((0, 0 if common else 1), jnp.int32)
    routes = records.make_play_routes(
        empty.identities.at[..., :2].set(jnp.asarray((1, 6), jnp.int8)),
        empty.alive.at[..., :2].set(True),
        empty.stage_identity_masks.at[..., :2, 0].set(jnp.asarray((1, 32), jnp.uint32)),
        empty.stage_roles.at[..., :2, 0].set(3),
        empty.candidate_ids.at[..., :2, 0, 0].set(candidates), empty.conditional)
    state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 2)), 2, 1, 0, observer=0)
    context = _CONTEXT(state, game.authority)
    prepared = knowledge.project_ready(context, state.clues, _TOPOLOGY)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game, context


def _assert_each_original_lane_has_its_own_reply(game, context, common):
    """Prove the quantified-action premise through current local group laws.

    Args:
        game: Native original records with no supplied readiness answer.
        context: Actual prepared Alice SELF scope with her own hand concealed.
        common: Both lanes point at original0, rather than different originals.
    """
    # Each lane separately has a playable response. The retained union must
    # still certify one same action before the whole catalogue counts it.
    scope = scope_records.ScopeInputs(*(field[0, 0, 0] for field in context.inputs))
    routes, saves, focus, _ = scope_records.group_at(game.state.clues, 0, 0, 0)
    local = scope_records.views(routes, saves, focus, context.support[0, 0, 0],
        context.dependencies[0, 0, 0], scope)
    assert local.possible.tolist() == [True, True] + [False] * 8
    assert scope.hidden[:5].tolist() == [True] * 5
    for lane, word in enumerate((1, 32)):
        present = jnp.zeros(10, jnp.bool_).at[lane].set(True)
        _, ready = role_projection.group_laws(routes, saves, focus, scope.cards,
            local.domains[lane], local.domains, present, local.domains, scope.playable)
        expected = [0] * 10
        expected[0 if common else lane] = word
        assert ready[:, 2].tolist() == expected


def _assert_original_availability_guards(game, mode):
    """Keep actual geometric Chop and unrelated safe plays out of the proof.

    Args:
        game: Actual current boundary with its produced native card facts.
        mode: Split replies, common reply, explicit unresolved or empty context.
    """
    # Chop is an unmarked original0 in every physical control. No card is
    # independently known Trash, and no omitted hand position supplies a play.
    facts = discard_rules.actor_facts(game.state, game.authority)
    assert facts.chop.tolist() == [[True, False, False, False, False]]
    assert not bool(facts.known[0, 0].any())
    actions = jnp.arange(5, 10, dtype=jnp.int32)[None]
    plays = card_rules.prepare_plays(game.state, game.authority, actions,
                                    jnp.ones((1, 5), jnp.bool_), _TOPOLOGY)
    verdict = card_rules.classify_prepared_plays(game.state, plays)
    expected = [mode == "common"] + [False] * 4
    assert verdict.follows.tolist() == [expected]
    if mode == "split":
        assert not bool(plays.known.any())
        assert not bool(game.state.ready.ready_masks[0, 0, 0].any())


@pytest.mark.jax
@pytest.mark.parametrize("mode", ("split", "common", "unresolved", "empty"))
def test_original_availability_requires_one_individually_certified_action(mode):
    """Retain the action quantifier and incomplete/nonempty controls.

    Args:
        mode: Original alternative disagreement, agreement or failed context.
    """
    # The empty control uses an existing genuine deal with independently
    # impossible ordinary inputs. Native initialization discovers empty support;
    # the explicit unresolved control instead retains a valid original context.
    if mode == "empty":
        game = matching_test_support._impossible_original_literal_frame()
        game.authority = game.authority.replace(info_tokens=jnp.zeros_like(game.authority.info_tokens))
        assert game.state.ready.support_masks[0, 0, 0].tolist() == [0] * 5
    else:
        common = mode != "split"
        game, context = _original_local_reply_boundary(common)
        _assert_each_original_lane_has_its_own_reply(game, context, common)
        game.state = game.state.replace(unresolved=jnp.asarray([mode == "unresolved"]))
    _assert_original_availability_guards(game, mode)
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((game.state, game.authority))]
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    requested = jnp.asarray((0, 5, 6), jnp.int32)
    assert legal[requested].astype(jnp.bool_).tolist() == [True] * 3
    mask = jnp.zeros_like(legal, jnp.bool_).at[requested].set(True)
    full = catalogue_for(2)(game.state, game.authority, mask[None])
    failed = mode in ("unresolved", "empty")
    assert full.evidence.actions_available.tolist() == [mode == "common"]
    assert full.evidence.completeness.actions_available.tolist() == [not failed]
    wanted = [mode == "split", mode == "common", False]
    rejected = [mode == "common", mode == "split", not failed]
    assert full.result.follows[:, requested].tolist() == [wanted]
    assert full.result.violations[:, requested].tolist() == [rejected]
    assert full.result.unresolved[:, requested].tolist() == [[failed] * 3]
    assert full.result.capacity_overflow[:, requested].tolist() == [[False] * 3]
    narrow = game.evaluate(tuple(requested.tolist()))
    for actual, canonical in zip(jax.tree.leaves(narrow), jax.tree.leaves(full.result), strict=True):
        np.testing.assert_array_equal(actual, canonical[:, requested])
    for before, after in zip(original, jax.tree.leaves((game.state, game.authority)), strict=True):
        np.testing.assert_array_equal(before, after)
