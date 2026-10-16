"""Keep original semantic owner scopes separate across independent games."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import action_diagnostics, card_rules, knowledge, records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import (
    matching_oracle, record_support, scenario_support)


_PREPARE_CONTEXT = jax.jit(partial(
    knowledge.prepare_context, topology=Topology.standard(2)))


def _original_shared_owner_boundaries():
    """Declare the original two games on the same copy-consistent physical deal.

    Returns:
        Current two-game records and the matching genuine authority geometry.
    """
    # The original actual Alpha hand starts R2/R1/R3/R4/R5; Bob holds Y1..Y5.
    # Only the first literal word is ambiguous, and both games share this deal.
    physical = scenario_support.arranged_authority(
        2, {0: (1, 0, 2, 3, 4), 1: (5, 6, 7, 8, 9)})
    authority = jax.tree.map(lambda value: jnp.stack((value, value)), physical)
    state = record_support.prepared_state(2, batch_size=2)
    words = jnp.asarray((3, 1, 4, 8, 16, 32, 64, 128, 256, 512), jnp.uint32)
    state = state.replace(literal_masks=state.literal_masks.at[:, :10].set(words))

    # This fixture supplies a direct R2 meaning as an explicit input record.
    # Preserve the same nonempty payload in game one, where acceptance is off,
    # so neither shared scope preparation nor batching can import its neighbor.
    bank, old = state.clues, state.clues.play_routes
    routes = records.make_play_routes(
        old.identities.at[:, 0, 0, 0].set(jnp.int8(1)),
        old.alive.at[:, 0, 0, 0].set(True),
        old.stage_identity_masks, old.stage_roles, old.candidate_ids, old.conditional)
    bank = bank.replace(count=jnp.ones(2, jnp.int32),
        giver=bank.giver.at[:, 0].set(1), target=bank.target.at[:, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[:, 0, 0].set(0),
        accepted=bank.accepted.at[0, 0, 0].set(True), play_routes=routes)
    return state.replace(clues=bank), authority


def _assert_original_owner_copy_palettes(context, first_words=(2, 3)):
    """Check both original synthetic and actual standard copy palettes.

    Args:
        context: Actual current preparation for the two original owner cases.
        first_words: Original retained first-card words for the two games.
    """
    # The archive declares reduced public copies. Current real deals retain
    # standard copies; their extra unused or spare copies cannot decide this
    # component's first card. Tiny independent enumeration checks both palettes.
    public = (2, 2, 2) + (1,) * 7 + (0,) * 15
    for game, first in enumerate(first_words):
        words = (first, 1, 4, 8, 16, 32, 64, 128, 256, 512)
        for owner in range(2):
            hidden = (True,) * 5 + (owner == 1,) * 5
            original = list(public)
            if owner == 0:
                for identity in range(5, 10):
                    original[identity] -= 1
            legacy = matching_oracle.support(words, hidden, tuple(original))
            current = matching_oracle.support(words, hidden,
                tuple(context.inputs.capacity[game, 0, owner].tolist()))
            assert legacy.feasible and current.feasible
            assert legacy.masks == current.masks
            actual = np.where(hidden, np.asarray(context.support[game, 0, owner]), 0)
            np.testing.assert_array_equal(actual, legacy.masks)


def _original_mixed_scope_consumer_inputs():
    """Prepare the distinct retained identities through current records.

    Returns:
        Actual projected state, matching authority and original prepared context.
    """
    # This fixture already preserves these same physical hands and original raw3.
    # This fixture additionally supplies learned R1 in the second game. Its old
    # coverage record is an identity premise, not a new live Play instruction.
    state, authority = _original_shared_owner_boundaries()
    bank = state.clues
    routes = bank.play_routes.replace(
        identities=bank.play_routes.identities.at[1, 0, 0, 0].set(jnp.int8(0)),
        retired=bank.play_routes.retired.at[1, 0, 0, 0].set(True))
    bank = bank.replace(accepted=bank.accepted.at[1, 0, 0].set(True),
                        play_routes=routes)
    state = state.replace(clues=bank)

    # The original observer membership stays[True,False] in both games. Actual
    # preparation owns all SELF/foreign stages; projection produces the cache
    # consumed by the current play rules, rather than receiving expected masks.
    context = _PREPARE_CONTEXT(state, authority)
    _assert_original_owner_copy_palettes(context, (2, 1))
    result = knowledge.project_ready(context, bank, Topology.standard(2))
    state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return state, authority, context


@pytest.mark.jax
def test_shared_owner_scopes_keep_each_games_original_retained_meaning():
    """Preserve the R2 versus R1/R2 answers in both hidden geometries."""
    # The archive supplies the first game's R2 Play directly. Current typed
    # records retain that premise; no clue-admission history is claimed here.
    state, authority = _original_shared_owner_boundaries()
    assert state.literal_masks[:, :10].tolist() == [
        [3, 1, 4, 8, 16, 32, 64, 128, 256, 512]] * 2
    assert state.clues.accepted[:, 0, 0].tolist() == [True, False]
    assert state.clues.focus_card_ids[:, 0, 0].tolist() == [0, 0]
    assert state.clues.play_routes.identities[:, 0, 0, 0].tolist() == [1, 1]
    assert state.clues.play_routes.alive[:, 0, 0, 0].tolist() == [True, True]

    # Actual preparation owns its shared physical work and four SELF stages.
    # Both games use observer0: SELF hides Alpha, while the foreign owner frame
    # conceals both full hands. Visible SELF cards remain current workspace
    # facts rather than recreating the old answer bank's absent padded half.
    observers = jnp.zeros((2, 1), jnp.int32)
    context = _PREPARE_CONTEXT(state, authority, observer_ids=observers)
    expected = np.asarray([
        [[[2, 1, 4, 8, 16, 32, 64, 128, 256, 512]] * 2],
        [[[3, 1, 4, 8, 16, 32, 64, 128, 256, 512]] * 2],
    ], np.uint32)
    np.testing.assert_array_equal(context.support, expected)
    assert context.feasible.tolist() == [[[True, True]]] * 2
    assert context.inputs.hidden[:, 0].tolist() == [
        [[True] * 5 + [False] * 5, [True] * 10]] * 2
    assert context.inputs.owned[:, 0].tolist() == [
        [[True] * 5 + [False] * 5, [False] * 5 + [True] * 5]] * 2
    assert context.physical.grounded_masks[:, 0, 0, :2].tolist() == [[3, 1]] * 2
    _assert_original_owner_copy_palettes(context)

    # Reversing every original input must only reverse the returned game axis.
    # Compare the complete real context, including source proofs and physical
    # frames, so one game's retained R2 cannot become its neighbor's evidence.
    # The three SELF histories retain their four stages before the game axis.
    moved = jax.tree.map(lambda value: value[::-1], (state, authority))
    reordered = _PREPARE_CONTEXT(*moved, observer_ids=observers[::-1])
    for field in context._fields:
        stage_first = field in ("self_support", "self_dependencies", "self_sources")
        for actual, original in zip(jax.tree.leaves(getattr(reordered, field)),
                                    jax.tree.leaves(getattr(context, field)), strict=True):
            expected = original[:, ::-1] if stage_first else original[::-1]
            np.testing.assert_array_equal(actual, expected, err_msg=field)


@jax.jit
def _requested_play_outputs(state, authority, actions, enabled):
    """Share current play reasons between narrow and diagnostic consumers.

    Args:
        state: Original two-game state with actually projected ready facts.
        authority: Same copy-consistent physical boundaries and acting seats.
        actions: Three original requested play columns for each game.
        enabled: Independent original request gates for those columns.

    Returns:
        Current narrow classifications and their canonical action explanations.
    """
    # The real card producer owns support, permission and failure status. Its
    # already computed reasons feed diagnostics without a second calculation.
    facts = card_rules.prepare_plays(
        state, authority, actions, enabled, Topology.standard(2))
    result = card_rules.classify_prepared_plays(state, facts)
    return result, action_diagnostics.play(facts, result, 5)


def _assert_play_request_outputs(result, enabled, follows, violations):
    """Check hand-worked verdicts and genuinely disabled current explanations.

    Args:
        result: Actual narrow classification and diagnostic producer outputs.
        enabled: Original independent request mask, never a test-local answer gate.
        follows: Literal expected play permission for both original games.
        violations: Literal expected rejection for both original games.
    """
    # Red2 is future; Red1 is playable. Disabled current requests are settled
    # neutral rather than becoming absent support or a failed inference result.
    narrow, diagnostic = result
    assert narrow.follows.tolist() == follows
    assert narrow.violations.tolist() == violations
    assert narrow.unresolved.tolist() == [[False] * 3] * 2
    assert narrow.capacity_overflow.tolist() == [[False] * 3] * 2
    assert diagnostic.complete.tolist() == [[True] * 3] * 2
    np.testing.assert_array_equal(
        diagnostic.rule_follows[..., RuleKind.PLAY_RESPONSE], narrow.follows)
    np.testing.assert_array_equal(
        diagnostic.rule_violations[..., RuleKind.PLAY_RESPONSE], narrow.violations)
    known = action_diagnostics.ACTION_FACT_NAMES.index("known_playable")
    np.testing.assert_array_equal(diagnostic.facts[..., known], narrow.follows)
    assert not bool(diagnostic.facts[~enabled].any())
    assert not bool(diagnostic.rule_follows[~enabled].any())
    assert not bool(diagnostic.rule_violations[~enabled].any())
    assert not bool(diagnostic.meaning_identities[~enabled].any())
    assert bool((diagnostic.focus_card_ids[~enabled] == -1).all())


@pytest.mark.jax
def test_mixed_owner_facts_feed_independent_masked_play_profiles():
    """Keep the R2/R1 scopes and actual current request gates separate."""
    # Both learned identities are supplied component premises. The second
    # game's retired R1 record must retain identity without a live Play duty.
    state, authority, context = _original_mixed_scope_consumer_inputs()
    assert state.literal_masks[:, 0].tolist() == [3, 3]
    assert state.clues.accepted[:, 0, 0].tolist() == [True, True]
    assert state.clues.play_routes.identities[:, 0, 0, 0].tolist() == [1, 0]
    assert state.clues.play_routes.retired[:, 0, 0, 0].tolist() == [False, True]
    assert state.ready.role_masks[1, 0, 0, 0].tolist() == [0] * 6
    assert state.ready.ready_masks[1, 0, 0, 0].tolist() == [0] * 3
    owners = jnp.asarray((1, 0, 1), jnp.int32)
    expected = np.asarray([
        [[2, 1, 4, 8, 16, 32, 64, 128, 256, 512]] * 3,
        [[1, 1, 4, 8, 16, 32, 64, 128, 256, 512]] * 3,
    ], np.uint32)
    np.testing.assert_array_equal(context.support[:, 0, owners], expected)
    assert context.inputs.hidden[:, 0, owners].tolist() == [
        [[True] * 10, [True] * 5 + [False] * 5, [True] * 10]] * 2
    assert context.feasible[:, 0, owners].tolist() == [[True] * 3] * 2

    # Owner[1,0,1] selects actual context facts above. Current action columns
    # separately request first, second and first plays; no owner-query API or
    # test-local mask supplies their disabled status or diagnostic agreement.
    actions = jnp.asarray(((5, 6, 5),) * 2, jnp.int32)
    masks = (((True, True, False),) * 2,
             ((True, False, False), (False, True, False)))
    expected_follows = ([[False, True, False], [True, True, False]],
                        [[False] * 3, [False, True, False]])
    expected_violations = ([[True, False, False], [False] * 3],
                           [[True, False, False], [False] * 3])
    moved = jax.tree.map(lambda value: value[::-1], (state, authority))
    reordered = _PREPARE_CONTEXT(*moved)
    np.testing.assert_array_equal(reordered.support, context.support[::-1])
    np.testing.assert_array_equal(reordered.feasible, context.feasible[::-1])
    for enabled, follows, violations in zip(
            masks, expected_follows, expected_violations, strict=True):
        enabled = jnp.asarray(enabled, jnp.bool_)
        result = _requested_play_outputs(state, authority, actions, enabled)
        _assert_play_request_outputs(result, enabled, follows, violations)
        reverse = _requested_play_outputs(*moved, actions[::-1], enabled[::-1])
        for actual, original in zip(jax.tree.leaves(reverse),
                                    jax.tree.leaves(result), strict=True):
            np.testing.assert_array_equal(actual, original[::-1])
