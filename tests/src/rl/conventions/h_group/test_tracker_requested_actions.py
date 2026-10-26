"""Keep requested action calculations read-only and ordered for their caller."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.game.authority_state import normalize_authority
from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.conventions.h_group import early_game_test_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following, catalogue_for, runtime_for,
)


def _reset_batch(count):
    """Reset the source's independent games through the shared physical authority.

    Args:
        count: Number of genuine standard two-player games to initialize together.

    Returns:
        Current tracker state, normalized batched authority and shared operations.
    """
    # The original fixed key creates runtime game inputs rather than recorded
    # answers. Every lane is initialized by the same canonical tracker operation.
    game = scenario_support.environment(2)
    keys = jax.random.split(jax.random.PRNGKey(7), count)
    _, authority = jax.vmap(game.reset)(keys)
    authority = normalize_authority(authority)
    operations = scenario_support._operations(2)
    state = operations.initialize(authority)
    return state, authority, operations


@pytest.mark.jax
def test_hypothetical_discards_preserve_retained_knowledge():
    """Inspect repeated discards without learning or advancing either authority."""

    # An actual Red Play and its successful response produce retained evidence.
    # The retired generic discard-count relation is not part of this scenario.
    scenario = scenario_support.Scenario(
        2, {0: (5, 8, 13, 17, 22), 1: (0, 6, 12, 18, 24)})
    for action in (10, 5):
        selected = scenario.advance(action)
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
        assert scenario.state.unresolved.tolist() == [False]
    assert bool(scenario.state.clues.accepted[0, :, 0].all())
    original = [np.asarray(leaf).copy()
                for leaf in jax.tree.leaves((scenario.state, scenario.authority))]

    # Duplicate columns may share a calculation, but each requested answer
    # stays in its own position. Reordering does not become a selected event.
    actions = (2, 0, 2, 1)
    first = scenario.evaluate(actions)
    repeated = scenario.evaluate(actions)
    reversed_result = scenario.evaluate(actions[::-1])
    assert not hasattr(first, "next_state")
    for answer, again, backward in zip(jax.tree.leaves(first),
                                       jax.tree.leaves(repeated),
                                       jax.tree.leaves(reversed_result)):
        np.testing.assert_array_equal(answer, again)
        np.testing.assert_array_equal(answer, backward[:, ::-1])
        np.testing.assert_array_equal(answer[:, 0], answer[:, 2])
    for before, after in zip(original,
                             jax.tree.leaves((scenario.state, scenario.authority))):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_catalogue_preserves_original_game_order_repeated_queries_and_masks():
    """Keep the two original query rows independent and in their requested order."""

    # Both genuine reset hands are unknown. Requested illegal columns remain
    # neutral, while every legal unsupported play has an independent violation.
    state, authority, operations = _reset_batch(2)
    actions = jnp.asarray([[5, 20, 5], [20, 6, 5]], jnp.int32)
    legal = jnp.asarray([[True, False, True], [False, True, True]])
    original = [np.asarray(leaf).copy()
                for leaf in jax.tree.leaves((state, authority))]
    result = operations.evaluate(state, authority, actions, legal)
    assert result.follows.tolist() == [[False] * 3, [False] * 3]
    assert result.violations.tolist() == [[True, False, True], [False, True, True]]
    assert result.capacity_overflow.tolist() == [[False] * 3, [False] * 3]
    assert result.unresolved.tolist() == [[False] * 3, [False] * 3]
    for before, after in zip(original, jax.tree.leaves((state, authority))):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_three_original_reset_games_reject_unsupported_legal_plays():
    """Return one requested violation per game without a selected-state payload."""

    # The source's three independent reset games and one-column geometry remain.
    state, authority, operations = _reset_batch(3)
    actions = jnp.full((3, 1), 5, jnp.int32)
    legal = jnp.ones((3, 1), jnp.bool_)
    result = operations.evaluate(state, authority, actions, legal)
    assert legal.tolist() == [[True], [True], [True]]
    assert result.follows.tolist() == [[False], [False], [False]]
    assert result.violations.tolist() == [[True], [True], [True]]
    assert result.capacity_overflow.tolist() == [[False], [False], [False]]
    assert result.unresolved.tolist() == [[False], [False], [False]]
    for field in jax.tree.leaves(result):
        assert field.shape == (3, 1)
        assert field.dtype == jnp.bool_
    assert not hasattr(result, "next_state")


def _assert_same_boundary_profile(actual, expected):
    """Keep every canonical original-boundary field independent of action gates.

    Args:
        actual: Current canonical profile from one requested legal action gate.
        expected: Profile of the same original state with a different action gate.
    """
    # Action existence and action completion intentionally depend on the mask.
    # Original card facts, conditions and actual response duties must not do so.
    names = (
        "card_note_masks", "ready_masks", "known_trash_by_card",
        "early_game_active", "conditional_finesses", "required_finesse_card_ids",
        "prioritized_finesse_card_id", "observed_finesse_masks", "note_identities",
    )
    for name in names:
        for found, wanted in zip(jax.tree.leaves(getattr(actual.evidence, name)),
                                 jax.tree.leaves(getattr(expected.evidence, name)), strict=True):
            np.testing.assert_array_equal(found, wanted, err_msg=name)
    for found, wanted in zip(jax.tree.leaves(actual.evidence.completeness.boundary),
                             jax.tree.leaves(expected.evidence.completeness.boundary), strict=True):
        np.testing.assert_array_equal(found, wanted)


@pytest.mark.jax
@pytest.mark.parametrize("enabled", (False, True), ids=("disabled", "mixed"))
@pytest.mark.parametrize("width", (3, 5), ids=("three-columns", "five-columns"))
def test_disabled_requested_columns_agree_with_each_current_canonical_profile(
    enabled: bool, width: int,
) -> None:
    """Keep all original column gates without restoring arbitrary rich reports.

    Args:
        enabled: Enable the original mixed legal-mask controls, or disable all.
        width: Original odd requested width, including repeated canonical IDs.
    """
    # The arbitrary-width rich API is retired. The actual narrow request
    # and canonical inspector still must agree on each original masked column.
    state, authority, operations = _reset_batch(2)
    state = state.replace(capacity_overflow=jnp.asarray((False, True)))
    environment = scenario_support.environment(2)
    available = jax.vmap(environment.get_legal_moves)(authority)["agent_0"].astype(jnp.bool_)
    axis = jnp.arange(available.shape[-1])
    clues = jnp.argmax(available & ((axis >= 10) & (axis < 20)), axis=-1)
    actions = jnp.asarray(((5, clues[0], 5, clues[0], clues[0]),
                           (clues[1], 5, clues[1], 5, 5)), jnp.int32)[:, :width]
    legal = jnp.asarray(((True, False, True, False, False),
                         (False, False, True, True, False)))[:, :width] & enabled
    original = [np.asarray(value).copy() for value in jax.tree.leaves((state, authority))]
    actual = operations.evaluate(state, authority, actions, legal)
    profile = catalogue_for(2)
    baseline = profile(state, authority, jnp.zeros_like(available))

    # Each canonical call receives its original per-column legal gate. Repeated
    # IDs with different gates are not manufactured into a test-side rich union.
    games = jnp.arange(2)
    for column in range(width):
        expected = operations.evaluate(state, authority, actions[:, column:column + 1],
                                       legal[:, column:column + 1])
        mask = jnp.zeros_like(available).at[games, actions[:, column]].set(legal[:, column])
        inspected = profile(state, authority, mask)
        for found, wanted, canonical in zip(jax.tree.leaves(actual),
                                            jax.tree.leaves(expected),
                                            jax.tree.leaves(inspected.result), strict=True):
            assert found.dtype == wanted.dtype == canonical.dtype == jnp.bool_
            np.testing.assert_array_equal(found[:, column:column + 1], wanted)
            np.testing.assert_array_equal(canonical[games, actions[:, column]], wanted[:, 0])
        _assert_same_boundary_profile(inspected, baseline)
    assert not bool(actual.follows.any())
    assert actual.violations.tolist() == [legal[0].tolist(), [False] * width]
    assert actual.capacity_overflow.tolist() == [[False] * width, legal[1].tolist()]
    assert not bool(actual.unresolved.any())
    for before, after in zip(original, jax.tree.leaves((state, authority)), strict=True):
        np.testing.assert_array_equal(before, after)


def _assert_original_positive_clue_requests(answer, enabled, unresolved):
    """Keep the original duplicate gates and incomplete consumer answers.

    Args:
        answer: Actual narrow public verdicts for Red10, Red10 and discard0.
        enabled: Original independent legal flags for the three caller columns.
        unresolved: Explicit current incomplete-calculation input for this case.
    """
    # A completed Red1 Play follows independently in either duplicate column.
    # Its separate nonexpendable Chop discard is vetoed by a valuable clue;
    # failed work supplies neither permission nor an established violation.
    flags = enabled[0].tolist()
    assert answer.follows.tolist() == [[flag and not unresolved for flag in flags[:2]] + [False]]
    assert answer.violations.tolist() == [[False, False, flags[2] and not unresolved]]
    assert answer.unresolved.tolist() == [[flag and unresolved for flag in flags]]
    assert answer.capacity_overflow.tolist() == [[False] * 3]
    assert not hasattr(answer, "evidence")
    assert not hasattr(answer, "next_state")


def _assert_original_clue_request_profiles(game, actions, enabled, answer, full):
    """Read each duplicate gate through the current canonical inspector.

    Args:
        game: Unchanged original physical boundary and current tracker state.
        actions: Original duplicate Red clues beside a card-action request.
        enabled: Independent legal flags in the original caller order.
        answer: Narrow public requested result to compare with inspection.
        full: Actual complete canonical catalogue of this same boundary.
    """
    # Canonical inspection has one row per action, so each duplicate's own
    # gate is inspected separately. No arbitrary-width rich report is rebuilt.
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    legal = legal.astype(jnp.bool_)
    unresolved = bool(game.state.unresolved[0])
    for column, action in enumerate(actions[0].tolist()):
        mask = legal.at[action].set(enabled[0, column])
        current = catalogue_for(2)(game.state, game.authority, mask[None])
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            assert getattr(current.result, name)[0, action] == getattr(answer, name)[0, column]
        _assert_same_boundary_profile(current, full)
        complete = bool(current.evidence.completeness.facts[0, action].all())
        assert complete is (not bool(enabled[0, column]) or not unresolved)
        assert current.evidence.actions_available.tolist() == [not unresolved]
        assert current.evidence.completeness.actions_available.tolist() == [not unresolved]
        if action == 10:
            recognized = bool(enabled[0, column]) and not unresolved
            assert int(current.evidence.meaning_identities.immediate_play[0, action]) == int(recognized)
            assert current.evidence.focus_card_ids[0, action].tolist() == [5 if recognized else -1]
            for name in ("play_meaning", "save_principle", "minimum_value"):
                assert bool(getattr(current.evidence, name)[0, action]) is recognized
        else:
            # A card action has its own reasons but never a borrowed clue focus
            # or identity meaning, including when its verdict is incomplete.
            assert current.evidence.focus_card_ids[0, action].tolist() == [-1]
            for words in current.evidence.meaning_identities:
                assert int(words[0, action]) == 0


@pytest.mark.jax
@pytest.mark.parametrize(
    "unresolved,gates",
    ((False, (True, False, True)), (True, (False, True, True)),
     (True, (True, True, False))),
    ids=("completed-first-column", "incomplete-second-column", "incomplete-both-columns"),
)
def test_original_requested_clues_keep_positive_columns_and_unrequested_availability(
        unresolved, gates):
    """Retain the consumer laws with actual current clue production.

    Args:
        unresolved: Current operational failure replacing the old Truth lattice.
        gates: All three original independent duplicate/card-column legal flags.
    """
    # Reuse the verified protective Play producer rather than supplying Save
    # answers or old private reports. Both Red10 and unrequested Rank1 15
    # protect Bob's real R1; the old synthetic color-Five Save is retired.
    game = early_game_test_support.protective_play_boundary(True)
    game.state = game.state.replace(unresolved=jnp.asarray([unresolved]))
    actions = jnp.asarray([[10, 10, 0]], jnp.int32)
    enabled = jnp.asarray([gates], jnp.bool_)
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((game.state, game.authority))]
    answer = game.operations.evaluate(game.state, game.authority, actions, enabled)
    _assert_original_positive_clue_requests(answer, enabled, unresolved)
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    full = catalogue_for(2)(game.state, game.authority, legal[None].astype(jnp.bool_))
    assert 15 not in actions[0].tolist()
    assert bool(full.result.follows[0, 15]) is (not unresolved)
    assert bool(full.evidence.minimum_value[0, 15]) is (not unresolved)
    _assert_original_clue_request_profiles(game, actions, enabled, answer, full)

    # Omitting every clue still requires the real valuable-clue scan before
    # answering Chop. Its public narrow operation carries no diagnostic payload.
    omitted = game.evaluate((0,))
    assert omitted.follows.tolist() == [[False]]
    assert omitted.violations.tolist() == [[not unresolved]]
    assert omitted.unresolved.tolist() == [[unresolved]]
    assert omitted.capacity_overflow.tolist() == [[False]]
    for before, after in zip(original, jax.tree.leaves((game.state, game.authority)), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_original_five_player_beliefs_do_not_expand_with_action_request_width():
    """Retain the real duplicate evidence beside one and full requests."""
    # The original seed0 clues/play28,7 earn the same five-player boundary.
    # Canonical card facts replace removed variant-shaped private reports.
    runtime = runtime_for(5)
    runtime.reset(0)
    advance_following(runtime, (28, 7))
    state = runtime.state
    authority = boundary_inspection.batch(runtime.authority)
    original = [np.asarray(value).copy()
                for value in jax.tree.leaves((state, authority))]
    _, _, legal = boundary_inspection.acting_legal(runtime.environment, runtime.authority)
    legal = legal.astype(jnp.bool_)
    assert bool(legal[0])
    profile = catalogue_for(5)
    complete = profile(state, authority, legal[None])
    single = profile(state, authority, jnp.zeros_like(legal).at[0].set(True)[None])

    # Every original-boundary output retains one physical hand geometry. The
    # independently retained B1 duplication must survive either action width.
    assert complete.evidence.card_note_masks.shape == (1, 5, 4, 10)
    assert complete.evidence.ready_masks.shape == (1, 5, 4, 3)
    duplicate = complete.evidence.card_note_masks[..., hsm_types.CardNoteKind.DUPLICATED]
    assert bool((duplicate & (1 << 20)).any())
    _assert_same_boundary_profile(single, complete)
    evaluate = jax.jit(runtime.machine.evaluate_actions)
    one = evaluate(state, authority, jnp.zeros((1, 1), jnp.int32), legal[:1][None])
    all_actions = evaluate(state, authority, jnp.arange(49, dtype=jnp.int32)[None], legal[None])
    for narrow, full, inspected in zip(jax.tree.leaves(one), jax.tree.leaves(all_actions),
                                      jax.tree.leaves(complete.result), strict=True):
        assert narrow.shape == (1, 1) and full.shape == (1, 49)
        np.testing.assert_array_equal(narrow, full[:, :1])
        np.testing.assert_array_equal(full, inspected)
    assert runtime.state is state
    for before, after in zip(original, jax.tree.leaves((state, authority)), strict=True):
        np.testing.assert_array_equal(before, after)
