"""Exercise the canonical tracker through its durable state-machine interface."""

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from rl.game import game_seed
from tests.support.hgroup_benchmark.runtime import AuthorityDriver, batch_authority
from tests.src.rl.conventions.h_group.tracker_history_expectations import (
    assert_first_response, assert_fourth_move, assert_history_checkpoint,
    assert_next_focus, assert_opening_knowledge, assert_original_transition,
    assert_public_records,
)


@pytest.fixture(scope="module")
def compiled_tracker():
    """Share the same public JAX operations across different runtime games.

    Returns:
        Compiled initialization and selected-update functions for five players.
    """
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group.game_topology import Topology

    # Seeds and card histories remain runtime inputs to these same operations.
    # Reusing the wrappers also keeps repeated cold compilation out of replay.
    machine = HSM(Topology.standard(5))
    return jax.jit(machine.initialize), jax.jit(machine.step_selected)


@pytest.fixture(scope="module")
def compiled_inspection():
    """Share the same complete inspection executable across runtime histories.

    Returns:
        Jitted canonical catalogue and card projection for five players.
    """
    from functools import partial

    from rl.conventions.h_group import profiler_evidence
    from rl.conventions.h_group.game_topology import Topology

    # Only geometry is static. No seed, selected history or expected report
    # belongs in the compilation key or the numerical calculation.
    return jax.jit(partial(profiler_evidence.evaluate_catalogue_profiled,
                           topology=Topology.standard(5)))


def advance_history(seed, actions, compiled_tracker, *, following=True):
    """Advance genuine authority moves and check their stated original contracts.

    Args:
        seed: Public reset seed, with no recorded deck or semantic inputs.
        actions: Actual canonical actions in their original chronological order.
        compiled_tracker: Public initialization and selected-update operations.
        following: Whether every supplied move has an explicit Following expectation.

    Returns:
        Returned tracker state, batched physical authority and independent driver.
    """
    driver = AuthorityDriver(seed=seed)
    initialize, advance = compiled_tracker
    before = batch_authority(driver.authority)
    state = initialize(before)
    assert state.hand_card_ids[0].tolist() == np.arange(20).reshape(5, 4).tolist()
    for boundary, action in enumerate(actions, start=1):
        original_authority = driver.authority
        after = batch_authority(driver.advance(action))
        updated = advance(state, before, after, jnp.asarray([action]),
                          jnp.asarray([True]), jnp.asarray([False]))
        if following:
            assert updated.follows.tolist() == [True], (seed, boundary, action)
            assert updated.violations.tolist() == [False], (seed, boundary, action)
        assert not np.asarray(updated.capacity_overflow).any(), (seed, boundary)
        assert not np.asarray(updated.unresolved).any(), (seed, boundary)
        assert_original_transition(state, updated.next_state, original_authority,
                                   driver.authority, action)
        state, before = updated.next_state, after
        assert_history_checkpoint(state, seed, boundary)
    return state, before, driver


def assert_unclued_grounding(state, authority):
    """Count possible identities independently when every hidden card is unclued.

    Args:
        state: Actual returned tracker state following the unknown opening play.
        authority: Genuine unbatched authority supplying only physical public facts.
    """
    # With unrestricted hidden domains, an identity is possible exactly when
    # a physical copy remains after public cards and the visible hands are removed.
    hands = np.asarray(authority.player_hands).reshape(5, 4, 25)
    copies = np.asarray((3, 2, 2, 2, 1) * 5)
    public = np.asarray(authority.discard_pile).reshape(-1, 25).sum(0)
    public += np.asarray(authority.fireworks).reshape(25)
    grounded = np.asarray(state.ready.grounded_masks[0])
    for observer in range(5):
        for owner in range(5):
            visible = [seat for seat in range(5) if seat not in (observer, owner)]
            remaining = copies - public - hands[visible].sum((0, 1))
            expected = sum(1 << identity for identity in range(25)
                           if remaining[identity] > 0)
            assert grounded[observer, owner].tolist() == [expected] * 4, (observer, owner)


@pytest.mark.jax
def test_initial_knowledge_respects_every_observers_hidden_hands():
    """Keep the unique blue five possible only when its holder is concealed."""
    # Seed one puts the sole blue five in seat three. Every player must reason
    # from their own view, and hide the modeled owner's hand as well.
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group.game_topology import Topology

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(game_seed.key_from_game_seed(1))
    batched = jax.tree.map(lambda value: value[None], authority)
    machine = HSM(Topology.standard(5))
    initialized = jax.jit(machine.initialize)(batched)
    grounded = np.asarray(initialized.ready.grounded_masks[0])

    # The holder's own identity is not an input to either concealed hand.
    assert grounded.shape == (5, 5, 4)
    for observer in range(5):
        for owner in range(5):
            expected_possible = observer == 3 or owner == 3
            assert np.all(((grounded[observer, owner] >> 24) & 1)
                          == expected_possible)
    assert initialized.hand_card_ids.tolist() == [
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11],
         [12, 13, 14, 15], [16, 17, 18, 19]]]
    assert not np.asarray(initialized.capacity_overflow).any()


@pytest.mark.jax
def test_untrusted_play_still_reveals_and_replaces_the_original_card():
    """Advance public knowledge even when the selected play violates a rule."""
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group.game_topology import Topology

    # An unknown opening play violates conventions before its public reveal.
    driver = AuthorityDriver(seed=0)
    before = batch_authority(driver.authority)
    machine = HSM(Topology.standard(5))
    state = jax.jit(machine.initialize)(before)
    actor = int(np.argmax(driver.authority.cur_player_idx))
    original_card = actor * 4
    revealed_identity = int(np.asarray(driver.authority.player_hands[actor, 0]).argmax())
    expected_hands = np.arange(20).reshape(5, 4).tolist()
    expected_hands[actor] = expected_hands[actor][1:] + [20]
    after = batch_authority(driver.advance(4))

    # The real authority supplies the outcome. The tracker moves original IDs
    # and prepares new knowledge without granting trust to the rejected play.
    updated = jax.jit(machine.step_selected)(
        state, before, after, jnp.asarray([4]), jnp.asarray([True]),
        jnp.asarray([False]))
    assert updated.follows.tolist() == [False]
    assert updated.violations.tolist() == [True]
    assert updated.next_state.hand_card_ids.tolist() == [expected_hands]
    assert int(updated.next_state.revealed_identities[0, original_card]) == revealed_identity
    assert int(updated.next_state.literal_masks[0, 20]) == (1 << 25) - 1
    assert not np.asarray(updated.unresolved).any()

    assert_unclued_grounding(updated.next_state, driver.authority)


@pytest.mark.jax
def test_reset_keeps_original_verdict_and_clears_previous_card_history():
    """Return a fresh game ledger while retaining the final selected verdict."""
    from rl.conventions.h_group import HGroupRuntime, HGroupTrainingState

    # A training lane can reset immediately after its last action. The supplied
    # after-state then belongs to a new game, not the removed card's old hand.
    driver = AuthorityDriver(seed=0)
    before = batch_authority(driver.authority)
    machine = HGroupRuntime.from_environment(driver.environment)
    state = HGroupTrainingState(before, jax.jit(machine.initialize)(before))
    driver.reset(1)
    reset_authority = batch_authority(driver.authority)
    fresh = jax.jit(machine.initialize)(reset_authority)
    updated = jax.jit(machine.step_selected)(
        state.hsm_state, state.env_state, reset_authority,
        jnp.asarray([4]), jnp.asarray([True]),
        jnp.asarray([True]))

    # Compare the complete public result, including cached knowledge, rather
    # than just checking that a reset flag was acknowledged.
    assert updated.follows.tolist() == [False]
    assert updated.violations.tolist() == [True]
    for actual, expected in zip(jax.tree.leaves(updated.next_state),
                                jax.tree.leaves(fresh)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_inactive_selection_preserves_the_complete_original_state(compiled_tracker):
    """Ignore an unrelated after-state unless the lane actually advances or resets.

    Args:
        compiled_tracker: Shared public initializer and selected transition.
    """
    # An inactive training lane has no public event. Even if its caller supplies
    # other after-state arrays, those arrays must not change cached knowledge.
    driver = AuthorityDriver(seed=0)
    before = batch_authority(driver.authority)
    driver.reset(1)
    unrelated = batch_authority(driver.authority)
    initialize, advance = compiled_tracker
    state = initialize(before)
    for action, legal in ((4, False), (48, True)):
        updated = advance(state, before, unrelated, jnp.asarray([action]),
                          jnp.asarray([legal]), jnp.asarray([False]))
        assert not np.asarray(updated.follows).any()
        assert not np.asarray(updated.violations).any()
        assert not np.asarray(updated.unresolved).any()
        for actual, expected in zip(jax.tree.leaves(updated.next_state),
                                    jax.tree.leaves(state)):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_terminal_selection_preserves_the_complete_original_state(compiled_tracker):
    """Keep a completed real game neutral even when a caller marks a move legal.

    Args:
        compiled_tracker: Shared public initializer and selected transition.
    """
    # Three actual failed plays exhaust the game's lives. Card identities only
    # choose this test trajectory; production receives the real public events.
    driver = AuthorityDriver(seed=0)
    initialize, advance = compiled_tracker
    before = batch_authority(driver.authority)
    state = initialize(before)
    for _ in range(3):
        actor = int(np.argmax(driver.authority.cur_player_idx))
        identities = np.argmax(np.asarray(driver.authority.player_hands[actor]).reshape(4, 25), -1)
        heights = np.asarray(driver.authority.fireworks).sum(-1)
        failing = np.flatnonzero(identities % 5 != heights[identities // 5])
        assert failing.size > 0
        action = 4 + int(failing[0])
        after = batch_authority(driver.advance(action))
        updated = advance(state, before, after, jnp.asarray([action]),
                          jnp.asarray([True]), jnp.asarray([False]))
        state, before = updated.next_state, after
    assert bool(before.terminal[0])

    # An unrelated supplied after-state cannot restart this lane without reset.
    driver.reset(1)
    unrelated = batch_authority(driver.authority)
    updated = advance(state, before, unrelated, jnp.asarray([4]),
                      jnp.asarray([True]), jnp.asarray([False]))
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert not np.asarray(getattr(updated, field)).any()
    for actual, expected in zip(jax.tree.leaves(updated.next_state),
                                jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_reset_after_accepted_clue_keeps_original_verdict_and_clears_evidence(compiled_tracker):
    """Discard learned clue records on reset without replacing the old verdict.

    Args:
        compiled_tracker: Shared public initializer and selected transition.
    """
    # First learn a genuine clue through the public selected-update operation.
    driver = AuthorityDriver(seed=0)
    initialize, advance = compiled_tracker
    before = batch_authority(driver.authority)
    state = initialize(before)
    after = batch_authority(driver.advance(28))
    learned = advance(state, before, after, jnp.asarray([28]),
                      jnp.asarray([True]), jnp.asarray([False]))
    assert bool(learned.follows[0])
    assert np.asarray(learned.next_state.clues.accepted).any()
    assert np.asarray(learned.next_state.ready.good_touch_masks).any()

    # The real next response supplies the old verdict, while reset supplies the
    # next authority. No original accepted record may enter the new game's state.
    state, before = learned.next_state, after
    driver.reset(1)
    fresh_authority = batch_authority(driver.authority)
    fresh = initialize(fresh_authority)
    updated = advance(state, before, fresh_authority, jnp.asarray([7]),
                      jnp.asarray([True]), jnp.asarray([True]))
    assert updated.follows.tolist() == [True]
    assert updated.violations.tolist() == [False]
    assert not np.asarray(updated.unresolved).any()
    assert not np.asarray(updated.capacity_overflow).any()
    for actual, expected in zip(jax.tree.leaves(updated.next_state),
                                jax.tree.leaves(fresh), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_supplier_replacement_preserves_original_candidate_membership(compiled_tracker):
    """Keep response membership on original cards when a supplier is replaced.

    Args:
        compiled_tracker: Shared public initializer and selected transition.
    """
    # These actual clues establish the original blind White-one supplier. Its
    # following response must advance progress without rewriting those originals.
    state, before, driver = advance_history(1, (28, 4, 21, 45), compiled_tracker)
    _, advance = compiled_tracker
    original = np.asarray(state.clues.play_routes.candidate_ids).copy()
    labels = np.asarray(state.clues.play_routes.record_ids).copy()
    old_cards = set(np.asarray(state.hand_card_ids).reshape(-1).tolist())
    actor = int(np.argmax(driver.authority.cur_player_idx))
    supplier = int(state.hand_card_ids[0, actor, 3])
    assert supplier == 19
    assert np.any(original == supplier)

    # The authority draws a new stable ID into the hand after the supplier plays.
    original_authority = driver.authority
    after = batch_authority(driver.advance(7))
    updated = advance(state, before, after, jnp.asarray([7]),
                      jnp.asarray([True]), jnp.asarray([False]))
    assert updated.follows.tolist() == [True]
    assert updated.violations.tolist() == [False]
    current = set(np.asarray(updated.next_state.hand_card_ids).reshape(-1).tolist())
    replacements = current - old_cards
    assert len(replacements) == 1
    assert supplier not in current
    replacement = replacements.pop()
    np.testing.assert_array_equal(updated.next_state.clues.play_routes.candidate_ids, original)
    np.testing.assert_array_equal(updated.next_state.clues.play_routes.record_ids, labels)
    assert not np.any(np.asarray(updated.next_state.clues.play_routes.candidate_ids) == replacement)
    assert_original_transition(state, updated.next_state, original_authority, driver.authority, 7)
    assert_history_checkpoint(updated.next_state, 1, 5)


@pytest.mark.jax
@pytest.mark.parametrize("failure", ("unresolved", "capacity_overflow"))
def test_original_failure_prevents_new_trusted_clue_evidence(compiled_tracker, failure):
    """Retain public literal learning while denying convention trust on failure.

    Args:
        compiled_tracker: Shared public initializer and selected transition.
        failure: Existing operational status carried by the original HSM state.
    """
    # This clue normally follows. Only the original public failure flag changes;
    # no notes, matching answers or interpretation records are supplied by a test.
    driver = AuthorityDriver(seed=0)
    initialize, advance = compiled_tracker
    before = batch_authority(driver.authority)
    state = initialize(before).replace(**{failure: jnp.asarray([True])})
    after = batch_authority(driver.advance(28))
    updated = advance(state, before, after, jnp.asarray([28]),
                      jnp.asarray([True]), jnp.asarray([False]))
    assert not np.asarray(updated.follows).any()
    assert not np.asarray(updated.violations).any()
    assert bool(getattr(updated, failure)[0])
    other = "capacity_overflow" if failure == "unresolved" else "unresolved"
    assert not np.asarray(getattr(updated, other)).any()

    # Public clue marks remain real facts even when their convention meaning
    # cannot be trusted. None may become a useful touch or a Play/Save permission.
    learned = updated.next_state
    assert np.any(np.asarray(learned.literal_masks) != np.asarray(state.literal_masks))
    assert np.asarray(learned.literal_positive).any()
    assert not np.asarray(learned.clues.accepted).any()
    assert not np.asarray(learned.clues.play_routes.alive).any()
    assert not np.asarray(learned.clues.save_routes.alive).any()
    assert not np.asarray(learned.clues.touch_masks).any()
    assert not np.asarray(learned.clues.touch_strength).any()
    assert not np.asarray(learned.ready.good_touch_masks).any()
    assert not np.asarray(learned.ready.role_masks).any()


@pytest.mark.jax
@pytest.mark.parametrize(("seed", "action"), ((0, 28), (1, 28), (2, 9)))
def test_opening_clue_retains_observer_specific_play_and_touch_knowledge(
        seed, action, compiled_tracker):
    """Learn an opening clue without borrowing captured card notes.

    Args:
        seed: Public seed for one of the required regression games.
        action: Its recorded first selected clue.
        compiled_tracker: Shared public initializer and selected-update operation.
    """
    # The genuine environment receives only a public seed and selected clue.
    driver = AuthorityDriver(seed=seed)
    before = batch_authority(driver.authority)
    initialize, advance = compiled_tracker
    state = initialize(before)
    after = batch_authority(driver.advance(action))
    updated = advance(
        state, before, after, jnp.asarray([action]), jnp.asarray([True]),
        jnp.asarray([False]))
    assert updated.follows.tolist() == [True]
    assert updated.violations.tolist() == [False]
    assert not np.asarray(updated.unresolved).any()

    # Check every observer and card, including untouched cards and modeled
    # foreign hands. Literal possibilities and convention support stay distinct.
    assert_public_records(updated.next_state, driver.authority)
    assert_opening_knowledge(updated.next_state, seed)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("seed", "actions"), ((0, (28, 7)), (1, (28, 4)), (2, (9, 4))))
def test_established_play_keeps_remaining_evidence_and_retires_original_card(
        seed, actions, compiled_tracker):
    """Carry the first clue through its response without inheriting old duties.

    Args:
        seed: Public seed of the independently advanced game.
        actions: Opening clue followed by its established play.
        compiled_tracker: Shared public initializer and selected-update operation.
    """
    # The same compiled update handles learning the clue and responding to it.
    state, _, _ = advance_history(seed, actions, compiled_tracker)

    # The consumed stable card disappears, while side-touch evidence and the
    # new draw's ordinary possibilities agree in all observer scopes.
    assert_first_response(state, seed)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("seed", "actions"),
    ((0, (28, 7, 9)), (1, (28, 4, 21)), (2, (9, 4, 13))))
def test_next_clue_uses_retained_evidence_after_the_first_response(
        seed, actions, compiled_tracker):
    """Interpret a new clue using the independently advanced original boundary.

    Args:
        seed: Public seed of a required protected game.
        actions: The first clue, response, and next selected clue.
        compiled_tracker: Shared public initializer and selected-update operation.
    """
    # Retained notes are produced by actual earlier updates, never injected as
    # expected answers. The new clue must retain each observer's own meanings.
    state, _, _ = advance_history(seed, actions, compiled_tracker)
    assert_next_focus(state, seed)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("seed", "actions"),
    ((0, (28, 7, 9, 4)), (1, (28, 4, 21, 45)), (2, (9, 4, 13, 14))))
def test_response_advances_original_supplier_chains_before_the_next_clue(
        seed, actions, compiled_tracker):
    """Carry the original response windows through a play or another clue.

    Args:
        seed: Public seed of a required independently advanced game.
        actions: The protected opening through the first connected response.
        compiled_tracker: Shared public initializer and selected-update operation.
    """
    # A new clue passes an older conditional response before its interpretation.
    # Supplier records are learned only from the preceding genuine moves.
    state, _, _ = advance_history(seed, actions, compiled_tracker)

    # Check every observer, including the ones that cannot see the passed card.
    assert_fourth_move(state, seed)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("seed", "actions"),
    ((0, (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23, 31,
          6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47, 4, 4, 5, 1,
          4, 0, 6, 4, 4, 5, 19, 4, 36, 32, 7, 26, 0, 0, 7)),
     (1, (28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41, 5, 6, 19, 6, 19, 7, 0,
          7, 23, 7, 6, 0, 7, 29, 7, 0, 35, 5, 4, 2, 19, 0, 7, 27, 7, 0,
          18, 4, 5, 4, 37, 26, 4, 32, 0, 4, 0, 6, 0)),
     (2, (9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5, 6, 41,
          0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1, 45, 7, 0, 6, 8, 5, 5,
          0, 4, 5, 15, 0, 7, 0, 5, 4, 37, 6, 6, 4))))
def test_answered_supplier_keeps_only_the_permitted_original_evidence(seed, actions, compiled_tracker):
    """Learn from an actual chain response without inventing new suppliers.

    Args:
        seed: Public seed of a required independently advanced game.
        actions: Protected moves through the next clue or supplier response.
        compiled_tracker: Shared public operations reused across runtime seeds.
    """
    # A real response may identify an original clue explanation. Its verdict
    # must still come from the old boundary, before that evidence is learned.
    state, _, driver = advance_history(seed, actions, compiled_tracker, following=False)

    # Every genuine departure was checked against the deal counter, with zero
    # response membership on its fresh draw. Original candidate IDs stay fixed
    # through each non-clue action, including the final shrinking-hand phase.
    assert_public_records(state, driver.authority)
    assert int(driver.authority.turn) == len(actions)
    assert int(driver.authority.num_cards_dealt) == 50
    assert np.any(np.asarray(state.hand_card_ids) == -1)


@pytest.mark.jax
def test_requested_actions_share_clue_reasoning_and_preserve_request_order(compiled_tracker):
    """Classify mixed requested actions from one independently advanced boundary.

    Args:
        compiled_tracker: Public operations shared across runtime histories.
    """
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group.game_topology import Topology

    # This clue must first account for passing an earlier response. Prepare the
    # actual history through the same selected-update interface used in training.
    state, before, driver = advance_history(
        1, (28, 4, 21, 45, 7, 6, 5, 33, 40, 6), compiled_tracker)

    # Repeated IDs share a calculation while their individual request masks
    # remain independent. Plays, discards and NOOP retain the requested order.
    actions = [41, 5, 4, 41, 0, 48, 27]
    legal = np.asarray(driver.legal_mask())[actions].tolist()
    legal[3] = False
    machine = HSM(Topology.standard(5))
    actual = jax.jit(machine.evaluate_actions)(
        state, before, jnp.asarray([actions]), jnp.asarray([legal]))
    # Rank4 supplies the established response; the two unknown plays and the
    # opening Chop discard violate priorities. The Blue clue touches two copies
    # of the same B3, and cannot promise both as independently useful cards.
    assert actual.follows.tolist() == [[True, False, False, False, False, False, False]]
    assert actual.violations.tolist() == [[False, True, True, False, True, False, True]]
    assert not np.asarray(actual.capacity_overflow).any()
    assert not np.asarray(actual.unresolved).any()


@pytest.mark.jax
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_inspection_preserves_complete_card_and_action_evidence(
        seed, compiled_tracker, compiled_inspection):
    """Match every protected field while advancing through the public interface.

    Args:
        seed: Required protected game's public seed.
        compiled_tracker: Shared public initializer and selected update.
        compiled_inspection: Shared public complete inspection operation.
    """
    import json
    from pathlib import Path

    from rl.hgroup_verifier.comparison import compare_value
    from rl.hsm_profiler.snapshot import project_snapshot

    # Approved data is read only for assertions and the public action history.
    # The tracker receives only genuine authority states and public action IDs.
    directory = Path(__file__).parents[2] / "hgroup_verifier/approved/games"
    approved = json.loads(next(directory.glob(f"{seed}-5-*.json")).read_text())
    driver = AuthorityDriver(seed=seed)
    initialize, advance = compiled_tracker
    before = batch_authority(driver.authority)
    state = initialize(before)
    assert len(approved["boundaries"]) == len(approved["actions"]) + 1
    for boundary, expected in enumerate(approved["boundaries"]):
        legal = driver.legal_mask()
        report = compiled_inspection(state, before, legal[None])
        actual = project_snapshot(driver.authority, state, report, legal, boundary)
        differences = list(compare_value(expected, actual))
        details = "\n".join(f"{item.path}: {item.expected!r} -> {item.actual!r}"
                            for item in differences[:30])
        assert not differences, f"seed {seed}, boundary {boundary}\n{details}"
        if boundary == len(approved["actions"]):
            break

        # The selected operation must agree with the same original action row,
        # before it learns and returns the state used for the next inspection.
        action = approved["actions"][boundary]
        after = batch_authority(driver.advance(action))
        updated = advance(state, before, after, jnp.asarray([action]),
                          jnp.asarray([True]), jnp.asarray([False]))
        for field in ("follows", "violations"):
            assert getattr(updated, field).tolist() == [expected["actions"][action][field]]
        state, before = updated.next_state, after


@pytest.mark.jax
def test_selected_results_agree_alone_in_mixed_batch_and_after_permutation():
    """Keep unrelated games independent when a clue shares a tile with plays."""
    from rl.conventions.h_group import HSM
    from rl.conventions.h_group.game_topology import Topology

    # Six clue jobs cross the five-game workspace tile, while three other games
    # play. Repeated seeds still have independent states and selected actions.
    actions = jnp.asarray([28, 28, 9, 28, 28, 9, 4, 4, 4])
    batch = actions.shape[0]
    before, after = [], []
    for game, action in enumerate(actions.tolist()):
        driver = AuthorityDriver(seed=game % 3)
        before.append(driver.authority)
        after.append(driver.advance(action))
    before = jax.tree.map(lambda *values: jnp.stack(values), *before)
    after = jax.tree.map(lambda *values: jnp.stack(values), *after)
    machine = HSM(Topology.standard(5))
    initialize = jax.jit(machine.initialize)
    advance = jax.jit(machine.step_selected)
    state = initialize(before)
    batched = advance(state, before, after, actions, jnp.ones(batch, bool),
                      jnp.zeros(batch, bool))
    assert batched.follows.tolist() == [True] * 6 + [False] * 3
    assert batched.violations.tolist() == [False] * 6 + [True] * 3

    # The public result must not depend on the worker neighboring this game.
    for game in range(batch):
        own_before = jax.tree.map(lambda value: value[game:game + 1], before)
        own_after = jax.tree.map(lambda value: value[game:game + 1], after)
        alone = advance(initialize(own_before), own_before, own_after,
                        actions[game:game + 1], jnp.ones(1, bool), jnp.zeros(1, bool))
        for actual, expected in zip(jax.tree.leaves(batched), jax.tree.leaves(alone)):
            np.testing.assert_array_equal(actual[game:game + 1], expected)

    order = jnp.asarray([8, 5, 2, 7, 4, 1, 6, 3, 0])
    moved_state, moved_before, moved_after = jax.tree.map(
        lambda value: value[order], (state, before, after))
    moved = advance(moved_state, moved_before, moved_after, actions[order],
                    jnp.ones(batch, bool), jnp.zeros(batch, bool))
    for actual, expected in zip(jax.tree.leaves(moved), jax.tree.leaves(batched)):
        np.testing.assert_array_equal(actual, expected[order])
