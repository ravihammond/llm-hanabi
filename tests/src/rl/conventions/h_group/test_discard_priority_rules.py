"""Keep local discard permissions, independent duplicates and blockers separate."""

import copy
from functools import lru_cache

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, discard_rules, receiver_projection
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


@lru_cache
def _duplicate_boundary(public_trash):
    """Build the original public Blue stack before declaring local donor facts.

    Args:
        public_trash: Put a remaining B1 at the ordinary discard position.

    Returns:
        Real authority and original IDs beside explicitly declared donor facts.
    """
    # Playing the first B1 really completes Blue. A rank-one clue leaves R3
    # untouched; separate color clues leave the remaining public-Trash B1 alone.
    target = 20 if public_trash else 2
    scenario = scenario_support.Scenario(
        2, {0: (20, 0, 5, target, 11), 1: (0, 5, 7, 16, 22)},
        draws=(24,))
    actions = (5, 10, 14, 11) if public_trash else (5, 15)
    for action in actions:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 0, 1]]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert scenario.state.literal_positive[0, (1, 2, 3, 4, 10)].tolist() == [
        True, True, False, False, False]
    state = record_support.prepared_state(2).replace(
        hand_card_ids=scenario.state.hand_card_ids,
        literal_positive=scenario.state.literal_positive,
        early_game=jnp.zeros((1, 2), jnp.bool_))
    words = jnp.asarray((1, 32, 1 << target, 1 << 11, 1 << 24), jnp.uint32)
    # Selected transitions need the same receiver structure before and after.
    ready = state.ready.replace(
        receiver=receiver_projection.empty(state.ready.support_masks.shape),
        support_masks=state.ready.support_masks.at[0, :, 0].set(words),
        duplicated_masks=state.ready.duplicated_masks.at[0, :, 0, :2].set(
            jnp.asarray((1, 32), jnp.uint32)))
    # The independent donor reductions are premises of this priority contract.
    # Their separate production tests establish qualification and provenance.
    return scenario, state.replace(ready=ready)


@pytest.mark.jax
@pytest.mark.parametrize("public_trash", (False, True), ids=("chop", "trash"))
def test_independent_duplicate_discards_do_not_order_or_block_ordinary_discard(
        public_trash):
    """Allow both duplicates and the independently permitted third position.

    Args:
        public_trash: Original ordinary position is Chop or known public Trash.
    """
    # Compare duplicate choices with both ordinary Chop and public Trash.
    original, state = _duplicate_boundary(public_trash)
    facts = discard_rules.actor_facts(state, original.authority)
    assert facts.known[0, 0].tolist() == [True, True, public_trash, False, False]
    assert facts.chop.tolist() == [[False, False, True, False, False]]
    assert facts.priority[0, 0].tolist() == [True, True, True, False, False]
    verdict = original.operations.evaluate(
        state, original.authority, jnp.asarray([[0, 1, 2]], jnp.int32),
        jnp.ones((1, 3), jnp.bool_))
    assert verdict.follows.tolist() == [[True] * 3]
    assert verdict.violations.tolist() == [[False] * 3]
    assert verdict.capacity_overflow.tolist() == [[False] * 3]
    assert verdict.unresolved.tolist() == [[False] * 3]

    # The same supplied original facts also reach canonical action inspection.
    # Both independent duplicates keep permission beside the actual third
    # position, whether that position is ordinary Chop or public Trash.
    _, _, legal = scenario_support._actor_inputs(original.authority, original.environment)
    profile = catalogue_for(2)(state, original.authority, legal[None].astype(jnp.bool_))
    assert profile.evidence.known_trash[:, :3].tolist() == [[True, True, public_trash]]
    assert profile.evidence.chop[:, :3].tolist() == [[False, False, True]]
    assert profile.evidence.trash_before_chop[:, :3].tolist() == [[True] * 3]
    assert bool(profile.evidence.completeness.facts[:, :3].all())
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(profile.result, name)[:, :3].tolist() == getattr(verdict, name).tolist()

    # Each real selected transition starts from the same original facts. The
    # selected verdict must agree before the reveal prepares different facts.
    for action in (0, 1, 2):
        scenario = copy.copy(original)
        scenario.state = state
        selected = scenario.advance(action)
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]


@pytest.mark.jax
def test_mixed_public_trash_and_independent_duplicate_is_expendable():
    """Keep mixed R1/B1 expendability beside a separately ordered public B1."""
    # Mixed support remains expendable beside the separate public Trash card.
    scenario, original = _duplicate_boundary(True)
    mixed = jnp.uint32(1 | (1 << 20))
    state = original.replace(ready=original.ready.replace(
        support_masks=original.ready.support_masks.at[0, :, 0, 0].set(mixed)))
    facts = discard_rules.actor_facts(state, scenario.authority)
    assert facts.known[0, 0, :3].tolist() == [True] * 3
    assert facts.priority[0, 0, :3].tolist() == [True] * 3
    verdict = scenario.operations.evaluate(
        state, scenario.authority, jnp.asarray([[0, 1, 2]], jnp.int32),
        jnp.ones((1, 3), jnp.bool_))
    assert verdict.follows.tolist() == [[True] * 3]
    assert verdict.violations.tolist() == [[False] * 3]
    assert verdict.capacity_overflow.tolist() == [[False] * 3]
    assert verdict.unresolved.tolist() == [[False] * 3]


@pytest.mark.jax
@pytest.mark.parametrize("early", (False, True), ids=("later", "early"))
@pytest.mark.parametrize("kind", (1, 2), ids=("prompt", "finesse"))
@pytest.mark.parametrize("good_touch", (False, True))
def test_original_responses_keep_discard_phase_and_good_touch_separate(
        early, kind, good_touch):
    """Apply a declared original response without mixing the reason columns.

    Args:
        early: Original observer's Early Game phase.
        kind: Ready Prompt or Finesse response category.
        good_touch: Independent useful support on that same responder.
    """
    # Both response kinds leave ordinary Chop available after Early Game. This
    # component supplies the response facts independently of clue admission.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (4, 9, 14, 19, 21)})
    authority = scenario.authority.replace(
        info_tokens=jnp.zeros_like(scenario.authority.info_tokens))
    state = record_support.prepared_state(2)
    word = jnp.uint32(1 << 20)
    support = state.ready.support_masks.at[0, 0, 0, 4].set(word)
    roles = state.ready.role_masks.at[0, 0, 0, 4, kind].set(word)
    replies = state.ready.ready_masks.at[0, 0, 0, 4, kind].set(word)
    useful = state.ready.good_touch_masks.at[0, 0, 0, 4].set(word if good_touch else 0)
    state = state.replace(early_game=jnp.full((1, 2), early, jnp.bool_),
                          ready=state.ready.replace(role_masks=roles,
                                                    ready_masks=replies,
                                                    support_masks=support,
                                                    good_touch_masks=useful))
    state = state.replace(literal_positive=state.literal_positive.at[0, 4].set(kind == 1))
    actions = jnp.arange(5, dtype=jnp.int32)[None]
    verdict = discard_rules.classify_discards(
        state, authority, actions, jnp.ones((1, 5), jnp.bool_),
        jnp.asarray([True]), jnp.asarray([False]), Topology.standard(2))
    expected = [[slot == 0 and not early for slot in range(5)]]
    assert verdict.follows.tolist() == expected
    assert verdict.violations.tolist() == [[not value for value in expected[0]]]
    assert verdict.capacity_overflow.tolist() == [[False] * 5]
    assert verdict.unresolved.tolist() == [[False] * 5]


@pytest.mark.jax
@pytest.mark.parametrize(
    "supported,duplicated,failed,expected",
    ((2, 2, False, True), (2, 0, True, False), (2, 0, False, False),
     (1 << 20, 0, False, True), (0, 2, True, False), (2, 0, False, False)),
    ids=("proved-duplicate", "unresolved-duplicate", "useful-counterexample",
         "public-trash", "empty-context", "missing-universal-certificate"))
def test_known_trash_requires_nonempty_support_and_an_independent_certificate(
        supported, duplicated, failed, expected):
    """Retain six original reasons for established or unestablished expendability.

    Args:
        supported: Original component support, including the failed empty input.
        duplicated: Established independent duplicate certificate, never a guess.
        failed: Explicit current incomplete-calculation premise.
        expected: Original retained definite Known Trash result.
    """
    # This fixture retains these definite controls; obsolete absence must/may arrays
    # do not survive. Inspection reads the declared current facts and status.
    original, public = _duplicate_boundary(False)
    state = public.replace(unresolved=jnp.asarray([failed]), ready=public.ready.replace(
        support_masks=public.ready.support_masks.at[0, :, 0, 0].set(supported),
        duplicated_masks=public.ready.duplicated_masks.at[0, :, 0, 0].set(duplicated)))
    assert bool(discard_rules.actor_facts(state, original.authority).known[0, 0, 0]) is expected
    report = original.operations.inspect_cards(state, original.authority)
    assert bool(report.known_trash_by_card[0, 0, 0]) is expected
    assert bool(report.complete.known_trash[0, 0, 0]) is (not failed)
    answer = original.operations.evaluate(
        state, original.authority, jnp.asarray([[0]], jnp.int32),
        jnp.asarray([[True]]))
    if failed:
        assert answer.follows.tolist() == answer.violations.tolist() == [[False]]
        assert answer.unresolved.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "available,incomplete,expected",
    ((False, False, (True, False, False)),
     (True, False, (False, True, False)),
     (False, True, (False, False, True))),
    ids=("no-alternative", "proved-alternative", "incomplete-alternative"))
def test_first_chop_keeps_incomplete_alternatives_neutral(
        available, incomplete, expected):
    """Keep certified veto and unresolved alternative existence separate.

    Args:
        available: Independently certified existence of a permitted alternative.
        incomplete: Original alternative calculation could not establish its result.
        expected: Expected Follow, Violation and unresolved flags.
    """
    # This fixture keeps this status contract beside separately tested definite
    # Trash ordering and duplicate permissions. No old Truth interval is needed.
    scenario = scenario_support.Scenario(
        2, {0: (0, 6, 12, 18, 24), 1: (1, 7, 13, 19, 20)})
    authority = scenario.authority.replace(
        info_tokens=jnp.zeros_like(scenario.authority.info_tokens))
    state = record_support.prepared_state(2)
    verdict = discard_rules.classify_discards(
        state, authority, jnp.asarray([[0]], jnp.int32),
        jnp.asarray([[True]]), jnp.asarray([available]),
        jnp.asarray([incomplete]), Topology.standard(2))
    for field, value in zip(("follows", "violations", "unresolved"), expected):
        assert getattr(verdict, field).tolist() == [[value]]
    assert verdict.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_illegal_known_trash_discard_has_no_verdict_or_priority_diagnostic():
    """Keep an authority-disabled preferred Trash request entirely neutral."""
    # The definite original public B1 remains preferred. Only the
    # independent legality mask changes, so this cannot be an uncertain card.
    scenario, state = _duplicate_boundary(True)
    ids, legal = jnp.asarray([[2]], jnp.int32), jnp.asarray([[False]])
    answer = scenario.operations.evaluate(state, scenario.authority, ids, legal)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(answer, field).tolist() == [[False]]
    facts = discard_rules.prepare_discards(
        state, scenario.authority, ids, legal, Topology.standard(2))
    assert facts.known.tolist() == facts.priority.tolist() == [[True]]
    diagnostic = action_diagnostics.discard(facts, answer, jnp.asarray([False]), 5)
    column = action_diagnostics.ACTION_FACT_NAMES.index("trash_before_chop")
    assert diagnostic.facts[..., column].tolist() == [[False]]


@lru_cache
def _genuine_finesse_boundary(chop_response, later):
    """Admit a real original R1 Finesse while preserving public Chop and phase.

    Args:
        chop_response: Positively clue earlier slots before the original responder.
        later: End Bob's Early Game through a real nonexpendable Chop discard.

    Returns:
        Actual returned Bob boundary with a required original R1 responder.
    """
    # Cathy first receives Two Save. Bob's genuine discard brings a fresh R1
    # into the original blind response window before Alice's connecting Red.
    scenario = scenario_support.Scenario(
        3, {0: (3, 8, 13, 18, 23), 1: (4, 9, 14, 19, 23),
            2: (1, 7, 12, 17, 22)}, draws=(0,))
    history = (26, 0 if later else 4, 23, 15)
    if chop_response:
        # Rank-five clues really protect all four earlier original positions.
        # Removing the only unmarked B4 ends Early Game before R1 takes its slot.
        history = (24, 21, 23, 24, 4, 23, 15)
    for action in history:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert update.follows.tolist() == [True]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert int(scenario.state.hand_card_ids[0, 1, 4]) == 15
    assert not bool(scenario.state.literal_positive[0, 15])
    assert int(scenario.state.ready.ready_masks[0, 1, 1, 4, 2]) == 1
    assert bool(scenario.state.early_game[0, 1]) is (not later)
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    "chop_response,later", ((False, False), (False, True), (True, True)),
    ids=("early-unmarked-chop", "later-unmarked-chop", "original-finesse-is-chop"))
def test_genuine_finesse_preserves_discard_rules_and_frozen_selected_verdict(
        chop_response, later):
    """Apply ordinary discard rules beside a publicly admitted Finesse.

    Args:
        chop_response: Earlier original cards have received real positive clues.
        later: Bob's actual previous nonexpendable Chop ended his opening phase.
    """
    # Sources655/678/710 keep actual admission and event ordering alongside the
    # separate complete local 2x2x2 input matrix. The old Blue law uses Red here.
    original = _genuine_finesse_boundary(chop_response, later)
    facts = discard_rules.actor_facts(original.state, original.authority)
    chop = 4 if chop_response else 0
    assert facts.chop.tolist() == [[slot == chop for slot in range(5)]]
    report = original.inspect_cards()
    assert report.required_finesse_card_ids.tolist() == [[-1, -1, -1, -1, 15]]
    assert report.prioritized_finesse_card_id.tolist() == [15]
    answer = original.evaluate(tuple(range(5)))
    expected = [later and slot == chop for slot in range(5)]
    assert answer.follows.tolist() == [expected]
    assert answer.violations.tolist() == [[not follows for follows in expected]]
    assert answer.capacity_overflow.tolist() == [[False] * 5]
    assert answer.unresolved.tolist() == [[False] * 5]
    assert original.evaluate((9,)).follows.tolist() == [[True]]
    # This fixture keeps the same complete verdict through canonical inspection.
    # Real legality and the required original15 remain shared by both paths.
    _, _, legal = scenario_support._actor_inputs(original.authority, original.environment)
    profile = catalogue_for(3)(original.state, original.authority, legal[None].astype(jnp.bool_))
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert jnp.array_equal(getattr(answer, name), getattr(profile.result, name)[:, :5])
    assert facts.known[0, :, chop].tolist() == [False] * 3

    # The real selected discard is judged before its reveal and replacement.
    # Later learning cannot retroactively change the original discard verdict.
    scenario = copy.copy(original)
    selected = scenario.advance(chop)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, field).tolist() == [getattr(answer, field)[0, chop].item()]
    assert not bool(scenario.state.literal_positive[0, 16])
    assert not bool(jnp.any(scenario.state.clues.play_routes.candidate_ids == 16))
    # A public nonexpendable Chop ends each observer's opening phase even when
    # Early Game correctly rejected that first discard before the reveal.
    assert scenario.state.early_game.tolist() == [[False] * 3]
