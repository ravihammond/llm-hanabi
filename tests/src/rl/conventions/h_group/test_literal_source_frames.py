"""Keep literal possibilities separate from an independently useful supplier."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_prepare_ready = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


@pytest.mark.jax
def test_visible_yellow_source_preserves_the_hidden_physical_yellow_copy():
    """Exclude useful Y1 without erasing the original target's physical Y1."""
    # Source grouped_omission_reuse34[visible] supplies its own accepted Play.
    # Current records replace that component premise, rather than pretending
    # that an actual clue history admitted the supplied source.
    scenario, result = _visible_literal_source_boundary()
    facts = result.ready
    assert scenario.state.hand_card_ids[0, :, 0].tolist() == [0, 5]
    assert scenario.state.literal_masks[0, :3].tolist() == [39, 39, 39]
    assert result.unresolved.tolist() == [False]

    # Bob's independent original Y1 remains a useful named source. Alice's
    # unmarked original can still physically be Y1; it cannot supply a new one.
    assert int(facts.role_masks[0, 0, 1, 0, 0]) == 32
    assert int(facts.good_touch_masks[0, 0, 1, 0]) == 32
    assert int(facts.grounded_masks[0, 0, 0, 0]) == 39
    assert int(facts.support_masks[0, 0, 0, 0]) == 39
    assert int(facts.duplicated_masks[0, 0, 0, 0]) == 32
    assert int(facts.support_masks[0, 0, 0, 0]
               & ~facts.duplicated_masks[0, 0, 0, 0]) == 7
    assert int(facts.good_touch_masks[0, 0, 0, 0]) == 0
    assert not bool(facts.role_masks[0, 0, 0, 0].any())


@pytest.mark.jax
def test_hidden_direct_play_keeps_its_identity_separate_from_literal_support():
    """Retain an original hidden PlayR1 beside its broader physical word39."""
    # Source grouped_omission_reuse34[hidden] adds a separate direct Play on
    # Alice0. That original meaning is a supplied component premise, while the
    # current producer decides support, usefulness and named-role consequences.
    scenario, result = _hidden_literal_source_boundary()
    facts = result.ready
    assert scenario.state.hand_card_ids[0, :, 0].tolist() == [0, 5]
    assert scenario.state.literal_masks[0, :3].tolist() == [39, 39, 39]
    assert scenario.state.clues.focus_card_ids[0, 0, :2].tolist() == [5, 0]
    assert result.unresolved.tolist() == [False]

    # The literal calculation still permits all four identities. The separately
    # retained Play resolves only this card's semantic meaning to useful R1.
    assert int(facts.grounded_masks[0, 0, 0, 0]) == 39
    assert int(facts.support_masks[0, 0, 0, 0]) == 1
    assert int(facts.good_touch_masks[0, 0, 0, 0]) == 1
    assert facts.role_masks[0, 0, 0, 0].tolist() == [1, 0, 0, 0, 0, 0]
    assert facts.ready_masks[0, 0, 0, 0].tolist() == [1, 0, 0]
    # Bob still supplies Y1 independently. Its duplicate note can describe a
    # literal possibility outside this card's narrower semantic PlayR1 meaning.
    assert int(facts.duplicated_masks[0, 0, 0, 0]) == 32
    assert int(facts.role_masks[0, 0, 1, 0, 0]) == 32


@pytest.mark.jax
def test_explicit_literal_red_one_keeps_the_independent_yellow_source():
    """Replace the old guard with actual unary R1 information on original0."""
    # Source grouped_omission_reuse34[guard] retains a real literal restriction
    # under the catalogue. No accepted hidden Play or artificial cached fact is
    # needed to narrow this original card's independent physical information.
    scenario, result = _literal_red_source_boundary()
    facts = result.ready
    assert scenario.state.hand_card_ids[0, :, 0].tolist() == [0, 5]
    assert scenario.state.literal_masks[0, :3].tolist() == [1, 39, 39]
    assert scenario.state.clues.count.tolist() == [1]
    assert result.unresolved.tolist() == [False]

    # Literal R1 is playable independently. It gains no named convention role,
    # while Bob's original Y1 remains its own useful Play source.
    assert int(facts.grounded_masks[0, 0, 0, 0]) == 1
    assert int(facts.support_masks[0, 0, 0, 0]) == 1
    assert int(facts.duplicated_masks[0, 0, 0, 0]) == 0
    assert int(facts.good_touch_masks[0, 0, 0, 0]) == 0
    assert not bool(facts.role_masks[0, 0, 0, 0].any())
    assert not bool(facts.ready_masks[0, 0, 0, 0].any())
    assert int(facts.role_masks[0, 0, 1, 0, 0]) == 32
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_incompatible_visible_meaning_simplifies_without_erasing_literal_cards():
    """Withdraw a supplied Y2 meaning that contradicts Bob5's literal Y1."""
    # Source grouped_omission_reuse34[infeasible] supplies an impossible visible
    # meaning. Only Alice's component record is inconsistent here; Bob retains
    # the independently valid Y1 record as an observer-isolation control.
    scenario, result = _incompatible_literal_source_boundary()
    facts = result.ready
    assert scenario.state.hand_card_ids[0, :, 0].tolist() == [0, 5]
    assert scenario.state.literal_masks[0, (0, 5)].tolist() == [39, 32]
    assert scenario.state.clues.play_routes.identities[0, :, 0, 0].tolist() == [6, 5]
    assert result.unresolved.tolist() == [False]
    assert facts.simplified.tolist() == [[[True, True], [False, False]]]

    # Physical possibilities still come from real cards and literal inputs.
    # Simplification retains them without supplying rejected semantic claims.
    assert int(facts.grounded_masks[0, 0, 0, 0]) == 39
    assert int(facts.grounded_masks[0, 0, 1, 0]) == 32
    assert facts.support_masks[0, 0].tolist() == facts.grounded_masks[0, 0].tolist()
    for field in ("good_touch_masks", "duplicated_masks",
                  "role_masks", "ready_masks"):
        assert not bool(getattr(facts, field)[0, 0].any()), field

    # A different observer's compatible original is not erased by that failure.
    assert int(facts.support_masks[0, 1, 0, 0]) == 39
    assert int(facts.role_masks[0, 1, 1, 0, 0]) == 32
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]


def _visible_literal_source_boundary():
    """Supply the original literal/source premises on a genuine two-player deal.

    Returns:
        Matching physical authority, supplied current records and produced facts.
    """
    # JAXMARL owns every physical copy. Only the parent's supplied literal words
    # and accepted local Play are declared; no expected card cache is installed.
    scenario = scenario_support.Scenario(
        2, {0: (0, 1, 2, 3, 4), 1: (5, 6, 7, 8, 9)})
    words = jnp.asarray((39, 39, 39, 8, 16, 32, 64, 128, 256, 512), jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    literal = ((words[:, None] & bits) != 0).reshape((1, 2, 5, 25))
    scenario.authority = scenario.authority.replace(
        card_knowledge=literal.astype(scenario.authority.card_knowledge.dtype))
    state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, :10].set(words),
        clues=_visible_yellow_records())
    result = _prepare_ready(state, scenario.authority)
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario, result


def _hidden_literal_source_boundary():
    """Add the parent's second direct Play to the same original literal inputs.

    Returns:
        The unchanged physical deal and facts produced from both native records.
    """
    # Bob's independent Y1 group remains first. The second group names Alice0
    # directly, without borrowing another candidate or replacing her literal39.
    scenario, _ = _visible_literal_source_boundary()
    bank = scenario.state.clues
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 1, 0].set(0),
        old.alive.at[0, :, 1, 0].set(True), old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    bank = bank.replace(
        count=bank.count.at[0].set(2), giver=bank.giver.at[0, 1].set(1),
        target=bank.target.at[0, 1].set(0),
        accepted=bank.accepted.at[0, :, 1].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, 1].set(0),
        play_routes=routes)
    state = scenario.state.replace(clues=bank)
    result = _prepare_ready(state, scenario.authority)
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario, result


def _literal_red_source_boundary():
    """Narrow only original Alice0's literal word beside the same Y1 record.

    Returns:
        The matching authority/literal input and freshly produced current facts.
    """
    # Both declared literal representations describe the same actual R1 card.
    # The old accepted Y1 group is unchanged, and the replacement for the old
    # guard is ordinary input rather than another positive convention record.
    scenario, _ = _visible_literal_source_boundary()
    literal = jnp.zeros(25, scenario.authority.card_knowledge.dtype).at[0].set(1)
    scenario.authority = scenario.authority.replace(
        card_knowledge=scenario.authority.card_knowledge.at[0, 0, 0].set(literal))
    state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, 0].set(jnp.uint32(1)))
    result = _prepare_ready(state, scenario.authority)
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario, result


def _incompatible_literal_source_boundary():
    """Change one declared interpretation while retaining physical originalY1.

    Returns:
        Unchanged physical authority and current per-observer projection results.
    """
    # The source fixture intentionally contradicts its visible original. This is
    # an invalid component input, never a claimed accepted public clue history.
    scenario, _ = _visible_literal_source_boundary()
    bank = scenario.state.clues
    routes = bank.play_routes.replace(
        identities=bank.play_routes.identities.at[0, 0, 0, 0].set(6))
    state = scenario.state.replace(clues=bank.replace(play_routes=routes))
    result = _prepare_ready(state, scenario.authority)
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario, result


def _visible_yellow_records():
    """Declare the parent's independent direct Y1 meaning on original Bob5.

    Returns:
        Current typed clue records with one stage-free Play and no other facts.
    """
    # The original source is visible to Alice but retains its own stable ID and
    # accepted role. None of Alice's ambiguous cards belongs to this clue.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, 0].set(5),
        old.alive.at[0, :, 0, 0].set(True), old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    return bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(0),
        target=bank.target.at[0, 0].set(1),
        accepted=bank.accepted.at[0, :, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(5),
        play_routes=routes)
