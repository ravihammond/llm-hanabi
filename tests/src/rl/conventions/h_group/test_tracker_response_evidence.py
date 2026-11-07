# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep original optional responses separate from independent play permission."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    action_diagnostics, card_rules, discard_rules, knowledge, provenance, records,
    scope_records)
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import assertion_support, clue_rule_test_support
from tests.src.rl.conventions.h_group.response_learning_test_support import (
    _prepare_current_response_records, original_response_authority,
    original_response_boundary, original_response_records, prepare_response_notes)
from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete, runtime_for)


RED_WHITE_THREES = (1 << 2) | (1 << 17)


def _prioritized_green_records(bank, older_slot):
    """Give only the established G4 branch its original independent G3 response.

    Args:
        bank: Current native groups for Cathy's older Four and newer Three.
        older_slot: Original0 or3 containing the independent physical G3.

    Returns:
        Input records preserving relative priority after the real setup compacts3.
    """
    # Original0 and3 retain their order even though the setup removes original2.
    # The older Green-only clue must not retain an unrelated Red explanation.
    red = 3 - older_slot
    play = bank.play_routes
    play = play.replace(
        alive=play.alive.at[0, :, 6, :2].set(jnp.asarray([False, True])),
        candidate_ids=play.candidate_ids.at[0, :, 8, 0, 0, 0].set(red)
            .at[0, :, 6, 1, 0, 0].set(older_slot),
        stage_roles=play.stage_roles.at[0, :, 6, 1, 0].set(3))
    return bank.replace(accepted=bank.accepted.at[0, :, 6].set(True),
                        play_routes=play,
                        touch_masks=jnp.zeros_like(bank.touch_masks),
                        touch_strength=jnp.zeros_like(bank.touch_strength))


def _independent_finesse_boundary(older_role=None, *, completed_white=False,
                                 prompt_pair=False, prioritized_slot=None,
                                 yellow_one_played=False):
    """Prepare the retained Fin family on the existing copy-consistent history.

    Args:
        older_role: Independent old Play1, Prompt2, Fin3, or no older group.
        completed_white: Retain a genuinely revealed W2 in the White3 history.
        prompt_pair: Keep original Y2 then R2 in the older Prompt prescription.
        prioritized_slot: Original0 or3 holding the separate G3 priority control.
        yellow_one_played: Use the real Y1-play setup for the native-safe prefix.

    Returns:
        Actual scenario with original component groups and produced shared facts.
    """
    # Reuse one proven public count/literal producer for every supplied-group
    # control. Only the source's declared relationships vary between parameters.
    explanation = "none" if older_role is None else "older-play"
    game = original_response_authority(explanation, prioritized_slot=prioritized_slot,
                                       yellow_one_played=yellow_one_played)
    bank = original_response_records(game, explanation, newer_role=3,
                                     older_role=older_role or 1)
    if older_role is None:
        bank = bank.replace(touch_masks=jnp.zeros_like(bank.touch_masks),
                            touch_strength=jnp.zeros_like(bank.touch_strength))
    play = bank.play_routes
    if completed_white:
        # Original24 really supplied public W2 during the shared history.
        assert int(game.state.revealed_identities[0, 24]) == 16
        play = play.replace(
            stage_identity_masks=play.stage_identity_masks.at[0, :, 8, 1, 0].set(1 << 16),
            stage_roles=play.stage_roles.at[0, :, 8, 1, 0].set(1),
            candidate_ids=play.candidate_ids.at[0, :, 8, 1, 0, 0].set(24),
            candidate_enabled=play.candidate_enabled.at[0, :, 8, 1, 0].set(1),
            done=play.done.at[0, :, 8, 1, 0].set(True),
            fulfilled_by=play.fulfilled_by.at[0, :, 8, 1, 0].set(24))
    if prompt_pair:
        play = play.replace(
            candidate_ids=play.candidate_ids.at[0, :, 6, 0, 0, :2].set(jnp.asarray([1, 3])),
            candidate_enabled=play.candidate_enabled.at[0, :, 6, 0, 0].set(3))
    bank = bank.replace(play_routes=play)
    if yellow_one_played:
        bank = _align_original_rank_clue_geometry(bank)
    if prioritized_slot is not None:
        bank = _prioritized_green_records(bank, prioritized_slot)
    return _prepare_current_response_records(game, bank)


def _align_original_rank_clue_geometry(bank):
    """Keep the supplied original groups aligned after the harmless setup play.

    Args:
        bank: Native original component groups using the source's6/7/8 slots.

    Returns:
        The same response prescriptions with independently specified clue inputs.
    """
    # Removing a setup clue shifts the actual ordinal metadata. These component
    # slots still describe Bob's Four-to-Cathy, Cathy's Two-to-Alice and Donald's
    # Three-to-Cathy, with stable IDs in their real original hand positions.
    groups = jnp.asarray([6, 7, 8])
    return bank.replace(
        giver=bank.giver.at[0, groups].set(jnp.asarray([1, 2, 3])),
        target=bank.target.at[0, groups].set(jnp.asarray([2, 0, 2])),
        kind=bank.kind.at[0, groups].set(1),
        value=bank.value.at[0, groups].set(jnp.asarray([3, 1, 2], jnp.int8)),
        touched_card_ids=bank.touched_card_ids.at[0, groups].set(jnp.asarray([
            [8, -1, -1, -1], [-1, 1, 3, -1], [-1, 9, 10, -1]], jnp.int32)))


@jax.jit
def _older_red_prompt_is_possible(state, authority):
    """Read the original Red lane's actual native prefix compatibility.

    Args:
        state: Original records and current producer-derived facts.
        authority: Matching genuine public stacks and card registry.

    Returns:
        Compatibility of the older R4 meaning in Alice's original SELF scope.
    """
    # A missing permission must come from the real local counterexample, rather
    # than an invented ReadyFacts zero or a test's copied safety calculation.
    context = knowledge.prepare_context(state, authority, Topology.standard(5))
    scope = jax.tree.map(lambda value: value[0, 0, 0], context.inputs)
    routes, saves, focus, accepted = scope_records.group_at(state.clues, 0, 0, 6)
    local = scope_records.views(routes, saves, focus, context.support[0, 0, 0],
                                context.dependencies[0, 0, 0], scope)
    return local.possible[0] & accepted


def _genuine_finesse_with_independent_weak_touch():
    """Add only the original weak R2 premise beside a genuinely admitted Finesse.

    Returns:
        Real seed1 response boundary with the source's independent supplied note.
    """
    # This same public prefix is already used by the genuine response tests.
    # This fixture then explicitly adds its independent weak touch and Rank2 input.
    runtime = runtime_for(5)
    runtime.reset(1)
    for action in (28, 4, 21, 45, 7):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    assert assertion_support.card_location(runtime.state, 3) == (0, 3)
    rank_two = (jnp.arange(25) % 5 == 1).astype(runtime.authority.card_knowledge.dtype)
    runtime.authority = runtime.authority.replace(
        card_knowledge=runtime.authority.card_knowledge.at[0, 3].set(rank_two),
        ranks_revealed=runtime.authority.ranks_revealed.at[0, 3, 1].set(1))
    state = runtime.state
    bank = state.clues
    group = int(bank.count[0])
    bank = bank.replace(count=bank.count.at[0].add(1),
        giver=bank.giver.at[0, group].set(1), target=bank.target.at[0, group].set(0),
        kind=bank.kind.at[0, group].set(1), value=bank.value.at[0, group].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(3),
        accepted=bank.accepted.at[0, :, group].set(True),
        touch_masks=bank.touch_masks.at[0, :, group, 0].set(2),
        touch_strength=bank.touch_strength.at[0, :, group, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, :, group, 0].set(
            provenance.card_bits(jnp.int32(3))))
    state = state.replace(clues=bank, literal_masks=state.literal_masks.at[0, 3].set(2164802),
                          literal_positive=state.literal_positive.at[0, 3].set(True))
    prepared = prepare_response_notes(state, jax.tree.map(lambda value: value[None], runtime.authority))
    assert prepared.unresolved.tolist() == [False]
    runtime.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return runtime


def _conditional_red_with_independent_white():
    """Retain the original Red window beside its explicitly supplied White duty.

    Returns:
        Actual Bob turn after genuine Red admission and native White premises.
    """
    # This fixture establishes this Red window through a real clue, then supplies
    # the independent original W1-to-W2 relationship as a component premise.
    game = Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 15, 0),
        2: (8, 13, 16, 0), 3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    })
    admitted = game.advance(23)
    assert admitted.follows.tolist() == [True]
    assert admitted.violations.tolist() == [False]
    assert admitted.capacity_overflow.tolist() == admitted.unresolved.tolist() == [False]
    bank = game.state.clues
    group = int(bank.count[0])
    empty = records.empty_play_routes((1, 5))
    white = records.make_play_routes(
        empty.identities.at[..., 0].set(16), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks.at[..., 0, 0].set(1 << 15),
        empty.stage_roles.at[..., 0, 0].set(3),
        empty.candidate_ids.at[..., 0, 0, 0].set(6), empty.conditional)
    bank = bank.replace(count=bank.count.at[0].add(1),
        giver=bank.giver.at[0, group].set(0), target=bank.target.at[0, group].set(2),
        kind=bank.kind.at[0, group].set(0), value=bank.value.at[0, group].set(3),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(10),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(10),
        accepted=bank.accepted.at[0, :, group].set(True),
        play_routes=jax.tree.map(lambda rows, new: rows.at[:, :, group].set(new),
                                 bank.play_routes, white))
    return _prepare_current_response_records(game, bank)


def _response_diagnostics(game, actions, verdict):
    """Read independent response reasons beside the requested public verdict.

    Args:
        game: Actual nonterminal scenario at the card-response opportunity.
        actions: Requested card actions, whose physical legality is unconditional.
        verdict: Canonical classification already returned for these card actions.

    Returns:
        The current local rule diagnostics for the same requested action slots.
    """
    # Real public classification establishes availability through a following
    # requested play. Local producers retain each independent response reason.
    ids = jnp.asarray([actions], jnp.int32)
    legal = jnp.ones_like(ids, dtype=jnp.bool_)
    topology = Topology.standard(5)
    plays = card_rules.prepare_plays(game.state, game.authority, ids, legal, topology)
    discards = discard_rules.prepare_discards(game.state, game.authority, ids, legal, topology)
    available = jnp.any(verdict.follows & (ids >= 4), axis=-1)
    assert available.tolist() == [True]
    return action_diagnostics.merge(action_diagnostics.play(plays, verdict, 4),
        action_diagnostics.discard(discards, verdict, available, 4))


@pytest.mark.jax
@pytest.mark.parametrize("explanation", ("literal", "good-touch", "older-play"))
def test_each_independent_play_source_preserves_original_prompt_alternatives(
    explanation: str,
) -> None:
    """Keep all original permission families before and after real R2.

    Args:
        explanation: Independent literal, weak useful touch or older named Play.
    """
    # The owner still has both original focus alternatives. A separately allowed
    # R2 play cannot choose which optional Prompt explanation requested it.
    game = original_response_boundary(explanation)
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    assert int(game.state.clues.play_routes.stage_roles[0, 2, 8, 0, 0]) == 2
    assert int(game.state.clues.play_routes.candidate_ids[0, 2, 8, 0, 0, 0]) == 3
    if explanation == "literal":
        assert int(game.state.ready.grounded_masks[0, 0, 0, 2]) == 2
    elif explanation == "good-touch":
        assert int(game.state.ready.good_touch_masks[0, 0, 0, 2]) == 2
        assert int(game.state.clues.play_routes.active_masks[0, 0, 7]) == 0
    else:
        # The older named Play is the independent source. The historical case
        # never requires it to acquire a separate useful-touch certificate.
        assert int(game.state.ready.good_touch_masks[0, 0, 0, 2]) == 0
        assert int(game.state.ready.role_masks[0, 0, 0, 2, 0]) & 2 == 2
        assert int(game.state.ready.ready_masks[0, 0, 0, 2, 0]) & 2 == 2
    older = explanation == "older-play"
    assert game.state.clues.accepted[0, :, 6].tolist() == [older] * 5
    assert game.state.clues.play_routes.alive[0, 2, 6, :2].tolist() == [older] * 2
    if older:
        assert int(game.state.clues.play_routes.stage_roles[0, 0, 6, 0, 0]) == 1
        assert int(game.state.clues.play_routes.candidate_ids[0, 0, 6, 0, 0, 0]) == 3
    preview = game.evaluate((6,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    assert preview.capacity_overflow.tolist() == [[False]]
    assert preview.unresolved.tolist() == [[False]]
    selected = game.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    assert int(game.state.hand_card_ids[0, 2, 2]) == 10


@pytest.mark.jax
@pytest.mark.parametrize("successful", (False, True), ids=("failed", "unrelated"))
def test_an_unrelated_original_play_cannot_demonstrate_the_waiting_prompt(
    successful: bool,
) -> None:
    """Keep the wrong original, both outcomes and exact replacement IDs.

    Args:
        successful: Play another known R2 successfully, or the unrelated R5 badly.
    """
    # Original0 departs, while the actual optional responder remains original3.
    # Public success is insufficient without that original response attribution.
    game = original_response_boundary(
        "literal" if successful else "none", other_red=successful, unrelated=True)
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    assert int(game.state.hand_card_ids[0, 0, 0]) == 0
    assert int(game.state.hand_card_ids[0, 0, 2]) == 3
    next_draw = int(game.authority.num_cards_dealt[0])
    selected = game.advance(4)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 0]) == (1 if successful else 4)
    assert int(game.authority.fireworks[0, 0].sum()) == (2 if successful else 1)
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    assert int(game.state.hand_card_ids[0, 0, 1]) == 3
    assert int(game.state.hand_card_ids[0, 0, 3]) == next_draw
    assert next_draw not in (0, 3)
    original = game.state.clues.play_routes
    assert int(original.candidate_ids[0, 2, 8, 0, 0, 0]) == 3
    assert not bool(original.done[0, 2, 8, 0, 0]) or successful


@pytest.mark.jax
def test_independent_weak_touch_does_not_choose_the_genuinely_earned_finesse():
    """Keep the actual R3/W3 meanings after independently useful R2 plays."""
    # The original Finesse is earned by real seed1 clues. Only the independent
    # weak note and literal Rank2 are declared, exactly as in the source fixture.
    runtime = _genuine_finesse_with_independent_weak_touch()
    assert assertion_support.card_location(runtime.state, 10) == (2, 2)
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    assert int(runtime.state.ready.good_touch_masks[0, 0, 0, 3]) == 2
    group = int(runtime.state.clues.count[0]) - 1
    assert int(runtime.state.clues.play_routes.active_masks[0, 0, group]) == 0
    assert int(runtime.state.clues.touch_strength[0, 0, group, 0]) == 1
    assert runtime.advance(7) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, 3]) == 1
    assert int(runtime.authority.fireworks[0].sum()) == 2
    assert assertion_support.card_location(runtime.state, 10) == (2, 2)
    assert int(runtime.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES


@pytest.mark.jax
@pytest.mark.parametrize("completed_white", (False, True), ids=("direct", "completed"))
@pytest.mark.parametrize("observer", (0, 3), ids=("supplier", "outside"))
def test_ready_white_sibling_does_not_impose_its_local_red_finesse(
        completed_white, observer):
    """Keep all four observer and completed-White counterexamples.

    Args:
        completed_white: Retain the actual completed W2 stage or a direct W3.
        observer: Original supplier or outside observer modeling that supplier.
    """
    # These are the source's explicit original-group premises on real stacks.
    # W3 needs no R2 response, while Cathy still considers both hidden threes.
    game = _independent_finesse_boundary(completed_white=completed_white)
    assert assertion_support.card_location(game.state, 3) == (0, 2)
    assert int(game.state.ready.role_masks[0, observer, 0, 2, 2]) == 0
    assert int(game.state.ready.ready_masks[0, observer, 0, 2, 2]) == 0
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]
    if completed_white:
        assert bool(game.state.clues.play_routes.done[0, observer, 8, 1, 0])
        assert int(game.state.clues.play_routes.fulfilled_by[0, observer, 8, 1, 0]) == 24

    # The same optional-branch law also needs the real actor's clue
    # veto: retaining Cathy's two meanings cannot force Alice's unseen R2.
    # The actual legal Yellow-to-Bob request touches his original Y3.
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    verdict, diagnostic = clue_rule_test_support.inspect_clue(game, 9)
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False]
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize("older_role", (1, 2, 3), ids=("play", "prompt", "finesse"))
def test_each_older_response_kind_preserves_the_newer_finesse_alternatives(older_role):
    """Keep all three independent original response kinds after R2.

    Args:
        older_role: Original older Play1, Prompt2 or Finesse3 on the same R2.
    """
    # Both original clues remain present. The older response's real permission,
    # rather than the newer tentative Finesse alone, independently allows R2.
    game = _independent_finesse_boundary(older_role)
    assert int(game.state.clues.play_routes.stage_roles[0, 0, 6, 0, 0]) == older_role
    assert int(game.state.clues.play_routes.stage_roles[0, 0, 8, 0, 0]) == 3
    assert int(game.state.ready.ready_masks[0, 0, 0, 2, older_role - 1]) & 2 == 2
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    preview = game.evaluate((6,))
    assert preview.follows.tolist() == [[True]]
    selected = game.advance(6)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2
    assert assertion_support.card_location(game.state, 10) == (2, 2)
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES


@pytest.mark.jax
@pytest.mark.parametrize(("older_slot", "expected_three"),
                         ((0, 1 << 17), (3, RED_WHITE_THREES)),
                         ids=("lower-cannot-defer", "higher-can-defer"))
def test_only_the_higher_original_green_duty_defers_the_tentative_red_response(
        older_slot, expected_three):
    """Keep the two distinct outcomes under the actual response order.

    Args:
        older_slot: Original0 or3 containing the independent G3 Finesse.
        expected_three: Original W3-only or R3/W3 result after that real G3 play.
    """
    # Real setup compacts original3 from slot3 to2. The Green/Red priority order
    # is unchanged, and neither current position is guessed from its identity.
    game = _independent_finesse_boundary(3, prioritized_slot=older_slot)
    _, green_slot = assertion_support.card_location(game.state, older_slot)
    _, red_slot = assertion_support.card_location(game.state, 3 - older_slot)
    assert (green_slot > red_slot) is (older_slot == 3)
    assert int(game.state.ready.ready_masks[0, 0, 0, green_slot, 2]) == 1 << 12
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    selected = game.advance(4 + green_slot)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, older_slot]) == 12
    assert int(game.authority.fireworks[0, 2].sum()) == 3
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == expected_three


@pytest.mark.jax
def test_independent_prompt_skips_its_incompatible_first_original_candidate():
    """Keep the original Y2/R2 order and the newer R3/W3 alternatives."""
    # The old synthetic Yellow0 fixture skipped an unsafe Y2. Native ordered
    # Prompts retain their safety rule: an actual Y1 now makes Y2 safe while
    # preserving every first-supported-candidate and independent-response check.
    game = _independent_finesse_boundary(2, prompt_pair=True, yellow_one_played=True)
    assert int(game.state.revealed_identities[0, 25]) == 5
    assert int(game.authority.fireworks[0, 1].sum()) == 1
    assert assertion_support.card_location(game.state, 1) == (0, 1)
    assert assertion_support.card_location(game.state, 3) == (0, 2)
    assert int(game.state.literal_masks[0, 1]) == 1 << 6
    assert game.state.clues.play_routes.candidate_ids[0, 2, 6, 0, 0].tolist() == [
        1, 3, -1, -1, -1]
    assert bool(_older_red_prompt_is_possible(game.state, game.authority))
    assert int(game.state.ready.ready_masks[0, 0, 0, 1, 1]) == 0
    assert int(game.state.ready.ready_masks[0, 0, 0, 2, 1]) == 2
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES
    selected = game.advance(6)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == RED_WHITE_THREES


@pytest.mark.jax
def test_unsafe_yellow_prefix_cannot_manufacture_an_independent_red_prompt():
    """Keep the ordered-Prompt rejection in the original Yellow0 setup."""
    # The archived source expected to skip this live but unplayable Y2. That
    # expectation is superseded by the existing safe-prefix contract; every
    # potentially attempted original must still be safe before the requested R2.
    game = _independent_finesse_boundary(2, prompt_pair=True)
    assert int(game.authority.fireworks[0, 1].sum()) == 0
    assert int(game.state.literal_masks[0, 1]) == 1 << 6
    assert game.state.clues.play_routes.candidate_ids[0, 0, 6, 0, 0].tolist() == [
        1, 3, -1, -1, -1]
    assert not bool(_older_red_prompt_is_possible(game.state, game.authority))
    assert int(game.state.ready.ready_masks[0, 0, 0, 1, 1]) == 0
    assert int(game.state.ready.ready_masks[0, 0, 0, 2, 1]) == 0


@pytest.mark.jax
def test_answering_independent_white_finesse_passes_the_original_red_window():
    """Keep the White response and later Donald-only Red action matrix."""
    # Original Bob6 is the separate W1 duty. His unchanged original7R1 is still
    # only a tentative earlier candidate in the accepted Red connection window.
    game = _conditional_red_with_independent_white()
    assert assertion_support.card_location(game.state, 6) == (1, 2)
    assert assertion_support.card_location(game.state, 7) == (1, 3)
    assert int(game.state.ready.ready_masks[0, 1, 1, 2, 2]) == 1 << 15
    bob = game.evaluate((6, 7))
    assert bob.follows.tolist() == [[True, False]]
    assert bob.violations.tolist() == [[False, True]]
    diagnostic = _response_diagnostics(game, (6, 7), bob)
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [[False, False]]
    answered = game.advance(6)
    assert answered.follows.tolist() == [True]
    assert answered.capacity_overflow.tolist() == answered.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 6]) == 15
    assert assertion_support.card_location(game.state, 7) == (1, 2)
    # Cathy answers the supplied White connection with her original W2. This
    # permitted play supplies the trusted pass that advances the Red window.
    waited = game.advance(6)
    assert waited.follows.tolist() == [True]
    assert waited.capacity_overflow.tolist() == waited.unresolved.tolist() == [False]

    # Cathy's actual play passes the next Red opportunity. Donald's same
    # original15 is now the only following card action, never Bob's new draw20.
    assert int(game.authority.cur_player_idx[0].argmax()) == 3
    assert int(game.state.hand_card_ids[0, 1, 3]) == 20
    assert int(game.state.ready.ready_masks[0, 3, 3, 3, 2]) == 1
    actions = tuple(range(8))
    donald = game.evaluate(actions)
    assert donald.follows.tolist() == [[False] * 7 + [True]]
    assert donald.violations.tolist() == [[True] * 7 + [False]]
    assert donald.capacity_overflow.tolist() == donald.unresolved.tolist() == [[False] * 8]
    diagnostic = _response_diagnostics(game, actions, donald)
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [
        [False] * 8]
