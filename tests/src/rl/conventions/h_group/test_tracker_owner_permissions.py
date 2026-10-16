"""Distinguish a possible named response from an original compulsory duty."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import HSM, action_diagnostics, card_rules
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from rl.hsm_profiler import boundary_inspection, snapshot as snapshot_lib
from tests.src.rl.conventions.h_group import record_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for, reorder_boundary_cards,
)


_evaluate = jax.jit(HSM(Topology.standard(2)).evaluate_actions)


def _check_possible_reply(evidence):
    """Verify the producer's compatible lane before testing compulsory duty.

    Args:
        evidence: Domains and response derived from the original local group.
    """
    # A stored candidate alone is not a possible response. The actual local
    # producer must support R1 at the source and R2 at the original focus.
    assert evidence.play_possible is True
    assert evidence.play_domains.tolist() == [1, 2]
    assert evidence.play_reply == 1


def _check_public_response(state, required):
    """Judge both safe identities using the group's derived compulsory duty.

    Args:
        state: Actual current records and projected local component facts.
        required: Independently expected priority for the original R1 responder.
    """
    # Both physical identities are playable. Their difference comes solely
    # from the original duty, not from reading either concealed physical card.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 1), 1: (2, 6, 11, 16, 20)})
    assert int(state.ready.support_masks[0, 0, 0, 0]) == 1
    assert int(state.ready.role_masks[0, 0, 0, 0, 2]) == int(required)
    assert int(state.ready.ready_masks[0, 0, 0, 0, 2]) == int(required)
    actions = jnp.asarray([[5, 6]], jnp.int32)
    legal = jnp.ones((1, 2), jnp.bool_)
    verdict = _evaluate(state, scenario.authority, actions, legal)
    facts = card_rules.prepare_plays(
        state, scenario.authority, actions, legal, Topology.standard(2))
    diagnostic = action_diagnostics.play(facts, verdict, 5)
    assert verdict.follows.tolist() == [[True, not required]]
    assert verdict.violations.tolist() == [[False, required]]
    assert verdict.capacity_overflow.tolist() == [[False, False]]
    assert verdict.unresolved.tolist() == [[False, False]]
    assert diagnostic.rule_follows[..., RuleKind.FINESSE_RESPONSE].tolist() == [[required, False]]
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [[False, required]]


@pytest.mark.jax
def test_known_original_finesse_is_required_without_a_save_alternative():
    """Require the original R1 response before an unrelated safe Y1 play."""
    # [mandatory-finesse].
    # No same-clue Save can avoid this declared original R1 prescription.
    state, evidence = record_support.response_group_state(
        keep_save=False, conditional=False)
    _check_possible_reply(evidence)
    assert evidence.displayed_finesse == 1
    _check_public_response(state, required=True)


@pytest.mark.jax
def test_same_clue_save_keeps_the_known_finesse_optional():
    """Display the possible R1 response without making it compulsory."""
    # [save-alternative].
    # The same focus can be saved instead, so the displayed local Finesse
    # witness must not prevent playing an independently safe unrelated card.
    state, evidence = record_support.response_group_state(
        keep_save=True, conditional=False)
    _check_possible_reply(evidence)
    assert evidence.displayed_finesse == 1
    assert int(state.ready.role_masks[0, 0, 0, 4, 4]) == 2
    _check_public_response(state, required=False)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("keep_save", "required"), ((False, True), (True, False)),
    ids=("sole-certain-deferred", "optional-deferred"))
def test_sole_certain_deferred_response_requires_every_original_meaning(
        keep_save, required):
    """Promote the sole known original candidate only when the group requires it.

    Args:
        keep_save: Original compatible Save that avoids the deferred response.
        required: Independently expected compulsory duty in that control.
    """

    # The original conditional response remains explicitly possible in both
    # controls. A Save sibling is independently sufficient to remove its duty.
    state, evidence = record_support.response_group_state(
        keep_save=keep_save, conditional=True)
    _check_possible_reply(evidence)
    routes = state.clues.play_routes
    assert bool(routes.alive[0, 0, 0, 0])
    assert bool(routes.conditional[0, 0, 0, 0, 0])
    assert int(routes.stage_identity_masks[0, 0, 0, 0, 0]) == 1
    assert int(routes.stage_roles[0, 0, 0, 0, 0]) == 3
    assert routes.candidate_ids[0, 0, 0, 0, 0].tolist() == [0, -1, -1, -1, -1]

    # Current display needs its own certificate. Optional deferred records do
    # not acquire that certificate merely from this component's possible lane.
    assert evidence.displayed_finesse == int(required)
    assert int(state.ready.role_masks[0, 0, 0, 4, 4]) == (2 if keep_save else 0)
    _check_public_response(state, required=required)


def _profile_response_inputs(state, authority):
    """Inspect the declared current response contract through its actual consumer.

    Args:
        state: Typed current component facts and any original local records.
        authority: Matching real normalized dealt authority with one batch lane.

    Returns:
        Actual canonical profiler result and the snapshot from that same result.
    """
    # The component supplies its duties explicitly. Canonical inspection must
    # preserve their meaning without pretending a clue history generated them.
    raw = jax.tree.map(lambda value: value[0], authority)
    environment = scenario_support.environment(2)
    _, _, legal = boundary_inspection.acting_legal(environment, raw)
    profile = catalogue_for(2)(state, authority, legal[None])
    projected = snapshot_lib.project_snapshot(raw, state, profile, legal, 0)
    return profile, projected


@pytest.mark.jax
def test_both_original_finesse_references_keep_current_slot_priority():
    """Keep semantic27's two original duties after a coherent slot permutation."""
    # B1 original4 and W1 original3 are independent declared duties. Moving B1
    # to slot3 leaves W1 in slot4, which must win regardless of stable-ID order.
    state, authority = record_support.required_response_boundary(white_kind=2)
    authority, state = reorder_boundary_cards(authority, state, 0, (0, 1, 2, 4, 3))
    profile, projected = _profile_response_inputs(state, authority)
    assert profile.result.follows[0, 8:10].tolist() == [False, True]
    assert profile.result.violations[0, 8:10].tolist() == [True, False]
    assert not bool(jnp.any(profile.result.unresolved))
    assert not bool(jnp.any(profile.result.capacity_overflow))
    assert profile.evidence.required_finesse_card_ids.tolist() == [[-1, -1, -1, 4, 3]]
    assert profile.evidence.prioritized_finesse_card_id.tolist() == [3]
    assert projected["required_finesse_cards"] == [
        {"card_id": 4, "seat": 0, "hand_slot": 3},
        {"card_id": 3, "seat": 0, "hand_slot": 4},
    ]
    assert projected["prioritized_finesse_card_id"] == 3


@pytest.mark.jax
def test_literal_red_one_reason_survives_the_original_blue_finesse_veto():
    """Keep semantic64's literal R1 reason separate from Good Touch and priority."""
    # Literal certainty is this component's declared premise, matching the real
    # original R1 face. It is independent of the required B1 response at slot4.
    state, authority = record_support.required_response_boundary()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25, dtype=jnp.float32)),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 0].set(1),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )
    state = state.replace(
        literal_masks=state.literal_masks.at[0, 0].set(jnp.uint32(1)),
        literal_positive=state.literal_positive.at[0, 0].set(True),
        ready=state.ready.replace(
            support_masks=state.ready.support_masks.at[0, 0, 0, 0].set(jnp.uint32(1)),
            grounded_masks=state.ready.grounded_masks.at[0, 0, 0, 0].set(jnp.uint32(1))),
    )
    profile, projected = _profile_response_inputs(state, authority)
    assert profile.result.follows[0, jnp.asarray((5, 9))].tolist() == [False, True]
    assert profile.result.violations[0, jnp.asarray((5, 9))].tolist() == [True, False]
    assert bool(profile.evidence.known_playable[0, 5])
    assert not bool(profile.evidence.good_touch_playable[0, 5])
    assert projected["actions"][5]["known_playable"] is True
    assert projected["actions"][5]["good_touch_playable"] is False
    assert projected["required_finesse_cards"] == [{"card_id": 4, "seat": 0, "hand_slot": 4}]
    assert projected["prioritized_finesse_card_id"] == 4
    assert not bool(jnp.any(profile.result.unresolved))
    assert not bool(jnp.any(profile.result.capacity_overflow))


@pytest.mark.jax
def test_same_clue_save_prevents_a_canonical_required_finesse_reference():
    """Keep semantic89's optional original response out of compulsory priority."""
    # The native group reducer already proved the R1 response possible and the
    # same-focus R2 Save compatible. A displayed possibility is no global duty.
    state, evidence = record_support.response_group_state(
        keep_save=True, conditional=False)
    _check_possible_reply(evidence)
    assert evidence.displayed_finesse == 1
    _, authority = record_support.required_response_boundary()
    profile, projected = _profile_response_inputs(state, authority)
    assert profile.evidence.required_finesse_card_ids.tolist() == [[-1] * 5]
    assert profile.evidence.prioritized_finesse_card_id.tolist() == [-1]
    assert projected["required_finesse_cards"] == []
    assert projected["prioritized_finesse_card_id"] is None
    assert not bool(jnp.any(profile.result.unresolved))
    assert not bool(jnp.any(profile.result.capacity_overflow))
