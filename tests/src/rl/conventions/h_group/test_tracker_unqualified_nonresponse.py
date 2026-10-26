"""Keep possible receiver routes through passes that establish no response."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import lifecycle, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    retained_clue_test_support,
    scenario_support,
)


def _waiting_receiver_route(conditional, evidence_allowed):
    """Prepare a direct R1 reading beside an original R2 response window.

    Args:
        conditional: Let the original window pass to its next candidate.
        evidence_allowed: Permit this route to interpret a missing response.

    Returns:
        A genuine physical boundary with declared original component records.
    """
    # Alice holds two possible original R1 responders. Bob's actual R1 admits
    # a direct reading, so Alice has no established Finesse when considering a
    # prospective clue. The separate R2 reading is a supplied record premise.
    game = scenario_support.Scenario(3, {
        0: (0, 0, 7, 12, 17),
        1: (0, 6, 11, 16, 21),
        2: (1, 8, 13, 18, 23),
    })
    empty = records.empty_play_routes((1, 3))
    routes = records.make_play_routes(
        empty.identities.at[..., :2].set(jnp.asarray((0, 1), jnp.int8)),
        empty.alive.at[..., :2].set(True),
        empty.stage_identity_masks.at[..., 1, 0].set(1),
        empty.stage_roles.at[..., 1, 0].set(3),
        empty.candidate_ids.at[..., 1, 0, :2].set(jnp.asarray((0, 1), jnp.int8)),
        empty.conditional.at[..., 1, 0].set(conditional),
        evidence_allowed=empty.evidence_allowed.at[..., 0].set(True)
            .at[..., 1].set(evidence_allowed))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 3)), 5, 2, 1)
    retained_clue_test_support.refresh(game)
    return game, group


@pytest.mark.jax
@pytest.mark.parametrize(
    "conditional, evidence_allowed, expected_alive, expected_cursor",
    ((False, False, True, 0), (False, True, False, 0),
     (True, False, True, 0), (True, True, True, 1)),
    ids=("unqualified-finesse", "qualified-finesse",
         "unqualified-window", "qualified-window"))
def test_prospective_pass_requires_evidence_for_semantic_nonresponse(
        conditional, evidence_allowed, expected_alive, expected_cursor):
    """Keep hypotheses while applying the ordinary qualified refusal controls.

    Args:
        conditional: Read the same originals as a conditional response window.
        evidence_allowed: Allow the original route to produce response evidence.
        expected_alive: Independently specified route survival after the pass.
        expected_cursor: Independently specified next original candidate index.
    """
    game, group = _waiting_receiver_route(conditional, evidence_allowed)
    before = game.state
    original = before.clues.play_routes
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert original.candidate_ids[0, 0, group, 1, 0].tolist() == [0, 1, -1, -1, -1]
    assert not bool(before.ready.simplified[0, 0, 0])
    assert int(before.ready.ready_masks[0, 0, 0, :, 2].sum()) == 0

    # The production prospective-clue path assumes a compliant pass. Its
    # refusal deductions still require evidence eligibility on the old route.
    after = lifecycle.pass_clue_response(
        before, game.authority, jnp.asarray([True]), Topology.standard(3))
    routes = after.clues.play_routes
    assert bool(routes.alive[0, 0, group, 1]) is expected_alive
    assert int(routes.cursor[0, 0, group, 1, 0]) == expected_cursor
    assert bool(routes.alive[0, 0, group, 0])

    # A hypothetical pass reveals no card and cannot qualify its own premise.
    # Original geometry and public knowledge remain unchanged in every scope.
    for field in ("evidence_allowed", "candidate_ids", "record_ids",
                  "stage_identity_masks", "stage_roles", "conditional", "done"):
        np.testing.assert_array_equal(getattr(routes, field), getattr(original, field))
    for field in ("hand_card_ids", "literal_masks", "revealed_identities"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))
