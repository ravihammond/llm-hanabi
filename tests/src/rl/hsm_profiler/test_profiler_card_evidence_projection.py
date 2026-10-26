"""Preserve supplied card evidence without manufacturing semantic permissions."""

import numpy as np
import pytest

from rl.conventions.h_group import game_topology, hsm_types
from rl.hsm_profiler import snapshot
from tests.src.rl.conventions.h_group import record_support, scenario_support
from tests.src.rl.hsm_profiler import profiler_projection_test_support


def _declared_card_evidence(topology, complete):
    """Supply the original distinct category, observation and paired inputs.

    Args:
        topology: Genuine current geometry whose stable references are resolved.
        complete: Whether the original displayed Finesse/condition is certified.

    Returns:
        Current typed profile containing explicitly supplied consumer premises.
    """
    # Original0 can have a real Play reason and an independently observed R1
    # without having an unconditional Finesse duty or duplicate identity.
    profile = profiler_projection_test_support.projection_profile(topology)
    evidence = profile.evidence
    kinds = hsm_types.CardNoteKind
    evidence.card_note_masks[0, 0, 0, kinds.GROUNDED] = 1
    evidence.card_note_masks[0, 0, 0, kinds.GOOD_TOUCH] = 1
    evidence.card_note_masks[0, 0, 0, kinds.PLAY] = 1
    evidence.observed_finesse_masks[0, 0, 0] = 1
    evidence.note_identities[0, 0, 0] = 1
    evidence.known_playable[0, topology.hand_size] = True
    evidence.completeness.boundary.card_notes[0, 0, 0, kinds.FINESSE] = complete
    evidence.completeness.boundary.conditions[0, 0, 0] = complete

    # The original responder and earlier blocker remain one correlated pair.
    # Their stable references are supplied; the real host adapter locates them.
    pair = evidence.conditional_finesses
    pair.card_ids[0, 0, 0, 0, 1] = 0
    pair.blocker_card_ids[0, 0, 0, 0, 1] = 1
    pair.identity_masks[0, 0, 0, 0, 1] = 1
    return profile


@pytest.mark.jax
@pytest.mark.parametrize("complete", (False, True), ids=("incomplete-pair", "complete-pair"))
def test_snapshot_keeps_distinct_card_categories_and_original_pair_completion(complete):
    """Retain inspection-boundary65's current canonical consumer controls.

    Args:
        complete: Independently supplied completion of the original response pair.
    """
    # This projects declared results, not numerical inference. The same original
    # card IDs occur in a valid physical deal and the immutable current registry.
    topology = game_topology.Topology.standard(3)
    authority = scenario_support.arranged_authority(3, {
        0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21),
        2: (2, 7, 12, 17, 22),
    })
    state = record_support.prepared_state(3)
    profile = _declared_card_evidence(topology, complete)
    environment = scenario_support.environment(3)
    legal = np.asarray(environment.get_legal_moves(authority)["agent_0"], bool)
    projected = snapshot.project_snapshot(authority, state, profile, legal, 0)
    card = projected["hands"][0]["cards"][0]
    assert card["card_id"] == 0
    assert card["grounded"] == ["R1"]
    assert card["meanings"]["good_touch"] == card["meanings"]["play"] == ["R1"]
    assert card["meanings"]["finesse"] == card["meanings"]["duplicated"] == []
    assert card["observed_finesse"] == ["R1"]
    assert card["note_identities"] == ["R1"]
    assert card["conditions"] == [{
        "meaning": "finesse", "identities": ["R1"], "condition": {
            "kind": "non_response", "card_id": 1, "seat": 0, "hand_slot": 1,
        },
    }]
    unresolved = card.get("unresolved_evidence", ())
    assert ("meanings.finesse" in unresolved) is not complete
    assert ("conditions" in unresolved) is not complete
    assert "meanings.play" not in unresolved
    assert projected["required_finesse_cards"] == []
    assert projected["prioritized_finesse_card_id"] is None
    assert not any(other["meanings"]["five_save"]
                   for hand in projected["hands"] for other in hand["cards"])
    assert projected["actions"][topology.hand_size]["known_playable"] is True
