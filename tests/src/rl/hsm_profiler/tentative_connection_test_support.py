# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Explain Bob's seed-one alternatives through complete observer-safe routes."""

import jax
import numpy as np

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _connection_references(state, row):
    """Describe a connection by meanings and stable cards, independent of storage.

    Args:
        state: Host convention state retaining the original connection records.
        row: Storage position used only to read one retained record.

    Returns:
        Focus meaning, final role, cursor, and ordered prerequisite references.
    """
    # Preserve the whole chain, including stages that are still waiting.
    stages = []
    for stage in range(int(state.route_prerequisite_count[0, row])):
        count = int(state.route_candidate_counts[0, row, stage])
        first = int(state.route_candidate_indices[0, row, stage])
        cards = state.route_candidate_card_ids[0, row, stage, first:count]
        stages.append((
            int(state.route_prerequisite_identity_masks[0, row, stage]),
            int(state.route_prerequisite_kinds[0, row, stage]),
            int(state.route_prerequisite_owners[0, row, stage]),
            tuple(int(card) for card in cards),
        ))
    return (
        int(state.route_identity_mask[0, row]),
        int(state.route_final_kind[0, row]),
        int(state.route_cursor[0, row]),
        tuple(stages),
    )


def _expected_connections(state, observer):
    """Give the independently worked red and yellow chains for one observer.

    Args:
        state: Host hand registry at either reported boundary.
        observer: Alice's or Emily's absolute seat.

    Returns:
        Complete expected connections represented with stable supplier cards.
    """
    # R1 is already public, leaving Alice's candidate R2 before Bob's R3.
    alice_card = int(state.hand_card_ids[0, 0, 3])
    red_two = (1 << 1, hsm_types.RouteKind.FINESSE, 0, (alice_card,))
    expected = {(1 << 2, hsm_types.RouteKind.PLAY, 0, (red_two,))}

    # Alice also allows Bob's established Y1, then her still-hidden Y2.
    # Emily sees Alice's R2, which cannot supply that second yellow step.
    if observer == 0:
        bob_one = int(state.hand_card_ids[0, 1, 1])
        yellow_one = (1 << 5, hsm_types.RouteKind.PLAY, 1, (bob_one,))
        yellow_two = (1 << 6, hsm_types.RouteKind.FINESSE, 0, (alice_card,))
        expected.add((
            1 << 7, hsm_types.RouteKind.PLAY, 0, (yellow_one, yellow_two),
        ))
    return expected


def _assert_supplier_knowledge(state, views, variant, observer):
    """Check every red and yellow supplier in Bob's actual joint knowledge frame.

    Args:
        state: Host hand registry at the inspected boundary.
        views: Host production projections retaining all modeled owners.
        variant: An active interpretation belonging to the specified observer.
        observer: Alice's or Emily's absolute seat.
    """
    # The frame hides the outer hand first and Bob's hand second. Bob's Y1
    # is established independently of which higher focus identity he considers.
    owners = views.grounding.owners
    assert bool(owners.feasible[0, variant, 1])
    domains = owners.domains[0, variant, 1]
    assert int(domains[5]) == 1 << 5
    expected_focus = (1 << 2) | (1 << 12)
    if observer == 0:
        expected_focus |= 1 << 7
    assert int(domains[7]) == expected_focus

    # Alice cannot inspect her actual candidate while modeling Bob: either
    # R2 or Y2 supports a complete corresponding connection in her hidden hand.
    alice_card = int(state.hand_card_ids[0, 0, 3])
    if observer == 0:
        assert int(domains[3]) & (1 << 1)
        assert int(domains[3]) & (1 << 6)
        assert int(domains[3]) != 1 << 1
    else:
        # Alice's card is outside Emily-and-Bob's two hidden hands, so the
        # production visibility projection supplies R2 and rules out Y2.
        visible = int(views.observer_identity_masks[0, variant, alice_card])
        assert visible == 1 << 1
        assert not visible & (1 << 6)


def _assert_observer_connections(state, views, observer):
    """Match retained Bob alternatives to their complete supported prerequisites.

    Args:
        state: Host convention state at either reported boundary.
        views: Host production projections for every observer.
        observer: Alice's or Emily's absolute seat.
    """
    # Select the observer semantically; no storage position names a perspective.
    active = views.variant_active[0] & (views.outer_observer[0] == observer)
    assert bool(np.any(active))
    bob_focus = int(state.hand_card_ids[0, 1, 3])
    alternatives = (1 << 2) | (1 << 7)
    expected = _expected_connections(state, observer)
    found = set()
    for variant in np.flatnonzero(active):
        members = (state.route_variant_bits[0] & (1 << int(variant))) != 0
        selected = members & (state.route_focus_card_id[0] == bob_focus)
        selected &= (state.route_identity_mask[0] & alternatives) != 0
        connections = {
            _connection_references(state, int(row))
            for row in np.flatnonzero(selected)
        }
        assert connections <= expected
        found.update(connections)
        _assert_supplier_knowledge(state, views, int(variant), observer)
    assert found == expected


def assert_bob_connections(runtime, views, before):
    """Verify Bob's complete observer-specific connections around Emily's G1.

    Args:
        runtime: Seed-one production runtime at the exact requested boundary.
        views: All-observer projection without changing the actual acting seat.
        before: Whether Emily has yet to play her original G1.
    """
    # Both boundaries already contain R1 and still lack Y1 and Y2. Emily's
    # G1 changes green readiness without completing either red or yellow route.
    state, host_views = jax.device_get((runtime.state, views))
    live = np.flatnonzero(host_views.variant_active[0])
    assert live.size
    assert tuple(host_views.public_fireworks[0, live[0]]) == (
        1, 0, 0 if before else 1, 2, 1,
    )

    # Production focus notes confirm that complete matching retained these
    # alternatives; the route assertions below explain their full prerequisites.
    for observer in (0, 4):
        notes, ready = semantic_test_fixtures.observer_card_notes(views, observer)
        expected = (1 << 2) | (1 << 12)
        if observer == 0:
            expected |= 1 << 7
        for kind in (hsm_types.CardNoteKind.GOOD_TOUCH, hsm_types.CardNoteKind.PLAY):
            assert int(notes[1, 3, kind]) == expected
        assert int(ready[1, 3, 0]) == 0
        assert int(notes[1, 1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 5
        _assert_observer_connections(state, host_views, observer)
    assert not bool(np.any(host_views.capacity_overflow))
