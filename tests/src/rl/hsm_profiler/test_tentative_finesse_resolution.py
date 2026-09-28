# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Resolve a recipient's competing clues from the connecting player's response."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import pytest

from hanabi_live import profiler_notes
from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from rl.hsm_profiler import snapshot_display
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.finesse_boundary_test_support import (
    _reorder_current_hand,
)
from tests.src.rl.hsm_profiler import profiler_test_support
from tests.src.rl.hsm_profiler import tentative_connection_test_support


@pytest.fixture(scope="module")
def compiled_runtime() -> BoundaryRuntime:
    """Reuse the production executables across independent seeded examples.

    Returns:
        A five-player runtime whose compiled operations survive seed resets.
    """
    # Only compiled operations are shared; each test resets its actual game.
    config = dataclasses.replace(profiler_test_support.boundary_config(), seed=1)
    return BoundaryRuntime(config, measure=False)


@pytest.fixture
def runtime(compiled_runtime: BoundaryRuntime) -> BoundaryRuntime:
    """Start each example from the same independent seed-one deal.

    Args:
        compiled_runtime: Module runtime retaining the production executables.

    Returns:
        The reset runtime with no played actions or retained game meanings.
    """
    # Reset all authority and convention state while retaining compiled operations.
    compiled_runtime.reset(1)
    return compiled_runtime


@pytest.mark.jax
def test_donald_observes_emilys_finesse_without_resolving_her_knowledge(
    runtime: BoundaryRuntime,
) -> None:
    """Report Donald's connection separately from Emily's conditional knowledge.

    Args:
        runtime: Fresh seed-one game using shared compiled operations.
    """
    # Cathy's white clue identifies a connection Donald can see in Emily's hand.
    for action in (28, 4, 21):
        runtime.advance(action)
    report = runtime.inspect()
    emily = report.snapshot["hands"][4]["cards"][3]
    donald = report.snapshot["hands"][3]["cards"][3]

    # Capture and inspection must retain the same certified observer evidence.
    assert runtime.snapshot() == report.snapshot
    assert emily["observed_finesse"] == ["W1"]

    # His observation must not settle what Emily knows about his unseen card.
    assert emily["meanings"]["finesse"] == []
    assert emily["ready"]["finesse"] == []
    assert emily["conditions"] == [{
        "meaning": "finesse", "identities": ["W1"],
        "condition": {
            "kind": "non_response", "card_id": donald["card_id"],
            "seat": 3, "hand_slot": 3,
        },
    }]
    assert report.snapshot["required_finesse_cards"] == []
    # Rebuild both presentations from decoded JSON, without supplemental evidence.
    document = json.loads(json.dumps(report_lib.structured_boundary(report)))
    decoded = document["result"]["snapshot"]
    assert "observed_finesses" not in document["result"]
    rendered = dataclasses.replace(
        report, snapshot=decoded, beliefs=snapshot_display.belief_rows(decoded)
    )
    output = report_text.render_boundary(rendered)
    assert "Finesse (Donald’s observation): W1" in output
    assert "Conditional Finesse: W1 if Donald does not play card 3" in output
    assert profiler_notes.format_card_note(decoded["hands"][4]["cards"][3]) == "[f][p1]"


@pytest.mark.jax
def test_observation_projection_follows_the_original_card(runtime):
    """Keep canonical evidence on the original card after its slot changes.

    Args:
        runtime: Reset seed-one runtime using the production snapshot projection.
    """
    # Establish the reported connection before rearranging its current hand.
    for action in (28, 4, 21):
        runtime.advance(action)
    original = runtime.snapshot()["hands"][4]["cards"][3]["card_id"]
    authority, runtime.state = _reorder_current_hand(
        boundary_inspection.batch(runtime.authority), runtime.state,
        4, (0, 1, 3, 2),
    )
    runtime.authority = jax.tree.map(lambda value: value[0], authority)

    # Projection resolves the retained route against the current stable IDs.
    hand = runtime.snapshot()["hands"][4]["cards"]
    assert hand[2]["card_id"] == original
    assert hand[2]["observed_finesse"] == ["W1"]
    assert "observed_finesse" not in hand[3]


@pytest.mark.jax
def test_played_observation_does_not_transfer_to_the_replacement(runtime):
    """Retire a played card's observation without marking its replacement draw.

    Args:
        runtime: Reset seed-one runtime following the real selected-action path.
    """
    # Donald's clue leaves Emily to supply the already observed white one.
    for action in (28, 4, 21, 45):
        runtime.advance(action)
    supplier = runtime.snapshot()["hands"][4]["cards"][3]
    assert runtime.advance(7) == {"follows": True, "violations": False}
    after = runtime.snapshot()

    # The original card leaves the hands, and a new draw receives its own facts.
    assert all(
        card["card_id"] != supplier["card_id"]
        for hand in after["hands"] for card in hand["cards"]
    )
    replacement = after["hands"][4]["cards"][3]
    assert "W1" not in replacement.get("observed_finesse", [])


@pytest.mark.jax
def test_predecessor_play_preserves_emilys_finesse(
    runtime: BoundaryRuntime,
) -> None:
    """Keep Emily's original G2 while she plays its prerequisite.

    Args:
        runtime: Fresh seed-one game using shared compiled operations.
    """
    # Donald's clue reaches Emily before her already-clued G1 has been played.
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40):
        runtime.advance(action)
    before_report = runtime.inspect()
    before = before_report.snapshot
    original = before["hands"][4]["cards"][3]
    assert original["meanings"]["finesse"] == ["G2"]
    assert original["ready"]["finesse"] == []
    assert "\n  Finesse: G2\n" in report_text.render_boundary(before_report)
    assert profiler_notes.format_card_note(original) == "[f][g2]"

    # Playing G1 moves the same G2 left without declining its blocked response.
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert int(runtime.state.hand_card_ids[0, 4, 2]) == original["card_id"]
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )
    meanings, ready = semantic_test_fixtures.observer_card_notes(views, 4)
    assert int(meanings[4, 2, hsm_types.CardNoteKind.FINESSE]) == 1 << 11
    assert int(ready[4, 2, 2]) == 1 << 11

    # Alice still has no established fallback duty on her actual next turn.
    after = runtime.inspect().snapshot
    assert after["observer_seat"] == 0
    # Alice retains the same established supplier after its prerequisite succeeds.
    emily_g2 = after["hands"][4]["cards"][2]
    assert emily_g2["card_id"] == original["card_id"]
    assert emily_g2["meanings"]["finesse"] == ["G2"]
    assert emily_g2["ready"]["finesse"] == ["G2"]
    assert profiler_notes.format_card_note(emily_g2) == "[f][g2]"
    assert after["hands"][0]["cards"][3]["meanings"]["finesse"] == []
    assert after["required_finesse_cards"] == []
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_alices_fallback_resolves_when_emily_supplies_the_prerequisite(
    runtime: BoundaryRuntime,
) -> None:
    """Resolve Alice's conditional G2 when Emily establishes her original supplier.

    Args:
        runtime: Fresh seed-one game using shared compiled operations.
    """
    # Remember the two original cards before G1 changes Emily's hand coordinates.
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40):
        runtime.advance(action)
    candidate = int(runtime.state.hand_card_ids[0, 0, 3])
    blocker = int(runtime.state.hand_card_ids[0, 4, 3])
    for blocker_slot in (3, 2):
        if blocker_slot == 2:
            runtime.advance(6)
        views, _ = semantic_test_fixtures.project_views(
            runtime.state, boundary_inspection.batch(runtime.authority),
            jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
            variant_limit=runtime.state.variant_outer.shape[1],
        )

        # Alice's own variants retain a possibility, never an established duty.
        active = views.variant_active[0] & (views.outer_observer[0] == 0)
        conditions = views.conditional_finesses
        pairs = set(zip(
            conditions.card_ids[0, active, 0].reshape(-1).tolist(),
            conditions.identity_masks[0, active, 0].reshape(-1).tolist(),
            conditions.blocker_card_ids[0, active, 0].reshape(-1).tolist(),
        ))
        expected = {(candidate, 1 << 11, blocker)} if blocker_slot == 3 else set()
        assert {pair for pair in pairs if pair[1] & (1 << 11)} == expected
        notes, ready = semantic_test_fixtures.observer_card_notes(views, 0)
        assert int(notes[0, 3, hsm_types.CardNoteKind.FINESSE]) == 0
        assert int(ready[0, 3, 2]) == 0
        assert int(notes[4, blocker_slot, hsm_types.CardNoteKind.FINESSE]) == (
            0 if blocker_slot == 3 else 1 << 11
        )
        assert int(runtime.state.hand_card_ids[0, 4, blocker_slot]) == blocker
        assert not bool(jnp.any(views.capacity_overflow))

    # The acting-Alice snapshot now relies on Emily without retaining a fallback.
    snapshot = runtime.inspect().snapshot
    assert snapshot["hands"][0]["cards"][3]["conditions"] == []
    assert snapshot["required_finesse_cards"] == []
    assert profiler_notes.format_card_note(snapshot["hands"][0]["cards"][3]) == ""
    assert not next(row for row in snapshot["actions"] if row["action_id"] == 7)[
        "follows"
    ]


@pytest.mark.jax
def test_deferred_finesse_stays_established_for_bob_and_cathy(runtime):
    """Preserve the established green connection through both later perspectives.

    Args:
        runtime: Fresh seed-one game with shared production executables.
    """
    # Emily supplies G1 before Alice gives Donald the same five-save as the report.
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40, 6):
        runtime.advance(action)
    original = runtime.snapshot()["hands"][4]["cards"][2]["card_id"]

    # Bob and then Cathy keep the same G2 supplier and the connected G3 focus.
    for action, observer, bob_slot in ((42, 1, 3), (5, 2, 2)):
        assert runtime.advance(action) == {"follows": True, "violations": False}
        snapshot = runtime.inspect().snapshot
        emily = snapshot["hands"][4]["cards"][2]
        bob = snapshot["hands"][1]["cards"][bob_slot]
        assert snapshot["observer_seat"] == observer
        assert emily["card_id"] == original
        assert emily["meanings"]["finesse"] == ["G2"]
        assert emily["ready"]["finesse"] == ["G2"]
        assert bob["meanings"]["play"] == ["G3"]
        assert bob["meanings"]["good_touch"] == ["G3"]


@pytest.mark.jax
def test_bobs_alternatives_keep_complete_observer_specific_connections(
    runtime: BoundaryRuntime,
) -> None:
    """Explain Bob's red and yellow alternatives without sharing private beliefs.

    Args:
        runtime: Fresh seed-one game using shared compiled operations.
    """
    # Reach Donald's clue through real actions before examining either observer.
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40):
        runtime.advance(action)
    for before in (True, False):
        if not before:
            runtime.advance(6)
        views, _ = semantic_test_fixtures.project_views(
            runtime.state, boundary_inspection.batch(runtime.authority),
            jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
            variant_limit=runtime.state.variant_outer.shape[1],
        )

        # Stable supplier references explain the same complete chains even
        # though the actual actor changes from Emily to Alice after G1.
        tentative_connection_test_support.assert_bob_connections(runtime, views, before)
        assert int(jnp.argmax(runtime.authority.cur_player_idx)) == (4 if before else 0)


@pytest.mark.jax
def test_tentative_supplier_does_not_count_as_an_established_card(
    runtime: BoundaryRuntime,
) -> None:
    """Keep a recipient's hypothetical finesse out of other clue calculations.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
    """
    # Cathy can consider R3, but Alice has not acquired an R2 instruction.
    for action in (28, 4, 21, 45):
        runtime.advance(action)
    report = runtime.inspect()
    actions = {row["action_id"]: row for row in report.snapshot["actions"]}

    # Cluing Alice's two still gets a new card. Her hypothetical R2 neither
    # supplies a Prompt nor moves her finesse position to an older card.
    assert actions[29]["minimum_value"] is True
    assert actions[39]["minimum_value"] is False
    assert actions[40]["prompt_route"] is False
    assert actions[40]["minimum_value"] is False


@pytest.mark.jax
def test_donalds_three_keeps_both_initial_explanations(
    runtime: BoundaryRuntime,
) -> None:
    """Retain R3 and W3 before Alice has responded to the ambiguous clue.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
    """
    # Donald first reaches the boundary with Emily's original white connection.
    for action_id in (28, 4, 21):
        runtime.advance(action_id)
    report = runtime.inspect()

    # Cluing Cathy's three must not prematurely prefer either complete explanation.
    clue = next(row for row in report.snapshot["actions"] if row["action_id"] == 45)
    assert clue["meaning_identities"]["delayed_play"] == ["R3", "W3"]
    assert clue["follows"] is True
    assert clue["violations"] is False


@pytest.mark.jax
def test_cathys_three_preserves_emilys_original_white_finesse(
    runtime: BoundaryRuntime,
) -> None:
    """Require Emily's original W1 and complete it after Donald clues Cathy.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
    """
    # Keep the original supplier's stable identity before Donald gives the clue.
    for action_id in (28, 4, 21):
        runtime.advance(action_id)
    original = runtime.inspect().snapshot["hands"][4]["cards"][3]["card_id"]
    runtime.advance(45)

    # Cathy's alternatives must leave Emily's earlier obligation intact.
    report = runtime.inspect()
    assert report.observer_seat == 4
    assert report.snapshot["required_finesse_cards"] == [
        {"card_id": original, "seat": 4, "hand_slot": 3}
    ]
    supplier = report.snapshot["hands"][4]["cards"][3]
    assert supplier["meanings"]["finesse"] == ["W1"]
    assert supplier["ready"]["finesse"] == ["W1"]

    # Answering the duty plays the original W1 and does not transfer it to a draw.
    assert runtime.advance(7) == {"follows": True, "violations": False}
    after = runtime.inspect().snapshot
    assert after["board"]["fireworks"]["W"] == 1
    assert all(
        card["card_id"] != original
        for hand in after["hands"] for card in hand["cards"]
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    ("alice_action", "expected_identity"), [(6, 17), (7, 2)],
    ids=["white", "red"],
)
def test_alice_response_resolves_cathy_before_bobs_turn(
    runtime: BoundaryRuntime, alice_action: int, expected_identity: int
) -> None:
    """Resolve Cathy's own inference immediately after Alice's response.

    Args:
        runtime: Fresh seed-one game using the production boundary interface.
        alice_action: Alice's ordinary W2 play or original R2 blind play.
        expected_identity: Zero-based identity of Cathy's remaining meaning.
    """
    # Bob remains the actual actor while we inspect Cathy's observer projection.
    for action_id in (28, 4, 21, 45, 7, alice_action):
        runtime.advance(action_id)
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )

    # Cathy's retained meaning narrows without waiting for her own turn.
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << expected_identity
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 1 << expected_identity
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
@pytest.mark.parametrize(
    ("alice_action", "expected_identity"),
    [(6, "W3"), (7, "R3")],
    ids=["passes_tentative_finesse", "demonstrates_tentative_finesse"],
)
def test_alice_response_resolves_cathys_three(
    runtime: BoundaryRuntime, alice_action: int, expected_identity: str
) -> None:
    """Keep only the focus meaning supported by Alice's observed response.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
        alice_action: Alice's W2 play or her original candidate's R2 play.
        expected_identity: Cathy's remaining conventional focus identity.
    """
    # Replay the same opening and change only Alice's response to the ambiguity.
    for action_id in (28, 4, 21, 45, 7, alice_action, 5):
        runtime.advance(action_id)

    # Cathy cannot see her actual W3, so even a misleading R2 resolves her belief.
    report = runtime.inspect()
    assert report.observer_seat == 2
    focus = report.snapshot["hands"][2]["cards"][2]
    assert focus["meanings"]["good_touch"] == [expected_identity]
    assert focus["meanings"]["play"] == [expected_identity]
    assert focus["ready"]["play"] == [expected_identity]

    # The ordinary white response must leave no obsolete red duty on Alice.
    if alice_action == 6:
        assert all(
            "R2" not in card["meanings"]["finesse"]
            for card in report.snapshot["hands"][0]["cards"]
        )

    # Her shared classifier must permit playing the single remaining identity.
    play = next(row for row in report.actions if row["action_id"] == 6)
    assert play["follows"] is True
    assert play["violations"] is False


@pytest.mark.jax
@pytest.mark.parametrize(
    ("boundary", "identities", "ready"),
    [(4, ["R3", "W3"], []), (5, ["W3"], []),
     (6, ["W3"], ["W3"]), (7, ["W3"], ["W3"]),
     (8, ["W3"], ["W3"])],
)
def test_each_observer_keeps_cathys_current_play(
    runtime: BoundaryRuntime, boundary: int, identities: list[str], ready: list[str]
) -> None:
    """Resolve the clue consistently without creating an imagined Alice duty.

    Args:
        runtime: Fresh seed-one game using the real boundary interface.
        boundary: Number of accepted actions before inspecting the current actor.
        identities: Cathy's supported conventional identities at this boundary.
        ready: Supported identities Cathy can currently play.
    """
    # Let each real actor observe the same opening and Alice's ordinary W2 play.
    actions = (28, 4, 21, 45, 7, 6, 5, 33)
    for action in actions[:boundary]:
        runtime.advance(action)
    snapshot = runtime.inspect().snapshot

    # The modeled recipient keeps both explanations only until Alice responds.
    focus = snapshot["hands"][2]["cards"][2]
    assert focus["meanings"]["good_touch"] == identities
    assert focus["meanings"]["play"] == identities
    assert focus["ready"]["play"] == ready

    # A recipient's hypothesis never gives Alice a duty she cannot infer herself.
    assert all(
        not card["meanings"]["finesse"]
        for card in snapshot["hands"][0]["cards"]
    )
    assert any(
        action["follows"] or action["violations"]
        for action in snapshot["actions"] if action["legal"]
    )
    if boundary == 6:
        # Bob's unrelated clued ones remain useful after the white connection ends.
        for slot in (1, 2):
            assert snapshot["hands"][1]["cards"][slot]["meanings"]["good_touch"]


@pytest.mark.jax
def test_completed_connection_keeps_its_meaning_without_supplier_history(
    runtime: BoundaryRuntime,
) -> None:
    """Retain Cathy's established Play while retiring its finished dependencies.

    Args:
        runtime: Fresh seed-one game using the real selected-transition path.
    """
    # Remember the original focus and clue group before Alice supplies W2.
    for action in (28, 4, 21, 45, 7):
        runtime.advance(action)
    focus_id = int(runtime.state.hand_card_ids[0, 2, 2])
    white = (runtime.state.route_focus_card_id == focus_id) & (
        runtime.state.route_identity_mask == 1 << 17
    ) & (runtime.state.route_variant_bits != 0)
    groups = set(runtime.state.route_group_id[white].tolist())
    assert groups

    # Completion and later unrelated actions keep the same current meaning.
    for action in (6, 5, 33):
        runtime.advance(action)
        state = runtime.state
        retained = (state.route_focus_card_id == focus_id) & (
            state.route_variant_bits != 0
        )
        assert bool(jnp.any(retained))
        assert set(state.route_group_id[retained].tolist()) == groups
        assert bool(jnp.all(state.route_identity_mask[retained] == 1 << 17))
        assert bool(jnp.all(
            state.route_final_kind[retained] == hsm_types.RouteKind.PLAY
        ))
        for field, empty in (
            ("route_prerequisite_count", 0), ("route_cursor", 0),
            ("route_prerequisite_identity_masks", 0),
            ("route_candidate_card_ids", -1), ("route_candidate_counts", 0),
            ("route_candidate_indices", 0), ("route_prerequisite_kinds", 0),
            ("route_prerequisite_owners", -1),
        ):
            assert bool(jnp.all(getattr(state, field)[retained] == empty)), field
        card = runtime.inspect().snapshot["hands"][2]["cards"][2]
        assert card["card_id"] == focus_id
        assert card["meanings"]["good_touch"] == ["W3"]
        assert card["meanings"]["play"] == ["W3"]
        assert card["ready"]["play"] == ["W3"]
        assert runtime.state is state


def _exchange_hidden_card(runtime, seat, slot, identity):
    """Exchange one initial card with an undrawn card, preserving the full deck.

    Args:
        runtime: Fresh seed-one runtime before any actions.
        seat: Owner of the initial card to exchange.
        slot: Current hand position of that card.
        identity: Zero-based identity to find in the undrawn deck.
    """
    # Keep Bob's first draw and every other starting card unchanged.
    authority = runtime.authority
    undrawn = authority.deck[21:].reshape(-1, 25)
    replacement = 21 + int(jnp.argmax(undrawn[:, identity]))
    assert bool(undrawn[replacement - 21, identity])
    runtime.authority = authority.replace(
        player_hands=authority.player_hands.at[seat, slot].set(authority.deck[replacement]),
        deck=authority.deck.at[replacement].set(authority.player_hands[seat, slot]),
    )
    runtime.state = runtime.machine.initialize(boundary_inspection.batch(runtime.authority))


@pytest.mark.jax
def test_observation_does_not_depend_on_donalds_hidden_physical_card(runtime):
    """Keep Donald's inference identical in two observationally equal deals.

    Args:
        runtime: Resettable seed-one game retaining compiled operations.
    """
    # Exchange only Donald's unseen card and an undrawn card, preserving copies.
    reports = []
    for identity in (7, 4):
        runtime.reset(1)
        _exchange_hidden_card(runtime, 3, 3, identity)
        for action in (28, 4, 21):
            runtime.advance(action)
        reports.append(runtime.inspect())

    # Physical truth changes, but neither Donald's inference nor his modeled
    # Emily condition can use that hidden difference as evidence.
    first, second = reports
    assert first.snapshot["hands"][3]["cards"][3]["physical_identity"] == "Y3"
    assert second.snapshot["hands"][3]["cards"][3]["physical_identity"] == "R5"
    for report in reports:
        emily = report.snapshot["hands"][4]["cards"][3]
        assert emily["observed_finesse"] == ["W1"]
        assert emily["meanings"]["finesse"] == []
        assert emily["ready"]["finesse"] == []
        assert report.snapshot["required_finesse_cards"] == []
    assert first.snapshot["hands"][4] == second.snapshot["hands"][4]
    assert first.snapshot["actions"] == second.snapshot["actions"]


@pytest.mark.jax
def test_genuine_red_finesse_resolves_cathys_red_three(
    runtime: BoundaryRuntime,
) -> None:
    """Identify a physical R3 when Alice answers its genuine R2 finesse.

    Args:
        runtime: Fresh seed-one game before exchanging Cathy's hidden card.
    """
    # Exchange Cathy's W3 for an undrawn R3 while preserving physical copy counts.
    _exchange_hidden_card(runtime, 2, 2, 2)

    # Alice sees the real R3, so her original R2 response follows conventions.
    for action_id in (28, 4, 21, 45, 7):
        runtime.advance(action_id)
    assert runtime.advance(7) == {"follows": True, "violations": False}
    runtime.advance(5)

    # Cathy identifies and can successfully play the physical red three.
    report = runtime.inspect()
    focus = report.snapshot["hands"][2]["cards"][2]
    assert focus["physical_identity"] == "R3"
    assert focus["meanings"]["good_touch"] == ["R3"]
    assert focus["meanings"]["play"] == ["R3"]
    assert focus["ready"]["play"] == ["R3"]
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert runtime.inspect().snapshot["board"]["fireworks"]["R"] == 3


@pytest.mark.jax
def test_another_red_two_and_a_failed_original_play_do_not_confirm_r3(runtime):
    """Keep both explanations when Emily supplies R2 and Alice's copy then fails.

    Args:
        runtime: Fresh seed-one game before exchanging Emily's non-finesse card.
    """
    # Emily gains the other R2 away from her original W1 finesse position.
    _exchange_hidden_card(runtime, 4, 2, 1)
    for action in (28, 4, 21, 45):
        runtime.advance(action)

    # A different supplier advances red; Alice's original R2 subsequently bombs.
    for action, remaining_lives in ((6, 3), (7, 2)):
        runtime.advance(action)
        views, _ = semantic_test_fixtures.project_views(
            runtime.state, boundary_inspection.batch(runtime.authority),
            jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
            variant_limit=runtime.state.variant_outer.shape[1],
        )
        notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
        assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == (1 << 2) | (1 << 17)
        board = runtime.inspect().snapshot["board"]
        assert board["fireworks"]["R"] == 2
        assert board["life_tokens"] == remaining_lives
