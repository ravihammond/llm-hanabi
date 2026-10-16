# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep genuine observer evidence separate from the card owner's permission."""

import pytest

from hanabi_live import profiler_notes
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    runtime_for,
)


@pytest.mark.jax
def test_approved_seed_one_finesse_has_owner_permission_without_actor_duty() -> None:
    """Keep approved Emily W1 permission separate from Donald's acting duty."""
    # The ordinary runtime carries every returned state from the real seeded deal.
    runtime = runtime_for(5)
    runtime.reset(1)
    donald_original = int(runtime.state.hand_card_ids[0, 3, 3])
    original = int(runtime.state.hand_card_ids[0, 4, 3])
    advance_following(runtime, (28, 4, 21))
    completed = runtime.inspect()

    # Approved seed-one boundary3 establishes Emily's role instead of the
    # historical conditional-owner observation. The approved recording wins.
    assert completed.observer_seat == 3
    assert completed.hsm_call_count == 1
    emily = completed.snapshot["hands"][4]["cards"][3]
    assert emily["card_id"] == original
    assert completed.snapshot["hands"][3]["cards"][3]["card_id"] == donald_original
    assert "observed_finesse" not in emily
    assert emily["meanings"]["finesse"] == ["W1"]
    assert emily["ready"]["finesse"] == ["W1"]
    assert emily["conditions"] == []
    assert emily["note_identities"] == ["W1"]
    assert profiler_notes.format_card_note(emily) == "[f][p1]"
    assert completed.snapshot["required_finesse_cards"] == []
    assert completed.snapshot["prioritized_finesse_card_id"] is None

    # Donald remains the real actor, so Emily's role is no duty on his hand.
    output = report_text.render_boundary(completed)
    emily_hand = output.split("Hand: Emily\n", 1)[1].split("Hand: Alice", 1)[0]
    assert "\n  Finesse: W1\n" in emily_hand
    assert "\n  Ready Finesse: W1\n" in emily_hand
    assert "Finesse (Donald’s observation): W1" not in emily_hand
    assert "Conditional Finesse: W1" not in emily_hand
    assert "Finesse condition:" not in emily_hand


@pytest.mark.jax
def test_donalds_three_keeps_both_initial_explanations() -> None:
    """Keep both original R3/W3 explanations before Alice answers the clue."""
    # A fresh public reset preserves executables while clearing the prior game.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4, 21))
    completed = runtime.inspect()

    # These literal alternative identities come from the original worked case
    # and unchanged approved boundary3, never from a second proof calculation.
    clue = completed.snapshot["actions"][45]
    assert clue["meaning_identities"] == {"delayed_play": ["R3", "W3"]}
    assert clue["follows"] is True
    assert clue["violations"] is False


@pytest.mark.jax
def test_original_white_finesse_leaves_without_transferring_to_its_draw() -> None:
    """Keep the required original W1 through another clue until its own play."""
    # The genuine original supplier is established under the approved owner facts.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4, 21))
    before = runtime.inspect().snapshot
    original = before["hands"][4]["cards"][3]["card_id"]
    preview = before["actions"][45]
    assert preview["follows"] is True
    assert preview["violations"] is False

    # Donald's rank-three clue preserves that same supplier and the preview verdict.
    selected = runtime.advance(45)
    assert selected == {
        "follows": preview["follows"], "violations": preview["violations"],
    }
    assert_runtime_complete(runtime)
    established = runtime.inspect().snapshot
    supplier = established["hands"][4]["cards"][3]
    assert established["observer_seat"] == 4
    assert supplier["card_id"] == original
    assert supplier["meanings"]["finesse"] == ["W1"]
    assert supplier["ready"]["finesse"] == ["W1"]
    assert supplier["conditions"] == []
    assert established["required_finesse_cards"] == [{
        "card_id": original, "seat": 4, "hand_slot": 3,
    }]

    # Emily answers with the original W1; its replacement receives only its own facts.
    advance_following(runtime, (7,))
    after = runtime.inspect().snapshot
    assert after["board"]["fireworks"]["W"] == 1
    assert all(card["card_id"] != original
               for hand in after["hands"] for card in hand["cards"])
    replacement = after["hands"][4]["cards"][3]
    assert replacement["card_id"] != original
    assert replacement["meanings"]["finesse"] == []
    assert replacement["ready"]["finesse"] == []
    assert "W1" not in replacement.get("observed_finesse", [])
    assert after["required_finesse_cards"] == []
    assert after["prioritized_finesse_card_id"] is None


@pytest.mark.jax
def test_seed_one_opening_preserves_the_original_white_bad_touch() -> None:
    """Keep Bob's original legal White26 clue and its independent touch veto."""
    # Convention-profiler this fixture starts from this actual approved opening.
    # One canonical inspection produces both the public row and raw rule reason.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28,))
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 1
    assert report.hsm_call_count == 1
    action = next(row for row in report.actions
                  if row["description"] == "Clue White to Alice")
    assert action["action_id"] == 26
    clue = report.snapshot["actions"][26]
    assert clue["legal"] is True
    assert clue["good_touch"] is False
    assert clue["rules"]["good_touch"] == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)


@pytest.mark.jax
def test_seed_one_blind_white_supplier_excludes_only_the_original_clued_cards() -> None:
    """Retain the real W1 Finesse when Bob's clued possibilities cannot supply it."""
    # Convention-profiler the prior-card negatives and accepted new
    # response are separate controls, even though they share the seed1 producer.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4))
    before = runtime.inspect()
    assert before.snapshot["observer_seat"] == 2
    bob = before.snapshot["hands"][1]["cards"]
    assert [bob[slot]["physical_identity"] for slot in (1, 2)] == ["B1", "Y1"]
    for slot in (1, 2):
        assert bob[slot]["literal_clued"] is True
        assert "W1" in bob[slot]["meanings"]["good_touch"]
    clue = before.snapshot["actions"][21]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["finesse_route"] is True
    assert before.hsm_call_count == 1
    advance_following(runtime, (21,))

    # The next real Donald boundary retains the original Emily supplier and
    # Alice W2 focus without borrowing a physical identity from the owner.
    after = runtime.inspect()
    supplier = after.snapshot["hands"][4]["cards"][3]
    assert supplier["physical_identity"] == "W1"
    assert supplier["literal_clued"] is False
    assert supplier["meanings"]["finesse"] == ["W1"]
    assert supplier["ready"]["finesse"] == ["W1"]
    assert "W2" in after.snapshot["hands"][0]["cards"][2]["meanings"]["play"]
    assert after.hsm_call_count == 1
    assert_runtime_complete(runtime)
