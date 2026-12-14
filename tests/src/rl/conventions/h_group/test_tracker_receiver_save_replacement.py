"""Replace current receiver Save meanings without rewriting trusted evidence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import receiver_decisions, receiver_projection
from tests.src.rl.conventions.h_group import record_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


pytestmark = pytest.mark.jax

_FOCUS = (0, 0, 1, 0)
_SAVE_CASES = ((3, 540672, 524800, 524288),
               (4, 67584, 65600, 65536),
               (5, 135168, 131200, 131072))


def _replacement_facts(save_kind, old_save, new_play):
    """Supply old protection and a newer receiver Play on one original.

    Args:
        save_kind: Five, Two or Critical role column in the factual inputs.
        old_save: Original Green/White Save alternatives for this class.
        new_play: Replacement Yellow/White Play alternatives of the same rank.

    Returns:
        Native decision inputs with separate factual and receiver meanings.
    """
    # These are component premises, not a claim that a public history produced
    # them. The seeded test below checks that the real history reaches this seam.
    facts = record_support.prepared_state(2).ready
    roles = facts.role_masks.at[..., save_kind].set(old_save)
    roles = roles.at[_FOCUS + (slice(0, 3),)].set(jnp.asarray((1, 2, 4), jnp.uint32))
    ready = facts.ready_masks.at[_FOCUS].set(jnp.asarray((1, 2, 4), jnp.uint32))

    # The replacement changes this focus's interpretation only. Its overlapping
    # White identity remains a Play, but must no longer inherit the earlier Save.
    overlay = receiver_projection.empty(facts.support_masks.shape)
    overlay = overlay.replace(
        focus_domains=overlay.focus_domains.at[_FOCUS].set(new_play),
        focus_roles=overlay.focus_roles.at[_FOCUS + (0,)].set(new_play))
    return facts.replace(role_masks=roles, ready_masks=ready, receiver=overlay)


@pytest.mark.parametrize("save_kind,old_save,new_play,overlap", _SAVE_CASES)
@pytest.mark.parametrize("meaning", ("play", "play_and_save", "save"))
def test_replacement_uses_only_current_saves_without_erasing_duties(
        save_kind, old_save, new_play, overlap, meaning):
    """Use current Save alternatives without inheriting the earlier Save set.

    Args:
        save_kind: Original named Save column.
        old_save: Earlier Green/White alternatives of the appropriate rank.
        new_play: Replacement Yellow/White alternatives.
        overlap: White identity shared by the earlier and replacement meanings.
        meaning: Whether the replacement supplies Play, Save or both.
    """
    # Ask the same accessor used by action rules and canonical inspection.
    facts = _replacement_facts(save_kind, old_save, new_play)
    saved = overlap if meaning != "play" else 0
    played = new_play if meaning != "save" else 0
    domain = played | saved
    overlay = facts.receiver
    words = jnp.asarray((played, 0, 0, 0), jnp.uint32).at[save_kind - 2].set(saved)
    facts = facts.replace(receiver=overlay.replace(
        focus_domains=overlay.focus_domains.at[_FOCUS].set(domain),
        focus_roles=overlay.focus_roles.at[_FOCUS].set(words)))
    decisions = receiver_decisions.current(
        facts, jnp.asarray([0], jnp.uint32), jnp.asarray([0], jnp.uint32))
    assert decisions.role_masks[_FOCUS][:3].tolist() == [played | 1, 2, 4]
    assert decisions.ready_masks[_FOCUS].tolist() == [1, 2, 4]
    assert int(decisions.support_masks[_FOCUS]) == domain
    assert int(decisions.good_touch_masks[_FOCUS]) == domain

    # Other observers, owners and slots keep their original Save meanings.
    expected = np.asarray(facts.role_masks[..., 3:6]).copy()
    expected[_FOCUS] = 0
    expected[_FOCUS + (save_kind - 3,)] = saved
    np.testing.assert_array_equal(decisions.role_masks[..., 3:6], expected)
    assert int(facts.role_masks[_FOCUS + (save_kind,)]) == old_save


def _without_surviving_focus(facts, reason, overlap):
    """Remove the replacement through an existing absence or withdrawal path.

    Args:
        facts: Native inputs with an otherwise coherent replacement focus.
        reason: Missing overlay, no focus, side touch, withdrawal or exhaustion.
        overlap: White identity whose independent copy exhausts one reading.

    Returns:
        Native inputs that must retain their earlier factual Save roles.
    """
    # Side positivity alone cannot replace a focus. An explicitly withdrawn
    # focus still has raw words, so the accessor must use its filtered result.
    overlay = facts.receiver
    if reason == "no_overlay":
        return facts.replace(receiver=None)
    if reason in ("empty", "side_only"):
        overlay = overlay.replace(
            focus_domains=jnp.zeros_like(overlay.focus_domains),
            focus_roles=jnp.zeros_like(overlay.focus_roles),
            side_beliefs=(overlay.focus_domains if reason == "side_only"
                         else overlay.side_beliefs))
    elif reason == "withdrawn":
        overlay = overlay.replace(withdrawn=overlay.withdrawn.at[_FOCUS].set(True))
    else:
        # Another card already accounts for the only receiver identity. Its
        # ordinary Good Touch must withdraw this focus during current().
        overlay = overlay.replace(
            focus_domains=overlay.focus_domains.at[_FOCUS].set(overlap),
            focus_roles=overlay.focus_roles.at[_FOCUS + (0,)].set(overlap))
        facts = facts.replace(good_touch_masks=
            facts.good_touch_masks.at[0, 0, 1, 1].set(overlap))
    return facts.replace(receiver=overlay)


@pytest.mark.parametrize("save_kind,old_save,new_play,overlap", _SAVE_CASES)
@pytest.mark.parametrize("reason", ("no_overlay", "empty", "side_only", "withdrawn", "accounted"))
def test_absent_or_withdrawn_replacement_keeps_factual_saves(
        save_kind, old_save, new_play, overlap, reason):
    """Keep independent old roles when no replacement focus survives.

    Args:
        save_kind: Original named Save column.
        old_save: Original Green/White Save alternatives.
        new_play: Initial replacement Yellow/White Play alternatives.
        overlap: White identity used to test final filtering.
        reason: Why the initial replacement supplies no current focus meaning.
    """
    # Test the public calculation, including its normal receiver filtering.
    facts = _without_surviving_focus(
        _replacement_facts(save_kind, old_save, new_play), reason, overlap)
    decisions = receiver_decisions.current(
        facts, jnp.asarray([0], jnp.uint32), jnp.asarray([0], jnp.uint32))
    np.testing.assert_array_equal(decisions.role_masks, facts.role_masks)
    np.testing.assert_array_equal(decisions.ready_masks, facts.ready_masks)
    assert int(decisions.support_masks[_FOCUS]) == int(facts.support_masks[_FOCUS])


def test_seed_zero_repeated_five_replaces_only_the_receivers_save_meaning():
    """Keep Alice's Y5/W5 reading and the earlier factual Five Save evidence."""
    # Replay the reported history without assuming that every setup move follows.
    runtime = runtime_for(5)
    runtime.reset(0)
    actions = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
               31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1)
    for action in actions:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = runtime.snapshot()
    focus = before["hands"][0]["cards"][0]["card_id"]
    assert focus == 1
    clue = next(row for row in before["actions"] if row["action_id"] == 47)
    assert clue["follows"] is False
    assert clue["violations"] is True
    assert clue["finesse_route"] is False
    bank = runtime.state.clues
    original = bank.focus_card_ids[0, 2].tolist().index(focus)
    incoming = int(bank.count[0])
    saved = jax.tree.map(lambda value: np.asarray(value[0, :, original]).copy(),
                         bank.save_routes)

    # The rejected re-clue still has a coherent receiver reading of this focus.
    assert runtime.advance(47) == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)
    after = runtime.snapshot()
    assert after["boundary"] == 32
    assert after["observer_seat"] == 2
    card = after["hands"][0]["cards"][0]
    assert card["card_id"] == focus
    assert card["meanings"]["good_touch"] == ["Y5", "W5"]
    assert card["meanings"]["play"] == ["Y5", "W5"]
    assert card["meanings"]["five_save"] == []
    assert card["note_identities"] == ["Y5", "W5"]
    assert "G5" in card["grounded"]
    blind = after["hands"][3]["cards"][3]
    assert blind["physical_identity"] == "G4"
    assert blind["meanings"]["finesse"] == blind["ready"]["finesse"] == []

    # Receiver supersession must not erase or promote the original evidence.
    bank = runtime.state.clues
    retained = jax.tree.map(lambda value: value[0, :, original], bank.save_routes)
    for previous, current in zip(jax.tree.leaves(saved), jax.tree.leaves(retained)):
        np.testing.assert_array_equal(current, previous)
    assert bool(bank.accepted[0, :, original].all())
    assert not bool(bank.accepted[0, :, incoming].any())
    assert bool(bank.interpreted[0, :, incoming].all())
    assert not bool(bank.play_routes.evidence_allowed[0, :, incoming].any())
