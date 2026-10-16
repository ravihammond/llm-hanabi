"""Keep frozen response trust separate from public original-card progress."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_rules, hsm_types, records, semantic_model
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, deferred_blue_test_support, retained_clue_test_support,
    scenario_support,
)


_frozen_selected = jax.jit(partial(
    semantic_model._advance_selected, topology=Topology.standard(5)))


def _apply_original_response(game, mode):
    """Apply the real Blue2 event under its original operational trust control.

    Args:
        game: Genuine Bob boundary after the accepted Blue connection.
        mode: Complete, uncertified, failed-status or supplied untrusted verdict.

    Returns:
        The canonical selected result, or its explicitly supplied-verdict result.
    """
    # The old this fixture supplies trust independently of its response certificate.
    # Only that component control supplies a verdict here; the physical before
    # and after still come from the genuine authority's original Blue2 play.
    if mode == "untrusted":
        after, next_key = scenario_support.advance_authority(
            game.authority, 4, game.key)
        yes, no = jnp.asarray([True]), jnp.asarray([False])
        verdict = hsm_types.HSMClassification(no, yes, no, no)
        plan = clue_rules.empty_plan(1, Topology.standard(5))
        result = _frozen_selected(
            game.state, game.authority, after, jnp.asarray([4], jnp.int32),
            yes, no, plan, verdict)
        game.state, game.authority, game.key = result.next_state, after, next_key
        return result

    # Failed computation is another declared original consumer premise. The
    # public step must still reveal and remove its physically successful card.
    game.state = game.state.replace(
        unresolved=jnp.asarray([mode == "unresolved"]),
        capacity_overflow=jnp.asarray([mode == "capacity-overflow"]))
    preview = game.evaluate((4,))
    result = game.advance(4)
    for field in ("follows", "violations", "unresolved", "capacity_overflow"):
        assert getattr(result, field).tolist() == getattr(preview, field)[:, 0].tolist()
    return result


def _assert_original_response_progress(game, original_ids, group):
    """Check the actual pre-removal supplier and its different replacement.

    Args:
        game: Returned Cathy boundary after Bob's physical Blue2 play.
        original_ids: Frozen original candidate geometry before that play.
        group: Original Blue-to-Emily clue ordinal.
    """
    # Original Bob4 supplies B2. His existing Bob21 moves left, while the new
    # Bob23 draw has no right to inherit either original candidate's evidence.
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    assert int(game.state.revealed_identities[0, 4]) == 21
    assert not bool((game.state.hand_card_ids == 4).any())
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    assert assertion_support.card_location(game.state, 23) == (1, 3)
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 0
    assert int(game.state.literal_masks[0, 23]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 23])
    bank = game.state.clues
    np.testing.assert_array_equal(bank.play_routes.candidate_ids, original_ids)
    assert bank.focus_card_ids[0, :, group].tolist() == [19] * 5
    matched = bank.play_routes.stage_identity_masks[0, :, group] == 1 << 21
    matched &= bank.play_routes.alive[0, :, group, :, None]
    assert bool(matched.any())
    assert bool(jnp.all(~matched | bank.play_routes.done[0, :, group]))
    assert bool(jnp.all(~matched | (bank.play_routes.fulfilled_by[0, :, group] == 4)))


@pytest.mark.jax
@pytest.mark.parametrize(
    "mode", ("complete", "uncertified", "unresolved", "capacity-overflow", "untrusted"))
def test_original_response_requires_both_frozen_trust_and_a_supplier_certificate(mode):
    """Keep this fixture and79/178's trust controls on one genuine response.

    Args:
        mode: Independent original trust, calculation-status and supplier controls.
    """
    # The positive public history is shared. Donald15 is the uncertified case's
    # genuine competing B3; no candidate or note is removed to force certainty.
    game = deferred_blue_test_support.before_blue_two_response(
        competing_supplier=mode == "uncertified")
    group = int(game.state.clues.count[0]) - 1
    assert assertion_support.card_location(game.state, 4) == (1, 0)
    assert assertion_support.card_location(game.state, 21) == (1, 3)
    assert game.evaluate((4,)).follows.tolist() == [[True]]
    original_ids = np.asarray(game.state.clues.play_routes.candidate_ids).copy()
    original_alive = np.asarray(game.state.clues.play_routes.alive[0, :, group]).copy()
    result = _apply_original_response(game, mode)
    assert result.follows.tolist() == [mode in ("complete", "uncertified")]
    assert result.violations.tolist() == [mode == "untrusted"]
    assert result.unresolved.tolist() == [mode == "unresolved"]
    assert result.capacity_overflow.tolist() == [mode == "capacity-overflow"]
    _assert_original_response_progress(game, original_ids, group)

    # The original event can establish only its certified original B3. Failure
    # or a competing source leaves that conditional meaning unselected, even
    # though physical Blue2 completion and hand compaction have already happened.
    inspected = game.inspect_cards()
    kind = hsm_types.CardNoteKind.FINESSE
    expected = (1 << 22) if mode == "complete" else 0
    assert int(inspected.card_note_masks[0, 1, 2, kind]) == expected
    assert int(inspected.ready_masks[0, 1, 2, 2]) == expected
    assert int(inspected.card_note_masks[0, 1, 3, kind]) == 0
    assert int(inspected.ready_masks[0, 1, 3, 2]) == 0
    if mode in ("unresolved", "capacity-overflow", "untrusted"):
        np.testing.assert_array_equal(
            game.state.clues.play_routes.alive[0, :, group], original_alive)


def _waiting_original_window(existing_duty):
    """Declare the old conditional window beside a real original public turn.

    Args:
        existing_duty: Also supply an independent established original Red1 duty.

    Returns:
        Genuine Bob boundary and the original waiting group's ordinal.
    """
    # This fixture already supplies its old waiting relationship as an input. The
    # public Rank4 here earns Bob's turn without marking either original5/6.
    # The archive's second candidate was its own visible R2 focus10. Keeping
    # that geometry would already force first5R1 in the current SELF scope;
    # use Bob's two genuinely possible originals in the same retained order.
    game = scenario_support.Scenario(
        3, {0: (0, 5, 10, 15, 20), 1: (0, 0, 12, 17, 22),
            2: (1, 8, 13, 18, 23)})
    first = game.advance(28)
    assert first.unresolved.tolist() == first.capacity_overflow.tolist() == [False]
    public = game.state.clues
    fields = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    empty = records.empty(1, Topology.standard(3))
    game.state = game.state.replace(
        clues=empty.replace(**{name: getattr(public, name) for name in fields}))
    old = records.empty_play_routes((1, 3))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(1), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1),
        old.stage_roles.at[..., 0, 0].set(3),
        old.candidate_ids.at[..., 0, 0, :2].set(jnp.asarray((5, 6), jnp.int32)),
        old.conditional.at[..., 0, 0].set(True))
    saves = records.empty_save_routes((1, 3))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, routes, saves, 10, 0, 2)
    if existing_duty:
        # This is a distinct original accepted connection, not a supplied ready
        # fact. Native projection must establish its one original Red1 response.
        duty = routes.replace(
            conditional=routes.conditional.at[..., 0, 0].set(False),
            candidate_ids=routes.candidate_ids.at[..., 0, 0, 1].set(-1))
        game.state, _ = retained_clue_test_support.append_original_group(
            game.state, duty, saves, 10, 0, 2)
    retained_clue_test_support.refresh(game)
    return game, group


@pytest.mark.jax
@pytest.mark.parametrize("status", ("unresolved", "no-duty", "proved-duty"))
def test_original_wait_uses_current_operational_trust_without_inventing_upper_priority(status):
    """Keep the wait safety with the current bounded status representation.

    Args:
        status: Original unresolved event, no proved duty, or an established duty.
    """
    # The old per-card possible-required upper bound is absent. This explicit
    # SPLIT checks operational uncertainty instead of pretending that the new
    # tracker reconstructs the removed modal discriminator. A real independent
    # duty remains a separate positive control produced from original records.
    game, group = _waiting_original_window(status == "proved-duty")
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert assertion_support.card_location(game.state, 5) == (1, 0)
    assert assertion_support.card_location(game.state, 6) == (1, 1)
    assert game.state.literal_positive[0, 5:7].tolist() == [False, False]
    assert bool(jnp.all((game.state.ready.support_masks[0, 1, 1, :2] & 1) != 0))
    ready = int(game.state.ready.ready_masks[0, 1, 1, 0, 2])
    assert ready == (1 if status == "proved-duty" else 0)
    game.state = game.state.replace(unresolved=jnp.asarray([status == "unresolved"]))
    original = np.asarray(game.state.clues.play_routes.candidate_ids[0, :, group]).copy()
    preview = game.evaluate((17,))
    selected = game.advance(17)
    for name in ("follows", "violations", "unresolved", "capacity_overflow"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.follows.tolist() == [status == "no-duty"]
    assert selected.violations.tolist() == [status == "proved-duty"]
    assert selected.unresolved.tolist() == [status == "unresolved"]
    assert selected.capacity_overflow.tolist() == [False]

    # Green touches only Alice2, avoiding the independently duplicated Red1
    # side that made Rank1 an unrelated violation. Every actual clue still
    # changes literals; frozen trust decides whether the old window can pass.
    assert game.state.literal_positive[0, :5].tolist() == [False, False, True, False, False]
    assert int(game.state.literal_masks[0, 2]) == 31 << 10
    routes = game.state.clues.play_routes
    assert int(routes.cursor[0, 1, group, 0, 0]) == (1 if status == "no-duty" else 0)
    assert bool(routes.alive[0, 1, group, 0])
    assert bool(routes.conditional[0, 1, group, 0, 0])
    np.testing.assert_array_equal(routes.candidate_ids[0, :, group], original)
