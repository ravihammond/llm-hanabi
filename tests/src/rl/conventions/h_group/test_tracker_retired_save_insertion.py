"""Keep a retired named Save's identity and origin through focused insertion."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_sources, provenance, records, scope_records
from tests.src.rl.conventions.h_group import record_support


def _retired_original_save():
    """Declare one original retired Five Save without claiming its admission.

    Returns:
        Current component state retaining W5 identity on Alice's original card0.
    """
    # This fixture supplied a generic retired SaveR1 byte, not a possible public
    # named Save. Use current W5/Five grammar for the same identity/origin law;
    # actual named Save admission and departure are tested by this fixture.
    state = record_support.prepared_state(2)
    bank = state.clues
    saves = records.make_save_routes(
        bank.save_routes.identities.at[0, :, 0, 0].set(19),
        bank.save_routes.kinds.at[0, :, 0, 0].set(3),
        bank.save_routes.alive.at[0, :, 0, 0].set(True))
    saves = saves.replace(retired=saves.retired.at[0, :, 0, 0].set(True))
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0), kind=bank.kind.at[0, 0].set(1),
        value=bank.value.at[0, 0].set(4),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(0),
        accepted=bank.accepted.at[0, :, 0].set(True), save_routes=saves)
    return state.replace(clues=bank)


def _incoming_same_focus_play(state):
    """Declare the separate active W5/G2 Play prescription on the same original.

    Args:
        state: Current component containing the already retired original Save.

    Returns:
        A native selected-plan input whose insertion must preserve old evidence.
    """
    # This is supplied component evidence, not a truthful single rank/color
    # clue. The local insertion law must not broaden the old identity with it.
    plan = record_support.touch_only_plan(state, (0,) * 5, (0,) * 5)
    routes = plan.play_routes
    routes = records.make_play_routes(
        routes.identities.at[..., :2].set(jnp.asarray((19, 11), jnp.int8)),
        routes.alive.at[..., :2].set(True), routes.stage_identity_masks,
        routes.stage_roles, routes.candidate_ids, routes.conditional)
    return plan.replace(
        focus_card_ids=jnp.zeros((1, 2), jnp.int32),
        touched_card_ids=plan.touched_card_ids.at[0, 0].set(0),
        accepted=jnp.ones((1, 2), jnp.bool_), play_routes=routes)


@jax.jit
def _project_original_identity(bank):
    """Read semantic identity and active roles from the real local group readers.

    Args:
        bank: Original retired Save followed by the separately inserted Play.

    Returns:
        Current semantic support and active role words for original card0.
    """
    # The retired W5 still narrows identity. It contributes no useful Save duty;
    # the later broader Play remains a different original group's prescription.
    cards = jnp.asarray((0,), jnp.int32)
    raw = jnp.asarray((526336,), jnp.uint32)
    proof = jnp.zeros((1, 2), jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards, jnp.full((50,), -1, jnp.int32), raw, raw,
        jnp.zeros(1, jnp.bool_), jnp.zeros(1, jnp.bool_), proof,
        jnp.ones(1, jnp.bool_), jnp.ones(1, jnp.bool_),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0),
        jnp.uint32(1082401), provenance.card_bits(cards))
    support, dependencies = scope_records.join_clues(raw, proof, bank, 0, 0, scope)
    roles, _, _ = scope_records.project_clues(
        support, dependencies, clue_sources.empty(1), bank, 0, 0, scope)
    return support, roles


@pytest.mark.jax
def test_incoming_play_does_not_rewrite_retired_save_identity_or_origin():
    """Keep the old original identity independent of the new active Play set."""
    # The confirmed component seam is current records.insert, not an old
    # identity-only byte or a replacement routine from the archived solver.
    before = _retired_original_save()
    plan = _incoming_same_focus_play(before)
    after = records.insert(before, plan, jnp.asarray((True,)))
    assert after.capacity_overflow.tolist() == [False]
    assert after.clues.count.tolist() == [2]
    for name in ("giver", "target", "kind", "value", "touched_card_ids"):
        assert jnp.array_equal(getattr(after.clues, name)[:, 0],
                               getattr(before.clues, name)[:, 0])
    for name in ("focus_card_ids", "accepted"):
        assert jnp.array_equal(getattr(after.clues, name)[:, :, 0],
                               getattr(before.clues, name)[:, :, 0])
    saves = after.clues.save_routes
    assert saves.identities[0, :, 0, 0].tolist() == [19, 19]
    assert saves.kinds[0, :, 0, 0].tolist() == [3, 3]
    assert saves.alive[0, :, 0, 0].tolist() == [True, True]
    assert saves.retired[0, :, 0, 0].tolist() == [True, True]
    assert saves.masks[0, :, 0].tolist() == [524288, 524288]
    assert saves.active_masks[0, :, 0].tolist() == [0, 0]
    assert after.clues.play_active_masks[0, :, 1].tolist() == [526336, 526336]

    # The surviving original identity still constrains the new broader note,
    # while its retired protection cannot become a current named duty again.
    support, roles = _project_original_identity(after.clues)
    assert support.tolist() == [524288]
    assert roles[0].tolist() == [524288, 0, 0, 0, 0, 0]
