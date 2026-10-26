"""Project distinct original response categories from compatible local meanings."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import scenario_support


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _distinct_role_boundary():
    """Supply compatible original Prompt and Finesse alternatives as records.

    Returns:
        Current component scenario with actual producer-generated card facts.
    """
    # The source supplied role storage rather than a public admission history.
    # Preserve that seam with a real deal and two possible local meanings.
    scenario = scenario_support.Scenario(
        2, {0: (0, 2, 7, 12, 1), 1: (5, 10, 15, 20, 21)})
    slots = jnp.asarray((0, 4), jnp.int32)
    words = jnp.asarray((33, 66), jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    allowed = ((words[:, None] & bits) != 0).astype(
        scenario.authority.card_knowledge.dtype)
    scenario.authority = scenario.authority.replace(
        card_knowledge=scenario.authority.card_knowledge.at[0, 0, slots].set(allowed))
    state = scenario.state.replace(literal_masks=scenario.state.literal_masks.at[
        0, slots].set(words))

    # Either original0 supplies R1 before R2, or that same original supplies
    # Y1 before Y2. Their different response kinds never become two conjoined
    # requirements on a single physical card.
    bank = state.clues
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[0, :, 0, :2].set(True),
        old.stage_identity_masks.at[0, :, 0, :2, 0].set(jnp.asarray((1, 32), jnp.uint32)),
        old.stage_roles.at[0, :, 0, :2, 0].set(jnp.asarray((2, 3), jnp.uint8)),
        old.candidate_ids.at[0, :, 0, :2, 0, 0].set(0), old.conditional)
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0), kind=bank.kind.at[0, 0].set(1),
        value=bank.value.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(4),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(4),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=routes)
    state = state.replace(clues=bank)

    # Only the production calculation publishes roles, support and readiness.
    result = _prepare(state, scenario.authority)
    assert result.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario


@pytest.mark.jax
def test_prompt_red_one_and_finesse_yellow_one_keep_separate_public_notes():
    """Keep the same original card's Prompt R1 and Finesse Y1 notes separate."""
    # Source route_storage355 supplies its original role records directly.
    # Two compatible meanings within one group replace its storage-only rows;
    # this component does not claim that public clues admitted those premises.
    scenario = _distinct_role_boundary()
    routes = scenario.state.clues.play_routes
    assert routes.identities[0, 0, 0, :2].tolist() == [1, 6]
    assert routes.stage_roles[0, 0, 0, :2, 0].tolist() == [2, 3]
    assert routes.stage_identity_masks[0, 0, 0, :2, 0].tolist() == [1, 32]
    assert routes.candidate_ids[0, 0, 0, :2, 0, 0].tolist() == [0, 0]
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 33
    assert int(scenario.state.ready.support_masks[0, 0, 0, 4]) == 66

    # The actual canonical producer reads the original alternatives. Expected
    # note masks are asserted only here, never installed in cached card facts.
    inspection = scenario.inspect_cards()
    notes = inspection.card_note_masks[0, 0, 0]
    assert bool(inspection.complete.card_notes[0, 0, 0].all())
    assert int(notes[CardNoteKind.PROMPT]) == 1
    assert int(notes[CardNoteKind.FINESSE]) == 32
    assert int(notes[CardNoteKind.PROMPT] & notes[CardNoteKind.FINESSE]) == 0
