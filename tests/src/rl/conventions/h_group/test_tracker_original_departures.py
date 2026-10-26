"""Keep response membership tied to original cards through real departures."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, provenance, records, role_projection, support_lanes
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import scenario_support


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _declare_prompt_domains(scenario, rank, focus_word):
    """Align supplied original domains in the authority and stable-card ledger.

    Args:
        scenario: Real dealt boundary before the component Prompt is supplied.
        rank: Original prerequisite's successor rank.
        focus_word: Explicit focus possibilities, or its original singleton.
    """
    # Component unaries are inputs in both registries; neither prepared identity
    # deductions nor response permissions are supplied as expected outputs.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    for owner, slot, word in (
            (0, 0, 2 if rank == 2 else 33), (0, 1, 33),
            (1, 0, (1 << rank) if focus_word is None else focus_word)):
        allowed = ((bits & jnp.uint32(word)) != 0).astype(
            scenario.authority.card_knowledge.dtype)
        scenario.authority = scenario.authority.replace(card_knowledge=
            scenario.authority.card_knowledge.at[0, owner, slot].set(allowed))
        card = scenario.state.hand_card_ids[0, owner, slot]
        scenario.state = scenario.state.replace(literal_masks=
            scenario.state.literal_masks.at[0, card].set(jnp.uint32(word)))


def _original_prompt_departure_boundary(*, single_prompt_rank=None,
                                       first_identity=None, focus_word=None):
    """Supply an original Prompt beside a genuinely admitted unrelated G1.

    Args:
        single_prompt_rank: Sole original requirement rank1 or2, or retain the
            existing two-original R1 window when omitted.
        first_identity: Physical first candidate, or the original default deal.
        focus_word: Original focus possibilities, or its default singleton.

    Returns:
        Actual Alice boundary with declared original suppliers and held focus5.
    """
    # Real clue expenditures make the coming discard legal. Bob's Green clue
    # independently establishes Alice's original G1 before any declared route.
    rank = single_prompt_rank or 1
    first = 1 if rank == 2 else 5
    first = first if first_identity is None else first_identity
    scenario = scenario_support.Scenario(
        2, {0: (first, 0, 7, 10, 17),
            1: (rank, 6, 11, 16, 21)},
        draws=(0, 5, 1) if first_identity == 0 else (0, 0, 1))
    for action in (14, 12):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert int(scenario.state.clues.count[0]) == 2

    # The archived source supplies its Prompt premises directly. Keep those
    # unaries coherent in both current registries without writing result facts.
    _declare_prompt_domains(scenario, rank, focus_word)

    # The default keeps original0 then original1 before the original R2 focus.
    # Sole-source retirement controls use the same builder, never a new engine.
    bank = scenario.state.clues
    old = records.empty_play_routes((1, 2))
    candidates = (0, 1 if single_prompt_rank is None else -1)
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(rank), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1 << (rank - 1)),
        old.stage_roles.at[..., 0, 0].set(2),
        old.candidate_ids.at[..., 0, 0, :2].set(jnp.asarray(candidates, jnp.int32)),
        old.conditional)
    stored = jax.tree.map(lambda table, value: table.at[:, :, 2].set(value),
                          bank.play_routes, routes)
    bank = bank.replace(count=bank.count.at[0].set(3),
        giver=bank.giver.at[0, 2].set(0), target=bank.target.at[0, 2].set(1),
        kind=bank.kind.at[0, 2].set(1), value=bank.value.at[0, 2].set(rank),
        touched_card_ids=bank.touched_card_ids.at[0, 2, 0].set(5),
        focus_card_ids=bank.focus_card_ids.at[0, :, 2].set(5),
        accepted=bank.accepted.at[0, :, 2].set(True), play_routes=stored)
    state = scenario.state.replace(clues=bank)
    prepared = _prepare(state, scenario.authority)
    assert prepared.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return scenario


def _single_prompt_retirement_boundary(failed):
    """Select the genuine physical counterpart for each original944 control.

    Args:
        failed: Prescribed R2 fails early, or sole R1 candidate really plays Y1.

    Returns:
        The existing actual boundary with precisely one declared original source.
    """
    # Only the old component's prescribed rank and original window differ.
    # Real setup, public authority, stable-ID registry and unrelated G1 are shared.
    return _original_prompt_departure_boundary(single_prompt_rank=2 if failed else 1)


@pytest.mark.jax
def test_one_remaining_original_supplier_keeps_the_prompt_after_a_real_draw():
    """Keep original1's R1 Prompt without transferring it to the new R1 draw."""
    # Source route_storage969 supplies its original Prompt component records.
    # Only its first original leaves here; the actual replacement is also R1.
    scenario = _original_prompt_departure_boundary()
    routes = scenario.state.clues.play_routes
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.ready.role_masks[0, :, 0, 3, 0].tolist() == [1024, 1024]
    unrelated = jax.tree.map(lambda value: value[0, :, 1], routes)

    # The real discard reveals Y1 and the authority supplies a new R1. Its
    # identity cannot make it a member of the earlier two-card response window.
    selected = scenario.advance(0)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(scenario.state.revealed_identities[0, 0]) == 5
    assert int(scenario.authority.player_hands[0, 0, 4].argmax()) == 0
    assert not bool(scenario.state.literal_positive[0, 10])
    assert int(scenario.state.literal_masks[0, 10]) == (1 << 25) - 1
    assert scenario.state.ready.role_masks[0, :, 0, 0, 1].tolist() == [1, 1]
    assert scenario.state.ready.role_masks[0, :, 0, 4, 1:3].tolist() == [[0, 0]] * 2
    assert scenario.state.ready.ready_masks[0, :, 0, 4, 1:3].tolist() == [[0, 0]] * 2
    remaining = scenario.state.clues.play_routes
    assert remaining.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2
    assert remaining.alive[0, :, 2, 0].tolist() == [True, True]

    # The independently admitted G1 retains its original record and permission.
    # Removing a different original is not a reason to retire that clue too.
    assert scenario.state.ready.role_masks[0, :, 0, 2, 0].tolist() == [1024, 1024]
    actual = jax.tree.map(lambda value: value[0, :, 1], remaining)
    for before, after in zip(jax.tree.leaves(unrelated), jax.tree.leaves(actual), strict=True):
        assert before.tolist() == after.tolist()


@pytest.mark.jax
def test_wrong_successful_original_prompt_moves_to_its_next_original_candidate():
    """Advance original R1 Prompt to original1 after original0 successfully plays Y1."""
    # Source route_storage810 supplies a two-candidate Prompt component. The
    # same coherent current premise already supports the genuine departures969.
    scenario = _original_prompt_departure_boundary()
    assert scenario.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert scenario.state.ready.support_masks[0, :, 0, :2].tolist() == [[33, 33]] * 2
    routes = scenario.state.clues.play_routes
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2

    # This real play succeeds physically as Y1, rather than supplying the
    # requested R1. Publicly removing the wrong original must expose original1.
    selected = scenario.advance(5)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 0]) == 5
    assert int(scenario.authority.fireworks[0, 1].sum()) == 1
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(scenario.authority.player_hands[0, 0, 4].argmax()) == 0
    assert int(scenario.state.literal_masks[0, 10]) == (1 << 25) - 1
    assert not bool(scenario.state.literal_positive[0, 10])

    # Both observer records retain their original order and focus. The ready
    # R1 belongs to original1, while the physically matching new draw stays new.
    routes = scenario.state.clues.play_routes
    assert routes.alive[0, :, 2, 0].tolist() == [True, True]
    assert scenario.state.clues.focus_card_ids[0, :, 2].tolist() == [5, 5]
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2
    assert routes.cursor[0, :, 2, 0, 0].tolist() == [1, 1]
    assert scenario.state.ready.role_masks[0, :, 0, 0, 1].tolist() == [1, 1]
    assert scenario.state.ready.ready_masks[0, :, 0, 0, 1].tolist() == [1, 1]
    assert scenario.state.ready.role_masks[0, :, 0, 4, 1:3].tolist() == [[0, 0]] * 2
    assert scenario.state.ready.ready_masks[0, :, 0, 4, 1:3].tolist() == [[0, 0]] * 2
    assert scenario.state.ready.role_masks[0, :, 0, 2, 0].tolist() == [1024, 1024]


@pytest.mark.jax
def test_matching_public_prerequisite_completes_every_original_observer_stage():
    """Discharge both original Prompt records with the actual R1 response."""
    # This fixture retains public progress even when local readers need different
    # candidates. The real original0 now supplies R1 rather than incidental Y1.
    scenario = _original_prompt_departure_boundary(first_identity=0)
    original = scenario.state.clues.play_routes.candidate_ids[0, :, 2, 0, 0]
    selected = scenario.advance(5)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 0]) == 0
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    routes = scenario.state.clues.play_routes
    assert routes.alive[0, :, 2, 0].tolist() == [True, True]
    assert routes.done[0, :, 2, 0, 0].tolist() == [True, True]
    assert routes.fulfilled_by[0, :, 2, 0, 0].tolist() == [0, 0]
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == original.tolist()
    assert scenario.state.ready.ready_masks[0, :, 1, 0, 0].tolist() == [2, 2]
    assert scenario.state.ready.role_masks[0, :, 0, 4, 1:3].tolist() == [[0, 0]] * 2


@pytest.mark.jax
def test_wrong_prompt_progress_keeps_a_retired_observers_original_explanation():
    """Advance the public candidate without deleting a dormant focus meaning."""
    # The dormant interpretation becomes a retained observer-local
    # identity-only focus. Its original supplier window remains the same.
    scenario = _original_prompt_departure_boundary()
    routes = scenario.state.clues.play_routes
    routes = routes.replace(retired=routes.retired.at[0, 1, 2, 0].set(True))
    scenario.state = scenario.state.replace(clues=scenario.state.clues.replace(play_routes=routes))
    prepared = _prepare(scenario.state, scenario.authority)
    assert prepared.unresolved.tolist() == [False]
    scenario.state = scenario.state.replace(ready=prepared.ready)

    # The wrong original physically plays Y1. Both old windows advance, and
    # the previously retired observer record remains available as identity evidence.
    selected = scenario.advance(5)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 0]) == 5
    routes = scenario.state.clues.play_routes
    assert routes.alive[0, :, 2, 0].tolist() == [True, True]
    assert routes.retired[0, :, 2, 0].tolist() == [False, True]
    assert routes.cursor[0, :, 2, 0, 0].tolist() == [1, 1]
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2
    assert scenario.state.clues.focus_card_ids[0, :, 2].tolist() == [5, 5]


@pytest.mark.jax
def test_public_focus_reveal_removes_only_its_incompatible_local_explanation():
    """Condition native observer-local R2/Y2 meanings on the actual R2 reveal."""
    # This fixture independently supplies its two observer hypotheses. Use the
    # same original pair and genuine physical events, without a variant bank.
    scenario = _original_prompt_departure_boundary(focus_word=66)
    bank = scenario.state.clues
    old = jax.tree.map(lambda value: value[:, :, 2], bank.play_routes)
    routes = records.make_play_routes(
        old.identities.at[0, 1, 0].set(6), old.alive,
        old.stage_identity_masks.at[0, 1, 0, 0].set(1 << 5),
        old.stage_roles, old.candidate_ids, old.conditional)
    retained = jax.tree.map(lambda table, value: table.at[:, :, 2].set(value),
                            bank.play_routes, routes)
    scenario.state = scenario.state.replace(clues=bank.replace(play_routes=retained))
    prepared = _prepare(scenario.state, scenario.authority)
    assert prepared.unresolved.tolist() == [False]
    scenario.state = scenario.state.replace(ready=prepared.ready)
    assert scenario.state.clues.play_routes.alive[0, :, 2, 0].tolist() == [True, True]

    # Alice really plays Y1; Bob then reveals the same R2 focus in a failed
    # play. Public truth conditions each old meaning even without trusted play.
    for action in (5, 5):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 5]) == 1
    assert int(scenario.authority.discard_pile[0, :, 0, 1].sum()) == 1
    bank = scenario.state.clues
    assert bank.play_routes.alive[0, :, 2, 0].tolist() == [True, False]
    assert bank.play_routes.retired[0, :, 2, 0].tolist() == [True, True]
    assert bank.focus_card_ids[0, :, 2].tolist() == [5, 5]
    assert scenario.state.ready.role_masks[0, :, 0, 2, 0].tolist() == [1024, 1024]


@pytest.mark.jax
@pytest.mark.parametrize("failed", (True, False),
                         ids=("failed-future-r2", "exhausted-wrong-y1"))
def test_failed_or_exhausted_original_prompt_ends_without_appointing_its_draw(failed):
    """End a sole original Prompt after a real failure or wrong successful play.

    Args:
        failed: Premature R2 really fails, or the only R1 candidate reveals Y1.
    """
    # Source route_storage944 supplied its old Prompt directly. Its failed R1
    # on an empty Red stack was unreachable; a premature R2 earns that failure.
    scenario = _single_prompt_retirement_boundary(failed)
    reply, focus = (2, 4) if failed else (1, 2)
    assert scenario.state.ready.role_masks[0, :, 0, 0, 1].tolist() == [reply] * 2
    # The old unit supplied no observer-level focus report. Bob can already
    # see the wrong Y1, while Alice still believes her declared R1 hypothesis.
    expected_focus = [4, 4] if failed else [2, 0]
    assert scenario.state.ready.role_masks[0, :, 1, 0, 0].tolist() == expected_focus
    assert scenario.state.clues.play_routes.candidate_ids[0, :, 2, 0, 0].tolist() == [
        [0, -1, -1, -1, -1]] * 2
    lives = int(scenario.authority.life_tokens.sum())
    preview = scenario.evaluate((5,))

    # The authority owns both outcomes. Removing original0 then introduces a
    # fresh R1 draw, never the departed card's original supplier membership.
    selected = scenario.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 0]) == (1 if failed else 5)
    assert int(scenario.authority.life_tokens.sum()) == lives - int(failed)
    assert int(scenario.authority.fireworks[0, 0].sum()) == 0
    assert int(scenario.authority.fireworks[0, 1].sum()) == int(not failed)
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 10]
    assert int(scenario.authority.player_hands[0, 0, 4].argmax()) == 0
    assert not bool(scenario.state.literal_positive[0, 10])

    # Retire the exhausted duty, while preserving original geometry and the
    # unrelated genuine G1. The held focus keeps its separate literal identity.
    assert scenario.state.clues.play_routes.alive[0, :, 2, 0].tolist() == [False, False]
    assert scenario.state.clues.focus_card_ids[0, :, 2].tolist() == [5, 5]
    assert int(scenario.state.literal_masks[0, 5]) == focus
    assert scenario.state.ready.role_masks[0, :, 0, :, 1].tolist() == [[0] * 5] * 2
    assert scenario.state.ready.ready_masks[0, :, 0, :, 1].tolist() == [[0] * 5] * 2
    assert scenario.state.ready.role_masks[0, :, 1, 0, 0].tolist() == [0, 0]
    assert scenario.state.ready.role_masks[0, :, 0, 2, 0].tolist() == [1024, 1024]


@pytest.mark.jax
def test_matching_draws_cannot_keep_a_prompt_after_both_originals_depart():
    """End the original Prompt when only its two matching replacement draws remain."""
    # The second control removes exactly original0 and original1.
    # A legal White filler returns Alice's turn without touching the old G1.
    scenario = _original_prompt_departure_boundary()
    unrelated = jax.tree.map(lambda value: value[0, :, 1],
                              scenario.state.clues.play_routes)
    for action in (0, 13, 0):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [2, 3, 4, 10, 11]
    assert scenario.state.revealed_identities[0, (0, 1)].tolist() == [5, 0]
    assert scenario.authority.player_hands[0, 0, 3:].reshape((2, 25)).argmax(-1).tolist() == [0, 0]
    assert scenario.state.literal_positive[0, (10, 11)].tolist() == [False, False]

    # The current note producer cannot substitute either new R1 for an absent
    # original. Retaining an old record is separate from granting a live reply.
    assert scenario.state.ready.role_masks[0, :, 0, :, 1].tolist() == [[0] * 5] * 2
    assert scenario.state.ready.ready_masks[0, :, 0, :, 1].tolist() == [[0] * 5] * 2
    assert scenario.state.ready.role_masks[0, :, 1, 0, 0].tolist() == [0, 0]
    routes = scenario.state.clues.play_routes
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2
    inspection = scenario.inspect_cards()
    assert bool(inspection.complete.card_notes.all())
    assert inspection.card_note_masks[0, 0, :, CardNoteKind.PROMPT].tolist() == [0] * 5

    # Only the connection whose original suppliers left loses its categories.
    # The genuinely admitted G1 still belongs to its surviving original3.
    assert int(scenario.state.hand_card_ids[0, 0, 1]) == 3
    assert scenario.state.ready.role_masks[0, :, 0, 1, 0].tolist() == [1024, 1024]
    actual = jax.tree.map(lambda value: value[0, :, 1], routes)
    for before, after in zip(jax.tree.leaves(unrelated), jax.tree.leaves(actual), strict=True):
        assert before.tolist() == after.tolist()


@pytest.mark.jax
def test_departed_original_focus_ends_its_prompt_without_retiring_the_other_clue():
    """Check the focus-gone contract after the actual R2 discard."""
    # The third control removes only focus5, keeping both suppliers.
    # The real repeat Blue clue spends a token and hands Bob his discard turn.
    scenario = _original_prompt_departure_boundary()
    unrelated = jax.tree.map(lambda value: value[0, :, 1],
                              scenario.state.clues.play_routes)
    fields = ("record_ids", "stage_identity_masks", "stage_roles", "candidate_ids",
              "candidate_enabled", "cursor", "done", "conditional", "stage_retired", "fulfilled_by")
    geometry = {name: getattr(scenario.state.clues.play_routes, name)[0, :, 2]
                for name in fields}
    for action in (14, 0):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0, :2].tolist() == [0, 1]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 10]
    assert int(scenario.state.revealed_identities[0, 5]) == 1
    assert int(scenario.authority.player_hands[0, 1, 4].argmax()) == 0
    assert not bool(scenario.state.literal_positive[0, 10])
    routes = scenario.state.clues.play_routes
    assert routes.retired[0, :, 2, 0].tolist() == [True, True]
    assert routes.candidate_ids[0, :, 2, 0, 0].tolist() == [[0, 1, -1, -1, -1]] * 2

    # This is the archived expectation, not an assumption about current policy.
    # Keep a genuine mismatch visible if a departed focus retains its suppliers.
    assert scenario.state.ready.role_masks[0, :, 0, :2, 1].tolist() == [[0, 0]] * 2
    assert scenario.state.ready.role_masks[0, :, 1, :, 0].tolist() == [[0] * 5] * 2
    assert scenario.state.ready.role_masks[0, :, 1, 4, 1:3].tolist() == [[0, 0]] * 2
    inspection = scenario.inspect_cards()
    assert bool(inspection.complete.card_notes.all())
    assert inspection.card_note_masks[0, 0, :2, CardNoteKind.PROMPT].tolist() == [0, 0]
    assert scenario.state.ready.role_masks[0, :, 0, 3, 0].tolist() == [1024, 1024]

    # Publicly removing the wrong original still selects the other R1 through
    # the old identity relationship. Ending its duty must not erase that proof.
    selected = scenario.advance(0)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, 11]
    assert int(scenario.state.revealed_identities[0, 0]) == 5
    assert scenario.state.ready.grounded_masks[0, :, 0, 0].tolist() == [33, 33]
    assert scenario.state.ready.support_masks[0, :, 0, 0].tolist() == [1, 1]
    assert scenario.state.ready.role_masks[0, :, 0, 0, 1:3].tolist() == [[0, 0]] * 2
    assert scenario.state.ready.role_masks[0, :, 0, 4, 1:3].tolist() == [[0, 0]] * 2
    assert int(scenario.authority.player_hands[0, 0, 4].argmax()) == 0
    assert not bool(scenario.state.literal_positive[0, 11])
    assert int(scenario.state.literal_masks[0, 11]) == (1 << 25) - 1
    routes = scenario.state.clues.play_routes
    for name, expected in geometry.items():
        assert getattr(routes, name)[0, :, 2].tolist() == expected.tolist()
    assert scenario.state.ready.role_masks[0, :, 0, 2, 0].tolist() == [1024, 1024]
    actual = jax.tree.map(lambda value: value[0, :, 1], routes)
    for before, after in zip(jax.tree.leaves(unrelated), jax.tree.leaves(actual), strict=True):
        assert before.tolist() == after.tolist()


@pytest.mark.jax
@pytest.mark.parametrize("focus_held", (True, False), ids=("held-focus", "departed-focus"))
def test_only_a_held_focus_publishes_the_original_conditional_response_pair(focus_held):
    """End a deferred reply condition while preserving its original identity lane.

    Args:
        focus_held: Keep original R2 focus5, or give its actual public R2 reveal.
    """
    # These are declared current component premises. The public departure above
    # separately earns the event; this control isolates its conditional window.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(1), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(1),
        empty.stage_roles.at[0, 0].set(3),
        empty.candidate_ids.at[0, 0, :2].set(jnp.asarray((0, 1), jnp.int32)),
        empty.conditional.at[0, 0].set(True))
    saves = records.empty_save_routes(())
    cards = jnp.asarray((0, 1, 5 if focus_held else -1), jnp.int32)
    words = jnp.asarray((33, 33, 2 if focus_held else 0), jnp.uint32)
    revealed = jnp.full(50, -1, jnp.int32).at[5].set(-1 if focus_held else 1)
    capacities = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32)
    capacities = capacities.at[1].set(2 if focus_held else 1)
    strong = jnp.asarray((False, False, focus_held), jnp.bool_)
    playable = jnp.uint32(sum(1 << identity for identity in range(0, 25, 5)))
    views = support_lanes.group_views(
        routes, saves, 5, cards, revealed, words, provenance.card_bits(cards),
        strong, cards >= 0, capacities, jnp.uint32(0), playable)
    assert views.possible.tolist() == [True] + [False] * 9
    assert views.domains[0, :2].tolist() == [33, 33]
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    assert shared[:2].tolist() == [33, 33]

    # Only the live duty projection changes. Public focus evidence still makes
    # the original R2 lane possible, with exactly the same original suppliers.
    windows = jnp.broadcast_to(words, views.domains.shape)
    actual = role_projection.group_condition_words(
        routes, saves, 5, cards, shared, views.domains, views.possible, windows, jnp.uint32(0))
    expected = [[0, 0, 0], [1 if focus_held else 0, 0, 0], [0, 0, 0]]
    assert actual.tolist() == expected
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, -1, -1, -1]
    assert not bool(routes.done[0, 0])
    assert not bool(routes.stage_retired[0, 0])
