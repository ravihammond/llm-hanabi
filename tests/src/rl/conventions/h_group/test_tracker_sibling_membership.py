"""Keep original sibling obligations local to their accepted clue group."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle


def _original_sibling_reader():
    """Declare three concealed originals after one public Yellow1 completion.

    Returns:
        Current local readers with independently counted remaining physical copies.
    """
    # This historical component supplies domains, rather than a played deal.
    # Original3 has left with Y1; focus0 and unrelated focus2 can each still be Y2.
    cards = jnp.arange(3, dtype=jnp.int32)
    words = jnp.asarray((66, 1, 64), jnp.uint32)
    counts = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[5].add(-1)
    return scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32).at[3].set(5),
        raw=words, ground=words, positive=jnp.zeros(3, jnp.uint32),
        strong=jnp.zeros(3, jnp.bool_),
        original_dependencies=jnp.zeros((3, 2), jnp.uint32),
        hidden=jnp.ones(3, jnp.bool_), owned=jnp.ones(3, jnp.bool_),
        capacity=counts, dead=jnp.uint32(32),
        playable=jnp.uint32(1 | 64 | 1024 | 32768 | 1048576),
        bits=provenance.card_bits(cards))


def _original_sibling_membership_scope(control):
    """Declare the same original payload for accepting and rejecting observers.

    Args:
        control: Pending, completed, inactive, separate-focus or withdrawn membership.

    Returns:
        Native clue records and their immutable three-original reader context.
    """
    # Red2 waits on original1's Red1. The completed Yellow interpretation keeps
    # original3's identity and progress, even after its response duty has ended.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    identities = old.identities.at[0, :, 0, 0].set(1)
    alive = old.alive.at[0, :, 0, 0].set(True)
    masks = old.stage_identity_masks.at[0, :, 0, 0, 0].set(1)
    roles = old.stage_roles.at[0, :, 0, 0, 0].set(3)
    candidates = old.candidate_ids.at[0, :, 0, 0, 0, 0].set(1)
    group = int(control == "different_focus")
    lane = 0 if group else 1
    if control != "pending":
        identities = identities.at[0, :, group, lane].set(6)
        alive = alive.at[0, :, group, lane].set(True)
        masks = masks.at[0, :, group, lane, 0].set(32)
        roles = roles.at[0, :, group, lane, 0].set(1)
        candidates = candidates.at[0, :, group, lane, 0, 0].set(3)
    routes = records.make_play_routes(
        identities, alive, masks, roles, candidates, old.conditional)
    if control != "pending":
        routes = routes.replace(
            done=routes.done.at[0, :, group, lane, 0].set(True),
            stage_retired=routes.stage_retired.at[0, :, group, lane, 0].set(True),
            fulfilled_by=routes.fulfilled_by.at[0, :, group, lane, 0].set(3))
    if control == "inactive":
        routes = routes.replace(alive=routes.alive.at[0, :, 0, 1].set(False))
    if control == "source_withdrawn":
        routes = routes.replace(
            candidate_enabled=routes.candidate_enabled.at[0, :, 0, 0, 0].set(0))

    # A different focus is a separate current group. Observer1 retains exactly
    # the same nonempty records, but the original clue was not accepted there.
    focus = bank.focus_card_ids.at[0, :, 0].set(0)
    accepted = bank.accepted.at[0, 0, 0].set(True)
    if group:
        focus = focus.at[0, :, 1].set(2)
        accepted = accepted.at[0, 0, 1].set(True)
    bank = bank.replace(
        count=bank.count.at[0].set(1 + group),
        giver=bank.giver.at[0, :1 + group].set(1),
        target=bank.target.at[0, :1 + group].set(0),
        focus_card_ids=focus, accepted=accepted, play_routes=routes)
    return bank, _original_sibling_reader()


def _assert_original_sibling_geometry(bank, scope, control):
    """Check original membership and public completion before reading any law.

    Args:
        bank: Declared native observer-specific clue records.
        scope: Original concealed cards and public identity readers.
        control: Original sibling progress or membership variation.

    Returns:
        Main-group Play routes, Save routes and its original focus ID.
    """
    # These premises distinguish a completed original from a missing payload.
    assert scope.cards.tolist() == [0, 1, 2]
    assert scope.raw.tolist() == scope.ground.tolist() == [66, 1, 64]
    assert int(scope.revealed[3]) == 5
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    assert int(focus) == 0 and bool(accepted)
    assert routes.candidate_ids[0, 0].tolist() == [1, -1, -1, -1, -1]
    assert int(routes.candidate_enabled[0, 0]) == int(control != "source_withdrawn")
    assert not bool(routes.done[0, 0])
    if control != "pending":
        group = int(control == "different_focus")
        lane = 0 if group else 1
        completed, _, sibling_focus, _ = scope_records.group_at(bank, 0, 0, group)
        assert int(sibling_focus) == (2 if group else 0)
        assert int(completed.identities[lane]) == 6
        assert bool(completed.done[lane, 0]) and bool(completed.stage_retired[lane, 0])
        assert int(completed.candidate_ids[lane, 0, 0]) == 3
        assert int(completed.fulfilled_by[lane, 0]) == 3
        assert bool(completed.alive[lane]) is (control != "inactive")
    for leaf in jax.tree.leaves(bank.play_routes):
        np.testing.assert_array_equal(leaf[0, 0], leaf[0, 1])
    return routes, saves, focus


@pytest.mark.jax
@pytest.mark.parametrize(
    ("control", "focus_word", "supplier_word", "possible"),
    (
        ("pending", 2, 1, (True, False)),
        ("completed", 66, 0, (True, True)),
        ("inactive", 2, 1, (True, False)),
        ("different_focus", 2, 1, (True, False)),
        ("source_withdrawn", 64, 0, (False, True)),
    ),
)
def test_original_sibling_membership_preserves_only_live_group_obligations(
        control, focus_word, supplier_word, possible):
    """Read pending duties without borrowing completed or unrelated membership.

    Args:
        control: Original pending, completed, inactive, different-focus or omitted law.
        focus_word: Independently worked R2, R2|Y2 or Y2 focus consequence.
        supplier_word: Required original supplier's R1 Finesse and response word.
        possible: Expected first two compatible alternatives of the main group.
    """
    # Sources: fixed-revision choice_counts180/271. Their representation and
    # complete-product assertions are retired. One native R2 interpretation
    # waits for original1; a completed Y2 sibling has already used original3.
    # The old omitted-source control withdraws eligibility, retaining its ID.
    bank, scope = _original_sibling_membership_scope(control)
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(bank)]
    routes, saves, focus = _assert_original_sibling_geometry(bank, scope, control)
    local = scope_records.views(routes, saves, focus, scope.raw,
                                scope.original_dependencies, scope)
    assert local.possible[:2].tolist() == list(possible)
    assert not bool(local.possible[2:].any())

    # A completed same-focus sibling remains an alternative but supplies no
    # pending duty. Moving it to another focus must not cancel this group's R1.
    support, proof, sources = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, jnp.int32(0), jnp.int32(0), scope)
    roles, ready, _ = scope_records.project_clues(
        support, proof, sources, bank, jnp.int32(0), jnp.int32(0), scope)
    assert support.tolist() == [focus_word, 1, 64]
    assert int(roles[0, 0]) == focus_word
    assert int(roles[1, 2]) == int(ready[1, 2]) == supplier_word

    # Observer1 receives the same nonempty original payload without acceptance.
    # It must retain literal domains and gain neither roles nor response duties.
    other, evidence, certificates = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, jnp.int32(0), jnp.int32(1), scope)
    other_roles, other_ready, _ = scope_records.project_clues(
        other, evidence, certificates, bank, jnp.int32(0), jnp.int32(1), scope)
    assert other.tolist() == scope.raw.tolist()
    assert not bool(other_roles.any()) and not bool(other_ready.any())
    for before, after in zip(original, jax.tree.leaves(bank), strict=True):
        np.testing.assert_array_equal(before, after)


def _original_unsupported_singleton_group():
    """Keep accepted R2/Y2 meanings beside the source's three known identities.

    Returns:
        Declared current records and independently feasible singleton readers.
    """
    # Reuse the original pending/completed sibling geometry. Both focus
    # meanings now contradict actual unary R1, without deactivating the group.
    bank, scope = _original_sibling_membership_scope("completed")
    words = jnp.asarray((1, 2, 64), jnp.uint32)
    return bank, scope._replace(
        raw=words, ground=words, positive=words,
        strong=jnp.ones(3, jnp.bool_))


@pytest.mark.jax
def test_singleton_cards_cannot_create_a_role_from_an_unsupported_original_group():
    """Keep every card known without treating a missing explanation as a duty."""
    # Source route_implications150 forbids the all-singletons shortcut. These
    # supplied current records remain accepted, but neither meaning fits focus0.
    bank, scope = _original_unsupported_singleton_group()
    assert scope.cards.tolist() == [0, 1, 2]
    assert scope.raw.tolist() == scope.ground.tolist() == [1, 2, 64]
    assert scope.positive.tolist() == [1, 2, 64]
    assert scope.strong.tolist() == [True] * 3
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    assert bool(accepted) and int(focus) == 0
    assert routes.alive[:2].tolist() == [True, True]
    assert routes.identities[:2].tolist() == [1, 6]
    oracle = matching_oracle.support(
        (1, 2, 64), tuple(scope.hidden.tolist()), tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks == (1, 2, 64)

    # Ordinary singleton knowledge is sound. The actual local reader still
    # needs a compatible original meaning before it may publish a named role.
    local = scope_records.views(routes, saves, focus, scope.raw,
                                scope.original_dependencies, scope)
    assert not bool(local.possible.any())
    support, proof, sources = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, jnp.int32(0), jnp.int32(0), scope)
    roles, ready, _ = scope_records.project_clues(
        support, proof, sources, bank, jnp.int32(0), jnp.int32(0), scope)
    assert support.tolist() == [1, 2, 64]
    assert roles.tolist() == [[0] * 6] * 3
    assert ready.tolist() == [[0] * 3] * 3
    assert scope.raw.tolist() == [1, 2, 64]
