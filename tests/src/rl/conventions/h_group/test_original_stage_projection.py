"""Read ordered original duties without visiting combinations of clue groups."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    clue_sources, provenance, records, role_projection, scope_records, support_lanes)
from rl.conventions.h_group.game_topology import Topology


_project_original_clues = jax.jit(scope_records.project_clues, static_argnames=("diagnostics",))


def _ordered_stage_records(case, conditional):
    """Declare the original stage hole without supplying resulting role words.

    Args:
        case: Original inactive, completed or unfinished stage control.
        conditional: Require each sole original's deferred reader window.

    Returns:
        One current original group, its stable IDs and independent exact readers.
    """
    # The empty stage1 separates the first Prompt from later Play and Finesse.
    # No candidate index, stage cursor or record ID is compacted around the hole.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(20),
        empty.alive.at[0].set(case != "inactive"),
        empty.stage_identity_masks.at[0].set(jnp.asarray((1, 0, 32, 1024), jnp.uint32)),
        empty.stage_roles.at[0].set(jnp.asarray((2, 0, 1, 3), jnp.uint8)),
        empty.candidate_ids.at[0, (0, 2, 3), 0].set(jnp.asarray((1, 2, 3))),
        empty.conditional.at[0, (0, 2, 3)].set(conditional))
    routes = routes.replace(done=routes.done.at[0].set(case == "finished"))
    return routes, jnp.arange(4, dtype=jnp.int32), jnp.asarray(
        (1048576, 1, 32, 1024), jnp.uint32)


def _candidate_geometry_records(case):
    """Declare repeated original positions without duplicating a physical card.

    Args:
        case: Original, repeated, retained-window or high-card geometry control.

    Returns:
        Current original Prompt records and independent readers including a hole.
    """
    # Absent positions stay minus1, while ID49 still denotes exactly one source.
    # Passing the first repeated position keeps the second original position.
    source = 49 if case == "high_card" else 1
    candidates = (source, -1, -1, -1, -1) if case == "original" else (
        source, source, -1, -1, -1)
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(20), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(1),
        empty.stage_roles.at[0, 0].set(2),
        empty.candidate_ids.at[0, 0].set(jnp.asarray(candidates)), empty.conditional)
    routes = routes.replace(cursor=routes.cursor.at[0, 0].set(case == "window"))
    return routes, jnp.asarray((0, source, 2, -1), jnp.int32), jnp.asarray(
        (1048576, 1, 32, 0), jnp.uint32)


def _focus_alternative_records(case):
    """Declare two local focus choices without changing an unrelated original.

    Args:
        case: Add the source's unfinished Prompt in the connected control.

    Returns:
        Original R1/R2 interpretations, current IDs and independent card words.
    """
    # Both alternatives belong to one original clue. The extra Y1 original has
    # no role in this group and must keep its own identity without a new duty.
    empty = records.empty_play_routes(())
    connected = case == "connected"
    routes = records.make_play_routes(
        empty.identities.at[:2].set(jnp.asarray((0, 1), jnp.int8)),
        empty.alive.at[:2].set(True),
        empty.stage_identity_masks.at[1, 0].set(int(connected)),
        empty.stage_roles.at[1, 0].set(2 if connected else 0),
        empty.candidate_ids.at[1, 0, 0].set(1 if connected else -1), empty.conditional)
    return routes, jnp.arange(3, dtype=jnp.int32), jnp.asarray((3, 1, 32), jnp.uint32)


def _projection_scope():
    """Declare exact independent card readers for two local original groups.

    Returns:
        Current numerical scope and empty independently qualified source records.
    """
    # This is a supplied component frame, without a claim of public admission.
    # All five original Ones fit the ordinary standard physical-copy capacities.
    cards = jnp.arange(5, dtype=jnp.int32)
    words = jnp.asarray((1048576, 1, 32, 1024, 32768), jnp.uint32)
    zeros = jnp.zeros(5, jnp.uint32)
    evidence = jnp.zeros((5, 2), jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words, zeros,
        jnp.zeros(5, jnp.bool_), evidence, jnp.ones(5, jnp.bool_),
        jnp.ones(5, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32(0), jnp.uint32(1082401), provenance.card_bits(cards))
    return scope, clue_sources.SourceProofs(zeros, evidence, evidence, zeros != 0)


def _original_projection_boundary(conditional):
    """Retain two independent groups instead of preparing a complete world.

    Args:
        conditional: Read the first group's stages through deferred windows.

    Returns:
        Original component bank, exact reader scope and empty source premises.
    """
    # The first group supplies the earlier ordered-hole fixture. An independent
    # W1 focus must survive when only that first group's acceptance is removed.
    ordered, _, _ = _ordered_stage_records("ordered_holes", conditional)
    empty = records.empty_play_routes(())
    white = records.make_play_routes(
        empty.identities.at[0].set(15), empty.alive.at[0].set(True),
        empty.stage_identity_masks, empty.stage_roles, empty.candidate_ids,
        empty.conditional)
    bank = records.empty(1, Topology.standard(2))
    routes = jax.tree.map(
        lambda old, first, second: old.at[0, 0, 0].set(first).at[0, 0, 1].set(second),
        bank.play_routes, ordered, white)
    bank = bank.replace(count=bank.count.at[0].set(2),
        accepted=bank.accepted.at[0, 0, :2].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, :2].set(jnp.asarray((0, 4))),
        play_routes=routes)
    scope, sources = _projection_scope()
    return bank, scope, sources


def _changed_projection_bank(bank, change):
    """Supply one changed boundary while preserving its original clue geometry.

    Args:
        bank: Immutable original two-group component premises.
        change: Remove the first group, disable both, or complete original stages.

    Returns:
        New current records without mutating the earlier boundary.
    """
    # These progress fields are explicit component premises.
    # Actual public completion and departure histories have separate lifecycle tests.
    if change == "removed":
        return bank.replace(accepted=bank.accepted.at[0, 0, 0].set(False))
    if change == "inactive":
        return bank.replace(accepted=jnp.zeros_like(bank.accepted))
    routes = bank.play_routes
    routes = routes.replace(done=routes.done.at[0, 0, 0, 0].set(True),
        fulfilled_by=routes.fulfilled_by.at[0, 0, 0, 0].set(jnp.asarray((1, -1, 2, 3))))
    return bank.replace(play_routes=routes)


def _sparse_original_clues(active_rows):
    """Declare populated original rows behind sparse observer acceptances.

    Args:
        active_rows: Original group coordinates accepted by the forward observer.

    Returns:
        Full current clue bank, declared reader frame and empty source premises.
    """
    # Inactive rows retain plausible payloads and cursor1. The second observer
    # reads reversed original positions; neither reader may compact their IDs.
    bank = records.empty(1, Topology.standard(3))
    old = bank.play_routes
    rows = jnp.arange(64)
    roles = old.stage_roles.at[..., 0, 0].set((rows[None, None] % 3 + 1).astype(jnp.uint8))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(1), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(3), roles,
        old.candidate_ids.at[..., 0, 0, :2].set(jnp.asarray((2, 1))), old.conditional)
    done = jnp.broadcast_to(rows[None, None] % 3 == 2, routes.done[..., 0, 0].shape)
    routes = routes.replace(cursor=routes.cursor.at[..., 0, 0].set(1),
        done=routes.done.at[..., 0, 0].set(done),
        fulfilled_by=routes.fulfilled_by.at[..., 0, 0].set(jnp.where(done, 1, -1)))
    saves = records.make_save_routes(
        bank.save_routes.identities.at[..., 0].set(1),
        bank.save_routes.kinds.at[..., 0].set(4),
        bank.save_routes.alive.at[..., 0].set(True))
    accepted = bank.accepted
    for row in active_rows:
        accepted = accepted.at[0, 0, row].set(True).at[0, 2, row].set(True)
        accepted = accepted.at[0, 1, 63 - row].set(True)
    bank = bank.replace(count=bank.count.at[0].set(64), accepted=accepted,
        focus_card_ids=jnp.zeros_like(bank.focus_card_ids),
        play_routes=routes, save_routes=saves)
    scope, sources = _projection_scope()
    words = scope.raw.at[0].set(2).at[1].set(3)
    return bank, scope._replace(raw=words, ground=words), sources


@pytest.mark.jax
@pytest.mark.parametrize("case", ("inactive", "finished", "ordered_holes"))
@pytest.mark.parametrize("conditional", (False, True))
def test_original_stage_holes_keep_only_the_first_unfinished_reply(case, conditional):
    """Keep original stage ordering in active, empty and completed component rows.

    Args:
        case: Inactive, completed or ordered-hole supplier-stage control.
        conditional: Read the same sole originals through deferred windows.
    """
    # This declared group tests reading its supplied stages, not admitting the
    # unusual cross-colour connection through a genuine public clue history.
    routes, cards, support = _ordered_stage_records(case, conditional)
    saves = records.empty_save_routes(())
    domains = jnp.broadcast_to(support, (10, 4))
    possible = jnp.concatenate((routes.alive, saves.alive))
    roles, ready = role_projection.group_laws(
        routes, saves, 0, cards, support, domains, possible, domains,
        jnp.uint32(1082401))

    # A hole at stage1 cannot hide later named duties or let them respond before
    # original1. Completing every stage leaves only the original focus's Play.
    expected_roles = [[1048576, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                      [32, 0, 0, 0, 0, 0], [0, 0, 1024, 0, 0, 0]]
    expected_ready = [[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]
    if case == "inactive":
        expected_roles, expected_ready = [[0] * 6] * 4, [[0] * 3] * 4
    if case == "finished":
        expected_roles = [[1048576, 0, 0, 0, 0, 0]] + [[0] * 6] * 3
        expected_ready = [[1048576, 0, 0]] + [[0] * 3] * 3
    assert roles.tolist() == expected_roles
    assert ready.tolist() == expected_ready


@pytest.mark.jax
@pytest.mark.parametrize("case", ("original", "duplicates", "window", "high_card"))
def test_original_supplier_positions_survive_duplicates_holes_and_high_ids(case):
    """Read original supplier membership without relying on old hand bit layouts.

    Args:
        case: The original, repeated, cursor-window or ID49 control.
    """
    # The current record supplies IDs and enabled original positions. Repeating
    # an ID cannot create a second card or grant an absent position a response.
    routes, cards, support = _candidate_geometry_records(case)
    original_ids = routes.candidate_ids.tolist()
    domains = jnp.broadcast_to(support, (10, 4))
    possible = jnp.asarray((True,) + (False,) * 9)
    roles, ready = role_projection.group_laws(
        routes, records.empty_save_routes(()), 0, cards, support, domains,
        possible, domains, jnp.uint32(1082401))

    assert cards.tolist() == [0, 49 if case == "high_card" else 1, 2, -1]
    assert original_ids[0][0] == ([1, -1, -1, -1, -1] if case == "original"
                                else [49, 49, -1, -1, -1] if case == "high_card"
                                else [1, 1, -1, -1, -1])
    assert int(routes.candidate_enabled[0, 0]) == (1 if case == "original" else 3)
    assert int(routes.cursor[0, 0]) == int(case == "window")
    assert roles.tolist() == [[1048576, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                              [0] * 6, [0] * 6]
    assert ready.tolist() == [[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]
    assert routes.candidate_ids.tolist() == original_ids


@pytest.mark.jax
@pytest.mark.parametrize("case", ("connected", "whole", "partial", "partial_later"))
def test_original_focus_union_tracks_only_its_remaining_local_alternatives(case):
    """Keep complete and partial original focus unions without selecting a world.

    Args:
        case: The connected, complete or two distinct partial controls.
    """
    # Both former cache-preparation paths now enter this single immutable group
    # reader. Its expectations are the source's worked R1/R2 union words.
    original, cards, support = _focus_alternative_records(case)
    selections = (((True, False), 1), ((False, True), 2))
    if case == "partial":
        selections = (((True, True), 3), ((False, True), 2))
    if case == "partial_later":
        selections = selections[:1]

    for members, expected in selections:
        selected = original.replace(alive=original.alive.at[:2].set(jnp.asarray(members)))
        local = support_lanes.group_views(
            selected, records.empty_save_routes(()), 0, cards,
            jnp.full(50, -1, jnp.int32), support,
            jnp.zeros((3, 2), jnp.uint32), jnp.zeros(3, jnp.bool_),
            jnp.ones(3, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
            jnp.uint32(0), jnp.uint32(1082401))
        shared = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
        assert shared.tolist() == [expected, 1, 32]
        roles, _ = role_projection.group_laws(
            selected, records.empty_save_routes(()), 0, cards, shared,
            local.domains, local.possible, local.domains, jnp.uint32(1082401))
        assert int(roles[0, 0]) == expected
        assert not bool(roles[2].any())
    assert original.alive.tolist() == [True, True, False, False, False]
    assert original.identities.tolist() == [0, 1, -1, -1, -1]


@pytest.mark.jax
@pytest.mark.parametrize("conditional", (False, True))
def test_changed_original_groups_cannot_reuse_previous_boundary_duties(conditional):
    """Read removals and completion from new immutable records, keeping old facts.

    Args:
        conditional: Preserve the ordinary and deferred-window controls.
    """
    # One original group has unfinished duties; another independently names W1.
    # This tests the current component reader, not a removed prepared-ledger cache.
    bank, scope, sources = _original_projection_boundary(conditional)
    project = _project_original_clues
    before = project(scope.raw, scope.original_dependencies, sources, bank, 0, 0, scope)
    assert before[0].tolist() == [[1048576, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                                  [32, 0, 0, 0, 0, 0], [0, 0, 1024, 0, 0, 0],
                                  [32768, 0, 0, 0, 0, 0]]
    assert before[1].tolist() == [[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0],
                                  [32768, 0, 0]]

    # Removing one group leaves W1; removing both leaves none. Completing the
    # old stages releases its focus but cannot leave the old suppliers waiting.
    for change in ("removed", "inactive", "finished"):
        changed = _changed_projection_bank(bank, change)
        roles, ready, _ = project(
            scope.raw, scope.original_dependencies, sources, changed, 0, 0, scope)
        expected_roles = [[0] * 6] * 4 + [[32768, 0, 0, 0, 0, 0]]
        expected_ready = [[0] * 3] * 4 + [[32768, 0, 0]]
        if change == "inactive":
            expected_roles, expected_ready = [[0] * 6] * 5, [[0] * 3] * 5
        if change == "finished":
            expected_roles[0], expected_ready[0] = [1048576, 0, 0, 0, 0, 0], [1048576, 0, 0]
        assert roles.tolist() == expected_roles
        assert ready.tolist() == expected_ready
    assert bank.accepted[0, 0, :2].tolist() == [True, True]
    assert not bool(bank.play_routes.done.any())
    assert before[1][1].tolist() == [0, 1, 0]


@pytest.mark.jax
@pytest.mark.parametrize(
    "active_rows,forward,reverse,completed",
    (((), (0, 0, 0), (0, 0, 0), False),
     ((0,), (3, 0, 0), (3, 0, 0), False),
     ((1, 7, 33), (3, 3, 0), (3, 0, 0), True),
     ((0, 63), (3, 0, 0), (3, 0, 0), False)))
def test_original_clue_holes_preserve_diagnostics_without_granting_permissions(
        active_rows, forward, reverse, completed):
    """Read empty, sparse and final-slot groups through their own observer rows.

    Args:
        active_rows: The original sparse rows, mapping old69 to current63.
        forward: Independent original supplier diagnostic words in observer0.
        reverse: Independent words for the reversed original observer membership.
        completed: A reversed completed original additionally displays its focus.
    """
    # Source route_note_traversal126's old70-row/full-traversal layout is gone.
    # Current original positions survive every gap, including final clue slot63.
    bank, scope, sources = _sparse_original_clues(active_rows)
    for observer, meanings in enumerate((forward, reverse, (0, 0, 0))):
        current = scope
        if observer == 2:
            current = scope._replace(raw=scope.raw.at[4].set(0))
        laws = _project_original_clues(current.raw, current.original_dependencies,
            sources, bank, 0, observer, current)
        display = _project_original_clues(current.raw, current.original_dependencies,
            sources, bank, 0, observer, current, diagnostics=True)

        # An optional original Two Save prevents every supplier permission.
        # Certified display witnesses remain readable, including late rows.
        focus = [2, 0, 0, 0, 2, 0] if active_rows and observer != 2 else [0] * 6
        assert laws[0].tolist() == [focus] + [[0] * 6] * 4
        assert laws[1].tolist() == [[0] * 3] * 5
        assert display[0].tolist() == [focus, list(meanings) + [0] * 3] + [[0] * 6] * 3
        first = [2, 0, 0] if observer == 1 and completed else [0] * 3
        source = [int(word != 0) for word in meanings]
        assert display[1].tolist() == [first, source] + [[0] * 3] * 3
    assert bool((bank.play_routes.cursor[..., 0, 0] == 1).all())
    assert bank.play_routes.candidate_ids[0, 0, 63, 0, 0].tolist() == [2, 1, -1, -1, -1]


@pytest.mark.jax
@pytest.mark.parametrize("kind", (1, 2), ids=("existing-play", "instructed-prompt"))
@pytest.mark.parametrize("saved", (False, True), ids=("required", "save-alternative"))
def test_unique_original_connection_keeps_literal_readers_separate_from_its_pin(kind, saved):
    """Keep original identity readers distinct from a supported local connection.

    Args:
        kind: Original established Play or instructed Prompt stage.
        saved: A compatible same-clue Save removes the unconditional supplier law.
    """
    # Source relationship_propagation282 observed a removed guard array. Current
    # local connections may certify a sole original even for existing Play; that
    # semantic consequence never rewrites its raw literal R1/R2 reader.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(1), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(1),
        empty.stage_roles.at[0, 0].set(kind),
        empty.candidate_ids.at[0, 0, 0].set(5), empty.conditional)
    empty_save = records.empty_save_routes(())
    saves = records.make_save_routes(empty_save.identities.at[0].set(1),
        empty_save.kinds.at[0].set(4), empty_save.alive.at[0].set(saved))
    cards, raw = jnp.asarray((0, 5, 9), jnp.int32), jnp.asarray((2, 3, 1024), jnp.uint32)
    playable = jnp.uint32(1082401)
    local = support_lanes.group_views(routes, saves, 0, cards,
        jnp.full(50, -1, jnp.int32), raw, jnp.zeros((3, 2), jnp.uint32),
        jnp.zeros(3, jnp.bool_), jnp.ones(3, jnp.bool_),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0), playable)
    assert local.possible.tolist() == [True] + [False] * 4 + [saved] + [False] * 4
    assert local.domains[0].tolist() == [2, 1, 1024]

    # A real same-group counterexample keeps the uncertain supplier broad and
    # removes its duty. Required Play still does not acquire a Prompt role.
    support = provenance.union(jnp.where(local.possible[:, None], local.domains, 0), 0)
    assert support.tolist() == [2, 3 if saved else 1, 1024]
    roles, ready = role_projection.group_laws(routes, saves, 0, cards, support,
        local.domains, local.possible, jnp.broadcast_to(raw, local.domains.shape), playable)
    expected_role, expected_ready = [0] * 6, [0] * 3
    if not saved:
        expected_role[kind - 1] = expected_ready[kind - 1] = 1
    assert roles[1].tolist() == expected_role
    assert ready[1].tolist() == expected_ready
    assert roles[2].tolist() == [0] * 6
    assert raw.tolist() == [2, 3, 1024]
