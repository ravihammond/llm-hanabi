"""Keep incoming literals, original Prompt readers and useful duties separate."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    authority, clue_sources, hsm_types, knowledge, records, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support
from tests.src.rl.conventions.h_group.prefix_reader_test_support import (
    _original_conditioned_prefix_readers,
)


def _incoming_prefix_scope():
    """Reuse the proven two-stage original group with its RGB-One readers.

    Returns:
        Native original records and the immutable component reader scope.
    """
    # Source IDs0/1/2/3/4 map to0/1/4/6/8. The two unrelated originals2/3
    # retain their old words; neither joins this Prompt response window.
    bank, scope, _ = _original_conditioned_prefix_readers(1, 1)
    words = scope.raw.at[:2].set(jnp.uint32(1049601))
    return bank, scope._replace(raw=words, ground=words)


def _literal_prefix_overlay(bank, scope, allows_blue):
    """Apply one truthful native Rank1 or Green literal restriction.

    Args:
        bank: Original declared connection records.
        scope: Original RGB-One readers and unchanged stable-card geometry.
        allows_blue: Rank1 preserves B1; Green literally excludes B1.

    Returns:
        Original state, decoded literal clue and production's copied ledger.
    """
    # A physical G1/G1/W1/B1/R1 hand satisfies both public clue geometries.
    # No admission or useful meaning is claimed for these component requests.
    state = record_support.prepared_state(2)
    state = state.replace(clues=bank, literal_masks=state.literal_masks.at[0, :10].set(scope.raw))
    recipients = state.hand_card_ids[:, 0]
    touched = jnp.asarray(((True, True, allows_blue, allows_blue, allows_blue),))
    candidate = hsm_types.PublicClue(
        jnp.asarray((1,), jnp.int32), jnp.asarray((0,), jnp.int32),
        jnp.asarray((1 if allows_blue else 0,), jnp.int8),
        jnp.asarray((0 if allows_blue else 2,), jnp.int8),
        jnp.asarray((1082401 if allows_blue else 31744,), jnp.uint32),
        recipients, touched, jnp.where(touched, recipients, -1), jnp.asarray((True,)))
    return state, candidate, authority.condition_literals(state, candidate)


def _project_original_prefix(bank, scope, current):
    """Read the same current views and role consumer for each incoming control.

    Args:
        bank: Original native group and its current enabled members.
        scope: Original scoped readers, counts and named card IDs.
        current: Candidate semantic words, separate from the original readers.

    Returns:
        The original group's lane views and actual published local role words.
    """
    # Each calculation starts from these inputs; no old closure or selected
    # witness cache survives between incompatible and compatible overlays.
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    assert bool(accepted) and int(focus) == 8
    local = scope_records.views(routes, saves, focus, current,
                                scope.original_dependencies, scope)
    roles, _, _ = scope_records.project_clues(
        current, scope.original_dependencies, clue_sources.empty(10), bank, 0, 0, scope)
    return local, roles


@pytest.mark.jax
@pytest.mark.parametrize("allows_blue", (True, False), ids=("rank-one", "green-literal"))
def test_incoming_literal_alone_can_remove_blue_from_original_prefix_readers(allows_blue):
    """Keep semantic G1 side words from rewriting an original B1 possibility.

    Args:
        allows_blue: Preserve B1 with Rank1, or exclude it with public Green.
    """
    # Source incoming_premises180 retains this literal-versus-semantic boundary.
    # Green also excludes R1; that incidental literal narrowing is explicit.
    bank, scope = _incoming_prefix_scope()
    original = np.asarray(scope.raw).copy()
    state, _, ledger = _literal_prefix_overlay(bank, scope, allows_blue)
    raw = ledger[0, scope.cards]
    changed = scope._replace(raw=raw, ground=scope.ground & raw)
    weak_sides = raw.at[:2].set(jnp.uint32(1024))
    readers = scope_records.window_readers(weak_sides, clue_sources.empty(10), changed)
    expected = 1049601 if allows_blue else 1024
    assert weak_sides[:2].tolist() == [1024, 1024]
    assert readers[:2].tolist() == [expected, expected]
    assert bool(int(readers[0]) & (1 << 20)) is allows_blue
    np.testing.assert_array_equal(scope.raw, original)
    np.testing.assert_array_equal(state.literal_masks[0, :10], original)
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0].tolist() == [0, 1, 4, -1, -1]


@pytest.mark.jax
@pytest.mark.parametrize("compatible", (False, True), ids=("repeated-green", "green-blue"))
def test_represented_incoming_connection_must_satisfy_its_own_original_prefix(compatible):
    """Publish no role from an explicitly unsafe represented local connection.

    Args:
        compatible: Supply distinct G1/B1, rather than certainly repeated G1.
    """
    # Source incoming_premises209 keeps this safety subset. Its removed
    # incomplete-family/upper-lower envelope is not another incoming group.
    bank, scope = _incoming_prefix_scope()
    current = scope.raw.at[0].set(jnp.uint32(1024)).at[1].set(
        jnp.uint32(1 << 20 if compatible else 1024))
    local, roles = _project_original_prefix(bank, scope, current)
    assert bool(local.possible[0]) is compatible
    assert int(roles[8, 0]) == (4 if compatible else 0)
    assert scope.raw[:2].tolist() == [1049601, 1049601]
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 1].tolist() == [6, -1, -1, -1, -1]


@pytest.mark.jax
def test_changed_original_membership_does_not_reuse_an_old_prefix_refutation():
    """Recalculate enabled original attempts without changing their stable IDs."""
    # Source retained_closure57 now supplies current membership as a component
    # premise. A new public clue is not claimed to rewrite these flags or IDs;
    # the old incoming compiler/cache predicate is explicitly superseded.
    bank, scope = _incoming_prefix_scope()
    current = scope.raw.at[:2].set(jnp.uint32(1024))
    original = np.asarray(bank.play_routes.candidate_ids).copy()
    before, before_roles = _project_original_prefix(bank, scope, current)
    enabled = bank.play_routes.candidate_enabled.at[0, :, 0, 0, 0].set(jnp.uint8(6))
    changed = bank.replace(play_routes=bank.play_routes.replace(candidate_enabled=enabled))
    after, after_roles = _project_original_prefix(changed, scope, current)
    repeated, _ = _project_original_prefix(bank, scope, current)
    assert not bool(before.possible[0]) and not bool(repeated.possible[0])
    assert bool(after.possible[0])
    assert int(before_roles[8, 0]) == 0 and int(after_roles[8, 0]) == 4
    np.testing.assert_array_equal(changed.play_routes.candidate_ids, original)
    assert bank.play_routes.candidate_enabled[0, 0, 0, 0, 0].item() == 7
    assert scope.raw[:2].tolist() == [1049601, 1049601]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("side", "possible"), ((1024, True), (1, True), (2048, False)),
    ids=("harmless-green-one", "earlier-red-supplier", "unplayable-green-two"))
def test_incoming_side_word_uses_the_current_original_supplier_list(side, possible):
    """Retain compatible side information without a separate eligible-only list.

    Args:
        side: Incoming G1, R1 or an independently possible future G2 side.
        possible: Actual bounded local compatibility of that side word.
    """
    # Source retained_closure99's G1/R1 controls are both retained. Current R1
    # legitimately supplies its stage earlier: the old compiler's separate
    # attempted/eligible sets and fixed later supplier are retired. The extra
    # future-G2 control preserves a real unsafe-order rejection.
    bank, scope = _incoming_prefix_scope()
    if side == 2048:
        raw = scope.raw.at[0].set(scope.raw[0] | jnp.uint32(side))
        scope = scope._replace(raw=raw, ground=raw)
    current = scope.raw.at[0].set(jnp.uint32(side)).at[1].set(jnp.uint32(1 << 20))
    local, roles = _project_original_prefix(bank, scope, current)
    assert bool(local.possible[0]) is possible
    assert int(roles[8, 0]) == (4 if possible else 0)
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0].tolist() == [0, 1, 4, -1, -1]
    readers = scope_records.window_readers(current, clue_sources.empty(10), scope)
    np.testing.assert_array_equal(readers[:2], scope.raw[:2])


@pytest.mark.jax
@pytest.mark.parametrize("certified", (False, True), ids=("possible-only", "original-exclusion"))
def test_incoming_current_words_cannot_replace_an_original_supplier_certificate(certified):
    """Require original restrictions before identifying the later R1 supplier.

    Args:
        certified: Original prefix independently excludes the required R1 rank.
    """
    # Source incoming_premises243 retains independent qualification, not its
    # removed reader_complete flag. Current G1/B1 stays identical in both cases;
    # only independent original exclusions establish which R1 original it used.
    bank, scope = _incoming_prefix_scope()
    if certified:
        raw = scope.raw.at[:2].set(jnp.uint32(1049600))
        scope = scope._replace(raw=raw, ground=raw)
    current = scope.raw.at[0].set(jnp.uint32(1024)).at[1].set(jnp.uint32(1 << 20))
    actual = scope_records.certify_clues(
        current, scope.original_dependencies, bank, 0, 0, scope)
    assert current[:2].tolist() == [1024, 1048576]
    assert int(actual.masks[4]) == int(certified)
    assert bool(actual.established[4]) is certified
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0].tolist() == [0, 1, 4, -1, -1]
    readers = scope_records.window_readers(current, actual, scope)
    np.testing.assert_array_equal(readers[:2], scope.raw[:2])


def _incoming_strength_boundary(strong):
    """Append an original R1 side touch beside an already retained Play route.

    Args:
        strong: Require the new side to reserve a useful R1 copy as well.

    Returns:
        Genuine physical scenario with explicitly supplied original clue records.
    """
    # The source supplied its old Play and positive premises directly. Preserve
    # that distinction while getting all current facts from real preparation.
    game = scenario_support.Scenario(2, {
        0: (5, 0, 1, 10, 15), 1: (6, 11, 16, 21, 22)})
    bank, _, _ = _original_conditioned_prefix_readers(1, 1)
    old = bank.play_routes
    masks, roles, candidates = (jnp.zeros_like(old.stage_identity_masks),
                                jnp.zeros_like(old.stage_roles),
                                jnp.full_like(old.candidate_ids, -1))
    masks = masks.at[0, :, 0, 0, 0].set(jnp.uint32(1))
    roles = roles.at[0, :, 0, 0, 0].set(jnp.uint8(1))
    candidates = candidates.at[0, :, 0, 0, 0, :2].set(jnp.asarray((0, 1), jnp.int32))
    bank = bank.replace(giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0), focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(2),
        play_routes=records.make_play_routes(old.identities.at[0, :, 0, 0].set(jnp.int8(1)),
            old.alive, masks, roles, candidates, old.conditional))
    words = jnp.left_shift(jnp.uint32(1), jnp.asarray((5, 0, 1, 10, 15, 6, 11, 16, 21, 22), jnp.uint32))
    state = game.state.replace(clues=bank,
        literal_masks=game.state.literal_masks.at[0, :10].set(words))
    for touch, strength in (((32, 0, 0, 0, 0), (2, 0, 0, 0, 0)),
                            ((0, 1, 0, 0, 0), (0, 2 if strong else 1, 0, 0, 0))):
        plan = record_support.touch_only_plan(state, touch, strength)
        state = records.insert(state, plan, jnp.ones(1, jnp.bool_))
    return game, state


@pytest.mark.jax
@pytest.mark.parametrize("strong", (False, True), ids=("weak-side", "strong-side"))
def test_incoming_side_strength_changes_useful_coverage_without_replacing_originals(strong):
    """Preserve original Play suppliers while changing the new useful duty.

    Args:
        strong: Original incoming side strength control, weak1 or useful2.
    """
    # Source retained_closure289 keeps useful obligations, not the retired
    # selected-template or promised-array layout. Actual ReadyFacts now publishes
    # the mandatory owned cohort: Y1/R2 plus R1 only for the strong incoming side.
    game, state = _incoming_strength_boundary(strong)
    context = knowledge.prepare_context(state, game.authority, Topology.standard(2))
    result = knowledge.project_ready(context, state.clues, Topology.standard(2))
    assert context.base.positive[0, :, :2].tolist() == [[32, 1], [32, 1]]
    assert context.base.strong[0, :, :2].tolist() == [[True, strong], [True, strong]]
    assert result.ready.required_masks[0, 0, 0].item() == (35 if strong else 34)
    assert int(result.ready.role_masks[0, 0, 0, 1, 0]) == 1
    assert result.ready.support_masks[0, 0, 0, :3].tolist() == [32, 1, 2]
    assert result.unresolved.tolist() == [False]
    assert state.clues.play_routes.candidate_ids[0, 0, 0, 0, 0].tolist() == [0, 1, -1, -1, -1]
    assert game.state.clues.count.tolist() == [0]
