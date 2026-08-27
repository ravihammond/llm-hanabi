"""Differential and state-transition tests for retained chronology."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
)
from obl.obl_train.conventions.h_group.replay import GroundedRepair, HGroupLaneState
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action,
)
from obl.obl_train.conventions.h_group.solver.capacities import selected_runtime_shape
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one isolated prototype module."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


retained = _load(_HERE / "chronology_retained.py", "tested_retained_chronology")
selected = _load(
    _HERE / "selected_path_retained.py", "tested_retained_selected_path"
)
direct_selected = _load(
    _HERE.parent / "chronology-direct" / "selected_path_direct.py",
    "tested_nonretained_selected_path",
)
fixture = _load(
    _HERE.parent / "integrated-dense-engine" / "trusted_fixture.py",
    "tested_retained_fixture",
)

_SHAPE = selected.integrated._SHAPE


def _prepared(replay, lane, *, mcvp_enabled: bool = False):
    """Build the canonical current-actor request and prepared boundary."""

    target = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=target,
        perspective_player=lane.archive.current_player[target],
        mcvp_enabled=mcvp_enabled,
    )
    return replay.prepare(lane.archive, request), request


def _assert_tree_equal(expected, actual) -> None:
    """Require exact array equality for every pytree leaf."""

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, expected, actual)
    )


def _compile_at(replay, lane, state):
    """Compile retained, direct, and protected chronology at one lane."""

    boundary, request = _prepared(replay, lane)
    actual = retained.compile_chronological_knowledge_retained(
        boundary, request, state, _SHAPE
    )
    direct = retained.direct.compile_chronological_knowledge_direct(
        boundary, request, _SHAPE
    )
    protected = compile_chronological_knowledge(boundary, request, _SHAPE)
    return boundary, request, actual, direct, protected


def test_fixed_seed_sequential_differential() -> None:
    """Match both exact compilers while solving at most five ordinary roots."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    actions = fixture.load_trusted_preset_games(1)[0].canonical_action_ids
    for action in actions[:16]:
        _, _, actual, direct, protected = _compile_at(replay, lane, state)
        assert bool(actual.validity.exact_output)
        assert not bool(actual.validity.used_full_rebuild)
        assert int(actual.validity.solved_root_count) <= 5
        _assert_tree_equal(direct.compilation, actual.compilation)
        _assert_tree_equal(protected, actual.compilation)
        state = actual.state
        lane = replay.advance(
            lane, selected_action_id=jnp.asarray(action, dtype=jnp.int8)
        )


def test_root_72_short_backlog_drops_padded_fast_rows() -> None:
    """Never let clipped inactive padding overwrite the final live root."""

    state = retained.empty_retained_chronology_state(jnp.uint32(0), _SHAPE)
    state = state.replace(
        cached_through=state.cached_through.at[0].set(jnp.int16(71))
    )
    roots = jnp.arange(72, 77, dtype=jnp.int16)
    selected_rows = jnp.asarray((True, False, False, False, False))
    domains = jnp.zeros((5, 50), dtype=jnp.uint32).at[0, 0].set(1)
    hands = jnp.full((5, 5), -1, dtype=jnp.int8).at[0, 0].set(0)
    hand_valid = jnp.zeros((5, 5), dtype=jnp.bool_).at[0, 0].set(True)
    card_valid = jnp.zeros((5, 50), dtype=jnp.bool_).at[0, 0].set(True)
    sources = (
        jnp.asarray((72, 72, 72, 72, 72), dtype=jnp.int16),
        selected_rows,
        domains,
        hands,
        hand_valid,
        card_valid,
    )
    projected = retained._ProjectionBatch(
        jnp.zeros((5, 5), dtype=jnp.uint32).at[0, 0].set(1),
        selected_rows,
        selected_rows,
        selected_rows,
        jnp.zeros((5,), dtype=jnp.int16),
    )
    updated = retained._store_rows(
        state, jnp.int8(0), roots, selected_rows, sources, projected
    )
    assert bool(updated.row_valid[0, 72])
    assert int(updated.candidate_masks[0, 72, 0]) == 1
    assert int(updated.input_identity_domains[0, 72, 0]) == 1
    assert int(updated.cached_through[0]) == 72


def test_generation_reset_at_boundary_zero() -> None:
    """Reset cache identity exactly when a new generation begins at zero."""

    replay0, lane0 = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane0.archive.generation_id, _SHAPE
    )
    _, _, first, _, _ = _compile_at(replay0, lane0, state)
    replay1, lane1 = fixture.lane_at_boundary(0, seed=1)
    _, _, reset, _, protected = _compile_at(replay1, lane1, first.state)
    assert bool(reset.validity.generation_reset)
    assert bool(reset.validity.protocol_valid)
    assert not bool(reset.validity.used_full_rebuild)
    _assert_tree_equal(protected, reset.compilation)


def test_skip_is_explicit_full_catchup() -> None:
    """Use the full-prefix construction schedule after an unpaired skip."""

    replay0, lane0 = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane0.archive.generation_id, _SHAPE
    )
    _, _, first, _, _ = _compile_at(replay0, lane0, state)
    replay9, lane9 = fixture.lane_at_boundary(9, seed=0)
    _, _, skipped, _, protected = _compile_at(replay9, lane9, first.state)
    observer = int(lane9.archive.current_player[9])
    assert bool(skipped.validity.used_full_rebuild)
    assert int(skipped.state.cached_through[observer]) == 9
    _assert_tree_equal(protected, skipped.compilation)


def test_unpaired_midgame_state_is_exact_but_protocol_invalid() -> None:
    """Construct an exact prefix without accepting an unpaired restore."""

    replay, lane = fixture.lane_at_boundary(3, seed=0)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    _, _, result, _, protected = _compile_at(replay, lane, state)
    observer = int(lane.archive.current_player[3])
    assert bool(result.validity.exact_output)
    assert not bool(result.validity.protocol_valid)
    assert bool(result.validity.used_full_rebuild)
    assert int(result.state.cached_through[observer]) == 3
    _assert_tree_equal(protected, result.compilation)


def test_malformed_cache_is_rebuilt_without_stale_reuse() -> None:
    """Detect a one-copy mutation through the diagnostic output mirror."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    _, _, first, _, _ = _compile_at(replay, lane, state)
    observer = lane.archive.current_player[0]
    malformed = first.state.replace(
        candidate_masks=first.state.candidate_masks.at[observer, 0, 0].set(
            jnp.uint32(0)
        )
    )
    _, _, rebuilt, _, protected = _compile_at(replay, lane, malformed)
    assert not bool(rebuilt.validity.incoming_state_valid)
    assert not bool(rebuilt.validity.protocol_valid)
    assert bool(rebuilt.validity.used_full_rebuild)
    _assert_tree_equal(protected, rebuilt.compilation)


def _malformed_hand_case(kind: str):
    """Return one canonical boundary with exactly one malformed hand field."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    boundary, request = _prepared(replay, lane)
    ids = boundary.actors.hand_card_ids
    valid = boundary.actors.hand_valid
    if kind == "duplicate":
        ids = ids.at[0, 1].set(ids[0, 0])
    elif kind == "out_of_range":
        ids = ids.at[0, 0].set(jnp.int8(50))
    elif kind == "unborn":
        unborn = jnp.argmax(boundary.replay.card_birth_boundary < 0)
        ids = ids.at[0, 0].set(unborn.astype(jnp.int8))
    else:
        ids = ids.at[0, 4].set(ids[0, 0])
        valid = valid.at[0, 4].set(False)
    actors = boundary.actors.replace(hand_card_ids=ids, hand_valid=valid)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    return boundary.replace(actors=actors), request, state


@pytest.mark.parametrize(
    "kind", ("duplicate", "out_of_range", "unborn", "invalid_padding")
)
def test_malformed_prepared_hand_fails_closed(kind: str) -> None:
    """Reject every reviewed malformed-hand counterexample as inexact."""

    boundary, request, state = _malformed_hand_case(kind)
    result = retained.compile_chronological_knowledge_retained(
        boundary, request, state, _SHAPE
    )
    assert not bool(result.validity.exact_output)
    assert bool(result.validity.protocol_valid)
    assert bool(result.validity.used_full_rebuild)
    assert not bool(result.validity.used_adaptive_fallback)
    assert not bool(
        selected._selected_output_valid(result, jnp.asarray(True))
    )


def test_unsupported_topology_and_frontier_fail_closed() -> None:
    """Never reinterpret a failed supported-profile certificate as exact."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    boundary, request = _prepared(replay, lane)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    wrong_topology = boundary.replace(
        replay=boundary.replay.replace(num_players=jnp.int8(4))
    )
    topology_result = retained.compile_chronological_knowledge_retained(
        wrong_topology, request, state, _SHAPE
    )
    born = jnp.flatnonzero(
        boundary.replay.card_birth_boundary == 0, size=20
    )[:9]
    widened = boundary.actors.identity_domains.at[0, born].set(jnp.uint32(3))
    wide_boundary = boundary.replace(
        actors=boundary.actors.replace(identity_domains=widened)
    )
    frontier_result = retained.compile_chronological_knowledge_retained(
        wide_boundary, request, state, _SHAPE
    )
    for result in (topology_result, frontier_result):
        assert not bool(result.validity.exact_output)
        assert bool(result.validity.used_full_rebuild)
        assert not bool(result.validity.used_adaptive_fallback)


def test_opaque_state_rejects_schema_cursor_and_source_inconsistency() -> None:
    """Fail closed on every cheap opaque-state invariant from review."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    _, _, first, _, _ = _compile_at(
        replay,
        lane,
        retained.empty_retained_chronology_state(
            lane.archive.generation_id, _SHAPE
        ),
    )
    observer = lane.archive.current_player[0]
    state = first.state
    malformed = (
        state.replace(schema_version=jnp.uint16(2)),
        state.replace(specialization_version=jnp.uint16(2)),
        state.replace(num_players=jnp.int8(4)),
        state.replace(hand_size=jnp.int8(5)),
        state.replace(root_count=jnp.int16(72)),
        state.replace(observed_boundary=jnp.int16(73)),
        state.replace(cached_through=state.cached_through.at[observer].set(1)),
        state.replace(
            card_birth_boundary=state.card_birth_boundary.at[0].set(1)
        ),
        state.replace(
            input_hand_card_ids=state.input_hand_card_ids.at[
                observer, 0, 1
            ].set(state.input_hand_card_ids[observer, 0, 0])
        ),
        state.replace(
            input_hand_card_ids=state.input_hand_card_ids.at[
                observer, 0, 0
            ].set(jnp.int8(50))
        ),
        state.replace(
            input_hand_card_ids=state.input_hand_card_ids.at[
                observer, 0, 4
            ].set(state.input_hand_card_ids[observer, 0, 0])
        ),
        state.replace(
            row_frontier_count=state.row_frontier_count.at[observer, 0].add(1)
        ),
        state.replace(
            row_input_valid=state.row_input_valid.at[observer, 0].set(False)
        ),
        state.replace(
            input_identity_domains=state.input_identity_domains.at[1, 0, 0].set(
                jnp.uint32(1)
            )
        ),
        state.replace(
            input_card_valid=state.input_card_valid.at[observer, 0, 0].set(False)
        ),
        state.replace(
            repair_allowed=state.repair_allowed.at[0, 0].set(jnp.uint32(1))
        ),
    )
    boundary, request = _prepared(replay, lane)
    for candidate_state in malformed:
        assert not bool(retained._canonical_state_valid(candidate_state, 73))
    rebuilt = retained.compile_chronological_knowledge_retained(
        boundary, request, malformed[0], _SHAPE
    )
    assert not bool(rebuilt.validity.incoming_state_valid)
    assert not bool(rebuilt.validity.protocol_valid)


def test_opaque_state_does_not_claim_dual_output_authentication() -> None:
    """Document that coordinated output replacement is outside the API."""

    replay, lane, state = _sequential_state(0)
    observer = lane.archive.current_player[0]
    changed = state.candidate_masks[observer, 0, 0] ^ jnp.uint32(1)
    forged = state.replace(
        candidate_masks=state.candidate_masks.at[observer, 0, 0].set(changed),
        candidate_masks_mirror=state.candidate_masks_mirror.at[
            observer, 0, 0
        ].set(changed),
    )
    assert bool(retained._canonical_state_valid(forged, 73))


def _sequential_state(boundary_count: int):
    """Return one paired lane/state after every preceding selected call."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    actions = fixture.load_trusted_preset_games(1)[0].canonical_action_ids
    for action in actions[:boundary_count]:
        _, _, result, _, _ = _compile_at(replay, lane, state)
        state = result.state
        lane = replay.advance(
            lane, selected_action_id=jnp.asarray(action, dtype=jnp.int8)
        )
    _, _, result, _, _ = _compile_at(replay, lane, state)
    return replay, lane, result.state


def test_grounded_repair_invalidates_every_observer_suffix() -> None:
    """Detect exact repair-table change and rebuild the current affected suffix."""

    replay, lane, state = _sequential_state(6)
    card_id = jnp.asarray(0, dtype=jnp.int8)
    identity = lane.archive.card_identity[card_id]
    repaired_archive = replay.admit_grounded_repair(
        lane.archive,
        GroundedRepair(
            generation_id=lane.archive.generation_id,
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=jnp.left_shift(jnp.uint32(1), identity),
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    repaired_lane = HGroupLaneState(archive=repaired_archive)
    _, _, result, _, protected = _compile_at(replay, repaired_lane, state)
    observer = int(repaired_archive.current_player[6])
    assert bool(result.validity.repair_changed)
    assert bool(result.validity.used_full_rebuild)
    assert int(result.state.cached_through[observer]) == 6
    other = jnp.arange(5) != observer
    assert bool(jnp.all(result.state.requires_full_rebuild[other]))
    assert bool(jnp.all(result.state.cached_through[other] == -1))
    _assert_tree_equal(protected, result.compilation)


def test_earlier_birth_change_uses_earliest_nonnegative_cutoff() -> None:
    """Globally invalidate from the new earlier birth, not the stale birth."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    boundary, _ = _prepared(replay, lane)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    ).replace(
        observed_boundary=jnp.int16(6),
        card_birth_boundary=boundary.replay.card_birth_boundary.at[0].set(5),
    )
    replay_projection = boundary.replay.replace(
        card_birth_boundary=boundary.replay.card_birth_boundary.at[0].set(2)
    )
    changed, cutoff = retained._birth_change_cutoff(
        boundary.replace(replay=replay_projection), state
    )
    assert bool(changed)
    assert int(cutoff) == 2


def test_same_generation_source_change_rebuilds_exact_suffix() -> None:
    """Detect a same-generation prepared-domain branch without a hash."""

    replay, lane, state = _sequential_state(3)
    boundary, request = _prepared(replay, lane)
    observer = request.perspective_player
    stored = state.input_identity_domains[observer]
    ambiguous = jax.lax.population_count(stored) > 1
    coordinate = jnp.argmax(ambiguous.reshape(-1))
    root, card = jnp.unravel_index(coordinate, ambiguous.shape)
    old_domain = boundary.actors.identity_domains[root, card]
    changed_domain = old_domain & (old_domain - jnp.uint32(1))
    changed_actors = boundary.actors.replace(
        identity_domains=boundary.actors.identity_domains.at[root, card].set(
            changed_domain
        )
    )
    changed_boundary = boundary.replace(actors=changed_actors)
    result = retained.compile_chronological_knowledge_retained(
        changed_boundary, request, state, _SHAPE
    )
    direct = retained.direct.compile_chronological_knowledge_direct(
        changed_boundary, request, _SHAPE
    )
    assert bool(result.validity.prefix_changed)
    assert bool(result.validity.used_full_rebuild)
    _assert_tree_equal(direct.compilation, result.compilation)


def test_state_is_a_roundtrippable_jax_pytree() -> None:
    """Serialize and restore the complete state through JAX tree structure."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    leaves, structure = jax.tree_util.tree_flatten(state)
    restored = jax.tree_util.tree_unflatten(structure, leaves)
    _assert_tree_equal(state, restored)
    logical_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in leaves)
    assert logical_bytes == 144_304


def test_jit_matches_eager_compilation() -> None:
    """Preserve exact outputs and state under the retained JIT wrapper."""

    replay, lane = fixture.lane_at_boundary(3, seed=0)
    boundary, request = _prepared(replay, lane)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )
    eager = retained.compile_chronological_knowledge_retained(
        boundary, request, state, _SHAPE
    )
    compiled = retained.compile_chronological_knowledge_retained_jit(
        boundary, request, state, _SHAPE
    )
    _assert_tree_equal(eager, compiled)


def test_explicit_batch_entrypoint_matches_scalar_lanes() -> None:
    """Match scalar results through the bounded explicit batch entrypoint."""

    inputs = []
    for seed, boundary_count in ((0, 0), (1, 3)):
        replay, lane = fixture.lane_at_boundary(boundary_count, seed=seed)
        boundary, request = _prepared(replay, lane)
        state = retained.empty_retained_chronology_state(
            lane.archive.generation_id, _SHAPE
        )
        inputs.append((boundary, request, state))
    batched = jax.tree.map(lambda *values: jnp.stack(values), *inputs)
    actual = retained.compile_chronological_knowledge_retained_batch_jit(
        *batched, _SHAPE
    )
    for lane_index, values in enumerate(inputs):
        expected = retained.compile_chronological_knowledge_retained(
            *values, _SHAPE
        )
        selected_actual = jax.tree.map(lambda value: value[lane_index], actual)
        _assert_tree_equal(expected, selected_actual)


def test_batch_compacts_one_repair_without_full_work_on_other_lane() -> None:
    """Keep one repair exceptional while an ordinary peer remains five-root."""

    inputs = []
    for seed in (0, 1):
        replay, lane = fixture.lane_at_boundary(0, seed=seed)
        state = retained.empty_retained_chronology_state(
            lane.archive.generation_id, _SHAPE
        )
        actions = fixture.load_trusted_preset_games(seed + 1)[
            seed
        ].canonical_action_ids
        for action in actions[:6]:
            _, _, result, _, _ = _compile_at(replay, lane, state)
            state = result.state
            lane = replay.advance(
                lane, selected_action_id=jnp.asarray(action, dtype=jnp.int8)
            )
        _, _, result, _, _ = _compile_at(replay, lane, state)
        inputs.append([replay, lane, result.state])

    replay, repaired_lane, repaired_state = inputs[0]
    card_id = jnp.asarray(0, dtype=jnp.int8)
    identity = repaired_lane.archive.card_identity[card_id]
    repaired_archive = replay.admit_grounded_repair(
        repaired_lane.archive,
        GroundedRepair(
            generation_id=repaired_lane.archive.generation_id,
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=jnp.left_shift(jnp.uint32(1), identity),
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    inputs[0] = [
        replay,
        HGroupLaneState(archive=repaired_archive),
        repaired_state,
    ]
    compiled_inputs = [
        (*_prepared(item[0], item[1]), item[2]) for item in inputs
    ]
    batched = jax.tree.map(lambda *values: jnp.stack(values), *compiled_inputs)
    result = retained.compile_chronological_knowledge_retained_batch_jit(
        *batched, _SHAPE
    )
    assert bool(result.validity.used_full_rebuild[0])
    assert not bool(result.validity.used_full_rebuild[1])
    assert int(result.validity.solved_root_count[1]) <= 5
    for lane_index, values in enumerate(compiled_inputs):
        expected = retained.compile_chronological_knowledge_retained(
            *values, _SHAPE
        )
        actual = jax.tree.map(lambda value: value[lane_index], result)
        _assert_tree_equal(expected, actual)


def test_selected_wrapper_matches_nonretained_direct() -> None:
    """Preserve the complete integrated selected output at boundary zero."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    action = jnp.asarray(
        fixture.load_trusted_preset_games(1)[0].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    state = selected.initialize_selected_state(lane)
    actual = selected.evaluate_selected_action_retained(lane, action, state)
    expected = direct_selected.evaluate_selected_action_direct(lane, action)
    assert bool(actual.valid_input) == bool(expected.valid_input)
    assert bool(actual.follows) == bool(expected.follows)
    assert bool(actual.violates) == bool(expected.violates)


def test_selected_batch_wrapper_matches_scalar_wrapper() -> None:
    """Preserve complete selected outputs through the explicit batch API."""

    lanes = []
    actions = []
    states = []
    for seed in (0, 1):
        _, lane = fixture.lane_at_boundary(0, seed=seed)
        action = fixture.load_trusted_preset_games(seed + 1)[
            seed
        ].canonical_action_ids[0]
        lanes.append(lane)
        actions.append(jnp.asarray(action, dtype=jnp.int8))
        states.append(selected.initialize_selected_state(lane))
    lane_batch = jax.tree.map(lambda *values: jnp.stack(values), *lanes)
    state_batch = jax.tree.map(lambda *values: jnp.stack(values), *states)
    actual = selected.evaluate_selected_action_retained_batch_jit(
        lane_batch, jnp.stack(actions), state_batch
    )
    for lane_index in range(2):
        expected = selected.evaluate_selected_action_retained(
            lanes[lane_index], actions[lane_index], states[lane_index]
        )
        selected_actual = jax.tree.map(lambda value: value[lane_index], actual)
        _assert_tree_equal(expected, selected_actual)


def test_static_mcvp_profiles_match_canonical_and_share_literal_state() -> None:
    """Compile both profiles while retaining the same literal-only carry."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    action = jnp.asarray(8, dtype=jnp.int8)
    state = selected.initialize_selected_state(lane)
    off = selected.evaluate_selected_action_retained_jit(
        lane, action, state, mcvp_enabled=False
    )
    on = selected.evaluate_selected_action_retained_jit(
        lane, action, off.state, mcvp_enabled=True
    )
    expected_off = evaluate_selected_action(
        lane,
        selected_action_id=action,
        num_players=5,
        mcvp_enabled=False,
    )
    expected_on = evaluate_selected_action(
        lane,
        selected_action_id=action,
        num_players=5,
        mcvp_enabled=True,
    )
    jax.block_until_ready((off, on, expected_off, expected_on))
    assert bool(off.valid_input & on.valid_input)
    assert bool(off.follows) == bool(expected_off.follows)
    assert bool(off.violates) == bool(expected_off.violates)
    assert bool(on.follows) == bool(expected_on.follows)
    assert bool(on.violates) == bool(expected_on.violates)
    _assert_tree_equal(off.state, on.state)


def test_atomic_archive_state_carry_composes_with_lax_scan() -> None:
    """Keep archive and opaque state paired across a selected-action scan."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    actions = jnp.asarray(
        fixture.load_trusted_preset_games(1)[0].canonical_action_ids[:3],
        dtype=jnp.int8,
    )
    initial = selected.initialize_selected_carry(lane)

    def step(carry, action):
        return selected.evaluate_and_advance_selected_carry(
            carry, action, mcvp_enabled=False
        )

    final, results = jax.lax.scan(step, initial, actions)
    jax.block_until_ready((final, results))
    assert int(final.lane.archive.transition_count) == 3
    leaves, definition = jax.tree_util.tree_flatten(final)
    restored = jax.tree_util.tree_unflatten(definition, leaves)
    _assert_tree_equal(final, restored)
    boundary, request = _prepared(selected.integrated._REPLAY, restored.lane)
    next_result = selected.retained.compile_chronological_knowledge_retained(
        boundary, request, restored.state, _SHAPE
    )
    assert bool(next_result.validity.protocol_valid)
    assert bool(next_result.validity.exact_output)


def test_atomic_carry_does_not_advance_after_invalid_evaluation() -> None:
    """Keep the paired checkpoint unchanged when the exact gate rejects."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    action = jnp.asarray(
        fixture.load_trusted_preset_games(1)[0].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    carry = selected.initialize_selected_carry(lane)
    malformed = selected.RetainedSelectedCarry(
        carry.lane,
        carry.state.replace(schema_version=jnp.uint16(2)),
    )
    next_carry, result = selected.evaluate_and_advance_selected_carry(
        malformed, action, mcvp_enabled=False
    )
    assert not bool(result.valid_input)
    _assert_tree_equal(malformed, next_carry)


def test_state_schema_uses_five_player_shape() -> None:
    """Document the declared topology and fixed retained-cache dimensions."""

    shape = selected_runtime_shape(5)
    _, lane = fixture.lane_at_boundary(0, seed=0)
    state = retained.empty_retained_chronology_state(
        lane.archive.generation_id, shape
    )
    assert state.candidate_masks.shape == (5, 73, 5)
    assert state.input_identity_domains.shape == (5, 73, 50)
    assert int(state.schema_version) == 1
    assert int(state.specialization_version) == 1
    assert int(state.num_players) == 5
    assert int(state.hand_size) == 4
    assert int(state.root_count) == 73


def test_literal_writer_premise_is_still_exact() -> None:
    """Guard the source-snapshot premise bypassed by direct projection solving."""

    replay, lane = fixture.lane_at_boundary(3, seed=0)
    boundary, request = _prepared(replay, lane)
    plan = retained.direct.compile_action_local_plan(
        boundary.replay, request, _SHAPE
    )
    empty_tables = (
        plan.guards,
        plan.focused_interpretations,
        plan.play_connections,
        plan.play_prerequisites,
        plan.witnesses,
        plan.obligations,
        plan.progress,
        plan.action_licenses,
        plan.sources,
        plan.provenance,
        plan.output_contributions,
        plan.physical_predicate_sets,
        plan.predicate_formulas,
    )
    assert all(int(table.count) == 0 for table in empty_tables)
    restrictions = plan.identity_restrictions
    for root in range(4):
        actor = boundary.actors.actor[root]
        frame = knowledge_frame_id(
            jnp.asarray(root, dtype=jnp.int16),
            actor,
            boundary.replay.num_players,
            KnowledgeFrameKind.CURRENT_ACTOR,
        )
        rows = restrictions.valid & (restrictions.frame_id == frame)
        born = (boundary.replay.card_birth_boundary >= 0) & (
            boundary.replay.card_birth_boundary <= root
        )
        assert int(jnp.sum(rows)) == int(jnp.sum(born))
        for card in range(50):
            matching = rows & (restrictions.card_id == card)
            if bool(born[card]):
                index = int(jnp.argmax(matching))
                assert int(restrictions.guard_id[index]) == -1
                assert int(restrictions.source_id[index]) == -1
                assert int(restrictions.allowed_identity_mask[index]) == int(
                    boundary.actors.identity_domains[root, card]
                )
    cardinalities = plan.cardinalities
    valid_ids = jnp.where(cardinalities.valid, cardinalities.frame_id, 0)
    assert bool(
        jnp.all(
            ~cardinalities.valid
            | (
                plan.knowledge_frames.kind[valid_ids]
                == int(KnowledgeFrameKind.ONTIC)
            )
        )
    )
    assert bool(
        jnp.all(
            ~cardinalities.valid
            | (
                plan.knowledge_frames.observer_player[valid_ids]
                == request.perspective_player
            )
        )
    )
