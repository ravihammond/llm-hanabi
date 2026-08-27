"""Bounded trusted-game fixtures for isolated differential prototypes."""

from __future__ import annotations

import contextlib
import io

import jax.numpy as jnp

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.history.fixed_point import (
    resolve_mistaken_actions,
)
from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
    compile_current_action_plan,
    interpret_accepted_actions,
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan


def lane_at_boundary(boundary_count: int, seed: int = 0):
    """Build one trusted five-player archive prefix without HSM evaluation."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    actions = load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    for action in actions[:boundary_count]:
        lane = replay.advance(
            lane, selected_action_id=jnp.asarray(action, dtype=jnp.int8)
        )
    return replay, lane


def prepared_history(boundary_count: int = 0, seed: int = 0):
    """Return a protected prepared boundary, compilation, and accepted plan."""

    replay, lane = lane_at_boundary(boundary_count, seed)
    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index],
        mcvp_enabled=False,
    )
    boundary = replay.prepare(lane.archive, request)
    shape = selected_runtime_shape(5)
    compilation = compile_chronological_knowledge(boundary, request, shape)
    history = interpret_accepted_actions(boundary, compilation, request)
    return boundary, request, shape, compilation, history


def finalized_selected_plan(
    selected_action_id: int, *, boundary_count: int = 0, seed: int = 0
):
    """Return one protected finalized plan and its observer coordinate."""

    boundary, request, shape, compilation, history = prepared_history(
        boundary_count, seed
    )
    fixed_point, _, fixed_point_fit = resolve_mistaken_actions(
        request, history, shape
    )
    prepared = prepare_current_action(
        boundary,
        compilation,
        request,
        history,
        fixed_point.disabled_sources,
    )
    selected = jnp.asarray(selected_action_id, dtype=jnp.int8)
    finalized = compile_current_action_plan(
        boundary, compilation, request, prepared, selected
    )
    compact, compact_fit = _prepare_action_plan(
        finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected,
        disabled_sources=fixed_point.disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            shape.topology.num_players, shape.topology.hand_size
        ),
        physical_predicate_width=shape.topology.hand_size,
    )
    return (
        compact,
        compilation,
        request,
        fixed_point.disabled_sources,
        history.within_capacity & fixed_point_fit & finalized.within_capacity & compact_fit,
    )
