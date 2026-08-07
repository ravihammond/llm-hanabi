"""Selected-action training behavior through its durable runtime seam."""

from __future__ import annotations

from dataclasses import fields
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.archive import (
    ArchiveReplaySpine,
    HSMArchiveState,
)
from obl.obl_train.conventions.h_group.contract import (
    BoundaryZeroGame,
    GroundedRepair,
)
from obl.obl_train.conventions.h_group import runtime as h_group_runtime
from obl.obl_train.conventions.h_group.workflow_adapters import (
    boundary_zero_from_deck_order,
)
from obl.obl_train.conventions.h_group.wrapper import HGroupWrapper


class _WidthOneSelectedHSM(ArchiveReplaySpine):
    """Trace-safe width-one implementation for training adapter coverage."""

    def __init__(self) -> None:
        """Skip heavyweight compiler setup for this runtime-seam fixture."""

        pass

    def evaluate_selected(
        self,
        archive: HSMArchiveState,
        selected_action_id: jnp.ndarray,
    ) -> h_group.FollowViolation:
        """Return deterministic width-one classifications for public-seam tests."""

        del archive
        return h_group.FollowViolation(
            follows=selected_action_id == jnp.asarray(6, dtype=jnp.int8),
            violates=selected_action_id == jnp.asarray(5, dtype=jnp.int8),
        )


def _standard_deck() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


def _boundary_zero() -> BoundaryZeroGame:
    return boundary_zero_from_deck_order(_standard_deck(), num_players=2)


def _lane(
    implementation: ArchiveReplaySpine,
    generation_id: int = 39,
) -> h_group_runtime.HGroupLaneState:
    return h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
    )


def test_training_runtime_initializes_without_diagnostic_manifest_authority() -> None:
    """Initialize every training topology without diagnostic manifest code."""

    program = textwrap.dedent(
        """
        import importlib.abc
        import sys

        sys.path.insert(0, "src/obl/obl_train")

        class BlockDiagnosticManifest(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname == "obl.obl_train.conventions.h_group.manifests":
                    raise ModuleNotFoundError(fullname)
                return None

        sys.meta_path.insert(0, BlockDiagnosticManifest())

        import jaxmarl
        from obl.obl_train.conventions.utils import get_convention_runtime

        for num_players in range(2, 6):
            runtime = get_convention_runtime(
                {
                    "VERIFIER_TYPE": "h-group",
                    "ENV_KWARGS": {"num_agents": num_players},
                }
            )
            runtime.wrap_environment(
                jaxmarl.make("hanabi", num_agents=num_players)
            )
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", program],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_selected_training_adapter_returns_only_follow_violation() -> None:
    """Training exposes exactly the two width-one classification leaves."""

    result = h_group_runtime.evaluate_h_group_selected_action(
        _WidthOneSelectedHSM(),
        _lane(_WidthOneSelectedHSM()),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
    )

    leaves = jax.tree.leaves(result)
    assert len(leaves) == 2
    assert all(leaf.shape == () and leaf.dtype == jnp.bool_ for leaf in leaves)
    assert not bool(result.follows)
    assert bool(result.violates)


@pytest.mark.parametrize(
    ("selected_action_id", "expected_follow", "expected_violation"),
    [(6, True, False), (5, False, True), (10, False, False)],
)
def test_selected_training_result_reaches_acting_player_constraint_cost(
    selected_action_id: int,
    expected_follow: bool,
    expected_violation: bool,
) -> None:
    """Follow, Violation, and neither reach only the acting player's route."""

    implementation = _WidthOneSelectedHSM()
    result = h_group_runtime.evaluate_h_group_selected_action(
        implementation,
        _lane(implementation),
        selected_action_id=jnp.asarray(selected_action_id, dtype=jnp.int8),
    )
    info = h_group_runtime.h_group_constraint_info(
        result,
        num_agents=2,
        acting_agent_index=jnp.asarray(1, dtype=jnp.int8),
    )

    assert bool(result.follows) is expected_follow
    assert bool(result.violates) is expected_violation
    assert not (bool(result.follows) and bool(result.violates))
    assert info["is_acting_player"].tolist() == [False, True]
    assert info["hsm_follow"].tolist() == [0.0, float(expected_follow)]
    assert info["hsm_violation"].tolist() == [0.0, float(expected_violation)]


def test_wrapper_carries_only_archive_and_selected_constraint_result() -> None:
    """Training wrapper omits diagnostics, failures, and profiler state."""

    implementation = _WidthOneSelectedHSM()
    env = HGroupWrapper(
        jaxmarl.make("hanabi", num_agents=2),
        implementation=implementation,
    )
    _, state = env.reset(jax.random.PRNGKey(7))
    actor_seat = int(jnp.argmax(state.env_state.cur_player_idx))
    actor_agent = int(state.env_state.seat_order[actor_seat])
    actions = {
        agent: jnp.asarray(5 if index == actor_agent else 20, dtype=jnp.int32)
        for index, agent in enumerate(env.agents)
    }

    _, next_state, reward, _, info = env.step(
        jax.random.PRNGKey(8), state, actions
    )

    assert {field.name for field in fields(type(next_state.hsm_lane))} == {"archive"}
    assert int(next_state.hsm_lane.archive.transition_count) == 1
    assert info["hsm_violation"].tolist() == [
        float(actor_agent == 0),
        float(actor_agent == 1),
    ]
    assert info["env_reward"].tolist() == [float(reward[a]) for a in env.agents]
    assert {
        "hsm_action_time",
        "hsm_failure_valid",
        "hsm_evaluated",
        "authority_action_legal",
    }.isdisjoint(info)


@pytest.mark.jax
def test_selected_training_jit_vmap_scan_keeps_lanes_independent() -> None:
    """Selected actions remain traced data under jit, vmap, and scan."""

    implementation = _WidthOneSelectedHSM()
    lanes = jax.tree.map(
        lambda value: jnp.stack((value, value)),
        _lane(implementation),
    )
    selected_actions = jnp.asarray(((5, 6), (10, 5), (6, 10)), dtype=jnp.int8)

    def scan_step(lane_batch, actions):
        results = jax.vmap(
            lambda lane, action: h_group_runtime.evaluate_h_group_selected_action(
                implementation,
                lane,
                selected_action_id=action,
            )
        )(lane_batch, actions)
        return lane_batch, results

    unchanged, results = jax.jit(
        lambda initial: jax.lax.scan(scan_step, initial, selected_actions)
    )(lanes)

    assert results.follows.tolist() == [
        [False, True],
        [False, False],
        [True, False],
    ]
    assert results.violates.tolist() == [
        [True, False],
        [False, True],
        [False, False],
    ]
    assert all(
        bool(jnp.array_equal(before, after))
        for before, after in zip(
            jax.tree.leaves(lanes),
            jax.tree.leaves(unchanged),
            strict=True,
        )
    )


def test_h_group_lane_owns_grounded_repairs_without_diagnostic_state() -> None:
    """Grounded Repairs persist in the archive-only training lane."""

    implementation = _WidthOneSelectedHSM()
    lane = _lane(implementation, generation_id=71)
    card_id = int(lane.archive.hand_card_ids[0, 0, 0])
    identity = int(lane.archive.card_identity[card_id])
    repair = GroundedRepair(
        generation_id=lane.archive.generation_id,
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray(1 << identity, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    repaired = h_group_runtime.admit_h_group_repair(implementation, lane, repair)

    assert bool(repaired.archive.grounded_repair_valid[0, card_id])
    assert {field.name for field in fields(type(repaired))} == {"archive"}
