"""Hash-pinned fixtures and exact assertions for parallel batch v2 tests."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp


HERE = Path(__file__).resolve().parent
CANDIDATES = HERE.parent
PATHS = {
    "parallel": HERE / "parallel_batch_v2.py",
    "common": HERE / "parallel_batch_v2_common.py",
    "chronology": HERE / "parallel_batch_v2_chronology.py",
    "history": HERE / "parallel_batch_v2_history.py",
    "current": HERE / "parallel_batch_v2_current.py",
    "semantics": HERE / "parallel_batch_v2_semantics.py",
    "scalar": HERE / "integrated.py",
    "serial": HERE / "batch.py",
    "trusted": CANDIDATES / "integrated-dense-engine/trusted_fixture.py",
    "authority": HERE / "validation_fixtures.py",
    "repair": HERE / "repair_fixtures.py",
    "edges": HERE / "test_integrated_backend_edges.py",
}
EXPECTED_HASHES = {
    "parallel": "c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79",
    "common": "393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed",
    "chronology": "e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7",
    "history": "48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc",
    "current": "23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae",
    "semantics": "f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769",
    "scalar": "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088",
    "serial": "5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b",
    "trusted": "0c27a6046d21c85689841097cbbacaadeccd4dcf6da0e78b1ca2393b236dfa07",
    "authority": "d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843",
    "repair": "ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6",
    "edges": "5dfea131c6d0b194722703c0b077e16424b0d3f079a04e8c7676b47c268ce69f",
}


def verify_inputs() -> None:
    """Reject drift in every runtime, authority, and synthetic test input."""

    mismatches = []
    for name, path in PATHS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != EXPECTED_HASHES[name]:
            mismatches.append(
                f"{name}: expected {EXPECTED_HASHES[name]}, got {actual}"
            )
    if mismatches:
        raise ImportError("parallel-v2 test drift: " + "; ".join(mismatches))


def load(path: Path, name: str):
    """Load one exact test dependency and reject module-name substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module name {name} owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


verify_inputs()
parallel = load(PATHS["parallel"], "parallel_batch_v2_candidate")
trusted = load(PATHS["trusted"], "parallel_batch_v2_trusted_fixture")
authority = load(PATHS["authority"], "parallel_batch_v2_authority_fixture")
repair = load(PATHS["repair"], "parallel_batch_v2_repair_fixture")
edges = load(PATHS["edges"], "parallel_batch_v2_backend_edges")
integrated = parallel.integrated
serial = parallel.serial


def stack(values):
    """Stack equal-structure lane, state, or component pytrees."""

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *values)


def sync(value):
    """Synchronize every device leaf before host assertions."""

    jax.block_until_ready(value)
    return value


def assert_tree_equal(expected, actual) -> None:
    """Require exact equality for every corresponding pytree leaf."""

    expected_leaves = jax.tree.leaves(expected)
    actual_leaves = jax.tree.leaves(actual)
    assert len(expected_leaves) == len(actual_leaves)
    for left, right in zip(expected_leaves, actual_leaves, strict=True):
        assert bool(jnp.array_equal(left, right))


def lane_at(values, lane: int):
    """Gather one host-selected lane from a batched pytree."""

    return jax.tree.map(lambda leaf: leaf[lane], values)


def initial(seed: int):
    """Return one B0 authority-owned lane, action, and clean retained state."""

    _, lane = trusted.lane_at_boundary(0, seed=seed)
    actions = trusted.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    action = jnp.asarray(actions[0], dtype=jnp.int8)
    return lane, action, integrated.initialize_state(lane)


def carry(lanes, states):
    """Stack lanes/states into the exact public paired batch carry."""

    return serial.BatchSelectedCarry(stack(tuple(lanes)), stack(tuple(states)))


def program(width: int, mcvp_enabled: bool, **overrides):
    """Build one explicit static v2 profile used by an isolated test node."""

    defaults = {
        "outer_width": width,
        "lane_chunk_width": min(width, 8),
        "semantic_width": min(width, 2),
        "history_axis_width": min(width, 2),
        "history_pair_width": 1,
        "current_axis_width": min(width, 2),
        "current_pair_width": 1,
        "mcvp_enabled": mcvp_enabled,
    }
    defaults.update(overrides)
    return parallel.make_parallel_batch_program(**defaults)


def scalar(lane, action, state, *, mcvp_enabled: bool):
    """Run the frozen scalar authority at the same pre-transition coordinate."""

    return integrated.evaluate_selected_action_jit(
        lane, action, state, mcvp_enabled=mcvp_enabled
    )


def assert_lane_matches_scalar(batch, lane: int, expected, incoming_state) -> None:
    """Compare every semantic/stage leaf shared with the frozen scalar result."""

    scalar_fields = (
        "follows",
        "violates",
        "valid_input",
        "protocol_valid",
        "chronology_exact",
        "direct_context_valid",
        "accepted_complete",
        "historical_valid",
        "historical_complete",
        "current_complete",
        "compact_complete",
        "plan_complete",
        "used_full_rebuild",
        "solved_root_count",
        "historical_pass_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend_id",
    )
    for name in scalar_fields:
        actual = getattr(batch, name)[lane]
        assert bool(jnp.array_equal(actual, getattr(expected, name))), name
    actual_state = lane_at(batch.next_carry.retained, lane)
    expected_state = expected.state if bool(expected.valid_input) else incoming_state
    assert_tree_equal(expected_state, actual_state)


def run_batch(items, *, mcvp_enabled: bool, **overrides):
    """Execute one stacked coordinate list through its explicit-width program."""

    lanes, actions, states = zip(*items, strict=True)
    batch_carry = carry(lanes, states)
    active = jnp.ones((len(items),), dtype=jnp.bool_)
    result = program(len(items), mcvp_enabled, **overrides)(
        batch_carry, jnp.stack(actions), active
    )
    return sync(result), tuple(states)
