"""Authority-owned same-generation Grounded Repair coordinates.

The repair is admitted only after an ordinary B51 prefix has been validated by
the raw authority helper.  The current actor last cached B46, so qlate=B46 is
the latest repair boundary that invalidates cached current-observer work and
therefore requires the reviewed full-suffix route (B47 would leave only the
ordinary five unseen roots).
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.profiler.preset import acting_legal_actions
from obl.obl_train.conventions.h_group.profiler.transition import validate_transition
from obl.obl_train.conventions.h_group.replay import GroundedRepair, HGroupLaneState


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_BASE_PATH = _HERE / "validation_fixtures.py"
_EXPECTED_BASE_HASH = "d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843"
_REPAIR_PATHS = {
    "replay_owner": _REPO
    / "src/obl/obl_train/conventions/h_group/replay/__init__.py",
    "repair_schema": _REPO
    / "src/obl/obl_train/conventions/h_group/replay/state.py",
    "repair_reducer": _REPO
    / "src/obl/obl_train/conventions/h_group/replay/archive.py",
}
_EXPECTED_REPAIR_HASHES = {
    "replay_owner": "0cd9f14c48f47f4f74a9028e6df9fb51db4cdea15ee488844f537060b38122dc",
    "repair_schema": "3bc07af7b61a5532875398a3788b01d3fb895ed1cdcbb55f9b8a7a8de9f1f52c",
    "repair_reducer": "baa55f9a7a9b662e2113423c0e0b75316345a26398b1641e3685374ff31fc8c4",
}
REPAIR_CUTS = {"q0": 0, "qmid": 25, "qlate": 46}


def _verify_inputs() -> None:
    """Reject drift in the authority helper and repair owner/reducer."""

    actual_base = hashlib.sha256(_BASE_PATH.read_bytes()).hexdigest()
    mismatches = []
    if actual_base != _EXPECTED_BASE_HASH:
        mismatches.append(
            f"base fixture: expected {_EXPECTED_BASE_HASH}, got {actual_base}"
        )
    for name, path in _REPAIR_PATHS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = _EXPECTED_REPAIR_HASHES[name]
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, got {actual}")
    if mismatches:
        raise ImportError("repair fixture input drift: " + "; ".join(mismatches))


def _load_base():
    """Load the frozen authority-coordinate helper by exact path."""

    name = "integrated_streaming_finalist_repair_base"
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != _BASE_PATH:
            raise ImportError("repair base module name was substituted")
        return existing
    spec = importlib.util.spec_from_file_location(name, _BASE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load repair authority base")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_inputs()
base = _load_base()
integrated = base.integrated


class RepairCoordinate(NamedTuple):
    """One paired ordinary state plus an authority-checked repaired archive."""

    role: str
    available_from_boundary: int
    ordinary: object
    repaired_lane: HGroupLaneState
    card_id: jax.Array
    identity_bit: jax.Array
    raw_legal_mask: jax.Array


def _choose_card(archive, available_from_boundary: int) -> int:
    """Choose the first born Stable Card legal for the requested repair cut."""

    for card_id, birth in enumerate(archive.card_birth_boundary):
        born = int(birth)
        if born >= 0 and born <= available_from_boundary:
            return card_id
    raise ValueError("repair cut has no born Stable Card")


def _assert_only_repair_tables_changed(original, repaired) -> None:
    """Require archive immutability outside the three dense repair tables."""

    reconstructed = original.replace(
        grounded_repair_valid=repaired.grounded_repair_valid,
        grounded_allowed_identity_mask=repaired.grounded_allowed_identity_mask,
        grounded_excluded_identity_mask=repaired.grounded_excluded_identity_mask,
    )
    equal = jax.tree.map(jnp.array_equal, reconstructed, repaired)
    if not jax.tree_util.tree_all(equal):
        raise ValueError("repair admission changed non-repair archive state")


def _assert_repair_suffix(
    original, repaired, card_id: int, available_from_boundary: int, identity_bit
) -> None:
    """Require exact unchanged prefix and singleton grounded suffix."""

    prefix = slice(0, available_from_boundary)
    suffix = slice(available_from_boundary, None)
    if not bool(
        jnp.array_equal(
            repaired.grounded_repair_valid[prefix, card_id],
            original.grounded_repair_valid[prefix, card_id],
        )
    ):
        raise ValueError("repair rewrote evidence before its availability cut")
    valid_suffix = repaired.grounded_repair_valid[suffix, card_id]
    allowed_suffix = repaired.grounded_allowed_identity_mask[suffix, card_id]
    excluded_suffix = repaired.grounded_excluded_identity_mask[suffix, card_id]
    if not bool(jnp.all(valid_suffix)):
        raise ValueError("repair suffix is not densely valid")
    if not bool(jnp.all(allowed_suffix == identity_bit)):
        raise ValueError("repair suffix did not retain the exact singleton")
    if not bool(jnp.all(excluded_suffix == 0)):
        raise ValueError("repair suffix unexpectedly excludes identities")


def _assert_target_authority(ordinary, repaired_lane) -> jax.Array:
    """Revalidate target actor, legality, chronology, and raw mask after repair."""

    validation = validate_transition(
        ordinary.environment,
        ordinary.authority_state,
        repaired_lane,
        ordinary.selected_action,
    )
    required = (
        validation.physical_actor_valid
        & validation.roster_mapping_valid
        & validation.action_in_range
        & validation.authority_action_legal
        & validation.chronology_valid
    )
    _, raw_legal = acting_legal_actions(
        ordinary.environment, ordinary.authority_state
    )
    valid = (
        required
        & jnp.array_equal(raw_legal, ordinary.raw_legal_mask)
        & raw_legal[ordinary.selected_action.astype(jnp.int32)]
        & (repaired_lane.archive.transition_count == ordinary.boundary)
        & (repaired_lane.archive.generation_id == ordinary.lane.archive.generation_id)
    )
    if not bool(valid):
        raise ValueError("repair changed the authority-owned selected coordinate")
    return raw_legal


def build_repair_coordinate(
    role: str, *, mcvp_enabled: bool
) -> RepairCoordinate:
    """Admit q0/qmid/qlate repair onto one paired authority-owned B51 state."""

    if role not in REPAIR_CUTS:
        raise ValueError("repair role must be q0, qmid, or qlate")
    ordinary = base.build_coordinate(
        "preset", 0, 51, mcvp_enabled=mcvp_enabled
    )
    q = REPAIR_CUTS[role]
    card_id = _choose_card(ordinary.lane.archive, q)
    identity = ordinary.lane.archive.card_identity[card_id].astype(jnp.uint32)
    identity_bit = jnp.left_shift(jnp.uint32(1), identity)
    repair = GroundedRepair(
        generation_id=ordinary.lane.archive.generation_id,
        available_from_boundary=jnp.asarray(q, dtype=jnp.int16),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        allowed_identity_mask=identity_bit,
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )
    repaired = ordinary.replay.admit_grounded_repair(ordinary.lane.archive, repair)
    _assert_only_repair_tables_changed(ordinary.lane.archive, repaired)
    _assert_repair_suffix(ordinary.lane.archive, repaired, card_id, q, identity_bit)
    repaired_lane = HGroupLaneState(archive=repaired)
    raw_legal = _assert_target_authority(ordinary, repaired_lane)
    return RepairCoordinate(
        role,
        q,
        ordinary,
        repaired_lane,
        jnp.asarray(card_id, dtype=jnp.int8),
        identity_bit,
        raw_legal,
    )
