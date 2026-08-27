"""Supervised protected selected-action differentials for Grounded Repair."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import pytest

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_FIXTURE_PATH = _HERE / "repair_fixtures.py"
_EXPECTED_FIXTURE_HASH = (
    "ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6"
)
_PROTECTED_PATH = (
    _REPO / "src/obl/obl_train/conventions/h_group/projections/selected.py"
)
_EXPECTED_PROTECTED_HASH = (
    "809f36118d05e4a21d5fe53c16fd67f8d7124840318e24daf3049c19e91d5a75"
)


def _load_fixture():
    """Load the repair fixture only after fixture and protected-source checks."""

    mismatches = []
    actual_fixture = hashlib.sha256(_FIXTURE_PATH.read_bytes()).hexdigest()
    if actual_fixture != _EXPECTED_FIXTURE_HASH:
        mismatches.append(
            f"fixture: expected {_EXPECTED_FIXTURE_HASH}, got {actual_fixture}"
        )
    actual_protected = hashlib.sha256(_PROTECTED_PATH.read_bytes()).hexdigest()
    if actual_protected != _EXPECTED_PROTECTED_HASH:
        mismatches.append(
            "protected selected: expected "
            f"{_EXPECTED_PROTECTED_HASH}, got {actual_protected}"
        )
    if mismatches:
        raise ImportError("protected repair input drift: " + "; ".join(mismatches))
    name = "integrated_streaming_finalist_protected_repair_fixtures"
    spec = importlib.util.spec_from_file_location(name, _FIXTURE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load repair fixture")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fixtures = _load_fixture()
integrated = fixtures.integrated
evaluate_protected = importlib.import_module(
    "obl.obl_train.conventions.h_group.projections.selected"
).evaluate_selected_action


_protected_jit = jax.jit(
    lambda lane, action: evaluate_protected(
        lane,
        selected_action_id=action,
        num_players=5,
        mcvp_enabled=False,
    )
)


@pytest.mark.parametrize(
    "role", tuple(fixtures.REPAIR_CUTS), ids=tuple(fixtures.REPAIR_CUTS)
)
def test_supervised_protected_selected_repair_matches_current(role: str) -> None:
    """Match protected public bits in a fresh process with an external timeout."""

    coordinate = fixtures.build_repair_coordinate(role, mcvp_enabled=False)
    actual = integrated.evaluate_selected_action_jit(
        coordinate.repaired_lane,
        coordinate.ordinary.selected_action,
        coordinate.ordinary.incoming_state,
        mcvp_enabled=False,
    )
    protected = _protected_jit(
        coordinate.repaired_lane, coordinate.ordinary.selected_action
    )
    jax.block_until_ready((actual, protected))
    assert bool(actual.valid_input)
    assert bool(jnp.array_equal(actual.follows, protected.follows))
    assert bool(jnp.array_equal(actual.violates, protected.violates))
