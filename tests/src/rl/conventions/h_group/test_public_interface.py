# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the supported H-group package and training configuration.

Read the active training YAML and inspect the package exports. Keep removed MCVP
settings and old pre/post evidence types out of the production interface.
"""

from __future__ import annotations

import pathlib

import jax
import jax.numpy as jnp
import pytest
import yaml

import rl.conventions.h_group as h_group
from rl.conventions.h_group import game_topology
from tests.src.rl.conventions.h_group import scenario_support


def test_production_surface_and_training_config_exclude_mcvp() -> None:
    """Check that obsolete MCVP configuration and evidence exports are absent.

    Load the HSM training configuration and assert that it has no
    HSM_ENABLE_MCVP setting. Check that the public package exports neither
    PreActionEvidence nor PostActionEvidence.
    """

    # Inspect public exports and training settings for the absence of retired MCVP
    # interfaces.
    root = pathlib.Path(__file__).resolve().parents[5]
    config = yaml.safe_load(
        (
            root / "src/rl/config/ippo_maxent_hsm_rcpo.yaml"
        ).read_text()
    )

    assert "HSM_ENABLE_MCVP" not in config
    assert not hasattr(h_group, "PreActionEvidence")
    assert not hasattr(h_group, "PostActionEvidence")


def test_standard_topologies_have_exact_action_geometry() -> None:
    """Keep the standard hand sizes and canonical action IDs for every seat count."""

    # These are the physical game's published encodings, independent of how
    # convention knowledge is calculated or retained between turns.
    observed = {}
    for players in (2, 3, 4, 5):
        topology = game_topology.Topology.standard(players)
        observed[players] = (topology.hand_size, topology.action_count,
                             topology.noop_action_id)
    assert observed == {2: (5, 21, 20), 3: (5, 31, 30),
                        4: (4, 39, 38), 5: (4, 49, 48)}


@pytest.mark.jax
def test_catalogue_returns_masks_only_and_silences_illegal_actions() -> None:
    """Return only requested verdict masks, with neutral fields for illegal rows."""

    # Request the real complete action list and use the authority's legality.
    # The convention tracker owns no separate action catalogue in its result.
    scenario = scenario_support.Scenario(
        2, {0: (5, 8, 13, 17, 22), 1: (0, 6, 12, 18, 24)})
    count = game_topology.Topology.standard(2).action_count
    ids = jnp.arange(count, dtype=jnp.int32)[None]
    _, _, legal = scenario_support._actor_inputs(
        scenario.authority, scenario.environment)
    legal = legal[None].astype(jnp.bool_)
    result = scenario.operations.evaluate(scenario.state, scenario.authority, ids, legal)

    # Every public status field preserves the same game and request axes.
    # Illegal actions carry no verdict, even though other rows require reasoning.
    assert isinstance(result, h_group.HSMClassification)
    assert len(jax.tree.leaves(result)) == 4
    for field in jax.tree.leaves(result):
        assert field.shape == (1, count)
        assert field.dtype == jnp.bool_
        assert not bool(jnp.any(field[~legal]))
    assert not hasattr(result, "next_state")
    assert not hasattr(result, "minimum_value")
