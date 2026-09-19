# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the supported H-group package and training configuration.

Read the active training YAML and inspect the package exports. Keep removed MCVP
settings and old pre/post evidence types out of the production interface.
"""

from __future__ import annotations

import pathlib

import yaml

import rl.conventions.h_group as h_group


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
