"""Public production-surface tests for the forward HSM."""

from __future__ import annotations

from pathlib import Path

import yaml

import obl.obl_train.conventions.h_group as h_group


def test_production_surface_and_training_config_exclude_mcvp() -> None:
    """MCVP has no exported type, rule, or runtime configuration switch."""

    root = Path(__file__).resolve().parents[5]
    config = yaml.safe_load(
        (root / "src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml").read_text()
    )

    assert "HSM_ENABLE_MCVP" not in config
    assert not hasattr(h_group, "PreActionEvidence")
    assert not hasattr(h_group, "PostActionEvidence")
