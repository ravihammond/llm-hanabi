"""Configuration contract tests for legacy and canonical H-Group routes."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[4]
TRAIN_SRC = REPO_ROOT / "src" / "rl"

from rl.conventions import h_group
from rl.conventions.utils import get_verifier


def test_canonical_h_group_package_owns_public_integration_names() -> None:
    """The package root exposes only the durable training contract."""

    # Check the durable exports before confirming the removed evaluator names stay absent.

    assert h_group.__all__ == [
        "HGroupRuntime",
        "HGroupTrainingState",
        "HSM",
        "HSMClassification",
        "HSMState",
        "HSMUpdate",
    ]
    for removed_name in (
        "FullDiagnosticMode",
        "api",
        "HSMResult",
        "SelectedActionMode",
        "evaluate_full_diagnostic",
        "evaluate_hsm",
        "evaluate_selected_action",
    ):
        assert not hasattr(h_group, removed_name)


def test_installed_hsm_profiler_remains_an_independent_process_interface() -> None:
    """The profiler command remains callable without a root evaluator import."""

    # Read the installed command’s help and check that the JSON output flag is advertised.

    completed = subprocess.run(
        ("hsm-profiler", "--help"),
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "--json-output" in completed.stdout


def test_legacy_h_group_flat_preserves_the_flat_verifier_bundle() -> None:
    """The explicit legacy route must retain the historical verifier meaning."""

    # Resolve the explicit legacy route and inspect its verifier order and labels.

    verifier, labels = get_verifier(
        {
            "VERIFIER_TYPE": "legacy-h-group-flat",
            "CONVENTIONS": ["play", "critical_save", "gtp", "chop"],
        }
    )

    assert labels == ["Play", "CriticalSave", "GTP", "Chop"]
    assert [type(item).__name__ for item in verifier.verifiers] == [
        "PlayConventionVerifier",
        "CriticalSaveConventionVerifier",
        "GTPConventionVerifier",
        "ChopConventionVerifier",
    ]


def test_verifier_names_are_matched_exactly() -> None:
    """Names merely containing h-group must not silently select a verifier."""

    # Pass a lookalike route name and require the existing invalid-type error.

    with pytest.raises(ValueError, match="Invalid verifier type"):
        get_verifier(
            {
                "VERIFIER_TYPE": "experimental-h-group-copy",
                "CONVENTIONS": ["play"],
            }
        )


def test_repository_h_group_configs_are_unambiguous() -> None:
    """Checked-in routes must not mix canonical HSM and legacy fields."""

    # Scan the committed configuration owners and collect any mixed semantic routes.

    roots = [
        TRAIN_SRC / "config",
        TRAIN_SRC / "pipeline_configs",
        TRAIN_SRC / "proxy_eval" / "eval_configs",
        REPO_ROOT / "tests" / "src" / "rl" / "models" / "fixtures",
    ]
    ambiguous = []
    for root in roots:
        for pattern in ("*.yaml", "*.yml"):
            for path in root.rglob(pattern):
                documents = yaml.safe_load_all(path.read_text())
                if any(_contains_mixed_h_group(document) for document in documents):
                    ambiguous.append(path.relative_to(REPO_ROOT))

    assert ambiguous == []


def test_h_group_training_config_uses_only_canonical_hsm_fields() -> None:
    """The runnable cutover config must not inherit the legacy field family."""

    # Load the HSM experiment and check its controller plus absence of legacy convention fields.

    path = TRAIN_SRC / "config" / "ippo_maxent_hsm_rcpo.yaml"
    config = yaml.safe_load(path.read_text())

    assert config["VERIFIER_TYPE"] == "h-group"
    assert config["REWARD_SHAPING_MODE"] == "adaptive_constraint"
    assert config["CONSTRAINT_CONTROLLER"] == "rcpo"
    assert not {
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
        "HSM_ENABLE_MCVP",
    }.intersection(config)


def test_main_training_entrypoint_builds_with_canonical_hsm_config() -> None:
    """The canonical config reaches IPPO setup without a legacy verifier."""

    # Build the training operation from the production HSM config and inspect its convention label.

    path = TRAIN_SRC / "config" / "ippo_maxent_hsm_rcpo.yaml"
    config = OmegaConf.create(yaml.safe_load(path.read_text()))
    train = importlib.import_module("rl.training.train")

    training_operation = train.make_train(config, "test", "test")

    assert callable(training_operation)
    assert config["CONVENTIONS_STR"] == ["HSM"]


def test_removed_mcvp_flag_is_ignored_by_canonical_training_route() -> None:
    """An external stale MCVP flag neither configures nor blocks the HSM."""

    # Add the obsolete flag to the HSM config and confirm factory construction still succeeds.

    path = TRAIN_SRC / "config" / "ippo_maxent_hsm_rcpo.yaml"
    config = OmegaConf.create(yaml.safe_load(path.read_text()))
    config["HSM_ENABLE_MCVP"] = True
    train = importlib.import_module("rl.training.train")

    training_operation = train.make_train(config, "test", "test")

    assert callable(training_operation)
    assert config["CONVENTIONS_STR"] == ["HSM"]


def test_removed_mcvp_flag_is_ignored_by_legacy_verifier_route() -> None:
    """The removed option is not read or validated by legacy reproduction."""

    # Pass the obsolete flag through the legacy route and retain the same verifier label.

    _, labels = get_verifier(
        {
            "VERIFIER_TYPE": "legacy-h-group-flat",
            "CONVENTIONS": ["play"],
            "HSM_ENABLE_MCVP": True,
        }
    )

    assert labels == ["Play"]


def _contains_mixed_h_group(value: object) -> bool:
    """Return whether canonical HSM is combined with legacy configuration.

    Args:
        value: Configuration value inspected for mixed canonical and legacy fields.

    Returns:
        Whether any canonical HSM configuration contains legacy-only fields."""

    # Walk nested configuration values and reject legacy fields only on the canonical route.

    if isinstance(value, dict):
        verifier_type = value.get("VERIFIER_TYPE", value.get("verifier_type"))
        legacy_fields = {
            "CONVENTIONS",
            "HSM_SEMANTIC_PROFILE",
            "R_MIX",
            "CONV_PI_INJECTION",
            "CONV_ACTION_LOSS_MASKS",
            "ACTION_LOSS_MASKS",
            "CONV_ACTION_MASKING_COEF",
            "CONVENTION_OPPORTUNITY",
            "CONVENTION_NOT_FOLLOWED",
            "RESOLVED_CONVENTION_CLASSIFIER",
        }
        if verifier_type == "h-group" and legacy_fields.intersection(value):
            return True
        for key, item in value.items():
            if _contains_mixed_h_group(item):
                return True
    elif isinstance(value, list):
        return any(_contains_mixed_h_group(item) for item in value)
    return False
