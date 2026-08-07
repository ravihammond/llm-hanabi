"""Configuration contract tests for legacy and canonical H-Group routes."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[4]
TRAIN_SRC = REPO_ROOT / "src" / "obl" / "obl_train"
if str(TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(TRAIN_SRC))

from obl.obl_train.conventions import h_group
from conventions.utils import (
    HGroupRuntime,
    get_convention_runtime,
    get_verifier,
    h_group_config,
)


def test_canonical_h_group_package_owns_public_integration_names() -> None:
    """The package root exposes only the durable training contract."""

    assert h_group.__all__ == ["FollowViolation", "HGroupRuntime"]
    assert h_group.FollowViolation.__name__ == "FollowViolation"
    assert HGroupRuntime.__name__ == "HGroupRuntime"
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


def test_canonical_h_group_routes_to_complete_hsm() -> None:
    """The canonical route selects the replay-and-solve training integration."""

    runtime = get_convention_runtime(
        {
            "VERIFIER_TYPE": "h-group",
            "HSM_ENABLE_MCVP": True,
        }
    )

    assert isinstance(runtime, HGroupRuntime)
    assert runtime.labels == ("HSM",)


def test_canonical_h_group_runtime_does_not_publish_the_profiler_owner() -> None:
    """The root training contract does not expose a library profiler route."""

    runtime = get_convention_runtime({"VERIFIER_TYPE": "h-group"})

    assert isinstance(runtime, HGroupRuntime)
    assert not hasattr(runtime, "implementation")


def test_canonical_h_group_runtime_does_not_publish_a_profile_identity() -> None:
    """MCVP configuration does not become a root-level profile identifier."""

    runtime = get_convention_runtime(
        {"VERIFIER_TYPE": "h-group", "HSM_ENABLE_MCVP": True}
    )

    assert isinstance(runtime, HGroupRuntime)
    assert not hasattr(runtime, "semantic_profile")


def test_canonical_h_group_route_rejects_the_removed_profile_name() -> None:
    """The training configuration exposes MCVP without a profile selector."""

    with pytest.raises(ValueError, match="HSM_SEMANTIC_PROFILE"):
        get_convention_runtime(
            {
                "VERIFIER_TYPE": "h-group",
                "HSM_SEMANTIC_PROFILE": "level-1",
            }
        )


def test_h_group_config_projection_owns_static_semantic_options() -> None:
    """Workflow adapters share the canonical static MCVP option."""

    assert h_group_config({"VERIFIER_TYPE": "h-group"}) == {
        "VERIFIER_TYPE": "h-group",
        "HSM_ENABLE_MCVP": False,
    }


def test_verifier_names_are_matched_exactly() -> None:
    """Names merely containing h-group must not silently select a verifier."""

    with pytest.raises(ValueError, match="Invalid verifier type"):
        get_verifier(
            {
                "VERIFIER_TYPE": "experimental-h-group-copy",
                "CONVENTIONS": ["play"],
            }
        )


def test_repository_h_group_configs_are_unambiguous() -> None:
    """Checked-in routes must not mix canonical HSM and legacy fields."""

    roots = [
        TRAIN_SRC / "config",
        TRAIN_SRC / "pipeline_configs",
        TRAIN_SRC / "proxy_eval" / "eval_configs",
        REPO_ROOT / "tests" / "fixtures",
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

    path = TRAIN_SRC / "config" / "ippo_maxent_hsm_rcpo.yaml"
    config = yaml.safe_load(path.read_text())

    runtime = get_convention_runtime(config)

    assert isinstance(runtime, HGroupRuntime)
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
    }.intersection(config)


@pytest.mark.parametrize(
    "legacy_field",
    [
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
    ],
)
def test_canonical_h_group_rejects_legacy_belief_fields(
    legacy_field: str,
) -> None:
    """Canonical HSM configuration cannot retain convention-belief controls."""

    with pytest.raises(ValueError, match=legacy_field):
        get_convention_runtime(
            {
                "VERIFIER_TYPE": "h-group",
                legacy_field: False,
            }
        )


def test_main_training_entrypoint_builds_with_canonical_hsm_config() -> None:
    """The canonical config reaches IPPO setup without a legacy verifier."""

    path = TRAIN_SRC / "config" / "ippo_maxent_hsm_rcpo.yaml"
    config = OmegaConf.create(yaml.safe_load(path.read_text()))
    train = importlib.import_module("obl.obl_train.train")

    training_operation = train.make_train(config, "test", "test")

    assert callable(training_operation)
    assert config["CONVENTIONS_STR"] == ["HSM"]


def _contains_mixed_h_group(value: object) -> bool:
    """Return whether canonical HSM is combined with legacy configuration."""

    if isinstance(value, dict):
        verifier_type = value.get("VERIFIER_TYPE", value.get("verifier_type"))
        legacy_fields = {
            "CONVENTIONS",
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


@pytest.mark.parametrize(
    "h_group_field",
    ["HSM_SEMANTIC_PROFILE", "HSM_ENABLE_MCVP"],
)
def test_legacy_route_rejects_h_group_semantic_fields(
    h_group_field: str,
) -> None:
    """Legacy experiments cannot silently acquire canonical HSM semantics."""

    with pytest.raises(ValueError, match=h_group_field):
        get_verifier(
            {
                "VERIFIER_TYPE": "legacy-h-group-flat",
                "CONVENTIONS": ["play"],
                h_group_field: False,
            }
        )


@pytest.mark.parametrize(
    "legacy_field",
    [
        "CONVENTIONS",
        "R_MIX",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
        "CONVENTION_OPPORTUNITY",
        "CONVENTION_NOT_FOLLOWED",
        "RESOLVED_CONVENTION_CLASSIFIER",
    ],
)
def test_h_group_route_rejects_legacy_fields_before_reporting_cutover(
    legacy_field: str,
) -> None:
    """Mixed configurations must identify the incompatible field directly."""

    with pytest.raises(ValueError, match=legacy_field):
        get_verifier(
            {
                "VERIFIER_TYPE": "h-group",
                legacy_field: False,
            }
        )
