"""Configuration contract tests for legacy and canonical H-Group routes."""

from __future__ import annotations

import importlib
import re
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
    """The canonical package is the sole responsibility-named H-Group surface."""

    assert h_group.HGroupWrapper.__name__ == "HGroupWrapper"
    assert h_group.HGroupWrapperState.__name__ == "HGroupWrapperState"
    assert HGroupRuntime.__name__ == "HGroupRuntime"


def test_canonical_package_exposes_no_removed_or_solver_helper_surface() -> None:
    """The cutover leaves no compatibility or broad solver helper interface."""

    assert not (TRAIN_SRC / "hsm").exists()
    assert not any(name.startswith("Production") for name in h_group.__all__)
    assert "HSMResultCacheIdentity" not in h_group.__all__
    assert not hasattr(h_group, "HSMResultCacheIdentity")
    assert "solve_exact_program" not in h_group.__all__
    assert "query_cache_lookup" not in h_group.__all__
    assert not hasattr(h_group.JAXMARLHSMAdapter, "evaluate")
    assert not hasattr(h_group.HanabiLiveHSMAdapter, "evaluate")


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
    """The canonical route selects replay-and-solve with its semantic profile."""

    runtime = get_convention_runtime(
        {
            "VERIFIER_TYPE": "h-group",
            "HSM_SEMANTIC_PROFILE": "level-1",
            "HSM_ENABLE_MCVP": True,
        }
    )

    assert isinstance(runtime, HGroupRuntime)
    assert isinstance(runtime.implementation, h_group.ArchiveReplaySpine)
    assert int(runtime.semantic_profile.profile_id) == 2
    assert runtime.labels == ("HSM",)


def test_h_group_config_projection_owns_profile_defaults() -> None:
    """Workflow adapters share one canonical profile projection."""

    assert h_group_config({"VERIFIER_TYPE": "h-group"}) == {
        "VERIFIER_TYPE": "h-group",
        "HSM_SEMANTIC_PROFILE": "level-1",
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


def test_h_group_contract_documents_final_cutover_and_cpu_gate() -> None:
    """Operator documentation must describe the post-cutover contract."""

    contract = (REPO_ROOT / "docs" / "reference" / "h-group-runtime-contract.md").read_text()
    normalized_contract = " ".join(contract.split())

    assert "remains unavailable until" not in contract
    assert "runtime deliberately rejects canonical `h-group` before cutover" not in contract
    assert "no automatic fallback" in contract
    assert "tests/obl/obl_train/conventions/h_group/test_api.py" in contract
    assert "at most one explicitly relevant H-Group test file" in contract
    assert "CPU" in contract
    assert "HSM Diagnosis" in contract
    assert "HSM Consensus Projection" in contract
    assert "selected-action mode" in contract
    assert "full-diagnostic mode" in contract
    assert "typed HSM failure" in contract
    assert "HSM ONE-BOUNDARY PROFILE" in contract
    assert "no diagnosis selector" in normalized_contract


def test_repository_has_no_obsolete_canonical_hsm_contract_surface() -> None:
    """Release-facing HSM files contain only the replacement contract."""

    obsolete_plan = REPO_ROOT / "agent-docs" / "wayfinder" / "hsm-plan.md"
    assert not obsolete_plan.exists()
    scoped_paths = [
        REPO_ROOT / "src" / "obl" / "obl_train" / "conventions" / "h_group",
        REPO_ROOT / "tests" / "obl" / "obl_train" / "conventions" / "h_group",
        REPO_ROOT / "docs" / "reference" / "h-group-runtime-contract.md",
        REPO_ROOT / "docs" / "reference" / "hsm-semantic-compiler-test-migration.md",
    ]
    forbidden_patterns = {
        "obsolete aggregate result contract": re.compile("aggregate-" + "only"),
        "compatibility-era result type": re.compile("HSM" + "TurnResult"),
        "obsolete relaxation model": re.compile("minimum-" + "source relaxation"),
        "release-status naming": re.compile(r"\bproduction\b", re.IGNORECASE),
        "relaxed source mask": re.compile("relaxed_" + "source_event_mask"),
        "standalone candidate verifier": re.compile("verify_" + "candidate"),
        "trusted/relaxed status": re.compile("exact " + "trusted/relaxed"),
    }
    violations: list[str] = []
    for scoped_path in scoped_paths:
        paths = (
            [scoped_path]
            if scoped_path.is_file()
            else [
                path
                for path in scoped_path.rglob("*")
                if path.is_file() and path.suffix in {".md", ".py"}
            ]
        )
        for path in paths:
            text = path.read_text()
            for surface, pattern in forbidden_patterns.items():
                if pattern.search(text):
                    violations.append(f"{path.relative_to(REPO_ROOT)}: {surface}")

    assert violations == []


def test_repository_agent_guidance_uses_canonical_h_group_test_scope() -> None:
    """Agent workflows guard the active canonical H-Group test package."""

    guidance_paths = (
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / ".sandcastle" / "implement-prompt.md",
        REPO_ROOT / ".sandcastle" / "merge-prompt.md",
    )

    for path in guidance_paths:
        guidance = path.read_text()
        assert "tests/obl/obl_train/conventions/h_group" in guidance
        assert "tests/obl/obl_train/" + "hsm" not in guidance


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
                "HSM_SEMANTIC_PROFILE": "level-1",
                legacy_field: False,
            }
        )
