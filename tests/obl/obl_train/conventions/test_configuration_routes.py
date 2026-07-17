"""Configuration contract tests for legacy and production H-Group routes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
TRAIN_SRC = REPO_ROOT / "src" / "obl" / "obl_train"
if str(TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(TRAIN_SRC))

from conventions.utils import get_verifier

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


def test_canonical_h_group_is_unavailable_until_atomic_cutover() -> None:
    """The canonical route must never select the legacy or incomplete HSM."""

    with pytest.raises(ValueError, match="not available.*legacy-h-group-flat"):
        get_verifier({"VERIFIER_TYPE": "h-group"})


def test_verifier_names_are_matched_exactly() -> None:
    """Names merely containing h-group must not silently select a verifier."""

    with pytest.raises(ValueError, match="Invalid verifier type"):
        get_verifier(
            {
                "VERIFIER_TYPE": "experimental-h-group-copy",
                "CONVENTIONS": ["play"],
            }
        )


def test_repository_flat_experiment_configs_use_explicit_legacy_route() -> None:
    """Checked-in flat experiments must retain explicit reproduction provenance."""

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
                if any(_contains_ambiguous_h_group(document) for document in documents):
                    ambiguous.append(path.relative_to(REPO_ROOT))

    assert ambiguous == []


def _contains_ambiguous_h_group(value: object) -> bool:
    """Return whether structured config data selects the ambiguous route name."""

    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"VERIFIER_TYPE", "verifier_type"} and item == "h-group":
                return True
            if _contains_ambiguous_h_group(item):
                return True
    elif isinstance(value, list):
        return any(_contains_ambiguous_h_group(item) for item in value)
    return False


@pytest.mark.parametrize(
    "production_field",
    ["HSM_SEMANTIC_PROFILE", "HSM_ENABLE_MCVP"],
)
def test_legacy_route_rejects_production_semantic_fields(
    production_field: str,
) -> None:
    """Legacy experiments cannot silently acquire production semantics."""

    with pytest.raises(ValueError, match=production_field):
        get_verifier(
            {
                "VERIFIER_TYPE": "legacy-h-group-flat",
                "CONVENTIONS": ["play"],
                production_field: False,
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
def test_production_route_rejects_legacy_fields_before_reporting_cutover(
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
