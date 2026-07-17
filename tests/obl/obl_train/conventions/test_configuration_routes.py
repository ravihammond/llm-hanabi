"""Configuration contract tests for legacy and production H-Group routes."""

from __future__ import annotations

import sys
from pathlib import Path
import re

import pytest

TRAIN_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(TRAIN_SRC))

from conventions.utils import get_verifier

_AMBIGUOUS_H_GROUP_VALUE = re.compile(
    r"(?:VERIFIER_TYPE|verifier_type)(?:['\"])?\s*[:=]\s*['\"]h-group['\"]"
)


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
    ]
    ambiguous = []
    for root in roots:
        for path in root.rglob("*.yaml"):
            if _AMBIGUOUS_H_GROUP_VALUE.search(path.read_text()):
                ambiguous.append(path.relative_to(TRAIN_SRC))

    assert ambiguous == []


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
