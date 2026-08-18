"""Acceptance coverage for the current H-Group architectural authority."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ADR_ROOT = ROOT / "docs/adr"
REFERENCE_ROOT = ROOT / "docs/reference"


def _read(path: Path) -> str:
    """Read one repository document as UTF-8 text."""

    return path.read_text(encoding="utf-8")


def test_adr_0024_owns_the_current_architecture_topology() -> None:
    """The accepted ADR names the exact engine, operations, workflows, and seams."""

    adr = _read(
        ADR_ROOT / "0024-h-group-supports-three-workflows-through-two-semantic-operations.md"
    )
    required = {
        "status: accepted",
        "one canonical HSM engine",
        "`evaluate_selected_action`",
        "`evaluate_profiled_catalogue`",
        "selected-action training",
        "Boundary Catalogue Inspection",
        "Selected Rollout Timing",
        "training package interface",
        "installed `hsm-profiler` process interface",
    }
    assert not (required - set(adr.splitlines()))


def test_adr_0024_supersession_and_amendment_graph_is_live() -> None:
    """Every affected ADR and the index point at the accepted current decision."""

    superseded = ("0013", "0015", "0016", "0017", "0023")
    amended = ("0018", "0019", "0020", "0021", "0022")
    for number in superseded:
        document = _read(next(ADR_ROOT.glob(f"{number}-*.md")))
        assert "status: superseded" in document
        assert 'superseded_by: "0024"' in document
        assert "ADR 0024" in document
    for number in amended:
        document = _read(next(ADR_ROOT.glob(f"{number}-*.md")))
        assert "status: accepted" in document
        assert "0024" in document.split("---", 2)[1]
        assert "ADR 0024" in document
        assert "Boundary Catalogue Inspection" in document
    index = _read(ADR_ROOT / "README.md")
    assert "0024-h-group-supports-three-workflows-through-two-semantic-operations.md" in index


def test_current_guidance_distinguishes_workflows_operations_and_results() -> None:
    """Current reference docs retain the three-workflow/two-operation boundaries."""

    current = "\n".join(
        _read(path)
        for path in (
            ROOT / "CONTEXT.md",
            REFERENCE_ROOT / "h-group-runtime-contract.md",
            REFERENCE_ROOT / "h-group-architecture.md",
            REFERENCE_ROOT / "hsm-profiler-cli.md",
            REFERENCE_ROOT / "hsm-profiler-selected-rollout-timing.md",
            REFERENCE_ROOT / "hsm-profiler-preset-game-corpus.md",
        )
    )
    for term in (
        "Boundary Catalogue Inspection",
        "Selected Rollout Timing",
        "Preset Game Corpus",
        "Timed Turn",
        "HSM Result",
        "HSM Profiler Run",
        "HSM Profile Telemetry",
    ):
        assert term in current
    assert "Selected Rollout Timing Run" not in current
    assert "exactly two supported runtime pathways" not in current
    assert "two pathways are" not in current


def test_rich_contracts_are_boundary_catalogue_inspection_only() -> None:
    """Catalogue, beliefs, explanations, search, and rich reports stay inspection-only."""

    contract = _read(REFERENCE_ROOT / "h-group-runtime-contract.md")
    section = contract.split("## Boundary Catalogue Inspection", 1)[1].split("\n## ", 1)[0]
    for term in ("catalogue", "HSM Card Beliefs", "explanations", "search", "rich report"):
        assert term in section
    timing = contract.split("## Selected Rollout Timing", 1)[1].split("\n## ", 1)[0]
    assert "no catalogue, HSM Card Beliefs, explanations, or search detail" in timing


def test_existing_external_seam_contract_artifacts_are_unchanged() -> None:
    """The semantic anchor and performance contract retain their accepted bytes."""

    expected = {
        "h-group-semantic-anchor-corpus.json": (
            "fe72bb599ed8aa40de52cc4acb85224177b3204d76abdd509c8b9d133a59f6ed"
        ),
        "h-group-performance-contract.json": (
            "46d4dafff7ddbdbd4c145a536b1e4d65b23198fed7a729f603e02ab466d2fd26"
        ),
    }
    for name, digest in expected.items():
        assert hashlib.sha256((REFERENCE_ROOT / name).read_bytes()).hexdigest() == digest


def test_readme_links_current_h_group_operational_authority() -> None:
    """The repository wayfinder links architecture, runtime, CLI, timing, and corpus."""

    readme = _read(ROOT / "README.md")
    for target in (
        "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md",
        "docs/reference/h-group-architecture.md",
        "docs/reference/h-group-runtime-contract.md",
        "docs/reference/hsm-profiler-cli.md",
        "docs/reference/hsm-profiler-selected-rollout-timing.md",
        "docs/reference/hsm-profiler-preset-game-corpus.md",
    ):
        assert target in readme


def test_cli_reference_uses_the_installed_workload_union_options() -> None:
    """Operational examples use the selectors exposed by the installed process."""

    reference = _read(REFERENCE_ROOT / "hsm-profiler-cli.md")
    for option in ("--time-rollout", "--inspect-boundary", "--num-games", "--disable-hsm"):
        assert option in reference
    assert "--workload" not in reference


def test_current_architecture_record_matches_its_issue_neutral_generator() -> None:
    """The concise current record is reproducible from live ownership surfaces."""

    completed = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/generate_h_group_architecture.py",
            "--check",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_issue_numbered_architecture_authorities_are_replaced() -> None:
    """Current architecture evidence and its executable owners are issue-neutral."""

    obsolete = (
        "docs/reference/h-group-issue-237-architecture-evidence.md",
        "docs/reference/h-group-issue-239-final-architecture-record.md",
        "scripts/generate_h_group_issue_237_architecture_report.py",
        "scripts/generate_h_group_issue_239_architecture_record.py",
        "tests/test_h_group_issue_239_acceptance.py",
    )
    assert not [path for path in obsolete if (ROOT / path).exists()]
