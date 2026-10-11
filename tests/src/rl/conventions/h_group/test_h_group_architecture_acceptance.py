"""Acceptance checks for the bounded forward H-Group architecture."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[5]
ADR_ROOT = ROOT / "docs" / "adr"
CURRENT_GUIDANCE = (
    "docs/adr/0025-forward-hsm-replaces-replay-and-solve-runtime.md",
    "docs/adr/0027-hsm-retains-bounded-observer-variants.md",
    "docs/adr/0029-hsm-keeps-convention-support-internal.md",
    "docs/research/hsm-performance-contract.md",
)


def _frontmatter(path: Path) -> dict[str, object]:
    """Load one ADR frontmatter document.

    Args:
        path: Architecture decision document containing YAML frontmatter.

    Returns:
        Parsed frontmatter fields from the existing document.
    """

    # Read only the delimited metadata, leaving the decision prose separate.
    _, document, _ = path.read_text(encoding="utf-8").split("---", 2)
    return yaml.safe_load(document)


def test_forward_hsm_adr_supersedes_replay_and_solve_authority() -> None:
    """ADR 0025 is indexed as current and ADR 0024 as superseded."""

    # Compare both decision records with their entries in the published index.
    previous = _frontmatter(
        ADR_ROOT
        / "0024-h-group-supports-three-workflows-through-two-semantic-operations.md"
    )
    current = _frontmatter(
        ADR_ROOT / "0025-forward-hsm-replaces-replay-and-solve-runtime.md"
    )
    index = (ADR_ROOT / "README.md").read_text(encoding="utf-8")

    assert previous["status"] == "superseded"
    assert previous["superseded_by"] == "0025"
    assert current["status"] == "accepted"
    assert current["supersedes"] == ["0024"]
    assert "| [0024]" in index and "| Superseded by 0025 |" in index
    assert "| [0025]" in index and "| Accepted |" in index


def test_repository_readme_links_current_h_group_authorities() -> None:
    """The repository wayfinder reaches maintained decisions and measurement scope."""

    # Resolve real maintained targets instead of requiring removed reference files.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in CURRENT_GUIDANCE:
        assert target in readme
        assert (ROOT / target).is_file()
