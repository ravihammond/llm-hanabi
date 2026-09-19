"""Acceptance checks for the bounded forward H-Group architecture."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
ADR_ROOT = ROOT / "docs" / "adr"
REFERENCE_ROOT = ROOT / "docs" / "reference"
CURRENT_REFERENCES = (
    REFERENCE_ROOT / "h-group-architecture.md",
    REFERENCE_ROOT / "h-group-runtime-contract.md",
    REFERENCE_ROOT / "hsm-profiler-cli.md",
    REFERENCE_ROOT / "hsm-profiler-selected-rollout-timing.md",
    REFERENCE_ROOT / "hsm-profiler-preset-game-corpus.md",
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


def test_current_guidance_publishes_forward_runtime_contract() -> None:
    """Reader guidance states every required forward-HSM invariant."""

    # Normalize whitespace across the existing guidance before checking each invariant.
    guidance = "\n".join(
        (
            (ROOT / "CONTEXT.md").read_text(encoding="utf-8"),
            *(path.read_text(encoding="utf-8") for path in CURRENT_REFERENCES),
        )
    )
    guidance = " ".join(guidance.split())
    for statement in (
        "No replay history or search exists",
        "same forward classifier",
        "Candidate inspection returns masks only",
        "`False/False`",
        "implicit unclassified",
        "MCVP is absent",
        "Capacity overflow is explicit",
        "compile separately",
        "Runtime HSM code has no",
    ):
        assert statement in guidance


def test_repository_readme_links_current_h_group_authorities() -> None:
    """The repository wayfinder links ADR 0025 and every current reference."""

    # Keep the repository entry point linked to each current authority document.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in (
        "docs/adr/0025-forward-hsm-replaces-replay-and-solve-runtime.md",
        "docs/reference/h-group-architecture.md",
        "docs/reference/h-group-runtime-contract.md",
        "docs/reference/hsm-profiler-cli.md",
        "docs/reference/hsm-profiler-selected-rollout-timing.md",
        "docs/reference/hsm-profiler-preset-game-corpus.md",
    ):
        assert target in readme
