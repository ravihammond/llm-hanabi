"""Verify and regenerate the current H-Group architecture documentation.

These acceptance tests keep the issue-neutral generated architecture record and
its hand-maintained domain guidance aligned with ADR 0024.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ADR_ROOT = ROOT / "docs/adr"
REFERENCE_ROOT = ROOT / "docs/reference"


def _read(path: Path) -> str:
    """Read one repository document as UTF-8 text."""

    return path.read_text(encoding="utf-8")


def test_adr_0024_owns_the_current_architecture_topology() -> None:
    """Verify that ADR 0024 names the engine, operations, workflows, and seams."""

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
    """Require every affected ADR and the index to point at the current decision."""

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
    """Verify that current guidance retains three workflows and two operations."""

    context = _read(ROOT / "CONTEXT.md")
    current = "\n".join(
        _read(path)
        for path in (
            REFERENCE_ROOT / "h-group-runtime-contract.md",
            REFERENCE_ROOT / "h-group-architecture.md",
            REFERENCE_ROOT / "hsm-profiler-cli.md",
            REFERENCE_ROOT / "hsm-profiler-selected-rollout-timing.md",
            REFERENCE_ROOT / "hsm-profiler-preset-game-corpus.md",
        )
    )
    current = f"{context}\n{current}"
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
    assert not re.search(r"\bsupported(?: H-Group)? pathways?\b", context, re.IGNORECASE)


def test_cli_union_research_distinguishes_workflows_from_interfaces() -> None:
    """Require the CLI research to apply ADR 0024's distinct boundaries."""

    research = _read(
        REFERENCE_ROOT / "hsm-profiler-cli-union-ticket-244-research.md"
    )
    normalized = " ".join(research.split())
    assert (
        "The three workflows are selected-action training, Boundary Catalogue "
        "Inspection, and Selected Rollout Timing."
    ) in normalized
    assert (
        "Selected-action training alone uses the training package interface; "
        "Boundary Catalogue Inspection and Selected Rollout Timing share the "
        "installed `hsm-profiler` process interface"
    ) in normalized
    assert "rich profiler and selected-action training pathways" not in research


def test_live_debug_history_distinguishes_interfaces_from_workflows() -> None:
    """Require migration evidence to identify its two retained interfaces."""

    evidence = _read(
        REFERENCE_ROOT / "h-group-issue-213-live-debug-contraction.md"
    )
    normalized = " ".join(evidence.split())
    assert (
        "ADR 0024 now governs three workflows through those two external "
        "interfaces."
    ) in normalized
    assert "two retained pathways" not in evidence


def test_rich_contracts_are_boundary_catalogue_inspection_only() -> None:
    """Require catalogue, belief, explanation, and search details only in inspection."""

    contract = _read(REFERENCE_ROOT / "h-group-runtime-contract.md")
    section = contract.split("## Boundary Catalogue Inspection", 1)[1].split("\n## ", 1)[0]
    for term in ("catalogue", "HSM Card Beliefs", "explanations", "search", "rich report"):
        assert term in section
    timing = contract.split("## Selected Rollout Timing", 1)[1].split("\n## ", 1)[0]
    assert "no catalogue, HSM Card Beliefs, explanations, or search detail" in timing


def test_existing_external_seam_contract_artifacts_are_unchanged() -> None:
    """Verify that the semantic anchor and performance contract retain their bytes."""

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
    """Require the repository wayfinder to link every current H-Group authority."""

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
    """Verify that CLI examples use selectors exposed by the installed process."""

    reference = _read(REFERENCE_ROOT / "hsm-profiler-cli.md")
    for option in ("--time-rollout", "--inspect-boundary", "--num-games", "--disable-hsm"):
        assert option in reference
    assert "--workload" not in reference


def test_cli_reference_publishes_compatibility_and_validation_contracts() -> None:
    """Require every supported CLI route and fail-closed usage rule."""

    reference = _read(REFERENCE_ROOT / "hsm-profiler-cli.md")
    normalized = " ".join(reference.split())
    for snippet in (
        "--seed` / `--run-seed",
        "--turn` / `--replay-boundary",
        "--preset-actions` / `--preset-action-ids",
        "only the prefix ending at the requested Replay Boundary is replayed",
        "`--num-games` must be an integer from 1 through 10",
        "Timing-only options are rejected with Boundary Catalogue Inspection",
        "Boundary-only options are rejected with Selected Rollout Timing",
        "Supplying both spellings of one logical alias is an error",
    ):
        assert snippet in normalized


def test_timing_reference_publishes_lifecycle_measurement_and_result_contracts() -> None:
    """Require lifecycle, progress, synchronization, schema, and atomicity guidance."""

    reference = _read(
        REFERENCE_ROOT / "hsm-profiler-selected-rollout-timing.md"
    )
    normalized = " ".join(reference.split())
    for snippet in (
        "one complete finite compiled invocation",
        "one concurrent Timed Turn",
        "outside the selected-action `vmap`",
        "`jax.block_until_ready`",
        "`jax.effects_barrier`",
        "retained startup, preparation, lowering, and compilation rows",
        "exact integer nanoseconds",
        "`schema_version: 1`",
        "`workload: selected_rollout_timing`",
        "`kind: success`",
        "`kind: failure`",
        "raw JAXMARL score",
        "physical fireworks score",
        "independent terminal-cause Booleans",
        "instrumented host-observed concurrent selected-action HSM makespan",
        "not per-game latency",
        "not pure-kernel latency",
        "no partial Timed Turns, aggregates, or game-completion array",
    ):
        assert snippet in normalized


def test_timing_reference_limits_hsm_off_to_an_instrumentation_floor() -> None:
    """Require the HSM-off interpretation and all prohibited claims."""

    reference = _read(
        REFERENCE_ROOT / "hsm-profiler-selected-rollout-timing.md"
    )
    normalized = " ".join(reference.split())
    for snippet in (
        "instrumentation floor",
        "no numerical threshold",
        "must not be subtracted",
        "does not prove correctness",
        "does not prove benchmark acceptance",
    ):
        assert snippet in normalized


def test_corpus_reference_publishes_schema_provenance_and_immutability() -> None:
    """Require the complete operator contract for Preset Game Corpus v1."""

    reference = _read(REFERENCE_ROOT / "hsm-profiler-preset-game-corpus.md")
    normalized = " ".join(reference.split())
    for snippet in (
        "`document_schema_version: 1`",
        "`corpus_schema_version: 1`",
        "`willflame_hgroup_level1_5p_v1`",
        "`direct env.reset(key_from_game_seed(game_seed))`",
        "offline five-player native self-play",
        "exactly one final Willflame END marker",
        "all ten games validate before publication",
        "atomic promotion",
        "SHA-256",
        "generation and dependency provenance",
        "published v1 bytes are immutable",
        "requires a new corpus version",
    ):
        assert snippet in normalized


def test_current_architecture_record_matches_its_issue_neutral_generator() -> None:
    """Verify that the current record is reproducible from live ownership surfaces."""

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
    """Require current architecture evidence and generators to be issue-neutral."""

    obsolete = (
        "docs/reference/h-group-issue-237-architecture-evidence.md",
        "docs/reference/h-group-issue-239-final-architecture-record.md",
        "scripts/generate_h_group_issue_237_architecture_report.py",
        "scripts/generate_h_group_issue_239_architecture_record.py",
        "tests/test_h_group_issue_239_acceptance.py",
    )
    assert not [path for path in obsolete if (ROOT / path).exists()]
