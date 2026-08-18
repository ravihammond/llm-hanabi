"""Verify and regenerate the current H-Group architecture documentation.

These acceptance tests keep the issue-neutral generated architecture record and
its hand-maintained domain guidance aligned with ADR 0024.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ADR_ROOT = ROOT / "docs/adr"
REFERENCE_ROOT = ROOT / "docs/reference"
GENERATOR_INPUTS = (
    "CONTEXT.md",
    "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md",
    "docs/reference/h-group-architecture.md",
    "docs/reference/h-group-runtime-contract.md",
    "docs/reference/hsm-profiler-cli.md",
    "docs/reference/hsm-profiler-preset-game-corpus.md",
    "docs/reference/hsm-profiler-selected-rollout-timing.md",
    "pyproject.toml",
    "scripts/generate_h_group_architecture.py",
    "src/obl/obl_train/conventions/h_group/__init__.py",
    "src/obl/obl_train/conventions/h_group/profiler/inspection.py",
    "src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py",
    "src/obl/obl_train/conventions/h_group/projections/profiler.py",
    "src/obl/obl_train/conventions/h_group/projections/selected.py",
    "src/obl/obl_train/conventions/h_group/wrapper.py",
)


def _read(path: Path) -> str:
    """Read one repository document as UTF-8 text."""

    return path.read_text(encoding="utf-8")


def _copy_generator_tree(destination: Path) -> None:
    """Copy the generator's public acceptance inputs into an isolated tree."""

    for relative_path in GENERATOR_INPUTS:
        source = ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def _run_generator(root: Path, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run the public architecture acceptance command in an isolated tree."""

    arguments = ["--check"] if check else []
    return subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(ROOT),
            "python",
            "scripts/generate_h_group_architecture.py",
            *arguments,
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )


def test_generator_rejects_divergent_current_adr_authority(tmp_path: Path) -> None:
    """The acceptance command fails clearly when ADR 0024 is not accepted."""

    _copy_generator_tree(tmp_path)
    adr = tmp_path / GENERATOR_INPUTS[1]
    adr.write_text(_read(adr).replace("status: accepted", "status: superseded"))

    completed = _run_generator(tmp_path)

    assert completed.returncode != 0
    assert "ADR 0024 must be the accepted current authority" in completed.stderr


def test_generator_rejects_divergent_runtime_workflow_topology(tmp_path: Path) -> None:
    """The acceptance command fails when a workflow leaves its operation."""

    _copy_generator_tree(tmp_path)
    relative_path = "src/obl/obl_train/conventions/h_group/wrapper.py"
    wrapper = tmp_path / relative_path
    wrapper.write_text(
        _read(wrapper).replace(
            "classification = evaluate_selected_action(",
            "classification = missing_selected_action(",
        )
    )

    completed = _run_generator(tmp_path)

    assert completed.returncode != 0
    assert f"evaluate_selected_action is not called by {relative_path}" in completed.stderr


def test_generator_rejects_divergent_installed_process_interface(tmp_path: Path) -> None:
    """The acceptance command fails when the installed profiler owner moves."""

    _copy_generator_tree(tmp_path)
    project = tmp_path / "pyproject.toml"
    project.write_text(
        _read(project).replace(
            "obl.obl_train.conventions.h_group.profiler.command:main",
            "obl.obl_train.conventions.h_group.profiler.missing:main",
        )
    )

    completed = _run_generator(tmp_path)

    assert completed.returncode != 0
    assert "installed hsm-profiler interface diverges from ADR 0024" in completed.stderr


def test_generator_rejects_divergent_required_reader_documentation(
    tmp_path: Path,
) -> None:
    """The acceptance command fails when reader guidance loses ownership."""

    _copy_generator_tree(tmp_path)
    relative_path = "docs/reference/h-group-runtime-contract.md"
    contract = tmp_path / relative_path
    contract.write_text(
        _read(contract).replace(
            "It owns no catalogue, HSM Card Beliefs, explanations, or search detail.",
            "It owns timing output.",
        )
    )

    completed = _run_generator(tmp_path)

    assert completed.returncode != 0
    assert f"required reader documentation diverges: {relative_path}" in completed.stderr


def test_generator_rejects_prohibited_current_architecture_claims(
    tmp_path: Path,
) -> None:
    """The acceptance command rejects every superseded architecture claim."""

    prohibited = (
        "The sole canonical profiler report owns every result.",
        "The profiler uses a one-report flow.",
        "There are exactly two runtime paths.",
        "Issue #999 is the current architecture marker.",
        "See [current authority](h-group-issue-999-architecture.md).",
        "The current command owner is obl.obl_train.conventions.h_group.profile:main.",
        "The system has two workflow entry points.",
    )
    for index, claim in enumerate(prohibited):
        isolated_root = tmp_path / str(index)
        _copy_generator_tree(isolated_root)
        report = isolated_root / "docs/reference/h-group-architecture.md"
        report.write_text(f"{_read(report)}\n{claim}\n")

        completed = _run_generator(isolated_root)

        assert completed.returncode != 0
        assert "prohibited current architecture claim" in completed.stderr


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


def test_retained_migration_audits_defer_to_current_architecture() -> None:
    """Retained predecessor evidence cannot present itself as current authority."""

    retained_audits = (
        "h-group-issue-210-public-api-audit.md",
        "h-group-issue-214-workflow-scenario-audit.md",
        "h-group-issue-226-final-acceptance-audit.md",
    )
    for name in retained_audits:
        audit = _read(REFERENCE_ROOT / name)
        normalized = " ".join(audit.split())
        assert "ADR 0024" in normalized
        assert "not current architecture authority" in normalized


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
        "retained startup/import, requested-game preparation, JAX lowering, JAX compilation, and execution rows",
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


def test_corpus_reference_separates_trusted_runtime_from_authoring_assurance() -> None:
    """Require direct installed loading and separate offline authoring assurance."""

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
        "The installed path does not compute a SHA-256 digest",
        "invoke strict schema or provenance validation",
        "semantically replay any game before preparation",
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


def test_architecture_generation_is_reproducible(tmp_path: Path) -> None:
    """Regeneration produces identical bytes after arbitrary report drift."""

    _copy_generator_tree(tmp_path)
    first_run = _run_generator(tmp_path, check=False)
    report = tmp_path / "docs/reference/h-group-architecture.md"
    first_bytes = report.read_bytes()
    report.write_text("stale but syntactically valid architecture record\n")

    second_run = _run_generator(tmp_path, check=False)

    assert first_run.returncode == 0, first_run.stderr
    assert second_run.returncode == 0, second_run.stderr
    assert report.read_bytes() == first_bytes


def test_current_architecture_record_is_bounded_evidence() -> None:
    """The generated record proves public ownership without a source dump."""

    record = _read(REFERENCE_ROOT / "h-group-architecture.md")
    assert len(record.splitlines()) <= 100
    assert len(re.findall(r"`src/[^`]+`", record)) == 2
    assert "module inventory" not in record.lower()
    assert not re.search(r"h-group-issue-\d+", record)


def test_current_architecture_paths_are_issue_neutral() -> None:
    """Current architecture evidence, generators, and gates use neutral paths."""

    patterns = (
        re.compile(r"issue[-_]\d+.*architecture", re.IGNORECASE),
        re.compile(r"architecture.*issue[-_]\d+", re.IGNORECASE),
        re.compile(r"test_h_group_issue_\d+_acceptance", re.IGNORECASE),
    )
    roots = (REFERENCE_ROOT, ROOT / "scripts", ROOT / "tests")
    paths = (path for root in roots for path in root.rglob("*"))
    assert not [
        path.relative_to(ROOT).as_posix()
        for path in paths
        if path.is_file() and any(pattern.search(path.name) for pattern in patterns)
    ]
