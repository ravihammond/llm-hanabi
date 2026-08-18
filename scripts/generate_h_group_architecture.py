"""Generate the concise issue-neutral H-Group architecture record."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/reference/h-group-architecture.md"
ADR = ROOT / "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md"
OPERATION_OWNERS = (
    (
        "`evaluate_selected_action`",
        "src/obl/obl_train/conventions/h_group/projections/selected.py",
        "selected-action training; Selected Rollout Timing",
    ),
    (
        "`evaluate_profiled_catalogue`",
        "src/obl/obl_train/conventions/h_group/projections/profiler.py",
        "Boundary Catalogue Inspection",
    ),
)
WORKFLOWS = (
    (
        "selected-action training",
        "`evaluate_selected_action`",
        "training package interface",
        "`FollowViolation` only",
    ),
    (
        "Boundary Catalogue Inspection",
        "`evaluate_profiled_catalogue`",
        "installed `hsm-profiler` process interface",
        "legal-action catalogue and rich inspection report",
    ),
    (
        "Selected Rollout Timing",
        "`evaluate_selected_action`",
        "installed `hsm-profiler` process interface",
        "Timed Turns and terminal timing result",
    ),
)
WORKFLOW_CALLS = (
    (
        "evaluate_selected_action",
        "src/obl/obl_train/conventions/h_group/wrapper.py",
    ),
    (
        "evaluate_selected_action",
        "src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py",
    ),
    (
        "evaluate_profiled_catalogue",
        "src/obl/obl_train/conventions/h_group/profiler/inspection.py",
    ),
)
READER_REQUIREMENTS = {
    "CONTEXT.md": (
        "There is no generic public HSM Result object or diagnostic result shared across workflows.",
        "It owns no policy or model inference and no boundary catalogue, beliefs, or explanations.",
    ),
    "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md": (
        "one canonical HSM engine two semantic operations three workflows two external interfaces",
        "There is no generic evaluator, shared rich HSM Result, workflow discriminator inside the engine, or third semantic operation.",
    ),
    "docs/reference/h-group-runtime-contract.md": (
        "The workflows are selected-action training, Boundary Catalogue Inspection, and Selected Rollout Timing.",
        "The external interfaces are the training package and the installed `hsm-profiler` process.",
        "It owns no catalogue, HSM Card Beliefs, explanations, or search detail.",
    ),
    "docs/reference/hsm-profiler-cli.md": (
        "owns two workloads with separate contracts",
        "Boundary Catalogue Inspection retains its established rich catalogue result.",
        "Selected Rollout Timing has a separate versioned success/failure result.",
    ),
    "docs/reference/hsm-profiler-selected-rollout-timing.md": (
        "`evaluate_selected_action` operation used by selected-action training",
        "It is one wall-clock makespan for all active lanes at one compiled loop position",
    ),
    "docs/reference/hsm-profiler-preset-game-corpus.md": (
        "Preset Game Corpus v1 is trusted package-owned input to Selected Rollout Timing",
        "The installed path does not compute a SHA-256 digest",
    ),
}
PROHIBITED_CURRENT_CLAIMS = (
    r"\bsole canonical profiler report\b",
    r"\bone-report flow\b",
    r"\bexactly two (?:supported )?runtime (?:paths|pathways)\b",
    r"\bissue\s+#?\d+\b.{0,80}\bcurrent architecture\b",
    r"\bcurrent architecture\b.{0,80}\bissue\s+#?\d+\b",
    r"h-group-issue-\d+",
    r"obl\.obl_train\.conventions\.h_group\.profile:main",
    r"\btwo workflow entry points\b",
    r"\btwo pathways are\b",
)


def _validate_adr_authority() -> None:
    """Require ADR 0024 to remain the accepted current authority."""

    front_matter = ADR.read_text(encoding="utf-8").split("---", 2)[1]
    if "status: accepted" not in front_matter:
        raise RuntimeError("ADR 0024 must be the accepted current authority")


def _defined_functions(path: Path) -> set[str]:
    """Return top-level functions defined by one Python module."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _called_functions(path: Path) -> set[str]:
    """Return directly named functions called anywhere in one Python module."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def _validate_operation_owners() -> None:
    """Require each documented semantic operation at its canonical owner."""

    for display_name, relative_path, _ in OPERATION_OWNERS:
        function_name = display_name.strip("`")
        if function_name not in _defined_functions(ROOT / relative_path):
            raise RuntimeError(f"{function_name} is absent from {relative_path}")
    for function_name, relative_path in WORKFLOW_CALLS:
        if function_name not in _called_functions(ROOT / relative_path):
            raise RuntimeError(f"{function_name} is not called by {relative_path}")


def _validate_package_interface() -> None:
    """Require the narrow training package exports documented by ADR 0024."""

    package = ROOT / "src/obl/obl_train/conventions/h_group/__init__.py"
    tree = ast.parse(package.read_text(encoding="utf-8"))
    exports: list[str] | None = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
            exports = ast.literal_eval(node.value)
    if exports != ["FollowViolation", "HGroupRuntime"]:
        raise RuntimeError("H-Group package exports diverge from ADR 0024")


def _validate_process_interface() -> None:
    """Require the installed profiler process to retain its current owner."""

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entry_point = project["project"]["scripts"].get("hsm-profiler")
    expected = "obl.obl_train.conventions.h_group.profiler.command:main"
    if entry_point != expected:
        raise RuntimeError("installed hsm-profiler interface diverges from ADR 0024")


def _validate_reader_documentation() -> None:
    """Require current reader documents to retain ADR/runtime relationships."""

    for relative_path, requirements in READER_REQUIREMENTS.items():
        content = " ".join((ROOT / relative_path).read_text(encoding="utf-8").split())
        missing = [requirement for requirement in requirements if requirement not in content]
        if missing:
            raise RuntimeError(
                f"required reader documentation diverges: {relative_path}; "
                f"missing {missing[0]!r}"
            )


def _validate_current_claims() -> None:
    """Reject known superseded claims in every current authority document."""

    relative_paths = (*READER_REQUIREMENTS, REPORT.relative_to(ROOT).as_posix())
    for relative_path in relative_paths:
        content = " ".join((ROOT / relative_path).read_text(encoding="utf-8").split())
        for pattern in PROHIBITED_CURRENT_CLAIMS:
            if re.search(pattern, content, re.IGNORECASE):
                raise RuntimeError(
                    f"prohibited current architecture claim in {relative_path}: "
                    f"{pattern}"
                )


def render_architecture() -> str:
    """Render current architecture from validated live ownership surfaces."""

    _validate_adr_authority()
    _validate_operation_owners()
    _validate_package_interface()
    _validate_process_interface()
    _validate_reader_documentation()
    _validate_current_claims()
    lines = [
        "# H-Group architecture",
        "",
        "Generated by `scripts/generate_h_group_architecture.py` from current owners.",
        "",
        "ADR",
        "[0024](../adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md)",
        "is the current architectural authority. The implementation has one canonical",
        "HSM engine, two semantic operations, three workflows, and two external",
        "interfaces.",
        "",
        "## Semantic operation owners",
        "",
        "| Operation | Canonical owner | Workflow consumers |",
        "| --- | --- | --- |",
    ]
    lines.extend(f"| {name} | `{path}` | {consumers} |" for name, path, consumers in OPERATION_OWNERS)
    lines.extend(
        [
            "",
            "## Workflow and interface boundaries",
            "",
            "| Workflow | Semantic operation | External interface | Result ownership |",
            "| --- | --- | --- | --- |",
        ]
    )
    lines.extend("| " + " | ".join(row) + " |" for row in WORKFLOWS)
    lines.extend(
        [
            "",
            "The shared engine owns replay preparation, action-local compilation, exact",
            "physical solving, feasible-world enumeration, H-Group rules, hierarchy",
            "reduction, and archive reduction. `CanonicalReplay` is common archive",
            "machinery for all three workflows, not another semantic operation or interface.",
            "",
            "The training package exports only `HGroupRuntime` and `FollowViolation`.",
            "The installed command owns the profiler workload union, process lifecycle,",
            "workers, supervision, resource sampling, progress, cleanup, human output, and",
            "separate workload-specific structured schemas.",
            "",
            "Boundary Catalogue Inspection alone owns the complete authority-legal action",
            "catalogue, HSM Card Beliefs, explanations, search evidence, and rich report.",
            "Selected Rollout Timing shares training's narrow selected-action operation and",
            "owns only timing-specific progress, telemetry, validation, and result data.",
            "",
            "The [runtime contract](h-group-runtime-contract.md) defines semantic behavior.",
            "The [profiler CLI](hsm-profiler-cli.md), [Selected Rollout Timing",
            "contract](hsm-profiler-selected-rollout-timing.md), and [Preset Game Corpus",
            "contract](hsm-profiler-preset-game-corpus.md) define the process interface.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    """Write the architecture record or verify the committed copy."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    rendered = render_architecture()
    if arguments.check:
        if REPORT.read_text(encoding="utf-8") != rendered:
            print(f"out of date: {REPORT.relative_to(ROOT)}")
            return 1
        return 0
    REPORT.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
