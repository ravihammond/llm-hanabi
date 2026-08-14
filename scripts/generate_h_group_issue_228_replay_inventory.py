"""Generate the final issue #228 replay/preparation inventory."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
OUTPUT = ROOT / "docs/reference/h-group-issue-228-replay-preparation-inventory.md"
BASE = "c1bb4772f9657738bb0c91b5732467bfe7e7b753"
FORBIDDEN_TRANSITIONAL_DIRS = (
    "history",
    "profiling",
    "projections",
    "rules",
    "solver",
)


def _git(*args: str) -> str:
    """Return Git output relative to the repository."""

    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _exports(path: Path) -> tuple[str, ...]:
    """Read one literal public export contract."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise RuntimeError(f"{path} does not declare literal __all__")


def main() -> None:
    """Validate final scope and write deterministic ownership evidence."""

    tree = [
        path.relative_to(PACKAGE).as_posix()
        for path in sorted(PACKAGE.rglob("*.py"))
    ]
    changed = [
        path
        for path in _git(
            "diff",
            "--name-only",
            BASE,
            "--",
            str(PACKAGE.relative_to(ROOT)),
        ).splitlines()
        if path.endswith(".py")
    ]
    surviving_transitional = [
        directory
        for directory in FORBIDDEN_TRANSITIONAL_DIRS
        if (PACKAGE / directory).is_dir()
    ]
    if surviving_transitional:
        raise RuntimeError(
            "out-of-scope transitional domains survive: "
            f"{surviving_transitional}"
        )
    package_exports = _exports(PACKAGE / "__init__.py")
    replay_exports = _exports(PACKAGE / "replay/__init__.py")
    if package_exports != ("FollowViolation", "HGroupRuntime"):
        raise RuntimeError("package exports exceed the retained public contract")
    if "CanonicalReplay" not in replay_exports:
        raise RuntimeError("replay does not expose its durable owner")

    lines = [
        "# H-Group issue #228 final replay and preparation inventory",
        "",
        f"Generated from immutable branch point {BASE}. The architecture, line, "
        "and zero-residue generators are executable hard gates; this document "
        "summarizes their final factual inventories without substituting report "
        "shape for behavioral tests.",
        "",
        "## Final production tree",
        "",
        "    h_group/",
        *[f"      {path}" for path in tree],
        "",
        "## Exact affected production scope",
        "",
        *[f"- {path}" for path in changed],
        "",
        "Every history, profiling, projections, rules, and solver package created "
        "by the abandoned broad rewrite is absent. Byte-for-byte retained "
        "pre-refactor algorithms remain in their branch-point modules for tickets "
        "#229 through #237. The architecture map records source and disposition "
        "for every final module.",
        "",
        "## Cohesive replay ownership",
        "",
        "| Behavior | Sole durable owner / consumer seam |",
        "|---|---|",
        "| Authority reset normalization | CanonicalReplay.initialize_from_authority via the real JAXMARLHSMAdapter |",
        "| Accepted action normalization and archive reduction | CanonicalReplay.advance |",
        "| Archive Generation, Stable Card Registry, chronology, and terminal boundary | CanonicalReplay over replay.archive |",
        "| Observer privacy projection | CanonicalReplay.prepare over replay.projection |",
        "| Boundary-zero, current, and historical actor preparation | replay.preparation.PreparedReplayBoundary |",
        "| Grounded Repair admission and Grounded Fact application | CanonicalReplay.admit_grounded_repair and prepare |",
        "| Selected authority-legal action | runtime.evaluate_h_group_selected_action |",
        "| Installed profiler authority-legal catalogue | runtime.evaluate_h_group_profiled_catalogue |",
        "",
        "The selected and profiler runtime functions each call the same canonical "
        "prepare owner exactly once. The real JAXMARL adapter remains private to "
        "CanonicalReplay, which exposes its initialization, advancement, generation "
        "identity, and legal-action projection behavior to the profiler. The "
        "architecture gate rejects every cross-owner private replay import without "
        "exceptions.",
        "",
        "## Final exports",
        "",
        "- H-Group package: " + ", ".join(package_exports),
        "- Replay contract: " + ", ".join(replay_exports),
        "",
        "## Evidence map",
        "",
        "- h-group-issue-228-module-map.md: final tree, responsibility/interface "
        "map, authoritative pre-refactor source and disposition, import-time "
        "module DAG, contracted PRD domain DAG, public exports, replay import "
        "boundary, adapter distinction, carrier and duplicate audits.",
        "- h-group-issue-228-physical-line-report.md: independent affected-file "
        "and callable physical counts with executable 1,000/300 limits and "
        "callable-specific reviews over 200 lines.",
        "- h-group-issue-228-zero-residue.md: every committed module, import, "
        "top-level definition, schema field, capacity/constant, adapter, and "
        "behavioral test; every replay-slice surface is disposed as canonical or "
        "deleted.",
        "",
        "## Behavioral validation commands",
        "",
        "- uv run python -c import-jax preflight (see issue verification record)",
        "- test_canonical_replay.py for replay identity, chronology, privacy, "
        "Grounded Facts/Repairs, terminal behavior, and lane isolation",
        "- selected short nodes in test_workflow_scenarios.py for Level-1 Play, "
        "Trash/chop, Early Game, focused saves, Good Touch, Save Principle, "
        "Prompt/Finesse connections, obligations, effectively-gotten behavior, "
        "Mistaken Action dependencies, and hidden-truth invariance",
        "- test_post_opening_chop_discard_follows_in_selected_action_training for "
        "the real selected-action semantic result, followed by "
        "test_post_opening_chop_discard_matches_installed_profiler for the real "
        "installed command and the matching selected authority-legal candidate's "
        "shared replay/preparation request (without repeating JAX lowering)",
        "- test_replay_architecture.py and test_h_group_issue_228_evidence.py for "
        "executable structural and deterministic-report evidence",
        "",
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
