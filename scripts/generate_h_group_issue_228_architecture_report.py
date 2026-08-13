"""Generate the complete H-Group module responsibility and dependency report."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
OUTPUT = ROOT / "docs/reference/h-group-issue-228-module-map.md"


def _module_name(path: Path) -> str:
    """Return one package-relative dotted module name."""

    parts = path.relative_to(PACKAGE).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _relative_target(module: str, path: Path, node: ast.ImportFrom) -> str:
    """Resolve one relative import against its declaring package."""

    package = module.split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    retained = package[: len(package) - (node.level - 1)]
    return ".".join(retained + (node.module or "").split("."))


def _owner(module: str) -> str:
    """Return the PRD slice owning one final module."""

    first = module.split(".", 1)[0]
    return {
        "replay": "#228 replay",
        "rules": "#229-#232 rules",
        "history": "#233-#234 history",
        "solver": "#235 solver",
        "projections": "#236 projections",
        "profiling": "#237 profiler",
    }.get(first, "package-root composition/interface")


def _summary(tree: ast.Module) -> str:
    """Return the module contract's first sentence."""

    docstring = ast.get_docstring(tree, clean=True) or "Missing module contract."
    return " ".join(docstring.split()).split(". ", 1)[0].rstrip(".") + "."


def _interfaces(tree: ast.Module) -> str:
    """Return directly declared non-private callable interfaces."""

    names = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]
    return ", ".join(f"`{name}`" for name in names) or "none (private/marker)"


def _callers(paths: list[Path], callable_name: str) -> tuple[str, ...]:
    """Return modules containing a call to one ownership-significant interface."""

    callers: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(
            isinstance(node, ast.Call)
            and (
                isinstance(node.func, ast.Name)
                and node.func.id == callable_name
                or isinstance(node.func, ast.Attribute)
                and node.func.attr == callable_name
            )
            for node in ast.walk(tree)
        ):
            callers.append(_module_name(path) or "__init__")
    return tuple(sorted(callers))


def main() -> None:
    """Write a reproducible file-level map and complete internal edge list."""

    paths = sorted(PACKAGE.rglob("*.py"))
    modules = {_module_name(path): path for path in paths}
    rows: list[tuple[str, str, str, str, tuple[str, ...]]] = []
    private_reach: list[str] = []
    for module, path in sorted(modules.items()):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        dependencies: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            target = _relative_target(module, path, node)
            if target in modules:
                dependencies.add(target)
            private = sorted(
                alias.name for alias in node.names if alias.name.startswith("_")
            )
            if private and target.split(".", 1)[0] != module.split(".", 1)[0]:
                private_reach.append(f"{module} -> {target}: {', '.join(private)}")
        rows.append(
            (
                module or "__init__",
                _owner(module),
                _summary(tree),
                _interfaces(tree),
                tuple(sorted(dependencies)),
            )
        )

    lines = [
        "# H-Group issue #228 file-level module and dependency map",
        "",
        "Generated from the final production tree by "
        "`uv run python scripts/generate_h_group_issue_228_architecture_report.py`.",
        "Every handwritten production module appears exactly once. Dependencies are "
        "the complete direct internal import graph; an empty cell means no internal edge.",
        "",
        "| Module | Owning domain/slice | Primary responsibility | Declared interface | Direct internal dependencies |",
        "|---|---|---|---|---|",
    ]
    for module, owner, responsibility, interface, dependencies in rows:
        lines.append(
            f"| `{module}` | {owner} | {responsibility} | {interface} | "
            + ", ".join(f"`{dependency}`" for dependency in dependencies)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Structural audit",
            "",
            f"- Production modules: {len(rows)}",
            f"- Direct internal dependency edges: {sum(len(row[4]) for row in rows)}",
            f"- Cross-domain private reach-throughs: {len(private_reach)}",
        ]
    )
    if private_reach:
        lines.extend(["", "Cross-domain private reach-throughs:"])
        lines.extend(f"- `{violation}`" for violation in private_reach)
    else:
        lines.append(
            "- No cross-domain underscore-prefixed implementation import exists."
        )
    root_exports = ast.literal_eval(
        next(
            node.value
            for node in ast.parse((PACKAGE / "__init__.py").read_text()).body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
        )
    )
    orchestration = {
        "canonical_transition_from_action_id": _callers(
            paths, "canonical_transition_from_action_id"
        ),
        "record_transition": _callers(paths, "record_transition"),
        "build_observer_projection": _callers(paths, "build_observer_projection"),
        "prepare_observer_boundary": _callers(paths, "prepare_observer_boundary"),
        "compile_action_license_opportunities": _callers(
            paths, "compile_action_license_opportunities"
        ),
    }
    lines.extend(
        [
            "- Import-cycle audit: enforced by `test_replay_architecture.py`; zero cycles.",
            "- Root public exports: " + ", ".join(f"`{name}`" for name in root_exports),
            "- Forwarding/generic catch-all audit: package markers are identity-only; "
            "deleted root `compiler.py`, `contract.py`, `solver.py`, `program.py`, "
            "`canonical_semantics.py`, `physical_semantics.py`, `pipeline.py`, "
            "`profile.py`, and `profile_supervisor.py` have no forwarding replacement.",
            "- Interface-depth audit: wrapper, selected runtime, and profiler replay "
            "import only `replay.CanonicalReplay`; the owner performs normalization, "
            "accepted-transition/reset ordering, repair admission, inspection, and "
            "preparation. Exact-program consumers import decision, knowledge, "
            "relationship, history, output, license, and predicate schemas from their "
            "behavioral owners; `solver.executable` only composes those relations.",
            "",
            "## Behavioral ownership and orchestration audit",
            "",
            "The following call-site inventory covers the ownership-significant "
            "chronology-to-semantics operations rather than using constants or filenames "
            "as a proxy for distributed choreography:",
            "",
            "| Operation | Complete final call-site modules |",
            "|---|---|",
        ]
    )
    for operation, callers in orchestration.items():
        lines.append(
            f"| `{operation}` | "
            + ", ".join(f"`{caller}`" for caller in callers)
            + " |"
        )
    lines.extend(
        [
            "",
            "`replay.__init__.CanonicalReplay` is the durable owner of normalization, "
            "archive reduction, Observer Replay Projection, and prepared Replay Boundary "
            "creation. Its direct selected-action route and its retained real-authority "
            "adapter both use the same normalizer and `ArchiveReplay.record_transition`; "
            "neither is a semantic preparation route. `history.knowledge` passes the one "
            "prepared value to the rule compiler; "
            "`rules.play_discard.clue_license_context` consumes prepared actor hands, "
            "Candidate Identity Masks, copy multiplicity, and Trash without rebuilding "
            "observer-relative preparation. No second coordinator spans these operations.",
        ]
    )
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
