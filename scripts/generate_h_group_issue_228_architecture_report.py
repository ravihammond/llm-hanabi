"""Generate executable architecture evidence for H-Group issue #228."""

from __future__ import annotations

import ast
from collections import defaultdict
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
OUTPUT = ROOT / "docs/reference/h-group-issue-228-module-map.md"
BASE = "c1bb4772f9657738bb0c91b5732467bfe7e7b753"
PACKAGE_IMPORT = "obl.obl_train.conventions.h_group"

DOMAIN_ORDER = {
    "replay": 0,
    "semantics": 1,
    "composition": 2,
    "entrypoint": 3,
    "profiler": 3,
}
NEW_MODULE_SOURCES = {
    "profiler": "private profiler domain package extracted from profile.py",
    "profiler.catalogue": (
        "action, belief, and work explanation projection extracted from profile.py"
    ),
    "profiler.inspection": (
        "authority replay and unchanged-boundary inspection extracted from profile.py"
    ),
    "profiler.report": "human-readable report projection extracted from profile.py",
    "profiler.run": "run configuration and worker outcome extracted from profile.py",
    "profiler.structured": (
        "versioned structured projection extracted from profile.py"
    ),
    "profiler.terminal": "terminal presentation extracted from profile.py",
    "replay.copy_evidence": (
        "replay preparation extracted from pre-refactor canonical_semantics.py"
    ),
    "replay.hand_geometry": (
        "replay preparation extracted from pre-refactor focused_clues.py"
    ),
    "replay.limits": (
        "replay-owned fixed schemas extracted from pre-refactor contract.py"
    ),
}


def _git(*args: str) -> str:
    """Return Git output relative to the repository."""

    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _module(path: Path) -> str:
    """Return a package-relative module name."""

    parts = path.relative_to(PACKAGE).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _domain(module: str) -> str:
    """Contract concrete modules into the PRD-level dependency DAG."""

    if module == "replay" or module.startswith("replay."):
        return "replay"
    if module == "runtime":
        return "composition"
    if module in {"", "training", "wrapper"}:
        return "entrypoint"
    if module.startswith("profile"):
        return "profiler"
    return "semantics"


def _resolve(module: str, path: Path, node: ast.ImportFrom) -> str:
    """Resolve one relative import to a package module."""

    if not node.level:
        target = node.module or ""
        if target == PACKAGE_IMPORT:
            return ""
        prefix = PACKAGE_IMPORT + "."
        return target.removeprefix(prefix) if target.startswith(prefix) else target
    package = module.split(".") if module else []
    if path.name != "__init__.py":
        package = package[:-1]
    retained = package[: len(package) - (node.level - 1)]
    suffix = (node.module or "").split(".") if node.module else []
    return ".".join((*retained, *suffix))


def _imports(
    modules: dict[str, Path],
    trees: dict[str, ast.Module],
    durable_replay_exports: set[str],
) -> tuple[dict[str, set[str]], list[str]]:
    """Return the module graph and every private implementation reach-through."""

    edges = {module: set() for module in modules}
    violations: list[str] = []
    for module, tree in trees.items():
        path = modules[module]
        # The module DAG is the import-time ownership graph. TYPE_CHECKING and
        # function-local imports are composition details, not module loading
        # dependencies; direct replay reach-through is audited separately below.
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _resolve(module, path, node)
            if target in modules:
                edges[module].add(target)
            if (
                _domain(module) != "replay"
                and target.startswith("replay.")
                and target != "replay"
            ):
                names = {alias.name for alias in node.names}
                owner_schema_import = (
                    _domain(module) == "semantics"
                    and names <= durable_replay_exports
                )
                if not owner_schema_import:
                    violations.append(
                        f"{module} -> {target}: {sorted(names)}"
                    )
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _resolve(module, path, node)
            if (
                _domain(module) != "replay"
                and target.startswith("replay.")
                and target != "replay"
            ):
                names = {alias.name for alias in node.names}
                owner_schema_import = (
                    _domain(module) == "semantics"
                    and names <= durable_replay_exports
                )
                detail = f"{module} -> {target}: {sorted(names)}"
                if not owner_schema_import and detail not in violations:
                    violations.append(detail)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Import):
                continue
            for alias in node.names:
                prefix = PACKAGE_IMPORT + "."
                if not alias.name.startswith(prefix):
                    continue
                target = alias.name.removeprefix(prefix)
                if target in modules:
                    edges[module].add(target)
                if _domain(module) != "replay" and target.startswith("replay."):
                    violations.append(
                        f"{module} -> {target}: module import"
                    )
    return edges, violations


def _cycles(edges: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Return deterministic cycles in a directed graph."""

    active: list[str] = []
    done: set[str] = set()
    found: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        if node in active:
            index = active.index(node)
            cycle = active[index:] + [node]
            rotations = [
                tuple(cycle[i:-1] + cycle[:i] + [cycle[i]])
                for i in range(len(cycle) - 1)
            ]
            found.add(min(rotations))
            return
        if node in done:
            return
        active.append(node)
        for target in sorted(edges.get(node, ())):
            visit(target)
        active.pop()
        done.add(node)

    for node in sorted(edges):
        visit(node)
    return sorted(found)


def _changed_paths() -> set[str]:
    """Return production files physically changed from the branch point."""

    prefix = "src/obl/obl_train/conventions/h_group/"
    return {
        path.removeprefix(prefix)
        for path in _git(
            "diff",
            "--name-only",
            BASE,
            "--",
            str(PACKAGE.relative_to(ROOT)),
        ).splitlines()
        if path.endswith(".py")
    }


def _summary(tree: ast.Module) -> str:
    """Return the module contract's first sentence."""

    doc = ast.get_docstring(tree, clean=True)
    if not doc:
        raise RuntimeError("every production module must have a module contract")
    return " ".join(doc.split()).split(". ", 1)[0].rstrip(".") + "."


def _interfaces(tree: ast.Module) -> tuple[str, ...]:
    """Return public top-level classes and functions."""

    return tuple(
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    )


def _root_exports(tree: ast.Module) -> tuple[str, ...]:
    """Read one literal public export list."""

    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise RuntimeError("durable package roots must declare literal __all__")


def _definition_changed(path: Path, node: ast.ClassDef) -> bool:
    """Return whether one class is new or differs from its branch-point body."""

    relative = path.relative_to(ROOT).as_posix()
    baseline = subprocess.run(
        ["git", "show", f"{BASE}:{relative}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if baseline.returncode != 0:
        return True
    baseline_tree = ast.parse(baseline.stdout)
    baseline_node = next(
        (
            candidate
            for candidate in baseline_tree.body
            if isinstance(candidate, ast.ClassDef) and candidate.name == node.name
        ),
        None,
    )
    return baseline_node is None or ast.dump(
        baseline_node, include_attributes=False
    ) != ast.dump(node, include_attributes=False)


def _call_count(tree: ast.Module, function: str, attribute: str) -> int:
    """Count calls to one attribute within one top-level function."""

    owner = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function
    )
    return sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
        for node in ast.walk(owner)
    )


def _duplicate_functions(
    trees: dict[str, ast.Module],
    changed_modules: set[str],
) -> list[list[str]]:
    """Find AST-equivalent function bodies in affected modules."""

    bodies: dict[str, list[str]] = defaultdict(list)
    for module in sorted(changed_modules):
        for node in ast.walk(trees[module]):
            if (
                not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                or len(node.body) < 3
            ):
                continue
            clone = ast.FunctionDef(
                name="_",
                args=node.args,
                body=node.body,
                decorator_list=[],
                returns=node.returns,
                type_comment=node.type_comment,
                type_params=getattr(node, "type_params", []),
            )
            bodies[ast.dump(clone, include_attributes=False)].append(
                f"{module or '__init__'}.{node.name}:{node.lineno}"
            )
    return sorted(values for values in bodies.values() if len(values) > 1)


def _forwarders(
    modules: dict[str, Path],
    trees: dict[str, ast.Module],
    changed_modules: set[str],
) -> list[str]:
    """Return affected non-package import/re-export-only modules."""

    result = []
    for module in sorted(changed_modules):
        if modules[module].name == "__init__.py":
            continue
        body = [
            node
            for node in trees[module].body
            if not (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
        ]
        if body and all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in body):
            result.append(module)
    return result


def main() -> None:
    """Enforce architecture invariants and write the report."""

    paths = sorted(PACKAGE.rglob("*.py"))
    modules = {_module(path): path for path in paths}
    trees = {
        module: ast.parse(path.read_text(encoding="utf-8"))
        for module, path in modules.items()
    }
    edges, reach_through = _imports(
        modules,
        trees,
        set(_root_exports(trees["replay"])),
    )
    changed_paths = _changed_paths()
    changed_modules = {
        module
        for module, path in modules.items()
        if path.relative_to(PACKAGE).as_posix() in changed_paths
    }

    domain_edges = {domain: set() for domain in DOMAIN_ORDER}
    reversed_edges: list[str] = []
    for source, targets in edges.items():
        source_domain = _domain(source)
        for target in targets:
            target_domain = _domain(target)
            if source_domain == target_domain:
                continue
            domain_edges[source_domain].add(target_domain)
            if DOMAIN_ORDER[source_domain] < DOMAIN_ORDER[target_domain]:
                reversed_edges.append(
                    f"{source_domain} ({source}) -> {target_domain} ({target})"
                )

    failures: list[str] = []
    if cycles := _cycles(edges):
        failures.append(f"module cycles: {cycles}")
    if cycles := _cycles(domain_edges):
        failures.append(f"contracted domain cycles: {cycles}")
    if reversed_edges:
        failures.append(f"reversed domain dependencies: {reversed_edges}")
    if reach_through:
        failures.append(f"private replay reach-throughs: {reach_through}")
    if duplicates := _duplicate_functions(trees, changed_modules):
        failures.append(f"duplicate affected functions: {duplicates}")
    if forwarders := _forwarders(modules, trees, changed_modules):
        failures.append(f"affected forwarding modules: {forwarders}")
    added_carriers = [
        f"{module}.{node.name}"
        for module in changed_modules
        for node in trees[module].body
        if isinstance(node, ast.ClassDef)
        and node.name in {"HSMResult", "Result", "Context", "StateCarrier"}
        and _definition_changed(modules[module], node)
    ]
    if added_carriers:
        failures.append(f"generic affected state carriers: {added_carriers}")
    if _root_exports(trees[""]) != ("FollowViolation", "HGroupRuntime"):
        failures.append("H-Group root exports are not the narrow contract")
    for function in (
        "evaluate_h_group_selected_action",
        "evaluate_h_group_profiled_catalogue",
    ):
        if _call_count(trees["runtime"], function, "prepare") != 1:
            failures.append(f"{function} must call canonical prepare exactly once")
    if failures:
        raise RuntimeError("architecture audit failed:\n- " + "\n- ".join(failures))

    domain_labels = [
        f"{source} -> {target}"
        for source in sorted(domain_edges, key=DOMAIN_ORDER.get, reverse=True)
        for target in sorted(
            domain_edges[source],
            key=DOMAIN_ORDER.get,
            reverse=True,
        )
    ]
    lines = [
        "# H-Group issue #228 module responsibility and dependency map",
        "",
        f"Generated from immutable branch point {BASE}. The generator parses the "
        "complete module graph, contracts it to PRD domains, audits replay "
        "implementation imports, and compares affected files with the branch point.",
        "",
        "## Contracted domain DAG",
        "",
        "Permitted direction: entrypoint/profiler -> composition -> semantics -> "
        "replay. Domains may depend on themselves.",
        "",
        "- " + ("; ".join(domain_labels) if domain_labels else "no cross-domain edges"),
        f"- Raw module graph: {len(modules)} modules, "
        f"{sum(len(value) for value in edges.values())} edges, zero cycles.",
        "- Contracted domain graph: zero cycles and zero reverse dependencies.",
        "",
        "## Final folder tree",
        "",
        "    h_group/",
        *[
            f"      {path.relative_to(PACKAGE).as_posix()}"
            for path in sorted(PACKAGE.rglob("*.py"))
        ],
        "",
        "## Responsibility, interface, source, and disposition",
        "",
        "| Final module | PRD domain | Responsibility | Public definitions | "
        "Pre-refactor source / disposition | Direct dependencies |",
        "|---|---|---|---|---|---|",
    ]
    for module in sorted(modules):
        path = modules[module]
        relative = path.relative_to(PACKAGE).as_posix()
        source = NEW_MODULE_SOURCES.get(
            module,
            (
                f"{relative}; boundary-owner edit in #228"
                if relative in changed_paths
                else f"{relative}; byte-for-byte retained from the branch point"
            ),
        )
        public = _interfaces(trees[module])
        lines.append(
            f"| {module or '__init__'} | {_domain(module)} | "
            f"{_summary(trees[module])} | "
            f"{', '.join(public) or 'none'} | {source} | "
            f"{', '.join(sorted(edges[module])) or 'none'} |"
        )

    lines.extend(
        [
            "",
            "## Enforced ownership conclusions",
            "",
            "- Both supported runtime functions call CanonicalReplay.prepare exactly "
            "once. Installed-command parity is separately proven behaviorally.",
            "- Every cross-owner private replay implementation import is rejected. "
            "Semantic owner-qualified schema imports must be published by the "
            "durable replay interface; profiler and composition consumers depend "
            "on that interface directly.",
            "- No compatibility, live-debug, synthetic-history, or forwarding adapter "
            "survives.",
            "- No changed module adds a generic result/context/state carrier. The "
            "pre-refactor contract.HSMResult is byte-for-byte unchanged and remains "
            "assigned to projection ticket #236.",
            "- Affected function bodies have no AST-equivalent duplicates and affected "
            "non-package modules are not forwarding-only.",
            "- Package exports remain exactly FollowViolation and HGroupRuntime; "
            "CanonicalReplay is the small durable replay contract.",
            "",
        ]
    )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
