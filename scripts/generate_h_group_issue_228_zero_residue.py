"""Generate exhaustive ownership/use disposition evidence for issue #228."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/obl/obl_train/conventions/h_group")
TEST_PACKAGE = Path("tests/obl/obl_train/conventions/h_group")
OUTPUT = ROOT / "docs/reference/h-group-issue-228-zero-residue.md"
BASE = "c1bb4772f9657738bb0c91b5732467bfe7e7b753"
REVIEW_BASE = "74eb83d36d998c4bdb6649c576dee10a21dc597b"
REAL_ADAPTER = (
    "src/obl/obl_train/conventions/h_group/replay/normalization.py",
    "JAXMARLHSMAdapter",
)
CANONICAL_OWNERS = {
    "CanonicalReplay": (
        "src/obl/obl_train/conventions/h_group/replay/__init__.py",
        "class",
    ),
    "ArchiveReplay": (
        "src/obl/obl_train/conventions/h_group/replay/archive.py",
        "class",
    ),
    "build_observer_projection": (
        "src/obl/obl_train/conventions/h_group/replay/projection.py",
        "function",
    ),
    "prepare_observer_boundary": (
        "src/obl/obl_train/conventions/h_group/replay/preparation.py",
        "function",
    ),
    "canonical_transition_from_action_id": (
        "src/obl/obl_train/conventions/h_group/replay/normalization.py",
        "function",
    ),
    "boundary_zero_from_jaxmarl_state": (
        "src/obl/obl_train/conventions/h_group/replay/normalization.py",
        "function",
    ),
    "generation_id_from_game_seed_key": (
        "src/obl/obl_train/conventions/h_group/replay/state.py",
        "function",
    ),
    "JAXMARLHSMAdapter": (
        REAL_ADAPTER[0],
        "adapter",
    ),
}


@dataclass(frozen=True)
class Surface:
    """One top-level ownership-significant committed surface."""

    path: str
    kind: str
    name: str
    line: int
    first: str
    last: str
    existed_at_base: bool


def _git(*args: str) -> str:
    """Return Git output relative to the repository."""

    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _commits() -> list[str]:
    """Return the immutable branch point and issue commits in order."""

    commits = _git(
        "rev-list",
        "--reverse",
        f"{BASE}..HEAD",
        "--",
        str(PACKAGE),
        str(TEST_PACKAGE),
    ).splitlines()
    return [BASE, *commits]


def _snapshot(commit: str) -> dict[str, str]:
    """Return Python paths and blob IDs for one committed snapshot."""

    result: dict[str, str] = {}
    raw = subprocess.run(
        [
            "git",
            "ls-tree",
            "-r",
            "-z",
            commit,
            "--",
            str(PACKAGE),
            str(TEST_PACKAGE),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    for row in raw.split(b"\0"):
        if not row:
            continue
        metadata, raw_path = row.split(b"\t", 1)
        path = raw_path.decode()
        if path.endswith(".py"):
            result[path] = metadata.split()[2].decode()
    return result


def _blob(blob: str) -> str:
    """Read one committed UTF-8 source blob."""

    return _git("show", blob)


def _assignment_names(node: ast.Assign | ast.AnnAssign) -> tuple[str, ...]:
    """Return simple assignment target names."""

    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return tuple(
        target.id for target in targets if isinstance(target, ast.Name)
    )


def _replay_compatibility_exports(tree: ast.Module) -> dict[str, int]:
    """Return public names forwarded from replay by a non-owner module."""

    replay_bindings: set[str] = set()
    replay_modules: set[str] = set()
    exports: dict[str, int] = {}

    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports_replay_module = (
                module == "replay"
                or module.startswith("replay.")
                or ".h_group.replay" in module
            )
            for alias in node.names:
                binding = alias.asname or alias.name
                if imports_replay_module:
                    replay_bindings.add(binding)
                elif node.level and not module and alias.name == "replay":
                    replay_modules.add(binding)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if ".h_group.replay" in alias.name:
                    replay_modules.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = _assignment_names(node)
            value = node.value
            forwards_replay = (
                isinstance(value, ast.Name) and value.id in replay_bindings
            ) or (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id in replay_modules
            )
            if forwards_replay:
                replay_bindings.update(targets)

            if "__all__" not in targets or not isinstance(
                value, (ast.List, ast.Tuple)
            ):
                continue
            for element in value.elts:
                if (
                    isinstance(element, ast.Constant)
                    and isinstance(element.value, str)
                    and element.value in replay_bindings
                ):
                    exports[element.value] = node.lineno

    return exports


def _surfaces(path: str, source: str) -> set[tuple[str, str, int]]:
    """Extract modules, imports, top-level definitions/constants, and fields."""

    tree = ast.parse(source)
    result: set[tuple[str, str, int]] = {("module", path, 0)}
    is_test = path.startswith(TEST_PACKAGE.as_posix() + "/")
    replay_folder = PACKAGE.as_posix() + "/replay/"
    if not path.startswith(replay_folder):
        result.update(
            ("compatibility-re-export", name, line)
            for name, line in _replay_compatibility_exports(tree).items()
        )
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            if is_test and node.name.startswith("test_"):
                kind = "test"
            if node.name.endswith("Adapter"):
                kind = "adapter"
            result.add((kind, node.name, node.lineno))
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, ast.AnnAssign):
                        for name in _assignment_names(child):
                            result.add(
                                (
                                    "schema-field",
                                    f"{node.name}.{name}",
                                    child.lineno,
                                )
                            )
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for name in _assignment_names(node):
                kind = (
                    "capacity/constant"
                    if name.isupper() or "CAPACITY" in name
                    else "assignment"
                )
                result.add((kind, name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            for alias in node.names:
                result.add(
                    (
                        "import",
                        f"{prefix}:{alias.name}",
                        node.lineno,
                    )
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                result.add(("import", alias.name, node.lineno))
    return result


def _historical_inventory() -> list[Surface]:
    """Return each committed surface with first/last appearance."""

    commits = _commits()
    snapshots = [_snapshot(commit) for commit in commits]
    cache: dict[str, str] = {}
    seen: dict[tuple[str, str, str], tuple[int, int, int]] = {}
    for index, snapshot in enumerate(snapshots):
        for path, blob in snapshot.items():
            source = cache.setdefault(blob, _blob(blob))
            for kind, name, line in _surfaces(path, source):
                key = (path, kind, name)
                first, _, first_line = seen.get(key, (index, index, line))
                seen[key] = (first, index, first_line)
    return [
        Surface(
            path=path,
            kind=kind,
            name=name,
            line=line,
            first=commits[first][:12],
            last=commits[last][:12],
            existed_at_base=first == 0,
        )
        for (path, kind, name), (first, last, line) in seen.items()
    ]


def _working_surfaces() -> set[tuple[str, str, str]]:
    """Return exact final production and test surface identities."""

    result: set[tuple[str, str, str]] = set()
    for folder in (PACKAGE, TEST_PACKAGE):
        for path in sorted((ROOT / folder).rglob("*.py")):
            relative = path.relative_to(ROOT).as_posix()
            for kind, name, _ in _surfaces(
                relative,
                path.read_text(encoding="utf-8"),
            ):
                result.add((relative, kind, name))
    return result


def _changed_production_paths() -> set[str]:
    """Return final issue-affected production paths."""

    return {
        path
        for path in _git(
            "diff",
            "--name-only",
            BASE,
            "--",
            str(PACKAGE),
        ).splitlines()
        if path.endswith(".py")
    }


class _WithoutImports(ast.NodeTransformer):
    """Remove dependency declarations before implementation comparison."""

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        """Remove an absolute import."""

        return None

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        """Remove a from-import."""

        return None


def _implementation_ast(source: str) -> str:
    """Return source structure with imports removed."""

    tree = _WithoutImports().visit(ast.parse(source))
    return ast.dump(tree, include_attributes=False)


def _is_boundary_only_consumer(relative: str) -> bool:
    """Return whether final-review work changed a prior-unaffected consumer import."""

    baseline = subprocess.run(
        ["git", "show", f"{BASE}:{relative}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    reviewed = subprocess.run(
        ["git", "show", f"{REVIEW_BASE}:{relative}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        baseline.returncode == 0
        and reviewed.returncode == 0
        and baseline.stdout == reviewed.stdout
        and _implementation_ast(baseline.stdout)
        == _implementation_ast((ROOT / relative).read_text(encoding="utf-8"))
    )


def _final_definitions() -> dict[str, list[tuple[str, str]]]:
    """Index final top-level production definition owners."""

    index: dict[str, list[tuple[str, str]]] = {}
    for path in sorted((ROOT / PACKAGE).rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        for kind, name, _ in _surfaces(
            relative,
            path.read_text(encoding="utf-8"),
        ):
            if kind in {"class", "function", "adapter"}:
                index.setdefault(name, []).append((relative, kind))
    return index


def _referenced_names() -> set[str]:
    """Return definition/field names actually referenced in repository Python."""

    names: set[str] = set()
    for folder in (ROOT / "src", ROOT / "tests", ROOT / "scripts"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr)
                elif isinstance(node, ast.keyword) and node.arg is not None:
                    names.add(node.arg)
            for node in tree.body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if not any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in targets
                ) or not isinstance(node.value, (ast.List, ast.Tuple)):
                    continue
                names.update(
                    element.value
                    for element in node.value.elts
                    if isinstance(element, ast.Constant)
                    and isinstance(element.value, str)
                )
    return names


def _dead_affected_surfaces(
    changed: set[str],
    referenced: set[str],
) -> list[str]:
    """Return affected definitions/fields with no live repository consumer."""

    durable = set(CANONICAL_OWNERS) | {"main"}
    dead = []
    for relative in sorted(changed):
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name not in referenced and node.name not in durable:
                    dead.append(f"{relative}:{node.lineno}:{node.name}")
                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if (
                            isinstance(child, ast.AnnAssign)
                            and isinstance(child.target, ast.Name)
                            and child.target.id not in referenced
                        ):
                            dead.append(
                                f"{relative}:{child.lineno}:"
                                f"{node.name}.{child.target.id}"
                            )
    return dead


def _dead_private_constants(changed: set[str]) -> list[str]:
    """Return unused private module constants in affected production files."""

    dead = []
    for relative in sorted(changed):
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"))
        loads = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            for name in _assignment_names(node):
                if (
                    name.startswith("_")
                    and not name.startswith("__")
                    and name not in loads
                ):
                    dead.append(f"{relative}:{node.lineno}:{name}")
    return dead


def _unused_imports(changed: set[str]) -> list[str]:
    """Return imports whose bound names are never loaded in affected files."""

    unused = []
    for relative in sorted(changed):
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"))
        loads = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        exports = {
            value.value
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            if isinstance(target, ast.Name) and target.id == "__all__"
            for value in (
                node.value.elts
                if isinstance(node.value, (ast.List, ast.Tuple))
                else []
            )
            if isinstance(value, ast.Constant) and isinstance(value.value, str)
        }
        for node in tree.body:
            if isinstance(node, ast.Import):
                bindings = [
                    (alias.asname or alias.name.split(".")[0], alias.name)
                    for alias in node.names
                ]
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                bindings = [
                    (alias.asname or alias.name, alias.name)
                    for alias in node.names
                    if alias.name != "*"
                ]
            else:
                continue
            for binding, imported in bindings:
                if binding not in loads and binding not in exports:
                    unused.append(f"{relative}:{node.lineno}:{imported}")
    return unused


def _disposition(
    surface: Surface,
    final: set[tuple[str, str, str]],
    changed: set[str],
) -> str:
    """Return a use-aware final disposition for one historical identity."""

    identity = (surface.path, surface.kind, surface.name)
    if identity not in final:
        return "deleted; no forwarding or compatibility surface remains"
    if surface.kind == "compatibility-re-export":
        return "UNRESOLVED replay compatibility re-export"
    if surface.kind == "adapter":
        if (surface.path, surface.name) == REAL_ADAPTER:
            return (
                "canonical; sole necessary real Game Authority adapter, private "
                "to CanonicalReplay"
            )
        return "UNRESOLVED obsolete adapter"
    if not _is_replay_slice_surface(surface):
        return "unaffected branch-point surface outside the replay slice"
    owner = CANONICAL_OWNERS.get(surface.name)
    if owner == (surface.path, surface.kind):
        return "canonical; sole canonical definition owner"
    if surface.kind == "test":
        return "canonical; supported-seam behavioral evidence"
    if surface.kind == "module":
        return "canonical; final cohesive module in the enforced architecture graph"
    if surface.kind == "import":
        return "canonical; sole durable or owner-internal import route"
    return "canonical; live owner or consumer referenced by production/test AST"


def _is_replay_slice_surface(surface: Surface) -> bool:
    """Return whether one historical identity belongs to replay ownership."""

    replay_folder = PACKAGE.as_posix() + "/replay/"
    return (
        surface.path.startswith(replay_folder)
        or surface.kind == "adapter"
        or surface.kind == "compatibility-re-export"
        or surface.name in CANONICAL_OWNERS
        or (surface.kind == "import" and "replay" in surface.name)
    )


def main() -> None:
    """Reject dead/duplicate/obsolete residue and write complete dispositions."""

    inventory = _historical_inventory()
    final = _working_surfaces()
    changed = _changed_production_paths()
    implementation_changed = {
        path for path in changed if not _is_boundary_only_consumer(path)
    }
    boundary_only = sorted(changed - implementation_changed)
    definitions = _final_definitions()
    referenced = _referenced_names()
    failures: list[str] = []

    adapters = sorted(
        (path, name)
        for path, kind, name in final
        if kind == "adapter"
        and path.startswith(PACKAGE.as_posix() + "/")
    )
    if adapters != [REAL_ADAPTER]:
        failures.append(f"adapter inventory is not singular: {adapters}")
    compatibility_reexports = sorted(
        (path, name)
        for path, kind, name in final
        if kind == "compatibility-re-export"
    )
    if compatibility_reexports:
        failures.append(
            "replay compatibility re-exports survive: "
            f"{compatibility_reexports}"
        )
    for name, expected in CANONICAL_OWNERS.items():
        actual = definitions.get(name, [])
        if actual != [expected]:
            failures.append(
                f"canonical owner {name} is {actual}, expected {[expected]}"
            )
    if dead := _dead_private_constants(implementation_changed):
        failures.append(f"dead private constants in affected files: {dead}")
    if unused := _unused_imports(implementation_changed):
        failures.append(f"unused imports in affected files: {unused}")
    if dead := _dead_affected_surfaces(implementation_changed, referenced):
        failures.append(f"unreferenced affected definitions/fields: {dead}")
    unresolved = [
        surface
        for surface in inventory
        if _disposition(surface, final, changed).startswith("UNRESOLVED")
    ]
    if unresolved:
        failures.append(f"unresolved surfaces: {unresolved}")
    invalid_replay_dispositions = [
        surface
        for surface in inventory
        if _is_replay_slice_surface(surface)
        and not _disposition(surface, final, changed).startswith(
            ("canonical;", "deleted;")
        )
    ]
    if invalid_replay_dispositions:
        failures.append(
            "replay surfaces without canonical/deleted disposition: "
            f"{invalid_replay_dispositions}"
        )
    branch_only_modules = {
        surface.path
        for surface in inventory
        if surface.kind == "module"
        and not surface.existed_at_base
        and surface.path.startswith(PACKAGE.as_posix() + "/")
    }
    surviving_branch_modules = sorted(
        path
        for path in branch_only_modules
        if (path, "module", path) in final and path not in changed
    )
    if surviving_branch_modules:
        failures.append(
            "branch-only modules survived outside final affected scope: "
            f"{surviving_branch_modules}"
        )
    if failures:
        raise RuntimeError("zero-residue audit failed:\n- " + "\n- ".join(failures))

    lines = [
        "# H-Group issue #228 complete zero-residue inventory",
        "",
        f"Generated from immutable branch point {BASE}, every issue commit that "
        "changed H-Group production/tests, and the final working tree. The "
        "inventory covers modules, imports, top-level public/private definitions, "
        "schemas, capacities/constants, adapters, explicit compatibility "
        "re-exports, and behavioral tests.",
        "",
        "A surviving same-name identity is not sufficient for retention: final "
        "canonical definitions have unique semantic-owner gates, affected private "
        "constants, definitions, and schema fields must be referenced, affected "
        "imports pass an independent unused-import audit, and branch-only modules "
        "may survive only in the explicit final affected scope.",
        "Consumer files changed only to use the durable replay interface are "
        "separately proven AST-identical after imports are removed: "
        + (", ".join(boundary_only) if boundary_only else "none"),
        "",
        "| Historical surface | Kind | First / last commit | Final disposition |",
        "|---|---|---|---|",
    ]
    for surface in sorted(
        inventory,
        key=lambda value: (value.path, value.line, value.kind, value.name),
    ):
        lines.append(
            f"| {surface.path}:{surface.line} {surface.name} | {surface.kind} | "
            f"{surface.first} / {surface.last} | "
            f"{_disposition(surface, final, changed)} |"
        )

    replay_surfaces = [
        surface for surface in inventory if _is_replay_slice_surface(surface)
    ]
    deleted = sum(
        _disposition(surface, final, changed).startswith("deleted;")
        for surface in replay_surfaces
    )
    canonical = len(replay_surfaces) - deleted
    lines.extend(
        [
            "",
            "## Executable semantic ownership and use gates",
            "",
            f"- Total historical surfaces: {len(inventory)}; replay-slice surfaces: "
            f"{len(replay_surfaces)}; canonical surfaces: {canonical}; deleted "
            f"surfaces: {deleted}.",
            "- Every replay-slice row is hard-gated to a canonical or deleted "
            "disposition. Zero unresolved dispositions, duplicate canonical "
            "owners, compatibility re-exports, obsolete adapters, dead affected "
            "definitions/constants/schema fields, or "
            "branch-only modules outside the final affected scope.",
            "- CanonicalReplay, ArchiveReplay, observer projection, preparation, "
            "authority normalization, and JAXMARLHSMAdapter each have one explicit "
            "definition owner.",
            "- JAXMARLHSMAdapter is distinguished as the necessary real JAXMARL "
            "Game Authority adapter. All transitional, live-debug, synthetic, "
            "compatibility, and forwarding adapters are deleted.",
            "- The broad transitional history, profiling, projections, rules, and "
            "solver package rewrites are absent from the final diff. Unchanged "
            "pre-refactor algorithms remain assigned to tickets #229-#237.",
            "",
        ]
    )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
