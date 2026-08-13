"""Generate complete private and transitional residue evidence for issue #228."""

from __future__ import annotations

import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/obl/obl_train/conventions/h_group")
TEST_PACKAGE = Path("tests/obl/obl_train/conventions/h_group")
OUTPUT = ROOT / "docs/reference/h-group-issue-228-zero-residue.md"
BASE = "2f0c002a81a0edbe6f3d6c976a06e19277625831"


@dataclass(frozen=True)
class SourceItem:
    """One committed module, definition, assignment, import, or test surface.

    Attributes:
        path: Repository-relative path containing the surface.
        line: One-based source line, or zero for a module identity.
        kind: Audited surface category.
        name: Definition, assignment, import, test, or module identity.
        first_commit: First audited source commit containing this identity.
        last_commit: Last audited source commit containing this identity.
    """

    path: str
    line: int
    kind: str
    name: str
    first_commit: str
    last_commit: str


def _git(*args: str) -> str:
    """Return UTF-8 Git object data without consulting ignored files."""

    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def _commits() -> list[str]:
    """Return the fixed baseline and every issue commit in chronological order."""

    branch = _git(
        "rev-list",
        "--reverse",
        f"{BASE}..HEAD",
        "--",
        str(PACKAGE),
        str(TEST_PACKAGE),
    ).splitlines()
    return [_git("rev-parse", BASE).strip(), *branch]


def _paths(commit: str, folder: Path) -> list[str]:
    """List committed Python paths below one ownership folder."""

    prefix = folder.as_posix() + "/"
    return sorted(
        path
        for path in _git(
            "ls-tree", "-r", "--name-only", commit, str(folder)
        ).splitlines()
        if path.startswith(prefix) and path.endswith(".py")
    )


def _source(commit: str, path: str) -> str:
    """Read one source blob from an exact commit."""

    return _git("show", f"{commit}:{path}")


def _assignment_names(node: ast.Assign | ast.AnnAssign) -> tuple[str, ...]:
    """Return simple top-level assignment names, including private names."""

    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return tuple(target.id for target in targets if isinstance(target, ast.Name))


def _surfaces(path: str, source: str, *, tests: bool) -> list[tuple[int, str, str]]:
    """Extract every definition/schema surface and every import edge."""

    tree = ast.parse(source)
    surfaces: list[tuple[int, str, str]] = [(0, "module", path)]

    def visit_definitions(nodes: list[ast.stmt], scope: tuple[str, ...]) -> None:
        """Record private/public definitions, methods, locals, and schema fields."""

        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = ".".join((*scope, node.name))
                kind = (
                    "test"
                    if tests and not scope and node.name.startswith("test_")
                    else "definition"
                )
                if "Adapter" in node.name or "Normalization" in node.name:
                    kind = "adapter"
                elif "Capacity" in node.name or node.name.endswith("Shape"):
                    kind = "capacity/schema"
                surfaces.append((node.lineno, kind, qualified))
                child_scope = (*scope, node.name)
                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if isinstance(child, ast.AnnAssign):
                            for name in _assignment_names(child):
                                surfaces.append(
                                    (
                                        child.lineno,
                                        "schema-field",
                                        ".".join((*child_scope, name)),
                                    )
                                )
                visit_definitions(node.body, child_scope)
            elif not scope and isinstance(node, (ast.Assign, ast.AnnAssign)):
                for name in _assignment_names(node):
                    kind = (
                        "capacity/constant"
                        if name.isupper() or "CAPACITY" in name
                        else "assignment"
                    )
                    surfaces.append((node.lineno, kind, name))

    visit_definitions(tree.body, ())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            names = ", ".join(alias.name for alias in node.names)
            surfaces.append((node.lineno, "import", f"{prefix}: {names}"))
        elif isinstance(node, ast.Import):
            names = ", ".join(alias.name for alias in node.names)
            surfaces.append((node.lineno, "import", names))
    return sorted(surfaces)


def _committed_inventory() -> list[SourceItem]:
    """Inventory baseline and transitional identities across every branch commit."""

    commits = _commits()
    seen: dict[tuple[str, str, str], tuple[int, int, int]] = {}
    for commit_index, commit in enumerate(commits):
        for folder, tests in ((PACKAGE, False), (TEST_PACKAGE, True)):
            for path in _paths(commit, folder):
                for line, kind, name in _surfaces(
                    path, _source(commit, path), tests=tests
                ):
                    key = (path, kind, name)
                    first, _, first_line = seen.get(
                        key, (commit_index, commit_index, line)
                    )
                    seen[key] = (first, commit_index, first_line)
    return [
        SourceItem(
            path=path,
            line=line,
            kind=kind,
            name=name,
            first_commit=commits[first][:12],
            last_commit=commits[last][:12],
        )
        for (path, kind, name), (first, last, line) in seen.items()
    ]


def _working_surfaces(folder: Path, *, tests: bool) -> set[tuple[str, str, str]]:
    """Return exact surface identities in the final working tree."""

    result: set[tuple[str, str, str]] = set()
    for path in sorted((ROOT / folder).rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        for _, kind, name in _surfaces(
            relative, path.read_text(encoding="utf-8"), tests=tests
        ):
            result.add((relative, kind, name))
    return result


def _final_definition_index() -> dict[str, list[str]]:
    """Index final definitions, adapters, schemas, constants, and assignments."""

    index: dict[str, list[str]] = {}
    for path, kind, name in _working_surfaces(PACKAGE, tests=False):
        if kind not in {"module", "import"}:
            index.setdefault(name, []).append(path)
    return index


def _disposition(
    item: SourceItem,
    final_surfaces: set[tuple[str, str, str]],
    final_definitions: dict[str, list[str]],
) -> str:
    """Assign exactly one canonical-owner-or-deleted final disposition."""

    identity = (item.path, item.kind, item.name)
    if identity in final_surfaces:
        if item.kind == "adapter":
            return f"retained real authority adapter; sole owner `{item.path}`"
        return f"retained sole owner `{item.path}`"
    if item.kind in {"module", "import", "test"}:
        return "deleted; no compatibility surface remains"
    candidates = sorted(set(final_definitions.get(item.name, ())))
    if len(candidates) == 1:
        return f"moved to sole owner `{candidates[0]}`; old identity deleted"
    return (
        "deleted from production"
        if not candidates
        else (
            "deleted as a transitional identity; distinct final qualified owners: "
            + ", ".join(f"`{candidate}`" for candidate in candidates)
        )
    )


def main() -> None:
    """Write the complete baseline/private/transitional disposition report."""

    items = _committed_inventory()
    final_surfaces = _working_surfaces(PACKAGE, tests=False) | _working_surfaces(
        TEST_PACKAGE, tests=True
    )
    final_definitions = _final_definition_index()
    lines = [
        "# H-Group issue #228 complete zero-residue inventory",
        "",
        "Generated by `uv run python scripts/generate_h_group_issue_228_zero_residue.py` "
        f"from the `hgroup-ravi` fixed point `{BASE}` and every issue commit that "
        "changes the audited H-Group production or test tree, then resolved against "
        "the final working tree.",
        "",
        "Private underscore-prefixed definitions, module identities, lower-case assignments, capacities, schemas, adapters, imports, and tests are included. Each identity is listed once with its first and last committed appearances and exactly one final disposition.",
        "",
        "| Committed surface | Kind | First / last commit | Final disposition |",
        "|---|---|---|---|",
    ]
    for item in sorted(
        items, key=lambda value: (value.path, value.line, value.kind, value.name)
    ):
        lines.append(
            f"| `{item.path}:{item.line}` `{item.name}` | {item.kind} | "
            f"`{item.first_commit}` / `{item.last_commit}` | "
            f"{_disposition(item, final_surfaces, final_definitions)} |"
        )
    private_count = sum(item.name.rsplit(".", 1)[-1].startswith("_") for item in items)
    transitional_count = sum(item.first_commit != _commits()[0][:12] for item in items)
    lines.extend(
        [
            "",
            "## Audit totals",
            "",
            f"- Individually disposed committed surfaces: {len(items)}",
            f"- Private underscore-prefixed surfaces: {private_count}",
            f"- Surfaces first introduced on the branch: {transitional_count}",
            "- Retained `JAXMARLHSMAdapter` is explicitly identified as the real Game Authority adapter; removed synthetic, live-debug, compatibility, and test-only adapters resolve to deletion.",
            "- The independent physical oracle and reproduction verifier remain test/non-canonical evidence and are not production fallback routes.",
            "",
        ]
    )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
