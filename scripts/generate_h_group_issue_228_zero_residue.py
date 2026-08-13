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
REAL_AUTHORITY_ADAPTER = (
    "src/obl/obl_train/conventions/h_group/replay/normalization.py",
    "JAXMARLHSMAdapter",
)
FORBIDDEN_BEHAVIORAL_SURFACES = {
    "SolverPlan",
    "PhysicalDomains",
    "CardinalityRelations",
    "ConventionApplicationProgram",
    "MeaningConstraints",
    "ExecutionSlices",
    "WorldFold",
    "TrainingWorldFold",
    "compile_action",
    "fold_training_worlds",
    "fold_profiler_worlds",
    "selected_interpretation_reducers",
    "_multi_root_rule_violation",
}
CANONICAL_BEHAVIORAL_OWNERS = {
    "canonical_transition_from_action_id": (
        "src/obl/obl_train/conventions/h_group/replay/normalization.py",
    ),
    "prepare_observer_boundary": (
        "src/obl/obl_train/conventions/h_group/replay/preparation.py",
    ),
    "stream_exact_semantic_cells": (
        "src/obl/obl_train/conventions/h_group/solver/semantic_cells.py",
    ),
    "interpretation_reducers": (
        "src/obl/obl_train/conventions/h_group/solver/activation.py",
    ),
}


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


def _snapshot_entries(commit: str) -> list[tuple[str, str, bool]]:
    """Return path, blob identity, and test ownership for one commit."""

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
    rows: list[tuple[str, str, bool]] = []
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        path = raw_path.decode("utf-8")
        if not path.endswith(".py"):
            continue
        blob_id = metadata.split()[2].decode("ascii")
        rows.append(
            (
                path,
                blob_id,
                path.startswith(TEST_PACKAGE.as_posix() + "/"),
            )
        )
    return sorted(rows)


def _read_blobs(blob_ids: set[str]) -> dict[str, str]:
    """Read every unique historical source blob through one batch process."""

    ordered = sorted(blob_ids)
    completed = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        check=True,
        input="".join(f"{blob_id}\n" for blob_id in ordered).encode("ascii"),
        capture_output=True,
    )
    output = completed.stdout
    offset = 0
    sources: dict[str, str] = {}
    for expected_blob_id in ordered:
        header_end = output.index(b"\n", offset)
        header = output[offset:header_end].decode("ascii").split()
        blob_id, kind, raw_size = header
        if blob_id != expected_blob_id or kind != "blob":
            raise RuntimeError(f"unexpected Git batch header: {header}")
        size = int(raw_size)
        start = header_end + 1
        end = start + size
        sources[blob_id] = output[start:end].decode("utf-8")
        offset = end + 1
    return sources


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
    snapshots = [_snapshot_entries(commit) for commit in commits]
    sources = _read_blobs(
        {blob_id for snapshot in snapshots for _, blob_id, _ in snapshot}
    )
    parsed: dict[tuple[str, str, bool], list[tuple[int, str, str]]] = {}
    seen: dict[tuple[str, str, str], tuple[int, int, int]] = {}
    for commit_index, snapshot in enumerate(snapshots):
        for path, blob_id, tests in snapshot:
            cache_key = (path, blob_id, tests)
            if cache_key not in parsed:
                parsed[cache_key] = _surfaces(path, sources[blob_id], tests=tests)
            surfaces = parsed[cache_key]
            for line, kind, name in surfaces:
                key = (path, kind, name)
                first, _, first_line = seen.get(key, (commit_index, commit_index, line))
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


def _unqualified(name: str) -> str:
    """Return the final component of one qualified inventory identity."""

    return name.rsplit(".", 1)[-1]


def _disposition(
    item: SourceItem,
    final_surfaces: set[tuple[str, str, str]],
    final_definitions: dict[str, list[str]],
) -> str:
    """Assign a final disposition without inferring behavior from spelling."""

    identity = (item.path, item.kind, item.name)
    if identity in final_surfaces:
        if item.kind == "adapter":
            if (item.path, _unqualified(item.name)) == REAL_AUTHORITY_ADAPTER:
                return f"retained real Game Authority adapter; sole owner `{item.path}`"
            return "UNRESOLVED surviving adapter; semantic authority is not approved"
        return f"retained sole owner `{item.path}`"
    if item.kind in {"module", "import", "test"}:
        return "deleted; no compatibility surface remains"
    candidates = sorted(set(final_definitions.get(item.name, ())))
    return (
        "deleted from production"
        if not candidates
        else (
            "old identity deleted; same spelling survives at independently audited owner(s): "
            + ", ".join(f"`{candidate}`" for candidate in candidates)
        )
    )


def _semantic_hard_gates(
    final_surfaces: set[tuple[str, str, str]],
    final_definitions: dict[str, list[str]],
) -> list[str]:
    """Return unresolved behavioral, adapter, or duplicate-owner residue."""

    failures: list[str] = []
    surviving_adapters = sorted(
        (path, name) for path, kind, name in final_surfaces if kind == "adapter"
    )
    surviving_adapters = [
        (path, _unqualified(name)) for path, name in surviving_adapters
    ]
    if surviving_adapters != [REAL_AUTHORITY_ADAPTER]:
        failures.append(f"adapter inventory is not singular: {surviving_adapters}")
    for name in sorted(FORBIDDEN_BEHAVIORAL_SURFACES):
        if name in final_definitions:
            failures.append(f"deleted behavioral surface survives: {name}")
    for name, expected_paths in CANONICAL_BEHAVIORAL_OWNERS.items():
        actual_paths = tuple(sorted(set(final_definitions.get(name, ()))))
        if actual_paths != expected_paths:
            failures.append(
                f"canonical owner for {name} is {actual_paths}, expected {expected_paths}"
            )
    return failures


def main() -> None:
    """Write the complete baseline/private/transitional disposition report."""

    items = _committed_inventory()
    final_surfaces = _working_surfaces(PACKAGE, tests=False) | _working_surfaces(
        TEST_PACKAGE, tests=True
    )
    final_definitions = _final_definition_index()
    failures = _semantic_hard_gates(final_surfaces, final_definitions)
    if failures:
        raise RuntimeError("zero-residue audit failed:\n- " + "\n- ".join(failures))
    lines = [
        "# H-Group issue #228 complete zero-residue inventory",
        "",
        "Generated by `uv run python scripts/generate_h_group_issue_228_zero_residue.py` "
        f"from the `hgroup-ravi` fixed point `{BASE}` and every issue commit that "
        "changes the audited H-Group production or test tree, then resolved against "
        "the final working tree.",
        "",
        "Private underscore-prefixed definitions, module identities, lower-case assignments, capacities, schemas, adapters, imports, and tests are included. Each identity is listed once with its first and last committed appearances and exactly one final disposition.",
        "Disposition is identity-based: matching an old unqualified spelling in a new file never proves behavioral migration. The generator separately enforces the canonical behavioral owners and the one approved real authority adapter below.",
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
            "",
            "## Semantic hard gates",
            "",
            "- PASS — retained `JAXMARLHSMAdapter` is the only adapter and is explicitly classified as the real Game Authority boundary.",
            "- PASS — every independently executable boundary-zero plan, fold, schema, and duplicate traversal definition in the audited forbidden set is absent.",
            "- PASS — normalization, replay preparation, exact semantic traversal, and activation each have exactly one named definition owner.",
            "- Removed synthetic, live-debug, compatibility, test-only production, and parallel adapters resolve to deletion; spelling alone cannot reclassify one as retained.",
            "- The independent physical oracle and reproduction verifier remain test/non-canonical evidence and are not production fallback routes.",
            "",
        ]
    )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
