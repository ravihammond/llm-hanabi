"""Enforce physical size limits across a revision's final changed tree.

The command compares the working tree and index directly with one caller-supplied
commit. It reports added, modified, and renamed final-tree files; deleted paths
have no final content to inspect.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FILE_LINE_LIMIT = 1000
APPROVED_GAMES_DIRECTORY = Path(
    "tests/obl/obl_train/conventions/h_group/approved/games"
)
CALLABLE_LINE_LIMIT = 100
EXECUTABLE_LINE_LIMIT = 500
EXECUTABLE_STATEMENT_LIMIT = 10
EXECUTABLE_SUFFIXES = {
    ".bash",
    ".c",
    ".cc",
    ".cpp",
    ".css",
    ".dockerfile",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".jsx",
    ".mjs",
    ".mts",
    ".rs",
    ".sh",
    ".ts",
    ".tsx",
    ".zsh",
}
NOMINAL_SUFFIXES = {
    ".cfg",
    ".csv",
    ".html",
    ".ini",
    ".json",
    ".jsonl",
    ".lock",
    ".md",
    ".rst",
    ".svg",
    ".toml",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
ARTIFACT_SUFFIXES = {
    ".gif",
    ".gz",
    ".jpeg",
    ".jpg",
    ".npy",
    ".npz",
    ".pdf",
    ".png",
    ".safetensors",
    ".tar",
    ".webp",
    ".zip",
}
KNOWN_NAMES = {
    "Dockerfile",
    "LICENSE",
    "Makefile",
    "README",
}
EXECUTABLE_NAMES = {"Dockerfile", "Makefile"}
STRUCTURED_DATA_SUFFIXES = {
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".toml",
    ".tsv",
    ".yaml",
    ".yml",
}
CODE_SIGNATURE = re.compile(
    r"(?:^|[\"'=:,\s])(?:async\s+def|def|function)\s+"
    r"[A-Za-z_$][\w$]*\s*\(|"
    r"(?:^|[\"'=:,\s])class\s+[A-Za-z_$][\w$]*\s*(?:\(|\{|:)|"
    r"(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>|^\s*#!"
)


class CheckError(Exception):
    """A user-facing failure that prevents a trustworthy size check."""


@dataclass(frozen=True)
class ChangedFile:
    """One added, modified, or renamed path in the final tree."""

    status: str
    path: str
    previous_path: str | None = None


@dataclass(frozen=True)
class CallableSurface:
    """One qualified Python callable and its complete physical source span."""

    name: str
    lines: int
    source: str


class _CallableVisitor(ast.NodeVisitor):
    """Discover qualified callable surfaces without flattening nested scopes."""

    def __init__(self, lines: list[str]) -> None:
        """Initialize source lines and the callable scope collected during traversal."""
        self._lines = lines
        self._scope: list[str] = []
        self.surfaces: list[CallableSurface] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Visit methods with their owning class in the qualified name."""

        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record a synchronous callable and then inspect nested callables."""

        self._visit_callable(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Record an asynchronous callable and then inspect nested callables."""

        self._visit_callable(node)

    def _visit_callable(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Record one callable using its decorator-inclusive physical span."""

        starts = [node.lineno, *(item.lineno for item in node.decorator_list)]
        start = min(starts)
        end = node.end_lineno
        if end is None:
            raise CheckError(f"cannot determine callable extent: {node.name}")
        qualified = ".".join((*self._scope, node.name))
        source = "\n".join(self._lines[start - 1 : end])
        self.surfaces.append(CallableSurface(qualified, end - start + 1, source))
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()


def _git(*args: str) -> bytes:
    """Run Git in the current repository and return its raw output."""

    completed = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        detail = completed.stderr.decode(errors="replace").strip()
        raise CheckError(detail or f"git {' '.join(args)} failed")
    return completed.stdout


def _fixed_revision(revision: str) -> str:
    """Resolve an explicit comparison value to exactly one commit object."""

    resolved = _git("rev-parse", "--verify", f"{revision}^{{commit}}")
    lines = resolved.decode().splitlines()
    if len(lines) != 1:
        raise CheckError(f"comparison revision does not name one commit: {revision}")
    return lines[0]


def _changed_files(revision: str) -> tuple[ChangedFile, ...]:
    """Return rename-aware tracked and ignored-aware untracked final files."""

    raw = _git(
        "diff",
        "--name-status",
        "-z",
        "--find-renames",
        "--diff-filter=AMR",
        revision,
        "--",
    )
    fields = raw.split(b"\0")
    if fields[-1:] == [b""]:
        fields.pop()
    changed: list[ChangedFile] = []
    index = 0
    while index < len(fields):
        status = fields[index].decode()
        index += 1
        if status.startswith("R"):
            previous = fields[index].decode(errors="surrogateescape")
            path = fields[index + 1].decode(errors="surrogateescape")
            index += 2
            changed.append(ChangedFile("R", path, previous))
        else:
            path = fields[index].decode(errors="surrogateescape")
            index += 1
            changed.append(ChangedFile(status, path))
    known_paths = {entry.path for entry in changed}
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z")
    for raw_path in untracked.split(b"\0"):
        if not raw_path:
            continue
        path = raw_path.decode(errors="surrogateescape")
        if path not in known_paths:
            changed.append(ChangedFile("A", path))
    return tuple(sorted(changed, key=lambda entry: entry.path))


def _physical_lines(path: Path) -> int:
    """Count physical lines without assuming that an artifact is text."""

    if path.is_symlink():
        return len(path.readlink().as_posix().encode().splitlines()) or 1
    if path.is_dir():
        return 1
    return len(path.read_bytes().splitlines())


def _base_source(revision: str, path: str) -> str | None:
    """Read a UTF-8 file from the comparison tree when it exists there."""

    completed = subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        return None
    try:
        return completed.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CheckError(f"{path}: comparison Python source is not UTF-8") from error


def _python_callables(path: str, source: str) -> dict[str, CallableSurface]:
    """Parse Python and return unambiguous qualified callable surfaces."""

    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as error:
        location = f"line {error.lineno}" if error.lineno else "unknown line"
        raise CheckError(f"{path}: cannot parse Python source ({location})") from error
    visitor = _CallableVisitor(source.splitlines())
    visitor.visit(tree)
    surfaces: dict[str, CallableSurface] = {}
    for surface in visitor.surfaces:
        if surface.name in surfaces:
            raise CheckError(f"{path}: ambiguous callable name {surface.name}")
        surfaces[surface.name] = surface
    return surfaces


def _callable_failures(entry: ChangedFile, revision: str) -> list[str]:
    """Return size failures for Python callables changed as complete surfaces."""

    path = Path(entry.path)
    if path.suffix not in {".py", ".pyi"} or path.is_symlink() or path.is_dir():
        return []
    try:
        final_source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise CheckError(f"{entry.path}: Python source is not UTF-8") from error
    final = _python_callables(entry.path, final_source)
    previous_path = entry.previous_path or entry.path
    previous_source = _base_source(revision, previous_path)
    previous = (
        _python_callables(previous_path, previous_source)
        if previous_source is not None
        else {}
    )
    failures = []
    for name, surface in final.items():
        old = previous.get(name)
        if old is not None and old.source == surface.source:
            continue
        if surface.lines > CALLABLE_LINE_LIMIT:
            failures.append(
                f"{entry.path}: callable {name} has {surface.lines} lines "
                f"(limit {CALLABLE_LINE_LIMIT})"
            )
    return failures


def _classification_failure(entry: ChangedFile) -> str | None:
    """Return a diagnostic when changed content cannot be classified safely."""

    path = Path(entry.path)
    if path.is_symlink() or path.is_dir():
        return None
    content = path.read_bytes()
    if b"\0" in content or path.suffix.lower() in ARTIFACT_SUFFIXES:
        return None
    suffix = path.suffix.lower()
    if suffix in {".py", ".pyi"} | EXECUTABLE_SUFFIXES | NOMINAL_SUFFIXES:
        return None
    if path.name in KNOWN_NAMES or content.startswith(b"#!"):
        return None
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return f"{entry.path}: cannot safely classify changed text"


def _minification_failure(entry: ChangedFile) -> str | None:
    """Reject executable lines dense enough to conceal physical complexity."""

    path = Path(entry.path)
    if path.is_symlink() or path.is_dir():
        return None
    content = path.read_bytes()
    suffix = path.suffix.lower()
    executable = (
        suffix in {".py", ".pyi"} | EXECUTABLE_SUFFIXES
        or path.name in EXECUTABLE_NAMES
        or content.startswith(b"#!")
    )
    if not executable:
        return None
    try:
        source = content.decode("utf-8")
    except UnicodeDecodeError:
        return f"{entry.path}: executable source is not UTF-8"
    for number, line in enumerate(source.splitlines(), start=1):
        columns = len(line.expandtabs(8))
        if (
            columns > EXECUTABLE_LINE_LIMIT
            or line.count(";") > EXECUTABLE_STATEMENT_LIMIT
        ):
            return (
                f"{entry.path}: minified executable code on line {number} "
                f"({columns} columns, {line.count(';')} semicolons)"
            )
    return None


def _disguised_executable_failure(entry: ChangedFile) -> str | None:
    """Reject executable syntax embedded in nominal structured data."""

    path = Path(entry.path)
    if path.suffix.lower() not in STRUCTURED_DATA_SUFFIXES:
        return None
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    for number, line in enumerate(source.splitlines(), start=1):
        if CODE_SIGNATURE.search(line):
            return (
                f"{entry.path}: executable code disguised as nominal data "
                f"on line {number}"
            )
    return None


def check(revision: str) -> tuple[ChangedFile, ...]:
    """Check final-tree file sizes and return the complete changed inventory.

    Args:
        revision: Fixed Git comparison revision for the final changed tree.

    Returns:
        Every discovered added, modified, or renamed final-tree file.

    Raises:
        CheckError: A changed file violates its size or content requirements.
    """
    # Inspect the complete final tree before applying each file's requirements.
    fixed_revision = _fixed_revision(revision)
    changed = _changed_files(fixed_revision)
    failures = []
    for entry in changed:
        path = Path(entry.path)
        lines = _physical_lines(path)
        approved_game_data = (
            path.parent == APPROVED_GAMES_DIRECTORY and path.suffix == ".json"
        )
        # Reviewed JSON is data; its exemption changes only the file-line gate.
        if lines > FILE_LINE_LIMIT and not approved_game_data:
            failures.append(
                f"{entry.path}: file has {lines} lines (limit {FILE_LINE_LIMIT})"
            )
        classification_failure = _classification_failure(entry)
        if classification_failure:
            failures.append(classification_failure)
        minification_failure = _minification_failure(entry)
        if minification_failure:
            failures.append(minification_failure)
        disguised_failure = _disguised_executable_failure(entry)
        if disguised_failure:
            failures.append(disguised_failure)
        try:
            failures.extend(_callable_failures(entry, fixed_revision))
        except CheckError as error:
            failures.append(str(error))
    if failures:
        raise CheckError("\n".join(failures))
    return changed


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Check changed files and Python callables against size limits."
    )
    parser.add_argument(
        "comparison_revision",
        help="fixed commit to compare directly with the final working tree",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the changed-size check and render concise diagnostics."""

    args = _parser().parse_args(argv)
    try:
        changed = check(args.comparison_revision)
    except CheckError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"changed-size check passed: {len(changed)} final-tree files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
