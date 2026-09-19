"""Enforce code size limits across a revision's final changed tree.

The command compares the working tree and index directly with one caller-supplied
commit. It reports added, modified, and renamed final-tree files; deleted paths
have no final content to inspect.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

FILE_LINE_LIMIT = 1000
CODE_FILE_LINE_LIMIT = 800
FILE_LENGTH_EXEMPT_DATA = {
    Path("uv.lock"),
    Path("artifacts/legacy-obl/obl_train/proxy_eval/manual_games/ippo_maxent_neg.txt"),
    Path("artifacts/legacy-obl/obl_train/proxy_eval/manual_games/ippo_maxent_pos.txt"),
}
APPROVED_GAMES_DIRECTORY = Path(
    "tests/rl/hgroup_verifier/approved/games"
)
CALLABLE_LINE_LIMIT = 50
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
    ".gitignore",
    ".mutagenignore",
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
    """One qualified Python callable, its code count, and complete source."""

    name: str
    lines: int
    source: str


class _CallableVisitor(ast.NodeVisitor):
    """Discover qualified callable surfaces without flattening nested scopes."""

    def __init__(self, lines: list[str], code_lines: set[int]) -> None:
        """Initialize source lines and the callable scope collected during traversal.

        Args:
            lines: Complete source split into physical lines.
            code_lines: One-based physical rows containing executable Python tokens.
        """
        # Reuse the file's token accounting in each enclosing callable scope.
        self._lines = lines
        self._code_lines = code_lines
        self._scope: list[str] = []
        self.surfaces: list[CallableSurface] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Visit methods with their owning class in the qualified name.

        Args:
            node: Class definition whose name qualifies the methods visited below it.
        """

        # Carry the class name into each nested method's diagnostic.
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record a synchronous callable and then inspect nested callables.

        Args:
            node: Synchronous function definition to record and traverse.
        """

        # Use the same accounting for ordinary functions and nested helpers.
        self._visit_callable(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Record an asynchronous callable and then inspect nested callables.

        Args:
            node: Asynchronous function definition to record and traverse.
        """

        # Async functions have the same code budget as synchronous functions.
        self._visit_callable(node)

    def _visit_callable(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Count one callable's code within its decorator-inclusive source span.

        Args:
            node: Function definition whose full decorated source span is counted.
        """

        # Include decorators and nested definitions in the enclosing code budget.
        starts = [node.lineno, *(item.lineno for item in node.decorator_list)]
        start = min(starts)
        end = node.end_lineno
        if end is None:
            raise CheckError(f"cannot determine callable extent: {node.name}")
        qualified = ".".join((*self._scope, node.name))
        source = "\n".join(self._lines[start - 1 : end])
        count = len(self._code_lines.intersection(range(start, end + 1)))
        self.surfaces.append(CallableSurface(qualified, count, source))
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()


def _git(*args: str) -> bytes:
    """Run Git in the current repository and return its raw output.

    Args:
        args: Ordered arguments passed to Git in the current repository.

    Returns:
        Raw standard-output bytes from the successful Git command.
    """

    # Ask Git for authoritative state and keep command failures visible.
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
    """Resolve an explicit comparison value to exactly one commit object.

    Args:
        revision: Caller-supplied Git revision that must identify one commit.

    Returns:
        The single resolved commit object identifier.
    """

    # Resolve the caller's fixed baseline before inspecting any changes.
    resolved = _git("rev-parse", "--verify", f"{revision}^{{commit}}")
    lines = resolved.decode().splitlines()
    if len(lines) != 1:
        raise CheckError(f"comparison revision does not name one commit: {revision}")
    return lines[0]


def _changed_files(revision: str) -> tuple[ChangedFile, ...]:
    """Return rename-aware tracked and ignored-aware untracked final files.

    Args:
        revision: Fixed commit against which tracked final-tree changes are compared.

    Returns:
        Path-sorted added, modified, and renamed final files, including nonignored untracked files.
    """

    # Combine tracked changes and untracked files into one final-tree inventory.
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


def _file_lines(path: Path) -> int:
    """Count code rows in executables and physical rows in other files.

    Args:
        path: Final-tree file, symbolic link, or submodule path to count.

    Returns:
        Applicable line count: code rows for source, physical rows for text, zero for binary artifacts, or the link/submodule count.
    """

    # Links and submodules describe another location rather than inline code.
    if path.is_symlink():
        return len(path.readlink().as_posix().encode().splitlines()) or 1
    if path.is_dir():
        return 1
    if path.suffix in {".py", ".pyi"}:
        source = path.read_text(encoding="utf-8")
        try:
            return len(_python_code_lines(source, ast.parse(source)))
        except SyntaxError:
            # Callable validation will report the precise parsing failure later.
            return len(source.splitlines())
    content = path.read_bytes()
    # Retained binary resources have bytes to preserve, not source rows to count.
    if b"\0" in content or path.suffix.lower() in ARTIFACT_SUFFIXES:
        return 0
    if _is_executable(path, content):
        return _other_code_lines(path, content.decode("utf-8"))
    return len(content.splitlines())


def _is_executable(path: Path, content: bytes) -> bool:
    """Recognize source files by their suffix, established name, or shebang.

    Args:
        path: File whose naming convention is being inspected.
        content: Original bytes needed to recognize a script's shebang.

    Returns:
        Whether executable-source size rules apply to the file.
    """
    # Keep size accounting and minification checks on the same source inventory.
    return (
        path.suffix.lower() in {".py", ".pyi"} | EXECUTABLE_SUFFIXES
        or path.name in EXECUTABLE_NAMES
        or content.startswith(b"#!")
    )


def _other_code_lines(path: Path, source: str) -> int:
    """Count nonblank code rows while preserving quoted comment delimiters.

    Args:
        path: Executable path selecting hash or C-style comment syntax.
        source: Complete source text before comments are removed.

    Returns:
        Number of rows with non-comment source text.
    """
    # Shell-like files use hash comments; other supported sources use C syntax.
    hash_comments = path.suffix in {".sh", ".bash", ".zsh"} or (
        path.name in EXECUTABLE_NAMES or source.startswith("#!")
    )
    comments = r"\#[^\n]*" if hash_comments else r"//[^\n]*|/\*[\s\S]*?\*/"
    strings = r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`"""
    pattern = re.compile(f"(?P<string>{strings})|(?P<comment>{comments})")
    pieces = []
    previous_end = 0
    for match in pattern.finditer(source):
        pieces.append(source[previous_end : match.start()])
        pieces.append(
            match.group()
            if match.lastgroup == "string"
            else "\n" * match.group().count("\n")
        )
        previous_end = match.end()
    pieces.append(source[previous_end:])
    return sum(bool(line.strip()) for line in "".join(pieces).splitlines())


def _python_code_lines(source: str, tree: ast.AST) -> set[int]:
    """Find physical rows containing Python code rather than explanations.

    Args:
        source: Complete Python source whose rows will be counted.
        tree: Parsed source used to distinguish docstrings from string data.

    Returns:
        One-based row numbers containing at least one code token.
    """
    # Python identifies docstrings only at the start of a module or scope.
    docstrings = []
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        if ast.get_docstring(node, clean=False) is not None:
            expression = node.body[0]
            docstrings.append(
                (
                    (expression.lineno, expression.col_offset),
                    (expression.end_lineno, expression.end_col_offset),
                )
            )

    # Keep punctuation and every row of string data; ignore prose-only tokens.
    ignored = {
        tokenize.ENCODING,
        tokenize.ENDMARKER,
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
    }
    source_rows = source.splitlines()
    rows = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in ignored:
            continue
        # AST columns count bytes, including after non-ASCII identifiers.
        token_start = (
            token.start[0],
            len(source_rows[token.start[0] - 1][: token.start[1]].encode("utf-8")),
        )
        token_end = (
            token.end[0],
            len(source_rows[token.end[0] - 1][: token.end[1]].encode("utf-8")),
        )
        if any(start <= token_start and token_end <= end for start, end in docstrings):
            continue
        rows.update(range(token.start[0], token.end[0] + 1))
    return rows


def _python_callables(path: str, source: str) -> dict[str, CallableSurface]:
    """Parse Python and return unambiguous qualified callable surfaces.

    Args:
        path: Source filename used in parse and ambiguity diagnostics.
        source: Complete final Python source whose callables are inspected.

    Returns:
        Mapping from unambiguous qualified callable names to their complete source and code counts.
    """

    # Parse once so nested scopes and their docstrings share one code count.
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as error:
        location = f"line {error.lineno}" if error.lineno else "unknown line"
        raise CheckError(f"{path}: cannot parse Python source ({location})") from error
    visitor = _CallableVisitor(source.splitlines(), _python_code_lines(source, tree))
    visitor.visit(tree)
    surfaces: dict[str, CallableSurface] = {}
    for surface in visitor.surfaces:
        if surface.name in surfaces:
            raise CheckError(f"{path}: ambiguous callable name {surface.name}")
        surfaces[surface.name] = surface
    return surfaces


def _callable_failures(entry: ChangedFile) -> list[str]:
    """Check every Python callable in a changed or relocated final-tree file.

    Args:
        entry: Changed final-tree file whose complete callable set is checked.

    Returns:
        Diagnostics for Python callables exceeding the limit, empty for accepted or non-Python files.
    """

    # Check the whole final file, including unchanged functions moved with it.
    path = Path(entry.path)
    if path.suffix not in {".py", ".pyi"} or path.is_symlink() or path.is_dir():
        return []
    try:
        final_source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise CheckError(f"{entry.path}: Python source is not UTF-8") from error
    final = _python_callables(entry.path, final_source)
    failures = []
    for name, surface in final.items():
        if surface.lines > CALLABLE_LINE_LIMIT:
            failures.append(
                f"{entry.path}: callable {name} has {surface.lines} code lines "
                f"(limit {CALLABLE_LINE_LIMIT})"
            )
    return failures


def _classification_failure(entry: ChangedFile) -> str | None:
    """Return a diagnostic when changed content cannot be classified safely.

    Args:
        entry: Changed final-tree path whose content kind must be recognized.

    Returns:
        Unclassified-text diagnostic, or None when the content is recognized or exempt.
    """

    # Recognize supported content before attempting a meaningful size verdict.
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
    """Reject executable lines dense enough to conceal physical complexity.

    Args:
        entry: Changed file checked for compressed executable source rows.

    Returns:
        First executable encoding or minification diagnostic, or None.
    """

    # Reject compressed executable rows that would conceal their complexity.
    path = Path(entry.path)
    if path.is_symlink() or path.is_dir():
        return None
    content = path.read_bytes()
    suffix = path.suffix.lower()
    if not _is_executable(path, content):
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
    """Reject executable syntax embedded in nominal structured data.

    Args:
        entry: Changed nominal structured-data file checked for executable syntax.

    Returns:
        First disguised-source diagnostic, or None when no executable signature is found.
    """

    # Keep nominal data files from becoming a hiding place for executable code.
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
        lines = _file_lines(path)
        executable = path.is_file() and _is_executable(path, path.read_bytes())
        limit = CODE_FILE_LINE_LIMIT if executable else FILE_LINE_LIMIT
        unit = "code lines" if executable else "lines"
        approved_game_data = (
            path.parent == APPROVED_GAMES_DIRECTORY and path.suffix == ".json"
        )
        # Preserve generated locks and archived game data without exempting code.
        preserved_data = path in FILE_LENGTH_EXEMPT_DATA and not executable
        if lines > limit and not (approved_game_data or preserved_data):
            failures.append(f"{entry.path}: file has {lines} {unit} (limit {limit})")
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
            failures.extend(_callable_failures(entry))
        except CheckError as error:
            failures.append(str(error))
    if failures:
        raise CheckError("\n".join(failures))
    return changed


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        Parser requiring the fixed comparison revision.
    """

    # Require a caller-selected revision so repeated checks keep the same baseline.
    parser = argparse.ArgumentParser(
        description="Check changed files and Python callables against size limits."
    )
    parser.add_argument(
        "comparison_revision",
        help="fixed commit to compare directly with the final working tree",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the changed-size check and render concise diagnostics.

    Args:
        argv: Optional command arguments; None reads the process command line.

    Returns:
        One when validation fails, or zero after reporting a successful check.
    """

    # Turn the complete changed-tree verdict into a useful command exit status.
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
