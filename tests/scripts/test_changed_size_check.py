"""Command-level tests for the diff-aware changed-size check."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "scripts" / "check_changed_size.py"


@pytest.mark.parametrize("count, expected_status", [(1000, 0), (1001, 1)])
def test_gitignore_is_recognized_without_exempting_its_size(
    tmp_path: Path, count: int, expected_status: int,
) -> None:
    """Recognize Git ignore rules while preserving the ordinary text limit.

    Args:
        tmp_path: Isolated directory for the checker repository.
        count: Number of physical ignore-rule lines to write.
        expected_status: Required public command exit status.
    """
    # Ignore rules describe repository packaging, but remain bounded text files.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(repository, ".gitignore", "generated/\n" * count)

    completed = _run_check(repository, base)
    assert completed.returncode == expected_status, completed.stderr
    if expected_status:
        assert ".gitignore: file has 1001 lines (limit 1000)" in completed.stderr


def test_python_size_excludes_comments_blanks_and_nested_docstrings(
    tmp_path: Path,
) -> None:
    """Accept documented code even when its physical span is very large.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
    """
    # Give each scope a long explanation, leaving only a few executable lines.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    explanation = "A useful explanation.\n" * 300
    source = (
        f'"""{explanation}"""\n'
        "# An introductory comment.\n"
        + "def outer():\n"
        + f'    """{explanation}"""\n'
        + "    # Explain the inner step.\n" * 100
        + "\n" * 100
        + "    def inner():\n"
        + f'        """{explanation}"""\n'
        + "        return 1\n"
        + "    return inner()\n"
    )
    _write(repository, "src/documented.py", source)

    # The installed command must judge executable content rather than prose.
    completed = _run_check(repository, base)
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("count, expected_status", [(49, 0), (50, 1)])
def test_multiline_function_counts_each_code_row(
    tmp_path: Path,
    count: int,
    expected_status: int,
) -> None:
    """Enforce fifty code rows even when one expression spans many rows.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
        count: Code rows following the function's declaration.
        expected_status: Required CLI exit code at this boundary.
    """
    # Continuation rows count; inline comments do not erase executable content.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    source = "def values():\n    return (\n"
    source += "        1,  # a value\n" * (count - 2)
    source += "    )\n"
    _write(repository, "src/values.py", source)

    completed = _run_check(repository, base)
    assert completed.returncode == expected_status, completed.stderr
    if expected_status:
        assert "callable values has 51 code lines (limit 50)" in completed.stderr


@pytest.mark.parametrize("count, expected_status", [(800, 0), (801, 1)])
def test_python_file_limit_counts_code_rows(
    tmp_path: Path,
    count: int,
    expected_status: int,
) -> None:
    """Accept eight hundred code rows and reject the next row.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
        count: Number of executable assignments in the new file.
        expected_status: Required command exit status for that size.
    """
    # Interleaved comments and blank lines never consume the code budget.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(repository, "src/rows.py", "VALUE = 1\n# explanation\n\n" * count)
    completed = _run_check(repository, base)
    assert completed.returncode == expected_status, completed.stderr
    if expected_status:
        assert "file has 801 code lines (limit 800)" in completed.stderr


@pytest.mark.parametrize(
    "name, source",
    [
        ("tool.sh", "# explain\n\n" * 1000 + "echo '# literal'\n"),
        (
            "tool.js",
            "/* explain\n"
            + "still explain\n" * 1000
            + "*/\nconst text = '// literal';\n",
        ),
    ],
    ids=["shell", "javascript"],
)
def test_other_executable_files_exclude_comments(
    tmp_path: Path,
    name: str,
    source: str,
) -> None:
    """Apply code-row accounting to shell and C-style comment syntax.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
        name: Executable filename selecting the comment syntax.
        source: Documented executable with one meaningful row.
    """
    # Comment delimiters inside string literals remain ordinary executable data.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(repository, name, source)
    completed = _run_check(repository, base)
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("rename", [False, True], ids=["modified", "relocated"])
def test_changed_file_checks_unchanged_oversized_functions(
    tmp_path: Path,
    rename: bool,
) -> None:
    """Require complete changed and relocated code files to meet the limits.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
        rename: Whether to relocate the file instead of changing its module data.
    """
    # An untouched function is still part of the file being prepared or moved.
    source = "def unchanged():\n" + "    value = 1\n" * 50
    repository, base = _repository(tmp_path, {"original.py": source})
    if rename:
        _git(repository, "mv", "original.py", "relocated.py")
    else:
        _write(repository, "original.py", source + "MODULE_VALUE = 1\n")

    completed = _run_check(repository, base)
    assert completed.returncode == 1
    assert "callable unchanged has 51 code lines (limit 50)" in completed.stderr


def test_unicode_function_name_preserves_inline_docstring_exclusion(
    tmp_path: Path,
) -> None:
    """Translate Python's byte columns when a docstring follows a Unicode name.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
    """
    # AST columns count UTF-8 bytes while tokenizer columns count characters.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    source = 'def café(): """Explain\n' + "    details\n" * 60 + '    """; return 1\n'
    _write(repository, "unicode.py", source)
    completed = _run_check(repository, base)
    assert completed.returncode == 0, completed.stderr


def test_binary_resources_do_not_consume_a_code_line_budget(tmp_path: Path) -> None:
    """Keep retained binary assets outside code and text line limits.

    Args:
        tmp_path: Isolated directory for the command's fixture repository.
    """
    # Binary payloads have no meaningful physical source rows to constrain.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    (repository / "weights.npz").write_bytes(b"\x00\n" * 1001)
    completed = _run_check(repository, base)
    assert completed.returncode == 0, completed.stderr


def _git(repository: Path, *args: str) -> str:
    """Run Git in a fixture repository and return stripped stdout.

    Args:
        repository: Fixture Git repository used as the command working directory.
        args: Ordered arguments passed to Git.

    Returns:
        Stripped standard output from the successful Git command.
    """

    # Use a real fixture repository so CLI tests exercise Git discovery.
    completed = subprocess.run(
        ["git", *args],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _repository(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    """Create a committed Git fixture and return its fixed base revision.

    Args:
        tmp_path: Isolated parent directory supplied by pytest.
        files: Initial repository-relative filenames mapped to their UTF-8 source text.

    Returns:
        Fixture repository path and its committed starting revision.
    """

    # Commit the starting files before making the changes under test.
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "--quiet")
    _git(repository, "config", "user.email", "fixture@example.com")
    _git(repository, "config", "user.name", "Fixture")
    for relative, source in files.items():
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "-m", "fixture base")
    return repository, _git(repository, "rev-parse", "HEAD")


def _write(repository: Path, relative: str, source: str) -> None:
    """Write one final-tree fixture file.

    Args:
        repository: Fixture repository receiving the file.
        relative: Repository-relative destination path.
        source: Exact UTF-8 fixture text to write.
    """

    # Create the fixture exactly where final-tree discovery will find it.
    path = repository / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _run_check(repository: Path, revision: str) -> subprocess.CompletedProcess[str]:
    """Run the public checker command against a fixture repository.

    Args:
        repository: Fixture repository used as the checker working directory.
        revision: Fixed starting commit supplied to the public checker.

    Returns:
        Completed checker subprocess with captured text output and exit status.
    """

    # Exercise the public CLI with the same interpreter as the test process.
    return subprocess.run(
        [sys.executable, str(CHECKER), revision],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )


def _callable_fixture(value: int, *, include_added: bool) -> str:
    """Return Python source containing every required callable form.

    Args:
        value: First assignment value distinguishing the original and changed callables.
        include_added: Whether to append the extra newly introduced callable.

    Returns:
        Python fixture source containing the required callable variants.
    """

    # Cover each Python callable shape without relying on checker internals.
    def body(indent: str, count: int) -> str:
        """Build executable assignment rows at the requested indentation.

        Args:
            indent: Indentation prefix for each generated assignment row.
            count: Number of executable assignment rows to generate.

        Returns:
            Concatenated assignment rows with the requested indentation and initial value.
        """
        # Vary the first assignment so the existing callable is visibly changed.
        return "".join(
            f"{indent}value_{index} = {value if index == 0 else index}\n"
            for index in range(count)
        )

    sections = [
        "@staticmethod\ndef decorated():\n" + body("    ", 99),
        "async def async_task():\n" + body("    ", 100),
        "def outer():\n    def nested():\n" + body("        ", 100),
        "def test_scenario():\n" + body("    ", 100),
        "def generate_rows():\n    yield 0\n" + body("    ", 99),
        "class Worker:\n    def method(self):\n" + body("        ", 100),
    ]
    if include_added:
        sections.append("def added_callable():\n" + body("    ", 100))
    return "\n".join(sections)


def test_check_enumerates_every_added_modified_and_renamed_final_tree_file(
    tmp_path: Path,
) -> None:
    """All required file categories participate in the final-tree size gate.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Make each file category exceed its applicable budget, then check every diagnostic.
    oversized = "entry\n" * 1001
    repository, base = _repository(
        tmp_path,
        {
            "src/service.py": "VALUE = 1\n",
            "docs/original.md": oversized,
        },
    )
    _write(repository, "src/service.py", "VALUE = 1\n" * 1001)
    additions = {
        "tests/test_service.py": "VALUE = 1\n" * 1001,
        "scripts/tool.sh": "echo value\n" * 1001,
        "config/settings.yaml": oversized,
        "docs/design.md": oversized,
        "generated/schema.txt": oversized,
        "data/corpus.json": "[\n" + '"entry",\n' * 998 + '"entry"\n]\n',
        "src/adapters/gateway.py": "VALUE = 1\n" * 1001,
    }
    for relative, source in additions.items():
        _write(repository, relative, source)
    _git(repository, "mv", "docs/original.md", "docs/renamed.md")
    _git(repository, "add", "--all")

    completed = _run_check(repository, base)

    assert completed.returncode == 1
    diagnostics = completed.stderr
    for relative in (
        "src/service.py",
        *additions,
        "docs/renamed.md",
    ):
        executable = relative.endswith((".py", ".sh"))
        unit, limit = ("code lines", 800) if executable else ("lines", 1000)
        assert f"{relative}: file has 1001 {unit} (limit {limit})" in diagnostics


def test_check_gates_complete_changed_python_callables_of_every_form(
    tmp_path: Path,
) -> None:
    """Syntax-aware discovery includes existing and added callable variants.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Change existing callables and add a new one in the same final-tree file.
    repository, base = _repository(
        tmp_path,
        {"src/callables.py": _callable_fixture(0, include_added=False)},
    )
    _write(
        repository,
        "src/callables.py",
        _callable_fixture(1, include_added=True),
    )
    _git(repository, "add", "--all")

    completed = _run_check(repository, base)

    assert completed.returncode == 1
    for name in (
        "decorated",
        "async_task",
        "outer",
        "outer.nested",
        "test_scenario",
        "generate_rows",
        "Worker.method",
        "added_callable",
    ):
        assert f"src/callables.py: callable {name} has" in completed.stderr
        assert "code lines (limit 50)" in completed.stderr


def test_check_fails_closed_for_unparseable_or_unclassified_executable_source(
    tmp_path: Path,
) -> None:
    """Unsafe executable inputs are named instead of silently skipped.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Unrecognized content must produce an explicit failure, never a silent pass.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(repository, "scripts/broken.py", "def broken(:\n    pass\n")
    _write(
        repository,
        "artifacts/opaque.payload",
        "function concealed() { return 1; }\n",
    )
    _git(repository, "add", "--all")

    completed = _run_check(repository, base)

    assert completed.returncode == 1
    assert "scripts/broken.py: cannot parse Python source (line 1)" in completed.stderr
    assert (
        "artifacts/opaque.payload: cannot safely classify changed text"
        in completed.stderr
    )


def test_check_rejects_minified_executable_code(tmp_path: Path) -> None:
    """Executable statements cannot evade limits through physical minification.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Pack statements into one row to verify the anti-minification safeguard.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    minified = "".join(f"let value{index} = {index};" for index in range(40)) + "\n"
    _write(repository, "scripts/minified.js", minified)
    _git(repository, "add", "--all")

    completed = _run_check(repository, base)

    assert completed.returncode == 1
    assert "scripts/minified.js: minified executable code on line 1" in completed.stderr


def test_check_rejects_executable_complexity_disguised_as_nominal_data(
    tmp_path: Path,
) -> None:
    """A data suffix cannot conceal executable source from the check.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Put executable syntax in a nominal JSON field and require rejection.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(
        repository,
        "data/workload.json",
        '{"payload": "function concealed() { return 1; }"}\n',
    )
    _git(repository, "add", "--all")

    completed = _run_check(repository, base)

    assert completed.returncode == 1
    assert (
        "data/workload.json: executable code disguised as nominal data on line 1"
        in completed.stderr
    )


def test_check_classifies_json_lines_and_rejects_disguised_code(
    tmp_path: Path,
) -> None:
    """JSON Lines is nominal structured data with the existing code scan.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Accept ordinary event data before checking the same path with hidden code.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(repository, "data/events.jsonl", '{"event": "ready"}\n')

    accepted = _run_check(repository, base)

    assert accepted.returncode == 0
    assert "changed-size check passed" in accepted.stdout

    _write(
        repository,
        "data/events.jsonl",
        '{"payload": "function concealed() { return 1; }"}\n',
    )
    rejected = _run_check(repository, base)

    assert rejected.returncode == 1
    assert (
        "data/events.jsonl: executable code disguised as nominal data on line 1"
        in rejected.stderr
    )


def test_check_requires_a_revision_and_includes_untracked_final_tree_files(
    tmp_path: Path,
) -> None:
    """The caller supplies the fixed base and need not hand-stage added files.

    Args:
        tmp_path: Isolated directory used to create the checker's fixture repository.
    """

    # Leave the oversized file untracked so index-only discovery cannot pass.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(repository, "notes/untracked.txt", "entry\n" * 1001)

    missing_revision = subprocess.run(
        [sys.executable, str(CHECKER)],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    completed = _run_check(repository, base)

    assert missing_revision.returncode == 2
    assert "comparison_revision" in missing_revision.stderr
    assert completed.returncode == 1
    assert "notes/untracked.txt: file has 1001 lines (limit 1000)" in completed.stderr


@pytest.mark.parametrize(
    "relative, executable, expected_status",
    [
        ("uv.lock", False, 0),
        ("nested/uv.lock", False, 1),
        ("other.lock", False, 1),
        ("notes.txt", False, 1),
        ("uv.lock", True, 1),
    ],
)
def test_generated_lock_exception_is_limited_to_root_data(
    tmp_path: Path, relative: str, executable: bool, expected_status: int
) -> None:
    """Exempt the generated root lock while retaining other file-size gates.

    Args:
        tmp_path: Isolated temporary directory for the checker repository.
        relative: File location exercising the exception's exact scope.
        executable: Whether the file contains an executable shell script.
        expected_status: Required exit status from the public checker command.
    """
    # A generated lock may grow, but similar names and executable files may not.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    source = (
        "#!/bin/sh\n" + "echo value\n" * 1001
        if executable
        else '[[package]]\nname = "fixture"\n' * 501
    )
    _write(repository, relative, source)

    # Observe the same command used to enforce the complete changed tree.
    completed = _run_check(repository, base)
    assert completed.returncode == expected_status, completed.stderr
    if expected_status:
        assert f"{relative}: file has " in completed.stderr


@pytest.mark.parametrize(
    "relative, executable, expected_status",
    [
        ("artifacts/legacy-obl/obl_train/proxy_eval/manual_games/ippo_maxent_neg.txt", False, 0),
        ("artifacts/legacy-obl/obl_train/proxy_eval/manual_games/ippo_maxent_pos.txt", False, 0),
        ("artifacts/legacy-obl/obl_train/proxy_eval/manual_games/other.txt", False, 1),
        ("artifacts/legacy-obl/obl_train/proxy_eval/manual_games/ippo_maxent_neg.txt", True, 1),
    ],
)
def test_preserved_game_trace_exception_keeps_its_exact_scope(
    tmp_path: Path, relative: str, executable: bool, expected_status: int
) -> None:
    """Preserve archived game data without exempting other text or scripts.

    Args:
        tmp_path: Isolated temporary directory for the checker repository.
        relative: Archived trace or another file checked through the command.
        executable: Whether the file contains a shell script instead of game data.
        expected_status: Required public checker exit status.
    """
    # The two existing traces must relocate without truncation or reformatting.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    source = "#!/bin/sh\n" + "echo value\n" * 1001 if executable else "Turn: 0\n" * 1001
    _write(repository, relative, source)

    # A similarly located file or executable payload retains its size gate.
    completed = _run_check(repository, base)
    assert completed.returncode == expected_status, completed.stderr
    if expected_status:
        assert f"{relative}: file has " in completed.stderr


def test_approved_game_json_is_exempt_from_the_file_line_limit(tmp_path: Path) -> None:
    """Allow readable approved game data to exceed the code-file size limit.

    Args:
        tmp_path: Isolated temporary directory for the checker fixture repository.
    """
    # A long reviewed prefix naturally contains many more lines than code files.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(
        repository,
        "tests/rl/hgroup_verifier/approved/games/0-2.json",
        "[\n" + "  0,\n" * 1000 + "  0\n]\n",
    )

    # Exercise the normal command so discovery and content checks still run.
    completed = _run_check(repository, base)
    assert completed.returncode == 0, completed.stderr
    assert "changed-size check passed: 1 final-tree files" in completed.stdout


@pytest.mark.parametrize(
    "relative",
    [
        "data/0-2.json",
        "tests/rl/hgroup_verifier/approved/0-2.json",
        "tests/rl/hgroup_verifier/approved/games/nested/0-2.json",
        "tests/rl/hgroup_verifier/approved/games/helper.py",
    ],
)
def test_approved_data_exemption_does_not_extend_to_other_files(
    tmp_path: Path,
    relative: str,
) -> None:
    """Keep the existing file-line gate outside immediate approved game JSON.

    Args:
        tmp_path: Isolated temporary checker repository directory.
        relative: Non-exempt file whose location or suffix differs from game data.
    """
    # Neither a similar directory nor arbitrary JSON inherits the exemption.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    source = (
        "VALUE = 1\n" * 1001
        if relative.endswith(".py")
        else ("[\n" + "  0,\n" * 998 + "  0\n]\n")
    )
    _write(repository, relative, source)

    completed = _run_check(repository, base)
    assert completed.returncode == 1
    unit, limit = ("code lines", 800) if relative.endswith(".py") else ("lines", 1000)
    assert f"{relative}: file has 1001 {unit} (limit {limit})" in completed.stderr


def test_approved_game_json_still_rejects_disguised_executable_content(
    tmp_path: Path,
) -> None:
    """Keep content classification active even when approved JSON is oversized.

    Args:
        tmp_path: Isolated temporary checker repository directory.
    """
    # A game-data suffix cannot hide executable syntax behind the size exemption.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    relative = "tests/rl/hgroup_verifier/approved/games/0-2.json"
    _write(
        repository,
        relative,
        '{"payload": "function concealed() { return 1; }"}\n' + "\n" * 1001,
    )

    completed = _run_check(repository, base)
    assert completed.returncode == 1
    assert "executable code disguised as nominal data" in completed.stderr
    assert ": file has " not in completed.stderr
