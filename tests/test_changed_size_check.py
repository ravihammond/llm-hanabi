"""Command-level tests for the diff-aware changed-size check."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_changed_size.py"


def _git(repository: Path, *args: str) -> str:
    """Run Git in a fixture repository and return stripped stdout."""

    completed = subprocess.run(
        ["git", *args],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _repository(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    """Create a committed Git fixture and return its fixed base revision."""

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
    """Write one final-tree fixture file."""

    path = repository / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _run_check(repository: Path, revision: str) -> subprocess.CompletedProcess[str]:
    """Run the public checker command against a fixture repository."""

    return subprocess.run(
        [sys.executable, str(CHECKER), revision],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )


def _callable_fixture(value: int, *, include_added: bool) -> str:
    """Return Python source containing every required callable form."""

    def body(indent: str, count: int) -> str:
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
    """All required file categories participate in the final-tree size gate."""

    oversized = "entry\n" * 1001
    repository, base = _repository(
        tmp_path,
        {
            "src/service.py": "VALUE = 1\n",
            "docs/original.md": oversized,
        },
    )
    _write(repository, "src/service.py", "# production\n" * 1001)
    additions = {
        "tests/test_service.py": "# test\n" * 1001,
        "scripts/tool.sh": "# script\n" * 1001,
        "config/settings.yaml": oversized,
        "docs/design.md": oversized,
        "generated/schema.txt": oversized,
        "data/corpus.json": "[\n" + '"entry",\n' * 998 + '"entry"\n]\n',
        "src/adapters/gateway.py": "# adapter\n" * 1001,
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
        assert f"{relative}: file has 1001 lines (limit 1000)" in diagnostics


def test_check_gates_complete_changed_python_callables_of_every_form(
    tmp_path: Path,
) -> None:
    """Syntax-aware discovery includes existing and added callable variants."""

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
        assert "lines (limit 100)" in completed.stderr


def test_check_fails_closed_for_unparseable_or_unclassified_executable_source(
    tmp_path: Path,
) -> None:
    """Unsafe executable inputs are named instead of silently skipped."""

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
    """Executable statements cannot evade limits through physical minification."""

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
    """A data suffix cannot conceal executable source from the check."""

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
    """JSON Lines is nominal structured data with the existing code scan."""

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
    """The caller supplies the fixed base and need not hand-stage added files."""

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


def test_approved_game_json_is_exempt_from_the_file_line_limit(tmp_path: Path) -> None:
    """Allow readable approved game data to exceed the code-file size limit.

    Args:
        tmp_path: Isolated temporary directory for the checker fixture repository.
    """
    # A long reviewed prefix naturally contains many more lines than code files.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    _write(
        repository,
        "tests/obl/obl_train/conventions/h_group/approved/games/0-2.json",
        "[\n" + "  0,\n" * 1000 + "  0\n]\n",
    )

    # Exercise the normal command so discovery and content checks still run.
    completed = _run_check(repository, base)
    assert completed.returncode == 0, completed.stderr
    assert "changed-size check passed: 1 final-tree files" in completed.stdout


@pytest.mark.parametrize("relative", [
    "data/0-2.json",
    "tests/obl/obl_train/conventions/h_group/approved/0-2.json",
    "tests/obl/obl_train/conventions/h_group/approved/games/nested/0-2.json",
    "tests/obl/obl_train/conventions/h_group/approved/games/helper.py",
])
def test_approved_data_exemption_does_not_extend_to_other_files(
    tmp_path: Path, relative: str,
) -> None:
    """Keep the existing file-line gate outside immediate approved game JSON.

    Args:
        tmp_path: Isolated temporary checker repository directory.
        relative: Non-exempt file whose location or suffix differs from game data.
    """
    # Neither a similar directory nor arbitrary JSON inherits the exemption.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    source = "# comment\n" * 1001 if relative.endswith(".py") else (
        "[\n" + "  0,\n" * 998 + "  0\n]\n"
    )
    _write(repository, relative, source)

    completed = _run_check(repository, base)
    assert completed.returncode == 1
    assert f"{relative}: file has 1001 lines (limit 1000)" in completed.stderr


def test_approved_game_json_still_rejects_disguised_executable_content(
    tmp_path: Path,
) -> None:
    """Keep content classification active even when approved JSON is oversized.

    Args:
        tmp_path: Isolated temporary checker repository directory.
    """
    # A game-data suffix cannot hide executable syntax behind the size exemption.
    repository, base = _repository(tmp_path, {"README.md": "fixture\n"})
    relative = "tests/obl/obl_train/conventions/h_group/approved/games/0-2.json"
    _write(
        repository, relative,
        '{"payload": "function concealed() { return 1; }"}\n' + "\n" * 1001,
    )

    completed = _run_check(repository, base)
    assert completed.returncode == 1
    assert "executable code disguised as nominal data" in completed.stderr
    assert ": file has " not in completed.stderr
