"""Keep replay errors isolated while preserving earlier semantic diagnostics."""

import io
import json
import sys

import pytest

from tests.src.rl.hgroup_verifier import (
    approved_verifier_test_support as cases,
)


@pytest.fixture(autouse=True)
def memory_game_files(tmp_path, monkeypatch):
    """Run approved-file fixtures without creating or modifying JSON files.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Install the virtual JSON filesystem before the verifier error scenarios run.
    cases.install_memory_game_files(monkeypatch, tmp_path)


def test_replay_failure_preserves_earlier_mismatches_and_continues(
    tmp_path,
    monkeypatch,
) -> None:
    """Report an earlier changed belief and a later illegal action independently.

    Args:
        tmp_path: Temporary documents standing in for reviewed games.
        monkeypatch: Replace only the shared runtime generation dependency.
    """
    from rl.hgroup_verifier import command as verify

    # The first boundary differs before a later action makes this game unreplayable.
    calls = cases.install_fake_replay(monkeypatch)
    failed = cases.write_game(tmp_path, actions=(99,))
    document = json.loads(failed.read_text(encoding="utf-8"))
    document["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = ["Y2"]
    failed.write_text(json.dumps(document), encoding="utf-8")
    healthy = cases.write_game(tmp_path, seed=1)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    # Continue with the healthy game while leaving every fixture byte untouched.
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    text = output.getvalue()
    assert failed.stem in text and healthy.stem in text
    assert "Grounded" in text and "Y2" in text and "R1" in text
    assert "99" in text and "illegal" in text.lower()
    assert "PASS" in text.upper()
    assert calls == [(2, 0)]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("problem", ("malformed", "missing_boundary"))
def test_invalid_expectations_fail_without_skipping_the_next_game(
    tmp_path,
    monkeypatch,
    problem: str,
) -> None:
    """Reject malformed or incomplete approval data and keep running the suite.

    Args:
        tmp_path: Temporary approved-document directory.
        monkeypatch: Replace the shared replay dependency only.
        problem: Whether the first file is invalid JSON or lacks its boundary.
    """
    from rl.hgroup_verifier import command as verify

    # Keep a valid following game so continuation is observable in either case.
    cases.install_fake_replay(monkeypatch)
    failed = cases.write_game(tmp_path)
    if problem == "malformed":
        failed.write_text('{"num_players":', encoding="utf-8")
    else:
        document = json.loads(failed.read_text(encoding="utf-8"))
        document["boundaries"] = []
        failed.write_text(json.dumps(document), encoding="utf-8")
    healthy = cases.write_game(tmp_path, seed=1)
    before = failed.read_bytes()

    # Invalid approval data is never repaired or silently counted as passing.
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    text = output.getvalue()
    assert f"\n{failed.name}\n" in text
    if problem == "malformed":
        assert "FAIL · seed unavailable · unavailable players · 0 differences" in text
    assert f"PASS · seed 1 · 2 players · 0 differences\n{healthy.name}" in text
    assert "1 games passed" in text and "1 failed" in text
    assert failed.read_bytes() == before


def test_replay_error_explains_failure_and_continues(tmp_path, monkeypatch) -> None:
    """Include useful failure details while a later game still succeeds.

    Args:
        tmp_path: Temporary game files for an operational-error scenario.
        monkeypatch: Replace only the replay generation dependency.
    """
    from rl.hgroup_verifier import command as verify

    # A valid opening is followed by a deliberate error at the runtime boundary.
    cases.install_fake_replay(monkeypatch)
    failed = cases.write_game(tmp_path, actions=(98,))
    healthy = cases.write_game(tmp_path, seed=1)

    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    text = output.getvalue()
    assert failed.name in text
    assert "RuntimeError" in text and "synthetic engine failure" in text
    assert "boundary 0" in text
    assert "Traceback" not in text
    assert "Attempted: Alice — Unavailable action (98)" in text
    assert "Last completed boundary: 0" in text
    assert f"PASS · seed 1 · 2 players · 0 differences\n{healthy.name}" in text


def test_trajectories_share_a_runtime_without_creating_or_changing_files(
    tmp_path,
    monkeypatch,
) -> None:
    """Replay both branches of one seed using one cached generation runtime.

    Args:
        tmp_path: Temporary directory holding two independent approved branches.
        monkeypatch: Observe construction through the replay dependency seam.
    """
    from rl.hgroup_verifier import command as verify

    # Divergent legal histories keep their own expectations and canonical names.
    calls = cases.install_fake_replay(monkeypatch)
    first = cases.write_game(tmp_path, actions=(5,))
    second = cases.write_game(tmp_path, actions=(6,))
    monkeypatch.setitem(sys.modules, "jax", None)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 0
    text = output.getvalue()
    assert f"0 differences\n{first.name}" in text
    assert f"0 differences\n{second.name}" in text
    assert "2 games passed" in text and "0 differences" in text
    assert calls == [(2, 0)]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_semantic_mismatches_continue_through_later_boundaries_and_games(
    tmp_path, monkeypatch
):
    """Report both an opening regression and a later regression before moving on.

    Args:
        tmp_path: Temporary approved-document directory.
        monkeypatch: Replace only the shared generation dependency.
    """
    from rl.hgroup_verifier import command as verify

    # The first mismatch must not stop replay before the last approved boundary.
    cases.install_fake_replay(monkeypatch)
    failed = cases.write_game(tmp_path, actions=(5, 5))
    document = json.loads(failed.read_text())
    document["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = ["Y2"]
    document["boundaries"][2]["hands"][0]["cards"][0]["meanings"]["play"] = ["B1"]
    failed.write_text(json.dumps(document))
    healthy = cases.write_game(tmp_path, seed=1)

    # Both differences and the following passing game appear in the final report.
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    text = output.getvalue()
    assert "Turn 1 (boundary 0)" in text and "Turn 3 (boundary 2)" in text
    assert "Grounded" in text and "Play meaning" in text
    assert f"PASS · seed 1 · 2 players · 0 differences\n{healthy.name}" in text
    assert "1 games passed · 1 failed · 2 differences" in text
