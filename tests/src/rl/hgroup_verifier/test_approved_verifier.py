"""Keep approved replay verification exact, isolated, and read-only."""

import io
import json
import sys

import pytest

from tests.src.rl.hgroup_verifier.approved_verifier_test_support import (
    install_memory_game_files,
)


@pytest.fixture(autouse=True)
def memory_game_files(tmp_path, monkeypatch):
    """Run approved-file fixtures without creating or modifying JSON files.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Install virtual JSON files before exercising the verifier’s ordinary discovery and
    # read paths.
    install_memory_game_files(monkeypatch, tmp_path)


def _generated_trajectories() -> list[dict]:
    """Produce two temporary fixture trajectories using the shared seeded engine.

    Returns:
        Complete semantic documents for divergent seed-zero two-player games.
    """
    from rl.hsm_profiler import capture
    from rl.hsm_profiler.configuration import (
        parse_args,
    )
    from rl.hsm_profiler.runtime import (
        BoundaryRuntime,
    )

    # Capture both branches with one reusable runtime; these are not user approvals.
    config = parse_args(["--inspect-boundary", "--num-players", "2"])
    runtime = BoundaryRuntime(config, measure=False)
    documents = []
    for action in (5, 6):
        runtime.reset(0)
        documents.append(
            {
                **capture.game_identity(runtime),
                "actions": [action],
                "boundaries": [
                    snapshot
                    for snapshot, _ in capture.replay_boundaries(runtime, (action,))
                ],
            }
        )
    return documents


def _count_runtime_creation(monkeypatch) -> list:
    """Observe production runtime construction without replacing its calculations.

    Args:
        monkeypatch: Scoped substitution of the engine construction boundary.

    Returns:
        The mutable record of actual topology and seed construction requests.
    """
    from rl.hgroup_verifier import command as verify

    # Wrap only construction; every replay still uses the real shared engine.
    original = verify._new_runtime
    calls = []

    def create_runtime(num_players, game_seed):
        """Construct the requested real runtime and record its coordinates.

        Args:
            num_players: Fixed topology requested by the verifier.
            game_seed: Seed for the first actual game.

        Returns:
            The unmodified production runtime.
        """
        # The second trajectory must reuse this first constructed runtime.
        calls.append((num_players, game_seed))
        return original(num_players, game_seed)

    monkeypatch.setattr(verify, "_new_runtime", create_runtime)
    return calls


def test_empty_approved_suite_succeeds_without_loading_the_hsm(tmp_path, monkeypatch):
    """Report missing reviewed coverage without initializing a game.

    Args:
        tmp_path: Empty directory standing in for approved games.
        monkeypatch: Reject loading a semantic engine for an empty suite.
    """
    from rl.hgroup_verifier import command as verify

    # An empty corpus needs no compilation and must not imply reviewed coverage.
    monkeypatch.setitem(sys.modules, "jax", None)
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 0
    assert output.getvalue().strip() == "0 approved games — no reviewed coverage yet"


def test_malformed_games_fail_individually_without_stopping_discovery(
    tmp_path,
):
    """Report every malformed game and return an overall failure.

    Args:
        tmp_path: Isolated corpus containing two unreadable game documents.
    """
    from rl.hgroup_verifier import command as verify

    # Both files must be visited even though the first is not parseable JSON.
    for name in ("first.json", "second.json"):
        (tmp_path / name).write_text("{ broken JSON", encoding="utf-8")
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    text = output.getvalue()
    assert "first.json" in text and "second.json" in text
    assert "0 games passed · 2 failed · 0 differences" in text


@pytest.mark.jax
def test_seeded_round_trip_catches_layout_semantic_and_selected_regressions(
    tmp_path,
    monkeypatch,
):
    """Check divergent real games with one runtime and literal altered expectations.

    Args:
        tmp_path: Isolated storage for infrastructure fixtures.
        monkeypatch: Observe runtime reuse through the production factory.
    """
    from rl.hgroup_verifier import command as verify

    # Keep the first captured branch correct and deliberately corrupt the second.
    healthy, changed = _generated_trajectories()
    changed["deck_order"].reverse()
    changed["seat_order"].reverse()
    assert changed["boundaries"][0]["actions"][6]["follows"] is False
    changed["boundaries"][0]["actions"][6]["follows"] = True
    changed["boundaries"][1]["hands"][0]["cards"][0]["meanings"]["play"] = ["R1"]
    for document in (healthy, changed):
        path = tmp_path / f"0-2-{document['actions'][0]}.json"
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    # Fresh actual values must expose both layout drift and training-path drift.
    calls = _count_runtime_creation(monkeypatch)
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    text = output.getvalue()
    assert "PASS · seed 0 · 2 players · 0 differences\n0-2-5.json" in text
    assert "FAIL · seed 0 · 2 players · 5 differences\n0-2-6.json" in text
    for field in (
        "Deck order",
        "Seat order",
        "Play meaning",
        "Selected action:",
    ):
        assert field in text
    assert "Alice’s turn" in text
    assert "1 games passed · 1 failed · 5 differences" in text
    assert calls == [(2, 0)]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
