"""Exercise numeric report order through the verify-hgroup CLI."""

import json
from pathlib import Path

import tests.src.rl.hgroup_verifier.approved_verifier_test_support as cases
from rl.cli.verify_hgroup import main
from rl.hgroup_verifier import command


def test_games_print_in_player_then_numeric_seed_order(tmp_path, monkeypatch, capsys):
    """Keep same-seed games, runtime reuse and error reporting in the ordered run."""
    names = [
        "2-2-5.json",
        "2-2-6.json",
        "10-2.json",
        "1-3.json",
        "12-3.json",
        "0-4.json",
        "0-5.json",
    ]
    for name in reversed(names):
        seed, players, *actions = map(int, Path(name).stem.split("-"))
        game = {
            **cases.game_identity(cases.FakeRuntime(players, seed)),
            "actions": actions,
            "boundaries": [cases.boundary(i, players) for i in range(len(actions) + 1)],
            "extra_field": True,
        }
        (tmp_path / name).write_text(json.dumps(game))
    (tmp_path / "unrecognized.json").touch()
    monkeypatch.setattr(command, "GAMES_DIRECTORY", tmp_path)
    runtimes = cases.install_fake_replay(monkeypatch)

    assert main(["--ignore-fields", "extra_field"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.endswith(".json")] == names + [
        "unrecognized.json"
    ]
    assert (
        lines[-1] == "FAIL  7 games passed · 1 failed · 0 differences · 1 replay errors"
    )
    assert runtimes == [(2, 2), (3, 1), (4, 0), (5, 0)]
