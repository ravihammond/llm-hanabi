"""Existing WillFlame results scenarios."""

import io
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
BOT_ENGINE = (
    ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"
)

pytestmark = pytest.mark.jax


def test_run_eval_uses_external_bot_url_without_spawning_adapter(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval uses external bot url without spawning adapter.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Supply an external adapter URL and make any local process spawn fail immediately.
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def fail_spawn(*args, **kwargs):
        """Fail if the external-adapter scenario attempts to spawn a local process.

        Args:
            args: Positional arguments passed through the existing test seam.
            kwargs: Keyword arguments passed through the existing test seam.
        """

        # An externally supplied bot endpoint must never start a local adapter process.
        raise AssertionError("spawn should not be called when bot_url is provided")

    monkeypatch.setattr(eval_driver, "_spawn_adapter", fail_spawn)
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=1,
            bot_seat=0,
            score=17,
            bombed=False,
            turns=33,
        ),
    )

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=1,
        output_path=output_path,
    )

    assert result.mean == 17.0
    assert result.standard_error == 0.0
    assert result.bomb_out_rate == 0.0
    assert '"bot_seat": 0' in output_path.read_text()


def test_run_eval_writes_default_structured_results_artifact(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval writes default structured results artifact.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Leave the output path unspecified and inspect the original default artifact
    # payload.
    from willflame_interface import eval_driver

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=21,
            bombed=False,
            turns=38,
        ),
    )

    eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        level=4,
        run_seed=17,
    )

    _assert_default_results_artifact(tmp_path)


def test_run_eval_defaults_to_both_bot_seats_with_per_seat_aggregation(
    monkeypatch, tmp_path, capsys
) -> None:
    """Verify run eval defaults to both bot seats with per seat aggregation.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
        capsys: Pytest fixture capturing printed diagnostics.
    """

    # Schedule both seats with distinct score streams so the aggregate retains the
    # original weighting.
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"
    bot_seats = []
    scores_by_bot_seat = {0: [10, 14], 1: [20, 24]}

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        policy_seat = kwargs["policy_seat"]
        bot_seat = 1 - policy_seat
        bot_seats.append(bot_seat)

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=policy_seat,
            bot_seat=bot_seat,
            score=scores_by_bot_seat[bot_seat].pop(0),
            bombed=bot_seat == 1,
            turns=30 + kwargs["game_index"],
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=4,
        output_path=output_path,
    )

    assert bot_seats == [0, 0, 1, 1]
    assert result.policy_seat is None
    assert result.bot_seat is None
    assert result.completed_games == 4
    assert result.mean == 17.0
    assert result.per_seat["bot_seat_0"].completed_games == 2
    assert result.per_seat["bot_seat_0"].mean == 12.0
    assert result.per_seat["bot_seat_0"].bomb_out_rate == 0.0
    assert result.per_seat["bot_seat_1"].completed_games == 2
    assert result.per_seat["bot_seat_1"].mean == 22.0
    assert result.per_seat["bot_seat_1"].bomb_out_rate == 1.0

    data = json.loads(output_path.read_text())
    assert data["mean"] == 17.0
    assert data["per_seat"]["bot_seat_0"]["mean"] == 12.0
    assert data["per_seat"]["bot_seat_1"]["mean"] == 22.0

    stdout = capsys.readouterr().out
    assert "bot_seat 0: 2/2 mean=12.000" in stdout
    assert "bot_seat 1: 2/2 mean=22.000" in stdout


def test_run_eval_uses_each_consecutive_public_game_seed_directly(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval uses each consecutive public game seed directly.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Record the keys passed to each game to check the public consecutive seed schedule.
    from willflame_interface import eval_driver

    reset_key_data = []
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        reset_key_data.append(
            np.asarray(eval_driver.jax.random.key_data(kwargs["rng"])).tolist()
        )

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=kwargs["policy_seat"],
            bot_seat=1 - kwargs["policy_seat"],
            score=0,
            bombed=False,
            turns=0,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=3,
        run_seed=0,
        output_path=tmp_path / "results.json",
    )

    assert reset_key_data == [[0, 0], [0, 1], [0, 2]]


def test_run_eval_default_game_budget_covers_both_bot_seats(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval default game budget covers both bot seats.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Leave the game count at its default and record that both bot seats are scheduled.
    from willflame_interface import eval_driver

    bot_seats = []

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        bot_seat = 1 - kwargs["policy_seat"]
        bot_seats.append(bot_seat)

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=kwargs["policy_seat"],
            bot_seat=bot_seat,
            score=12,
            bombed=False,
            turns=20,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        output_path=tmp_path / "results.json",
    )

    assert bot_seats == [0, 1]
    assert result.requested_games == 2
    assert result.per_seat["bot_seat_0"].requested_games == 1
    assert result.per_seat["bot_seat_1"].requested_games == 1


def test_run_eval_combined_summary_uses_completed_games_after_crashes(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval combined summary uses completed games after crashes.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Exclude the original scripted crash and compare metrics over the surviving games.
    from willflame_interface import eval_driver

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    scores_by_bot_seat = {0: [(10, False), (14, True)], 1: [(24, True)]}

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        policy_seat = kwargs["policy_seat"]
        bot_seat = 1 - policy_seat
        if kwargs["game_index"] == 2:
            raise eval_driver.WillFlameGameCrash("bot adapter failed")
        score, bombed = scores_by_bot_seat[bot_seat].pop(0)

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=policy_seat,
            bot_seat=bot_seat,
            score=score,
            bombed=bombed,
            turns=20,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=4,
        output_path=tmp_path / "results.json",
    )

    assert result.crash_count == 1
    assert result.per_seat["bot_seat_0"].mean == 12.0
    assert result.per_seat["bot_seat_1"].mean == 24.0
    assert result.mean == 16.0
    assert result.bomb_out_rate == pytest.approx(2 / 3)


def test_run_eval_writes_per_seat_crashes_and_scores_to_results(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval writes per seat crashes and scores to results.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Mix completed and failed games and check their separate per-seat JSON fields.
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    scores_by_bot_seat = {0: [10, 14], 1: [24]}

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        policy_seat = kwargs["policy_seat"]
        bot_seat = 1 - policy_seat
        if kwargs["game_index"] == 2:
            raise eval_driver.WillFlameGameCrash("bot adapter failed")

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=policy_seat,
            bot_seat=bot_seat,
            score=scores_by_bot_seat[bot_seat].pop(0),
            bombed=False,
            turns=20,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=4,
        output_path=output_path,
    )

    data = json.loads(output_path.read_text())
    assert data["per_seat"]["bot_seat_0"]["crash_count"] == 0
    assert data["per_seat"]["bot_seat_0"]["scores"] == [10, 14]
    assert data["per_seat"]["bot_seat_1"]["crash_count"] == 1
    assert data["per_seat"]["bot_seat_1"]["scores"] == [24]


def test_run_eval_accepts_odd_default_game_budget_with_near_even_seat_split(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval accepts odd default game budget with near even seat split.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Use an odd game count to retain the original stable nearly balanced seat order.
    from willflame_interface import eval_driver

    bot_seats = []
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        bot_seat = 1 - kwargs["policy_seat"]
        bot_seats.append(bot_seat)

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=kwargs["policy_seat"],
            bot_seat=bot_seat,
            score=12,
            bombed=False,
            turns=20,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=3,
        output_path=tmp_path / "results.json",
    )

    assert bot_seats == [0, 0, 1]
    assert result.requested_games == 3
    assert result.completed_games == 3
    assert result.per_seat["bot_seat_0"].requested_games == 2
    assert result.per_seat["bot_seat_1"].requested_games == 1


def test_run_eval_bot_seat_option_pins_single_bot_seat(monkeypatch, tmp_path) -> None:
    """Verify run eval bot seat option pins single bot seat.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Fix the bot seat and inspect every scheduled game and its result metadata.
    from willflame_interface import eval_driver

    policy_seats = []

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        policy_seats.append(kwargs["policy_seat"])

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=kwargs["policy_seat"],
            bot_seat=1 - kwargs["policy_seat"],
            score=16,
            bombed=False,
            turns=25,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=3,
        bot_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert policy_seats == [1, 1, 1]
    assert result.policy_seat == 1
    assert result.bot_seat == 0
    assert list(result.per_seat) == ["bot_seat_0"]


def test_run_eval_excludes_bot_crash_and_continues_by_default(
    monkeypatch, tmp_path
) -> None:
    """Verify run eval excludes bot crash and continues by default.

    Args:
        monkeypatch: Pytest fixture for restoring patched dependencies.
        tmp_path: Temporary directory supplied by pytest.
    """

    # Fail one scheduled game and verify that later games still contribute to the
    # result.
    from willflame_interface import eval_driver

    calls = []
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
        """Return or raise the scheduled outcome prescribed by this scenario.

        Args:
            kwargs: Keyword arguments passed through the existing test seam.

        Returns:
            Game result prescribed for the scheduled seed and seat.
        """

        # Use the requested game index and seat to return the original scenario outcome.
        calls.append(kwargs["game_index"])
        if kwargs["game_index"] == 0:
            raise eval_driver.WillFlameGameCrash("bot adapter failed")

        return eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=11,
            bombed=False,
            turns=22,
        )

    monkeypatch.setattr(eval_driver, "_play_one_game", play_one_game)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=2,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert calls == [0, 1]
    assert result.completed_games == 1
    assert result.crash_count == 1
    assert result.mean == 11.0


def _assert_default_results_artifact(tmp_path):
    """Check the existing default artifact fields and complete game payload.

    Args:
        tmp_path: Temporary directory supplied by pytest.
    """

    # Check every original artifact field, including the complete serialized game
    # payload.
    artifacts = list((tmp_path / "willflame-results").glob("*.json"))
    assert len(artifacts) == 1

    data = json.loads(artifacts[0].read_text())
    assert data["policy_config"] == str(tmp_path / "policy.yaml")
    assert data["run_seed"] == 17
    assert data["level"] == 4
    assert data["requested_games"] == 1
    assert data["completed_games"] == 1
    assert data["mean"] == 21.0
    assert data["standard_error"] == 0.0
    assert data["bomb_out_rate"] == 0.0
    assert data["crash_count"] == 0
    assert data["per_seat"]["bot_seat_1"]["mean"] == 21.0
    assert data["per_seat"]["bot_seat_1"]["standard_error"] == 0.0
    assert data["per_seat"]["bot_seat_1"]["scores"] == [21]
    assert data["games"] == [
        {
            "game_index": 0,
            "policy_seat": 0,
            "bot_seat": 1,
            "score": 21,
            "bombed": False,
            "turns": 38,
        }
    ]
