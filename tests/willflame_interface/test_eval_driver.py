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

ROOT = Path(__file__).resolve().parents[2]
BOT_ENGINE = (
    ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"
)

pytestmark = pytest.mark.jax


def _require_willflame_toolchain() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for WillFlame eval smoke tests.")
    version = subprocess.run(
        [node, "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    major = int(version.removeprefix("v").split(".", maxsplit=1)[0])
    if major < 22:
        pytest.skip(f"WillFlame Bot requires Node >=22, found {version}.")
    if not BOT_ENGINE.exists():
        pytest.skip("third_party/willflame-bot is not checked out.")


@pytest.mark.willflame
@pytest.mark.jax
def test_eval_driver_smoke_runs_real_loop_and_writes_results(tmp_path) -> None:
    _require_willflame_toolchain()
    from willflame_interface import eval_driver

    params_path = (
        ROOT
        / "src"
        / "obl"
        / "obl_train"
        / "proxy_eval"
        / "bc_test_proxies"
        / "bc_proxy_1"
        / "proxy_1.safetensors"
    )
    policy_config = tmp_path / "bc_policy.yaml"
    policy_config.write_text(
        "\n".join(
            [
                "type: rl_bc",
                f"params_path: {params_path}",
                "network:",
                "  preprocessing_features: [1024]",
                "  lstm_features: [512]",
                "  postprocessing_features: [256]",
                "  dropout: 0.0",
                "  act_fn: gelu",
                "",
            ]
        )
    )
    output_path = tmp_path / "willflame-results.json"

    result = eval_driver.run_eval(
        policy_config=policy_config,
        num_games=3,
        policy_seat=0,
        level=1,
        run_seed=0,
        output_path=output_path,
    )

    assert result.completed_games == 3
    assert len(result.games) == 3
    assert all(0 <= game.score <= 25 for game in result.games)
    assert result.adapter_pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(result.adapter_pid, 0)
    assert output_path.exists()
    data = json.loads(output_path.read_text())
    assert data["policy_config"] == str(policy_config)
    assert data["run_seed"] == 0
    assert data["level"] == 1
    assert data["requested_games"] == 3
    assert data["completed_games"] == 3
    assert isinstance(data["mean"], float)
    assert isinstance(data["standard_error"], float)
    assert isinstance(data["bomb_out_rate"], float)
    assert data["crash_count"] == 0
    assert data["per_seat"]["bot_seat_1"]["scores"] == [
        game.score for game in result.games
    ]
    assert [game["score"] for game in data["games"]] == [
        game.score for game in result.games
    ]


def test_run_eval_uses_external_bot_url_without_spawning_adapter(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def fail_spawn(*args, **kwargs):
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


def test_run_eval_defaults_to_both_bot_seats_with_per_seat_aggregation(
    monkeypatch, tmp_path, capsys
) -> None:
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"
    bot_seats = []
    scores_by_bot_seat = {0: [10, 14], 1: [20, 24]}

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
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
    from willflame_interface import eval_driver

    reset_key_data = []
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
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
    from willflame_interface import eval_driver

    bot_seats = []

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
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
    from willflame_interface import eval_driver

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    scores_by_bot_seat = {0: [(10, False), (14, True)], 1: [(24, True)]}

    def play_one_game(**kwargs):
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
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    scores_by_bot_seat = {0: [10, 14], 1: [24]}

    def play_one_game(**kwargs):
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
    from willflame_interface import eval_driver

    bot_seats = []
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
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
    from willflame_interface import eval_driver

    policy_seats = []

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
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


def test_run_eval_accepts_sampled_action_selection_alias(monkeypatch, tmp_path) -> None:
    from willflame_interface import eval_driver

    captured = {}
    monkeypatch.setattr(
        eval_driver,
        "_build_policy",
        lambda policy_config, *, env, action_selection: captured.setdefault(
            "selection", action_selection
        )
        or object(),
    )
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=3,
            bombed=True,
            turns=5,
        ),
    )

    eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        action_selection="sampled",
        output_path=tmp_path / "results.json",
    )

    assert captured["selection"] == "sample"


def test_run_eval_terminates_spawned_adapter_on_game_error(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    class FakeProcess:
        def __init__(self) -> None:
            self.terminated = False
            self.killed = False

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            self.killed = True

    process = FakeProcess()
    output_path = tmp_path / "results.json"

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_driver, "_free_port", lambda: 43210)
    monkeypatch.setattr(eval_driver, "_spawn_adapter", lambda *args, **kwargs: process)
    monkeypatch.setattr(eval_driver, "_wait_for_server", lambda *args, **kwargs: None)

    def raise_from_game(*args, **kwargs):
        raise RuntimeError("game failed")

    monkeypatch.setattr(eval_driver, "_play_one_game", raise_from_game)

    with pytest.raises(RuntimeError, match="game failed"):
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            num_games=1,
            policy_seat=0,
            output_path=output_path,
        )

    assert process.terminated
    assert not process.killed
    assert not output_path.exists()


def test_run_eval_terminates_spawned_adapter_after_success(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    class FakeProcess:
        pid = 12345

        def __init__(self) -> None:
            self.terminated = False
            self.killed = False

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            self.killed = True

    process = FakeProcess()

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_driver, "_free_port", lambda: 43210)
    monkeypatch.setattr(eval_driver, "_spawn_adapter", lambda *args, **kwargs: process)
    monkeypatch.setattr(eval_driver, "_wait_for_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=13,
            bombed=False,
            turns=30,
        ),
    )

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        num_games=1,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert result.adapter_pid == 12345
    assert process.terminated
    assert not process.killed


def test_run_eval_terminates_spawned_adapter_on_startup_error(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    class FakeProcess:
        def __init__(self) -> None:
            self.terminated = False
            self.killed = False
            self.stdout = io.StringIO("adapter stdout\n")
            self.stderr = io.StringIO("adapter stderr\n")

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            self.killed = True

    process = FakeProcess()

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(eval_driver, "_free_port", lambda: 43210)
    monkeypatch.setattr(eval_driver, "_spawn_adapter", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        eval_driver,
        "_wait_for_server",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            TimeoutError("adapter did not start")
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            num_games=1,
            policy_seat=0,
        )

    assert "adapter did not start" in str(exc_info.value)
    assert "adapter stderr" in str(exc_info.value)
    assert process.terminated
    assert not process.killed


def test_run_eval_excludes_bot_crash_and_continues_by_default(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    calls = []
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())

    def play_one_game(**kwargs):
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


def test_run_eval_reports_action_context_for_bot_crash(monkeypatch, tmp_path) -> None:
    from willflame_interface import eval_driver

    class FakeState:
        terminal = False
        cur_player_idx = np.asarray([0, 1])
        fireworks = [[0]]
        out_of_lives = False

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

    class FakePolicy:
        def initialize_hidden_state(self):
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            return [0, 0], hidden_state

    class FakeClient:
        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def start_game(self, **kwargs):
            pass

        def request_action(self):
            raise eval_driver.WillFlameAdapterError("adapter returned error")

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)

    with pytest.raises(eval_driver.WillFlameGameCrash) as exc_info:
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            bot_url="ws://127.0.0.1:12345",
            num_games=1,
            policy_seat=0,
            strict=True,
        )

    message = str(exc_info.value)
    assert "game=0" in message
    assert "turn=0" in message
    assert "actor=1" in message
    assert "adapter returned error" in message


def test_run_eval_excludes_bot_action_timeout_and_continues(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    class FakeState:
        def __init__(self) -> None:
            self.terminal = False
            self.cur_player_idx = np.asarray([0, 1])
            self.fireworks = [[2]]
            self.out_of_lives = False

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

        def step_env(self, key, state, actions):
            state.terminal = True
            return {"agent_0": [0], "agent_1": [0]}, state, {}, {"__all__": False}, {}

    class FakePolicy:
        def initialize_hidden_state(self):
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            return [0, 0], hidden_state

    class FakeClient:
        attempts = 0

        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def start_game(self, **kwargs):
            pass

        def request_action(self):
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise TimeoutError("timed out in 10.0s")
            return {"type": 4, "target": 1, "value": 0}

        def notify_action(self, *, actor, action):
            return {"type": "action-applied"}

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=2,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert result.crash_count == 1
    assert result.completed_games == 1
    assert result.mean == 2.0


def test_run_eval_does_not_exclude_local_bridge_error_as_bot_crash(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    class FakeState:
        terminal = False
        cur_player_idx = np.asarray([1, 0])
        fireworks = [[0]]
        out_of_lives = False

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

    class FakePolicy:
        def initialize_hidden_state(self):
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            return [0, 0], hidden_state

    class FakeClient:
        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def start_game(self, **kwargs):
            pass

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)
    monkeypatch.setattr(
        eval_driver,
        "jax_action_to_bot",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("bridge desynchronised")
        ),
    )

    output_path = tmp_path / "results.json"
    with pytest.raises(ValueError, match="bridge desynchronised"):
        eval_driver.run_eval(
            policy_config=tmp_path / "policy.yaml",
            bot_url="ws://127.0.0.1:12345",
            num_games=1,
            policy_seat=0,
            output_path=output_path,
        )

    assert not output_path.exists()


def test_run_eval_excludes_adapter_notify_error_and_continues(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    class FakeState:
        def __init__(self) -> None:
            self.terminal = False
            self.cur_player_idx = np.asarray([1, 0])
            self.fireworks = [[1]]
            self.out_of_lives = False

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def reset(self, rng):
            return {"agent_0": [0], "agent_1": [0]}, FakeState()

        def get_legal_moves(self, state):
            return {"agent_0": [1] * self.num_moves, "agent_1": [1] * self.num_moves}

        def step_env(self, key, state, actions):
            state.terminal = True
            return {"agent_0": [0], "agent_1": [0]}, state, {}, {"__all__": False}, {}

    class FakePolicy:
        def initialize_hidden_state(self):
            return None

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            return [0, 0], hidden_state

    class FakeClient:
        attempts = 0

        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def start_game(self, **kwargs):
            pass

        def notify_action(self, *, actor, action):
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise eval_driver.WillFlameAdapterError(
                    "bot engine crashed while applying action"
                )
            return {"type": "action-applied"}

    monkeypatch.setattr(eval_driver, "HanabiEnv", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(
        eval_driver, "_build_policy", lambda *args, **kwargs: FakePolicy()
    )
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)
    monkeypatch.setattr(
        eval_driver,
        "jax_action_to_bot",
        lambda *args, **kwargs: {"type": 2, "target": 1, "value": 0},
    )

    result = eval_driver.run_eval(
        policy_config=tmp_path / "policy.yaml",
        bot_url="ws://127.0.0.1:12345",
        num_games=2,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert result.crash_count == 1
    assert result.completed_games == 1
    assert result.mean == 1.0


def test_play_one_game_ticks_policy_hidden_state_on_bot_and_policy_turns(
    monkeypatch,
) -> None:
    from willflame_interface import eval_driver

    class FakeState:
        def __init__(self, *, actor: int, terminal: bool = False) -> None:
            self.terminal = terminal
            self.cur_player_idx = np.asarray(
                [1 if seat == actor else 0 for seat in range(2)]
            )
            self.fireworks = [[1, 1]]
            self.out_of_lives = False

    class FakeEnv:
        agents = ["agent_0", "agent_1"]
        num_moves = 21

        def __init__(self) -> None:
            self.step_calls = 0
            self.actions = []

        def reset(self, rng):
            return self._obs(0), FakeState(actor=1)

        def get_legal_moves(self, state):
            return {
                "agent_0": np.ones(self.num_moves, dtype=np.int32),
                "agent_1": np.ones(self.num_moves, dtype=np.int32),
            }

        def step_env(self, key, state, actions):
            self.actions.append(actions)
            self.step_calls += 1
            if self.step_calls == 1:
                return self._obs(1), FakeState(actor=0), {}, {"__all__": False}, {}
            return (
                self._obs(2),
                FakeState(actor=0, terminal=True),
                {},
                {"__all__": True},
                {},
            )

        def _obs(self, turn: int):
            return {
                "agent_0": np.asarray([turn], dtype=np.int32),
                "agent_1": np.asarray([turn], dtype=np.int32),
            }

    class FakePolicy:
        def __init__(self) -> None:
            self.calls = []

        def initialize_hidden_state(self):
            return 0

        def act(self, obs, done, legal_moves, rng, hidden_state, eval_mode):
            self.calls.append(
                {
                    "turn": int(np.asarray(obs["agent_0"])[0]),
                    "done": done,
                    "hidden_state": hidden_state,
                    "eval_mode": eval_mode,
                }
            )
            return [10, 10], hidden_state + 1

    request_actors = []
    notified_actors = []

    class FakeClient:
        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def start_game(self, **kwargs):
            pass

        def request_action(self):
            request_actors.append(1)
            return {"type": 2, "target": 0, "value": 0}

        def notify_action(self, *, actor, action):
            notified_actors.append(actor)
            return {"type": "action-applied"}

    env = FakeEnv()
    policy = FakePolicy()

    monkeypatch.setattr(eval_driver, "WillFlameClient", FakeClient)
    monkeypatch.setattr(eval_driver, "extract_deck_order", lambda state: [(0, 0)] * 50)

    result = eval_driver._play_one_game(
        game_index=0,
        rng=eval_driver.jax.random.PRNGKey(0),
        env=env,
        policy=policy,
        bot_url="ws://127.0.0.1:12345",
        policy_seat=0,
        level=1,
        action_selection="greedy",
        verbose=False,
    )

    assert [call["turn"] for call in policy.calls] == [0, 1]
    assert [call["hidden_state"] for call in policy.calls] == [0, 1]
    assert request_actors == [1]
    assert notified_actors == [1, 0]
    assert env.actions == [
        {"agent_0": 20, "agent_1": 10},
        {"agent_0": 10, "agent_1": 20},
    ]
    assert result.turns == 2
    assert result.score == 2


def test_run_eval_writes_model_and_seed_identity_to_results(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    output_path = tmp_path / "results.json"
    checkpoint_dir = tmp_path / "checkpoint"
    seed_file = checkpoint_dir / "seed_3.safetensors"
    synthesized_policy = tmp_path / "synthesized.yaml"

    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        eval_driver, "_resolve_policy_config", lambda **kwargs: synthesized_policy
    )
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=19,
            bombed=False,
            turns=40,
        ),
    )

    eval_driver.run_eval(
        checkpoint_dir=checkpoint_dir,
        seed_file=seed_file,
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        output_path=output_path,
    )

    data = json.loads(output_path.read_text())
    assert data["policy_config"] == str(synthesized_policy)
    assert data["checkpoint_dir"] == str(checkpoint_dir)
    assert data["seed_file"] == str(seed_file)


def test_run_eval_checkpoint_source_resolves_relative_model_paths(
    monkeypatch, tmp_path
) -> None:
    from willflame_interface import eval_driver

    captured = {}
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    seed_file = checkpoint_dir / "seed_3.safetensors"
    seed_file.write_bytes(b"")

    def make_model_cfg(checkpoint_dir_arg, tmp_path_arg, params_path=None):
        captured["checkpoint_dir"] = checkpoint_dir_arg
        captured["params_path"] = params_path
        Path(tmp_path_arg).write_text("type: rl_conv\n")
        return tmp_path_arg

    fake_module = types.SimpleNamespace(make_model_cfg=make_model_cfg)
    monkeypatch.setitem(sys.modules, "run_pipeline_eval", fake_module)
    monkeypatch.setattr(eval_driver, "_ensure_proxy_eval_on_path", lambda: None)
    monkeypatch.setattr(eval_driver, "_build_policy", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        eval_driver,
        "_play_one_game",
        lambda **kwargs: eval_driver.GameResult(
            game_index=kwargs["game_index"],
            policy_seat=0,
            bot_seat=1,
            score=19,
            bombed=False,
            turns=40,
        ),
    )
    monkeypatch.chdir(tmp_path)

    eval_driver.run_eval(
        checkpoint_dir=Path("checkpoint"),
        seed_file=Path("checkpoint/seed_3.safetensors"),
        bot_url="ws://127.0.0.1:12345",
        num_games=1,
        policy_seat=0,
        output_path=tmp_path / "results.json",
    )

    assert captured["checkpoint_dir"] == checkpoint_dir.resolve()
    assert captured["params_path"] == seed_file.resolve()


def test_main_prints_summary_when_all_games_are_excluded(monkeypatch, capsys) -> None:
    from willflame_interface import eval_driver

    monkeypatch.setattr(
        eval_driver,
        "run_eval",
        lambda **kwargs: eval_driver.EvalResult(
            requested_games=1,
            completed_games=0,
            policy_seat=0,
            bot_seat=1,
            level=1,
            action_selection="greedy",
            run_seed=0,
            policy_config=str(kwargs["policy_config"]),
            checkpoint_dir=None,
            seed_file=None,
            adapter_pid=None,
            mean=None,
            standard_error=None,
            bomb_out_rate=None,
            crash_count=1,
            per_seat={},
            games=[],
        ),
    )

    eval_driver.main(
        ["--policy-config", "policy.yaml", "--bot-url", "ws://127.0.0.1:12345"]
    )

    assert "n/a +/- n/a" in capsys.readouterr().out
