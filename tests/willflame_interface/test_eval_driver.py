import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BOT_ENGINE = ROOT / "third_party" / "hanabi-bot" / "src" / "conventions" / "h-group.js"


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
        pytest.skip("third_party/hanabi-bot is not checked out.")


@pytest.mark.willflame
@pytest.mark.jax
def test_eval_driver_smoke_runs_real_loop_and_writes_results(tmp_path) -> None:
    _require_willflame_toolchain()
    from willflame_interface import eval_driver

    params_path = ROOT / "src" / "obl" / "obl_train" / "proxy_eval" / "bc_test_proxies" / "bc_proxy_1" / "proxy_1.safetensors"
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
        num_games=1,
        policy_seat=0,
        level=1,
        run_seed=0,
        output_path=output_path,
    )

    assert result.completed_games == 1
    assert 0 <= result.games[0].score <= 25
    assert output_path.exists()


def test_run_eval_uses_external_bot_url_without_spawning_adapter(monkeypatch, tmp_path) -> None:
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


def test_run_eval_accepts_sampled_action_selection_alias(monkeypatch, tmp_path) -> None:
    from willflame_interface import eval_driver

    captured = {}
    monkeypatch.setattr(
        eval_driver,
        "_build_policy",
        lambda policy_config, *, env, action_selection: captured.setdefault("selection", action_selection) or object(),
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
        action_selection="sampled",
    )

    assert captured["selection"] == "sample"


def test_run_eval_terminates_spawned_adapter_on_game_error(monkeypatch, tmp_path) -> None:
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
