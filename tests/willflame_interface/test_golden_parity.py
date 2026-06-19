import json
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

from willflame_interface.bridge import (
    ACTION_END,
    HandOrderTracker,
    bot_deck_to_pairs,
    bot_action_to_jax,
    fireworks_score,
)
from willflame_interface.client import WillFlameClient

pytestmark = [pytest.mark.willflame, pytest.mark.jax]

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "src" / "willflame_interface" / "server.js"
BOT_ENGINE = ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"


def _require_toolchain() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for WillFlame parity tests.")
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _fixed_deck() -> list[dict[str, int]]:
    counts = {1: 3, 2: 2, 3: 2, 4: 2, 5: 1}
    deck = []
    for rank, count in counts.items():
        for suit in range(5):
            deck.extend({"suitIndex": suit, "rank": rank} for _ in range(count))
    return deck


def _native_self_play(deck: list[dict[str, int]]) -> dict:
    result = subprocess.run(
        [
            "node",
            "--experimental-strip-types",
            str(SERVER),
            "--native-self-play",
        ],
        input=json.dumps(
            {
                "deck": deck,
                "players": ["Alice", "Bob"],
                "convention": "HGroup",
                "level": 1,
            }
        ),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return json.loads(result.stdout)


def _start_server(port: int) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            "node",
            "--experimental-strip-types",
            str(SERVER),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_server(port: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise TimeoutError(f"WillFlame adapter did not listen on port {port}.")


def _replay_adapter_for_seat(
    *,
    port: int,
    deck: list[dict[str, int]],
    actions: list[dict[str, int]],
    native_score: int,
    bot_seat: int,
) -> None:
    import jax.numpy as jnp
    from jaxmarl.environments.hanabi.hanabi import HanabiEnv

    env = HanabiEnv(num_agents=2, shuffle_player_order=False)
    _, state = env.reset_from_deck_of_pairs(jnp.asarray(bot_deck_to_pairs(deck)))
    tracker = HandOrderTracker(deck_size=len(deck))
    last_response = None
    with WillFlameClient(f"ws://127.0.0.1:{port}") as client:
        client.start_game(
            deck=deck,
            players=["Alice", "Bob"],
            bot_seat=bot_seat,
            convention="HGroup",
            level=1,
        )
        for turn, expected in enumerate(actions):
            actor = turn % 2
            if expected["type"] == ACTION_END:
                break

            if actor == bot_seat:
                response = client.request_action()
                assert response == expected

            jax_action = bot_action_to_jax(expected, actor=actor, tracker=tracker)
            _, state, _, _, _ = env.step_env(
                None,
                state,
                {
                    "agent_0": jax_action if actor == 0 else env.num_moves - 1,
                    "agent_1": jax_action if actor == 1 else env.num_moves - 1,
                },
            )

            last_response = client.notify_action(actor=actor, action=expected)
            tracker.apply_bot_action(actor=actor, action=expected)

    assert last_response is not None
    assert last_response["score"] == native_score
    # Compare the fireworks total, not state.score: JAXMARL applies a bomb-out
    # rule that zeroes state.score once all life tokens are lost, whereas native
    # WillFlame self-play reports the cards actually stacked. The parity gate
    # checks that the bridge reproduces the same stacked fireworks.
    assert fireworks_score(state.fireworks) == native_score


def test_adapter_reproduces_native_self_play_actions_and_score() -> None:
    _require_toolchain()
    deck = _fixed_deck()
    native = _native_self_play(deck)
    port = _free_port()
    server = _start_server(port)
    try:
        _wait_for_server(port)
        for bot_seat in (0, 1):
            _replay_adapter_for_seat(
                port=port,
                deck=deck,
                actions=native["actions"],
                native_score=native["score"],
                bot_seat=bot_seat,
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
