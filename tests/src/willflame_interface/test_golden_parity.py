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

ROOT = Path(__file__).resolve().parents[3]
SERVER = ROOT / "src" / "willflame_interface" / "server.js"
BOT_ENGINE = ROOT / "third_party" / "willflame-bot" / "src" / "conventions" / "h-group.js"


def _require_toolchain() -> None:
    """Skip parity execution unless the required Node and bot source exist."""

    # Check the external runtime and checked-out engine before starting subprocesses.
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
    """Reserve an available loopback port for the test server.

    Returns:
        The ephemeral port allocated by the operating system.
    """

    # Bind temporarily so the server can use an available local endpoint.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _fixed_deck() -> list[dict[str, int]]:
    """Construct the fixed standard deck shared by both replay paths.

    Returns:
        Cards in the deterministic native-engine deck order.
    """

    # Emit each rank and suit with the standard Hanabi multiplicity.
    counts = {1: 3, 2: 2, 3: 2, 4: 2, 5: 1}
    deck = []
    for rank, count in counts.items():
        for suit in range(5):
            deck.extend({"suitIndex": suit, "rank": rank} for _ in range(count))
    return deck


def _native_self_play(deck: list[dict[str, int]]) -> dict:
    """Record native self-play actions for the fixed parity deck.

    Args:
        deck: Ordered card records supplied to the native engine.

    Returns:
        Native action trace and final score.
    """

    # Run the same deck through the vendored engine and parse its report.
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
    """Start the WebSocket adapter on the requested loopback port.

    Args:
        port: Local TCP port for the adapter.

    Returns:
        The server subprocess with captured output streams.
    """

    # Keep the process handle so the test can always terminate the adapter.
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
    """Wait until the local adapter accepts a TCP connection.

    Args:
        port: Local TCP port used by the adapter.
    """

    # Probe readiness until the existing startup deadline expires.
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
    """Replay native actions and compare adapter decisions for one seat.

    Args:
        port: Local adapter port.
        deck: Ordered fixed deck shared by both engines.
        actions: Native action trace to replay.
        native_score: Expected stacked-fireworks score.
        bot_seat: Seat whose decisions are requested from the adapter.
    """

    # Advance the same physical deck and action sequence in both engine representations.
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
    """Verify both adapter seats reproduce native decisions and final score."""

    # Run the fixed deck for each seat and always clean up the server process.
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
