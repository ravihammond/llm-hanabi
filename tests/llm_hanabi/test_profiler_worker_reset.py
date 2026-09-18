"""Exercise retained-worker resets through the real local client protocol."""

from contextlib import contextmanager
import queue
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest

from obl.obl_train.hsm_profiler import client, worker
from obl.obl_train.hsm_profiler.configuration import parse_args


def _report(seed, turn=0, generation=0):
    """Build a fake computation result distinguishing equal turns across resets.

    Args:
        seed: Game seed reported by the fake runtime.
        turn: Completed action count.
        generation: Number of resets applied by that runtime.

    Returns:
        An ordinary report envelope with distinguishable fake result values.
    """
    # The worker must preserve this envelope without adding transport metadata.
    return {
        "text": str(seed),
        "document": {"result": {"turn": turn, "seed": seed, "generation": generation}},
    }


def _background(operation):
    """Start a blocking public request and retain its eventual return or failure.

    Args:
        operation: Public client operation to execute in a background thread.

    Returns:
        A queue holding its result or ordinary exception.
    """
    # The fixture closes every connection before a failed test can leave a waiter.
    outcomes = queue.Queue()

    def run():
        """Deliver an ordinary request outcome to the asserting thread."""
        # Exceptions are part of the public client contract being tested.
        try:
            outcomes.put(operation())
        except Exception as error:
            outcomes.put(error)

    threading.Thread(target=run, daemon=True).start()
    return outcomes


def _reply(config, address, attempt):
    """Bound a test's wait without changing ordinary report socket timeouts.

    Args:
        config: Ordinary requested boundary configuration.
        address: Running local worker address.
        attempt: Frozen attempt identity, or None to use the client environment.

    Returns:
        The unmodified public client report.
    """
    # A regression fails promptly while production report requests may wait freely.
    result = _background(
        lambda: client.request_report(config, address, attempt_id=attempt)
    ).get(timeout=3)
    if isinstance(result, Exception):
        raise result
    return result


class _Runtime:
    """Fake only the external calculation boundary, retaining real worker IPC."""

    def __init__(self):
        """Keep event gates and one reusable compiled-operation token."""
        # Gates hold deterministic startup or inspection windows for reset races.
        self.compiled = object()
        self.seed, self.generation, self.played_actions = 0, 0, ()
        self.calls = []
        self.startup_entered, self.startup_release = (
            threading.Event(),
            threading.Event(),
        )
        self.inspect_entered, self.inspect_release = (
            threading.Event(),
            threading.Event(),
        )
        self.startup_release.set()
        self.inspect_release.set()
        self.fail_old_inspection = False

    def initialize(self, config):
        """Wait at startup before returning the original opening report.

        Args:
            config: Original worker configuration captured before compilation.

        Returns:
            This retained runtime and its initial fake boundary report.
        """
        # Resets must acknowledge while startup still holds its original config.
        self.startup_entered.set()
        assert self.startup_release.wait(5)
        self.seed = config.seed
        return self, _report(config.seed)

    def reset(self, seed):
        """Replace game history while retaining the compiled-operation token.

        Args:
            seed: Latest accepted replacement seed.
        """
        # Record the actual mutation owner independently of worker internals.
        self.calls.append(("reset", seed, threading.get_ident()))
        self.seed, self.played_actions = seed, ()
        self.generation += 1

    def advance(self, action):
        """Advance one action under the same retained calculation owner.

        Args:
            action: Canonical action requested by the current attempt.
        """
        # Public requests supply the complete prefix; the owner advances once.
        self.calls.append(("advance", action, threading.get_ident()))
        self.played_actions += (action,)

    def inspect(self):
        """Hold an old report if requested, then return exact current fake facts.

        Returns:
            A fake host report for the retained runtime's present game.
        """
        # An old in-flight inspection cannot mutate concurrently with reset.
        self.calls.append(("inspect", self.seed, threading.get_ident()))
        if self.generation == 0 and self.played_actions:
            self.inspect_entered.set()
            assert self.inspect_release.wait(5)
            if self.fail_old_inspection:
                raise ValueError("superseded inspection failed")
        return _report(self.seed, len(self.played_actions), self.generation)


@contextmanager
def _running_worker(monkeypatch, attempt=None, *, hold_startup=False):
    """Run the real request/calculation threads with only computation replaced.

    Args:
        monkeypatch: Isolated environment and external computation substitutes.
        attempt: Initial inherited worker identity, or legacy standalone None.
        hold_startup: Whether startup must await the test's explicit release.

    Yields:
        Worker socket address and the fake external runtime.
    """
    # Tests communicate exclusively through public clients after fixture startup.
    monkeypatch.delenv(client.ATTEMPT_ENVIRONMENT, raising=False)
    if attempt is not None:
        monkeypatch.setenv(client.ATTEMPT_ENVIRONMENT, attempt)
    runtime = _Runtime()
    if hold_startup:
        runtime.startup_release.clear()
    monkeypatch.setattr(
        worker,
        "WorkerStartup",
        lambda: SimpleNamespace(initialize=runtime.initialize, finish=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "obl.obl_train.conventions.h_group.profiler.presentation",
        SimpleNamespace(boundary_result=lambda report: report),
    )
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        address = str(Path(directory) / "worker.sock")
        config = parse_args(["--serve", "--socket", address])
        with worker._WorkerServer(config) as server:
            listener = threading.Thread(target=server.serve_forever, daemon=True)
            owner = threading.Thread(target=server.calculate, daemon=True)
            listener.start()
            owner.start()
            try:
                yield address, runtime
            finally:
                runtime.startup_release.set()
                runtime.inspect_release.set()
                server.history.close()
                server.shutdown()
                listener.join(timeout=2)
                owner.join(timeout=2)
                assert not listener.is_alive() and not owner.is_alive()


def test_legacy_and_attempt_clients_preserve_report_envelope(monkeypatch):
    """Transition from legacy standalone clients to scoped clients on one socket.

    Args:
        monkeypatch: Isolated initial worker and subsequent client environment.
    """
    # Legacy reports stay raw until an explicit reset establishes attempt ownership.
    with _running_worker(monkeypatch) as (address, runtime):
        initial = parse_args(["--inspect-boundary"])
        assert _reply(initial, address, None) == _report(0)
        acknowledged = client.request_reset(
            address, attempt_id="second", game_seed=9, num_players=5
        )
        assert acknowledged == {
            "operation": "reset",
            "attempt_id": "second",
            "accepted": True,
        }
        monkeypatch.setenv(client.ATTEMPT_ENVIRONMENT, "second")
        request = parse_args(["--inspect-boundary", "--seed", "9"])
        assert _reply(request, address, None) == _report(9, generation=1)
        with pytest.raises(RuntimeError, match="attempt"):
            _reply(request, address, "first")
        monkeypatch.delenv(client.ATTEMPT_ENVIRONMENT)
        with pytest.raises(RuntimeError, match="attempt"):
            _reply(request, address, None)


@pytest.mark.parametrize(
    "attempt,seed,players",
    (
        ("", 9, 5),
        ("next", -1, 5),
        ("next", True, 5),
        ("next", 2**32, 5),
        ("next", 9, 4),
        (None, 9, 5),
        ("first", 9, 5),
    ),
)
def test_rejected_reset_preserves_current_report(monkeypatch, attempt, seed, players):
    """Reject invalid coordinates and conflicting repeated IDs without state loss.

    Args:
        monkeypatch: Isolated initial worker attempt.
        attempt: Proposed attempt identity.
        seed: Proposed public seed.
        players: Proposed topology.
    """
    # A failed public reset leaves the existing game and completed report intact.
    with _running_worker(monkeypatch, "first") as (address, runtime):
        request = parse_args(["--inspect-boundary"])
        before = _reply(request, address, "first")
        with pytest.raises(RuntimeError):
            client.request_reset(
                address, attempt_id=attempt, game_seed=seed, num_players=players
            )
        assert _reply(request, address, "first") == before
        assert runtime.generation == 0


def test_latest_startup_reset_acknowledges_and_is_idempotent(monkeypatch):
    """Acknowledge queued resets before compilation and reuse one warmed runtime.

    Args:
        monkeypatch: Isolated initial attempt and external startup boundary.
    """
    # The calculation owner cannot progress until both acknowledgements return.
    with _running_worker(monkeypatch, "first", hold_startup=True) as (address, runtime):
        assert runtime.startup_entered.wait(2)
        compiled = runtime.compiled
        for attempt, seed in (("second", 1), ("third", 2), ("third", 2)):
            assert client.request_reset(
                address, attempt_id=attempt, game_seed=seed, num_players=5
            )["accepted"]
        runtime.startup_release.set()
        request = parse_args(["--inspect-boundary", "--seed", "2"])
        result = _reply(request, address, "third")
        client.request_reset(address, attempt_id="third", game_seed=2, num_players=5)
        assert _reply(request, address, "third") == result == _report(2, generation=1)
        assert runtime.compiled is compiled
        assert [call[:2] for call in runtime.calls] == [("reset", 2), ("inspect", 2)]
        assert len({call[2] for call in runtime.calls}) == 1


@pytest.mark.parametrize(
    "reuse_identity,fail_old", ((False, False), (True, False), (False, True))
)
def test_reset_supersedes_inflight_request_and_publication(
    monkeypatch, capsys, reuse_identity, fail_old
):
    """Discard superseded results or errors while retaining one calculation owner.

    Args:
        monkeypatch: Isolated worker identity and computation boundary.
        capsys: Readiness output captured across both worker threads.
        reuse_identity: Whether the newest reset reuses the old identity string.
        fail_old: Whether the superseded inspection raises instead of returning.
    """
    # Hold an accepted old prefix inside inspection before sending the reset.
    with _running_worker(monkeypatch, "first") as (address, runtime):
        runtime.inspect_release.clear()
        runtime.fail_old_inspection = fail_old
        request = parse_args(
            ["--inspect-boundary", "--preset-actions", "1", "--turn", "1"]
        )
        old = _background(
            lambda: client.request_report(request, address, attempt_id="first")
        )
        assert runtime.inspect_entered.wait(2)
        client.request_reset(address, attempt_id="second", game_seed=9, num_players=5)
        attempt, seed = "second", 9
        if reuse_identity:
            client.request_reset(
                address, attempt_id="first", game_seed=0, num_players=5
            )
            attempt, seed = "first", 0
        error = old.get(timeout=2)
        assert isinstance(error, RuntimeError) and "attempt" in str(error)
        runtime.inspect_release.set()
        opening = parse_args(["--inspect-boundary", "--seed", str(seed)])
        assert _reply(opening, address, attempt) == _report(seed, generation=1)
        output = capsys.readouterr()
        assert "Profiler boundary 1 ready." not in output.out
        assert "Traceback" not in output.err
        following = parse_args(
            [
                "--inspect-boundary",
                "--seed",
                str(seed),
                "--preset-actions",
                "2",
                "--turn",
                "1",
            ]
        )
        assert _reply(following, address, attempt) == _report(seed, 1, 1)
        assert len({call[2] for call in runtime.calls}) == 1
