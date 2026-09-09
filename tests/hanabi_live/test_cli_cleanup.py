from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import pytest

from hanabi_live import cli_cleanup, cli

from tests.hanabi_live.cli_test_support import _TtyStringIO


def test_interrupt_cleanup_shows_parallel_shutdown_progress(monkeypatch) -> None:
    """Interrupt cleanup shows parallel shutdown progress."""
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(cli.sys, "stderr", output)
    cleanup_can_finish = threading.Event()
    started: list[str] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            started.append("tunnel")
            cleanup_can_finish.wait(timeout=1)

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            """Release the external service."""
            started.append("willflame")
            cleanup_can_finish.wait(timeout=1)

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown."""
            started.append("stack")
            cleanup_can_finish.wait(timeout=1)

    cleanup_thread = threading.Thread(
        target=cli_cleanup._cleanup_play_session_with_shutdown_reporter,
        kwargs={
            "tunnel": FakeTunnel(),
            "willflame_runtime": FakeWillflameRuntime(),
            "stack": FakeStack(),
            "owns_stack": True,
        },
    )

    cleanup_thread.start()
    try:
        deadline = time.monotonic() + 1.0
        while len(started) < 3:
            if time.monotonic() > deadline:
                raise AssertionError(f"cleanup tasks did not all start: {started}")
            time.sleep(0.01)

        text = output.getvalue()
        assert "Shutdown" in text
        assert "Stop Cloudflare tunnel" in text
        assert "Stop Willflame bots" in text
        assert "Stop Hanabi.live stack" in text
    finally:
        cleanup_can_finish.set()
        cleanup_thread.join(timeout=1)

    assert not cleanup_thread.is_alive()


def test_shutdown_stack_avoids_services_stopped_by_parallel_tasks() -> None:
    """Shutdown stack avoids services stopped by parallel tasks."""
    stack_stop_calls: list[dict[str, bool]] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            pass

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            """Release the external service."""
            pass

    class FakeStack:
        def stop(
            self,
            *,
            include_remote_profile: bool = True,
            remove_orphans: bool = True,
        ) -> None:
            """Record external service shutdown."""
            stack_stop_calls.append(
                {
                    "include_remote_profile": include_remote_profile,
                    "remove_orphans": remove_orphans,
                }
            )

    cli_cleanup._cleanup_play_session_with_shutdown_reporter(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        owns_stack=True,
    )

    assert stack_stop_calls == [
        {"include_remote_profile": False, "remove_orphans": False}
    ]


def test_play_cleanup_stops_owned_stack_when_tunnel_shutdown_is_interrupted() -> None:
    """Play cleanup stops owned stack when tunnel shutdown is interrupted."""
    events: list[str] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            events.append("tunnel_shutdown")
            raise KeyboardInterrupt

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown."""
            events.append("stack_stopped")

    with pytest.raises(KeyboardInterrupt):
        cli_cleanup._cleanup_play_session(
            tunnel=FakeTunnel(),
            stack=FakeStack(),
            interrupted=True,
            owns_stack=True,
        )

    assert events == ["tunnel_shutdown", "stack_stopped"]


def test_play_cleanup_stops_owned_stack_after_normal_completion() -> None:
    """Play cleanup stops owned stack after normal completion."""
    events: list[object] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            events.append("tunnel_shutdown")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            """Release the external service."""
            events.append("willflame_shutdown")

    class FakeStack:
        def stop(self, **kwargs: object) -> None:
            """Record external service shutdown."""
            events.append(("stack_stopped", kwargs))

    cli_cleanup._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=False,
        owns_stack=True,
    )

    assert events == [
        "tunnel_shutdown",
        "willflame_shutdown",
        (
            "stack_stopped",
            {"include_remote_profile": False, "remove_orphans": False},
        ),
    ]


def test_willflame_start_failure_shuts_remote_access_and_owned_stack(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Willflame start failure shuts remote access and owned stack."""
    events: list[object] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            events.append("tunnel_shutdown")

    class FakeStack:
        def stop(self, **kwargs: object) -> None:
            """Record external service shutdown."""
            events.append(("stack_stopped", kwargs))

    def fail_willflame_start(*_args, **_kwargs):
        """Fail willflame start."""
        raise RuntimeError("willflame failed")

    monkeypatch.setattr(
        cli,
        "_start_willflame_runtime_for_session",
        fail_willflame_start,
    )
    args = cli.argparse.Namespace(profile=False)

    with pytest.raises(RuntimeError, match="willflame failed"):
        cli._start_willflame_runtime_with_session_cleanup(
            args,
            control_client=object(),
            session_id="single_game_1",
            payload={},
            replay_dir=tmp_path,
            tunnel=FakeTunnel(),
            stack=FakeStack(),
            owns_stack=True,
        )

    assert events == [
        "tunnel_shutdown",
        (
            "stack_stopped",
            {"include_remote_profile": False, "remove_orphans": True},
        ),
    ]


def test_play_cleanup_starts_owned_shutdown_tasks_concurrently(monkeypatch) -> None:
    """Play cleanup starts owned shutdown tasks concurrently."""
    output = io.StringIO()
    lock = threading.Lock()
    all_started = threading.Event()
    started: list[str] = []
    completed: list[str] = []
    timed_out: list[str] = []

    def shutdown_action(name: str) -> None:
        """Shutdown action."""
        with lock:
            started.append(name)
            if len(started) == 3:
                all_started.set()
        if not all_started.wait(timeout=1):
            with lock:
                timed_out.append(name)
        with lock:
            completed.append(name)

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            shutdown_action("tunnel")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            """Release the external service."""
            shutdown_action("willflame")

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown."""
            shutdown_action("stack")

    monkeypatch.setattr(cli.sys, "stderr", output)

    cli_cleanup._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=True,
        owns_stack=True,
    )

    assert timed_out == []
    assert sorted(started) == ["stack", "tunnel", "willflame"]
    assert sorted(completed) == ["stack", "tunnel", "willflame"]


def test_play_cleanup_interactive_output_animates_shutdown_rows(
    monkeypatch,
) -> None:
    """Play cleanup interactive output animates shutdown rows."""
    output = _TtyStringIO()
    lock = threading.Lock()
    all_started = threading.Event()
    release = threading.Event()
    started: list[str] = []

    def shutdown_action(name: str) -> None:
        """Shutdown action."""
        with lock:
            started.append(name)
            if len(started) == 3:
                all_started.set()
        assert all_started.wait(timeout=1)
        assert release.wait(timeout=1)

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            shutdown_action("tunnel")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            """Release the external service."""
            shutdown_action("willflame")

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown."""
            shutdown_action("stack")

    def release_after_all_started() -> None:
        """Release after all started."""
        assert all_started.wait(timeout=1)
        release.set()

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(cli.sys, "stderr", output)
    release_thread = threading.Thread(target=release_after_all_started)
    release_thread.start()

    cli_cleanup._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=True,
        owns_stack=True,
    )
    release_thread.join()

    text = output.getvalue()
    assert "Stop Cloudflare tunnel" in text
    assert "Stop Willflame bots" in text
    assert "Stop Hanabi.live stack" in text
    assert "\033[" in text
    assert "\033[2K" in text
    assert "\033[32mOK\033[0m Stop Cloudflare tunnel" in text
    assert "\033[32mOK\033[0m Stop Willflame bots" in text
    assert "\033[32mOK\033[0m Stop Hanabi.live stack" in text


def test_play_cleanup_reports_and_stops_all_owned_services(monkeypatch) -> None:
    """Play cleanup reports and stops all owned services."""
    output = io.StringIO()
    events: list[str] = []

    class FakeTunnel:
        def shutdown(self) -> None:
            """Release the external service."""
            events.append("tunnel_shutdown")

    class FakeWillflameRuntime:
        def shutdown(self) -> None:
            """Release the external service."""
            events.append("willflame_shutdown")

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown."""
            events.append("stack_stopped")

    monkeypatch.setattr(cli.sys, "stderr", output)

    cli_cleanup._cleanup_play_session(
        tunnel=FakeTunnel(),
        willflame_runtime=FakeWillflameRuntime(),
        stack=FakeStack(),
        interrupted=True,
        owns_stack=True,
    )

    assert events == [
        "tunnel_shutdown",
        "willflame_shutdown",
        "stack_stopped",
    ]
    text = output.getvalue()
    assert "Shutdown" in text
    assert "  OK Stop Cloudflare tunnel   stopped" in text
    assert "  OK Stop Willflame bots      stopped" in text
    assert "  OK Stop Hanabi.live stack   stopped" in text
