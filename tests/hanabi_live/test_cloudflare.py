from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hanabi_live import cloudflare, timing


def _remote_compose_command(
    env_file: Path, compose_file: Path, *args: str
) -> list[str]:
    return [
        "docker",
        "compose",
        "--env-file",
        str(env_file),
        "-f",
        str(compose_file),
        "--profile",
        "remote",
        *args,
    ]


def test_quick_tunnel_extracts_trycloudflare_url_from_sidecar_logs(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        stdout = ""
        if "logs" in command:
            stdout = (
                "2026-06-26T12:00:00Z INF Requesting new quick Tunnel\n"
                "2026-06-26T12:00:01Z INF "
                "+https://quiet-river-123.trycloudflare.com/\n"
            )
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(cloudflare, "verify_cloudflare_reachability", lambda _url: None)

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    tunnel.start()
    assert tunnel.public_base_url == "https://quiet-river-123.trycloudflare.com"
    tunnel.verify()
    tunnel.shutdown()

    assert tunnel.public_base_url is None
    assert calls == [
        _remote_compose_command(env_file, compose_file, "up", "-d", "cloudflared"),
        _remote_compose_command(
            env_file, compose_file, "logs", "--no-color", "cloudflared"
        ),
        _remote_compose_command(env_file, compose_file, "stop", "cloudflared"),
        _remote_compose_command(
            env_file, compose_file, "rm", "--stop", "-f", "cloudflared"
        ),
        _remote_compose_command(env_file, compose_file, "ps", "-a", "-q", "cloudflared"),
    ]


def test_quick_tunnel_reports_start_verify_and_shutdown_phases(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        stdout = (
            "INF https://quiet-river-123.trycloudflare.com\n"
            if "logs" in command
            else ""
        )
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(cloudflare, "verify_cloudflare_reachability", lambda _url: None)
    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    timing.enable()
    try:
        tunnel.start()
        tunnel.verify()
        timing.mark("operational_ready")
        tunnel.shutdown()
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert report.index("tunnel.start") < report.index("tunnel.verify")
    assert "shutdown.tunnel" in report


def test_quick_tunnel_directly_removes_leftover_sidecar_after_compose_rm(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        stdout = ""
        if "logs" in command:
            stdout = "INF https://quiet-river-123.trycloudflare.com\n"
        elif "ps" in command:
            stdout = "container-123\n"
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(cloudflare, "verify_cloudflare_reachability", lambda _url: None)

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    tunnel.start()
    tunnel.shutdown()

    assert ["docker", "rm", "-f", "container-123"] in calls


def test_quick_tunnel_shutdown_treats_externally_removed_sidecar_as_stopped(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        if "logs" in command:
            return subprocess.CompletedProcess(
                command,
                0,
                "INF https://quiet-river-123.trycloudflare.com\n",
                "",
            )
        if "stop" in command:
            return subprocess.CompletedProcess(
                command,
                1,
                "",
                "Error response from daemon: No such container: cloudflared",
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(cloudflare, "verify_cloudflare_reachability", lambda _url: None)

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    tunnel.start()
    tunnel.shutdown()

    assert tunnel.public_base_url is None
    assert calls[-1] == _remote_compose_command(
        env_file, compose_file, "stop", "cloudflared"
    )


def test_quick_tunnel_shutdown_treats_removed_compose_network_as_stopped(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        if "logs" in command:
            return subprocess.CompletedProcess(
                command,
                0,
                "INF https://quiet-river-123.trycloudflare.com\n",
                "",
            )
        if "rm" in command:
            return subprocess.CompletedProcess(
                command,
                1,
                "",
                "network llm-hanabi_default not found",
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(cloudflare, "verify_cloudflare_reachability", lambda _url: None)

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    tunnel.start()
    tunnel.shutdown()

    assert tunnel.public_base_url is None


def test_quick_tunnel_cleans_up_sidecar_when_startup_fails(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        if "up" in command:
            return subprocess.CompletedProcess(command, 1, "", "container failed")
        return subprocess.CompletedProcess(command, 0, "", "")

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    with pytest.raises(
        cloudflare.CloudflareTunnelError,
        match="Cloudflare Quick Tunnel startup failed",
    ):
        tunnel.start()

    assert calls == [
        _remote_compose_command(env_file, compose_file, "up", "-d", "cloudflared"),
        _remote_compose_command(env_file, compose_file, "stop", "cloudflared"),
        _remote_compose_command(
            env_file, compose_file, "rm", "--stop", "-f", "cloudflared"
        ),
        _remote_compose_command(env_file, compose_file, "ps", "-a", "-q", "cloudflared"),
    ]


def test_quick_tunnel_retries_transient_docker_network_startup_failure(
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []
    up_attempts = 0

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        nonlocal up_attempts
        calls.append(command)
        if "up" in command:
            up_attempts += 1
            if up_attempts == 1:
                return subprocess.CompletedProcess(
                    command,
                    1,
                    "",
                    "failed to set up container networking: network abc not found",
                )
        if "logs" in command:
            return subprocess.CompletedProcess(
                command,
                0,
                "INF https://quiet-river-123.trycloudflare.com\n",
                "",
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        sleep=lambda _seconds: None,
        log_timeout_seconds=0,
    )

    tunnel.start()
    assert tunnel.public_base_url == "https://quiet-river-123.trycloudflare.com"
    tunnel.shutdown()

    assert calls == [
        _remote_compose_command(env_file, compose_file, "up", "-d", "cloudflared"),
        _remote_compose_command(env_file, compose_file, "stop", "cloudflared"),
        _remote_compose_command(
            env_file, compose_file, "rm", "--stop", "-f", "cloudflared"
        ),
        _remote_compose_command(env_file, compose_file, "ps", "-a", "-q", "cloudflared"),
        _remote_compose_command(env_file, compose_file, "up", "-d", "cloudflared"),
        _remote_compose_command(
            env_file, compose_file, "logs", "--no-color", "cloudflared"
        ),
        _remote_compose_command(env_file, compose_file, "stop", "cloudflared"),
        _remote_compose_command(
            env_file, compose_file, "rm", "--stop", "-f", "cloudflared"
        ),
        _remote_compose_command(env_file, compose_file, "ps", "-a", "-q", "cloudflared"),
    ]


def test_extract_quick_tunnel_url_normalizes_trailing_slash() -> None:
    assert (
        cloudflare.extract_quick_tunnel_url(
            "INF https://quiet-river-123.trycloudflare.com/"
        )
        == "https://quiet-river-123.trycloudflare.com"
    )


def test_cloudflare_reachability_verifies_http_bundle_and_websocket(
    monkeypatch,
) -> None:
    checked: list[str] = []

    def http_reachable(url: str) -> bool:
        checked.append(url)
        return True

    def websocket_reachable(url: str) -> bool:
        checked.append(url)
        return True

    monkeypatch.setattr(cloudflare, "_http_reachable", http_reachable)
    monkeypatch.setattr(cloudflare, "_websocket_reachable", websocket_reachable)

    cloudflare.verify_cloudflare_reachability(
        "https://quiet-river-123.trycloudflare.com/",
        host_resolves=lambda _host: True,
        public_dns_resolves=lambda _host: True,
    )

    assert checked == [
        "https://quiet-river-123.trycloudflare.com/public/js/bundles/main.min.js",
        "wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health",
    ]


def test_cloudflare_reachability_polls_until_http_and_websocket_are_ready(
    monkeypatch,
) -> None:
    checks: list[str] = []
    sleeps: list[float] = []
    now = 100.0

    def monotonic() -> float:
        return now + len(sleeps)

    def http_reachable(url: str) -> bool:
        checks.append(f"http:{url}")
        return checks.count(f"http:{url}") >= 2

    def websocket_reachable(url: str) -> bool:
        checks.append(f"ws:{url}")
        return checks.count(f"ws:{url}") >= 2

    monkeypatch.setattr(cloudflare, "_http_reachable", http_reachable)
    monkeypatch.setattr(cloudflare, "_websocket_reachable", websocket_reachable)

    cloudflare.verify_cloudflare_reachability(
        "https://quiet-river-123.trycloudflare.com",
        timeout_seconds=5,
        poll_interval_seconds=0.25,
        sleep=sleeps.append,
        monotonic=monotonic,
        host_resolves=lambda _host: True,
        public_dns_resolves=lambda _host: True,
    )

    assert checks == [
        "http:https://quiet-river-123.trycloudflare.com/public/js/bundles/main.min.js",
        "http:https://quiet-river-123.trycloudflare.com/public/js/bundles/main.min.js",
        "ws:wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health",
        "ws:wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health",
    ]
    assert sleeps == [0.25, 0.25]


def test_http_reachability_requires_system_dns_for_browser_link_readiness(
    monkeypatch,
) -> None:
    def urlopen(_request: object, timeout: int) -> object:
        raise OSError("system resolver has not caught up")

    monkeypatch.setattr(cloudflare.request, "urlopen", urlopen)

    assert not cloudflare._http_reachable(
        "https://quiet-river-123.trycloudflare.com/public/js/bundles/main.min.js"
    )


def test_cloudflare_reachability_fails_fast_when_public_dns_is_not_ready(
    monkeypatch,
) -> None:
    now = 100.0
    sleeps: list[float] = []

    def monotonic() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr(
        cloudflare,
        "_host_resolves",
        lambda _host: pytest.fail("System DNS should wait for public DNS first"),
    )
    monkeypatch.setattr(
        cloudflare,
        "_http_reachable",
        lambda _url: pytest.fail("HTTP should wait for DNS readiness first"),
    )
    monkeypatch.setattr(
        cloudflare,
        "_websocket_reachable",
        lambda _url: pytest.fail("WebSocket should wait for DNS readiness first"),
    )

    with pytest.raises(
        cloudflare.CloudflareTunnelError,
        match="DNS resolution check failed",
    ) as excinfo:
        cloudflare.verify_cloudflare_reachability(
            "https://cached-nxdomain.trycloudflare.com",
            timeout_seconds=5,
            dns_timeout_seconds=0.5,
            poll_interval_seconds=0.25,
            sleep=sleep,
            monotonic=monotonic,
            public_dns_resolves=lambda _host: False,
        )

    assert sleeps == [0.25, 0.25]
    assert "cached-nxdomain.trycloudflare.com" not in str(excinfo.value)


def test_cloudflare_reachability_fails_fast_when_system_dns_is_not_ready(
    monkeypatch,
) -> None:
    now = 100.0
    sleeps: list[float] = []

    def monotonic() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    monkeypatch.setattr(
        cloudflare,
        "_http_reachable",
        lambda _url: pytest.fail("HTTP should wait for DNS readiness first"),
    )
    monkeypatch.setattr(
        cloudflare,
        "_websocket_reachable",
        lambda _url: pytest.fail("WebSocket should wait for DNS readiness first"),
    )

    with pytest.raises(
        cloudflare.CloudflareTunnelError,
        match="DNS resolution check failed",
    ) as excinfo:
        cloudflare.verify_cloudflare_reachability(
            "https://cached-nxdomain.trycloudflare.com",
            timeout_seconds=5,
            dns_timeout_seconds=0.5,
            poll_interval_seconds=0.25,
            sleep=sleep,
            monotonic=monotonic,
            host_resolves=lambda _host: False,
            public_dns_resolves=lambda _host: True,
        )

    assert sleeps == [0.25, 0.25]
    assert "cached-nxdomain.trycloudflare.com" not in str(excinfo.value)


def test_cloudflare_reachability_fails_on_websocket_failure(monkeypatch) -> None:
    monkeypatch.setattr(cloudflare, "_http_reachable", lambda url: True)
    monkeypatch.setattr(cloudflare, "_websocket_reachable", lambda url: False)

    with pytest.raises(
        cloudflare.CloudflareTunnelError,
        match="WebSocket reachability check failed",
    ):
        cloudflare.verify_cloudflare_reachability(
            "https://quiet-river-123.trycloudflare.com",
            timeout_seconds=0,
            host_resolves=lambda _host: True,
            public_dns_resolves=lambda _host: True,
        )


def test_cloudflare_reachability_accepts_ok_before_peer_close_error(
    monkeypatch,
) -> None:
    class FakeWebSocket:
        async def recv(self) -> str:
            return "ok"

        async def close(self) -> None:
            raise RuntimeError("no close frame received or sent")

    class FakeConnection:
        def __await__(self):
            async def make_connection():
                return FakeWebSocket()

            return make_connection().__await__()

        async def __aenter__(self) -> FakeWebSocket:
            return FakeWebSocket()

        async def __aexit__(self, _exc_type, _exc, _traceback) -> None:
            raise RuntimeError("no close frame received or sent")

    def connect(url: str, **kwargs: object) -> FakeConnection:
        assert url == "wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health"
        assert kwargs["origin"] == "https://quiet-river-123.trycloudflare.com"
        return FakeConnection()

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=connect))
    monkeypatch.setattr(cloudflare, "_http_reachable", lambda url: True)

    cloudflare.verify_cloudflare_reachability(
        "https://quiet-river-123.trycloudflare.com",
        host_resolves=lambda _host: True,
        public_dns_resolves=lambda _host: True,
    )


def test_websocket_reachability_requires_system_dns_for_browser_link_readiness(
    monkeypatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FailingConnection:
        async def __aenter__(self) -> object:
            raise OSError("system resolver has not caught up")

        async def __aexit__(self, _exc_type, _exc, _traceback) -> None:
            return None

    def connect(url: str, **kwargs: object) -> object:
        calls.append((url, kwargs))
        return FailingConnection()

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=connect))

    assert not cloudflare._websocket_reachable(
        "wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health"
    )
    assert calls == [
        (
            "wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health",
            {
                "open_timeout": 10,
                "origin": "https://quiet-river-123.trycloudflare.com",
            },
        ),
    ]


def test_cloudflare_reachability_error_does_not_print_public_url(
    monkeypatch,
) -> None:
    monkeypatch.setattr(cloudflare, "_http_reachable", lambda url: False)

    with pytest.raises(cloudflare.CloudflareTunnelError) as excinfo:
        cloudflare.verify_cloudflare_reachability(
            "https://broken-tunnel.trycloudflare.com",
            timeout_seconds=0,
            host_resolves=lambda _host: True,
            public_dns_resolves=lambda _host: True,
        )

    message = str(excinfo.value)
    assert "HTTP reachability check failed" in message
    assert "broken-tunnel.trycloudflare.com" not in message
