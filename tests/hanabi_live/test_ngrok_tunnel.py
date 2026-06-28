from __future__ import annotations

from pathlib import Path

import pytest

from hanabi_live import ngrok_tunnel


class _Tty:
    def isatty(self) -> bool:
        return True


class _NotTty:
    def isatty(self) -> bool:
        return False


def test_ngrok_token_resolution_prefers_environment_without_prompt(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("NGROK_AUTHTOKEN=file-token\n", encoding="utf-8")

    token = ngrok_tunnel.resolve_ngrok_authtoken(
        env_file=env_file,
        environ={"NGROK_AUTHTOKEN": " env-token "},
        stdin=_NotTty(),
        prompt_reader=lambda _prompt: pytest.fail("prompt should not run"),
    )

    assert token == "env-token"


def test_ngrok_token_resolution_reads_repo_env_after_process_env(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\nexport NGROK_AUTHTOKEN='file-token'\n")

    token = ngrok_tunnel.resolve_ngrok_authtoken(
        env_file=env_file,
        environ={},
        stdin=_NotTty(),
        prompt_reader=lambda _prompt: pytest.fail("prompt should not run"),
    )

    assert token == "file-token"


def test_interactive_ngrok_token_prompt_creates_private_repo_env(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"

    token = ngrok_tunnel.resolve_ngrok_authtoken(
        env_file=env_file,
        environ={},
        stdin=_Tty(),
        prompt_reader=lambda prompt: " prompt-token ",
    )

    assert token == "prompt-token"
    assert env_file.read_text(encoding="utf-8") == "NGROK_AUTHTOKEN=prompt-token\n"
    assert oct(env_file.stat().st_mode & 0o777) == "0o600"


def test_interactive_ngrok_token_prompt_preserves_unrelated_env_lines(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\n# comment\n", encoding="utf-8")

    token = ngrok_tunnel.resolve_ngrok_authtoken(
        env_file=env_file,
        environ={},
        stdin=_Tty(),
        prompt_reader=lambda _prompt: "prompt-token",
    )

    assert token == "prompt-token"
    assert env_file.read_text(encoding="utf-8") == (
        "OTHER=1\n# comment\nNGROK_AUTHTOKEN=prompt-token\n"
    )


def test_empty_interactive_ngrok_token_writes_nothing(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"

    with pytest.raises(ngrok_tunnel.NgrokTunnelError, match="cannot be empty"):
        ngrok_tunnel.resolve_ngrok_authtoken(
            env_file=env_file,
            environ={},
            stdin=_Tty(),
            prompt_reader=lambda _prompt: "   ",
        )

    assert not env_file.exists()


def test_missing_ngrok_token_noninteractive_error_is_actionable(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"

    with pytest.raises(ngrok_tunnel.NgrokTunnelError) as excinfo:
        ngrok_tunnel.resolve_ngrok_authtoken(
            env_file=env_file,
            environ={},
            stdin=_NotTty(),
        )

    message = str(excinfo.value)
    assert "NGROK_AUTHTOKEN" in message
    assert ".env" in message
    assert "https://dashboard.ngrok.com/get-started/your-authtoken" in message


def test_ngrok_tunnel_uses_sdk_token_and_normalizes_listener_url() -> None:
    calls: list[tuple[str, str]] = []
    verified: list[str] = []

    class FakeListener:
        def __init__(self, url: str):
            self._url = url
            self.closed = False

        def url(self) -> str:
            return self._url

        def close(self) -> None:
            self.closed = True

    listener = FakeListener("https://quiet-river-123.ngrok-free.app/")

    class FakeNgrok:
        def forward(self, target: str, *, authtoken: str):
            calls.append((target, authtoken))
            return listener

    tunnel = ngrok_tunnel.NgrokTunnel(
        local_ui_port=1212,
        authtoken="secret-ngrok-token",
        ngrok_module=FakeNgrok(),
        reachability_verifier=verified.append,
    )

    tunnel.start()
    tunnel.verify()
    tunnel.shutdown()

    assert calls == [("127.0.0.1:1212", "secret-ngrok-token")]
    assert verified == ["https://quiet-river-123.ngrok-free.app"]
    assert listener.closed


def test_ngrok_start_shuts_down_listener_when_listener_url_is_invalid() -> None:
    class FakeListener:
        def __init__(self):
            self.closed = False

        def url(self) -> str:
            return "not-a-public-url"

        def close(self) -> None:
            self.closed = True

    listener = FakeListener()

    class FakeNgrok:
        def forward(self, target: str, *, authtoken: str):
            return listener

    tunnel = ngrok_tunnel.NgrokTunnel(
        authtoken="secret-ngrok-token",
        ngrok_module=FakeNgrok(),
    )

    with pytest.raises(ngrok_tunnel.NgrokTunnelError, match="HTTP"):
        tunnel.start()

    assert listener.closed
    assert tunnel.public_base_url is None


def test_ngrok_start_failure_message_does_not_disclose_token() -> None:
    class FailingNgrok:
        def forward(self, target: str, *, authtoken: str):
            raise RuntimeError(f"bad token {authtoken} for {target}")

    tunnel = ngrok_tunnel.NgrokTunnel(
        local_ui_port=1212,
        authtoken="secret-ngrok-token",
        ngrok_module=FailingNgrok(),
    )

    with pytest.raises(ngrok_tunnel.NgrokTunnelError) as excinfo:
        tunnel.start()

    message = str(excinfo.value)
    assert "secret-ngrok-token" not in message
    assert "NGROK_AUTHTOKEN" in message
    assert "Update or remove" in message


def test_ngrok_shutdown_falls_back_to_listener_specific_disconnect() -> None:
    disconnected: list[str] = []

    class BrokenListener:
        def url(self) -> str:
            return "https://quiet-river-123.ngrok-free.app"

        def close(self) -> None:
            raise RuntimeError("close failed")

    class FakeNgrok:
        def forward(self, target: str, *, authtoken: str):
            return BrokenListener()

        def disconnect(self, url: str | None = None) -> None:
            disconnected.append(str(url))

    tunnel = ngrok_tunnel.NgrokTunnel(
        authtoken="secret-ngrok-token",
        ngrok_module=FakeNgrok(),
        reachability_verifier=lambda _url: None,
    )

    tunnel.start()
    tunnel.shutdown()

    assert disconnected == ["https://quiet-river-123.ngrok-free.app"]


def test_ngrok_reachability_verifies_http_bundle_and_websocket(monkeypatch) -> None:
    checked: list[str] = []

    def http_reachable(url: str) -> bool:
        checked.append(url)
        return True

    def websocket_reachable(url: str) -> bool:
        checked.append(url)
        return True

    monkeypatch.setattr(ngrok_tunnel, "_http_reachable", http_reachable)
    monkeypatch.setattr(ngrok_tunnel, "_websocket_reachable", websocket_reachable)

    ngrok_tunnel.verify_ngrok_reachability(
        "https://quiet-river-123.ngrok-free.app/",
        timeout_seconds=0,
    )

    assert checked == [
        "https://quiet-river-123.ngrok-free.app/public/js/bundles/main.min.js",
        "wss://quiet-river-123.ngrok-free.app/research/tunnel-ws-health",
    ]


def test_resolve_local_ui_port_uses_process_env_then_stack_env_file(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "hanabi-live.local.env"
    env_file.write_text("HANABI_LIVE_PORT=1213\n", encoding="utf-8")

    assert ngrok_tunnel.resolve_local_ui_port(
        env_file=env_file,
        environ={"HANABI_LIVE_PORT": "1214"},
    ) == 1214
    assert ngrok_tunnel.resolve_local_ui_port(
        env_file=env_file,
        environ={},
    ) == 1213
    assert ngrok_tunnel.resolve_local_ui_port(
        env_file=tmp_path / "missing.env",
        environ={},
    ) == 1212
