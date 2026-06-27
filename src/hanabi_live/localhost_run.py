from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, TextIO
from urllib import error, request
from urllib.parse import urlparse, urlunparse


class LocalhostRunTunnelError(RuntimeError):
    """Raised when a localhost.run tunnel cannot be started or verified."""


ProcessFactory = Callable[..., subprocess.Popen]
ProcessCommandReader = Callable[[int], str | None]
ProcessTerminator = Callable[[int], None]
Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]

_DEFAULT_ENV_FILE = Path("configs/hanabi_live/hanabi-live.local.env")
_DEFAULT_STATE_DIR = Path("artifacts/hanabi-live/tunnels")
_DEFAULT_LOCAL_UI_PORT = 1212
_HTTPS_URL_CANDIDATE = re.compile(r"https://[^\s'\"<>]+")
_GENERATED_URL_SUFFIXES = (".localhost.run", ".lhr.life")
_LOCALHOST_RUN_SUFFIX = ".localhost.run"
_LOCALHOST_RUN_GENERATED_LABEL = re.compile(
    r"[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?"
)
_LOCALHOST_RUN_RESERVED_LABELS = {"admin", "www"}
_HTTP_HEALTH_PATH = "/public/js/bundles/main.min.js"
_VERIFY_TIMEOUT_SECONDS = 180.0
_VERIFY_POLL_INTERVAL_SECONDS = 0.5


@dataclass
class LocalhostRunTunnel:
    """Manage one localhost.run SSH reverse tunnel for remote humans."""

    local_ui_port: int = _DEFAULT_LOCAL_UI_PORT
    local_ui_host: str = "127.0.0.1"
    state_dir: Path = _DEFAULT_STATE_DIR
    ssh_binary: str = "ssh"
    process_factory: ProcessFactory = subprocess.Popen
    sleep: Sleeper = time.sleep
    monotonic: MonotonicClock = time.monotonic
    url_timeout_seconds: float = 10
    poll_interval_seconds: float = 0.1
    terminate_timeout_seconds: float = 5
    public_base_url: str | None = None
    _process: object | None = field(default=None, init=False, repr=False)
    _output_capture: _OutputCapture | None = field(default=None, init=False, repr=False)
    _state_file: Path | None = field(default=None, init=False, repr=False)

    @staticmethod
    def cleanup_stale_owned_tunnels(*, state_dir: Path = _DEFAULT_STATE_DIR) -> int:
        """Terminate stale localhost.run tunnels previously started by hanabi-live."""

        return cleanup_stale_owned_tunnels(state_dir=state_dir)

    def start(self) -> None:
        """Start SSH and discover the generated localhost.run URL."""

        if self._process is not None:
            raise LocalhostRunTunnelError("localhost.run SSH tunnel already started.")
        command = self._ssh_command()
        try:
            process = self.process_factory(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise LocalhostRunTunnelError(
                f"localhost.run SSH tunnel startup failed: {exc}"
            ) from exc

        self._process = process
        self._write_process_state(process, command)
        self._output_capture = _OutputCapture(
            stream
            for stream in (
                getattr(process, "stdout", None),
                getattr(process, "stderr", None),
            )
            if stream is not None
        )
        try:
            self.public_base_url = self._wait_for_public_url()
        except BaseException:
            self.shutdown()
            raise

    def verify(self) -> None:
        """Verify HTTP and WebSocket reachability through the public URL."""

        if self.public_base_url is None:
            raise LocalhostRunTunnelError(
                "localhost.run tunnel URL has not been discovered."
            )
        verify_localhost_run_reachability(self.public_base_url)

    def shutdown(self) -> None:
        """Terminate the SSH child process if it is still running."""

        process = self._process
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=self.terminate_timeout_seconds)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=self.terminate_timeout_seconds)
        finally:
            if self._output_capture is not None:
                self._output_capture.join()
            self._process = None
            self._output_capture = None
            self._remove_process_state()

    def _ssh_command(self) -> list[str]:
        return [
            self.ssh_binary,
            "-n",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=2",
            "-R",
            f"80:{self.local_ui_host}:{self.local_ui_port}",
            "nokey@localhost.run",
        ]

    def _wait_for_public_url(self) -> str:
        deadline = self.monotonic() + self.url_timeout_seconds
        while True:
            output = self._captured_output()
            public_url = extract_localhost_run_url(output)
            if public_url is not None:
                return public_url

            process = self._process
            if process is not None:
                exit_code = process.poll()
                if exit_code is not None:
                    output = self._captured_output()
                    public_url = extract_localhost_run_url(output)
                    if public_url is not None:
                        return public_url
                    raise LocalhostRunTunnelError(
                        "localhost.run SSH tunnel exited before URL discovery "
                        f"(exit code {exit_code}). {_captured_output_detail(output)}"
                    )

            if self.monotonic() >= deadline:
                raise LocalhostRunTunnelError(
                    "Could not discover localhost.run public URL. "
                    f"{_captured_output_detail(output)}"
                )
            self.sleep(self.poll_interval_seconds)

    def _captured_output(self) -> str:
        if self._output_capture is None:
            return ""
        return self._output_capture.text()

    def _write_process_state(self, process: object, command: list[str]) -> None:
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int):
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._state_file = self.state_dir / f"localhost-run-{pid}.json"
        state = {
            "owner": "hanabi-live",
            "provider": "localhost.run",
            "pid": pid,
            "command": command,
            "local_ui_host": self.local_ui_host,
            "local_ui_port": self.local_ui_port,
            "started_at": time.time(),
        }
        self._state_file.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _remove_process_state(self) -> None:
        if self._state_file is None:
            return
        try:
            self._state_file.unlink(missing_ok=True)
        finally:
            self._state_file = None


def resolve_local_ui_port(
    *,
    env_file: Path = _DEFAULT_ENV_FILE,
    environ: dict[str, str] | None = None,
) -> int:
    """Return the Hanabi.live UI port used by local stack configuration."""

    environment = os.environ if environ is None else environ
    raw_value = environment.get("HANABI_LIVE_PORT")
    if raw_value is None:
        raw_value = _read_env_file_value(env_file, "HANABI_LIVE_PORT")
    if raw_value is None:
        return _DEFAULT_LOCAL_UI_PORT
    try:
        return int(raw_value)
    except ValueError as exc:
        raise LocalhostRunTunnelError(
            f"HANABI_LIVE_PORT must be an integer, got {raw_value!r}."
        ) from exc


def cleanup_stale_owned_tunnels(
    *,
    state_dir: Path = _DEFAULT_STATE_DIR,
    process_command_reader: ProcessCommandReader | None = None,
    process_terminator: ProcessTerminator | None = None,
) -> int:
    """Clean stale localhost.run SSH processes recorded as hanabi-live-owned.

    Cleanup is intentionally state-driven: without a hanabi-live state file and a
    current process command that still matches the recorded tunnel command, the
    process is left alone.
    """

    if process_command_reader is None:
        process_command_reader = _read_process_command
    if process_terminator is None:
        process_terminator = _terminate_process
    if not state_dir.exists():
        return 0

    cleaned = 0
    for state_file in sorted(state_dir.glob("localhost-run-*.json")):
        state = _read_process_state(state_file)
        if not _is_hanabi_live_tunnel_state(state):
            continue
        pid = state["pid"]
        recorded_command = state["command"]
        current_command = process_command_reader(pid)
        if current_command is None:
            _unlink_state_file(state_file)
            continue
        if _process_matches_recorded_tunnel(current_command, recorded_command):
            process_terminator(pid)
            cleaned += 1
        _unlink_state_file(state_file)
    return cleaned


def extract_localhost_run_url(log_text: str) -> str | None:
    """Return the first generated localhost.run public URL in SSH output."""

    for match in _HTTPS_URL_CANDIDATE.finditer(log_text):
        raw_url = match.group(0).rstrip(".,)]}")
        parsed = urlparse(raw_url)
        hostname = parsed.hostname
        if parsed.scheme != "https" or hostname is None:
            continue
        hostname = hostname.lower().rstrip(".")
        if parsed.netloc.lower().rstrip(".") != hostname:
            continue
        if not _is_generated_localhost_run_hostname(hostname):
            continue
        return urlunparse(("https", hostname, "", "", "", ""))
    return None


def _read_process_state(state_file: Path) -> dict | None:
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _unlink_state_file(state_file)
        return None
    return state if isinstance(state, dict) else None


def _is_hanabi_live_tunnel_state(state: dict | None) -> bool:
    if state is None:
        return False
    if state.get("owner") != "hanabi-live":
        return False
    if state.get("provider") != "localhost.run":
        return False
    if not isinstance(state.get("pid"), int):
        return False
    command = state.get("command")
    if not isinstance(command, list) or not all(
        isinstance(part, str) for part in command
    ):
        return False
    return _recorded_command_is_localhost_run_tunnel(command)


def _recorded_command_is_localhost_run_tunnel(command: list[str]) -> bool:
    return (
        "nokey@localhost.run" in command
        and "-R" in command
        and any(part.startswith("80:") for part in command)
    )


def _process_matches_recorded_tunnel(
    current_command: str, recorded_command: list[str]
) -> bool:
    try:
        current_parts = shlex.split(current_command)
    except ValueError:
        return False
    if not current_parts:
        return False
    return current_parts[1:] == recorded_command[1:]


def _read_process_command(pid: int) -> str | None:
    completed = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    command = completed.stdout.strip()
    return command or None


def _terminate_process(pid: int) -> None:
    os.kill(pid, signal.SIGTERM)


def _unlink_state_file(state_file: Path) -> None:
    try:
        state_file.unlink(missing_ok=True)
    except OSError:
        return


def _is_generated_localhost_run_hostname(hostname: str) -> bool:
    suffix = next(
        (
            candidate
            for candidate in _GENERATED_URL_SUFFIXES
            if hostname.endswith(candidate)
        ),
        None,
    )
    if suffix is None:
        return False
    generated_label = hostname[: -len(suffix)]
    if "." in generated_label:
        return False
    if (
        suffix == _LOCALHOST_RUN_SUFFIX
        and generated_label in _LOCALHOST_RUN_RESERVED_LABELS
    ):
        return False
    return bool(_LOCALHOST_RUN_GENERATED_LABEL.fullmatch(generated_label))


def verify_localhost_run_reachability(
    public_base_url: str,
    *,
    timeout_seconds: float = _VERIFY_TIMEOUT_SECONDS,
    poll_interval_seconds: float = _VERIFY_POLL_INTERVAL_SECONDS,
    sleep: Sleeper = time.sleep,
    monotonic: MonotonicClock = time.monotonic,
) -> None:
    """Verify HTTP and WebSocket reachability for a localhost.run URL."""

    deadline = monotonic() + timeout_seconds
    http_url = _http_health_url(public_base_url)
    websocket_url = _websocket_health_url(public_base_url)
    http_ok = False
    websocket_ok = False

    while True:
        if not http_ok:
            http_ok = _http_reachable(http_url)
        if http_ok and not websocket_ok:
            websocket_ok = _websocket_reachable(websocket_url)
        if http_ok and websocket_ok:
            return
        if monotonic() >= deadline:
            break
        sleep(poll_interval_seconds)

    if not http_ok:
        raise LocalhostRunTunnelError(
            f"HTTP reachability check failed for {public_base_url}."
        )
    raise LocalhostRunTunnelError(
        f"WebSocket reachability check failed for {public_base_url}."
    )


class _OutputCapture:
    def __init__(self, streams: Iterable[TextIO]) -> None:
        self._chunks: list[str] = []
        self._lock = threading.Lock()
        self._threads = [
            threading.Thread(target=self._read_stream, args=(stream,), daemon=True)
            for stream in streams
        ]
        for thread in self._threads:
            thread.start()

    def text(self) -> str:
        with self._lock:
            return "".join(self._chunks)

    def join(self) -> None:
        for thread in self._threads:
            thread.join(timeout=0.2)

    def _read_stream(self, stream: TextIO) -> None:
        try:
            for chunk in stream:
                with self._lock:
                    self._chunks.append(chunk)
        except ValueError:
            return


def _read_env_file_value(env_file: Path, name: str) -> str | None:
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        if key.strip() == name:
            return value.strip().strip("'\"")
    return None


def _captured_output_detail(output: str) -> str:
    if not output.strip():
        return "Captured SSH output: <none>"
    return f"Captured SSH output: {output.strip()}"


def _http_health_url(public_base_url: str) -> str:
    parsed = urlparse(public_base_url.rstrip("/"))
    return urlunparse((parsed.scheme, parsed.netloc, _HTTP_HEALTH_PATH, "", "", ""))


def _http_reachable(url: str) -> bool:
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (OSError, error.URLError, TimeoutError):
        return False


def _websocket_health_url(public_base_url: str) -> str:
    parsed = urlparse(public_base_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse((scheme, parsed.netloc, "/research/tunnel-ws-health", "", "", ""))


def _websocket_origin(url: str) -> str:
    parsed = urlparse(url)
    scheme = "https" if parsed.scheme == "wss" else "http"
    return urlunparse((scheme, parsed.netloc, "", "", "", ""))


def _websocket_reachable(url: str) -> bool:
    try:
        import websockets
    except ImportError as exc:
        raise LocalhostRunTunnelError(
            "The websockets package is required for localhost.run tunnel verification."
        ) from exc

    async def check() -> bool:
        try:
            async with websockets.connect(
                url,
                open_timeout=10,
                origin=_websocket_origin(url),
            ):
                return True
        except Exception:
            return False

    return asyncio.run(check())
