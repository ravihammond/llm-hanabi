from __future__ import annotations

import asyncio
import getpass
import inspect
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO
from urllib import error, request
from urllib.parse import urlparse, urlunparse


class NgrokTunnelError(RuntimeError):
    """Raised when an ngrok tunnel cannot be configured, started, or verified."""


Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]
PromptReader = Callable[[str], str]
ReachabilityVerifier = Callable[[str], None]

NGROK_AUTHTOKEN_ENV = "NGROK_AUTHTOKEN"
DEFAULT_NGROK_ENV_FILE = Path(".env")
_DEFAULT_STACK_ENV_FILE = Path("configs/hanabi_live/hanabi-live.local.env")
_DEFAULT_LOCAL_UI_PORT = 1212
_HTTP_HEALTH_PATH = "/public/js/bundles/main.min.js"
_VERIFY_TIMEOUT_SECONDS = 180.0
_VERIFY_POLL_INTERVAL_SECONDS = 0.5


@dataclass
class NgrokTunnel:
    """Manage one ngrok Agent SDK listener for remote humans."""

    local_ui_port: int = _DEFAULT_LOCAL_UI_PORT
    authtoken: str = ""
    local_ui_host: str = "127.0.0.1"
    ngrok_module: Any | None = None
    reachability_verifier: ReachabilityVerifier | None = None
    public_base_url: str | None = None
    _listener: Any | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        """Start an ngrok HTTP listener forwarding to the local UI port."""

        if self._listener is not None:
            raise NgrokTunnelError("ngrok Remote Human Public Tunnel already started.")
        if not self.authtoken.strip():
            raise NgrokTunnelError(
                "NGROK_AUTHTOKEN is required before starting ngrok."
            )
        ngrok_module = self.ngrok_module or _import_ngrok_module()
        try:
            listener = _resolve_maybe_await(
                ngrok_module.forward(
                    f"{self.local_ui_host}:{self.local_ui_port}",
                    authtoken=self.authtoken,
                )
            )
        except Exception as exc:
            raise NgrokTunnelError(_ngrok_token_rejected_message()) from exc

        self._listener = listener
        try:
            raw_url = _resolve_maybe_await(listener.url())
            public_base_url = normalize_public_base_url(str(raw_url))
        except NgrokTunnelError:
            self.shutdown()
            raise
        except Exception as exc:
            self.shutdown()
            raise NgrokTunnelError(
                "ngrok started but did not provide a public listener URL."
            ) from exc
        self.public_base_url = public_base_url

    def verify(self) -> None:
        """Verify HTTP and WebSocket reachability through the public URL."""

        if self.public_base_url is None:
            raise NgrokTunnelError("ngrok public URL has not been discovered.")
        verifier = self.reachability_verifier or verify_ngrok_reachability
        verifier(self.public_base_url)

    def shutdown(self) -> None:
        """Disconnect the listener created for this play session."""

        listener = self._listener
        public_base_url = self.public_base_url
        self._listener = None
        self.public_base_url = None
        if listener is None:
            return

        try:
            close = getattr(listener, "close", None)
            if callable(close):
                _resolve_maybe_await(close())
                return
        except Exception:
            pass

        ngrok_module = self.ngrok_module
        if ngrok_module is None:
            try:
                ngrok_module = _import_ngrok_module()
            except NgrokTunnelError:
                return
        disconnect = getattr(ngrok_module, "disconnect", None)
        if not callable(disconnect):
            return
        try:
            if public_base_url is not None:
                _resolve_maybe_await(disconnect(public_base_url))
            else:
                _resolve_maybe_await(disconnect())
        except Exception:
            try:
                _resolve_maybe_await(disconnect())
            except Exception:
                return


def resolve_ngrok_authtoken(
    *,
    env_file: Path = DEFAULT_NGROK_ENV_FILE,
    environ: dict[str, str] | None = None,
    stdin: TextIO | None = None,
    prompt_reader: PromptReader | None = None,
) -> str:
    """Resolve an ngrok authtoken from environment, repo `.env`, or prompt."""

    environment = os.environ if environ is None else environ
    env_value = _non_empty_token(environment.get(NGROK_AUTHTOKEN_ENV))
    if env_value is not None:
        return env_value

    file_value = _non_empty_token(_read_env_file_value(env_file, NGROK_AUTHTOKEN_ENV))
    if file_value is not None:
        return file_value

    input_stream = sys.stdin if stdin is None else stdin
    if not _input_is_interactive(input_stream):
        raise NgrokTunnelError(_missing_ngrok_token_message(env_file))

    reader = prompt_reader or getpass.getpass
    token = _non_empty_token(reader("NGROK_AUTHTOKEN: "))
    if token is None:
        raise NgrokTunnelError(
            "NGROK_AUTHTOKEN cannot be empty; repo-root .env was not changed."
        )
    write_ngrok_authtoken(env_file, token)
    return token


def write_ngrok_authtoken(env_file: Path, token: str) -> None:
    """Write or update `NGROK_AUTHTOKEN` in a repo-local `.env` file."""

    normalized = _non_empty_token(token)
    if normalized is None:
        raise NgrokTunnelError(
            "NGROK_AUTHTOKEN cannot be empty; repo-root .env was not changed."
        )
    _write_env_file_value(env_file, NGROK_AUTHTOKEN_ENV, normalized)


def resolve_local_ui_port(
    *,
    env_file: Path = _DEFAULT_STACK_ENV_FILE,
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
        raise NgrokTunnelError(
            f"HANABI_LIVE_PORT must be an integer, got {raw_value!r}."
        ) from exc


def normalize_public_base_url(public_url: str) -> str:
    """Normalize an SDK listener URL for join-link rewriting."""

    parsed = urlparse(public_url.strip().rstrip("/"))
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise NgrokTunnelError("ngrok listener URL must be an HTTP(S) URL.")
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def verify_ngrok_reachability(
    public_base_url: str,
    *,
    timeout_seconds: float = _VERIFY_TIMEOUT_SECONDS,
    poll_interval_seconds: float = _VERIFY_POLL_INTERVAL_SECONDS,
    sleep: Sleeper = time.sleep,
    monotonic: MonotonicClock = time.monotonic,
) -> None:
    """Verify HTTP and WebSocket reachability for an ngrok public URL."""

    public_base_url = normalize_public_base_url(public_base_url)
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
        raise NgrokTunnelError(f"HTTP reachability check failed for {public_base_url}.")
    raise NgrokTunnelError(
        f"WebSocket reachability check failed for {public_base_url}."
    )


def _read_env_file_value(env_file: Path, name: str) -> str | None:
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if key == name:
            return value.strip().strip("'\"")
    return None


def _write_env_file_value(env_file: Path, name: str, value: str) -> None:
    replacement = f"{name}={value}\n"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    if not env_file.exists():
        fd = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(replacement)
        return

    lines = env_file.read_text(encoding="utf-8").splitlines(keepends=True)
    for index, line in enumerate(lines):
        if _env_line_key(line) == name:
            newline = "\n" if line.endswith("\n") else ""
            lines[index] = replacement if newline else replacement.rstrip("\n")
            env_file.write_text("".join(lines), encoding="utf-8")
            return
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    lines.append(replacement)
    env_file.write_text("".join(lines), encoding="utf-8")


def _env_line_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key, _, _value = stripped.partition("=")
    key = key.strip()
    if key.startswith("export "):
        key = key[len("export ") :].strip()
    return key


def _non_empty_token(value: str | None) -> str | None:
    if value is None:
        return None
    token = value.strip()
    return token or None


def _input_is_interactive(stdin: TextIO) -> bool:
    return bool(hasattr(stdin, "isatty") and stdin.isatty())


def _missing_ngrok_token_message(env_file: Path) -> str:
    return (
        "NGROK_AUTHTOKEN is required for remote-human play. Set it in the "
        "process environment, add it to repo-root .env "
        f"({env_file}), or rerun interactively to paste the hidden token from "
        "https://dashboard.ngrok.com/get-started/your-authtoken."
    )


def _ngrok_token_rejected_message() -> str:
    return (
        "ngrok rejected or could not start with configured NGROK_AUTHTOKEN. "
        "Update or remove NGROK_AUTHTOKEN from repo-root .env and retry."
    )


def _import_ngrok_module():
    try:
        import ngrok
    except ImportError as exc:
        raise NgrokTunnelError(
            "The ngrok Python package is required; run `uv sync` from the repo root."
        ) from exc
    return ngrok


def _resolve_maybe_await(value):
    if inspect.isawaitable(value):
        return asyncio.run(value)
    return value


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
        raise NgrokTunnelError(
            "The websockets package is required for ngrok tunnel verification."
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
