from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib import error, request
from urllib.parse import urlparse, urlunparse

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import Response


class NgrokError(RuntimeError):
    """Raised when an ngrok tunnel cannot be started or verified."""


ProcessFactory = Callable[..., subprocess.Popen]
ForwardRequest = Callable[[str, str, bytes], tuple[int, bytes, str]]


@dataclass
class PublicJoinProxy:
    """Expose only remote-safe player join routes on a local proxy."""

    control_base_url: str
    host: str = "127.0.0.1"
    port: int = 0
    _server: object | None = field(default=None, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)

    @property
    def local_base_url(self) -> str:
        """Return the local base URL ngrok should tunnel."""

        if self.port == 0:
            raise NgrokError("public join proxy has not started.")
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        """Start the local restricted proxy for remote join traffic."""

        import uvicorn

        if self.port == 0:
            self.port = _available_local_port(self.host)
        app = create_public_join_proxy_app(forward_request=self._forward_request)
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self._server = server
        self._thread = thread
        try:
            self._wait_until_ready()
        except Exception:
            self.shutdown()
            raise

    def shutdown(self) -> None:
        """Stop the local restricted proxy."""

        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _forward_request(
        self, method: str, path: str, body: bytes
    ) -> tuple[int, bytes, str]:
        control_url = f"{self.control_base_url.rstrip('/')}{path}"
        headers = {"Content-Type": "application/json"} if body else {}
        http_request = request.Request(
            control_url,
            data=body or None,
            headers=headers,
            method=method,
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                content_type = response.headers.get(
                    "content-type", "application/octet-stream"
                )
                return response.status, response.read(), content_type
        except error.HTTPError as exc:
            content_type = exc.headers.get("content-type", "application/json")
            return exc.code, exc.read(), content_type
        except error.URLError as exc:
            return 502, str(exc.reason).encode("utf-8"), "text/plain"

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + 5
        health_url = f"{self.local_base_url}/health"
        while time.monotonic() < deadline:
            if _http_reachable(health_url):
                return
            time.sleep(0.05)
        raise NgrokError("public join proxy did not become ready.")


def create_public_join_proxy_app(*, forward_request: ForwardRequest) -> FastAPI:
    """Create the remote-safe public join proxy app."""

    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/health")
    async def websocket_health(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text("ok")
        await websocket.close()

    @app.api_route("/join/{join_path:path}", methods=["GET", "POST"])
    async def join_route(join_path: str, inbound_request: Request) -> Response:
        body = await inbound_request.body()
        status_code, content, media_type = forward_request(
            inbound_request.method,
            f"/join/{join_path}",
            body,
        )
        return Response(
            content=content,
            status_code=status_code,
            media_type=media_type,
        )

    return app


@dataclass
class NgrokTunnel:
    """Manage one ngrok tunnel for remote human join links."""

    local_base_url: str
    api_url: str = "http://127.0.0.1:4040/api/tunnels"
    process_factory: ProcessFactory = subprocess.Popen
    public_base_url: str | None = None
    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        """Start ngrok and discover its HTTPS public URL."""

        self._process = self.process_factory(
            ["ngrok", "http", self.local_base_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.public_base_url = _discover_public_url(self.api_url)

    def verify(self) -> None:
        """Verify HTTP and WebSocket reachability through the public URL."""

        if self.public_base_url is None:
            raise NgrokError("ngrok public URL has not been discovered.")
        verify_ngrok_reachability(self.public_base_url)

    def shutdown(self) -> None:
        """Stop the ngrok process if this tunnel started one."""

        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=10)


def verify_ngrok_reachability(public_base_url: str) -> None:
    """Verify HTTP and WebSocket reachability for a public ngrok URL."""

    if not _http_reachable(f"{public_base_url.rstrip('/')}/health"):
        raise NgrokError(f"HTTP reachability check failed for {public_base_url}.")
    if not _websocket_reachable(_websocket_health_url(public_base_url)):
        raise NgrokError(f"WebSocket reachability check failed for {public_base_url}.")


def _available_local_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _discover_public_url(api_url: str) -> str:
    deadline = time.monotonic() + 10
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with request.urlopen(api_url, timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))
            for tunnel in payload.get("tunnels", []):
                public_url = tunnel.get("public_url")
                if isinstance(public_url, str) and public_url.startswith("https://"):
                    return public_url.rstrip("/")
        except (OSError, ValueError, error.URLError) as exc:
            last_error = exc
        time.sleep(0.2)
    if last_error is not None:
        raise NgrokError(
            f"Could not discover ngrok public URL: {last_error}"
        ) from last_error
    raise NgrokError("Could not discover ngrok public HTTPS URL.")


def _http_reachable(url: str) -> bool:
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (OSError, error.URLError, TimeoutError):
        return False


def _websocket_health_url(public_base_url: str) -> str:
    parsed = urlparse(public_base_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse((scheme, parsed.netloc, "/ws/health", "", "", ""))


def _websocket_reachable(url: str) -> bool:
    try:
        import websockets
    except ImportError as exc:
        raise NgrokError(
            "The websockets package is required for ngrok verification."
        ) from exc

    async def check() -> bool:
        try:
            async with websockets.connect(url, open_timeout=10) as websocket:
                message = await asyncio.wait_for(websocket.recv(), timeout=10)
                return message == "ok"
        except Exception:
            return False

    return asyncio.run(check())
