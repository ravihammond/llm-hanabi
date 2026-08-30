"""One local browser terminal owned by a Hanabi.live process."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import pty
import queue
import re
import secrets
import select
import signal
import socket
import struct
import tempfile
import termios
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from urllib.parse import SplitResult, parse_qs, urlencode, urlsplit

import psutil
from websockets.datastructures import MultipleValuesError
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.sync.server import ServerConnection, serve

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
_LOCAL_ORIGIN = re.compile(r"http://(?:127\.0\.0\.1|localhost)(?::\d+)?")
_JOIN_TOKEN = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(eq=False)
class _Client:
    """One attached browser and its non-blocking output queue."""

    connection: ServerConnection
    output: queue.Queue[bytes | None]
    replay_size: int


class BrowserTerminal:
    """Own one host shell and its loopback browser bridge."""

    def __init__(self, *, repository_root: Path) -> None:
        self._repository_root = repository_root.resolve()
        self._token = secrets.token_urlsafe(32)
        self._child_pid: int | None = None
        self._master_fd: int | None = None
        self._server = None
        self._server_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._transcript = tempfile.TemporaryFile()
        self._port: int | None = None
        self._target: str | None = None
        self._client_lock = threading.RLock()
        self._client: _Client | None = None
        self._stopping = threading.Event()

    def __enter__(self) -> BrowserTerminal:
        """Start the terminal runtime."""

        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop the terminal runtime."""

        self.stop()

    def start(self) -> None:
        """Start the shell, output drain, and loopback server once."""

        if self._child_pid is not None:
            return
        try:
            self._start_shell()
            reader_thread = threading.Thread(
                target=self._read_output,
                daemon=True,
            )
            reader_thread.start()
            self._reader_thread = reader_thread
            self._start_server()
        except BaseException:
            self.stop()
            raise

    def launch_url(self, target: str) -> str:
        """Return a loopback bootstrap URL for one local Hanabi join link."""

        parts = _local_join_parts(target)
        if self._port is None:
            raise RuntimeError("terminal is not started")
        if self._target is not None and self._target != target:
            raise ValueError(
                "terminal already belongs to another local join URL",
            )
        self._target = target
        query = urlencode({"target": target})
        origin = f"http://{parts.hostname}:{self._port}"
        return f"{origin}/launch/{self._token}?{query}"

    def stop(self) -> None:
        """Stop all resources; repeated calls are harmless."""

        self._stopping.set()
        if self._server is not None:
            self._close_client()
            self._server.shutdown()
            self._server = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=2)
            self._server_thread = None
        self._stop_shell()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)
            self._reader_thread = None
        if not self._transcript.closed:
            self._transcript.close()

    def _start_shell(self) -> None:
        shell = os.environ.get("SHELL") or "/bin/zsh"
        child_pid, master_fd = pty.fork()
        if child_pid == 0:
            os.chdir(self._repository_root)
            environment = os.environ.copy()
            environment.update(TERM="xterm-256color", COLORTERM="truecolor")
            login_name = f"-{Path(shell).name}"
            os.execvpe(shell, [login_name], environment)
        self._child_pid = child_pid
        self._master_fd = master_fd
        _set_pty_size(master_fd, rows=24, cols=80)
        os.set_blocking(master_fd, False)

    def _start_server(self) -> None:
        listener = socket.create_server(("127.0.0.1", 0))
        self._port = listener.getsockname()[1]
        try:
            self._server = serve(
                self._handle_connection,
                sock=listener,
                origins=[_LOCAL_ORIGIN],
                compression=None,
                process_request=self._process_request,
            )
        except BaseException:
            listener.close()
            self._port = None
            raise
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True,
        )
        self._server_thread.start()

    def _handle_connection(self, connection: ServerConnection) -> None:
        path = urlsplit(connection.request.path).path
        supplied = path.removeprefix("/terminal/")
        if not path.startswith("/terminal/") or not secrets.compare_digest(
            supplied,
            self._token,
        ):
            connection.close(1008, "invalid terminal capability")
            return
        client = self._attach_client(connection)
        sender = threading.Thread(
            target=self._send_output,
            args=(client,),
            daemon=True,
        )
        sender.start()
        try:
            for message in connection:
                self._receive_message(connection, message)
        except ConnectionClosed:
            pass
        finally:
            self._detach_client(client)
            sender.join(timeout=2)

    def _attach_client(self, connection: ServerConnection) -> _Client:
        with self._client_lock:
            previous = self._client
            replay_size = os.fstat(self._transcript.fileno()).st_size
            client = _Client(connection, queue.Queue(), replay_size)
            self._client = client
        if previous is not None:
            previous.output.put(None)
            previous.connection.close(1000, "terminal reattached")
        return client

    def _detach_client(self, client: _Client) -> None:
        with self._client_lock:
            if self._client is client:
                self._client = None
            client.output.put(None)

    def _close_client(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            client.output.put(None)
            client.connection.close(1001, "terminal shutting down")

    def _send_output(self, client: _Client) -> None:
        try:
            client.connection.send('{"type":"replay-start"}')
            offset = 0
            while offset < client.replay_size:
                chunk = os.pread(
                    self._transcript.fileno(),
                    min(65536, client.replay_size - offset),
                    offset,
                )
                if not chunk:
                    break
                client.connection.send(chunk)
                offset += len(chunk)
            client.connection.send('{"type":"replay-end"}')
            while (chunk := client.output.get()) is not None:
                client.connection.send(chunk)
        except (ConnectionClosed, OSError):
            return

    def _receive_message(
        self,
        connection: ServerConnection,
        message: str | bytes,
    ) -> None:
        if isinstance(message, bytes):
            self._write_input(message)
            return
        try:
            payload = json.loads(message)
            rows = payload["rows"]
            cols = payload["cols"]
            valid = (
                payload.get("type") == "resize"
                and type(rows) is int
                and type(cols) is int
                and 1 <= rows <= 1000
                and 1 <= cols <= 1000
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            valid = False
        if not valid or self._master_fd is None:
            connection.close(1003, "invalid terminal resize")
            return
        _set_pty_size(self._master_fd, rows=rows, cols=cols)

    def _write_input(self, data: bytes) -> None:
        remaining = memoryview(data)
        while remaining and not self._stopping.is_set():
            master_fd = self._master_fd
            if master_fd is None:
                return
            try:
                written = os.write(master_fd, remaining)
            except OSError as error:
                if error.errno in {errno.EBADF, errno.EIO}:
                    return
                if error.errno not in {errno.EAGAIN, errno.EWOULDBLOCK}:
                    raise
                try:
                    select.select([], [master_fd], [], 0.1)
                except OSError:
                    return
                continue
            remaining = remaining[written:]

    def _process_request(
        self,
        connection: ServerConnection,
        request: Request,
    ) -> Response | None:
        parts = urlsplit(request.path)
        if parts.path.startswith("/terminal/"):
            if not self._terminal_origin_allowed(request):
                return connection.respond(403, "invalid terminal origin")
            return None
        if parts.path != f"/launch/{self._token}":
            return None
        values = parse_qs(parts.query)
        target_values = values.get("target", [])
        if len(target_values) != 1:
            return connection.respond(400, "invalid launch target")
        try:
            target = target_values[0]
            _local_join_parts(target)
        except ValueError:
            return connection.respond(400, "invalid launch target")
        target_matches = self._target is not None and secrets.compare_digest(
            target,
            self._target,
        )
        if not target_matches:
            return connection.respond(400, "invalid launch target")
        endpoint = f"ws://127.0.0.1:{self._port}/terminal/{self._token}"
        descriptor = json.dumps(
            {"version": 1, "endpoint": endpoint},
            separators=(",", ":"),
        )
        html = (
            "<!doctype html><meta charset=utf-8><script>"
            f"window.name={json.dumps(descriptor)};"
            f"location.replace({json.dumps(target)})"
            "</script>"
        )
        response = connection.respond(200, html)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "text/html; charset=utf-8"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def _terminal_origin_allowed(self, request: Request) -> bool:
        if self._target is None:
            return False
        target = urlsplit(self._target)
        expected = f"{target.scheme}://{target.netloc}"
        try:
            supplied = request.headers.get("Origin")
        except MultipleValuesError:
            return False
        return supplied is not None and secrets.compare_digest(
            supplied,
            expected,
        )

    def _read_output(self) -> None:
        while self._master_fd is not None:
            try:
                data = os.read(self._master_fd, 65536)
            except OSError as error:
                if error.errno in {errno.EBADF, errno.EIO}:
                    return
                if error.errno in {errno.EAGAIN, errno.EWOULDBLOCK}:
                    self._stopping.wait(0.01)
                    continue
                raise
            if not data:
                return
            with self._client_lock:
                self._transcript.write(data)
                self._transcript.flush()
                if self._client is not None:
                    self._client.output.put(data)

    def _stop_shell(self) -> None:
        child_pid = self._child_pid
        master_fd = self._master_fd
        self._child_pid = None
        self._master_fd = None
        if master_fd is not None:
            os.close(master_fd)
        if child_pid is None:
            return
        session_jobs = _session_jobs(child_pid)
        try:
            os.killpg(child_pid, signal.SIGHUP)
        except PermissionError:
            os.kill(child_pid, signal.SIGHUP)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 1
        reaped = False
        while time.monotonic() < deadline:
            waited, _ = os.waitpid(child_pid, os.WNOHANG)
            if waited == child_pid:
                reaped = True
                break
            time.sleep(0.01)
        if not reaped:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except PermissionError:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(child_pid, 0)
        session_jobs.extend(_session_jobs(child_pid))
        _force_kill(session_jobs)


def _local_join_parts(target: str) -> SplitResult:
    """Validate and split one loopback Hanabi join URL."""

    parts = urlsplit(target)
    path_parts = parts.path.split("/")
    if (
        parts.scheme != "http"
        or parts.hostname not in _LOOPBACK_HOSTS
        or len(path_parts) != 3
        or path_parts[:2] != ["", "join"]
        or _JOIN_TOKEN.fullmatch(path_parts[2]) is None
        or parts.query
        or parts.fragment
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("terminal target must be a local Hanabi join URL")
    return parts


def _set_pty_size(master_fd: int, *, rows: int, cols: int) -> None:
    """Apply one rows-by-columns size to a PTY."""

    size = struct.pack("HHHH", rows, cols, 0, 0)
    fcntl.ioctl(master_fd, termios.TIOCSWINSZ, size)


def _session_jobs(session_id: int) -> list[psutil.Process]:
    """Find jobs that remain in the PTY session after shell exit."""

    jobs = []
    for process in psutil.process_iter(["pid"]):
        if process.pid == session_id:
            continue
        try:
            if os.getsid(process.pid) == session_id:
                jobs.append(process)
        except (PermissionError, ProcessLookupError):
            pass
    return jobs


def _force_kill(processes: list[psutil.Process]) -> None:
    """Bound cleanup for shell jobs that deliberately ignore hangup."""

    unique_processes = {process.pid: process for process in processes}.values()
    for process in unique_processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(list(unique_processes), timeout=1)
