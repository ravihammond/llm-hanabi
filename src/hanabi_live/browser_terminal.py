"""One local browser terminal owned by a Hanabi.live process."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import queue
import re
import secrets
import select
import shlex
import signal
import socket
import struct
import sys
import tempfile
import termios
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Literal
from urllib.parse import SplitResult, parse_qs, urlencode, urlsplit

import psutil
from websockets.datastructures import MultipleValuesError
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.sync.server import ServerConnection, serve

from hanabi_live._terminal_shell import shell_environment

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
_LOCAL_ORIGIN = re.compile(r"http://(?:127\.0\.0\.1|localhost)(?::\d+)?")
_JOIN_TOKEN = re.compile(r"[A-Za-z0-9_-]+")
TerminalSessionId = int | Literal["worker"]


@dataclass(eq=False)
class _Client:
    """One attached browser and its non-blocking output queue."""

    connection: ServerConnection
    output: queue.Queue[str | bytes | _Replay | _SessionOutput | None]


@dataclass(frozen=True)
class _Replay:
    """One atomic transcript replay request."""

    transcript: BinaryIO
    size: int
    generation: int | None = None
    boundary: TerminalSessionId | None = None


@dataclass(frozen=True)
class _SessionOutput:
    """Keep live profiler output attached to its original attempt generation."""

    generation: int
    data: bytes


@dataclass
class _Session:
    """One persistent profiler shell and its transcript."""

    generation: int
    boundary: TerminalSessionId
    child_pid: int
    master_fd: int
    transcript: BinaryIO
    command: tuple[str, ...]
    reader_thread: threading.Thread | None = None
    closed: bool = False
    failed: bool = False


class BrowserTerminal:
    """Own one host shell and its loopback browser bridge."""

    def __init__(self, *, repository_root: Path, profiler: bool = False) -> None:
        """Initialize the terminal resources without starting child processes."""
        self._repository_root = repository_root.resolve()
        self._profiler = profiler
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
        self._sessions: dict[TerminalSessionId, _Session] = {}
        self._generation = 0
        self._active_boundary: TerminalSessionId | None = None
        self._requested_boundary: TerminalSessionId = 0
        self._rows = 24
        self._cols = 80
        self._session_directory: tempfile.TemporaryDirectory | None = None

    @property
    def session_directory(self) -> Path:
        """Return the private socket directory for the current profiler attempt."""
        if self._session_directory is None:
            raise RuntimeError("no profiler attempt has started")
        return Path(self._session_directory.name)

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

        if self._server is not None:
            return
        try:
            if not self._profiler:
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

    def reset_sessions(self, *, preserve_worker: bool = False) -> None:
        """Discard an attempt while optionally retaining its shared worker.

        Args:
            preserve_worker: Keep the existing worker PTY, process, and socket
                directory while clearing its old transcript and all turn shells.
        """

        if not self._profiler:
            raise RuntimeError("profiler sessions require profiler mode")
        with self._client_lock:
            worker = self._sessions.get("worker") if preserve_worker else None
            sessions = [
                session for session in self._sessions.values() if session is not worker
            ]
            self._sessions = {} if worker is None else {"worker": worker}
            self._generation += 1
            # The retained process keeps compiling, but its old attempt cannot replay.
            if worker is not None:
                worker.generation = self._generation
                worker.transcript.seek(0)
                worker.transcript.truncate()
            self._active_boundary = None
            self._requested_boundary = 0
            if self._client is not None:
                control = {
                    "type": "profiler-reset",
                    "generation": self._generation,
                }
                self._client.output.put(json.dumps(control, separators=(",", ":")))
        for session in sessions:
            self._stop_session(session)
        if worker is None:
            if self._session_directory is not None:
                self._session_directory.cleanup()
            self._session_directory = tempfile.TemporaryDirectory(prefix="hsm-")

    def start_session(
        self,
        turn: TerminalSessionId,
        command: tuple[str, ...],
        *,
        environment: dict[str, str] | None = None,
    ) -> None:
        """Start one persistent profiler shell for a decision boundary."""

        if not self._profiler:
            raise RuntimeError("profiler sessions require profiler mode")
        if not _valid_session_id(turn) or not command:
            raise ValueError("invalid profiler session")
        with self._client_lock:
            if turn in self._sessions:
                return
            generation = self._generation
        child_pid, master_fd = self._spawn_shell(environment, initial_command=command)
        session = _Session(
            generation,
            turn,
            child_pid,
            master_fd,
            tempfile.TemporaryFile(),
            tuple(command),
        )
        try:
            reader = threading.Thread(
                target=self._read_session_output,
                args=(session,),
                daemon=True,
            )
            session.reader_thread = reader
            with self._client_lock:
                if generation != self._generation:
                    raise RuntimeError(
                        "profiler attempt changed during session startup"
                    )
                self._sessions[turn] = session
                available = self._available_session()
                if available is not None:
                    self._activate_boundary(available)
            reader.start()
        except BaseException:
            self._stop_session(session)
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
        if self._profiler:
            with self._client_lock:
                sessions = list(self._sessions.values())
                self._sessions = {}
            for session in sessions:
                self._stop_session(session)
        else:
            self._stop_shell()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)
            self._reader_thread = None
        if not self._transcript.closed:
            self._transcript.close()
        if self._session_directory is not None:
            self._session_directory.cleanup()
            self._session_directory = None

    def _start_shell(self) -> None:
        """Start the interactive shell for ordinary terminal mode."""
        child_pid, master_fd = self._spawn_shell()
        self._child_pid = child_pid
        self._master_fd = master_fd

    def _spawn_shell(
        self,
        overrides: dict[str, str] | None = None,
        *,
        initial_command: tuple[str, ...] = (),
    ) -> tuple[int, int]:
        """Start one repository-local interactive shell without forking."""

        shell = os.environ.get("SHELL") or "/bin/zsh"
        environment = shell_environment(shell, overrides, initial_command)
        master_fd, slave_fd = os.openpty()
        child_pid = None
        try:
            slave_path = os.ttyname(slave_fd)
            _set_pty_size(master_fd, rows=self._rows, cols=self._cols)
            os.set_blocking(master_fd, False)
            # Reopen the slave after setsid so the child can acquire terminal control.
            file_actions = (
                (os.POSIX_SPAWN_CLOSE, master_fd),
                (os.POSIX_SPAWN_CLOSE, slave_fd),
                (os.POSIX_SPAWN_OPEN, 0, slave_path, os.O_RDWR, 0),
                (os.POSIX_SPAWN_DUP2, 0, 1),
                (os.POSIX_SPAWN_DUP2, 0, 2),
            )
            child_pid = os.posix_spawn(
                sys.executable,
                (
                    sys.executable,
                    "-m",
                    "hanabi_live._terminal_shell",
                    str(self._repository_root),
                    shell,
                ),
                environment,
                file_actions=file_actions,
                setsid=True,
            )
            if initial_command and "HANABI_LIVE_INITIAL_COMMAND" not in environment:
                self._write_fd(master_fd, (shlex.join(initial_command) + "\n").encode())
        except BaseException:
            os.close(master_fd)
            if child_pid is not None:
                _stop_process(child_pid)
            raise
        finally:
            os.close(slave_fd)
        return child_pid, master_fd

    def _start_server(self) -> None:
        """Start the loopback WebSocket bridge on an available port."""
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
        """Validate the browser capability and process its terminal messages."""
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
        """Attach a browser and queue its retained transcript."""
        with self._client_lock:
            previous = self._client
            replay = self._current_replay()
            client = _Client(connection, queue.Queue())
            client.output.put(replay)
            self._client = client
        if previous is not None:
            previous.output.put(None)
            previous.connection.close(1000, "terminal reattached")
        return client

    def _detach_client(self, client: _Client) -> None:
        """Detach the browser without stopping its shell."""
        with self._client_lock:
            if self._client is client:
                self._client = None
            client.output.put(None)

    def _close_client(self) -> None:
        """Close the current browser connection during shutdown."""
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            client.output.put(None)
            client.connection.close(1001, "terminal shutting down")

    def _send_output(self, client: _Client) -> None:
        """Send queued transcript and live output to one browser."""
        try:
            while (item := client.output.get()) is not None:
                if isinstance(item, _Replay):
                    self._send_replay(client.connection, item)
                elif isinstance(item, _SessionOutput):
                    self._send_session_output(client.connection, item)
                else:
                    client.connection.send(item)
        except (ConnectionClosed, OSError):
            return

    def _send_session_output(
        self, connection: ServerConnection, output: _SessionOutput
    ) -> None:
        """Publish queued bytes only while their original attempt is current.

        Args:
            connection: Browser receiving the selected profiler terminal.
            output: Live bytes tagged before they entered the sender queue.
        """
        # Share replay's lock so a reset cannot overtake a checked live write.
        with self._client_lock:
            if output.generation == self._generation:
                connection.send(output.data)

    def _current_replay(self) -> _Replay:
        """Describe the retained transcript for the selected terminal."""
        if not self._profiler:
            size = os.fstat(self._transcript.fileno()).st_size
            return _Replay(self._transcript, size)
        boundary = self._active_boundary
        if boundary is None or boundary not in self._sessions:
            return _Replay(self._transcript, 0, self._generation, 0)
        session = self._sessions[boundary]
        size = os.fstat(session.transcript.fileno()).st_size
        return _Replay(session.transcript, size, session.generation, boundary)

    def _send_replay(
        self,
        connection: ServerConnection,
        replay: _Replay,
    ) -> None:
        """Send a transcript only while its attempt is current."""
        if replay.generation is None:
            self._send_replay_contents(connection, replay)
            return
        with self._client_lock:
            if replay.generation != self._generation:
                return
            self._send_replay_contents(connection, replay)

    def _send_replay_contents(
        self,
        connection: ServerConnection,
        replay: _Replay,
    ) -> None:
        """Send the transcript between its replay control messages."""
        control = {"type": "replay-start"}
        if replay.generation is not None:
            control.update(
                generation=replay.generation,
                boundary=replay.boundary,
            )
        connection.send(json.dumps(control, separators=(",", ":")))
        offset = 0
        while offset < replay.size:
            chunk = os.pread(
                replay.transcript.fileno(),
                min(65536, replay.size - offset),
                offset,
            )
            if not chunk:
                break
            connection.send(chunk)
            offset += len(chunk)
        control["type"] = "replay-end"
        connection.send(json.dumps(control, separators=(",", ":")))

    def _receive_message(
        self,
        connection: ServerConnection,
        message: str | bytes,
    ) -> None:
        """Route terminal input, navigation, and resize messages."""
        if isinstance(message, bytes):
            self._write_input(message)
            return
        try:
            payload = json.loads(message)
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = None
        if self._profiler and self._receive_selection(payload):
            return
        if not self._receive_resize(payload):
            connection.close(1003, "invalid terminal control")

    def _receive_selection(self, payload: object) -> bool:
        """Select the requested worker or available decision terminal."""
        if not isinstance(payload, dict) or payload.get("type") != "select-boundary":
            return False
        boundary = payload.get("boundary")
        if not _valid_session_id(boundary):
            return False
        with self._client_lock:
            self._requested_boundary = boundary
            available = self._available_session()
            if available is not None:
                self._activate_boundary(available, force=True)
            else:
                self._active_boundary = None
                if self._client is not None:
                    self._client.output.put(self._current_replay())
        return True

    def _available_session(self) -> TerminalSessionId | None:
        """Select the requested worker or the latest available turn at its boundary."""
        requested = self._requested_boundary
        if requested == "worker":
            return "worker" if "worker" in self._sessions else None
        turns = [
            turn for turn in self._sessions if type(turn) is int and turn <= requested
        ]
        return max(turns, default=None)

    def _receive_resize(self, payload: object) -> bool:
        """Apply a valid browser terminal size to the active shells."""
        if not isinstance(payload, dict) or payload.get("type") != "resize":
            return False
        rows = payload.get("rows")
        cols = payload.get("cols")
        if not (
            type(rows) is int
            and type(cols) is int
            and 1 <= rows <= 1000
            and 1 <= cols <= 1000
        ):
            return False
        self._rows = rows
        self._cols = cols
        if self._profiler:
            with self._client_lock:
                fds = [session.master_fd for session in self._sessions.values()]
        else:
            fds = [] if self._master_fd is None else [self._master_fd]
        for master_fd in fds:
            _set_pty_size(master_fd, rows=rows, cols=cols)
        return bool(fds) or self._profiler

    def _activate_boundary(
        self, boundary: TerminalSessionId, *, force: bool = False
    ) -> None:
        """Select a terminal and queue its retained transcript."""
        if self._active_boundary == boundary and not force:
            return
        self._active_boundary = boundary
        if self._client is not None:
            self._client.output.put(self._current_replay())

    def _write_input(self, data: bytes) -> None:
        """Forward browser input to the selected interactive shell."""
        if self._profiler:
            with self._client_lock:
                session = self._sessions.get(self._active_boundary)
                master_fd = None if session is None else session.master_fd
        else:
            master_fd = self._master_fd
        if master_fd is not None:
            self._write_fd(master_fd, data)

    def _process_request(
        self,
        connection: ServerConnection,
        request: Request,
    ) -> Response | None:
        """Authorize loopback bootstrap and terminal WebSocket requests."""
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
        descriptor_data = {"version": 1, "endpoint": endpoint}
        if self._profiler:
            descriptor_data["mode"] = "hsm-profiler"
        descriptor = json.dumps(descriptor_data, separators=(",", ":"))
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
        """Validate the browser origin against the selected local join URL."""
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
        """Drain ordinary shell output to its transcript and browser."""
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

    def _read_session_output(self, session: _Session) -> None:
        """Retain each shell output and publish it when selected."""
        while not self._stopping.is_set():
            generation = session.generation
            try:
                data = os.read(session.master_fd, 65536)
            except OSError as error:
                if error.errno in {errno.EBADF, errno.EIO}:
                    session.failed = not session.closed
                    return
                if error.errno in {errno.EAGAIN, errno.EWOULDBLOCK}:
                    self._stopping.wait(0.01)
                    continue
                session.failed = True
                raise
            if not data:
                session.failed = not session.closed
                return
            with self._client_lock:
                # Bytes read before migration belong to the discarded attempt.
                if generation != self._generation:
                    continue
                session.transcript.write(data)
                session.transcript.flush()
                visible = (
                    session.generation == self._generation
                    and session.boundary == self._active_boundary
                )
                if visible and self._client is not None:
                    self._client.output.put(_SessionOutput(generation, data))

    def _write_fd(self, master_fd: int, data: bytes) -> None:
        """Write terminal input while handling nonblocking PTY backpressure."""
        remaining = memoryview(data)
        while remaining and not self._stopping.is_set():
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

    def _stop_shell(self) -> None:
        """Close the ordinary PTY and stop its process tree."""
        child_pid = self._child_pid
        master_fd = self._master_fd
        self._child_pid = None
        self._master_fd = None
        if master_fd is not None:
            os.close(master_fd)
        if child_pid is None:
            return
        _stop_process(child_pid)

    def _stop_session(self, session: _Session) -> None:
        """Close one profiler PTY and release its processes and transcript."""
        session.closed = True
        try:
            os.close(session.master_fd)
        except OSError as error:
            if error.errno != errno.EBADF:
                raise
        _stop_process(session.child_pid)
        if session.reader_thread is not None:
            session.reader_thread.join(timeout=2)
        if not session.transcript.closed:
            session.transcript.close()


def _valid_session_id(value: object) -> bool:
    """Return whether a terminal identity names a boundary or the worker."""
    return value == "worker" or (type(value) is int and value >= 0)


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
    try:
        for process in psutil.process_iter(["pid"]):
            if process.pid == session_id:
                continue
            try:
                if os.getsid(process.pid) == session_id:
                    jobs.append(process)
            except (PermissionError, ProcessLookupError):
                pass
    except PermissionError:
        # Restricted hosts still allow cleanup of the known owned process group.
        return jobs
    return jobs


def _stop_process(child_pid: int) -> None:
    """Stop one PTY process group and reap its shell."""

    session_jobs = _session_jobs(child_pid)
    try:
        os.killpg(child_pid, signal.SIGHUP)
    except PermissionError:
        os.kill(child_pid, signal.SIGHUP)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        try:
            waited, _ = os.waitpid(child_pid, os.WNOHANG)
        except ChildProcessError:
            waited = child_pid
        if waited == child_pid:
            break
        time.sleep(0.01)
    else:
        try:
            os.killpg(child_pid, signal.SIGKILL)
        except PermissionError:
            os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(child_pid, 0)
        except ChildProcessError:
            pass
    session_jobs.extend(_session_jobs(child_pid))
    _force_kill(session_jobs)


def _force_kill(processes: list[psutil.Process]) -> None:
    """Bound cleanup for shell jobs that deliberately ignore hangup."""

    unique_processes = {process.pid: process for process in processes}.values()
    for process in unique_processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(list(unique_processes), timeout=1)
