"""Local transport fixtures for completed-report note delivery."""

import json
import socketserver
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from types import SimpleNamespace


@contextmanager
def profiler_socket():
    """Serve explicitly completed reports through the ordinary worker protocol.

    Yields:
        The scenario value while its temporary boundary is active.
    """
    # Preserve the profiler socket behavior used by this scenario.
    with tempfile.TemporaryDirectory(prefix="notes-", dir="/tmp") as directory:
        state = SimpleNamespace(
            address=Path(directory) / "hsm.sock", requests=Queue(), responses=Queue()
        )
        server = socketserver.ThreadingUnixStreamServer(
            str(state.address), _profiler_handler(state)
        )
        server.daemon_threads = True
        with server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield state
            finally:
                state.responses.put({"error": "worker stopped"})
                server.shutdown()
                thread.join()


def _profiler_handler(state):
    """Build a transport handler whose reports are supplied by the test.

    Args:
        state: Scenario value for state.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the profiler handler behavior used by this scenario.

    class Handler(socketserver.StreamRequestHandler):
        """Read the real request and release one completed report."""

        def handle(self):
            """Exchange the profiler's ordinary newline-delimited JSON."""
            # Reset acknowledgement must not wait behind an unfinished report.
            request = json.loads(self.rfile.readline())
            if request.get("operation") == "reset":
                response = {
                    "operation": "reset",
                    "attempt_id": request["attempt_id"],
                    "accepted": True,
                }
            else:
                state.requests.put(request)
                response = state.responses.get(timeout=5)
            self.wfile.write(json.dumps(response).encode() + b"\n")

    return Handler


@contextmanager
def note_authority():
    """Record note batches received through the real HTTP client.

    Yields:
        The scenario value while its temporary boundary is active.
    """
    # Preserve the note authority behavior used by this scenario.
    state = SimpleNamespace(
        updates=Queue(), creations=Queue(), actions=[], reject_next=False, attempt=1
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _authority_handler(state))
    state.url = f"http://127.0.0.1:{server.server_port}"
    with server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


def _authority_handler(state):
    """Build the research API fixture at the external HTTP boundary.

    Args:
        state: Scenario value for state.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the authority handler behavior used by this scenario.

    class Handler(BaseHTTPRequestHandler):
        """Serve create/status/restart and record attempted note updates."""

        def do_GET(self):
            """Return the current accepted action prefix."""
            # Preserve the do GET behavior used by this scenario.
            self.reply(
                {"actions": state.actions, "table_id": 7, "attempt_id": state.attempt}
            )

        def do_POST(self):
            """Handle the ordinary research-session operations."""
            # Preserve the do POST behavior used by this scenario.
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/notes"):
                state.updates.put((self.path, self.headers["Authorization"], body))
                rejected, state.reject_next = state.reject_next, False
                self.reply(
                    {"detail": "deliberate rejection"} if rejected else {},
                    status=503 if rejected else 200,
                )
            elif self.path.endswith("/restart"):
                state.attempt += 1
                state.actions = []
                self.reply({"table_id": 7, "attempt_id": state.attempt})
            else:
                state.creations.put(body)
                count = len(body["roster_players"])
                self.reply(
                    {
                        "game_id": "notes",
                        "mode": "single_game",
                        "game_seed": 0,
                        "layout_source": "payload",
                        "seat_order": list(range(count)),
                        "join_links": {},
                        "table_id": 7,
                        "attempt_id": state.attempt,
                        "unified_join_link": "http://localhost/join/notes",
                        "capabilities": ["unified_manual_v1"],
                    }
                )

        def reply(self, payload, status=200):
            """Send one JSON response through the HTTP protocol.

            Args:
                payload: Scenario payload supplied to the boundary.
                status: Scenario value for status.
            """
            # Preserve the reply behavior used by this scenario.
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *_args):
            # Preserve the log message behavior used by this scenario.
            """Keep the test transport quiet.

            Args:
                _args: Scenario value for args.
            """

    return Handler


class ProfilerTerminal:
    """Stand in for terminal process launches while retaining real socket IPC."""

    def __init__(self, address):
        """Select the attempt's worker socket.

        Args:
            address: Scenario value for address.
        """
        # Keep the scenario state on this double for later observations.
        self.session_directory = address.parent

    def reset_sessions(self, *, preserve_worker=False):
        """Let the test own external worker process replacement.

        Args:
            preserve_worker: Whether production would retain the existing worker.
        """
        # The fixture's context owns the worker, so either reset keeps it alive.
        del preserve_worker

    def start_session(self, *_args, **_kwargs):
        # Preserve the start session behavior used by this scenario.
        """Let the test's socket server supply completed profiler reports.

        Args:
            _args: Scenario value for args.
            _kwargs: Scenario value for kwargs.
        """


def report(observer, cards, actions=(), turn=None):
    """Build a completed response from independently supplied semantic cards.

    Args:
        observer: Acting seat whose perspective supplies the notes.
        cards: Test cards carrying their hand seat and canonical semantic fields.
        actions: Canonical action rows included in this report.
        turn: Completed action count; defaults to the observer for short examples.

    Returns:
        The worker response with one canonical snapshot inside its report.
    """
    # Group the fixture cards by hand without changing their supplied meanings.
    hands = {}
    for item in cards:
        fields = {key: value for key, value in item.items() if key != "seat"}
        hands.setdefault(item["seat"], []).append(fields)
    boundary = observer if turn is None else turn

    # The transport carries semantic results only within its canonical snapshot.
    return {
        "text": "completed report",
        "document": {
            "schema": "hsm-profiler-boundary-v12",
            "result": {
                "acting_seat": observer,
                "turn": boundary,
                "player_names_by_seat": ["Alice", "Bob", "Cathy", "Donald", "Emily"],
                "snapshot": {
                    "boundary": boundary,
                    "observer_seat": observer,
                    "hands": [
                        {"seat": seat, "cards": contents}
                        for seat, contents in hands.items()
                    ],
                    "actions": list(actions),
                },
            },
        },
    }


def card(seat, slot, meaning="grounded", identities=()):
    """Describe one external report card with explicit identity alternatives.

    Args:
        seat: Physical hand seat used to group cards in the fixture report.
        slot: Current zero-based hand slot.
        meaning: Canonical meaning field receiving the supplied identities.
        identities: Exact identity codes independently chosen by the test.

    Returns:
        One semantic card and its fixture-only hand seat.
    """
    # Keep every established meaning present even when this example leaves it empty.
    meanings = {
        name: []
        for name in (
            "good_touch",
            "play",
            "prompt",
            "finesse",
            "five_save",
            "two_save",
            "critical_save",
            "trash",
            "duplicated",
        )
    }
    if meaning != "grounded":
        meanings[meaning] = list(identities)

    # Physical identity and Grounded facts never create positive note candidates.
    return {
        "seat": seat,
        "card_id": seat * 5 + slot,
        "hand_slot": slot,
        "physical_identity": "R1",
        "grounded": list(identities) if meaning == "grounded" else [],
        "known_trash": False,
        "note_identities": (
            list(identities) if meaning not in {"grounded", "trash"} else []
        ),
        "meanings": meanings,
        "ready": {"play": [], "prompt": [], "finesse": []},
        "conditions": [],
    }
