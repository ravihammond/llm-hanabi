"""Deliver completed profiler reports into ordinary player notes in turn order."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

from llm_hanabi.hsm_profiler.client import request_report
from llm_hanabi.hsm_profiler.configuration import ProfilerConfig

from hanabi_live.control_api import ResearchControlClient
from hanabi_live.profiler_actions import project_action_snapshot
from hanabi_live.profiler_notes import format_card_note

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReportTarget:
    """The existing player-note store in one authoritative Game Attempt."""

    control_client: ResearchControlClient
    session_id: str
    table_id: int
    attempt_id: int


@dataclass(frozen=True)
class _ReportRequest:
    """A profiler request paired with immutable boundary card coordinates."""

    config: ProfilerConfig
    socket_path: Path
    target: ReportTarget
    hands: tuple[tuple[int | None, ...], ...]


class ProfilerReportBridge:
    """Own one ordered delivery consumer without storing player notes."""

    def __init__(self) -> None:
        """Start the lightweight consumer for this live session."""
        self._requests: Queue[_ReportRequest | None] = Queue()
        self._stopped = threading.Event()
        self._socket_path: Path | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def __enter__(self) -> ProfilerReportBridge:
        """Return this session's delivery owner."""
        return self

    def __exit__(self, *_args: object) -> None:
        """Release the consumer after its worker has been stopped."""
        self.stop()
        self.join()

    def stop(self) -> None:
        """Stop accepting reports and wake a consumer waiting for work."""
        self._stopped.set()
        self._requests.put(None)

    def join(self) -> None:
        """Wait for delivery cleanup after the profiler worker exits."""
        self._thread.join()

    def activate(self, socket_path: Path | None) -> None:
        """Replace the active attempt, invalidating its pending delivery work.

        Args:
            socket_path: New worker socket, or None before stopping an old worker.
        """
        self._socket_path = socket_path

    def _is_current(self, job: _ReportRequest) -> bool:
        """Check attempt identity and shutdown in one place."""
        return not self._stopped.is_set() and job.socket_path == self._socket_path

    def submit(
        self,
        config: ProfilerConfig,
        socket_path: Path,
        target: ReportTarget,
        hands: list[list[int | None]],
    ) -> None:
        """Queue a boundary with its current physical card orders.

        Args:
            config: The same configuration used by the boundary terminal.
            socket_path: The active attempt's existing profiler socket.
            target: The authoritative attempt and existing control client.
            hands: Card orders at this boundary, copied before they can change.
        """
        if not self._stopped.is_set():
            self._requests.put(
                _ReportRequest(
                    config, socket_path, target, tuple(tuple(hand) for hand in hands)
                )
            )

    def _run(self) -> None:
        """Apply completed reports sequentially through the ordinary API."""
        while not self._stopped.is_set():
            job = self._requests.get()
            if job is None:
                return
            if not self._is_current(job):
                continue
            try:
                self._deliver(job)
            except Exception as error:
                if self._is_current(job):
                    _LOGGER.error(
                        "HSM profiler report turn %s, observer seat %s: %s",
                        job.config.turn,
                        job.config.turn % job.config.num_players,
                        error,
                    )

    def _deliver(self, job: _ReportRequest) -> None:
        """Resolve one canonical report and write its included card notes.

        Args:
            job: Frozen request coordinates and destination for this boundary.

        Raises:
            ValueError: A reported card refers to an empty boundary hand slot.
        """
        # A completed calculation belongs only to the attempt that requested it.
        response = request_report(job.config, str(job.socket_path))
        if not self._is_current(job):
            return
        report = response["document"]["result"]
        snapshot = report["snapshot"]

        # Resolve each semantic card through the hands frozen at this boundary.
        notes = []
        for hand in snapshot["hands"]:
            for card in hand["cards"]:
                order = job.hands[hand["seat"]][card["hand_slot"]]
                if order is None:
                    raise ValueError("Profiler card refers to an empty hand slot.")
                notes.append({"order": order, "note": format_card_note(card)})

        # Deliver notes and action verdicts together to the observer's notebook.
        job.target.control_client.update_profiler_report(
            job.target.session_id,
            {
                "expected_table_id": job.target.table_id,
                "expected_attempt_id": job.target.attempt_id,
                "observer_seat": snapshot["observer_seat"],
                "notes": notes,
                "action_snapshot": project_action_snapshot(report, job.hands),
            },
        )
