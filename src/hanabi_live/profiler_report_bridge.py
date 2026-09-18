"""Deliver completed profiler reports into ordinary player notes in turn order."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

from rl.hsm_profiler.client import request_report
from rl.hsm_profiler.configuration import ProfilerConfig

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
    attempt_id: str | None


class ProfilerReportBridge:
    """Own one ordered delivery consumer without storing player notes."""

    def __init__(self) -> None:
        """Start the lightweight consumer for this live session.

        """

        # Create the ordered request queue and start its single delivery consumer.
        self._requests: Queue[_ReportRequest | None] = Queue()
        self._stopped = threading.Event()
        self._active_attempt: tuple[Path | None, str | None] = (None, None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def __enter__(self) -> ProfilerReportBridge:
        """Return this session's delivery owner.

        Returns:
            This active report bridge.
        """

        # Use this existing consumer as the context-managed delivery owner.
        return self

    def __exit__(self, *_args: object) -> None:
        """Release the consumer after its worker has been stopped.

        Args:
            _args: Context-manager exception details, accepted without changing cleanup.
        """

        # Signal shutdown before waiting for the delivery thread to finish.
        self.stop()
        self.join()

    def stop(self) -> None:
        """Stop accepting reports and wake a consumer waiting for work.

        """

        # Set the stop flag and wake a blocked queue read with the shutdown sentinel.
        self._stopped.set()
        self._requests.put(None)

    def join(self) -> None:
        """Wait for delivery cleanup after the profiler worker exits.

        """

        # Wait until the existing delivery thread has completed its cleanup.
        self._thread.join()

    def activate(self, socket_path: Path | None, attempt_id: str | None = None) -> None:
        """Replace the active attempt, invalidating its pending delivery work.

        Args:
            socket_path: New worker socket, or None before stopping an old worker.
            attempt_id: Worker attempt token, independent of the authority's ID.
        """
        # Replace both coordinates together when the same worker serves a new game.
        self._active_attempt = (socket_path, attempt_id)

    def _is_current(self, job: _ReportRequest) -> bool:
        """Check both attempt coordinates and shutdown in one place.

        Args:
            job: Frozen worker request and authoritative delivery destination.

        Returns:
            Whether this request still belongs to the current active attempt.
        """
        # A reused socket alone cannot identify the game that requested a report.
        return (
            not self._stopped.is_set()
            and (job.socket_path, job.attempt_id) == self._active_attempt
        )

    def submit(
        self,
        config: ProfilerConfig,
        socket_path: Path,
        target: ReportTarget,
        hands: list[list[int | None]],
        *,
        attempt_id: str | None = None,
    ) -> None:
        """Queue a boundary with its current physical card orders.

        Args:
            config: The same configuration used by the boundary terminal.
            socket_path: The active attempt's existing profiler socket.
            target: The authoritative attempt and existing control client.
            hands: Card orders at this boundary, copied before they can change.
            attempt_id: Worker attempt token frozen with this boundary request.
        """
        # Keep the original attempt even if this job waits behind a calculation.
        if not self._stopped.is_set():
            self._requests.put(
                _ReportRequest(
                    config,
                    socket_path,
                    target,
                    tuple(tuple(hand) for hand in hands),
                    attempt_id,
                )
            )

    def _run(self) -> None:
        """Apply completed reports sequentially through the ordinary API.

        """

        # Consume requests in order, discard stale attempts, and log delivery errors only
        # for the active attempt.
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
        arguments = {} if job.attempt_id is None else {"attempt_id": job.attempt_id}
        response = request_report(job.config, str(job.socket_path), **arguments)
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
        payload = {
            "expected_table_id": job.target.table_id,
            "expected_attempt_id": job.target.attempt_id,
            "observer_seat": snapshot["observer_seat"],
            "notes": notes,
            "action_snapshot": project_action_snapshot(report, job.hands),
        }
        if self._is_current(job):
            job.target.control_client.update_profiler_report(
                job.target.session_id, payload
            )
