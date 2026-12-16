"""Reconcile online W&B history with the last durable training checkpoint."""

from contextlib import contextmanager
import io
import os
import struct
import threading

from flax import serialization
import jax
import wandb

# JAX dispatches callbacks from worker threads, all sharing the process's W&B run.
_active_history = None
_OFFSET = struct.Struct("<Q")


def record_metrics(document, *, device=None):
    """Write a metric row through the active run, including from JAX callbacks.

    Args:
        document: Existing metric names and values for a single W&B row.
        device: Device index for per-policy training callbacks, otherwise None.
    """
    # Direct training calls can still manage their own logging destination.
    if _active_history is None:
        wandb.log(document)
    else:
        _active_history.log(document, device)


def _pack(value):
    """Convert plots and device scalars to portable data for replay.

    Args:
        value: One metric value or figure.

    Returns:
        A portable scalar, array or image payload.
    """
    # Keep evaluation figures as images so recovery never reruns an evaluation.
    if hasattr(value, "savefig"):
        buffer = io.BytesIO()
        value.savefig(buffer, format="png")
        return buffer.getvalue()
    return jax.device_get(value) if isinstance(value, jax.Array) else value


def _unpack(value):
    """Restore any pending image from its original rendered pixels.

    Args:
        value: A value read from the saved metric stream.

    Returns:
        A W&B image or the original measurement.
    """
    # Metric documents otherwise contain ordinary scalar or array measurements.
    if isinstance(value, bytes):
        from PIL import Image

        return wandb.Image(Image.open(io.BytesIO(value)).copy())
    return value


class MetricHistory:
    """Use the W&B row number independently of the model's update counter."""

    def __init__(self, run, cursor, rows, offsets):
        """Replay only the missing suffix, seeking directly to its first row.

        Args:
            run: Connected W&B run.
            cursor: First row following the latest checkpoint.
            rows: Binary stream of training records.
            offsets: Fixed-width positions of completed records.
        """
        # Each offset points just past a row. Ignore any tail beyond the checkpoint.
        self.run = run
        self.cursor = cursor
        self.rows = rows
        self.offsets = offsets
        self.lock = threading.Lock()
        self.devices = jax.device_count()
        self.pending = {}
        start = min(run.starting_step, cursor)
        offsets.seek(_OFFSET.size * max(0, start - 1))
        rows.seek(self._end() if start else 0)
        for step in range(start, cursor):
            size = self._end() - rows.tell()
            if size <= 0:
                raise ValueError("Invalid recovery metric offset")
            entry = serialization.msgpack_restore(rows.read(size))
            run.log(jax.tree.map(_unpack, entry), step=step, commit=True)
        rows.truncate()
        offsets.truncate()

    def _end(self):
        """Read a single durable position from the fixed-width index.

        Returns:
            The byte position following the next saved record.
        """
        # A missing row must never look like a valid empty upload.
        data = self.offsets.read(_OFFSET.size)
        if len(data) != _OFFSET.size:
            raise ValueError("Missing recovery metric history")
        return _OFFSET.unpack(data)[0]

    def log(self, document, device):
        """Order per-device callbacks so restarting cannot switch policy rows.

        Args:
            document: Metric values for one callback.
            device: Device index or None for a host record.
        """
        # The first and last devices can finish a scan at different times.
        with self.lock:
            if device is None or self.devices == 1:
                self._append(document)
                return
            step = int(document["UpdateStep"])
            group = self.pending.setdefault(step, {})
            group[int(device)] = document
            if len(group) == self.devices:
                for number in range(self.devices):
                    self._append(group[number])
                del self.pending[step]

    def _append(self, document):
        """Keep live metrics flowing and skip rows already received by W&B.

        Args:
            document: One ordered record for local storage and upload.
        """
        # A killed allocation may have published more rows than it checkpointed.
        row = jax.tree.map(_pack, document)
        self.rows.write(serialization.msgpack_serialize(row, in_place=True))
        self.offsets.write(_OFFSET.pack(self.rows.tell()))
        if self.cursor >= self.run.starting_step:
            self.run.log(jax.tree.map(_unpack, row), step=self.cursor, commit=True)
        self.cursor += 1

    def sync(self):
        """Commit metric data before publishing the matching training state.

        Returns:
            Number of durable records covered by the next checkpoint.
        """
        # The checkpoint only needs one row number regardless of run length.
        if self.pending:
            raise RuntimeError("Missing device metrics at checkpoint boundary")
        for stream in (self.rows, self.offsets):
            stream.flush()
            os.fsync(stream.fileno())
        return self.cursor


@contextmanager
def metric_history(root, run, cursor):
    """Share a single online writer between device callbacks and the host loop.

    Args:
        root: Directory containing the checkpoint and matching metric files.
        run: Online W&B run bound to this allocation.
        cursor: Next record number at the last successful checkpoint.

    Yields:
        The host writer responsible for recording and replaying metrics.
    """
    global _active_history

    # Buffered writes avoid a filesystem sync for each training update.
    with (
        (root / "metrics").open("a+b") as rows,
        (root / "offsets").open("a+b") as offsets,
    ):
        _active_history = MetricHistory(run, cursor, rows, offsets)
        try:
            yield _active_history
        finally:
            _active_history = None
