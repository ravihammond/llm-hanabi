"""Reconcile online W&B history with the last durable training checkpoint."""

import io
import os
import struct
from contextlib import contextmanager

import jax
import wandb
from flax import serialization

# The host owns a single reporting stream for this allocation.
_active_history = None
_OFFSET = struct.Struct("<Q")


def define_axes(run, trainer, metrics):
    """Index each selected section by completed work on the learning task.

    Args:
        run: Connected W&B run for this allocation.
        trainer: Entry point that owns the experiment.
        metrics: Selection grouped by phase.
    """
    # Every policy completes the same number of environment steps. Supervised
    # cloning instead has epochs, including the validation split.
    if any(metrics.values()):
        axis = "epoch" if trainer == "bc" else "environment_steps"
        run.define_metric(axis)
        for phase, names in metrics.items():
            if names:
                run.define_metric(f"{phase}/*", step_metric=axis)


def record_metrics(document):
    """Write one scheduled row through the active run.

    Args:
        document: Existing metric names and values for a single W&B row.
    """
    # Direct training calls can still manage their own logging destination.
    if _active_history is None:
        wandb.log(document)
    else:
        _active_history.log(document)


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

    def log(self, document):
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
        for stream in (self.rows, self.offsets):
            stream.flush()
            os.fsync(stream.fileno())
        return self.cursor


@contextmanager
def metric_history(root, run, cursor):
    """Attach the online writer while the host owns this allocation.

    Args:
        root: Directory containing the checkpoint and matching metric files.
        run: Online W&B run bound to this allocation.
        cursor: Next record number at the last successful checkpoint.

    Yields:
        The host writer responsible for recording and replaying metrics.
    """
    global _active_history

    # Buffered writes avoid a filesystem sync for each report.
    with (
        (root / "metrics").open("a+b") as rows,
        (root / "offsets").open("a+b") as offsets,
    ):
        _active_history = MetricHistory(run, cursor, rows, offsets)
        try:
            yield _active_history
        finally:
            _active_history = None
