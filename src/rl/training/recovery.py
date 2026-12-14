"""Keep training state and progress together across process and Slurm restarts."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from flax import serialization
import jax
import wandb

from rl.training.metric_history import metric_history, record_metrics

__all__ = ["training_session", "resume_config", "run_chunks", "record_metrics"]


def run_chunks(completed: int, outer_count: int, inner_count: int):
    """Divide training into interruptible scans.

    Args:
        completed: Number of optimizer updates already finished.
        outer_count: Original number of logging and evaluation periods.
        inner_count: Updates in each period.

    Yields:
        The period index, scan length and whether evaluation is due.
    """
    # Split only between updates, keeping the original evaluation and LR schedules.
    index, offset = divmod(completed, inner_count)
    while index < outer_count:
        count = min(32, inner_count - offset)
        offset += count
        yield index, count, offset == inner_count
        if offset == inner_count:
            index += 1
            offset = 0


def _revision():
    """Identify the committed code even when Slurm is using a source archive."""
    # Staged archives have no .git directory, so the submitter supplies their SHA.
    if os.environ.get("HANABI_REVISION"):
        return os.environ["HANABI_REVISION"]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unversioned"


def resume_config(directory, trainer):
    """Load the frozen configuration for a particular training entry point.

    Args:
        directory: Run directory containing the saved identity.
        trainer: Training entry point requesting the configuration.

    Returns:
        The original experiment settings, including the realized random seed.

    Raises:
        ValueError: The checkpoint belongs to another trainer or format.
    """
    # Reject accidental trainer changes before initializing any networks.
    path = Path(directory) / "recovery" / "run.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata["trainer"] != trainer or metadata["version"] != 1:
        raise ValueError(f"Incompatible recovery format or trainer at {path}")
    return metadata["config"]


def _typed_key(value):
    """Recognize JAX typed keys while leaving ordinary uint32 PRNG keys alone."""
    # Typed keys cannot be represented directly by Flax's ndarray serializer.
    return hasattr(value, "dtype") and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    )


def _encode(value):
    """Expose just the numerical data of each typed key."""
    # The matching template supplies the PRNG implementation during recovery.
    return jax.random.key_data(value) if _typed_key(value) else value


def _recover_leaf(example, saved):
    """Rebuild one dynamic leaf with its original key type and device layout."""
    # Host counters and scalar summaries stay in Python.
    if not isinstance(example, jax.Array):
        return saved
    if _typed_key(example):
        saved = jax.random.wrap_key_data(saved, impl=jax.random.key_impl(example))
    if example.shape != saved.shape or example.dtype != saved.dtype:
        raise ValueError("Checkpoint shape or dtype differs from the training template")
    return jax.device_put(saved, example.sharding)


def _publish(path, data, *, prefix=b""):
    """Publish a complete file in one rename on the destination filesystem."""
    # A killed process can only leave its temporary file behind.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(prefix)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class TrainingSession:
    """Own one run's recovery data on the host, outside compiled updates."""

    def __init__(self, root, resume, identity):
        """Select the latest completed save and start the allocation's clock."""
        # A planned short allocation may also specify a boundary count.
        self.root = root
        self.identity = identity
        self.resume = resume
        self.stopping = False
        self.finished = False
        self.remaining = int(os.environ.get("HANABI_STOP_AFTER", 0))
        self.deadline = time.monotonic() + 300
        self.data = None
        self.cursor = 0
        self.history = None
        self.generation = 0
        if resume:
            # Setup may be interrupted before its first save. Missing committed
            # snapshots must still fail closed once the first one was published.
            self.resume = (root / "started").exists() or any(
                root.glob("state-*.msgpack")
            )
            if self.resume:
                self.generation, self.data = self._load()
                self.finished = self.data["final"]
                self.cursor, self.data = self.data["cursor"], self.data["state"]

    def _load(self):
        """Return the last durable state with a matching checksum."""
        # Ignore staging files and try the older generation after a torn write.
        for path in sorted(self.root.glob("state-*.msgpack"), reverse=True):
            with path.open("rb") as stream:
                digest = stream.read(32)
                data = stream.read()
            if digest == self._digest(data):
                return int(path.stem.split("-")[1]), serialization.msgpack_restore(data)
        raise ValueError(f"No valid recovery checkpoint in {self.root}")

    def _digest(self, data):
        """Bind each save to the frozen settings and W&B identity."""
        # A copied checkpoint cannot accidentally be used for another run.
        digest = hashlib.sha256(self.identity)
        digest.update(data)
        return digest.digest()

    def read_frozen(self):
        """Read the frozen reference network needed to build the HDR objective."""
        # Restore the saved partner even if its original file has moved.
        return self.data["frozen"]

    def restore(self, template):
        """Bind stored numerical state to the current model and optimizer functions.

        Args:
            template: Initial trainer state with matching static Flax functions.

        Returns:
            The initial state on first launch or the restored state on restart.
        """
        # Flax keeps static callables out of the serialized state dictionary.
        if not self.resume:
            return template
        restored = serialization.from_state_dict(template, self.data)
        self.data = None
        return jax.tree.map(_recover_leaf, template, restored)

    def request_stop(self, signum, frame):
        """Flag an upcoming timeout without performing I/O inside a signal handler."""
        # Let the running accelerator update finish before saving its result.
        del signum, frame
        self.stopping = True

    def save(self, state, *, final=False):
        """Save the completed update when its interval or allocation ends.

        Args:
            state: Full numerical training state, including all random key streams.
            final: Whether training and final exports have both finished.

        Returns:
            True when the caller should end this allocation early.
        """
        # A host boundary need not copy any tensors until it is time to save.
        self.remaining -= 1
        self.stopping |= self.remaining == 0
        if not (final or self.stopping or time.monotonic() >= self.deadline):
            return False
        jax.effects_barrier()
        cursor = self.history.sync() if self.history else 0
        host = jax.device_get(jax.tree.map(_encode, state))
        payload = serialization.to_bytes(dict(cursor=cursor, state=host, final=final))
        self.generation += 1
        path = self.root / f"state-{self.generation:012}.msgpack"
        _publish(path, payload, prefix=self._digest(payload))
        if self.generation == 1:
            _publish(self.root / "started", b"1")
        for old in sorted(self.root.glob("state-*.msgpack"))[:-2]:
            old.unlink()
        print(f"Saved training checkpoint {path}", flush=True)
        self.deadline = time.monotonic() + 300
        self.finished = final
        return self.stopping and not final


@contextmanager
def training_session(
    trainer, config, directory, *, resume, mode, project=None, name=None, tags=None
):
    """Run one allocation using the original experiment identity on resume.

    Args:
        trainer: Entry point responsible for interpreting the training state.
        config: Resolved experiment settings before deriving any runtime dimensions.
        directory: Stable experiment directory across all allocations.
        resume: Whether to continue an existing run.
        mode: W&B tracking mode.
        project: Optional tracking project for a new run.
        name: Optional human-readable name for the model.
        tags: Existing training and configuration labels.

    Yields:
        The sole writer for this experiment and its checkpoint generations.

    Raises:
        RuntimeError: An active writer already owns the experiment.
        FileExistsError: A fresh launch would replace an existing run.
        ValueError: The saved experiment cannot be resumed with these settings.
    """
    # Bind the output directory before training begins.
    root = Path(directory) / "recovery"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another writer owns {root}") from exc
        if not resume and (root / "run.json").exists():
            raise FileExistsError(f"Use --resume to continue {directory}")
        if resume and (root / "complete").exists():
            raise ValueError(f"Training already completed in {directory}")
        settings = dict(project=project, mode=mode, name=name, tags=tags, config=config)
        with _allocation(root, trainer, config, resume, settings) as session:
            yield session


@contextmanager
def _allocation(root, trainer, config, resume, settings):
    """Attach the allocation to its tracking run while holding the writer lock."""
    # An enclosing W&B sweep owns the lifetime of any existing run.
    mode = settings["mode"]
    metadata = root / "run.json"
    identity = dict(
        version=1,
        trainer=trainer,
        config=config,
        revision=_revision(),
        devices=jax.device_count(),
        mode=mode,
        jax=jax.__version__,
    )
    identity = json.loads(json.dumps(identity, default=str))
    if resume:
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError(
                f"Incompatible training settings, revision or devices in {root}"
            )
        session = TrainingSession(root, True, metadata.read_bytes())
        if mode == "online":
            settings.update(**previous["tracking"], resume="must")
    owned = wandb.run is None
    if resume and not owned and mode == "online":
        raise ValueError("Finish the active W&B run before resuming a saved run")
    settings["config"] = {**config, "source_revision": identity["revision"]}
    run = wandb.init(**settings) if owned else wandb.run
    if not resume:
        identity["tracking"] = dict(id=run.id, entity=run.entity, project=run.project)
        _publish(metadata, json.dumps(identity).encode())
        session = TrainingSession(root, False, metadata.read_bytes())
    previous_handler = signal.signal(signal.SIGUSR1, session.request_stop)
    history = (
        metric_history(root, run, session.cursor) if mode == "online" else nullcontext()
    )
    exit_code = 1
    try:
        if mode == "online" and getattr(run, "offline", False):
            raise ValueError("Online W&B access is required to continue a tracked run")
        with history as session.history:
            yield session
            jax.effects_barrier()
        exit_code = 0
    finally:
        signal.signal(signal.SIGUSR1, previous_handler)
        if owned:
            run.finish(exit_code=exit_code)

    # A hard kill during upload leaves a final state that only needs reconciliation.
    if session.finished:
        _publish(root / "complete", b"done\n")
