"""Keep training state and progress together across process and Slurm restarts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import jax
import wandb
from flax import serialization

from rl.models.checkpoint_storage import checkpoint_directory
from rl.training.metric_history import define_axes, metric_history, record_metrics

__all__ = [
    "training_session",
    "run_directory",
    "resume_config",
    "run_chunks",
    "record_metrics",
    "remaining_hours",
    "file_digest",
]


def file_digest(path):
    """Identify one fixed training input without loading it into memory.

    Args:
        path: Dataset or held-out actor file for this experiment.

    Returns:
        SHA-256 digest of the complete file in hexadecimal.
    """
    # Both datasets and partners can change under a familiar filename.
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identify_partners(session, config):
    """Keep held-out evaluation comparable across allocations.

    Args:
        session: Recovery owner for this allocation.
        config: Experiment settings to freeze before opening W&B.

    Raises:
        ValueError: A fixed partner has been replaced since the previous run.
    """
    # A completed learner can finish an interrupted upload without any models.
    if session.finished or "held_out_score" not in config.get("METRICS", {}).get(
        "eval", ()
    ):
        return
    paths = [str(Path(path).expanduser().resolve()) for path in config["EVAL_PARTNERS"]]
    digests = [file_digest(path) for path in paths]
    if session.identity:
        previous = json.loads(session.identity)["config"]
        if digests != previous["EVAL_PARTNER_DIGESTS"]:
            raise ValueError("EVAL_PARTNERS changed since the experiment started.")
    config.update(EVAL_PARTNERS=paths, EVAL_PARTNER_DIGESTS=digests)


def remaining_hours(completed, target, elapsed, initial=0):
    """Estimate time still needed from work performed in active training time.

    Args:
        completed: Total updates through the latest observation.
        target: Full training horizon in the same units.
        elapsed: Active seconds since the observation window began.
        initial: Updates already complete at the start of that window.

    Returns:
        Hours left, or None before the first new update.
    """
    # A resumed allocation can finish a pending evaluation before any new rollout.
    if completed >= target:
        return 0.0
    if completed <= initial:
        return None
    return elapsed * (target - completed) / (completed - initial) / 3600


def run_chunks(
    completed: int,
    outer_count: int,
    inner_count: int,
    *,
    total_updates: int | None = None,
):
    """Divide training into interruptible scans.

    Args:
        completed: Number of optimizer updates already finished.
        outer_count: Original number of logging and evaluation periods.
        inner_count: Updates in a full period.
        total_updates: Exact training horizon when the last period can be shorter.

    Yields:
        The period index, scan length and whether evaluation is due.
    """
    # End each scan at the next report, the final rollout or the 32-update limit.
    if total_updates is None:
        total_updates = outer_count * inner_count
    for index in range(completed // inner_count, outer_count):
        boundary = min((index + 1) * inner_count, total_updates)
        while completed < boundary:
            count = min(32, boundary - completed)
            completed += count
            yield index, count, completed == boundary


def _revision():
    """Identify the committed code even when Slurm is using a source archive.

    Returns:
        The source commit or a fallback for unversioned local installations.
    """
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


def run_directory(config, resume, *, key="SAVE_PATH"):
    """Anchor recovery and model exports to one absolute directory.

    Args:
        config: Settings to update with the resolved destination.
        resume: Original run directory, if this is a continuation.
        key: Export directory field used by this trainer.

    Returns:
        The absolute destination used by both recovery and inference exports.
    """
    # Resolve relative paths only on the first launch, before the working directory changes.
    directory = resume or config.get(key) or checkpoint_directory(config)
    config[key] = os.path.abspath(directory)
    return config[key]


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
    """Recognize JAX typed keys while leaving ordinary uint32 PRNG keys alone.

    Args:
        value: A leaf of the training state.

    Returns:
        Whether the leaf holds a typed random key.
    """
    # Typed keys cannot be represented directly by Flax's ndarray serializer.
    return hasattr(value, "dtype") and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    )


def _encode(value):
    """Expose just the numerical data of each typed key.

    Args:
        value: One dynamic training leaf.

    Returns:
        The raw key data or original value.
    """
    # The matching template supplies the PRNG implementation during recovery.
    return jax.random.key_data(value) if _typed_key(value) else value


def _recover_leaf(example, saved):
    """Rebuild one dynamic leaf with its original key type and device layout.

    Args:
        example: Current template leaf.
        saved: Decoded checkpoint value.

    Returns:
        The restored value on its original device layout.
    """
    # Host counters and scalar summaries stay in Python.
    if not isinstance(example, jax.Array):
        return saved
    if _typed_key(example):
        saved = jax.random.wrap_key_data(saved, impl=jax.random.key_impl(example))
    if example.shape != saved.shape or example.dtype != saved.dtype:
        raise ValueError("Checkpoint shape or dtype differs from the training template")
    return jax.device_put(saved, example.sharding)


def _publish(path, data, *, prefix=b""):
    """Publish a complete file in one rename on the destination filesystem.

    Args:
        path: Final destination.
        data: File contents.
        prefix: Optional integrity digest stored ahead of the contents.
    """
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

    def __init__(self, root, resume, identity, system_metrics):
        """Select the latest completed save and start the allocation's clock.

        Args:
            root: Private recovery directory.
            resume: Whether a run identity was already published.
            identity: Serialized experiment identity for checksum verification.
            system_metrics: Selected operational measurements for this allocation.
        """
        # A planned short allocation may also specify a boundary count.
        self.root = root
        self.identity = identity
        self.report_eta = "remaining_hours" in system_metrics
        self.resume = resume
        self.stopping = False
        self.finished = False
        self.remaining = int(os.environ.get("HANABI_STOP_AFTER", 0))
        self.deadline = time.monotonic() + 300
        self.data = None
        self.cursor = 0
        self.history = None
        self.generation = 0
        self.target = None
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
        """Return the last durable state with a matching checksum.

        Returns:
            The validated generation number and deserialized state.
        """
        # Ignore staging files and try the older generation after a torn write.
        for path in sorted(self.root.glob("state-*.msgpack"), reverse=True):
            with path.open("rb") as stream:
                digest = stream.read(32)
                data = stream.read()
            if digest == self._digest(data):
                return int(path.stem.split("-")[1]), serialization.msgpack_restore(data)
        raise ValueError(f"No valid recovery checkpoint in {self.root}")

    def _digest(self, data):
        """Bind each save to the frozen settings and W&B identity.

        Args:
            data: Serialized training state.

        Returns:
            An identity-bound checksum for the checkpoint.
        """
        # A copied checkpoint cannot accidentally be used for another run.
        digest = hashlib.sha256(self.identity)
        digest.update(data)
        return digest.digest()

    def read_frozen(self):
        """Read the frozen reference network needed to build the HDR objective.

        Returns:
            Original reference parameters from the current checkpoint.
        """
        # Restore the saved partner even if its original file has moved.
        return self.data["frozen"]

    def restore(self, template, *, target=None, batches_per_epoch=None):
        """Bind stored numerical state to the current model and optimizer functions.

        Args:
            template: Initial trainer state with matching static Flax functions.
            target: Full training horizon in updates or cloning batches.
            batches_per_epoch: Training and validation batches for a cloning epoch.

        Returns:
            The initial state on first launch or the restored state on restart.

        Raises:
            ValueError: The supplied horizon cannot fit one update or batch.
        """
        # Each trainer supplies its resolved horizon once, outside the device loop.
        if target is not None and target < 1:
            raise ValueError("Training must include at least one update or batch")
        self.target = target
        self.batches_per_epoch = batches_per_epoch
        self.started = time.monotonic() if self.report_eta else None
        self.initial = 0
        if not self.resume:
            if target is not None:
                self._report_summary(0)
            return template

        # Flax keeps static callables out of the serialized state dictionary.
        restored = serialization.from_state_dict(template, self.data)
        self.data = None
        state = jax.tree.map(_recover_leaf, template, restored)

        # Reconcile the small progress file with the generation actually restored.
        self._publish_progress(restored, restoring=True)
        return state

    def _publish_progress(self, host, *, restoring=False):
        """Describe the latest durable state without another device transfer.

        Args:
            host: Numerical state already copied to the host for a save or restore.
            restoring: Whether this checkpoint starts the current allocation.
        """
        # A session with no scientific horizon can still use the recovery store.
        if self.target is None:
            return
        if self.batches_per_epoch is None:
            # Parallel policies advance together. Recurrent HDR also stores its
            # step count first, followed by the best evaluation score.
            completed = int(host["updates"][1][0])
            unit = "updates"
        else:
            completed = (
                host.epoch * self.batches_per_epoch
                + host.training.completed
                + host.validation.completed
            )
            unit = "batches"

        # Only the complete marker also confirms that tracking has been flushed.
        status = "paused" if self.stopping else "running"
        progress = {
            "completed": completed,
            "target": self.target,
            "unit": unit,
            "checkpoint_generation": self.generation,
            "status": "completed" if self.finished else status,
        }
        _publish(self.root / "progress.json", json.dumps(progress).encode())
        if restoring:
            self.initial = completed
        self._report_summary(completed)

    def _report_summary(self, completed):
        """Update W&B without inserting extra rows in the indexed metric stream.

        Args:
            completed: Work committed by the latest checkpoint.
        """
        # Durable progress stays visible even if the experiment has no curves.
        summary = {
            "Training/CompletedUpdates": completed,
            "Training/TargetUpdates": self.target,
            "Training/Progress": 100 * completed / self.target,
            "Training/Completed": self.finished,
        }
        if self.report_eta:
            elapsed = time.monotonic() - self.started
            summary["Training/RemainingHours"] = remaining_hours(
                completed, self.target, elapsed, self.initial
            )
        self.run.summary.update(summary)

    def request_stop(self, signum, frame):
        """Flag an upcoming timeout without performing I/O inside a signal handler.

        Args:
            signum: Slurm warning signal number.
            frame: Interrupted interpreter frame.
        """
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
        self.finished = final
        self._publish_progress(host)
        print(f"Saved training checkpoint {path}", flush=True)
        self.deadline = time.monotonic() + 300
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
        metadata = root / "run.json"
        session = TrainingSession(
            root,
            resume,
            metadata.read_bytes() if resume else b"",
            config.get("METRICS", {}).get("system", ()),
        )
        # Slurm can signal during startup or flush. W&B launches sweep trials in
        # worker threads, which must leave the main thread's handler alone.
        main_thread = threading.current_thread() is threading.main_thread()
        if main_thread:
            previous_handler = signal.signal(signal.SIGUSR1, session.request_stop)
        try:
            with _allocation(session, trainer, config, resume, settings):
                yield session
        finally:
            if main_thread:
                signal.signal(signal.SIGUSR1, previous_handler)


def _open_tracking_run(settings, resume):
    """Open the requested W&B run or borrow a compatible connection.

    Args:
        settings: Requested tracking mode, identity and experiment settings.
        resume: Whether an existing checkpoint must reconnect to its own run.

    Returns:
        The tracking run and whether this allocation opened it.

    Raises:
        ValueError: A caller's connection conflicts with the requested run.
    """
    # A borrowed connection controls where every log call goes. Check its
    # mode before storing a run identity or sending any measurements.
    run = wandb.run
    if run is None:
        return wandb.init(**settings), True
    if run.settings.mode != settings["mode"]:
        raise ValueError(
            f"Finish the active W&B run before using WANDB_MODE={settings['mode']}."
        )
    if resume and settings["mode"] == "online":
        raise ValueError("Finish the active W&B run before resuming a saved run")
    return run, False


@contextmanager
def _allocation(session, trainer, config, resume, settings):
    """Attach the allocation to its tracking run while holding the writer lock.

    Args:
        session: Owner of this allocation's state and tracking history.
        trainer: Name of the training entry point.
        config: Resolved experiment settings.
        resume: Whether a prior run identity exists.
        settings: W&B arguments for the original experiment.

    Yields:
        Control to the trainer while W&B is connected.
    """
    # Keep the run identity stable across allocations before connecting to W&B.
    root = session.root
    online = settings["mode"] == "online"
    _identify_partners(session, config)
    metadata = root / "run.json"
    identity = dict(
        version=1,
        trainer=trainer,
        config=config,
        revision=_revision(),
        devices=jax.device_count(),
        mode=settings["mode"],
        jax=jax.__version__,
    )
    identity = json.loads(json.dumps(identity, default=str))
    if resume:
        previous = json.loads(session.identity)
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError(
                f"Incompatible training settings, revision or devices in {root}"
            )
        if online:
            settings.update(**previous["tracking"], resume="must")
    settings["config"] = {**config, "source_revision": identity["revision"]}
    run, owned = _open_tracking_run(settings, resume)
    session.run = run
    if not resume:
        identity["tracking"] = dict(id=run.id, entity=run.entity, project=run.project)
        session.identity = json.dumps(identity).encode()
        _publish(metadata, session.identity)
    history = metric_history(root, run, session.cursor) if online else nullcontext()
    exit_code = 1
    try:
        if online and getattr(run, "offline", False):
            raise ValueError("Online W&B access is required to continue a tracked run")
        define_axes(run, trainer, config.get("METRICS", {}))
        with history as session.history:
            yield
        exit_code = 0
    finally:
        # A sweep trial has its own run. Flush it before declaring the trial
        # complete, even though the sweep agent opened the connection.
        sweep_trial = trainer == "bc" and config.get("HP_TUNE")
        if owned or (session.finished and sweep_trial and run.sweep_id):
            run.finish(exit_code=exit_code)

    # A hard kill during upload leaves a final state that only needs reconciliation.
    if session.finished:
        _publish(root / "complete", b"done\n")
