#!/usr/bin/env python3
"""
embed_and_concat_jaxmarl_debug.py

Purpose:
- Compute EmbeddingGemma embeddings in a separate spawned process (PyTorch/SentenceTransformers),
  return bytes over a Pipe to the parent (JAX), then convert to jax.numpy.
- Add aggressive instrumentation to diagnose:
    "resource_tracker: There appear to be N leaked semaphore objects to clean up at shutdown"

How to use:
  MP_DEBUG=1 python embed_and_concat_jaxmarl_debug.py

Key changes vs your previous version:
- worker process is NOT daemon (daemon=False)
- explicit sentinel shutdown + close both pipe endpoints + join + terminate fallback
- optional monkeypatch of multiprocessing.resource_tracker register/unregister to log stacks
"""

from __future__ import annotations

import atexit
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp
import multiprocessing as mp


# ----------------------------
# Debug instrumentation
# ----------------------------

_DEBUG = os.getenv("MP_DEBUG", "0") not in ("0", "", "false", "False")


def _enable_resource_tracker_debug(tag: str) -> None:
    """
    Monkeypatch multiprocessing.resource_tracker.{register,unregister} to print
    semaphore registrations + stack traces. This can be VERY noisy, so gate behind MP_DEBUG=1.
    """
    if not _DEBUG:
        return

    try:
        import multiprocessing.resource_tracker as rt
    except Exception as e:
        print(f"[{tag}] could not import multiprocessing.resource_tracker: {e}", file=sys.stderr)
        return

    # Avoid patching twice
    if getattr(rt, "__patched__", False):
        return

    orig_register = rt.register
    orig_unregister = rt.unregister

    def register(name, rtype):
        if rtype in ("semaphore", "shared_memory"):
            print(f"\n[{tag}] resource_tracker.register(rtype={rtype!r}, name={name!r})", file=sys.stderr)
            print("".join(traceback.format_stack(limit=20)), file=sys.stderr)
        return orig_register(name, rtype)

    def unregister(name, rtype):
        if rtype in ("semaphore", "shared_memory"):
            print(f"\n[{tag}] resource_tracker.unregister(rtype={rtype!r}, name={name!r})", file=sys.stderr)
            print("".join(traceback.format_stack(limit=20)), file=sys.stderr)
        return orig_unregister(name, rtype)

    rt.register = register
    rt.unregister = unregister
    rt.__patched__ = True

    # Also enable multiprocessing internal logging
    try:
        import multiprocessing.util as mutil
        logger = mutil.log_to_stderr()
        logger.setLevel(10)  # DEBUG
        print(f"[{tag}] enabled multiprocessing.util debug logging", file=sys.stderr)
    except Exception as e:
        print(f"[{tag}] could not enable multiprocessing.util logging: {e}", file=sys.stderr)


def _dump_resource_tracker_cache(tag: str) -> None:
    """Print the internal resource_tracker cache (private API) to see what's still registered."""
    if not _DEBUG:
        return
    try:
        import multiprocessing.resource_tracker as rt
        tracker = getattr(rt, "_resource_tracker", None)
        cache = getattr(tracker, "_cache", None)
        print(f"\n[{tag}] resource_tracker cache: {cache!r}", file=sys.stderr)
    except Exception as e:
        print(f"[{tag}] could not dump resource_tracker cache: {e}", file=sys.stderr)


def _dump_children(tag: str) -> None:
    if not _DEBUG:
        return
    try:
        kids = mp.active_children()
        print(f"\n[{tag}] active_children(): {kids}", file=sys.stderr)
    except Exception as e:
        print(f"[{tag}] could not list active_children: {e}", file=sys.stderr)


# ----------------------------
# Worker-side implementation
# ----------------------------

def _embed_worker_main(conn, model_dir: str, st_device: str, dtype_str: str) -> None:
    """
    Child process. Imports torch + sentence_transformers only here.
    Receives dicts via conn.recv():
      {"text": str, "normalize": bool}
    Responds with:
      ("__ready__", {...}) once,
      then (shape_tuple, dtype_str, bytes) for each request,
      or ("__error__", msg).
    """
    _enable_resource_tracker_debug(tag="worker")

    # Import inside child to avoid initialising PyTorch CUDA in the parent.
    import torch
    from sentence_transformers import SentenceTransformer

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}.get(dtype_str, torch.float32)

    t0 = time.time()
    model = SentenceTransformer(
        model_dir,
        device=st_device,
        model_kwargs={"dtype": torch_dtype},
    )
    load_s = time.time() - t0

    conn.send(("__ready__", {"load_seconds": load_s, "device": st_device, "dtype": dtype_str, "pid": os.getpid()}))

    try:
        while True:
            msg = conn.recv()
            if msg is None or msg == "__quit__":
                break

            if not isinstance(msg, dict) or "text" not in msg:
                conn.send(("__error__", "Bad request: expected {'text': ..., 'normalize': bool}"))
                continue

            text = msg["text"]
            normalize = bool(msg.get("normalize", True))

            vec = model.encode(text, normalize_embeddings=normalize)
            vec = np.asarray(vec, dtype=np.float32, order="C")
            conn.send((vec.shape, str(vec.dtype), vec.tobytes(order="C")))

    except EOFError:
        # Parent closed pipe
        pass
    except KeyboardInterrupt:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass

        # Debug dump at worker exit
        _dump_children("worker-exit")
        _dump_resource_tracker_cache("worker-exit")


# ----------------------------
# Parent-side wrapper
# ----------------------------

@dataclass
class _EmbedWorker:
    proc: mp.Process
    conn: any
    model_dir: str
    st_device: str
    dtype_str: str


_WORKER: Optional[_EmbedWorker] = None


def _start_worker(model_dir: str, st_device: str, dtype_str: str) -> _EmbedWorker:
    global _WORKER

    if _WORKER is not None and _WORKER.proc.is_alive():
        if (_WORKER.model_dir, _WORKER.st_device, _WORKER.dtype_str) == (model_dir, st_device, dtype_str):
            return _WORKER
        _stop_worker()

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)

    proc = ctx.Process(
        target=_embed_worker_main,
        args=(child_conn, model_dir, st_device, dtype_str),
        daemon=False,  # IMPORTANT: avoid abrupt daemon teardown -> leaked resources
    )
    proc.start()

    # Parent should close its copy of the child end ASAP
    try:
        child_conn.close()
    except Exception:
        pass

    tag, payload = parent_conn.recv()
    if tag != "__ready__":
        raise RuntimeError(f"Embedding worker failed to start: {tag} {payload}")

    if _DEBUG:
        print(f"[parent] worker ready: {payload}", file=sys.stderr)

    _WORKER = _EmbedWorker(proc=proc, conn=parent_conn, model_dir=model_dir, st_device=st_device, dtype_str=dtype_str)
    return _WORKER


def _stop_worker() -> None:
    global _WORKER
    if _WORKER is None:
        return

    proc = _WORKER.proc
    conn = _WORKER.conn

    if _DEBUG:
        print(f"\n[parent] stopping worker pid={proc.pid} alive={proc.is_alive()}", file=sys.stderr)

    # 1) tell worker to exit
    try:
        conn.send("__quit__")
    except Exception as e:
        if _DEBUG:
            print(f"[parent] send __quit__ failed: {e}", file=sys.stderr)

    # 2) close pipe endpoint in parent
    try:
        conn.close()
    except Exception as e:
        if _DEBUG:
            print(f"[parent] conn.close() failed: {e}", file=sys.stderr)

    # 3) join the worker (clean exit)
    try:
        proc.join(timeout=5.0)
    except Exception as e:
        if _DEBUG:
            print(f"[parent] proc.join() failed: {e}", file=sys.stderr)

    # 4) if still alive, terminate (last resort)
    if proc.is_alive():
        if _DEBUG:
            print("[parent] worker did not exit in time; terminating", file=sys.stderr)
        try:
            proc.terminate()
        except Exception as e:
            if _DEBUG:
                print(f"[parent] proc.terminate() failed: {e}", file=sys.stderr)
        try:
            proc.join(timeout=2.0)
        except Exception:
            pass

    if _DEBUG:
        print(f"[parent] worker stopped; exitcode={proc.exitcode}", file=sys.stderr)

    _WORKER = None


def _atexit_debug() -> None:
    # Called at interpreter shutdown; dump info *before* resource_tracker warns.
    _dump_children("parent-atexit")
    _dump_resource_tracker_cache("parent-atexit")


atexit.register(_atexit_debug)
atexit.register(_stop_worker)


def embed_to_jax(
    my_str: str,
    *,
    model_dir: str = "embeddinggemma",
    normalize_embeddings: bool = True,
    st_device: str = "cpu",
    dtype_str: str = "float32",
    jax_device: Optional[jax.Device] = None,
) -> jnp.ndarray:
    """
    Return a JAX vector embedding for `my_str`, computed in a separate process.
    """
    worker = _start_worker(model_dir=model_dir, st_device=st_device, dtype_str=dtype_str)

    worker.conn.send({"text": my_str, "normalize": normalize_embeddings})
    resp = worker.conn.recv()

    if isinstance(resp, tuple) and len(resp) == 2 and resp[0] == "__error__":
        raise RuntimeError(f"Embedding worker error: {resp[1]}")

    shape, np_dtype_str, buf = resp
    vec_np = np.frombuffer(buf, dtype=np.dtype(np_dtype_str)).reshape(shape)

    vec_jax = jnp.asarray(vec_np)
    if jax_device is not None:
        vec_jax = jax.device_put(vec_jax, device=jax_device)
    return vec_jax


# ----------------------------
# Demo
# ----------------------------

def main() -> None:
    _enable_resource_tracker_debug(tag="parent")

    my_str = "here is my string"
    my_vec_jax = embed_to_jax(my_str, model_dir="embeddinggemma", st_device="cpu", normalize_embeddings=True)

    print(f"embedding: shape={my_vec_jax.shape}, dtype={my_vec_jax.dtype}, L2={float(jnp.linalg.norm(my_vec_jax)):.6f}")
    print("first 8 dims:", np.asarray(my_vec_jax[:8]))

    obs = jnp.zeros((128,), dtype=jnp.float32)
    ppo_input = jnp.concatenate([obs, my_vec_jax], axis=0)
    print(f"obs:        shape={obs.shape}, dtype={obs.dtype}")
    print(f"ppo_input:  shape={ppo_input.shape}, dtype={ppo_input.dtype}")

    # Explicitly stop worker *before* interpreter teardown
    _stop_worker()

    # Final debug dump
    _dump_children("parent-after-stop")
    _dump_resource_tracker_cache("parent-after-stop")


if __name__ == "__main__":
    main()

