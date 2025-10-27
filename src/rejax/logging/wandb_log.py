import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import wandb

# Host-side function actually doing the W&B I/O.
def _host_wandb_log(metrics: dict, step: int):
    safe = {}
    for k, v in metrics.items():
        if isinstance(v, (jnp.ndarray, np.ndarray)):
            v = float(np.asarray(v))
        elif hasattr(v, "item"):
            v = v.item()
        safe[k] = v
    # Keep your charts aligned via `step=...`
    wandb.log(safe, step=int(step))
    return np.uint8(0)  # dummy value required by io_callback

# Call this from inside JIT-compiled update steps.
def wb_log(metrics: dict, step: int):
    return io_callback(
        _host_wandb_log,
        jax.ShapeDtypeStruct((), jnp.uint8),
        metrics,
        step,
    )

