"""Shared observations for training and recovery tests."""

from contextlib import contextmanager


@contextmanager
def capture_reports(monkeypatch):
    """Collect published reports and release the test's W&B session.

    Args:
        monkeypatch: Replace logging after W&B sets up its module functions.

    Yields:
        Reports received during this session, in publication order.
    """
    import wandb

    # Disabled SDK runs need an explicit finish to clear the global connection.
    run = wandb.init(mode="disabled")
    rows = []
    try:
        with monkeypatch.context() as tracking:
            tracking.setattr(wandb, "log", rows.append)
            yield rows
    finally:
        run.finish()


def compare_training_states(expected, resumed):
    """Compare each dynamic leaf, including the payload of JAX random keys.

    Args:
        expected: Uninterrupted final state.
        resumed: Final state after a restart.
    """
    import jax
    import numpy as np

    # Recreated Python functions need not share object identity across processes.
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(resumed), strict=True
    ):
        if jax.dtypes.issubdtype(left.dtype, jax.dtypes.prng_key):
            left = jax.random.key_data(left)
            right = jax.random.key_data(right)
        np.testing.assert_array_equal(left, right)
