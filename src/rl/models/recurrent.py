"""Shared recurrent cell with the established per-lane carry reset behavior."""

import jax
import flax.linen as nn
import jax.numpy as jnp
import numpy as np


class LstmCellWithHiddenStateReset(nn.OptimizedLSTMCell):
    """LSTM cell accepting optional reset flags alongside its input features."""

    def __call__(self, carry, x):
        """Apply the recurrent cell with the existing carry and parameter scopes.

        Args:
            carry: Cell and hidden arrays for this recurrent layer.
            x: Batched features, optionally paired with per-lane reset flags.

        Returns:
            Updated recurrent carry and network outputs.
        """

        # Reset flagged lanes before the cell update; plain inputs retain the carry.
        if isinstance(x, tuple):
            x, resets = x
            init_rnn_state = self.initialize_carry(jax.random.PRNGKey(0), (x.shape[0], x.shape[1]))
            carry = jax.tree_map(
                lambda init, old: jnp.where(resets[:, np.newaxis], init, old),
                init_rnn_state,
                carry,
            )

        out = super().__call__(carry, x)
        return out
