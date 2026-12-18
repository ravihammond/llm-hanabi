"""Run one bounded hand-pair calculation per Pallas GPU program."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
from jax._src.pallas.triton import lowering


# JAX 0.4.33 exposes sum, min and max for Pallas. Give this module's
# bitsets the same native Triton reduction without changing any JAX rule.
_union = jax.core.Primitive("hsm_matching_union")


@_union.def_abstract_eval
def _union_shape(words, *, axis):
    """Remove the single axis whose words combine into one identity set."""
    # All other card and provenance coordinates keep their original order.
    return words.update(shape=words.shape[:axis] + words.shape[axis + 1:])


@lowering.register_lowering(_union)
def _lower_union(context, words, *, axis):
    """Lower this local operation to an unsigned bitwise OR."""
    # Overlapping domains can share bits, so an arithmetic sum would carry.
    return lowering._reduce_lowering(jax.lax.bitwise_or, context, words, axes=(axis,))


def union(words, axis):
    """Combine identity and provenance words along a single kernel axis."""
    # The frame stays inside a single GPU program throughout the reduction.
    return _union.bind(words, axis=axis)


_tally = jax.core.Primitive("hsm_copy_limits")
_tally.multiple_results = True


@_tally.def_abstract_eval
def _tally_shape(*levels):
    """Collapse one card vector for each required copy threshold."""
    # Identity sets stay in one word, independent of the number of donors.
    return tuple(level.update(shape=()) for level in levels)


def _merge(left, right):
    """Combine two collections of donor cards by copy threshold.

    Args:
        left: Identities seen at least once, twice and optionally three times.
        right: The same thresholds for the second collection.

    Returns:
        Identity sets for the combined collection.
    """
    # A second copy can be local to either collection or split across them.
    once = left[0] | right[0]
    twice = left[1] | right[1] | (left[0] & right[0])
    if len(left) == 2:
        return once, twice

    # No Hanabi identity has more than three physical copies. Higher counts
    # stay marked even if a contradictory hand contains extra promises.
    third = left[2] | right[2] | (left[0] & right[1]) | (left[1] & right[0])
    return once, twice, third


@lowering.register_lowering(_tally)
def _lower_tally(context, *levels):
    """Reduce two or three thresholds together in the current warp."""
    # Each pair of disjoint card sets can merge in any order.
    return lowering._reduction_lowering(_merge, context, levels, axes=(0,))


def copy_limits(words, *, three=False):
    """Find which identities reach each relevant donor count.

    Args:
        words: Card masks, including zero for irrelevant cards.
        three: Whether exhaustion can require a third matching card.

    Returns:
        All identities present at least once, twice and optionally three times.
    """
    # One card can supply each identity at most once, even with a pair mask.
    empty = jnp.zeros_like(words)
    levels = (words, empty, empty) if three else (words, empty)
    return _tally.bind(*levels)


def _rows(reference):
    """Describe a power-of-two register block without widening game storage.

    Args:
        reference: One card vector, identity vector, or two-word proof table.

    Returns:
        Local row and optional proof-column coordinates with valid row flags.
    """
    # The standard identity table has 25 rows. The extra register lanes never
    # read or write the next game's frame.
    size = reference.shape[0]
    rows = jnp.arange(pl.next_power_of_2(size))
    if len(reference.shape) == 1:
        return (rows,), rows < size
    return (rows[:, None], jnp.arange(2)[None, :]), rows[:, None] < size


def _load(reference):
    """Read the original rows and leave padded lanes empty."""
    # Empty domains, absent cards and zero capacities add no matching edges.
    indices, valid = _rows(reference)
    return pl.load(reference, indices, mask=valid, other=0)


def _store(reference, values):
    """Publish only the scalar or original rows of this result."""
    # Feasibility and the required identity mask already have scalar shape.
    if not reference.shape:
        reference[()] = values
        return
    indices, valid = _rows(reference)
    pl.store(reference, indices, values, mask=valid)


def launch(operation, output, *inputs):
    """Fuse the unchanged graph and its requested projection into one kernel.

    Args:
        operation: Shared support or required-identity calculation.
        output: Result record of original unpadded output shapes and dtypes.
        *inputs: Card words, validity and physical counts or provenance.

    Returns:
        The matching result with the original public field layout.
    """
    # Each enclosing vmap contributes its own game or job grid dimension.
    # Inside it, a single warp holds this frame's cards and identity words.
    count = len(inputs)

    def kernel(*references):
        """Read one frame and return its answers without a global work array."""
        # Temporary assignments and residual transfers stay in this program.
        result = operation(*(_load(ref) for ref in references[:count]))
        for ref, value in zip(references[count:], result):
            _store(ref, value)

    execute = pl.pallas_call(
        kernel, grid=(), out_shape=tuple(output), name="hsm_" + operation.__name__,
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return type(output)(*execute(*inputs))
