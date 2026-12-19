"""Run one bounded hand-pair calculation per Pallas GPU program."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
from jax._src.pallas.triton import lowering

from . import pallas_backend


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
    if jax.default_backend() == "cpu":
        return jnp.bitwise_or.reduce(words, axis=axis)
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
    # Interpret the same associative merge when Triton is unavailable.
    if jax.default_backend() == "cpu":
        zeros = tuple(jnp.zeros((), words.dtype) for _ in levels)
        return jax.lax.reduce(levels, zeros, _merge, dimensions=(0,))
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
    return pl.load(reference, indices, mask=valid, other=jnp.zeros((), reference.dtype))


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

    execute = pallas_backend.call(
        kernel, grid=(), out_shape=tuple(output), name="hsm_" + operation.__name__,
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return type(output)(*execute(*inputs))


def _cohort_kernel(rows, premises, mask, owned, proof, feasible):
    """Match an observer and owner without gathering a second numerical table.

    Args:
        rows: Matched support, dependencies and physical domains for each scope.
        premises: Original cards, unary identities, promises, evidence and dead words.
        mask: Required identities for the two concealed hands.
        owned: Requirements proved entirely by this owner's cards.
        proof: Dependencies within the two hands, one byte per identity.
        feasible: Whether every mandatory useful identity received a copy.
    """
    from . import matching

    # Only the owner consumes semantic evidence. For the observer, keep
    # each original unary deduction and the corresponding literal domain.
    owner, column, game = pl.program_id(0), pl.program_id(1), pl.program_id(2)
    support, dependencies, ground = rows
    cards, raw, strong, evidence, dead, seats = premises
    observer = column if seats is None else seats[game, column]
    slots = jnp.arange(8)
    first = slots < 4
    position = jnp.where(first, owner, observer) * 4 + slots % 4
    key = game, column, owner
    frame = (*key, position)
    ids = cards[game, position]
    domain = jnp.where(first, support[frame], raw[game, column, position] & ground[frame])
    useful = strong[game, column, position] & (domain != 0) & ((domain & dead[game]) == 0)
    occupied = (ids >= 0) & (first | (owner != observer))
    which = position[:, None]
    half = jnp.arange(2)[None, :]
    original = jnp.where(first[:, None], dependencies[(*key, which, half)],
                         evidence[game, column, which, half])

    # Keep the same owner-first insertion order. Only the compact proof is
    # needed after the semantic recovery barrier.
    result = matching.required(domain, useful & occupied, ids, original,
                               frame=True, inline=True)
    mask[key] = result.mask
    owned[key] = result.members
    lanes = jnp.arange(32)
    pl.store(proof, (*key, lanes), result.dependencies, mask=lanes < 25)
    feasible[key] = result.feasible


def cohorts(context):
    """Read the original hidden slots at the start of each useful-copy match.

    Args:
        context: Complete five-player semantic evidence and original premises.

    Returns:
        One independent useful-copy certificate per observer and owner.
    """
    from . import matching

    # Unary facts are identical across owners. Physical card IDs and dead
    # identities are also common to the five observers in their game.
    inputs = context.inputs
    rows = context.support, context.dependencies, inputs.ground
    premises = (inputs.cards[:, 0, 0], inputs.raw[:, :, 0], inputs.strong[:, :, 0],
                inputs.original_dependencies[:, :, 0], inputs.dead[:, 0, 0],
                context.observer_ids if context.observer_ids.shape[1] == 1 else None)
    prefix = context.support.shape[:-1]
    word = jax.ShapeDtypeStruct(prefix, jnp.uint32)
    proof = jax.ShapeDtypeStruct(prefix + (25,), jnp.uint8)
    flag = jax.ShapeDtypeStruct(prefix, jnp.bool_)
    run = pallas_backend.call(
        _cohort_kernel, out_shape=(word, word, proof, flag), grid=(5, prefix[1], prefix[0]),
        name="hsm_unit_cohorts",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return matching.RequiredResult(*run(rows, premises))
