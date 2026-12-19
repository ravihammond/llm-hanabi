"""Finish one discard witness with its original pair and recovery checks."""

from types import SimpleNamespace

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend
from . import knowledge, matching, round_kernel, semantic_kernel
from .matching_kernel import union


def _match(data, row, actor, target, inputs):
    """Import the four actor domains and solve the one remaining pair.

    Args:
        data: Original support, dependency and recovery fields.
        row: One scheduled witness.
        actor: Observer's actual seat.
        target: Clue recipient.
        inputs: Numerical evidence after the four chronological stages.

    Returns:
        The hidden locations, supported identities and success flag.
    """
    # Recipient slots precede the observer's four hidden slots throughout.
    words, imports, hidden, capacity = inputs
    offset = jnp.arange(8)
    slots = jnp.where(offset < 4, target, actor) * 4 + offset % 4
    own = row, 0, actor, offset % 4
    original, proof = data[:2]
    low = proof[(*own, 0)] & imports.donors[row, 0]
    high = proof[(*own, 1)] & imports.donors[row, 1]
    allowed = original[own] | jnp.where(
        (low | high) != 0, imports.identities[row, slots], 0)
    support = words[0, row, slots]
    narrowed = jnp.where(imports.outer[row, slots], support & allowed, support)

    # No later observer uses this witness's dependencies. Preserve the same
    # physical matching and read just the supported masks and feasibility.
    identities = jnp.arange(32)
    stock = jnp.where(identities < 25, capacity[row, jnp.minimum(identities, 24)], 0)
    live = hidden[row, slots] & ((offset < 4) | (actor != target))
    empty = jnp.zeros_like(narrowed)
    result, _, _, valid = semantic_kernel._solve(narrowed, empty, empty, live, stock)
    return slots, jnp.where(live, result, narrowed), valid


def _decisions(data, row, actor, target, success, flags, cards):
    """Close the original failed scopes over the actor's own dependencies.

    Args:
        data: Saved compact observer hands and status.
        row: One scheduled candidate.
        actor: Physical observer.
        target: Physical recipient.
        success: Whether every occupied slot retained a physical alternative.
        flags: Withdrawal, original retention and pair feasibility.
        cards: Stable hand IDs for each observer.

    Returns:
        Per-seat success and withdrawal decisions for the candidate.
    """
    # Only the target has a new numerical answer. Every other owner keeps
    # the prior physical status and the same consistency check as before.
    withdrawn, retained, literal = flags
    owners = jnp.arange(8)
    seats = jnp.minimum(owners, 4)
    own = row, 0, seats
    key = row, 0, seats[:, None], jnp.arange(4)[None, :]
    missing = (data[0][key] == 0) & (cards[row, seats[:, None], jnp.arange(4)[None, :]] >= 0)
    valid = data[2][own] & (jnp.max(missing.astype(jnp.int32), 1) == 0)
    valid = jnp.where(seats == target, success & (withdrawn[0, row] == 0), valid)
    ordinary = jnp.where(seats == target, literal[row, 0], data[4][row, seats])
    physical = jnp.min(ordinary.astype(jnp.int32)) != 0
    valid = (~retained[row, 0] | valid) & physical
    failed = data[3][own] | ~valid
    own_failed = jnp.max(((seats == actor) & failed).astype(jnp.int32)) != 0
    simplified = (failed | own_failed) & physical
    return valid | simplified, simplified


def _kernel(data, inputs, flags, hands, support, feasible, simplified):
    """Return the same five four-card hands without rebuilding full tables."""
    # Keep all eight possible hidden slots through the last consistency gate.
    row = pl.program_id(0)
    actors, targets, cards, ground, raw, pair = hands
    actor, target = actors[row, 0], targets[row, 0]
    slots, words, valid = _match(data, row, actor, target, inputs)
    indices = jnp.arange(32)
    seat, slot = jnp.minimum(indices // 4, 4), indices % 4
    outside = (seat != actor) & (seat != target) & (indices < 20)
    empty = (cards[row, seat, slot] >= 0) & (inputs[0][0, row, jnp.minimum(indices, 19)] == 0)
    valid &= jnp.max((outside & empty).astype(jnp.int32)) == 0
    missing = (cards[row, slots // 4, slots % 4] >= 0) & (words == 0)
    valid &= jnp.max(missing.astype(jnp.int32)) == 0
    ok, reset = _decisions(data, row, actor, target, valid, flags, cards)

    # Restore the unchanged hands, then overwrite the recipient only.
    owner = jnp.arange(8)
    key = row, 0, owner
    pl.store(feasible, key, ok, mask=owner < 5)
    pl.store(simplified, key, reset, mask=owner < 5)
    position = jnp.minimum(owner, 4)[:, None]
    hand = jnp.arange(4)[None, :]
    original = row, 0, position, hand
    held = jnp.where(reset[:, None], ground[original], data[0][original])
    pl.store(support, (row, 0, owner[:, None], hand),
             jnp.where(ok[:, None], held, 0), mask=(owner[:, None] < 5) & (owner[:, None] != target))
    own_ok = jnp.max(((owner == target) & ok).astype(jnp.int32)) != 0
    restore = jnp.max(((owner == target) & reset).astype(jnp.int32)) != 0
    bounded = jnp.where(flags[1][row, 0], words, raw[row, slots] & pair[row, 0, jnp.arange(8)])
    result = jnp.where(restore, pair[row, 0, jnp.arange(8)], bounded)
    pl.store(support, (row, 0, target, jnp.arange(8)), jnp.where(own_ok, result, 0),
             mask=jnp.arange(8) < 4)


def _domains(literals, cards, row, slots, target, clue):
    """Apply this candidate only to original cards in the recipient hand."""
    # The negative clue covers all the other original cards of that hand.
    enabled, mask, touched = clue
    ids = cards[row, slots]
    limit = jnp.where(touched[row, slots % 4], mask[row], ~mask[row])
    allowed = literals[row, jnp.maximum(ids, 0)]
    changed = enabled[row] & (ids >= 0) & (slots // 4 == target)
    return jnp.where(changed, allowed & limit, allowed), ids >= 0


def _first_pair(literals, inputs, targets, actor, clue, snapshots, valid, raw, ground):
    """Condition one pair and deliver the same eight slots to the owner."""
    # Only the twenty hand positions and the original counts will be read.
    # Negative and positive clues have no other consumer in a witness.
    cards, facts, before, capacity = inputs
    row = pl.program_id(0)
    target = targets[row, 0]
    offset = jnp.arange(8)
    slots = jnp.where(offset < 4, target, actor) * 4 + offset % 4
    domains, held = _domains(literals, cards, row, slots, target, clue)
    ranks = jnp.arange(32)
    stock = jnp.where(ranks < 25, capacity[row, jnp.minimum(ranks, 24)], 0)
    prior = before[row, slots]
    missing = jnp.max((held & (prior == 0)).astype(jnp.int32)) != 0
    bounded = jnp.where(missing, domains, domains & prior)
    bounded = jnp.where(held, bounded, 0)
    result = matching.support(bounded, held, stock, inline=True)
    snapshots[row, 0, offset] = result.masks
    valid[row, 0] = result.feasible

    # The two hidden hands receive their matched domains. Visible slots
    # retain precisely the same physical identities as the starting scope.
    places = jnp.minimum(ranks, 19)
    allowed, _ = _domains(literals, cards, row, places, target, clue)
    use = ranks < 20
    dest = row, ranks
    pl.store(raw, dest, facts[row, places] & allowed, mask=use)
    visible = (ranks // 4 != target) & (ranks // 4 != actor)
    pl.store(ground, dest, before[row, places], mask=visible & use)
    ground[row, slots] = result.masks


def _permissions(scope, prior, actor, row, claims, support):
    """Preserve the exact four donor qualifications of the original actor."""
    # The actor is the only observer. Its own physical evidence is unchanged
    # by a clue to another player, even when a supplier uses that evidence.
    slots, valid = round_kernel._coordinates()
    key = row, slots
    bits = scope.bits[row, slots[:, None], jnp.arange(2)[None, :]]
    frame = SimpleNamespace(
        raw=scope.raw[key], ground=scope.ground[key], bits=bits,
        strong=scope.strong[key], owned=valid & scope.owned[key],
        hidden=valid & scope.hidden[key], dead=scope.dead[row], playable=scope.playable[row])
    own = prior[row, slots]
    result = knowledge.prepare_self_import(frame, own, union)
    claims.donors[row, jnp.arange(2)] = result.donors
    # Only the reads may clamp padding to card 19. A masked store in the
    # interpreter restores the prior value at its destination.
    destination = row, jnp.arange(32)
    pl.store(claims.outer, destination, result.outer, mask=valid)
    pl.store(claims.identities, destination, result.identities, mask=valid)
    pl.store(support, destination, frame.raw & frame.ground, mask=valid)


def _evaluate(program, original, question, data, hands, scratch, support, success, reset, pair):
    """Start and finish an entire hypothetical clue in one actor program.

    Args:
        program: Existing four-round reader with private actor evidence.
        original: Original observer retention flags.
        question: Public literals and the proposed clue.
        data: Original hand support and recovery status.
        hands: Current cards, owner coordinates and valid hidden positions.
        scratch: Temporary physical words, permissions and round workspace.
        support: Resulting owner hands.
        success: Final feasibility per hand.
        reset: Final withdrawals per hand.
        pair: Updated physical pair before semantic narrowing.
    """
    # The physical pair supplies both the first semantic words and the
    # original permissions. No other program reads this candidate's scratch.
    row = pl.program_id(0)
    actors, targets, cards, grounded = hands
    raw, ground, initial, literal, claims, work = scratch
    game = program.reader.game[row]
    actor = actors[row, 0]
    address = game * 5 + targets[row, 0]
    scope = jax.tree.map(lambda field: round_kernel._Row(field, address), program.reader.scope)
    prior = round_kernel._Row(program.reader.scope.ground, game * 5 + actor)
    sources = scope.cards, scope.raw, scope.ground, scope.capacity
    _first_pair(question[0], sources, targets, actor, question[1], pair, literal, raw, ground)
    pallas_backend.barrier()
    scope = scope._replace(raw=raw, ground=ground)
    _permissions(scope, prior, actor, row, claims, initial)
    pallas_backend.barrier()

    # The original dependency and all chronological vetoes remain intact.
    # Once the last import settles, project only this question's recipient.
    reader = program.reader._replace(scope=scope, support=initial, proof=scope.original_dependencies)
    program = program._replace(reader=reader, imports=program.imports._replace(permissions=claims))
    round_kernel._kernel(program, *work)
    pallas_backend.barrier()
    history = work[2]
    incoming = history.words, claims, scope.hidden, scope.capacity
    flags = history.simplified, original, literal
    positions = actors, targets, cards, grounded, raw, pair
    _kernel(data, incoming, flags, positions, support, success, reset)


def evaluate_actor(state, original, clue, queue):
    """Solve all alternative clues in parallel with no intermediate dispatches.

    Args:
        state: Selected games pointing at the full original clue bank.
        original: Pre-clue actor evidence.
        clue: Decoded hypothetical clue per scheduled game.
        queue: One incoming recipient row per such game.

    Returns:
        Final hand words, feasibility, withdrawals and physical clue masks.
    """
    # Reuse the existing owner kernel's physical premises and recovery checks.
    reader, physical, donors, start = round_kernel.actor_inputs(original, queue, state.clues)
    reader = reader._replace(support=None)
    program = round_kernel._program(reader, state.clues.original, original.geometry,
                                    physical, donors, start, clue.active)
    count = queue.owners.shape[0]
    data = (original.support, original.dependencies, original.feasible, original.simplified,
            original.physical.feasible)
    hands = (queue.observers, queue.owners, state.hand_card_ids,
             original.physical.grounded_masks)
    question = state.literal_masks, (clue.active, clue.identity_mask, clue.touched)
    prior = original.base.retained

    # These rows exist only within one program. The first four coordinates
    # of the physical pair also supply the output Grounded hand.
    shape = jax.ShapeDtypeStruct
    word = shape((count, 20), jnp.uint32)
    claims = knowledge.SelfImport(shape((count, 20), jnp.bool_), shape((count, 2), jnp.uint32), word)
    scratch = (word, word, word, shape(queue.owners.shape, jnp.bool_), claims,
               round_kernel._shape(count, donors))
    status = shape(original.feasible.shape, jnp.bool_)
    output = (scratch, shape(original.support.shape, jnp.uint32), status, status,
              shape((count, 1, 8), jnp.uint32))
    call = pallas_backend.call(
        _evaluate, out_shape=output, grid=(count,), name="hsm_actor_witness",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return call(program, prior, question, data, hands)[1:]
