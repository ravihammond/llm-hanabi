"""Share declared matching/source premises without importing collected tests.

These builders preserve explicit component inputs. They do not claim that a
public clue history admits the supplied records or deliberately invalid words.
"""

import random

import jax
import jax.numpy as jnp

from rl.conventions.h_group import duplicates, matching


PROJECT_DUPLICATES = jax.jit(duplicates.project)
FIND_REQUIRED = jax.jit(matching.required)
FIND_SUPPORT = jax.jit(matching.support)
PROJECT_DUPLICATE_BATCH = jax.jit(jax.vmap(duplicates.project))
FIND_REQUIRED_BATCH = jax.jit(jax.vmap(matching.required))
FIND_SUPPORT_BATCH = jax.jit(jax.vmap(matching.support))


def _hidden_supplier_scope(words, strong, counts, *, dead=0):
    """Arrange a tiny current hidden scope without solving its original inputs.

    Args:
        words: Independent supported, raw and ordinary original identity words.
        strong: Which originals carry accepted mandatory useful-role evidence.
        counts: Twenty-five independently specified remaining physical copies.
        dead: Publicly played or unreachable identity word.

    Returns:
        Declared duplicate inputs with empty retained certificate channels.
    """
    # Component fixtures state their independent premises directly. Genuine
    # clue histories use Scenario instead and never pass through this builder.
    size = len(words)
    domains = jnp.asarray(words, jnp.uint32)
    promises = jnp.asarray(strong, jnp.bool_)
    proof = jnp.zeros((size, 2), jnp.uint32)
    members = jnp.asarray(tuple((1 << card, 0) for card in range(size)), jnp.uint32)

    # Every original is concealed and owned in this small worked frame. Its
    # useful role is distinct from identity; no extra guaranteed copy is added.
    return dict(
        support=domains, raw=domains, ground=domains,
        positive=jnp.where(promises, domains, jnp.uint32(0)), strong=promises,
        dependencies=proof, card_bits=members,
        hidden=jnp.ones(size, jnp.bool_), owned=jnp.ones(size, jnp.bool_),
        capacity=jnp.asarray(counts, jnp.int32), dead=jnp.uint32(dead),
        source_masks=jnp.zeros(size, jnp.uint32), source_dependencies=proof,
        reserved_mask=jnp.uint32(0),
        reserved_dependencies=jnp.zeros((25, 2), jnp.uint32))


def _public_exhausted_r1_scope(profile):
    """Declare the original independent public-count donor and ambiguous target.

    Args:
        profile: Two occupied cards, or five occupied cards in ten padded slots.

    Returns:
        Current duplicate inputs, occupied positions and original stable IDs.
    """
    # The original physical palette excludes R1 before either card is read.
    # That public count proof identifies R2 without depending on the target.
    if profile == "two_cards":
        words = (3, 34)
        counts = (0, 2, 0, 0, 0, 1) + (0,) * 19
    else:
        assert profile == "padded_frame"
        words = (3, 34, 1024, 32768, 1048576) + (0,) * 5
        counts = (0, 2, 2, 2, 1) + (3, 2, 2, 2, 1) * 4
    size = len(words)
    valid = jnp.asarray(tuple(word != 0 for word in words), jnp.bool_)
    inputs = _hidden_supplier_scope(words, (False,) * size, counts)
    supported = jnp.asarray((2,) + words[1:], jnp.uint32)
    inputs.update(support=supported, ground=supported, hidden=valid, owned=valid,
                  card_bits=jnp.where(valid[:, None], inputs["card_bits"], 0))
    original_ids = jnp.where(valid, jnp.arange(size, dtype=jnp.int32), -1)
    return inputs, valid, original_ids


def _original_copy_control_rows():
    """Share the original Random23 physical and qualified-source input records.

    Returns:
        The 512 original domain, occupied, physical-count and strong-role rows.
    """
    # Both consumers read the same original input sequence. Useful ceilings and
    # floors consume their historical draws without becoming current inputs.
    generator = random.Random(23)
    cases = []
    for _ in range(512):
        domains = tuple(generator.randrange(1, 16) for _ in range(4))
        valid = tuple(generator.choice((False, True)) for _ in range(4))
        capacity = tuple(generator.randrange(1, 4) for _ in range(4)) + (0,) * 21
        strong = tuple(generator.choice((False, True)) for _ in range(4))
        for options in ((0, 1, 1, 1), (0, 0, 0, 1)):
            for _ in range(4):
                generator.choice(options)
        cases.append((domains, valid, capacity, strong))
    return cases


def _original_redundancy_control_rows():
    """Share every original Random83 physical and qualified-source input.

    Returns:
        All 128 domain, occupied, physical-count, strong-role and target rows.
    """
    # Retain all ten controlled records, including the sole-source contrast.
    # The other first-six variants differ only in old floors or selected target.
    present = (True, True, True, False)
    strong = (True, True, False, False)
    cases = [((3, 3, 3, 0), present, (2, 2, 0), strong)] * 6
    cases[1] = ((3, 3, 3, 0), present, (2, 2, 0), (True, False, False, False))
    cases.extend((
        ((3, 3, 3, 0), present, (1, 1, 0), strong),
        ((1, 1, 2, 0), present, (2, 2, 0), strong),
        ((1, 2, 1, 0), present, (2, 2, 0), (False, True, False, False)),
        ((1, 2, 4, 0), present, (1, 1, 1), strong),
    ))
    targets = [2, 2, 0, 0, 2, 2, 2, 2, 2, 2]
    generator = random.Random(83)
    for _ in range(118):
        target = generator.randrange(4)
        valid = tuple(slot == target or generator.choice((False, True))
                      for slot in range(4))
        strong = tuple(generator.choice((False, True)) for _ in range(4))

        # Preserve every ceiling, floor and eligibility draw before physical
        # fields, without restoring those arbitrary old useful-copy restrictions.
        upper = tuple(generator.randrange(2) for _ in range(3))
        for limit in upper:
            generator.randrange(limit + 1)
        generator.randrange(8)
        domains = tuple(generator.randrange(8) for _ in range(4))
        capacity = tuple(generator.randrange(3) for _ in range(3))
        cases.append((domains, valid, capacity, strong))
        targets.append(target)

    # All consumers retain the original target beside the same numerical row.
    # No second generator can drift away from the historical draw sequence.
    return [(words, valid, counts + (0,) * 22, roles, target)
            for (words, valid, counts, roles), target in zip(cases, targets)]


def _impossible_original_literal_frame():
    """Declare three R1/R2 words when only one physical copy of each remains.

    Returns:
        Real deal with deliberately inconsistent supplied literal input.
    """
    from tests.src.rl.conventions.h_group import scenario_support

    # The actual deck is valid. This failure contract deliberately supplies a
    # false literal word for original2's Y1, as an upstream corrupt input could.
    # Bob visibly holds two R1s and one R2, leaving two copies for three words.
    game = scenario_support.Scenario(
        2, {0: (0, 1, 5, 3, 4), 1: (0, 0, 1, 18, 23)}, draws=(10,))
    words = jnp.asarray((3, 3, 3, 8, 16), jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    knowledge = ((words[:, None] & bits) != 0).astype(jnp.float32)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0].set(knowledge))
    game.state = game.operations.initialize(game.authority)
    return game
