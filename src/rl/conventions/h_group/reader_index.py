# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Recover numerical addresses in the hand program that consumes them."""

import jax.numpy as jnp


class _Field:
    """Give one bound scalar the same interface as a per-program array."""

    def __init__(self, value):
        """Save the original value exactly once for this program."""
        # Every later reference addresses this one hand.
        self.value = value

    def __getitem__(self, key):
        """Read this scalar or derive a concealed-slot ownership flag."""
        # Only the donor's ownership mask has a physical card coordinate.
        if isinstance(key, tuple):
            return key[1] // 4 == self.value
        return self.value


def _position(seats, row, foreign):
    """Recover the clockwise owner, including reverse clue questions."""
    # The full boundary asks all four clockwise questions per observer.
    # A proposed clue also asks all four observers about the recipient.
    next_seat = row % 4 + 1
    if seats.ndim == 2:
        donor = row // 4 if foreign else row
        game, column = donor // seats.shape[1], donor % seats.shape[1]
        observer = seats[game, column]
        owner = (observer + next_seat) % 5 if foreign else observer
    else:
        game = row // 8 if foreign else row
        observer = owner = seats[game]
        if foreign:
            partner = (observer + next_seat) % 5
            observer = jnp.where(row % 8 < 4, observer, partner)
            owner = jnp.where(row % 8 < 4, partner, owner)
        column = observer
    return game, column, observer, owner


def bind(program, row):
    """Replace expanded index tables with four values held by this program."""
    # Reverse questions consume frozen donors. Keep physical identity and
    # the game whose history is being read independent of queue order.
    reader = program.reader
    imports = program.imports
    key = _position(reader.observer, row, imports is not None)
    game, column, observer, owner = key
    fields = reader.observer
    columns = fields.shape[1] if fields.ndim == 2 else 5
    donor = game * columns + column
    address = donor * 5 + owner
    agenda = program.agenda
    source = game if agenda.games is None else agenda.games[game]
    reader = reader._replace(game=_Field(game), observer=_Field(observer),
                             indices=_Field(address))
    agenda = agenda._replace(games=_Field(source), observers=reader.observer)

    # A query selects physical owners for a boundary. An active flag selects
    # all nine hands of a single clue at once. Keep their withdrawals distinct.
    enabled = program.active
    if isinstance(enabled, tuple):
        # Only the original giver reads a hypothetical clue. Bind the
        # observer and donor from the same physical seat before selecting.
        active, witness = enabled
        actor = witness[game]
        enabled = _Field(active[game] & ((actor < 0) | (actor == observer)))
    elif enabled is not None:
        enabled = enabled[game, column, owner] if enabled.ndim == 3 else enabled[game]
        enabled = _Field(enabled)
    initial = program.withdrawn
    if initial is not None:
        initial = _Field(initial[game, column, owner])
    if imports is not None:
        if imports.original is None:
            imports = imports._replace(owned=_Field(observer))
        else:
            imports = imports._replace(donor=_Field(donor))
    return program._replace(reader=reader, imports=imports, agenda=agenda,
                            withdrawn=initial, active=enabled)


def count(reader, width):
    """Count physical workers without constructing row or observer tables."""
    # Compact actor questions already have an explicit original game address.
    if reader.game is not None:
        return reader.game.shape[0]
    return reader.observer.size * max(1, width)
