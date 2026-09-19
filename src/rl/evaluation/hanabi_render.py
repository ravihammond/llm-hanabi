"""Compact, authority-truth rendering for JAXMARL Hanabi states."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Sequence

import numpy as np


def iter_seats(num_players: int, first_seat: int = 0) -> Iterator[int]:
    """Yield physical seats in circular play order from the requested seat.

    Args:
        num_players: Number of physical seats in the game.
        first_seat: Physical seat to display first.

    Yields:
        Each physical seat exactly once in play order.
    """

    # Advance from the requested physical seat and wrap once around the table.
    for offset in range(num_players):
        yield (first_seat + offset) % num_players


class PlainCompactTheme:
    """No-op theme implementing the compact renderer's presentation hooks."""

    def label(self, text: Any) -> str:
        """Add the field separator without introducing terminal styling.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Add the field separator without introducing terminal styling.
        return f"{text}:"

    def muted(self, text: Any) -> str:
        """Keep muted text readable when the caller requests a plain display.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Keep muted text readable when the caller requests a plain display.
        return str(text)

    def score(self, text: Any) -> str:
        """Convert the score label to text without adding colour escapes.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Convert the score label to text without adding colour escapes.
        return str(text)

    def value(self, text: Any) -> str:
        """Render the supplied value without changing its presentation.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Render the supplied value without changing its presentation.
        return str(text)

    def deck(self, text: Any) -> str:
        """Keep the deck count as plain text.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Keep the deck count as plain text.
        return str(text)

    def player(self, text: Any) -> str:
        """Keep the player label as plain text.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Keep the player label as plain text.
        return str(text)

    def play(self, text: Any) -> str:
        """Keep the current-player indicator as plain text.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Keep the current-player indicator as plain text.
        return str(text)

    def slot(self, text: Any) -> str:
        """Render the physical hand-slot label without styling.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Render the physical hand-slot label without styling.
        return str(text)

    def rank(self, text: Any) -> str:
        """Render the rank label without styling.

        Args:
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Render the rank label without styling.
        return str(text)

    def card(self, symbol: str, text: Any) -> str:
        """Ignore the colour-style hint and preserve the supplied card label.

        Args:
            symbol: Colour symbol supplied by the renderer and ignored by the plain theme.
            text: Field value to display without terminal styling.

        Returns:
            Plain text for the requested display field.
        """

        # Ignore the colour-style hint and preserve the supplied card label.
        del symbol
        return str(text)


def format_compact_game_state(
    env: Any,
    state: Any,
    *,
    turn: int,
    replay_boundary: int,
    final_round: int,
    player_names: Sequence[str] | None = None,
    theme: Any | None = None,
) -> tuple[str, ...]:
    """Render a complete compact authority-state snapshot.

    The state is read only. Physical hands are authority/debug truth, while the
    knowledge suffix contains only literal hints and JAXMARL possibilities.

    Args:
        env: JAXMARL Hanabi environment metadata.
        state: Synchronized raw JAXMARL state at the inspected boundary.
        turn: Authority turn displayed in the snapshot.
        replay_boundary: HSM Replay Boundary represented by ``state``.
        final_round: Remaining final-round turns, or a negative value before it.
        player_names: Optional stable names in physical seat order.
        theme: Optional presentation theme with compact-renderer hooks.

    Returns:
        Plain-width rows for one compact authority-state presentation.

    Raises:
        ValueError: If the authority turn and Replay Boundary disagree.
    """

    # Check that the displayed turn matches the state before composing the board and hands.

    if int(turn) != int(replay_boundary):
        raise ValueError("authority turn and Replay Boundary must agree")
    render_theme = theme if theme is not None else PlainCompactTheme()
    completed = int(replay_boundary)
    action_word = "action" if completed == 1 else "actions"
    rows = [
        (
            f"Turn {int(turn)}  •  Replay Boundary {completed}  •  "
            f"{completed} {action_word} completed"
        ),
        *_format_board_lines(env, state, render_theme),
        f"Final round: {_format_final_round(final_round)}",
        "",
        "Hand format: slot actual-card || literal-hints|JAXMARL possibilities",
        *_format_hand_lines(
            env,
            state,
            render_theme,
            player_names=player_names,
        ),
    ]
    return tuple(rows)


def format_profiler_game_state(
    env: Any,
    state: Any,
    *,
    turn: int,
    player_names: Sequence[str],
    first_seat: int = 0,
    theme: Any | None = None,
) -> tuple[str, ...]:
    """Render the profiler's deliberately minimal authority snapshot.

    Args:
        env: JAXMARL Hanabi environment metadata.
        state: Synchronized raw JAXMARL state at the inspected boundary.
        turn: Authority turn displayed in the snapshot.
        player_names: Stable names in physical seat order.
        first_seat: Physical seat to display first, defaulting to seat zero.
        theme: Optional presentation theme with compact-renderer hooks.

    Returns:
        Plain-width rows containing turn, board, and physical hands.
    """

    # Combine the turn, board, and physical hands using the requested display theme.

    render_theme = theme if theme is not None else PlainCompactTheme()
    return (
        f"Turn {int(turn)}",
        *_format_board_lines(env, state, render_theme),
        "",
        *_format_hand_lines(
            env,
            state,
            render_theme,
            player_names=player_names,
            first_seat=first_seat,
        ),
    )


def format_card_identity(
    env: Any,
    card: Any,
    *,
    theme: Any | None = None,
) -> str:
    """Return one physical card as compact colour-letter/rank shorthand.

    Args:
        env: JAXMARL Hanabi environment metadata.
        card: One-hot physical card identity.
        theme: Optional presentation theme with a ``card`` hook.

    Returns:
        A compact identity such as ``G4`` or ``empty`` for padding.
    """

    # Handle padding first, then decode the one-hot colour and rank for display.

    render_theme = theme if theme is not None else PlainCompactTheme()
    card_array = np.asarray(card)
    if not card_array.any():
        return render_theme.muted("empty")
    flat_index = int(np.argmax(card_array))
    color, rank = np.unravel_index(flat_index, card_array.shape)
    symbol = _color_symbol(env, int(color))
    return render_theme.card(symbol, f"{symbol}{int(rank) + 1}")


def _format_board_lines(env: Any, state: Any, theme: Any) -> tuple[str, ...]:
    """Read the public counters once before formatting the board, fireworks, and discards.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        state: Raw authority state whose public counters and hands are displayed.
        theme: Presentation hooks used for each rendered field.

    Returns:
        Rows for the board counters, fireworks, and discard pile.
    """

    # Read the public counters once before formatting the board, fireworks, and discards.
    score = _scalar(state.score)
    clues = _scalar(np.asarray(state.info_tokens).sum())
    lives = _scalar(np.asarray(state.life_tokens).sum())
    deck = _scalar(np.asarray(state.deck).sum())
    return (
        (
            f"{theme.label('Board')} "
            f"score {theme.score(f'{score}/25')}, "
            f"clues {theme.value(f'{clues}/{int(env.max_info_tokens)}')}, "
            f"lives {theme.value(f'{lives}/{int(env.max_life_tokens)}')}, "
            f"deck {theme.deck(str(deck))}"
        ),
        f"{theme.label('Fireworks')} {_format_fireworks(env, state, theme)}",
        f"{theme.label('Discards')} {_format_discards(env, state, theme)}",
    )


def _format_hand_lines(
    env: Any,
    state: Any,
    theme: Any,
    *,
    player_names: Sequence[str] | None,
    first_seat: int = 0,
) -> tuple[str, ...]:
    """Walk physical seats in display order and render each occupied hand slot.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        state: Raw authority state whose public counters and hands are displayed.
        theme: Presentation hooks used for each rendered field.
        player_names: Optional names indexed by physical seat.
        first_seat: Physical seat at which display order begins.

    Returns:
        Rows describing each physical seat and its hand cards.
    """

    # Walk physical seats in display order and render each occupied hand slot.
    rows: list[str] = []
    hands = np.asarray(state.player_hands)
    current_seat = int(np.flatnonzero(np.asarray(state.cur_player_idx))[0])
    seat_order = np.asarray(state.seat_order)
    for seat in iter_seats(int(env.num_agents), first_seat):
        player = int(seat_order[seat])
        name = (
            f"{player_names[seat]} — "
            if player_names is not None and seat < len(player_names)
            else ""
        )
        suffix = f" {theme.play('<- current player')}" if seat == current_seat else ""
        rows.append(f"{name}{theme.player(f'Player {player}')} seat {seat}{suffix}")
        for slot in range(int(env.hand_size)):
            rows.append(
                "  "
                + _format_hand_card_line(
                    env,
                    state,
                    seat,
                    slot,
                    hands[seat, slot],
                    theme,
                )
            )
    return tuple(rows)


def _format_hand_card_line(
    env: Any,
    state: Any,
    seat: int,
    slot: int,
    card: Any,
    theme: Any,
) -> str:
    """Keep the physical identity beside the separate hint and possibility information.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        state: Raw authority state whose public counters and hands are displayed.
        seat: Physical seat containing the card.
        slot: Physical hand slot containing the card.
        card: One-hot physical card identity.
        theme: Presentation hooks used for each rendered field.

    Returns:
        One card row containing its slot, physical identity, and knowledge.
    """

    # Keep the physical identity beside the separate hint and possibility information.
    return (
        f"{theme.slot(slot)} "
        f"{format_card_identity(env, card, theme=theme)} "
        f"|| {_format_card_knowledge(env, state, seat, slot, theme)}"
    )


def _format_card_knowledge(
    env: Any,
    state: Any,
    seat: int,
    slot: int,
    theme: Any,
) -> str:
    """Read literal hints first, then summarize the remaining colour and rank possibilities.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        state: Raw authority state whose public counters and hands are displayed.
        seat: Physical seat containing the card.
        slot: Physical hand slot containing the card.
        theme: Presentation hooks used for each rendered field.

    Returns:
        Compact literal hints and remaining identity possibilities.
    """

    # Read literal hints first, then summarize the remaining colour and rank possibilities.
    colors_revealed = np.asarray(state.colors_revealed)[seat, slot]
    ranks_revealed = np.asarray(state.ranks_revealed)[seat, slot]
    knowledge = np.asarray(state.card_knowledge)[seat, slot].reshape(
        int(env.num_colors),
        int(env.num_ranks),
    )
    color_hint = theme.muted("X")
    if colors_revealed.any():
        color_hint = theme.card(
            _color_symbol(env, int(np.argmax(colors_revealed))),
            _color_symbol(env, int(np.argmax(colors_revealed))),
        )
    rank_hint = theme.muted("X")
    if ranks_revealed.any():
        rank_hint = theme.rank(int(np.argmax(ranks_revealed)) + 1)

    if not knowledge.any():
        possible = ""
    elif int(knowledge.sum()) == 1:
        possible = format_card_identity(env, knowledge, theme=theme)
    else:
        possible_colors = "".join(
            theme.card(_color_symbol(env, color), _color_symbol(env, color))
            for color in range(int(env.num_colors))
            if knowledge[color].any()
        )
        possible_ranks = "".join(
            theme.rank(rank + 1)
            for rank in range(int(env.num_ranks))
            if knowledge[:, rank].any()
        )
        possible = f"{possible_colors}{possible_ranks}"
    return f"{color_hint}{rank_hint}|{possible}"


def _format_fireworks(env: Any, state: Any, theme: Any) -> str:
    """Display each colour with the number of cards already played on its stack.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        state: Raw authority state whose public counters and hands are displayed.
        theme: Presentation hooks used for each rendered field.

    Returns:
        Colour and height labels for every firework stack.
    """

    # Display each colour with the number of cards already played on its stack.
    fireworks = np.asarray(state.fireworks)
    return " ".join(
        theme.card(
            _color_symbol(env, color),
            f"{_color_symbol(env, color)}{int(fireworks[color].sum())}",
        )
        for color in range(int(env.num_colors))
    )


def _format_discards(env: Any, state: Any, theme: Any) -> str:
    """Ignore unused discard storage and display the recorded physical cards in order.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        state: Raw authority state whose public counters and hands are displayed.
        theme: Presentation hooks used for each rendered field.

    Returns:
        Discarded card identities, or the empty-pile label.
    """

    # Ignore unused discard storage and display the recorded physical cards in order.
    discard_count = _scalar(state.num_cards_discarded)
    if discard_count == 0:
        return theme.muted("none")
    cards = tuple(
        format_card_identity(env, card, theme=theme)
        for card in np.asarray(state.discard_pile)[:discard_count]
        if np.asarray(card).any()
    )
    return " ".join(cards) if cards else theme.muted("none")


def _format_final_round(final_round: int) -> str:
    """Distinguish a round that has not started from one that has finished.

    Args:
        final_round: Remaining final-round turns, or a negative value before it starts.

    Returns:
        Human-readable final-round status.
    """

    # Distinguish a round that has not started from one that has finished.
    remaining = int(final_round)
    if remaining < 0:
        return "not started"
    if remaining == 0:
        return "finished"
    turn_word = "turn" if remaining == 1 else "turns"
    return f"{remaining} {turn_word} remaining"


def _color_symbol(env: Any, color: int) -> str:
    """Use the environment colour map when present, otherwise display the numeric colour.

    Args:
        env: Hanabi environment metadata used to interpret colours and hand sizes.
        color: Zero-based colour index.

    Returns:
        Mapped colour symbol or numeric fallback.
    """

    # Use the environment colour map when present, otherwise display the numeric colour.
    color_map = getattr(env, "color_map", None)
    return str(color if color_map is None else color_map[int(color)])


def _scalar(value: Any) -> int:
    """Flatten the host array and read its first scalar value as an integer.

    Args:
        value: Scalar or array whose first value is read.

    Returns:
        Integer value from the first flattened array position.
    """

    # Flatten the host array and read its first scalar value as an integer.
    return int(np.asarray(value).reshape(-1)[0])
