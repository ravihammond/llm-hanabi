"""Render checkpoint games and format their action and board reports."""

from typing import Any
from dataclasses import dataclass
import os
import sys
import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from rl.models.agent import Agent
from rl.envs.evaluation_environment import build_evaluation_environment
from rl.game.game_seed import key_from_game_seed, runtime_key_from_game_seed_key
from rl.evaluation.hanabi_render import format_card_identity, format_compact_game_state

_RENDER_WIDTH = 88


@dataclass(frozen=True)
class _RenderContext:
    """Static dependencies for one host-rendered checkpoint game."""

    env: Any
    agent: Any
    verifier: Any
    h_group_route: bool
    config: dict[str, Any]
    theme: Any
    print_fn: Any


def _render_initial_state(env, agent, actor_critic_params, config):
    """Reset one rendered game and its policy carries.

    Args:
        env: Hanabi environment supplying action dimensions and physical card labels.
        agent: Existing policy wrapper used for checkpoint inference.
        actor_critic_params: Parameters for the selected checkpoint.
        config: Evaluation configuration including the resolved game coordinates.

    Returns:
        Resolved game seed, selected policy parameters, and initial rendered-game carry.
    """

    # Resolve the Game Seed before resetting authority and initializing each player’s recurrent state.
    resolved_game_seed = int(config["EVAL_GAME_SEED"]) + int(config["EVAL_GAME_INDEX"])
    game_seed_key = key_from_game_seed(resolved_game_seed)
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs_O_, env_state = env.reset(game_seed_key)
    agents_params = [actor_critic_params for _ in range(env.num_agents)]
    hidden_states_L1W_ = [
        agent.initialize_hidden_state(
            config["RNN"],
            config["NUM_RNN_LAYERS"],
            1,
            config["LAYER_WIDTH"],
        )
        for _ in agents_params
    ]
    done = False
    turn = 0
    cum_reward = 0.0
    return (
        resolved_game_seed,
        agents_params,
        (rng, obs_O_, env_state, hidden_states_L1W_, done, turn, cum_reward),
    )


def _print_render_header(context, checkpoint_path, model_seed, resolved_game_seed):
    """Print the existing checkpoint and game-coordinate header.

    Args:
        context: Environment, policy, verifier, and display dependencies for this game.
        checkpoint_path: Checkpoint filename displayed in the game header.
        model_seed: Model Seed selector displayed in the game header.
        resolved_game_seed: Concrete Game Seed after adding the Game Index.
    """

    # Show the checkpoint identity before the public and resolved game coordinates.
    print_fn, theme, config = context.print_fn, context.theme, context.config
    print_fn("")
    print_fn(_render_rule(theme, "="))
    print_fn(theme.style("HANABI SELF-PLAY RENDER", "bold", "cyan"))
    print_fn(
        _render_meta_line(
            "Checkpoint",
            checkpoint_path if checkpoint_path is not None else "<in-memory>",
            theme,
        )
    )
    print_fn(
        _render_meta_line(
            "Model seed", model_seed if model_seed is not None else "<unknown>", theme
        )
    )
    print_fn(_render_meta_line("Game seed", config["EVAL_GAME_SEED"], theme))
    print_fn(_render_meta_line("Game index", config["EVAL_GAME_INDEX"], theme))
    print_fn(_render_meta_line("Resolved Game Seed", resolved_game_seed, theme))
    print_fn(_render_rule(theme, "="))


def _print_turn_board(context, raw_state, turn):
    """Print the existing physical board before the next action.

    Args:
        context: Environment, policy, verifier, and display dependencies for this game.
        raw_state: Unwrapped physical Hanabi state before the turn.
        turn: Host-side count of completed rendered turns.
    """

    # Compute the remaining final round before passing the unchanged board to the formatter.
    env, theme, print_fn = context.env, context.theme, context.print_fn
    print_fn("")
    print_fn(_render_rule(theme))
    final_round = (
        -1
        if _to_int(raw_state.last_round_count) == 0
        else int(env.num_agents) + 1 - _to_int(raw_state.last_round_count)
    )
    for line in format_compact_game_state(
        env,
        raw_state,
        turn=_to_int(raw_state.turn),
        replay_boundary=turn,
        final_round=final_round,
        theme=theme,
    ):
        print_fn(line)


def _render_actions(
    context, agents_params, obs_O_, raw_state, hidden_states_L1W_, rng, done
):
    """Choose each player’s action and advance its recurrent state.

    Args:
        context: Environment, policy, verifier, and display dependencies for this game.
        agents_params: Checkpoint parameters in environment agent order.
        obs_O_: Current observations indexed by environment agent name.
        raw_state: Unwrapped physical Hanabi state before the turn.
        hidden_states_L1W_: Mutable recurrent carries in environment agent order.
        rng: Runtime key advanced in the existing actor and environment order.
        done: Whether the current game has completed.

    Returns:
        Selected actions, updated recurrent carries, and next random key.
    """

    # Apply the existing legal masks before splitting one policy key per agent in order.
    env, agent, verifier = context.env, context.agent, context.verifier
    h_group_route, config = context.h_group_route, context.config
    avail_actions_A_ = env.get_legal_moves(raw_state)
    if not h_group_route:
        avail_actions_A_ = verifier.get_available_actions(
            env.agents,
            raw_state,
            avail_actions_A_,
            config["CONV_PI_INJECTION"],
        )

    actions = {}
    for i, agent_id in enumerate(env.agents):
        rng, _rng = jax.random.split(rng)
        hidden_states_L1W_[i], action = agent.act(
            agents_params[i],
            obs_O_[agent_id][None],
            jnp.array([done]),
            avail_actions_A_[agent_id][None],
            hidden_states_L1W_[i],
            _rng,
        )
        actions[agent_id] = jnp.asarray(action).reshape(-1)[0]

    return actions, hidden_states_L1W_, rng


def _render_turn(context, agents_params, carry):
    """Render and execute one turn with the existing policy and RNG order.

    Args:
        context: Environment, policy, verifier, and display dependencies for this game.
        agents_params: Checkpoint parameters in environment agent order.
        carry: Runtime key, observations, state, recurrent carries, done flag, turn, and score.

    Returns:
        Updated rendered-game carry after one complete turn.
    """

    # Show the board, choose and display actions, then step authority and report the result.
    env, theme, print_fn = context.env, context.theme, context.print_fn
    rng, obs_O_, env_state, hidden_states_L1W_, done, turn, cum_reward = carry
    raw_state = env_state.env_state
    actor_seat = _current_seat(raw_state)
    actor_player = _player_index_for_seat(raw_state, actor_seat)

    _print_turn_board(context, raw_state, turn)

    actions, hidden_states_L1W_, rng = _render_actions(
        context, agents_params, obs_O_, raw_state, hidden_states_L1W_, rng, done
    )

    acting_agent_id = env.agents[actor_player]
    chosen_action = _to_int(actions[acting_agent_id])
    print_fn(
        f"{theme.label('Action')} "
        f"{format_render_action(env, raw_state, actor_seat, chosen_action, theme=theme)}"
    )

    rng, _rng = jax.random.split(rng)
    obs_O_, env_state, reward, dones, _ = env.step(_rng, env_state, actions)
    step_reward = _to_float(reward["__all__"])
    cum_reward += step_reward
    post_snapshot = _board_snapshot(env_state.env_state)
    print_fn(
        f"{theme.label('Result')} "
        f"{_format_step_result(env, post_snapshot, step_reward, theme)}"
    )

    done = bool(np.asarray(dones["__all__"]))
    turn += 1

    return rng, obs_O_, env_state, hidden_states_L1W_, done, turn, cum_reward


def render_self_play_game(
    actor_critic_params: Any,
    config: dict[str, Any],
    *,
    checkpoint_path: Any = None,
    model_seed: str | int | None = None,
    print_fn=print,
) -> float:
    """Render one greedy self-play game through the folder-eval path.

    Args:
        actor_critic_params: Parameters for the single selected checkpoint.
        config: Eval config containing the environment and resolved game seed.
        checkpoint_path: Optional checkpoint path shown in the trace header.
        model_seed: Optional model-seed selector shown in the trace header.
        print_fn: Output callable used for tests and console rendering.

    Returns:
        The final unshaped environment score for the rendered game.
    """

    # Build the existing reward route before carrying the game through its displayed turns.
    env, verifier, h_group_route = build_evaluation_environment(config)
    agent = Agent(config, env)

    resolved_game_seed, agents_params, carry = _render_initial_state(
        env, agent, actor_critic_params, config
    )
    theme = _render_theme(config, print_fn)
    context = _RenderContext(
        env, agent, verifier, h_group_route, config, theme, print_fn
    )
    _print_render_header(context, checkpoint_path, model_seed, resolved_game_seed)
    while not carry[4]:
        carry = _render_turn(context, agents_params, carry)
    cum_reward = carry[-1]
    print_fn("")
    print_fn(_render_rule(theme, "="))
    print_fn(f"{theme.label('Final Score')} {theme.score(_format_number(cum_reward))}")
    print_fn(_render_rule(theme, "="))
    return cum_reward


def format_render_action(
    env: Any,
    state: Any,
    actor_seat: int,
    action: int,
    *,
    color: bool = False,
    theme: Any | None = None,
) -> str:
    """Return a plain-English description of one JAXMARL Hanabi action.

    Args:
        env: Hanabi environment supplying action dimensions and physical card labels.
        state: Physical Hanabi state used for the displayed action or board.
        actor_seat: Physical seat of the acting player.
        action: Canonical action ID to describe.
        color: Color identifier or color-output option used by this formatter.
        theme: Existing display theme controlling terminal styles.

    Returns:
        Human-readable actor and action description with optional terminal styling.
    """

    # Decode the action ranges in discard, play, color-clue, and rank-clue order.
    if theme is None:
        theme = _RenderTheme(enabled=color)
    action = int(action)
    hand_size = int(env.hand_size)
    actor_player = _player_index_for_seat(state, actor_seat)
    actor_label = theme.player(f"Player {actor_player}")
    action_count = int(env.action_space(env.agents[0]).n)

    if action == action_count - 1:
        return f"{actor_label} -> {theme.muted('No-op')}"
    if 0 <= action < hand_size:
        card = np.asarray(state.player_hands)[actor_seat, action]
        return (
            f"{actor_label} -> {theme.discard('Discard')} "
            f"{theme.slot(action)} ({format_card_identity(env, card, theme=theme)})"
        )
    if hand_size <= action < 2 * hand_size:
        slot = action - hand_size
        card = np.asarray(state.player_hands)[actor_seat, slot]
        return (
            f"{actor_label} -> {theme.play('Play')} "
            f"{theme.slot(slot)} ({format_card_identity(env, card, theme=theme)})"
        )

    color_count = int(env.num_colors)
    rank_count = int(env.num_ranks)
    color_clue_end = 2 * hand_size + (int(env.num_agents) - 1) * color_count
    rank_clue_end = color_clue_end + (int(env.num_agents) - 1) * rank_count
    if 2 * hand_size <= action < color_clue_end:
        clue_index = action - 2 * hand_size
        color = clue_index % color_count
        return (
            f"{actor_label} -> {theme.value('Hint')} {_color_name(env, color, theme)}"
        )
    if color_clue_end <= action < rank_clue_end:
        clue_index = action - color_clue_end
        rank = clue_index % rank_count
        return f"{actor_label} -> {theme.value('Hint')} {theme.rank(rank + 1)}"

    return f"{actor_label} -> {theme.muted(f'Unknown action {action}')}"


def _format_step_result(
    env: Any,
    post_snapshot: dict[str, int],
    reward: float,
    theme: Any,
) -> str:
    """Format the completed action’s reward and board counters.

    Args:
        env: Hanabi environment supplying action dimensions and physical card labels.
        post_snapshot: Compact board counters after the action.
        reward: Environment reward from the completed action.
        theme: Existing display theme controlling terminal styles.

    Returns:
        Formatted reward and public board counters.
    """

    # Read the compact post-action snapshot before composing the established result line.
    score = post_snapshot["score"]
    clues = post_snapshot["clues"]
    lives = post_snapshot["lives"]
    deck = post_snapshot["deck"]
    max_clues = int(env.max_info_tokens)
    max_lives = int(env.max_life_tokens)
    return (
        f"reward {theme.reward(_format_signed_number(reward), reward)}, "
        f"score {theme.score(f'{score}/25')}, "
        f"clues {theme.value(f'{clues}/{max_clues}')}, "
        f"lives {theme.value(f'{lives}/{max_lives}')}, "
        f"deck {theme.deck(str(deck))}"
    )


def _board_snapshot(state: Any) -> dict[str, int]:
    """Read the board counters used in the rendered result line.

    Args:
        state: Physical Hanabi state used for the displayed action or board.

    Returns:
        Mapping containing score, clue, life, and deck counters.
    """

    # Convert authority arrays into the existing host-side counter fields.
    return {
        "score": _to_int(state.score),
        "clues": _to_int(np.asarray(state.info_tokens).sum()),
        "lives": _to_int(np.asarray(state.life_tokens).sum()),
        "deck": _to_int(np.asarray(state.deck).sum()),
    }


def _target_player_for_relative_seat(
    state: Any, actor_seat: int, relative_target: int
) -> int:
    """Resolve a clue receiver to its roster player.

    Args:
        state: Physical Hanabi state used for the displayed action or board.
        actor_seat: Physical seat of the acting player.
        relative_target: Clue receiver offset from the acting seat.

    Returns:
        Roster player index receiving the clue.
    """

    # Wrap the relative target around physical seats before applying seat order.
    target_seat = (int(actor_seat) + int(relative_target) + 1) % len(
        np.asarray(state.seat_order)
    )
    return _player_index_for_seat(state, target_seat)


def _player_index_for_seat(state: Any, seat: int) -> int:
    """Resolve a physical seat to its roster player.

    Args:
        state: Physical Hanabi state used for the displayed action or board.
        seat: Physical seat to translate through the state’s seat order.

    Returns:
        Roster player index for the physical seat.
    """

    # Index the authoritative seat-order array for the requested seat.
    return int(np.asarray(state.seat_order)[int(seat)])


def _current_seat(state: Any) -> int:
    """Read the currently acting physical seat.

    Args:
        state: Physical Hanabi state used for the displayed action or board.

    Returns:
        Currently acting physical seat index.
    """

    # Decode the authority’s one-hot acting-seat field.
    return int(np.nonzero(np.asarray(state.cur_player_idx))[0][0])


def _color_symbol(env: Any, color: int, theme: Any | None = None) -> str:
    """Return the established display symbol for a card color.

    Args:
        env: Hanabi environment supplying action dimensions and physical card labels.
        color: Color identifier or color-output option used by this formatter.
        theme: Existing display theme controlling terminal styles.

    Returns:
        The established display symbol for a card color.
    """

    # Use the environment’s color encoding before applying optional card styling.
    color_map = getattr(env, "color_map", None)
    if color_map is None:
        symbol = str(color)
    else:
        symbol = str(color_map[int(color)])
    if theme is None:
        return symbol
    return _style_card_text(env, int(color), symbol, theme)


def _color_name(env: Any, color: int, theme: Any | None = None) -> str:
    """Return the established readable color label.

    Args:
        env: Hanabi environment supplying action dimensions and physical card labels.
        color: Color identifier or color-output option used by this formatter.
        theme: Existing display theme controlling terminal styles.

    Returns:
        The established readable color label.
    """

    # Resolve the environment color before choosing its readable name and style.
    names = {
        "R": "red",
        "Y": "yellow",
        "G": "green",
        "W": "white",
        "B": "blue",
    }
    symbol = _color_symbol(env, color, None)
    name = names.get(symbol, symbol)
    if theme is None:
        return name
    return _style_card_text(env, int(color), name, theme)


def _format_delta(before: int, after: int, theme: Any, *, neutral: bool = False) -> str:
    """Format a before-and-after counter change.

    Args:
        before: Counter value before the action.
        after: Counter value after the action.
        theme: Existing display theme controlling terminal styles.
        neutral: Whether changes should use neutral styling.

    Returns:
        Styled before-and-after counter label.
    """

    # Calculate the signed difference before selecting neutral or directional styling.
    diff = after - before
    text = f"{diff:+d} ({before} -> {after})"
    if neutral:
        return theme.value(text)
    if diff > 0:
        return theme.good(text)
    if diff < 0:
        return theme.bad(text)
    return theme.muted(text)


def _format_signed_number(value: float) -> str:
    """Format a number with the established explicit sign.

    Args:
        value: Value to convert or display.

    Returns:
        Number formatted with an explicit sign.
    """

    # Reuse the ordinary numeric formatter before adding a positive sign when needed.
    formatted = _format_number(abs(value))
    sign = "+" if value >= 0 else "-"
    return f"{sign}{formatted}"


def _format_number(value: float) -> str:
    """Format integral and fractional values consistently.

    Args:
        value: Value to convert or display.

    Returns:
        Compact integral or fractional number string.
    """

    # Display whole values without decimals while retaining fractional precision.
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _to_int(value: Any) -> int:
    """Convert a scalar array to its host integer.

    Args:
        value: Value to convert or display.

    Returns:
        Host integer from the first flattened array element.
    """

    # Materialize the scalar through NumPy before converting its type.
    return int(np.asarray(value).reshape(-1)[0])


def _to_float(value: Any) -> float:
    """Convert a scalar array to its host float.

    Args:
        value: Value to convert or display.

    Returns:
        Host float from the first flattened array element.
    """

    # Materialize the scalar through NumPy before converting its type.
    return float(np.asarray(value).reshape(-1)[0])


class _RenderTheme:
    codes = {
        "reset": "\033[0m",
        "bold": "\033[1m",
        "dim": "\033[2m",
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "magenta": "\033[35m",
        "cyan": "\033[36m",
        "white": "\033[37m",
        "bright_white": "\033[97m",
    }

    card_codes = {
        "R": ("red", "bold"),
        "Y": ("yellow", "bold"),
        "G": ("green", "bold"),
        "W": ("bright_white", "bold"),
        "B": ("blue", "bold"),
    }

    def __init__(self, *, enabled: bool) -> None:
        """Set whether the display theme emits terminal codes.

        Args:
            enabled: Whether terminal color and emphasis codes are enabled.
        """

        # Store the caller’s explicit styling choice.
        self.enabled = enabled

    def style(self, text: Any, *styles: str) -> str:
        """Apply the requested terminal styles when enabled.

        Args:
            text: Text to format with the selected terminal styles.
            *styles: Names of terminal styles applied in caller order.

        Returns:
            Text with recognized styles applied when terminal styling is enabled.
        """

        # Convert text first, then wrap it in recognized style codes and the reset code.
        text = str(text)
        if not self.enabled or not styles:
            return text
        prefix = "".join(self.codes[style] for style in styles if style in self.codes)
        return f"{prefix}{text}{self.codes['reset']}" if prefix else text

    def label(self, text: Any) -> str:
        """Apply the established style for a metadata label.

        Args:
            text: Text to format with the selected terminal styles.

        Returns:
            Label followed by a colon and optional heading emphasis.
        """

        # Pass the metadata label through the shared terminal-style formatter.
        return self.style(f"{text}:", "bold", "cyan")

    def muted(self, text: Any) -> str:
        """Apply the established style for a secondary text.

        Args:
            text: Text to format with the selected terminal styles.

        Returns:
            Text with optional dim terminal emphasis.
        """

        # Pass the secondary text through the shared terminal-style formatter.
        return self.style(text, "dim")

    def value(self, text: Any) -> str:
        """Apply the established style for a ordinary value.

        Args:
            text: Text to format with the selected terminal styles.

        Returns:
            Text with optional bright terminal emphasis.
        """

        # Pass the ordinary value through the shared terminal-style formatter.
        return self.style(text, "bright_white")

    def player(self, text: Any) -> str:
        """Apply the established style for a roster player.

        Args:
            text: Text to format with the selected terminal styles.

        Returns:
            Player label with optional magenta terminal emphasis.
        """

        # Pass the roster player through the shared terminal-style formatter.
        return self.style(text, "bold", "magenta")

    def slot(self, value: Any) -> str:
        """Apply the established style for a hand slot.

        Args:
            value: Value to convert or display.

        Returns:
            Slot value rendered as text with optional bold emphasis.
        """

        # Pass the hand slot through the shared terminal-style formatter.
        return self.style(value, "bold", "white")

    def rank(self, value: Any) -> str:
        """Apply the established style for a card rank.

        Args:
            value: Value to convert or display.

        Returns:
            Rank value rendered as text with optional bold emphasis.
        """

        # Pass the card rank through the shared terminal-style formatter.
        return self.style(value, "bold", "white")

    def card(self, symbol: str, value: Any) -> str:
        """Style a card value according to its color symbol.

        Args:
            symbol: Card-color symbol selecting the existing color styles.
            value: Value to convert or display.

        Returns:
            Card text with the style associated with its color symbol.
        """

        # Select the existing color-code tuple before formatting the card value.
        return self.style(value, *self.card_codes.get(symbol, ()))

    def score(self, value: Any) -> str:
        """Apply the established style for a game score.

        Args:
            value: Value to convert or display.

        Returns:
            Score value rendered as text with optional green emphasis.
        """

        # Pass the game score through the shared terminal-style formatter.
        return self.style(value, "bold", "green")

    def deck(self, value: Any) -> str:
        """Apply the established style for a deck count.

        Args:
            value: Value to convert or display.

        Returns:
            Deck value rendered as text with optional blue emphasis.
        """

        # Pass the deck count through the shared terminal-style formatter.
        return self.style(value, "bold", "blue")

    def play(self, value: Any) -> str:
        """Apply the established style for a play action.

        Args:
            value: Value to convert or display.

        Returns:
            Play text with optional green emphasis.
        """

        # Pass the play action through the shared terminal-style formatter.
        return self.style(value, "bold", "green")

    def discard(self, value: Any) -> str:
        """Apply the established style for a discard action.

        Args:
            value: Value to convert or display.

        Returns:
            Discard text with optional yellow emphasis.
        """

        # Pass the discard action through the shared terminal-style formatter.
        return self.style(value, "bold", "yellow")

    def reward(self, value: Any, raw_value: float) -> str:
        """Style a reward according to its numeric sign.

        Args:
            value: Value to convert or display.
            raw_value: Numeric reward used to choose positive, negative, or neutral styling.

        Returns:
            Reward text emphasized according to its positive, negative, or zero value.
        """

        # Choose positive or negative emphasis, using muted output for zero.
        if raw_value > 0:
            return self.good(value)
        if raw_value < 0:
            return self.bad(value)
        return self.muted(value)

    def good(self, value: Any) -> str:
        """Apply the established style for a positive result.

        Args:
            value: Value to convert or display.

        Returns:
            Text with optional green emphasis.
        """

        # Pass the positive result through the shared terminal-style formatter.
        return self.style(value, "bold", "green")

    def bad(self, value: Any) -> str:
        """Apply the established style for a negative result.

        Args:
            value: Value to convert or display.

        Returns:
            Text with optional red emphasis.
        """

        # Pass the negative result through the shared terminal-style formatter.
        return self.style(value, "bold", "red")


def _render_theme(config: dict[str, Any], print_fn: Any) -> _RenderTheme:
    """Choose the existing color policy for rendered game output.

    Args:
        config: Evaluation configuration including the resolved game coordinates.
        print_fn: Output callable receiving each formatted line.

    Returns:
        Render theme with the configured terminal-colour policy.
    """

    # Honor the explicit render option before environment flags and terminal detection.
    forced = config.get("RENDER_COLOR")
    if forced is not None:
        return _RenderTheme(enabled=bool(forced))
    if os.environ.get("NO_COLOR"):
        return _RenderTheme(enabled=False)
    if os.environ.get("FORCE_COLOR"):
        return _RenderTheme(enabled=True)
    if print_fn is not print:
        return _RenderTheme(enabled=False)
    return _RenderTheme(enabled=sys.stdout.isatty())


def _console_theme() -> _RenderTheme:
    """Choose the existing color policy for evaluation console output.

    Returns:
        Console theme with the configured terminal-colour policy.
    """

    # Honor environment color flags before checking whether stdout is a terminal.
    if os.environ.get("NO_COLOR"):
        return _RenderTheme(enabled=False)
    if os.environ.get("FORCE_COLOR"):
        return _RenderTheme(enabled=True)
    return _RenderTheme(enabled=sys.stdout.isatty())


def _render_rule(theme: _RenderTheme, char: str = "-") -> str:
    """Format the existing fixed-width horizontal rule.

    Args:
        theme: Existing display theme controlling terminal styles.
        char: Character repeated to form the horizontal rule.

    Returns:
        Styled fixed-width horizontal rule.
    """

    # Repeat the requested character before applying muted styling.
    return theme.muted(char * _RENDER_WIDTH)


def _render_meta_line(label: str, value: Any, theme: _RenderTheme) -> str:
    """Format one aligned metadata label and value.

    Args:
        label: Metadata label displayed beside its value.
        value: Value to convert or display.
        theme: Existing display theme controlling terminal styles.

    Returns:
        Aligned metadata label and value.
    """

    # Align the muted label before displaying its emphasized value.
    return f"{theme.muted(label + ':'):<20} {theme.value(value)}"


def _format_turn_header(
    turn: int,
    actor_player: int,
    actor_seat: int,
    theme: _RenderTheme,
) -> str:
    """Format the established turn-only header.

    Args:
        turn: Host-side count of completed rendered turns.
        actor_player: Stable roster player retained by the header interface.
        actor_seat: Physical seat of the acting player.
        theme: Existing display theme controlling terminal styles.

    Returns:
        Horizontal rule and styled turn header.
    """

    # Keep the physical and roster actor arguments without adding them to the displayed title.
    title = f"TURN {turn}"
    return f"{_render_rule(theme)}\n{theme.style(title, 'bold')}"


def _token_bar(value: int, maximum: int, theme: _RenderTheme, color: str) -> str:
    """Format a bounded counter as filled and empty token marks.

    Args:
        value: Value to convert or display.
        maximum: Maximum counter value represented by the token bar.
        theme: Existing display theme controlling terminal styles.
        color: Color identifier or color-output option used by this formatter.

    Returns:
        Styled filled and empty token marks inside brackets.
    """

    # Clamp the filled marks before styling the remaining empty positions.
    filled = "|" * max(0, min(value, maximum))
    empty = "." * max(0, maximum - value)
    return "[" f"{theme.style(filled, 'bold', color)}" f"{theme.muted(empty)}" "]"


def _style_card_text(env: Any, color: int, text: Any, theme: _RenderTheme) -> str:
    """Apply the card color’s established terminal styles.

    Args:
        env: Hanabi environment supplying action dimensions and physical card labels.
        color: Color identifier or color-output option used by this formatter.
        text: Text to format with the selected terminal styles.
        theme: Existing display theme controlling terminal styles.

    Returns:
        Text styled using the card colour's configured terminal codes.
    """

    # Resolve the color symbol before selecting its configured card style.
    symbol = _color_symbol(env, color, None)
    return theme.style(text, *theme.card_codes.get(symbol, ("bright_white",)))


def play_game_render(rng, agents_params, config):
    """Retain the legacy interactive render loop.

    Args:
        rng: Runtime key advanced in the existing actor and environment order.
        agents_params: Checkpoint parameters in environment agent order.
        config: Evaluation configuration including the resolved game coordinates.
    """

    # Advance the existing policy loop while retaining its manual action override.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    game_seed_key = rng
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs_O_, env_state = env.reset(game_seed_key)
    hidden_states_L1W_ = [
        agent.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]
        )
        for _ in agents_params
    ]
    cum_reward = 0.0
    done = False
    turn = 0

    while not done:
        env.render(env_state)
        avail_actions_A_ = env.get_legal_moves(env_state)
        actions = {}
        for i, agent_id in enumerate(env.agents):
            hidden_states_L1W_[i], actions[agent_id] = agent.act(
                agents_params[i],
                obs_O_[agent_id][None],
                jnp.array([done]),
                avail_actions_A_[agent_id][None],
                hidden_states_L1W_[i],
            )
            actions[agent_id] = actions[agent_id][0]
            if i == 0 and turn % len(env.agents) == 0:
                print("AI action: ", actions[agent_id])
                actions[agent_id] = int(input("Enter your action: "))

        rng, _rng = jax.random.split(rng)
        obs_O_, env_state, reward, dones, _ = env.step(_rng, env_state, actions)

        cum_reward += reward["__all__"]
        done = dones["__all__"]
        turn += 1
