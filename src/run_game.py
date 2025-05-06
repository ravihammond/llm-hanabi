# -*- coding: utf-8 -*-)
"""Runs a Hanabi game simulation using jaxmarl with configurable agents and data recording."""

import argparse
import logging
import random
import datetime
import time
import subprocess
import uuid
import sys
from typing import Any, Dict, List, Tuple, Optional
from pathlib import Path
from pprint import pprint
import os

import jax
import jax.numpy as jnp
from litellm.utils import _strip_stable_vertex_version
import numpy as np
from jaxmarl import make
from jaxmarl.environments.hanabi.hanabi import HanabiGame, HanabiEnv

from agents import AgentBuilder
from persistence import GameRecorder, RunMetadata
from utils.logging_utils import setup_logging
from utils.utils import capture_stack
from utils.llm_model_wrapper import LLMMode

# Type Aliases
PRNGKey = jax.Array
Action = jnp.ndarray
Reward = Dict[str, jnp.ndarray]
Done = Dict[str, jnp.ndarray]
Info = Dict[str, Any]
LegalMovesArray = jnp.ndarray
LegalMovesDict = Dict[str, LegalMovesArray]
AgentList = List[Any]

VALID_LLM_MODES: List[LLMMode] = ["full_chat", "single_turn"]

SHORT_MODEL_NAMES: dict[str, str] = {
    "openai/o3":                       "o3",
    "openai/o3-mini":                  "o3mini",
    "openai/o3-mini-high":             "o3high",
    "openai/o4-mini":                  "o4mini",
    "openai/o4-mini-high":             "o4high",
    "openai/gpt-4o":                   "gpt4o",
    "openai/gpt-4-turbo-preview":      "gpt4t",
    "openai/gpt-3.5-turbo":            "gpt35",
    "google/palm-2-chat-bison":        "palm2",
    "google/gemini-pro":               "gemini",
    "google/gemini-2.5-pro-exp-03-25": "gemini25",
    "anthropic/claude-3-opus":         "claude3",
    "anthropic/claude-2":              "claude2",
    "anthropic/claude-3.7-sonnet:thinking": "claude37",
    "mistralai/mixtral-8x22b":         "mix22b",
    "mistralai/mistral-7b-instruct":   "mistral7b",
    "meta-llama/llama-3-70b-instruct": "llama3",
    "meta-llama/llama-2-70b-chat":     "llama2",
    "perplexity/pplx-70b-chat":        "pplx70b",
    "deepseek/deepseek-r1":            "deepseekr1",
}

# Initialize logger for this module
logger = logging.getLogger(__name__)

# --- Project Path Calculation ---
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data_output"
except NameError:
    logger.warning(
        "__file__ not found. Defaulting output directory to current working "
        "directory. Consider using the --output-dir argument."
    )
    PROJECT_ROOT = Path.cwd()
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data_output"


def get_git_commit_hash() -> Optional[str]:
    """Retrieves the current git commit hash of the repository.

    Checks if the repository is dirty (has uncommitted changes) and appends
    '-dirty' if necessary.

    Returns:
        The git commit hash string (potentially with -dirty suffix),
        or None if git is not found or fails.
    """
    try:
        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).strip().decode('utf-8')
        # Check if the repo is dirty
        is_dirty_process = subprocess.run(
            ['git', 'diff-index', '--quiet', 'HEAD', '--'], cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL
        )
        is_dirty = is_dirty_process.returncode != 0
        if is_dirty:
            logger.warning("Git repository has uncommitted changes.")
            return f"{commit_hash}-dirty"
        return commit_hash
    except FileNotFoundError:
        logger.warning("Git command not found. Cannot determine git commit hash.")
        return None
    except subprocess.CalledProcessError:
        logger.warning("Not a git repository or git command failed. Cannot determine commit hash.")
        return None
    except Exception as e:
        logger.warning("Could not get git commit hash: %s", e)
        return None


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for the simulation run.

    Returns:
        An argparse.Namespace object containing the parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run Hanabi game simulations with recording.",
        # Show default values in help message
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Agent configuration group
    agent_group = parser.add_argument_group('Agent Configuration')
    agent_group.add_argument("--agent0", type=str, default="llm", help="Type of agent for player 0.")
    agent_group.add_argument("--agent1", type=str, default="llm", help="Type of agent for player 1.")
    agent_group.add_argument("--model0", type=str, default="google/palm-2-chat-bison", help="LLM Model for agent 0.")
    agent_group.add_argument("--model1", type=str, default="google/palm-2-chat-bison", help="LLM Model for agent 1.")
    agent_group.add_argument(
        "--llm_mode0", type=str, default="single_turn", choices=VALID_LLM_MODES,
        help="LLM history mode for agent 0."
    )
    agent_group.add_argument(
        "--llm_mode1", type=str, default="single_turn", choices=VALID_LLM_MODES,
        help="LLM history mode for agent 1."
    )

    # Simulation parameters group
    sim_group = parser.add_argument_group('Simulation Parameters')
    sim_group.add_argument("--num_games", type=int, default=1, help="Number of games to simulate.")
    sim_group.add_argument("--seed", type=int, default="None", help="Base random seed for the run. Random if None.")
    sim_group.add_argument("--use_jit", type=int, default=0, help="Use JAX JIT compilation (1/0).")

    # Recording parameters group
    rec_group = parser.add_argument_group('Recording Parameters')
    rec_group.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Directory to save simulation run data.")
    rec_group.add_argument("--run_group", type=str, default="default_group", help="Optional group to add this run to.")
    rec_group.add_argument("--run_title", type=str, default="None", help="Optional descriptive title for the run.")
    rec_group.add_argument("--run_id", type=str, default="None", help="Specify run ID. Generated if None.")
    rec_group.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2], help="Verbosity level (0: WARNING, 1: INFO, 2: DEBUG).")
    rec_group.add_argument("--save", type=int, default=1, choices=[0, 1],
                           help="1 = write games/metadata to disk (default); 0 = skip all file writing.")


    # Hanabi environment
    env_group = parser.add_argument_group("Hanabi Environment")
    env_group.add_argument("--num_agents", type=int, default=2, choices=[2, 3, 4, 5], help="Number of Hanabi players in one game.")
    env_group.add_argument("--num_colors", type=int, default=5, help="Number of color suits in the game.")
    env_group.add_argument("--num_ranks", type=int, default=5, help="Number of ranks per color suit in the game.")
    env_group.add_argument("--hand_size", type=str, default="None", help="Number of cards per hand, if not hand size will be 5 for 2 and 3 player games, and will be 4 for 4 and 5 player games.")
    env_group.add_argument("--max_info_tokens", type=int, default=8, help="Maximum number of information tokens in the game.")
    env_group.add_argument("--max_life_tokens", type=int, default=3, help="Maximum number of lives in the game.")
    env_group.add_argument("--num_cards_of_rank", type=str, default="3,2,2,2,1", help="Number of cards for each rank per color, in order of ascending ranks.")

    args = parser.parse_args()

    return args


def setup_environment(args, seed: int) -> Tuple[HanabiGame, Any, PRNGKey]:
    """Initializes the Hanabi environment, parameters, and PRNG key.

    Args:
        seed: The random seed to initialize JAX's PRNG.

    Returns:
        A tuple containing the Hanabi environment instance, default environment
        parameters, and the master PRNG key.
    """
    # Turn into a list
    num_cards_of_rank = [int(x) for x in args.num_cards_of_rank.split(",")]
    hand_size = int(args.hand_size) if args.hand_size != "None" else None
    env_params = {
        "num_agents": args.num_agents,
        "num_colors": args.num_colors,
        "num_ranks": args.num_ranks,
        "hand_size": hand_size,
        "max_info_tokens": args.max_info_tokens,
        "max_life_tokens": args.max_life_tokens,
        "num_cards_of_ranks": np.array(num_cards_of_rank),
    }

    # Use the specific class HanabiEnv if importing from jaxmarl.environments.hanabi.hanabi
    env = make(
        "hanabi",
        num_agents=args.num_agents,
        num_colors=args.num_colors,
        num_ranks=args.num_ranks,
        hand_size=hand_size,
        max_info_tokens=args.max_info_tokens,
        max_life_tokens=args.max_life_tokens,
        num_cards_of_rank=np.array(num_cards_of_rank),
    )
    rng = jax.random.PRNGKey(seed)
    logger.info("Hanabi environment created with seed %d.", seed)
    return env, env_params, rng


def create_agents(
    args: argparse.Namespace,
    env: HanabiEnv, # Use specific type hint
    recorder: GameRecorder # Recorder is required for LLM agents
) -> Tuple[AgentList, List[str]]:
    """Creates agent instances using AgentBuilder.

    Args:
        args: Parsed command-line arguments.
        env: The Hanabi environment instance.
        recorder: The GameRecorder instance.

    Returns:
        A tuple containing:
            - A list of initialized agent instances.
            - A list of the descriptive names assigned to the agents.

    Raises:
        ValueError: If agent creation fails.
        AttributeError: If required agent arguments (e.g., llm_mode) are missing
                from `args`.
    """
    agents = []
    agent_names = []
    num_agents = len(env.agents) # Typically 2 for Hanabi
    for i in range(num_agents):
        try:
            agent_type = getattr(args, f"agent{i}")
            model_name = getattr(args, f"model{i}")
            llm_mode = getattr(args, f"llm_mode{i}")

            logger.debug(
                    "Preparing Agent %d: type=%s, model=%s, mode=%s",
                    i, agent_type, model_name, llm_mode
            )

            # AgentBuilder handles internal logging and parameter passing
            builder = AgentBuilder(
                env=env,
                player_idx=i,
                model_name=model_name,
                recorder=recorder,
                agent_name=f"{agent_type}_{llm_mode}",
                llm_mode=llm_mode,
            )
            agent = builder.build(agent_type)
            agents.append(agent)
            # Retrieve the name assigned by the agent/builder (should include player index)
            agent_names.append(getattr(agent, '_agent_name', f"{agent_type}_{i}"))
        except AttributeError as e:
             logger.error(
                 "Missing configuration argument for agent %d: %s. "
                 "Ensure args like agent%d, model%d, llm_mode%d exist.",
                 i, e, i, i, i
             )
             raise AttributeError(f"Missing config for agent {i}") from e
        except Exception as e:
            logger.error(
                "Failed to build agent %d (Type: %s, Model: %s, Mode: %s): %s",
                i, agent_type, model_name, llm_mode, e, exc_info=True
            )
            # Re-raise to halt execution if agent creation is critical
            raise ValueError(f"Could not build agent {i} of type {agent_type}") from e

    logger.info("Agents created: %s", agent_names)
    return agents, agent_names


def run_single_game(
    game_index: int,
    env: HanabiEnv,
    env_params: Dict[str, Any],
    agents: AgentList,
    agent_names: List[str],
    meta_agent_names: List[str],
    base_rng: PRNGKey,
    recorder: GameRecorder,
) -> Tuple[float,float]:
    """Runs the simulation loop for one game of Hanabi.

    Args:
        game_index: The index of this game within the simulation run.
        env: The Hanabi environment instance.
        env_params: The environment parameters.
        agents: The list of initialized agent instances.
        agent_names: The list of descriptive names for the agents.
        base_rng: The base JAX PRNG key for this game.
        use_jit: Whether to JIT-compile the environment step function.
        recorder: The GameRecorder instance.

    Returns:
        The final score achieved in the game.
    """
    game_rng = jax.random.fold_in(base_rng, game_index)
    rng, reset_rng = jax.random.split(game_rng)

    game_id = recorder.start_game(
        game_index_in_run=game_index,
        num_players=len(agents),
        agent_names=meta_agent_names,
    )

    obs_dict, env_state = env.reset(reset_rng)
    last_state = None
    action = len(env.get_legal_moves(env_state)[env.agents[0]]) - 1
    game_start_time = datetime.datetime.now(datetime.timezone.utc)

    try:
        initial_deck_list = np.array(env_state.deck)
        num_starting_hand_cards = env.hand_size * env.num_agents
        initial_hands = np.asarray(env_state.player_hands).reshape(
            num_starting_hand_cards, env.num_colors, env.num_ranks
        )
        initial_deck_list[:num_starting_hand_cards] = initial_hands
        initial_deck_list = initial_deck_list.reshape(initial_deck_list.shape[0], -1)
        initial_deck_list = np.argmax(initial_deck_list, axis=1)
        initial_deck_list = initial_deck_list.tolist()
    except Exception as e:
        logger.error("Failed to get initial deck for game %s: %s", game_id, e)
        initial_deck_list = []
    actions_taken: List[int] = []

    cumulative_reward = 0.0
    best_score = int(env_state.score)
    turn = 0
    done = False
    termination_reason = "in_progress"

    logger.info("--- Starting Game %d (%s) ---", game_index, game_id)
    logger.info("\n" + "=" * 40 + "\n")

    while not done:
        logger.info("\n%s", env.get_obs_str(
            env_state,
            old_state=last_state,
            action=action,
        ))
        # Check game ending conditions before taking action
        deck_empty = env_state.num_cards_dealt >= env.deck_size
        last_round_count = env_state.last_round_count + deck_empty
        last_round_done = last_round_count == env.num_agents + 1
        if sum(env_state.life_tokens) == 0:
            termination_reason = "lives_zero"
            done = True
        elif last_round_done:
            termination_reason = "deck_empty_finished"
            done = True
        elif int(env_state.score) == env_params["num_colors"] * env_params["num_ranks"]:
             termination_reason = "max_score"
             done = True

        if done:
            logger.info("Game %s ending turn %d. Reason: %s", game_id, turn, termination_reason)
            break

        # Identify current player
        current_player_idx = np.where(env_state.cur_player_idx == 1)[0][0]
        current_agent_id_str = env.agents[current_player_idx]

        current_obs = obs_dict[current_agent_id_str]
        legal_moves_dict = env.get_legal_moves(env_state)
        current_legal_moves = legal_moves_dict[current_agent_id_str]

        action = agents[current_player_idx].act(
            obs=current_obs,
            curr_player=current_player_idx,
            turn=turn,
            score=int(env_state.score),
            legal_moves=current_legal_moves,
            game_id=game_id
        )

        # Ensure it's a Python int for recording and logging
        actions_taken.append(int(action))

        action_str = getattr(env, 'action_encoding', {}).get(action, f"ID:{action}")
        logger.info("Player %d (%s) chose action: %s (%d)",
                    current_player_idx, agent_names[current_player_idx], action_str, action)

        # Prepare actions dict for env.step (only current player's action matters)
        actions_for_step = {
            agent_id: (action if i == current_player_idx
                       else jnp.array(0, dtype=jnp.int32)) # Dummy action 0 for others
            for i, agent_id in enumerate(env.agents)
        }

        # Step the environment
        rng, step_rng = jax.random.split(rng)
        try:
            last_state = env_state
            obs_dict, env_state, reward_dict, done_dict, info_dict = env.step(
                step_rng, env_state, actions_for_step
            )
            best_score = max(best_score, int(env_state.score))
            step_reward = float(reward_dict["__all__"])
            cumulative_reward += step_reward
            # Check __all__ done flag AFTER checking specific conditions above
            if not done: # Only update done flag if not already terminated by specific condition
                done = bool(done_dict["__all__"])
                if done and termination_reason == "in_progress":
                    termination_reason = "done_flag_raised" # Env signaled done

            turn += 1 # Increment turn only after successful step

            logger.debug(
                "Game %s Turn %d End: StepReward=%.1f, CumulReward=%.1f, Score=%d, Done=%s",
                game_id, turn - 1, step_reward, cumulative_reward, int(env_state.score), done
            )
            logger.info("\n" + "=" * 40 + "\n")

        except Exception as e:
            logger.error(
                "--- ERROR DURING ENV STEP (Game %s, Turn %d) ---",
                game_id, turn, exc_info=True
            )
            termination_reason = "error_env_step"
            done = True # End the game on error

    game_end_time = datetime.datetime.now(datetime.timezone.utc)

    # Finalize game recording
    final_score = int(env_state.score)
    if termination_reason == "in_progress": # Should not happen if loop terminates correctly
        logger.warning("Game %s loop finished but termination reason not set. Assuming 'unknown'.", game_id)
        termination_reason = "unknown"

    recorder.finalize_game(
        game_id=game_id,
        start_time=game_start_time,
        end_time=game_end_time,
        score=final_score,
        nonzero_score=best_score,
        num_actions=len(actions_taken),
        termination_reason=termination_reason,
        actions=actions_taken,
        deck=initial_deck_list,
    )

    logger.info("--- Game %d (%s) Finished. Final Score: %d ---", game_index, game_id, final_score)
    return final_score, best_score


def main():
    """Main entry point for the Hanabi simulation script."""
    args = parse_arguments()

    agent_0_name = (
        f"{args.agent0}-{args.llm_mode0}-{short_name(args.model0)}").replace("_", "-")
    agent_1_name = (
        f"{args.agent1}-{args.llm_mode1}-{short_name(args.model1)}").replace("_", "-")

    meta_agent_names = [
        f"{args.agent0}_{args.llm_mode0}_{args.model0}",
        f"{args.agent1}_{args.llm_mode1}_{args.model1}",
    ]

    if agent_0_name == agent_1_name:
        run_name = f"{agent_0_name}_selfplay"
    else:
        run_name = f"{agent_0_name}_vs_{agent_1_name}"

    start_time = datetime.datetime.now(datetime.timezone.utc)
    datetime_str= start_time.strftime('%Y-%m-%d_%H-%M-%S')

    default_run_id = f"{datetime_str}_{run_name}"

    arg_run_id = f"{datetime_str}_{args.run_id}" 
    run_id = arg_run_id if args.run_id != "None" else default_run_id

    output_dir = Path(os.path.join(args.output_dir, args.run_group)).resolve()
    git_hash = get_git_commit_hash()

    log_level_map = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}
    log_level = log_level_map.get(args.verbose, logging.INFO)
    log_file_path = output_dir / run_id / "run.log" if args.save else None
    if log_file_path:
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(log_level, log_file_path=log_file_path)

    # Prepare base RNG seed
    if args.seed == "None":
        base_seed = random.randint(0, 2**31 - 1)
        logger.info("Using randomly generated base seed: %d", base_seed)
    else:
        base_seed = args.seed
        logger.info("Using provided base seed: %d", base_seed)
    base_rng = jax.random.PRNGKey(base_seed)

    # Ensure output directory exists
    if args.save:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Output directory ensured: %s", output_dir)
        except OSError as e:
            logger.critical("Failed to create output directory %s: %s", output_dir, e)
            sys.exit(1) # Exit if output directory cannot be created

    # Initialize GameRecorder
    run_meta = RunMetadata(
        run_id=run_id,
        run_title=args.run_title,
        base_seed=base_seed,
        start_time=start_time,
        git_commit_hash=git_hash,
        config_args=vars(args),
        total_games_planned=args.num_games,
        total_games_completed=0,
        total_cost_usd=0.0,
    )
    recorder = GameRecorder(
        output_dir=str(output_dir),
        run_id=run_id,
        run_metadata=run_meta,
        save_enabled=bool(args.save),
    )

    logger.info("=" * 60)
    logger.info("Starting Hanabi Simulation Run ID: %s", run_id)
    logger.info("Run Configuration: %s", vars(args))
    logger.info("Output saving to: %s", output_dir)
    logger.info("JIT Compilation: %s", "ENABLED" if args.use_jit else "DISABLED")
    logger.info("=" * 60)

    # Variables for tracking run progress
    completed_games = 0
    total_score = 0.0
    total_nonzero_score = 0.0
    start_run_time = time.time()
    env = None 

    try:
        env, env_params, _ = setup_environment(args, seed=base_seed)

        # Create agents (once, pass recorder)
        agents, agent_names = create_agents(args, env, recorder)

        # Run the simulation games
        for i in range(args.num_games):
            game_rng = jax.random.fold_in(base_rng, i)
            try:
                score, nonzero_score = run_single_game(
                    game_index=i,
                    env=env,
                    env_params=env_params,
                    agents=agents,
                    agent_names=agent_names,
                    meta_agent_names=meta_agent_names,
                    base_rng=game_rng,
                    recorder=recorder,
                )
                total_score += score
                total_nonzero_score += nonzero_score
                completed_games += 1
            except Exception as game_error:
                # Log the error but attempt to continue the run
                logger.error("--- ERROR IN GAME %d (Run %s) ---", i, run_id, exc_info=True)
                logger.warning("Attempting to continue run with the next game...")
                # Ensure recorder game context is reset if error occurred mid-game
                if recorder.current_game_id:
                    logger.warning("Resetting recorder context for potentially unfinished game %s", recorder.current_game_id)
                    recorder.current_game_id = None # Or add a method recorder.abort_game()

    except Exception as setup_error:
         logger.critical("--- RUN FAILED DURING SETUP (Run %s) ---", run_id, exc_info=True)

    finally:
        # Finalize run recording regardless of success/failure
        end_time = datetime.datetime.utcnow()
        recorder.finalize_run(
            end_time=end_time,
            completed_games=completed_games,
        )

        # Prepare and log/print summary
        end_run_time = time.time()
        duration = end_run_time - start_run_time
        avg_score = total_score / completed_games if completed_games > 0 else 0.0
        avg_nonzero_score = total_nonzero_score / completed_games if completed_games > 0 else 0.0
        final_cost = recorder.run_metadata.total_cost_usd

        summary = (
            f"\n{'='*60}\n"
            f"Simulation Run {run_id} Finished\n"
            f"{'-'*60}\n"
            f"Completed Games: {completed_games}/{args.num_games}\n"
            f"Average Score:   {avg_score:.2f}\n"
            f"Average Nonzero Score: {avg_nonzero_score:.2f}\n"
            f"Total LLM Cost:  ${final_cost:.4f}\n"
            f"Total Duration:  {duration:.2f} seconds ({datetime.timedelta(seconds=duration)})\n"
            f"Data saved to: {str(recorder.run_dir)}\n"
            f"{'='*60}"
        )
        logger.info(summary)


def short_name(model_id: str) -> str:
    cleaned = model_id.split("/", maxsplit=1)[-1]
    cleaned = cleaned.split(":", maxsplit=1)[0]
    return SHORT_MODEL_NAMES.get(model_id, cleaned.split("/")[-1])


if __name__ == "__main__":
    main()
