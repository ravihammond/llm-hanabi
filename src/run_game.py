# import jax
# from jax import numpy as jnp
# from jaxmarl import make
# import random
# import pprint
# import numpy as np
# import argparse
# from pprint import pprint
#
# from agents import AgentBuilder
#
#
# def main(args):
#     run_game(args)
#
#
# def run_game(args):
#     pprint(vars(args))
#
#     args = fix_args(args)
#
#     print("Starting Hanabi. Remember, actions encoding is:")
#     env = make("hanabi")
#     pprint(env.action_encoding)
#
#     if args.seed is not None:
#         seed = args.seed
#     else:
#         seed = random.randint(0, 10000)
#     print(f"{'-'*10}\nStarting new game with random seed: {seed}\n")
#
#     agents = get_agents(args, env)
#
#     use_jit = args.use_jit if args.use_jit is not None else True
#     with jax.disable_jit(not use_jit):
#
#         rng = jax.random.PRNGKey(seed)
#         rng, _rng = jax.random.split(rng)
#
#         obs, env_state = env.reset(_rng)
#         legal_moves = env.get_legal_moves(env_state)
#
#         @jax.jit
#         def _step_env(rng, env_state, actions):
#             rng, _rng = jax.random.split(rng)
#             new_obs, new_env_state, reward, dones, infos = env.step(
#                 _rng, env_state, actions
#             )
#             new_legal_moves = env.get_legal_moves(new_env_state)
#             return rng, new_env_state, new_obs, reward, dones, new_legal_moves
#
#         done = False
#         cum_rew = 0
#         t = 0
#
#         print("\n" + "=" * 40 + "\n")
#
#         while int(np.sum(env_state.life_tokens)) > 0 and not done:
#             env.render(env_state)
#
#             curr_player = np.where(env_state.cur_player_idx == 1)[0][0]
#
#             actions = [
#                 agents[i].act(
#                     obs[f"agent_{i}"], 
#                     curr_player, 
#                     env_state.turn, 
#                     env_state.score, 
#                     legal_moves[f"agent_{i}"]
#                 )
#                 for i in range(len(env.agents))
#             ]
#
#             action = actions[curr_player]
#             print(f"\nAction played: {env.action_encoding[action]}")
#
#             env_actions = {
#                 agent: jnp.array(actions[i]) for i, agent in enumerate(env.agents)
#             }
#
#             rng, env_state, obs, reward, dones, legal_moves = _step_env(
#                 rng, env_state, env_actions
#             )
#
#             done = dones["__all__"]
#             cum_rew += reward["__all__"]
#             t += 1
#
#             print("\n" + "=" * 40 + "\n")
#
#         print("Game Ended. Score:", cum_rew)
#
#
# def fix_args(args):
#     if args.agent != "None":
#         args.agent0 = args.agent
#         args.agent1 = args.agent
#     if args.model != "None":
#         args.model0 = args.model
#         args.model1 = args.model
#     return args
#
#
# def get_agents(args, env):
#     agents = []
#     for player_idx in [0, 1]:
#         agent_type = getattr(args, f"agent{player_idx}")
#         model_name = getattr(args, f"model{player_idx}")
#         agents.append(AgentBuilder(
#             env, player_idx, model_name, args.verbose, args.self_verif
#         ).build(agent_type))
#
#     return agents
#
#
# def parse_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--agent", type=str, default="None")
#     parser.add_argument("--agent0", type=str, default="llm_simple")
#     parser.add_argument("--agent1", type=str, default="llm_simple")
#     parser.add_argument("--model", type=str, default="None")
#     parser.add_argument("--model0", type=str, default="google/palm-2-chat-bison")
#     parser.add_argument("--model1", type=str, default="google/palm-2-chat-bison")
#     parser.add_argument("--self_verif", type=str, default=0)
#     parser.add_argument("--verbose", type=int, default=1)
#     parser.add_argument("--seed", type=int, default=None)
#     parser.add_argument("--use_jit", type=bool, default=True)
#     args = parser.parse_args()
#     return args
#
#
# if __name__ == "__main__":
#     args = parse_args()
#     main(args)

# -*- coding: utf-8 -*-
"""Runs a Hanabi game simulation using jaxmarl with configurable agents and data recording."""

import argparse
import logging
import random
import datetime
import time
import subprocess # For git hash
import uuid # For run_id
from typing import Any, Dict, List, Tuple, Optional
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl import make
from jaxmarl.environments.hanabi.hanabi import HanabiGame, EnvState, Observation
from jaxmarl.environments.hanabi.hanabi import EnvParams

# Agent imports (ensure these are compatible)
from agents import AgentBuilder # Keep your agent import
# from agents import BaseAgent # If you have a protocol

# --- Persistence Imports ---
from persistence import GameRecorder, RunMetadata, LLMLogEntry, LLMMetadata

# Type Aliases
PRNGKey = jax.random.PRNGKey
Action = jnp.ndarray
Reward = Dict[str, jnp.ndarray]
Done = Dict[str, jnp.ndarray]
Info = Dict[str, Any]
LegalMoves = Dict[str, jnp.ndarray]
AgentObs = Dict[str, Observation]
AgentList = List[Any] # Replace Any with your BaseAgent if available

# --- Configure Logging ---
# Moved configuration to main() for better control based on args
# logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__) # Use module-level logger


def get_git_commit_hash() -> Optional[str]:
    """Tries to get the current git commit hash."""
    try:
        # Ensure this runs where .git directory is accessible
        commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).strip().decode('utf-8')
        # Check if the repo is dirty (has uncommitted changes)
        is_dirty = subprocess.call(['git', 'diff-index', '--quiet', 'HEAD', '--']) != 0
        if is_dirty:
            logger.warning("Git repository has uncommitted changes. Recorded hash might not reflect exact code state.")
            return f"{commit_hash}-dirty"
        return commit_hash
    except Exception as e:
        logger.warning("Could not get git commit hash: %s", e)
        return None


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Hanabi game simulations with recording.")

    # Agent configuration
    parser.add_argument("--agent0", type=str, default="llm_simple", help="Type of agent for player 0.")
    parser.add_argument("--agent1", type=str, default="llm_simple", help="Type of agent for player 1.")
    parser.add_argument("--model0", type=str, default="google/palm-2-chat-bison", help="Model name/identifier for agent 0.")
    parser.add_argument("--model1", type=str, default="google/palm-2-chat-bison", help="Model name/identifier for agent 1.")
    parser.add_argument("--agent", type=str, default=None, help="Override type for both agents.")
    parser.add_argument("--model", type=str, default=None, help="Override model for both agents.")

    # Simulation parameters
    parser.add_argument("--num_games", type=int, default=1, help="Number of games to simulate in this run.")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed for the run. If None, random.")
    parser.add_argument("--use_jit", type=lambda x: (str(x).lower() == 'true'), default=True, help="Use JAX JIT compilation. (True/False)")

    # Recording parameters
    parser.add_argument("--output_dir", type=str, default="./data_output", help="Directory to save simulation run data.")
    parser.add_argument("--run_title", type=str, default=None, help="Optional descriptive title for the run.")
    parser.add_argument("--run_id", type=str, default=None, help="Specify a run ID. If None, one is generated.")

    # Agent/Output behavior
    parser.add_argument("--self_verif", type=int, default=0, help="Level of self-verification (agent-specific).")
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2], help="Verbosity level (0: WARNING, 1: INFO, 2: DEBUG).")

    args = parser.parse_args()

    # Apply global overrides
    if args.agent is not None:
        if args.agent0 == parser.get_default("agent0"): args.agent0 = args.agent
        if args.agent1 == parser.get_default("agent1"): args.agent1 = args.agent
    if args.model is not None:
        if args.model0 == parser.get_default("model0"): args.model0 = args.model
        if args.model1 == parser.get_default("model1"): args.model1 = args.model

    return args


def setup_environment(seed: int) -> Tuple[HanabiGame, EnvParams, PRNGKey]:
    """Initializes the Hanabi environment and PRNG key for a specific seed."""
    env: HanabiGame = make("hanabi")
    env_params = env.default_params
    rng = jax.random.PRNGKey(seed)
    logger.info("Hanabi environment created with seed %d.", seed)
    logger.info("Action Encoding:\n%s", env.action_encoding)
    return env, env_params, rng


def create_agents(
    args: argparse.Namespace,
    env: HanabiGame,
    # --- Add recorder ---
    recorder: Optional[GameRecorder] = None # Agents might need the recorder for LLM logging
) -> AgentList:
    """Creates agent instances."""
    agents = []
    num_agents = len(env.agents)
    for i in range(num_agents):
        agent_type = getattr(args, f"agent{i}")
        model_name = getattr(args, f"model{i}")
        agent_name = f"{agent_type}_{i}" # Basic descriptive name

        logger.info("Creating Agent %d (%s): type=%s, model=%s", i, agent_name, agent_type, model_name)
        try:
            # --- Pass recorder to AgentBuilder/Agent ---
            # Modify AgentBuilder and agent classes to accept and use the recorder
            # This example assumes AgentBuilder takes 'recorder' and passes it down.
            builder = AgentBuilder(
                env=env,
                player_idx=i,
                model_name=model_name,
                verbose=args.verbose > 1,
                self_verif_level=args.self_verif,
                # ---- Pass recorder and agent_name ----
                agent_name=agent_name, # Give the agent its own name
                recorder=recorder      # Pass the recorder instance
            )
            agent = builder.build(agent_type)
            agents.append(agent)
        except Exception as e:
            logger.error("Failed to create agent %d (%s): %s", i, agent_name, e, exc_info=True)
            raise ValueError(f"Could not build agent {i} of type {agent_type}") from e
    return agents


def run_single_game(
    game_index: int,
    env: HanabiGame,
    env_params: EnvParams,
    agents: AgentList,
    base_rng: PRNGKey,
    use_jit: bool,
    verbose: int,
    recorder: GameRecorder, # Recorder is now mandatory per game
) -> float:
    """Runs a single Hanabi game simulation loop."""

    game_rng = jax.random.fold_in(base_rng, game_index) # Ensure different RNG for each game
    rng, reset_rng = jax.random.split(game_rng)

    # --- Agent Names for Recording ---
    # Extract names assuming agents have an attribute or were named during creation
    # This is a placeholder - adjust based on how you store agent names/types
    agent_names = [getattr(agent, 'name', f'agent_{i}') for i, agent in enumerate(agents)]

    # --- Start Recording Game ---
    game_id = recorder.start_game(
        game_index_in_run=game_index,
        num_players=len(agents),
        agent_names=agent_names
    )

    # --- Reset Environment ---
    obs, env_state = env.reset(reset_rng, env_params)
    legal_moves = env.get_legal_moves(env_state)
    initial_deck_list = env_state.deck.tolist() # Store initial deck for replay
    actions_taken: List[int] = [] # Store actions for replay

    # Define the step function (can be outside the loop if env/params don't change)
    @jax.jit
    def _step_env_jit(step_rng, current_env_state, agent_actions):
        new_obs, new_env_state, reward, dones, infos = env.step(
            step_rng, current_env_state, agent_actions, env_params
        )
        new_legal_moves = env.get_legal_moves(new_env_state)
        return new_env_state, new_obs, reward, dones, infos, new_legal_moves

    def _step_env_no_jit(step_rng, current_env_state, agent_actions):
        new_obs, new_env_state, reward, dones, infos = env.step(
            step_rng, current_env_state, agent_actions, env_params
        )
        new_legal_moves = env.get_legal_moves(new_env_state)
        return new_env_state, new_obs, reward, dones, infos, new_legal_moves

    step_fn = _step_env_jit if use_jit else _step_env_no_jit

    cumulative_reward = 0.0
    step_count = 0
    done = False
    termination_reason = "unknown"

    if verbose >= 1:
        print(f"\n--- Starting Game {game_index} ({game_id}) ---")

    while not done:
        if int(jnp.sum(env_state.life_tokens)) <= 0:
            termination_reason = "lives_zero"
            if verbose >= 1: logger.info("Game %s ended: Ran out of life tokens.", game_id)
            break

        if verbose >= 1:
            print("\n" + "-" * 10 + f" Turn {env_state.turn} " + "-" * 10)
            env.render(env_state) # Use env's built-in render

        current_player_idx = int(jnp.where(env_state.cur_player_idx == 1, size=1)[0][0])
        current_agent_id = env.agents[current_player_idx] # e.g., "agent_0"

        agent_actions: Dict[str, Action] = {}
        selected_action: Optional[Action] = None

        # --- Action Selection & LLM Logging ---
        # LLM logging happens INSIDE the agent's act method if it uses the recorder
        for i, agent_id in enumerate(env.agents):
            agent_obs = obs[agent_id]
            agent_legal_moves = legal_moves[agent_id]

            if i == current_player_idx:
                 # Agent's `act` method should use the recorder instance passed during init
                 # to log LLM calls/responses via recorder.record_llm_interaction()
                 action = agents[i].act(
                    obs=agent_obs,
                    current_player_idx=current_player_idx, # Pass index if needed by agent
                    turn_count=env_state.turn,
                    score=env_state.score,
                    legal_moves=agent_legal_moves,
                    # --- Pass game context if agent needs it ---
                    game_id=game_id
                 )
                 action = jnp.array(action, dtype=jnp.int32)
                 agent_actions[agent_id] = action
                 selected_action = action

                 action_int = int(selected_action.item())
                 actions_taken.append(action_int) # Record action for replay

                 if verbose >= 1:
                    action_str = env.action_encoding.get(action_int, f"Unknown:{action_int}")
                    logger.info("Player %d (%s) chose action: %s (%d)", i, agent_names[i], action_str, action_int)
            else:
                # Dummy action for non-acting agents if required by step function
                agent_actions[agent_id] = jnp.array(0, dtype=jnp.int32)

        if selected_action is None:
           logger.error("Game %s Turn %d: No action selected by player %d.", game_id, env_state.turn, current_player_idx)
           termination_reason = "error_no_action"
           break

        # --- Environment Step ---
        rng, step_rng = jax.random.split(rng)
        try:
            (
                env_state,
                obs,
                reward,
                dones,
                infos,
                legal_moves,
            ) = step_fn(step_rng, env_state, agent_actions)

        except Exception as e:
            logger.error("Game %s Turn %d: Error during environment step: %s", game_id, env_state.turn, e, exc_info=True)
            termination_reason = "error_env_step"
            break

        step_reward = float(reward["__all__"])
        cumulative_reward += step_reward
        done = bool(dones["__all__"])
        step_count += 1

        if verbose >= 2:
            logger.debug("Game %s Step %d: Reward=%.2f, Cumul=%.2f, Done=%s",
                         game_id, step_count, step_reward, cumulative_reward, done)
            # logger.debug("Infos: %s", infos) # JaxMARL infos often empty

        if done:
             if termination_reason == "unknown": # Figure out why it ended
                 if int(jnp.sum(env_state.life_tokens)) <= 0:
                     termination_reason = "lives_zero"
                 elif env_state.cur_card_idx >= env_params.deck_size: # Check if deck ran out
                     termination_reason = "deck_empty"
                 elif int(env_state.score) == env_params.num_colors * env_params.num_ranks: # Check max score
                     termination_reason = "max_score"
                 else:
                      termination_reason = "done_flag_raised" # Default if done flag is true
             if verbose >=1 :
                 logger.info("Game %s ended. Reason: %s", game_id, termination_reason)


    # --- Finalize Game Recording ---
    final_score = int(env_state.score) # Get final score from state
    recorder.finalize_game(
        game_id=game_id,
        game_index_in_run=game_index,
        score=final_score,
        num_actions=len(actions_taken),
        termination_reason=termination_reason,
        actions=actions_taken,
        deck=initial_deck_list,
    )

    if verbose >= 1:
        print(f"--- Game {game_index} ({game_id}) Finished. Score: {final_score} ---")

    return final_score # Return final score


def main():
    """Main execution function."""
    args = parse_arguments()

    # --- Setup Logging ---
    log_level = logging.WARNING
    if args.verbose == 1:
        log_level = logging.INFO
    elif args.verbose >= 2:
        log_level = logging.DEBUG
    logging.basicConfig(level=log_level, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')

    # --- Run Setup ---
    start_time = datetime.datetime.utcnow()
    run_id = args.run_id or f"run_{start_time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    output_dir = Path(args.output_dir)
    git_hash = get_git_commit_hash()

    # --- Base Seed ---
    if args.seed is None:
        base_seed = random.randint(0, 2**31 - 1)
        logger.info("Using randomly generated base seed: %d", base_seed)
    else:
        base_seed = args.seed
        logger.info("Using provided base seed: %d", base_seed)
    base_rng = jax.random.PRNGKey(base_seed)

    # --- Initialize Recorder ---
    run_meta = RunMetadata(
        run_id=run_id,
        run_title=args.run_title,
        start_time=start_time,
        git_commit_hash=git_hash,
        config_args=vars(args), # Store command line args
        total_games_planned=args.num_games,
        # env details could be added here later if needed
    )
    recorder = GameRecorder(
        output_dir=str(output_dir), # Recorder expects string path
        run_id=run_id,
        run_metadata=run_meta,
    )

    logger.info("Starting Hanabi Simulation Run: %s", run_id)
    logger.info("Configuration: %s", vars(args))
    logger.info("Output directory: %s", recorder.run_dir)
    logger.info("JIT compilation: %s", "ENABLED" if args.use_jit else "DISABLED")

    completed_games = 0
    total_score = 0
    start_run_time = time.time()

    try:
        # --- Setup Environment (once) ---
        # Use a fixed seed for env init, game seeds derived later
        env, env_params, _ = setup_environment(seed=base_seed)

        # --- Create Agents (once, pass recorder) ---
        agents = create_agents(args, env, recorder) # Pass recorder here

        # --- Run Multiple Games ---
        with jax.disable_jit(not args.use_jit):
            for i in range(args.num_games):
                game_rng = jax.random.fold_in(base_rng, i) # Unique RNG per game
                try:
                    score = run_single_game(
                        game_index=i,
                        env=env,
                        env_params=env_params,
                        agents=agents,
                        base_rng=game_rng, # Pass game-specific RNG
                        use_jit=args.use_jit,
                        verbose=args.verbose,
                        recorder=recorder, # Pass recorder to game runner
                    )
                    total_score += score
                    completed_games += 1
                except Exception as game_error:
                     logger.error("Error running game %d: %s", i, game_error, exc_info=True)
                     # Optionally decide whether to stop the run or continue
                     # break # Uncomment to stop run on first game error

    except Exception as setup_error:
         logger.critical("Failed during setup or agent creation: %s", setup_error, exc_info=True)
         # Recorder might not be fully initialized, but finalize_run handles None costs etc.

    finally:
        # --- Finalize Run Recording ---
        end_time = datetime.datetime.utcnow()
        # Aggregate costs if tracked by agents/recorder
        total_cost = getattr(recorder.run_metadata, 'total_cost_usd', None)
        recorder.finalize_run(
            end_time=end_time,
            completed_games=completed_games,
            total_cost=total_cost # Pass aggregated cost if available
        )

        # --- Print Summary ---
        end_run_time = time.time()
        duration = end_run_time - start_run_time
        avg_score = total_score / completed_games if completed_games > 0 else 0
        logger.info("\n" + "=" * 40)
        logger.info("Simulation Run %s Finished", run_id)
        logger.info("Completed %d out of %d planned games.", completed_games, args.num_games)
        logger.info("Total Duration: %.2f seconds", duration)
        if completed_games > 0:
            logger.info("Average Score: %.2f", avg_score)
        if total_cost is not None:
            logger.info("Estimated Total LLM Cost: $%.4f", total_cost)
        logger.info("Run data saved in: %s", recorder.run_dir)
        logger.info("=" * 40)

        print(f"\n=== Run {run_id} Summary ===")
        print(f"Completed Games: {completed_games}/{args.num_games}")
        print(f"Average Score: {avg_score:.2f}")
        if total_cost is not None: print(f"Total Cost: ${total_cost:.4f}")
        print(f"Duration: {duration:.2f}s")
        print(f"Data saved to: {recorder.run_dir}")


if __name__ == "__main__":
    main()
