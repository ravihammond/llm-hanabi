"""Evaluate self-play and ordered cross-play with the existing rollout."""

import itertools
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.envs.evaluation_environment import build_evaluation_environment
from rl.evaluation.cross_play_rollout import (
    CrossPlayContext,
    make_joint_policy_evaluator,
)
from rl.evaluation.game_render import _console_theme
from rl.game.game_seed import keys_from_game_seed_range
from rl.metrics.episodes import MEAN_SCORE, policy_scores
from rl.metrics.selection import (
    CROSS_PLAY,
    EVALUATION,
    PARTNER_METRICS,
    evaluation_game_count,
    policy_evaluation_names,
    validate_evaluation,
    validate_names,
)
from rl.models.agent import Agent


class PolicyScores(NamedTuple):
    """Checkpoint-folder results in roster order with optional raw samples."""

    self_play: jax.Array
    cross_play: jax.Array
    conventions: dict
    self_play_raw: jax.Array | None
    cross_play_raw: jax.Array | None


def _rollout_keys(rng, joint_policy_index_tuples, config):
    """Build the original explicit-seed or split-key evaluation batch.

    Args:
        rng: Game Seed or runtime key at this boundary of the original rollout.
        joint_policy_index_tuples: Ordered model-index tuples, with self-play before cross-play.
        config: Evaluation configuration used by the existing policy and environment.

    Returns:
        Rollout keys, rollout count, and optional explicit seed coordinates.
    """

    # Choose the rollout count before constructing keys with the existing seed and split rules.
    num_rollouts = int(evaluation_game_count(config))
    use_explicit_game_seed = "EVAL_GAME_SEED" in config or "EVAL_GAME_INDEX" in config
    seed_coordinates = None
    if use_explicit_game_seed:
        game_seed = int(config.get("EVAL_GAME_SEED", 0))
        game_index = int(config.get("EVAL_GAME_INDEX", 0))
        concrete_game_seed = game_seed + game_index
        seed_coordinates = (concrete_game_seed, game_seed, game_index)
        game_seed_keys = keys_from_game_seed_range(concrete_game_seed, num_rollouts)
        rngs = jnp.broadcast_to(
            game_seed_keys[None, :],
            (len(joint_policy_index_tuples), num_rollouts),
        )
    else:
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, len(joint_policy_index_tuples) * num_rollouts)
        rngs = rngs.reshape((len(joint_policy_index_tuples), num_rollouts, 2))

    return rngs, num_rollouts, seed_coordinates


def _print_evaluation_setup(
    n,
    sp_joint_policy_index_tuples,
    xp_joint_policy_index_tuples,
    joint_policy_index_tuples,
    num_rollouts,
    seed_coordinates,
    config,
    conv_idx,
):
    """Print the established model, policy, convention, and seed summary.

    Args:
        n: Number of checkpoint models being evaluated.
        sp_joint_policy_index_tuples: Self-play model tuples in model order.
        xp_joint_policy_index_tuples: Ordered distinct-model cross-play tuples.
        joint_policy_index_tuples: Ordered model-index tuples, with self-play before cross-play.
        num_rollouts: Number of games evaluated for each joint policy.
        seed_coordinates: Concrete Game Seed, base Game Seed, and Game Index, or None.
        config: Evaluation configuration used by the existing policy and environment.
        conv_idx: Legacy convention index, or -1 for aggregate scoring.

    Returns:
        Terminal theme used to print the evaluation setup.
    """

    # Report joint-policy counts before showing the selected convention and explicit seed range.
    theme = _console_theme()
    print(theme.style("[eval] Joint policies", "bold", "cyan"), flush=True)
    print(
        f"  {theme.muted('Models:')} {n} | "
        f"{theme.muted('policies:')} {len(joint_policy_index_tuples)} "
        f"(SP {len(sp_joint_policy_index_tuples)}, XP {len(xp_joint_policy_index_tuples)}) "
        f"| {theme.muted('games/policy:')} {num_rollouts}",
        flush=True,
    )
    print(
        f"  {theme.muted('Verifier:')} {config.get('VERIFIER_TYPE')} | "
        f"{theme.muted('conv_idx:')} {_format_conv_idx(conv_idx)}",
        flush=True,
    )
    if seed_coordinates is not None:
        concrete_game_seed, game_seed, game_index = seed_coordinates
        last_game_seed = concrete_game_seed + max(num_rollouts - 1, 0)
        print(
            f"  {theme.muted('Game seeds:')} {concrete_game_seed}..{last_game_seed} "
            f"(base {game_seed}, index {game_index})",
            flush=True,
        )

    return theme


def _run_policy_batches(
    rngs,
    all_agents_params,
    joint_policy_index_tuples,
    joint_policy_batch_size,
    evaluate_joint_policies_batch,
    theme,
):
    """Evaluate ordered joint policies in the requested batch size.

    Args:
        rngs: Game keys indexed by joint policy and rollout.
        all_agents_params: Checkpoint parameter pytrees in model order.
        joint_policy_index_tuples: Ordered model-index tuples, with self-play before cross-play.
        joint_policy_batch_size: Number of joint policies in one compiled batch.
        evaluate_joint_policies_batch: Existing JIT-compiled batch evaluator.
        theme: Console styles for the existing progress output.

    Returns:
        Concatenated result arrays keyed by evaluation metric.
    """

    # Stack each policy batch, record its outputs, and report progress before concatenation.
    J = rngs.shape[0]
    batches = []
    print(f"  {theme.muted('Progress:')}", flush=True)
    for start in range(0, J, joint_policy_batch_size):
        time_before_batch = time.time()
        stop = min(start + joint_policy_batch_size, J)
        rngs_batch = rngs[start:stop]
        joint_policy_index_tuples_batch = joint_policy_index_tuples[start:stop]
        joint_policies_list_batch = [
            [all_agents_params[i] for i in index_tuple]
            for index_tuple in joint_policy_index_tuples_batch
        ]
        joint_policies_batch = jax.tree.map(
            lambda *xs: jnp.stack(xs), *joint_policies_list_batch
        )
        batches.append(evaluate_joint_policies_batch(rngs_batch, joint_policies_batch))
        time_after_batch = time.time()
        elapsed = time_after_batch - time_before_batch
        print(
            "    "
            f"{theme.muted(f'{stop:>2}/{J:<2}')} "
            f"{_format_joint_policy_batch(joint_policy_index_tuples_batch):<24} "
            f"{elapsed:>7.2f}s",
            flush=True,
        )

    # Every batch has the same selected fields, even for a shorter final group.
    return jax.tree.map(lambda *parts: jnp.concatenate(parts), *batches)


def _summarize_results(outputs, sp_len, config):
    """Collect offline policy scores and any historical convention evidence.

    Args:
        outputs: Completed games grouped by roster.
        sp_len: Number of leading self-play rosters.
        config: Settings for the checkpoint-folder report.

    Returns:
        Named samples for standard errors and means in the original roster order.
    """
    # Keep raw samples only for callers that calculate standard errors.
    raw = config.get("EVAL_RETURN_SCORE_RAWS", False)
    scores = outputs["score"]
    means = scores.mean(axis=1)
    conventions = {
        name: value[:sp_len].mean(axis=1)
        for name, value in outputs.items()
        if name != "score"
    }
    return PolicyScores(
        means[:sp_len],
        means[sp_len:],
        conventions,
        scores[:sp_len] if raw else None,
        scores[sp_len:] if raw else None,
    )


def cross_play_rosters(num_policies: int, players: int, *, pairwise: bool = False):
    """Assign policies to roster slots before the environment shuffles seats.

    Args:
        num_policies: Number of independent policies available for evaluation.
        players: Number of players in a game.
        pairwise: Use one focal policy and one shared partner policy.

    Returns:
        Mixed rosters in score order, excluding the self-play diagonal.
    """
    if not pairwise:
        return list(itertools.permutations(range(num_policies), players))

    # Match the row-major off-diagonal order used by the training score matrix.
    return [
        (focal,) + (partner,) * (players - 1)
        for focal in range(num_policies)
        for partner in range(num_policies)
        if focal != partner
    ]


def _deployment_context(config, names):
    """Match the actor architecture and game layout of the saved experiment.

    Args:
        config: Resolved settings for a policy assessment.
        names: Frozen choices for the first group of rosters.

    Returns:
        Environment and actor sharing the standard deployment rollout.
    """
    # The specialised recurrent preset stores only the player count and uses
    # a different actor. All policies still play the same raw physical game.
    if "num_test_envs" in config:
        from rl.models.recurrent import ActorCriticRNN

        config = dict(
            config, ENV_NAME="hanabi", ENV_KWARGS={"num_agents": config["num_players"]}
        )
        policy = ActorCriticRNN.from_config(config["network"])
    else:
        policy = None
    env, verifier, _ = build_evaluation_environment(config, log_episodes=False)
    if policy is None:
        policy = Agent(config, env)
    return CrossPlayContext(env, policy, verifier, config, -1, names)


def make_policy_evaluator(config, num_policies):
    """Build a reusable evaluator for the current deployment policies.

    Args:
        config: Resolved policy settings and evaluation requests.
        num_policies: Number of independently trained policies.

    Returns:
        A callable accepting the current parameter trees in policy order.
    """
    # Capture one fixed set of deals and reuse the compiled game across periods.
    requests = config["METRICS"].get("eval", ())
    validate_names({"eval": requests}, train=set(), evaluation=EVALUATION, system=set())
    names = policy_evaluation_names(config, num_policies)
    if not names:
        return lambda parameters: {}
    first, count = validate_evaluation(config)
    keys = keys_from_game_seed_range(first, count)
    own = names - PARTNER_METRICS
    if "cross_play_matrix" in names:
        own = own | {"self_play_score"}
    context = _deployment_context(config, own or names)
    players = context.env.num_agents
    self_play = [(i,) * players for i in range(num_policies)] if own else []
    pairs = []
    if names & CROSS_PLAY:
        pairs = cross_play_rosters(num_policies, players, pairwise=True)
    partners = []
    if "held_out_score" in names:
        from rl.models.checkpoint_storage import load_policy_parameters

        partners = [load_policy_parameters(path) for path in config["EVAL_PARTNERS"]]
    # Score all mixed rosters with the same executable, including fixed partners.
    play = make_joint_policy_evaluator(context)
    mixed = play
    if (pairs or partners) and own - (MEAN_SCORE - {"score_std"}):
        mixed = make_joint_policy_evaluator(
            context._replace(measurements=names & PARTNER_METRICS)
        )

    def evaluate(parameters):
        """Score the supplied checkpoints on identical deals.

        Args:
            parameters: Current policy parameter trees.

        Returns:
            Selected measurements shared across policies.
        """
        # Reuse each policy's parameters by reference across partner assignments.
        scores = [play(keys, [parameters[i] for i in roster]) for roster in self_play]
        scores.extend(mixed(keys, [parameters[i] for i in roster]) for roster in pairs)
        for policy in parameters:
            for partner in partners:
                scores.append(mixed(keys, [policy] + [partner] * (players - 1)))
        return policy_scores(names, jax.device_get(scores), len(self_play), pairs)

    return evaluate


def get_cross_play_scores(
    rng,
    all_agents_params,
    conv_idx,
    config,
    joint_policy_batch_size=1,
    *,
    pairwise=False,
):
    """Evaluate policy parameters in self-play and ordered cross-play.

    Plain and HSM checkpoints run against raw Hanabi authority. Legacy
    convention configurations retain their verifier metrics and optional action
    masking.

    Args:
        rng: Base JAX PRNG key when explicit Game Seeds are not configured.
        all_agents_params: Policy parameter pytrees indexed by model.
        conv_idx: Legacy convention index, or -1 for aggregate raw scoring.
        config: Evaluation and policy configuration.
        joint_policy_batch_size: Number of joint policies per compiled batch.
        pairwise: Fill all partner seats with copies of the same policy.

    Returns:
        Aggregate self-play and cross-play scores, legacy evidence, and any
        requested raw per-game scores.
    """

    # Build the existing environment and policy ordering before evaluating and summarizing batches.
    env, verifier, _ = build_evaluation_environment(config, log_episodes=False)

    n = len(all_agents_params)
    sp_joint_policy_index_tuples = [(i,) * env.num_agents for i in range(n)]
    xp_joint_policy_index_tuples = cross_play_rosters(
        n, env.num_agents, pairwise=pairwise
    )
    joint_policy_index_tuples = (
        sp_joint_policy_index_tuples + xp_joint_policy_index_tuples
    )

    rngs, num_rollouts, seed_coordinates = _rollout_keys(
        rng, joint_policy_index_tuples, config
    )
    theme = _print_evaluation_setup(
        n,
        sp_joint_policy_index_tuples,
        xp_joint_policy_index_tuples,
        joint_policy_index_tuples,
        num_rollouts,
        seed_coordinates,
        config,
        conv_idx,
    )
    agent = Agent(config, env)
    context = CrossPlayContext(env, agent, verifier, config, conv_idx)
    evaluate_joint_policies_batch = make_joint_policy_evaluator(context)
    outputs = _run_policy_batches(
        rngs,
        all_agents_params,
        joint_policy_index_tuples,
        joint_policy_batch_size,
        evaluate_joint_policies_batch,
        theme,
    )
    return _summarize_results(outputs, len(sp_joint_policy_index_tuples), config)


def _format_conv_idx(conv_idx: int) -> str:
    """Format the existing aggregate or individual convention label.

    Args:
        conv_idx: Legacy convention index, or -1 for aggregate scoring.

    Returns:
        Aggregate or individual convention label.
    """

    # Use the aggregate label only for a negative convention index.
    return "all" if int(conv_idx) < 0 else str(conv_idx)


def _format_joint_policy_batch(policy_tuples: list[tuple[int, ...]]) -> str:
    """Describe one self-play, cross-play, or multi-policy batch.

    Args:
        policy_tuples: Model-index tuples evaluated in the current batch.

    Returns:
        Label describing the self-play, cross-play, or multi-policy batch.
    """

    # Report batch size first, otherwise distinguish identical-model and ordered mixed-model play.
    if len(policy_tuples) != 1:
        return f"batch x{len(policy_tuples)}"
    policy_tuple = policy_tuples[0]
    if len(set(policy_tuple)) == 1:
        return f"SP model {policy_tuple[0]}"
    return "XP " + " -> ".join(f"model {index}" for index in policy_tuple)
