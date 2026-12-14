"""Evaluate self-play and ordered cross-play with the existing rollout."""

import itertools
import time
import jax
import jax.numpy as jnp
from rl.models.agent import Agent
from rl.envs.evaluation_environment import build_evaluation_environment
from rl.game.game_seed import keys_from_game_seed_range
from rl.evaluation.game_render import _console_theme
from rl.evaluation.cross_play_rollout import (
    CrossPlayContext,
    make_joint_policy_evaluator,
)

_BATCH_FIELDS = (
    "scores",
    "percent_neither_known",
    "percent_color_known",
    "percent_rank_known",
    "percent_both_known",
    "percent_conv_slot_rank_known",
    "percent_conv_slot_color_known",
    "percent_conv_slot_both_known",
    "percent_conv_slot_neither_known",
    "action_matrix",
    "percent_convention_applies",
    "percent_convention_played",
    "percent_convention_broken",
    "cum_convention_action_taken",
)
_KNOWLEDGE_FIELDS = (
    "percent_neither_known",
    "percent_color_known",
    "percent_rank_known",
    "percent_both_known",
    "percent_conv_slot_rank_known",
    "percent_conv_slot_color_known",
    "percent_conv_slot_both_known",
    "percent_conv_slot_neither_known",
)
_CONVENTION_FIELDS = (
    "percent_convention_applies",
    "percent_convention_played",
    "percent_convention_broken",
    "cum_convention_action_taken",
)
_SP_KNOWLEDGE_ORDER = (
    "percent_neither_known",
    "percent_color_known",
    "percent_rank_known",
    "percent_both_known",
    "percent_conv_slot_neither_known",
    "percent_conv_slot_color_known",
    "percent_conv_slot_rank_known",
    "percent_conv_slot_both_known",
)
_XP_KNOWLEDGE_ORDER = (
    "percent_neither_known",
    "percent_color_known",
    "percent_rank_known",
    "percent_both_known",
    "percent_conv_slot_rank_known",
    "percent_conv_slot_color_known",
    "percent_conv_slot_both_known",
    "percent_conv_slot_neither_known",
)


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
    num_rollouts = int(config.get("EVAL_NUM_GAMES", 5000))
    if config.get("DEBUG_EVAL", False):
        # Small debug run to see progress quickly.
        num_rollouts = int(config.get("DEBUG_EVAL_NUM_ROLLOUTS", 10))
        print(f"[eval][debug] overriding num_rollouts={num_rollouts}", flush=True)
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


def _record_batch(batches, cum_reward, metrics_result):
    """Append one compiled batch to the existing metric collections.

    Args:
        batches: Output lists indexed by the existing score and metric names.
        cum_reward: Game scores returned by the current compiled batch.
        metrics_result: Original ordered metric tuple returned by the compiled batch.
    """

    # Unpack the original metric order before appending each named output.
    (
        percent_neither_known,
        percent_color_known,
        percent_rank_known,
        percent_both_known,
        percent_conv_slot_neither_known,
        percent_conv_slot_color_known,
        percent_conv_slot_rank_known,
        percent_conv_slot_both_known,
        action_matrix,
        percent_convention_applies,
        percent_convention_played,
        percent_convention_broken,
        cum_convention_action_taken,
    ) = metrics_result

    batches["scores"].append(cum_reward)
    batches["percent_neither_known"].append(percent_neither_known)
    batches["percent_color_known"].append(percent_color_known)
    batches["percent_rank_known"].append(percent_rank_known)
    batches["percent_both_known"].append(percent_both_known)
    batches["percent_conv_slot_rank_known"].append(percent_conv_slot_rank_known)
    batches["percent_conv_slot_color_known"].append(percent_conv_slot_color_known)
    batches["percent_conv_slot_both_known"].append(percent_conv_slot_both_known)
    batches["percent_conv_slot_neither_known"].append(percent_conv_slot_neither_known)
    batches["action_matrix"].append(action_matrix)
    batches["percent_convention_applies"].append(percent_convention_applies)
    batches["percent_convention_played"].append(percent_convention_played)
    batches["percent_convention_broken"].append(percent_convention_broken)
    batches["cum_convention_action_taken"].append(cum_convention_action_taken)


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
    batches = {name: [] for name in _BATCH_FIELDS}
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
        cum_reward, metrics_result = evaluate_joint_policies_batch(
            rngs_batch, joint_policies_batch
        )
        _record_batch(batches, cum_reward, metrics_result)
        time_after_batch = time.time()
        elapsed = time_after_batch - time_before_batch
        print(
            "    "
            f"{theme.muted(f'{stop:>2}/{J:<2}')} "
            f"{_format_joint_policy_batch(joint_policy_index_tuples_batch):<24} "
            f"{elapsed:>7.2f}s",
            flush=True,
        )

    return {name: jnp.concatenate(values, axis=0) for name, values in batches.items()}


def _average_metrics(outputs, sp_len, fields, axis):
    """Compute existing self-play and cross-play means in field order.

    Args:
        outputs: Concatenated score and metric arrays in joint-policy order.
        sp_len: Number of leading self-play joint policies.
        fields: Metric names in their original calculation order.
        axis: Original rollout axis over which each metric is averaged.

    Returns:
        Self-play and cross-play metric means.
    """

    # Split each metric at the self-play boundary before applying its original mean axis.
    means = {}
    for name in fields:
        value = outputs[name]
        means[name] = (value[:sp_len].mean(axis=axis), value[sp_len:].mean(axis=axis))
    return means


def _ordered_means(means, names, side):
    """Project mean pairs into the established public result order.

    Args:
        means: Self-play/cross-play mean pairs indexed by metric name.
        names: Metric names in the established public result order.
        side: Zero for self-play or one for cross-play.

    Returns:
        Metric means in the established public result order.
    """

    # Select one side of each named metric without changing its array values.
    return tuple(means[name][side] for name in names)


def _summarize_results(outputs, sp_len, config):
    """Assemble the existing evaluation result and optional raw scores.

    Args:
        outputs: Concatenated score and metric arrays in joint-policy order.
        sp_len: Number of leading self-play joint policies.
        config: Evaluation configuration used by the existing policy and environment.

    Returns:
        Evaluation result tuple with optional raw scores.
    """

    # Average scores first, then knowledge and convention metrics in their original order.
    scores = outputs["scores"]
    sp_scores_raw = scores[:sp_len]
    xp_scores_raw = scores[sp_len:]
    sp_scores = sp_scores_raw.mean(axis=-1)
    xp_scores = xp_scores_raw.mean(axis=-1)
    means = _average_metrics(outputs, sp_len, _KNOWLEDGE_FIELDS, -1)
    means.update(
        _average_metrics(outputs, sp_len, ("action_matrix", *_CONVENTION_FIELDS), 1)
    )
    result = (
        sp_scores,
        xp_scores,
        _ordered_means(means, _SP_KNOWLEDGE_ORDER, 0),
        _ordered_means(means, _XP_KNOWLEDGE_ORDER, 1),
        means["action_matrix"][0],
        means["action_matrix"][1],
        _ordered_means(means, _CONVENTION_FIELDS, 0),
        _ordered_means(means, _CONVENTION_FIELDS, 1),
        sp_scores_raw,
    )
    if config.get("EVAL_RETURN_SCORE_RAWS", False):
        result = (*result, xp_scores_raw)
    return result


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
        for focal, partner in itertools.permutations(range(num_policies), 2)
    ]


def get_cross_play_scores(
    rng, all_agents_params, conv_idx, config, joint_policy_batch_size=1, *, pairwise=False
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
        Aggregate self-play/cross-play scores, policy-behavior metrics, and any
        requested raw per-game scores.
    """

    # Build the existing environment and policy ordering before evaluating and summarizing batches.
    env, verifier, _ = build_evaluation_environment(config)
    play_action_range = jnp.arange(env.hand_size, 2 * env.hand_size)

    n = len(all_agents_params)
    sp_joint_policy_index_tuples = [(i,) * env.num_agents for i in range(n)]
    xp_joint_policy_index_tuples = cross_play_rosters(n, env.num_agents, pairwise=pairwise)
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
    context = CrossPlayContext(
        env, agent, verifier, config, conv_idx, play_action_range
    )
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
