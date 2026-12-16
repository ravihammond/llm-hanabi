"""Use fixed deals to check measurements from real deployment policies."""

import jax
import pytest

from rl.training.training_setup import (
    build_learning_rate_schedule,
    build_training_context,
    initialize_actor,
)
from tests.src.rl.training.test_training_modes import tiny_config

pytestmark = pytest.mark.jax


@pytest.fixture
def policies(tmp_path):
    """Create two independent actors with a common evaluation workload.

    Args:
        tmp_path: Temporary training directory.

    Returns:
        Experiment and policy parameters in model order.
    """
    # Independent initializations exercise both off-diagonal roster directions.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(EVAL_GAME_SEED=10000, EVAL_NUM_GAMES=32)
    context = build_training_context(config, "eval")
    schedule = build_learning_rate_schedule(config)
    actors = [
        initialize_actor(config, context.env, jax.random.PRNGKey(seed), None, schedule)[
            0
        ].params
        for seed in (1, 2)
    ]
    return config, actors


def test_self_play_only_uses_current_parameters_on_the_same_deals(policies):
    """An evaluator reuses its deals across consecutive checkpoints.

    Args:
        policies: Two network initializations and a fixed set of public games.
    """
    from rl.evaluation.cross_play import make_policy_evaluator

    # Without an override, deployment must still use the original greedy policy.
    config, actors = policies
    del config["GREEDY_EVAL"]
    config["METRICS"] = {"eval": ["self_play_score"]}
    evaluate = make_policy_evaluator(config, 1)
    assert evaluate(actors[:1]) == {"self_play_score": 0.40625}
    assert evaluate(actors[1:]) == {"self_play_score": 0.0625}


def test_deployment_modes_choose_one_legal_action_per_game(policies):
    """Keep the batch dimension when the deployment policy samples its moves.

    Args:
        policies: Deployment weights matching the two-player environment.
    """
    import jax.numpy as jnp

    from rl.envs.evaluation_environment import build_evaluation_environment
    from rl.game.game_seed import keys_from_game_seed_range
    from rl.models.agent import Agent

    # Use two fresh games so dropping the batch axis cannot go unnoticed.
    config, actors = policies
    env, _, _ = build_evaluation_environment(config, log_episodes=False)
    player = env.agents[0]
    obs, games = jax.vmap(env.reset)(keys_from_game_seed_range(10000, 2))
    legal = jax.vmap(env.get_legal_moves)(games)[player]
    for greedy in (True, False):
        agent = Agent(dict(config, GREEDY_EVAL=greedy), env)
        _, actions = agent.act(
            actors[0],
            obs[player],
            jnp.zeros(2, dtype=bool),
            legal,
            agent.initialize_carry(2),
            jax.random.PRNGKey(1),
        )
        assert actions.shape == (2,)
        assert legal[jnp.arange(2), actions].all()


def test_policy_scoring_uses_terminal_games_without_a_logging_wrapper(policies):
    """Use the score directly on the final turn, before the next game resets.

    Args:
        policies: Two real actors and the known sequence of 32 deals.
    """
    from rl.envs.evaluation_environment import build_evaluation_environment
    from rl.evaluation.cross_play_rollout import (
        CrossPlayContext,
        make_joint_policy_evaluator,
    )
    from rl.game.game_seed import keys_from_game_seed_range
    from rl.models.agent import Agent

    # An HSM checkpoint deploys against the same physical game as a plain actor.
    config, actors = policies
    config["VERIFIER_TYPE"] = "h-group"
    env, verifier, raw = build_evaluation_environment(config, log_episodes=False)
    keys = keys_from_game_seed_range(10000, 32)
    assert raw and verifier is None
    _, game = env.reset(keys[0])
    assert not hasattr(game, "episode_returns")

    # Count every terminal once, including losses, without tracking player returns.
    names = frozenset({"self_play_score", "games_completed"})
    context = CrossPlayContext(env, Agent(config, env), verifier, config, -1, names)
    result = make_joint_policy_evaluator(context)(keys, [actors[0]] * 2)
    assert result == {"score": 0.40625, "games_completed": 32}


def test_folder_evaluation_retains_only_the_requested_raw_game_scores(policies):
    """The folder report needs raw score samples for its standard errors.

    Args:
        policies: Two actors and 32 known deals for each ordered pairing.
    """
    from rl.evaluation.cross_play import get_cross_play_scores

    # The offline folder command groups rosters into one batch at a time.
    config, actors = policies
    config["EVAL_RETURN_SCORE_RAWS"] = True
    scores = get_cross_play_scores(None, actors, -1, config, joint_policy_batch_size=2)
    assert scores.self_play_raw.shape == scores.cross_play_raw.shape == (2, 32)
    assert scores.self_play_raw.sum(axis=1).tolist() == [13, 2]
    assert scores.cross_play_raw.sum(axis=1).tolist() == [13, 12]
    assert not scores.conventions


def test_cross_play_can_run_without_self_play(policies):
    """Use ordered mixed rosters exclusively for cross-play.

    Args:
        policies: Two networks whose mixed scores differ from self-play.
    """
    from rl.evaluation.cross_play import make_policy_evaluator

    # The two directions earned 13 and 12 points over 32 games each.
    config, actors = policies
    config["METRICS"] = {"eval": ["cross_play_score", "cross_play_by_pair"]}
    evaluate = make_policy_evaluator(config, 2)
    assert evaluate(actors) == {
        "cross_play_score": 0.390625,
        "cross_play_by_pair/0_with_1": 0.40625,
        "cross_play_by_pair/1_with_0": 0.375,
    }
    # No distinct partner means no measurement and no dummy value.
    assert make_policy_evaluator(config, 1)(actors[:1]) == {}


def test_evaluate_against_a_held_out_checkpoint(policies, tmp_path):
    """A fixed partner gives the same score as its measured ordered pairing.

    Args:
        policies: Two actors with a known cross-play score.
        tmp_path: Temporary location for the held-out actor.
    """
    from flax.traverse_util import flatten_dict
    from safetensors.flax import save_file

    from rl.evaluation.cross_play import make_policy_evaluator

    # Remove the second actor from training and supply just its saved checkpoint.
    config, actors = policies
    checkpoint = tmp_path / "partner.safetensors"
    save_file(flatten_dict(actors[1], sep=","), str(checkpoint))
    config["METRICS"] = {"eval": ["held_out_score"]}
    config["EVAL_PARTNERS"] = [str(checkpoint)]
    evaluate = make_policy_evaluator(config, 1)
    assert evaluate(actors[:1]) == {"held_out_score": 0.40625}


@pytest.mark.parametrize("source", ["policy", "cloning", "legacy_training"])
def test_standalone_policy_uses_final_deals_and_only_selected_outputs(
    policies, tmp_path, capsys, monkeypatch, source
):
    """Score a saved checkpoint on the independent final-test range.

    Args:
        policies: Deployment parameters with known scores for the final deals.
        tmp_path: Temporary checkpoint and working directory.
        capsys: Captured command output.
        monkeypatch: Isolate the destination of any generated plots.
        source: Policy, cloning or pre-selection training settings.
    """
    from flax.traverse_util import flatten_dict
    from safetensors.flax import save_file

    from rl.evaluation.eval import evaluate

    # Use the reference deals only for the final test, away from validation.
    config, actors = policies
    monkeypatch.chdir(tmp_path)
    save_file(flatten_dict(actors[0], sep=","), "policy.safetensors")
    config.update(
        ACTOR_CRITIC_FOLDER=str(tmp_path),
        METRICS={"eval": ["self_play_score"]},
        EVAL_GAME_SEED=20000,
        FINAL_EVAL_GAME_SEED=10000,
        EVAL_POLICY=True,
        EVAL_BELIEF_MODEL=False,
    )
    if source == "legacy_training":
        # The older MaxEnt experiment stored its budget without standalone flags.
        del config["METRICS"], config["EVAL_POLICY"], config["EVAL_BELIEF_MODEL"]
        config["XP_LOGGING"] = True
    if source == "cloning":
        # A saved supervised policy needs neither a training rollout nor a key
        # for random network initialisation when scoring an existing checkpoint.
        del config["NUM_ENVS"], config["SEED"]
        config["EVAL_SELF_PLAY_INTERVAL"] = 5
        config["METRICS"]["eval"].extend(["validation_accuracy", "best_val_acc"])
    if source != "policy":
        import sys

        from omegaconf import OmegaConf

        from rl.evaluation.eval import main

        OmegaConf.save(config, "assessment.yaml")
        monkeypatch.setattr(sys, "argv", ["eval", "--config-file", "assessment.yaml"])
        main()
    else:
        evaluate(config)
    output = capsys.readouterr().out
    assert "eval/self_play_score=0.40625" in output
    assert (
        "Avg XP" not in output and "Frac" not in output and "validation" not in output
    )
    assert not (tmp_path / "results").exists()


def test_cloning_exports_deploy_the_same_policy_in_all_evaluators(policies, tmp_path):
    """Both inference paths can play a raw cloning checkpoint on identical deals.

    Args:
        policies: Actors with known self-play scores.
        tmp_path: Temporary checkpoint and sidecar.
    """
    from jaxmarl.wrappers.baselines import save_params
    from omegaconf import OmegaConf

    from rl.evaluation.cross_play import make_policy_evaluator
    from rl.evaluation.eval_folder import load_actor_critic_params
    from rl.evaluation.eval_inference import load_eval_inference_policy

    # Behavioural cloning saves the inner Flax weights without a params wrapper.
    config, actors = policies
    checkpoint = tmp_path / "best_val_acc.safetensors"
    save_params(actors[0]["params"], checkpoint)
    config["METRICS"] = {"eval": ["self_play_score"]}
    OmegaConf.save(config, tmp_path / "config.yaml")

    # Both public loaders should yield weights that the deployment agent accepts.
    inference = load_eval_inference_policy(tmp_path, checkpoint_path=checkpoint)
    evaluate = make_policy_evaluator(inference.config, 1)
    assert evaluate([inference.params]) == {"self_play_score": 0.40625}
    assert evaluate(load_actor_critic_params([checkpoint])) == {
        "self_play_score": 0.40625
    }


def test_cloning_keeps_its_saved_public_network_at_deployment(tmp_path):
    """Load public recurrent weights trained without private feedforward heads.

    Args:
        tmp_path: Directory for the cloning export and its settings.
    """
    import jaxmarl
    from jaxmarl.wrappers.baselines import save_params
    from omegaconf import OmegaConf

    from rl.evaluation.cross_play import make_policy_evaluator
    from rl.evaluation.eval_folder import load_eval_config
    from rl.evaluation.eval_inference import load_eval_inference_policy
    from rl.training.bc import get_train_state

    # Exercise a cloning architecture that differs from the public PPO preset.
    config = tiny_config(tmp_path, "bc")
    config.update(
        PUBLIC_RNN=True,
        MULTIPLY_PUBLIC_PRIVATE=False,
        EVAL_NUM_GAMES=8,
        METRICS={"eval": ["self_play_score"]},
    )
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    config.update(
        HAND_SIZE=env.hand_size, ACTION_DIM=int(env.action_space(env.agents[0]).n)
    )
    observations, _ = env.reset(jax.random.PRNGKey(0))
    width = observations[env.agents[0]].size
    state = get_train_state(jax.random.PRNGKey(1), (1, width), config, 2)
    checkpoint = tmp_path / "best_val_acc.safetensors"
    save_params(state.params, checkpoint)
    OmegaConf.save(config, tmp_path / "config.yaml")

    # Both paths should play with the same weights used by the trainer.
    inference = load_eval_inference_policy(tmp_path, checkpoint_path=checkpoint)
    folder = load_eval_config(tmp_path, None)
    for saved in (inference.config, folder):
        assert saved["PUBLIC_RNN"]
        assert not saved["ACTOR_FF_STREAM"]
        assert not saved["CRITIC_FF_STREAM"]
    expected = make_policy_evaluator(config, 1)([{"params": state.params}])
    assert make_policy_evaluator(folder, 1)([inference.params]) == expected


def test_one_evaluation_reports_completed_game_statistics(policies):
    """Pool self-play games across actors while keeping the mixed scores separate.

    Args:
        policies: Two deployment policies with previously measured raw scores.
    """
    from rl.evaluation.cross_play import make_policy_evaluator

    # Each of the 64 completed self-play games has equal weight, including zeros.
    config, actors = policies
    config["METRICS"] = {
        "eval": [
            "self_play_score",
            "cross_play_score",
            "self_play_by_policy",
            "score_std",
            "policy_score_std",
            "policy_score_min",
            "policy_score_max",
            "games_completed",
            "perfect_game_rate",
            "bomb_out_rate",
        ]
    }
    results = make_policy_evaluator(config, 2)(actors)
    assert results["self_play_by_policy/0"] == 0.40625
    assert results["self_play_by_policy/1"] == 0.0625
    assert results["self_play_score"] == 0.234375
    assert results["cross_play_score"] == 0.390625
    assert results["score_std"] == pytest.approx(0.605758499218129)
    assert results["policy_score_std"] == 0.171875
    assert results["policy_score_min"] == 0.0625
    assert results["policy_score_max"] == 0.40625
    assert results["games_completed"] == 64
    assert results["perfect_game_rate"] == 0
    assert 0 < results["bomb_out_rate"] <= 1


def test_sampling_policy_reuses_actions_when_measuring_game_outcomes(policies):
    """Check the selected reductions against the same sampled games.

    Args:
        policies: Two deployment policies and their fixed evaluation deals.
    """
    import numpy as np

    from rl.evaluation.cross_play import get_cross_play_scores, make_policy_evaluator

    # Record the individual scores using the checkpoint evaluator on these deals.
    config, actors = policies
    config.update(GREEDY_EVAL=False, EVAL_RETURN_SCORE_RAWS=True)
    scores = get_cross_play_scores(None, actors, -1, config)
    raw = np.asarray(scores.self_play_raw)
    assert raw.sum(axis=1).tolist() != [13, 2]

    # Neither adding per-turn observations nor skipping mixed rosters may
    # change sampled behaviour. Each summary must describe the same games.
    expected = {
        "self_play_score": raw.mean(),
        "score_min": raw.min(),
        "score_median": np.median(raw),
        "score_max": raw.max(),
        "zero_score_games": int((raw == 0).sum()),
        "perfect_games": int((raw == 25).sum()),
    }
    config["METRICS"] = {"eval": [*expected, "played_card_rank_known"]}
    results = make_policy_evaluator(config, 2)(actors)
    assert 0 <= results.pop("played_card_rank_known") <= 1
    assert results == expected


def test_game_distribution_keeps_zero_scores_distinct_from_bomb_outs():
    """Pool scores over games, including ordinary zeroes and both middle values."""
    from types import SimpleNamespace

    import jax.numpy as jnp

    from rl.metrics.episodes import completed_game, policy_scores, reduce_games
    from rl.training.configuration import normalized_training_config

    # The four central results of the combined sample are 1, 2, 5 and 25.
    expected = {
        "score_min": 0,
        "score_max": 25,
        "score_median": 3.5,
        "perfect_games": 3,
        "perfect_game_rate": 3 / 8,
        "zero_score_games": 2,
        "bomb_out_rate": 1 / 8,
    }
    selection = {"eval": list(expected)}
    normalized_training_config({"METRICS": selection})
    names = frozenset(expected)
    rosters = []
    for scores, bombed in [([0, 1, 5, 25], True), ([0, 2, 25, 25], False)]:
        games = SimpleNamespace(
            score=jnp.array(scores), bombed=jnp.array([bombed, False, False, False])
        )
        facts = completed_game(names, games)
        rosters.append(reduce_games(names, facts, 25))

    # Averaging the two medians would yield 8.25 instead of 3.5.
    assert policy_scores(names, jax.device_get(rosters), 2, []) == expected


@pytest.mark.parametrize("empty_folder", [False, True])
def test_final_measurement_requires_a_real_checkpoint(tmp_path, empty_folder):
    """Never present the score of a random actor as a final model result.

    Args:
        tmp_path: Empty checkpoint folder.
        empty_folder: Choose a missing setting or an empty folder.
    """
    from rl.evaluation.eval import evaluate

    # A disabled assessment can still run without the original exported model.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(
        ACTOR_CRITIC_FOLDER=str(tmp_path) if empty_folder else False, EVAL_NUM_GAMES=1
    )
    evaluate(config)
    config["METRICS"]["eval"] = ["self_play_score"]
    with pytest.raises(ValueError, match="ACTOR_CRITIC_FOLDER"):
        evaluate(config)


def test_per_policy_knowledge_counts_only_each_actors_own_plays(policies):
    """Keep each selected knowledge fraction tied to the actor who played.

    Args:
        policies: Two independently initialised policies on the same deals.
    """
    from rl.evaluation.cross_play import make_policy_evaluator

    # The individual curve can be selected without exposing its pooled value.
    config, actors = policies
    name = "played_card_rank_known"
    config["METRICS"] = {"eval": [f"{name}_by_policy"]}
    separate = make_policy_evaluator(config, 2)(actors)
    config["METRICS"] = {"eval": [name]}
    evaluate_one = make_policy_evaluator(config, 1)
    assert separate == {
        f"{name}_by_policy/{index}": evaluate_one([actor])[name]
        for index, actor in enumerate(actors)
    }


def test_behaviour_and_matrix_requests_share_played_actions(policies):
    """Knowledge partitions plays and action pairs exclude idle players.

    Args:
        policies: Independent actors on the same shuffled seats.
    """
    import numpy as np

    from rl.evaluation.cross_play import make_policy_evaluator

    # Every played card belongs to exactly one of these literal-knowledge groups.
    config, actors = policies
    knowledge = [
        "played_card_neither_known",
        "played_card_colour_known",
        "played_card_rank_known",
        "played_card_fully_known",
    ]
    config["METRICS"] = {"eval": [*knowledge, "action_matrix", "cross_play_matrix"]}
    result = make_policy_evaluator(config, 2)(actors)
    assert set(result) == {
        *knowledge,
        "action_matrix/0",
        "action_matrix/1",
        "cross_play_matrix",
    }
    assert sum(result[name] for name in knowledge) == pytest.approx(1.0)
    for policy in (0, 1):
        matrix = result[f"action_matrix/{policy}"]
        assert matrix.shape == (21, 21)
        assert matrix.sum() > 0
        assert matrix[-1].sum() == matrix[:, -1].sum() == 0

    # Heatmaps receive the same diagonal and ordered partner scores as the curves.
    np.testing.assert_array_equal(
        result["cross_play_matrix"], [[0.40625, 0.40625], [0.375, 0.0625]]
    )
