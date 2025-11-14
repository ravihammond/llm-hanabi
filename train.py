import os
import argparse
from dotenv import find_dotenv, load_dotenv
from pprint import pprint

import jax
import jax.numpy as jnp
import yaml

import wandb

from rejax import get_algo
from rejax.logging.wandb_log import wb_log
from rejax.evaluate import debug_rewards_once


load_dotenv(find_dotenv())


def main(args, config):
    print("args:")
    pprint(vars(args))
    print("config:")
    pprint(config)

    start_wandb(args, config)

    # Build algo from config
    algo_cls = get_algo(args.algorithm)
    algo = algo_cls.create(**config)

    if args.debug_rewards_once:
        debug_rewards_once(algo.env, algo.env_params, seed=args.seed_id, steps=6)


    # Wrap the existing eval_callback to (a) print and (b) log via wb_log
    old_eval_callback = algo.eval_callback

    def eval_callback(algo_obj, ts, rng):
        lengths, returns = old_eval_callback(algo_obj, ts, rng)
        # Safe from inside jit’d contexts
        mean_len = lengths.mean()
        mean_ret = returns.mean()
        wb_log(
            {
                "episode_length": mean_len,
                "returns": mean_ret,
                "env_step": ts.global_step,
            },
            ts.global_step,
        )
        # Also print to console for quick visibility (works in jit): 
        jax.debug.print(
            "eval @ step {s}: mean_len={l:.2f}, mean_ret={r:.4f}",
            s=ts.global_step, l=mean_len, r=mean_ret
        )
        return lengths, returns

    algo = algo.replace(eval_callback=eval_callback)

    # ---- Train (multi-seed) ----
    key = jax.random.PRNGKey(args.seed_id)
    keys = jax.random.split(key, args.num_seeds)

    # vmap over seeds; keep algo static, only rng varies
    vmap_train = jax.jit(jax.vmap(algo_cls.train, in_axes=(None, 0)))
    ts, (lengths_hist, returns_hist) = vmap_train(algo, keys)

    # Make sure we don't exit before XLA work finishes (optional but nice)
    jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, returns_hist)

    finish_wandb()


def start_wandb(args, config):
    # Cleaner tags and optional naming/grouping
    tags = [f"algo={args.algorithm}", f"seeds={args.num_seeds}"]
    if "env" in config:
        tags.append(f"env={config['env']}")
    if "env_params" in config and isinstance(config["env_params"], dict):
        # Add a tiny hint (optional)
        tags.append("jaxmarl")

    run_name = f"{args.algorithm}-seed{args.seed_id}-x{args.num_seeds}"

    wandb.init(
        entity=os.getenv("WANDB_ENTITY"),
        project=os.getenv("WANDB_PROJECT"),
        tags=tags,
        name=run_name,
        config=config,
        mode=args.wandb_mode,  # "online" | "offline" | "disabled"
    )


def finish_wandb():
    if wandb.run is not None:
        wandb.run.finish()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/jaxmarl/hanabi.yaml",
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--time-fit",
        action="store_true",
        help="Time how long it takes to fit the agent by fitting 3 times.",
    )
    parser.add_argument(
        "--seed_id",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Number of seeds to roll out.",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default="disabled",
        help="WandB mode: online, offline, or disabled.",
    )
    parser.add_argument(
        "--debug-rewards-once",
        action="store_true",
        help="Print a few reward dicts (non-JIT) to verify '__all__' etc., then continue.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f.read())[args.algorithm]
    main(args, config)
