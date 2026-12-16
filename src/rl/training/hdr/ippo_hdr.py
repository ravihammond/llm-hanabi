"""Launch standard HDR with the shared PPO trainer and its own checkpoint identity."""

from functools import partial

from rl.training import train
from rl.training.train import parse_args, run_name_and_tags

# Keep existing command and library entry points on the same validation path.
make_train = partial(train.make_train, trainer="hdr")
single_run = partial(train.single_run, trainer="hdr")
main = partial(train.run_from_cli, trainer="hdr")

__all__ = ["main", "make_train", "parse_args", "run_name_and_tags", "single_run"]

if __name__ == "__main__":
    main()
