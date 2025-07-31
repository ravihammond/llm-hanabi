from rejax.algos import DQN, IQN, PPO, IPPO, PQN, SAC, TD3, Algorithm

_algos = {
    "dqn": DQN,
    "iqn": IQN,
    "ppo": PPO,
    "ippo": IPPO,
    "pqn": PQN,
    "sac": SAC,
    "td3": TD3,
}


def get_algo(algo: str) -> Algorithm:
    """Get an algorithm class."""
    return _algos[algo]


__all__ = [
    "get_algo",
    # Algorithms
    "DQN",
    "IQN",
    "PPO",
    "IPPO",
    "PQN",
    "SAC",
    "TD3",
]
