import json
import logging
from typing import NamedTuple, Optional
from pprint import pprint

import jax.numpy as jnp
from websockets.sync.client import connect, ClientConnection

logging.getLogger().setLevel(logging.INFO)


class EnvironmentInfo(NamedTuple):
    num_players: int
    candidate_controlling: list[str]
    is_debug: bool
    game_id: int


class EvaluationEnvironment:
    """A blocking, thread-safe environment that talks to the remote server
    over a WebSocket.  Requires websockets ≥ 11.0."""

    def __init__(self, connection_url: str):
        self.socket_url = f"wss://{connection_url}"
        self.connection: Optional[ClientConnection] = None
        self.done: bool = False
        self.score: Optional[float] = None
        self._info: Optional[EnvironmentInfo] = None
        self._candidate_controlling: Optional[list[str]] = None

    @property
    def info(self) -> EnvironmentInfo:
        if self._info is None:
            raise RuntimeError("Call reset() first.")
        return self._info

    def reset(self):
        """Open a fresh connection and receive the first observation."""
        if self.connection is not None:
            raise RuntimeError("Environment is already active.")

        self.connection = connect(
            self.socket_url,
            open_timeout=60,
            ping_interval=10,
            ping_timeout=60,
        )  # blocks until the handshake is done

        _ = self.connection.recv()  # discard handshake frame
        logging.info("Connection with the server established.")

        response = json.loads(self.connection.recv())
        if "error_details" in response:
            raise RuntimeError(response["error_details"])

        # header information
        self._info = EnvironmentInfo(**response["info"])
        self._candidate_controlling = response["info"]["candidate_controlling"]

        # first observations
        obs, legal_moves = {}, {}
        for agent_name, values in response.items():
            if agent_name == "info":
                continue
            obs[agent_name] = jnp.array(values["obs"])
            legal_moves[agent_name] = jnp.array(values["legal_moves"])

        self.done = False
        self.score = None
        return obs, legal_moves

    def step(self, actions: dict[str, int]):
        """Send one action per agent and receive the next state."""
        if self.done:
            raise RuntimeError("Game is done.  Call reset() first.")
        if self.connection is None:
            raise RuntimeError("Call reset() first.")

        pprint(actions)

        self.connection.send(json.dumps(actions))

        response = json.loads(self.connection.recv())
        if "error_details" in response:
            raise RuntimeError(response["error_details"])

        obs, legal_moves = {}, {}
        for key, values in response.items():
            if key not in self._candidate_controlling:
                continue
            obs[key] = jnp.array(values["obs"])
            legal_moves[key] = jnp.array(values["legal_moves"])

        self.done = response["done"]
        self.score = response["score"]

        if self.done:
            self.connection.close()
            self.connection = None

        return obs, self.score, self.done, legal_moves
