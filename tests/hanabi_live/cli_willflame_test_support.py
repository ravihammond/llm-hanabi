"""External stack and authority fixtures for Willflame CLI startup ordering."""

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from hanabi_live.control_api import CreatedSingleGame, CreatedBotJoinSession

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout
from tests.hanabi_live.cli_test_support import _valid_deck


@dataclass
class WillflameHarness:
    """Record one configured Willflame startup across its external boundaries."""

    directory: Path
    seed: int
    compose_path: Path
    runtime: dict
    stack_label: str = "stack"
    sequence: list[str] = field(default_factory=list)

    def install(self, monkeypatch) -> None:
        """Install the original stack, authority, and runtime boundary doubles."""
        monkeypatch.setattr(cli, "resolve_seeded_initial_layout", self.layout)
        monkeypatch.setattr(cli, "DockerComposeStack", partial(WillflameStack, self))
        monkeypatch.setattr(
            cli, "ResearchControlClient", partial(WillflameAuthority, self)
        )
        monkeypatch.setattr(
            cli, "DockerComposeWillflameRuntime", partial(WillflameRuntime, self)
        )
        monkeypatch.setattr(cli, "run_persistent_single_game", self.run_game)
        monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")

    def layout(self, seed: int, *, num_players: int) -> SeededInitialLayout:
        """Return the known seed and two-player physical layout."""
        assert seed == self.seed
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    def run_game(
        self,
        *,
        created_game,
        willflame_runtime,
        willflame_specs,
        willflame_runtime_started,
        **_kwargs,
    ) -> Path:
        """Observe the acknowledged bot runtime at the existing live-runner seam."""
        self.sequence.append("live_slice")
        assert created_game.game_id == f"single_game_{self.seed}"
        assert isinstance(willflame_runtime, WillflameRuntime)
        assert len(willflame_specs) == 1
        assert willflame_runtime_started is True
        spec = willflame_specs[0]
        assert spec.roster_player_id == "roster_player_1"
        assert spec.runtime == self.runtime
        assert spec.join_session.join_credential == "bot-token"
        assert spec.join_session.server_url == "http://127.0.0.1:1212"
        return self.directory / "replay.json"


class WillflameStack:
    """Record stack ownership and retain constructor argument validation."""

    control_base_url = "http://127.0.0.1:8081"

    def __init__(self, harness, *, compose_file, control_port):
        """Validate the selected Compose file and authority port."""
        assert compose_file == harness.compose_path
        assert control_port == 8081
        self.harness = harness

    def is_control_api_running(self) -> bool:
        """Require the CLI to start its own stack."""
        return False

    def start(self) -> None:
        """Record stack startup."""
        self.harness.sequence.append(f"{self.harness.stack_label}_start")

    def stop(self, **_kwargs) -> None:
        """Record stack shutdown."""
        self.harness.sequence.append(f"{self.harness.stack_label}_stop")


class WillflameAuthority:
    """Create the game and mint the bot's join credential in authority order."""

    def __init__(self, harness, *, base_url, admin_token):
        """Validate the authority destination and token."""
        assert base_url == "http://127.0.0.1:8081"
        assert admin_token
        self.harness = harness

    def create_single_game(self, payload: dict) -> object:
        """Return the created layout-injected game."""
        self.harness.sequence.append("create_game")
        return CreatedSingleGame(
            game_id=f"single_game_{self.harness.seed}",
            mode="single_game",
            game_seed=self.harness.seed,
            layout_source="payload",
            seat_order=[1, 0],
            join_links={"roster_player_0": "http://127.0.0.1:8081/join/local-human"},
        )

    def create_bot_join_session(self, game_id: str, *, roster_player_id: str) -> object:
        """Mint the requested bot credential only after game creation."""
        assert game_id == f"single_game_{self.harness.seed}"
        self.harness.sequence.append(f"mint_{roster_player_id}")
        return CreatedBotJoinSession(
            game_id=game_id,
            roster_player_id=roster_player_id,
            join_credential="bot-token",
            server_url="http://127.0.0.1:1212",
            our_player_index=0,
        )


class WillflameRuntime:
    """Record startup and shutdown of the configured external Willflame process."""

    def __init__(self, harness, *, compose_file, override_dir):
        """Validate the runtime's Compose configuration directory."""
        assert compose_file == harness.compose_path
        assert override_dir == harness.directory
        self.harness = harness
        harness.sequence.append("runtime_built")

    def start(self, specs: list) -> None:
        """Acknowledge the one configured bot runtime."""
        assert len(specs) == 1
        self.harness.sequence.append("willflame_services_start")

    def assert_healthy(self) -> None:
        """Record the pre-game health check."""
        self.harness.sequence.append("willflame_healthy")

    def shutdown(self) -> None:
        """Record runtime shutdown before stack cleanup."""
        self.harness.sequence.append("willflame_shutdown")
