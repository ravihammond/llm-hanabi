"""Authority, stack, and tunnel fixtures for repeated Pregame Table CLI runs."""

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from hanabi_live.control_api import CreatedPregameTable

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout
from tests.src.hanabi_live.cli_test_support import _valid_deck


@dataclass
class PregameHarness:
    """Record published layouts while a Pregame Table retains its owned services."""

    directory: Path
    seed: int
    remote: bool = False
    lifecycle: list[str] = field(default_factory=list)
    created_payloads: list[dict] = field(default_factory=list)
    repeated_runs: list[dict] = field(default_factory=list)
    published_layouts: list[tuple[str, dict]] = field(default_factory=list)
    stack_stops: list[str] = field(default_factory=list)

    def install(self, monkeypatch) -> None:
        """Install the existing external authority and service boundary doubles.

        Args:
            monkeypatch: Fixture that restores patched dependencies after the scenario.
        """
        # Preserve the install behavior used by this scenario.
        monkeypatch.setattr(cli, "resolve_seeded_initial_layout", self.layout)
        monkeypatch.setattr(cli, "DockerComposeStack", partial(PregameStack, self))
        monkeypatch.setattr(
            cli, "ResearchControlClient", partial(PregameAuthority, self)
        )
        monkeypatch.setattr(cli, "run_pregame_table_acceptance_slice", self.run_games)
        monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: "token")
        if self.remote:
            monkeypatch.setattr(
                cli, "CloudflareQuickTunnel", partial(PregameTunnel, self)
            )

    def layout(self, seed: int, *, num_players: int) -> SeededInitialLayout:
        """Validate the requested initial seed and return the known physical layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the layout behavior used by this scenario.
        assert seed == self.seed
        assert num_players == 2
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    def run_games(self, **kwargs) -> Path:
        """Publish the configured successive layouts before the tunnel is released.

        Args:
            kwargs: Keyword values forwarded by the caller.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run games behavior used by this scenario.
        self.repeated_runs.append(kwargs)
        self.lifecycle.append("pregame_slice_started")
        assert "tunnel_shutdown" not in self.lifecycle
        for game_index in range(kwargs["games_to_complete"] if self.remote else 1):
            kwargs["layout_publisher"](
                {
                    "game_index": game_index,
                    "game_seed": self.seed + game_index,
                    "seeded_initial_layout": {
                        "deck_order": [],
                        "seat_order": [1, 0],
                        "roster_player_to_seat_id": {"0": "seat_1", "1": "seat_0"},
                    },
                }
            )
        return self.directory / f"pregame_table_{self.seed}_manifest.json"


class PregameStack:
    """Retain stack lifecycle observations for both local and remote rosters."""

    control_base_url = "http://127.0.0.1:8081"

    def __init__(self, harness, *, compose_file, control_port):
        """Validate the authority port.

        Args:
            harness: Scenario value for harness.
            compose_file: Scenario value for compose file.
            control_port: Scenario value for control port.
        """
        # Keep the scenario state on this double for later observations.
        assert control_port == 8081
        self.harness = harness

    def start(self) -> None:
        """Record stack startup."""
        # Preserve the start behavior used by this scenario.
        self.harness.lifecycle.append("stack_started")

    def stop(self, **_kwargs) -> None:
        """Record stack shutdown after the retained run.

        Args:
            _kwargs: Scenario value for kwargs.
        """
        # Preserve the stop behavior used by this scenario.
        self.harness.lifecycle.append("stack_stopped")
        self.harness.stack_stops.append("stop")


class PregameAuthority:
    """Create a private table and record layout publications through its API."""

    def __init__(self, harness, *, base_url, admin_token):
        """Validate the authority URL and token.

        Args:
            harness: Scenario value for harness.
            base_url: Scenario value for base url.
            admin_token: Scenario value for admin token.
        """
        # Keep the scenario state on this double for later observations.
        assert base_url == "http://127.0.0.1:8081"
        assert admin_token
        self.harness = harness

    def create_pregame_table(self, payload: dict) -> object:
        """Return the private Pregame Table and its configured human join link.

        Args:
            payload: Scenario payload supplied to the boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the create pregame table behavior used by this scenario.
        self.harness.created_payloads.append(payload)
        location = "remote" if self.harness.remote else "local"
        return CreatedPregameTable(
            table_id=f"pregame_table_{self.harness.seed}",
            mode="pregame_table",
            seed=self.harness.seed,
            current_game_index=0,
            join_links={
                "roster_player_0": f"http://127.0.0.1:8081/join/{location}-human"
            },
            ready_status={"roster_player_0": False, "roster_player_1": True},
            uses_public_lobby=False,
        )

    def update_pregame_table_layout(self, table_id: str, payload: dict) -> dict:
        """Record each layout publication to the original table.

        Args:
            table_id: Scenario value for table id.
            payload: Scenario payload supplied to the boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the update pregame table layout behavior used by this scenario.
        assert table_id == f"pregame_table_{self.harness.seed}"
        self.harness.published_layouts.append((table_id, payload))
        return {"current_game_index": payload["game_index"]}


class PregameTunnel:
    """Record the remote tunnel lifecycle around the repeated game loop."""

    public_base_url = "https://quiet-river-123.trycloudflare.com"

    def __init__(self, harness, *, compose_file):
        """Validate the external tunnel's Compose file.

        Args:
            harness: Scenario value for harness.
            compose_file: Scenario value for compose file.
        """
        # Keep the scenario state on this double for later observations.
        assert compose_file == Path("docker-compose.hanabi-live.yml")
        self.harness = harness

    def start(self) -> None:
        """Record tunnel startup."""
        # Preserve the start behavior used by this scenario.
        self.harness.lifecycle.append("tunnel_started")

    def verify(self) -> None:
        """Record successful public endpoint verification."""
        # Preserve the verify behavior used by this scenario.
        self.harness.lifecycle.append("tunnel_verified")

    def shutdown(self) -> None:
        """Record shutdown after all repeated games have finished."""
        # Preserve the shutdown behavior used by this scenario.
        self.harness.lifecycle.append("tunnel_shutdown")
