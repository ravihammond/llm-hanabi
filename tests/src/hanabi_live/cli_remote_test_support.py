"""Recording external services for CLI remote-access lifecycle tests."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

from hanabi_live import cli
from hanabi_live.layout import SeededInitialLayout
from tests.src.hanabi_live.cli_test_support import _valid_deck


def remote_config(tmp_path: Path, seed: int, players: list) -> Path:
    """Write the supplied remote roster in the CLI's normal configuration format.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        seed: Scenario value for seed.
        players: Scenario value for players.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the remote config behavior used by this scenario.
    path = tmp_path / "play.yaml"
    path.write_text(
        json.dumps({"mode": "single_game", "game": {"seed": seed}, "players": players})
    )
    return path


def record_link_prints(monkeypatch, events: list[str]) -> None:
    """Record participant summary output while preserving normal captured printing.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        events: Scenario value for events.
    """
    # Preserve the record link prints behavior used by this scenario.
    original = builtins.print

    def recording_print(*args: object, **kwargs: object) -> None:
        """Record each displayed local or remote participant link.

        Args:
            args: Positional values forwarded by the caller.
            kwargs: Keyword values forwarded by the caller.
        """
        # Preserve the recording print behavior used by this scenario.
        text = " ".join(str(arg) for arg in args).strip()
        if text.startswith("Local Human"):
            events.append("print_local")
        elif text.startswith("Remote Human"):
            events.append("print_remote")
        original(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", recording_print)


class RemoteCliServices:
    """Record stack, authority, tunnel, browser, and runner boundary interactions."""

    def __init__(
        self,
        tmp_path: Path,
        seed: int,
        seat_order: list[int],
        joins: dict[int, str],
        *,
        compose_path: Path | None = None,
    ) -> None:
        """Configure one seeded authority response and its external service records.

        Args:
            tmp_path: Temporary workspace isolated for this scenario.
            seed: Scenario value for seed.
            seat_order: Scenario value for seat order.
            joins: Scenario value for joins.
            compose_path: Scenario value for compose path.
        """
        # Keep the scenario state on this double for later observations.
        self.seed = seed
        self.seat_order = seat_order
        self.deck_order = _valid_deck()
        self.compose_path = compose_path or Path("docker-compose.hanabi-live.yml")
        self.join_links = {
            f"roster_player_{index}": f"http://127.0.0.1:8081/join/{suffix}"
            for index, suffix in joins.items()
        }
        self.replay_path = tmp_path / "replays" / "replay.json"
        self.events: list[str] = []
        self.opened_urls: list[str] = []
        self.created_payloads: list[dict] = []
        self.stack_instances: list[RemoteCliStack] = []
        self.tunnel_instances: list[RemoteCliTunnel] = []
        self.public_base_url = "https://quiet-river-123.trycloudflare.com"
        self.stack_start_hook = None
        self.tunnel_start_hook = None
        self.verify_error: BaseException | None = None
        self.runner_error: BaseException | None = None

    def install(self, monkeypatch) -> None:
        """Replace only external service factories and the long-running game boundary.

        Args:
            monkeypatch: Fixture that restores patched dependencies after the scenario.
        """
        # Preserve the install behavior used by this scenario.
        monkeypatch.setattr(cli, "resolve_seeded_initial_layout", self.layout)
        monkeypatch.setattr(cli, "DockerComposeStack", self.stack)
        monkeypatch.setattr(cli, "ResearchControlClient", self.client)
        monkeypatch.setattr(cli, "CloudflareQuickTunnel", self.tunnel)
        monkeypatch.setattr(cli, "run_persistent_single_game", self.run)
        monkeypatch.setattr(cli.webbrowser, "open", self.open_browser)
        monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _length: "token")

    def layout(self, seed: int, *, num_players: int) -> SeededInitialLayout:
        """Return the supplied deterministic layout after validating CLI coordinates.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the layout behavior used by this scenario.
        assert seed == self.seed
        assert num_players == len(self.seat_order)
        return SeededInitialLayout(
            deck_order=self.deck_order,
            seat_order=self.seat_order,
            roster_player_to_seat_id={
                roster: f"seat_{seat}" for seat, roster in enumerate(self.seat_order)
            },
        )

    def stack(self, *, compose_file: Path, control_port: int) -> RemoteCliStack:
        """Validate and record one external stack construction.

        Args:
            compose_file: Scenario value for compose file.
            control_port: Scenario value for control port.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the stack behavior used by this scenario.
        assert compose_file == self.compose_path
        assert control_port == 8081
        stack = RemoteCliStack(self)
        self.stack_instances.append(stack)
        return stack

    def client(self, *, base_url: str, admin_token: str) -> RemoteCliClient:
        """Validate the authority address and bearer credential.

        Args:
            base_url: Scenario value for base url.
            admin_token: Scenario value for admin token.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the client behavior used by this scenario.
        assert base_url == "http://127.0.0.1:8081"
        assert admin_token
        return RemoteCliClient(self)

    def tunnel(self, *, compose_file: Path) -> RemoteCliTunnel:
        """Validate and record the shared remote tunnel construction.

        Args:
            compose_file: Scenario value for compose file.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the tunnel behavior used by this scenario.
        assert compose_file == self.compose_path
        tunnel = RemoteCliTunnel(self)
        self.tunnel_instances.append(tunnel)
        return tunnel

    def run(self, **_kwargs) -> Path:
        """Record entry into the persistent game and apply its configured outcome.

        Args:
            _kwargs: Scenario value for kwargs.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the run behavior used by this scenario.
        self.events.append("live_slice")
        if self.runner_error is not None:
            raise self.runner_error
        return self.replay_path

    def open_browser(self, url: str) -> None:
        """Record which local participant the CLI opens and when.

        Args:
            url: Scenario value for url.
        """
        # Preserve the open browser behavior used by this scenario.
        self.opened_urls.append(url)
        self.events.append("open_local")


class RemoteCliStack:
    """Record stack ownership without invoking Compose."""

    control_base_url = "http://127.0.0.1:8081"

    def __init__(self, services: RemoteCliServices) -> None:
        """Retain this test's external interaction records.

        Args:
            services: Scenario value for services.
        """
        # Keep the scenario state on this double for later observations.
        self.services = services

    def is_control_api_running(self) -> bool:
        """Represent an authority that has not been started yet.

        Returns:
            The fixed response expected by this scenario's caller.
        """
        # Supply the deterministic response expected at this test boundary.
        return False

    def start(self) -> None:
        """Record successful startup or run the explicit startup failure hook."""
        # Preserve the start behavior used by this scenario.
        if self.services.stack_start_hook is not None:
            self.services.stack_start_hook()
        else:
            self.services.events.append("stack_started")

    def stop(self, **_kwargs: object) -> None:
        """Record one stack shutdown operation.

        Args:
            _kwargs: Scenario value for kwargs.
        """
        # Preserve the stop behavior used by this scenario.
        self.services.events.append("stack_stopped")


class RemoteCliClient:
    """Return a normal created-game response from the authority boundary."""

    def __init__(self, services: RemoteCliServices) -> None:
        """Retain the expected game and participant links.

        Args:
            services: Scenario value for services.
        """
        # Keep the scenario state on this double for later observations.
        self.services = services

    def create_single_game(self, payload: dict) -> object:
        """Record the resolved request and return its configured seeded game.

        Args:
            payload: Scenario payload supplied to the boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the create single game behavior used by this scenario.
        self.services.events.append("create_game")
        self.services.created_payloads.append(payload)
        return cli.CreatedSingleGame(
            game_id=f"single_game_{self.services.seed}",
            mode="single_game",
            game_seed=self.services.seed,
            layout_source="payload",
            seat_order=self.services.seat_order,
            join_links=self.services.join_links,
        )


class RemoteCliTunnel:
    """Record tunnel readiness, verification, and cleanup at their external boundaries."""

    def __init__(self, services: RemoteCliServices) -> None:
        """Start with an unlaunched tunnel and its configured public address.

        Args:
            services: Scenario value for services.
        """
        # Keep the scenario state on this double for later observations.
        self.services = services
        self.public_base_url = services.public_base_url
        self.running = False
        self.shutdown_calls = 0

    def start(self) -> None:
        """Record startup and signal any explicitly installed ordering probe."""
        # Preserve the start behavior used by this scenario.
        self.services.events.append("tunnel_started")
        self.running = True
        if self.services.tunnel_start_hook is not None:
            self.services.tunnel_start_hook()

    def verify(self) -> None:
        """Record verification and expose the configured external reachability failure."""
        # Preserve the verify behavior used by this scenario.
        if self.services.verify_error is not None:
            self.services.events.append("tunnel_verify_failed")
            raise self.services.verify_error
        self.services.events.append("tunnel_verified")

    def shutdown(self) -> None:
        """Record cleanup and release the tunnel's running state."""
        # Preserve the shutdown behavior used by this scenario.
        self.shutdown_calls += 1
        self.services.events.append("tunnel_shutdown")
        self.running = False
