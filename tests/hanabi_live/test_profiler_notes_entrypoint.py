"""Automatic note delivery and cleanup through the installed launcher seam."""

import pytest

from hanabi_live import cli, entrypoint
from profiler_note_test_support import ProfilerTerminal, note_authority, profiler_socket


@pytest.mark.parametrize(
    "failure", [None, RuntimeError("CLI failed"), KeyboardInterrupt()]
)
@pytest.mark.parametrize("unified", [False, True])
def test_profiler_stops_pending_delivery_on_every_exit(
    monkeypatch, failure, caplog, unified
):
    """Normal exit, exceptions, and Ctrl-C release the worker before joining delivery."""
    with profiler_socket() as worker, note_authority() as authority:

        class Terminal(ProfilerTerminal):
            """Model worker lifetime at the external process boundary."""

            def __init__(self, **_kwargs):
                """Use the socket fixture as the launcher's worker."""
                super().__init__(worker.address)

            def __enter__(self):
                """Expose the live terminal process owner."""
                return self

            def __exit__(self, *_args):
                """Release the pending socket read as real worker cleanup does."""
                worker.responses.put({"error": "worker stopped"})

        def run_cli(_arguments):
            """Create a game through the decorated production control client."""
            client = cli.ResearchControlClient(
                base_url=authority.url, admin_token="token"
            )
            client.create_single_game(
                {
                    "unified": unified,
                    "game": {"game_seed": 0},
                    "roster_players": [{}] * 5,
                }
            )
            assert worker.requests.get(timeout=2)["turn"] == 0
            if failure is not None:
                raise failure
            return 17

        original_client = cli.ResearchControlClient
        monkeypatch.setattr(entrypoint, "BrowserTerminal", Terminal)
        monkeypatch.setattr(cli, "main", run_cli)
        arguments = ["--hsm-profiler"] + (["--unified"] if unified else [])
        if failure is None:
            assert entrypoint.main(arguments) == 17
        else:
            with pytest.raises(type(failure)):
                entrypoint.main(arguments)
        assert authority.updates.empty()
        assert cli.ResearchControlClient is original_client
        assert caplog.text == ""
