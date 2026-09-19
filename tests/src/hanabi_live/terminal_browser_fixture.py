"""Run isolated production-terminal browser checks without a game or HSM worker."""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hanabi_live.browser_terminal import BrowserTerminal

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "third_party/hanabi-live"


def producer(directory: Path, name: str) -> None:
    """Print deterministic reports and consume fixture-owned output requests.

    Args:
        directory: Private control directory belonging to this fixture.
        name: Session identity used for independent control files.
    """
    # Preserve the producer behavior used by this scenario.
    sequence = 0
    print("\033[2J\033[H", end="", flush=True)
    print_report(name, 0, 160)
    while True:
        request = directory / f"{name}-{sequence}.json"
        if request.exists():
            action = json.loads(request.read_text())
            if action["type"] == "output":
                print_report(name, action["start"], action["count"])
            elif action["type"] == "text":
                print(action["text"], end="", flush=True)
            size = os.get_terminal_size()
            request.with_suffix(".done").write_text(json.dumps(list(size)))
            sequence += 1
        time.sleep(0.01)


def print_report(name: str, start: int, count: int) -> None:
    """Emit numbered report rows and a visible prompt through the real PTY.

    Args:
        name: Scenario value for name.
        start: Scenario value for start.
        count: Scenario value for count.
    """
    # Preserve the print report behavior used by this scenario.
    for row in range(start, start + count):
        print(f"{name} ROW {row:04d} │" + "─" * 68 + "│", flush=True)
    print("PROMPT> ", end="", flush=True)


def build_page(directory: Path, css: str | None) -> None:
    """Bundle the public production entry points and serve production styles.

    Args:
        directory: Scenario value for directory.
        css: Scenario value for css.
    """
    # Preserve the build page behavior used by this scenario.
    (directory / "public").symlink_to(LIVE / "public", target_is_directory=True)
    source = LIVE / "packages/client/src/localTerminal.ts"
    entry = directory / "entry.ts"
    entry.write_text(
        "import {initLocalTerminal, selectLocalTerminalBoundary} from "
        f"{json.dumps(str(source))};\n"
        'document.querySelectorAll("[data-boundary]").forEach((button) => {\n'
        '  button.addEventListener("click", () => {\n'
        "    selectLocalTerminalBoundary(Number(button.dataset.boundary));\n"
        "  });\n"
        "});\ninitLocalTerminal();\n"
    )
    subprocess.run(
        [
            str(LIVE / "node_modules/.bin/esbuild"),
            str(entry),
            "--bundle",
            f"--outfile={directory / 'terminal.js'}",
            "--platform=browser",
        ],
        check=True,
        cwd=LIVE,
    )
    stylesheet = Path(css) if css else LIVE / "public/css/local-terminal.css"
    (directory / "terminal.css").write_text(stylesheet.read_text())
    (directory / "index.html").write_text(
        "<!doctype html><html><head><title>Isolated terminal fixture</title>"
        '<link rel="icon" href="data:,">'
        '<link rel="stylesheet" href="/public/css/lib/alpha.css">'
        '<link rel="stylesheet" href="/public/css/lib/xterm.css">'
        '<link rel="stylesheet" href="/terminal.css"></head><body>'
        '<nav><button data-boundary="0">Select A</button>'
        '<button data-boundary="1">Select B</button></nav>'
        '<script src="/terminal.js"></script></body></html>'
    )


class FixtureHandler(SimpleHTTPRequestHandler):
    """Serve the isolated page and accept deterministic session output requests."""

    def do_GET(self) -> None:
        """Route the bridge join redirect to this fixture's only page."""
        # Preserve the do GET behavior used by this scenario.
        if self.path.startswith("/join/"):
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        """Queue a request through files owned exclusively by this fixture."""
        # Preserve the do POST behavior used by this scenario.
        action = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if action["type"] == "reset":
            restart_sessions(self.server.terminal, Path(self.directory))
            self.server.sequences.clear()
            self.send_response(200)
            self.end_headers()
            return
        name = action.pop("session")
        sequence = self.server.sequences.get(name, 0)
        self.server.sequences[name] = sequence + 1
        request = Path(self.directory) / f"{name}-{sequence}.json"
        request.write_text(json.dumps(action))
        deadline = time.monotonic() + 5
        while not request.with_suffix(".done").exists():
            if time.monotonic() > deadline:
                self.send_error(504)
                return
            time.sleep(0.01)
        payload = request.with_suffix(".done").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        # Preserve the log message behavior used by this scenario.
        """Suppress routine fixture HTTP access messages.

        Args:
            format: Scenario value for format.
            args: Positional values forwarded by the caller.
        """


def restart_sessions(
    terminal: BrowserTerminal, directory: Path, *, startup: bool = False
) -> None:
    """Replace only this fixture's sessions and clear their control requests.

    Args:
        terminal: Scenario value for terminal.
        directory: Scenario value for directory.
        startup: Scenario value for startup.
    """
    # Preserve the restart sessions behavior used by this scenario.
    terminal.reset_sessions()
    for request in directory.glob("*-*.*"):
        if request.suffix in {".json", ".done"}:
            request.unlink()
    for session, name in [(0, "A"), (1, "B"), ("worker", "WORKER")]:
        if startup:
            terminal.start_session(session, ("printf", f"{name}-ready\\n"))
            continue
        terminal.start_session(
            session,
            (
                sys.executable,
                str(Path(__file__).resolve()),
                "--producer",
                str(directory),
                name,
            ),
        )


def run_fixture(options: argparse.Namespace) -> None:
    """Own the HTTP server, terminal sessions, browser process, and cleanup.

    Args:
        options: Scenario value for options.
    """
    # Preserve the run fixture behavior used by this scenario.
    options.artifacts.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="terminal-browser-") as temporary:
        directory = Path(temporary)
        build_page(directory, options.css)
        os.environ["ZDOTDIR"] = str(directory)
        os.environ["SHELL"] = "/bin/zsh"
        (directory / ".zshrc").write_text("PROMPT='fixture> '\nRPROMPT=''\n")
        handler = functools.partial(FixtureHandler, directory=str(directory))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.sequences = {}
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with BrowserTerminal(repository_root=directory, profiler=True) as terminal:
                server.terminal = terminal
                restart_sessions(terminal, directory, startup=options.case == "startup")
                target = f"http://127.0.0.1:{server.server_port}/join/fixture"
                launch = terminal.launch_url(target)
                subprocess.run(
                    [
                        "node",
                        str(Path(__file__).with_name("terminal_browser_checks.mjs")),
                        launch,
                        str(options.artifacts),
                        options.case,
                    ],
                    check=True,
                    cwd=ROOT,
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def main() -> None:
    """Parse the standalone smoke runner or child report producer arguments."""
    # Preserve the main behavior used by this scenario.
    if len(sys.argv) > 1 and sys.argv[1] == "--producer":
        producer(Path(sys.argv[2]), sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--css", help="Original production CSS for before evidence")
    parser.add_argument(
        "--case",
        choices=[
            "geometry",
            "viewport",
            "movement",
            "wrapping",
            "startup",
            "hover",
            "all",
        ],
        default="all",
    )
    run_fixture(parser.parse_args())


if __name__ == "__main__":
    main()
