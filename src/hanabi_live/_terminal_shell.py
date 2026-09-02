"""Child entry point for a browser-terminal login shell."""

from __future__ import annotations

import fcntl
import os
import sys
import termios
from pathlib import Path
from typing import NoReturn


def main() -> NoReturn:
    """Enter the repository and replace this process with the login shell."""

    repository_root, shell = sys.argv[1:]
    os.chdir(repository_root)
    # macOS requires explicit terminal acquisition after the spawn file actions.
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    login_name = f"-{Path(shell).name}"
    os.execvpe(shell, [login_name], os.environ)


if __name__ == "__main__":
    main()
