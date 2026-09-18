# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Expose terminal output from the shared profiler command package.

Expose present from obl.obl_train.hsm_profiler.terminal at its existing import
path. The command package handles terminal output for both standalone
reports and saved sessions.
"""

from obl.obl_train.hsm_profiler import terminal

# Preserve the existing import surface for callers.
present = terminal.present

__all__ = ["present"]
