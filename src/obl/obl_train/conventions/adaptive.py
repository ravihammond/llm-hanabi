"""Compatibility shim for adaptive constraint helpers.

Canonical adaptive constrained RL/controller code lives in
``constraints.adaptive``. This module remains only to avoid breaking older
imports while callers migrate.
"""

from constraints.adaptive import *  # noqa: F401,F403
