"""Compatibility shim for adaptive constraint helpers.

Canonical adaptive constrained RL/controller code lives in
``constraints.adaptive``. This module remains only to avoid breaking older
imports during the Issue #32 transition. Removal path: delete this module once
external callers have had one follow-up release cycle to migrate to
``constraints.adaptive``.
"""

from rl.constraints.adaptive import *  # noqa: F401,F403
