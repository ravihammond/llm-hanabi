# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Expose profiler settings and argument parsing from the command package.

Expose ProfilerConfig and parse_args at their existing import paths. Both
come from obl.obl_train.hsm_profiler.configuration, so the command and
calculation code use the same settings.
"""

from obl.obl_train.hsm_profiler import configuration

# Preserve the existing import surface for callers.
ProfilerConfig = configuration.ProfilerConfig
parse_args = configuration.parse_args

__all__ = ["ProfilerConfig", "parse_args"]
