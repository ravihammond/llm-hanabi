"""
conventions/utils.py

Factory utilities that construct the convention verifier from config.

In the new system:
- You almost always want ConventionLibraryVerifier, because it supports
  unions-of-atoms per convention_index and routing via @register_convention.
"""

from __future__ import annotations

from typing import Any, List, Tuple

from omegaconf import DictConfig

from conventions.base import BaseConventionVerifier
from conventions.library import ConventionLibraryVerifier


def _stringify_atom(atom: Any) -> str:
    """Human-friendly label for one atom."""
    if isinstance(atom, str):
        return atom
    if isinstance(atom, (list, tuple)):
        # Unit atom: ["C","R","P",4] -> "CRP4"
        if len(atom) >= 4 and isinstance(atom[0], str) and atom[0] in ("C", "R"):
            return f"{atom[0]}{atom[1]}{atom[2]}{atom[3]}"
        # Typed atom: ["chop", ...]
        if len(atom) >= 1 and isinstance(atom[0], str):
            return str(atom[0])
        return str(list(atom))
    return str(atom)


def get_verifier(config: DictConfig) -> Tuple[BaseConventionVerifier, List[str]]:
    """
    Constructs the verifier and convention string labels.

    Expected config
    ---------------
    CONVENTIONS: list[list[atom]]
      where atom is one of:
        - unit atom: ["C","R","P",4]
        - bare type: "chop"
        - typed atom: ["chop", payload]

    Returns
    -------
    verifier:
        ConventionLibraryVerifier instance.
    convention_strs:
        One label per top-level convention index.
    """
    conventions = config.get("CONVENTIONS", None)
    if conventions is None:
        raise ValueError("config must contain CONVENTIONS.")
    if not isinstance(conventions, list) or len(conventions) == 0:
        raise ValueError("CONVENTIONS must be a non-empty list.")

    verifier = ConventionLibraryVerifier(conventions=conventions, package_name="conventions")

    # One string per top-level convention entry.
    convention_strs: List[str] = []
    for entry in conventions:
        if not isinstance(entry, list):
            raise ValueError("Each CONVENTIONS entry must be a list of atoms.")
        atom_strs = [_stringify_atom(a) for a in entry]
        convention_strs.append("|".join(atom_strs))

    return verifier, convention_strs


# from typing import List, Tuple
# from omegaconf import DictConfig
#
# from conventions.base import BaseConventionVerifier
# from conventions.unit import UnitConventionVerifier
# from conventions.chop import ChopConventionVerifier
#
#
# def get_convention_str(verifier_type: str, convention) -> str:
#     """
#     Human-readable string label per convention, used for logging and run naming.
#     """
#     if verifier_type == "unit":
#         # convention is like [C, R, P, ...] in your JSON
#         return f"{convention[0]}{convention[1]}{convention[2]}{convention[3]}"
#     elif verifier_type == "llm-C0P4-1":
#         return "llm-C0P4-1"
#     elif "h-group" in verifier_type:
#         # you can make this more detailed if your config encodes variants
#         return str(convention)
#     else:
#         return str(convention)
#
#
# def get_verifier(config: DictConfig) -> Tuple[BaseConventionVerifier, List[str]]:
#     """
#     Returns:
#       verifier: an *indexed* verifier that accepts convention_index=...
#       convention_strs: list[str] aligned with config["CONVENTIONS"]
#     """
#     verifier_type = config.get("VERIFIER_TYPE", "unit")
#
#     conventions = config.get("CONVENTIONS", [])
#     if not isinstance(conventions, list) or len(conventions) == 0:
#         raise ValueError("config['CONVENTIONS'] must be a non-empty list")
#
#     # --- UNIT (your main multi-convention case) -------------------------------
#     if verifier_type == "unit":
#         verifier = UnitConventionVerifier(conventions)
#         convention_strs = [get_convention_str(verifier_type, c) for c in conventions]
#         return verifier, convention_strs
#
#     # --- h-group (example: select Chop based on convention entries) -----------
#     if "h-group" in verifier_type:
#         verifiers = []
#         convention_strs = []
#
#         for c in conventions:
#             # Your old code: `if "chop" in convention:`
#             # Make robust even if c is not a string:
#             if "chop" in str(c).lower():
#                 verifiers.append(ChopConventionVerifier())
#                 convention_strs.append("Chop")
#
#         if len(verifiers) == 0:
#             raise ValueError(
#                 f"VERIFIER_TYPE={verifier_type} but no supported conventions found in CONVENTIONS={conventions}"
#             )
#
#         verifier = UnitConventionVerifier(verifiers)
#         return verifier, convention_strs
#
#     raise ValueError(f"Invalid verifier type: {verifier_type}")
