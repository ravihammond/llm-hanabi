"""
conventions/registry.py

A lightweight registry + decorator system for convention implementations.

Goal
----
You can add a new convention type by creating a new file in conventions/
and decorating a BaseConventionVerifier subclass:

    @register_convention("my_convention")
    class MyConventionVerifier(BaseConventionVerifier):
        ...

No other code changes are needed.

How it works
------------
- The decorator stores the class in a global dictionary.
- The library verifier calls `import_all_convention_modules()` which uses:
  - pkgutil.iter_modules to discover modules in this package
  - importlib.import_module to import them (triggering decorator side-effects)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type

import importlib
import pkgutil

# Global registry: convention name -> verifier class
_CONVENTION_REGISTRY: Dict[str, Type[Any]] = {}

# Cache so we only auto-import once.
_IMPORTED_ALL_MODULES: bool = False


def register_convention(name: str) -> Callable[[Type[Any]], Type[Any]]:
    """
    Class decorator to register a convention implementation.

    Parameters
    ----------
    name:
        String key that can appear in your CONVENTIONS JSON (e.g. "chop").

    Returns
    -------
    decorator:
        A decorator that registers the class in the global registry.
    """

    def decorator(cls: Type[Any]) -> Type[Any]:
        key = str(name).strip()
        if key == "":
            raise ValueError("Convention name must be a non-empty string.")
        if key in _CONVENTION_REGISTRY:
            raise ValueError(
                f"Convention '{key}' is already registered by {_CONVENTION_REGISTRY[key]}."
            )
        _CONVENTION_REGISTRY[key] = cls
        # Optional: store the name on the class for debugging/logging.
        setattr(cls, "CONVENTION_NAME", key)
        return cls

    return decorator


def get_convention_registry() -> Dict[str, Type[Any]]:
    """Returns the global registry mapping convention-name -> verifier-class."""
    return dict(_CONVENTION_REGISTRY)


def import_all_convention_modules(package_name: str) -> None:
    """
    Imports every module inside the given package to trigger registration.

    This is what makes the "drop in a new file and it works" workflow possible.

    Notes
    -----
    - Uses pkgutil.iter_modules to enumerate modules in the package path.
    - Uses importlib.import_module to import them.
    - Skips infrastructure modules to avoid import cycles.
    """
    global _IMPORTED_ALL_MODULES
    if _IMPORTED_ALL_MODULES:
        return

    pkg = importlib.import_module(package_name)
    if not hasattr(pkg, "__path__"):
        # Not a package (shouldn't happen for conventions/).
        _IMPORTED_ALL_MODULES = True
        return

    skip = {
        "__init__",
        "base",
        "utils",
        "registry",
        "library",
    }

    for modinfo in pkgutil.iter_modules(pkg.__path__):
        if modinfo.ispkg:
            continue
        if modinfo.name in skip:
            continue
        importlib.import_module(f"{package_name}.{modinfo.name}")

    _IMPORTED_ALL_MODULES = True


