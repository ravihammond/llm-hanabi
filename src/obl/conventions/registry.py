# conventions/registry.py

from __future__ import annotations

from typing import Callable, Dict, Type, Any
import importlib
import pkgutil


# IMPORTANT: this dict must never be reassigned; only mutated in-place.
_CONVENTION_REGISTRY: Dict[str, Type[Any]] = {}


def register_convention(name: str) -> Callable[[Type[Any]], Type[Any]]:
    """
    Decorator used by convention implementations to register themselves.
    """
    def deco(cls: Type[Any]) -> Type[Any]:
        _CONVENTION_REGISTRY[name] = cls
        return cls
    return deco


def get_convention_registry() -> Dict[str, Type[Any]]:
    """
    Return the LIVE registry (not a copy).
    Tests rely on temporarily injecting dummy entries into this mapping.
    """
    return _CONVENTION_REGISTRY


def import_all_convention_modules(package_name: str = "conventions") -> None:
    """
    Import all modules in `package_name` so decorators run and populate the registry.

    CRITICAL: must NOT clear or reassign the registry dict, otherwise tests that
    temporarily inject entries (e.g. __test_*__) will break.
    """
    pkg = importlib.import_module(package_name)
    if not hasattr(pkg, "__path__"):
        return

    for _, modname, _ in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        importlib.import_module(modname)

