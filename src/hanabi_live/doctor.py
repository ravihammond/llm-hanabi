from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from hanabi_live.adapters.jaxmarl_layout import (
    classify_jaxmarl_source,
    resolve_seeded_initial_layout,
)


@dataclass(frozen=True)
class DoctorResult:
    """Result from hanabi-live doctor checks."""

    ok: bool
    lines: list[str]


def run_doctor(
    *,
    layout_resolver: Callable[[int], object] | None = None,
    source_classifier: Callable[[], tuple[str, str]] = classify_jaxmarl_source,
) -> DoctorResult:
    """Run doctor checks in invariant-first order."""

    lines = ["seeded-layout: checking"]
    resolver = layout_resolver or (
        lambda seed: resolve_seeded_initial_layout(seed, num_players=2)
    )
    try:
        resolver(0)
    except Exception as exc:
        lines.append(f"seeded-layout: failed: {exc}")
        return DoctorResult(ok=False, lines=lines)

    lines.append("seeded-layout: ok")
    source_kind, source_path = source_classifier()
    lines.append(f"jaxmarl-source: {source_kind} ({source_path})")
    lines.append("environment-checks: skipped in scaffold slice")
    return DoctorResult(ok=True, lines=lines)
