from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable
from urllib import error, request


@dataclass(frozen=True)
class DoctorResult:
    """Result from hanabi-live doctor checks."""

    ok: bool
    lines: list[str]


def run_doctor(
    *,
    layout_resolver: Callable[[int], object] | None = None,
    source_classifier: Callable[[], tuple[str, str]] | None = None,
    stack_checker: Callable[[], tuple[bool, str]] | None = None,
) -> DoctorResult:
    """Run doctor checks in invariant-first order."""

    lines = ["seeded-layout: checking"]
    resolver = layout_resolver or _resolve_doctor_seeded_layout
    try:
        resolver(0)
    except Exception as exc:
        lines.append(f"seeded-layout: failed: {exc}")
        return DoctorResult(ok=False, lines=lines)

    lines.append("seeded-layout: ok")
    classifier = source_classifier or _classify_jaxmarl_source
    source_kind, source_path = classifier()
    lines.append(f"jaxmarl-source: {source_kind} ({source_path})")
    if stack_checker is None:
        lines.append("hanabi-live-stack: skipped")
        return DoctorResult(ok=True, lines=lines)

    stack_ok, stack_url = stack_checker()
    if not stack_ok:
        lines.append(f"hanabi-live-stack: unreachable ({stack_url})")
        return DoctorResult(ok=False, lines=lines)

    lines.append(f"hanabi-live-stack: reachable ({stack_url})")
    return DoctorResult(ok=True, lines=lines)


def _resolve_doctor_seeded_layout(seed: int) -> object:
    from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout

    return resolve_seeded_initial_layout(seed, num_players=2)


def _classify_jaxmarl_source() -> tuple[str, str]:
    from hanabi_live.adapters.jaxmarl_layout import classify_jaxmarl_source

    return classify_jaxmarl_source()


def check_hanabi_live_stack() -> tuple[bool, str]:
    """Return whether the vanilla Hanabi.live browser stack is reachable."""

    port = os.environ.get("HANABI_LIVE_PORT") or "1212"
    url = f"http://127.0.0.1:{port}"
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200, url
    except (error.URLError, TimeoutError):
        return False, url
