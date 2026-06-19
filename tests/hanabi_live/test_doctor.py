from __future__ import annotations

from hanabi_live.doctor import check_hanabi_live_stack, run_doctor


def test_doctor_fails_fast_when_seeded_layout_check_fails() -> None:
    calls: list[str] = []

    def failing_layout(seed: int) -> object:
        calls.append(f"layout:{seed}")
        raise RuntimeError("seat_order missing")

    def source_classifier() -> tuple[str, str]:
        calls.append("source")
        return "installed-package", "/tmp/jaxmarl"

    result = run_doctor(
        layout_resolver=failing_layout, source_classifier=source_classifier
    )

    assert result.ok is False
    assert calls == ["layout:0"]
    assert result.lines == [
        "seeded-layout: checking",
        "seeded-layout: failed: seat_order missing",
    ]


def test_doctor_reports_jaxmarl_source_after_seeded_layout_check() -> None:
    calls: list[str] = []

    def passing_layout(seed: int) -> object:
        calls.append(f"layout:{seed}")
        return object()

    def source_classifier() -> tuple[str, str]:
        calls.append("source")
        return "installed-package", "/venv/site-packages/jaxmarl/__init__.py"

    result = run_doctor(
        layout_resolver=passing_layout, source_classifier=source_classifier
    )

    assert result.ok is True
    assert calls == ["layout:0", "source"]
    assert result.lines == [
        "seeded-layout: checking",
        "seeded-layout: ok",
        "jaxmarl-source: installed-package (/venv/site-packages/jaxmarl/__init__.py)",
        "hanabi-live-stack: skipped",
    ]


def test_doctor_reports_reachable_hanabi_live_stack_after_jaxmarl_source() -> None:
    calls: list[str] = []

    def passing_layout(seed: int) -> object:
        calls.append(f"layout:{seed}")
        return object()

    def source_classifier() -> tuple[str, str]:
        calls.append("source")
        return "installed-package", "/venv/site-packages/jaxmarl/__init__.py"

    def stack_checker() -> tuple[bool, str]:
        calls.append("stack")
        return True, "http://127.0.0.1:1212"

    result = run_doctor(
        layout_resolver=passing_layout,
        source_classifier=source_classifier,
        stack_checker=stack_checker,
    )

    assert result.ok is True
    assert calls == ["layout:0", "source", "stack"]
    assert result.lines == [
        "seeded-layout: checking",
        "seeded-layout: ok",
        "jaxmarl-source: installed-package (/venv/site-packages/jaxmarl/__init__.py)",
        "hanabi-live-stack: reachable (http://127.0.0.1:1212)",
    ]


def test_doctor_reports_unreachable_hanabi_live_stack() -> None:
    result = run_doctor(
        layout_resolver=lambda seed: object(),
        source_classifier=lambda: ("installed-package", "/tmp/jaxmarl"),
        stack_checker=lambda: (False, "http://127.0.0.1:1212"),
    )

    assert result.ok is False
    assert result.lines == [
        "seeded-layout: checking",
        "seeded-layout: ok",
        "jaxmarl-source: installed-package (/tmp/jaxmarl)",
        "hanabi-live-stack: unreachable (http://127.0.0.1:1212)",
    ]


def test_hanabi_live_stack_check_uses_configured_host_port(
    monkeypatch,
) -> None:
    seen_urls: list[str] = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            return None

    def urlopen(url: str, *, timeout: int) -> Response:
        seen_urls.append(url)
        assert timeout == 10
        return Response()

    monkeypatch.setenv("HANABI_LIVE_PORT", "1313")
    monkeypatch.setattr("hanabi_live.doctor.request.urlopen", urlopen)

    assert check_hanabi_live_stack() == (True, "http://127.0.0.1:1313")
    assert seen_urls == ["http://127.0.0.1:1313"]


def test_hanabi_live_stack_check_uses_default_port_when_env_is_empty(
    monkeypatch,
) -> None:
    seen_urls: list[str] = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            return None

    def urlopen(url: str, *, timeout: int) -> Response:
        seen_urls.append(url)
        return Response()

    monkeypatch.setenv("HANABI_LIVE_PORT", "")
    monkeypatch.setattr("hanabi_live.doctor.request.urlopen", urlopen)

    assert check_hanabi_live_stack() == (True, "http://127.0.0.1:1212")
    assert seen_urls == ["http://127.0.0.1:1212"]
