from __future__ import annotations

from hanabi_live.doctor import check_hanabi_live_stack, run_doctor


def test_doctor_fails_fast_when_seeded_layout_check_fails() -> None:
    """Verify doctor fails fast when seeded layout check fails using the scenario doubles.
    """
    # Exercise the doctor fails fast when seeded layout check fails scenario and check its
    # observable outcome.
    calls: list[str] = []

    def failing_layout(seed: int) -> object:
        """Exercise failing layout at the test boundary.

        Args:
            seed: Scenario value for seed.
        """
        # Preserve the failing layout behavior used by this scenario.
        calls.append(f"layout:{seed}")
        raise RuntimeError("seat_order missing")

    def source_classifier() -> tuple[str, str]:
        """Exercise source classifier at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the source classifier behavior used by this scenario.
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
    """Verify doctor reports jaxmarl source after seeded layout check using the scenario doubles.
    """
    # Exercise the doctor reports jaxmarl source after seeded layout check scenario and
    # check its observable outcome.
    calls: list[str] = []

    def passing_layout(seed: int) -> object:
        """Exercise passing layout at the test boundary.

        Args:
            seed: Scenario value for seed.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the passing layout behavior used by this scenario.
        calls.append(f"layout:{seed}")
        return object()

    def source_classifier() -> tuple[str, str]:
        """Exercise source classifier at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the source classifier behavior used by this scenario.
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
    """Verify doctor reports reachable hanabi live stack after jaxmarl source using the scenario doubles.
    """
    # Exercise the doctor reports reachable hanabi live stack after jaxmarl source scenario
    # and check its observable outcome.
    calls: list[str] = []

    def passing_layout(seed: int) -> object:
        """Exercise passing layout at the test boundary.

        Args:
            seed: Scenario value for seed.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the passing layout behavior used by this scenario.
        calls.append(f"layout:{seed}")
        return object()

    def source_classifier() -> tuple[str, str]:
        """Exercise source classifier at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the source classifier behavior used by this scenario.
        calls.append("source")
        return "installed-package", "/venv/site-packages/jaxmarl/__init__.py"

    def stack_checker() -> tuple[bool, str]:
        """Exercise stack checker at the test boundary.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the stack checker behavior used by this scenario.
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
    """Verify doctor reports unreachable hanabi live stack using the scenario doubles.
    """
    # Exercise the doctor reports unreachable hanabi live stack scenario and check its
    # observable outcome.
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
    """Verify hanabi live stack check uses configured host port using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the hanabi live stack check uses configured host port scenario and check its
    # observable outcome.
    seen_urls: list[str] = []

    class Response:
        status = 200

        def __enter__(self):
            """Exercise enter at the test boundary.

            Returns:
                The value expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            """Exercise exit at the test boundary.

            Args:
                exc_type: Scenario value for exc type.
                exc_value: Scenario value for exc value.
                traceback: Scenario value for traceback.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

    def urlopen(url: str, *, timeout: int) -> Response:
        """Exercise urlopen at the test boundary.

        Args:
            url: Scenario value for url.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the urlopen behavior used by this scenario.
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
    """Verify hanabi live stack check uses default port when env is empty using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the hanabi live stack check uses default port when env is empty scenario and
    # check its observable outcome.
    seen_urls: list[str] = []

    class Response:
        status = 200

        def __enter__(self):
            """Exercise enter at the test boundary.

            Returns:
                The value expected by this scenario's caller.
            """
            # Supply the deterministic response expected at this test boundary.
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            """Exercise exit at the test boundary.

            Args:
                exc_type: Scenario value for exc type.
                exc_value: Scenario value for exc value.
                traceback: Scenario value for traceback.
            """
            # Supply the deterministic response expected at this test boundary.
            return None

    def urlopen(url: str, *, timeout: int) -> Response:
        """Exercise urlopen at the test boundary.

        Args:
            url: Scenario value for url.
            timeout: Scenario value for timeout.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the urlopen behavior used by this scenario.
        seen_urls.append(url)
        return Response()

    monkeypatch.setenv("HANABI_LIVE_PORT", "")
    monkeypatch.setattr("hanabi_live.doctor.request.urlopen", urlopen)

    assert check_hanabi_live_stack() == (True, "http://127.0.0.1:1212")
    assert seen_urls == ["http://127.0.0.1:1212"]
