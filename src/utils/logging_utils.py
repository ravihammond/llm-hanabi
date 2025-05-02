# -*- coding: utf-8 -*-
"""Colourful, pretty-printed logging utilities.

This module installs a console handler on the *root* logger via
:func:`setup_logging`.  The handler

* colours the level field when **colourlog** is available; and
* pretty-prints any ``dict``, ``list``, ``tuple`` or ``set`` that appears
  either in the *message object itself* or in *format-string arguments*.
  Should an exception be logged, the entire traceback block is rendered
  in red for immediate visibility.

Example:
    >>> import logging
    >>> from utils.logging_utils import setup_logging
    >>> setup_logging(logging.DEBUG)
    >>> log = logging.getLogger(__name__)
    >>> log.info("Run configuration: %s",
    ...          {"epochs": 20, "batch_size": 128})
    2025-05-01 14:44:29 [INFO    ] example                   :
    Run configuration:
    { 'batch_size': 128,
      'epochs': 20}
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Mapping, Sequence

try:
    from colorlog import ColoredFormatter
    from colorlog.escape_codes import escape_codes as _escape_codes

    _COLOUR_ENABLED = True
    _BaseFormatter = ColoredFormatter
except ImportError:  # pragma: no cover – minimal environments
    _COLOUR_ENABLED = False
    _BaseFormatter = logging.Formatter
    _escape_codes: dict[str, str] = {  # type: ignore[assignment]
        "red": "\033[31m",
        "reset": "\033[0m",
    }

_DEFAULT_COLOURS: dict[str, str] = {
    "DEBUG": "cyan",
    "INFO": "green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "red,bg_white",
}

_internal_logger = logging.getLogger(__name__)


class PprintColorFormatter(_BaseFormatter):
    """Formatter that combines ANSI colour and collection pretty-printing."""

    def __init__(  # noqa: D401
        self,
        fmt: str | None,
        datefmt: str | None,
        *,
        style: str = "%",
        pp_indent: int = 2,
        pp_width: int = 80,
        log_colors: Mapping[str, str] | None = None,
        reset: bool = True,
        secondary_log_colors: Mapping[str, str] | None = None,
        **kwargs,
    ) -> None:
        """Initialise the formatter.

        Args:
            fmt: Log-record format string.
            datefmt: Date-time format string.
            style: Format-string style (``%``, ``{``, or ``$``).
            pp_indent: Indentation level for :pyfunc:`pprint.pformat`.
            pp_width: Maximum line width for :pyfunc:`pprint.pformat`.
            log_colors: Mapping from level name to colour (colourlog only).
            reset: Whether to reset colours after each record (colourlog only).
            secondary_log_colors: Additional colour mappings (colourlog only).
            **kwargs: Extra keyword arguments forwarded to the parent formatter.
        """
        import inspect
        import pprint

        init_kwargs: dict[str, Any] = {
            "fmt": fmt,
            "datefmt": datefmt,
            "style": style,
        }

        if _COLOUR_ENABLED and inspect.isclass(_BaseFormatter) and issubclass(
            _BaseFormatter, ColoredFormatter
        ):
            init_kwargs.update(
                {
                    "log_colors": log_colors or _DEFAULT_COLOURS,
                    "reset": reset,
                    "secondary_log_colors": secondary_log_colors or {},
                }
            )

        init_kwargs.update(kwargs)
        super().__init__(**init_kwargs)

        self._pformat = pprint.PrettyPrinter(
            indent=pp_indent,
            width=pp_width,
            compact=False,
            sort_dicts=False,
        ).pformat

    def formatException(
        self,
        exc_info: tuple[type[BaseException], BaseException, Any],
    ) -> str:  # noqa: D401
        """Return the traceback coloured entirely in red.

        Args:
            exc_info: Exception tuple as produced by :pyfunc:`sys.exc_info`.

        Returns:
            An ANSI-coloured traceback string.
        """
        traceback_text = super().formatException(exc_info)
        red = _escape_codes["red"] if _COLOUR_ENABLED else "\033[31m"
        reset = _escape_codes["reset"] if _COLOUR_ENABLED else "\033[0m"
        return f"{red}{traceback_text}{reset}"

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        """Return the formatted log-record string.

        Args:
            record: The :class:`logging.LogRecord` being formatted.

        Returns:
            The fully formatted message string with collections pretty-printed
            and colours applied where supported.
        """
        orig_msg, orig_args = record.msg, record.args

        try:
            if isinstance(orig_msg, (dict, list, tuple, set)):
                record.msg = "\n" + self._pformat(orig_msg)
                record.args = ()
            elif record.args:
                record.args = self._pretty_args(record.args)

            return super().format(record)

        except Exception:  # pragma: no cover – formatting must never break
            _internal_logger.exception("Error while formatting log record.")
            fallback = logging.Formatter("%(levelname)s: %(message)s")
            return fallback.format(record)

        finally:
            record.msg, record.args = orig_msg, orig_args

    def _pretty_args(self, args: Any) -> Any:
        """Pretty-print collections contained in ``args``.

        Args:
            args: Either a mapping (single-argument style) or a tuple
                (positional-argument style) as produced by the logging module.

        Returns:
            The transformed structure with collections replaced by
            newline-prefixed pretty-print strings, or the original ``args`` if
            no transformation was required.
        """
        if isinstance(args, Mapping):
            return "\n" + self._pformat(args)

        if isinstance(args, Sequence) and not isinstance(args, (str, bytes)):
            transformed: list[Any] = []
            for arg in args:
                if isinstance(arg, (dict, list, tuple, set)):
                    transformed.append("\n" + self._pformat(arg))
                else:
                    transformed.append(arg)
            return tuple(transformed)

        return args


def setup_logging(level: int | str = logging.INFO) -> None:
    """Install a coloured, pretty-printing console handler on the root logger.

    Args:
        level: Minimum severity level that should appear in console output.
            May be an integer constant from :pymod:`logging` *or* its textual
            name (for example ``"DEBUG"``).

    Note:
        The function is idempotent: subsequent calls simply replace the existing
        console handler rather than adding duplicates.
    """
    timestamp = "%(asctime)s"
    levelname = "%(levelname)-8s"
    if _COLOUR_ENABLED:
        levelname = "%(log_color)s" + levelname + "%(reset)s"

    fmt = f"{timestamp} [{levelname}] %(name)s: %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    formatter = PprintColorFormatter(fmt=fmt, datefmt=date_fmt, style="%")

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(console_handler)
    root.setLevel(level)

    noisy_libs = {"LiteLLM", "httpx", "jax", "httpcore"}
    quiet_level = logging.CRITICAL if root.level > logging.DEBUG else logging.WARNING
    for name in noisy_libs:
        logging.getLogger(name).setLevel(quiet_level)

    if _COLOUR_ENABLED:
        _internal_logger.debug("colourlog detected – ANSI colours enabled.")
    else:
        _internal_logger.debug("colourlog not available – plain output in use.")

    _internal_logger.debug(
        "Logging initialised with root level %s.",
        logging.getLevelName(level),
    )

