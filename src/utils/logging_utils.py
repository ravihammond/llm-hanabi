from __future__ import annotations

import logging
import multiprocessing as mp
import sys
import re
from logging.handlers import (
    QueueHandler,
    QueueListener,
    RotatingFileHandler,
)
from pathlib import Path
from typing import Any, Mapping, Sequence, List

from colorlog import ColoredFormatter
from colorlog.escape_codes import escape_codes as _escape_codes

# __all__: List[str] = [
#     "setup_logging",
#     "build_summary_queue_handler",
#     "build_per_game_handler",
#     "PprintColorFormatter",
# ]

_COLOUR_ENABLED = True
_BaseFormatter = ColoredFormatter

_DEFAULT_COLOURS: dict[str, str] = {
    "DEBUG": "cyan",
    "INFO": "green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "red,bg_white",
}

NOISY_LIBS: set[str] = {"httpx", "httpcore", "jax", "jaxlib", "jaxmarl", "LiteLLM", "litellm"}

_internal_logger = logging.getLogger(__name__)

_ANSI_ESCAPE_REGEX = re.compile(r"\x1b\[[0-?]*m")


def _strip_ansi_codes(text: str) -> str:
    return _ANSI_ESCAPE_REGEX.sub("", text)


class PlainFileFormatter(logging.Formatter):
    """Formatter for *file* handlers – strips ANSI colour codes."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        formatted_message = super().format(record)
        return _strip_ansi_codes(formatted_message)


class StreamToLogger:
    """Redirect `sys.stderr` to the logging system."""

    def __init__(self, logger: logging.Logger, log_level: int = logging.ERROR):
        self.logger = logger
        self.log_level = log_level

    def write(self, buf: str) -> None:  # noqa: D401
        for line in buf.rstrip().splitlines():
            self.logger.log(self.log_level, line.rstrip())

    def flush(self) -> None:  # noqa: D401
        pass  # pragma: no cover – required for the file‑like interface


class PprintColorFormatter(_BaseFormatter):
    """Colourised formatter that pretty‑prints collections."""

    def __init__(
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
    ) -> None:  # noqa: D401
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

    # Override `format` and `formatException` exactly as in the previous version
    def formatException(self, exc_info):  # noqa: D401
        traceback_text = super().formatException(exc_info)
        red = _escape_codes["red"] if _COLOUR_ENABLED else ""
        reset = _escape_codes["reset"] if _COLOUR_ENABLED else ""
        return f"{red}{traceback_text}{reset}"

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        orig_msg, orig_args = record.msg, record.args
        try:
            if isinstance(orig_msg, (dict, list, tuple, set)):
                record.msg = "\n" + self._pformat(orig_msg)
                record.args = ()
            elif record.args:
                record.args = self._pretty_args(record.args)
            return super().format(record)
        finally:
            record.msg, record.args = orig_msg, orig_args

    def _pretty_args(self, args: Any) -> Any:
        if isinstance(args, Mapping):
            return "\n" + self._pformat(args)
        if isinstance(args, Sequence) and not isinstance(args, (str, bytes)):
            return tuple("\n" + self._pformat(a) if isinstance(a, (dict, list, tuple, set)) else a for a in args)
        return args


class ExcludeLibrariesFilter(logging.Filter):
    """Filter that rejects records coming from selected top-level logger names."""
    def __init__(self, noisy_libs: set[str]):
        super().__init__()
        self._noisy = tuple(noisy_libs)  # make it hashable / iterable

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D401
        # Keep the record only if its logger is NOT in the banned list
        top_name = record.name.split(".", 1)[0]
        return top_name not in self._noisy


# class SummaryFilter(logging.Filter):
#     """Accept ONLY records that were flagged as summary=True."""
#     def filter(self, record: logging.LogRecord) -> bool:   # noqa: D401
#         return getattr(record, "summary", False)
#
#
# class GameFilter(logging.Filter):
#     """Accept ONLY records that are NOT flagged as summary."""
#     def filter(self, record: logging.LogRecord) -> bool:   # noqa: D401
#         return not getattr(record, "summary", False)


def setup_logging(level: int | str = logging.INFO, *, log_file_path: Path | None = None) -> None:
    """Configure root logger with coloured console + optional file handler."""

    timestamp = "%(asctime)s"
    lvl_plain = "%(levelname)-8s"
    lvl_colour = "%(log_color)s%(levelname)-8s%(reset)s" if _COLOUR_ENABLED else lvl_plain

    console_fmt = f"{timestamp} [{lvl_colour}] %(name)s: %(message)s"
    file_fmt = f"{timestamp} [{lvl_plain}] %(name)s: %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(PprintColorFormatter(fmt=console_fmt, datefmt=date_fmt, style="%"))
    console_handler.addFilter(ExcludeLibrariesFilter(NOISY_LIBS))
    # console_handler.addFilter(SummaryFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(console_handler)

    if log_file_path is not None:
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(PlainFileFormatter(fmt=file_fmt, datefmt=date_fmt, style="%"))
        file_handler.addFilter(ExcludeLibrariesFilter(NOISY_LIBS))
        # file_handler.addFilter(SummaryFilter())
        root.addHandler(file_handler)
        _internal_logger.debug("File logging enabled at: %s", log_file_path)

    root.setLevel(level)

    for name in NOISY_LIBS:
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)
        logger.propagate = False

    # Redirect stderr so that *anything* written there ends up in the logs
    sys.stderr = StreamToLogger(logging.getLogger("stderr"), logging.ERROR)
    sys.excepthook = lambda et, ev, tb: root.critical("Unhandled exception", exc_info=(et, ev, tb))


def build_summary_queue_handler(queue: mp.Queue, level: int = logging.INFO) -> None:
    """Attach a :class:`QueueHandler` to *root* inside a worker process."""
    root = logging.getLogger()
    queue_handler = QueueHandler(queue)
    queue_handler.setLevel(level)
    root.addHandler(queue_handler)

    for name in NOISY_LIBS:
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)
        logger.propagate = False

def build_per_game_handler(game_idx: int, args, run_id: str) -> RotatingFileHandler:
    """
    Create and return a RotatingFileHandler that writes all log records for
    *one* game to:
        <output_dir>/<run_group>/<run_id>/games/game_XXXX/game.log

    The handler:
      • is set to DEBUG level so it captures everything
      • rolls over at 5 MB, keeping three backups
      • uses PlainFileFormatter so ANSI colour codes are stripped
    """
    game_dir = (
        Path(args.output_dir)
        / args.run_group
        / run_id
        / "games"
        / f"game_{game_idx:04d}"
    )
    game_dir.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        game_dir / "game.log",
        mode="w",
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
        delay=True,
    )
    handler.setLevel(logging.DEBUG)
    # handler.addFilter(GameFilter())

    formatter = PlainFileFormatter(
        fmt="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        style="%",
    )
    handler.setFormatter(formatter)
    handler.addFilter(ExcludeLibrariesFilter(NOISY_LIBS))

    return handler

