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

__all__: List[str] = [
    "setup_logging",
    "build_summary_queue_handler",
    "build_per_game_logger",
    "PprintColorFormatter",
]

_COLOUR_ENABLED = True
_BaseFormatter = ColoredFormatter

_DEFAULT_COLOURS: dict[str, str] = {
    "DEBUG": "cyan",
    "INFO": "green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "red,bg_white",
}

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

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(console_handler)

    if log_file_path is not None:
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file_path, mode="a", encoding="utf-8")
        fh.setFormatter(PlainFileFormatter(fmt=file_fmt, datefmt=date_fmt, style="%"))
        root.addHandler(fh)
        _internal_logger.debug("File logging enabled at: %s", log_file_path)

    root.setLevel(level)

    # Silence noisy libraries unless we're in DEBUG
    noisy_libs = {"httpx", "jax", "httpcore", "LiteLLM"}
    quiet_level = logging.CRITICAL if root.level > logging.DEBUG else logging.WARNING
    for lib in noisy_libs:
        logging.getLogger(lib).setLevel(quiet_level)

    # Redirect stderr so that *anything* written there ends up in the logs
    sys.stderr = StreamToLogger(logging.getLogger("stderr"), logging.ERROR)
    sys.excepthook = lambda et, ev, tb: root.critical("Unhandled exception", exc_info=(et, ev, tb))


def build_summary_queue_handler(queue: mp.Queue, level: int = logging.INFO) -> None:
    """Attach a :class:`QueueHandler` to *root* inside a worker process."""
    root = logging.getLogger()
    qh = QueueHandler(queue)
    qh.setLevel(level)
    root.addHandler(qh)

def build_per_game_logger(game_idx: int, args, run_id: str) -> logging.Logger:
    game_dir = Path(args.output_dir) / args.run_group / run_id / "games" / f"game_{game_idx:04d}"
    game_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"game.{game_idx:04d}")
    logger.handlers.clear()                 # keep things idempotent
    logger.setLevel(logging.DEBUG)          # always accept DEBUG and above
    logger.propagate = False                # <-- crucial: avoid the QueueHandler on root

    fh = RotatingFileHandler(
        game_dir / "game.log",
        mode="w", maxBytes=5_000_000, backupCount=3, encoding="utf-8", delay=True
    )
    fh.setFormatter(PlainFileFormatter(
        fmt="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S", style="%"))
    logger.addHandler(fh)
    return logger            # return the *logger*, not the handler



# def build_per_game_logger(
#     game_idx: int,
#     args,
#     run_id: str,
#     *,
#     attach_to_root: bool = False,
# ) -> RotatingFileHandler:
#     """Create a **plain** (non‑ANSI) RotatingFileHandler for one game.
#
#     The handler writes to ``<output_dir>/<run_group>/<run_id>/games/game_XXXX/game.log``
#     and is returned so the caller can later close & remove it.
#     """
#     run_dir = Path(args.output_dir) / args.run_group / run_id
#     game_dir = run_dir / "games" / f"game_{game_idx:04d}"
#     game_dir.mkdir(parents=True, exist_ok=True)
#
#     fh = RotatingFileHandler(
#         game_dir / "game.log",
#         mode="a",
#         maxBytes=5_000_000,
#         backupCount=3,
#         encoding="utf-8",
#     )
#     fh.setLevel(logging.DEBUG)
#
#     # Use the *plain* formatter to avoid colour codes in log files
#     date_fmt = "%Y-%m-%d %H:%M:%S"
#     file_fmt = "%(" "asctime)s [%(levelname)-8s] %(name)s: %(message)s"
#     fh.setFormatter(PlainFileFormatter(fmt=file_fmt, datefmt=date_fmt, style="%"))
#
#     game_logger = logging.getLogger(f"hanabi.game.{game_idx:04d}")
#     game_logger.setLevel(logging.DEBUG)
#     game_logger.addHandler(fh)
#     game_logger.propagate = True  # bubble up (QueueHandler will forward)
#
#     if attach_to_root:
#         logging.getLogger().addHandler(fh)
#
#     return fh
#
