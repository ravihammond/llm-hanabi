import os
import sys
from types import FrameType
from typing import Any, Callable, List, Tuple

_NUM_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four",
    5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
    18: "eighteen", 19: "nineteen", 20: "twenty",
}


class bcolors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


def _build_logger(prefix: str, call_log: List[str]) -> Callable[[FrameType, str, Any], Callable]:
    """
    Factory that creates a profiling callback which records only calls
    from modules beginning with ``prefix``.  The callback appends a
    formatted string to ``call_log`` for each qualifying function entry.
    """
    def _logger(frame: FrameType, event: str, arg: Any):
        if event != "call":
            return _logger                             # keep tracing, ignore other events

        module_name = frame.f_globals.get("__name__", "")
        if not module_name.startswith(prefix):          # skip everything outside the target package
            return _logger

        code = frame.f_code
        call_log.append(
            f"{module_name}.{code.co_name} "
            f"({os.path.basename(code.co_filename)}:{code.co_firstlineno})"
        )
        return _logger

    return _logger


def capture_stack(func: Callable, /, *args: Any, **kwargs: Any, ) -> Any:
    """
    Call *func* with the supplied arguments **and print a call trace of
    every function executed inside the *jaxmarl* package**.

    Parameters
    ----------
    func : Callable
        The function whose execution is to be profiled.
    *args, **kwargs
        Positional and keyword arguments forwarded to *func*.

    Returns
    -------
    Any
        Whatever *func* itself returns.

    Notes
    -----
    • The profiling hook is enabled **only** for the duration of the call,
      so normal performance resumes immediately afterwards.  
    • JAX‑compiled sections (executed outside the CPython interpreter)
      naturally do not appear in this trace.
    """
    call_log: List[str] = []
    logger = _build_logger("jaxmarl", call_log)

    sys.setprofile(logger)           # begin tracing
    try:
        result = func(*args, **kwargs)
    finally:
        sys.setprofile(None)         # ensure the hook is removed even if func errors

    print("\n".join(call_log))       # chronological, one call per line
    return result


def num_to_words(n: int) -> str:
    try:
        n = int(n)
    except Exception:
        return str(n)
    return _NUM_WORDS.get(n, str(n))

