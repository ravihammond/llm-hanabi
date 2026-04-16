"""Test package bootstrap."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LLM_HANABI_SRC = ROOT / "src" / "llm_hanabi"
if str(LLM_HANABI_SRC) not in sys.path:
    sys.path.insert(0, str(LLM_HANABI_SRC))
