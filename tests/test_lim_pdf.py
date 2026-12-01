"""The lim-pdf benchmark helpers: windows of pages and facts planted at a depth."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

EVAL = Path(__file__).resolve().parent.parent / "benchmarks" / "public_eval.py"


def _module() -> ModuleType:
    sys.path.insert(0, str(EVAL.parent))
    spec = importlib.util.spec_from_file_location("public_eval", EVAL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_window_takes_consecutive_pages_up_to_the_size() -> None:
    pe = _module()
    pages = [(i + 1, f"Page {i + 1}. " + "x" * 98) for i in range(10)]
    win = pe._window(pages, 2, 250)
    assert [n for n, _ in win] == [3, 4, 5] and sum(len(t) for _, t in win) == 250


def test_fact_is_planted_at_the_requested_depth() -> None:
    pe = _module()
    body = " ".join(f"Sentence {i} of the judgment." for i in range(200))
    pages = [(1, body), (2, body)]
    fact = "The registry fee recorded for matter AB-1234 was Rs. 45,678."
    for depth in (0.0, 0.5, 1.0):
        text = "\n\n".join(pe._plant(pe._window(pages, 0, 10_000), depth, fact))
        where = text.index(fact) / len(text)
        assert abs(where - depth) < 0.05, (depth, where)
        assert "judgment.\n\nThe registry" in text or depth in (0.0, 1.0)  # sentence boundary
