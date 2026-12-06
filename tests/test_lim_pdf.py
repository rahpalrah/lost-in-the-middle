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


def test_checked_passage_stays_inside_the_window_at_every_depth() -> None:
    pe = _module()
    pages = [(i + 1, f"Page {i + 1} filler text. " * 150) for i in range(30)]
    passage = (
        "The proceedings before the ACMM have, as its genesis, an incident of 25th October, 2013."
    )
    pages[15] = (16, "Start of page sixteen. " * 40 + passage + " More text follows here. " * 40)
    for depth in (0.0, 0.25, 0.5, 0.75, 1.0):
        text, ok = pe._qa_window(pages, 15, passage, 8000, depth)
        assert ok
        assert passage in text and len(text) <= 8000, depth
        where = text.index(passage) / (len(text) - len(passage))
        assert abs(where - depth) < 0.1, (depth, where)


def test_checked_answer_scored_on_key_words_not_the_whole_sentence() -> None:
    pe = _module()
    gold = [
        "The proceedings before the ACMM have, as its genesis, an incident of 25th October, 2013."
    ]
    q = "When did the proceedings before the ACMM originate?"
    assert pe._qa_hit("An incident on 25 October 2013 (genesis).", gold, q)
    assert pe._qa_hit("25 October 2013, an incident", gold, q)
    assert not pe._qa_hit("In 2015.", gold, q)
    yes = ["Yes, it has been said in Swamy Shraddananda (2) that the death penalty is irrevocable."]
    assert pe._qa_hit("Yes. The Court said so.", yes, "Is the death penalty irrevocable?")
    assert not pe._qa_hit("No.", yes, "Is the death penalty irrevocable?")


def test_passage_found_despite_different_spacing_and_kept_whole_at_the_end() -> None:
    pe = _module()
    pages = [(i + 1, f"Page {i + 1} filler text. " * 150) for i in range(30)]
    in_pdf = "9. In view of the\nforegoing,  the present contempt\npetition stands disposed of."
    pages[15] = (16, "Opening words. " * 150 + in_pdf + " Closing words. " * 20)
    drafted = "9. In view of the foregoing, the present contempt petition stands disposed of."
    text, ok = pe._qa_window(pages, 15, drafted, 8000, 1.0)
    assert ok and in_pdf in text
    lost, ok = pe._qa_window(
        pages, 15, "Nothing like this sentence appears anywhere at all.", 8000, 1.0
    )
    assert not ok and in_pdf in lost  # not found: the whole answer page still fits


def test_a_case_any_system_failed_on_is_dropped_for_all() -> None:
    pe = _module()
    per = {
        "full": [(True, "a", 1.0), (None, "error: filtered", 0.0), (False, "c", 1.0)],
        "rag": [(True, "a", 1.0), (True, "b", 1.0), (None, "cut: ...", 1.0)],
        "rm3": [(False, "a", 1.0), (True, "b", 1.0), (True, "c", 1.0)],
    }
    assert pe._common_valid(per) == [0]


def test_mcnemar_counts_disagreements_and_gives_an_exact_p() -> None:
    pe = _module()
    same = pe.mcnemar([True, False, True], [True, False, True])
    assert same["only_a"] == same["only_b"] == 0 and same["p"] == 1.0
    a = [True] * 10 + [False] * 10
    b = [False] * 10 + [False] * 10
    t = pe.mcnemar(a, b)
    assert (t["only_a"], t["only_b"], t["a_correct"], t["b_correct"]) == (10, 0, 10, 0)
    assert abs(t["p"] - 2 / 2**10) < 1e-12  # exact binomial, two-sided
    assert pe.mcnemar([True, False], [False, True])["p"] == 1.0


class _Usage:
    def __init__(self, n: int) -> None:
        self.input_tokens = n


class _Msg:
    def __init__(self, n: int) -> None:
        self.usage = _Usage(n)
        self.content: list[object] = []


class _FakeLLM:
    """Reports input tokens as 50 (fixed overhead) + chars / 3."""

    def __init__(self, name: str, custom_server: bool = False) -> None:
        from types import SimpleNamespace

        self.name, self.model, self.suffix = name, "m", ""
        self.client = SimpleNamespace(
            custom_server=custom_server,
            beta=SimpleNamespace(messages=SimpleNamespace(create=self._create)),
        )

    def _create(self, **kw: object) -> _Msg:
        content = kw["messages"][0]["content"]  # type: ignore[index]
        body = content.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
        return _Msg(50 + len(body) // 3)


def test_chars_per_token_is_measured_not_assumed() -> None:
    pe = _module()
    cpt = pe._chars_per_token(_FakeLLM("ollama:x"), "word " * 2000)
    assert abs(cpt - 3.0) < 0.01  # the overhead cancels out


def test_truncation_check_only_for_local_servers() -> None:
    pe = _module()
    assert pe._hosted(_FakeLLM("openai:gpt-5-mini"))
    assert pe._hosted(_FakeLLM("anthropic:claude"))
    assert not pe._hosted(_FakeLLM("ollama:qwen3"))
    assert not pe._hosted(_FakeLLM("phi-3.5-mini"))  # llama.cpp
    assert not pe._hosted(_FakeLLM("openai:local", custom_server=True))  # own server URL


def test_reasoning_effort_reaches_the_openai_client() -> None:
    import pytest

    from longdoc.rm3 import make_llm

    llm = make_llm(
        "openai", model="gpt-5-mini", base_url="http://127.0.0.1:9/v1", reasoning_effort="minimal"
    )
    assert llm is not None and llm.client.reasoning_effort == "minimal"
    with pytest.raises(SystemExit):
        make_llm("ollama", model="q", reasoning_effort="minimal")
