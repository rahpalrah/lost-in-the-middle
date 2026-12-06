"""Evaluate RM3-RAG++ on public benchmarks, with ablations and 95% confidence intervals.

Datasets (download them yourself; see docs/RM3.md "Public benchmarks"):

* ``lim``: Lost in the Middle (Liu et al. 2023), NQ-Open with 20 documents, gold document at
  position 0/4/9/14/19 (``qa_data/20_total_documents/nq-open-20_total_documents_gold_at_*.jsonl.gz``).
* ``hotpot``: HotpotQA distractor dev set as JSON lines (10 paragraphs, 2 supporting).
* ``musique``: MuSiQue-Ans dev JSON lines (2-4 hops, 20 paragraphs).
* ``ruler``: RULER-style needle/multi-key/multi-value/multi-query/variable-tracking tasks, generated
  over HotpotQA paragraphs as filler (``--data`` = the HotpotQA file, ``--lengths`` in words).
* ``legalbench``: LegalBench ``consumer_contracts_qa`` test.tsv (Yes/No over terms of service; LLM only).
* ``cuad``: CUAD v1 ``test.json`` (SQuAD format; 102 contracts, 41 clause questions each).
* ``ablation``: the planted-fact suite with each RM3 mechanism switched off in turn.

    python benchmarks/public_eval.py lim --data DIR --n 200
    python benchmarks/public_eval.py lim --data DIR --n 30 --llm local      # + full-context LLM
    python benchmarks/public_eval.py hotpot --data DIR/dev.jsonl --n 500
    python benchmarks/public_eval.py cuad --data DIR/test.json
    python benchmarks/public_eval.py ablation --pdf contract.pdf --seeds 10

Metrics follow the datasets' usual lenient forms: an answer counts as correct if any gold answer
(normalised: lower case, no punctuation or articles) occurs in it. For CUAD, a question counts as
"found" if the start of a gold clause span is in the evidence the system retrieved.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import string
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from longdoc import Document, DocumentQA, QAConfig
from longdoc.exceptions import ConfigurationError
from longdoc.extractive import ExtractiveClient
from longdoc.http import ProviderAuthError, ProviderPermissionError
from longdoc.rm3 import (
    DocIndex,
    Engine,
    LLMReasoner,
    Options,
    SessionMemory,
    _correct,
    _wilson,
    make_llm,
    make_suite,
)


def norm(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def hit(answer: str, golds: list[str]) -> bool:
    a = norm(answer)
    return any(norm(g) and norm(g) in a for g in golds)


def summary(name: str, oks: list[bool], lat: list[float]) -> dict[str, Any]:
    k, n = sum(oks), len(oks)
    lat_sorted = sorted(lat) or [0.0]
    return {
        "system": name,
        "correct": k,
        "n": n,
        "accuracy": round(k / n, 3) if n else None,
        "ci95": _wilson(k, n),
        "latency_p50_ms": round(lat_sorted[len(lat_sorted) // 2], 1),
    }


def show(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        extra = {
            k: v
            for k, v in r.items()
            if k not in ("system", "correct", "n", "accuracy", "ci95", "latency_p50_ms")
        }
        print(
            f"  {r['system']:<34} {r['correct']:>5}/{r['n']:<5} acc {r['accuracy']}  CI95 {r['ci95']}  "
            f"p50 {r['latency_p50_ms']} ms  {extra if extra else ''}"
        )


def traditional(
    text: str,
    client: Any = None,
    model: str = "extractive",
    max_tokens: int = 160,
    extractive: ExtractiveClient | None = None,
) -> DocumentQA:
    cfg = (
        QAConfig(fallbacks=None)
        if client is None
        else QAConfig(
            model=model,
            fallbacks=None,
            max_tokens=max_tokens,
            max_parents=4,
            max_context_chars=6_000,
        )
    )
    return DocumentQA(
        Document.from_text(text), client=client or extractive or ExtractiveClient(), config=cfg
    )


def timed(fn: Callable[[], str]) -> tuple[str, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000


# -- Lost in the Middle -------------------------------------------------------------------------


def run_lim(data: Path, n: int, llm: LLMReasoner | None, seed: int) -> dict[str, Any]:
    positions = [0, 4, 9, 14, 19]
    by_pos: dict[int, list[dict[str, Any]]] = {}
    for p in positions:
        with gzip.open(data / f"gold_{p}.jsonl.gz", "rt", encoding="utf-8") as fh:
            by_pos[p] = [json.loads(line) for _, line in zip(range(n), fh, strict=False)]
    out: dict[str, Any] = {"n_per_position": n, "positions": positions, "results": {}}
    systems: dict[str, Callable[[dict[str, Any]], str]] = {}

    def doc_text(ex: dict[str, Any]) -> str:
        return "\n\n".join(
            f"Document {i + 1}. {c['title']}\n\n{c['text']}" for i, c in enumerate(ex["ctxs"])
        )

    systems["traditional RAG (extractive)"] = lambda ex: (
        traditional(doc_text(ex)).ask(ex["question"]).text
    )
    systems["RM3 (extractive)"] = lambda ex: Engine(
        DocIndex.build("x", "x", Document.from_text(doc_text(ex)))
    ).ask(ex["question"])["answer"]
    if llm is not None:

        def full_context(ex: dict[str, Any]) -> str:
            docs = "\n".join(
                f"Document [{i + 1}](Title: {c['title']}) {c['text']}"
                for i, c in enumerate(ex["ctxs"])
            )
            msg = llm.client.beta.messages.create(
                model=llm.model,
                max_tokens=60,
                system="Write a high-quality answer for the given question using only the provided search "
                "results (some of which might be irrelevant). Answer in a few words.",
                messages=[
                    {"role": "user", "content": f"{docs}\n\nQuestion: {ex['question']}\nAnswer:"}
                ],
            )
            return "".join(getattr(b, "text", "") for b in msg.content)

        systems[f"full-context LLM ({llm.name})"] = full_context
        systems[f"RM3 + {llm.name}"] = lambda ex: Engine(
            DocIndex.build("x", "x", Document.from_text(doc_text(ex))),
            llm=llm,
            options=Options(passes="off"),
        ).ask(ex["question"])["answer"]
    for name, fn in systems.items():
        per = {}
        for p in positions:
            oks, lat = [], []
            for ex in by_pos[p]:
                ans, ms = timed(lambda ex=ex, fn=fn: fn(ex))
                oks.append(hit(ans, ex["answers"]))
                lat.append(ms)
            per[str(p)] = summary(f"{name} @ position {p + 1}", oks, lat)
            print(
                f"  {per[str(p)]['system']:<52} {per[str(p)]['correct']}/{per[str(p)]['n']}  {per[str(p)]['ci95']}",
                flush=True,
            )
        accs = [v["accuracy"] for v in per.values()]
        out["results"][name] = {
            "by_position": per,
            "variation_pp": round((max(accs) - min(accs)) * 100, 1),
        }
    return out


# -- HotpotQA -----------------------------------------------------------------------------------


def run_hotpot(data: Path, n: int, llm: LLMReasoner | None, seed: int) -> dict[str, Any]:
    rows = [json.loads(line) for line in data.read_text("utf-8").splitlines()]
    rng = random.Random(seed)
    rows = [r for r in rows if r["answer"].lower() not in ("yes", "no")]  # extractive QA only
    return eval_multihop(rng.sample(rows, min(n, len(rows))), llm)


def run_musique(data: Path, n: int, llm: LLMReasoner | None, seed: int) -> dict[str, Any]:
    """MuSiQue-Ans dev: 2-4 hop questions over 20 paragraphs, converted to the HotpotQA shape."""
    raw = [json.loads(line) for line in data.read_text("utf-8").splitlines()]
    rows = []
    for r in raw:
        ps = r["paragraphs"]
        rows.append(
            {
                "question": r["question"],
                "answer": r["answer"],
                "aliases": r.get("answer_aliases", []),
                "hops": len(r["question_decomposition"]),
                "context": {
                    "title": [x["title"] for x in ps],
                    "sentences": [[x["paragraph_text"]] for x in ps],
                },
                "supporting_facts": {"title": [x["title"] for x in ps if x["is_supporting"]]},
            }
        )
    rng = random.Random(seed)
    return eval_multihop(rng.sample(rows, min(n, len(rows))), llm)


def eval_multihop(rows: list[dict[str, Any]], llm: LLMReasoner | None) -> dict[str, Any]:

    def text_of(r: dict[str, Any]) -> str:
        ctx = r["context"]
        titles, sents = ctx["title"], ctx["sentences"]
        return "\n\n".join(f"# {t}\n\n{' '.join(s)}" for t, s in zip(titles, sents, strict=True))

    def gold_titles(r: dict[str, Any]) -> set[str]:
        return set(r["supporting_facts"]["title"])

    results = []
    systems: dict[str, Callable[[dict[str, Any]], tuple[str, set[str]]]] = {}

    def trad(r: dict[str, Any]) -> tuple[str, set[str]]:
        a = traditional(text_of(r)).ask(r["question"])
        return a.text, {(p.heading or "").lstrip("# ").strip() for p in a.context}

    def rm3(
        r: dict[str, Any], opts: Options | None = None, lm: LLMReasoner | None = None
    ) -> tuple[str, set[str]]:
        res = Engine(
            DocIndex.build("h", "h", Document.from_text(text_of(r))),
            llm=lm,
            options=opts or Options(passes="off"),
        ).ask(r["question"])
        heads = {
            (e["heading"] or "").lstrip("# ").strip()
            for s in res["subtasks"]
            for e in s["evidence"]
        }
        return res["answer"], heads

    systems["traditional RAG (extractive)"] = trad
    systems["RM3 (extractive)"] = rm3
    systems["RM3 without bridging (extractive)"] = lambda r: rm3(
        r, Options(bridge=False, passes="off")
    )
    if llm is not None:

        def trad_llm(r: dict[str, Any]) -> tuple[str, set[str]]:
            a = traditional(text_of(r), llm.client, llm.model).ask(r["question"])
            return a.text, {(p.heading or "").lstrip("# ").strip() for p in a.context}

        systems[f"traditional RAG + {llm.name}"] = trad_llm
        systems[f"RM3 + {llm.name}"] = lambda r: rm3(r, Options(passes="off"), llm)
    for name, fn in systems.items():
        oks, both, lat, words = [], [], [], []
        for r in rows:
            (ans, heads), ms = timed(lambda r=r, fn=fn: fn(r))  # type: ignore[arg-type,return-value]
            oks.append(hit(ans, [r["answer"], *r.get("aliases", [])]))
            both.append(gold_titles(r) <= heads)
            words.append(len(ans.split()))
            lat.append(ms)
        row = summary(name, oks, lat)
        row["both_supporting_paragraphs_in_context"] = f"{sum(both)}/{len(both)}"
        row["answer_words_median"] = sorted(words)[
            len(words) // 2
        ]  # the lenient metric favours long answers
        results.append(row)
        show([row])
    return {"n": len(rows), "results": results}


# -- CUAD -----------------------------------------------------------------------------------------


def run_cuad(data: Path, n_contracts: int, seed: int) -> dict[str, Any]:
    raw = json.loads(data.read_text("utf-8"))["data"][:n_contracts]
    systems = ["traditional RAG (extractive)", "RM3 (extractive)"]
    found = {s: [] for s in systems}
    answered = {s: [] for s in systems}
    lat = {s: [] for s in systems}
    for doc in raw:
        context = doc["paragraphs"][0]["context"]
        qas = [q for q in doc["paragraphs"][0]["qas"] if q["answers"]]  # questions with a clause
        trad = traditional(context)
        engine = Engine(DocIndex.build("c", doc["title"], Document.from_text(context)))
        for q in qas:
            m = re.search(r'related to "([^"]+)".*?Details: (.*)$', q["question"], re.S)
            query = f"{m.group(1)}: {m.group(2)}" if m else q["question"]
            spans = [norm(a["text"])[:60] for a in q["answers"]]
            t0 = time.perf_counter()
            a = trad.ask(query)
            lat[systems[0]].append((time.perf_counter() - t0) * 1000)
            ctx = norm(" ".join(p.text for p in a.context))
            found[systems[0]].append(any(sp in ctx for sp in spans))
            answered[systems[0]].append(any(sp[:40] in norm(a.text) for sp in spans))
            t0 = time.perf_counter()
            r = engine.ask(query)
            lat[systems[1]].append((time.perf_counter() - t0) * 1000)
            ev = norm(
                " ".join(
                    engine.index.slices[int(e["slice_id"][1:])].text
                    for s in r["subtasks"]
                    for e in s["evidence"]
                )
            )
            found[systems[1]].append(any(sp[:40] in ev for sp in spans))
            answered[systems[1]].append(any(sp[:40] in norm(r["answer"]) for sp in spans))
    out = []
    for s in systems:
        row = summary(s + " - clause in retrieved evidence", found[s], lat[s])
        row["clause_quoted_in_answer"] = f"{sum(answered[s])}/{len(answered[s])}"
        out.append(row)
    show(out)
    return {"contracts": len(raw), "questions": len(found[systems[0]]), "results": out}


# -- ablations ------------------------------------------------------------------------------------


def run_ablation(pdf: Path, seeds: int) -> dict[str, Any]:
    from longdoc import load_document

    doc = load_document(pdf)
    base_pages = [(p.number, p.text) for p in doc.pages]
    variants: dict[str, Options] = {
        "full RM3": Options(),
        "- decomposition": Options(decompose=False),
        "- bridging (multi-hop)": Options(bridge=False),
        "- PACO selection": Options(paco=False),
        "- compression": Options(compress=False),
        "- graph (refs, definitions)": Options(graph=False),
        "- coverage loop": Options(coverage_loop=False),
        "- strict verification": Options(strict=False),
        "- memory": Options(memory=False),
        "fine slicing only": Options.fine_slicing(),
    }
    rows: dict[str, dict[str, list[bool]]] = {v: {} for v in variants}
    lat: dict[str, list[float]] = {v: [] for v in variants}
    for seed in range(seeds):
        pages, cases = make_suite(base_pages, seed)
        index = DocIndex.build(f"a{seed}", "a", Document.from_pages([t for _, t in pages]))
        for name, opts in variants.items():
            engine = Engine(index, options=opts)
            for case in cases:
                memory = SessionMemory() if case.setup else None
                if case.setup:
                    engine.ask(case.setup, memory=memory)
                t0 = time.perf_counter()
                r = engine.ask(case.question, memory=memory)
                lat[name].append((time.perf_counter() - t0) * 1000)
                rows[name].setdefault(case.kind, []).append(_correct(r["answer"], case))
                rows[name].setdefault("all", []).append(_correct(r["answer"], case))
    out = []
    kinds = sorted({k for v in rows.values() for k in v if k != "all"})
    for name in variants:
        row = summary(name, rows[name]["all"], lat[name])
        for k in kinds:
            row[k] = f"{sum(rows[name][k])}/{len(rows[name][k])}"
        out.append(row)
    show(out)
    return {"seeds": seeds, "questions_per_variant": len(rows["full RM3"]["all"]), "results": out}


# -- RULER-style synthetic tasks ------------------------------------------------------------------

_WORDS = [
    "amber",
    "birch",
    "cobalt",
    "delta",
    "ember",
    "falcon",
    "garnet",
    "harbor",
    "indigo",
    "jasper",
    "kestrel",
    "lumen",
    "maple",
    "nickel",
    "onyx",
    "pepper",
    "quartz",
    "raven",
    "saffron",
    "tundra",
    "umber",
    "violet",
    "willow",
    "xenon",
    "yarrow",
    "zephyr",
]


def _haystack(paras: list[str], words: int, rng: random.Random) -> list[str]:
    out, total = [], 0
    while total < words:
        p = rng.choice(paras)
        out.append(p)
        total += len(p.split())
    return out


def _ruler_case(
    task: str, paras: list[str], words: int, rng: random.Random
) -> tuple[str, str, list[str]]:
    hay = _haystack(paras, words, rng)

    def key() -> str:
        return f"{rng.choice(_WORDS)}-{rng.choice(_WORDS)}-{rng.randrange(100, 999)}"

    def num() -> str:
        return str(rng.randrange(1_000_000, 9_999_999))

    needles: list[str]
    if task == "niah_single":
        k, v = key(), num()
        needles, q, gold = (
            [f"The special magic number for {k} is: {v}."],
            f"What is the special magic number for {k}?",
            [v],
        )
    elif task == "niah_multikey":
        k, v = key(), num()
        needles = [f"The special magic number for {k} is: {v}."] + [
            f"The special magic number for {key()} is: {num()}." for _ in range(3)
        ]
        q, gold = f"What is the special magic number for {k}?", [v]
    elif task == "niah_multivalue":
        k = key()
        vals = [num() for _ in range(4)]
        needles = [f"One of the special magic numbers for {k} is: {v}." for v in vals]
        q, gold = f"What are all the special magic numbers for {k}?", vals
    elif task == "niah_multiquery":
        ks = [key() for _ in range(4)]
        vals = [num() for _ in range(4)]
        needles = [
            f"The special magic number for {k} is: {v}." for k, v in zip(ks, vals, strict=True)
        ]
        q, gold = "What are the special magic numbers for " + ", ".join(ks) + "?", vals
    else:  # vt: variable tracking, a 4-step chain plus a distractor chain
        v = num()
        names = [f"VAR_{rng.choice(_WORDS).upper()}{i}" for i in range(4)]
        other = [f"VAR_{rng.choice(_WORDS).upper()}{i + 10}" for i in range(2)]
        needles = [f"{names[0]} = {v}."] + [f"{names[i]} = {names[i - 1]}." for i in range(1, 4)]
        needles += [f"{other[0]} = {num()}.", f"{other[1]} = {other[0]}."]
        q, gold = (
            f"Which variables are assigned the value {v}, directly or through other variables?",
            names,
        )
    slots = sorted(rng.sample(range(len(hay) + 1), len(needles)))
    for off, (pos, nd) in enumerate(zip(slots, needles, strict=True)):  # keep chain order
        hay.insert(pos + off, nd)
    return "\n\n".join(hay), q, gold


def run_ruler(
    data: Path, n: int, llm: LLMReasoner | None, seed: int, lengths: list[int]
) -> dict[str, Any]:
    """RULER-style (Hsieh et al. 2024) retrieval and tracing tasks; a case is correct only if ALL values appear."""
    rows = [json.loads(line) for line in data.read_text("utf-8").splitlines()]
    paras = [" ".join(s) for r in rows[:2000] for s in r["context"]["sentences"]]
    tasks = ["niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"]
    systems: dict[str, Callable[[str, str], str]] = {
        "traditional RAG (extractive)": lambda t, q: traditional(t).ask(q).text,
        "RM3 (extractive)": lambda t, q: Engine(
            DocIndex.build("r", "r", Document.from_text(t))
        ).ask(q)["answer"],
    }
    if llm is not None:
        systems[f"traditional RAG + {llm.name}"] = lambda t, q: (
            traditional(t, llm.client, llm.model).ask(q).text
        )
        systems[f"RM3 + {llm.name}"] = lambda t, q: Engine(
            DocIndex.build("r", "r", Document.from_text(t)), llm=llm, options=Options(passes="off")
        ).ask(q)["answer"]
    results = []
    for words in lengths:
        for task in tasks:
            rng = random.Random(f"{seed}-{task}-{words}")
            cases = [_ruler_case(task, paras, words, rng) for _ in range(n)]
            for name, fn in systems.items():
                oks, lat = [], []
                for text, q, gold in cases:
                    ans, ms = timed(lambda text=text, q=q, fn=fn: fn(text, q))
                    oks.append(all(g.lower() in ans.lower() for g in gold))
                    lat.append(ms)
                row = summary(f"{name} | {task} | {words} words", oks, lat)
                row.update(task=task, words=words, method=name)
                results.append(row)
                show([row])
    return {"n_per_cell": n, "lengths_words": lengths, "results": results}


# -- LegalBench consumer_contracts_qa ---------------------------------------------------------------


def run_legalbench(data: Path, n: int, llm: LLMReasoner | None, seed: int) -> dict[str, Any]:
    """LegalBench consumer_contracts_qa: Yes/No questions about real terms of service. Needs an LLM."""
    import csv

    csv.field_size_limit(10**9)
    with open(data, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    if llm is None:
        raise SystemExit("legalbench needs --llm (the answers are Yes/No judgements)")

    def yes_no(text: str) -> str:
        m = re.search(r"\b(yes|no)\b", text.lower())
        return m.group(1) if m else ""

    def full(r: dict[str, str]) -> str:
        msg = llm.client.beta.messages.create(
            model=llm.model,
            max_tokens=8,
            system="Answer the question about the contract with Yes or No only.",
            messages=[
                {
                    "role": "user",
                    "content": f"Contract:\n{r['contract']}\n\nQuestion: {r['question']}{llm.suffix}\nAnswer:",
                }
            ],
        )
        return "".join(getattr(b, "text", "") for b in msg.content)

    def rm3(r: dict[str, str]) -> str:
        res = Engine(
            DocIndex.build("c", "c", Document.from_text(r["contract"])),
            llm=llm,
            options=Options(passes="off"),
        ).ask(r["question"] + " Answer Yes or No first.")
        return str(res["answer"])

    results = []
    for name, fn in {f"full-context LLM ({llm.name})": full, f"RM3 + {llm.name}": rm3}.items():
        oks, lat = [], []
        for r in rows:
            ans, ms = timed(lambda r=r, fn=fn: fn(r))
            oks.append(yes_no(ans) == r["answer"].strip().lower())
            lat.append(ms)
        row = summary(name, oks, lat)
        results.append(row)
        show([row])
    return {"n": len(rows), "results": results}


# -- Lost in the Middle on your own PDF ---------------------------------------------------------

_CHARS_PER_TOKEN = 4.0  # rough; used for window sizes and for spotting silent truncation


def _window(
    pages: list[tuple[int | None, str]], start: int, chars: int
) -> list[tuple[int | None, str]]:
    """Consecutive pages from ``start`` until ``chars`` characters (last page cut to fit)."""
    out, size, i = [], 0, start
    while size < chars and i < len(pages):
        num, text = pages[i]
        room = chars - size
        out.append((num, text[:room]))
        size += min(len(text), room)
        i += 1
    return out


_QA_STOP = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "to",
    "and",
    "or",
    "is",
    "was",
    "were",
    "are",
    "be",
    "been",
    "by",
    "on",
    "for",
    "that",
    "it",
    "its",
    "as",
    "at",
    "with",
    "has",
    "have",
    "had",
    "this",
    "which",
    "who",
    "whom",
    "what",
    "when",
    "where",
    "why",
    "how",
    "from",
    "not",
    "no",
    "yes",
    "any",
    "did",
    "does",
    "do",
    "shall",
    "should",
    "would",
    "under",
    "their",
    "there",
    "they",
    "he",
    "she",
    "his",
    "her",
    "i",
    "ii",
    "iii",
}


def _qa_tokens(s: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", s.lower())
    return {re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", w) for w in words} - _QA_STOP


def _qa_hit(answer: str, golds: list[str], question: str) -> bool:
    """A checked question is answered when the answer carries most of the expected answer's
    key words (those not already in the question), or the same Yes/No verdict."""
    a, q = _qa_tokens(answer), _qa_tokens(question)
    for g in golds:
        verdict = re.match(r"\s*(yes|no)\b", g, re.I)
        if verdict and re.match(rf"\s*\W*{verdict.group(1)}\b", answer, re.I):
            return True
        key = _qa_tokens(g) - q
        if key and len(key & a) / len(key) >= 0.5:
            return True
        if not key and hit(answer, [g]):
            return True
    return False


def _find_words(text: str, words: list[str], start: int = 0) -> re.Match[str] | None:
    """Find ``words`` in ``text`` in order, whatever spacing, punctuation or line breaks sit between."""
    if not words:
        return None
    return re.compile(r"\W+".join(re.escape(w) for w in words), re.I).search(text, start)


def _locate(text: str, passage: str, near: int) -> tuple[int, int] | None:
    """Character span of ``passage`` in ``text`` (tolerant of spacing): the copy nearest ``near``
    (the answer page's start), so repeated boilerplate does not pull the window elsewhere."""
    words = re.findall(r"\w+", passage)
    if len(words) < 4:
        return None

    def nearest(chunk: list[str], lo: int, hi: int) -> re.Match[str] | None:
        pat = re.compile(r"\W+".join(re.escape(w) for w in chunk), re.I)
        hits = list(pat.finditer(text, lo, hi))
        return min(hits, key=lambda m: abs(m.start() - near)) if hits else None

    lo, hi = max(0, near - 8000), min(len(text), near + 20000)
    for size in (25, 12, 8, 6, 4):
        size = min(size, len(words))
        first = nearest(words[:size], lo, hi)
        if not first:
            continue
        cap = min(len(text), first.start() + 3 * len(passage) + 2000)
        for tail_size in (25, 12, 8, 6, 4):
            tail_size = min(tail_size, len(words))
            pat = re.compile(r"\W+".join(re.escape(w) for w in words[-tail_size:]), re.I)
            last = pat.search(text, first.start(), cap)
            if last:
                return first.start(), last.end()
        return first.start(), first.end()
    return None


def _sentence_end(text: str, end: int, sentences: int = 2) -> int:
    """Move ``end`` past the end of the sentence it is in and ``sentences - 1`` more."""
    for _ in range(sentences):
        m = re.compile(r"[.!?](?=\s|$)").search(text, end)
        if not m:
            return len(text)
        end = m.end()
    return end


def _qa_window(
    pages: list[tuple[int | None, str]], k: int, passage: str, chars: int, depth: float
) -> tuple[str, bool]:
    """``chars`` characters of the PDF around page ``k`` with the checked passage at ``depth``.

    Returns the window and whether the passage was found in the page text; when it is not,
    the whole answer page is kept inside the window instead, so the answer is never cut out.
    """
    lo, hi = max(0, k - 60), min(len(pages), k + 60)
    parts = [t for _, t in pages[lo:hi]]
    text = "\n\n".join(parts)
    page_off = sum(len(t) + 2 for t in parts[: k - lo])
    found = _locate(text, passage, page_off)
    if found:
        pos, end = found
    else:
        pos, end = page_off, page_off + len(parts[k - lo])
    # drafted passages can stop mid-sentence: keep that sentence and the next one too
    end = min(_sentence_end(text, max(pos, end - 1)), end + 1500)
    span = min(end - pos, chars)
    start = int(pos - depth * (chars - span))
    start = max(0, min(start, len(text) - chars))
    if start > 0:  # begin at a word, unless that would push the passage's end out
        prev = text.rfind(" ", max(0, start - 40), start + 1)
        if prev >= 0 and prev + 1 + chars >= end:
            start = prev + 1
    return text[start : start + chars], found is not None


def _plant(window: list[tuple[int | None, str]], depth: float, fact: str) -> list[str]:
    """Insert ``fact`` as its own paragraph at ``depth`` (0..1) of the window, at a boundary."""
    texts = [t for _, t in window]
    total = sum(len(t) for t in texts) or 1
    target, acc = depth * total, 0
    for k, t in enumerate(texts):
        if acc + len(t) >= target or k == len(texts) - 1:
            cut = max(0, min(len(t), int(target - acc)))
            # move to the nearest sentence or line end so no sentence is split
            m = re.search(r"[.!?\n]\s", t[cut:])
            cut = cut + m.end() if m and depth < 1 else (len(t) if depth >= 1 else cut)
            texts[k] = f"{t[:cut].rstrip()}\n\n{fact}\n\n{t[cut:].lstrip()}".strip()
            break
        acc += len(t)
    return texts


def _hosted(llm: LLMReasoner) -> bool:
    """A hosted API (OpenAI, Azure OpenAI, Anthropic) rejects a prompt that is too long with an
    error; it never cuts it silently. Only local servers (Ollama, llama.cpp) do that."""
    return llm.name.startswith(("openai:", "anthropic:")) and not getattr(
        llm.client, "custom_server", False
    )


def _chars_per_token(llm: LLMReasoner, sample: str) -> float:
    """Measure the model's own characters per token from two probe prompts of different
    lengths (the difference cancels the fixed system/question overhead). Falls back to the
    rough constant when the server reports no usage."""
    short, long_ = sample[:1000], sample[:4000]
    try:
        _, t1 = _full_context_answer(llm, short, "Probe.", max_tokens=1)
        _, t2 = _full_context_answer(llm, long_, "Probe.", max_tokens=1)
    except Exception as exc:  # the probe is best effort
        print(
            f"  ! chars-per-token probe failed ({exc}); assuming {_CHARS_PER_TOKEN}",
            file=sys.stderr,
        )
        return _CHARS_PER_TOKEN
    if t2 <= t1 or len(long_) <= len(short):
        return _CHARS_PER_TOKEN
    return (len(long_) - len(short)) / (t2 - t1)


def _top_passage(text: str, question: str) -> str:
    """Traditional RAG (no model) cut to its single best-scoring passage.

    Its answer quotes up to three passages (in document order) and the keyword grader credits it
    if any one holds the answer; this compares one answer with RM3's one answer.
    """
    ext = ExtractiveClient()
    answer = traditional(text, extractive=ext).ask(question).text
    return ext.last_ranked[0] if ext.last_ranked else answer


def _common_valid(per: dict[str, list[tuple[bool | None, str, float]]]) -> list[int]:
    """Cases every system answered (no error, refusal or cut): each system is scored on exactly
    these, so a failure in one system cannot bias its row."""
    n = min((len(r) for r in per.values()), default=0)
    return [k for k in range(n) if all(r[k][0] is not None for r in per.values())]


def mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired outcomes (same questions, two systems)."""
    from math import comb

    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    m = only_a + only_b
    p = (
        1.0
        if m == 0
        else min(1.0, 2 * sum(comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2**m)
    )
    return {
        "n": len(a),
        "a_correct": sum(a),
        "b_correct": sum(b),
        "only_a": only_a,
        "only_b": only_b,
        "p": p,
    }


def _full_context_answer(
    llm: LLMReasoner, text: str, question: str, max_tokens: int = 60
) -> tuple[str, int]:
    msg = llm.client.beta.messages.create(
        model=llm.model,
        max_tokens=max_tokens,
        system="Answer the question using only the document. Answer in a few words.",
        messages=[
            {
                "role": "user",
                "content": f"<document>\n{text}\n</document>\n\nQuestion: {question}{llm.suffix}\nAnswer:",
            }
        ],
    )
    usage = getattr(msg, "usage", None)
    seen = int(getattr(usage, "input_tokens", 0) or 0)
    return "".join(getattr(b, "text", "") for b in msg.content), seen


def run_lim_pdf(
    pdf: Path,
    n: int,
    llm: LLMReasoner | None,
    seed: int,
    windows: list[int],
    depths: list[float],
    qa: Path | None = None,
    answer_tokens: int | None = None,
) -> dict[str, Any]:
    """Lost in the middle on any PDF: accuracy by the answer's depth inside a window of the PDF.

    ``answer_tokens`` gives every model system the same answer limit (default: full context 60,
    traditional RAG and RM3 160). Reasoning models (gpt-5 ...) count hidden reasoning against
    it and return empty text when it runs out, so give them several hundred.

    For each window size (tokens) and depth (0 = start, 1 = end) it builds ``n`` windows of
    consecutive pages and places the answer at that depth, then asks:

    * the model reading the whole window (where the lost-in-the-middle dip shows, if any);
    * traditional RAG (top chunks by similarity) with the same model, and without a model;
    * RM3 with the same model over the same window;
    * RM3 without a model.

    Answers are either planted facts (default: one unique made-up sentence per case, real text
    around it) or, with ``--qa``, questions you checked with ``draft-qa`` (status keep/fixed):
    the window is then built so the real answer page sits at the depth.

    A full-context answer whose prompt the model server reports as much shorter than sent was
    silently truncated (common with Ollama's default context); such cases are counted under
    ``truncated`` and excluded from accuracy, because truncation looks like a middle dip.
    """
    from longdoc.loaders import load_document

    doc = load_document(pdf)
    pages = [(p.number, p.text) for p in doc.pages if p.text.strip()]
    if not pages:
        raise SystemExit(f"no text in {pdf} (scanned? ingest it with OCR first)")
    rng = random.Random(seed)
    checked: list[dict[str, Any]] = []
    if qa is not None:
        checked = [
            d
            for d in json.loads(qa.read_text("utf-8"))
            if d.get("status") in ("keep", "fixed") and d.get("page") is not None
        ]
        if not checked:
            raise SystemExit(f"{qa}: no drafts marked keep/fixed with a page")
    page_at = {num: k for k, (num, _) in enumerate(pages)}
    located: list[bool] = []

    def case(w_tokens: int, depth: float, i: int) -> tuple[list[str], str, list[str]]:
        chars = int(w_tokens * _CHARS_PER_TOKEN)
        if checked:
            item = checked[i % len(checked)]  # same questions at every depth
            k = page_at.get(item["page"])
            if k is None:
                raise SystemExit(f"page {item['page']} of a draft is not in {pdf}")
            window, ok = _qa_window(pages, k, str(item.get("passage", "")), chars, depth)
            located.append(ok)
            texts = [window]
            return texts, item["question"], [str(x) for x in item["expect"]]
        code = f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}-{rng.randint(1000, 9999)}"
        amount = f"{rng.randint(11, 98)},{rng.randint(100, 999)}"
        fact = f"The registry fee recorded for matter {code} was Rs. {amount}."
        start = rng.randrange(0, max(1, len(pages) - 1))
        win = _window(pages, start, chars)
        if sum(len(t) for _, t in win) < 0.8 * chars:  # ran off the end: start earlier
            win = _window(pages, 0, chars)
        q = f"What was the registry fee recorded for matter {code}?"
        return _plant(win, depth, fact), q, [amount, amount.replace(",", "")]

    if llm is not None and answer_tokens:
        llm.max_tokens = answer_tokens
    rows: list[dict[str, Any]] = []
    matrix: dict[str, dict[str, Any]] = {}
    # (system, window) -> {(depth, case index): correct}, over cases every system answered
    paired: dict[tuple[str, int], dict[tuple[float, int], bool]] = {}
    cpt: float | None = None  # chars per token; None = no silent-truncation check
    if llm is not None and not _hosted(llm):
        cpt = _chars_per_token(llm, "\n\n".join(t for _, t in pages[:20]))
        print(f"  measured {cpt:.2f} characters per token for {llm.name}")
    for w in windows:
        for d in depths:
            cases = [case(w, d, i) for i in range(n)]
            systems: dict[str, Callable[[list[str], str], tuple[str, int]]] = {
                "traditional RAG (extractive)": lambda texts, q: (
                    traditional("\n\n".join(texts)).ask(q).text,
                    0,
                ),
                # the same answer cut to its first quoted passage: traditional RAG returns several
                # passages, and the keyword grader credits it if any one of them holds the answer;
                # this row compares one answer with one answer
                "traditional RAG (extractive, top passage)": lambda texts, q: (
                    _top_passage("\n\n".join(texts), q),
                    0,
                ),
                "RM3 (extractive)": lambda texts, q: (
                    Engine(
                        DocIndex.build("w", "w", Document.from_pages(texts)),
                        options=Options(passes="off"),
                    ).ask(q)["answer"],
                    0,
                ),
            }
            if llm is not None:
                systems[f"full context + {llm.name}"] = lambda texts, q: _full_context_answer(
                    llm, "\n\n".join(texts), q, max_tokens=answer_tokens or 60
                )
                systems[f"traditional RAG + {llm.name}"] = lambda texts, q: (
                    traditional(
                        "\n\n".join(texts), llm.client, llm.model, max_tokens=answer_tokens or 160
                    )
                    .ask(q)
                    .text,
                    0,
                )
                systems[f"RM3 + {llm.name}"] = lambda texts, q: (
                    Engine(
                        DocIndex.build("w", "w", Document.from_pages(texts)),
                        llm=llm,
                        options=Options(passes="off"),
                    ).ask(q)["answer"],
                    0,
                )
            per: dict[str, list[tuple[bool | None, str, float]]] = {}
            for name, fn in systems.items():
                res: list[tuple[bool | None, str, float]] = []
                for texts, q, gold in cases:
                    t0 = time.perf_counter()
                    try:
                        ans, seen = fn(texts, q)
                    except Exception as exc:  # refusal, content filter, window too big ...
                        print(f"  ! {name} {w} tok depth {d}: {exc}", file=sys.stderr)
                        res.append((None, f"error: {exc}", 0.0))
                        continue
                    ms = (time.perf_counter() - t0) * 1000
                    sent = sum(len(x) for x in texts) / cpt if cpt else 0.0
                    if seen and sent and seen < 0.6 * sent:  # silently cut by a local server
                        res.append((None, f"cut: server saw {seen} of ~{sent:.0f} tokens", ms))
                        continue
                    res.append((_qa_hit(ans, gold, q) if checked else hit(ans, gold), ans, ms))
                per[name] = res
            valid = _common_valid(per)
            for name, res in per.items():
                failed = sum(1 for r in res if r[0] is None)
                oks = [bool(res[k][0]) for k in valid]
                row = summary(f"{name} | {w} tok | depth {d:.0%}", oks, [res[k][2] for k in valid])
                words = sorted(len(str(res[k][1]).split()) for k in valid) or [0]
                row.update(
                    system_name=name,
                    window=w,
                    depth=d,
                    answer_words_median=words[len(words) // 2],
                    empty_answers=sum(1 for k in valid if not str(res[k][1]).strip()),
                    failed=failed,
                    dropped=len(res) - len(valid),
                    per_question=[
                        {
                            "case": k,
                            "question": cases[k][1],
                            "expect": cases[k][2],
                            "ok": r[0],
                            "answer": r[1][:400],
                            "scored": k in valid,
                        }
                        for k, r in enumerate(res)
                    ],
                )
                rows.append(row)
                show([{key: v for key, v in row.items() if key != "per_question"}])
                for k in valid:
                    paired.setdefault((name, w), {})[(d, k)] = bool(res[k][0])
                dropped = len(res) - len(valid)
                matrix.setdefault(f"{name} @ {w} tok", {})[f"{d:.0%}"] = (
                    f"{row['correct']}/{row['n']}" + (f" ({dropped} drop)" if dropped else "")
                )
    if located:
        print(
            f"\n  checked passages found in the PDF text: {sum(located)}/{len(located)} "
            "(the rest keep their whole page inside the window)"
        )
    print("\nAccuracy by answer depth (a case any system failed on is dropped for all systems):")
    heads = [f"{d:.0%}" for d in depths]
    print(f"  {'system @ window':<52}" + "".join(f"{h:>14}" for h in heads))
    for key, cells in matrix.items():
        print(f"  {key:<52}" + "".join(f"{cells.get(h, '-'):>14}" for h in heads))
    if any(str(q["answer"]).startswith("cut:") for r in rows for q in r["per_question"]):
        print(
            "\n  Some full-context prompts were cut by the model server. For Ollama raise the "
            "context (a model built with num_ctx, or OLLAMA_CONTEXT_LENGTH) and re-run.",
            file=sys.stderr,
        )
    # Paired significance: same questions, two systems (or one system at two window sizes).
    comparisons: list[dict[str, Any]] = []

    def compare(a: tuple[str, int], b: tuple[str, int]) -> None:
        keys = sorted(set(paired.get(a, {})) & set(paired.get(b, {})))
        if keys:
            t = mcnemar([paired[a][k] for k in keys], [paired[b][k] for k in keys])
            comparisons.append({"a": f"{a[0]} @ {a[1]}", "b": f"{b[0]} @ {b[1]}", **t})

    names = list(dict.fromkeys(s for s, _ in paired))
    for w in windows:
        for i, s1 in enumerate(names):
            for s2 in names[i + 1 :]:
                compare((s1, w), (s2, w))
    if checked:  # the same questions at every window, so windows can be paired too
        for s in names:
            for i, w1 in enumerate(windows):
                for w2 in windows[i + 1 :]:
                    compare((s, w1), (s, w2))
    if comparisons:
        print("\nMcNemar (paired, all depths; p < 0.05 = a real difference):")
        for c in comparisons:
            print(
                f"  {c['a']:<52} {c['a_correct']:>4}/{c['n']:<4} vs {c['b']:<52} "
                f"{c['b_correct']:>4}/{c['n']:<4} only-a {c['only_a']:>3} only-b "
                f"{c['only_b']:>3}  p={c['p']:.4f}"
            )
    return {
        "pdf": pdf.name,
        "pages": len(pages),
        "mode": "checked questions" if checked else "planted facts",
        "n_per_cell": n,
        "windows_tokens": windows,
        "depths": depths,
        "results": rows,
        "matrix": matrix,
        "comparisons": comparisons,
        "chars_per_token": cpt,
        "passages_found": [sum(located), len(located)],
    }


JUDGE_SYSTEM = (
    "You grade answers to questions about legal documents. Compare the CANDIDATE answer with the "
    "REFERENCE answer. Reply CORRECT if the candidate states the same essential facts or verdict as "
    "the reference: paraphrase, extra true detail, citation marks such as [E1] or [p0001], and a "
    "missing Yes/No are fine when the meaning is clearly the same. Reply INCORRECT if the candidate "
    "contradicts the reference, gives a different fact, leaves out the key fact, or says the "
    "information is not found. Reply with one word: CORRECT or INCORRECT."
)


def _verdict(text: str) -> bool | None:
    """CORRECT / INCORRECT from a judge reply, tolerating formatting ("**Correct**", "Verdict: ...")."""
    t = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S | re.I).upper()
    words = re.findall(r"\b(INCORRECT|CORRECT)\b", t)
    return None if not words else words[0] == "CORRECT"


def judge_answer(
    llm: LLMReasoner, question: str, reference: str, answer: str, raw: list[str] | None = None
) -> bool | None:
    """True/False from the judge model, None if it gave no usable verdict (after one retry)."""
    if answer.startswith(("error:", "cut:")):  # the system was not given a fair chance
        return None
    if not answer.strip() or "NOT FOUND" in answer.upper()[:40]:  # no answer is a wrong answer
        return False
    text = ""
    for _ in range(2):
        msg = llm.client.beta.messages.create(
            model=llm.model,
            max_tokens=200,
            system=JUDGE_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"QUESTION: {question}\nREFERENCE: {reference}\nCANDIDATE: {answer}"
                    f"{llm.suffix}\nVerdict:",
                }
            ],
        )
        text = "".join(getattr(b, "text", "") for b in getattr(msg, "content", []))
        verdict = _verdict(text)
        if verdict is not None:
            return verdict
    if raw is not None:
        raw.append(text[:300])
    return None


def run_regrade(results: Path, llm: LLMReasoner) -> dict[str, Any]:
    """Re-score a saved lim-pdf --qa run with an LLM judge, next to the keyword score.

    The keyword grader counts an answer right when it repeats most of the reference's key words,
    so a correct paraphrase ("binds the Government" for "binds everybody including the
    Government") or a missing "Yes" counts as wrong. The judge reads meaning instead. Every system
    is judged by the same model and prompt; each distinct (question, answer) pair is judged once.
    Cases the judge cannot decide are reported and left out of the judge score for every system.
    """
    data = json.loads(results.read_text("utf-8"))
    if not any("per_question" in r for r in data.get("results", [])):
        raise SystemExit(f"{results}: no per-question answers to regrade (run lim-pdf --qa first)")
    cache: dict[tuple[str, str], bool | None] = {}
    todo = {
        (q["question"], str(q["answer"]), str(q["expect"][0]))
        for r in data["results"]
        for q in r.get("per_question", [])
        if q.get("scored")
    }
    print(f"  judging {len(todo)} distinct answers with {llm.name}", file=sys.stderr)
    no_verdict: list[dict[str, str]] = []
    for n, (question, answer, ref) in enumerate(sorted(todo), 1):
        try:
            replies: list[str] = []
            cache[(question, answer)] = judge_answer(llm, question, ref, answer, replies)
            if replies:
                no_verdict.append(
                    {"question": question, "answer": answer[:300], "reply": replies[0]}
                )
        except (ProviderAuthError, ProviderPermissionError, ConfigurationError) as exc:
            # a wrong key or address fails every call: stop now instead of 1,000 times
            raise SystemExit(f"judge: {exc}") from exc
        except Exception as exc:  # refusal or outage: undecided, not wrong
            print(f"  ! judge: {' '.join(str(exc).split())[:160]}", file=sys.stderr)
            cache[(question, answer)] = None
        if n % 100 == 0:
            print(f"  {n}/{len(todo)}", file=sys.stderr)
    # a case is judged only if the judge decided it for every system in that window and depth
    cells: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for r in data["results"]:
        cells.setdefault((r["window"], r["depth"]), []).append(r)
    paired: dict[tuple[str, int], dict[tuple[float, int], bool]] = {}
    undecided = 0
    for (w, d), rows in cells.items():
        decided = None
        for r in rows:
            ks = {
                q["case"]
                for q in r["per_question"]
                if q.get("scored") and cache.get((q["question"], str(q["answer"]))) is not None
            }
            decided = ks if decided is None else decided & ks
        decided = decided or set()
        for r in rows:
            js = []
            for q in r["per_question"]:
                verdict = cache.get((q["question"], str(q["answer"])))
                q["judge_ok"] = verdict
                if q.get("scored") and q["case"] in decided:
                    js.append(bool(verdict))
                    paired.setdefault((r["system_name"], w), {})[(d, q["case"])] = bool(verdict)
                elif q.get("scored"):
                    undecided += 1
            r["judge_correct"], r["judge_n"] = sum(js), len(js)
    totals: dict[str, dict[str, Any]] = {}
    for r in data["results"]:
        t = totals.setdefault(
            f"{r['system_name']} @ {r['window']}", {"keyword": [0, 0], "judge": [0, 0]}
        )
        t["keyword"][0] += r["correct"]
        t["keyword"][1] += r["n"]
        t["judge"][0] += r["judge_correct"]
        t["judge"][1] += r["judge_n"]
        t["empty"] = t.get("empty", 0) + sum(
            1 for q in r["per_question"] if q.get("scored") and not str(q["answer"]).strip()
        )
    print("\nAccuracy, keyword grader vs LLM judge (all depths):")
    for key, t in totals.items():
        kc, kn = t["keyword"]
        jc, jn = t["judge"]
        print(
            f"  {key:<60} keyword {kc}/{kn} = {kc / max(1, kn):.1%}   "
            f"judge {jc}/{jn} = {jc / max(1, jn):.1%}   empty answers {t['empty']}"
        )
    comparisons = []
    keys = sorted(paired)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if a[1] != b[1]:
                continue
            common = sorted(set(paired[a]) & set(paired[b]))
            if common:
                t = mcnemar([paired[a][k] for k in common], [paired[b][k] for k in common])
                comparisons.append({"a": f"{a[0]} @ {a[1]}", "b": f"{b[0]} @ {b[1]}", **t})
    print("\nMcNemar on judge scores (paired):")
    for c in comparisons:
        print(
            f"  {c['a']:<52} {c['a_correct']:>4}/{c['n']:<4} vs {c['b']:<52} "
            f"{c['b_correct']:>4}/{c['n']:<4} p={c['p']:.4f}"
        )
    if undecided:
        print(
            f"\n  {undecided} scored answers left out: the judge gave no verdict", file=sys.stderr
        )
    data["judge"] = {
        "model": llm.name,
        "totals": totals,
        "comparisons": comparisons,
        "undecided": undecided,
        "distinct_answers_judged": len(todo),
        "no_verdict": no_verdict,  # what the judge replied when no CORRECT/INCORRECT was found
    }
    return data


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "task",
        choices=[
            "lim",
            "lim-pdf",
            "regrade",
            "hotpot",
            "musique",
            "ruler",
            "legalbench",
            "cuad",
            "ablation",
        ],
    )
    ap.add_argument("--data", type=Path)
    ap.add_argument("--pdf", type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", default="none")
    ap.add_argument("--model")
    ap.add_argument(
        "--reasoning-effort",
        help="--llm openai reasoning models (gpt-5 ...): e.g. minimal, else the short answer "
        "budget goes to hidden reasoning and answers come back empty",
    )
    ap.add_argument(
        "--n-ctx",
        type=int,
        default=4096,
        help="llama.cpp window. Phi-3.5 switches to long-context RoPE above 4096, which changes answers",
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--windows", default="4000,16000", help="lim-pdf window sizes in tokens")
    ap.add_argument("--depths", default="0,0.25,0.5,0.75,1", help="lim-pdf answer depths, 0..1")
    ap.add_argument("--qa", type=Path, help="lim-pdf: draft-qa file with checked questions")
    ap.add_argument(
        "--answer-tokens",
        type=int,
        help="lim-pdf: one answer limit for every model system; reasoning models (gpt-5) need "
        "several hundred, or answers come back empty",
    )
    ap.add_argument("--lengths", default="2000,8000,32000", help="ruler haystack sizes in words")
    args = ap.parse_args()
    llm = (
        make_llm(
            args.llm,
            model=args.model,
            n_ctx=args.n_ctx,
            reasoning_effort=args.reasoning_effort,
        )
        if args.llm != "none"
        else None
    )
    t0 = time.time()
    if args.task == "lim":
        res = run_lim(args.data, args.n, llm, args.seed)
    elif args.task == "lim-pdf":
        res = run_lim_pdf(
            args.data,
            args.n,
            llm,
            args.seed,
            [int(x) for x in args.windows.split(",")],
            [float(x) for x in args.depths.split(",")],
            args.qa,
            args.answer_tokens,
        )
    elif args.task == "regrade":  # --data a saved lim-pdf --qa result, --llm the judge
        if llm is None:
            raise SystemExit("regrade needs --llm and --model for the judge")
        res = run_regrade(args.data, llm)
        res["regraded_from"] = str(args.data)
    elif args.task == "hotpot":
        res = run_hotpot(args.data, args.n, llm, args.seed)
    elif args.task == "musique":
        res = run_musique(args.data, args.n, llm, args.seed)
    elif args.task == "ruler":
        lengths = [int(x) for x in args.lengths.split(",")]
        res = run_ruler(args.data, args.n, llm, args.seed, lengths)
    elif args.task == "legalbench":
        res = run_legalbench(args.data, args.n, llm, args.seed)
    elif args.task == "cuad":
        res = run_cuad(args.data, args.n, args.seed)
    else:
        res = run_ablation(args.pdf, args.seeds)
    res["task"], res["elapsed_s"] = args.task, round(time.time() - t0, 1)
    if args.out:
        args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
