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
from longdoc.extractive import ExtractiveClient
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
    text: str, client: Any = None, model: str = "extractive", max_tokens: int = 160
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
    return DocumentQA(Document.from_text(text), client=client or ExtractiveClient(), config=cfg)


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


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "task", choices=["lim", "hotpot", "musique", "ruler", "legalbench", "cuad", "ablation"]
    )
    ap.add_argument("--data", type=Path)
    ap.add_argument("--pdf", type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", default="none")
    ap.add_argument("--model")
    ap.add_argument(
        "--n-ctx",
        type=int,
        default=4096,
        help="llama.cpp window. Phi-3.5 switches to long-context RoPE above 4096, which changes answers",
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lengths", default="2000,8000,32000", help="ruler haystack sizes in words")
    args = ap.parse_args()
    llm = make_llm(args.llm, model=args.model, n_ctx=args.n_ctx) if args.llm != "none" else None
    t0 = time.time()
    if args.task == "lim":
        res = run_lim(args.data, args.n, llm, args.seed)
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
