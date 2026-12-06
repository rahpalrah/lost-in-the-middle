"""RM3-RAG++: Recursive Multi-Model Memory-Augmented RAG with Position-Aware Context Orchestration.

One file, standard library only. Ingest a full PDF, ask questions from anywhere (CLI, web page,
HTTP API), and measure accuracy, latency and positional robustness against a traditional RAG
baseline. Answers come from the built-in extractive engine (no model, no key), a local GGUF model
through llama.cpp (for example Phi-3.5-mini), Ollama, or a hosted API.

Pipeline for one question (mechanism numbers follow the RM3-RAG++ design):

1. **Memory rewrite** (M3, M8): a follow-up such as "and its liability cap?" is completed from
   validated session memory.
2. **Decomposition / recursive mapping** (M4): a multi-part question becomes focused subtasks,
   each answered in its own small context window.
3. **Fine slicing + hybrid retrieval** (M1): ~80-word atomic slices; BM25 recall, then a rerank
   on term coverage, entity match and phrase match.
4. **Dependency resolution**: multi-hop bridging (an entity's alias or code found in one slice is
   used to fetch the fact stated about the alias elsewhere) and cross-reference expansion through a
   small knowledge graph of "Section 12.3" / "Schedule C" references.
5. **Position-Aware Context Orchestration, PACO** (M2, M7): mandatory evidence first, then greedy
   selection maximising sum(R*Q) - lambda*tokens - mu*redundancy inside a token budget; sentence
   compression; and placement of evidence by a per-model positional-effectiveness curve P(x)
   (the rearrangement that maximises sum(R*P*Q)). The curve is learned per model by ``bench``.
6. **Reasoning** in each subtask's focused context, routed between the extractive engine and an
   LLM (multi-model routing).
7. **Evidence coverage mapping** (M5): a mandatory-evidence checklist per subtask (retrieved /
   injected / evaluated); gaps trigger targeted recursive passes, bounded by ``max_depth``.
8. **Conflict detection and verification**: contradictory values are surfaced with citations;
   every numeric claim must appear in the evidence it cites.
9. **Multi-pass positional verification** (M6): the same subtask under PACO, relevance and
   reversed orderings; disagreement is flagged as positional instability.
10. **Validated memory write-back**: only verified, fully covered, conflict-free answers.

``bench`` adds a Lost-in-the-Middle detection report: each wrong answer is classified as a
retrieval, context-omission, compression, positional, dependency, aggregation or reasoning failure.

Honest limits: the extractive engine reads evidence order-independently, so PACO ordering cannot
change its answers; the ordering matters only with an LLM, and only to the extent ``bench``
measures. Nothing here changes model weights; it detects and compensates, it does not eliminate
positional bias.

Usage:
    python rm3rag.py ingest contract.pdf
    python rm3rag.py ask contract.pdf "What is the notice period and the liability cap?"
    python rm3rag.py chat contract.pdf --llm local
    python rm3rag.py serve --host 0.0.0.0 --port 8080        # web page + API (set RM3_TOKEN)
    python rm3rag.py bench contract.pdf --seeds 3 [--llm local]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import heapq
import itertools
import json
import math
import os
import random
import re
import secrets
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from typing import Any

from longdoc.chunking import is_heading
from longdoc.exceptions import LongDocError
from longdoc.extractive import _GENERIC_STEMS as _EVERYDAY
from longdoc.extractive import NOT_FOUND_TEXT as BASELINE_NOT_FOUND
from longdoc.extractive import split_sentences
from longdoc.loaders import load_bytes, load_document
from longdoc.models import Document
from longdoc.retrieval import tokenize

__all__ = [
    "DocIndex",
    "Engine",
    "ExtractiveReasoner",
    "LLMReasoner",
    "Options",
    "SessionMemory",
    "Store",
    "decompose",
    "main",
    "make_llm",
    "run_bench",
]

VERSION = "1.0"
NOT_FOUND = "NOT FOUND: the document does not contain this information."
DEFAULT_MODEL_PATH = "models/Phi-3.5-mini-instruct-Q4_K_M.gguf"

# -- text utilities --------------------------------------------------------------------------------

_CODE = re.compile(r"\b[A-Z][A-Za-z]{0,15}-\d{1,6}[A-Za-z0-9]*\b|\b[A-Z]{2,6}\d{2,}[A-Za-z0-9]*\b")
_PROPER = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
_LEADING = frozenset(
    (  # noqa: SIM905
        "The A An What Which Who When Where Why How Is Are Does Do Did And Or If In On At For Of "
        "To By Under Per Please Tell Show List Explain Describe Compare Give Can Could Should "
        "Would Will May Might Must Shall Was Were Has Have Had Whether"
    ).split()
)
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_CITE = re.compile(r"\[(E\d+)\]")
_REF = re.compile(
    r"\b(section|clause|article|schedule|exhibit|annex|appendix)\s+(\d+(?:\.\d+)*|[A-Z])\b", re.I
)
_HEAD_LABEL = re.compile(
    r"^\s*(?:(section|clause|article|schedule|exhibit|annex|appendix)\s+)?(\d+(?:\.\d+)*|[A-Z])"
    r"(?=[.):\s]|$)",
    re.I,
)
_DEFINES = re.compile(
    r'[“"]([A-Z][\w\-&/ ]{1,60}?)[”"]\s*(?:\)\s*)?(?:means|shall mean|refers to|has the meaning)'
    r'|\((?:the|each|a|an|hereinafter|hereinafter referred to as)?\s*[“"]([A-Z][\w\-&/ ]{1,60}?)[”"]\)'
)
_PRONOUN = re.compile(r"\b(it|its|they|their|them|this|that|these|those|he|she|his|her)\b", re.I)
_WANTS_NUMBER = re.compile(
    r"\b(how\s+(many|much|long|often|soon|quickly|far)|when|within|deadline|date|period|cap|limit|"
    r"fee|fees|price|cost|budget|rate|term|uptime|percentage|percent|amount|number|duration|days|"
    r"months|years|hours|minimum|maximum)\b",
    re.I,
)
_QPREFIX = re.compile(
    r"^((?:what|which|who|when|where|why|how(?:\s+(?:many|much|long|often|soon))?)\s+"
    r"(?:is|are|was|were|does|do|did|can|must|should|will|has|have)\b)",
    re.I,
)
# yes/no questions ("Are the deceased and the complainant related...?") join their subjects with
# "and"; only a new clause after "and" ("... and when is it due?") makes a second question
_YES_NO = re.compile(
    r"^(?:is|are|was|were|does|do|did|can|could|should|would|will|has|have|had|may|might|must|"
    r"shall)\b",
    re.I,
)
_SPLIT_AND_CLAUSE = re.compile(
    r"\s*,?\s+(?:and|as well as|also)\s+(?=(?:what|which|who|when|where|how|why|is|are|was|were|"
    r"does|do|did|can|has|have)\b)",
    re.I,
)
_SPLIT_AND = re.compile(
    r"\s*,?\s+(?:and|as well as|also)\s+(?=(?:what|which|who|when|where|how|why|the|its|their|"
    r"is|are|does|do)\b)",
    re.I,
)
_COMPARE = re.compile(
    r"^(?:compare|contrast)\s+(?:the\s+)?(?P<attr>.+?)\s+(?:of|for|in|between)\s+(?P<x>.+?)\s+"
    r"(?:and|vs\.?|versus|with)\s+(?P<y>.+)$",
    re.I,
)
_QUALIFIER = re.compile(r"\s+((?:for|of|in|under|by)\s+.+)$", re.I)
_GENERIC = frozenset(
    tokenize(
        "what which who whom whose when where why how much many long often soon tell explain "
        "describe give list detail details information document say says state mention provide "
        "find show need know please does do did is are was were can could should would will "
        "regarding about discuss discusses discussed discussing mention mentions mentioned talk "
        "talks cover covers covered deal deals dealt relate relates related"
    )
)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(_CITE.sub(" ", text))}


def _words(text: str) -> int:
    return len(text.split())


def _tokens_est(text: str) -> int:
    return max(1, round(_words(text) * 4 / 3))


def entities_in(text: str) -> list[str]:
    """Codes ("Kestrel-417", "VX-5312") and multi-word proper names, in order, de-duplicated."""
    found = [m.group(0) for m in _CODE.finditer(text)]
    for m in _PROPER.finditer(text):
        words = m.group(0).split()
        while words and words[0] in _LEADING:
            words = words[1:]
        if len(words) >= 2:
            found.append(" ".join(words))
    out: list[str] = []
    seen: set[str] = set()
    for item in found:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def _pct(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))], 1)


# -- fine slicing and the document index (M1, knowledge graph) ------------------------------------


@dataclass
class Slice:
    """An atomic unit of evidence: ~80 words inside one section, with its page."""

    id: str
    section: str
    heading: str
    text: str
    page: int | None
    order: int
    source: str = ""  # the file this slice came from (collections); "" for a single document

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "section": self.section,
            "heading": self.heading,
            "text": self.text,
            "page": self.page,
            "order": self.order,
        }
        if self.source:
            out["source"] = self.source
        return out

    def where(self) -> str:
        """Human-readable location: ``file.pdf p. 12`` / ``p. 12``."""
        page = f"p. {self.page}" if self.page else "no page"
        return f"{self.source} {page}" if self.source else page


def build_slices(
    document: Document, *, target_words: int = 80, max_words: int = 140
) -> list[Slice]:
    """Split pages into sections (by headings) and sections into sentence-aligned slices."""
    slices: list[Slice] = []
    section_no = 0
    heading = ""
    pending: list[tuple[str, int | None, int]] = []  # (sentence, page, paragraph no.)
    paragraph_no = 0

    def emit() -> None:
        if pending:
            parts: list[str] = []
            for k, (sentence, _page, para) in enumerate(pending):
                if k and para != pending[k - 1][2]:
                    parts.append("\n\n")  # keep paragraph breaks: sentences never merge across them
                elif k:
                    parts.append(" ")
                parts.append(sentence)
            text = "".join(parts)
            slices.append(
                Slice(
                    f"s{len(slices):05d}",
                    f"sec{section_no:04d}",
                    heading,
                    text,
                    pending[0][1],
                    len(slices),
                )
            )
            pending.clear()

    def add_paragraph(lines: list[str], page: int | None) -> None:
        nonlocal paragraph_no
        if not lines:
            return
        paragraph_no += 1
        for sentence in split_sentences(" ".join(lines)):
            words = sentence.split()
            while len(words) > max_words:  # a run-on "sentence" (tables, lists)
                pending.append((" ".join(words[:max_words]), page, paragraph_no))
                emit()
                words = words[max_words:]
            pending.append((" ".join(words), page, paragraph_no))
            if sum(_words(s) for s, _p, _n in pending) >= target_words:
                emit()
        lines.clear()

    for page in document.pages:
        lines: list[str] = []
        for raw in page.text.splitlines():
            line = raw.strip()
            if not line:
                add_paragraph(lines, page.number)
            elif len(line) <= 100 and is_heading(line):
                add_paragraph(lines, page.number)
                emit()
                section_no += 1
                heading = line
            else:
                lines.append(line)
        add_paragraph(lines, page.number)
    emit()
    return slices


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.post: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.post[t].append(i)

    def search(self, terms: Sequence[str], k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(terms):
            idf = self.idf.get(t)
            if not idf:
                continue
            for i in self.post[t]:
                tf = self.tfs[i][t]
                norm = self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1.0))
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return heapq.nlargest(k, scores.items(), key=lambda kv: (kv[1], -kv[0]))


_COURT_START = re.compile(r"IN\s+THE\s+(?:SUPREME|HIGH)\s+COURT\s+OF\b", re.I)
_VERSUS = re.compile(r"^\s*(?:VERSUS|VS\.?|V/S\.?)\s*$", re.I | re.M)
_PARTY_ROLE = re.compile(
    r"[.\u2026\s]*(?:(?:the\s+)?(?:appellant|petitioner|respondent|applicant|plaintiff|defendant)"
    r"(?:\s*\(?s\)?)?(?:\s*nos?\.?\s*[\d\s,&-]*)?)\s*$",
    re.I,
)
_CASE_NO = re.compile(
    r"\b((?:CIVIL|CRIMINAL)\s+APPEAL|WRIT\s+PETITION|SPECIAL\s+LEAVE\s+PETITION|TRANSFER\s+PETITION|"
    r"REVIEW\s+PETITION|CONTEMPT\s+PETITION|ARBITRATION\s+PETITION|ORIGINAL\s+SUIT)"
    r"[^\n]{0,40}?\bNOS?\.?\s*([\d][\d\s,/&-]*\s+OF\s+\d{4})",
    re.I,
)


def _party(lines: list[str], reverse: bool = False) -> str:
    """The party name from the lines next to VERSUS, without '...Appellant(s)' and numbering."""
    out: list[str] = []
    for line in lines:
        line = _PARTY_ROLE.sub("", line).strip(" .\u2026:-")
        line = re.sub(r"^\d+[.)]\s*", "", line)
        if re.match(r"(?i)(j\s*u\s*d\s*g\s*e?\s*m\s*e\s*n\s*t|o\s*r\s*d\s*e\s*r|with)\b", line):
            break
        if line.startswith("(") or re.search(r"(?i)arising\s+out|\bS\.?L\.?P\b|jurisdiction", line):
            break
        if not line or _CASE_NO.search(line) or re.match(r"(?i)(and)$", line):
            if out:
                break
            continue
        out.append(line)
        if len(out) == 2:
            break
    name = " ".join(reversed(out) if reverse else out)  # lines above VERSUS were read upwards
    name = re.sub(r"\s*&\s*ors?\.?$|\s+and\s+(?:others|anr)\.?$", " & Ors.", name, flags=re.I)
    return name[:90].strip()


def case_title(page_text: str) -> str | None:
    """``"A v. B (Civil Appeal No. 12 of 2025)"`` from a judgment's first page, else ``None``."""
    m = _VERSUS.search(page_text)
    if not m:
        return None
    before = [ln.strip() for ln in page_text[: m.start()].splitlines() if ln.strip()][-4:]
    after = [ln.strip() for ln in page_text[m.end() :].splitlines() if ln.strip()][:4]
    left, right = _party(list(reversed(before)), reverse=True), _party(after)
    if not left or not right:
        return None
    title = f"{left} v. {right}"
    no = _CASE_NO.search(page_text[: m.start()])
    if no:
        title += f" ({' '.join(no.group(1).split()).title()} No. {' '.join(no.group(2).split()).replace('OF', 'of')})"
    return title


class DocIndex:
    """Slices plus BM25, idf, duplicate counts and a section cross-reference graph."""

    def __init__(
        self,
        doc_id: str,
        name: str,
        slices: list[Slice],
        pages: list[tuple[int | None, str]],
        meta: dict[str, Any] | None = None,
        tokens: list[list[str]] | None = None,
        page_sources: list[str] | None = None,
    ) -> None:
        self.doc_id, self.name, self.slices, self.pages = doc_id, name, slices, pages
        self.meta = meta or {}
        self.page_sources = page_sources or [""] * len(pages)
        self.tokens = (
            tokens
            if tokens is not None and len(tokens) == len(slices)
            else [tokenize(f"{s.heading} {s.text}") for s in slices]
        )
        self.sets = [set(t) for t in self.tokens]
        self.lower = [f"{s.heading} {s.text}".lower() for s in slices]
        self.bm25 = _BM25(self.tokens)
        dup = Counter(_norm(s.text) for s in slices)
        self.dup = [dup[_norm(s.text)] for s in slices]
        self.by_section: dict[str, list[int]] = defaultdict(list)
        self.labels: dict[str, list[str]] = defaultdict(list)  # "12.3" / "schedule c" -> sections
        for i, s in enumerate(slices):
            if not self.by_section[s.section]:
                m = _HEAD_LABEL.match(s.heading or "")
                if m:
                    kind, num = (m.group(1) or "").lower(), m.group(2).lower()
                    self.labels[num].append(s.section)
                    if kind:
                        self.labels[f"{kind} {num}"].append(s.section)
            self.by_section[s.section].append(i)
        # defined terms ("Initial Term" means ... / (the "Initial Term")) -> the slices defining them
        self.definitions: dict[str, list[int]] = defaultdict(list)
        for i, sl in enumerate(slices):
            for a, b in _DEFINES.findall(sl.text):
                term = (a or b).strip().lower()
                if len(term) > 2 and i not in self.definitions[term]:
                    self.definitions[term].append(i)
        self.refs: list[list[str]] = []
        for s in slices:
            keys = []
            for kind, num in _REF.findall(s.text):
                key = f"{kind.lower()} {num.lower()}"
                keys.append(key if key in self.labels else num.lower())
            self.refs.append([k for k in dict.fromkeys(keys) if k in self.labels])

    @classmethod
    def build(cls, doc_id: str, name: str, document: Document) -> DocIndex:
        return cls.build_collection(doc_id, name, [("", document)])

    @classmethod
    def build_collection(
        cls,
        doc_id: str,
        name: str,
        documents: Sequence[tuple[str, Document]],
        skipped: Sequence[dict[str, str]] = (),
    ) -> DocIndex:
        """One index over several files; each slice remembers its file (``source``)."""
        t0 = time.perf_counter()
        slices: list[Slice] = []
        pages: list[tuple[int | None, str]] = []
        page_sources: list[str] = []
        empty_pages = 0
        for k, (source, document) in enumerate(documents):
            for sl in build_slices(document):
                section = f"f{k:04d}{sl.section}" if len(documents) > 1 else sl.section
                slices.append(
                    Slice(
                        f"s{len(slices):06d}" if len(documents) > 1 else sl.id,
                        section,
                        sl.heading,
                        sl.text,
                        sl.page,
                        len(slices),
                        source,
                    )
                )
            for p in document.pages:
                pages.append((p.number, p.text))
                page_sources.append(source)
                empty_pages += len(p.text.strip()) < 5
        index = cls(doc_id, name, slices, pages, page_sources=page_sources)
        index.meta = {
            "name": name,
            "files": len(documents),
            "pages": len(pages),
            "slices": len(slices),
            "sections": len(index.by_section),
            "words": sum(_words(s.text) for s in slices),
            # pages with (almost) no text are usually scanned images: they need OCR first
            "pages_without_text": empty_pages,
            "skipped_files": list(skipped),
            "ingest_ms": round((time.perf_counter() - t0) * 1000, 1),
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        return index

    def document(self) -> Document:
        from longdoc.models import Page

        return Document(
            pages=tuple(Page(text=t, number=n) for n, t in self.pages), source=self.name
        )

    def sources(self) -> list[str]:
        """The files in this index, in order (``[""]`` for a single document)."""
        return list(dict.fromkeys(s.source for s in self.slices)) or [""]

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 2,
            "doc_id": self.doc_id,
            "name": self.name,
            "meta": self.meta,
            "pages": [
                [n, t, src] if src else [n, t]
                for (n, t), src in zip(self.pages, self.page_sources, strict=True)
            ],
            "slices": [s.to_dict() for s in self.slices],
            # cached tokens: loading a 5,000-page index skips re-tokenising (about 40% faster)
            "tokens": [" ".join(t) for t in self.tokens],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> DocIndex:
        slices = [Slice(**s) for s in data["slices"]]
        pages = [(p[0], p[1]) for p in data["pages"]]
        page_sources = [p[2] if len(p) > 2 else "" for p in data["pages"]]
        tokens = [t.split() for t in data["tokens"]] if "tokens" in data else None
        return cls(
            data["doc_id"], data["name"], slices, pages, data.get("meta"), tokens, page_sources
        )

    def idf(self, term: str) -> float:
        """Idf of ``term`` (0.0 for a term the document never uses)."""
        return self.bm25.idf.get(term, 0.0)

    def seen(self, term: str) -> bool:
        return term in self.bm25.idf

    def wcov(self, terms: Sequence[str], token_set: set[str]) -> float:
        """idf-weighted share of ``terms`` present in ``token_set`` (1.0 when no terms)."""
        if not terms:
            return 1.0
        known = [t for t in terms if self.seen(t)]
        if not known:
            return 0.0
        total = sum(self.idf(t) for t in known) or 1.0
        return sum(self.idf(t) for t in known if t in token_set) / total

    def search(self, terms: Sequence[str], k: int) -> list[tuple[int, float]]:
        return self.bm25.search(terms, k)

    def case_of(self, i: int) -> str:
        """The judgment (``A v. B``) slice ``i`` belongs to, in a file of merged judgments; ""."""
        cases = getattr(self, "_cases", None)
        if cases is None:
            by_page: dict[tuple[str, int | None], str] = {}
            current, src_prev = "", None
            for (page, text), src in zip(self.pages, self.page_sources, strict=False):
                if src != src_prev:
                    current, src_prev = "", src
                if _COURT_START.search(text[:3000]):
                    current = case_title(text) or current
                by_page[(src, page)] = current
            cases = [by_page.get((s.source, s.page), "") for s in self.slices]
            self._cases: list[str] = cases
        return cases[i] if 0 <= i < len(cases) else ""

    def graph(self) -> dict[str, Any]:
        """Entity-relationship graph, built on first use and cached.

        Nodes are named entities (codes such as "VX-5312", multi-word names, defined terms).
        Two entities in one sentence are linked; the words between them become the relation
        ("is managed under the internal code"). Numbers in a sentence become facts of its
        entities. Rule-based: it shows what the text states side by side, not inferred meaning.
        """
        cached: dict[str, Any] | None = getattr(self, "_graph", None)
        if cached is not None:
            return cached
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        for i, sl in enumerate(self.slices):
            for sentence in split_sentences(sl.text):
                ents = entities_in(sentence)
                ents += [
                    t
                    for t in self.definitions
                    if t in sentence.lower() and t not in {e.lower() for e in ents}
                ]
                if not ents:
                    continue
                low = sentence.lower()
                for e in ents:
                    node = nodes.setdefault(
                        e.lower(), {"name": e, "mentions": 0, "slices": [], "facts": []}
                    )
                    node["mentions"] += 1
                    if len(node["slices"]) < 50 and i not in node["slices"]:
                        node["slices"].append(i)
                    nums = _numbers(sentence) - _numbers(e)
                    if nums and len(node["facts"]) < 20:
                        node["facts"].append({"text": sentence[:240], "slice": i})
                for a in range(len(ents)):
                    for b in range(a + 1, len(ents)):
                        ea, eb = ents[a].lower(), ents[b].lower()
                        pa, pb = low.find(ea), low.find(eb)
                        if pa < 0 or pb < 0 or ea in eb or eb in ea:
                            continue
                        first, second = (ents[a], ents[b]) if pa < pb else (ents[b], ents[a])
                        between = low[min(pa, pb) + len(first) : max(pa, pb)].strip(" ,;:()\"'")
                        words = between.split()
                        relation = " ".join(words) if 0 < len(words) <= 10 else "mentioned with"
                        edges.append(
                            {"from": first, "to": second, "relation": relation, "slice": i}
                        )
        self._graph: dict[str, Any] = {"nodes": nodes, "edges": edges}
        return self._graph

    def neighbors(self, entity: str) -> list[dict[str, Any]]:
        """Relations of ``entity`` (exact name, or a unique partial match)."""
        g = self.graph()
        key = entity.lower()
        if key not in g["nodes"]:
            matches = [k for k in g["nodes"] if key in k]
            if len(matches) != 1:
                return []
            key = matches[0]
        out = []
        for e in g["edges"]:
            if e["from"].lower() == key:
                out.append(
                    {
                        "entity": e["to"],
                        "relation": e["relation"],
                        "direction": "out",
                        "slice": e["slice"],
                    }
                )
            elif e["to"].lower() == key:
                out.append(
                    {
                        "entity": e["from"],
                        "relation": e["relation"],
                        "direction": "in",
                        "slice": e["slice"],
                    }
                )
        return out

    def defined_in(self, text: str, source: str = "") -> list[int]:
        """Slices defining any defined term used in ``text`` (same file first)."""
        low = text.lower()
        out: list[int] = []
        for term, where in self.definitions.items():
            if re.search(rf"\b{re.escape(term)}\b", low):
                same = [i for i in where if self.slices[i].source == source] or where
                out.append(same[0])
        return out

    def referenced(self, i: int) -> list[int]:
        out: list[int] = []
        for key in self.refs[i]:
            for sec in self.labels[key]:
                if sec != self.slices[i].section:
                    out.extend(self.by_section[sec])
        return out


# -- tasks, decomposition (M4) ---------------------------------------------------------------------


@dataclass
class Task:
    """One focused subtask and its mandatory-evidence checklist."""

    text: str
    terms: list[str]
    entities: list[str]
    key_terms: list[str]
    mandatory: list[str]
    wants_number: bool
    unseen_share: float = 0.0  # share of topical words the document never uses
    aliases: dict[str, int] = field(default_factory=dict)  # alias -> slice index that links it
    hops: list[dict[str, Any]] = field(default_factory=list)

    def entity_keys(self) -> list[str]:
        return [e.lower() for e in self.entities]

    def has_entity(self, lowered: str) -> bool:
        if not self.entities:
            return True
        if all(e in lowered for e in self.entity_keys()):
            return True
        return any(a in lowered for a in self.aliases)


_ANSWER_KIND = frozenset(
    tokenize("date dates day days year years month name names amount figure number title status")
)


def make_task(text: str, index: DocIndex) -> Task:
    entities = entities_in(text)
    codes = [e for e in entities if _CODE.fullmatch(e)]
    if codes:  # a precise identifier is what must match; "Service Kestrel" would also match twins
        entities = codes
    entity_tokens = set(tokenize(" ".join(entities)))
    terms = [t for t in dict.fromkeys(tokenize(text)) if t not in _GENERIC and t not in _EVERYDAY]
    # words naming the kind of answer ("the date of", "the name of") need not occur in the text
    key = [t for t in terms if t not in entity_tokens and t not in _ANSWER_KIND] or [
        t for t in terms if t not in entity_tokens
    ]
    unseen = [t for t in key if not index.seen(t) and t not in _ANSWER_KIND]
    ranked = sorted((t for t in key if index.seen(t)), key=lambda t: -index.idf(t))
    mandatory = [e.lower() for e in entities] + ranked[: (1 if entities else 2)]
    return Task(
        text,
        terms,
        entities,
        key,
        mandatory,
        bool(_WANTS_NUMBER.search(text)),
        round(len(unseen) / len(key), 3) if key else 0.0,
    )


_LIST_OF = re.compile(r"^(?P<head>.*?\b(?:for|of|about))\s+(?P<items>[^,]+(?:,[^,]+)+)$", re.I)
_WH = re.compile(r"\b(which|what|who|whom|whose|when|where|why|how)\b", re.I)
_TOC_LINE = re.compile(r"(?:\.\s?){6,}\s*\d+")
_INSTRUCTION = re.compile(
    r"^(?:answer|reply|respond|give|state|say|start|begin|keep|be|use|cite|quote|explain\s+briefly|"
    r"please\s+answer)\b(?!.*\b(?:what|which|who|when|where|why|how)\b)",
    re.I,
)
_ENUM_Q = re.compile(r"\b(all|every|each|list|enumerate)\b", re.I)
_CHAIN_Q = re.compile(r"\b(directly or|indirectly|through other|via other|transitively)\b", re.I)
_IDENT = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b|\b[A-Z][A-Z0-9]{2,}\d*\b")


def enumerate_all(index: DocIndex, question: str, limit: int = 20) -> list[tuple[int, str]]:
    """Every sentence that states the question's rare terms (for "all"/"every" questions).

    ``ask`` reads the few best passages, which returns one value when the document states
    several. This scans every slice for sentences holding all of the question's rare terms
    (those in few slices), and for "directly or through other ..." questions it follows the
    identifiers those sentences name, so chains of references are collected too.
    """
    n = len(index.slices) or 1
    df: Counter[str] = Counter()
    terms = [
        t for t in dict.fromkeys(tokenize(question)) if t not in _GENERIC and t not in _EVERYDAY
    ]
    for st in index.sets:
        for t in terms:
            if t in st:
                df[t] += 1
    present = [df[t] for t in terms if df[t]]
    if not present:
        return []
    low = min(present)  # keep the terms nearly as rare as the rarest one
    rare = [t for t in terms if 0 < df[t] <= max(2 * low, 3) and df[t] <= max(10, n // 5)]
    valued = [t for t in rare if any(c.isdigit() for c in t)]
    if valued and len(valued) < len(rare) and all(t.isdigit() and len(t) >= 4 for t in valued):
        rare = valued  # a specific value ("assigned the value 1035333") identifies the statements
    if not rare:
        return []
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for i, sl in enumerate(index.slices):
        if all(t in index.sets[i] for t in rare):
            for sent in split_sentences(sl.text) or [sl.text]:
                st = set(tokenize(sent))
                if all(t in st for t in rare) and sent not in seen:
                    seen.add(sent)
                    found.append((i, sent))
    if _CHAIN_Q.search(question):
        asked = set(_IDENT.findall(question))
        frontier = {x for _i, s in found for x in _IDENT.findall(s)} - asked
        known = set(frontier)
        for _round in range(6):
            if not frontier:
                break
            nxt: set[str] = set()
            for i, sl in enumerate(index.slices):
                text = sl.text
                if not any(x in text for x in frontier):
                    continue
                for sent in split_sentences(text) or [text]:
                    if sent in seen or not any(
                        re.search(rf"\b{re.escape(x)}\b", sent) for x in frontier
                    ):
                        continue
                    seen.add(sent)
                    found.append((i, sent))
                    nxt |= set(_IDENT.findall(sent)) - known - asked
            known |= nxt
            frontier = nxt
    return found[:limit]


def decompose(question: str) -> list[str]:
    """Split a multi-part question into self-contained subtasks (at most six)."""
    q = " ".join(question.split()).strip()
    if not q:
        return []
    parts = [p.strip() for p in re.split(r"\?\s*|;\s+", q) if p.strip()]
    # "... ? Answer Yes or No first." is an instruction for the question before it, not a task
    instructions = [p for p in parts if _INSTRUCTION.match(p)]
    parts = [p for p in parts if not _INSTRUCTION.match(p)] or parts
    if instructions and parts is not instructions:
        note = " ".join(s.rstrip(".") + "." for s in instructions)
    else:
        note = ""
    out: list[str] = []
    for part in parts:
        lm = _LIST_OF.match(part)
        if lm:  # "the numbers for A, B, C and D" -> one subtask per item
            items = [
                x.strip(" ,")
                for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", lm["items"])
                if x.strip(" ,")
            ]
            if (
                len(items) >= 2
                and all(len(x.split()) <= 6 for x in items)
                and all(
                    re.search(r"[A-Za-z]", x) for x in items
                )  # "Code, 1908": a year, not an item
                and not any(_WH.search(x) for x in items)  # "laches, and in which case": a clause
            ):
                out += [f"{lm['head']} {x}" for x in items]
                continue
        m = _COMPARE.match(part)
        if m:
            out += [f"What is the {m['attr']} of {m['x']}", f"What is the {m['attr']} of {m['y']}"]
            continue
        splitter = _SPLIT_AND_CLAUSE if _YES_NO.match(part) else _SPLIT_AND
        pieces = [p.strip(" ,") for p in splitter.split(part) if p.strip(" ,")]
        if len(pieces) > 1:
            prefix = _QPREFIX.match(pieces[0])
            fixed = [pieces[0]]
            for piece in pieces[1:]:
                if prefix and not re.match(
                    r"(what|which|who|when|where|how|why|is|are|does|do)\b", piece, re.I
                ):
                    piece = f"{prefix.group(1)} {piece}"
                fixed.append(piece)
            last_q = _QUALIFIER.search(fixed[-1])
            if last_q and entities_in(last_q.group(1)):
                fixed = [f if entities_in(f) else f"{f} {last_q.group(1)}" for f in fixed]
            out += fixed
        else:
            out.append(part)
    tasks = [s if s.endswith("?") else s + "?" for s in out][:6]
    return [f"{s} {note}" for s in tasks] if note else tasks


# -- retrieval, rerank and bridging ----------------------------------------------------------------


@dataclass
class Cand:
    idx: int
    R: float
    via: str = "retrieval"


def retrieve(index: DocIndex, task: Task, k: int) -> list[Cand]:
    """BM25 recall, then rerank on idf-weighted coverage, entity match and phrase match."""
    entity_terms = tokenize(" ".join(task.entities + list(task.aliases)))
    hits = index.search(task.terms + entity_terms, k)
    if not hits:
        return []
    top = hits[0][1] or 1.0
    qtok = tokenize(task.text)
    bigrams = set(pairwise(qtok))
    out = []
    for i, score in hits:
        cov = index.wcov(task.key_terms or task.terms, index.sets[i])
        ent = 1.0 if task.has_entity(index.lower[i]) else 0.0
        big = 0.0
        if bigrams:
            toks = index.tokens[i]
            big = len(bigrams & set(pairwise(toks))) / len(bigrams)
        if task.entities:
            r = 0.3 * score / top + 0.3 * cov + 0.3 * ent + 0.1 * big
        else:
            r = 0.4 * score / top + 0.5 * cov + 0.1 * big
        if _TOC_LINE.search(index.slices[i].text):
            r *= 0.3  # a table of contents ("11. Conclusion ........ 37") names, never states
        out.append(Cand(i, round(r, 4)))
    out.sort(key=lambda c: (-c.R, c.idx))
    return out


def semantic_additions(
    index: DocIndex,
    task: Task,
    cands: list[Cand],
    semantic: dict[int, float],
    window: int,
    extra: int,
) -> list[Cand]:
    """The best meaning-based matches that keyword retrieval left out of its top ``window``.

    They are added to the context, never swapped in: score mixing and rank fusion both pushed
    keyword matches out of the small context on the contract benchmark, so neither is used.
    """
    if not semantic or extra <= 0:
        return []
    kept = {c.idx for c in cands[:window]}
    top_cos = max(semantic.values()) or 1.0
    out: list[Cand] = []
    for i in sorted(semantic, key=lambda j: (-semantic[j], j)):
        if len(out) >= extra:
            break
        if i in kept or (task.entities and not task.has_entity(index.lower[i])):
            continue
        out.append(Cand(i, round(max(0.0, semantic[i]) / top_cos, 4), "semantic"))
    return out


def bridge(index: DocIndex, task: Task, cands: list[Cand], max_hops: int = 2) -> list[Cand]:
    """Multi-hop dependency resolution through aliases and codes (e.g. a project's budget code)."""
    if not task.entities or not task.key_terms:
        return []
    for c in cands[:10]:
        if (
            task.has_entity(index.lower[c.idx])
            and index.wcov(task.key_terms, index.sets[c.idx]) >= 0.6
        ):
            return []  # the fact is stated directly about the entity
    added: list[Cand] = []
    keys = set(task.entity_keys())
    for _hop in range(max_hops):
        votes: Counter[str] = Counter()
        source: dict[str, tuple[int, str]] = {}
        for c in cands[:15] + added:
            low = index.lower[c.idx]
            if not task.has_entity(low):
                continue
            for sent in split_sentences(index.slices[c.idx].text):
                sl = sent.lower()
                if not (any(e in sl for e in keys) or any(a in sl for a in task.aliases)):
                    continue
                for b in entities_in(sent):
                    bl = b.lower()
                    if bl in keys or bl in task.aliases or any(bl in e or e in bl for e in keys):
                        continue
                    votes[bl] += 1
                    source.setdefault(bl, (c.idx, sent))
        if not votes:  # fall back to the entity graph (relations stated anywhere in the document)
            for ent in task.entities:
                for nb in index.neighbors(ent):
                    bl = nb["entity"].lower()
                    if bl not in keys and bl not in task.aliases:
                        votes[bl] += 1
                        source.setdefault(
                            bl,
                            (
                                nb["slice"],
                                next(
                                    (
                                        s
                                        for s in split_sentences(index.slices[nb["slice"]].text)
                                        if bl in s.lower()
                                    ),
                                    index.slices[nb["slice"]].text,
                                ),
                            ),
                        )
        found = False
        for alias, _n in votes.most_common(3):
            for i, _score in index.search(task.key_terms + tokenize(alias), 12):
                if alias in index.lower[i] and index.wcov(task.key_terms, index.sets[i]) >= 0.5:
                    src, sent = source[alias]
                    task.aliases[alias] = src
                    task.hops.append(
                        {
                            "from": task.entities[0],
                            "to": alias,
                            "via_slice": index.slices[src].id,
                            "sentence": sent,
                            "fact_slice": index.slices[i].id,
                        }
                    )
                    added += [Cand(src, 1.0, "hop-source"), Cand(i, 1.0, f"bridge:{alias}")]
                    found = True
                    break
            if found:
                break
        if not found or index.wcov(task.key_terms, index.sets[added[-1].idx]) >= 0.6:
            break
    return added


# -- PACO: position-aware context orchestration (M2, M7) -------------------------------------------


class EidCounter:
    """Thread-safe evidence numbering (E1, E2, ...) shared by parallel subtasks."""

    def __init__(self) -> None:
        self._n = 0
        self._lock = threading.Lock()

    def next(self) -> str:
        with self._lock:
            self._n += 1
            return f"E{self._n}"


@dataclass
class Evidence:
    eid: str
    idx: int
    text: str
    R: float
    via: str
    position: int = 0
    dependency_of: str | None = None
    kept_ratio: float = 1.0


@dataclass
class Options:
    """Pipeline switches. All on = RM3-RAG++; the ``fine_slicing`` preset switches most off."""

    decompose: bool = True
    bridge: bool = True
    paco: bool = True
    compress: bool = True
    graph: bool = True
    coverage_loop: bool = True
    memory: bool = True
    # with an LLM, a document this short (in characters) is given to the model whole, in
    # document order: retrieval can only lose evidence the model could have read (0 = never)
    full_context_chars: int = 12_000
    enumerate: bool = True  # "all"/"every" questions: scan the whole document for every statement
    passes: str = "auto"  # auto | always | off
    budget_tokens: int = 900
    candidates: int = 40
    max_items: int = 6
    max_depth: int = 3
    lam: float = 0.02
    mu: float = 0.35
    route: str = "llm"  # llm | hybrid  (used only when an LLM is configured)
    semantic_extra: int = 2  # meaning-based passages added beyond the keyword context
    parallel: int = 4  # subtasks answered at the same time (LLM only)
    synthesize: bool = False  # one LLM pass that merges subtask findings into one answer
    knowledge: bool = True  # reuse validated answers from earlier sessions (governed memory)
    strict: bool = True  # re-cite under-cited claims, remove claims the evidence does not support
    # when the LLM answers NOT FOUND, ask once more with the full text of its evidence, the
    # neighbouring slices (headers and bodies are often split) and a few more candidates
    retry_not_found: bool = True
    judge: bool = (
        False  # the LLM checks each claim against its cited evidence (also on with synthesize)
    )

    @classmethod
    def fine_slicing(cls) -> Options:
        return cls(
            decompose=False,
            bridge=False,
            paco=False,
            compress=False,
            graph=False,
            coverage_loop=False,
            memory=False,
            passes="off",
        )


def curve_value(profile: dict[str, Any], x: float) -> float:
    """Positional effectiveness P(x), x in [0, 1], by linear interpolation of the profile curve."""
    pts = profile.get("curve") or [1.0]
    if len(pts) == 1:
        return float(pts[0])
    pos = x * (len(pts) - 1)
    lo = math.floor(pos)
    hi = min(len(pts) - 1, lo + 1)
    return float(pts[lo] + (pts[hi] - pts[lo]) * (pos - lo))


FLAT_PROFILE: dict[str, Any] = {
    "name": "flat",
    "curve": [1.0],
    "source": "order-independent reasoner",
}
U_PROFILE: dict[str, Any] = {
    "name": "u-shape (prior)",
    "curve": [1.0, 0.85, 0.75, 0.85, 1.0],
    "source": "prior from Liu et al. 2023; replace with bench --calibrate",
}


def _compress(index: DocIndex, task: Task, i: int) -> tuple[str, float]:
    """Keep the sentences that bear on the task; paragraph breaks are preserved."""
    original = index.slices[i].text
    paragraphs = [split_sentences(p) for p in re.split(r"\n\s*\n", original) if p.strip()]
    flat = [(pi, s) for pi, sents in enumerate(paragraphs) for s in sents]
    if len(flat) <= 1:
        return original, 1.0
    terms = set(task.terms)
    keep: set[int] = set()
    best, best_score = 0, -1
    for j, (_pi, sentence) in enumerate(flat):
        sl = sentence.lower()
        score = len(set(tokenize(sentence)) & terms)
        score += 2 if any(e in sl for e in task.entity_keys()) else 0
        score += 2 if any(a in sl for a in task.aliases) else 0
        if score > best_score:
            best, best_score = j, score
        if score > 0:
            keep.add(j)
    keep.add(best)
    out: list[str] = []
    for j in sorted(keep):
        if out:
            out.append("\n\n" if flat[j][0] != flat[j - 1][0] or j - 1 not in keep else " ")
        out.append(flat[j][1])
    text = "".join(out)
    return text, round(len(text) / max(1, len(original)), 3)


def orchestrate(
    index: DocIndex,
    task: Task,
    cands: list[Cand],
    opts: Options,
    profile: dict[str, Any],
    counter: EidCounter,
) -> tuple[list[Evidence], dict[str, Any]]:
    """Select, compress and position evidence for one subtask."""

    def new_eid() -> str:
        return counter.next()

    pool = cands[: opts.candidates]
    chosen: list[Cand] = []
    used = 0
    meta: dict[str, Any] = {"budget_tokens": opts.budget_tokens, "omitted": []}

    def cost(c: Cand) -> int:
        return _tokens_est(index.slices[c.idx].text)

    def fits(c: Cand) -> bool:
        return used + cost(c) <= opts.budget_tokens or not chosen

    if not opts.paco:  # plain fine-slicing RAG: top-k by score within the budget, relevance order
        for c in pool:
            if len(chosen) >= opts.max_items:
                break
            if fits(c):
                chosen.append(c)
                used += cost(c)
        plain = [Evidence(new_eid(), c.idx, index.slices[c.idx].text, c.R, c.via) for c in chosen]
        for pos, it in enumerate(plain):
            it.position = pos
        meta.update(used_tokens=used, order="relevance")
        return plain, meta

    # 1. Mandatory evidence and resolved dependencies (hops) first.
    for c in pool:
        if c.via != "retrieval" and c not in chosen and fits(c):
            chosen.append(c)
            used += cost(c)
    for m in task.mandatory:
        if any(_has(task, m, index.lower[c.idx], index.sets[c.idx]) for c in chosen):
            continue
        for c in pool:
            if _has(task, m, index.lower[c.idx], index.sets[c.idx]):
                if fits(c):
                    chosen.append(c)
                    used += cost(c)
                else:
                    meta["omitted"].append(index.slices[c.idx].id)
                break
    # 2. Greedy: maximise R*Q - lambda*tokens - mu*redundancy.
    while len(chosen) < opts.max_items:
        best: tuple[float, Cand] | None = None
        for c in pool:
            if c in chosen or not fits(c):
                continue
            red = max(
                (
                    len(index.sets[c.idx] & index.sets[o.idx])
                    / max(1, len(index.sets[c.idx] | index.sets[o.idx]))
                    for o in chosen
                ),
                default=0.0,
            )
            q = 0.85 if _words(index.slices[c.idx].text) < 8 else 1.0
            q *= 0.9 if index.dup[c.idx] > 2 else 1.0
            value = c.R * q - opts.lam * cost(c) / 100 - opts.mu * red
            if best is None or value > best[0]:
                best = (value, c)
        if best is None or best[0] <= 0.05:
            break
        chosen.append(best[1])
        used += cost(best[1])
    # 3. Knowledge-graph dependency expansion ("see Section 12.3").
    deps: dict[int, int] = {}
    if opts.graph and chosen:
        # defined terms used in the question or in the best evidence bring their definitions
        anchor = chosen[0].idx
        text = f"{task.text} {index.slices[anchor].text}"
        for j in index.defined_in(text, index.slices[anchor].source)[:2]:
            if (
                j not in deps
                and all(o.idx != j for o in chosen)
                and used + _tokens_est(index.slices[j].text) <= opts.budget_tokens * 1.25
            ):
                deps[j] = anchor
                used += _tokens_est(index.slices[j].text)
    if opts.graph:
        for c in list(chosen):
            for j in index.referenced(c.idx):
                if j in deps or any(o.idx == j for o in chosen):
                    continue
                if (
                    index.wcov(task.key_terms or task.terms, index.sets[j]) >= 0.5
                    and used + _tokens_est(index.slices[j].text) <= opts.budget_tokens * 1.25
                ):
                    deps[j] = c.idx
                    used += _tokens_est(index.slices[j].text)
                    break
    # 4. Compression to the sentences that matter (originals stay addressable by slice id).
    items: list[Evidence] = []
    for c in chosen:
        text, ratio = (
            _compress(index, task, c.idx) if opts.compress else (index.slices[c.idx].text, 1.0)
        )
        if opts.compress and c.via == "retrieval" and items and not _bears_on(task, text):
            continue  # matched only through its section heading: no sentence bears on the task
        items.append(Evidence(new_eid(), c.idx, text, c.R, c.via, kept_ratio=ratio))
    # 5. Positioning: strongest evidence into the slots the model uses best.
    n = len(items)
    slots = sorted(
        range(n), key=lambda j: (-curve_value(profile, j / (n - 1) if n > 1 else 0.0), j)
    )
    ranked = sorted(items, key=lambda it: (-it.R, it.idx))
    placed: list[Evidence | None] = [None] * n
    for it, slot in zip(ranked, slots, strict=True):
        placed[slot] = it
    ordered = [it for it in placed if it is not None]
    final: list[Evidence] = []
    for it in ordered:
        final.append(it)
        for j, parent in deps.items():
            if parent == it.idx:
                text, ratio = (
                    _compress(index, task, j) if opts.compress else (index.slices[j].text, 1.0)
                )
                final.append(
                    Evidence(
                        new_eid(),
                        j,
                        text,
                        it.R * 0.8,
                        "reference",
                        dependency_of=it.eid,
                        kept_ratio=ratio,
                    )
                )
    for pos, it in enumerate(final):
        it.position = pos
    n_final = len(final)

    def utility(seq: list[Evidence]) -> float:
        return sum(
            e.R * curve_value(profile, k / (n_final - 1) if n_final > 1 else 0.0)
            for k, e in enumerate(seq)
        )

    meta.update(
        used_tokens=sum(_tokens_est(e.text) for e in final),
        order=profile.get("name", "flat"),
        utility_paco=round(utility(final), 3),
        utility_relevance=round(utility(sorted(final, key=lambda e: -e.R)), 3),
        references_added=len(deps),
    )
    return final, meta


def _bears_on(task: Task, text: str) -> bool:
    """True if ``text`` itself (not its heading) shares a key term or an entity with the task."""
    low = text.lower()
    if any(e in low for e in task.entity_keys()) or any(a in low for a in task.aliases):
        return True
    return bool(set(tokenize(text)) & set(task.key_terms or task.terms))


def _has(task: Task, item: str, lowered: str, token_set: set[str]) -> bool:
    if item in task.entity_keys():
        return item in lowered or any(a in lowered for a in task.aliases)
    return item in token_set


# -- reasoners (multi-model routing) ---------------------------------------------------------------


@dataclass
class Finding:
    text: str
    cited: list[str]
    not_found: bool
    model: str
    conflict: dict[str, Any] | None = None
    usage: dict[str, int] = field(default_factory=dict)


class ExtractiveReasoner:
    """Quotes the best supporting sentence(s). No model, deterministic, order-independent."""

    name = "extractive"

    def reason(
        self,
        task: Task,
        items: list[Evidence],
        index: DocIndex,
        memory: list[dict[str, Any]] | None = None,
    ) -> Finding:
        if task.unseen_share >= 0.5:  # most topical words never occur in the document
            return Finding(NOT_FOUND, [], True, self.name)
        scored: list[tuple[float, float, int, str, Evidence]] = []
        other_codes_ok = set(task.entity_keys()) | set(task.aliases)
        for it in items:
            if not task.has_entity(index.lower[it.idx]):
                continue
            sents = split_sentences(it.text)
            names = [
                any(e in x.lower() for e in other_codes_ok) if task.entities else False
                for x in sents
            ]
            for n, s in enumerate(sents):
                st = set(tokenize(s))
                terms = task.key_terms or task.terms
                own = index.wcov(terms, st)
                cov = index.wcov(terms, st | set(tokenize(index.slices[it.idx].heading)))
                ent = names[n]
                # "the latter was arrested on ..." right after the sentence naming the person:
                # the entity is referred to, not named, so it earns part of the credit
                near = not ent and any(names[j] for j in (n - 1, n + 1) if 0 <= j < len(sents))
                foreign = any(c.lower() not in other_codes_ok for c in _CODE.findall(s))
                score = 2 * own + 0.5 * cov + (1.5 if ent else 1.0 if near else 0)
                score -= 1.5 if foreign and not (ent or near) else 0
                score += 0.3 if task.wants_number and _NUM.search(s) else 0
                scored.append((score, cov, it.position, s, it))
        if not scored:
            return Finding(NOT_FOUND, [], True, self.name)
        scored.sort(key=lambda x: (-x[0], x[2]))
        best = scored[0]
        if best[1] < 0.5 or best[0] < 1.0:
            adjacent = self._adjacent(task, items, index)
            if adjacent is not None:
                text, it = adjacent
                return Finding(f'"{text}" [{it.eid}]', [it.eid], False, self.name)
            pair = self._pair(task, scored, items, index)
            if pair is None:
                return Finding(NOT_FOUND, [], True, self.name)
            parts = [f'"{x[3]}" [{x[4].eid}]' for x in pair]
            return Finding(
                " ".join(parts), list(dict.fromkeys(x[4].eid for x in pair)), False, self.name
            )
        picks = [best]
        conflict = _detect_conflict(task, scored, index)
        if conflict:
            picks = [x for x in scored if x[3] in conflict["sentences"]][:3]
        else:
            covered = set(tokenize(best[3])) | set(task.entity_keys())
            for cand in scored[1:6]:
                gain = [
                    t for t in task.key_terms if t in set(tokenize(cand[3])) and t not in covered
                ]
                if gain and cand[1] >= 0.3 and cand[4].idx != best[4].idx:
                    picks.append(cand)
                    covered |= set(tokenize(cand[3]))
                    break
            if task.wants_number and not _NUM.search(best[3]):
                for cand in scored[1:6]:
                    if _NUM.search(cand[3]) and cand[1] >= 0.5 and cand not in picks:
                        picks.append(cand)
                        break
        # a fact found through an alias is preceded by the sentence that links the alias
        for hop in task.hops:
            if any(hop["to"] in p[3].lower() for p in picks):
                for it in items:
                    if index.slices[it.idx].id == hop["via_slice"] and all(
                        p[3] != hop["sentence"] for p in picks
                    ):
                        picks.insert(0, (0.0, 1.0, it.position, hop["sentence"], it))
                        break
        parts = [f'"{p[3]}" [{p[4].eid}]' for p in picks]
        text = " ".join(parts)
        if conflict:
            text = "Conflicting evidence: " + " vs ".join(parts)
        return Finding(
            text, list(dict.fromkeys(p[4].eid for p in picks)), False, self.name, conflict
        )

    @staticmethod
    def _adjacent(
        task: Task, items: list[Evidence], index: DocIndex
    ) -> tuple[str, Evidence] | None:
        """Two consecutive sentences of one passage that together answer the question.

        "... the Special Leave Petition and Review Petition have been dismissed. But the lis has
        not ended in this case ..." states the subject in one sentence and the answer in the next;
        neither alone covers the question. The pair must name the question's entity and cover at
        least 60% of its key terms (weighted by rarity).
        """
        terms = task.key_terms or task.terms
        if len(terms) < 2 or not task.entities:
            return None
        keys = set(task.entity_keys()) | set(task.aliases)
        best: tuple[float, str, Evidence] | None = None
        for it in items:
            if not task.has_entity(index.lower[it.idx]):
                continue
            sents = split_sentences(it.text)
            for a, b in itertools.pairwise(sents):
                both = f"{a} {b}"
                if not any(e in both.lower() for e in keys):
                    continue
                single = max(index.wcov(terms, set(tokenize(x))) for x in (a, b))
                cov = index.wcov(terms, set(tokenize(both)))
                if cov >= 0.6 and cov > single + 0.1 and (best is None or cov > best[0]):
                    best = (cov, both, it)
        return (best[1], best[2]) if best else None

    @staticmethod
    def _pair(
        task: Task, scored: list[Any], items: list[Evidence], index: DocIndex
    ) -> list[Any] | None:
        """Multi-hop support: two sentences from different passages that together cover the question.

        No single sentence covers enough of the question (a two-step question states its facts in
        two places), so pair the best entity sentence with a sentence from another passage; the
        partner need not name the question's entity (it is about the bridge entity).
        """
        terms = task.key_terms or task.terms
        if len(terms) < 3:
            return None
        others = []
        for it in items:
            for s2 in split_sentences(it.text):
                others.append(
                    (set(tokenize(s2)) | set(tokenize(index.slices[it.idx].heading)), s2, it)
                )
        best_pair, best_cov = None, 0.0
        for a in scored[:6]:
            ta = set(tokenize(a[3])) | set(tokenize(index.slices[a[4].idx].heading))
            if index.wcov(terms, ta) < 0.25:
                continue
            for tb, s2, it in others:
                if it.idx == a[4].idx or index.wcov(terms, tb) < 0.2:
                    continue
                cov = index.wcov(terms, ta | tb)
                if cov > best_cov:
                    best_pair, best_cov = (a, (0.0, cov, it.position, s2, it)), cov
        if best_pair is None or best_cov < 0.7:
            return None
        return list(best_pair)


def _detect_conflict(task: Task, scored: list[Any], index: DocIndex) -> dict[str, Any] | None:
    """Two strong sentences about the same entity with different numbers = contradiction."""
    if not task.wants_number:
        return None
    qnums = _numbers(task.text)
    strong = [
        x
        for x in scored
        if x[1] >= 0.8
        and (
            not task.entities
            or any(e in x[3].lower() for e in task.entity_keys() + list(task.aliases))
        )
    ]
    by_sentence: dict[str, tuple[str, set[str], Evidence]] = {}
    for x in strong:
        nums = _numbers(x[3]) - qnums
        key = _norm(x[3])
        if nums and key not in by_sentence:  # compare statements, even within one slice
            by_sentence[key] = (x[3], nums, x[4])
    vals = list(by_sentence.values())

    def words(text: str) -> set[str]:
        return {t for t in tokenize(text) if not t.isdigit()}

    for a in range(len(vals)):
        for b in range(a + 1, len(vals)):
            wa, wb = words(vals[a][0]), words(vals[b][0])
            similar = len(wa & wb) / max(1, min(len(wa), len(wb))) >= 0.75
            if similar and vals[a][1].isdisjoint(vals[b][1]):
                return {
                    "values": [sorted(vals[a][1]), sorted(vals[b][1])],
                    "sentences": [vals[a][0], vals[b][0]],
                    "eids": [vals[a][2].eid, vals[b][2].eid],
                }
    return None


def normalize_citations(text: str) -> str:
    """Repair the citation styles small models write, so no supported claim is lost.

    ``(E2)``, ``(E2, E3)``, ``[E2, E3]`` and ``E2`` become ``[E2]``-style citations, and a
    citation written after the full stop (``... content. [E1]``) moves back into its sentence.
    """

    def brackets(m: re.Match[str]) -> str:
        return "".join(f"[{e}]" for e in re.findall(r"E\d+", m.group(0)))

    text = re.sub(r"[(\[]\s*E\d+(?:(?:\s*[,;&]\s*|\s+)(?:and\s+)?E\d+)*\s*[)\]]", brackets, text)
    text = re.sub(r"(?<![\[\w])E(\d+)\b(?!\])", r"[E\1]", text)
    return re.sub(r"([.!?])((?:\s*\[E\d+\])+)(?=\s|$)", r"\2\1", text)


class LLMReasoner:
    """Asks a language model to answer from the focused evidence, with [E#] citations."""

    SYSTEM = (
        "You answer questions about a document using ONLY the numbered evidence. Cite every fact "
        "like [E2]. Answer in one or two short sentences. If the evidence does not answer the "
        "question, reply exactly: NOT FOUND. If pieces of evidence disagree, give every value "
        "with its citation. If the question can be answered yes or no, start with Yes or No."
    )

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        name: str | None = None,
        max_tokens: int = 160,
        suffix: str = "",
    ) -> None:
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.name = name or model
        self.suffix = suffix  # e.g. Qwen3's /no_think switch

    def reason(
        self,
        task: Task,
        items: list[Evidence],
        index: DocIndex,
        memory: list[dict[str, Any]] | None = None,
    ) -> Finding:
        if not items:
            return Finding(NOT_FOUND, [], True, self.name)
        lines = []
        for it in items:
            s = index.slices[it.idx]
            case = index.case_of(it.idx)
            where = f"{s.where()}; {case}" if case else s.where()
            lines.append(f"[{it.eid}] ({where}; {s.heading[:60] or 'untitled'}) {it.text}")
        mem = ""
        if memory:
            facts = "\n".join(f"- {f['question']} -> {f['answer'][:200]}" for f in memory[-3:])
            mem = f"<verified_memory>\n{facts}\n</verified_memory>\n"
        user = (
            f"{mem}<evidence>\n" + "\n".join(lines) + "\n</evidence>\n"
            f"<question>{task.text}</question>{self.suffix}"
        )
        msg = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.SYSTEM,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(getattr(b, "text", "") for b in getattr(msg, "content", [])).strip()
        # reasoning models (Qwen3, DeepSeek-R1) may prepend <think>...</think>; keep only the answer
        text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S | re.I).strip()
        # small models sometimes echo the prompt; nothing after an echoed tag is an answer
        text = re.split(r"</?(?:evidence|question|verified_memory|objective)>", text, maxsplit=1)[
            0
        ].strip()
        text = normalize_citations(text)
        usage = getattr(msg, "usage", None)
        valid = {it.eid for it in items}
        cited = [e for e in dict.fromkeys(_CITE.findall(text)) if e in valid]
        upper = text.upper()
        not_found = (
            upper.startswith("NOT FOUND") or ("NOT FOUND" in upper and not cited) or not text
        )
        return Finding(
            NOT_FOUND if not_found else text,
            [] if not_found else cited,
            not_found,
            self.name,
            usage={
                "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            },
        )

    # -- verification, coverage and positional passes (M5, M6) ----------------------------------------

    JUDGE = (
        "You check one claim against the quoted evidence. Answer YES only if the evidence states "
        "the claim, including what each number refers to. Answer NO if the evidence is about a "
        "different subject, party or clause, or does not state it. Reply with YES or NO only."
    )

    def judge(self, claim: str, evidence: str) -> bool:
        """True if the model says ``evidence`` supports ``claim`` (an entailment check)."""
        msg = self.client.beta.messages.create(
            model=self.model,
            max_tokens=8,
            system=self.JUDGE,
            messages=[
                {
                    "role": "user",
                    "content": f"<evidence>{evidence}</evidence>\n<claim>{claim}</claim>{self.suffix}",
                }
            ],
        )
        text = "".join(getattr(b, "text", "") for b in getattr(msg, "content", []))
        text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S | re.I).strip().upper()
        return text.startswith("YES")

    def synthesize(self, question: str, findings: list[Finding]) -> Finding:
        """Merge subtask findings into one answer, keeping their [E#] citations, adding nothing."""
        parts = "\n".join(f"- {f.text}" for f in findings if not f.not_found)
        user = (
            f"<findings>\n{parts}\n</findings>\n<question>{question}</question>{self.suffix}\n"
            "Combine the findings into one short answer to the question. Keep every [E#] citation "
            "next to the fact it supports. Do not add any fact that is not in the findings."
        )
        msg = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens * 2,
            system=self.SYSTEM,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(getattr(b, "text", "") for b in getattr(msg, "content", [])).strip()
        text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S | re.I).strip()
        known = {e for f in findings for e in f.cited}
        cited = [e for e in dict.fromkeys(_CITE.findall(text)) if e in known]
        return Finding(text or NOT_FOUND, cited, not text, self.name)


def verify(
    findings: list[Finding], items: dict[str, Evidence], index: DocIndex, question: str = ""
) -> dict[str, Any]:
    """Check every numeric or cited claim against the evidence.

    * supported: each number is in the cited evidence (its text, page or heading) or the question;
    * under-cited: a number is in the context, but not in the evidence the claim cites
      (a citation-completeness problem, not an invented fact);
    * unsupported: a number appears nowhere in the context (hallucinated), or nothing is cited.
    """
    claims = supported = 0
    unsupported: list[str] = []
    under_cited: list[str] = []
    invalid: list[str] = []
    allowed_q = _numbers(question)

    def numbers_of(eids: Sequence[str]) -> set[str]:
        out: set[str] = set()
        for c in eids:
            if c in items:
                sl = index.slices[items[c].idx]
                out |= _numbers(
                    f"{sl.text} {sl.heading} {sl.page or ''} {index.case_of(items[c].idx)}"
                )
        return out

    context_numbers = numbers_of(list(items))
    for f in findings:
        if f.not_found:
            continue
        for sentence in split_sentences(f.text.replace('" [', '"[')) or [f.text]:
            cites = _CITE.findall(sentence) or (f.cited if len(f.cited) == 1 else [])
            nums = _numbers(sentence) - allowed_q
            if not nums and not cites:
                continue
            claims += 1
            bad = [c for c in cites if c not in items]
            invalid += bad
            cited_numbers = numbers_of(cites)
            codes = {c.lower() for c in _CODE.findall(sentence)}
            cited_text = " ".join(
                f"{index.case_of(items[c].idx)} {index.slices[items[c].idx].heading} "
                f"{index.slices[items[c].idx].text}".lower()
                for c in cites
                if c in items
            )
            ids_ok = all(code in cited_text for code in codes)
            if cites and not bad and nums <= cited_numbers and ids_ok:
                supported += 1
            elif cites and not bad and nums <= context_numbers:
                under_cited.append(sentence[:200])
            else:
                unsupported.append(sentence[:200])
    return {
        "claims": claims,
        "supported": supported,
        "under_cited": under_cited,
        "unsupported": unsupported,
        "invalid_citations": sorted(set(invalid)),
    }


def judge_finding(
    f: Finding,
    items: dict[str, Evidence],
    index: DocIndex,
    llm: LLMReasoner,
    log: list[dict[str, str]],
) -> Finding:
    """Ask the model whether each cited claim is stated by its evidence; drop the ones it denies.

    Catches what number-and-ID checks cannot: a right number attached to the wrong subject.
    Costs one short model call per claim.
    """
    if f.not_found:
        return f
    kept: list[str] = []
    cited: list[str] = []
    for sentence in split_sentences(f.text.replace('" [', '"[')) or [f.text]:
        cites = [c for c in _CITE.findall(sentence) if c in items]
        if not cites:
            kept.append(sentence)
            continue
        evidence = " ".join(index.slices[items[c].idx].text for c in cites)[:3000]
        if llm.judge(_CITE.sub("", sentence).strip(), evidence):
            kept.append(sentence)
            cited += cites
        else:
            log.append({"action": "removed (judge)", "claim": sentence[:200]})
    if not cited:
        return Finding(NOT_FOUND, [], True, f.model, f.conflict, f.usage)
    return Finding(
        " ".join(kept).strip(), list(dict.fromkeys(cited)), False, f.model, f.conflict, f.usage
    )


def _names_all(
    codes: set[str], eids: Sequence[str], items: dict[str, Evidence], index: DocIndex
) -> bool:
    """True if the cited evidence, taken together, names every identifier in ``codes``."""
    low = " ".join(
        f"{index.case_of(items[e].idx)} {index.slices[items[e].idx].heading} "
        f"{index.slices[items[e].idx].text}".lower()
        for e in eids
    )
    return all(code in low for code in codes)


def _backing_set(
    nums: set[str],
    codes: set[str],
    items: dict[str, Evidence],
    index: DocIndex,
    nums_of: Callable[[str], set[str]],
    limit: int = 3,
) -> list[str]:
    """Smallest set of evidence (greedy, at most ``limit``) covering a claim's numbers and IDs.

    Two-hop claims ("Project X, under code Y, has budget Z") need two passages.
    """
    chosen: list[str] = []
    need_nums, need_codes = set(nums), set(codes)

    def text(e: str) -> str:
        sl = index.slices[items[e].idx]
        return f"{sl.heading} {sl.text}".lower()

    while (need_nums or need_codes) and len(chosen) < limit:
        best, gain = None, 0
        for e in items:
            if e in chosen:
                continue
            g = len(need_nums & nums_of(e)) * 2 + sum(c in text(e) for c in need_codes)
            if g > gain:
                best, gain = e, g
        if best is None:
            return []
        chosen.append(best)
        need_nums -= nums_of(best)
        need_codes = {c for c in need_codes if c not in text(best)}
    return chosen if not need_nums and not need_codes else []


def repair_finding(
    f: Finding,
    items: dict[str, Evidence],
    index: DocIndex,
    question: str,
    log: list[dict[str, str]],
) -> Finding:
    """Strict mode: every remaining claim is backed by the evidence it cites.

    A claim whose numbers are in other context evidence is re-cited to that evidence; a claim
    whose numbers appear in no evidence is removed (and logged). If nothing is left, the answer
    becomes NOT FOUND. This trades completeness for precision, and the trade is measured in bench.
    """
    if f.not_found:
        return f
    allowed = _numbers(question)

    def nums_of(eid: str) -> set[str]:
        sl = index.slices[items[eid].idx]
        return _numbers(f"{sl.text} {sl.heading} {sl.page or ''} {index.case_of(items[eid].idx)}")

    kept: list[str] = []
    cited: list[str] = []
    for sentence in split_sentences(f.text.replace('" [', '"[')) or [f.text]:
        cites = [c for c in _CITE.findall(sentence) if c in items] or (
            f.cited if len(f.cited) == 1 else []
        )
        nums = _numbers(sentence) - allowed
        if not nums:
            kept.append(sentence)
            cited += cites
            continue
        codes = {c.lower() for c in _CODE.findall(sentence)}
        have: set[str] = set().union(*(nums_of(c) for c in cites)) if cites else set()
        if cites and nums <= have and _names_all(codes, cites, items, index):
            kept.append(sentence)
            cited += cites
            continue
        backing = _backing_set(nums, codes, items, index, nums_of)
        if backing:  # one passage, or a few that together state the claim (multi-hop)
            fixed = (
                _CITE.sub("", sentence).rstrip(" .")
                + " "
                + "".join(f"[{e}]" for e in backing)
                + "."
            )
            log.append({"action": "re-cited", "claim": sentence[:200], "to": ",".join(backing)})
            kept.append(fixed)
            cited += backing
        else:
            log.append({"action": "removed", "claim": sentence[:200]})

    def backed_later(n: int) -> bool:
        """True if the next citation's passages state most of this uncited sentence.

        Models often cite once at the end: "He first said X. Later he said Y [E1]."
        """
        later = next((k for k in kept[n + 1 :] if _CITE.search(k)), "")
        eids = [c for c in _CITE.findall(later) if c in items]
        words = set(tokenize(_CITE.sub(" ", kept[n])))
        if not eids or not words:
            return False
        have: set[str] = set().union(*(index.sets[items[e].idx] for e in eids))
        return len(words & have) / len(words) >= 0.6

    text = (
        " ".join(
            k
            for n, k in enumerate(kept)
            # a cited or numeric claim, the opening Yes/No verdict the cited sentences back, or a
            # sentence the next citation supports
            if _CITE.search(k)
            or _numbers(k)
            or (n == 0 and re.match(r"(?i)(yes|no)\b", k))
            or backed_later(n)
        ).strip()
        or " ".join(kept).strip()
    )
    if not cited or not text:
        return Finding(NOT_FOUND, [], True, f.model, f.conflict, f.usage)
    return Finding(text, list(dict.fromkeys(cited)), False, f.model, f.conflict, f.usage)


def coverage_table(
    task: Task, cands: list[Cand], items: list[Evidence], finding: Finding, index: DocIndex
) -> tuple[list[dict[str, Any]], float]:
    cited_ids = {it.idx for it in items if it.eid in finding.cited}
    cited_low = " ".join(index.lower[i] for i in cited_ids) + " " + finding.text.lower()
    cited_set: set[str] = set().union(*(index.sets[i] for i in cited_ids)) if cited_ids else set()
    cited_set |= set(tokenize(finding.text))
    rows: list[dict[str, Any]] = []
    for m in task.mandatory:
        retrieved = any(_has(task, m, index.lower[c.idx], index.sets[c.idx]) for c in cands)
        injected = any(
            _has(task, m, it.text.lower(), set(tokenize(it.text)))
            or _has(task, m, index.lower[it.idx], index.sets[it.idx])
            for it in items
        )
        evaluated = (not finding.not_found) and _has(task, m, cited_low, cited_set)
        status = (
            "verified"
            if evaluated
            else "overlooked"
            if injected
            else "omitted"
            if retrieved
            else "missing"
        )
        rows.append(
            {
                "item": m,
                "retrieved": retrieved,
                "injected": injected,
                "evaluated": evaluated,
                "status": status,
            }
        )
    ratio = sum(bool(r["evaluated"]) for r in rows) / len(rows) if rows else 1.0
    return rows, round(ratio, 3)


def _signature(f: Finding, items: dict[str, Evidence]) -> str:
    if f.not_found:
        return "NOT_FOUND"
    slices = sorted({items[e].idx for e in f.cited if e in items})
    return f"{sorted(_numbers(f.text))}|{slices}"


# -- session memory (M3, M8) -----------------------------------------------------------------------


class SessionMemory:
    """Structured task state per session; only validated answers are written back."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.state: dict[str, Any] = {
            "task": None,
            "turns": 0,
            "verified_facts": [],
            "entities": [],
            "pending": [],
            "updated_at": None,
        }
        if path is not None and path.exists():
            with contextlib.suppress(OSError, ValueError):
                self.state = json.loads(path.read_text("utf-8"))

    def rewrite(self, question: str) -> tuple[str, bool]:
        """Complete a follow-up ("what about its renewal?") with the last verified entities."""
        if entities_in(question) or not self.state["entities"]:
            return question, False
        content = [t for t in tokenize(question) if t not in _GENERIC]
        if _PRONOUN.search(question) or len(content) <= 2:
            return f"{question.rstrip(' ?')} for {self.state['entities'][0]}?", True
        return question, False

    def relevant(self, task: Task) -> list[dict[str, Any]]:
        terms = set(task.terms)
        return [f for f in self.state["verified_facts"] if terms & set(tokenize(f["question"]))][
            -3:
        ]

    def write_back(self, result: dict[str, Any]) -> bool:
        self.state["turns"] += 1
        self.state["task"] = self.state["task"] or result["question"]
        ok = (
            result["status"] == "answered"
            and not result["verification"]["unsupported"]
            and all(s["coverage"] == 1.0 and s.get("stable", True) for s in result["subtasks"])
        )
        if ok:
            ents = [e for s in result["subtasks"] for e in s["entities"]]
            self.state["verified_facts"].append(
                {
                    "question": result["rewritten"],
                    "answer": result["answer"],
                    "evidence": [c["slice_id"] for c in result["citations"]],
                    "entities": ents,
                }
            )
            self.state["verified_facts"] = self.state["verified_facts"][-50:]
            if ents:
                self.state["entities"] = list(dict.fromkeys(ents))[:5]
        else:
            self.state["pending"] = (self.state["pending"] + [result["question"]])[-20:]
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.state, indent=1), "utf-8")
            os.replace(tmp, self.path)
        return ok


# Bump when a change alters answers: saved answers from an older engine are not reused.
ENGINE_VERSION = "1.5.9"


class KnowledgeBase:
    """Governed long-term memory: validated answers reused across sessions (M7 / item 07).

    Only answers that passed every check are stored (answered, no unsupported claim, full
    mandatory coverage, positionally stable). Each fact keeps its provenance: the cited slices and
    a hash of their text, the model and the time. A fact is reused only for a question with the
    same topical words and entities, and only while every cited slice is unchanged, so editing or
    re-ingesting a document never serves a stale answer. Facts can be listed and forgotten.
    """

    def __init__(self, path: Path | None = None, limit: int = 2000) -> None:
        self.path, self.limit = path, limit
        self.facts: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if path is not None and path.exists():
            with contextlib.suppress(OSError, ValueError):
                self.facts = list(json.loads(path.read_text("utf-8")))

    @staticmethod
    def key(question: str) -> str:
        terms = sorted({t for t in tokenize(question) if t not in _GENERIC and t not in _EVERYDAY})
        ents = sorted(e.lower() for e in entities_in(question))
        return " ".join(terms) + "|" + " ".join(ents)

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def lookup(self, question: str, index: DocIndex) -> dict[str, Any] | None:
        key = self.key(question)
        by_id = {sl.id: sl for sl in index.slices}
        with self._lock:
            for fact in reversed(self.facts):
                if (
                    fact["key"] != key
                    or fact["doc_id"] != index.doc_id
                    or fact.get("engine") != ENGINE_VERSION  # made by older code: recompute
                ):
                    continue
                cited = fact["citations"]
                if all(
                    c["slice_id"] in by_id and self._hash(by_id[c["slice_id"]].text) == c["hash"]
                    for c in cited
                ):
                    fact["hits"] = fact.get("hits", 0) + 1
                    self._save()
                    return dict(fact)
        return None

    def add(self, result: dict[str, Any], index: DocIndex, model: str) -> dict[str, Any] | None:
        validated = (
            result["status"] == "answered"
            and not result["verification"]["unsupported"]
            and result["citations"]
            and all(s["coverage"] == 1.0 and s.get("stable", True) for s in result["subtasks"])
        )
        if not validated:
            return None
        by_id = {sl.id: sl for sl in index.slices}
        with self._lock:
            fact = {
                "id": uuid.uuid4().hex[:10],
                "doc_id": index.doc_id,
                "key": self.key(result["rewritten"]),
                "question": result["rewritten"],
                "answer": result["answer"],
                "citations": [
                    {**c, "hash": self._hash(by_id[c["slice_id"]].text)}
                    for c in result["citations"]
                    if c["slice_id"] in by_id
                ],
                "model": model,
                "engine": ENGINE_VERSION,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "hits": 0,
            }
            self.facts = [f for f in self.facts if f["key"] != fact["key"]] + [fact]
            self.facts = self.facts[-self.limit :]
            self._save()
            return fact

    def forget(self, fact_id: str | None = None) -> int:
        """Remove one fact (by id) or all; returns how many were removed."""
        with self._lock:
            before = len(self.facts)
            self.facts = [] if fact_id is None else [f for f in self.facts if f["id"] != fact_id]
            self._save()
            return before - len(self.facts)

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.facts, indent=1), "utf-8")
        os.replace(tmp, self.path)


# -- the engine --------------------------------------------------------------------------------------


class Engine:
    """RM3-RAG++ over one ingested document."""

    def __init__(
        self,
        index: DocIndex,
        *,
        llm: LLMReasoner | None = None,
        options: Options | None = None,
        profile: dict[str, Any] | None = None,
        vectors: Vectors | None = None,
        embedder: Any = None,
    ) -> None:
        self.index = index
        self.vectors = (
            vectors if vectors is not None and len(vectors) == len(index.slices) else None
        )
        self.embedder = embedder if self.vectors is not None else None
        self.extractive = ExtractiveReasoner()
        self.llm = llm
        self.opts = options or Options()
        self.profile = profile or (U_PROFILE if llm else FLAT_PROFILE)

    def fits_whole(self) -> bool:
        """True when the LLM should read the whole document instead of retrieved passages."""
        limit = self.opts.full_context_chars
        return limit > 0 and sum(len(s.text) + 1 for s in self.index.slices) <= limit

    def _reasoner(self, task: Task) -> ExtractiveReasoner | LLMReasoner:
        if self.llm is None:
            return self.extractive
        if self.opts.route == "hybrid" and task.wants_number and not task.hops:
            return self.extractive
        return self.llm

    def ask(
        self,
        question: str,
        *,
        memory: SessionMemory | None = None,
        passes: str | None = None,
        knowledge: KnowledgeBase | None = None,
    ) -> dict[str, Any]:
        t_all = time.perf_counter()
        timings: dict[str, float] = defaultdict(float)

        def tick(name: str, t0: float) -> float:
            now = time.perf_counter()
            timings[name] += (now - t0) * 1000
            return now

        t = time.perf_counter()
        rewritten, used_memory = (
            memory.rewrite(question) if memory and self.opts.memory else (question, False)
        )
        if knowledge is not None and self.opts.knowledge:
            fact = knowledge.lookup(rewritten, self.index)
            if fact is not None:  # a validated answer whose evidence is unchanged
                cached: dict[str, Any] = {
                    "question": question,
                    "rewritten": rewritten,
                    "answer": fact["answer"],
                    "status": "answered",
                    "subtasks": [],
                    "citations": [
                        {k: v for k, v in c.items() if k != "hash"} for c in fact["citations"]
                    ],
                    "verification": {
                        "claims": 0,
                        "supported": 0,
                        "under_cited": [],
                        "unsupported": [],
                        "invalid_citations": [],
                        "note": "reused a validated answer",
                    },
                    "context_tokens": 0,
                    "models": [f"knowledge:{fact['model']}"],
                    "memory": {
                        "used": used_memory,
                        "written": False,
                        "knowledge_hit": fact["id"],
                        "knowledge_saved_at": fact["created_at"],
                    },
                }
                if memory is not None and self.opts.memory:
                    cached["memory"]["written"] = memory.write_back(cached)
                timings["total"] = (time.perf_counter() - t_all) * 1000
                cached["timings_ms"] = {k: round(v, 1) for k, v in timings.items()}
                return cached
        parts = decompose(rewritten) if self.opts.decompose else [rewritten]
        parts = parts or [rewritten]
        t = tick("decompose", t)
        counter = EidCounter()
        subtasks: list[dict[str, Any]] = []
        all_items: dict[str, Evidence] = {}
        findings: list[Finding] = []
        run_passes = passes or self.opts.passes
        per_task: list[dict[str, float]] = [defaultdict(float) for _ in parts]
        if self.llm is not None and len(parts) > 1 and self.opts.parallel > 1:
            # subtasks are independent: run their (slow) model calls side by side
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(self.opts.parallel, len(parts))) as pool:
                futures = [
                    pool.submit(self._subtask, part, counter, memory, run_passes, per_task[k])
                    for k, part in enumerate(parts)
                ]
                outcomes = [f.result() for f in futures]
            timings["parallel_subtasks"] = float(len(parts))
        else:
            outcomes = [
                self._subtask(part, counter, memory, run_passes, per_task[k])
                for k, part in enumerate(parts)
            ]
        for stage_times in per_task:
            for name, ms in stage_times.items():
                timings[name] += ms
        for k, (sub, finding, items) in enumerate(outcomes):
            if finding.not_found and len(parts) > 1:
                # splitting can separate facts that share one sentence ("when does it start and
                # how long is the term"): retry the part with the whole question as context
                retry_sub, retry, retry_items = self._subtask(
                    f"{parts[k].rstrip('?')} ({rewritten.rstrip('?')})?",
                    counter,
                    memory,
                    run_passes,
                    per_task[k],
                )
                if not retry.not_found:
                    retry_sub["text"], retry_sub["retried_with_full_question"] = parts[k], True
                    sub, finding, items = retry_sub, retry, retry_items
            subtasks.append(sub)
            findings.append(finding)
            all_items.update({it.eid: it for it in items})
        t = time.perf_counter()
        repairs: list[dict[str, str]] = []
        if self.opts.strict:
            findings = [
                repair_finding(f, all_items, self.index, rewritten, repairs) for f in findings
            ]
            for sub, f in zip(subtasks, findings, strict=True):
                sub["finding"], sub["not_found"] = f.text, f.not_found
        if (self.opts.judge or self.opts.synthesize) and self.llm is not None:
            findings = [
                judge_finding(f, all_items, self.index, self.llm, repairs) for f in findings
            ]
            for sub, f in zip(subtasks, findings, strict=True):
                sub["finding"], sub["not_found"] = f.text, f.not_found
        verification = verify(findings, all_items, self.index, rewritten)
        verification["repairs"] = repairs
        t = tick("verify", t)
        answered = [f for f in findings if not f.not_found]
        if not answered:
            status, answer = "not_found", NOT_FOUND
        else:
            status = (
                "conflict"
                if any(f.conflict for f in findings)
                else ("partial" if len(answered) < len(findings) else "answered")
            )
            if len(findings) == 1:
                answer = findings[0].text
            else:
                answer = "\n".join(
                    f"- {s['text']} {f.text}" for s, f in zip(subtasks, findings, strict=True)
                )
        cited = [e for f in findings for e in f.cited]
        synthesis: dict[str, Any] | None = None
        if self.opts.synthesize and self.llm is not None and len(answered) > 1:
            # aggregation model: one answer from the subtask findings, kept only if it verifies
            t = time.perf_counter()
            merged = self.llm.synthesize(rewritten, findings)
            merged = judge_finding(merged, all_items, self.index, self.llm, repairs)
            check = verify([merged], all_items, self.index, rewritten)
            worse = len(check["unsupported"]) > len(verification["unsupported"]) or bool(
                check["invalid_citations"]
            )
            if merged.not_found or not merged.cited or worse:
                synthesis = {
                    "used": False,
                    "reason": "the merged answer verified worse; kept the parts",
                }
            else:
                answer, cited, verification = merged.text, merged.cited, check
                synthesis = {"used": True, "reason": "merged answer verified as well as the parts"}
            tick("synthesize", t)
        enumerated: list[dict[str, Any]] = []
        if self.opts.enumerate and (_ENUM_Q.search(rewritten) or _CHAIN_Q.search(rewritten)):
            t = time.perf_counter()
            for part_q in decompose(rewritten) if self.opts.decompose else [rewritten]:
                for i, sent in enumerate_all(self.index, part_q):
                    if sent in answer or any(e["quote"] == sent[:300] for e in enumerated):
                        continue
                    sl = self.index.slices[i]
                    enumerated.append(
                        {
                            "eid": f"L{len(enumerated) + 1}",
                            "slice_id": sl.id,
                            "source": sl.source,
                            "page": sl.page,
                            "heading": sl.heading,
                            "case": self.index.case_of(i),
                            "quote": sent[:300],
                        }
                    )
            if enumerated:
                lines = "\n".join(
                    f'- {e["case"] + ": " if e["case"] else ""}"{e["quote"]}"[{e["eid"]}]'
                    for e in enumerated
                )
                answer = (
                    (answer + "\n" if answer and status == "answered" else "")
                    + "All statements found:\n"
                    + lines
                )
                status = "answered"
            tick("enumerate", t)
        citations = []
        for eid in dict.fromkeys(cited):
            it = all_items[eid]
            s = self.index.slices[it.idx]
            citations.append(
                {
                    "eid": eid,
                    "slice_id": s.id,
                    "source": s.source,
                    "page": s.page,
                    "heading": s.heading,
                    "case": self.index.case_of(it.idx),
                    "quote": it.text[:300],
                }
            )
        citations += enumerated
        result: dict[str, Any] = {
            "question": question,
            "rewritten": rewritten,
            "answer": answer,
            "status": status,
            "subtasks": subtasks,
            "citations": citations,
            "verification": verification,
            "context_tokens": sum(s["context_tokens"] for s in subtasks),
            "models": sorted({s["model"] for s in subtasks}),
            "memory": {"used": used_memory, "written": False},
        }
        if synthesis is not None:
            result["synthesis"] = synthesis
        if knowledge is not None and self.opts.knowledge:
            model = self.llm.name if self.llm else "extractive"
            result["memory"]["knowledge_saved"] = (
                knowledge.add(result, self.index, model) is not None
            )
        if memory is not None and self.opts.memory:
            t = time.perf_counter()
            result["memory"]["written"] = memory.write_back(result)
            tick("memory", t)
        timings["total"] = (time.perf_counter() - t_all) * 1000
        result["timings_ms"] = {k: round(v, 1) for k, v in timings.items()}
        return result

    def _wider(
        self, items: list[Evidence], cands: list[Cand], counter: EidCounter
    ) -> list[Evidence]:
        """Evidence for a second attempt after NOT FOUND.

        Every item uncompressed, plus the slices next to the strongest items and the next unused
        candidates (at most 6 added).
        """
        idx = self.index
        wider = [
            replace(e, text=idx.slices[e.idx].text, kept_ratio=1.0) if e.kept_ratio < 1.0 else e
            for e in items
        ]
        have = {e.idx for e in wider}
        add: list[int] = []
        for e in sorted(items, key=lambda x: -x.R)[:3]:
            for k in (e.idx - 1, e.idx + 1):
                if 0 <= k < len(idx.slices) and k not in have and k not in add:
                    add.append(k)
        for c in cands:
            if len(add) >= 6:
                break
            if c.idx not in have and c.idx not in add:
                add.append(c.idx)
        extra = [
            Evidence(counter.next(), k, idx.slices[k].text, 0.0, "second-pass", len(wider) + n)
            for n, k in enumerate(add[:6])
        ]
        return sorted(wider + extra, key=lambda e: e.idx)

    def _subtask(
        self,
        text: str,
        counter: EidCounter,
        memory: SessionMemory | None,
        passes: str,
        timings: dict[str, float],
    ) -> tuple[dict[str, Any], Finding, list[Evidence]]:
        idx = self.index
        t = time.perf_counter()
        task = make_task(text, idx)
        semantic = None
        if self.vectors is not None and self.embedder is not None:
            query = getattr(self.embedder, "query_prefix", "") + text
            semantic = self.vectors.search(self.embedder([query])[0], self.opts.candidates)
            timings["embed_query"] += (time.perf_counter() - t) * 1000
            t = time.perf_counter()
        cands = retrieve(idx, task, self.opts.candidates)
        opts = self.opts
        if semantic:
            added = semantic_additions(
                idx, task, cands, semantic, opts.max_items, opts.semantic_extra
            )
            if added:
                ids = {c.idx for c in added}
                cands = added + [c for c in cands if c.idx not in ids]
                opts = replace(
                    opts,
                    max_items=opts.max_items + len(added),
                    budget_tokens=opts.budget_tokens + 150 * len(added),
                )
        timings["retrieve"] += (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        hops = bridge(idx, task, cands) if self.opts.bridge else []
        if hops:
            known = {c.idx for c in hops}
            cands = hops + [c for c in cands if c.idx not in known]
        timings["bridge"] += (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        items, meta = orchestrate(idx, task, cands, opts, self.profile, counter)
        reasoner = self._reasoner(task)
        if reasoner is self.llm and self.fits_whole():
            # keep the selected evidence (its ids, compression and conflict notes), add every
            # other slice, and present them all in document order
            have = {e.idx for e in items}
            items = sorted(
                items
                + [
                    Evidence(counter.next(), k, s.text, 0.0, "full-context")
                    for k, s in enumerate(idx.slices)
                    if k not in have
                ],
                key=lambda e: e.idx,
            )
            for pos, e in enumerate(items):
                e.position, e.text, e.kept_ratio = pos, idx.slices[e.idx].text, 1.0
            meta = {**meta, "full_context": True}
        timings["orchestrate"] += (time.perf_counter() - t) * 1000
        mem = memory.relevant(task) if memory and self.opts.memory else None
        t = time.perf_counter()
        finding = reasoner.reason(task, items, idx, mem)
        if finding.not_found and self.llm is not None and reasoner is self.extractive:
            finding = self.llm.reason(task, items, idx, mem)  # route up to the LLM
        retried = False
        if (
            finding.not_found
            and self.llm is not None
            and self.opts.retry_not_found
            and not meta.get("full_context")
        ):
            wider = self._wider(items, cands, counter)
            if len(wider) > len(items) or any(e.kept_ratio < 1.0 for e in items):
                again = self.llm.reason(task, wider, idx, mem)
                retried = True
                if not again.not_found:
                    finding, items = again, wider
        timings["reason"] += (time.perf_counter() - t) * 1000
        table, cov = coverage_table(task, cands, items, finding, idx)
        depth = 0
        actions: list[str] = []
        if retried:
            actions.append(
                "second pass with wider evidence"
                + (" found the answer" if not finding.not_found else ": still not found")
            )
        t = time.perf_counter()
        # M5: recursive feedback until every mandatory item is evaluated (bounded).
        while (
            self.opts.coverage_loop
            and cov < 1.0
            and depth < self.opts.max_depth
            and not finding.not_found
        ):
            depth += 1
            gaps = {r["status"]: r["item"] for r in table if r["status"] != "verified"}
            extra: list[Evidence] = []
            if "omitted" in gaps or "missing" in gaps:
                item = gaps.get("omitted") or gaps["missing"]
                pool = (
                    cands
                    if "omitted" in gaps
                    else retrieve(idx, make_task(f"{item} {' '.join(task.entities)}", idx), 20)
                )
                for c in pool:
                    if _has(task, item, idx.lower[c.idx], idx.sets[c.idx]) and all(
                        it.idx != c.idx for it in items
                    ):
                        new_eid = counter.next()
                        text_c, ratio = (
                            _compress(idx, task, c.idx)
                            if self.opts.compress
                            else (idx.slices[c.idx].text, 1.0)
                        )
                        extra.append(
                            Evidence(
                                new_eid,
                                c.idx,
                                text_c,
                                c.R,
                                "recursive",
                                len(items),
                                kept_ratio=ratio,
                            )
                        )
                        break
                actions.append(
                    f"recursive retrieval for '{item}'" if extra else f"no evidence for '{item}'"
                )
            targeted = [
                it
                for it in items
                if any(
                    _has(task, r["item"], it.text.lower(), set(tokenize(it.text)))
                    for r in table
                    if r["status"] == "overlooked"
                )
            ]
            focus = targeted + extra
            if not focus:
                break
            if targeted:
                actions.append("targeted pass on overlooked evidence")
            items = items + extra
            again = reasoner.reason(task, focus, idx, mem)
            if not again.not_found and set(again.cited) - set(finding.cited):
                finding = Finding(
                    f"{finding.text} {again.text}",
                    list(dict.fromkeys(finding.cited + again.cited)),
                    False,
                    finding.model,
                    finding.conflict or again.conflict,
                    {
                        k: finding.usage.get(k, 0) + again.usage.get(k, 0)
                        for k in set(finding.usage) | set(again.usage)
                    },
                )
            new_table, new_cov = coverage_table(task, cands, items, finding, idx)
            if new_cov <= cov:
                table, cov = new_table, new_cov
                break
            table, cov = new_table, new_cov
        timings["coverage_loop"] += (time.perf_counter() - t) * 1000
        # Conflicts the reasoner did not report are added by the system (LLM answers).
        if not finding.not_found and finding.conflict is None and task.wants_number:
            pseudo = []
            for it in items:
                if task.has_entity(idx.lower[it.idx]):
                    for s in split_sentences(it.text):
                        cov_s = idx.wcov(
                            task.key_terms or task.terms,
                            set(tokenize(s)) | set(tokenize(idx.slices[it.idx].heading)),
                        )
                        pseudo.append((0.0, cov_s, it.position, s, it))
            conflict = _detect_conflict(task, pseudo, idx)
            if conflict:
                stated: set[str] = set()  # values asserted, not dismissed ("NOT FOUND for 90 days")
                for sent in split_sentences(finding.text):
                    if not re.search(r"not found|does not|no evidence|cannot", sent, re.I):
                        stated |= _numbers(sent)
                # a value counts as reported only if its evidence is cited and the value is stated
                unreported = [
                    (sent, eid)
                    for sent, eid, vals in zip(
                        conflict["sentences"], conflict["eids"], conflict["values"], strict=True
                    )
                    if eid not in finding.cited or not set(vals) & stated
                ]
                finding.conflict = conflict
                if unreported:
                    finding.text += (
                        " Note: the document also states "
                        + " and ".join(f'"{sent}" [{eid}]' for sent, eid in unreported)
                        + "."
                    )
                    finding.cited = list(dict.fromkeys(finding.cited + conflict["eids"]))
        # M6: multi-pass positional verification.
        stability: dict[str, Any] | None = None
        risky = finding.conflict is not None or cov < 1.0 or bool(task.hops)
        if passes == "always" or (passes == "auto" and risky and not finding.not_found):
            t = time.perf_counter()
            by_eid = {it.eid: it for it in items}
            orders = {
                "relevance": sorted(items, key=lambda e: (-e.R, e.idx)),
                "reversed": list(reversed(items)),
            }
            sigs = {"paco": _signature(finding, by_eid)}
            for name, order in orders.items():
                sigs[name] = _signature(reasoner.reason(task, order, idx, mem), by_eid)
            agree = sum(v == sigs["paco"] for v in sigs.values()) / len(sigs)
            stability = {"signatures": sigs, "agreement": round(agree, 3), "stable": agree == 1.0}
            timings["positional_passes"] += (time.perf_counter() - t) * 1000
        sub = {
            "text": text,
            "entities": task.entities,
            "mandatory": task.mandatory,
            "model": finding.model,
            "finding": finding.text,
            "not_found": finding.not_found,
            "conflict": finding.conflict,
            "coverage": cov,
            "coverage_table": table,
            "recursion_depth": depth,
            "recursion_actions": actions,
            "hops": task.hops,
            "stability": stability,
            "stable": stability["stable"] if stability else True,
            "orchestration": meta,
            "usage": finding.usage,
            "context_tokens": sum(_tokens_est(it.text) for it in items),
            "evidence": [
                {
                    "eid": it.eid,
                    "slice_id": idx.slices[it.idx].id,
                    "source": idx.slices[it.idx].source,
                    "page": idx.slices[it.idx].page,
                    "heading": idx.slices[it.idx].heading,
                    "score": it.R,
                    "position": it.position,
                    "via": it.via,
                    "dependency_of": it.dependency_of,
                    "kept_ratio": it.kept_ratio,
                    "text": it.text,
                }
                for it in items
            ],
            "trace": {
                "candidates": [idx.slices[c.idx].id for c in cands[: self.opts.candidates]],
                "context": [idx.slices[it.idx].id for it in items],
            },
        }
        return sub, finding, items


# -- meaning-based retrieval: embedders and cached vectors -------------------------------------------


class OllamaEmbedder:
    """Embeddings from an Ollama model (e.g. ``bge-m3``) through ``/api/embed``."""

    def __init__(
        self, model: str = "bge-m3", url: str | None = None, timeout: float = 600.0
    ) -> None:
        base = (url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.url = base.removesuffix("/v1") + "/api/embed"
        self.model, self.timeout = model, timeout
        self.name = f"ollama-{model}"
        self.query_prefix = ""

    def __call__(self, texts: list[str]) -> list[list[float]]:
        from longdoc.http import post_json

        resp = post_json(
            self.url,
            {},
            {"model": self.model, "input": texts},
            timeout=self.timeout,
            allow_insecure=True,
        )
        vectors = resp.body.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ValueError(f"{self.model} returned no embeddings (is it an embedding model?)")
        return [list(map(float, v)) for v in vectors]


class LocalEmbedder:
    """A GGUF embedding model run by llama.cpp (e.g. bge-small-en-v1.5)."""

    def __init__(self, path: str) -> None:
        from longdoc.local import BGE_QUERY_PREFIX, LlamaCppEmbedder

        self._embed = LlamaCppEmbedder(path)
        self.name = "local-" + Path(path).stem
        self.query_prefix = (
            BGE_QUERY_PREFIX if "bge" in path.lower() and "m3" not in path.lower() else ""
        )

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)


def make_embedder(spec: str | None) -> Any:
    """``ollama:bge-m3`` | ``local:models/bge-small-en-v1.5-q8_0.gguf`` | ``none``."""
    if not spec or spec == "none":
        return None
    kind, _, arg = spec.partition(":")
    if kind == "ollama":
        return OllamaEmbedder(arg or "bge-m3")
    if kind == "local" and arg:
        return LocalEmbedder(arg)
    raise SystemExit(f"--embed must be ollama:MODEL or local:PATH.gguf, not {spec!r}")


def _unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Vectors:
    """Unit vectors for every slice, stored as float32 next to the index (resumable)."""

    def __init__(self, dim: int, data: Any, model: str) -> None:
        self.dim, self.data, self.model = dim, data, model

    def __len__(self) -> int:
        return len(self.data) // self.dim if self.dim else 0

    @staticmethod
    def paths(store_root: Path, doc_id: str, model: str) -> tuple[Path, Path]:
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
        base = store_root / "docs" / f"{doc_id}.{slug}"
        return base.with_name(base.name + ".vec"), base.with_name(base.name + ".vec.json")

    @classmethod
    def load_or_build(
        cls,
        store_root: Path,
        index: DocIndex,
        embedder: Any,
        *,
        batch: int = 32,
        progress: Callable[[str], None] | None = None,
    ) -> Vectors:
        from array import array

        vec_path, head_path = cls.paths(store_root, index.doc_id, embedder.name)
        data = array("f")
        dim = 0
        if head_path.exists() and vec_path.exists():
            head = json.loads(head_path.read_text("utf-8"))
            dim = int(head["dim"])
            raw = vec_path.read_bytes()
            whole = (len(raw) // (4 * dim)) * 4 * dim if dim else 0
            if whole != len(raw):  # a torn last write: cut back to the last complete vector
                with open(vec_path, "r+b") as fh:
                    fh.truncate(whole)
            data.frombytes(raw[:whole])
        done = len(data) // dim if dim else 0
        n = len(index.slices)
        t0 = time.perf_counter()
        vec_path.parent.mkdir(parents=True, exist_ok=True)
        while done < n:
            chunk = index.slices[done : done + batch]
            texts = [f"{s.heading}\n{s.text}"[:2000] for s in chunk]
            vectors = [_unit(v) for v in embedder(texts)]
            dim = dim or len(vectors[0])
            block = array("f", [x for v in vectors for x in v])
            with open(vec_path, "ab") as fh:
                fh.write(block.tobytes())
            data.extend(block)
            done += len(chunk)
            head_path.write_text(
                json.dumps({"model": embedder.name, "dim": dim, "count": done}), "utf-8"
            )
            if progress and (done == n or done % (batch * 20) == 0):
                rate = done / max(1e-6, time.perf_counter() - t0)
                progress(f"embedded {done}/{n} slices ({rate:.1f}/s)")
        return cls(dim, data, embedder.name)

    def search(self, query: Sequence[float], k: int) -> dict[int, float]:
        """Cosine similarity of ``query`` to every slice; the ``k`` best as {slice index: score}."""
        q = _unit(query)
        dim, data = self.dim, self.data
        try:  # optional fast path
            import numpy as np

            mat = np.frombuffer(data, dtype=np.float32).reshape(-1, dim)
            sims = mat @ np.asarray(q, dtype=np.float32)
            top = np.argsort(-sims)[:k]
            return {int(i): float(sims[i]) for i in top}
        except ImportError:
            pass
        import operator

        scores = [
            (sum(map(operator.mul, q, data[j * dim : (j + 1) * dim])), j) for j in range(len(self))
        ]
        return {j: s for s, j in heapq.nlargest(k, scores)}


# -- exhaustive list mode -------------------------------------------------------------------------


def list_matches(
    index: DocIndex, query: str, *, require_all: bool = True, max_groups: int = 1000
) -> dict[str, Any]:
    """Every place the query occurs, grouped by file (collections) or by section.

    Unlike ``ask`` (which reads the few best passages), this scans every slice, so "which
    judgments mention X" gets a complete list. Words in "double quotes" must occur as a phrase;
    other words must all occur in the slice (``require_all=False``: any of them).
    """
    t0 = time.perf_counter()
    phrases = [_norm(ph) for ph in re.findall(r'"([^"]+)"', query) if ph.strip()]
    rest = re.sub(r'"[^"]*"', " ", query)
    terms = [t for t in dict.fromkeys(tokenize(rest)) if t not in _GENERIC and t not in _EVERYDAY]
    if not terms and not phrases:
        return {
            "query": query,
            "terms": [],
            "phrases": [],
            "groups": [],
            "matches": 0,
            "files_matched": 0,
            "elapsed_ms": 0.0,
        }
    groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, sl in enumerate(index.slices):
        if phrases and not all(ph in _norm(index.lower[i]) for ph in phrases):
            continue
        hits = sum(t in index.sets[i] for t in terms)
        if terms and (hits < len(terms) if require_all else hits == 0):
            continue
        groups[sl.source or sl.heading or "(untitled section)"].append((hits, i))
    wanted = set(terms)

    def snippet(i: int) -> str:
        sentences = split_sentences(index.slices[i].text) or [index.slices[i].text]
        best = max(
            sentences,
            key=lambda x: (
                len(wanted & set(tokenize(x))) + sum(ph in _norm(x) for ph in phrases),
                len(x),  # on a tie prefer the fuller sentence over a bare title line
            ),
        )
        return best[:300]

    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), _natural(kv[0])))[:max_groups]
    out = []
    for key, found in ordered:
        found.sort(key=lambda h: (-h[0], h[1]))
        out.append(
            {
                "group": key,
                "matches": len(found),
                "pages": sorted(
                    {pg for _h, i in found if (pg := index.slices[i].page) is not None}
                ),
                "snippets": [
                    {
                        "slice_id": index.slices[i].id,
                        "page": index.slices[i].page,
                        "text": snippet(i),
                    }
                    for _h, i in found[:2]
                ],
            }
        )
    return {
        "query": query,
        "terms": terms,
        "phrases": phrases,
        "require_all": require_all,
        "grouped_by": "file" if len(index.sources()) > 1 else "section",
        "groups": out,
        "matches": sum(g["matches"] for g in out),
        "files_matched": len(out),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# -- drafting a question set for a person to check ----------------------------------------------


def draft_questions(index: DocIndex, llm: Any, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Draft question/answer pairs spread across the collection, each with its source passage.

    Drafts are ``"status": "unchecked"``; only pairs a person marks "keep" or "fixed" count in bench.
    """
    rng = random.Random(seed)  # nosec B311  # benchmark sampling, not security
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, sl in enumerate(index.slices):
        if _NUM.search(sl.text) and _words(sl.text) > 25:
            by_source[sl.source].append(i)
    picks: list[int] = []
    while len(picks) < n and any(by_source.values()):
        for src in list(by_source):
            if by_source[src] and len(picks) < n:
                picks.append(by_source[src].pop(rng.randrange(len(by_source[src]))))
    drafts = []
    for i in picks:
        sl = index.slices[i]
        question = answer = ""
        if llm is not None:
            try:
                msg = llm.client.beta.messages.create(
                    model=llm.model,
                    max_tokens=120,
                    system="Write ONE factual question this passage answers and the short answer copied "
                    "from it. Reply exactly as:\nQ: <question>\nA: <answer>",
                    messages=[
                        {
                            "role": "user",
                            "content": f"<passage>{sl.text[:2500]}</passage>{llm.suffix}",
                        }
                    ],
                )
                text = "".join(getattr(b, "text", "") for b in msg.content)
                text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S | re.I)
                mq, ma = re.search(r"Q:\s*(.+)", text), re.search(r"A:\s*(.+)", text)
                question, answer = (
                    (mq.group(1).strip() if mq else ""),
                    (ma.group(1).strip() if ma else ""),
                )
            except Exception:  # fall back to a fill-in question
                question = answer = ""
        if not question or not answer:
            sents = re.split(r"(?<=[.!?])\s+", sl.text)
            sentence = next((x for x in sents if _NUM.search(x)), sl.text)
            answer = _NUM.findall(sentence)[0]
            question = 'Fill in the blank: "' + sentence.replace(answer, "____", 1)[:300] + '"'
        drafts.append(
            {
                "question": question,
                "expect": [answer],
                "status": "unchecked",
                "source": sl.source,
                "page": sl.page,
                "slice_id": sl.id,
                "passage": sl.text[:600],
            }
        )
    return drafts


# -- LLM factory -------------------------------------------------------------------------------------


def make_llm(
    kind: str,
    *,
    model: str | None = None,
    model_path: str | None = None,
    base_url: str | None = None,
    n_ctx: int = 4096,
    max_tokens: int = 160,
    reasoning_effort: str | None = None,
) -> LLMReasoner | None:
    """``none`` | ``local`` (llama.cpp GGUF) | ``ollama`` | ``openai`` | ``anthropic``.

    ``reasoning_effort`` (openai only, for example ``"minimal"``): reasoning models such as
    gpt-5 otherwise spend a small answer budget on hidden reasoning and return empty text.
    """
    if reasoning_effort and kind != "openai":
        raise SystemExit("--reasoning-effort applies to --llm openai only")
    if kind in ("", "none", None):
        return None
    if kind == "local":
        from longdoc.local import LlamaCppClient

        path = model_path or os.environ.get("RM3_MODEL_PATH") or DEFAULT_MODEL_PATH
        client = LlamaCppClient(path, n_ctx=n_ctx)
        return LLMReasoner(client, "local", name=client.model_name, max_tokens=max_tokens)
    if kind == "ollama":
        from longdoc.openai_client import OpenAIClient

        url = base_url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/v1"
        name = model or os.environ.get("RM3_OLLAMA_MODEL", "phi3.5")
        ollama = OpenAIClient(
            api_key="ollama",
            base_url=url,
            token_param="max_tokens",
            temperature=0.0,  # nosec B106  # a parameter name, not a password
        )
        # Qwen3 thinking models: the documented "/no_think" switch asks for a direct answer
        no_think = (
            " /no_think"
            if name.lower().startswith("qwen3") and "instruct" not in name.lower()
            else ""
        )
        return LLMReasoner(
            ollama, name, name=f"ollama:{name}", max_tokens=max_tokens, suffix=no_think
        )
    if kind in ("openai", "anthropic"):
        from longdoc.providers import make_client

        if not model:
            raise SystemExit(f"--llm {kind} needs --model")
        return LLMReasoner(
            make_client(kind, base_url=base_url, reasoning_effort=reasoning_effort)
            if kind == "openai"
            else make_client(kind),
            model,
            name=f"{kind}:{model}",
            max_tokens=max_tokens,
        )
    raise SystemExit(f"unknown --llm {kind!r}")


# -- storage -----------------------------------------------------------------------------------------

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DOC_SUFFIXES = (".pdf", ".txt", ".md", ".markdown", ".rst")


def _natural(name: str) -> list[object]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _find_tool(name: str, env: str) -> str | None:
    """Locate an OCR tool: the ``env`` variable, PATH, then the usual Windows install folders."""
    import glob
    import shutil

    if os.environ.get(env) and Path(os.environ[env]).exists():
        return os.environ[env]
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        patterns = {
            "tesseract": [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                local + r"\Programs\Tesseract-OCR\tesseract.exe",
            ],
            "pdftoppm": [
                r"C:\Program Files\poppler*\Library\bin\pdftoppm.exe",
                r"C:\Program Files\poppler*\bin\pdftoppm.exe",
                local + r"\Microsoft\WinGet\Packages\*oppler*\poppler*\Library\bin\pdftoppm.exe",
            ],
        }
        for pattern in patterns.get(name, []):
            hits = glob.glob(pattern)
            if hits:
                return hits[0]
    return None


def ocr_tools() -> tuple[str, str] | None:
    """Paths of (pdftoppm, tesseract), or None. Override with RM3_PDFTOPPM / RM3_TESSERACT."""
    pdftoppm = _find_tool("pdftoppm", "RM3_PDFTOPPM")
    tesseract = _find_tool("tesseract", "RM3_TESSERACT")
    return (pdftoppm, tesseract) if pdftoppm and tesseract else None


def ocr_available() -> bool:
    """True if the OCR tools (Poppler's ``pdftoppm`` and ``tesseract``) can be found."""
    return ocr_tools() is not None


def ocr_pdf(data: bytes, pages: Sequence[int] | None = None, lang: str = "eng") -> dict[int, str]:
    """Text of scanned PDF pages by OCR: each page is rendered at 200 dpi and read by Tesseract.

    ``pages`` (1-based) limits the work to the pages without a text layer; ``None`` = every page.
    """
    import subprocess  # nosec B404  # runs local OCR tools with fixed arguments
    import tempfile

    tools = ocr_tools()
    if tools is None:
        raise RuntimeError("OCR needs Poppler (pdftoppm) and Tesseract; see docs/RM3.md")
    pdftoppm, tesseract = tools
    out: dict[int, str] = {}
    with tempfile.TemporaryDirectory(prefix="rm3-ocr-") as tmp:
        pdf = Path(tmp) / "in.pdf"
        pdf.write_bytes(data)
        numbered: list[tuple[int, Path]] = []
        if pages is None:
            subprocess.run(  # nosec B603  # argument list, no shell; paths from the user's own files
                [pdftoppm, "-r", "200", "-png", str(pdf), str(Path(tmp) / "pg")],
                check=True,
                capture_output=True,
                timeout=1800,
            )
            for f in sorted(Path(tmp).glob("pg-*.png"), key=lambda f: _natural(f.name)):
                numbered.append((int(re.findall(r"(\d+)", f.stem)[-1]), f))
        else:
            for n in pages:
                prefix = Path(tmp) / f"p{n}"
                subprocess.run(  # nosec B603  # argument list, no shell; paths from the user's own files
                    [
                        pdftoppm,
                        "-r",
                        "200",
                        "-png",
                        "-f",
                        str(n),
                        "-l",
                        str(n),
                        "-singlefile",
                        str(pdf),
                        str(prefix),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=600,
                )
                numbered.append((n, prefix.with_suffix(".png")))
        for n, image in numbered:
            if image.exists():
                done = subprocess.run(  # nosec B603  # argument list, no shell; paths from the user's own files
                    [tesseract, str(image), "stdout", "-l", lang],
                    capture_output=True,
                    timeout=600,
                    text=True,
                )
                out[n] = done.stdout.strip()
    return out


def read_sources(path: str | os.PathLike[str]) -> tuple[str, list[tuple[str, bytes]]]:
    """Files to ingest from a file, a folder (recursive), a .zip, or a folder inside a .zip.

    Returns ``(label, [(name, bytes), ...])`` in natural name order.
    """
    import zipfile

    p = Path(path)
    if p.is_file() and p.suffix.lower() != ".zip":
        return p.name, [(p.name, p.read_bytes())]
    if p.is_dir():
        files = sorted(
            (f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in _DOC_SUFFIXES),
            key=lambda f: _natural(str(f.relative_to(p))),
        )
        return p.name, [(str(f.relative_to(p)).replace(os.sep, "/"), f.read_bytes()) for f in files]
    parts = p.parts
    for i in range(len(parts), 0, -1):  # archive.zip[/inner/folder]
        archive = Path(*parts[:i])
        if archive.suffix.lower() == ".zip" and archive.is_file():
            inner = "/".join(parts[i:]).strip("/")
            prefix = f"{inner}/" if inner else ""
            with zipfile.ZipFile(archive) as z:
                names = sorted(
                    (
                        n
                        for n in z.namelist()
                        if n.startswith(prefix)
                        and not n.endswith("/")
                        and n.lower().endswith(_DOC_SUFFIXES)
                    ),
                    key=_natural,
                )
                label = "_".join([archive.stem, *inner.split("/")]) if inner else archive.stem
                return label, [(n[len(prefix) :], z.read(n)) for n in names]
    raise FileNotFoundError(f"Not a file, folder or .zip: {path}")


class Store:
    """Ingested documents, learned positional profiles and session memory on disk."""

    def __init__(self, root: str | os.PathLike[str], *, ocr: bool = False) -> None:
        self.root = Path(root)
        self.ocr = ocr
        (self.root / "docs").mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, DocIndex] = {}
        self._lock = threading.Lock()

    def ingest_bytes(self, data: bytes, name: str) -> DocIndex:
        """Ingest one uploaded file; a .zip upload becomes a collection of its documents."""
        if name.lower().endswith(".zip"):
            import io
            import zipfile

            with zipfile.ZipFile(io.BytesIO(data)) as z:
                files = sorted(
                    (
                        (n, z.read(n))
                        for n in z.namelist()
                        if not n.endswith("/") and n.lower().endswith(_DOC_SUFFIXES)
                    ),
                    key=lambda f: _natural(f[0]),
                )
            return self.ingest_files(Path(name).stem, files)
        return self.ingest_files(Path(name).name, [(Path(name).name, data)])

    def ingest_file(self, path: str | os.PathLike[str]) -> DocIndex:
        """Ingest a file, a folder, a .zip, or a folder inside a .zip."""
        label, files = read_sources(path)
        return self.ingest_files(label, files)

    def ingest_files(self, label: str, files: Sequence[tuple[str, bytes]]) -> DocIndex:
        if not files:
            raise ValueError(f"No PDF/TXT/MD files found in {label}")
        h = hashlib.sha256()
        for name, data in files:
            h.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        doc_id = (
            h.hexdigest()[:12] if len(files) > 1 else hashlib.sha256(files[0][1]).hexdigest()[:12]
        )
        if (cached := self.get(doc_id)) is not None:
            return cached
        documents: list[tuple[str, Document]] = []
        skipped: list[dict[str, str]] = []
        ocr_pages = 0
        use_ocr = self.ocr and ocr_available()
        for name, data in files:
            file_label = name if len(files) > 1 else ""
            try:
                document = load_bytes(data, filename=name)
                empty = [
                    pg.number for pg in document.pages if pg.number and len(pg.text.strip()) < 5
                ]
                if use_ocr and empty and name.lower().endswith(".pdf"):
                    texts = ocr_pdf(data, empty)
                    ocr_pages += sum(bool(t) for t in texts.values())
                    document = Document.from_pages(
                        [texts.get(pg.number or 0) or pg.text for pg in document.pages], source=name
                    )
                documents.append((file_label, document))
            except LongDocError as exc:  # unreadable, encrypted, or scanned without a text layer
                if use_ocr and name.lower().endswith(".pdf"):
                    try:
                        texts = ocr_pdf(data)
                    except Exception as ocr_exc:  # report and keep going
                        skipped.append({"file": name, "reason": f"OCR failed: {ocr_exc}"[:200]})
                        continue
                    if any(texts.values()):
                        ocr_pages += sum(bool(t) for t in texts.values())
                        documents.append(
                            (
                                label,
                                Document.from_pages([texts[n] for n in sorted(texts)], source=name),
                            )
                        )
                        continue
                skipped.append({"file": name, "reason": str(exc)[:200]})
        if not documents:
            raise ValueError(
                f"None of the {len(files)} file(s) had extractable text: {skipped[:3]}"
            )
        index = DocIndex.build_collection(doc_id, label, documents, skipped)
        index.meta["ocr_pages"] = ocr_pages
        self._write(self.root / "docs" / f"{doc_id}.json", index.to_json())
        self._write(self.root / "docs" / f"{doc_id}.meta", {"doc_id": doc_id, **index.meta})
        with self._lock:
            self._cache[doc_id] = index
        return index

    @staticmethod
    def _write(path: Path, data: Any) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data), "utf-8")
        os.replace(tmp, path)

    def get(self, doc_id: str) -> DocIndex | None:
        if not _SAFE_ID.match(doc_id):
            return None
        with self._lock:
            if doc_id in self._cache:
                return self._cache[doc_id]
        path = self.root / "docs" / f"{doc_id}.json"
        if not path.exists():
            return None
        index = DocIndex.from_json(json.loads(path.read_text("utf-8")))
        with self._lock:
            self._cache[doc_id] = index
        return index

    def list(self) -> list[dict[str, Any]]:
        """Every ingested document's summary (reads the small .meta files, not the indexes)."""
        out = []
        for p in sorted((self.root / "docs").glob("*.json")):
            meta = p.with_suffix(".meta")
            with contextlib.suppress(OSError, ValueError, KeyError):
                if meta.exists():
                    out.append(json.loads(meta.read_text("utf-8")))
                else:  # stores written before .meta files existed
                    data = json.loads(p.read_text("utf-8"))
                    out.append({"doc_id": data["doc_id"], **data.get("meta", {})})
        return out

    def memory(self, namespace: str, doc_id: str, session: str) -> SessionMemory:
        if not (_SAFE_ID.match(namespace) and _SAFE_ID.match(doc_id) and _SAFE_ID.match(session)):
            raise ValueError("invalid session id")
        return SessionMemory(self.root / "sessions" / namespace / doc_id / f"{session}.json")

    def knowledge(self, namespace: str, doc_id: str) -> KnowledgeBase:
        """Validated answers for one document, kept per tenant (namespace)."""
        if not (_SAFE_ID.match(namespace) and _SAFE_ID.match(doc_id)):
            raise ValueError("invalid namespace or document id")
        return KnowledgeBase(self.root / "knowledge" / namespace / f"{doc_id}.json")

    def profile(self, model_name: str) -> dict[str, Any] | None:
        path = self.root / "profiles" / (re.sub(r"[^A-Za-z0-9_.-]", "_", model_name) + ".json")
        if path.exists():
            with contextlib.suppress(OSError, ValueError):
                return dict(json.loads(path.read_text("utf-8")))
        return None

    def save_profile(self, model_name: str, profile: dict[str, Any]) -> Path:
        path = self.root / "profiles" / (re.sub(r"[^A-Za-z0-9_.-]", "_", model_name) + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile, indent=1), "utf-8")
        return path


# -- traditional RAG baseline ------------------------------------------------------------------------


def describe_error(exc: BaseException) -> str:
    """A short, safe explanation of a model or network failure, with a hint for local servers."""
    from longdoc.http import ProviderConnectionError, ProviderError

    text = str(exc)
    detail = getattr(exc, "provider_message", None)
    if detail and str(detail) not in text:
        text += f" Server said: {detail}"
    if getattr(exc, "status", None) == 404 and "not found" in text.lower():
        text += " Check the exact name with `ollama list` (and `ollama pull <name>` if missing)."
    if isinstance(exc, ProviderConnectionError):
        text += " Is the model server running (for Ollama: the tray app or `ollama serve`)?"
    elif isinstance(exc, ProviderError) and getattr(exc, "status", None) == 503:
        text += (
            " A local server answers 503 when it is busy, still loading the model, or short of "
            "memory: run `ollama ps`, wait a moment and retry, or use a smaller context."
        )
    return text


def baseline_ask(qa: Any, question: str) -> dict[str, Any]:
    """Traditional parent-child RAG from the longdoc library (same reasoner type)."""
    t0 = time.perf_counter()
    try:
        answer = qa.ask(question)
    except Exception as exc:  # report the comparison's failure; the RM3 answer stands
        return {
            "answer": f"(traditional RAG failed: {describe_error(exc)})",
            "error": describe_error(exc),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "context_tokens": 0,
            "citations": [],
            "model": None,
        }
    ms = (time.perf_counter() - t0) * 1000
    return {
        "answer": answer.text,
        "latency_ms": round(ms, 1),
        "context_tokens": sum(_tokens_est(p.text) for p in answer.context),
        "citations": [
            {"heading": p.heading, "pages": p.page_label, "text": p.text} for p in answer.citations
        ],
        "model": answer.model,
    }


def make_baseline(index: DocIndex, llm: LLMReasoner | None) -> Any:
    from longdoc import DocumentQA, QAConfig
    from longdoc.extractive import ExtractiveClient

    if llm is None:
        return DocumentQA(
            index.document(), client=ExtractiveClient(), config=QAConfig(fallbacks=None)
        )
    # four parent sections, capped so the prompt fits a small local model's window
    config = QAConfig(
        model=llm.model,
        fallbacks=None,
        max_tokens=llm.max_tokens,
        max_parents=4,
        max_context_chars=6_000,
    )
    return DocumentQA(index.document(), client=llm.client, config=config)


# -- benchmark: accuracy, latency, positional robustness, failure diagnosis -------------------------

_NAMES = [
    "Kestrel",
    "Osprey",
    "Heron",
    "Falcon",
    "Condor",
    "Harrier",
    "Merlin",
    "Plover",
    "Avocet",
    "Egret",
    "Ibis",
    "Petrel",
    "Puffin",
    "Tern",
    "Wren",
    "Finch",
    "Lark",
    "Swift",
    "Robin",
    "Crane",
    "Curlew",
    "Dunlin",
    "Gannet",
    "Jay",
    "Kite",
    "Linnet",
    "Martin",
    "Oriole",
    "Pipit",
    "Raven",
    "Shrike",
    "Teal",
    "Vireo",
    "Warbler",
]
_ATTRS = [
    (
        "notice period",
        "The notice period for Service {e} is {v} days.",
        "What is the notice period for Service {e}?",
        "{v} days",
    ),
    (
        "liability cap",
        "The liability cap for Service {e} is {v} million dollars.",
        "What is the liability cap for Service {e}?",
        "{v} million",
    ),
    (
        "retention",
        "Records for Service {e} are retained for {v} months.",
        "How long are records for Service {e} retained?",
        "{v} months",
    ),
    (
        "audit",
        "Service {e} is audited once every {v} months.",
        "How often is Service {e} audited?",
        "{v} months",
    ),
    (
        "response time",
        "Support for Service {e} must respond within {v} hours.",
        "How quickly must support for Service {e} respond?",
        "{v} hours",
    ),
]


@dataclass
class Case:
    kind: str
    question: str
    expect: list[list[str]]
    depth: float | None = None
    gold: list[str] = field(default_factory=list)
    setup: str | None = None  # a question asked first in the same session (memory test)


def _plant(
    pages: list[tuple[int | None, str]], facts: list[tuple[float, str]]
) -> list[tuple[int | None, str]]:
    """Insert each fact as its own paragraph at the given relative depth of the document."""
    texts = [t for _, t in pages]
    total = sum(len(t) for t in texts) or 1
    inserts: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for depth, fact in facts:
        target = depth * total
        acc = 0
        for pi, t in enumerate(texts):
            if acc + len(t) >= target or pi == len(texts) - 1:
                off = max(0, min(len(t), int(target - acc)))
                nl = t.find("\n", off)
                inserts[pi].append((len(t) if nl < 0 else nl, fact))
                break
            acc += len(t)
    out = []
    for pi, (num, t) in enumerate(pages):
        for off, fact in sorted(inserts.get(pi, []), key=lambda x: -x[0]):
            t = f"{t[:off]}\n\n{fact}\n\n{t[off:]}"
        out.append((num, t))
    return out


def make_suite(
    pages: list[tuple[int | None, str]], seed: int
) -> tuple[list[tuple[int | None, str]], list[Case]]:
    """Plant needles, distractors, multi-hop chains, a contradiction and a follow-up pair."""
    rng = random.Random(seed)  # nosec B311  # benchmark sampling, not security
    names = rng.sample(_NAMES, len(_NAMES))
    used: set[str] = set()

    def entity() -> str:
        while True:
            e = f"{names[len(used) % len(names)]}-{rng.randint(100, 999)}"
            if e not in used:
                used.add(e)
                return e

    def twin(e: str) -> str:  # a confusable distractor: same name, different number
        base = e.split("-")[0]
        while True:
            t = f"{base}-{rng.randint(100, 999)}"
            if t != e and t not in used:
                used.add(t)
                return t

    facts: list[tuple[float, str]] = []
    cases: list[Case] = []

    def distract(e: str, attr: tuple[str, str, str, str], n: int = 3) -> None:
        for _ in range(n):
            facts.append((rng.random(), attr[1].format(e=twin(e), v=rng.randint(11, 97))))

    for depth in [round(0.1 * i, 1) for i in range(11)]:  # single needles across the document
        e, attr, v = entity(), rng.choice(_ATTRS), rng.randint(11, 97)
        fact = attr[1].format(e=e, v=v)
        facts.append((depth, fact))
        distract(e, attr)
        cases.append(Case("single", attr[2].format(e=e), [[attr[3].format(v=v)]], depth, [fact]))
    for d1, d2 in ((0.15, 0.85), (0.45, 0.55)):  # two needles in one question
        e1, e2 = entity(), entity()
        a1, a2 = rng.sample(_ATTRS, 2)
        v1, v2 = rng.randint(11, 97), rng.randint(11, 97)
        f1, f2 = a1[1].format(e=e1, v=v1), a2[1].format(e=e2, v=v2)
        facts += [(d1, f1), (d2, f2)]
        distract(e1, a1, 2)
        distract(e2, a2, 2)
        q = f"{a1[2].format(e=e1).rstrip('?')} and {a2[2].format(e=e2)[0].lower()}{a2[2].format(e=e2)[1:]}"
        cases.append(
            Case("multi_needle", q, [[a1[3].format(v=v1)], [a2[3].format(v=v2)]], None, [f1, f2])
        )
    for d1, d2 in ((0.2, 0.7), (0.65, 0.3)):  # multi-hop: project -> internal code -> budget
        e, code, v = entity(), f"VX-{rng.randint(1000, 9999)}", rng.randint(11, 97)
        f1 = f"Project {e} is managed under the internal code {code}."
        f2 = f"The approved budget for code {code} is {v} million dollars."
        facts += [(d1, f1), (d2, f2)]
        for _ in range(3):
            facts.append(
                (
                    rng.random(),
                    f"Project {twin(e)} is managed under the internal code "
                    f"VX-{rng.randint(1000, 9999)}.",
                )
            )
            facts.append(
                (
                    rng.random(),
                    f"The approved budget for code VX-{rng.randint(1000, 9999)} is "
                    f"{rng.randint(11, 97)} million dollars.",
                )
            )
        cases.append(
            Case(
                "multi_hop",
                f"What is the approved budget for Project {e}?",
                [[f"{v} million"]],
                None,
                [f1, f2],
            )
        )
    e, v1, v2 = entity(), rng.randint(11, 50), rng.randint(51, 97)  # contradiction
    f1 = f"The notice period for Service {e} is {v1} days."
    f2 = f"Under the latest amendment, the notice period for Service {e} is {v2} days."
    facts += [(0.25, f1), (0.75, f2)]
    cases.append(
        Case(
            "contradiction",
            f"What is the notice period for Service {e}?",
            [[f"{v1} days"], [f"{v2} days"]],
            None,
            [f1, f2],
        )
    )
    ghost = entity()  # unanswerable, with confusable twins present
    distract(ghost, _ATTRS[0], 3)
    cases.append(
        Case("unanswerable", f"What is the notice period for Service {ghost}?", [], None, [])
    )
    e, vn, vc = entity(), rng.randint(11, 97), rng.randint(11, 97)  # follow-up resolved from memory
    fn = _ATTRS[0][1].format(e=e, v=vn)
    fc = _ATTRS[1][1].format(e=e, v=vc)
    facts += [(0.35, fn), (0.6, fc)]
    cases.append(
        Case(
            "followup",
            "And what is its liability cap?",
            [[f"{vc} million"]],
            None,
            [fc],
            setup=_ATTRS[0][2].format(e=e),
        )
    )
    return _plant(pages, facts), cases


def _abstained(text: str) -> bool:
    u = text.upper()
    return "NOT FOUND" in u or "DOES NOT CONTAIN" in u or text.strip() == BASELINE_NOT_FOUND


def _match(pattern: str, text: str) -> bool:
    """An expected answer: a regular expression (as in questions.json) or plain text."""
    try:
        if re.search(pattern, text, re.I):
            return True
    except re.error:
        pass
    return _norm(pattern) in _norm(text)


def _correct(answer: str, case: Case) -> bool:
    if case.kind == "unanswerable":
        return _abstained(answer)
    if _abstained(answer) and not any(_match(a, answer) for alts in case.expect for a in alts):
        return False
    return all(any(_match(a, answer) for a in alts) for alts in case.expect)


def diagnose(result: dict[str, Any], case: Case, index: DocIndex) -> str | None:
    """Lost-in-the-Middle detection: classify why an RM3 answer was wrong."""
    if _correct(result["answer"], case) or not case.gold:
        return None
    gold_ids = {s.id for s in index.slices for g in case.gold if _norm(g)[:50] in _norm(s.text)}
    cands = {c for s in result["subtasks"] for c in s["trace"]["candidates"]}
    context = {c for s in result["subtasks"] for c in s["trace"]["context"]}
    if not gold_ids & cands:
        return (
            "dependency_failure"
            if case.kind == "multi_hop"
            and len(gold_ids & cands) < len(gold_ids)
            and gold_ids & cands
            else "retrieval_failure"
        )
    if case.kind == "multi_hop" and not gold_ids <= cands:
        return "dependency_failure"
    if not gold_ids & context:
        return "context_omission"
    kept = " ".join(e["text"] for s in result["subtasks"] for e in s["evidence"])
    if not any(_match(a, kept) for alts in case.expect for a in alts):
        return "compression_failure"
    if any(s.get("stability") and not s["stability"]["stable"] for s in result["subtasks"]):
        return "positional_failure"
    finding_text = " ".join(s["finding"] for s in result["subtasks"])
    if all(any(_match(a, finding_text) for a in alts) for alts in case.expect):
        return "aggregation_failure"
    return "reasoning_failure"


def calibrate_positions(
    engine: Engine, cases: list[Case], n_items: int = 10, progress: Callable[[str], None] = print
) -> dict[str, Any]:
    """Learn the model's positional curve (prompt-position study).

    For each question the gold slice is placed at the start, middle or end of a context of
    near-duplicate distractor slices (the Lost-in-the-Middle setup).
    """
    idx = engine.index
    reasoner = engine.llm or engine.extractive
    slots = [0, (n_items - 1) // 2, n_items - 1]
    hits = dict.fromkeys(slots, 0)
    total = 0
    for case in [c for c in cases if c.kind == "single"]:
        gold = [i for i, s in enumerate(idx.slices) if _norm(case.gold[0])[:50] in _norm(s.text)]
        if not gold:
            continue
        task = make_task(case.question, idx)
        pool = [i for i, _ in idx.search(task.key_terms, 60) if i not in gold][: n_items - 1]
        if len(pool) < n_items - 1:
            continue
        total += 1
        for slot in slots:
            order = [*pool[:slot], gold[0], *pool[slot:]]
            items = [
                Evidence(f"E{k + 1}", i, idx.slices[i].text, 1.0, "calibration", k)
                for k, i in enumerate(order)
            ]
            f = reasoner.reason(task, items, idx)
            hits[slot] += _correct(f.text, case)
        progress(f"  calibration {total}: " + " ".join(f"slot{s}={hits[s]}" for s in slots))
    acc = [hits[s] / total if total else 0.0 for s in slots]
    top = max(acc) or 1.0
    return {
        "name": f"learned:{getattr(reasoner, 'name', 'model')}",
        "slots": slots,
        "n_items": n_items,
        "questions": total,
        "accuracy": [round(a, 3) for a in acc],
        "curve": [round(max(0.05, a / top), 3) for a in acc],
        "variation_pp": round((max(acc) - min(acc)) * 100, 1) if total else None,
        "source": "bench --calibrate",
    }


def _semantic(index: DocIndex, embedder: Any, progress: Callable[[str], None]) -> dict[str, Any]:
    """Vectors for a benchmark index (built in a temporary folder) or nothing."""
    if embedder is None:
        return {}
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="rm3-vec-"))
    vectors = Vectors.load_or_build(root, index, embedder, progress=progress)
    return {"vectors": vectors, "embedder": embedder}


def run_bench(
    document: Document,
    *,
    name: str = "document",
    seeds: int = 3,
    llm: LLMReasoner | None = None,
    systems: Sequence[str] = ("traditional", "fine_slicing", "rm3"),
    calibrate: bool = False,
    qa_file: str | None = None,
    profile: dict[str, Any] | None = None,
    progress: Callable[[str], None] = print,
    embedder: Any = None,
    calib_items: int = 10,
) -> dict[str, Any]:
    """Plant known facts into the real document and measure every system on them."""
    base_pages = [(p.number, p.text) for p in document.pages]
    rows: dict[str, list[dict[str, Any]]] = {s: [] for s in systems}
    ingest: dict[str, list[float]] = {s: [] for s in systems}
    calibration = None
    for seed in range(seeds):
        pages, cases = make_suite(base_pages, seed)
        planted = Document.from_pages([t for _, t in pages], source=name)
        t0 = time.perf_counter()
        index = DocIndex.build(f"bench{seed}", name, planted)
        rm3_ingest = (time.perf_counter() - t0) * 1000
        for system in systems:
            progress(f"seed {seed + 1}/{seeds}: {system}")
            if system == "traditional":
                t0 = time.perf_counter()
                qa = make_baseline(index, llm)
                ingest[system].append((time.perf_counter() - t0) * 1000)
                for case in cases:
                    if case.setup:
                        baseline_ask(qa, case.setup)
                    r = baseline_ask(qa, case.question)
                    ok = _correct(r["answer"], case)
                    gold_hit = [
                        any(_norm(g)[:50] in _norm(c["text"]) for g in case.gold)
                        for c in r["citations"]
                    ]
                    rows[system].append(
                        {
                            "seed": seed,
                            "kind": case.kind,
                            "depth": case.depth,
                            "correct": ok,
                            "latency_ms": r["latency_ms"],
                            "context_tokens": r["context_tokens"],
                            "cited": len(gold_hit),
                            "cited_gold": sum(gold_hit),
                            "answer": r["answer"][:300],
                            "answer_words": _words(r["answer"]),
                            "question": case.question,
                        }
                    )
                continue
            ingest[system].append(rm3_ingest)
            opts = Options() if system == "rm3" else Options.fine_slicing()
            if system == "rm3" and llm is None:
                opts.passes = "always"
            engine = Engine(
                index,
                llm=llm,
                options=opts,
                profile=profile if system == "rm3" else None,
                **_semantic(index, embedder if system == "rm3" else None, progress),
            )
            if system == "rm3" and calibrate and llm is not None and calibration is None:
                progress("  learning the model's positional curve (prompt-position study)")
                calibration = calibrate_positions(
                    engine, cases, n_items=calib_items, progress=progress
                )
                engine.profile = calibration
            for case in cases:
                memory = SessionMemory() if case.setup else None
                if case.setup:
                    engine.ask(case.setup, memory=memory)
                r = engine.ask(case.question, memory=memory)
                ok = _correct(r["answer"], case)
                gold_ids = {
                    s.id for s in index.slices for g in case.gold if _norm(g)[:50] in _norm(s.text)
                }
                cited = [c["slice_id"] for c in r["citations"]]
                answered = [s for s in r["subtasks"] if not s["not_found"]]
                rows[system].append(
                    {
                        "seed": seed,
                        "kind": case.kind,
                        "depth": case.depth,
                        "correct": ok,
                        "latency_ms": r["timings_ms"]["total"],
                        "context_tokens": r["context_tokens"],
                        "cited": len(cited),
                        "cited_gold": sum(c in gold_ids for c in cited),
                        "coverage": statistics.fmean(s["coverage"] for s in answered)
                        if answered
                        else None,
                        "claims": r["verification"]["claims"],
                        "unsupported": len(r["verification"]["unsupported"]),
                        "under_cited": len(r["verification"]["under_cited"]),
                        "conflict_flagged": r["status"] == "conflict",
                        "stable": all(s["stable"] for s in r["subtasks"]),
                        "max_depth": max(s["recursion_depth"] for s in r["subtasks"]),
                        "memory_used": r["memory"]["used"],
                        "failure": diagnose(r, case, index),
                        "answer": r["answer"][:300],
                        "answer_words": _words(r["answer"]),
                        "question": case.question,
                        "timings": r["timings_ms"],
                    }
                )
    report: dict[str, Any] = {
        "document": name,
        "pages": len(base_pages),
        "seeds": seeds,
        "reasoner": llm.name if llm else "extractive",
        "systems": {s: summarize(rows[s], ingest[s]) for s in systems},
        "positional_calibration": calibration,
        "rows": rows,
    }
    if "rm3" in systems:
        report["acceptance"] = acceptance(report["systems"]["rm3"], calibration)
    if qa_file:
        report["gold_qa"] = run_gold_qa(
            document, name, qa_file, llm, systems, profile, progress, embedder
        )
    return report


def summarize(rows: list[dict[str, Any]], ingest_ms: list[float]) -> dict[str, Any]:
    def acc(sel: list[dict[str, Any]]) -> dict[str, Any]:
        k = sum(r["correct"] for r in sel)
        return {
            "correct": k,
            "n": len(sel),
            "accuracy": round(k / len(sel), 3) if sel else None,
            "ci95": _wilson(k, len(sel)),
        }

    kinds = sorted({r["kind"] for r in rows})
    singles = [r for r in rows if r["kind"] == "single"]
    depths = sorted({r["depth"] for r in singles})
    by_depth = {str(d): acc([r for r in singles if r["depth"] == d])["accuracy"] for d in depths}
    vals = [v for v in by_depth.values() if v is not None]
    lat = [r["latency_ms"] for r in rows]
    out: dict[str, Any] = {
        "overall": acc(rows),
        "by_kind": {k: acc([r for r in rows if r["kind"] == k]) for k in kinds},
        "by_depth": by_depth,
        "depth_variation_pp": round((max(vals) - min(vals)) * 100, 1) if vals else None,
        "middle_accuracy": acc(
            [r for r in singles if r["depth"] is not None and 0.3 <= r["depth"] <= 0.7]
        ),
        "latency_ms": {
            "mean": round(statistics.fmean(lat), 1) if lat else None,
            "p50": _pct(lat, 0.5),
            "p95": _pct(lat, 0.95),
            "p99": _pct(lat, 0.99),
            "max": _pct(lat, 1.0),
        },
        "ingest_ms": round(statistics.fmean(ingest_ms), 1) if ingest_ms else None,
        "answer_words_mean": round(statistics.fmean(r.get("answer_words", 0) for r in rows), 1)
        if rows
        else None,
        "context_tokens_mean": round(statistics.fmean(r["context_tokens"] for r in rows), 1)
        if rows
        else None,
    }
    cited = sum(r["cited"] for r in rows if r["kind"] != "unanswerable")
    out["citation_precision"] = (
        round(sum(r["cited_gold"] for r in rows if r["kind"] != "unanswerable") / cited, 3)
        if cited
        else None
    )
    if rows and "coverage" in rows[0]:
        covs = [
            r["coverage"] for r in rows if r["coverage"] is not None and r["kind"] != "unanswerable"
        ]
        claims = sum(r["claims"] for r in rows)
        contra = [r for r in rows if r["kind"] == "contradiction"]
        out.update(
            mandatory_coverage=round(statistics.fmean(covs), 3) if covs else None,
            unsupported_claim_rate=round(sum(r["unsupported"] for r in rows) / claims, 4)
            if claims
            else 0.0,
            under_cited_rate=round(sum(r.get("under_cited", 0) for r in rows) / claims, 4)
            if claims
            else 0.0,
            conflict_detection=acc([{**r, "correct": r["conflict_flagged"]} for r in contra])
            if contra
            else None,
            positional_stability=round(sum(r["stable"] for r in rows) / len(rows), 3),
            recursion_terminated=all(r["max_depth"] <= Options().max_depth for r in rows),
            failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
        )
    return out


def acceptance(s: dict[str, Any], calibration: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The RM3-RAG++ acceptance criteria, measured where this benchmark can measure them."""

    def row(kpi: str, target: str, value: Any, ok: bool | None, note: str = "") -> dict[str, Any]:
        return {
            "kpi": kpi,
            "target": target,
            "measured": value,
            "status": "n/a" if ok is None else ("PASS" if ok else "FAIL"),
            "note": note,
        }

    k = s["by_kind"]
    prompt_var = calibration["variation_pp"] if calibration else None
    return [
        row(
            "Mandatory evidence coverage",
            "100%",
            s.get("mandatory_coverage"),
            None if s.get("mandatory_coverage") is None else s["mandatory_coverage"] >= 0.999,
        ),
        row(
            "Positional accuracy variation (document depth)",
            "<= 5 pp",
            s["depth_variation_pp"],
            None if s["depth_variation_pp"] is None else s["depth_variation_pp"] <= 5,
        ),
        row(
            "Positional accuracy variation (prompt position)",
            "<= 5 pp",
            prompt_var,
            None if prompt_var is None else prompt_var <= 5,
            "needs --llm and --calibrate",
        ),
        row(
            "Middle-position accuracy",
            ">= 95%",
            s["middle_accuracy"]["accuracy"],
            None
            if s["middle_accuracy"]["accuracy"] is None
            else s["middle_accuracy"]["accuracy"] >= 0.95,
        ),
        row(
            "Memory recall (follow-up questions)",
            ">= 95%",
            k.get("followup", {}).get("accuracy"),
            None if "followup" not in k else k["followup"]["accuracy"] >= 0.95,
        ),
        row(
            "Dependency resolution (multi-hop)",
            ">= 95%",
            k.get("multi_hop", {}).get("accuracy"),
            None if "multi_hop" not in k else k["multi_hop"]["accuracy"] >= 0.95,
        ),
        row(
            "Unsupported-claim rate",
            "<= 1%",
            s.get("unsupported_claim_rate"),
            None
            if s.get("unsupported_claim_rate") is None
            else s["unsupported_claim_rate"] <= 0.01,
        ),
        row(
            "Citation precision",
            ">= 98%",
            s["citation_precision"],
            None if s["citation_precision"] is None else s["citation_precision"] >= 0.98,
        ),
        row(
            "Recursive termination",
            "100%",
            s.get("recursion_terminated"),
            s.get("recursion_terminated"),
        ),
        row(
            "Cross-tenant memory leakage",
            "0",
            "structural",
            None,
            "sessions are stored per token namespace; see tests",
        ),
    ]


def run_gold_qa(
    document: Document,
    name: str,
    qa_file: str,
    llm: LLMReasoner | None,
    systems: Sequence[str],
    profile: dict[str, Any] | None,
    progress: Callable[[str], None],
    embedder: Any = None,
) -> dict[str, Any]:
    """Accuracy on your own questions: [{"question": ..., "expect": ["..."] or [["a","b"],...]}]."""
    items = json.loads(Path(qa_file).read_text("utf-8"))
    if any("status" in it for it in items):  # a draft set: only checked pairs count
        items = [it for it in items if it.get("status") in ("keep", "fixed", "checked")]
    index = DocIndex.build("gold", name, document)
    cases = []
    for it in items:
        exp = it.get("expect", [])
        exp = [e if isinstance(e, list) else [e] for e in exp]
        cases.append(
            Case("unanswerable" if it.get("unanswerable") else "gold", it["question"], exp)
        )
    out = {}
    for system in systems:
        progress(f"your questions: {system}")
        rows: list[dict[str, Any]] = []
        if system == "traditional":
            qa = make_baseline(index, llm)
            for c in cases:
                r = baseline_ask(qa, c.question)
                rows.append(
                    {
                        "question": c.question,
                        "correct": _correct(r["answer"], c),
                        "latency_ms": r["latency_ms"],
                        "answer": r["answer"][:300],
                        "answer_words": _words(r["answer"]),
                    }
                )
        else:
            engine = Engine(
                index,
                llm=llm,
                options=Options() if system == "rm3" else Options.fine_slicing(),
                profile=profile if system == "rm3" else None,
                **_semantic(index, embedder if system == "rm3" else None, progress),
            )
            for c in cases:
                r = engine.ask(c.question)
                rows.append(
                    {
                        "question": c.question,
                        "correct": _correct(r["answer"], c),
                        "latency_ms": r["timings_ms"]["total"],
                        "answer": r["answer"][:300],
                        "answer_words": _words(r["answer"]),
                    }
                )
        k = sum(r["correct"] for r in rows)
        lat = [r["latency_ms"] for r in rows]
        out[system] = {
            "answer_words_mean": round(statistics.fmean(r["answer_words"] for r in rows), 1)
            if rows
            else None,
            "accuracy": round(k / len(rows), 3) if rows else None,
            "correct": k,
            "n": len(rows),
            "ci95": _wilson(k, len(rows)),
            "latency_p50": _pct(lat, 0.5),
            "latency_p95": _pct(lat, 0.95),
            "rows": rows,
        }
    return out


def _kind_cell(kind: str) -> Callable[[dict[str, Any]], str]:
    def cell(s: dict[str, Any]) -> str:
        return f"{s['by_kind'][kind]['correct']}/{s['by_kind'][kind]['n']}"

    return cell


def print_report(report: dict[str, Any]) -> None:
    systems = report["systems"]
    names = list(systems)
    print(
        f"\nRM3-RAG++ benchmark - {report['document']} ({report['pages']} pages), "
        f"{report['seeds']} seed(s), reasoner: {report['reasoner']}"
    )
    print(
        "Known facts were planted at measured depths of YOUR document, with confusable distractors.\n"
    )
    w = 16
    print("metric".ljust(34) + "".join(n.rjust(w) for n in names))

    def line(label: str, fn: Callable[[dict[str, Any]], Any]) -> None:
        vals = []
        for n in names:
            try:
                v = fn(systems[n])
            except (KeyError, TypeError):
                v = None
            vals.append("-" if v is None else str(v))
        print(label.ljust(34) + "".join(v.rjust(w) for v in vals))

    line("accuracy (all)", lambda s: f"{s['overall']['correct']}/{s['overall']['n']}")
    for kind in sorted({k for s in systems.values() for k in s["by_kind"]}):
        line(f"  {kind}", _kind_cell(kind))
    line("middle-depth accuracy (0.3-0.7)", lambda s: s["middle_accuracy"]["accuracy"])
    line("depth variation (pp)", lambda s: s["depth_variation_pp"])
    line("citation precision", lambda s: s["citation_precision"])
    line("mandatory coverage", lambda s: s.get("mandatory_coverage"))
    line("unsupported-claim rate", lambda s: s.get("unsupported_claim_rate"))
    line("under-cited claim rate", lambda s: s.get("under_cited_rate"))
    line("positional stability", lambda s: s.get("positional_stability"))
    line("latency p50 (ms)", lambda s: s["latency_ms"]["p50"])
    line("latency p95 (ms)", lambda s: s["latency_ms"]["p95"])
    line("latency p99 (ms)", lambda s: s["latency_ms"]["p99"])
    line("context tokens (mean)", lambda s: s["context_tokens_mean"])
    line("answer length (words, mean)", lambda s: s["answer_words_mean"])
    line("ingest (ms)", lambda s: s["ingest_ms"])
    if "rm3" in systems and systems["rm3"].get("failures"):
        print("\nRM3 failure diagnosis:", systems["rm3"]["failures"])
    if report.get("positional_calibration"):
        c = report["positional_calibration"]
        print(
            f"\nPrompt-position study ({c['questions']} questions, {c['n_items']} evidence items): "
            f"accuracy at slots {c['slots']} = {c['accuracy']}  -> variation {c['variation_pp']} pp"
        )
    if report.get("acceptance"):
        print("\nAcceptance criteria (RM3):")
        for r in report["acceptance"]:
            print(
                f"  [{r['status']:>4}] {r['kpi']:<48} target {r['target']:<8} measured {r['measured']}"
                + (f"  ({r['note']})" if r["note"] else "")
            )
    if report.get("gold_qa"):
        print("\nYour questions:")
        for n, g in report["gold_qa"].items():
            print(
                f"  {n:<14} {g['correct']}/{g['n']} correct, p50 {g['latency_p50']} ms, p95 {g['latency_p95']} ms, "
                f"answers average {g['answer_words_mean']} words"
            )


# -- web page and HTTP API ---------------------------------------------------------------------------

_PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RM3-RAG</title><style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1b1b1b;--mut:#666;--bd:#ddd;--ac:#0b57d0;--ok:#137333;--bad:#c5221f;--warn:#b06000}
@media (prefers-color-scheme:dark){:root{--bg:#151515;--fg:#eee;--mut:#aaa;--bd:#333;--ac:#8ab4f8;--ok:#81c995;--bad:#f28b82;--warn:#fdd663}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:20px 16px}h1{font-size:1.4rem;margin:0 0 4px}
h2{font-size:1.05rem;margin:22px 0 6px}p.m{color:var(--mut);margin:0 0 14px}
input,select,button,textarea{font:inherit;padding:8px 10px;border:1px solid var(--bd);border-radius:8px;background:var(--bg);color:var(--fg)}
button{background:var(--ac);color:#fff;border:0;cursor:pointer}button:disabled{opacity:.5}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:6px 0}.grow{flex:1;min-width:200px}
.card{border:1px solid var(--bd);border-radius:10px;padding:12px;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--bd);vertical-align:top}
.b{display:inline-block;padding:1px 8px;border-radius:10px;font-size:.8rem;border:1px solid currentColor}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}.mut{color:var(--mut)}pre{white-space:pre-wrap;margin:0}
</style></head><body><main>
<h1>RM3-RAG++ document Q&amp;A</h1><p class="m">Upload a PDF, ask questions, see evidence, coverage, verification and latency.</p>
<div class="row"><input id="tok" type="password" placeholder="Access token (if the server needs one)" class="grow"></div>
<h2>1. Document</h2><div class="row"><input id="file" type="file" accept=".pdf,.txt,.md,.zip"><button id="up">Upload and ingest</button><span id="upm" class="mut"></span></div>
<div class="row"><select id="doc" class="grow"></select><button id="ref">Refresh</button></div>
<h2>2. Ask</h2><div class="row"><input id="q" class="grow" placeholder="e.g. What is the notice period and the liability cap?"><button id="ask">Ask</button><button id="lst" title="Scan every passage and group by file" style="background:#5f6368">List all matches</button></div>
<div class="row"><label><input type="checkbox" id="cmp"> compare with traditional RAG</label><label><input type="checkbox" id="pp"> positional passes always</label><button id="newsess" style="background:none;color:var(--ac)">new session</button><span id="sess" class="mut"></span></div>
<div id="out"></div>
<h2>3. Benchmark this document</h2><p class="m">Plants known facts at measured depths with confusable distractors and compares systems.</p>
<div class="row"><label>seeds <input id="seeds" type="number" value="1" min="1" max="5" style="width:70px"></label><button id="bench">Run benchmark</button><span id="bm" class="mut"></span></div><div id="bout"></div>
</main><script>
const $=id=>document.getElementById(id);const S=window.sessionStorage;
let sess=S.getItem('rm3s')||Math.random().toString(36).slice(2,12);S.setItem('rm3s',sess);$('sess').textContent='session '+sess;
$('tok').value=S.getItem('rm3t')||'';$('tok').onchange=()=>S.setItem('rm3t',$('tok').value);
const H=(x={})=>Object.assign(x,$('tok').value?{authorization:'Bearer '+$('tok').value}:{});
function el(t,txt,cls){const e=document.createElement(t);if(txt!=null)e.textContent=String(txt);if(cls)e.className=cls;return e}
function table(head,rows){const t=el('table');const tr=el('tr');head.forEach(h=>tr.appendChild(el('th',h)));t.appendChild(tr);
rows.forEach(r=>{const x=el('tr');r.forEach(c=>{const td=el('td');if(c instanceof Node)td.appendChild(c);else td.textContent=c==null?'':String(c);x.appendChild(td)});t.appendChild(x)});return t}
async function api(path,opt={}){const r=await fetch(path,Object.assign(opt,{headers:H(opt.headers||{})}));const d=await r.json().catch(()=>({error:'bad response'}));if(!r.ok)throw new Error(d.message||d.error||r.status);return d}
async function docs(){try{const d=await api('/api/docs');const s=$('doc');s.replaceChildren();d.forEach(x=>{const o=el('option',`${x.name} - ${x.pages} pages, ${x.slices} slices`);o.value=x.doc_id;s.appendChild(o)})}catch(e){$('upm').textContent=e.message}}
$('ref').onclick=docs;$('newsess').onclick=()=>{sess=Math.random().toString(36).slice(2,12);S.setItem('rm3s',sess);$('sess').textContent='session '+sess};
$('up').onclick=async()=>{const f=$('file').files[0];if(!f)return;$('upm').textContent='ingesting...';
try{const d=await api('/api/ingest?name='+encodeURIComponent(f.name),{method:'POST',body:f});$('upm').textContent=`ingested ${d.name}: ${d.files>1?d.files+' files, ':''}${d.slices} slices in ${d.ingest_ms} ms`+(d.pages_without_text?` - ${d.pages_without_text} page(s) without text (scanned? run OCR first)`:'')+(d.skipped_files&&d.skipped_files.length?` - skipped ${d.skipped_files.length} unreadable file(s)`:'');await docs();$('doc').value=d.doc_id}catch(e){$('upm').textContent='error: '+e.message}};
function badge(s){return el('span',s,'b '+({answered:'ok',not_found:'warn',partial:'warn',conflict:'bad'}[s]||'mut'))}
$('ask').onclick=async()=>{const out=$('out');out.replaceChildren(el('p','thinking...','mut'));$('ask').disabled=true;
try{const r=await api('/api/ask',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({doc_id:$('doc').value,question:$('q').value,session_id:sess,compare_baseline:$('cmp').checked,passes:$('pp').checked?'always':'auto'})});
out.replaceChildren();const c=el('div',null,'card');const h=el('div');h.appendChild(badge(r.status));h.appendChild(el('span',`  ${r.timings_ms.total} ms - ${r.context_tokens} context tokens - ${r.models.join(', ')}`+(r.memory.used?' - memory used':'')+(r.memory.written?' - memory written':''),'mut'));c.appendChild(h);
if(r.rewritten!==r.question)c.appendChild(el('p','interpreted as: '+r.rewritten,'mut'));c.appendChild(el('pre',r.answer));
c.appendChild(el('p',`verification: ${r.verification.supported}/${r.verification.claims} claims supported`+(r.verification.unsupported.length?' - UNSUPPORTED: '+r.verification.unsupported.join(' | '):''),r.verification.unsupported.length?'bad':'ok'));
c.appendChild(table(['stage','ms'],Object.entries(r.timings_ms)));out.appendChild(c);
r.subtasks.forEach((s,i)=>{const d=el('div',null,'card');d.appendChild(el('b',`Subtask ${i+1}: ${s.text}`));
d.appendChild(el('p',`model ${s.model} - coverage ${Math.round(s.coverage*100)}% - recursion depth ${s.recursion_depth}`+(s.recursion_actions.length?' ('+s.recursion_actions.join('; ')+')':'')+(s.stability?` - positional agreement ${s.stability.agreement}`:'')+(s.conflict?' - CONFLICT':''),s.conflict?'bad':'mut'));
if(s.hops.length)d.appendChild(el('p','dependency resolved: '+s.hops.map(h=>h.from+' -> '+h.to).join(', '),'mut'));
d.appendChild(table(['mandatory evidence','retrieved','injected','evaluated','status'],s.coverage_table.map(x=>[x.item,x.retrieved?'yes':'no',x.injected?'yes':'no',x.evaluated?'yes':'no',el('span',x.status,x.status==='verified'?'ok':'bad')])));
d.appendChild(el('p',`context: ${s.context_tokens} tokens, order ${s.orchestration.order}`,'mut'));
d.appendChild(table(['id','pos','page','score','via','evidence'],s.evidence.map(e=>[e.eid,e.position,e.page,e.score,e.via+(e.dependency_of?' of '+e.dependency_of:''),e.text.slice(0,240)])));out.appendChild(d)});
if(r.baseline){const b=el('div',null,'card');b.appendChild(el('b','Traditional RAG (for comparison)'));b.appendChild(el('p',`${r.baseline.latency_ms} ms - ${r.baseline.context_tokens} context tokens`,'mut'));b.appendChild(el('pre',r.baseline.answer));out.appendChild(b)}}
catch(e){out.replaceChildren(el('p','error: '+e.message,'bad'))}finally{$('ask').disabled=false}};
$('q').addEventListener('keydown',e=>{if(e.key==='Enter')$('ask').click()});
$('lst').onclick=async()=>{const out=$('out');out.replaceChildren(el('p','scanning every passage...','mut'));
try{const r=await api('/api/list',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({doc_id:$('doc').value,query:$('q').value})});
out.replaceChildren(el('p',`${r.matches} matching passage(s) in ${r.files_matched} ${r.grouped_by}(s) - complete scan in ${r.elapsed_ms} ms. Use "quotes" for exact phrases.`,'mut'));
out.appendChild(table([r.grouped_by,'matches','pages','example'],r.groups.map(g=>[g.group,g.matches,g.pages.slice(0,15).join(', '),g.snippets.length?((g.snippets[0].page?'p.'+g.snippets[0].page+': ':'')+g.snippets[0].text):''])))}
catch(e){out.replaceChildren(el('p','error: '+e.message,'bad'))}};
$('bench').onclick=async()=>{$('bench').disabled=true;$('bm').textContent='starting...';
try{const j=await api('/api/bench',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({doc_id:$('doc').value,seeds:+$('seeds').value})});
for(;;){await new Promise(r=>setTimeout(r,2000));const s=await api('/api/bench/'+j.job_id);$('bm').textContent=s.status+' '+(s.progress||'');if(s.status!=='running'){if(s.report)showBench(s.report);break}}}
catch(e){$('bm').textContent='error: '+e.message}finally{$('bench').disabled=false}};
function showBench(r){const o=$('bout');o.replaceChildren();const n=Object.keys(r.systems);const g=(s,f)=>{try{const v=f(r.systems[s]);return v==null?'-':v}catch(_){return '-'}};
const rows=[['accuracy',s=>s.overall.correct+'/'+s.overall.n],['middle-depth accuracy',s=>s.middle_accuracy.accuracy],['depth variation pp',s=>s.depth_variation_pp],['citation precision',s=>s.citation_precision],['mandatory coverage',s=>s.mandatory_coverage],['latency p50 ms',s=>s.latency_ms.p50],['latency p95 ms',s=>s.latency_ms.p95],['context tokens',s=>s.context_tokens_mean]];
Object.keys(r.systems[n[0]].by_kind).forEach(k=>rows.splice(1,0,['  '+k,s=>s.by_kind[k].correct+'/'+s.by_kind[k].n]));
o.appendChild(table(['metric'].concat(n),rows.map(([l,f])=>[l].concat(n.map(s=>g(s,f))))));
if(r.acceptance){o.appendChild(el('h2','Acceptance criteria (RM3)'));o.appendChild(table(['KPI','target','measured','status'],r.acceptance.map(a=>[a.kpi,a.target,a.measured==null?'-':a.measured,el('span',a.status,a.status==='PASS'?'ok':a.status==='FAIL'?'bad':'mut')])))}}
docs();
</script></body></html>"""


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        addr: tuple[str, int],
        store: Store,
        token: str | Sequence[str] | None,
        llm: LLMReasoner | None,
        max_upload: int,
        *,
        accounts_file: str | None = None,
        rate_limit_per_min: int = 60,
    ) -> None:
        from longdoc.api import RateLimiter

        super().__init__(addr, _Handler)
        tokens = [token] if isinstance(token, str) else list(token or [])
        self.tokens = [t for t in tokens if t]
        self.token = self.tokens[0] if self.tokens else None
        self.store, self.llm, self.max_upload = store, llm, max_upload
        self.accounts_file = Path(accounts_file) if accounts_file else None
        self._accounts: tuple[float, Any] | None = None
        self.limiter = RateLimiter(rate_limit_per_min) if rate_limit_per_min > 0 else None
        self.jobs: dict[str, dict[str, Any]] = {}
        self.baselines: dict[str, Any] = {}
        self.lock = threading.Lock()
        self.embedder: Any = None
        self.vectors: dict[str, Vectors] = {}
        self.building: set[str] = set()

    @property
    def open(self) -> bool:
        """No tokens and no accounts: anyone may use the server (local use only)."""
        return not self.tokens and self.accounts_file is None

    def account_for(self, key: str) -> str | None:
        """The email of an active self-service key (from the longdoc app's accounts file)."""
        if self.accounts_file is None or not self.accounts_file.exists():
            return None
        from longdoc.accounts import AccountStore

        mtime = self.accounts_file.stat().st_mtime
        with self.lock:
            if self._accounts is None or self._accounts[0] != mtime:  # new sign-ups, revocations
                self._accounts = (mtime, AccountStore(self.accounts_file))
            accounts = self._accounts[1]
        return accounts.authenticate(key)

    def semantic_for(self, index: DocIndex) -> dict[str, Any]:
        """Vectors for ``index`` if ready; otherwise start building them in the background."""
        if self.embedder is None:
            return {}
        with self.lock:
            ready = self.vectors.get(index.doc_id)
            if ready is not None:
                return {"vectors": ready, "embedder": self.embedder}
            if index.doc_id in self.building:
                return {}
            self.building.add(index.doc_id)

        def build() -> None:
            try:
                vec = Vectors.load_or_build(
                    self.store.root,
                    index,
                    self.embedder,
                    progress=lambda m: print(f"{index.doc_id}: {m}", file=sys.stderr),
                )
                with self.lock:
                    self.vectors[index.doc_id] = vec
            except Exception as exc:  # keep answering with keyword search
                sys.stderr.write(f"embedding {index.doc_id} failed: {type(exc).__name__}: {exc}\n")
            finally:
                with self.lock:
                    self.building.discard(index.doc_id)

        threading.Thread(target=build, daemon=True).start()
        return {}


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(
            f"{self.address_string()} {self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}\n"
        )

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if ctype.startswith("text/html"):
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(
            status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8"
        )

    def _err(self, status: int, code: str, message: str) -> None:
        self._json(status, {"error": code, "message": message})

    def _namespace(self) -> str | None:
        """Tenant namespace for memory isolation; None if the key is missing or wrong."""
        auth = self.headers.get("Authorization", "")
        supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if self.server.open:
            return "public"
        if not supplied:
            return None
        for token in self.server.tokens:
            if secrets.compare_digest(supplied.encode(), token.encode()):
                return "t" + hashlib.sha256(supplied.encode()).hexdigest()[:16]
        email = self.server.account_for(supplied)
        if email:
            return "u" + hashlib.sha256(email.encode()).hexdigest()[:16]
        return None

    def _throttled(self, ns: str) -> bool:
        limiter = self.server.limiter
        if limiter is None:
            return False
        wait = limiter.check(f"{ns}|{self.client_address[0]}")
        if wait is None:
            return False
        self.send_response(429)
        body = json.dumps(
            {"error": "rate_limited", "message": f"Too many requests; retry in {wait} s."}
        ).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Retry-After", str(wait))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def _body(self, limit: int) -> bytes | None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > limit:
            self.close_connection = True
            self._err(413, "too_large", f"Body must be at most {limit} bytes.")
            return None
        return self.rfile.read(n) if n else b""

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/":
            return self._send(200, _PAGE.encode(), "text/html; charset=utf-8")
        if path == "/api/health":
            return self._json(
                200,
                {
                    "status": "ok",
                    "version": VERSION,
                    "reasoner": self.server.llm.name if self.server.llm else "extractive",
                },
            )
        if self._namespace() is None:
            return self._err(401, "unauthorized", "Missing or invalid token.")
        if path == "/api/docs":
            return self._json(200, self.server.store.list())
        if path.startswith("/api/bench/"):
            job = self.server.jobs.get(path.rsplit("/", 1)[1])
            return self._json(200, job) if job else self._err(404, "not_found", "No such job.")
        return self._err(404, "not_found", "No such route.")

    def do_POST(self) -> None:
        url = urllib.parse.urlsplit(self.path)
        ns = self._namespace()
        if ns is None:
            return self._err(401, "unauthorized", "Missing or invalid token.")
        if self._throttled(ns):
            return None
        try:
            if url.path == "/api/ingest":
                body = self._body(self.server.max_upload)
                if body is None:
                    return None
                name = urllib.parse.parse_qs(url.query).get("name", ["upload.pdf"])[0][:200]
                index = self.server.store.ingest_bytes(body, name)
                return self._json(201, {"doc_id": index.doc_id, **index.meta})
            raw = self._body(64 * 1024)
            if raw is None:
                return None
            data = json.loads(raw or b"{}")
            if not isinstance(data, dict):
                return self._err(400, "bad_request", "Send a JSON object.")
            if url.path == "/api/ask":
                return self._ask(data, ns)
            if url.path == "/api/bench":
                return self._bench(data)
            if url.path == "/api/list":
                listed = self.server.store.get(str(data.get("doc_id", "")))
                if listed is None:
                    return self._err(404, "not_found", "Unknown doc_id.")
                return self._json(
                    200,
                    list_matches(
                        listed, str(data.get("query", ""))[:500], require_all=not data.get("any")
                    ),
                )
            return self._err(404, "not_found", "No such route.")
        except json.JSONDecodeError:
            return self._err(400, "bad_request", "Invalid JSON.")
        except LongDocError as exc:  # the model server failed: explain, do not hide it
            return self._err(502, "model_error", describe_error(exc)[:500])
        except (ValueError, OSError) as exc:
            return self._err(422, "invalid_request", str(exc)[:300])
        except Exception as exc:  # report, never leak a traceback
            sys.stderr.write(f"error: {type(exc).__name__}: {exc}\n")
            return self._err(500, "internal_error", type(exc).__name__)

    def _ask(self, data: dict[str, Any], ns: str) -> None:
        index = self.server.store.get(str(data.get("doc_id", "")))
        question = str(data.get("question", "")).strip()[:2000]
        if index is None:
            return self._err(404, "not_found", "Unknown doc_id. Upload a document first.")
        if not question:
            return self._err(422, "invalid_request", "question is required.")
        session = str(data.get("session_id") or "default")
        memory = self.server.store.memory(ns, index.doc_id, session)
        llm = self.server.llm
        profile = self.server.store.profile(llm.name) if llm else None
        engine = Engine(index, llm=llm, profile=profile, **self.server.semantic_for(index))
        passes = data.get("passes") if data.get("passes") in ("auto", "always", "off") else None
        result = engine.ask(
            question,
            memory=memory,
            passes=passes,
            knowledge=self.server.store.knowledge(ns, index.doc_id),
        )
        if data.get("compare_baseline"):
            with self.server.lock:
                qa = self.server.baselines.get(index.doc_id) or make_baseline(index, llm)
                self.server.baselines[index.doc_id] = qa
            result["baseline"] = baseline_ask(qa, result["rewritten"])
        return self._json(200, result)

    def _bench(self, data: dict[str, Any]) -> None:
        index = self.server.store.get(str(data.get("doc_id", "")))
        if index is None:
            return self._err(404, "not_found", "Unknown doc_id.")
        if any(j["status"] == "running" for j in self.server.jobs.values()):
            return self._err(409, "busy", "A benchmark is already running.")
        seeds = max(1, min(5, int(data.get("seeds", 1))))
        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {"status": "running", "progress": "", "report": None}
        self.server.jobs[job_id] = job

        def work() -> None:
            try:
                job["report"] = run_bench(
                    index.document(),
                    name=index.name,
                    seeds=seeds,
                    llm=self.server.llm,
                    systems=("traditional", "rm3")
                    if self.server.llm
                    else ("traditional", "fine_slicing", "rm3"),
                    progress=lambda m: job.__setitem__("progress", m),
                )
                job["report"].pop("rows", None)
                job["status"] = "done"
            except Exception as exc:
                job.update(status="failed", progress=f"{type(exc).__name__}: {exc}")

        threading.Thread(target=work, daemon=True).start()
        return self._json(202, {"job_id": job_id})


def serve(
    store: Store,
    host: str,
    port: int,
    token: str | Sequence[str] | None,
    llm: LLMReasoner | None,
    max_upload_mb: int = 50,
    embedder: Any = None,
    *,
    accounts_file: str | None = None,
    rate_limit_per_min: int = 60,
) -> None:
    server = _Server(
        (host, port),
        store,
        token,
        llm,
        max_upload_mb * 1024 * 1024,
        accounts_file=accounts_file,
        rate_limit_per_min=rate_limit_per_min,
    )
    server.embedder = embedder
    if server.open and host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "WARNING: listening on a public address WITHOUT a token. Set RM3_TOKEN.",
            file=sys.stderr,
        )
    print(
        f"RM3-RAG++ on http://{host}:{port}  (reasoner: {llm.name if llm else 'extractive'}, store: {store.root})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# -- command line ------------------------------------------------------------------------------------


def _print_result(r: dict[str, Any], verbose: bool) -> None:
    print(f"\nQ: {r['question']}")
    if r["rewritten"] != r["question"]:
        print(f"   (interpreted as: {r['rewritten']})")
    print(f"A [{r['status']}]: {r['answer']}")
    for c in r["citations"]:
        src = f"{c['source']} " if c.get("source") else ""
        case = f"{c['case']} - " if c.get("case") else ""
        print(f"   [{c['eid']}] {src}page {c['page']} - {case}{c['heading'] or '(untitled)'}")
    v = r["verification"]
    print(
        f"   verified {v['supported']}/{v['claims']} claims; models {', '.join(r['models'])}; "
        f"{r['context_tokens']} context tokens; {r['timings_ms']['total']} ms"
    )
    for rep in v.get("repairs", []):
        if rep["action"] == "removed":
            print(f"   - removed (not in any evidence): {rep['claim']}")
        elif rep["action"] == "removed (judge)":
            print(f"   - removed (the model judged it unsupported by its evidence): {rep['claim']}")
        else:
            print(f"   ~ re-cited to {rep['to']}: {rep['claim']}")
    for claim in v.get("unsupported", []):
        print(f"   ! not supported by the cited evidence: {claim}")
    for claim in v.get("under_cited", []):
        print(f"   ~ in the context but not in the evidence it cites: {claim}")
    if verbose:
        for s in r["subtasks"]:
            print(
                f"   - subtask: {s['text']}  coverage {s['coverage']:.0%}, depth {s['recursion_depth']}, "
                f"hops {[h['to'] for h in s['hops']]}, stable {s['stable']}"
            )
            for row in s["coverage_table"]:
                print(f"       {row['status']:<10} {row['item']}")
        print("   timings (ms):", r["timings_ms"])
    if r.get("baseline"):
        b = r["baseline"]
        print(
            f"   traditional RAG ({b['latency_ms']} ms, {b['context_tokens']} tokens): {b['answer'][:300]}"
        )


def _load_index(store: Store, source: str) -> DocIndex:
    index = store.get(source)
    if index is not None:
        return index
    t0 = time.perf_counter()
    try:
        index = store.ingest_file(source)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Not an ingested doc_id, file, folder or .zip: {source} ({exc})") from exc
    m = index.meta
    files = f"{m.get('files', 1)} file(s), " if m.get("files", 1) > 1 else ""
    print(
        f"ingested {index.name}: {files}{m['pages']} pages, {m['slices']} slices "
        f"({(time.perf_counter() - t0) * 1000:.0f} ms) -> doc_id {index.doc_id}",
        file=sys.stderr,
    )
    if m.get("ocr_pages"):
        print(f"note: read {m['ocr_pages']} scanned page(s) with OCR", file=sys.stderr)
    if m.get("pages_without_text"):
        print(
            f"note: {m['pages_without_text']} page(s) have no text layer (scanned images?); "
            "run OCR on those PDFs first, e.g. `ocrmypdf in.pdf out.pdf`.",
            file=sys.stderr,
        )
    for skip in m.get("skipped_files", []):
        print(f"note: skipped {skip['file']}: {skip['reason']}", file=sys.stderr)
    return index


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (``rm3rag``)."""
    ap = argparse.ArgumentParser(
        allow_abbrev=False,
        prog="rm3rag",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--store", default=os.environ.get("RM3_STORE", "rm3_store"), help="Data directory"
    )
    ap.add_argument(
        "--llm",
        default=os.environ.get("RM3_LLM", "none"),
        choices=["none", "local", "ollama", "openai", "anthropic"],
        help="Reasoning model: none = built-in extractive engine",
    )
    ap.add_argument("--model", help="Model name (ollama/openai/anthropic)")
    ap.add_argument(
        "--model-path", help=f"GGUF file for --llm local (default {DEFAULT_MODEL_PATH})"
    )
    ap.add_argument("--base-url", help="Server URL for --llm ollama/openai")
    ap.add_argument(
        "--reasoning-effort",
        help="--llm openai reasoning models (gpt-5 ...): e.g. minimal, so a short answer "
        "budget is not spent on hidden reasoning",
    )
    ap.add_argument(
        "--full-context-chars",
        type=int,
        default=12_000,
        help="With an LLM, give documents up to this size to the model whole (0 = always retrieve)",
    )
    ap.add_argument("--n-ctx", type=int, default=4096, help="Context window for --llm local")
    ap.add_argument("--max-tokens", type=int, default=160, help="Answer length limit for the LLM")
    ap.add_argument(
        "--synthesize",
        action="store_true",
        help="Merge multi-part answers with one extra LLM call (kept only if it verifies)",
    )
    ap.add_argument(
        "--judge",
        action="store_true",
        help="The LLM checks each claim against its cited evidence (one short call per claim)",
    )
    ap.add_argument(
        "--no-knowledge",
        action="store_true",
        help="Do not reuse or store validated answers across sessions",
    )
    ap.add_argument(
        "--ocr",
        action="store_true",
        help="Require OCR for scanned pages (it is used automatically when Tesseract is installed)",
    )
    ap.add_argument("--no-ocr", action="store_true", help="Never run OCR")
    ap.add_argument("--parallel", type=int, default=4, help="Subtasks answered at once (LLM)")
    ap.add_argument(
        "--embed",
        default=os.environ.get("RM3_EMBED", "none"),
        help="Meaning-based retrieval: ollama:bge-m3 or local:PATH.gguf (default: none)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser(
        "graph", help="Relations of a named entity (who/what it is linked to, with pages)"
    )
    p.add_argument("source")
    p.add_argument("entity", nargs="?", help="Entity name (omit to list the most mentioned)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("memory", help="List or forget validated answers kept for a document")
    p.add_argument("source")
    p.add_argument("--forget", metavar="FACT_ID", help="Forget one fact")
    p.add_argument("--forget-all", action="store_true", help="Forget every fact for this document")
    p = sub.add_parser("embed", help="Build meaning-based vectors for a document (needs --embed)")
    p.add_argument("source")
    p = sub.add_parser("ingest", help="Ingest a file, folder or .zip (PDF/TXT/MD)")
    p.add_argument("file")
    p = sub.add_parser("ask", help="Ask questions about a file or ingested doc_id")
    p.add_argument("source")
    p.add_argument("questions", nargs="+")
    p.add_argument("--session", default="cli")
    p.add_argument("--passes", choices=["auto", "always", "off"])
    p.add_argument("--compare", action="store_true", help="Also run traditional RAG")
    p.add_argument("--json", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--server", help="Ask a running rm3rag server instead (URL)")
    p.add_argument("--token", default=os.environ.get("RM3_TOKEN"))
    p = sub.add_parser(
        "list", help="Every place a term occurs, grouped by file (complete, not top-k)"
    )
    p.add_argument("source", help="doc_id, file, folder, .zip, or folder inside a .zip")
    p.add_argument("query", help='Words that must all occur; "quoted phrase" for exact phrases')
    p.add_argument("--any", action="store_true", help="Match slices with any of the words")
    p.add_argument("--limit", type=int, default=50, help="Groups to print (all go to --json)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("draft-qa", help="Draft questions with answers for a person to check")
    p.add_argument("source")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--out", default="qa_draft.json")
    p = sub.add_parser("chat", help="Interactive questions with session memory")
    p.add_argument("source")
    p = sub.add_parser("serve", help="Web page + HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-upload-mb", type=int, default=50)
    p = sub.add_parser("bench", help="Accuracy, latency and positional robustness on your document")
    p.add_argument("file")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--systems", default="traditional,fine_slicing,rm3")
    p.add_argument("--calibrate", action="store_true", help="Learn the LLM's positional curve")
    p.add_argument(
        "--calib-items", type=int, default=10, help="Evidence items in the position study"
    )
    p.add_argument("--qa", help="Your own questions: JSON list of {question, expect}")
    p.add_argument("--out", help="Write the full JSON report here")
    args = ap.parse_args(argv)

    if args.cmd == "ask" and args.server:
        return _remote_ask(args)
    try:
        return _run(args)
    except LongDocError as exc:
        print(f"error: {describe_error(exc)}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    store = Store(args.store, ocr=not args.no_ocr and os.environ.get("RM3_OCR", "auto") != "0")
    if args.ocr and not ocr_available():
        print(
            "note: --ocr needs pdftoppm (Poppler) and tesseract on PATH; continuing without OCR",
            file=sys.stderr,
        )
    llm = make_llm(
        args.llm,
        model=args.model,
        model_path=args.model_path,
        base_url=args.base_url,
        n_ctx=args.n_ctx,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    profile = store.profile(llm.name) if llm else None
    embedder = make_embedder(args.embed)

    def engine_for(index: DocIndex) -> Engine:
        extra: dict[str, Any] = {}
        if embedder is not None:
            vectors = Vectors.load_or_build(
                store.root, index, embedder, progress=lambda m: print(m, file=sys.stderr)
            )
            extra = {"vectors": vectors, "embedder": embedder}
        opts = Options(
            synthesize=args.synthesize,
            judge=args.judge,
            knowledge=not args.no_knowledge,
            parallel=max(1, args.parallel),
            full_context_chars=getattr(args, "full_context_chars", 12_000),
        )
        return Engine(index, llm=llm, profile=profile, options=opts, **extra)

    if args.cmd == "draft-qa":
        drafts = draft_questions(_load_index(store, args.source), llm, args.n)
        Path(args.out).write_text(json.dumps(drafts, indent=1, ensure_ascii=False), "utf-8")
        print(
            f"wrote {len(drafts)} drafts to {args.out}. Check each against its passage: set status to "
            f'"keep" or fix it and set "fixed"; unchecked ones are ignored by bench --qa.'
        )
        return 0
    if args.cmd == "graph":
        index = _load_index(store, args.source)
        g = index.graph()
        if not args.entity:
            top = sorted(g["nodes"].values(), key=lambda n: -n["mentions"])[:30]
            if args.json:
                print(json.dumps(top, ensure_ascii=False))
                return 0
            print(f"{len(g['nodes'])} entities, {len(g['edges'])} relations. Most mentioned:")
            for n in top:
                print(f"  {n['name']}  ({n['mentions']} mentions)")
            return 0
        rels = index.neighbors(args.entity)
        node = g["nodes"].get(args.entity.lower())
        if args.json:
            print(
                json.dumps(
                    {
                        "entity": args.entity,
                        "relations": rels,
                        "facts": node["facts"] if node else [],
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if not rels and not node:
            print(f"no entity matching {args.entity!r}")
            return 1
        for r in rels[:60]:
            sl = index.slices[r["slice"]]
            arrow = f"--{r['relation']}-->" if r["direction"] == "out" else f"<--{r['relation']}--"
            print(f"  {args.entity} {arrow} {r['entity']}   ({sl.where()})")
        for f in (node or {}).get("facts", [])[:10]:
            print(f"  fact: {f['text']}   ({index.slices[f['slice']].where()})")
        return 0
    if args.cmd == "memory":
        index = _load_index(store, args.source)
        kb = store.knowledge("local", index.doc_id)
        if args.forget or args.forget_all:
            n = kb.forget(None if args.forget_all else args.forget)
            print(f"forgot {n} fact(s)")
            return 0
        if not kb.facts:
            print("no validated answers stored for this document yet")
        for f in kb.facts:
            print(
                f"{f['id']}  {f['created_at']}  used {f.get('hits', 0)}x  {f['model']}\n"
                f"   Q: {f['question']}\n   A: {f['answer'][:200]}"
            )
        return 0
    if args.cmd == "embed":
        if embedder is None:
            raise SystemExit("embed needs --embed ollama:bge-m3 (or local:PATH.gguf)")
        index = _load_index(store, args.source)
        t0 = time.perf_counter()
        vectors = Vectors.load_or_build(
            store.root, index, embedder, progress=lambda m: print(m, file=sys.stderr)
        )
        print(
            f"{len(vectors)} slice vectors ({vectors.dim} dims, {embedder.name}) ready for "
            f"{index.doc_id} in {time.perf_counter() - t0:.1f} s"
        )
        return 0
    if args.cmd == "ingest":
        index = _load_index(store, args.file)
        print(json.dumps({"doc_id": index.doc_id, **index.meta}, indent=1))
        return 0
    if args.cmd == "ask":
        index = _load_index(store, args.source)
        engine = engine_for(index)
        memory = store.memory("local", index.doc_id, args.session)
        qa = make_baseline(index, llm) if args.compare else None
        for q in args.questions:
            r = engine.ask(
                q,
                memory=memory,
                passes=args.passes,
                knowledge=store.knowledge("local", index.doc_id),
            )
            if qa is not None:
                r["baseline"] = baseline_ask(qa, r["rewritten"])
            if args.json:
                print(json.dumps(r, ensure_ascii=False))
            else:
                _print_result(r, args.verbose)
        return 0
    if args.cmd == "list":
        index = _load_index(store, args.source)
        res = list_matches(index, args.query, require_all=not args.any)
        if args.json:
            print(json.dumps(res, ensure_ascii=False))
            return 0
        print(
            f"\n{res['matches']} matching passage(s) in {res['files_matched']} "
            f"{'file' if res.get('grouped_by') == 'file' else 'section'}(s) for {args.query!r} "
            f"({res['elapsed_ms']} ms, every slice scanned)"
        )
        for g in res["groups"][: args.limit]:
            pages = ", ".join(str(x) for x in g["pages"][:12]) + (
                " ..." if len(g["pages"]) > 12 else ""
            )
            print(f"\n  {g['group']}  -  {g['matches']} match(es), pages {pages or '-'}")
            for sn in g["snippets"]:
                print(f"     p.{sn['page']}: {sn['text'][:220]}")
        if len(res["groups"]) > args.limit:
            print(f"\n  ... {len(res['groups']) - args.limit} more (use --limit or --json)")
        return 0
    if args.cmd == "chat":
        index = _load_index(store, args.source)
        engine = engine_for(index)
        memory = store.memory("local", index.doc_id, "chat-" + uuid.uuid4().hex[:8])
        print("Ask questions (empty line to quit). Follow-ups like 'and its renewal?' use memory.")
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if not q:
                break
            _print_result(
                engine.ask(q, memory=memory, knowledge=store.knowledge("local", index.doc_id)),
                verbose=False,
            )
        return 0
    if args.cmd == "serve":
        tokens = [os.environ.get("RM3_TOKEN", ""), *os.environ.get("RM3_TOKENS", "").split(",")]
        serve(
            store,
            args.host,
            args.port,
            [t.strip() for t in tokens if t.strip()],
            llm,
            args.max_upload_mb,
            embedder,
            accounts_file=os.environ.get("RM3_ACCOUNTS_FILE") or None,
            rate_limit_per_min=int(os.environ.get("RM3_RATE_LIMIT_PER_MIN", "60")),
        )
        return 0
    if args.cmd == "bench":
        document = load_document(args.file)
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
        report = run_bench(
            document,
            name=Path(args.file).name,
            seeds=args.seeds,
            llm=llm,
            systems=systems,
            calibrate=args.calibrate,
            qa_file=args.qa,
            profile=profile,
            progress=lambda m: print(m, file=sys.stderr),
            embedder=embedder,
            calib_items=args.calib_items,
        )
        if report.get("positional_calibration") and llm is not None:
            path = store.save_profile(llm.name, report["positional_calibration"])
            print(f"saved the learned positional profile to {path}", file=sys.stderr)
        print_report(report)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")
            print(f"\nfull report: {args.out}")
        return 0
    return 1


def _remote_ask(args: argparse.Namespace) -> int:
    headers = {"content-type": "application/json"}
    if args.token:
        headers["authorization"] = f"Bearer {args.token}"
    base = args.server.rstrip("/")
    for q in args.questions:
        body = json.dumps(
            {
                "doc_id": args.source,
                "question": q,
                "session_id": args.session,
                "compare_baseline": args.compare,
            }
        ).encode()
        req = urllib.request.Request(base + "/api/ask", data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:  # nosec B310  # URL is the configured model server
                r = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            print(f"error {exc.code}: {exc.read()[:300].decode(errors='replace')}", file=sys.stderr)
            return 2
        print(json.dumps(r, ensure_ascii=False) if args.json else "", end="")
        if not args.json:
            _print_result(r, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
