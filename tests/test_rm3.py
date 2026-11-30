"""RM3-RAG++: every mechanism on small documents, the HTTP server, and the benchmark harness."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from longdoc import Document
from longdoc.rm3 import (
    FLAT_PROFILE,
    NOT_FOUND,
    U_PROFILE,
    DocIndex,
    Engine,
    Evidence,
    LLMReasoner,
    Options,
    SessionMemory,
    Store,
    _Server,
    build_slices,
    decompose,
    entities_in,
    make_suite,
    make_task,
    orchestrate,
    retrieve,
    run_bench,
)

FILLER = (
    "The parties acknowledge that this provision is material and that each relied on it. "
    "No waiver is effective unless made in writing and signed by the waiving party. "
)
PAGES = [
    "1. Term\n\nThe initial term is thirty-six (36) months from the Effective Date.\n\n"
    + FILLER * 3,
    "2. Fees\n\nInvoices are payable within 30 days of receipt. "
    + FILLER * 2
    + "\n\nProject Kestrel-417 is managed under the internal code VX-5312.\n\n"
    + FILLER,
    "3. Liability\n\nThe liability cap for Service Osprey-208 is 12 million dollars. "
    + FILLER * 2
    + "\n\nThe approved budget for code VX-5312 is 57 million dollars.\n\n"
    + "The approved budget for code VX-5313 is 21 million dollars.\n\n"
    + FILLER,
    "4. Notices\n\nThe notice period for Service Heron-552 is 30 days.\n\n"
    + FILLER * 2
    + "\n\nUnder the latest amendment, the notice period for Service Heron-552 is 90 days.\n\n"
    + "The notice period for Service Heron-553 is 45 days. See Section 1 for the term.",
]


@pytest.fixture(scope="module")
def index() -> DocIndex:
    return DocIndex.build("t", "contract.txt", Document.from_pages(PAGES))


def engine(index: DocIndex, **opts: Any) -> Engine:
    return Engine(index, options=Options(**opts))


# -- ingestion -----------------------------------------------------------------------------------


def test_slices_keep_sections_pages_and_paragraphs(index: DocIndex) -> None:
    assert len(index.slices) > 4
    assert {s.page for s in index.slices} == {1, 2, 3, 4}
    headings = {s.heading for s in index.slices}
    assert {"1. Term", "3. Liability"} <= headings
    # a planted paragraph never merges into its neighbours' sentences
    joined = next(s for s in index.slices if "VX-5312." in s.text).text
    assert "\n\nProject Kestrel-417 is managed" in joined or joined.startswith(
        "Project Kestrel-417"
    )
    assert all(len(s.text.split()) <= 160 for s in index.slices)


def test_cross_references_form_a_graph(index: DocIndex) -> None:
    ref = next(i for i, s in enumerate(index.slices) if "See Section 1" in s.text)
    assert {index.slices[j].section for j in index.referenced(ref)} == {index.slices[0].section}


def test_index_round_trips_through_json(index: DocIndex) -> None:
    again = DocIndex.from_json(json.loads(json.dumps(index.to_json())))
    assert [s.text for s in again.slices] == [s.text for s in index.slices]
    assert again.search(["liabil"], 3) == index.search(["liabil"], 3)


def test_entities_and_decomposition() -> None:
    assert entities_in("Budget for Project Kestrel-417 under code VX-5312?")[:2] == [
        "Kestrel-417",
        "VX-5312",
    ]
    assert decompose(
        "What is the notice period and the liability cap for Service Kestrel-417?"
    ) == [
        "What is the notice period for Service Kestrel-417?",
        "What is the liability cap for Service Kestrel-417?",
    ]
    assert decompose("When is payment due?") == ["When is payment due?"]
    assert len(decompose("Who signs? When is it due; how long is the term")) == 3
    assert decompose("Compare the notice period of Service A-1 and Service B-2") == [
        "What is the notice period of Service A-1?",
        "What is the notice period of Service B-2?",
    ]
    assert decompose("What are the terms and conditions?") == ["What are the terms and conditions?"]


# -- answering -----------------------------------------------------------------------------------


def test_single_fact_with_citation_page_and_verification(index: DocIndex) -> None:
    r = engine(index).ask("What is the liability cap for Service Osprey-208?")
    assert r["status"] == "answered" and "12 million" in r["answer"]
    assert r["citations"][0]["page"] == 3
    assert r["verification"]["claims"] >= 1 and not r["verification"]["unsupported"]
    assert r["subtasks"][0]["coverage"] == 1.0
    assert set(r["timings_ms"]) >= {"retrieve", "orchestrate", "reason", "verify", "total"}


def test_multi_part_questions_are_answered_part_by_part(index: DocIndex) -> None:
    r = engine(index).ask("How long is the initial term and when are invoices payable?")
    assert len(r["subtasks"]) == 2
    assert "36" in r["answer"] and "30 days" in r["answer"]


def test_multi_hop_dependency_resolution(index: DocIndex) -> None:
    r = engine(index).ask("What is the approved budget for Project Kestrel-417?")
    assert "57 million" in r["answer"] and "21 million" not in r["answer"]
    hop = r["subtasks"][0]["hops"][0]
    assert hop["to"] == "vx-5312"
    without = engine(index, bridge=False).ask(
        "What is the approved budget for Project Kestrel-417?"
    )
    assert "57 million" not in without["answer"]


def test_contradictions_are_reported_with_both_values(index: DocIndex) -> None:
    r = engine(index).ask("What is the notice period for Service Heron-552?")
    assert r["status"] == "conflict"
    assert "30 days" in r["answer"] and "90 days" in r["answer"] and "45 days" not in r["answer"]


def test_absent_facts_and_confusable_twins_are_declined(index: DocIndex) -> None:
    assert (
        engine(index).ask("What carbon emissions reporting is required?")["status"] == "not_found"
    )
    r = engine(index).ask("What is the notice period for Service Heron-999?")
    assert r["status"] == "not_found" and r["answer"] == NOT_FOUND


def test_mandatory_coverage_table(index: DocIndex) -> None:
    sub = engine(index).ask("What is the liability cap for Service Osprey-208?")["subtasks"][0]
    rows = {r["item"]: r for r in sub["coverage_table"]}
    assert rows["osprey-208"]["status"] == "verified"
    assert all(r["retrieved"] and r["injected"] for r in rows.values())
    missing = engine(index).ask("What is the notice period for Service Heron-999?")["subtasks"][0]
    assert {r["status"] for r in missing["coverage_table"]} & {"missing", "omitted", "overlooked"}


def test_recursion_is_bounded(index: DocIndex) -> None:
    for q in ("What is the approved budget for Project Kestrel-417?", "How long is the term?"):
        assert all(
            s["recursion_depth"] <= Options().max_depth for s in engine(index).ask(q)["subtasks"]
        )


# -- PACO -----------------------------------------------------------------------------------------


def test_paco_respects_budget_and_places_strongest_at_the_edges(index: DocIndex) -> None:
    task = make_task("What is the notice period for Service Heron-552?", index)
    cands = retrieve(index, task, 40)
    items, meta = orchestrate(index, task, cands, Options(budget_tokens=400), U_PROFILE, [0])
    assert meta["used_tokens"] <= 400 * 1.25
    if len(items) >= 3:
        by_r = sorted(items, key=lambda e: -e.R)
        assert {items[0].eid, items[-1].eid} == {by_r[0].eid, by_r[1].eid}
        assert meta["utility_paco"] >= meta["utility_relevance"]
    flat, _ = orchestrate(index, task, cands, Options(), FLAT_PROFILE, [0])
    assert [e.R for e in flat if e.dependency_of is None] == sorted(
        (e.R for e in flat if e.dependency_of is None), reverse=True
    )


def test_fine_slicing_preset_switches_mechanisms_off(index: DocIndex) -> None:
    r = Engine(index, options=Options.fine_slicing()).ask(
        "What is the budget for Project Kestrel-417?"
    )
    assert (
        r["subtasks"][0]["hops"] == [] and r["subtasks"][0]["orchestration"]["order"] == "relevance"
    )


def test_positional_passes_report_agreement(index: DocIndex) -> None:
    r = engine(index).ask("What is the liability cap for Service Osprey-208?", passes="always")
    stab = r["subtasks"][0]["stability"]
    assert set(stab["signatures"]) == {"paco", "relevance", "reversed"} and stab["stable"]


# -- memory -----------------------------------------------------------------------------------------


def test_follow_up_uses_validated_memory(index: DocIndex, tmp_path: Path) -> None:
    mem = SessionMemory(tmp_path / "s.json")
    e = engine(index)
    first = e.ask("What is the notice period for Service Heron-553?", memory=mem)
    assert first["memory"]["written"]
    follow = e.ask("And what about its liability cap?", memory=mem)
    assert follow["memory"]["used"] and "Heron-553" in follow["rewritten"]
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["verified_facts"][0]["entities"] == ["Heron-553"]


def test_unverified_answers_are_not_written_to_memory(index: DocIndex) -> None:
    mem = SessionMemory()
    engine(index).ask("What is the notice period for Service Heron-552?", memory=mem)  # conflict
    assert mem.state["verified_facts"] == [] and mem.state["pending"]


def test_sessions_are_isolated_per_tenant(tmp_path: Path, index: DocIndex) -> None:
    store = Store(tmp_path)
    a = store.memory("tenantA", "doc1", "s1")
    engine(index).ask("What is the notice period for Service Heron-553?", memory=a)
    assert a.state["verified_facts"]
    assert store.memory("tenantB", "doc1", "s1").state["verified_facts"] == []
    with pytest.raises(ValueError, match="invalid"):
        store.memory("../etc", "doc1", "s1")
    assert store.get("../../x") is None


# -- LLM reasoner -------------------------------------------------------------------------------------


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw: Any) -> Any:
        self.prompts.append(kw["messages"][0]["content"])
        return SimpleNamespace(
            content=[SimpleNamespace(text=self.reply)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )


def test_llm_answers_are_parsed_and_verified(index: DocIndex) -> None:
    llm = LLMReasoner(FakeLLM("The cap is 12 million dollars [E1]."), "fake")
    r = Engine(index, llm=llm).ask("What is the liability cap for Service Osprey-208?")
    assert r["models"] == ["fake"] and r["verification"]["unsupported"] == []
    assert "<evidence>" in llm.client.prompts[0] and "[E1]" in llm.client.prompts[0]
    lying = LLMReasoner(FakeLLM("The cap is 99 million dollars [E1]."), "fake")
    bad = Engine(index, llm=lying).ask("What is the liability cap for Service Osprey-208?")
    assert bad["verification"]["unsupported"]  # 99 is not in the cited evidence
    none = LLMReasoner(FakeLLM("NOT FOUND"), "fake")
    assert Engine(index, llm=none).ask("What is the term?")["status"] == "not_found"


def test_verifier_separates_hallucinated_and_under_cited_claims(index: DocIndex) -> None:
    from longdoc.rm3 import Finding, verify

    items = {
        "E1": Evidence(
            "E1", next(i for i, s in enumerate(index.slices) if "Kestrel-417" in s.text), "", 1, "x"
        ),
        "E2": Evidence(
            "E2",
            next(i for i, s in enumerate(index.slices) if "VX-5312 is 57" in s.text),
            "",
            1,
            "x",
        ),
    }
    page = index.slices[items["E2"].idx].page

    def check(text: str, cited: list[str]) -> dict[str, Any]:
        return verify(
            [Finding(text, cited, False, "m")],
            items,
            index,
            "What is the budget for Project Kestrel-417?",
        )

    ok = check(f"Under code VX-5312 the budget is 57 million [E2] (page {page}).", ["E2"])
    assert ok["supported"] == 1 and not ok["unsupported"] and not ok["under_cited"]
    under = check("Project Kestrel-417 has a budget of 57 million [E1].", ["E1"])
    assert under["under_cited"] and not under["unsupported"]  # 57 is in E2, which was not cited
    made_up = check("The budget is 75 million [E2].", ["E2"])
    assert made_up["unsupported"]


def test_conflicts_missed_by_the_llm_are_added(index: DocIndex) -> None:
    llm = LLMReasoner(FakeLLM("The notice period is 30 days [E1]."), "fake")
    r = Engine(index, llm=llm).ask("What is the notice period for Service Heron-552?")
    assert "90 days" in r["answer"] and r["status"] == "conflict"
    # mentioning a value without citing its evidence does not count as reporting it
    dismissive = LLMReasoner(FakeLLM("It is 30 days [E1]. NOT FOUND for 90 days."), "fake")
    r = Engine(index, llm=dismissive).ask("What is the notice period for Service Heron-552?")
    assert "Note: the document also states" in r["answer"]


def test_items_out_of_context_cannot_be_cited(index: DocIndex) -> None:
    llm = LLMReasoner(FakeLLM("It is 12 million [E99]."), "fake")
    task = make_task("What is the liability cap for Service Osprey-208?", index)
    f = llm.reason(task, [Evidence("E1", 0, index.slices[0].text, 1.0, "x")], index)
    assert f.cited == []


# -- server -----------------------------------------------------------------------------------------


def test_http_api_end_to_end(tmp_path: Path) -> None:
    server = _Server(("127.0.0.1", 0), Store(tmp_path), "secret-token", None, 10_000_000)
    import threading

    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(
        method: str, path: str, body: bytes | None = None, token: str | None = "secret-token"
    ) -> tuple[int, Any]:
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw) if raw.startswith(b"{") or raw.startswith(
                    b"["
                ) else raw
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert call("GET", "/api/health", token=None)[0] == 200
        status, page = call("GET", "/", token=None)
        assert status == 200 and b"RM3-RAG" in page
        assert call("GET", "/api/docs", token=None)[0] == 401
        assert call("GET", "/api/docs", token="wrong")[0] == 401
        text = "\n\n".join(PAGES).encode()
        status, doc = call("POST", "/api/ingest?name=contract.txt", text)
        assert status == 201 and doc["slices"] > 4
        status, docs = call("GET", "/api/docs")
        assert [d["doc_id"] for d in docs] == [doc["doc_id"]]
        q = {
            "doc_id": doc["doc_id"],
            "question": "What is the liability cap for Service Osprey-208?",
            "session_id": "s1",
            "compare_baseline": True,
        }
        status, r = call("POST", "/api/ask", json.dumps(q).encode())
        assert status == 200 and "12 million" in r["answer"] and "baseline" in r
        assert (
            call("POST", "/api/ask", json.dumps({"doc_id": "nope", "question": "x"}).encode())[0]
            == 404
        )
        assert call("POST", "/api/ask", b"not json")[0] == 400
        status, job = call(
            "POST", "/api/bench", json.dumps({"doc_id": doc["doc_id"], "seeds": 1}).encode()
        )
        assert status == 202
        import time

        for _ in range(200):
            status, state = call("GET", f"/api/bench/{job['job_id']}")
            if state["status"] != "running":
                break
            time.sleep(0.1)
        assert state["status"] == "done" and "rm3" in state["report"]["systems"]
    finally:
        server.shutdown()
        server.server_close()


# -- benchmark -----------------------------------------------------------------------------------------


def test_suite_plants_every_case_kind() -> None:
    pages, cases = make_suite([(i + 1, p) for i, p in enumerate(PAGES * 5)], seed=1)
    kinds = {c.kind for c in cases}
    assert kinds == {
        "single",
        "multi_needle",
        "multi_hop",
        "contradiction",
        "unanswerable",
        "followup",
    }
    text = "\n".join(t for _, t in pages)
    for c in cases:
        for g in c.gold:
            assert g in text


def test_benchmark_runs_and_rm3_beats_baseline_on_hard_cases() -> None:
    doc = Document.from_pages(PAGES * 5)
    report = run_bench(doc, seeds=1, progress=lambda _m: None)
    rm3, trad = report["systems"]["rm3"], report["systems"]["traditional"]
    assert rm3["overall"]["accuracy"] >= trad["overall"]["accuracy"]
    assert rm3["by_kind"]["multi_hop"]["correct"] >= trad["by_kind"]["multi_hop"]["correct"]
    assert rm3["recursion_terminated"] is True
    assert {a["kpi"] for a in report["acceptance"]} >= {
        "Citation precision",
        "Recursive termination",
    }


def test_build_slices_handles_long_runs() -> None:
    slices = build_slices(Document.from_text("word " * 1000))
    assert all(len(s.text.split()) <= 140 for s in slices)


def test_ollama_reasoner_speaks_the_openai_compatible_api() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:
            seen.append(
                {
                    "path": self.path,
                    **json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                }
            )
            data = json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "The cap is 12 million dollars [E1].",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 9},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        from longdoc.rm3 import make_llm

        llm = make_llm(
            "ollama", model="qwen2.5:7b", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1"
        )
        assert llm is not None
        idx = DocIndex.build("o", "o", Document.from_text(PAGES[2]))
        r = Engine(idx, llm=llm).ask("What is the liability cap for Service Osprey-208?")
    finally:
        srv.shutdown()
    assert seen[0]["path"] == "/v1/chat/completions" and seen[0]["model"] == "qwen2.5:7b"
    assert seen[0]["max_tokens"] == 160 and seen[0]["temperature"] == 0.0
    assert "12 million" in r["answer"] and r["models"] == ["ollama:qwen2.5:7b"]


def test_thinking_blocks_are_removed_before_parsing(index: DocIndex) -> None:
    llm = LLMReasoner(
        FakeLLM(
            "<think>The cap might be 99? Let me check E1.</think>\nThe cap is 12 million dollars [E1]."
        ),
        "q",
    )
    r = Engine(index, llm=llm).ask("What is the liability cap for Service Osprey-208?")
    assert r["answer"].startswith("The cap is 12 million") and not r["verification"]["unsupported"]
    refusal = LLMReasoner(FakeLLM("<think>nothing about carbon</think> NOT FOUND"), "q")
    assert Engine(index, llm=refusal).ask("What is the term?")["status"] == "not_found"
    cut = LLMReasoner(FakeLLM("<think>still thinking when the token limit hit"), "q")
    assert Engine(index, llm=cut).ask("What is the term?")["status"] == "not_found"


def test_qwen3_thinking_models_get_the_no_think_switch() -> None:
    from longdoc.rm3 import make_llm

    thinking = make_llm(
        "ollama", model="qwen3:4b", base_url="http://127.0.0.1:9/v1", max_tokens=300
    )
    instruct = make_llm("ollama", model="qwen3:4b-instruct", base_url="http://127.0.0.1:9/v1")
    assert thinking is not None and instruct is not None
    assert thinking.suffix == " /no_think" and thinking.max_tokens == 300
    assert instruct.suffix == ""


class FailingLLM(FakeLLM):
    """Fails like an overloaded Ollama, on both the plain and the streaming call."""

    def __init__(self, reply: str) -> None:
        super().__init__(reply)
        self.beta = SimpleNamespace(
            messages=SimpleNamespace(create=self._create, stream=self._create)
        )

    def _create(self, **kw: Any) -> Any:
        from longdoc.http import ProviderServerError

        raise ProviderServerError(
            "The provider returned HTTP 503.",
            status=503,
            provider_message="server busy, please try again",
        )


def test_a_failing_comparison_does_not_lose_the_rm3_answer(index: DocIndex) -> None:
    from longdoc.rm3 import baseline_ask, make_baseline

    llm = LLMReasoner(FailingLLM(""), "q")
    b = baseline_ask(make_baseline(index, llm), "What is the liability cap for Service Osprey-208?")
    assert b["answer"].startswith("(traditional RAG failed:")
    assert "server busy" in b["error"] and "ollama ps" in b["error"]


def test_cli_explains_model_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from longdoc import rm3

    doc = tmp_path / "c.txt"
    doc.write_text(PAGES[2])
    monkeypatch.setattr(rm3, "make_llm", lambda *a, **k: LLMReasoner(FailingLLM(""), "q"))
    code = rm3.main(
        [
            "--store",
            str(tmp_path / "s"),
            "--llm",
            "ollama",
            "ask",
            str(doc),
            "What is the liability cap for Service Osprey-208?",
        ]
    )
    err = capsys.readouterr().err
    assert code == 2 and "HTTP 503" in err and "server busy" in err and "Traceback" not in err


def test_string_error_bodies_keep_their_message() -> None:
    from longdoc.http import classify_error

    e = classify_error(503, {"error": "server busy, please try again"}, {})
    assert e.provider_message == "server busy, please try again"


def test_question_verbs_are_not_mandatory_evidence(index: DocIndex) -> None:
    task = make_task("Which clauses discuss the liability cap?", index)
    assert "discuss" not in task.mandatory and not any(
        m.startswith("discus") for m in task.mandatory
    )


def test_cli_shows_which_claims_failed_verification(
    index: DocIndex,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from longdoc import rm3

    doc = tmp_path / "c.txt"
    doc.write_text(PAGES[2])
    monkeypatch.setattr(
        rm3, "make_llm", lambda *a, **k: LLMReasoner(FakeLLM("The cap is 99 million [E1]."), "q")
    )
    rm3.main(
        [
            "--store",
            str(tmp_path / "s"),
            "--llm",
            "ollama",
            "ask",
            str(doc),
            "What is the liability cap for Service Osprey-208?",
        ]
    )
    assert "! not supported by the cited evidence: The cap is 99 million" in capsys.readouterr().out
