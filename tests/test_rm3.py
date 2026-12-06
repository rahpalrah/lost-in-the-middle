"""RM3-RAG++: every mechanism on small documents, the HTTP server, and the benchmark harness."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from longdoc import Document
from longdoc.rm3 import (
    FLAT_PROFILE,
    NOT_FOUND,
    U_PROFILE,
    DocIndex,
    EidCounter,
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
    # without bridging no hop is recorded; the answer may still come from two-passage pairing
    assert not without["subtasks"][0]["hops"]
    assert "21 million" not in without["answer"]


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
    items, meta = orchestrate(
        index, task, cands, Options(budget_tokens=400), U_PROFILE, EidCounter()
    )
    assert meta["used_tokens"] <= 400 * 1.25
    if len(items) >= 3:
        by_r = sorted(items, key=lambda e: -e.R)
        assert {items[0].eid, items[-1].eid} == {by_r[0].eid, by_r[1].eid}
        assert meta["utility_paco"] >= meta["utility_relevance"]
    flat, _ = orchestrate(index, task, cands, Options(), FLAT_PROFILE, EidCounter())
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
    flagged = Engine(index, llm=lying, options=Options(strict=False)).ask(
        "What is the liability cap for Service Osprey-208?"
    )
    assert flagged["verification"]["unsupported"]  # 99 is not in the cited evidence
    strict = Engine(index, llm=lying).ask("What is the liability cap for Service Osprey-208?")
    assert strict["status"] == "not_found" and "99" not in strict["answer"]  # removed, not shown
    assert strict["verification"]["repairs"][0]["action"] == "removed"
    none = LLMReasoner(FakeLLM("NOT FOUND"), "fake")
    assert Engine(index, llm=none).ask("What is the term?")["status"] == "not_found"


def test_short_documents_are_given_to_the_llm_whole(index: DocIndex) -> None:
    q = "What is the liability cap for Service Osprey-208?"
    whole = LLMReasoner(FakeLLM("NOT FOUND"), "fake")
    Engine(index, llm=whole, options=Options(full_context_chars=10**6)).ask(q)
    prompt = whole.client.prompts[0]
    assert all(s.text[:40] in prompt for s in index.slices)  # every slice, none lost
    heads = [s.text[:40] for s in index.slices]
    first = [prompt.index(h) for h in heads if heads.count(h) == 1 and prompt.count(h) == 1]
    assert first == sorted(first)  # in document order
    retrieved = LLMReasoner(FakeLLM("NOT FOUND"), "fake")
    Engine(index, llm=retrieved, options=Options(full_context_chars=0)).ask(q)
    assert len(retrieved.client.prompts[0]) < len(prompt)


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
    assert "removed (not in any evidence): The cap is 99 million" in capsys.readouterr().out


# -- collections, list mode, large-document loading ---------------------------------------------

JUDGMENTS = {
    "2025/a_v_state.txt": "Anticipatory Bail\n\nThe court granted anticipatory bail under Section 438.\n\n"
    + FILLER * 3,
    "2025/b_v_union.txt": "Tax Appeal\n\nThe appeal concerns income tax assessment.\n\n"
    + FILLER * 3,
    "2025/c_v_state.txt": "Bail\n\nAnticipatory bail was refused because custody was needed.\n\n"
    + "Later, anticipatory bail conditions were discussed again.\n\n"
    + FILLER,
    "2024/old.txt": "Old Matter\n\nAnticipatory bail is mentioned here too.\n\n" + FILLER,
}


def make_zip(path: Path) -> Path:
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        for name, text in JUDGMENTS.items():
            z.writestr(f"judgments/{name}", text)
        z.writestr("judgments/2025/notes.bin", b"\x00\x01")  # not a document: ignored
    return path


def test_collections_from_folder_and_zip_cite_their_files(tmp_path: Path) -> None:
    folder = tmp_path / "judgments"
    for name, text in JUDGMENTS.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    store = Store(tmp_path / "store")
    idx = store.ingest_file(folder)
    assert idx.meta["files"] == 4 and idx.sources()[0] == "2024/old.txt"
    zipped = store.ingest_file(make_zip(tmp_path / "j.zip") / "judgments" / "2025")
    assert zipped.meta["files"] == 3 and all(
        s.source.startswith(("a_", "b_", "c_")) for s in zipped.slices
    )
    r = Engine(zipped).ask("Why was anticipatory bail refused?")
    assert r["citations"] and r["citations"][0]["source"] == "c_v_state.txt"
    assert "custody" in r["answer"]
    # the store lists documents from small .meta files
    assert {d["doc_id"] for d in store.list()} == {idx.doc_id, zipped.doc_id}
    assert (tmp_path / "store" / "docs" / f"{zipped.doc_id}.meta").exists()


def test_list_mode_is_complete_and_grouped_by_file(tmp_path: Path) -> None:
    from longdoc.rm3 import list_matches

    idx = Store(tmp_path).ingest_file(make_zip(tmp_path / "j.zip"))
    res = list_matches(idx, "anticipatory bail")
    assert res["grouped_by"] == "file"
    assert {g["group"] for g in res["groups"]} == {
        "judgments/2025/c_v_state.txt",
        "judgments/2024/old.txt",
        "judgments/2025/a_v_state.txt",
    }
    assert res["files_matched"] == 3 and all(
        g["snippets"] for g in res["groups"]
    )  # .txt files have no page numbers
    assert "anticipatory bail" in res["groups"][0]["snippets"][0]["text"].lower()
    phrase = list_matches(idx, '"income tax"')
    assert [g["group"] for g in phrase["groups"]] == ["judgments/2025/b_v_union.txt"]
    assert list_matches(idx, "tax custody")["groups"] == []  # all words must occur together
    assert len(list_matches(idx, "tax custody", require_all=False)["groups"]) == 2
    assert list_matches(idx, "what is")["groups"] == []  # only question words


def test_zip_upload_becomes_a_collection(tmp_path: Path) -> None:
    store = Store(tmp_path)
    idx = store.ingest_bytes(make_zip(tmp_path / "up.zip").read_bytes(), "up.zip")
    assert idx.meta["files"] == 4 and idx.name == "up"


def test_index_reload_uses_cached_tokens_and_keeps_sources(tmp_path: Path) -> None:
    store = Store(tmp_path)
    idx = store.ingest_file(make_zip(tmp_path / "j.zip"))
    data = json.loads((tmp_path / "docs" / f"{idx.doc_id}.json").read_text())
    assert len(data["tokens"]) == len(data["slices"])
    again = DocIndex.from_json(data)
    assert again.tokens == idx.tokens and again.page_sources == idx.page_sources
    assert [s.source for s in again.slices] == [s.source for s in idx.slices]


def test_old_store_files_still_load(index: DocIndex) -> None:
    data = index.to_json()
    data.pop("tokens")
    data["version"] = 1
    old = DocIndex.from_json(data)
    assert old.tokens == index.tokens


def test_unreadable_files_are_reported_not_fatal(tmp_path: Path) -> None:
    folder = tmp_path / "docs_in"
    folder.mkdir()
    (folder / "good.txt").write_text(PAGES[2])
    (folder / "bad.pdf").write_bytes(b"not a pdf")
    idx = Store(tmp_path / "s").ingest_file(folder)
    assert idx.meta["files"] == 1 and idx.meta["skipped_files"][0]["file"] == "bad.pdf"


def test_heading_only_evidence_is_dropped(index: DocIndex) -> None:
    doc = Document.from_text(
        "# Liability Cap\n\nThe parties shall cooperate in good faith at all times.\n\n"
        "# Fees\n\nThe liability cap is two times the annual fees."
    )
    r = Engine(DocIndex.build("h", "h", doc)).ask("What is the liability cap?")
    texts = [e["text"] for e in r["subtasks"][0]["evidence"]]
    assert all("cooperate in good faith" not in t for t in texts)
    assert "two times" in r["answer"]


def test_cli_list_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from longdoc import rm3

    code = rm3.main(
        [
            "--store",
            str(tmp_path / "s"),
            "list",
            str(make_zip(tmp_path / "j.zip")),
            "anticipatory bail",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "in 3 file(s)" in out and "2025/c_v_state.txt" in out


# -- meaning-based retrieval -------------------------------------------------------------------


class BagEmbedder:
    """A deterministic stand-in: one dimension per known word, synonyms share a dimension."""

    name = "bag-test"
    query_prefix = ""
    SYN: ClassVar[dict[str, str]] = {
        "warn": "notice",
        "warning": "notice",
        "tell": "notice",
        "advance": "notice",
        "money": "fee",
        "pay": "fee",
        "price": "fee",
    }
    VOCAB: ClassVar[list[str]] = ["notice", "fee", "liability", "term", "data", "budget", "court"]

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        out = []
        for t in texts:
            words = [self.SYN.get(w, w) for w in re.findall(r"[a-z]+", t.lower())]
            out.append([float(sum(w.startswith(v) for w in words)) + 0.01 for v in self.VOCAB])
        return out


def test_vectors_persist_and_resume(tmp_path: Path, index: DocIndex) -> None:
    from longdoc.rm3 import Vectors

    emb = BagEmbedder()
    v1 = Vectors.load_or_build(tmp_path, index, emb, batch=3)
    assert len(v1) == len(index.slices) and v1.dim == len(BagEmbedder.VOCAB)
    calls = emb.calls
    v2 = Vectors.load_or_build(tmp_path, index, emb)  # cached: no new embedding calls
    assert emb.calls == calls and list(v2.data) == list(v1.data)
    vec_path, _head = Vectors.paths(tmp_path, index.doc_id, emb.name)
    raw = vec_path.read_bytes()
    vec_path.write_bytes(
        raw[: len(raw) // 2 + 3]
    )  # a torn write: resume from the last whole vector
    v3 = Vectors.load_or_build(tmp_path, index, emb)
    assert len(v3) == len(index.slices) and list(v3.data) == list(v1.data)


def test_semantic_matches_are_added_never_swapped(index: DocIndex, tmp_path: Path) -> None:
    from longdoc.rm3 import Vectors

    emb = BagEmbedder()
    vectors = Vectors.load_or_build(tmp_path, index, emb)
    q = "How much warning must be given before ending things with Service Heron-553?"
    plain = Engine(index).ask(q)
    hybrid = Engine(index, vectors=vectors, embedder=emb).ask(q)
    plain_ids = {e["slice_id"] for e in plain["subtasks"][0]["evidence"] if e["via"] == "retrieval"}
    hybrid_ids = {e["slice_id"] for e in hybrid["subtasks"][0]["evidence"]}
    assert plain_ids <= hybrid_ids  # nothing keyword retrieval found is lost
    assert "embed_query" in hybrid["timings_ms"]
    # vectors for another document's slices are refused
    assert (
        Engine(
            DocIndex.build("o", "o", Document.from_text(PAGES[0])), vectors=vectors, embedder=emb
        ).vectors
        is None
    )


def test_ollama_embedder_uses_the_embed_endpoint() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from longdoc.rm3 import OllamaEmbedder, make_embedder

    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, **body})
            data = json.dumps({"embeddings": [[1.0, 0.0, 0.0] for _ in body["input"]]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        emb = OllamaEmbedder("bge-m3", url=f"http://127.0.0.1:{srv.server_address[1]}/v1")
        assert emb(["a", "b"]) == [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    finally:
        srv.shutdown()
    assert (
        seen[0]["path"] == "/api/embed"
        and seen[0]["model"] == "bge-m3"
        and seen[0]["input"] == ["a", "b"]
    )
    assert make_embedder("none") is None and isinstance(
        make_embedder("ollama:bge-m3"), OllamaEmbedder
    )
    with pytest.raises(SystemExit):
        make_embedder("weird")


# -- definitions graph, governed knowledge, parallel subtasks, synthesis -------------------------

DEFINED = (
    "# 1. Definitions\n\n"
    '"Service Credit" means ten percent (10%) of the monthly fee for the affected month.\n\n'
    + FILLER * 2
    + "\n\n# 7. Availability\n\nIf availability falls below 99.9%, Customer receives a Service Credit.\n\n"
    + FILLER * 2
)


def test_defined_terms_bring_their_definition() -> None:
    idx = DocIndex.build("d", "d", Document.from_text(DEFINED))
    assert "service credit" in idx.definitions
    r = Engine(idx).ask("What does the customer receive if availability falls below 99.9%?")
    evidence = r["subtasks"][0]["evidence"]
    definition = [e for e in evidence if "means ten percent" in e["text"]]
    assert definition and definition[0]["via"] == "reference"  # added by the graph, not retrieval


def test_knowledge_is_reused_only_while_its_evidence_is_unchanged(
    tmp_path: Path, index: DocIndex
) -> None:
    store = Store(tmp_path)
    kb = store.knowledge("tenantA", index.doc_id)
    q = "What is the liability cap for Service Osprey-208?"
    first = Engine(index).ask(q, knowledge=kb)
    assert first["memory"]["knowledge_saved"] and "knowledge_hit" not in first["memory"]
    again = Engine(index).ask(q, knowledge=store.knowledge("tenantA", index.doc_id))
    assert again["memory"]["knowledge_hit"] and again["answer"] == first["answer"]
    assert again["models"][0].startswith("knowledge:")
    # an answer saved by an older engine is recomputed, not replayed
    kb2 = store.knowledge("tenantA", index.doc_id)
    for f in kb2.facts:
        f["engine"] = "0.0"
    assert kb2.lookup(q, index) is None
    # another tenant does not see it
    other = Engine(index).ask(q, knowledge=store.knowledge("tenantB", index.doc_id))
    assert "knowledge_hit" not in other["memory"]
    # if the cited text changes, the stored answer is not served
    changed = DocIndex.from_json(index.to_json())
    sid = first["citations"][0]["slice_id"]
    for sl in changed.slices:
        if sl.id == sid:
            sl.text = sl.text.replace("12 million", "15 million")
    fresh = Engine(changed).ask(q, knowledge=store.knowledge("tenantA", index.doc_id))
    assert "knowledge_hit" not in fresh["memory"] and "15 million" in fresh["answer"]


def test_unvalidated_answers_are_not_kept_and_facts_can_be_forgotten(
    tmp_path: Path, index: DocIndex
) -> None:
    kb = Store(tmp_path).knowledge("t", index.doc_id)
    conflict = Engine(index).ask("What is the notice period for Service Heron-552?", knowledge=kb)
    assert conflict["status"] == "conflict" and not conflict["memory"]["knowledge_saved"]
    Engine(index).ask("What is the liability cap for Service Osprey-208?", knowledge=kb)
    assert len(kb.facts) == 1
    assert kb.forget(kb.facts[0]["id"]) == 1 and kb.facts == []
    with pytest.raises(ValueError, match="invalid"):
        Store(tmp_path).knowledge("../x", index.doc_id)


class SlowLLM(FakeLLM):
    """Answers after a delay and records how many calls overlap."""

    def __init__(self) -> None:
        super().__init__("")
        import threading

        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def _create(self, **kw: Any) -> Any:
        import time as _time

        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        _time.sleep(0.2)
        with self.lock:
            self.active -= 1
        content = kw["messages"][0]["content"]
        eid = re.search(r"\[(E\d+)\]", content)
        return SimpleNamespace(
            content=[SimpleNamespace(text=f"Found it [{eid.group(1) if eid else 'E1'}].")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=3),
        )


def test_subtasks_run_in_parallel_with_unique_evidence_ids(index: DocIndex) -> None:
    fake = SlowLLM()
    engine = Engine(
        index, llm=LLMReasoner(fake, "slow"), options=Options(passes="off", coverage_loop=False)
    )
    r = engine.ask(
        "What is the liability cap for Service Osprey-208 and the notice period for Service Heron-553?"
    )
    assert len(r["subtasks"]) == 2 and fake.peak == 2 and r["timings_ms"]["parallel_subtasks"] == 2
    eids = [e["eid"] for s in r["subtasks"] for e in s["evidence"]]
    assert len(eids) == len(set(eids))
    serial = SlowLLM()
    Engine(index, llm=LLMReasoner(serial, "slow"), options=Options(parallel=1, passes="off")).ask(
        "What is the liability cap for Service Osprey-208 and the notice period for Service Heron-553?"
    )
    assert serial.peak == 1


def test_synthesis_is_kept_only_when_it_verifies(index: DocIndex) -> None:
    q = "What is the liability cap for Service Osprey-208 and the notice period for Service Heron-553?"

    class Merger(FakeLLM):
        def __init__(self, merged: str) -> None:
            super().__init__("")
            self.merged = merged

        def _create(self, **kw: Any) -> Any:
            content = kw["messages"][0]["content"]
            if "<claim>" in content:  # the judge (on with synthesis) accepts the parts
                text = "YES"
            elif "<findings>" in content:
                text = self.merged
            else:
                m = re.search(r"\[(E\d+)\][^\n]*?(\d+ (?:million dollars|days))", content)
                text = f"It is {m.group(2)} [{m.group(1)}]." if m else "NOT FOUND"
            return SimpleNamespace(
                content=[SimpleNamespace(text=text)],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    good = Engine(
        index,
        llm=LLMReasoner(
            Merger("The cap is 12 million dollars [E1] and notice is 45 days [E7]."), "m"
        ),
        options=Options(synthesize=True, passes="off"),
    )
    r = good.ask(q)
    ok_ids = {c["eid"] for c in r["citations"]}
    if r["synthesis"]["used"]:
        assert r["answer"].startswith("The cap is 12 million") and ok_ids
    bad = Engine(
        index,
        llm=LLMReasoner(Merger("The cap is 99 million dollars [E1]."), "m"),
        options=Options(synthesize=True, passes="off"),
    ).ask(q)
    assert bad["synthesis"]["used"] is False and "99 million" not in bad["answer"]


def test_cli_memory_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from longdoc import rm3

    doc = tmp_path / "c.txt"
    doc.write_text(PAGES[2])
    store = str(tmp_path / "s")
    rm3.main(
        ["--store", store, "ask", str(doc), "What is the liability cap for Service Osprey-208?"]
    )
    rm3.main(["--store", store, "memory", str(doc)])
    out = capsys.readouterr().out
    assert "Q: What is the liability cap for Service Osprey-208?" in out
    rm3.main(["--store", store, "memory", str(doc), "--forget-all"])
    assert "forgot 1 fact(s)" in capsys.readouterr().out


# -- server access: several tokens, self-service keys, rate limits --------------------------------


def _serve(tmp_path: Path, **kw: Any) -> tuple[Any, str]:
    import threading

    server = _Server(
        ("127.0.0.1", 0), Store(tmp_path / "store"), kw.pop("token", None), None, 10_000_000, **kw
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _post(base: str, path: str, body: bytes, key: str | None) -> tuple[int, Any]:
    headers = {"content-type": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + path, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_each_token_is_its_own_tenant(tmp_path: Path) -> None:
    server, base = _serve(tmp_path, token=["key-a", "key-b"])
    try:
        status, doc = _post(base, "/api/ingest?name=c.txt", "\n\n".join(PAGES).encode(), "key-a")
        assert status == 201
        q = json.dumps(
            {
                "doc_id": doc["doc_id"],
                "question": "What is the liability cap for Service Osprey-208?",
            }
        ).encode()
        assert _post(base, "/api/ask", q, "key-a")[1]["memory"]["knowledge_saved"]
        assert _post(base, "/api/ask", q, "key-a")[1]["memory"].get("knowledge_hit")
        assert not _post(base, "/api/ask", q, "key-b")[1]["memory"].get("knowledge_hit")  # isolated
        assert _post(base, "/api/ask", q, "nope")[0] == 401
        assert _post(base, "/api/ask", q, None)[0] == 401
    finally:
        server.shutdown()
        server.server_close()


def test_self_service_keys_from_the_accounts_file(tmp_path: Path) -> None:
    import os
    import time as _time

    from longdoc.accounts import AccountStore

    accounts_path = tmp_path / "accounts.json"
    store = AccountStore(accounts_path)
    _new, token = store.begin("ada@acme.io")
    assert token is not None
    _email, user_key = store.verify(token)
    server, base = _serve(tmp_path, token="admin-key", accounts_file=str(accounts_path))
    try:
        status, doc = _post(base, "/api/ingest?name=c.txt", "\n\n".join(PAGES).encode(), user_key)
        assert status == 201
        q = json.dumps({"doc_id": doc["doc_id"], "question": "What is the term?"}).encode()
        assert _post(base, "/api/ask", q, user_key)[0] == 200
        store.revoke("ada@acme.io")  # written by the other app; the server notices the change
        os.utime(accounts_path, (_time.time() + 5, _time.time() + 5))
        assert _post(base, "/api/ask", q, user_key)[0] == 401
        assert _post(base, "/api/ask", q, "admin-key")[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_requests_are_rate_limited_per_tenant(tmp_path: Path) -> None:
    server, base = _serve(tmp_path, token="k", rate_limit_per_min=3)
    try:
        body = json.dumps({"doc_id": "none", "question": "x"}).encode()
        codes = [_post(base, "/api/ask", body, "k")[0] for _ in range(5)]
        assert codes[:3] == [404, 404, 404] and codes[3:] == [429, 429]
    finally:
        server.shutdown()
        server.server_close()


def test_strict_mode_recites_under_cited_claims(index: DocIndex) -> None:
    llm = LLMReasoner(FakeLLM("The cap is 12 million dollars [E2]."), "m")
    r = Engine(index, llm=llm).ask("What is the liability cap for Service Osprey-208?")
    reps = r["verification"]["repairs"]
    if reps:  # E2 lacked the number: the claim is re-cited to the evidence that has it
        assert reps[0]["action"] == "re-cited" and f"[{reps[0]['to']}]" in r["answer"]
    assert not r["verification"]["unsupported"] and not r["verification"]["under_cited"]


def test_a_part_lost_by_splitting_is_retried_with_the_whole_question() -> None:
    doc = Document.from_text(
        "# 2. Term\n\nThe term of this Agreement begins on March 1, 2026 and runs for thirty-six (36) months.\n\n"
        + FILLER
    )
    r = Engine(DocIndex.build("s", "s", doc)).ask(
        "When does the agreement start and how long is the term?"
    )
    assert "March 1, 2026" in r["answer"] and r["status"] == "answered"


@pytest.mark.skipif(
    not __import__("longdoc.rm3", fromlist=["ocr_available"]).ocr_available(),
    reason="needs pdftoppm and tesseract",
)
def test_scanned_pdfs_are_read_with_ocr(tmp_path: Path) -> None:
    fpdf = pytest.importorskip("fpdf")
    import subprocess

    text_pdf = fpdf.FPDF()
    text_pdf.add_page()
    text_pdf.set_font("Helvetica", size=16)
    text_pdf.multi_cell(0, 10, "The notice period for Service Heron-552 is 30 days.")
    text_pdf.output(str(tmp_path / "t.pdf"))
    subprocess.run(
        [
            "pdftoppm",
            "-r",
            "150",
            "-png",
            "-singlefile",
            str(tmp_path / "t.pdf"),
            str(tmp_path / "img"),
        ],
        check=True,
    )
    scan = fpdf.FPDF()
    scan.add_page()
    scan.image(str(tmp_path / "img.png"), x=0, y=0, w=210)  # an image only: no text layer
    scan.output(str(tmp_path / "scan.pdf"))
    with pytest.raises(ValueError, match="extractable text"):
        Store(tmp_path / "a").ingest_file(tmp_path / "scan.pdf")
    idx = Store(tmp_path / "b", ocr=True).ingest_file(tmp_path / "scan.pdf")
    assert idx.meta["ocr_pages"] == 1 and idx.name == "scan.pdf"
    assert (
        "30 days" in Engine(idx).ask("What is the notice period for Service Heron-552?")["answer"]
    )


def test_entity_graph_links_entities_stated_together(
    index: DocIndex, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rels = index.neighbors("Kestrel-417")
    assert any(
        r["entity"] == "VX-5312" and "managed under the internal code" in r["relation"]
        for r in rels
    )
    assert index.graph()["nodes"]["vx-5312"]["facts"]  # "...VX-5312 is 57 million dollars"
    assert index.neighbors("no such thing") == []
    from longdoc import rm3

    doc = tmp_path / "c.txt"
    doc.write_text("\n\n".join(PAGES))
    assert rm3.main(["--store", str(tmp_path / "s"), "graph", str(doc), "Kestrel-417"]) == 0
    assert "--is managed under the internal code--> VX-5312" in capsys.readouterr().out


def test_echoed_prompt_is_cut_from_llm_answers(index: DocIndex) -> None:
    llm = LLMReasoner(
        FakeLLM("The cap is 12 million dollars [E1]. <evidence> [E2] (p. 1) other text 99 [E2]"),
        "m",
    )
    r = Engine(index, llm=llm).ask("What is the liability cap for Service Osprey-208?")
    assert "<evidence>" not in r["answer"] and "99" not in r["answer"]


def test_claims_naming_an_id_need_evidence_with_that_id(index: DocIndex) -> None:
    from longdoc.rm3 import Finding, verify

    heron = next(i for i, s in enumerate(index.slices) if "Heron-553 is 45" in s.text)
    other = next(
        i for i, s in enumerate(index.slices) if "Heron-553" not in s.text and "45" not in s.text
    )
    items = {"E1": Evidence("E1", heron, "", 1, "x"), "E2": Evidence("E2", other, "", 1, "x")}
    good = verify([Finding("Heron-553 has 45 days [E1].", ["E1"], False, "m")], items, index)
    assert good["supported"] == 1
    wrong = verify([Finding("Heron-553 has 45 days [E2].", ["E2"], False, "m")], items, index)
    assert wrong["supported"] == 0  # E2 does not mention Heron-553


def test_strict_repair_cites_two_passages_for_a_two_hop_claim(index: DocIndex) -> None:
    llm = LLMReasoner(
        FakeLLM(
            "Project Kestrel-417, under code VX-5312, has a budget of 57 million dollars [E2]."
        ),
        "m",
    )
    r = Engine(index, llm=llm).ask("What is the approved budget for Project Kestrel-417?")
    assert "57 million" in r["answer"] and r["status"] == "answered"
    assert len(r["citations"]) >= 2 and not r["verification"]["unsupported"]


def test_judge_removes_claims_the_model_says_its_evidence_does_not_state(index: DocIndex) -> None:
    class Judging(FakeLLM):
        def _create(self, **kw: Any) -> Any:
            content = kw["messages"][0]["content"]
            if "<claim>" in content:  # the judge: a claim about the wrong subject is denied
                text = "NO" if "notice" in content.split("<claim>")[1] else "YES"
            else:
                text = "The liability cap is 12 million dollars [E1]."
            return SimpleNamespace(
                content=[SimpleNamespace(text=text)],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    ok = Engine(index, llm=LLMReasoner(Judging(""), "m"), options=Options(judge=True)).ask(
        "What is the liability cap for Service Osprey-208?"
    )
    assert "12 million" in ok["answer"]

    class Mislabel(Judging):
        def _create(self, **kw: Any) -> Any:
            content = kw["messages"][0]["content"]
            if "<claim>" in content:
                return super()._create(**kw)
            return SimpleNamespace(
                content=[SimpleNamespace(text="The notice period is 12 million dollars [E1].")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    bad = Engine(index, llm=LLMReasoner(Mislabel(""), "m"), options=Options(judge=True)).ask(
        "What is the liability cap for Service Osprey-208?"
    )
    assert bad["status"] == "not_found"
    assert any(r["action"] == "removed (judge)" for r in bad["verification"]["repairs"])


def test_draft_questions_need_checking() -> None:
    from longdoc.rm3 import draft_questions

    idx = DocIndex.build("d", "d", Document.from_pages(PAGES))
    drafts = draft_questions(idx, None, 4)
    assert drafts and all(
        d["status"] == "unchecked" and d["expect"][0] in d["passage"] for d in drafts
    )


def test_all_values_and_reference_chains_are_enumerated() -> None:
    text = "\n\n".join(
        ["Filler about lakes and rivers in a valley."] * 30
        + ["One of the special magic numbers for amber-falcon-123 is: 4455667."]
        + ["Filler about mountains."] * 30
        + ["One of the special magic numbers for amber-falcon-123 is: 9988776."]
        + [
            "VAR_A1 = 5550001.",
            "Filler text here.",
            "VAR_B2 = VAR_A1.",
            "VAR_C3 = VAR_B2.",
            "VAR_Z9 = 1234567.",
        ]
    )
    idx = DocIndex.build("r", "r", Document.from_text(text))
    a = Engine(idx).ask("What are all the special magic numbers for amber-falcon-123?")["answer"]
    assert "4455667" in a and "9988776" in a
    v = Engine(idx).ask(
        "Which variables are assigned the value 5550001, directly or through other variables?"
    )["answer"]
    assert all(x in v for x in ("VAR_A1", "VAR_B2", "VAR_C3")) and "VAR_Z9" not in v


def test_list_of_items_is_split_into_subtasks() -> None:
    from longdoc.rm3 import decompose

    parts = decompose(
        "What are the special magic numbers for red-fox-1, blue-owl-2, green-elk-3 and gray-cat-4?"
    )
    assert len(parts) == 4 and parts[0].endswith("red-fox-1?")


_J1 = """REPORTABLE
IN THE SUPREME COURT OF INDIA
CIVIL APPELLATE JURISDICTION
CIVIL APPEAL NO. 1234 OF 2025
STATE OF KERALA & ORS.                    ...APPELLANT(S)
VERSUS
RAMESH KUMAR                              ...RESPONDENT(S)
J U D G M E N T
1. The writ petitions were filed nine years after the cause of action arose."""
_J2 = """IN THE SUPREME COURT OF INDIA
CRIMINAL APPEAL NOS. 45-46 OF 2025
(Arising out of SLP (Crl.) No. 900 of 2024)
SURESH YADAV                              ...APPELLANT
VERSUS
THE STATE OF UTTAR PRADESH               ...RESPONDENT
O R D E R
1. The appeal is dismissed as barred by limitation."""
_J1_P2 = "2. The writ petitions are therefore dismissed on the ground of delay and laches."


def test_case_titles_are_read_from_judgment_first_pages() -> None:
    from longdoc.rm3 import case_title

    assert (
        case_title(_J1) == "STATE OF KERALA & Ors. v. RAMESH KUMAR (Civil Appeal No. 1234 of 2025)"
    )
    assert case_title(_J2) == (
        "SURESH YADAV v. THE STATE OF UTTAR PRADESH (Criminal Appeal No. 45-46 of 2025)"
    )
    assert case_title("Section 3. The supplier versus the buyer.") is None


def test_merged_judgments_cite_and_prompt_the_case_name() -> None:
    idx = DocIndex.build("j", "merged.pdf", Document.from_pages([_J1, _J1_P2, _J2]))
    later = next(i for i, s in enumerate(idx.slices) if "delay and laches" in s.text)
    assert idx.case_of(later).startswith("STATE OF KERALA")  # page 2 inherits page 1's case
    llm = LLMReasoner(FakeLLM("They were dismissed for delay and laches [E1]."), "fake")
    r = Engine(idx, llm=llm, options=Options(full_context_chars=0)).ask(
        "Why were the writ petitions dismissed for laches, and in which case?"
    )
    assert len(r["subtasks"]) == 1  # "laches, and in which case" is not a list of two items
    assert "RAMESH KUMAR" in llm.client.prompts[0]
    assert any(c["case"].startswith("STATE OF KERALA") for c in r["citations"])


def test_table_of_contents_lines_rank_below_the_text() -> None:
    from longdoc.rm3 import make_task, retrieve

    doc = Document.from_pages(
        ["11. Conclusion on limitation ............................ 37", _J1_P2 + " limitation"]
    )
    idx = DocIndex.build("t", "t", doc)
    top = retrieve(idx, make_task("conclusion on limitation", idx), 5)[0]
    assert "dismissed" in idx.slices[top.idx].text


def test_trailing_instructions_stay_with_their_question() -> None:
    from longdoc.rm3 import decompose

    assert decompose("Will Google help me? Answer Yes or No first.") == [
        "Will Google help me? Answer Yes or No first."
    ]
    assert decompose("What is the term and what is the fee? Answer briefly.") == [
        "What is the term? Answer briefly.",
        "what is the fee? Answer briefly.",
    ]


_J3 = """IN THE SUPREME COURT OF INDIA
CIVIL APPEAL NO. 6667 OF 2023
THE MUNICIPAL CORPORATION
OF GREATER MUMBAI & ORS        ...APPELLANT(S)
VERSUS
CENTURY TEXTILES AND INDUSTRIES LIMITED & ORS.  ...RESPONDENT(S)
J U D G M E N T
A. Delay and Laches in filing the Writ Petition
The writ petition was filed after 61 years and is dismissed for delay and laches."""


def test_two_line_party_names_keep_their_order_and_the_case_number_verifies() -> None:
    from longdoc.rm3 import case_title

    assert case_title(_J3) == (
        "THE MUNICIPAL CORPORATION OF GREATER MUMBAI & Ors. v. "
        "CENTURY TEXTILES AND INDUSTRIES LIMITED & Ors. (Civil Appeal No. 6667 of 2023)"
    )
    idx = DocIndex.build("j3", "m.pdf", Document.from_pages([_J1, _J3]))
    llm = LLMReasoner(
        FakeLLM("It was filed after 61 years, in Civil Appeal No. 6667 of 2023 [E1]."), "fake"
    )
    r = Engine(idx, llm=llm, options=Options(full_context_chars=0)).ask(
        "Why was the writ petition dismissed for laches, and in which case?"
    )
    assert "6667" in r["answer"] and r["verification"]["unsupported"] == []


def test_small_model_citation_styles_are_repaired() -> None:
    from longdoc.rm3 import normalize_citations as n

    assert n("Yes, it requires consent. [E1]") == "Yes, it requires consent [E1]."
    assert n("Yes, you need permission. (E2)") == "Yes, you need permission [E2]."
    assert n("No (E4 and E5).") == "No [E4][E5]."
    assert n("Pay in 30 days [E2]. Then stop.") == "Pay in 30 days [E2]. Then stop."
    llm = LLMReasoner(FakeLLM("Yes, the cap is 12 million dollars. (E1)"), "fake")
    idx = DocIndex.build("c", "c", Document.from_text("The liability cap is 12 million dollars."))
    r = Engine(idx, llm=llm).ask("Is there a liability cap?")
    assert r["status"] == "answered" and r["answer"].startswith("Yes")


def test_the_yes_no_verdict_survives_strict_repair() -> None:
    idx = DocIndex.build(
        "c", "c", Document.from_text("Facebook does not charge you. Advertisers pay to show ads.")
    )
    llm = LLMReasoner(
        FakeLLM("No, Facebook does not charge users. Instead, advertisers pay for ads [E1]."), "f"
    )
    r = Engine(idx, llm=llm).ask("Does Facebook charge users? Answer Yes or No first.")
    assert r["answer"].startswith("No, Facebook does not charge users.")


def test_question_words_are_not_read_as_names_and_answer_kinds_are_not_missing() -> None:
    from longdoc.rm3 import entities_in

    assert entities_in("Can Section 100 of the Act be defeated?") == []
    doc = Document.from_pages(
        [
            "Bhudev Mallick Alias Bhudeb Mallick vs Ranajit Ghoshal on 17 January, 2025. "
            "The appeal concerned a tenancy. "
            "This clear result of the law, as contained in Section 100 of the Act, cannot be "
            "defeated by invoking Section 48 of the Act."
        ]
    )
    eng = Engine(DocIndex.build("d", "d", doc), options=Options(passes="off"))
    a = eng.ask(
        "What is the date of the case Bhudev Mallick Alias Bhudeb Mallick vs Ranajit Ghoshal?"
    )
    assert "17 January" in a["answer"]
    b = eng.ask("Can Section 100 of the Act be defeated by invoking Section 48 of the Act?")
    assert "cannot be defeated" in b["answer"]


def test_yes_no_questions_with_and_in_the_subject_stay_whole() -> None:
    from longdoc.rm3 import decompose

    q = "Are the deceased and the complainant closely related to the accused persons?"
    assert decompose(q) == [q]
    q = "Did the High Court exceed its jurisdiction under Section 100 of the Civil Procedure Code, 1908?"
    assert decompose(q) == [q]
    # a new clause after "and" is still a second question; wh-questions still split as before
    assert decompose("Is the fee refundable and when is it due?") == [
        "Is the fee refundable?",
        "when is it due?",
    ]
    assert (
        len(decompose("What is the notice period and the liability cap for Project Kestrel-417?"))
        == 2
    )


def test_strict_repair_keeps_sentences_backed_by_the_next_citation() -> None:
    from longdoc.rm3 import Evidence, Finding, repair_finding

    doc = Document.from_pages(
        [
            "Initially, the appellant stated that the deceased had gone to purchase manjha. "
            "Thereafter, he stated that he had left the deceased on the road."
        ]
    )
    idx = DocIndex.build("d", "d", doc)
    items = {"E1": Evidence("E1", 0, idx.slices[0].text, 1.0, "retrieval")}
    answer = (
        "Initially, the appellant said the deceased had gone to purchase manjha. "
        "Thereafter, he said he had left the deceased on the road [E1]."
    )
    out = repair_finding(Finding(answer, ["E1"], False, "m"), items, idx, "What did he say?", [])
    assert "manjha" in out.text and "road" in out.text
    # an unsupported uncited sentence is still dropped
    bad = "The appellant was acquitted by a jury in Paris. He left the deceased on the road [E1]."
    out = repair_finding(Finding(bad, ["E1"], False, "m"), items, idx, "What did he say?", [])
    assert "Paris" not in out.text and "road" in out.text


def test_full_bench_list_survives_strict_repair() -> None:
    from longdoc.rm3 import Evidence, Finding, repair_finding

    doc = Document.from_pages(
        [
            "Premshila Kuer vs Dr. Amrendra Narayan Yadav on 8 January, Author: J.K. Maheshwari Bench: Rajesh Bindal, J.K. Maheshwari"
        ]
    )
    idx = DocIndex.build("d", "d", doc)
    items = {"E1": Evidence("E1", 0, idx.slices[0].text, 1.0, "retrieval")}
    out = repair_finding(
        Finding("The bench was Rajesh Bindal and J.K. Maheshwari [E1].", ["E1"], False, "m"),
        items,
        idx,
        "Who?",
        [],
    )
    assert "Rajesh Bindal" in out.text and "Maheshwari" in out.text


class _SecondChanceLLM:
    """NOT FOUND unless the evidence names the author; then answers with that citation."""

    name = model = "fake"
    suffix = ""

    def __init__(self) -> None:
        from types import SimpleNamespace

        self.calls: list[int] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._c))

    def _c(self, **kw):  # type: ignore[no-untyped-def]
        import re as _re
        from types import SimpleNamespace

        user = kw["messages"][0]["content"]
        self.calls.append(user.count("[E"))
        m = _re.search(r"\[(E\d+)\][^\[]*Author: Vikram Nath", user)
        text = f"The author is Vikram Nath [{m.group(1)}]." if m else "NOT FOUND"
        return SimpleNamespace(content=[SimpleNamespace(text=text)], usage=None)


def test_not_found_gets_one_second_pass_with_wider_evidence() -> None:
    from longdoc.rm3 import LLMReasoner

    filler = " ".join(
        f"Paragraph {i} discusses limitation and delay in appeals." for i in range(40)
    )
    pages = [
        filler,
        # the case text fills its own slice; the header lands in the next one
        "The State Of Karnataka vs Sudhakar Reddy was heard on appeal. "
        + " ".join(
            f"The respondent Sudhakar Reddy argued point {i} about the Karnataka order."
            for i in range(9)
        ),
        "Author: Vikram Nath Bench: Dipankar Datta, Vikram Nath",
        filler,
    ]
    idx = DocIndex.build("d", "d", Document.from_pages(pages))
    fake = _SecondChanceLLM()
    eng = Engine(
        idx,
        llm=LLMReasoner(fake, "fake"),
        options=Options(passes="off", full_context_chars=0, max_items=1),
    )
    out = eng.ask("Who wrote the judgment in The State Of Karnataka vs Sudhakar Reddy?")
    assert "Vikram Nath" in out["answer"]
    assert (
        fake.calls[0] == 1 and fake.calls[1] > 1
    )  # NOT FOUND on one slice; retry saw its neighbours
    off = _SecondChanceLLM()
    eng = Engine(
        idx,
        llm=LLMReasoner(off, "fake"),
        options=Options(passes="off", full_context_chars=0, max_items=1, retry_not_found=False),
    )
    assert eng.ask("Who wrote the judgment in The State Of Karnataka vs Sudhakar Reddy?")[
        "answer"
    ].startswith("NOT FOUND")


_FILLER = [
    " ".join(
        f"The respondent filed petition {i} and the appellant replied after the hearing."
        for i in range(12)
    )
    for _ in range(4)
]


def test_answer_sentence_referring_to_the_entity_is_not_rejected() -> None:
    doc = Document.from_pages(
        [
            *_FILLER,
            "The police recorded the statement of the complainant and obtained the admit card used "
            "by the respondent Indraj Singh and the respondent Salman Khan. The former was arrested "
            "on 1st March 2024 and the latter was arrested on the next day, 2nd March, 2024. "
            "Respondent Salman Khan caused recovery of a cheque of Rs.10 lakhs.",
            *_FILLER,
        ]
    )
    eng = Engine(DocIndex.build("d", "d", doc), options=Options(passes="off"))
    assert "2nd March, 2024" in eng.ask("When was respondent Salman Khan arrested?")["answer"]


def test_answer_split_over_two_adjacent_sentences() -> None:
    doc = Document.from_pages(
        [
            *_FILLER,
            "The Review Application was dismissed on 11.10.2019. It may be that the said orders have "
            "not been interfered with, inasmuch as the Special Leave Petition and Review Petition "
            "filed against him have been dismissed. But the lis has not ended in this case inasmuch "
            "as the appellant sought to recall the order.",
            *_FILLER,
        ]
    )
    eng = Engine(DocIndex.build("d", "d", doc), options=Options(passes="off"))
    out = eng.ask(
        "Did the lis end in the case after the dismissal of the Special Leave Petition and "
        "Review Petition?"
    )["answer"]
    assert "lis has not ended" in out
