# RM3-RAG++: one script, any PDF, measured

`rm3rag.py` ingests a full PDF, answers questions from the command line, a web page or an HTTP
API, and measures accuracy, latency and positional robustness on **your** document against a
traditional RAG baseline. Standard library only. Answers come from the built-in extractive
engine (no model, no key), a local GGUF model through llama.cpp (Phi-3.5-mini was used here),
Ollama, or a hosted API.

```bash
python rm3rag.py ask contract.pdf "What is the notice period and the liability cap?" -v
python rm3rag.py chat contract.pdf                       # follow-ups use session memory
python rm3rag.py --llm local ask contract.pdf "..."       # local Phi-3.5 (models/*.gguf)
python rm3rag.py --llm ollama --model phi3.5 ask contract.pdf "..."
RM3_TOKEN=choose-a-secret python rm3rag.py serve --host 0.0.0.0 --port 8080   # ask from anywhere
python rm3rag.py bench contract.pdf --seeds 3 [--qa my_questions.json] [--llm local --calibrate]
```

`--llm local` needs `pip install llama-cpp-python` and a GGUF file (`scripts/download_models.sh`).
Everything else needs nothing beyond Python 3.10+.

## How the design maps to code

| RM3-RAG++ mechanism | What the code does (`src/longdoc/rm3.py`) |
|---|---|
| M1 Fine slicing / atomic retrieval | ~80-word sentence-aligned slices inside headed sections, with page numbers; BM25 recall, rerank on idf-weighted coverage, entity and phrase match |
| Knowledge graph | "Section 12.3", "Schedule C" references link slices to sections; referenced evidence is pulled in next to the slice that cites it |
| M4 Recursive mapping / window isolation | Multi-part questions split into subtasks ("X and the Y for Z" -> two questions with the shared qualifier); each subtask gets its own small context |
| Dependency resolution | Multi-hop bridging: an alias or code found next to the entity ("Project Kestrel-417 ... code VX-5312") is used to fetch the fact stated about the alias |
| M2/M7 PACO | Mandatory evidence first, then greedy max of R*Q - lambda*tokens - mu*redundancy within a token budget; sentence compression (originals stay addressable); placement by a per-model positional curve P(x) |
| M5 Evidence coverage mapping | Per subtask checklist (entities + key terms): retrieved / injected / evaluated; gaps trigger targeted or recursive passes, bounded by `max_depth` |
| Verification | Every numeric or cited claim must appear in the evidence it cites; citations outside the context are rejected |
| Contradictions | The same statement with different values is reported with both citations (added by the system when an LLM misses it) |
| M6 Multi-pass positional verification | PACO, relevance and reversed orderings compared; disagreement = positional instability |
| M3/M8 Memory | Per-session task state; follow-ups ("and its liability cap?") completed from the last verified entities; only verified, fully covered, conflict-free answers are written back; sessions isolated per access token |
| LiM detection engine | `bench` classifies each wrong answer: retrieval, context omission, compression, positional, dependency, aggregation or reasoning failure |
| Positional curve learned per model | `bench --llm ... --calibrate` puts the right evidence at the start, middle or end of a 10-item context and saves the measured curve; PACO then uses it |

## What `bench` measures

Known facts are planted at measured depths of your real PDF, each with confusable distractors
(same name, different number): single needles at 11 depths, two needles in one question,
multi-hop chains, a contradiction, an unanswerable question about a near-twin, and a follow-up
that needs memory. Three systems answer the same questions:

* **traditional**: parent-section retrieval (the longdoc library's default RAG);
* **fine_slicing**: RM3's slices and retrieval with every other mechanism off;
* **rm3**: the full pipeline.

`--qa file.json` adds your own questions: `[{"question": "...", "expect": ["regex or text", ...]}]`
(`"unanswerable": true` for questions the document cannot answer).

## Results on the contract benchmark (53-page MSA, 4-core CPU)

### Built-in extractive engine, 3 seeds (54 planted questions) + 15 human-written questions

| | traditional | fine_slicing | rm3 |
|---|---:|---:|---:|
| planted facts, all | 46/54 | 41/54 | **54/54** |
| - multi-hop | 1/6 | 0/6 | **6/6** |
| - two needles in one question | 6/6 | 0/6 | 6/6 |
| - contradiction (both values given) | 3/3 | 3/3 | 3/3 |
| - unanswerable (declined) | 0/3 | 3/3 | **3/3** |
| - follow-up (memory) | 3/3 | 2/3 | 3/3 |
| - single needles (11 depths) | 33/33 | 33/33 | 33/33 |
| citation precision | 0.41 | 0.91 | **1.00** |
| context tokens per question | 2,798 | 635 | **178** |
| answer length (words) | 38.6 | 11.5 | 15.2 |
| latency p50 / p95 | 2.2 / 2.7 ms | 0.9 / 1.2 ms | 4.6 / 9.3 ms |
| **15 human-written questions** | **11/15** | 9/15 | 10/15 |

Read this carefully:

* The planted suite was written together with the pipeline, and four bugs it exposed were fixed
  before these numbers (paragraph merging, compression, contradiction detection, entity matching).
  Treat 54/54 as "the mechanisms work as designed", not as a general accuracy.
* On the human-written questions RM3 is **not better** than traditional RAG with this engine
  (10 vs 11 of 15). Traditional RAG quotes several long passages (75 words on average there) and
  is scored correct if the answer is anywhere in them; RM3 commits to one or two sentences. Its
  misses are wording ambiguities ("notice the vendor must give" vs "notice the customer gives the
  vendor") that a lexical engine cannot resolve.
* Document depth does not hurt any of the three systems (0 pp variation): retrieval does not read
  the document front to back. "Lost in the middle" is a property of the **prompt**, measured next.

### Local Phi-3.5-mini (llama.cpp, Q4_K_M)

One seed (18 planted questions) plus the 15 human-written questions, 4-core CPU, no GPU. Small
samples: read these as directions, not precise rates.

| | traditional RAG | RM3-RAG++ |
|---|---:|---:|
| planted facts, all | 12/18 | **18/18** |
| - multi-hop | 0/2 | **2/2** |
| - two needles in one question | 0/2 | **2/2** |
| - contradiction (both values given) | 0/1 | **1/1** |
| - unanswerable (declined) | 0/1 | **1/1** |
| - follow-up (memory) | 1/1 | 1/1 |
| - single needles (11 depths) | 11/11 | 11/11 |
| citation precision | 0.83 | 0.91 |
| context tokens per question | 928 | **170** |
| latency p50 / p95 | 20.7 s / 44.5 s | **7.6 s / 33.4 s** |
| **15 human-written questions** | 9/15, p50 29.4 s | 9/15, p50 **16.9 s** |

**Prompt-position study (the actual Lost-in-the-Middle test).** The right evidence was placed
first, in the middle or last among 10 near-duplicate evidence items (about 1,000 tokens), for 11
questions: Phi-3.5 answered **11/11 at every position (0 pp variation)**. At this context size the
model shows no positional loss, so PACO's ordering has nothing to correct; RM3's protection comes
from keeping each subtask's context small (about 170 tokens) and from the checks below. The
published effect appears with much longer contexts (20-30 documents); measuring that needs
`--calibrate` with more items and a faster machine.

**What the checks caught.** Of 23 claims Phi-3.5 made, 1 was unsupported (it wrote "NOT FOUND for
the statement that the notice period is 16 days" while the document says 16 days; RM3 flagged it
and added the missing statement with its citation) and 1 was under-cited (right fact, wrong
evidence number). Multi-pass positional verification flagged 2 of 18 answers whose citations
changed with evidence order. These are model errors the system detected; the 1% unsupported-claim
target is not met with this small model.

**Speed.** RM3 is 2.7x faster at the median because the model reads ~170 tokens instead of ~930;
the slow tail (p95) comes from multi-part and multi-hop questions, which call the model several
times, and from positional re-runs on risky answers.


## Collections, complete lists, meaning-based search, memory (v1.1)

```bash
# a folder, a .zip, or a folder inside a .zip becomes one collection; every answer cites its file
python rm3rag.py ask C:/Downloads/archive.zip/supreme_court_judgments/2025 "Why was bail refused?"
# complete list (scans every passage, grouped by file); "quotes" = exact phrase
python rm3rag.py list C:/Downloads/archive.zip/supreme_court_judgments/2025 '"anticipatory bail"'
# meaning-based search: build vectors once (resumable), then use --embed when asking
python rm3rag.py --embed ollama:bge-m3 embed <doc_id>
python rm3rag.py --embed ollama:bge-m3 --llm ollama --model qwen3:4b-instruct ask <doc_id> "..."
# validated answers kept across sessions
python rm3rag.py memory <doc_id>            # list;  --forget ID  /  --forget-all
```

| Feature | How it works | Measured |
|---|---|---|
| Collections | each slice keeps its file; unreadable files are reported and skipped; pages without text are flagged (run `ocrmypdf` first) | tested |
| List mode | every slice scanned; all words (or `--any`) or "exact phrase"; grouped by file / section | complete by construction |
| Meaning-based search | `bge-m3` (Ollama) or a local GGUF; the top 2 meaning matches are **added** to the keyword context, never swapped in | answer passage found 12/14 vs 11/14 keyword-only; Phi-3.5 answers 10/15 vs 11/15 (no gain) -> opt-in |
| Definitions graph | `"X" means ...` / `(the "X")`; definitions of terms in the question or best evidence are added | tested |
| Governed knowledge | only fully verified answers stored, with cited slices + text hash, model, time; reused only while that text is unchanged; per tenant; list/forget | tested |
| Parallel subtasks | model calls for sub-questions run together (`--parallel`) | helps with Ollama/APIs; llama.cpp runs one at a time |
| Synthesis | `--synthesize`: one extra LLM call merges multi-part answers, kept only if it verifies as well as the parts | see below |
| Server access | `RM3_TOKEN`, `RM3_TOKENS` (comma list, one tenant each), `RM3_ACCOUNTS_FILE` (keys from the main app's /register; revocations apply at once), `RM3_RATE_LIMIT_PER_MIN` | tested |
| Faster reload | tokens cached in the index; documents listed from small `.meta` files | 24k-slice reload ~40% faster |

OCR and an entity graph were added in v1.2 (below).

## Troubleshooting

* **HTTP 503 from Ollama, no explanation**: Windows sends Python's requests through the system
  proxy (`python -c "import urllib.request; print(urllib.request.getproxies())"`). Since v1.1
  requests to localhost always go direct; update with `git pull`.
* **404 "model not found" although `ollama list` shows it**: the model's file is missing
  (`ollama run <model>` says "read GGUF metadata ... cannot find the file"). Fix:
  `ollama rm <model>` then `ollama pull <model>`.
* **Qwen3 thinking models** (`qwen3:4b`): `<think>` blocks are removed and `/no_think` is sent;
  `qwen3:4b-instruct` answers directly and is faster.
* **"What is this document about?" finds nothing**: RM3 answers specific questions; use `list`
  for "which documents mention X".
* **Slow first question on a big collection**: ingestion (PDF reading) happens once; later
  questions reuse the `doc_id`.

## Position study at 30 items

Phi-3.5, 11 questions, the right evidence among 30 near-duplicates (~3,500 tokens): correct
10/11 when first, **11/11 in the middle**, 11/11 last. No middle loss at this size either (the one
miss is at the start). Together with the 10-item study: for this model and these context sizes,
position-aware ordering has nothing measurable to correct; RM3's benefit comes from small focused
contexts, decomposition, bridging and verification. Same run: 16/18 planted facts, 7% unsupported
claims, median 8.4 s per answer.

## Synthesis with a real model: kept off by default

Tested with Phi-3.5 on "What is the general liability cap, and is there a different cap for data
protection breaches?": the merged answer passed verification but was **wrong** (it called the
3x data-protection cap the general cap). The verifier checks that every number is in the cited
evidence; it cannot detect a correct number attached to the wrong subject. So `--synthesize` stays
opt-in, and the default answer lists each part with its own citations.

Also seen: splitting "When does the agreement start and how long is the initial term?" into two
parts made the first part come back NOT FOUND, although the start date is in the same sentence
as the term. Decomposition is a rule, and it can hurt questions whose parts share one sentence.

## v1.2: OCR, entity graph, strict verification, splitting fallback

* **OCR** (`--ocr`): pages without a text layer, or wholly scanned PDFs, are read with Tesseract
  (`pdftoppm` + `tesseract` must be installed; on Windows install Tesseract and Poppler and add
  them to PATH). Tested with a scanned contract page: unreadable without OCR, answered correctly
  with it (about 3 s per page).
* **Entity graph** (`graph SOURCE [ENTITY]`): entities named in one sentence are linked, with the
  words between them as the relation, plus numeric facts per entity, with pages. Rule-based. Used
  by multi-hop bridging as a fallback.
* **Strict verification** (default): a claim must have its numbers *and* its identifiers in the
  evidence it cites. Under-cited claims are re-cited to the smallest set of passages that states
  them (two passages for two-hop claims); claims found in no evidence are removed and logged.
  Echoed prompt text is cut from model answers.
* **Splitting fallback**: a sub-question answered NOT FOUND is retried with the whole question.

Phi-3.5 benchmark after these changes (1 seed, 18 planted questions + 15 human-written):

| | before | v1.2 |
|---|---:|---:|
| planted facts | 16-18/18 | **18/18** (multi-hop 2/2) |
| unsupported-claim rate (target <= 1%) | 4-7% | **0%** |
| citation precision (target >= 98%) | 0.91 | **1.00** |
| 15 human-written questions | 9-11/15 | **12/15** |
| median latency | ~8 s | ~8 s |

Small samples (one seed, 15 real questions): the direction is clear, the exact rates are not.
Strict mode meets the targets by construction for what it checks (numbers and IDs); it cannot
detect a correct number attached to the wrong subject (see the synthesis note above).

## v1.3: automatic OCR, claim judge, larger samples

### OCR on Windows (used automatically once installed)

RM3 runs OCR on scanned pages whenever Tesseract and Poppler can be found, with no flag needed.
It looks on PATH and in the usual install folders (`C:\Program Files\Tesseract-OCR`,
`C:\Program Files\poppler*`, WinGet's package folder). Install, then open a new terminal:

```powershell
winget install --id UB-Mannheim.TesseractOCR
winget install --id oschwartz10612.Poppler
```

If `winget` cannot find a package, download Tesseract from https://github.com/UB-Mannheim/tesseract/wiki
and Poppler from https://github.com/oschwartz10612/poppler-windows/releases. You can also point RM3 at
the programs with `RM3_TESSERACT=C:\...\tesseract.exe` and `RM3_PDFTOPPM=C:\...\pdftoppm.exe`.
`--no-ocr` (or `RM3_OCR=0`) turns OCR off.

### Claim judge (`--judge`, also on with `--synthesize`): implemented, not effective with Phi-3.5

The LLM receives each claim with the passage it cites and must answer YES/NO. The mechanism works
(tests), but on the real wrong-subject case ("the general liability cap is three times the fees",
where the passage is about the data-protection cap) **Phi-3.5 answered YES**. A small model cannot
reliably tell subjects apart, so this limit stays open for small local models. A stronger model may
do better; that has not been tested. In the same run strict mode also removed a correct claim (the
data-protection cap), so strict mode can cost completeness.

### Larger sample: 20 rounds, built-in engine (360 planted questions)

| | traditional | fine_slicing | rm3 |
|---|---:|---:|---:|
| all | 299/360 | 271/360 | **360/360** |
| multi-hop | 2/40 | 0/40 | **40/40** |
| unanswerable (declined) | 0/20 | 20/20 | **20/20** |
| two facts in one question | 38/40 | 0/40 | 40/40 |
| follow-up (memory) | 19/20 | 11/20 | 20/20 |
| contradiction | 20/20 | 20/20 | 20/20 |
| single needles | 220/220 | 220/220 | 220/220 |
| citation precision | 0.41 | 0.91 | **1.00** |
| context tokens | 2,760 | 624 | **182** |
| latency p50 / p95 | 3 / 7 ms | 1 / 2 ms | 7 / 29 ms |

These planted questions come from a generator written alongside RM3, so they show that the
mechanisms work as designed, not general accuracy. The 15 human-written questions remain the
realistic check (12/15 with Phi-3.5 and strict mode).

### Phi-3.5 over 3 rounds (54 planted questions)

| | traditional | rm3 |
|---|---:|---:|
| all | 34/54 | **52/54** |
| multi-hop | 0/6 | **6/6** |
| two facts in one question | 0/6 | **6/6** |
| contradiction | 0/3 | **3/3** |
| unanswerable | 0/3 | **3/3** |
| follow-up | 1/3 | **3/3** |
| single needles | 33/33 | 31/33 |
| citation precision | 0.85 | 0.97 |
| unsupported claims | - | 0% |
| latency p50 | 20.6 s | **8.3 s** |

Over more rounds the single-run 100% citation precision settles at 0.97 (just under the 98%
target), and RM3 missed 2 single-fact questions that traditional RAG got (the "33.3 pp depth
variation" is those 2 misses at one depth with 3 samples each). Unsupported claims stayed at 0%.

## Public benchmarks and ablations (v1.4)

Harness: `benchmarks/public_eval.py` (tasks `lim`, `hotpot`, `musique`, `ruler`, `legalbench`, `cuad`,
`ablation`). Scores are lenient (normalised gold answer contained in the answer) with Wilson 95% CIs.
All runs below are on a 4-core CPU; "extractive" means no LLM.

### Ablations (planted suite, 10 seeds, 180 questions per variant)

| Variant | Correct | 95% CI | What broke |
|---|---|---|---|
| full RM3 | 180/180 | 0.98–1.00 | – |
| − decomposition | 160 | 0.84–0.93 | multi-needle 0/20 |
| − bridging | 160 | 0.84–0.93 | multi-hop 0/20 |
| − memory | 173 | 0.92–0.98 | follow-ups 3/10 |
| − PACO / − compression / − graph / − coverage loop / − strict | 180 each | – | no measurable effect on this suite |
| fine slicing | 133 | 0.67–0.80 | context fragments |

(Re-run after the v1.4 fixes: identical, except − decomposition 161.)

Decomposition, bridging and memory are needed; the other mechanisms are unproven here.

### Public datasets, extractive (v1.4 = after the fixes below; v1.3 = before)

| Benchmark | n | Traditional RAG | RM3 v1.3 | RM3 v1.4 | Note |
|---|---|---|---|---|---|
| HotpotQA distractor (non yes/no) | 500 | **52.8%** (48.4–57.1) | 20.0% | 33.0% (29.0–37.2) | median answer: 74 words (traditional) vs 34 (RM3); both gold paragraphs retrieved 339 vs 373 |
| MuSiQue-Ans (2–4 hops) | 500 | **22.0%** (18.6–25.8) | 7.0% | 11.2% (8.7–14.3) | median answer 81 vs 9 words; all gold paragraphs retrieved 116 vs 155 |
| CUAD (clause in evidence) | 1,244 | **84.2%** (82.0–86.1) | 71.9% | 72.3% (69.8–74.8) | clause quoted in answer 595 vs 146 |
| Lost in the Middle (NQ, 20 docs) | 200/pos | 13.5–14%, flat | 11–13% | 12–14%, flat | no positional effect for either |
| RULER, 5 tasks × 2k/8k/32k words | 30/cell | 180/450 | 180/450 | **450/450** | held-out seed (cases not used while fixing) |

RULER detail: both systems get single and multi-key needles right at every length; only RM3 v1.4 gets
multi-value, multi-query and variable tracking (0% → 100%).

**Fixes in v1.4** (all generic, covered by tests; ablation still 180/180, unanswerable still 10/10):

1. *List questions* ("the numbers for A, B, C and D") are split into one subtask per item.
2. *"All / every" questions* scan the whole document for every sentence holding the question's rare
   terms (`enumerate_all`), instead of quoting the single best one.
3. *Reference chains* ("directly or through other variables") follow the identifiers those sentences name.
4. *Assignment lines* such as `VAR_X = 12.` were misread as ALL-CAPS headings and never searched (bug).
5. *Two-passage answers*: when no single sentence covers the question, the extractive reasoner pairs two
   sentences from different passages that together cover it (≥ 70% of key terms) instead of abstaining.

Reading: RM3 retrieves the supporting passages **more** often than traditional RAG on both multi-hop
sets, but still loses on answer containment. Part of that is the metric: traditional RAG returns several
whole passages (median 74–81 words), RM3 quotes 1–2 sentences (9–34 words), and the lenient metric only
asks whether the gold string occurs anywhere. Part is real: an extractive system cannot compose an
answer that no single sentence states. The LLM rows below are the fairer comparison.

### With Phi-3.5-mini (local)

Run on CPU here with Phi-3.5-mini (Q4_K_M, llama.cpp). These runs started before the v1.4 fixes, so the RM3 rows use v1.3 retrieval.

Lost in the Middle (20 documents, 30 questions per position, Wilson 95% CI):

| Answer position | Full context + Phi | RM3 + Phi |
|---|---|---|
| 1 | 14/30 (0.30–0.64) | 5/30 (0.07–0.34) |
| 5 | 16/30 (0.36–0.70) | 5/30 (0.07–0.34) |
| 10 | 16/30 (0.36–0.70) | 7/30 (0.12–0.41) |
| 15 | 17/30 (0.39–0.73) | 7/30 (0.12–0.41) |
| 20 | 15/30 (0.33–0.67) | 2/30 (0.02–0.21) |

Phi-3.5 shows no middle dip at this length, and RM3 retrieval loses the answer document too often to help.

HotpotQA (n=40):

| System | Correct |
|---|---|
| Traditional RAG, extractive | 20/40 (0.35–0.65) |
| RM3, extractive (v1.3) | 15/40 (0.24–0.53) |
| Traditional RAG + Phi | 24/40 (0.45–0.74) |
| RM3 + Phi | 21/40 (0.38–0.67) |

RM3 retrieved both supporting paragraphs more often (32/40 vs 22/40), but with Phi the difference in answers is within the confidence intervals.

LegalBench consumer-contracts QA (60 Yes/No questions): full contract + Phi 49/60 (0.70–0.89); RM3 + Phi 24/60 (0.29–0.53). This run predates the whole-document mode (see below), so RM3 gave Phi only retrieved passages of contracts that fit in its window anyway.

MuSiQue (30 questions, 2–4 hops): traditional RAG 6/30 extractive and 6/30 with Phi; RM3 5/30 extractive and 4/30 with Phi. RM3 retrieved every supporting paragraph more often (9/30 vs 5/30), but no difference in answers is measurable at n=30.

RULER (10 cases per cell, v1.4 code):

| Task | Words | Traditional | RM3 | Traditional + Phi | RM3 + Phi |
|---|---|---|---|---|---|
| single needle | 2000 / 8000 | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| multi-key | 2000 / 8000 | 10 / 10 | 10 / 10 | 10 / 10 | 9 / 9 |
| multi-value | 2000 / 8000 | 0 / 0 | 10 / 10 | 2 / 0 | 10 / 10 |
| multi-query | 2000 / 8000 | 0 / 0 | 10 / 10 | 0 / 0 | 7 / 10 |
| variable tracing | 2000 / 8000 | 0 / 0 | 10 / 10 | 2 / 0 | 10 / 10 |

### RULER at 32,000 and 64,000 words (Phi-3.5, n_ctx 4096, 10 cases per cell)

Same five tasks; each cell is 32k / 64k words. A 64,000-word document is about 85,000 tokens,
20x Phi's window, so only retrieval systems can run.

| Task | Traditional | RM3 | Traditional + Phi | RM3 + Phi |
|---|---|---|---|---|
| single needle | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| multi-key | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| multi-value | 0 / 0 | **10 / 10** | 0 / 0 | **10 / 10** |
| multi-query | 0 / 0 | **10 / 10** | 0 / 0 | **10 / 10** |
| variable tracing | 0 / 0 | **10 / 10** | 0 / 0 | **10 / 10** |

Median time per question with Phi at 64k words: RM3 7–37 s, traditional RAG 27–44 s (RM3 sends
shorter prompts). Across 2k–64k words, RM3's accuracy does not fall with document length, and
traditional RAG fails every task whose answer is spread over several passages or a chain.

### LegalBench re-run after the v1.5 fixes (Phi-3.5, 60 questions)

| System | n_ctx 8192 | n_ctx 4096 |
|---|---|---|
| Full contract + Phi | 49/60 (0.70–0.89) | **52/60** (0.76–0.93) |
| RM3 + Phi | 29/60 (0.36–0.61) | **50/60** (0.72–0.91) |

Two causes of the earlier gap:

1. **RM3 bugs (fixed in v1.5.1–1.5.4):** a trailing instruction ("Answer Yes or No first.") became its own subtask; citations written as `(E2)` or after the full stop were not recognised, so correct claims were removed; and strict repair dropped the uncited opening "Yes/No" sentence, keeping only the cited explanation after it.
2. **Model configuration:** with a window above 4,096 tokens llama.cpp runs Phi-3.5 with its long-context RoPE factors. That changes its answers even on short prompts: deterministically, questions answered correctly at 4,096 became NOT FOUND at 8,192 under RM3's cite-or-NOT-FOUND prompt, while the "Yes or No only" baseline was barely affected. Every LegalBench contract fits in 4,096 tokens, so 4,096 is the fair setting; `public_eval.py` now defaults to it. The earlier Phi Lost-in-the-Middle and HotpotQA runs used 8,192 and likely understate RM3.

With both fixes RM3 + Phi is level with giving Phi the whole contract (difference 2/60, well within the intervals), while keeping citations and verification. The remaining 10 RM3 misses are Phi's own wrong verdicts; none is caused by RM3 changing a correct answer.

### HotpotQA re-run after the v1.5 fixes (Phi-3.5, n_ctx 4096, 40 questions)

| System | Correct |
|---|---|
| Traditional RAG + Phi | 24/40 (0.45–0.74) |
| RM3 + Phi | 23/40 (0.42–0.72) |
| Traditional RAG, extractive | 20/40 (0.35–0.65) |
| RM3, extractive | 16/40 (0.26–0.55) |

Level with traditional RAG when a model writes the answer (RM3 was 21/40 before); RM3 is about 2.7x slower here because it makes more model calls.

### Whole-document mode (v1.5)

With an LLM, a document of at most `full_context_chars` (default 12,000, CLI `--full-context-chars`, 0 = off) is now given to the model whole, in document order, with RM3's selected evidence keeping its ids for citations and verification. Retrieval is only used when the document does not fit, which is where it wins (RULER above). This removes the LegalBench and Lost-in-the-Middle losses by construction for documents that fit; the re-run is pending.


### Not done here

* **Strong model**: no Anthropic tests by the owner's rule; no OpenAI credit.
* **Qwen3**: run on your own PC with Ollama, e.g.

      python benchmarks/public_eval.py hotpot --data dev.jsonl --n 100 --llm ollama --model qwen3:4b-instruct-2507-q4_K_M --out hotpot_qwen.json
      python benchmarks/public_eval.py musique --data musique_dev.jsonl --n 100 --llm ollama --model qwen3:4b-instruct-2507-q4_K_M
      python benchmarks/public_eval.py legalbench --data consumer_contracts_qa_test.tsv --n 100 --llm ollama --model qwen3:4b-instruct-2507-q4_K_M

* **Human-checked judgments**: `python rm3rag.py draft-qa judgments.pdf --n 120` writes drafts with
  passages; mark each `keep`/`fixed`, then `bench judgments.pdf --qa qa_draft.json`.

**Conclusion so far:** RM3 wins clearly on RULER-style long-context tasks (450/450 vs 180/450 at up to
32k words) and on retrieval recall for multi-hop questions, and its ablation shows which parts matter.
On answer accuracy for HotpotQA, MuSiQue and CUAD, traditional RAG is still ahead under the lenient
metric. That is a publishable, honest result; "RM3 beats traditional RAG everywhere" is not supported.

## Limits

* Without an LLM, ordering cannot change answers (the extractive engine is order-independent),
  so PACO's positioning only matters with a model, and only as much as the calibration shows.
* Lexical retrieval misses paraphrases; add an embedding retriever for those.
* The heuristics (decomposition on "and", entity patterns, contradiction = same statement with a
  different number) are rules, not understanding; the coverage table shows when they miss.
* Memory is per process plus a JSON file per session; use one server process per store.
* Nothing here changes model weights: the system detects and compensates for positional loss; it
  cannot remove a model's positional bias.

## Deploying it (ask from anywhere)

On the existing Azure setup, in Cloud Shell:

```bash
cd lost-in-the-middle && git pull
MODE=rm3 SUBSCRIPTION=<your subscription id> bash deploy/azure/deploy.sh
```

This builds the image again and creates a second app (`longdoc-rm3`) with the web page. The access
token is saved in `~/longdoc-rm3-token.txt` in Cloud Shell. A local LLM does not fit that
container size, so the deployed app uses the extractive engine; point it at a GPU or an Ollama
host for model answers.

## Lost in the middle on a PDF (five systems)

`benchmarks/public_eval.py lim-pdf` on `msa.pdf` (53 pages), planted facts, Phi-3.5-mini Q4_K_M at n_ctx 4096,
10 cases per cell, depths 0/25/50/75/100%. No case was truncated.

| Window | System | Every depth | Median latency |
|---|---|---|---|
| 2,000 tok | Full context + Phi | 10/10 | 26–28 s |
| 2,000 tok | Traditional RAG + Phi | 10/10 | 17–19 s |
| 2,000 tok | RM3 + Phi | 10/10 | 30–46 s (whole-document mode) |
| 2,000 tok | Traditional RAG / RM3 extractive | 10/10 | < 10 ms |
| 3,500 tok | Full context + Phi | 10/10 | 49–52 s |
| 3,500 tok | Traditional RAG + Phi | 10/10 | 17–19 s |
| 3,500 tok | RM3 + Phi | 10/10 | 10–19 s |
| 3,500 tok | Traditional RAG / RM3 extractive | 10/10 | < 10 ms |

No system shows a middle dip on these windows. A single planted sentence is easy for both retrievers, so this
test cannot separate traditional RAG from RM3; the separation shows on scattered and chained answers (RULER above).
Full context is capped by Phi's 4,096-token window; longer windows need a larger model (e.g. Qwen on a GPU) or
real questions via `--qa` (see docs/LOST_IN_THE_MIDDLE.md).

## Lost in the middle with real questions (Supreme Court judgments, Qwen3-4B)

`lim-pdf --qa` on the 2025 Supreme Court judgments PDF, run on an RTX 4050 laptop with
`qwen3:4b-instruct` (Ollama, context 8192). 79 questions drafted with `draft-qa` and verified
automatically against their source passages (answer words present in the passage, answer under
250 characters); 20 per depth, the same 20 at every depth; 4,000-token windows of the PDF with the
answer's passage placed at each depth. All 100 passages were located in the PDF text; no prompt was cut.

| System | 0% | 25% | 50% | 75% | 100% | Total |
|---|---|---|---|---|---|---|
| Traditional RAG (no LLM) | 19 | 19 | 19 | 19 | 19 | 95/100 |
| RM3 (no LLM) | 16 | 16 | 16 | 15 | 15 | 78/100 |
| Qwen reads the whole window | 14 | 14 | 15 | 14 | 16 | 73/100 |
| Traditional RAG + Qwen | 17 | 18 | 18 | 18 | 18 | 89/100 |
| RM3 + Qwen | 17 | 17 | 15 | 14 | 14 | 77/100 |

Median latency per answer: whole window 2.1–2.8 s, traditional RAG + Qwen 1.8–1.9 s, RM3 + Qwen 1.3–1.5 s.

Reading:

* No lost-in-the-middle dip at 4,000 tokens: Qwen reading the whole window is flat (14–16/20).
* Both retrieval systems beat the model reading the whole window, so retrieval helps even when
  the window fits.
* On these single-passage questions traditional RAG beats RM3. RM3's advantage is answers spread
  over several passages or chained (RULER: traditional 0–2/10, RM3 10/10); here every answer sits
  in one passage. Without an LLM part of the gap is scoring: traditional RAG returns several
  passages, RM3 one sentence.
* The run exposed two RM3 question-reading faults, fixed in engine 1.5.6: a capitalised question
  word joined to a name ("Can Section 100 …" read as the name "Can Section"), and answer-kind words
  ("the date of", "the name of") treated as words the text must contain. On the drafted passages
  RM3 (no LLM) went from 65 to 67 of 91; HotpotQA (no LLM, 200) 56 → 58; RULER unchanged (10/10).
  The table above is from engine 1.5.5.

### Re-run with engine 1.5.6, 4,000 and 8,000 tokens

Same setup (79 checked questions, 20 per depth, Qwen3-4B, Ollama context 12288); all 200 passages
located; no prompt cut.

| System | Window | 0% | 25% | 50% | 75% | 100% | Total | Median time |
|---|---|---|---|---|---|---|---|---|
| Qwen reads the whole window | 4,000 | 14 | 14 | 15 | 15 | 15 | 73/100 | 2.2 s |
| Qwen reads the whole window | 8,000 | 12 | 13 | 12 | 13 | 16 | 66/100 | 4.4 s |
| Traditional RAG + Qwen | 4,000 | 18 | 18 | 18 | 18 | 19 | 91/100 | 1.9 s |
| Traditional RAG + Qwen | 8,000 | 18 | 19 | 18 | 18 | 18 | 91/100 | 2.0 s |
| RM3 + Qwen | 4,000 | 17 | 17 | 15 | 14 | 15 | 78/100 | 1.4 s |
| RM3 + Qwen | 8,000 | 17 | 16 | 16 | 17 | 17 | 83/100 | 1.3 s |
| Traditional RAG (no LLM) | both | 19 | 19 | 19 | 19 | 19 | 95/100 | < 30 ms |
| RM3 (no LLM) | 4,000 | 16 | 17 | 17 | 16 | 16 | 82/100 | < 30 ms |
| RM3 (no LLM) | 8,000 | 15 | 15 | 16 | 16 | 16 | 78/100 | < 30 ms |

* The model reading the whole window gets worse as the window grows (73 → 66) and is best when the
  answer is at the very end (16/20 at 100% vs 12–13 elsewhere at 8,000 tokens): context rot and a
  recency bias, the start of the lost-in-the-middle curve. It is also 3× slower than RM3 at 8,000.
* Both retrieval systems hold their accuracy as the window doubles (traditional 91 → 91, RM3 78 → 83)
  and stay flat across depths.
* Traditional RAG is the most accurate on these single-passage questions; RM3 is the fastest and
  wins on multi-passage and chained questions (RULER).

### 16,000 tokens

Same setup, Ollama context 20480; all 100 passages located; no prompt cut.

| System | 0% | 25% | 50% | 75% | 100% | Total | Median time |
|---|---|---|---|---|---|---|---|
| Qwen reads the whole window | 12 | 13 | 16 | 15 | 16 | 72/100 | 10.6 s |
| Traditional RAG + Qwen | 18 | 18 | 18 | 18 | 19 | 91/100 | 1.9 s |
| RM3 + Qwen | 16 | 16 | 16 | 17 | 15 | 80/100 | 1.4 s |
| Traditional RAG (no LLM) | 19 | 19 | 19 | 19 | 19 | 95/100 | < 60 ms |
| RM3 (no LLM) | 15 | 15 | 15 | 15 | 16 | 76/100 | < 60 ms |

Across 4,000 / 8,000 / 16,000 tokens the model reading the whole window scored 73 / 66 / 72: always
the least accurate system and 8× slower than RM3 at 16,000 tokens, but with no classic middle dip.
Qwen3 is trained for long contexts, and at these lengths its weak spot is the start of the window
(12–13/20 at 0–25%), not the middle. Traditional RAG + Qwen (91 / 91 / 91) and RM3 + Qwen
(78 / 83 / 80) do not depend on window size or depth.
