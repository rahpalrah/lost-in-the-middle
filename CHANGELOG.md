# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-02

RM3 engine 1.5.6. Measured results for every change are in `docs/RM3.md`.

### Added

- **Public benchmark harness** (`benchmarks/public_eval.py`): lost in the middle, HotpotQA, MuSiQue,
  RULER-style retrieval and tracing (to 64,000 words), LegalBench, CUAD and ablations, each
  comparing RM3 with traditional RAG, with and without an LLM.
- **`lim-pdf`**: lost in the middle on any PDF, with planted facts or questions you checked
  (`--qa`), five systems (full context, traditional RAG and RM3, each with and without the
  model), detection of prompts the model server silently cut, and a count of passages located.
- **`rm3rag draft-qa`**: drafts questions with answers from your document for a person to check.
- **Whole-document mode**: documents that fit (`--full-context-chars`, default 12000) go to the
  LLM whole instead of being retrieved.
- Judgment titles from "IN THE SUPREME COURT OF INDIA" pages are attached to passages, citations
  and claim checks.
- Collections (folder or zip) with per-file citations, list mode, meaning-based and hybrid
  retrieval (Ollama `bge-m3` or a local GGUF model), definitions and entity graphs, a governed
  knowledge base, parallel subtasks, OCR for scanned PDFs, an optional LLM judge of claims,
  several server tokens, self-service keys and rate limits.
- `scripts/merge_pdfs.py`: merge every PDF in a folder or zip into one.

### Changed

- Saved answers are replayed only when made by the same engine version.
- Benchmarks run local models at a 4,096-token context by default (Phi-3.5 changes its answers
  above that).
- CI also checks that `rm3rag` answers a question with no key and no packages, and that the
  Docker image builds and both servers respond.
- Release workflow: a version tag publishes to PyPI (Trusted Publishing) and pushes the Docker
  image to `ghcr.io/rahpalrah/lost-in-the-middle` for amd64 and arm64.

### Fixed

- Questions starting "Can", "Should", "Was" and similar no longer turn the first word into part
  of a name ("Can Section 100 …"), which made RM3 reject every passage.
- Words naming the kind of answer ("the date of", "the name of") are no longer required to occur
  in the text.
- "Rs.", "v.", "W.P.", "S.L.P.", "Ors." and other legal abbreviations no longer end sentences.
- Trailing instructions ("Answer Yes or No first.") stay with their question; "laches, and in
  which case" is no longer split into two questions.
- Small-model citation styles ("(E2)", a citation after the full stop) are repaired, and the
  opening Yes/No verdict is kept when its cited sentences support it.
- Two-line party names keep their order; contents lines are down-ranked.
- `rm3rag draft-qa … --n 100` no longer fails with "ambiguous option".
- `lim-pdf --qa` keeps the answer passage inside the window at every depth, asks the same
  questions at every depth, and scores answers on their key words.
- Ollama requests send `max_tokens` and temperature 0; Qwen3 `<think>` blocks are removed;
  requests to localhost bypass proxies.
- CI: type errors in tests, reviewed security findings, and the zero-dependency check on
  Python 3.10.

## [0.10.0] - 2026-11-30

### Added

- **RM3-RAG++** (`rm3rag.py`, `longdoc.rm3`, `rm3rag` command): fine slicing, cross-reference
  graph, question decomposition, multi-hop bridging, position-aware context orchestration with a
  learnable per-model positional curve, evidence-coverage loop, contradiction reporting, claim
  verification, multi-pass positional checks, validated session memory; web page and HTTP API;
  `bench` with planted facts on your own PDF, failure diagnosis and acceptance criteria. See
  `docs/RM3.md`.
- `deploy/azure/deploy.sh` `MODE=rm3` deploys the RM3 web page as a second app.

### Fixed

- `LlamaCppClient` rejected requests for fewer than 256 answer tokens even when they fit.

## [0.9.0] - 2026-11-25

### Added

- **Self-service API keys** (`LONGDOC_ACCOUNTS_FILE`): `/register`, emailed one-time verification,
  key shown once (hash stored), per-account usage counts, `/admin` page, revoke, and owner alerts
  by GitHub issue, email or events file. See `docs/ACCOUNTS.md`.
- Opt-in `QAConfig(context_rot=True)` and `QAConfig(recursive=True)`. Not measured to improve
  answers (no effect on the built-in engine); off by default.
- `benchmarks/needle.py`, `benchmarks/contract_review/compare_features.py`.

### Changed

- Dockerfile runs the built-in server; examples no longer import the Anthropic SDK.

## [0.8.0] - 2026-11-23

### Changed

- **No required dependencies.** `pip install` pulls in nothing; the Anthropic and OpenAI SDKs,
  FastAPI and pypdf are no longer needed. CI has a `zero-deps` job that runs the tests and the CLI
  with only the standard library installed.
- The default HTTP server is now built on the standard library (`ThreadingHTTPServer`) with
  concurrency cap (503), per-client rate limit, security headers, request IDs and graceful
  SIGTERM. FastAPI remains available via the `fastapi` extra (`--framework fastapi`).
- `longdoc ask` and `DocumentQA()` work with no key: provider `auto` uses Claude when
  `ANTHROPIC_API_KEY` is set, else the built-in engine.

### Added

- Direct stdlib HTTPS clients for Claude (`AnthropicClient`) and OpenAI (`OpenAIClient`) with
  retries, typed errors and a `Secret` wrapper that keeps keys out of logs and reprs.
- Built-in extractive answer engine (`ExtractiveClient`): verbatim quotes, citations, abstains when
  topical words are absent from the document.
- Built-in PDF reader (`longdoc.pdf`), used when pypdf is not installed or fails.
- `RemoteClient`, a stdlib Python client for the HTTP API.
- `benchmarks/load_test.py`, a stdlib load test (self-hosted or `--url`).
- Benchmark `--extractive` mode and `eval_answers.py --strategy`.

## [0.7.0] - 2026-11-23

### Added

- **OpenAI support.** `OpenAIClient` / `AsyncOpenAIClient` (`openai` extra) answer with an
  OpenAI chat model or any OpenAI-compatible server, in `DocumentQA`, `DocumentService`, the
  CLI (`--provider openai`) and the HTTP server (`LONGDOC_PROVIDER=openai`). Cached prompt
  tokens, refusals and truncation are mapped to the same `Answer` fields.
- Safe key handling: `.env.example`, `longdoc.env` (`--env-file`, `LONGDOC_ENV_FILE`; values are
  never logged; permission warning), a clear error if a Claude model name is sent to OpenAI,
  OpenAI errors mapped without echoing key fragments, `docs/OPENAI.md`.
- Tests fail if a tracked file contains key-shaped text; the test guard also removes OpenAI
  credentials and blocks the OpenAI base URL.
- Benchmark `--openai MODEL` mode with a required spending cap, consent flag and price inputs.

## [0.6.0] - 2026-11-23

Security hardening and quality evaluation (see `docs/QUALITY_REPORT.md`).

### Security

- User questions are now escaped before entering the prompt (they could previously close
  the `<question>` tag or forge `<section>` blocks). Attribute values are always
  double-quoted and escaped.
- Optional per-client rate limit on uploads and questions
  (`rate_limit_per_minute`, `LONGDOC_RATE_LIMIT_PER_MIN`), answered with 429 and `Retry-After`.
- Removed an `assert` used for control flow; replaced `xml.sax` escaping with `html.escape`
  (Bandit: 2 low findings, now 0).
- CI: Bandit and `pip-audit` job; Dependabot for dependencies and actions.

### Added

- Tests can no longer reach the Anthropic API: credentials are removed and the base URL
  points at a closed port for every test. The benchmark's `--live` mode needs
  `LONGDOC_ALLOW_LIVE_API=1`.
- `tests/test_security.py` (prompt injection, limits, auth, path traversal).
- `benchmarks/contract_review/eval_retrieval.py` and `eval_answers.py`: Hit@k, Recall@k,
  MRR, nDCG@k with bootstrap intervals, citation precision/recall, groundedness,
  abstention.
- `docs/QUALITY_REPORT.md`.

### Added

- `docs/INTEGRATION.md`: step-by-step integration guide (library, FastAPI, standalone service,
  local model, architecture patterns, production checklist, troubleshooting).
- `examples/sqlite_store.py`: a runnable custom `DocumentStore`.

## [0.5.0] - 2026-11-23

### Added

- `EmbeddingRetriever` (semantic search over any embedding function) and
  `HybridRetriever` (reciprocal rank fusion of keyword and semantic search).
- `longdoc.local.LlamaCppEmbedder`: local embeddings, e.g. MIT-licensed bge-small.
- `scripts/download_models.sh` for the local answer and embedding models.
- `clean_answer()`: strips prompt markup that models echo into answers.

### Changed

- Citations are also recognised as bare IDs (`p0007`), not only `[p0007]`.

## [0.4.0] - 2026-11-23

### Added

- `longdoc.local`: `LlamaCppClient` and `AsyncLlamaCppClient` run the whole SDK on a
  local GGUF model through llama.cpp: no API key, no network, no per-token cost
  (`local` extra). They work anywhere an Anthropic client is accepted.
- `ContextWindowExceededError` when a prompt doesn't fit the local model's context.
- `longdoc ask --local-model` and `LONGDOC_LOCAL_MODEL` / `LONGDOC_LOCAL_CTX` for the
  HTTP server.
- `benchmarks/contract_review/run.py --local MODEL.gguf`.

## [0.3.0] - 2026-11-22

Fixes found by testing on a real-world PDF contract pack (`benchmarks/contract_review`).

### Fixed

- Section headings inside PDF-extracted text are now detected. PDF extraction leaves no
  blank lines between headings and body text, so every section previously came out
  with no heading and boundaries fell at arbitrary points.
- Exhibit-style headings such as `A.3 Personal Data Breach` are recognised.
- Wrapped body lines that start with a number or "Article 12" are no longer mistaken
  for headings.
- An article heading followed directly by its first sub-heading now forms one section
  (`ARTICLE 19. TERMINATION > 19.1 For Cause`) instead of a heading-only section.

### Added

- Running headers, footers and page numbers are stripped from PDF pages
  (`strip_running_headers`).
- `ChildChunk.heading`: passages carry their section heading, and `BM25Retriever`
  indexes it.
- Light stemming in `BM25Retriever` ("governs", "governed", "governing" match).
  On the benchmark, retrieval recall rose from 67% to 87%.
- `benchmarks/contract_review`: an end-to-end business benchmark (generator, 16
  questions with known answers, runner over the real HTTP API, cost guard, report).

## [0.2.0] - 2026-11-21

### Added

- `DocumentService`: thread-safe, framework-agnostic multi-document service with sync
  `ask()` and async `aask()`, LRU-cached indexes and a shared Anthropic client.
- `DocumentStore` protocol with `InMemoryStore` and `JSONFileStore` (atomic writes,
  path-traversal-safe IDs).
- `chunked_to_dict` / `chunked_from_dict` (versioned schema) and `answer_to_dict`.
- `load_bytes()` for uploaded files.
- HTTP API (`server` extra): `create_router()` to mount in an existing FastAPI app,
  `create_app()` for a standalone service, bearer-token auth, upload size limits,
  consistent error bodies and an OpenAPI spec.
- `longdoc.server.asgi:app`, configured from environment variables, for Uvicorn,
  Gunicorn and Docker.
- `longdoc` command-line tool: `longdoc ask` and `longdoc serve`.
- Dockerfile (non-root, health check), `SECURITY.md`, and Flask, Django and FastAPI
  integration examples.

### Changed

- `load_document()` now reads files through `load_bytes()`; behaviour is unchanged.

## [0.1.0] - 2026-11-21

### Added

- `DocumentQA` and `AsyncDocumentQA` for question answering over one long document.
- `Strategy.RETRIEVAL`: parent-child chunking with BM25 search over child passages.
- `Strategy.CACHED_DOCUMENT`: the whole document as a cached prompt prefix, with
  `warm_cache()` for pre-warming.
- Section citations with page numbers on every `Answer`.
- Cumulative token usage, including cache reads and writes, and a cache hit ratio.
- Server-side refusal fallbacks, on by default; `RefusalError` when every model declines.
- Loaders for `.txt`, `.md` and `.pdf` (optional `pdf` extra).
- Pluggable `Retriever` protocol for custom search backends.
