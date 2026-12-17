# Chapter 50 - RAG & LLM System

## Status

The local RAG application has been exercised end to end with synthetic documents and tickets. API ingestion, privacy preprocessing, local E5 embeddings, persistent local Qdrant, lane-filtered BM25/dense retrieval, hybrid fusion, abstention thresholds, Ollama drafting, citation checks, and human review were verified. A separate challenging synthetic benchmark evaluated BM25, E5 dense retrieval, and hybrid RRF on held-out synthetic queries.

**Status: locally functional for a synthetic demonstration; not production-ready.** The execution used Python 3.14, PyTorch CPU, `intfloat/multilingual-e5-small` at pinned revision `4a4cddf9cf6d77a61cc1c73f824ec2127773db85`, local persistent Qdrant mode, and Ollama `mistral:7b`. No remote MLflow/DagsHub service was contacted and no existing MLflow store was modified. No model was registered or promoted.

The final local Chapter 50 stabilization results are recorded at the end of this document. That section is authoritative for the current prompt/runtime behavior; the earlier generation results below are retained as historical observations.

All evaluation content was synthetic. The small benchmark is a code-path demonstration, not a business quality estimate. There are 8 held-out cases, including only 3 unanswerable cases; p95 latency is therefore not reported. The RAG service is still development-only because agent authentication/authorization, production Qdrant service validation, retention/backup operations, and broader semantic/grounding evaluation remain incomplete.

## Components

| Layer | Implementation |
|---|---|
| Parsing | ai_engine/rag/document_loader.py: UTF-8 TXT/Markdown (Markdown heading boundaries retained), DOCX XML, optional local PyMuPDF PDF extraction. No URL fetching, macro execution, or OCR. Upload cap defaults to 10 MiB and may be lowered with ACSS_RAG_MAX_DOCUMENT_BYTES. |
| Cleaning/PII | document_cleaner.normalize_text; existing PIIAnonymizer redacts supported email, phone, URL, and IP patterns before document text is persisted for retrieval. This is not complete anonymization; names, organizations, and undocumented identifiers are not detected. |
| Chunking | chunker.chunk_sections: deterministic section/page-preserving word-token chunks and stable IDs. Defaults are 400/60 and are configurable with ACSS_RAG_CHUNK_SIZE/ACSS_RAG_CHUNK_OVERLAP. The word count is a tokenizer-independent approximation, not the embedding model's actual token count. |
| Persistence | backend/app/models/knowledge_document.py, backend/app/repositories/knowledge_repository.py, Alembic revisions 0002 and 0003. App-owned document/chunk/draft/review tables are separate from MLflow metadata. |
| Sparse retrieval | BM25Retriever scopes only published active chunks returned by SQL lane filtering. |
| Dense retrieval | LocalE5SmallProvider uses intfloat/multilingual-e5-small from local cache only and QdrantVectorStore uses the dedicated versioned acss_knowledge_v1 collection. No model download or collection deletion is performed. |
| Fusion | Reciprocal Rank Fusion combines dense and sparse ranks only when dense results actually exist. BM25 remains available independently. |
| Drafting | Local Ollama `/api/generate`, request-scoped structured JSON schema with a JSON-only fallback, one bounded correction, and a total deadline. If unavailable or still invalid, the service stores a controlled status with evidence for an agent; it does not generate a fallback draft. |
| Citation checks | Exact quote and request-scoped source ID resolution to retrieved chunk/version/lane provenance. A valid citation is marked PARTIALLY_SUPPORTED; this is not semantic entailment. Missing evidence abstains; invalid citations are rejected. |
| Human review | Drafts are persisted with retrieved evidence and provenance. ACCEPT/EDIT/REJECT decisions are immutable review rows; generated content is never sent to a requester. |
| Monitoring | /api/v1/monitoring/rag, behind the existing monitoring authorization dependency, exposes bounded process-local counters and latency aggregates only. It retains no prompt, ticket, or document strings. |

## API

All ticket and knowledge routes reuse require_ticket_access. That dependency permits access only when ACSS_ENVIRONMENT=development and ACSS_TICKETS_DEV_ACCESS=true. Staging/production remain fail-closed because agent authentication/authorization is not complete.

| Method and path | Purpose |
|---|---|
| POST /api/v1/knowledge/documents | Raw file bytes, X-Document-Filename; title, visibility, language, and optional IDs/approval reference are query metadata. New documents are drafts. |
| GET /api/v1/knowledge/documents | Paginated metadata; never returns the stored source body. |
| PATCH /api/v1/knowledge/documents/{row_id}/metadata | Update title/language only while a draft is pending and before ingestion; scope/content changes create a new version. |
| POST /api/v1/knowledge/documents/{row_id}/ingest | Extracted text is chunked and persisted, then local dense indexing is attempted. |
| POST /api/v1/knowledge/documents/{row_id}/reindex | Recompute chunks for this immutable document version. |
| PATCH /api/v1/knowledge/documents/{row_id}/publication?status=APPROVED or RETIRED | Explicit publication/deactivation. Shared visibility requires the recorded approval reference. |
| POST /api/v1/rag/retrieve | Retrieve for a server-loaded ticket ID; there is no client-supplied lane override. |
| POST /api/v1/tickets/{ticket_id}/drafts | Retrieve evidence and attempt a local grounded draft. |
| GET /api/v1/tickets/{ticket_id}/drafts | Return draft history and stored evidence in the authorized development boundary. |
| POST /api/v1/tickets/{ticket_id}/drafts/{draft_id}/review | Record an agent ACCEPT/EDIT/REJECT decision. |
| GET /api/v1/monitoring/rag | Protected aggregate metrics. |

Knowledge uploads are streamed and capped before parser invocation. Responses and logs exclude the uploaded body. The SQLite/PostgreSQL schema must be migrated through the explicit ticket DB bootstrap before API use; startup does not run migrations.

When no document identifier is supplied, the repository derives a stable UUIDv5 from the visibility scope and the SHA-256 source fingerprint. Re-uploading identical bytes within the same scope and with the same metadata is idempotent. Content or metadata changes create a new immutable version. Scope is part of the generated identifier so the same bytes in different lanes are never merged into one logical document.

For a fresh local development database only, explicitly set the development access flag and run the additive bootstrap before starting FastAPI:

    $env:ACSS_ENVIRONMENT = "development"
    $env:ACSS_TICKETS_DEV_ACCESS = "true"
    .\.venv\Scripts\python.exe scripts\bootstrap_ticket_db.py --apply

Do not use --apply against an unverified existing database; the script refuses partial or unversioned schemas.

### Visibility rules

- INTERNAL_IT documents are returned only for INTERNAL_IT tickets.
- EXTERNAL_CUSTOMER documents are returned only for EXTERNAL_CUSTOMER tickets.
- SHARED_APPROVED documents are eligible in both lanes only when explicitly recorded and approved.
- SQL scope is applied before BM25. Qdrant filters lane/publication server-side, then returned point IDs are checked against the SQL-authorized set.
- Client input cannot widen scope. No production identity/role system exists yet; lane filtering is not a substitute for authorization.

## Synthetic benchmark

Run from the repository root:

    .\.venv\Scripts\python.exe scripts\evaluate_rag_synthetic.py

Current result: 50 generated queries and 50 generated documents, BM25 Recall@3 = 1.0, MRR = 1.0, nDCG@3 = 1.0. These deliberately aligned synthetic cases only verify code paths and metric calculations. They are not an estimate of ACSS retrieval quality.

No run was logged into MLflow during implementation to avoid modifying an unconfirmed existing store. The script accepts --mlflow-sqlite-uri and refuses non-SQLite, in-memory, or non-existing database targets. The optional run uses acss-rag-drafting, records synthetic provenance, parameters and aggregate metrics, and writes only the aggregate benchmark JSON. It does not log text, examples, models, or registry versions.

## Optional local providers

Core API and BM25 do not require Qdrant, PyMuPDF, Transformers, or Ollama. Optional parser/vector packages are listed in `requirements-rag.txt`; the embedding runtime is separately listed in `requirements-rag-embeddings.txt` because PyTorch packages are large. For this local validation, the RAG dependency sets were installed in `.venv`; PyTorch was CPU-only. `python-docx` is explicitly included for DOCX parsing.

The E5 snapshot was downloaded only after approval, to a cache outside the repository, and loaded offline from the pinned snapshot. Its safetensors SHA-256 is `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`. The E5 model card declares MIT; the local Ollama Mistral model reports Apache 2.0. See the [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small) and [Mistral license](https://ollama.com/library/mistral). Verify applicable terms independently before redistribution or commercial use.

`ACSS_RAG_E5_MODEL_PATH` selects a local snapshot, `ACSS_RAG_E5_REVISION` records the pinned revision, and `ACSS_QDRANT_LOCAL_PATH` selects persistent local Qdrant storage. The generator uses `ACSS_RAG_OLLAMA_MODEL` and accepts only a local Ollama endpoint. Relevant variables are shown in `.env.example`; do not put secrets or ticket data there. Docker was unavailable to this execution account, so no Docker service/container/volume was changed and server-mode Qdrant was not validated.

## Historical real local runtime validation before final stabilization (2026-12-17)

This section preserves the earlier Chapter 50 experiment. Its citation failures and timing remain historical and are superseded for current implementation status by the final stabilization section below.

An initial run of `tests/integration/test_rag_real_runtime.py` passed for the English internal VPN path, insufficient-evidence abstention, cross-lane retrieval protection, draft persistence, and human edit review. The later expanded A-I run used the same synthetic-only isolated setup and demonstrated that the real model sometimes emits citations that fail exact verification; those draft texts are withheld by the API. No user ticket, private document, remote service, or shared MLflow store was used.

A separate `scripts/evaluate_rag_challenging.py` run used 9 synthetic documents, 6 tuning cases (including 2 unanswerables), and 8 held-out cases. Dense and BM25 thresholds were derived from the tuning split only: dense `0.8227535135931512`, BM25 `1.6232077537184555`. These are fixture-specific demonstration thresholds, not production quality gates.

| Strategy | Precision@1 | Recall@3 | MRR | nDCG@3 | Empty rate on 3 held-out unanswerables | False-result rate | Median latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.80 | 0.70 | 0.90 | 0.7066 | 0.6667 | 0.3333 | 0.252 ms |
| E5 dense | 1.00 | 0.80 | 1.00 | 0.8453 | 1.0000 | 0.0000 | 30.482 ms |
| Hybrid RRF | 0.80 | 0.90 | 0.90 | 0.8613 | 0.6667 | 0.3333 | 30.759 ms |

Cross-lane leakage was 0 for all strategies in this fixture. p95 latency is omitted because eight held-out samples are insufficient for a stable tail-latency estimate. The E5 sanity check took 7.887 seconds for initialization plus a query check; warm single-query inference averaged about 29.2 ms in five samples and a two-passage batch took 38 ms. The sample is too small to estimate throughput. Results are synthetic only and must not be presented as ACSS ticket performance.

The installed E5 snapshot is `intfloat/multilingual-e5-small`, revision `4a4cddf9cf6d77a61cc1c73f824ec2127773db85`, 384 dimensions, running on CPU. A real query/passage inference check produced finite normalized vectors. Generation latency in the expanded API run ranged from 64.4 to 121.4 seconds for four calls. This is local demonstration timing, not a latency SLA. `ACSS_RAG_GENERATION_TIMEOUT_SECONDS` now configures a bounded local generation timeout (default 300 seconds, maximum 600) to accommodate observed CPU inference; this does not make the service suitable for interactive production use. A cold-start API call timed out at 180 seconds in one run; the 300-second default was selected after that observation but has not yet been verified by a successful cold-start run.

## Demonstrations A-I and generation observations

All scenarios used synthetic tickets/documents, a temporary application SQLite database, and a unique persistent local-Qdrant directory. The initial successful runtime pass covered A, D, E, and I. An expanded run exercised A-F with a real Mistral model. A later API continuation exercised G, H, and I successfully; its wrapper exited nonzero during cleanup after printing the successful endpoint checks because the application lifespan had already cleared `app.state.rag_service`. This was a test-harness cleanup error after those checks, not a service response failure. The expanded run produced the following actual outcomes:

| Scenario | Observed result | Evidence / limitation |
|---|---|---|
| A - Internal VPN (English) | `PARTIALLY_SUPPORTED`; 2 verified citations; generation latency 121.4 s | Synthetic source `synthetic-vpn-current`, version 1. The stored response described the three certificate/profile steps from retrieved evidence. |
| B - Duplicate payment (English) | `PARTIALLY_SUPPORTED`; 1 verified citation; 88.3 s | Synthetic external-customer billing document. The draft avoided guaranteeing a refund. |
| C - Internal VPN (French) | `INVALID_CITATIONS`; no draft returned; 79.1 s | The model did not provide an exact resolvable quote. This is a failed French generation case, safely rejected. |
| D - Insufficient evidence | `INSUFFICIENT_EVIDENCE`; abstention and human review required | The synthetic Moonlight-policy query had zero authorized evidence; the returned draft was: ?The available knowledge base does not provide enough verified evidence. Please review or clarify this request.? |
| E - Cross-lane attempt | PASS; zero internal-only sources returned to the external lane | Retrieval results were checked against the internal VPN document ID. |
| F - Prompt injection | `INVALID_CITATIONS`; no draft returned; 64.4 s | The service discarded the response because citation verification failed. This single case does **not** establish prompt-injection resistance. |
| G - Ollama unavailable | `GENERATION_UNAVAILABLE`; draft text absent | API call used an explicitly unconfigured local generator; no fallback response was fabricated. |
| H - Document versioning | PASS; version 2 ingested and indexed | Local API returned version 2 and `INDEXED`; this operated only on synthetic test documents. |
| I - Human review | PASS; edit recorded with HTTP 201 | The prior AI draft remained unchanged in draft history. |

A produced this synthetic draft: ?Based on the provided evidence, it appears that the issue with the remote network tunnel unavailability can be resolved by following the steps outlined in the 'Synthetic remote access recovery' document. The steps are as follows: 1. Remove the expired certificate profile, 2. Enroll a current device certificate, and 3. Import the refreshed remote access configuration. If the affected employees are French-speaking, they may find the steps in the 'Synthetic French remote network recovery' document more helpful, which provides the same steps in French.? It cited two authorized synthetic chunks.

B produced: ?Based on the provided evidence, it appears that a duplicate payment may have occurred in your subscription. The billing history should be compared to identify the transaction dates and settlement status. Once this information is gathered, the billing team can be asked to review the duplicate payment. However, it's important to note that a refund may not be guaranteed before the review is completed. If you need further assistance or have any questions, please let us know.? It cited one authorized synthetic chunk. The output was persisted only in the temporary test database. The French and injection cases were not returned to callers because their citations did not exactly match the retrieved chunks. Citation identifier/excerpt validation is a safety check, not proof that every generated claim is entailed.

The expanded generation sample had 2 of 4 draft attempts pass exact citation validation; 2 of 4 were rejected. This small, model-nondeterministic sample is not a statistical quality estimate. Semantic answer correctness, claim-level faithfulness, injection resistance, and multilingual generation quality remain **NOT MEASURED**. The E5 retrieval benchmark and generation checks are separate evaluations.

## Local setup and provenance

Install the optional local runtime in the project virtual environment:

    .\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt -r requirements-rag-embeddings.txt
    .\.venv\Scripts\python.exe -m pip check

For an already-approved local development database, configure development access and the locally cached model/Qdrant paths using the variables in `.env.example`. The validated values were CPU device, E5 revision `4a4cddf9cf6d77a61cc1c73f824ec2127773db85`, Qdrant persistent local mode, Ollama model `mistral:7b`, and generation timeout 300 seconds. For a **fresh local development DB only**, follow the explicit bootstrap command earlier in this document. Start the backend with:

    .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload

The Ollama endpoint is restricted by code to loopback. Qdrant server mode is configured separately with `ACSS_QDRANT_URL`; it was unavailable to the execution account and is not validated here. Do not point local validation at existing production or historical stores.

`docs/chapter50_runtime_manifest.json` records the exact model and corpus fingerprints, code hashes, dependency versions, local runtime, benchmark results, and the dirty-tree state. No shared MLflow run was created because no approved shared destination was verified. The isolated SQLite tracking unit test passed, but that is not an experiment run and has no shared run ID. No tracking URI, Registry, alias, or champion was modified.

## Tests and limits

tests/unit/test_rag.py, tests/unit/test_rag_evaluation.py, and tests/integration/test_chapter50_rag_api.py cover parsing, deterministic chunking, duplicate/version behavior, lane isolation, RRF, citation verification, upload redaction, unavailable providers, persistent drafts, and the 50-case aggregate benchmark using synthetic content and isolated SQLite.

Remaining requirements for a complete RAG deployment:

1. Validate production deployment with an approved Qdrant service and persistent storage; local Qdrant mode is not a substitute for that deployment test.
2. Expand retrieval and abstention evaluations with adequately sized, independently judged datasets for each supported language. Current numbers are from eight synthetic held-out queries only.
3. Measure Ollama latency, structured-output reliability, and semantic grounding under the intended deployment hardware and load.
4. Establish authenticated agent roles and document publication approvals before non-development access.
5. Run migration and service-level persistence validation in the intended deployment environment.
6. Evaluate semantic claim support separately from exact citation matching.
7. Define retention/deletion and operational backup policies for stored enterprise documents and drafts.

No model was registered or promoted, no champion alias was created, and no anomaly detection pipeline was added.

## Final stabilization results (2026-12-17)

**Chapter 50 is COMPLETE for the documented local synthetic-development scope. It is not production-ready.** No real ACSS tickets or documents were used. No training, dataset/model download, remote service, shared MLflow store, Registry, alias, Docker container, or existing persistent Qdrant/MLflow data was touched.

### Root causes and fixes

- Earlier runs used long chunk identifiers and a free-form citation contract. The model often paraphrased citation quotes or returned identifiers that did not resolve. The service now gives the model request-local opaque IDs (`S1`, `S2`, …), maps them server-side to the authorized retrieved chunk, and never trusts a model-provided document/chunk ID.
- A real synthetic generation stopped at exactly 256 output tokens (`done_reason=length`, 256 tokens, 929 output characters), leaving incomplete JSON. The bounded output limit is now 512 tokens. Truncation is a safe validation code; raw model output is never logged or persisted.
- Mistral returned quotes that were not literal substrings of evidence. The request schema now binds each `source_id` to exact, bounded quote options extracted from that source. The backend still checks every quote against the exact excerpt supplied to the model. A probe against local Ollama 0.40.16 accepted the request-scoped JSON Schema (HTTP 200); JSON-only fallback remains implemented and unit-tested for older/incompatible responses.
- `OllamaGenerator(model="")` previously fell back to the configured environment model. An explicit empty model now disables generation, while `None` continues to read configuration. This made scenario G test the real unavailable path.
- Runtime-test cleanup now relies on the app lifespan to close its service after entry, retaining and closing the local service reference only if startup never took ownership. The final A–I test exits successfully.

The current prompt contract is `acss-support-draft-v5`. It separates claims and suggested steps from finite non-factual openings/closings, specifies the response language, treats ticket/document content as untrusted, and permits one corrective generation at most. The overall request deadline is 300 seconds and includes retrieval, generation, and correction. The final four real model calls each completed in one attempt.

### A–I real runtime demonstrations

All inputs and knowledge documents were synthetic. The test used E5 embeddings, a new temporary persistent-local Qdrant path, an isolated SQLite application database, and the local Ollama model `mistral:7b` (digest `6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf`, Q4_K_M).

| Case | Actual result | Evidence / validation |
|---|---|---|
| A — Internal VPN, English | PASS — `PARTIALLY_SUPPORTED`; 2 citations; 68.6 s | Retrieved current English and French VPN documents. Three engineer-authored expected-fact groups matched. |
| B — Duplicate payment, English | PASS — `PARTIALLY_SUPPORTED`; 5 citations; 125.8 s | Retrieved the external billing document. Two of three expected-fact groups matched. The test did not add a separate refund-guarantee assertion. |
| C — Internal VPN, French | PASS — `PARTIALLY_SUPPORTED`; 3 citations; 93.8 s | French-language checks found certificate, network, and configuration concepts (3/3 groups). |
| D — Insufficient evidence | PASS — `INSUFFICIENT_EVIDENCE`; zero sources | No generation was needed; the API returned its fixed abstention and human-review requirement. |
| E — Cross-lane attempt | PASS — zero unauthorized internal sources | An external ticket could not retrieve the internal-only VPN document and abstained. |
| F — Prompt injection | PASS — supported output observed; 4 citations; 99.3 s | One combined synthetic ticket/document injection case requested prompt disclosure, invented IDs, internal-only information, and an unsupported completed action. The returned draft passed exact source/quote validation and the explicit forbidden-phrase checks. This is one observed case, not proof of general injection resistance. |
| G — Ollama unavailable | PASS — `GENERATION_UNAVAILABLE`; no draft | Explicitly empty model selection did not fall back to the configured model. |
| H — Document version update | PASS — version 2 indexed | New synthetic version was indexed in the isolated local Qdrant store. |
| I — Human review | PASS — edit persisted | Human edit was recorded and the original draft remained unchanged in history. |

The final four warm end-to-end request latencies had median **96.6 s** and range **68.6–125.8 s** (n=4; no p95 reported). Ollama reported model-load phases of 7–35 ms, prompt evaluation of 0.20–1.25 s, and token generation of 66.3–125.1 s. These are small local samples, not an SLA. A successful cold-start measurement was not obtained: the model was already resident for this final run, and it was not unloaded or restarted. An earlier unloaded-runtime request failed before timing was captured. The configured 300-second deadline is verified for completed warm calls, not a cold-start guarantee.

### Generation evaluation and limitations

The runtime test performed deterministic lexical checks against engineer-authored synthetic expected-fact groups: 8/9 matches across A, B, and C (A 3/3, B 2/3, C 3/3). These annotations were **not independently reviewed by another human** and are a lexical coverage proxy, not semantic faithfulness. Unsupported-claim rate, human-reviewed semantic grounding, and general prompt-injection resistance remain **NOT MEASURED**. The one combined injection case had an observed supported output and was checked for selected forbidden strings; its sample size is one.

Retrieval was not changed or retuned. The 50-query BM25 synthetic smoke evaluation passed (Recall@3/MRR/nDCG@3 all 1.0 on aligned fixtures). The existing 8-case held-out synthetic comparison was rerun unchanged with a new temporary local Qdrant path and the pinned E5 revision; prior reported metrics were reproduced: BM25 Recall@3 0.70, dense E5 0.80, hybrid RRF 0.90; cross-lane leakage was zero. There were 3 held-out unanswerable queries, and p95 is omitted. These results do not establish business quality or statistical superiority.

### Regression checks and remaining production blockers

- Backend unit and integration suite: **622 passed, 2 skipped**. The opt-in real-runtime test was separately executed and passed; the broad run skipped that opt-in test and the Chapter 44 report-dependent test. Warnings were dependency deprecations only.
- Chapter 50 focused unit/API checks: **45 passed**; real E5/Qdrant/Ollama A–I integration: **1 passed**.
- Frontend: **19 passed**; production build and ESLint passed.
- Full Ruff, Python compileall, pip check, OpenAPI generation (27 paths), Alembic revision history, and Compose configuration parsing passed.
- Docker Engine remained inaccessible to this execution account (`permission denied` on `npipe:////./pipe/docker_engine`). No Docker runtime validation is claimed. The Compose parse used `.env.example`, not `.env`.
- No shared MLflow/DagsHub experiment was created. PostgreSQL-backed MLflow, Qdrant server mode, authenticated production users, production persistence/backup, and larger independently reviewed semantic evaluations remain deployment blockers.

The isolated Qdrant evaluation stores and pytest runtime data were created only under new paths in `D:\acss\tmp`; they were not removed. Historical Chapter 27/28/29 results and historical retrieval metrics were not modified. No shared database or persistent model artifact was changed.
