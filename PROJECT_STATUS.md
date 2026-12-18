# EvidenceForge — Project Status

Last updated: 2026-12-09
Current checkpoint: End of Day 2; ready for Day 3 retrieval work.
Status basis: User-confirmed completion through Day 2 milestone 5 and the multi-passage refactor. Final documentation, baseline preservation and Git/quality checks are not independently confirmed. This handoff reflects the mentoring conversation, not an inspection of the repository.

## Goal and scope

Build a demonstrable evidence-grounded research agent within the first 10 days of a 45-day AI engineering sprint. Given a research question and document corpus, decompose the question, retrieve relevant evidence, extract and verify claims, and produce a report with traceable citations. Prioritize reliability, measurable quality, practical engineering and a portfolio-ready demo.

Primary reference: https://aiengineeringfromscratch.com/projects/research-report-agent
The implementation is an independent Python adaptation, not a copy of the course repository.

## Stack and conventions

- Python package under `src/evidence_forge/`.
- uv for dependencies, environments and execution; commit pyproject.toml and uv.lock.
- Groq Python SDK, model `openai/gpt-oss-20b`.
- Pydantic strict schemas; reject extra fields and blank required strings.
- pytest for deterministic tests, Ruff for linting and formatting.
- Standard-library logging, dataclasses, protocols and dependency injection.
- No LangChain/LangGraph, vector database, or frontend framework required at this stage.
- Keep API credentials in .env; never commit secrets or sensitive recordings.

## Day 1 — LLM infrastructure (implemented)

- Established Groq integration and grounded claim extraction prompts.
- Defined Passage, ClaimRequest, Claim and ClaimResponse schemas.
- Implemented generic LLMClient protocol and LLMResult[T], carrying data, model, latency_ms, prompt_tokens and completion_tokens.
- GroqLLMClient supplies the response model's JSON schema in strict structured-output mode and validates the returned content locally.
- Adapter checks missing choices, empty output and finish reason; translates expected provider failures into application exceptions.
- LLMError hierarchy: LLMUnavailableError, LLMRequestError, LLMOutputError.
- SDK timeout configured at 15 seconds and max_retries=2 in the proposed implementation; verify actual settings locally.
- ClaimGenerator uses injected LLMClient and build_claim_messages.
- Mocked unit tests, basic logging, reproducible dependencies and Ruff checks were part of the day-one checkpoint.

## Day 2 — Planning, orchestration and evaluations (implemented)

### Milestones

- [x] 1. Task decomposition and research planning schemas.
- [x] 2. LLM-powered ResearchPlanner and planning prompt.
- [x] 3. Deterministic validation and fallback.
- [x] 4. Stateful research workflow and bounded execution.
- [x] Intermediate refactor: multi-passage extraction per task.
- [x] 5. Planner evaluation harness.
- [ ] 6. Final checkpoint: confirm saved evaluation baseline, final checks and commit.

### Research planning contracts

- ResearchRequest(question)
- ResearchTask(facet, question, search_query)
- ResearchPlan(tasks: list[ResearchTask])
- PlanningResult(plan, method, fallback_reason, model, latency_ms, prompt_tokens, completion_tokens)
- ResearchPlanner.plan(request) -> PlanningResult; method is llm or fallback.
- validate_plan enforces 1–5 tasks and rejects duplicate search queries after casefolding and whitespace normalization.
- Recoverable provider/output failures or invalid plans trigger a deterministic fallback containing one task using the original question.
- Permanent provider request failures propagate; do not catch arbitrary programming errors.
- Metadata from rejected model plans is retained when available; unavailable usage is unknown, not zero.

### Orchestration contracts

- Retriever.search(query: str, limit: int) -> list[Passage].
- StaticRetriever is a temporary test double that ignores the query.
- ResearchWorkflow.run(question) -> ResearchState, with per-task TaskState records, retrieved passages, extracted claims, errors and execution statuses.
- Logical LLM calls are counted before invocation, including failed attempts. SDK retries are not counted separately.
- Proposed limits: MAX_RESEARCH_TASKS=5, MAX_PASSAGES_PER_TASK=3, MAX_LLM_CALLS=10.
- Recoverable task failures allow other tasks to continue; permanent request failures skip subsequent LLM-dependent tasks.
- Empty retrieval requires no extraction call. Successful execution with zero claims does not establish evidence sufficiency.

### Important architectural correction: extraction per task

The original implementation extracted claims separately for each passage. This was refactored after the user identified the cost/latency and cross-source reasoning trade-offs.

Current intended contract:

- ClaimRequest(question, passages: list[Passage]); list nonempty, source IDs unique within the request.
- ClaimGenerator receives all retrieved passages for one task in a single structured request.
- Claim(statement, source_id, quote) remains a single-source atomic claim with a verbatim quotation.
- Preserve relevant conflicting evidence; avoid combining multiple sources into one unsupported atomic claim.
- Later report synthesis combines verified claims with multiple citations.
- With five tasks and three passages each, extraction plus planning falls from 16 logical calls to at most 6 (excluding retries, verification and synthesis).
- Trade-off: larger context and task-level failure isolation. Token-aware batching can be introduced if needed.

### Evaluation harness

- Separate JSON dataset of questions, expected aspect keywords and per-case task limits.
- Deterministic plan validity, task-count checks and keyword coverage scoring.
- Compare the LLM-powered planner and original-question fallback on the same cases.
- Count failed cases in aggregate denominators; distinguish fallback rate and LLM generation rate.
- Record outputs and metadata, and replay fixed plans without calling Groq.
- Keyword coverage is only a proxy: repeating the question can score well; semantic neutrality, relevance and retrieval effectiveness need stronger evaluation.
- No actual evaluation scores or test counts are recorded here because none were supplied.

## Architecture at this checkpoint

```mermaid
flowchart TD
    A[Research question] --> B[Research planner]
    B --> C{Plan valid?}
    C -->|Yes| E[Research workflow]
    C -->|Recoverable failure| D[Fallback plan]
    D --> E
    E --> F[StaticRetriever]
    F --> G[Passages per task]
    G --> H[Claim generator]
    H --> I[Research state]
```

Expected modules (actual paths/names should be checked against the repository): schemas.py, prompts.py, llm.py, errors.py, generator.py, config.py, planner.py, plan_validation.py, fallback.py, state.py, retriever.py, workflow.py, main.py, tests/, evals/.

## Next: Day 3 — Retrieval and RAG

1. Model original documents and passage provenance. Distinguish document IDs from unique passage IDs; preserve source paths and exact character offsets relative to original decoded text. Decide how existing source_id maps to passage identity without breaking attribution.
2. Ingest a small local Markdown/text corpus reproducibly. Handle empty or malformed input appropriately.
3. Implement chunking that preserves source text and offsets; test boundary and overlap behaviour.
4. Understand lexical retrieval, tokenization, TF-IDF and BM25 mathematics; use an established BM25 library rather than reimplementing the ranking algorithm for production.
5. Implement a BM25Retriever behind the existing Retriever protocol and replace StaticRetriever in the real workflow.
6. Establish a retrieval gold dataset and measure Precision@K, Recall@K and MRR; test integration with the multi-passage claim extractor.

Day 3 completion target: a real corpus can be ingested, searched and used by the existing workflow to generate source-attributed claims. Retrieval quality is measured against labeled examples.

## Remaining project work

- Exact quotation and source-reference verification; distinguish quote existence from claim entailment.
- Evidence sufficiency, conflicting sources and report synthesis with traceable citations.
- End-to-end evaluation, regression tests, latency/token/cost awareness and useful traces.
- Backend API, simple AI-assisted UI, deployment, README and demo.
- Dense/hybrid retrieval, reranking, persistence and concurrency only when justified by the MVP and measured needs.

## Final Day 2 checks

Run from the local repository:

```bash
uv sync --locked
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

Preserve the measured planner baseline (dataset version, prompt version, model, date, Git revision and actual results). Review Git changes and commit only intended files after verifying secrets are excluded.

## Mentoring handoff

Continue one small, testable milestone at a time. Explain what, why, execution flow, trade-offs and failure modes before implementation. Verify syllabus links before assigning reading; classify depth and avoid repeated theory. Use uv consistently. Prefer independent exercises for core concepts and established libraries for routine work. Keep the actual repository authoritative whenever it differs from this handoff.

## Day 3 — Retrieval and Evidence Extraction

### Implemented

- Local Markdown and text document ingestion.
- Stable document IDs and SHA-256 content hashes.
- Sentence-level chunking with exact character offsets.
- Lexical tokenization.
- In-memory BM25 retrieval using bm25s.
- Integration with the existing ResearchWorkflow.
- Configurable CLI research question and corpus path.
- Retrieval integration tests.
- Labelled retrieval evaluation dataset.
- Precision@K, Recall@K, MRR and abstention metrics.
- Timestamped evaluation recordings and corpus hashes.

### Architectural decisions

- Use sentence-level chunking as the initial baseline.
- Preserve the existing Retriever protocol.
- Map chunk_id to Passage.source_id.
- Keep original source text and provenance metadata.
- Build the retrieval index once per application run.
- Evaluate retrieval independently of LLM inference.
- Label relevant source evidence instead of chunk IDs.

### Known limitations

- Regex-based sentence splitting is imperfect.
- Some sentences depend on surrounding context.
- Lexical retrieval cannot reliably handle semantic paraphrases.
- BM25 scores are not calibrated relevance probabilities.
- Indexes are rebuilt in memory for each CLI invocation.
- Generated claims are not independently verified.
- Evaluation dataset is small.

### Next

- Deterministic citation verification.
- Source provenance resolution.
- Claim support verification.
- Verified evidence for report synthesis.

## Day 4 — Citation and Claim Verification

### Implemented

- Deterministic citation verification.
- Exact quotation and source identifier validation.
- Evidence provenance resolution.
- Absolute quotation offsets and source content hashes.
- Structured semantic verification schemas.
- Batched LLM-based claim support verification.
- Verification response identifier validation.
- Workflow-level verification enforcement.
- Fail-closed claim acceptance.
- Updated execution budgets and terminal states.
- Adversarial verification evaluation dataset.
- Deterministic lexical verification baseline.
- Verification evaluation metrics and recordings.

### Architectural decisions

- Perform deterministic checks before LLM verification.
- Verify multiple claims in one call per research task.
- Evaluate support against the exact cited quotation.
- Preserve original claims and all verification verdicts.
- Expose only verified_claims to report generation.
- Limit research execution to 11 logical LLM calls.

### Known limitations

- Semantic verification remains probabilistic.
- Generator and verifier use the same model.
- Short quotations may lack sufficient context.
- Source authenticity does not establish source reliability.
- Verified claims do not establish complete question coverage.
- Final report synthesis has not yet been implemented.
- Verification evaluation dataset is small.

### Next

- Report and section schemas.
- Deterministic grounded report generation.
- LLM-assisted report synthesis.
- Final report verification.
- Markdown export.

## Day 5 — Report Synthesis and Verification

### Implemented

- Structured report and draft schemas
- Evidence aggregation with report-local identifiers
- Deterministic report generation
- Whole-report LLM synthesis
- Structural draft validation
- Semantic verification using original quotations
- Deterministic fallback
- Markdown and JSON export

### Architectural decisions

- Application-controlled evidence ledger
- Preserve research tasks without sufficient evidence
- Reuse the existing semantic verifier
- Whole-report fallback for the MVP
- Centralized execution budget in MAX_LLM_CALLS
- Separate structured data from presentation

### Known limitations

- Semantic verification remains probabilistic
- Report completeness is not yet quantitatively evaluated
- Limited corpus and lexical retrieval
- No persistent execution traces
- No API or web interface yet

# EvidenceForge — Project Status

**Last updated:** 2026-12-15  
**Current checkpoint:** End of Day 5 — core research-to-report pipeline implemented; ready for a repository audit and Day 6 evaluation/observability.  
**Status basis:** User-supplied current project-status file, confirmed development milestones from the mentoring conversation, and relevant Notion sprint/writeup pages. This is a handoff, **not an independent inspection of the latest code or test results**. No measured scores or test counts were supplied; verify them in the repository. Some Day 5 tests are specifically listed as pending review in Notion.

## 1. Project goal and reference plan

EvidenceForge is project 1 of a 45-day AI engineering sprint. Within the first ten study days, build a useful, demonstrable evidence-grounded research application: accept a document corpus and a question, plan research, retrieve relevant passages, extract and verify claims, produce a structured report with traceable citations and explicitly identify insufficient evidence. Ship a tested, measurable MVP with a browser interface, reproducible deployment/demo, and interview-ready documentation.

**Primary technical reference:** [AI Engineering from Scratch — Research Report Agent](https://aiengineeringfromscratch.com/projects/research-report-agent), [official reference repository](https://github.com/rohitg00/ai-engineering-from-scratch). Refer to the actual corresponding project stage, lesson and reference code before each new milestone for **rough direction, a simple implementation/evaluation baseline, and the intended learning objectives**. Do not copy its code/stack or force one-to-one fidelity; EvidenceForge is an independent Python adaptation. Keep our already-working choices and use the course to inform, not override, a justified design. Verify references rather than guessing.

**Planning reference:** [AI Sprint](https://app.notion.com/p/42e3ba507e7a801682aadd8d3e5ac942), [Daily Development To-Dos](https://app.notion.com/p/42e3ba507e7a80898e9fc298aba282e2), [Lessons by Project](https://app.notion.com/p/42e3ba507e7a80a58b55c78f236d5f3b), and [MVP Acceptance & Optional Backlog](https://app.notion.com/p/42e3ba507e7a80a28542c0be00a1e28a). Relevant open decisions are documented in [Day 4 Writeup](https://app.notion.com/p/4333ba507e7a805688ffd9f27587f7f6) and [Day 5 Writeup](https://app.notion.com/p/4363ba507e7a8016939dc23759b008e2). Consult Notion read-only; if access is unavailable, request the relevant pasted sections. Reconcile checkpoints by actual deliverables, not calendar dates: some verification work was done ahead of the original Notion schedule, so do not restart it. Preserve acceptance criteria and unresolved items.

## 2. Stack and conventions

- Python package under `src/evidence_forge/`; confirm actual module paths and symbols before changes.
- `uv` for environment, dependencies, locking, and execution; maintain `pyproject.toml` and `uv.lock`.
- Groq SDK, GPT-OSS-20B (`openai/gpt-oss-20b`; confirm current config), provider-independent `LLMClient` protocol and `LLMResult[T]`.
- Pydantic `StrictModel` for established structured contracts (strict validation, extra fields forbidden, blank required strings rejected); internal state/aggregation dataclasses.
- `bm25s` for in-memory lexical retrieval. pytest, Ruff, standard-library logging, dependency injection, deterministic fakes/replay.
- Central configuration in the existing `config.py`. Reuse `MAX_LLM_CALLS` and existing limits, not another hard-coded cap/default argument. Keep API credentials out of logs, Git, evaluation records and public artifacts.
- No agent framework, vector database, or frontend framework required for the MVP. Do not change stack or add abstractions without concrete need and agreement.

## 3. Implementation through Day 5

| Day | Main outcome                                                                                                    | Status                                                            |
| --- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| 1   | LLM integration, structured output and provider error handling                                                  | Implemented per user checkpoint                                   |
| 2   | Planner, bounded research workflow, batched multi-passage extraction, planner evaluation                        | Implemented; baseline/quality checks to verify                    |
| 3   | Local ingestion, sentence-level provenance, BM25 retrieval and labeled retrieval evaluation                     | Implemented per supplied status                                   |
| 4   | Citation resolution, batched semantic support verification, workflow gates and adversarial evaluation           | Implemented per supplied status                                   |
| 5   | Evidence aggregation, deterministic and model-based report writing, verification/fallback, Markdown/JSON export | Implemented per supplied status; verify pending tests/integration |

### Day 1 — LLM infrastructure

- Groq-backed model integration and grounded claim-extraction prompts; `Passage`, `ClaimRequest`, `Claim`, `ClaimResponse` schemas.
- Generic `LLMClient.generate(messages, response_model) -> LLMResult[T]`; metadata includes `data`, model, latency in milliseconds, prompt tokens and completion tokens. Reuse this boundary for all model-dependent components.
- Provider adapter supplies structured JSON schema, validates returned content locally, checks missing choices/empty output/finish reason, and translates expected provider failures into `LLMUnavailableError`, `LLMRequestError`, and `LLMOutputError` under the established error hierarchy. Check actual timeout and retry configuration (15 s and two retries were previously proposed, not independently verified).
- `ClaimGenerator` receives the injected client and uses the existing message builder. Mocked unit tests, logging, dependency lock, Ruff.

### Day 2 — Planning and orchestration

- `ResearchRequest(question)`, `ResearchTask(facet, question, search_query)`, `ResearchPlan(tasks)`, `PlanningResult` with plan/method/fallback reason plus usage metadata when available. Verify the actual planner method (old proposal called it `plan`; the Day 4 Notion integration fixture calls `generate`) rather than reinventing the interface.
- Validate 1–5 tasks and duplicate normalized search queries. Recoverable provider/output failures or invalid model plans trigger a single-task deterministic original-question fallback. Permanent model request errors follow existing stop behavior; do not hide programming failures with broad catches.
- `Retriever.search(query, limit) -> list[Passage]`; `StaticRetriever` remains a test double, real workflow now uses BM25. `ResearchWorkflow.run(question) -> ResearchState` stores per-task passages, claims, verdicts, verified evidence, errors and statuses. Preserve partial results; no extraction call on empty retrieval.
- **Important user-directed refactor:** `ClaimRequest(question, passages: list[Passage])` now supplies multiple passages for the task in one request. Individual `Claim(statement, source_id, quote)` remains atomic, attributed to one passage with a verbatim quote. Preserve relevant conflicting evidence. For five tasks, three passages/task, planning + extraction needs at most six logical calls rather than sixteen in the original per-passage design (architectural upper-bound comparison, not measured performance).
- Planner eval: labeled JSON questions/aspect keywords/task limits, deterministic plan-validation and keyword-coverage metrics, LLM vs fallback comparisons, output and metadata recording/replay. Count failures in denominators, distinguish fallback from LLM generation; keyword coverage is a proxy, not proof of useful planning. Verify saved baseline, actual results and test status in the checkout. Do not overwrite prior recordings.

### Day 3 — Retrieval and evidence extraction

Implemented local text/Markdown ingestion, stable document IDs and content hashes, sentence-level chunking with exact original character offsets, lexical tokenization, in-memory BM25 with `bm25s`, existing workflow integration, configurable CLI question/corpus path, retrieval integration tests and labeled evaluation (Precision@K, Recall@K, MRR, abstention; timestamped recordings and corpus hashes).

Important contracts and decisions:

- `Document(document_id, source_path, content_hash, text)`; relative-path ID and path, SHA-256, retain original decoded text. `Chunk(chunk_id, document_id, source_path, text, start_char, end_char)` records offsets into original text (inspect actual schema). Preserve `chunk_id` as `Passage.source_id`.
- Baseline sentence-level chunking follows the course Stage 2 direction; do not prematurely introduce sophisticated tokenization/chunking, embeddings or vector DBs. Index once per application run; `Retriever` remains provider-independent.
- Label relevant source evidence rather than fragile chunk IDs; allow multiple positives for queries when supported by the corpus. Evaluate retrieval independently from LLM inference.
- Limitations: regex sentence splitting/context loss; lexical paraphrase weakness; uncalibrated BM25 scores; in-memory index rebuilt per CLI run; small gold dataset. Weak/out-of-corpus retrieval does not justify an answer.

### Day 4 — Citation and claim verification

Implemented deterministic citation checks, exact quotation/source identifier validation, resolved provenance with original absolute quotation offsets/content hashes, structured semantic verifier, batched support checks per task, exact returned verdict ID validation, workflow-level fail-closed acceptance, terminal status/budget updates; adversarial verification dataset, lexical baseline, metrics/recordings.

Important contracts and decisions (verify names and exact field types in source):

- Citation verification checks source identity and quote containment before semantic inference. `CitationVerdict` (valid/unknown source/quote not found) and `ResolvedCitation(source_id, document_id, source_path, content_hash, quote, start_char, end_char)` preserve provenance. Existing first-occurrence policy for repeated quotes is intentional MVP behavior; revisit only if it causes measured ambiguity.
- `SupportCheck(claim_id, statement, evidence)` (evidence string), `SupportRequest(checks)`, `SupportVerdict(claim_id, status, reason)`, `SupportResponse(verdicts)`; status: supported, contradicted, insufficient evidence. `ClaimVerifier` reuses the model adapter and verifies exact ID coverage (missing, duplicate or unexpected IDs fail; reordering allowed). Use original cited text as semantic evidence.
- `VerifiedClaim(claim, citation)` represents claims passing both gates. Preserve unverified original claims and verdicts in state for traceability, but expose only `verified_claims` to reporting. Claim/source provenance is not proof of truth or full question coverage.
- Research phase worst-case budget is 11 logical calls: one planner + at most five extraction + at most five verification. Semantic verification is probabilistic, generator and verifier use the same model, quotes can lack context, evaluation dataset remains small. Preserve false-acceptance/false-rejection and baseline measurements if available; no scores claimed here.

### Day 5 — Report synthesis and verification

Implemented report/draft schemas, evidence aggregation, deterministic report generator, whole-report LLM writer, structural validation, semantic report verification on original quotes, deterministic fallback, and Markdown/JSON export. Verify actual source/test completeness during audit.

Important contracts and decisions:

- `ReportSentence(text, evidence_ids)` requires nonempty, nonblank, unique evidence IDs; `ReportSection(task_id, title, sentences)` allows empty sections; `ResearchReport(question, status, sections, evidence)` validates citation references across fields. Use the actual `StrictModel` base and existing validators. `ReportDraftSection`/`ReportDraft` are a smaller LLM response contract, not the authoritative report or evidence ledger.
- **User-selected names:** internal dataclasses `ResearchTaskEvidence(task_id, title, question, evidence_ids)` and `ReportEvidence(question, task_evidence, evidence_by_id)`. `aggregate_evidence(state)` reuses workflow task IDs (e.g. `task_001`) in reporting and assigns report-local evidence IDs (e.g. `E001`) to verified claims. Evidence IDs differ from document IDs, passage/chunk IDs, and transient `claim_id` indexes for semantic checks. Retain all task groups in original order and provenance. Do not implement unmeasured deduplication or invent competing schema/ledger classes.
- `build_deterministic_report` copies verified claim statements/citations into the structured report. This is the baseline and safe fallback, not direct verbatim extraction from original documents.
- `ReportWriter` generates a whole-report draft in one LLM call from verified statements plus original quotations. Evidence-free tasks are not sent to the writer, but always restored as empty headings with insufficient evidence in the final report. Missing tasks with evidence are failures; titles/status/ledger remain application-controlled. Task-local references deliberately constrain MVP synthesis. A valid citation ID alone does not establish support.
- `build_candidate_report` checks expected IDs, no duplicates/unknown/cross-task refs, preserves order/titles and rejects empty synthesized sections for tasks that had verified claims (MVP synthesis-abstention policy). `build_report_support_request` uses original cited quotations, possibly multiple per sentence; reuse existing `ClaimVerifier`, including exact verdict-ID validation. Reject any unsupported result. Structural pass does not mean factual support or comprehensive coverage.
- Current `generate_report` design: use whole-report deterministic fallback on generation/structural/semantic failures, blocked provider, or insufficient call budget. Reserve both synthesis and verification before calling writer; count logical attempts before invocation. Global budget agreed at Day 5: **`MAX_LLM_CALLS = 13`**, including up to 11 research, one synthesis, one semantic report verification. Check actual constant and wiring. Do not introduce a separate `max_total_llm_calls` argument. Preserve research outcome (`completed`, `partial`, `failed`, actual type to verify) versus synthesis method/fallback. SDK retries are excluded from logical count. No model call when evidence is absent.
- `render_markdown` is deterministic; inline report-local references, empty headings, overall research status, cited source paths/offsets/quotes. JSON retains structured complete evidence ledger. Display only used citations in bibliography; do not parse rendered Markdown to compute evaluation metrics. For future HTML/UI, sanitize untrusted document and model text.

### Pending verification checks explicitly recorded in the Day 5 Notion writeup

The user did not review every test at the Day 5 checkpoint. Inspect rather than duplicate:

- [ ] Candidate report restores empty task heading and preserves original section order.
- [ ] Report support request contains the original quotation(s), not model-generated claim statements.
- [ ] Reject duplicate, missing, unexpected draft task IDs; unknown and cross-task evidence references.
- [ ] Supported draft returned; unsupported/contradicted/missing semantic verdict triggers fallback.
- [ ] No LLM report call without evidence or sufficient generation+verification budget; correct logical-call counts on success, early structural rejection, verifier failure and provider failure.
- [ ] Adapter malformed JSON and timeout cases (Notion checklist item; earlier adapter likely handles them, verify existing tests).
- [ ] Confirm full suite, manual CLI end-to-end run, and saved baselines. Do not assume passing results.

## 4. Current intended architecture

```mermaid
flowchart TD
    Q[Research question] --> P[Research planner and fallback]
    P --> W[Bounded ResearchWorkflow]
    D[Text or Markdown corpus] --> I[Ingestion and sentence chunking]
    I --> R[BM25 retriever]
    W --> R
    R --> G[Passages per task]
    G --> C[ClaimGenerator]
    C --> V[Citation resolution and support verification]
    V --> S[ResearchState with verified claims]
    S --> A[Aggregate evidence]
    A --> L[ReportWriter: structured draft]
    L --> H{Structural and semantic gates pass?}
    H -->|Yes| F[ResearchReport]
    H -->|No| B[Deterministic report fallback]
    A --> B
    B --> F
    F --> M[Markdown and JSON]
```

Actual modules/call graph must be checked from the repository. Pending: persistent run traces, end-to-end eval, API, upload/presentation, deployment and release. No separate agent framework or multi-agent architecture is required.

## 5. Next: Day 6 — Evaluations and observability

First audit the repository; do not start coding or replace existing telemetry/eval infrastructure before understanding it. Reuse `LLMResult` metadata, current states/verdicts, budget counters, planner/retrieval/support recordings, eval scripts and test doubles. Follow the course's Stage 5 verification, Stage 6 publishing/tracing and Stage 7 public fixture evaluation for rough direction and baseline; adapt to our actual application and corpus. Read [Evaluation & Testing LLM Applications](https://aiengineeringfromscratch.com/learn/llm-engineering/evaluation) at MASTER depth; revisit [Verification Gates](https://aiengineeringfromscratch.com/learn/agent-engineering/verification-gates) only for gaps. Consult Notion's planned lessons and relevant verified resources as needed.

Provisional milestones, to be finalized after audit:

1. Verify Day 5 integration and pending tests; locate existing evaluation and telemetry facilities.
2. Structured execution trace and run-level metadata: stage outcomes, logical calls, latency, token usage, fallback/verification information, version/corpus references; preserve unknown values as unknown. Use the existing data structures and simple persistence; no unnecessary framework. Do not log secrets or raw private corpus contents. Cost estimates only if pricing and usage are verified.
3. Versioned end-to-end evaluation dataset: at least 20 labeled questions including multiple relevant sources/facts, missing evidence, conflicts, and deliberate corrupted drafts. Inspect official Stage 7 fixtures, but don't reuse labels that don't match EvidenceForge's corpus.
4. Metrics: source recall/Recall@5, citation/quote integrity, citation precision, human-checked claim-support precision, fact coverage, appropriate abstention, fallback/failure rates, token/call counts, timing and (if justified) cost. Explicit denominators and failures; do not allow empty reports or rejected cases to inflate scores. Preserve prior component metrics.
5. Reproducible baseline comparison: deterministic versus LLM synthesis from the same prepared evidence; a controlled one-shot LLM baseline vs the bounded pipeline. Record model, corpus/dataset hash/version, config, prompt version, Git revision, mode (replay/live), outputs, failures and measurements. Prefer offline deterministic tests; opt-in and bound live evaluations. Start with a small comparison subset if needed.
6. Review quantitative results and limitations, preserve baseline outputs, prioritize measured fixes and prepare the API integration. If required acceptance measurements need more time, finish them in early Day 7 before moving to backend.

**Trace export checkpoint.** The CLI accepts `--trace-out PATH` and writes JSON with stage timings, model usage where available, logical call count, research status, and the report method and fallback reason. Wall time covers research through Markdown rendering. Offline tests cover optional argument parsing, accepted synthesis, and semantic rejection with deterministic fallback. The offline suite passed 156 tests. Live trace measurements are pending.

**Report evaluation runner.** `evals.report_eval_runner.run_case` runs research and report generation for one labeled case and returns the serialized report, elapsed time, logical call count, and original research state. Failed trace events count as execution errors even when a fallback report is returned. The offline suite passed 164 tests, including synthesis timeout and abstention cases. Live report evaluation is pending.

**Offline replay baseline.** `evals.report_replay` scored the saved BM25 vs. dense retrieval workflow with zero new LLM calls. The one report had 4/4 valid citations and cited 3/3 labeled sources. Its four task questions expose missed dense-retrieval cost evidence, an empty application-suitability section, and a benchmark question the corpus cannot answer. The offline suite passed 165 tests.

**Single-case report ablation.** `evals.report_eval_runner` saves the research state before running the deterministic builder and gated synthesizer on its evidence. It records call usage, provenance, both reports and their citation scores. The `report_partial_001` live pilot used `openai/gpt-oss-20b`: four research calls and two synthesis-stage calls. Accepted synthesis produced the same report as deterministic assembly. Both had 1/1 valid citation, 1/1 expected source cited, and 1/2 expected facts covered by Codex review. Both marked the missing speedup measurement as insufficient evidence. The exact-search passage ranked second in both tasks, but claim extraction omitted it. Local artifacts are in `.eval-runs/report_partial_001-pilot/`. The offline suite passed 166 tests. Additional live cases and human review are pending.

**RRF report ablation.** The saved `report_single_005` run used seven research calls and two synthesis-stage calls. Both reports had 3/3 valid citations, cited 1/1 expected sources, and covered 2/3 expected facts by Codex review. Synthesis passed both gates and shortened the body from 53 to 40 words. The formula and its parameter definitions were absent from all recorded top-three results. Artifacts and completed review are in `.eval-runs/report_single_005/`.

**One-call report pilot.** `evals.one_call_report` reused the two saved plans and their exact task passages, and made one writing call per case with the recorded model. Across the two cases, verified-claim assembly covered 3/5 full facts in Codex review. Direct writing covered 0/5 full facts, including one supported but incomplete HNSW statement and one RRF output error with no report. The successful direct report had 1/1 valid citation. The verified-claim arm used 3 and 6 post-retrieval model calls, respectively. Results and review are in `.eval-runs/one-call-pilot/`. The two-pair pilot measures the post-retrieval approaches together and leaves individual step effects and repeatability open. The offline suite passed 167 tests.

### Open decisions from the user's Day 5 writeup

- Is the 12–13-call pipeline meaningfully better than one-shot generation? Compare with a one-call baseline given comparable evidence/corpus context and same model/questions where feasible. A closed-book no-corpus answer is a separate baseline; do not conflate it with traceable citations. Compare quality, fact coverage, abstention, latency/tokens/calls and costs where measurable.
- Is extracting intermediate claims then synthesizing a report justified versus direct per-task cited generation followed by deterministic assembly? Evaluate a bounded variant if useful after core baseline; retain verification. No wholesale architecture rewrite without evidence/approval.
- Can fallback be selective per failed section instead of discarding the entire draft? Measure how often whole-report fallback loses acceptable sections; consider a simple deterministic selective approach only if justified. No extra calls or complexity by default.
- Why propagate status? Inspect actual consumers, distinguish underlying research outcome and report method, simplify only if meaning is preserved.
- Are `claim_id` and `evidence_id` distinct and clear in contracts/evals? Semantic check indices are local; report evidence IDs map to authoritative verified claims and provenance.

## 6. Notion MVP acceptance — required targets, not achieved metrics

- [ ] Accept uploaded text/Markdown and question in usable browser UI.
- [ ] Generate bounded subquestions and retrieve source-linked evidence.
- [ ] Produce structured cited report using a real LLM; validate IDs and exact quotes, flag unsupported claims and insufficient evidence.
- [ ] Enforce execution limits and complete the browser-to-backend flow.
- [ ] Run **at least 20 labeled cases** and report actual **Recall@5 (target ≥ 80%)**, **citation/quote integrity (target 100%)**, and **human-checked claim-support precision (target ≥ 90%)**. Document actual counts, limits and failure cases even if a target is missed. No invented results or claims of generalization from tiny/tuned data.
- [ ] Publish reproducible demo, documentation, tests, architecture and actual evaluation results.

Checklist items above represent release acceptance; even if implementation exists, they are not checked here until the end-to-end evidence is verified. Earlier components were marked implemented in section 3 based on the user-supplied status.

## 7. Remaining roadmap (Days 6–10)

Original Notion Day 6 verification / Day 7 evaluation was partly completed ahead of schedule; the recent study-day plan is below. Reconcile milestones and deliverables with the Notion checklist at the beginning of each day, without redoing completed work or sacrificing acceptance. The course provides rough direction/reference baselines rather than a rigid implementation sequence.

| Day | Work                                                              | Completion criterion                                                                                                              |
| --- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| 6   | Evaluation and observability as above                             | Reproducible quality/usage/latency baselines, clear traces, real results or explicitly pending cases.                             |
| 7   | Complete required evaluation if needed, then FastAPI backend      | Bounded research endpoint(s), validated request/response, reports/traces and health as appropriate, offline API tests.            |
| 8   | Minimal UI and publishing                                         | Text/Markdown upload, browser research flow, clickable citations/quotes, explicit gaps/status and failures.                       |
| 9   | Docker, GitHub Actions CI, operational limits/logging, deployment | Reproducible startup, passing relevant CI checks, actual deploy or repeatable recorded demo per Notion.                           |
| 10  | Release, portfolio and interview preparation                      | README, architecture diagram, actual eval results and limitations, demo, defensible resume entry; review internship applications. |

Optional only after MVP: dense/hybrid retrieval, reranking, refined contradiction handling, per-section recovery, report comparisons, persistent history, PDF/web retrieval, streaming, elaborate UI or larger infrastructure. No default Redis, vector DB, distributed queues, MCP, autonomous agents or extra frameworks. Cut optional work rather than needlessly expanding scope. Follow [Building a Production LLM Application](https://aiengineeringfromscratch.com/learn/llm-engineering/production-app) selectively for API and production needs; verify official tooling docs as warranted.

## 8. Handoff and quality checks

Run from the actual local checkout after identifying any live/credential-dependent tests (keep regular tests offline):

```bash
uv sync --locked
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

No command has been run against the user's latest repository for this handoff. First Codex turn must read the repository and documents, inspect git state, exact contracts/config, tests/eval locations/results, relevant Notion checkpoints and reference stages. Produce an audit and a small Day 6 plan; pause before implementation. Do not assume proposed modules or code match the local version. Use the repository-specific `AGENTS.md` for mentorship, feature-first incremental work followed by tests, and repository-first design. Update this file and `LEARNING.md` as actual milestones are verified. Keep any private Notion-linked handoff documents local if the repository is public.
