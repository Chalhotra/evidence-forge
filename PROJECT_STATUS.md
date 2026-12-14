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
