# EvidenceForge

EvidenceForge answers questions about uploaded text and Markdown documents. It verifies claims against the sources and shows the exact quote and its location for each citation. If the sources leave a gap, the report shows that gap.

## Run locally

You need Python 3.11, [uv](https://docs.astral.sh/uv/), and a Groq API key.

1. Run `uv sync --locked`.
2. Copy `.env.example` to `.env`.
3. Set `GROQ_API_KEY` in `.env`. The example sets `LLM_MODEL` to `openai/gpt-oss-20b`.
4. Run `uv run --locked uvicorn evidence_forge.web:app`.
5. Open [the local demo](http://127.0.0.1:8000).
6. Choose **Try an example** or add your own files.
7. Run research and select a citation to see its quote.

The app accepts up to four UTF-8 `.txt` or `.md` files. Each file can use up to 16 KiB. The combined limit is 48 KiB. The question limit is 500 characters. The question and selected passages go to the model provider. The app keeps uploads in memory for the request.

## Architecture

```mermaid
flowchart LR
    A[Browser: question and files] --> B[FastAPI validates input]
    B --> C[LLM plans up to five tasks]
    C --> D[BM25 retrieves up to three passages per task]
    D --> E[LLM extracts claims by task]
    E --> F[Exact quote and source check]
    F --> G[LLM checks claim support]
    G --> H[Deterministic report assembly]
    H --> I[Browser: report and source quotes]
```

- **Bound the work.** The workflow makes up to 11 logical model calls on the web path. The shared configuration allows 13 calls for runs that also use synthesis and its support check. SDK retries are separate HTTP attempts.
- **Check quotes and meaning.** The application validates the source ID and exact character offsets in code. The model then checks whether the quote supports the claim.
- **Keep evidence when a step fails.** The browser shows verified partial results when available. It uses distinct messages for provider failures and insufficient verified evidence.
- **Assemble the web report in code.** The browser uses the verified claims directly. The CLI and evaluation tools also support gated LLM synthesis.

## Evaluation

We replayed the deterministic writer on 20 labeled questions from five documents. The dataset lists expected facts, evidence spans, and aspects that the corpus cannot answer. We checked quote integrity in code. A separate assistant review scored the content against the labels.

| Measure | Observed result |
| --- | ---: |
| First-pass research runs without an execution error | 19/20 |
| Research runs without an execution error in the selected set after one retry | 20/20 |
| Citation and exact quote integrity | 44/44 |
| Expected sources cited | 22/23 |
| Exact labeled evidence spans cited | 22/53 |
| Expected facts fully covered | 15/39 |
| Clean abstentions on unanswerable questions | 4/4 |
| Mean BM25 Recall@5 on a separate set of 103 answerable queries | 81.8% |

The paired report test gave both writers the same saved research state in two cases. Each writer covered **3/5** expected facts and kept **4/4** valid citations. Synthesis shortened the RRF report from 53 to 40 body words. It left the other report identical. Synthesis used two extra calls per report and took 1.118 s and 18.579 s. Deterministic assembly took less than 0.2 ms in both cases.

## Limitations

- The report dataset is small. The measured results apply to this corpus and these questions.
- The BM25 benchmark measures retrieval on direct queries. The web workflow uses three results for each planned task. Nine of the 13 missing facts first failed to reach the saved passages under the review rubric.
- An exact quote can have the right source and still fail to support the claim. Human-checked support precision remains pending.
- The public demo allows one run at a time and up to 12 starts per hour. These limits apply to one process and reset on restart.

## Checks

The [research entry point](src/evidence_forge/research.py) accepts documents and a model client. The [FastAPI backend](src/evidence_forge/web/api.py) handles HTTP requests and serves the [browser files](src/evidence_forge/web/static/). Evaluation tools and replay fixtures live in [`src/evals/`](src/evals/). Offline tests live in [`tests/`](tests/).

Run the same offline checks as CI.

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The `/health` route reports whether the app can serve requests and whether the model is configured. It makes zero provider calls. The public demo link is pending deployment.

The [Dockerfile](Dockerfile) and [Render blueprint](render.yaml) are deployment drafts. The container build and hosting checks are pending.

## CLI and evaluation tools

Run a report against a local directory.

```bash
uv run --locked evidence-forge "What do these sources say about retrieval?" \
  --corpus corpus --trace-out traces/run.json
```

Replay the checked-in report example with zero model calls.

```bash
uv run --locked python -m evals.report_replay \
  src/evals/recordings/workflow/bm25-vs-dense-retrieval.json \
  src/evals/recordings/workflow/bm25-vs-dense-retrieval.eval-cases.json
```

`uv run --locked python -m evals.run` records a live planner evaluation. `uv run --locked python -m evals.replay RECORDING.json` scores a saved plan without using Groq. The local evaluation corpus and newer research recordings stay outside Git. [Report labels](src/evals/report_dataset.json)
