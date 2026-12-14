# Evidence Forge

Scratch scripts live in `src/evidence_forge/scratch/`. Their saved workflow
recording lives in `src/evals/recordings/workflow/bm25-vs-dense-retrieval.json`;
the aggregation and report-writing scripts load it by default. Generated logs,
aggregation JSON, latest evaluation results, and timestamped evaluation
recordings are ignored by Git.

Run a live planner evaluation from the repository root (requires `GROQ_API_KEY`
in your environment or `.env`):

```bash
PYTHONPATH=src .venv/bin/python -m evals.run
```

Each run saves the generated plans, a dataset snapshot, scores, and generation
metadata to `src/evals/results.json`. It also keeps a separate recording named
`src/evals/recordings/evaluation-<UTC timestamp>.json` so later runs do not
overwrite the recording.

Replay a saved recording without calling Groq or requiring an API key:

```bash
PYTHONPATH=src .venv/bin/python -m evals.replay src/evals/results.json
```

You can pass a named recording instead of `results.json`. Replay prints the full
report; save it separately to compare it with the original:

```bash
PYTHONPATH=src .venv/bin/python -m evals.replay src/evals/recordings/evaluation-<timestamp>.json > /tmp/replayed-results.json
```

Replay reconstructs each plan with `ResearchPlan.model_validate()` and runs the
current `evaluate_plan()` against it using the saved dataset. It recalculates
baseline scores too. Original model, timing, and token metadata describe the
recorded generation; replay does not measure new generation performance.
Generation errors remain failed cases because there is no plan to evaluate.

Use replay to check scoring and validation changes against fixed outputs. Use
live evaluation to measure whether a changed prompt produces better plans.

The original results are preserved in
`src/evals/recordings/legacy-results-before-plan-recording.json`. They contain
scores but no plans or dataset snapshot, so they cannot be replayed. Run a new
live evaluation to create the first replayable recording.
