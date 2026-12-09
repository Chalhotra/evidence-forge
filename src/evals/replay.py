"""Re-score recorded plans without generating new model outputs."""

import argparse
import json
from pathlib import Path

from evals.metrics import evaluate_plan
from evals.run import summarize
from evidence_forge.fallback_plan import create_fallback_plan
from evidence_forge.schemas import ResearchPlan, ResearchRequest


def replay_recording(recording: dict) -> dict:
    dataset = recording.get("dataset")
    if dataset is None:
        raise ValueError(
            "Recording has no dataset snapshot. Run a new live evaluation "
            "to record the dataset and generated plans."
        )
    cases_by_id = {case["id"]: case for case in dataset}
    results = []
    for row in recording["cases"]:
        case = cases_by_id[row["id"]]
        expectations = {
            "expected_aspects": case["expected_aspects"],
            "max_tasks": case["max_tasks"],
        }
        baseline = evaluate_plan(
            create_fallback_plan(ResearchRequest(question=case["question"])),
            **expectations,
        )
        if row["method"] == "error":
            results.append({**row, "baseline": baseline, "candidate": None})
            continue

        recorded_plan = row.get("plan")
        if recorded_plan is None:
            raise ValueError(
                f"Case {row['id']!r} has no recorded plan. "
                "Run a new live evaluation to capture it."
            )
        plan = ResearchPlan.model_validate(recorded_plan)
        results.append(
            {
                **row,
                "baseline": baseline,
                "candidate": evaluate_plan(plan, **expectations),
            }
        )

    return {
        "dataset": dataset,
        "summary": summarize(results),
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Saved evaluation JSON")
    args = parser.parse_args()
    try:
        recording = json.loads(args.recording.read_text(encoding="utf-8"))
        report = replay_recording(recording)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    # Print the full report for comparison or redirection to a separate file.
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
