import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

from evals.metrics import evaluate_plan
from evidence_forge.errors import LLMError
from evidence_forge.fallback_plan import create_fallback_plan
from evidence_forge.schemas import ResearchRequest

if TYPE_CHECKING:
    from evidence_forge.planner import ResearchPlanner


DATASET_PATH = Path(__file__).with_name("dataset.json")


def run_evals(planner: "ResearchPlanner", dataset: list[dict] | None = None) -> list[dict]:
    if dataset is None:
        dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    results = []

    for case in dataset:
        request = ResearchRequest(
            question=case["question"]
        )

        expectations = {
            "expected_aspects": case["expected_aspects"],
            "max_tasks": case["max_tasks"],
        }

        baseline = evaluate_plan(
            create_fallback_plan(request),
            **expectations,
        )

        try:
            planning_result = planner.generate(request)

        except LLMError as exc:
            results.append({
                "id": case["id"],
                "method": "error",
                "error": type(exc).__name__,
                "baseline": baseline,
                "candidate": None,
            })
            continue

        candidate = evaluate_plan(
            planning_result.plan,
            **expectations,
        )
        
        results.append({
            "id": case["id"],
            "method": planning_result.method,
            "fallback_reason": planning_result.fallback_reason,
            "model": planning_result.model,
            "baseline": baseline,
            "candidate": candidate,
            "latency_ms": planning_result.latency_ms,
            "prompt_tokens": planning_result.prompt_tokens,
            "completion_tokens": planning_result.completion_tokens,
            "plan": planning_result.plan.model_dump(mode="json"),
        })

    return results

def summarize(results: list[dict]) -> dict:
    total = len(results)

    if total == 0:
        raise ValueError("Evaluation dataset is empty")

    successful = [
        row for row in results
        if row["candidate"] is not None
    ]

    llm_generated = [
        row for row in successful
        if row["method"] == "llm"
    ]

    return {
        "total_cases": total,
        "successful_cases": len(successful),
        "failed_cases": total - len(successful),

        "llm_generation_rate": len(llm_generated) / total,

        "fallback_rate": sum(
            row["method"] == "fallback"
            for row in results
        ) / total,

        "baseline_coverage": mean(
            row["baseline"]["coverage"]
            for row in results
        ),

        "system_coverage": sum(
            row["candidate"]["coverage"]
            for row in successful
        ) / total,

        "valid_plan_rate": sum(
            row["candidate"]["valid"]
            for row in successful
        ) / total,

        "task_limit_pass_rate": sum(
            row["candidate"]["task_limit_passed"]
            for row in successful
        ) / total,
    }
    
    
def save_recording(report: dict, output_dir: Path) -> Path:
    """Keep a named recording as well as the latest results.json."""
    recordings_dir = output_dir / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    recording_path = recordings_dir / f"evaluation-{timestamp}.json"
    payload = json.dumps(report, indent=2)
    with recording_path.open("x", encoding="utf-8") as recording:
        recording.write(payload)
    (output_dir / "results.json").write_text(payload, encoding="utf-8")
    return recording_path


def main():
    from dotenv import load_dotenv
    from groq import Groq

    from evidence_forge.llm import GroqLLMClient
    from evidence_forge.planner import ResearchPlanner

    load_dotenv()

    llm = GroqLLMClient(
        client=Groq(
            timeout=15.0,
            max_retries=2,
        ),
        model="openai/gpt-oss-20b",
    )

    planner = ResearchPlanner(llm)

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results = run_evals(planner, dataset)
    summary = summarize(results)

    report = {
        "dataset": dataset,
        "summary": summary,
        "cases": results,
    }

    recording_path = save_recording(report, Path(__file__).parent)

    print(json.dumps(summary, indent=2))
    print(f"Recording saved to {recording_path}")


if __name__ == "__main__":
    main()
