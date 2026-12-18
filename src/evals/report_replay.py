"""Score a deterministic report built from a saved research workflow."""

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from evals.report_dataset import (
    ReportEvalCase,
    ReportEvalDataset,
    validate_report_dataset,
)
from evals.report_metrics import score_report
from evidence_forge.ingestion import content_hash
from evidence_forge.reporting import aggregate_evidence, build_deterministic_report
from evidence_forge.schemas import Document, ResearchReport
from evidence_forge.states import ResearchState


def score_case(
    report: ResearchReport,
    case: ReportEvalCase,
    documents_by_id: dict[str, Document],
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "question": case.question,
        "answerability": case.answerability,
        "has_sentences": any(section.sentences for section in report.sections),
        "metrics": score_report(report, case, documents_by_id),
    }


def replay_report(
    recording: dict[str, Any], dataset: ReportEvalDataset
) -> dict[str, Any]:
    if (
        recording.get("kind") != "live_workflow_run"
        or recording.get("schema_version") != 1
    ):
        raise ValueError("Expected a version 1 workflow recording.")

    state = TypeAdapter(ResearchState).validate_python(recording["state"])
    documents = TypeAdapter(list[Document]).validate_python(recording["documents"])
    if any(content_hash(doc.text) != doc.content_hash for doc in documents):
        raise ValueError("Recorded document text does not match its content hash.")
    validate_report_dataset(dataset, documents)
    documents_by_id = {doc.document_id: doc for doc in documents}

    cases_by_question = {case.question: case for case in dataset.cases}
    expected_questions = {state.question, *(task.task.question for task in state.tasks)}
    if (
        len(cases_by_question) != len(dataset.cases)
        or cases_by_question.keys() != expected_questions
    ):
        raise ValueError(
            "Expected one label for the report question and each task question."
        )

    report = build_deterministic_report(aggregate_evidence(state), status=state.status)
    task_results = []
    for task, section in zip(state.tasks, report.sections, strict=True):
        case = cases_by_question[task.task.question]
        section_report = ResearchReport(
            question=case.question,
            status=report.status,
            sections=[section],
            evidence=report.evidence,
        )
        task_results.append(
            {
                "task_id": section.task_id,
                "title": section.title,
                **score_case(section_report, case, documents_by_id),
            }
        )

    return {
        "mode": "deterministic_replay",
        "llm_calls": 0,
        "dataset_version": dataset.version,
        "recorded_research": {
            "started_at": recording["started_at"],
            "model": recording["model"],
            "status": state.status,
            "llm_calls": state.llm_calls,
            "latency_ms": recording["latency_ms"],
        },
        "report_case": score_case(
            report, cases_by_question[state.question], documents_by_id
        ),
        "task_cases": task_results,
        "report": report.model_dump(mode="json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Saved research workflow JSON")
    parser.add_argument("dataset", type=Path, help="Labels for the recorded questions")
    args = parser.parse_args()

    try:
        recording = json.loads(args.recording.read_text(encoding="utf-8"))
        dataset = ReportEvalDataset.model_validate_json(
            args.dataset.read_text(encoding="utf-8")
        )
        result = replay_report(recording, dataset)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Report replay failed: {exc}\n")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
