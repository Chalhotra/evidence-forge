"""Aggregate saved workflow evidence and print a deterministic research report.

From the repository root:
    PYTHONPATH=src .venv/bin/python -m evidence_forge.scratch.scratch_aggregate_evidence

Optionally supply another recording path as the first argument. No API calls
are made. Detailed logs are written beside the input as .aggregate.log; the
report JSON is printed to stdout.
"""

import argparse
import json
import logging
from pathlib import Path

from pydantic import TypeAdapter

from evidence_forge.reporting import (
    ReportEvidence,
    aggregate_evidence,
    build_deterministic_report,
)
from evidence_forge.states import ResearchState

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECORDING = (
    ROOT / "src" / "evals" / "recordings" / "workflow" / "bm25-vs-dense-retrieval.json"
)
logger = logging.getLogger(__name__)


def check(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(description)
    logger.info("PASS | %s", description)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="?", default=DEFAULT_RECORDING)
    args = parser.parse_args()
    log_path = args.recording.with_suffix(".aggregate.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )

    try:
        logger.info("Loading recording: %s", args.recording.resolve())
        recording = json.loads(args.recording.read_text(encoding="utf-8"))
        logger.info(
            "Recording | kind=%s started_at=%s model=%s",
            recording["kind"],
            recording["started_at"],
            recording["model"],
        )
        state_adapter = TypeAdapter(ResearchState)
        state = state_adapter.validate_json(json.dumps(recording["state"]))
        original_state = state_adapter.dump_json(state)
        logger.info(
            "Input workflow state:\n%s",
            state_adapter.dump_json(state, indent=2).decode(),
        )
        logger.info(
            "Workflow | question=%r status=%s llm_calls=%d errors=%s",
            state.question,
            state.status,
            state.llm_calls,
            state.errors,
        )
        for task in state.tasks:
            logger.info(
                "Task %s | facet=%r status=%s passages=%d claims=%d "
                "verified=%d errors=%s",
                task.task_id,
                task.task.facet,
                task.status,
                len(task.passages),
                len(task.claims),
                len(task.verified_claims),
                task.errors,
            )

        report_evidence = aggregate_evidence(state)
        report_json = TypeAdapter(ReportEvidence).dump_json(report_evidence, indent=2)
        logger.info("Aggregated evidence:\n%s", report_json.decode())
        check(
            report_evidence.question == state.question, "Research question is preserved"
        )
        check(
            len(report_evidence.task_evidence) == len(state.tasks),
            "Every task has an evidence group",
        )
        check(
            list(report_evidence.evidence_by_id.values())
            == [claim for task in state.tasks for claim in task.verified_claims],
            "All verified claims are retained in order, with their citations",
        )
        referenced_ids = [
            key for group in report_evidence.task_evidence for key in group.evidence_ids
        ]
        check(
            len(referenced_ids) == len(set(referenced_ids))
            and set(referenced_ids) == set(report_evidence.evidence_by_id),
            "Evidence IDs are unique, all references resolve, and no evidence is orphaned",
        )
        for task, group in zip(state.tasks, report_evidence.task_evidence, strict=True):
            check(
                group.title == task.task.facet and group.question == task.task.question,
                f"Task {task.task_id}: facet and question are preserved",
            )
            check(
                [report_evidence.evidence_by_id[key] for key in group.evidence_ids]
                == task.verified_claims,
                f"Task {task.task_id}: group contains exactly its verified claims",
            )
            logger.info("Group %s | evidence_ids=%s", group.task_id, group.evidence_ids)

        check(
            state_adapter.dump_json(state) == original_state,
            "Aggregation does not mutate the recorded workflow state",
        )
        empty = aggregate_evidence(ResearchState(question=state.question))
        check(
            empty.question == state.question
            and empty.task_evidence == []
            and empty.evidence_by_id == {},
            "A workflow without tasks produces empty groups and evidence",
        )
        logger.info(
            "All checks passed | groups=%d evidence=%d log=%s",
            len(report_evidence.task_evidence),
            len(report_evidence.evidence_by_id),
            log_path.resolve(),
        )

        report = build_deterministic_report(
            report_evidence,
            status=state.status,
        )
        logger.info(
            "Deterministic report built | status=%s sections=%d evidence=%d",
            report.status,
            len(report.sections),
            len(report.evidence),
        )
        print(f"Question: {report.question}")
        print(f"Status: {report.status}")

        for section in report.sections:
            print(f"\n{section.title}")

            if not section.sentences:
                print("Insufficient evidence.")
                continue

            for sentence in section.sentences:
                citations = ", ".join(sentence.evidence_ids)
                print(f"- {sentence.text} [{citations}]")
    except Exception:
        logger.exception("Evidence aggregation or report building failed")
        raise


if __name__ == "__main__":
    main()
