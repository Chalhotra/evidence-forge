"""Record one research case and compare both report writers on its saved evidence."""

import argparse
import json
import os
import subprocess
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from pydantic import TypeAdapter

from evals.report_dataset import (
    ReportEvalCase,
    ReportEvalDataset,
    validate_report_dataset,
)
from evals.report_metrics import score_report
from evidence_forge.chunker import chunk_document
from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.config import (
    MAX_COMPLETION_TOKENS_PER_LLM_CALL,
    MAX_LLM_CALLS,
    MAX_PASSAGES_PER_TASK,
    MAX_RESEARCH_TASKS,
)
from evidence_forge.generator import ClaimGenerator
from evidence_forge.ingestion import content_hash, load_documents
from evidence_forge.llm import GroqLLMClient
from evidence_forge.planner import ResearchPlanner
from evidence_forge.prompts import (
    CLAIM_GENERATION_PROMPT,
    CLAIM_SUPPORT_PROMPT,
    RESEARCH_PLANNING_PROMPT,
)
from evidence_forge.render_markdown import render_markdown
from evidence_forge.reporting import (
    REPORT_SYNTHESIS_PROMPT,
    ReportWriter,
    aggregate_evidence,
    build_deterministic_report,
    generate_report,
)
from evidence_forge.retriever import BM25Retriever
from evidence_forge.schemas import Document, ResearchReport
from evidence_forge.states import ResearchState
from evidence_forge.tracing import TraceEvent
from evidence_forge.workflow import ResearchWorkflow

STATE_ADAPTER = TypeAdapter(ResearchState)
SCHEMA_VERSION = 1


def has_execution_error(state: ResearchState) -> bool:
    return bool(
        state.errors
        or state.llm_blocked
        or not state.tasks
        or any(task.errors for task in state.tasks)
        or any(event.outcome == "failed" for event in state.run_trace.events)
    )


def run_case(
    case: ReportEvalCase,
    workflow: ResearchWorkflow,
    writer: ReportWriter,
    verifier: ClaimVerifier,
) -> tuple[dict[str, Any], ResearchState]:
    """Run research and report generation, retaining the state for evaluation."""
    start = perf_counter()

    state = workflow.run(question=case.question)
    report = generate_report(state=state, writer=writer, verifier=verifier)

    latency_ms = (perf_counter() - start) * 1000

    record = {
        "case_id": case.case_id,
        "research_status": state.status,
        "llm_calls": state.llm_calls,
        "latency_ms": latency_ms,
        "execution_error": has_execution_error(state),
        "report": report.model_dump(mode="json"),
    }

    return record, state


def score_record(
    record: dict[str, Any],
    case: ReportEvalCase,
    documents_by_id: dict[str, Document],
) -> dict[str, Any]:
    if record["case_id"] != case.case_id:
        raise ValueError("Evaluation case mismatch.")

    report = ResearchReport.model_validate(record["report"])

    metrics = score_report(
        report,
        case,
        documents_by_id,
    )

    return {
        "case_id": case.case_id,
        "metrics": metrics,
        "llm_calls": record["llm_calls"],
        "latency_ms": record["latency_ms"],
        "execution_error": record["execution_error"],
    }


def build_review_template(
    report: ResearchReport, case: ReportEvalCase
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "claims": [
            {
                "statement": sentence.text,
                "evidence_ids": sentence.evidence_ids,
                "supported": None,
            }
            for section in report.sections
            for sentence in section.sentences
        ],
        "facts": [
            {
                "statement": fact,
                "covered": None,
            }
            for fact in case.expected_facts
        ],
        "missing_aspects": [
            {
                "aspect": aspect,
                "acknowledged": None,
            }
            for aspect in case.missing_aspects
        ],
    }


def token_usage(events: list[TraceEvent]) -> dict[str, dict[str, int]]:
    calls = [event for event in events if event.llm_call is not None]
    return {
        field: {
            "known_tokens": sum(count for count in counts if count is not None),
            "calls_without_usage": counts.count(None),
        }
        for field, counts in (
            ("prompt_tokens", [call.prompt_tokens for call in calls]),
            ("completion_tokens", [call.completion_tokens for call in calls]),
        )
    }


def compare_reports(
    state: ResearchState,
    case: ReportEvalCase,
    documents_by_id: dict[str, Document],
    writer: ReportWriter,
    verifier: ClaimVerifier,
) -> dict[str, Any]:
    start = perf_counter()
    deterministic = build_deterministic_report(
        aggregate_evidence(state), status=state.status
    )
    deterministic_ms = (perf_counter() - start) * 1000

    # The report workflow appends trace events and increments the call counter.
    synthesis_state = deepcopy(state)
    start = perf_counter()
    synthesized = generate_report(synthesis_state, writer, verifier)
    synthesis_ms = (perf_counter() - start) * 1000
    trace = synthesis_state.run_trace
    synthesis_events = trace.events[len(state.run_trace.events) :]

    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": case.case_id,
        "answerability": case.answerability,
        "research_run_id": state.run_trace.run_id,
        "research_status": state.status,
        "research_execution_error": has_execution_error(state),
        "research_llm_calls": state.llm_calls,
        "arms": {
            "deterministic": {
                "method": "deterministic",
                "llm_calls": 0,
                "latency_ms": deterministic_ms,
                "token_usage": token_usage([]),
                "metrics": score_report(deterministic, case, documents_by_id),
                "report": deterministic.model_dump(mode="json"),
                "review": build_review_template(deterministic, case),
            },
            "synthesis": {
                "method": trace.report_method,
                "fallback_stage": trace.report_fallback_stage,
                "fallback_reason": trace.report_fallback_reason,
                "llm_calls": synthesis_state.llm_calls - state.llm_calls,
                "latency_ms": synthesis_ms,
                "token_usage": token_usage(synthesis_events),
                "events": [asdict(event) for event in synthesis_events],
                "metrics": score_report(synthesized, case, documents_by_id),
                "report": synthesized.model_dump(mode="json"),
                "review": build_review_template(synthesized, case),
            },
        },
    }


def record_research(
    case: ReportEvalCase, workflow: ResearchWorkflow, metadata: dict[str, Any]
) -> dict[str, Any]:
    start = perf_counter()
    state = workflow.run(question=case.question)
    state.run_trace.wall_time_ms = (perf_counter() - start) * 1000
    retrieved_ids = {p.source_id for task in state.tasks for p in task.passages}
    return {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "case_id": case.case_id,
        "state": STATE_ADAPTER.dump_python(state, mode="json"),
        "token_usage": token_usage(state.run_trace.events),
        "retrieved_chunks": {
            source_id: workflow.chunks_by_id[source_id].model_dump(
                mode="json", exclude={"text"}
            )
            for source_id in sorted(retrieved_ids)
        },
    }


def git_metadata() -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            capture_output=True,
            check=False,
            text=True,
        )
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=False, text=True
        )
    except FileNotFoundError:
        return {"git_revision": None, "git_dirty": None}
    return {
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_dirty": bool(result.stdout) if result.returncode == 0 else None,
    }


def research_recording_metadata(
    dataset: ReportEvalDataset,
    dataset_hash: str,
    model: str,
    source_version: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        **(git_metadata() if source_version is None else source_version),
        "dataset_version": dataset.version,
        "dataset_hash": dataset_hash,
        "corpus_hashes": dataset.corpus_hashes,
        "model": model,
        "config": {
            "max_llm_calls": MAX_LLM_CALLS,
            "max_research_tasks": MAX_RESEARCH_TASKS,
            "max_passages_per_task": MAX_PASSAGES_PER_TASK,
            "max_completion_tokens_per_llm_call": MAX_COMPLETION_TOKENS_PER_LLM_CALL,
        },
        "prompt_hashes": {
            "planning": content_hash(RESEARCH_PLANNING_PROMPT),
            "extraction": content_hash(CLAIM_GENERATION_PROMPT),
            "verification": content_hash(CLAIM_SUPPORT_PROMPT),
        },
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", help="Case ID in the report eval dataset")
    parser.add_argument("--out-dir", required=True, type=Path, help="New run directory")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).with_name("report_dataset.json")
    )
    parser.add_argument("--research-in", type=Path, help="Reuse a saved research.json")
    args = parser.parse_args()

    try:
        dataset_text = args.dataset.read_text(encoding="utf-8")
        dataset = ReportEvalDataset.model_validate_json(dataset_text)
        documents = load_documents(args.corpus)
        validate_report_dataset(dataset, documents)
        documents_by_id = {document.document_id: document for document in documents}
        case = next(
            (case for case in dataset.cases if case.case_id == args.case_id), None
        )
        if case is None:
            raise ValueError(f"Unknown case ID {args.case_id!r}")
        dataset_hash = content_hash(dataset_text)
        recording = None
        if args.research_in is not None:
            recording = json.loads(args.research_in.read_text(encoding="utf-8"))
            if (
                not isinstance(recording, dict)
                or recording.get("schema_version") != SCHEMA_VERSION
                or recording.get("case_id") != case.case_id
                or recording.get("dataset_hash") != dataset_hash
            ):
                raise ValueError("Saved research does not match this dataset and case.")
            state = STATE_ADAPTER.validate_python(recording["state"])
            if state.question != case.question:
                raise ValueError("Saved research question does not match this case.")

        load_dotenv()
        model = os.environ.get("LLM_MODEL")
        api_key = os.environ.get("GROQ_API_KEY")
        if not model or not api_key:
            raise ValueError("Set GROQ_API_KEY and LLM_MODEL to run the experiment.")
        source_version = git_metadata()
        args.out_dir.mkdir(parents=True)

        with Groq(api_key=api_key, timeout=15.0, max_retries=2) as provider:
            llm = GroqLLMClient(client=provider, model=model)
            verifier = ClaimVerifier(llm)
            if recording is None:
                chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
                workflow = ResearchWorkflow(
                    planner=ResearchPlanner(llm),
                    retriever=BM25Retriever(chunks),
                    verifier=verifier,
                    generator=ClaimGenerator(llm),
                    chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
                    documents_by_id=documents_by_id,
                )
                recording = record_research(
                    case,
                    workflow,
                    research_recording_metadata(
                        dataset, dataset_hash, model, source_version
                    ),
                )

            research_path = args.out_dir / "research.json"
            write_json(research_path, recording)
            state = STATE_ADAPTER.validate_json(
                json.dumps(recording["state"], ensure_ascii=False)
            )
            result = compare_reports(
                state, case, documents_by_id, ReportWriter(llm), verifier
            )

        result.update(
            source_version,
            synthesis_model=model,
            synthesis_prompt_hash=content_hash(REPORT_SYNTHESIS_PROMPT),
            verification_prompt_hash=content_hash(CLAIM_SUPPORT_PROMPT),
        )
        write_json(args.out_dir / "comparison.json", result)
        for arm_name, arm in result["arms"].items():
            report = ResearchReport.model_validate(arm["report"])
            (args.out_dir / f"{arm_name}.md").write_text(
                render_markdown(report), encoding="utf-8"
            )
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Report comparison failed: {exc}\n")

    print(f"Saved research and reports in {args.out_dir}")


if __name__ == "__main__":
    main()
