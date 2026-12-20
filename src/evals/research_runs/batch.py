"""Save one research snapshot per unfinished report eval case."""

import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter
from typing import Any

from dotenv import load_dotenv
from groq import DefaultHttpxClient, Groq

from evals.report_dataset import (
    ReportEvalCase,
    ReportEvalDataset,
    validate_report_dataset,
)
from evals.report_eval_runner import (
    SCHEMA_VERSION,
    STATE_ADAPTER,
    has_execution_error,
    record_research,
    research_recording_metadata,
    write_json,
)
from evals.research_runs.pacing import RequestPacer
from evidence_forge.chunker import chunk_document
from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.generator import ClaimGenerator
from evidence_forge.ingestion import content_hash, load_documents
from evidence_forge.llm import GroqLLMClient
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import BM25Retriever
from evidence_forge.workflow import ResearchWorkflow


def find_completed_cases(
    root: Path, dataset: ReportEvalDataset, dataset_hash: str
) -> dict[str, Path]:
    questions = {case.case_id: case.question for case in dataset.cases}
    completed: dict[str, Path] = {}
    for path in sorted(root.rglob("research.json")):
        recording = json.loads(path.read_text(encoding="utf-8"))
        case_id = recording.get("case_id")
        if (
            case_id not in questions
            or recording.get("schema_version") != SCHEMA_VERSION
            or recording.get("dataset_hash") != dataset_hash
            or recording.get("corpus_hashes") != dataset.corpus_hashes
        ):
            continue
        state = STATE_ADAPTER.validate_python(recording["state"])
        if (
            state.question == questions[case_id]
            and state.status in {"completed", "partial", "failed"}
            and not {401, 403}.intersection(recording.get("provider_http_statuses", []))
        ):
            completed.setdefault(case_id, path)
    return completed


def run_batch(
    cases: list[ReportEvalCase],
    workflow: ResearchWorkflow,
    pacer: RequestPacer,
    metadata: dict[str, Any],
    out_dir: Path,
    completed: dict[str, Path],
) -> dict[str, Any]:
    start = perf_counter()
    saved: list[dict[str, Any]] = []
    try:
        for number, case in enumerate(cases, start=1):
            call_start = len(pacer.request_times)
            status_start = len(pacer.response_statuses)
            recording = record_research(case, workflow, metadata)
            http_attempts = len(pacer.request_times) - call_start
            statuses = pacer.response_statuses[status_start:]
            recording.update(
                provider_http_attempts=http_attempts,
                provider_http_statuses=statuses,
                request_minimum_interval_seconds=pacer.interval_seconds,
            )
            state = STATE_ADAPTER.validate_python(recording["state"])
            destination = out_dir / case.case_id / "research.json"
            destination.parent.mkdir()
            temporary = destination.with_suffix(".tmp")
            write_json(temporary, recording)
            temporary.replace(destination)

            row = {
                "case_id": case.case_id,
                "path": str(destination),
                "status": state.status,
                "logical_llm_calls": state.llm_calls,
                "provider_http_attempts": http_attempts,
                "provider_http_statuses": statuses,
                "verified_claims": sum(
                    len(task.verified_claims) for task in state.tasks
                ),
                "execution_error": has_execution_error(state),
            }
            saved.append(row)
            print(
                f"[{number}/{len(cases)}] {case.case_id} saved "
                f"({state.status}, {state.llm_calls} logical calls, "
                f"{row['verified_claims']} verified claims)",
                flush=True,
            )
            if {401, 403}.intersection(statuses):
                break
    finally:
        elapsed = perf_counter() - start
        intervals = [
            later - earlier
            for earlier, later in zip(pacer.request_times, pacer.request_times[1:])
        ]
        summary = {
            "dataset_hash": metadata["dataset_hash"],
            "dataset_version": metadata["dataset_version"],
            "model": metadata["model"],
            "reused_cases": {case_id: str(path) for case_id, path in completed.items()},
            "saved_cases": saved,
            "pending_cases": [case.case_id for case in cases[len(saved) :]],
            "logical_llm_calls": sum(row["logical_llm_calls"] for row in saved),
            "provider_http_attempts": len(pacer.request_times),
            "request_minimum_interval_seconds": pacer.interval_seconds,
            "minimum_observed_request_gap_seconds": min(intervals, default=None),
            "wall_time_seconds": elapsed,
        }
        write_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", required=True, type=Path, help="New batch directory"
    )
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "report_dataset.json",
    )
    parser.add_argument("--existing-root", type=Path, default=Path(".eval-runs"))
    parser.add_argument(
        "--dry-run", action="store_true", help="List cases without calling Groq"
    )
    args = parser.parse_args()

    try:
        dataset_text = args.dataset.read_text(encoding="utf-8")
        dataset = ReportEvalDataset.model_validate_json(dataset_text)
        documents = load_documents(args.corpus)
        validate_report_dataset(dataset, documents)
        dataset_hash = content_hash(dataset_text)
        completed = find_completed_cases(args.existing_root, dataset, dataset_hash)
        cases = [case for case in dataset.cases if case.case_id not in completed]
        print(f"{len(completed)} saved cases, {len(cases)} remaining.", flush=True)
        if args.dry_run or not cases:
            for case in cases:
                print(case.case_id)
            return
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", case.case_id) for case in cases):
            raise ValueError("Case IDs must be safe directory names.")
        load_dotenv()
        model = os.environ.get("LLM_MODEL")
        api_key = os.environ.get("GROQ_API_KEY")
        if not model or not api_key:
            raise ValueError("Set GROQ_API_KEY and LLM_MODEL to record live research.")
        metadata = research_recording_metadata(dataset, dataset_hash, model)
        chunks = [chunk for document in documents for chunk in chunk_document(document)]
        retriever = BM25Retriever(chunks)
        pacer = RequestPacer()
        args.out_dir.mkdir(parents=True)
        with Groq(
            api_key=api_key,
            timeout=15.0,
            max_retries=2,
            http_client=DefaultHttpxClient(
                event_hooks={
                    "request": [pacer.before_request],
                    "response": [pacer.after_response],
                }
            ),
        ) as provider:
            llm = GroqLLMClient(client=provider, model=model)
            workflow = ResearchWorkflow(
                planner=ResearchPlanner(llm),
                retriever=retriever,
                verifier=ClaimVerifier(llm),
                generator=ClaimGenerator(llm),
                chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
                documents_by_id={
                    document.document_id: document for document in documents
                },
            )
            summary = run_batch(
                cases, workflow, pacer, metadata, args.out_dir, completed
            )
        if summary["pending_cases"]:
            parser.exit(
                1, "Provider rejected authentication or access. See summary.json.\n"
            )
        print(f"Saved batch summary to {args.out_dir / 'summary.json'}", flush=True)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Batch recording failed: {exc}\n")


if __name__ == "__main__":
    main()
