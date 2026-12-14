"""Record a live research workflow, including its inputs and model calls.

From the repository root:
    PYTHONPATH=src .venv/bin/python -m evidence_forge.scratch.scratch_workflow_run

Requires GROQ_API_KEY and LLM_MODEL in the environment or .env.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, TypeAdapter

from evidence_forge.chunker import chunk_document
from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.config import MAX_LLM_CALLS, MAX_PASSAGES_PER_TASK
from evidence_forge.generator import ClaimGenerator
from evidence_forge.ingestion import load_documents
from evidence_forge.llm import GroqLLMClient, LLMResult
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import BM25Retriever
from evidence_forge.states import ResearchState
from evidence_forge.workflow import ResearchWorkflow

QUESTION = "Compare BM25 and dense retrieval."
ROOT = Path(__file__).resolve().parents[3]
RECORDING = (
    ROOT / "src" / "evals" / "recordings" / "workflow" / "bm25-vs-dense-retrieval.json"
)
logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class RecordingLLMClient:
    def __init__(self, client: GroqLLMClient):
        self.client = client
        self.calls: list[dict] = []

    def generate(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> LLMResult[T]:
        call = {
            "call_id": len(self.calls) + 1,
            "response_model": response_model.__name__,
            "messages": messages,
        }
        self.calls.append(call)
        logger.info("LLM call %s | schema=%s", call["call_id"], response_model.__name__)
        start = time.perf_counter()
        try:
            result = self.client.generate(messages, response_model)
        except Exception as exc:
            call.update(
                error={"type": type(exc).__name__, "message": str(exc)},
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            logger.exception("LLM call %s failed", call["call_id"])
            raise
        call.update(
            response=result.data.model_dump(mode="json"),
            model=result.model,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
        return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    load_dotenv(ROOT / ".env")
    for variable in ("GROQ_API_KEY", "LLM_MODEL"):
        if not os.environ.get(variable):
            raise SystemExit(f"Set {variable} in your environment or .env.")
    if RECORDING.exists():
        raise SystemExit(
            f"Recording already exists; move it before rerunning: {RECORDING}"
        )

    documents = load_documents(ROOT / "corpus")
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    if not chunks:
        raise SystemExit("Corpus contains no usable chunks.")
    logger.info("Question: %s", QUESTION)
    logger.info("Corpus loaded | documents=%d chunks=%d", len(documents), len(chunks))
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    with Groq(
        api_key=os.environ["GROQ_API_KEY"], timeout=15.0, max_retries=2
    ) as provider:
        llm = RecordingLLMClient(GroqLLMClient(provider, os.environ["LLM_MODEL"]))
        workflow = ResearchWorkflow(
            planner=ResearchPlanner(llm),
            retriever=BM25Retriever(chunks),
            verifier=ClaimVerifier(llm),
            generator=ClaimGenerator(llm),
            chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
            documents_by_id={document.document_id: document for document in documents},
        )
        state = workflow.run(QUESTION)

    recording = {
        "schema_version": 1,
        "kind": "live_workflow_run",
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "latency_ms": (time.perf_counter() - start) * 1000,
        "model": os.environ["LLM_MODEL"],
        "config": {
            "max_llm_calls": MAX_LLM_CALLS,
            "max_passages_per_task": MAX_PASSAGES_PER_TASK,
        },
        "documents": [document.model_dump(mode="json") for document in documents],
        "chunks": [chunk.model_dump(mode="json") for chunk in chunks],
        "calls": llm.calls,
        "state": TypeAdapter(ResearchState).dump_python(state, mode="json"),
    }
    RECORDING.parent.mkdir(parents=True, exist_ok=True)
    with RECORDING.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(recording, indent=2) + "\n")
    logger.info("Recording saved: %s", RECORDING)
    logger.info(
        "Workflow finished | status=%s tasks=%d llm_calls=%d verified_claims=%d",
        state.status,
        len(state.tasks),
        state.llm_calls,
        sum(len(task.verified_claims) for task in state.tasks),
    )
    for task in state.tasks:
        logger.info(
            "Task %s | status=%s passages=%d claims=%d verified=%d errors=%s",
            task.task_id,
            task.status,
            len(task.passages),
            len(task.claims),
            len(task.verified_claims),
            task.errors,
        )


if __name__ == "__main__":
    main()
