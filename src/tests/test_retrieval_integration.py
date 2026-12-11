import json

from evidence_forge.chunker import chunk_document
from evidence_forge.generator import ClaimGenerator
from evidence_forge.ingestion import load_documents
from evidence_forge.llm import LLMResult
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import BM25Retriever
from evidence_forge.schemas import (
    Claim,
    ClaimResponse,
    ResearchPlan,
    ResearchTask,
)
from evidence_forge.workflow import ResearchWorkflow


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, messages, response_model):
        self.calls.append(messages)

        data = next(self.responses)

        assert isinstance(data, response_model)

        return LLMResult(
            data=data,
            model="fake-model",
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
        )


def test_workflow_with_real_retrieval(tmp_path):
    evidence = "BM25 uses term frequency saturation."

    (tmp_path / "bm25.md").write_text(
        evidence,
        encoding="utf-8",
    )

    (tmp_path / "dense.md").write_text(
        "Dense retrieval uses vector embeddings.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    chunks = [chunk for document in documents for chunk in chunk_document(document)]

    retriever = BM25Retriever(chunks)

    expected_chunk = next(chunk for chunk in chunks if chunk.document_id == "bm25.md")

    llm = FakeLLMClient(
        [
            ResearchPlan(
                tasks=[
                    ResearchTask(
                        facet="Scoring",
                        question="How does BM25 handle term frequency?",
                        search_query="BM25 term frequency saturation",
                    )
                ]
            ),
            ClaimResponse(
                claims=[
                    Claim(
                        statement=evidence,
                        source_id=expected_chunk.chunk_id,
                        quote=evidence,
                    )
                ]
            ),
        ]
    )

    workflow = ResearchWorkflow(
        planner=ResearchPlanner(llm),
        retriever=retriever,
        generator=ClaimGenerator(llm),
    )

    state = workflow.run("How does BM25 handle term frequency?")

    assert state.status == "completed"
    assert state.llm_calls == 2

    task = state.tasks[0]

    assert task.status == "completed"
    assert task.passages[0].source_id == expected_chunk.chunk_id
    assert task.passages[0].text == evidence
    assert len(task.claims) == 1
    assert task.claims[0].source_id == expected_chunk.chunk_id

    payload = json.loads(llm.calls[1][-1]["content"])

    assert payload["passages"][0] == {
        "source_id": expected_chunk.chunk_id,
        "text": evidence,
    }
