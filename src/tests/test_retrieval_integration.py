import json

from evidence_forge.chunker import chunk_document
from evidence_forge.claim_verifier import ClaimVerifier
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
    SupportResponse,
    SupportVerdict,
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
            SupportResponse(
                verdicts=[
                    SupportVerdict(
                        claim_id=0,
                        status="supported",
                        reason="The source explicitly supports the claim.",
                    )
                ]
            ),
        ]
    )

    workflow = ResearchWorkflow(
        planner=ResearchPlanner(llm),
        retriever=retriever,
        generator=ClaimGenerator(llm),
        verifier=ClaimVerifier(llm),
        chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
        documents_by_id={document.document_id: document for document in documents},
    )

    state = workflow.run("How does BM25 handle term frequency?")

    assert state.status == "completed"
    assert state.llm_calls == 3
    assert len(llm.calls) == 3

    task = state.tasks[0]

    assert task.status == "completed"
    assert task.passages[0].source_id == expected_chunk.chunk_id
    assert task.passages[0].text == evidence
    assert len(task.claims) == 1
    assert task.claims[0].source_id == expected_chunk.chunk_id
    assert len(task.verified_claims) == 1
    assert task.verified_claims[0].claim == task.claims[0]

    payload = json.loads(llm.calls[1][-1]["content"])

    assert payload["passages"][0] == {
        "source_id": expected_chunk.chunk_id,
        "text": evidence,
    }


def test_workflow_filters_invalid_citation_before_semantic_verification(tmp_path):
    evidence = "BM25 does not require neural embeddings."
    (tmp_path / "bm25.md").write_text(
        "Overview.\n" + evidence,
        encoding="utf-8",
    )
    (tmp_path / "dense.md").write_text(
        "Dense retrieval uses vector embeddings.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    chunk = next(chunk for chunk in chunks if chunk.text == evidence)
    documents_by_id = {document.document_id: document for document in documents}

    question = "Does BM25 require neural embeddings?"
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                facet="Embedding requirements",
                question=question,
                search_query="BM25 neural embeddings",
            )
        ]
    )
    generated = ClaimResponse(
        claims=[
            Claim(
                statement="BM25 can operate without embeddings.",
                source_id=chunk.chunk_id,
                quote="BM25 does not require neural embeddings.",
            ),
            Claim(
                statement="BM25 requires embeddings.",
                source_id=chunk.chunk_id,
                quote="BM25 does not require neural embeddings.",
            ),
            Claim(
                statement="BM25 was invented in 2025.",
                source_id=chunk.chunk_id,
                quote="BM25 was invented in 2025.",
            ),
        ]
    )
    support = SupportResponse(
        verdicts=[
            SupportVerdict(
                claim_id=0,
                status="supported",
                reason="The source explicitly supports the claim.",
            ),
            SupportVerdict(
                claim_id=1,
                status="contradicted",
                reason="The source denies this requirement.",
            ),
        ]
    )
    llm = FakeLLMClient([plan, generated, support])
    workflow = ResearchWorkflow(
        planner=ResearchPlanner(llm),
        retriever=BM25Retriever(chunks),
        generator=ClaimGenerator(llm),
        verifier=ClaimVerifier(llm),
        chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
        documents_by_id=documents_by_id,
    )

    state = workflow.run(question)

    assert state.status == "partial"
    assert state.errors == []
    assert state.llm_calls == 3
    assert len(llm.calls) == 3
    assert state.planning_result.method == "llm"
    assert state.planning_result.plan == plan
    assert len(state.tasks) == 1

    task = state.tasks[0]
    assert task.status == "partial"
    assert task.errors == []
    assert any(passage.source_id == chunk.chunk_id for passage in task.passages)
    assert len(task.claims) == 3
    assert task.claims == generated.claims
    assert len(task.verified_claims) == 1
    assert len(task.support_verdicts) == 2
    assert task.support_verdicts == support.verdicts
    assert [verdict.status for verdict in task.citation_verdicts] == [
        "valid",
        "valid",
        "quote_not_found",
    ]
    assert task.verified_claims[0].claim == task.claims[0]

    citation = task.verified_claims[0].citation
    document = documents_by_id[chunk.document_id]
    assert citation.source_id == chunk.chunk_id
    assert citation.document_id == document.document_id
    assert citation.source_path == document.source_path
    assert citation.content_hash == document.content_hash
    assert citation.start_char == chunk.start_char
    assert citation.end_char == chunk.end_char
    assert citation.quote == task.claims[0].quote
    assert document.text[citation.start_char : citation.end_char] == citation.quote

    payload = json.loads(llm.calls[2][-1]["content"])
    assert [check["claim_id"] for check in payload["checks"]] == [0, 1]
    assert payload["checks"] == [
        {
            "claim_id": index,
            "statement": generated.claims[index].statement,
            "evidence": generated.claims[index].quote,
        }
        for index in (0, 1)
    ]
