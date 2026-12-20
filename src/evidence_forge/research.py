from evidence_forge.chunker import chunk_document
from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.errors import NoSearchableTextError
from evidence_forge.generator import ClaimGenerator
from evidence_forge.llm import LLMClient
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import BM25Retriever
from evidence_forge.schemas import Document
from evidence_forge.states import ResearchState
from evidence_forge.tokenization import tokenize
from evidence_forge.workflow import ResearchWorkflow


def run_research(
    question: str, documents: list[Document], llm: LLMClient
) -> ResearchState:
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    if not any(tokenize(chunk.text) for chunk in chunks):
        raise NoSearchableTextError("The documents contain no searchable text.")

    workflow = ResearchWorkflow(
        planner=ResearchPlanner(llm),
        retriever=BM25Retriever(chunks),
        verifier=ClaimVerifier(llm),
        generator=ClaimGenerator(llm),
        chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
        documents_by_id={document.document_id: document for document in documents},
    )
    return workflow.run(question)
