import hashlib

import pytest

from evidence_forge.chunker import chunk_document
from evidence_forge.citations import resolve_citation, verify_citations
from evidence_forge.ingestion import content_hash
from evidence_forge.schemas import CitationVerdict, Claim, Document, Passage


@pytest.fixture
def passages():
    return [
        Passage(
            source_id="bm25_01",
            text="BM25 uses term frequency saturation.",
        ),
        Passage(
            source_id="dense_01",
            text="Dense retrieval uses vector embeddings.",
        ),
    ]


@pytest.mark.parametrize(
    ("source_id", "quote", "expected_status"),
    [
        (
            "bm25_01",
            "term frequency saturation",
            "valid",
        ),
        (
            "bm25_01",
            "BM25 uses logarithmic scoring.",
            "quote_not_found",
        ),
        (
            "bm25_01",
            "Dense retrieval uses vector embeddings.",
            "quote_not_found",
        ),
        (
            "unknown_01",
            "BM25 uses term frequency saturation.",
            "unknown_source",
        ),
        (
            "bm25_01",
            "bm25 uses term frequency saturation.",
            "quote_not_found",
        ),
    ],
)
def test_citation_verification(
    passages,
    source_id,
    quote,
    expected_status,
):
    claim = Claim(
        statement=quote,
        source_id=source_id,
        quote=quote,
    )

    verdicts = verify_citations([claim], passages)

    assert len(verdicts) == 1
    assert verdicts[0].status == expected_status
    assert verdicts[0].claim == claim


def test_valid_claim_after_invalid_claim(passages):
    claims = [
        Claim(
            statement="Fabricated claim.",
            source_id="bm25_01",
            quote="Fabricated evidence.",
        ),
        Claim(
            statement="BM25 uses term frequency saturation.",
            source_id="bm25_01",
            quote="term frequency saturation",
        ),
    ]

    verdicts = verify_citations(claims, passages)

    assert [v.status for v in verdicts] == [
        "quote_not_found",
        "valid",
    ]


def test_duplicate_source_ids_rejected():
    passages = [
        Passage(source_id="same", text="First source."),
        Passage(source_id="same", text="Second source."),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        verify_citations([], passages)


def test_empty_claims(passages):
    claims = []

    verdicts = verify_citations(claims, passages)

    assert len(verdicts) == 0
    assert verdicts == []


def test_claims_referencing_empty_passages_list():
    claims = [
        Claim(
            statement="Fabricated claim.",
            source_id="bm25_01",
            quote="Fabricated evidence.",
        ),
        Claim(
            statement="BM25 uses term frequency saturation.",
            source_id="bm25_01",
            quote="term frequency saturation",
        ),
    ]

    passages = []

    verdicts = verify_citations(claims, passages)

    assert [v.status for v in verdicts] == ["unknown_source", "unknown_source"]
    assert [v.claim for v in verdicts] == claims


@pytest.fixture
def citation_context():
    text = (
        "Introduction.\n"
        "BM25 uses term frequency saturation."
    )

    document = Document(
        document_id="bm25.md",
        source_path="bm25.md",
        content_hash=content_hash(text),
        text=text,
    )

    chunk = chunk_document(document)[1]

    claim = Claim(
        statement="BM25 uses term frequency.",
        source_id=chunk.chunk_id,
        quote="term frequency",
    )

    verdict = CitationVerdict(
        claim=claim,
        status="valid",
    )

    return document, chunk, verdict


def test_resolve_citation(citation_context):
    document, chunk, verdict = citation_context

    citation = resolve_citation(
        verdict,
        {chunk.chunk_id: chunk},
        {document.document_id: document},
    )

    assert citation.start_char == 24
    assert citation.end_char == 38

    assert document.text[
        citation.start_char:citation.end_char
    ] == verdict.claim.quote

    assert citation.document_id == document.document_id
    assert citation.source_path == document.source_path
    assert citation.content_hash == document.content_hash
    assert citation.source_id == chunk.chunk_id
    
def test_invalid_citation_cannot_be_resolved(citation_context):
    document, chunk, verdict = citation_context

    invalid_verdict = CitationVerdict(
        claim=verdict.claim,
        status="quote_not_found",
    )

    with pytest.raises(ValueError, match="invalid citation"):
        resolve_citation(
            invalid_verdict,
            {chunk.chunk_id: chunk},
            {document.document_id: document},
        )
        
def test_stale_chunk_provenance_rejected(citation_context):
    document, chunk, verdict = citation_context

    updated_text = "New content.\n" + document.text

    updated_document = Document(
        document_id=document.document_id,
        source_path=document.source_path,
        content_hash=hashlib.sha256(
            updated_text.encode("utf-8")
        ).hexdigest(),
        text=updated_text,
    )

    with pytest.raises(ValueError, match="provenance"):
        resolve_citation(
            verdict,
            {chunk.chunk_id: chunk},
            {document.document_id: updated_document},
    )


# def test_appended_document_version_is_rejected(citation_context):
#     document, chunk, verdict = citation_context
#     updated_text = document.text + "\nAdditional content after the cited chunk."
#     updated_document = Document(
#         document_id=document.document_id,
#         source_path=document.source_path,
#         content_hash=content_hash(updated_text),
#         text=updated_text,
#     )

#     # The document version changed, but the original chunk's slice did not.
#     assert updated_document.content_hash != document.content_hash
#     assert updated_document.text[chunk.start_char:chunk.end_char] == chunk.text

#     with pytest.raises(ValueError):
#         resolve_citation(
#             verdict,
#             {chunk.chunk_id: chunk},
#             {updated_document.document_id: updated_document},
#         )
