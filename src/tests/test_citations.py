import pytest

from evidence_forge.citations import verify_citations
from evidence_forge.schemas import Claim, Passage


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
