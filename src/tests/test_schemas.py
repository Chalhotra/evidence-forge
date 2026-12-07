import pytest
from pydantic import ValidationError

from evidence_forge.schemas import ClaimResponse


def test_valid_response():
    raw = """
    {
        "claims": [
            {
                "statement": "BM25 ranks documents.",
                "source_id": "doc_001",
                "quote": "BM25 ranks documents."
            }
        ]
    }
    """

    response = ClaimResponse.model_validate_json(raw)

    assert len(response.claims) == 1
    assert response.claims[0].source_id == "doc_001"


def test_invalid_claims_type():
    raw = '{"claims": "BM25 ranks documents."}'

    with pytest.raises(ValidationError):
        ClaimResponse.model_validate_json(raw)


def test_missing_fields():
    raw = '{"claims": [{"statement": "A claim"}]}'

    with pytest.raises(ValidationError):
        ClaimResponse.model_validate_json(raw)


def test_empty_claims():
    raw = '{"claims": []}'

    response = ClaimResponse.model_validate_json(raw)

    assert response.claims == []


@pytest.mark.parametrize("quote", ["", "   "])
def test_empty_quotation_rejected(quote):
    raw = {
        "claims": [
            {
                "statement": "BM25 ranks documents.",
                "source_id": "doc_001",
                "quote": quote,
            }
        ]
    }

    with pytest.raises(ValidationError) as exc_info:
        ClaimResponse.model_validate(raw)

    assert exc_info.value.errors()[0]["loc"] == ("claims", 0, "quote")
    assert exc_info.value.errors()[0]["type"] == "value_error"


@pytest.mark.parametrize("location", ["response", "claim"])
def test_unexpected_fields_rejected(location):
    raw = {
        "claims": [
            {
                "statement": "BM25 ranks documents.",
                "source_id": "doc_001",
                "quote": "BM25 ranks documents.",
            }
        ]
    }
    if location == "response":
        raw["unexpected"] = "extra value"
        expected_location = ("unexpected",)
    else:
        raw["claims"][0]["unexpected"] = "extra value"
        expected_location = ("claims", 0, "unexpected")

    with pytest.raises(ValidationError) as exc_info:
        ClaimResponse.model_validate(raw)

    assert exc_info.value.errors()[0]["loc"] == expected_location
    assert exc_info.value.errors()[0]["type"] == "extra_forbidden"
