import hashlib

import pytest

from evidence_forge.schemas import Claim, ResolvedCitation, VerifiedClaim


@pytest.fixture
def verified_claim() -> VerifiedClaim:
    quote = "BM25 accounts for document length."

    return VerifiedClaim(
        claim=Claim(
            statement=quote,
            source_id="chunk_1",
            quote=quote,
        ),
        citation=ResolvedCitation(
            source_id="chunk_1",
            document_id="bm25.md",
            source_path="bm25.md",
            content_hash=hashlib.sha256(quote.encode()).hexdigest(),
            quote=quote,
            start_char=0,
            end_char=len(quote),
        ),
    )

