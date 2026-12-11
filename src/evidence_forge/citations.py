from evidence_forge.schemas import (
    CitationVerdict,
    Claim,
    Passage,
)


def verify_citations(
    claims: list[Claim],
    passages: list[Passage],
) -> list[CitationVerdict]:

    passages_by_id = {passage.source_id: passage for passage in passages}

    if len(passages_by_id) != len(passages):
        raise ValueError("Duplicate passage source IDs")

    verdicts: list[CitationVerdict] = []

    for claim in claims:
        passage = passages_by_id.get(claim.source_id)

        if passage is None:
            status = "unknown_source"

        elif claim.quote not in passage.text:
            status = "quote_not_found"

        else:
            status = "valid"

        verdicts.append(
            CitationVerdict(
                claim=claim,
                status=status,
            )
        )

    return verdicts
