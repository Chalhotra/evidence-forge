from evidence_forge.schemas import (
    Chunk,
    CitationVerdict,
    Claim,
    Document,
    Passage,
    ResolvedCitation,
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

def resolve_citation(
    verdict: CitationVerdict,
    chunks_by_id: dict[str, Chunk],
    documents_by_id: dict[str, Document],
) -> ResolvedCitation:

    if verdict.status != "valid":
        raise ValueError("Cannot resolve an invalid citation")

    claim = verdict.claim

    chunk = chunks_by_id[claim.source_id]
    document = documents_by_id[chunk.document_id]

    if (
        chunk.source_path != document.source_path
        or chunk.end_char > len(document.text)
        or document.text[chunk.start_char:chunk.end_char]
        != chunk.text
    ):
        raise ValueError("Chunk provenance mismatch")

    relative_start = chunk.text.find(claim.quote)

    if relative_start == -1:
        raise ValueError("Quotation not found in source chunk")

    start = chunk.start_char + relative_start
    end = start + len(claim.quote)

    return ResolvedCitation(
        source_id=claim.source_id,
        document_id=document.document_id,
        source_path=document.source_path,
        content_hash=document.content_hash,
        quote=claim.quote,
        start_char=start,
        end_char=end,
    )