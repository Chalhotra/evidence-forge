from collections.abc import Iterable

from evals.report_dataset import ReportEvalCase
from evidence_forge.schemas import Claim, Document, ResearchReport, ResolvedCitation


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_report(
    report: ResearchReport,
    case: ReportEvalCase,
    documents_by_id: dict[str, Document],
) -> dict:
    cited_ids = (
        evidence_id
        for section in report.sections
        for sentence in section.sentences
        for evidence_id in sentence.evidence_ids
    )
    cited_claims = (
        (evidence.claim, evidence.citation) if evidence is not None else None
        for evidence in map(report.evidence.get, cited_ids)
    )
    return score_citations(cited_claims, case, documents_by_id)


def score_citations(
    cited_claims: Iterable[tuple[Claim, ResolvedCitation] | None],
    case: ReportEvalCase,
    documents_by_id: dict[str, Document],
) -> dict:
    """Score document coverage and exact labeled span coverage among valid quotes."""
    total_citations = 0
    valid_citations = 0
    cited_sources = set()
    expected_spans = {
        (evidence.source_path, evidence.text) for evidence in case.expected_evidence
    }
    matched_spans = set()

    for cite in cited_claims:
        total_citations += 1
        if cite is None:
            continue
        claim, citation = cite
        document = documents_by_id.get(citation.document_id)
        if document is None:
            continue
        valid = (
            citation.content_hash == document.content_hash
            and citation.source_path == document.source_path
            and citation.source_id == claim.source_id
            and citation.quote == claim.quote
            and 0 <= citation.start_char < citation.end_char <= len(document.text)
            and document.text[citation.start_char : citation.end_char] == citation.quote
        )
        if valid:
            valid_citations += 1
            cited_sources.add(citation.source_path)
            matched_spans.update(
                (source_path, text)
                for source_path, text in expected_spans
                if source_path == citation.source_path and text in citation.quote
            )

    expected_sources = {source_path for source_path, _ in expected_spans}
    matched_sources = expected_sources & cited_sources

    return {
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "citation_integrity": ratio(valid_citations, total_citations),
        "expected_sources": len(expected_sources),
        "matched_sources": len(matched_sources),
        "source_recall": ratio(len(matched_sources), len(expected_sources)),
        "expected_evidence_spans": len(expected_spans),
        "matched_evidence_spans": len(matched_spans),
        "cited_evidence_recall": ratio(len(matched_spans), len(expected_spans)),
    }
