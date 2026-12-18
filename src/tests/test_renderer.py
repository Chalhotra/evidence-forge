import pytest

from evidence_forge.render_markdown import render_markdown
from evidence_forge.schemas import ReportSection, ReportSentence, ResearchReport


def test_render_markdown(verified_claim):
    report = ResearchReport(
        question="How does BM25 work?",
        status="partial",
        sections=[
            ReportSection(
                task_id="task_001",
                title="BM25",
                sentences=[
                    ReportSentence(
                        text=verified_claim.claim.statement,
                        evidence_ids=["E001"],
                    )
                ],
            ),
            ReportSection(
                task_id="task_002",
                title="Performance comparison",
                sentences=[],
            ),
        ],
        evidence={"E001": verified_claim},
    )

    markdown = render_markdown(report)

    assert "# How does BM25 work?" in markdown
    assert "**Research status:** partial" in markdown
    assert "## BM25" in markdown
    assert "[E001]" in markdown
    assert "## Performance comparison" in markdown
    assert "Insufficient verified evidence." in markdown
    assert verified_claim.citation.source_path in markdown
    assert verified_claim.citation.quote in markdown


@pytest.mark.parametrize(
    "separate_sections", [False, True], ids=["same-section", "across-sections"]
)
def test_repeated_citation_has_one_evidence_entry(verified_claim, separate_sections):
    sentences = [
        ReportSentence(
            text=verified_claim.claim.statement,
            evidence_ids=["E001"],
        ),
        ReportSentence(
            text="Document length is considered by BM25.",
            evidence_ids=["E001"],
        ),
    ]
    sections = (
        [
            ReportSection(task_id="task_001", title="BM25", sentences=sentences[:1]),
            ReportSection(task_id="task_002", title="Scoring", sentences=sentences[1:]),
        ]
        if separate_sections
        else [ReportSection(task_id="task_001", title="BM25", sentences=sentences)]
    )
    report = ResearchReport(
        question="How does BM25 work?",
        status="completed",
        sections=sections,
        evidence={"E001": verified_claim},
    )

    markdown = render_markdown(report)

    for sentence in sentences:
        assert f"- {sentence.text} [E001]" in markdown
    assert markdown.count("[E001]") == 2
    assert markdown.splitlines().count("## Evidence") == 1
    assert markdown.splitlines().count("### E001") == 1
    evidence_section = markdown.split("## Evidence\n", 1)[1]
    assert (
        evidence_section.count(f"**Source:** `{verified_claim.citation.source_path}`")
        == 1
    )
    assert evidence_section.count(f"> {verified_claim.citation.quote}") == 1


@pytest.mark.parametrize(
    "include_citation", [False, True], ids=["none-cited", "some-cited"]
)
def test_uncited_evidence_is_not_displayed(verified_claim, include_citation):
    uncited_claim = verified_claim.model_copy(
        update={
            "citation": verified_claim.citation.model_copy(
                update={"source_path": "unused-source.md"}
            )
        }
    )
    report = ResearchReport(
        question="How does BM25 work?",
        status="partial",
        sections=[
            ReportSection(
                task_id="task_001",
                title="BM25",
                sentences=[
                    ReportSentence(
                        text=verified_claim.claim.statement,
                        evidence_ids=["E001"],
                    )
                ]
                if include_citation
                else [],
            )
        ],
        evidence={"E001": verified_claim, "E002": uncited_claim},
    )

    markdown = render_markdown(report)

    assert "E002" not in markdown
    assert uncited_claim.citation.source_path not in markdown
    if include_citation:
        assert "### E001" in markdown
        assert verified_claim.citation.source_path in markdown
    else:
        assert "## Evidence" not in markdown
        assert "E001" not in markdown
        assert verified_claim.citation.source_path not in markdown


def test_failed_research_without_evidence_preserves_empty_sections():
    report = ResearchReport(
        question="Compare BM25 and dense retrieval.",
        status="failed",
        sections=[
            ReportSection(task_id="task_001", title="BM25", sentences=[]),
            ReportSection(task_id="task_002", title="Dense retrieval", sentences=[]),
        ],
        evidence={},
    )

    markdown = render_markdown(report)

    assert markdown == (
        "# Compare BM25 and dense retrieval.\n\n"
        "**Research status:** failed\n\n"
        "## BM25\n\n"
        "*Insufficient verified evidence.*\n\n"
        "## Dense retrieval\n\n"
        "*Insufficient verified evidence.*\n"
    )
