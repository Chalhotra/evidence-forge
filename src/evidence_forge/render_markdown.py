from evidence_forge.schemas import ResearchReport


def render_markdown(report: ResearchReport) -> str:
    lines = [
        f"# {report.question}",
        "",
        f"**Research status:** {report.status}",
        "",
    ]

    used_evidence_ids: set[str] = set()

    for section in report.sections:
        lines.extend([f"## {section.title}", ""])

        if not section.sentences:
            lines.extend(["*Insufficient verified evidence.*", ""])
            continue

        for sentence in section.sentences:
            citations = " ".join(
                f"[{evidence_id}]"
                for evidence_id in sentence.evidence_ids
            )

            lines.append(f"- {sentence.text} {citations}")

            used_evidence_ids.update(sentence.evidence_ids)

        lines.append("")

    if used_evidence_ids:
        lines.extend(["## Evidence", ""])

    for evidence_id, verified_claim in report.evidence.items():
        if evidence_id not in used_evidence_ids:
            continue

        citation = verified_claim.citation

        lines.extend(
            [
                f"### {evidence_id}",
                "",
                f"**Source:** `{citation.source_path}`",
                (
                    f"**Character offsets:** "
                    f"{citation.start_char}:{citation.end_char}"
                ),
                "",
            ]
        )

        lines.extend(
            f"> {line}" for line in citation.quote.splitlines()
        )

        lines.append("")

    return "\n".join(lines).rstrip() + "\n"