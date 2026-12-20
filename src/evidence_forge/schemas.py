from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    @field_validator(
        "*", mode="after"
    )  # ensures that no fields have blank strings or whitespace only strings as values
    @classmethod
    def reject_blank_strings(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("String must not be empty")
        return value


class Passage(StrictModel):
    source_id: str
    text: str


class ClaimRequest(StrictModel):
    question: str
    passages: list[Passage] = Field(min_length=1)


class Claim(StrictModel):
    statement: str
    source_id: str
    quote: str


class ClaimResponse(StrictModel):
    claims: list[Claim]


class ResearchRequest(StrictModel):
    question: str


class ResearchTask(StrictModel):
    facet: str
    question: str
    search_query: str


class ResearchPlan(StrictModel):
    tasks: list[ResearchTask]


class PlanningResult(StrictModel):
    plan: ResearchPlan
    method: Literal["llm", "fallback"]
    fallback_reason: str | None = None
    model: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Document(StrictModel):
    document_id: str
    source_path: str
    content_hash: str
    text: str


class Chunk(StrictModel):
    chunk_id: str
    document_id: str
    source_path: str
    text: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")

        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Chunk length must match character offsets")

        return self

    # document.text[chunk.start_char:chunk.end_char] == chunk.text is an invariant that will hold for all documents because of the kind of chunking we're following


class CitationVerdict(StrictModel):
    claim: Claim
    status: Literal[
        "valid",
        "unknown_source",
        "quote_not_found",
    ]


# I'm very skeptical about the below separate class being created, but I'll just go with whatever gpt says for now :/
class ResolvedCitation(StrictModel):
    source_id: str
    document_id: str
    source_path: str
    content_hash: str
    quote: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_char - self.start_char != len(self.quote):
            raise ValueError("Citation offsets must match quotation length")

        return self


class SupportCheck(StrictModel):
    claim_id: int = Field(ge=0)
    statement: str
    evidence: str


class SupportRequest(StrictModel):
    checks: list[SupportCheck] = Field(min_length=1)


class SupportVerdict(StrictModel):
    claim_id: int = Field(ge=0)
    status: Literal[
        "supported",
        "contradicted",
        "insufficient_evidence",
    ]
    reason: str


class SupportResponse(StrictModel):
    verdicts: list[SupportVerdict]


class VerifiedClaim(StrictModel):
    claim: Claim
    citation: ResolvedCitation


class ReportSentence(StrictModel):
    text: str
    evidence_ids: list[str] = Field(min_length=1)

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, value: list[str]) -> list[str]:
        if any(not evidence_id.strip() for evidence_id in value):
            raise ValueError("Evidence IDs cannot be blank")

        if len(value) != len(set(value)):
            raise ValueError("Evidence IDs must be unique")

        return value


class ReportSection(StrictModel):
    task_id: str
    title: str
    sentences: list[
        ReportSentence
    ]  # notice that we do not require sentences to be non empty because it could so happen that for a particular subtask there is no supporting evidence and hence no claims made


class ResearchReport(StrictModel):
    question: str
    status: Literal["completed", "partial", "failed"]
    sections: list[ReportSection]
    evidence: dict[str, VerifiedClaim]

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        for section in self.sections:
            for sentence in section.sentences:
                for evidence_id in sentence.evidence_ids:
                    if evidence_id not in self.evidence:
                        raise ValueError(f"Unknown evidence ID: {evidence_id}")

        return self


class ReportDraftSection(StrictModel):
    task_id: str
    sentences: list[ReportSentence]


class ReportDraft(StrictModel):
    sections: list[ReportDraftSection]
