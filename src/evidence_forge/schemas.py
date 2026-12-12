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
            raise ValueError(
                "Citation offsets must match quotation length"
            )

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