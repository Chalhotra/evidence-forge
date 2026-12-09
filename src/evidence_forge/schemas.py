from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


# the below code is just to tinker around with json serialization and deserialization

# if __name__ == "__main__":
#     claim = Claim(
#     statement="BM25 accounts for document length.",
#     source_id="doc_001",
#     quote="BM25 accounts for document length."
#     )

#     claim_dict = claim.model_dump()
#     claim_json = claim.model_dump_json()

#     print(f"claim object: {claim}")
#     print(claim.statement)
#     print(type(claim_dict))
#     print(type(claim_json))

#     print(claim.model_json_schema())
#     print(Claim.model_validate(claim_dict) == claim)
#     print(Claim.model_validate_json(claim_json) == claim)
