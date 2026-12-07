from pydantic import Field
from pydantic import BaseModel, ConfigDict, field_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    @field_validator("*", mode="after") # ensures that no fields have blank strings or whitespace only strings as values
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
    passage: Passage


class Claim(StrictModel):
    statement: str
    source_id: str
    quote: str

class ClaimResponse(StrictModel):
    claims: list[Claim]




class ResearchPlan(StrictModel):
    subquestions: list[str] = Field(min_length=3, max_length=3)

    @field_validator("subquestions")
    @classmethod
    def reject_blank_subquestions(cls, value: list[str]) -> list[str]:
        if any(not question.strip() for question in value):
            raise ValueError("Subquestions must not be empty")
        return value

class ResearchRequest(StrictModel):
    question: str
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