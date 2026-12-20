from dataclasses import dataclass, field
from typing import Literal

from evidence_forge.schemas import (
    CitationVerdict,
    Claim,
    Passage,
    PlanningResult,
    ResearchTask,
    ResolvedCitation,
    SupportVerdict,
    VerifiedClaim,
)
from evidence_forge.tracing import RunTrace

TaskStatus = Literal[
    "pending",
    "running",
    "completed",
    "partial",
    "failed",
    "skipped",
]

# A completed run can have zero verified claims. Check task evidence separately.
RunStatus = Literal[
    "pending",
    "planning",
    "running",
    "completed",
    "partial",
    "failed",
]


@dataclass
class TaskState:
    task_id: str
    task: ResearchTask

    status: TaskStatus = "pending"
    resolved_citations: dict[int, ResolvedCitation] = field(default_factory=dict)
    passages: list[Passage] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    citation_verdicts: list[CitationVerdict] = field(default_factory=list)

    support_verdicts: list[SupportVerdict] = field(default_factory=list)

    verified_claims: list[VerifiedClaim] = field(default_factory=list)


@dataclass
class ResearchState:
    question: str

    status: RunStatus = "pending"

    planning_result: PlanningResult | None = None

    tasks: list[TaskState] = field(default_factory=list)
    llm_blocked: bool = False
    llm_calls: int = 0
    errors: list[str] = field(default_factory=list)
    run_trace: RunTrace = field(default_factory=RunTrace, compare=False, repr = False)
