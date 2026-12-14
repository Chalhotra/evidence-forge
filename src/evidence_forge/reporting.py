from dataclasses import dataclass

from evidence_forge.schemas import VerifiedClaim
from evidence_forge.states import ResearchState


@dataclass
class ResearchTaskEvidence:
    task_id: str
    title: str
    question: str
    evidence_ids: list[str]


@dataclass
class ReportEvidence:
    question: str
    task_evidence: list[ResearchTaskEvidence]
    evidence_by_id: dict[str, VerifiedClaim]
    
    
def aggregate_evidence(state: ResearchState) -> ReportEvidence:
    task_evidence: list[ResearchTaskEvidence] = []
    evidence_by_id: dict[str, VerifiedClaim] = {}

    for index, task_state in enumerate(state.tasks, start=1):
        evidence_ids: list[str] = []

        for verified_claim in task_state.verified_claims:
            evidence_id = f"E{len(evidence_by_id) + 1:03d}"

            evidence_by_id[evidence_id] = verified_claim
            evidence_ids.append(evidence_id)

        task_evidence.append(
            ResearchTaskEvidence(
                task_id=f"T{index:03d}",
                title=task_state.task.facet,
                question=task_state.task.question,
                evidence_ids=evidence_ids,
            )
        )

    return ReportEvidence(
        question=state.question,
        task_evidence=task_evidence,
        evidence_by_id=evidence_by_id,
    )