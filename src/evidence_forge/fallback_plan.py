from evidence_forge.schemas import (
    ResearchPlan,
    ResearchRequest,
    ResearchTask,
)


def create_fallback_plan(
    request: ResearchRequest,
) -> ResearchPlan:
    return ResearchPlan(
        tasks=[
            ResearchTask(
                facet="General research",
                question=request.question,
                search_query=request.question,
            )
        ]
    )
