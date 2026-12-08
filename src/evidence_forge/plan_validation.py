from evidence_forge.config import MAX_RESEARCH_TASKS
from evidence_forge.errors import InvalidResearchPlanError
from evidence_forge.schemas import ResearchPlan


def normalize_query(query: str) -> str:
    return " ".join(query.casefold().split()) #casefold just lowers everything

def validate_plan(plan: ResearchPlan) -> None:
    task_count = len(plan.tasks)

    if not 1 <= task_count <= MAX_RESEARCH_TASKS:
        raise InvalidResearchPlanError(
            f"Expected between 1 and "
            f"{MAX_RESEARCH_TASKS} research tasks."
        )

    seen_queries: set[str] = set()

    for task in plan.tasks:
        normalized = normalize_query(task.search_query)

        if normalized in seen_queries:
            raise InvalidResearchPlanError(
                "Research plan contains duplicate search queries."
            )

        seen_queries.add(normalized)