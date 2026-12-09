import re

from evidence_forge.errors import InvalidResearchPlanError
from evidence_forge.plan_validation import validate_plan
from evidence_forge.schemas import ResearchPlan


def contains_term(text: str, term: str) -> bool:
    pattern = rf"\b{re.escape(term)}\b"

    return bool(
        re.search(pattern, text, flags=re.IGNORECASE)
    )


def evaluate_coverage(
    plan: ResearchPlan,
    expected_aspects: dict[str, list[str]],
) -> dict[str, bool]:

    plan_text = " ".join(
        f"{task.facet} {task.question} {task.search_query}"
        for task in plan.tasks
    )

    return {
        aspect: any(
            contains_term(plan_text, keyword)
            for keyword in keywords
        )
        for aspect, keywords in expected_aspects.items()
    }
    

def evaluate_plan(
    plan: ResearchPlan,
    expected_aspects: dict[str, list[str]],
    max_tasks: int,
) -> dict:

    try:
        validate_plan(plan)
        valid = True

    except InvalidResearchPlanError:
        valid = False

    coverage = evaluate_coverage(
        plan,
        expected_aspects,
    )

    matched = sum(coverage.values())

    coverage_score = (
        matched / len(coverage)
        if coverage
        else 0.0
    )

    return {
        "valid": valid,
        "task_count": len(plan.tasks),
        "task_limit_passed": 1 <= len(plan.tasks) <= max_tasks,
        "coverage": coverage_score,
        "aspects": coverage,
    }   