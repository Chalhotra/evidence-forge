from evidence_forge.config import MAX_LLM_CALLS, MAX_PASSAGES_PER_TASK
from evidence_forge.errors import LLMError, LLMRequestError
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import Retriever
from evidence_forge.generator import ClaimGenerator
from evidence_forge.schemas import ClaimRequest, ResearchRequest
from evidence_forge.states import ResearchState, TaskState

class ResearchWorkflow:
    def __init__(
        self,
        planner: ResearchPlanner,
        retriever: Retriever,
        generator: ClaimGenerator,
    ):
        self.planner = planner
        self.retriever = retriever
        self.generator = generator
    
    def run(self, question: str) -> ResearchState:
        request = ResearchRequest(question=question)
        state = ResearchState(question=request.question)
        
        
        state.status="pending"
        state.llm_calls += 1
        
        try:
            state.planning_result = self.planner.generate(request)
        except LLMError as exc:
            state.status = "failed"
            state.errors.append(type(exc).__name__)
            return state
    
        state.tasks = [
            TaskState(
                task_id=f"task_{index:03d}",
                task=task,
            )
            for index, task in enumerate(
                state.planning_result.plan.tasks,
                start=1,
            )
        ]
        
        state.status = "running"

        for task_state in state.tasks:
            self._execute_task(task_state, state)

        self._finalize(state)

        return state
            

    def _execute_task(
        self,
        task_state: TaskState,
        state: ResearchState,
    ) -> None:

        if "LLMRequestError" in state.errors:
            task_state.status = "skipped"
            task_state.errors.append("Permanent provider failure")
            return
        
        if state.llm_calls >= MAX_LLM_CALLS:
            task_state.status = "skipped"
            task_state.errors.append("LLM budget exhausted")
            return
        task_state.status = "running"

        task_state.passages = self.retriever.search(
            query=task_state.task.search_query,
            limit=MAX_PASSAGES_PER_TASK,
        )[:MAX_PASSAGES_PER_TASK]
        
        successful_calls = 0

        for passage in task_state.passages:
            if state.llm_calls >= MAX_LLM_CALLS:
                task_state.errors.append("LLM budget exhausted")
                break
            request = ClaimRequest(
                question=task_state.task.question,
                passage=passage,
            )

            state.llm_calls += 1
            
            try:
                result = self.generator.generate(request)
            except LLMRequestError as exc:
                task_state.errors.append(type(exc).__name__)
                state.errors.append(type(exc).__name__)
                break
            except LLMError as exc:
                task_state.errors.append(type(exc).__name__)
                continue
            
            task_state.claims.extend(result.data.claims)

            successful_calls += 1
            
            
        if not task_state.errors:
            task_state.status = "completed"

        elif successful_calls > 0:
            task_state.status = "partial"

        else:
            task_state.status = "failed"


            
    def _finalize(self, state: ResearchState) -> None:
        statuses = [task.status for task in state.tasks]

        if not statuses:
            state.status = "failed"

        elif all(status == "completed" for status in statuses):
            state.status = "completed"

        elif any(
            status in {"completed", "partial"}
            for status in statuses
        ):
            state.status = "partial"

        else:
            state.status = "failed"
            
