from evidence_forge.citations import resolve_citation, verify_citations
from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.config import MAX_LLM_CALLS, MAX_PASSAGES_PER_TASK
from evidence_forge.errors import LLMError, LLMRequestError
from evidence_forge.generator import ClaimGenerator
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import Retriever
from evidence_forge.schemas import (
    Chunk,
    ClaimRequest,
    Document,
    ResearchRequest,
    ResolvedCitation,
    SupportCheck,
    SupportRequest,
    VerifiedClaim,
)
from evidence_forge.states import ResearchState, TaskState


class ResearchWorkflow:
    def __init__(
        self,
        planner: ResearchPlanner,
        retriever: Retriever,
        verifier: ClaimVerifier,
        generator: ClaimGenerator,
        chunks_by_id: dict[str, Chunk],
        documents_by_id: dict[str, Document],
    ):
        self.planner = planner
        self.retriever = retriever
        self.verifier = verifier
        self.generator = generator
        self.chunks_by_id = chunks_by_id
        self.documents_by_id = documents_by_id

    def run(self, question: str) -> ResearchState:
        request = ResearchRequest(question=question)
        state = ResearchState(question=request.question)

        if state.llm_blocked:
            self._finalize(state)
            return state

        state.status = "pending"
        state.llm_calls += 1

        try:
            with state.run_trace.measure("planning", llm_call=state.llm_calls) as event:
                
                result = self.planner.generate(request)
                state.planning_result = result
                event.capture_llm_result(result)
                
                event.counts["tasks"] = len(result.plan.tasks)
                
                if result.method == "fallback":
                    event.outcome = "fallback"
                    event.reason = result.fallback_reason                
        except LLMError as exc:
            state.llm_blocked = isinstance(exc, LLMRequestError)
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
            if state.llm_blocked:
                break
            self._execute_task(task_state, state)

        self._finalize(state)

        return state

    def _execute_task(
        self,
        task_state: TaskState,
        state: ResearchState,
    ) -> None:

        if state.llm_blocked:
            task_state.status = "skipped"
            task_state.errors.append("Permanent provider failure")
            return

        if state.llm_calls >= MAX_LLM_CALLS:
            task_state.status = "skipped"
            task_state.errors.append("LLM budget exhausted")
            return
        task_state.status = "running"
        
#         with state.trace.measure(
#     "retrieval",
#     task_id=task_state.task_id,
# ) as event:
#     task_state.passages = self.retriever.search(
#         query=task_state.task.search_query,
#         limit=MAX_PASSAGES_PER_TASK,
#     )[:MAX_PASSAGES_PER_TASK]

#     event.counts["passages"] = len(task_state.passages)
        with state.run_trace.measure("retrieval", task_id=task_state.task_id) as event:
            task_state.passages = self.retriever.search(
                query=task_state.task.search_query,
                limit=MAX_PASSAGES_PER_TASK,
            )[:MAX_PASSAGES_PER_TASK]
            
            event.counts["passages"] = len(task_state.passages)

        if not task_state.passages:
            task_state.status = "completed"
            return
        request = ClaimRequest(
            question=task_state.task.question,
            passages=task_state.passages,
        )

        state.llm_calls += 1

        try:
            
            with state.run_trace.measure("claim_extraction", task_id=task_state.task_id, llm_call=state.llm_calls) as event:
                result = self.generator.generate(request)
                event.counts["claims"]= len(result.data.claims)
                event.capture_llm_result(result)

            task_state.claims.extend(result.data.claims)

            
                
            self._verify_task_claims(task_state, state)

        except LLMRequestError as exc:
            state.llm_blocked = True
            task_state.status = "failed"
            task_state.errors.append(type(exc).__name__)
            state.errors.append(type(exc).__name__)
            return

        except LLMError as exc:
            task_state.status = "failed"
            task_state.errors.append(type(exc).__name__)
            return

        if state.llm_blocked:
            return

        if not task_state.claims:
            task_state.status = "completed"

        elif not task_state.verified_claims:
            task_state.status = "failed"

        elif len(task_state.verified_claims) < len(task_state.claims):
            task_state.status = "partial"

        else:
            task_state.status = "completed"

    def _finalize(self, state: ResearchState) -> None:
        if state.llm_blocked:
            for task_state in state.tasks:
                if task_state.status == "pending":
                    task_state.status = "skipped"
                    task_state.errors.append("Permanent provider failure")

        if not any(task.verified_claims for task in state.tasks):
            clean_abstention = (
                not state.llm_blocked
                and not state.errors
                and bool(state.tasks)
                and all(
                    task.status == "completed" and not task.errors
                    for task in state.tasks
                )
            )
            state.status = "completed" if clean_abstention else "failed"

        elif not state.llm_blocked and all(
            task.status == "completed" and task.verified_claims for task in state.tasks
        ):
            state.status = "completed"

        else:
            state.status = "partial"

    def _verify_task_claims(
        self,
        task_state: TaskState,
        state: ResearchState,
    ) -> None:

        if state.llm_blocked:
            task_state.status = "skipped"
            task_state.errors.append("Permanent provider failure")
            return
        
        
        with state.run_trace.measure("citation_verification", task_id=task_state.task_id) as event:
            task_state.citation_verdicts = verify_citations(
                claims=task_state.claims,
                passages=task_state.passages,
            )

            resolved: dict[int, ResolvedCitation] = {}
            

            for index, verdict in enumerate(task_state.citation_verdicts):
                if verdict.status != "valid":
                    continue

                try:
                    citation = resolve_citation(
                        verdict=verdict,
                        chunks_by_id=self.chunks_by_id,
                        documents_by_id=self.documents_by_id,
                    )

                except (KeyError, ValueError) as exc:
                    task_state.errors.append(
                        f"Provenance resolution failed for "
                        f"claim {index}: {type(exc).__name__}"
                    )
                    continue

                resolved[index] = citation

            event.counts["claims_checked"] = len(task_state.claims)
            event.counts["citations_resolved"] = len(resolved)
            

            task_state.resolved_citations = resolved

        if not resolved:
            return

        if state.llm_calls >= MAX_LLM_CALLS:
            task_state.errors.append("LLM budget exhausted before verification")
            return

        request = SupportRequest(
            checks=[
                SupportCheck(
                    claim_id=index,
                    statement=task_state.citation_verdicts[index].claim.statement,
                    evidence=citation.quote,
                )
                for index, citation in resolved.items()
            ]
        )

        state.llm_calls += 1
        with state.run_trace.measure(
            "claim_verification",
            task_id=task_state.task_id,
            llm_call=state.llm_calls,
        ) as event:
            try:
                result = self.verifier.verify(request)
            except LLMRequestError:
                state.llm_blocked = True
                raise

            event.capture_llm_result(result)
            task_state.support_verdicts = result.data.verdicts
            event.counts["checked"] = len(task_state.support_verdicts)
            event.counts["supported"] = sum(
                verdict.status == "supported" for verdict in task_state.support_verdicts
            )

        for verdict in task_state.support_verdicts:
            if verdict.status != "supported":
                continue

            index = verdict.claim_id

            claim = task_state.citation_verdicts[index].claim

            task_state.verified_claims.append(
                VerifiedClaim(
                    claim=claim,
                    citation=resolved[index],
                )
            )
