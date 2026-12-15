from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from evidence_forge.llm import LLMResult
from evidence_forge.schemas import PlanningResult

EventOutcome =  Literal[
        "completed", "failed", "fallback", "rejected"
    ]

@dataclass
class TraceEvent:
    stage: str
    task_id: str | None = None
    llm_call: int | None = None

    outcome: EventOutcome = "completed"

    reason: str | None = None
    duration_ms: float = 0.0

    model: str | None = None
    llm_latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    counts: dict[str, int] = field(default_factory=dict)

    def capture_llm_result(
        self,
        result: LLMResult[Any] | PlanningResult,
    ) -> None:
        self.model = result.model
        self.llm_latency_ms = result.latency_ms
        self.prompt_tokens = result.prompt_tokens
        self.completion_tokens = result.completion_tokens
        
@dataclass
class RunTrace:
    run_id: str = field(
        default_factory=lambda: uuid4().hex
    )
    started_at: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    events: list[TraceEvent] = field(default_factory=list)

    report_method: Literal["llm", "deterministic"] | None = None
    report_fallback_stage: str | None = None
    report_fallback_reason: str | None = None

    wall_time_ms: float | None = None
    
    @contextmanager
    def measure(
        self,
        stage: str,
        *,
        task_id: str | None = None,
        llm_call: int | None = None,
    ) -> Generator[TraceEvent]:
        event = TraceEvent(
            stage=stage,
            task_id=task_id,
            llm_call=llm_call,
        )

        start = perf_counter()

        try:
            yield event

        except Exception as exc:
            event.outcome = "failed"
            event.reason = type(exc).__name__
            raise

        finally:
            event.duration_ms = (perf_counter() - start) * 1000
            self.events.append(event)