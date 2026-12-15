import pytest

from evidence_forge.tracing import RunTrace


def test_trace_records_failed_operation():
    trace = RunTrace()
    error = ValueError("An illustrative failure")

    with pytest.raises(ValueError) as exc_info:
        with trace.measure("retrieval"):
            raise error

    assert exc_info.value is error
    assert len(trace.events) == 1

    event = trace.events[0]

    assert event.stage == "retrieval"
    assert event.outcome == "failed"
    assert event.reason == "ValueError"
    assert event.duration_ms >= 0
    assert event.prompt_tokens is None
