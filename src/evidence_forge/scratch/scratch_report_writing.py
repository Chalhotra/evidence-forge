"""Write a report from a recorded workflow result using Groq.

From the repository root:
    PYTHONPATH=src .venv/bin/python -m evidence_forge.scratch.scratch_report_writing

Optionally supply another workflow recording path as the first argument.
Requires GROQ_API_KEY and LLM_MODEL in the environment or .env.
The saved workflow is loaded without rerunning it; report writing makes a live
LLM call. The input recording is left unchanged.
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pydantic import TypeAdapter

from evidence_forge.errors import LLMError, LLMRequestError
from evidence_forge.llm import GroqLLMClient
from evidence_forge.reporting import ReportWriter, aggregate_evidence
from evidence_forge.states import ResearchState

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECORDING = (
    ROOT / "src" / "evals" / "recordings" / "workflow" / "bm25-vs-dense-retrieval.json"
)
MAX_TOTAL_LLM_CALLS = 13


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="?", default=DEFAULT_RECORDING)
    args = parser.parse_args()

    recording = json.loads(args.recording.read_text(encoding="utf-8"))
    state = TypeAdapter(ResearchState).validate_json(json.dumps(recording["state"]))

    if state.llm_blocked:
        print("Skipping report writing: further LLM requests are blocked.")
        return

    report_evidence = aggregate_evidence(state)

    if not report_evidence.evidence_by_id:
        print("Skipping report writing: no verified evidence.")
        return
    if state.llm_calls + 2 > MAX_TOTAL_LLM_CALLS:
        print(
            "Skipping report writing: insufficient LLM budget "
            f"({state.llm_calls} + 2 > {MAX_TOTAL_LLM_CALLS})."
        )
        return

    load_dotenv(ROOT / ".env")
    for variable in ("GROQ_API_KEY", "LLM_MODEL"):
        if not os.environ.get(variable):
            raise SystemExit(f"Set {variable} in your environment or .env.")

    with Groq(
        api_key=os.environ["GROQ_API_KEY"], timeout=15.0, max_retries=2
    ) as provider:
        llm = GroqLLMClient(provider, os.environ["LLM_MODEL"])
        writer = ReportWriter(llm)
        state.llm_calls += 1
        try:
            result = writer.generate(report_evidence)
        except LLMRequestError as exc:
            state.llm_blocked = True
            state.errors.append(type(exc).__name__)
            raise SystemExit(f"Report writing failed: {exc}") from exc
        except LLMError as exc:
            raise SystemExit(f"Report writing failed: {exc}") from exc

    print(result.data.model_dump_json(indent=2))
    print(f"\nModel: {result.model}")
    print(f"Latency: {result.latency_ms} ms")
    print(f"Input tokens: {result.prompt_tokens}")
    print(f"Output tokens: {result.completion_tokens}")


if __name__ == "__main__":
    main()
