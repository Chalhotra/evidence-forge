"""Run a live batch of claim verification samples against Groq.

From the repository root:
    .venv/bin/python -m evidence_forge.scratch.scratch_claim_verification

Requires GROQ_API_KEY and LLM_MODEL in the environment or .env.
All four samples are sent in a single verification request.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq

from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.errors import LLMError
from evidence_forge.llm import GroqLLMClient
from evidence_forge.schemas import SupportCheck, SupportRequest


@dataclass(frozen=True)
class SampleCase:
    claim_id: int
    name: str
    evidence: str
    statement: str
    expected_status: str


TEST_CASES = [
    SampleCase(
        claim_id=0,
        name="term-frequency",
        evidence="BM25 uses term frequency saturation.",
        statement="BM25 limits the benefit of repeated terms.",
        expected_status="supported",
    ),
    SampleCase(
        claim_id=1,
        name="neural-embeddings",
        evidence="BM25 does not require neural embeddings.",
        statement="BM25 requires neural embeddings.",
        expected_status="contradicted",
    ),
    SampleCase(
        claim_id=2,
        name="timeout",
        evidence="The default timeout is 15 seconds.",
        statement="The default timeout is 50 seconds.",
        expected_status="contradicted",
    ),
    SampleCase(
        claim_id=3,
        name="retrieval-speed",
        evidence="Dense retrieval uses embeddings.",
        statement="Dense retrieval is always faster than BM25.",
        expected_status="insufficient_evidence",
    ),
]


def main() -> None:
    load_dotenv()
    for variable in ("GROQ_API_KEY", "LLM_MODEL"):
        if not os.environ.get(variable):
            raise SystemExit(f"Set {variable} in your environment or .env.")

    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=case.claim_id,
                statement=case.statement,
                evidence=case.evidence,
            )
            for case in TEST_CASES
        ]
    )

    with Groq(
        api_key=os.environ["GROQ_API_KEY"],
        timeout=15.0,
        max_retries=2,
    ) as client:
        verifier = ClaimVerifier(
            GroqLLMClient(client=client, model=os.environ["LLM_MODEL"])
        )

        try:
            result = verifier.verify(request)
        except LLMError as exc:
            raise SystemExit(f"Batch verification failed: {exc}") from exc

    verdicts_by_id = {verdict.claim_id: verdict for verdict in result.data.verdicts}
    failures = 0
    for case in TEST_CASES:
        verdict = verdicts_by_id[case.claim_id]
        passed = verdict.status == case.expected_status
        failures += int(not passed)
        print(f"\nCase: {case.name} (claim_id={case.claim_id})")
        print(f"Evidence: {case.evidence}")
        print(f"Claim: {case.statement}")
        print(f"Expected: {case.expected_status}")
        print(f"Actual: {verdict.status}")
        print(f"Reason: {verdict.reason}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")
    
    print(result.data.model_dump_json(indent=2))
    print(result.latency_ms)
    print(result.prompt_tokens)
    print(result.completion_tokens)

    print(f"\n{len(TEST_CASES) - failures}/{len(TEST_CASES)} samples passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
