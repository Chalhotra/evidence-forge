from evidence_forge.citations import verify_citations
from evidence_forge.schemas import Claim, Passage


def prepare_case(case: dict):
    passage = Passage(
        source_id="source_1",
        text=case["evidence"],
    )

    claim = Claim(
        statement=case["statement"],
        source_id=case.get("source_id", "source_1"),
        quote=case.get("quote", case["evidence"]),
    )

    verdict = verify_citations(
        claims=[claim],
        passages=[passage],
    )[0]

    return claim, verdict

from evals.claim_verification.lexical_baseline import lexical_support
from evidence_forge.errors import LLMError
from evidence_forge.schemas import (
    SupportCheck,
    SupportRequest,
)
from evidence_forge.claim_verifier import ClaimVerifier


def run_evals(
    verifier: ClaimVerifier,
    dataset: list[dict],
    batch_size: int = 4,
) -> dict:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    results = []
    pending = []
    calls = []

    for index, case in enumerate(dataset):
        claim, citation = prepare_case(case)

        row = {
            "id": case["id"],
            "expected": case["expected"],
            "citation_status": citation.status,
            "lexical_accepted": False,
            "llm_accepted": False,
            "llm_status": None,
            "error": None,
        }

        results.append(row)

        if citation.status != "valid":
            row["llm_status"] = "not_called"
            continue

        row["lexical_accepted"] = lexical_support(
            claim.statement,
            claim.quote,
        )

        pending.append(
            SupportCheck(
                claim_id=index,
                statement=claim.statement,
                evidence=claim.quote,
            )
        )

    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]

        try:
            result = verifier.verify(
                SupportRequest(checks=batch)
            )

        except LLMError as exc:
            calls.append({"error": type(exc).__name__})

            for check in batch:
                results[check.claim_id]["error"] = (
                    type(exc).__name__
                )

            continue

        calls.append({
            "model": result.model,
            "latency_ms": result.latency_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        })

        for verdict in result.data.verdicts:
            row = results[verdict.claim_id]

            row["llm_status"] = verdict.status
            row["llm_accepted"] = verdict.status == "supported"
            row["reason"] = verdict.reason

    return {
        "cases": results,
        "calls": calls,
    }
    
    
def calculate_metrics(
    results: list[dict],
    acceptance_key: str,
) -> dict:
    tp = fp = tn = fn = 0

    for row in results:
        expected = row["expected"] == "supported"
        accepted = row[acceptance_key]

        if expected and accepted:
            tp += 1
        elif not expected and accepted:
            fp += 1
        elif expected and not accepted:
            fn += 1
        else:
            tn += 1

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "accuracy": ratio(tp + tn, len(results)),
        "precision": ratio(tp, tp + fp),
        "false_acceptance_rate": ratio(fp, fp + tn),
        "false_rejection_rate": ratio(fn, fn + tp),
    }
    


def summarize_verification(report: dict) -> dict:
    results = report["cases"]

    semantic_cases = [
        row
        for row in results
        if row["expected"] in {
            "supported",
            "contradicted",
            "insufficient_evidence",
        }
    ]

    return {
        "total_cases": len(results),
        "citation_accuracy": (
            sum(
                row["citation_status"]
                == (
                    row["expected"]
                    if row["expected"] in {
                        "unknown_source",
                        "quote_not_found",
                    }
                    else "valid"
                )
                for row in results
            ) / len(results)
            if results else None
        ),
        "lexical": calculate_metrics(
            semantic_cases,
            "lexical_accepted",
        ),
        "llm": calculate_metrics(
            semantic_cases,
            "llm_accepted",
        ),
        "llm_full_pipeline": calculate_metrics(
            results,
            "llm_accepted",
        ),
        "llm_calls": len(report["calls"]),
        "evaluation_errors": sum(
            row["error"] is not None
            for row in results
        ),
    }
    
    
    
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from evals.run import save_recording
from evidence_forge.llm import GroqLLMClient


def main():
    load_dotenv()

    dataset = json.loads(
        Path(__file__)
        .with_name("claim_verification_poisoned_dataset.json")
        .read_text(encoding="utf-8")
    )

    model = os.environ["LLM_MODEL"]

    llm = GroqLLMClient(
        client=Groq(
            timeout=15.0,
            max_retries=2,
        ),
        model=model,
    )

    report = run_evals(
        ClaimVerifier(llm),
        dataset,
    )

    report["dataset"] = dataset
    report["model"] = model
    report["batch_size"] = 4
    report["lexical_threshold"] = 0.6
    report["summary"] = summarize_verification(report)

    output_dir = (
        Path(__file__).parent / "verification_results"
    )

    path = save_recording(report, output_dir)

    print(json.dumps(report["summary"], indent=2))
    print(f"Recording saved to {path}")


if __name__ == "__main__":
    main()