import re

from evidence_forge.tokenization import tokenize


NEGATIONS = {
    "not",
    "no",
    "never",
    "cannot",
    "without",
}

NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")


def lexical_support(
    statement: str,
    evidence: str,
    threshold: float = 0.6,
) -> bool:
    claim_terms = set(tokenize(statement))
    evidence_terms = set(tokenize(evidence))

    if not claim_terms:
        return False

    claim_numbers = set(NUMBER_PATTERN.findall(statement))
    evidence_numbers = set(NUMBER_PATTERN.findall(evidence))

    if not claim_numbers.issubset(evidence_numbers):
        return False

    if claim_terms & NEGATIONS != evidence_terms & NEGATIONS:
        return False

    overlap = (
        len(claim_terms & evidence_terms)
        / len(claim_terms)
    )

    return overlap >= threshold