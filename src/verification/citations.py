"""Parse and heuristically verify citations in generated answers."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Sequence

_CITATION = re.compile(r"\[SOURCE\s+(\d+)\]", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")

@dataclass(frozen=True)
class CitationVerdict:
    claim: str
    citation_numbers: list[int]
    supported: bool
    overlap: float
    reason: str

def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))

def _claims(answer: str) -> list[str]:
    pattern = r"[^.!?]+[.!?](?:\s*\[SOURCE\s+\d+\])?"
    claims = [match.group(0).strip() for match in re.finditer(pattern, answer, re.IGNORECASE)]
    consumed = " ".join(claims)
    remainder = answer.replace(consumed, "", 1).strip()
    if remainder:
        claims.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", remainder) if part.strip())
    return claims

def verify_citations(answer: str, contexts: Sequence[str], minimum_overlap: float = 0.3) -> list[CitationVerdict]:
    """Verify each sentence's cited source using unique-word overlap."""
    if not 0 <= minimum_overlap <= 1: raise ValueError("minimum_overlap must be between 0 and 1")
    verdicts = []
    for claim in _claims(answer):
        numbers = [int(number) for number in _CITATION.findall(claim)]
        if not numbers:
            verdicts.append(CitationVerdict(claim, [], False, 0.0, "No source citation found."))
            continue
        valid = [n for n in numbers if 1 <= n <= len(contexts)]
        if not valid:
            verdicts.append(CitationVerdict(claim, numbers, False, 0.0, "Citation points to unavailable context."))
            continue
        claim_words = _words(_CITATION.sub("", claim))
        best = max((len(claim_words & _words(contexts[n - 1])) / max(len(claim_words), 1) for n in valid), default=0.0)
        supported = best >= minimum_overlap
        reason = "Cited context shares enough claim terms." if supported else "Cited context has insufficient claim-term overlap."
        verdicts.append(CitationVerdict(claim, numbers, supported, best, reason))
    return verdicts

