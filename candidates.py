
from __future__ import annotations

from typing import Iterable, List

from .hypotheses import CandidateResult


def top_candidates(candidates: Iterable[CandidateResult], limit: int = 4) -> List[CandidateResult]:
    return sorted(candidates, key=lambda c: c.fused_score if c.fused_score else c.symbolic_score, reverse=True)[:limit]
