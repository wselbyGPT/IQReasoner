
from __future__ import annotations

from dataclasses import dataclass

from .panel import Panel


@dataclass
class LineHypothesis:
    name: str
    family: str
    prior_score: float
    source_fit_1: float
    source_fit_2: float

    def is_binary(self) -> bool:
        return self.family in {"XOR", "OR", "AND"}


@dataclass
class CandidateResult:
    candidate_index: int
    candidate: Panel
    row_score: float
    col_score: float
    symbolic_score: float
    neural_score: float = 0.5
    fused_score: float = 0.0
    row_name: str = ""
    col_name: str = ""
