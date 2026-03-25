from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from .generator import RavenPuzzle
from .hypotheses import CandidateResult
from .panel import panel_to_rows


class RunRecorder:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / 'replay.jsonl'

    def record_puzzle(self, index: int, puzzle: RavenPuzzle, candidates: List[CandidateResult], locked_choice: Optional[int]) -> None:
        record = {
            'index': index,
            'correct_index': puzzle.correct_index,
            'locked_choice': locked_choice,
            'row_rule': puzzle.row_rule,
            'col_rule': puzzle.col_rule,
            'grid': [panel_to_rows(p) for p in puzzle.grid],
            'choices': [panel_to_rows(p) for p in puzzle.choices],
            'candidates': [
                {
                    'candidate_index': c.candidate_index,
                    'row_name': c.row_name,
                    'col_name': c.col_name,
                    'symbolic_score': c.symbolic_score,
                    'neural_score': c.neural_score,
                    'fused_score': c.fused_score,
                }
                for c in candidates
            ],
        }
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')
