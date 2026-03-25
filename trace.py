
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

from .generator import RavenGenerator, RavenPuzzle
from .hypotheses import CandidateResult, LineHypothesis
from .neural import CandidateReranker
from .replay import RunRecorder
from .solver import RavenSolver


class TraceLog:
    def __init__(self, capacity: int = 20) -> None:
        self.capacity = capacity
        self.lines: List[str] = []

    def add(self, msg: str) -> None:
        stamp = time.strftime('%H:%M:%S')
        self.lines.append(f'[{stamp}] {msg}')
        self.lines = self.lines[-self.capacity:]


@dataclass
class AppState:
    rng: random.Random
    generator: RavenGenerator
    solver: RavenSolver
    reranker: CandidateReranker
    recorder: Optional[RunRecorder] = None
    puzzle: Optional[RavenPuzzle] = None
    row_hyps: List[LineHypothesis] = field(default_factory=list)
    col_hyps: List[LineHypothesis] = field(default_factory=list)
    candidate_results: List[CandidateResult] = field(default_factory=list)
    trace: TraceLog = field(default_factory=lambda: TraceLog(20))
    paused: bool = False
    phase: int = 0
    phase_t: float = 0.0
    locked_choice: Optional[int] = None
    reveal_truth: bool = False
    puzzle_counter: int = 0
    trained_current_puzzle: bool = False

    def new_puzzle(self) -> None:
        self.puzzle = self.generator.make_puzzle()
        self.row_hyps, self.col_hyps, candidates = self.solver.solve(self.puzzle)
        self.candidate_results = self.reranker.annotate_and_sort(self.puzzle, candidates)
        self.phase = 0
        self.phase_t = 0.0
        self.locked_choice = None
        self.reveal_truth = False
        self.puzzle_counter += 1
        self.trained_current_puzzle = False
        self.trace.add(f'Loaded Raven matrix #{self.puzzle_counter}.')
        self.trace.add('Scanning row analogies across first two rows.')
        self.trace.add('Scanning column analogies across first two columns.')
        self.trace.add('Testing progression, common-mask, count-growth, and anchor/mover hypotheses.')
        self.trace.add('Fusing row-3 and col-3 completion scores.')

    def update(self, dt: float) -> None:
        if self.paused or self.puzzle is None:
            return
        self.phase_t += dt
        if self.phase == 0 and self.phase_t > 0.9:
            self.phase = 1
            self.phase_t = 0.0
            if self.row_hyps:
                self.trace.add(f'Top row rule: {self.row_hyps[0].name} ({self.row_hyps[0].prior_score:0.2f}).')
        elif self.phase == 1 and self.phase_t > 1.0:
            self.phase = 2
            self.phase_t = 0.0
            if self.col_hyps:
                self.trace.add(f'Top col rule: {self.col_hyps[0].name} ({self.col_hyps[0].prior_score:0.2f}).')
        elif self.phase == 2 and self.phase_t > 1.1:
            self.phase = 3
            self.phase_t = 0.0
            if self.candidate_results:
                self.locked_choice = self.candidate_results[0].candidate_index
                lead = self.candidate_results[0]
                self.trace.add(f'Candidate {lead.candidate_index + 1} promoted | row={lead.row_name} col={lead.col_name} | S={lead.symbolic_score:0.2f} N={lead.neural_score:0.2f}.')
        elif self.phase == 3 and self.phase_t > 1.2:
            self.phase = 4
            self.phase_t = 0.0
            self.reveal_truth = True
            if self.locked_choice == self.puzzle.correct_index:
                self.trace.add('Row/column agreement matched the hidden panel.')
            else:
                self.trace.add('Row/column agreement missed. Inspect rival matrix hypotheses.')
            if not self.trained_current_puzzle:
                self.reranker.learn_from_puzzle(self.puzzle, self.candidate_results)
                self.trained_current_puzzle = True
                self.trace.add(f'Online candidate reranker update applied. loss={self.reranker.stats.last_loss:0.3f}')
                if self.recorder:
                    self.recorder.record_puzzle(self.puzzle_counter, self.puzzle, self.candidate_results, self.locked_choice)
        elif self.phase == 4 and self.phase_t > 2.8:
            self.new_puzzle()
