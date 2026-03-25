
from __future__ import annotations

from typing import List, Tuple

from .generator import RavenPuzzle
from .hypotheses import CandidateResult, LineHypothesis
from .panel import Panel
from .transforms import Transform


class RavenSolver:
    def __init__(self, library: List[Transform]) -> None:
        self.library = library
        self.by_name = {t.name: t for t in library}

    def _subset_score(self, a: Panel, b: Panel) -> float:
        if a.count() == 0:
            return 1.0
        missing = a.subtract(b).count()
        return max(0.0, 1.0 - missing / float(max(1, a.count())))

    def _progression_fit(self, op: Transform, a: Panel, b: Panel, c: Panel) -> float:
        return 0.5 * op.apply(a).similarity(b) + 0.5 * op.apply(b).similarity(c)

    def _progression_candidate_fit(self, op: Transform, a: Panel, b: Panel, candidate: Panel) -> float:
        return 0.5 * op.apply(a).similarity(b) + 0.5 * op.apply(b).similarity(candidate)

    def _binary_fit(self, op_name: str, a: Panel, b: Panel, c: Panel) -> float:
        return a.xor(b).similarity(c) if op_name == 'XOR' else a.or_(b).similarity(c) if op_name == 'OR' else a.and_(b).similarity(c)

    def _binary_candidate_fit(self, op_name: str, a: Panel, b: Panel, candidate: Panel) -> float:
        return self._binary_fit(op_name, a, b, candidate)

    def _common_binary_fit(self, op_name: str, a: Panel, b: Panel, c: Panel) -> float:
        anchor = a.and_(b).and_(c)
        ra, rb, rc = a.subtract(anchor), b.subtract(anchor), c.subtract(anchor)
        if max(ra.count(), rb.count(), rc.count()) == 0:
            return 0.0
        base = self._binary_fit(op_name, ra, rb, rc)
        weight = min(1.0, anchor.count() / 3.0)
        return 0.75 * base + 0.25 * weight

    def _common_binary_candidate_fit(self, op_name: str, a: Panel, b: Panel, candidate: Panel) -> float:
        anchor = a.and_(b)
        ra, rb, rc = a.subtract(anchor), b.subtract(anchor), candidate.subtract(anchor)
        base = self._binary_candidate_fit(op_name, ra, rb, rc)
        anchor_present = self._subset_score(anchor, candidate)
        return 0.68 * base + 0.32 * anchor_present

    def _count_growth_fit(self, k: int, a: Panel, b: Panel, c: Panel) -> float:
        d1, d2 = b.count() - a.count(), c.count() - b.count()
        count_fit = max(0.0, 1.0 - (abs(d1 - k) + abs(d2 - k)) / float(max(2, abs(k) * 2 + 1)))
        subset_fit = 0.5 * self._subset_score(a, b) + 0.5 * self._subset_score(b, c) if k >= 0 else 0.5 * self._subset_score(b, a) + 0.5 * self._subset_score(c, b)
        return 0.62 * count_fit + 0.38 * subset_fit

    def _count_growth_candidate_fit(self, k: int, a: Panel, b: Panel, candidate: Panel) -> float:
        d1, d2 = b.count() - a.count(), candidate.count() - b.count()
        count_fit = max(0.0, 1.0 - (abs(d1 - k) + abs(d2 - k)) / float(max(2, abs(k) * 2 + 1)))
        subset_fit = 0.5 * self._subset_score(a, b) + 0.5 * self._subset_score(b, candidate) if k >= 0 else 0.5 * self._subset_score(b, a) + 0.5 * self._subset_score(candidate, b)
        return 0.62 * count_fit + 0.38 * subset_fit

    def _anchor_mover_fit(self, op: Transform, a: Panel, b: Panel, c: Panel) -> float:
        anchor = a.and_(b).and_(c)
        if anchor.count() == 0:
            return 0.0
        ra, rb, rc = a.subtract(anchor), b.subtract(anchor), c.subtract(anchor)
        if min(ra.count(), rb.count(), rc.count()) == 0:
            return 0.0
        prog = self._progression_fit(op, ra, rb, rc)
        anchor_weight = min(1.0, anchor.count() / 4.0)
        return 0.7 * prog + 0.3 * anchor_weight

    def _anchor_mover_candidate_fit(self, op: Transform, a: Panel, b: Panel, candidate: Panel) -> float:
        anchor = a.and_(b)
        if anchor.count() == 0:
            return 0.0
        ra, rb, rc = a.subtract(anchor), b.subtract(anchor), candidate.subtract(anchor)
        if min(ra.count(), rb.count(), rc.count()) == 0:
            return 0.0
        prog = self._progression_candidate_fit(op, ra, rb, rc)
        anchor_present = self._subset_score(anchor, candidate)
        return 0.7 * prog + 0.3 * anchor_present

    def infer_shared_line_hypotheses(self, l1: Tuple[Panel, Panel, Panel], l2: Tuple[Panel, Panel, Panel]) -> List[LineHypothesis]:
        a1, b1, c1 = l1
        a2, b2, c2 = l2
        results: List[LineHypothesis] = []
        for op in self.library:
            fit1, fit2 = self._progression_fit(op, a1, b1, c1), self._progression_fit(op, a2, b2, c2)
            prior = 0.5 * (fit1 + fit2) - abs(fit1 - fit2) * 0.15
            results.append(LineHypothesis(name=f"PROG({op.name})", family=f"PROG:{op.name}", prior_score=prior, source_fit_1=fit1, source_fit_2=fit2))
        for op_name in ['XOR', 'OR', 'AND']:
            fit1, fit2 = self._binary_fit(op_name, a1, b1, c1), self._binary_fit(op_name, a2, b2, c2)
            prior = 0.5 * (fit1 + fit2) - abs(fit1 - fit2) * 0.15
            results.append(LineHypothesis(name=op_name, family=op_name, prior_score=prior, source_fit_1=fit1, source_fit_2=fit2))
            common1, common2 = self._common_binary_fit(op_name, a1, b1, c1), self._common_binary_fit(op_name, a2, b2, c2)
            common_prior = 0.5 * (common1 + common2) - abs(common1 - common2) * 0.12
            results.append(LineHypothesis(name=f"COMMON_{op_name}", family=f"COMMON:{op_name}", prior_score=common_prior, source_fit_1=common1, source_fit_2=common2))
        for k in range(1, 5):
            fit1, fit2 = self._count_growth_fit(k, a1, b1, c1), self._count_growth_fit(k, a2, b2, c2)
            prior = 0.5 * (fit1 + fit2) - abs(fit1 - fit2) * 0.10
            results.append(LineHypothesis(name=f"COUNT(+{k})", family=f"COUNT:{k}", prior_score=prior, source_fit_1=fit1, source_fit_2=fit2))
        for op in [t for t in self.library if t.name.startswith('SHIFT')]:
            fit1, fit2 = self._anchor_mover_fit(op, a1, b1, c1), self._anchor_mover_fit(op, a2, b2, c2)
            prior = 0.5 * (fit1 + fit2) - abs(fit1 - fit2) * 0.10
            results.append(LineHypothesis(name=f"ANCHOR_MOVER({op.name})", family=f"ANCHOR:{op.name}", prior_score=prior, source_fit_1=fit1, source_fit_2=fit2))
        results.sort(key=lambda r: r.prior_score, reverse=True)
        return results

    def score_candidate_with_hypothesis(self, hyp: LineHypothesis, a: Panel, b: Panel, candidate: Panel) -> float:
        if hyp.family.startswith('PROG:'):
            line_fit = self._progression_candidate_fit(self.by_name[hyp.family.split(':',1)[1]], a, b, candidate)
        elif hyp.family.startswith('COMMON:'):
            line_fit = self._common_binary_candidate_fit(hyp.family.split(':',1)[1], a, b, candidate)
        elif hyp.family.startswith('COUNT:'):
            line_fit = self._count_growth_candidate_fit(int(hyp.family.split(':',1)[1]), a, b, candidate)
        elif hyp.family.startswith('ANCHOR:'):
            line_fit = self._anchor_mover_candidate_fit(self.by_name[hyp.family.split(':',1)[1]], a, b, candidate)
        else:
            line_fit = self._binary_candidate_fit(hyp.family, a, b, candidate)
        return 0.58 * hyp.prior_score + 0.42 * line_fit

    def solve(self, puzzle: RavenPuzzle) -> Tuple[List[LineHypothesis], List[LineHypothesis], List[CandidateResult]]:
        g = puzzle.grid
        row_hyps = self.infer_shared_line_hypotheses((g[0], g[1], g[2]), (g[3], g[4], g[5]))
        col_hyps = self.infer_shared_line_hypotheses((g[0], g[3], g[6]), (g[1], g[4], g[7]))
        candidates: List[CandidateResult] = []
        for idx, candidate in enumerate(puzzle.choices):
            best_row_score, best_row_name = -1.0, ''
            for hyp in row_hyps[:20]:
                score = self.score_candidate_with_hypothesis(hyp, g[6], g[7], candidate)
                if score > best_row_score:
                    best_row_score, best_row_name = score, hyp.name
            best_col_score, best_col_name = -1.0, ''
            for hyp in col_hyps[:20]:
                score = self.score_candidate_with_hypothesis(hyp, g[2], g[5], candidate)
                if score > best_col_score:
                    best_col_score, best_col_name = score, hyp.name
            candidates.append(CandidateResult(candidate_index=idx, candidate=candidate, row_score=best_row_score, col_score=best_col_score, symbolic_score=0.5 * (best_row_score + best_col_score), row_name=best_row_name, col_name=best_col_name))
        candidates.sort(key=lambda r: r.symbolic_score, reverse=True)
        return row_hyps, col_hyps, candidates
