from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict

from .generator import RavenGenerator
from .neural import CandidateReranker
from .panel import panel_to_rows
from .solver import RavenSolver
from .transforms import make_transform_library


def export_dataset(output_dir: Path, count: int = 2000, seed: int | None = None, warm_start: bool = True) -> Dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    library = make_transform_library()
    generator = RavenGenerator(rng, library)
    solver = RavenSolver(library)
    reranker = CandidateReranker(rng)
    if warm_start:
        reranker.warm_start(generator, solver)

    puzzles_path = output_dir / 'puzzles.jsonl'
    candidate_path = output_dir / 'candidate_examples.jsonl'
    family_counts: Dict[str, int] = {}
    top1 = 0
    with puzzles_path.open('w', encoding='utf-8') as fpuz, candidate_path.open('w', encoding='utf-8') as fex:
        for idx in range(count):
            puzzle = generator.make_puzzle()
            row_hyps, col_hyps, candidates = solver.solve(puzzle)
            reranker.annotate_and_sort(puzzle, candidates)
            if candidates[0].candidate_index == puzzle.correct_index:
                top1 += 1
            family_key = f"{puzzle.row_rule} | {puzzle.col_rule}"
            family_counts[family_key] = family_counts.get(family_key, 0) + 1
            puzzle_record = {
                'id': idx,
                'grid': [panel_to_rows(p) for p in puzzle.grid],
                'choices': [panel_to_rows(p) for p in puzzle.choices],
                'correct_index': puzzle.correct_index,
                'row_rule': puzzle.row_rule,
                'col_rule': puzzle.col_rule,
                'meta': puzzle.meta,
                'row_hypotheses': [{'name': h.name, 'score': h.prior_score} for h in row_hyps[:8]],
                'col_hypotheses': [{'name': h.name, 'score': h.prior_score} for h in col_hyps[:8]],
            }
            fpuz.write(json.dumps(puzzle_record) + '\n')
            for cand in candidates:
                feature_vec = reranker.feature_vector(puzzle, cand)
                ex = {
                    'puzzle_id': idx,
                    'candidate_index': cand.candidate_index,
                    'label': 1 if cand.candidate_index == puzzle.correct_index else 0,
                    'row_rule': puzzle.row_rule,
                    'col_rule': puzzle.col_rule,
                    'row_name': cand.row_name,
                    'col_name': cand.col_name,
                    'row_score': cand.row_score,
                    'col_score': cand.col_score,
                    'symbolic_score': cand.symbolic_score,
                    'neural_score': cand.neural_score,
                    'fused_score': cand.fused_score,
                    'features': feature_vec,
                }
                fex.write(json.dumps(ex) + '\n')
    manifest = {
        'count': count,
        'candidate_examples': count * 4,
        'top1_rate': top1 / max(1, count),
        'family_counts': family_counts,
        'warm_start': warm_start,
        'seed': seed,
    }
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
