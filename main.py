from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import curses
import json
import random
import time
from pathlib import Path

from iq_reasoner.dataset import export_dataset
from iq_reasoner.generator import RavenGenerator
from iq_reasoner.neural import (
    CandidateReranker,
    evaluate_ranked_model,
    load_candidate_examples,
    split_examples,
    train_reranker_from_dataset,
)
from iq_reasoner.replay import RunRecorder
from iq_reasoner.solver import RavenSolver
from iq_reasoner.trace import AppState
from iq_reasoner.transforms import make_transform_library
from iq_reasoner.tui import UI

FRAME_DELAY = 0.05


def build_state(seed: int | None = None, record_runs: bool = False, checkpoint: Path | None = None) -> AppState:
    rng = random.Random(seed)
    library = make_transform_library()
    generator = RavenGenerator(rng, library)
    solver = RavenSolver(library)
    reranker = CandidateReranker.load_checkpoint(checkpoint, rng=rng) if checkpoint and checkpoint.exists() else CandidateReranker(rng)
    if checkpoint and checkpoint.exists():
        warm_msg = f'Loaded reranker checkpoint {checkpoint.name}.'
    else:
        reranker.warm_start(generator, solver)
        warm_msg = f'Candidate reranker warm-started on {reranker.stats.warm_samples} matrix-choice samples.'
    recorder = None
    if record_runs:
        run_name = time.strftime('run_%Y%m%dT%H%M%S')
        recorder = RunRecorder(Path(__file__).resolve().parent / 'runs' / run_name)
    state = AppState(rng=rng, generator=generator, solver=solver, reranker=reranker, recorder=recorder)
    state.trace.add(warm_msg)
    state.trace.add(f'Initial train loss {reranker.stats.last_loss:0.3f}.')
    return state


def run_tui(stdscr: curses.window, seed: int | None = None, record_runs: bool = False, checkpoint: Path | None = None) -> None:
    state = build_state(seed=seed, record_runs=record_runs, checkpoint=checkpoint)
    ui = UI(stdscr, state)
    ui.init_curses()
    state.new_puzzle()
    last = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = now - last
        last = now
        key = stdscr.getch()
        if key != -1:
            if key in (ord('q'), ord('Q')):
                break
            if key == ord(' '):
                state.paused = not state.paused
                state.trace.add('Paused.' if state.paused else 'Resumed.')
            elif key in (ord('n'), ord('N')):
                state.trace.add('Manual next Raven puzzle requested.')
                state.new_puzzle()
            elif key in (ord('r'), ord('R')):
                state.trace.add('Reseeding Raven puzzle stream.')
                state.rng.seed(time.time_ns())
                state.new_puzzle()
        state.update(dt)
        ui.draw()
        time.sleep(FRAME_DELAY)


def run_smoke(count: int, seed: int | None = None, checkpoint: Path | None = None) -> dict:
    state = build_state(seed=seed, record_runs=False, checkpoint=checkpoint)
    correct = 0
    family_counts = {}
    for _ in range(count):
        puzzle = state.generator.make_puzzle()
        _, _, candidates = state.solver.solve(puzzle)
        state.reranker.annotate_and_sort(puzzle, candidates)
        if candidates[0].candidate_index == puzzle.correct_index:
            correct += 1
        key = (puzzle.row_rule, puzzle.col_rule)
        family_counts[key] = family_counts.get(key, 0) + 1
    return {'count': count, 'correct': correct, 'accuracy': correct / max(1, count), 'families': {f'{r} | {c}': n for (r, c), n in family_counts.items()}}


def evaluate_checkpoint(dataset_dir: Path, checkpoint: Path, seed: int = 0, val_ratio: float = 0.2) -> dict:
    examples = load_candidate_examples(dataset_dir)
    _, val_items = split_examples(examples, val_ratio=val_ratio, seed=seed)
    grouped = {}
    for item in val_items:
        grouped.setdefault(int(item['puzzle_id']), []).append(item)
    grouped_xs = []
    grouped_targets = []
    for _, items in sorted(grouped.items(), key=lambda kv: kv[0]):
        ordered = sorted(items, key=lambda item: int(item['candidate_index']))
        grouped_xs.append([item['features'] for item in ordered])
        grouped_targets.append(next((idx for idx, item in enumerate(ordered) if int(item['label']) == 1), 0))
    reranker = CandidateReranker.load_checkpoint(checkpoint)
    val_loss, val_top1 = evaluate_ranked_model(reranker.model, grouped_xs, grouped_targets)
    return {'objective': 'group_softmax_ranking', 'val_puzzles': len(grouped_xs), 'val_examples': len(val_items), 'val_loss': val_loss, 'val_top1': val_top1}


def main() -> None:
    parser = argparse.ArgumentParser(description='IQ Reasoner Raven matrix console')
    sub = parser.add_subparsers(dest='command')

    live = sub.add_parser('live', help='run the curses UI')
    live.add_argument('--seed', type=int, default=None)
    live.add_argument('--record-runs', action='store_true')
    live.add_argument('--checkpoint', type=Path, default=None)

    dataset = sub.add_parser('dataset', help='export a larger puzzle dataset')
    dataset.add_argument('--output', type=Path, default=Path('iq_reasoner_dataset'))
    dataset.add_argument('--count', type=int, default=2000)
    dataset.add_argument('--seed', type=int, default=None)
    dataset.add_argument('--no-warm-start', action='store_true')

    train = sub.add_parser('train', help='train reranker from exported dataset')
    train.add_argument('--dataset-dir', type=Path, required=True)
    train.add_argument('--output-dir', type=Path, default=Path('trained_reranker'))
    train.add_argument('--epochs', type=int, default=20)
    train.add_argument('--lr', type=float, default=0.03)
    train.add_argument('--hidden', type=int, default=14)
    train.add_argument('--seed', type=int, default=0)
    train.add_argument('--val-ratio', type=float, default=0.2)

    evaluate = sub.add_parser('eval', help='evaluate checkpoint on dataset split')
    evaluate.add_argument('--dataset-dir', type=Path, required=True)
    evaluate.add_argument('--checkpoint', type=Path, required=True)
    evaluate.add_argument('--seed', type=int, default=0)
    evaluate.add_argument('--val-ratio', type=float, default=0.2)

    smoke = sub.add_parser('smoke', help='quick solver smoke test')
    smoke.add_argument('--count', type=int, default=80)
    smoke.add_argument('--seed', type=int, default=None)
    smoke.add_argument('--checkpoint', type=Path, default=None)

    args = parser.parse_args()
    if args.command in (None, 'live'):
        curses.wrapper(lambda stdscr: run_tui(stdscr, seed=getattr(args, 'seed', None), record_runs=getattr(args, 'record_runs', False), checkpoint=getattr(args, 'checkpoint', None)))
        return
    if args.command == 'dataset':
        manifest = export_dataset(args.output, count=args.count, seed=args.seed, warm_start=not args.no_warm_start)
        print(f"Exported {manifest['count']} puzzles to {args.output}")
        print(f"Top-1 fused accuracy during export: {manifest['top1_rate']:.3f}")
        return
    if args.command == 'train':
        metrics = train_reranker_from_dataset(args.dataset_dir, args.output_dir, epochs=args.epochs, lr=args.lr, hidden=args.hidden, val_ratio=args.val_ratio, seed=args.seed)
        print(json.dumps(metrics, indent=2))
        return
    if args.command == 'eval':
        result = evaluate_checkpoint(args.dataset_dir, args.checkpoint, seed=args.seed, val_ratio=args.val_ratio)
        print(json.dumps(result, indent=2))
        return
    if args.command == 'smoke':
        result = run_smoke(args.count, seed=args.seed, checkpoint=args.checkpoint)
        print(f"Smoke test: {result['correct']}/{result['count']} = {result['accuracy']:.3f}")
        return


if __name__ == '__main__':
    main()
