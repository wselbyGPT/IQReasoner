from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .features import extract_features
from .generator import RavenGenerator, RavenPuzzle
from .hypotheses import CandidateResult
from .panel import GRID
from .solver import RavenSolver


class TinyMLP:
    def __init__(self, n_in: int, n_hidden: int, rng: random.Random) -> None:
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.w1 = [[rng.uniform(-0.35, 0.35) for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [0.0 for _ in range(n_hidden)]
        self.w2 = [rng.uniform(-0.35, 0.35) for _ in range(n_hidden)]
        self.b2 = 0.0

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def hidden(self, x: Sequence[float]) -> List[float]:
        h: List[float] = []
        for i in range(self.n_hidden):
            s = self.b1[i]
            for j in range(self.n_in):
                s += self.w1[i][j] * x[j]
            h.append(math.tanh(s))
        return h

    def score(self, x: Sequence[float]) -> float:
        h = self.hidden(x)
        return self.b2 + sum(self.w2[i] * h[i] for i in range(self.n_hidden))

    def predict(self, x: Sequence[float]) -> float:
        return self._sigmoid(self.score(x))

    @staticmethod
    def _softmax(logits: Sequence[float]) -> List[float]:
        if not logits:
            return []
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        total = sum(exps)
        return [v / total for v in exps]

    def train_epoch_binary(self, xs: Sequence[Sequence[float]], ys: Sequence[float], lr: float = 0.03) -> float:
        if not xs:
            return 0.0
        total_loss = 0.0
        for x, y_true in zip(xs, ys):
            h = self.hidden(x)
            logit = self.b2 + sum(self.w2[i] * h[i] for i in range(self.n_hidden))
            y_hat = min(max(self._sigmoid(logit), 1e-6), 1.0 - 1e-6)
            total_loss += -(y_true * math.log(y_hat) + (1.0 - y_true) * math.log(1.0 - y_hat))
            delta2 = y_hat - y_true
            old_w2 = self.w2[:]
            for i in range(self.n_hidden):
                self.w2[i] -= lr * delta2 * h[i]
            self.b2 -= lr * delta2
            for i in range(self.n_hidden):
                delta1 = (1.0 - h[i] * h[i]) * old_w2[i] * delta2
                for j in range(self.n_in):
                    self.w1[i][j] -= lr * delta1 * x[j]
                self.b1[i] -= lr * delta1
        return total_loss / len(xs)

    def train_epoch_ranked(self, grouped_xs: Sequence[Sequence[Sequence[float]]], grouped_targets: Sequence[int], lr: float = 0.03) -> float:
        if not grouped_xs:
            return 0.0
        total_loss = 0.0
        for xs, correct_idx in zip(grouped_xs, grouped_targets):
            hs = [self.hidden(x) for x in xs]
            logits = [self.b2 + sum(self.w2[i] * h[i] for i in range(self.n_hidden)) for h in hs]
            probs = self._softmax(logits)
            clipped = min(max(probs[correct_idx], 1e-9), 1.0)
            total_loss += -math.log(clipped)

            grad_logits = probs[:]
            grad_logits[correct_idx] -= 1.0
            old_w2 = self.w2[:]

            grad_w2 = [0.0 for _ in range(self.n_hidden)]
            grad_b2 = sum(grad_logits)
            for grad_logit, h in zip(grad_logits, hs):
                for i in range(self.n_hidden):
                    grad_w2[i] += grad_logit * h[i]
            for i in range(self.n_hidden):
                self.w2[i] -= lr * grad_w2[i]
            self.b2 -= lr * grad_b2

            for grad_logit, h, x in zip(grad_logits, hs, xs):
                for i in range(self.n_hidden):
                    delta1 = (1.0 - h[i] * h[i]) * old_w2[i] * grad_logit
                    if delta1 == 0.0:
                        continue
                    for j in range(self.n_in):
                        self.w1[i][j] -= lr * delta1 * x[j]
                    self.b1[i] -= lr * delta1
        return total_loss / len(grouped_xs)

    def to_dict(self) -> dict:
        return {"n_in": self.n_in, "n_hidden": self.n_hidden, "w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    @classmethod
    def from_dict(cls, data: dict) -> "TinyMLP":
        obj = cls(n_in=data['n_in'], n_hidden=data['n_hidden'], rng=random.Random(0))
        obj.w1 = data['w1']
        obj.b1 = data['b1']
        obj.w2 = data['w2']
        obj.b2 = data['b2']
        return obj


@dataclass
class NeuralStats:
    warm_samples: int = 0
    online_updates: int = 0
    last_loss: float = 0.0
    fusion_weight: float = 0.32
    best_val_loss: float = 999.0
    best_val_acc: float = 0.0


class CandidateReranker:
    def __init__(self, rng: random.Random, hidden: int = 14) -> None:
        self.rng = rng
        self.model = TinyMLP(n_in=16, n_hidden=hidden, rng=rng)
        self.stats = NeuralStats()

    def _flags(self, candidate: CandidateResult) -> List[float]:
        row, col = candidate.row_name, candidate.col_name
        return [
            1.0 if (row.startswith('PROG(') or row.startswith('ANCHOR_MOVER(')) else 0.0,
            1.0 if (col.startswith('PROG(') or col.startswith('ANCHOR_MOVER(')) else 0.0,
            1.0 if (row == 'XOR' or row == 'COMMON_XOR') else 0.0,
            1.0 if (col == 'XOR' or col == 'COMMON_XOR') else 0.0,
            1.0 if (row == 'OR' or row == 'COMMON_OR') else 0.0,
            1.0 if (col == 'OR' or col == 'COMMON_OR') else 0.0,
            1.0 if row.startswith('COUNT(') else 0.0,
            1.0 if col.startswith('COUNT(') else 0.0,
        ]

    def feature_vector(self, puzzle: RavenPuzzle, candidate: CandidateResult) -> List[float]:
        feats = extract_features(candidate.candidate)
        return [
            candidate.row_score,
            candidate.col_score,
            candidate.symbolic_score,
            abs(candidate.row_score - candidate.col_score),
            feats.fill_count / float(GRID * GRID),
            feats.components / 8.0,
            feats.centroid_x / float(GRID - 1),
            feats.centroid_y / float(GRID - 1),
        ] + self._flags(candidate)

    def label(self, candidate: CandidateResult, puzzle: RavenPuzzle) -> float:
        return 1.0 if candidate.candidate_index == puzzle.correct_index else 0.0

    def warm_start(self, generator: RavenGenerator, solver: RavenSolver, n_puzzles: int = 54, epochs: int = 4) -> None:
        grouped_xs: List[List[List[float]]] = []
        grouped_targets: List[int] = []
        for _ in range(n_puzzles):
            puzzle = generator.make_puzzle()
            _, _, candidates = solver.solve(puzzle)
            grouped_xs.append([self.feature_vector(puzzle, candidate) for candidate in candidates])
            grouped_targets.append(puzzle.correct_index)
        for _ in range(epochs):
            self.stats.last_loss = self.model.train_epoch_ranked(grouped_xs, grouped_targets, lr=0.035)
        self.stats.warm_samples = len(grouped_xs) * 4

    def annotate_and_sort(self, puzzle: RavenPuzzle, candidates: List[CandidateResult]) -> List[CandidateResult]:
        fw = self.stats.fusion_weight
        logits = [self.model.score(self.feature_vector(puzzle, candidate)) for candidate in candidates]
        probs = self.model._softmax(logits)
        for candidate, nn in zip(candidates, probs):
            candidate.neural_score = nn
            candidate.fused_score = (1.0 - fw) * candidate.symbolic_score + fw * nn
        candidates.sort(key=lambda c: c.fused_score, reverse=True)
        return candidates

    def learn_from_puzzle(self, puzzle: RavenPuzzle, candidates: List[CandidateResult], epochs: int = 2) -> None:
        grouped_xs = [[self.feature_vector(puzzle, c) for c in candidates]]
        grouped_targets = [puzzle.correct_index]
        for _ in range(epochs):
            self.stats.last_loss = self.model.train_epoch_ranked(grouped_xs, grouped_targets, lr=0.028)
        self.stats.online_updates += len(candidates)

    def save_checkpoint(self, path: Path) -> None:
        data = {"model": self.model.to_dict(), "stats": asdict(self.stats), "training_objective": "group_softmax_ranking"}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    @classmethod
    def load_checkpoint(cls, path: Path, rng: random.Random | None = None) -> "CandidateReranker":
        data = json.loads(path.read_text())
        obj = cls(rng=rng or random.Random(0), hidden=data['model']['n_hidden'])
        obj.model = TinyMLP.from_dict(data['model'])
        obj.stats = NeuralStats(**data.get('stats', {}))
        return obj


def load_candidate_examples(dataset_dir: Path) -> List[dict]:
    path = dataset_dir / 'candidate_examples.jsonl'
    examples = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def group_examples_by_puzzle(examples: Sequence[dict]) -> List[List[dict]]:
    grouped: Dict[int, List[dict]] = {}
    for item in examples:
        grouped.setdefault(int(item['puzzle_id']), []).append(item)
    groups = []
    for _, items in sorted(grouped.items(), key=lambda kv: kv[0]):
        ordered = sorted(items, key=lambda item: int(item['candidate_index']))
        groups.append(ordered)
    return groups


def split_examples(examples: List[dict], val_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    groups = group_examples_by_puzzle(examples)
    rng = random.Random(seed)
    items = groups[:]
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_ratio)) if len(items) > 1 else 0
    train_groups, val_groups = items[n_val:], items[:n_val]
    train_items = [item for group in train_groups for item in group]
    val_items = [item for group in val_groups for item in group]
    return train_items, val_items


def _prepare_grouped_training(items: Sequence[dict]) -> Tuple[List[List[List[float]]], List[int]]:
    groups = group_examples_by_puzzle(items)
    grouped_xs: List[List[List[float]]] = []
    grouped_targets: List[int] = []
    for group in groups:
        ordered = sorted(group, key=lambda item: int(item['candidate_index']))
        grouped_xs.append([item['features'] for item in ordered])
        target = next((idx for idx, item in enumerate(ordered) if int(item['label']) == 1), 0)
        grouped_targets.append(target)
    return grouped_xs, grouped_targets


def train_reranker_from_dataset(dataset_dir: Path, output_dir: Path, epochs: int = 20, lr: float = 0.03, hidden: int = 14, val_ratio: float = 0.2, seed: int = 0) -> Dict[str, float]:
    examples = load_candidate_examples(dataset_dir)
    train_items, val_items = split_examples(examples, val_ratio=val_ratio, seed=seed)
    train_grouped_xs, train_grouped_targets = _prepare_grouped_training(train_items)
    val_grouped_xs, val_grouped_targets = _prepare_grouped_training(val_items)

    rng = random.Random(seed)
    reranker = CandidateReranker(rng=rng, hidden=hidden)

    history = []
    best_loss = float('inf')
    best_top1 = 0.0
    best_epoch = -1
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / 'best_reranker.json'
    for epoch in range(1, epochs + 1):
        loss = reranker.model.train_epoch_ranked(train_grouped_xs, train_grouped_targets, lr=lr)
        val_loss, val_top1 = evaluate_ranked_model(reranker.model, val_grouped_xs, val_grouped_targets)
        history.append({"epoch": epoch, "train_loss": loss, "val_loss": val_loss, "val_top1": val_top1})
        if val_loss < best_loss:
            best_loss, best_top1, best_epoch = val_loss, val_top1, epoch
            reranker.stats.best_val_loss = val_loss
            reranker.stats.best_val_acc = val_top1
            reranker.stats.last_loss = loss
            reranker.save_checkpoint(ckpt_path)
    metrics = {
        "objective": "group_softmax_ranking",
        "train_puzzles": len(train_grouped_xs),
        "val_puzzles": len(val_grouped_xs),
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "best_val_top1": best_top1,
    }
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    (output_dir / 'history.json').write_text(json.dumps(history, indent=2))
    return metrics


def evaluate_ranked_model(model: TinyMLP, grouped_xs: Sequence[Sequence[Sequence[float]]], grouped_targets: Sequence[int]) -> Tuple[float, float]:
    if not grouped_xs:
        return 0.0, 0.0
    total_loss = 0.0
    correct = 0
    for xs, target in zip(grouped_xs, grouped_targets):
        logits = [model.score(x) for x in xs]
        probs = model._softmax(logits)
        total_loss += -math.log(min(max(probs[target], 1e-9), 1.0))
        pred = max(range(len(probs)), key=lambda idx: probs[idx])
        if pred == target:
            correct += 1
    return total_loss / len(grouped_xs), correct / len(grouped_xs)


def evaluate_model(model: TinyMLP, xs: Sequence[Sequence[float]], ys: Sequence[float]) -> Tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    total_loss = 0.0
    correct = 0
    for x, y_true in zip(xs, ys):
        y_hat = min(max(model.predict(x), 1e-6), 1.0 - 1e-6)
        total_loss += -(y_true * math.log(y_hat) + (1.0 - y_true) * math.log(1.0 - y_hat))
        pred = 1.0 if y_hat >= 0.5 else 0.0
        if pred == y_true:
            correct += 1
    return total_loss / len(xs), correct / len(xs)
