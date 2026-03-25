# iq_reasoner

A curses-based Raven-style 3x3 matrix reasoner with:
- symbolic row/column hypothesis search
- a lightweight neural candidate reranker
- dataset export, replay logging, and offline training

## Run live mode

From the parent directory:

```bash
python3 -m iq_reasoner live
```

Or from inside the project directory:

```bash
python3 main.py live
```

## Quick smoke test

```bash
python3 main.py smoke --count 80
```

## Export a larger dataset

```bash
python3 main.py dataset --count 5000 --output runs/dataset_5000
```

This writes:
- `puzzles.jsonl`
- `candidate_examples.jsonl`
- `manifest.json`

## Train the reranker

```bash
python3 main.py train --dataset-dir runs/dataset_5000 --output-dir runs/reranker_v2 --epochs 25
```

The reranker now trains with a **group softmax ranking objective**:
- each puzzle contributes one 4-candidate training group
- the model learns to rank the correct candidate above the three distractors
- validation is split by **whole puzzle**, not by individual candidates

Training output:
- `best_reranker.json`
- `metrics.json`
- `history.json`

## Evaluate a checkpoint

```bash
python3 main.py eval --dataset-dir runs/dataset_5000 --checkpoint runs/reranker_v2/best_reranker.json
```

This reports puzzle-level validation metrics:
- `val_loss`
- `val_top1`

## Use a trained checkpoint in live mode

```bash
python3 main.py live --checkpoint runs/reranker_v2/best_reranker.json
```
