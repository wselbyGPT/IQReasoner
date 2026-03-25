
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .panel import GRID, Panel, random_base_panel
from .transforms import Transform


def random_sparse_mask(rng: random.Random, size: int = GRID, max_cells: int = 4) -> Panel:
    count = rng.randint(1, max_cells)
    pts = set()
    while len(pts) < count:
        pts.add((rng.randint(0, size - 1), rng.randint(0, size - 1)))
    return Panel.from_points(sorted(pts), size=size)


def add_growth_cells(panel: Panel, rng: random.Random, delta: int) -> Panel:
    pts = set(panel.points())
    empties = [(x, y) for y in range(panel.size) for x in range(panel.size) if (x, y) not in pts]
    if not empties:
        return panel
    scored = []
    for x, y in empties:
        neighbors = 0
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (nx, ny) in pts:
                neighbors += 1
        scored.append((neighbors, rng.random(), (x, y)))
    scored.sort(reverse=True)
    for _, _, pt in scored[:delta]:
        pts.add(pt)
    return Panel.from_points(sorted(pts), size=panel.size)


def merge_without_overlap(anchor: Panel, mover: Panel) -> Optional[Panel]:
    if anchor.and_(mover).count() > 0:
        return None
    return anchor.or_(mover)


@dataclass
class RavenPuzzle:
    grid: List[Panel]
    choices: List[Panel]
    correct_index: int
    truth_panel: Panel
    row_rule: str
    col_rule: str
    meta: dict = field(default_factory=dict)


class RavenGenerator:
    def __init__(self, rng: random.Random, library: List[Transform]) -> None:
        self.rng = rng
        self.library = library
        self.progression_ops = [t for t in library if t.name.startswith("SHIFT") or t.name.startswith("ROT") or t.name.startswith("FLIP")]
        self.vertical_ops = [t for t in library if t.name in {"SHIFT(+0,+1)", "SHIFT(+0,-1)", "SHIFT(+1,+1)", "SHIFT(-1,+1)", "ROT90", "ROT180", "FLIP_X", "FLIP_Y"}] or self.progression_ops[:]
        self.row_shift_ops = [t for t in library if t.name in {"SHIFT(+1,+0)", "SHIFT(-1,+0)", "SHIFT(+1,+1)", "SHIFT(+1,-1)", "SHIFT(-1,+1)", "SHIFT(-1,-1)"}] or [t for t in library if t.name.startswith("SHIFT")]
        self.col_shift_ops = [t for t in library if t.name in {"SHIFT(+0,+1)", "SHIFT(+0,-1)", "SHIFT(+1,+1)", "SHIFT(-1,+1)", "SHIFT(+1,-1)", "SHIFT(-1,-1)"}] or [t for t in library if t.name.startswith("SHIFT")]

    def _valid_panels(self, panels: Sequence[Panel]) -> bool:
        counts = [p.count() for p in panels]
        if any(c <= 0 or c >= GRID * GRID for c in counts):
            return False
        unique = len({p.cells for p in panels})
        return unique >= 6

    def _near_miss_pool(self, truth: Panel) -> List[Panel]:
        return [
            truth.shift(1, 0), truth.shift(-1, 0), truth.shift(0, 1), truth.shift(0, -1), truth.shift(1, 1), truth.shift(-1, -1),
            truth.rot90(1), truth.rot90(2), truth.flip_x(), truth.flip_y(), truth.invert(),
            truth.or_(truth.shift(1, 0)), truth.xor(truth.shift(1, 0)), truth.and_(truth.shift(1, 0)), truth.subtract(truth.shift(1, 0)),
        ]

    def _make_choices(self, truth: Panel, extra_distractors: Sequence[Panel]) -> Tuple[Optional[List[Panel]], int]:
        seen = {truth.cells}
        unique: List[Panel] = []
        for candidate in list(extra_distractors) + self._near_miss_pool(truth):
            if candidate.cells in seen:
                continue
            if candidate.count() <= 0 or candidate.count() >= GRID * GRID:
                continue
            if truth.similarity(candidate) > 0.985:
                continue
            seen.add(candidate.cells)
            unique.append(candidate)
        if len(unique) < 3:
            return None, -1
        picks = self.rng.sample(unique, 3)
        choices = picks + [truth]
        self.rng.shuffle(choices)
        correct_index = next(i for i, p in enumerate(choices) if p.cells == truth.cells)
        return choices, correct_index

    def _generate_progression_progression(self) -> Optional[RavenPuzzle]:
        base = random_base_panel(self.rng)
        row_op = self.rng.choice(self.progression_ops)
        col_op = self.rng.choice(self.vertical_ops)
        row0 = [base, row_op.apply(base), row_op.apply(row_op.apply(base))]
        row1 = [col_op.apply(p) for p in row0]
        row2 = [col_op.apply(p) for p in row1]
        grid = row0 + row1 + row2
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        extras = [row2[1].shift(1, 0), col_op.apply(row1[2]), row_op.apply(row2[1]), row2[0].xor(row2[1])]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=f"PROG({row_op.name})", col_rule=f"PROG({col_op.name})", meta={"kind": "pp"})

    def _generate_row_binary_col_progression(self, op_name: str) -> Optional[RavenPuzzle]:
        a = random_base_panel(self.rng)
        b = random_sparse_mask(self.rng, max_cells=4) if op_name in {"OR", "XOR"} else random_base_panel(self.rng)
        col_op = self.rng.choice(self.vertical_ops)
        c = a.xor(b) if op_name == "XOR" else a.or_(b) if op_name == "OR" else a.and_(b)
        if c.count() == 0:
            return None
        row0 = [a, b, c]
        row1 = [col_op.apply(p) for p in row0]
        row2 = [col_op.apply(p) for p in row1]
        grid = row0 + row1 + row2
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        extras = [row2[0].or_(row2[1]), row2[0].and_(row2[1]), row2[1], row2[0], truth.or_(row1[2].and_(row2[1]))] if op_name == 'XOR' else [row2[0].xor(row2[1]), row2[0].and_(row2[1]), row2[1], row2[0], truth.subtract(row2[1])] if op_name == 'OR' else [row2[0].xor(row2[1]), row2[0].or_(row2[1]), row2[1].shift(1, 0), row2[0].shift(0, 1)]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        rule_name = f"MASK_{op_name}" if op_name in {"OR", "XOR"} else op_name
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=rule_name, col_rule=f"PROG({col_op.name})", meta={"kind": f"row_{op_name.lower()}"})

    def _generate_row_progression_col_binary(self, op_name: str) -> Optional[RavenPuzzle]:
        a = random_base_panel(self.rng)
        row_op = self.rng.choice(self.progression_ops)
        d = random_sparse_mask(self.rng, max_cells=4) if op_name in {"OR", "XOR"} else random_base_panel(self.rng)
        g = a.xor(d) if op_name == "XOR" else a.or_(d) if op_name == "OR" else a.and_(d)
        if g.count() == 0:
            return None
        col0 = [a, d, g]
        col1 = [row_op.apply(p) for p in col0]
        col2 = [row_op.apply(p) for p in col1]
        grid = [col0[0], col1[0], col2[0], col0[1], col1[1], col2[1], col0[2], col1[2], col2[2]]
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        extras = [grid[2].or_(grid[5]), grid[2].and_(grid[5]), grid[7], grid[5], truth.xor(grid[6])] if op_name == 'XOR' else [grid[2].xor(grid[5]), grid[2].and_(grid[5]), grid[7], grid[5], truth.subtract(grid[6])] if op_name == 'OR' else [grid[2].xor(grid[5]), grid[2].or_(grid[5]), grid[7].shift(0, 1), grid[5].shift(1, 0)]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        rule_name = f"MASK_{op_name}" if op_name in {"OR", "XOR"} else op_name
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=f"PROG({row_op.name})", col_rule=rule_name, meta={"kind": f"col_{op_name.lower()}"})

    def _generate_hard_prog_xor_compositional(self) -> Optional[RavenPuzzle]:
        row_op = self.rng.choice(self.row_shift_ops)
        residual0 = random_base_panel(self.rng)
        residual1 = row_op.apply(residual0)
        residual2 = row_op.apply(residual1)
        if min(residual0.count(), residual1.count(), residual2.count()) == 0:
            return None
        mask0 = random_sparse_mask(self.rng, max_cells=3)
        mask1 = random_sparse_mask(self.rng, max_cells=3)
        mask2 = mask0.xor(mask1)
        if mask2.count() == 0:
            return None
        rows = [[residual.or_(mask) for residual in (residual0, residual1, residual2)] for mask in (mask0, mask1, mask2)]
        grid = rows[0] + rows[1] + rows[2]
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        extras = [residual2, mask2, residual1.or_(mask2), residual2.or_(mask1), residual2.xor(mask2)]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=f"ANCHOR_MOVER({row_op.name})", col_rule="COMMON_XOR", meta={"kind": "hard_prog_xor"})

    def _generate_mask_overlay_matrix(self, op_name: str) -> Optional[RavenPuzzle]:
        row_op = self.rng.choice(self.row_shift_ops)
        residual0 = random_base_panel(self.rng)
        residual1 = row_op.apply(residual0)
        residual2 = row_op.apply(residual1)
        if min(residual0.count(), residual1.count(), residual2.count()) == 0:
            return None
        mask0 = random_sparse_mask(self.rng, max_cells=3)
        mask1 = random_sparse_mask(self.rng, max_cells=3)
        mask2 = mask0.or_(mask1) if op_name == "OR" else mask0.xor(mask1)
        if mask2.count() == 0:
            return None
        rows = [[residual0.or_(mask), residual1.or_(mask), residual2.or_(mask)] for mask in (mask0, mask1, mask2)]
        grid = rows[0] + rows[1] + rows[2]
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        extras = [residual2, mask2, residual2.or_(mask1), residual1.or_(mask2), residual2.xor(mask2)]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=f"ANCHOR_MOVER({row_op.name})", col_rule=f"COMMON_{op_name}", meta={"kind": f"common_{op_name.lower()}"})

    def _generate_count_growth_matrix(self) -> Optional[RavenPuzzle]:
        base = random_base_panel(self.rng)
        delta = self.rng.randint(1, 3)
        col_op = self.rng.choice(self.vertical_ops)
        b = add_growth_cells(base, self.rng, delta)
        c = add_growth_cells(b, self.rng, delta)
        if len({base.cells, b.cells, c.cells}) < 3:
            return None
        row0 = [base, b, c]
        row1 = [col_op.apply(p) for p in row0]
        row2 = [col_op.apply(p) for p in row1]
        grid = row0 + row1 + row2
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        under = add_growth_cells(row2[1], self.rng, max(1, delta - 1))
        over = add_growth_cells(row2[1], self.rng, delta + 1)
        extras = [under, over, row2[1], row2[2].shift(1, 0), truth.subtract(row2[1])]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=f"COUNT(+{delta})", col_rule=f"PROG({col_op.name})", meta={"kind": "count_growth"})

    def _generate_two_object_relation_matrix(self) -> Optional[RavenPuzzle]:
        anchor = random_sparse_mask(self.rng, max_cells=4)
        mover = random_base_panel(self.rng)
        row_op = self.rng.choice(self.row_shift_ops)
        col_op = self.rng.choice(self.col_shift_ops)
        grid: List[Panel] = []
        for r in range(3):
            for c in range(3):
                moved = mover
                for _ in range(c):
                    moved = row_op.apply(moved)
                for _ in range(r):
                    moved = col_op.apply(moved)
                merged = merge_without_overlap(anchor, moved)
                if merged is None or merged.count() == 0:
                    return None
                grid.append(merged)
        if not self._valid_panels(grid):
            return None
        truth = grid[8]
        wrong_row = merge_without_overlap(anchor, row_op.apply(row_op.apply(mover)))
        wrong_col = merge_without_overlap(anchor, col_op.apply(col_op.apply(mover)))
        extras = [p for p in [wrong_row, wrong_col, truth.subtract(anchor), anchor, truth.invert()] if p is not None]
        choices, correct = self._make_choices(truth, extras)
        if choices is None:
            return None
        return RavenPuzzle(grid=grid, choices=choices, correct_index=correct, truth_panel=truth, row_rule=f"ANCHOR_MOVER({row_op.name})", col_rule=f"ANCHOR_MOVER({col_op.name})", meta={"kind": "two_object"})

    def make_puzzle(self) -> RavenPuzzle:
        builders = [
            self._generate_progression_progression,
            lambda: self._generate_row_binary_col_progression("XOR"),
            lambda: self._generate_row_binary_col_progression("OR"),
            lambda: self._generate_row_binary_col_progression("AND"),
            lambda: self._generate_row_progression_col_binary("XOR"),
            lambda: self._generate_row_progression_col_binary("OR"),
            lambda: self._generate_row_progression_col_binary("AND"),
            self._generate_hard_prog_xor_compositional,
            lambda: self._generate_mask_overlay_matrix("OR"),
            lambda: self._generate_mask_overlay_matrix("XOR"),
            self._generate_count_growth_matrix,
            self._generate_two_object_relation_matrix,
        ]
        weights = [0.18, 0.08, 0.06, 0.03, 0.10, 0.06, 0.03, 0.12, 0.10, 0.10, 0.08, 0.06]
        for _ in range(500):
            builder = self.rng.choices(builders, weights=weights, k=1)[0]
            puzzle = builder()
            if puzzle is not None:
                return puzzle
        raise RuntimeError("Failed to generate a Raven puzzle.")
