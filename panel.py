
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

GRID = 8
PANEL_W = GRID * 2
PANEL_H = GRID


@dataclass(frozen=True)
class Panel:
    cells: Tuple[Tuple[int, ...], ...]

    @staticmethod
    def empty(size: int = GRID) -> "Panel":
        return Panel(tuple(tuple(0 for _ in range(size)) for _ in range(size)))

    @staticmethod
    def from_points(points: Sequence[Tuple[int, int]], size: int = GRID) -> "Panel":
        grid = [[0 for _ in range(size)] for _ in range(size)]
        for x, y in points:
            if 0 <= x < size and 0 <= y < size:
                grid[y][x] = 1
        return Panel(tuple(tuple(row) for row in grid))

    @property
    def size(self) -> int:
        return len(self.cells)

    def get(self, x: int, y: int) -> int:
        if 0 <= x < self.size and 0 <= y < self.size:
            return self.cells[y][x]
        return 0

    def count(self) -> int:
        return sum(sum(row) for row in self.cells)

    def invert(self) -> "Panel":
        return Panel(tuple(tuple(0 if cell else 1 for cell in row) for row in self.cells))

    def shift(self, dx: int, dy: int) -> "Panel":
        size = self.size
        grid = [[0 for _ in range(size)] for _ in range(size)]
        for y in range(size):
            for x in range(size):
                if self.cells[y][x]:
                    nx = x + dx
                    ny = y + dy
                    if 0 <= nx < size and 0 <= ny < size:
                        grid[ny][nx] = 1
        return Panel(tuple(tuple(row) for row in grid))

    def rot90(self, k: int = 1) -> "Panel":
        k %= 4
        grid = [list(row) for row in self.cells]
        for _ in range(k):
            grid = [list(row) for row in zip(*grid[::-1])]
        return Panel(tuple(tuple(row) for row in grid))

    def flip_x(self) -> "Panel":
        return Panel(tuple(tuple(row[::-1]) for row in self.cells))

    def flip_y(self) -> "Panel":
        return Panel(tuple(tuple(row) for row in self.cells[::-1]))

    def xor(self, other: "Panel") -> "Panel":
        size = self.size
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                row.append((self.get(x, y) + other.get(x, y)) % 2)
            grid.append(tuple(row))
        return Panel(tuple(grid))

    def or_(self, other: "Panel") -> "Panel":
        size = self.size
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                row.append(1 if self.get(x, y) or other.get(x, y) else 0)
            grid.append(tuple(row))
        return Panel(tuple(grid))

    def and_(self, other: "Panel") -> "Panel":
        size = self.size
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                row.append(1 if self.get(x, y) and other.get(x, y) else 0)
            grid.append(tuple(row))
        return Panel(tuple(grid))

    def subtract(self, other: "Panel") -> "Panel":
        size = self.size
        grid = []
        for y in range(size):
            row = []
            for x in range(size):
                row.append(1 if self.get(x, y) and not other.get(x, y) else 0)
            grid.append(tuple(row))
        return Panel(tuple(grid))

    def points(self) -> List[Tuple[int, int]]:
        return [(x, y) for y in range(self.size) for x in range(self.size) if self.get(x, y)]

    def bbox(self) -> Optional[Tuple[int, int, int, int]]:
        pts = self.points()
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    def centroid(self) -> Tuple[float, float]:
        pts = self.points()
        if not pts:
            return ((self.size - 1) / 2.0, (self.size - 1) / 2.0)
        sx = sum(x for x, _ in pts)
        sy = sum(y for _, y in pts)
        return sx / len(pts), sy / len(pts)

    def normalized(self) -> "Panel":
        bbox = self.bbox()
        if bbox is None:
            return self
        min_x, min_y, _, _ = bbox
        return Panel.from_points([(x - min_x, y - min_y) for x, y in self.points()], size=self.size)

    def signature(self) -> Tuple[Tuple[int, ...], ...]:
        return self.normalized().cells

    def similarity(self, other: "Panel") -> float:
        total = self.size * self.size
        matches = 0
        for y in range(self.size):
            for x in range(self.size):
                matches += 1 if self.get(x, y) == other.get(x, y) else 0
        count_delta = abs(self.count() - other.count()) / max(1, total)
        bbox_self = self.bbox()
        bbox_other = other.bbox()
        bbox_bonus = 1.0 if bbox_self == bbox_other else 0.8
        score = (matches / total) * 0.78 + (1.0 - count_delta) * 0.15 + bbox_bonus * 0.07
        return max(0.0, min(1.0, score))

    def component_count(self) -> int:
        size = self.size
        seen = set()
        comps = 0
        for y in range(size):
            for x in range(size):
                if not self.get(x, y) or (x, y) in seen:
                    continue
                comps += 1
                stack = [(x, y)]
                seen.add((x, y))
                while stack:
                    cx, cy = stack.pop()
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < size and 0 <= ny < size and self.get(nx, ny) and (nx, ny) not in seen:
                            seen.add((nx, ny))
                            stack.append((nx, ny))
        return comps


def normalize_points(points: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    min_x = min(x for x, _ in points)
    min_y = min(y for _, y in points)
    return [(x - min_x, y - min_y) for x, y in points]


BASE_SHAPES: List[List[Tuple[int, int]]] = [
    [(0, 0), (1, 0), (0, 1), (1, 1)],
    [(0, 0), (0, 1), (0, 2), (1, 2)],
    [(0, 1), (1, 1), (2, 1), (1, 0)],
    [(0, 0), (1, 0), (1, 1), (2, 1)],
    [(0, 0), (1, 0), (2, 0), (3, 0)],
    [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)],
    [(0, 0), (1, 0), (2, 0), (2, 1)],
    [(0, 0), (1, 0), (1, 1)],
    [(0, 0), (0, 1), (1, 1), (1, 2)],
    [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2)],
    [(1, 0), (0, 1), (1, 1), (2, 1)],
    [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2)],
    [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)],
    [(0, 1), (1, 0), (1, 1), (2, 0)],
]


def random_base_panel(rng: random.Random, size: int = GRID) -> Panel:
    shape = normalize_points(rng.choice(BASE_SHAPES))
    panel = Panel.from_points(shape, size=size)
    for _ in range(rng.randint(0, 3)):
        panel = panel.rot90(1)
    if rng.random() < 0.35:
        panel = panel.flip_x()
    if rng.random() < 0.20:
        panel = panel.flip_y()

    bbox = panel.bbox()
    if bbox is None:
        return panel
    min_x, min_y, max_x, max_y = bbox
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    max_dx = max(0, size - width)
    max_dy = max(0, size - height)
    dx = rng.randint(0, max_dx) - min_x
    dy = rng.randint(0, max_dy) - min_y
    return panel.shift(dx, dy)


def panel_to_rows(panel: Panel) -> List[str]:
    return [''.join('1' if c else '0' for c in row) for row in panel.cells]


def panel_from_rows(rows: Sequence[str]) -> Panel:
    return Panel(tuple(tuple(1 if ch == '1' else 0 for ch in row.strip()) for row in rows))
