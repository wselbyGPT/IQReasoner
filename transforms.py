
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from .panel import Panel


@dataclass(frozen=True)
class Transform:
    name: str
    func: Callable[[Panel], Panel]

    def apply(self, panel: Panel) -> Panel:
        return self.func(panel)


def make_transform_library() -> List[Transform]:
    library: List[Transform] = []
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
        library.append(Transform(f"SHIFT({dx:+d},{dy:+d})", lambda p, dx=dx, dy=dy: p.shift(dx, dy)))
    library.extend([
        Transform("ROT90", lambda p: p.rot90(1)),
        Transform("ROT180", lambda p: p.rot90(2)),
        Transform("ROT270", lambda p: p.rot90(3)),
        Transform("FLIP_X", lambda p: p.flip_x()),
        Transform("FLIP_Y", lambda p: p.flip_y()),
        Transform("INVERT", lambda p: p.invert()),
    ])
    return library
