
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .panel import Panel


@dataclass
class FeatureVector:
    fill_count: int
    components: int
    centroid_x: float
    centroid_y: float
    bbox: Optional[Tuple[int, int, int, int]]
    h_sym: float
    v_sym: float


def extract_features(panel: Panel) -> FeatureVector:
    cx, cy = panel.centroid()
    return FeatureVector(
        fill_count=panel.count(),
        components=panel.component_count(),
        centroid_x=cx,
        centroid_y=cy,
        bbox=panel.bbox(),
        h_sym=panel.similarity(panel.flip_x()),
        v_sym=panel.similarity(panel.flip_y()),
    )
