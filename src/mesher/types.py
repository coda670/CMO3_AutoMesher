"""Core data structures, telemetry metrics, and contract error types for ``src/mesher``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .params import MesherParams


class MeshContractError(RuntimeError):
    """Raised when generated mesh fails quality/coverage contracts across all fallback stages."""


@dataclass
class MeshMetrics:
    """Quantitative telemetry returned for every generated mesh."""

    vertex_count: int
    triangle_count: int
    min_angle_deg: float
    p5_angle_deg: float
    max_aspect_ratio: float
    alpha_coverage_ratio: float
    soft_alpha_coverage_ratio: float
    overlap_ratio: float
    flipped_triangle_count: int
    elapsed_ms: float
    outer_rim_active: bool = False
    fallback_stage: str = "none"
    passed_contract: bool = True
    contract_failures: list[str] = field(default_factory=list)
    auto_feature_line_count: int = 0

    @property
    def is_geometrically_valid(self) -> bool:
        """True if topology has >=1 valid triangle, zero flips, Cubism-safe vertices, and <=2.5% overlap."""
        return (
            3 <= self.vertex_count <= 32767
            and self.triangle_count >= 1
            and self.flipped_triangle_count == 0
            and self.overlap_ratio <= 0.025
        )

    @property
    def has_low_soft_coverage(self) -> bool:
        """True if faint alpha=1..7 soft fringe coverage is below 98.0%."""
        return self.soft_alpha_coverage_ratio < 0.980

    def to_dict(self) -> dict[str, object]:
        return {
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "min_angle_deg": round(self.min_angle_deg, 2),
            "p5_angle_deg": round(self.p5_angle_deg, 2),
            "max_aspect_ratio": round(self.max_aspect_ratio, 3),
            "alpha_coverage_ratio": round(self.alpha_coverage_ratio, 5),
            "soft_alpha_coverage_ratio": round(self.soft_alpha_coverage_ratio, 5),
            "overlap_ratio": round(self.overlap_ratio, 5),
            "flipped_triangle_count": self.flipped_triangle_count,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "outer_rim_active": self.outer_rim_active,
            "fallback_stage": self.fallback_stage,
            "passed_contract": self.passed_contract,
            "contract_failures": list(self.contract_failures),
            "auto_feature_line_count": self.auto_feature_line_count,
        }


@dataclass
class MeshDebugOverlays:
    """Intermediate geometric and photometric overlays for visualization and GUI."""

    outer_contours: list[np.ndarray] = field(default_factory=list)
    outer_rim_contours: list[np.ndarray] = field(default_factory=list)
    hole_contours: list[np.ndarray] = field(default_factory=list)
    inner_contours: list[np.ndarray] = field(default_factory=list)
    rgb_gradient_map: np.ndarray | None = None
    rgb_feature_lines: list[np.ndarray] = field(default_factory=list)
    rgb_feature_ids: list[str] = field(default_factory=list)
    guide_lines: list[np.ndarray] = field(default_factory=list)


@dataclass
class MeshResult:
    """Full output of the meshing pipeline in Raster pixel coordinates."""

    points: list[tuple[float, float]]
    triangles: list[tuple[int, int, int]]
    metrics: MeshMetrics
    params: "MesherParams"
    overlays: MeshDebugOverlays
