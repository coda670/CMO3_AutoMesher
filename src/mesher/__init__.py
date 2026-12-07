"""Milestone 2 dual-channel, multi-topology auto-meshing engine."""

from .alpha_envelope import EnvelopeResult, extract_alpha_envelope
from .mesh_contract import evaluate_mesh_metrics
from .params import PARAM_SPEC_MAP, PARAM_SPECS, MesherParams, ParamSpec, resolve_effective_spacing
from .pipeline import decode_art_mesh_rgba, generate_mesh, replace_art_mesh_with_mesher
from .presets import GUI_PRESETS, PRESETS, get_preset
from .rgb_features import RgbFeatureResult, extract_rgb_features
from .types import MeshContractError, MeshDebugOverlays, MeshMetrics, MeshResult

__all__ = [
    "EnvelopeResult",
    "GUI_PRESETS",
    "MeshContractError",
    "MeshDebugOverlays",
    "MeshMetrics",
    "MeshResult",
    "MesherParams",
    "PARAM_SPECS",
    "PARAM_SPEC_MAP",
    "PRESETS",
    "ParamSpec",
    "RgbFeatureResult",
    "decode_art_mesh_rgba",
    "evaluate_mesh_metrics",
    "extract_alpha_envelope",
    "extract_rgb_features",
    "generate_mesh",
    "get_preset",
    "replace_art_mesh_with_mesher",
    "resolve_effective_spacing",
]
