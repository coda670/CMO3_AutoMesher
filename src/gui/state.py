"""Project state, immutable mesh snapshots, and custom JSON preset persistence."""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from cmo3_io import ArtMeshInfo, Cmo3Document
from mesher import MeshContractError, MeshResult, MesherParams
from mesher.params import normalize_guide_lines


def _f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


@dataclass(frozen=True)
class MeshSnapshot:
    """Immutable geometry/UV snapshot of an ArtMesh for Undo/Redo and Restore."""

    positions: tuple[tuple[float, float], ...]
    uvs: tuple[tuple[float, float], ...]
    indices: tuple[int, ...]

    @classmethod
    def from_art_mesh(cls, mesh_info: ArtMeshInfo) -> "MeshSnapshot":
        return cls(
            positions=tuple((_f32(x), _f32(y)) for x, y in mesh_info.positions),
            uvs=tuple((_f32(u), _f32(v)) for u, v in mesh_info.uvs),
            indices=tuple(int(i) for i in mesh_info.indices),
        )


class CustomPresetStore:
    """Persist user-defined MesherParams presets to a JSON file."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            if getattr(sys, "frozen", False):
                # Portable build: keep presets next to the .exe
                path = Path(sys.executable).resolve().parent / "presets.json"
            else:
                path = Path.home() / ".cmo3_automesher" / "presets.json"
        self.path = path
        self._presets: dict[str, dict] = {}
        self.reload()

    def reload(self) -> None:
        if not self.path.exists():
            self._presets = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._presets = {
                    str(k): v for k, v in raw.items() if isinstance(v, dict)
                }
            else:
                self._presets = {}
        except Exception:
            self._presets = {}

    def list_names(self) -> list[str]:
        return sorted(self._presets.keys())

    def has(self, name: str) -> bool:
        return name in self._presets

    def get(self, name: str) -> MesherParams:
        if name not in self._presets:
            raise KeyError(f"Unknown custom preset: {name!r}")
        data = dict(self._presets[name])
        data.pop("guide_lines", None)
        return MesherParams.from_dict(data)

    def save(self, name: str, params: MesherParams) -> None:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Preset name cannot be empty")
        data = params.to_dict()
        data.pop("guide_lines", None)
        data.pop("character_ref_side_px", None)
        self._presets[clean_name] = data
        self._flush()

    def delete(self, name: str) -> bool:
        if name not in self._presets:
            return False
        del self._presets[name]
        self._flush()
        return True

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._presets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


@dataclass
class ProjectState:
    """In-memory editing state for a loaded ``Cmo3Document``."""

    doc: Cmo3Document | None = None
    original_snapshots: dict[str, MeshSnapshot] = field(default_factory=dict)
    modified_guids: set[str] = field(default_factory=set)
    guide_lines_by_guid: dict[str, list[list[tuple[float, float]]]] = field(default_factory=dict)
    excluded_features_by_guid: dict[str, set[str]] = field(default_factory=dict)
    preview_results: dict[str, MeshResult] = field(default_factory=dict)
    visibility_overrides: dict[str, bool] = field(default_factory=dict)
    render_order: list[ArtMeshInfo] = field(default_factory=list)
    mesh_by_guid: dict[str, ArtMeshInfo] = field(default_factory=dict)
    character_ref_side_px: float = 0.0

    def load_document(self, doc: Cmo3Document) -> None:
        from mesher.pipeline import compute_document_character_scale_px

        self.doc = doc
        self.original_snapshots.clear()
        self.modified_guids.clear()
        self.guide_lines_by_guid.clear()
        self.excluded_features_by_guid.clear()
        self.preview_results.clear()
        self.visibility_overrides.clear()
        self.render_order = doc.get_render_order()
        self.character_ref_side_px = compute_document_character_scale_px(doc)
        self.mesh_by_guid = {}
        for m in doc.art_meshes:
            if m.guid_uuid:
                self.mesh_by_guid[m.guid_uuid] = m
                self.original_snapshots[m.guid_uuid] = MeshSnapshot.from_art_mesh(m)
                self.visibility_overrides[m.guid_uuid] = doc.get_effective_visibility(m)

    def is_mesh_visible(self, guid: str) -> bool:
        return self.visibility_overrides.get(guid, True)

    def set_mesh_visible(self, guid: str, visible: bool) -> None:
        self.visibility_overrides[guid] = bool(visible)

    def get_guide_lines(self, guid: str) -> list[list[tuple[float, float]]]:
        return [list(poly) for poly in self.guide_lines_by_guid.get(guid, [])]

    def set_guide_lines(
        self,
        guid: str,
        lines: Sequence[Sequence[tuple[float, float]]] | None,
    ) -> None:
        cleaned = normalize_guide_lines(lines)
        if cleaned:
            self.guide_lines_by_guid[guid] = cleaned
        else:
            self.guide_lines_by_guid.pop(guid, None)

    def clear_guide_lines(self, guid: str) -> None:
        self.guide_lines_by_guid.pop(guid, None)

    def get_excluded_features(self, guid: str) -> set[str]:
        return set(self.excluded_features_by_guid.get(guid, set()))

    def add_excluded_feature(self, guid: str, feature_id: str) -> None:
        if guid and feature_id:
            self.excluded_features_by_guid.setdefault(guid, set()).add(feature_id)

    def clear_excluded_features(self, guid: str) -> None:
        self.excluded_features_by_guid.pop(guid, None)

    def apply_mesh_result(
        self,
        mesh_info: ArtMeshInfo,
        result: MeshResult,
        allow_bound: bool = False,
    ) -> tuple[MeshSnapshot, MeshSnapshot]:
        """Validate *result* contract, mutate *doc*, and return ``(before, after)`` snapshots."""
        if self.doc is None:
            raise RuntimeError("No .cmo3 document loaded")
        if not result.metrics.is_geometrically_valid or not result.points or not result.triangles:
            reasons = "; ".join(result.metrics.contract_failures) or "无效网格结果"
            raise MeshContractError(f"网格未通过几何契约校验，拒绝更新: {reasons}")

        before = MeshSnapshot.from_art_mesh(mesh_info)
        self.doc.replace_art_mesh(
            mesh_info=mesh_info,
            raster_px_points=result.points,
            triangles=result.triangles,
            allow_bound=allow_bound,
        )
        after = MeshSnapshot.from_art_mesh(mesh_info)
        self.preview_results[mesh_info.guid_uuid] = result
        self._sync_modified_flag(mesh_info, after)
        return before, after

    def restore_snapshot(
        self,
        mesh_info: ArtMeshInfo,
        snapshot: MeshSnapshot,
        allow_bound: bool = True,
    ) -> None:
        """Restore *mesh_info* in *doc* to an exact ``MeshSnapshot``."""
        if self.doc is None:
            raise RuntimeError("No .cmo3 document loaded")
        self.doc.apply_raw_mesh_snapshot(
            mesh_info=mesh_info,
            positions=snapshot.positions,
            uvs=snapshot.uvs,
            indices=snapshot.indices,
            allow_bound=allow_bound,
        )
        self._sync_modified_flag(mesh_info, snapshot)

    def _sync_modified_flag(self, mesh_info: ArtMeshInfo, current: MeshSnapshot) -> None:
        orig = self.original_snapshots.get(mesh_info.guid_uuid)
        if orig is not None and current == orig:
            self.modified_guids.discard(mesh_info.guid_uuid)
        else:
            self.modified_guids.add(mesh_info.guid_uuid)
