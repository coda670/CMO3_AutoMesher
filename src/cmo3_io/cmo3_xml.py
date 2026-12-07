"""Surgical XML reader/writer for Cubism ``main_xml`` inside ``.cmo3`` archives.

Key guarantees:
- Preserves all XML Processing Instructions (``<?version ...?>``, ``<?import ...?>``)
  and untouched XML subtrees verbatim via ``lxml.etree``.
- Detects bound ArtMeshes (multi-keyform, non-empty BlendShape targets, or
  ``MeshPointRef`` glue/deformer references) and blocks unsafe replacement by default.
- Updates ``CArtMeshSource`` (``positions``, ``uvs``, ``indices``), base
  ``CArtMeshForm`` (``positions``), and ``CEditableMeshExtension/GEditableMesh2``
  (``nextPointUid``, ``point``, ``pointPriority``, ``edge``, ``edgePriority``,
  ``pointUid``) in lockstep.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence, Union

import lxml.etree as ET

from .caff_codec import CaffArchive, CaffEntry, read_caff, write_caff
from .texture_frames import UvFrameInfo, detect_uv_frame


class Cmo3XmlError(ValueError):
    """Raised when main_xml structure violates expected Cubism schema."""


class BoundMeshError(RuntimeError):
    """Raised when attempting to replace a bound ArtMesh without explicit opt-in."""


class SafetyOverwriteError(PermissionError):
    """Raised when an export targets the same path as the source .cmo3 file."""


def _parse_float_array(el: ET._Element | None) -> list[tuple[float, float]]:
    if el is None or not el.text:
        return []
    vals = [float(tok) for tok in el.text.split()]
    if len(vals) % 2 != 0:
        raise Cmo3XmlError(f"Odd float count ({len(vals)}) in 2D float-array")
    return [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]


def _parse_int_array(el: ET._Element | None) -> list[int]:
    if el is None or not el.text:
        return []
    return [int(tok) for tok in el.text.split()]


def _f32(value: float) -> float:
    if not math.isfinite(value):
        raise Cmo3XmlError(f"Non-finite coordinate value: {value}")
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def _format_float(value: float) -> str:
    v = _f32(value)
    if v == 0.0:
        return "0.0"
    # Match Cubism float serialization (clean short representation without precision junk)
    s = f"{v:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _set_float_pair_array(el: ET._Element, pairs: Sequence[tuple[float, float]]) -> None:
    el.set("count", str(len(pairs) * 2))
    el.text = " ".join(f"{_format_float(x)} {_format_float(y)}" for x, y in pairs)


def _set_int_array(el: ET._Element, values: Sequence[int]) -> None:
    el.set("count", str(len(values)))
    el.text = " ".join(str(int(v)) for v in values)


def _find_child(el: ET._Element, tag: str, xs_n: str | None = None) -> ET._Element | None:
    for child in el:
        if child.tag == tag and (xs_n is None or child.get("xs.n") == xs_n):
            return child
    return None


def _resolve_node(el: ET._Element | None, by_id: dict[str, ET._Element]) -> ET._Element | None:
    if el is None:
        return None
    ref = el.get("xs.ref")
    if ref and ref in by_id:
        return by_id[ref]
    return el


def _triangle_signed_area2(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    return (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])


def _extract_unique_edges(
    triangles: Sequence[tuple[int, int, int]],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Build unique undirected edges; every edge gets priority 30.

    Cubism's own "auto connect (keep outline)" output (``ref_red.cmo3``) marks ALL edges
    with ``edgePriority`` 30 (explicit connection, red dashed in mesh edit mode); priority
    10 edges are shown as light-blue auto-triangulation lines.
    """
    edge_counts: dict[tuple[int, int], int] = {}
    ordered_edges: list[tuple[int, int]] = []
    for i0, i1, i2 in triangles:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            if key not in edge_counts:
                edge_counts[key] = 1
                ordered_edges.append(key)
            else:
                edge_counts[key] += 1

    # Boundary edges (shared by 1 triangle) first, then interior; all are explicit (30).
    boundary_edges = [e for e in ordered_edges if edge_counts[e] == 1]
    interior_edges = [e for e in ordered_edges if edge_counts[e] > 1]
    edges = boundary_edges + interior_edges
    priorities = [30] * len(edges)
    return edges, priorities


def _count_boundary_edges(triangles: Sequence[tuple[int, int, int]]) -> int:
    counts: dict[tuple[int, int], int] = {}
    for i0, i1, i2 in triangles:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
    return sum(1 for c in counts.values() if c == 1)


@dataclass(frozen=True)
class BindingGuardInfo:
    keyform_count: int
    morph_target_count: int
    mesh_point_ref_count: int

    @property
    def is_bound(self) -> bool:
        return (
            self.keyform_count > 1
            or self.morph_target_count > 0
            or self.mesh_point_ref_count > 0
        )

    @property
    def reasons(self) -> list[str]:
        out: list[str] = []
        if self.keyform_count > 1:
            out.append(f"keyforms={self.keyform_count}")
        if self.morph_target_count > 0:
            out.append(f"morphTargets={self.morph_target_count}")
        if self.mesh_point_ref_count > 0:
            out.append(f"meshPointRefs={self.mesh_point_ref_count}")
        return out


@dataclass
class PartInfo:
    xs_id: str
    part_id: str
    guid_uuid: str
    name: str
    parent_guid_uuid: str | None
    child_guids: list[str] = field(default_factory=list)
    is_visible: bool = True


@dataclass
class ArtMeshInfo:
    xs_id: str
    drawable_id: str
    guid_uuid: str
    name: str
    parent_part_guid: str | None
    is_visible: bool
    texture_state: str
    positions: list[tuple[float, float]]
    uvs: list[tuple[float, float]]
    indices: list[int]
    uv_frame: UvFrameInfo | None
    binding_guard: BindingGuardInfo
    has_editable_mesh: bool
    element: ET._Element
    draw_order: int = 500
    opacity: float = 1.0
    color_composition: str = "NORMAL"
    clip_guids: list[str] = field(default_factory=list)
    invert_clipping_mask: bool = False
    multiply_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    screen_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @property
    def vertex_count(self) -> int:
        return len(self.positions)

    @property
    def triangle_count(self) -> int:
        return len(self.indices) // 3


def _collect_mesh_point_refs(root: ET._Element, by_id: dict[str, ET._Element]) -> dict[str, int]:
    """Count MeshPointRef references per target ArtMesh GUID UUID."""
    counts: dict[str, int] = {}
    for ref_el in root.xpath(".//MeshPointRef"):
        if "xs.ref" in ref_el.attrib:
            continue
        guid_uuid = ""
        art_guid_el = _find_child(ref_el, "CDrawableGuid", "artMeshGuid")
        if art_guid_el is not None:
            resolved = _resolve_node(art_guid_el, by_id)
            if resolved is not None:
                guid_uuid = resolved.get("uuid", "")
        if not guid_uuid:
            src_el = _find_child(ref_el, "CArtMeshSource", "_artMeshSource")
            resolved_src = _resolve_node(src_el, by_id)
            if resolved_src is not None:
                guid_uuid = _extract_art_mesh_guid(resolved_src, by_id)
        if guid_uuid:
            counts[guid_uuid] = counts.get(guid_uuid, 0) + 1
    return counts


def _extract_art_mesh_guid(mesh_el: ET._Element, by_id: dict[str, ET._Element]) -> str:
    acd = _find_child(mesh_el, "ACDrawableSource", "super")
    if acd is None:
        return ""
    guid_el = _resolve_node(_find_child(acd, "CDrawableGuid", "guid"), by_id)
    return guid_el.get("uuid", "") if guid_el is not None else ""


class Cmo3Document:
    """In-memory representation of a ``.cmo3`` archive with surgical XML mutation."""

    def __init__(
        self,
        archive: CaffArchive,
        main_entry: CaffEntry,
        raw_xml_bytes: bytes,
        xml_tree: ET._ElementTree,
        source_path: Path | None = None,
    ) -> None:
        self.archive = archive
        self.main_entry = main_entry
        self.raw_xml_bytes = raw_xml_bytes
        self.xml_tree = xml_tree
        self.root = xml_tree.getroot()
        self.source_path = source_path.resolve() if source_path is not None else None
        self.uses_crlf = b"\r\n" in raw_xml_bytes[:4096]
        self.modified = False

        self.by_id: dict[str, ET._Element] = {}
        self.parts: list[PartInfo] = []
        self.art_meshes: list[ArtMeshInfo] = []
        self.canvas_width: int = 0
        self.canvas_height: int = 0
        self._refresh_index()

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Cmo3Document":
        src_path = Path(path)
        archive = read_caff(src_path)
        return cls.from_caff(archive, source_path=src_path)

    @classmethod
    def from_caff(cls, archive: CaffArchive, source_path: Path | None = None) -> "Cmo3Document":
        main_entry = archive.find_first_by_tag("main_xml")
        if main_entry is None:
            raise Cmo3XmlError("CAFF archive does not contain a 'main_xml' entry")

        raw_xml_bytes = archive.decode_entry(main_entry)
        parser = ET.XMLParser(remove_blank_text=False, huge_tree=True)
        root = ET.fromstring(raw_xml_bytes, parser=parser)
        tree = ET.ElementTree(root)
        return cls(
            archive=archive,
            main_entry=main_entry,
            raw_xml_bytes=raw_xml_bytes,
            xml_tree=tree,
            source_path=source_path,
        )

    def _refresh_index(self) -> None:
        self.by_id = {
            el.get("xs.id"): el
            for el in self.root.xpath(".//*[@xs.id]")
            if el.get("xs.id")
        }

        # Collect texture atlas image IDs and model/cached image lookup tables
        atlas_image_ids: set[str] = set()
        for atlas in self.root.xpath(".//CTextureAtlas"):
            if "xs.ref" in atlas.attrib:
                continue
            cached = _resolve_node(_find_child(atlas, "CImageResource", "cachedAtlasImage"), self.by_id)
            if cached is not None and cached.get("xs.id"):
                atlas_image_ids.add(cached.get("xs.id", ""))

        filtered_to_model_image: dict[str, ET._Element] = {}
        model_image_by_guid: dict[str, ET._Element] = {}
        for mimg in self.root.xpath(".//CModelImage"):
            if "xs.ref" in mimg.attrib:
                continue
            guid_el = _resolve_node(_find_child(mimg, "CModelImageGuid", "guid"), self.by_id)
            if guid_el is not None and guid_el.get("uuid"):
                model_image_by_guid[guid_el.get("uuid", "")] = mimg
            filt = _resolve_node(_find_child(mimg, "CImageResource", "_filteredImage"), self.by_id)
            if filt is not None and filt.get("xs.id"):
                filtered_to_model_image[filt.get("xs.id", "")] = mimg

        cached_image_ids: set[str] = set()
        for cimg in self.root.xpath(".//CCachedImage"):
            if "xs.ref" in cimg.attrib:
                continue
            res = _resolve_node(_find_child(cimg, "CImageResource", "_cachedImageResource"), self.by_id)
            if res is not None and res.get("xs.id"):
                cached_image_ids.add(res.get("xs.id", ""))

        # Parse canvas dimensions
        self.canvas_width = 0
        self.canvas_height = 0
        canvas_nodes = self.root.xpath(".//CImageCanvas")
        if canvas_nodes:
            pw_el = _find_child(canvas_nodes[0], "i", "pixelWidth")
            ph_el = _find_child(canvas_nodes[0], "i", "pixelHeight")
            if pw_el is not None and pw_el.text:
                self.canvas_width = int(pw_el.text.strip())
            if ph_el is not None and ph_el.text:
                self.canvas_height = int(ph_el.text.strip())

        # Collect Part hierarchy
        self.parts = []
        for part_el in self.root.xpath(".//CPartSource"):
            if "xs.ref" in part_el.attrib:
                continue
            ac_param = _find_child(part_el, "ACParameterControllableSource", "super")
            name = ""
            parent_guid = None
            part_visible = True
            if ac_param is not None:
                name_el = _find_child(ac_param, "s", "localName")
                name = (name_el.text or "") if name_el is not None else ""
                vis_el = _find_child(ac_param, "b", "isVisible")
                if vis_el is not None and vis_el.text:
                    part_visible = vis_el.text.strip().lower() == "true"
                p_el = _resolve_node(_find_child(ac_param, "CPartGuid", "parentGuid"), self.by_id)
                if p_el is not None:
                    parent_guid = p_el.get("uuid")
            p_guid_el = _resolve_node(_find_child(part_el, "CPartGuid", "guid"), self.by_id)
            p_id_el = _find_child(part_el, "CPartId", "id")
            children_list = _find_child(part_el, "carray_list", "_childGuids")
            if children_list is None:
                children_list = _find_child(part_el, "array_list", "_childGuids")
            child_guids: list[str] = []
            if children_list is not None:
                for cg in children_list:
                    rcg = _resolve_node(cg, self.by_id)
                    if rcg is not None and rcg.get("uuid"):
                        child_guids.append(rcg.get("uuid", ""))
            self.parts.append(
                PartInfo(
                    xs_id=part_el.get("xs.id", ""),
                    part_id=p_id_el.get("idstr", "") if p_id_el is not None else "",
                    guid_uuid=p_guid_el.get("uuid", "") if p_guid_el is not None else "",
                    name=name,
                    parent_guid_uuid=parent_guid,
                    child_guids=child_guids,
                    is_visible=part_visible,
                )
            )

        mesh_point_ref_counts = _collect_mesh_point_refs(self.root, self.by_id)

        # Collect real CArtMeshSource definitions (ignore xs.ref reference nodes)
        self.art_meshes = []
        for mesh_el in self.root.xpath(".//CArtMeshSource"):
            if "xs.ref" in mesh_el.attrib:
                continue

            acd = _find_child(mesh_el, "ACDrawableSource", "super")
            acp = _find_child(acd, "ACParameterControllableSource", "super") if acd is not None else None

            name = ""
            is_visible = True
            parent_part_guid = None
            morph_target_count = 0
            has_editable_mesh = False

            if acp is not None:
                name_el = _find_child(acp, "s", "localName")
                name = (name_el.text or "") if name_el is not None else ""
                vis_el = _find_child(acp, "b", "isVisible")
                if vis_el is not None and vis_el.text:
                    is_visible = vis_el.text.strip().lower() == "true"
                pg_el = _resolve_node(_find_child(acp, "CPartGuid", "parentGuid"), self.by_id)
                if pg_el is not None:
                    parent_part_guid = pg_el.get("uuid")
                mts = _find_child(acp, "KeyFormMorphTargetSet", "keyformMorphTargetSet")
                if mts is not None:
                    mt_list = _find_child(mts, "carray_list", "_morphTargets")
                    if mt_list is not None:
                        morph_target_count = int(mt_list.get("count", "0"))
                ext_list = _find_child(acp, "carray_list", "_extensions")
                if ext_list is not None:
                    for ext in ext_list:
                        r_ext = _resolve_node(ext, self.by_id)
                        if r_ext is not None and r_ext.tag == "CEditableMeshExtension":
                            if _find_child(r_ext, "GEditableMesh2", "editableMesh") is not None:
                                has_editable_mesh = True
                            break

            id_el = _find_child(acd, "CDrawableId", "id") if acd is not None else None
            drawable_id = id_el.get("idstr", "") if id_el is not None else ""
            guid_el = _resolve_node(_find_child(acd, "CDrawableGuid", "guid"), self.by_id) if acd is not None else None
            guid_uuid = guid_el.get("uuid", "") if guid_el is not None else ""

            ts_el = _find_child(mesh_el, "TextureState", "textureState")
            texture_state = ts_el.get("v", "") if ts_el is not None else ""

            cc_el = _find_child(mesh_el, "ColorComposition", "colorComposition")
            color_composition = cc_el.get("v", "NORMAL") if cc_el is not None else "NORMAL"

            clip_guids: list[str] = []
            invert_clipping_mask = False
            if acd is not None:
                clip_list_el = _find_child(acd, "carray_list", "clipGuidList")
                if clip_list_el is None:
                    clip_list_el = _find_child(acd, "array_list", "clipGuidList")
                if clip_list_el is not None:
                    for cg in clip_list_el:
                        rcg = _resolve_node(cg, self.by_id)
                        if rcg is not None and rcg.get("uuid"):
                            clip_guids.append(rcg.get("uuid", ""))
                inv_el = _find_child(acd, "b", "invertClippingMask")
                if inv_el is not None and inv_el.text:
                    invert_clipping_mask = inv_el.text.strip().lower() == "true"

            pos_el = _find_child(mesh_el, "float-array", "positions")
            uv_el = _find_child(mesh_el, "float-array", "uvs")
            idx_el = _find_child(mesh_el, "int-array", "indices")
            positions = _parse_float_array(pos_el)
            uvs = _parse_float_array(uv_el)
            indices = _parse_int_array(idx_el)

            kf_list = _find_child(mesh_el, "carray_list", "keyforms")
            keyform_count = int(kf_list.get("count", "0")) if kf_list is not None else 0

            draw_order = 500
            opacity = 1.0
            multiply_color = (1.0, 1.0, 1.0, 1.0)
            screen_color = (0.0, 0.0, 0.0, 0.0)
            if kf_list is not None and len(kf_list) > 0:
                adf = _find_child(kf_list[0], "ACDrawableForm", "super")
                if adf is not None:
                    do_el = _find_child(adf, "i", "drawOrder")
                    if do_el is not None and do_el.text:
                        draw_order = int(do_el.text.strip())
                    op_el = _find_child(adf, "f", "opacity")
                    if op_el is not None and op_el.text:
                        opacity = float(op_el.text.strip())
                    mc_el = _find_child(adf, "CFloatColor", "multiplyColor")
                    if mc_el is not None:
                        multiply_color = (
                            float(mc_el.get("red", "1.0")),
                            float(mc_el.get("green", "1.0")),
                            float(mc_el.get("blue", "1.0")),
                            float(mc_el.get("alpha", "1.0")),
                        )
                    sc_el = _find_child(adf, "CFloatColor", "screenColor")
                    if sc_el is not None:
                        screen_color = (
                            float(sc_el.get("red", "0.0")),
                            float(sc_el.get("green", "0.0")),
                            float(sc_el.get("blue", "0.0")),
                            float(sc_el.get("alpha", "0.0")),
                        )

            guard = BindingGuardInfo(
                keyform_count=keyform_count,
                morph_target_count=morph_target_count,
                mesh_point_ref_count=mesh_point_ref_counts.get(guid_uuid, 0),
            )

            uv_frame: UvFrameInfo | None = None
            if len(positions) >= 3 and len(positions) == len(uvs):
                try:
                    uv_frame = detect_uv_frame(
                        mesh_el=mesh_el,
                        by_id=self.by_id,
                        positions=positions,
                        uvs=uvs,
                        atlas_image_ids=atlas_image_ids,
                        filtered_image_to_model_image=filtered_to_model_image,
                        model_image_by_guid=model_image_by_guid,
                        cached_image_ids=cached_image_ids,
                        archive=self.archive,
                    )
                except Exception:
                    uv_frame = None

            self.art_meshes.append(
                ArtMeshInfo(
                    xs_id=mesh_el.get("xs.id", ""),
                    drawable_id=drawable_id,
                    guid_uuid=guid_uuid,
                    name=name,
                    parent_part_guid=parent_part_guid,
                    is_visible=is_visible,
                    texture_state=texture_state,
                    positions=positions,
                    uvs=uvs,
                    indices=indices,
                    uv_frame=uv_frame,
                    binding_guard=guard,
                    has_editable_mesh=has_editable_mesh,
                    element=mesh_el,
                    draw_order=draw_order,
                    opacity=opacity,
                    color_composition=color_composition,
                    clip_guids=clip_guids,
                    invert_clipping_mask=invert_clipping_mask,
                    multiply_color=multiply_color,
                    screen_color=screen_color,
                )
            )

    def get_processing_instructions(self) -> list[tuple[str, str]]:
        """Return ordered ``(target, text)`` list of PIs preceding ``<root>``."""
        pis: list[tuple[str, str]] = []
        node = self.root.getprevious()
        while node is not None:
            if isinstance(node, ET._ProcessingInstruction):
                pis.append((node.target, node.text))
            node = node.getprevious()
        pis.reverse()
        return pis

    def find_art_mesh(self, identifier: str) -> ArtMeshInfo | None:
        """Find an ArtMesh by ``drawable_id``, ``xs_id``, ``guid_uuid``, or ``localName``."""
        for m in self.art_meshes:
            if identifier in (m.drawable_id, m.xs_id, m.guid_uuid, m.name):
                return m
        return None

    def replace_art_mesh(
        self,
        mesh_info: ArtMeshInfo,
        raster_px_points: Sequence[tuple[float, float]],
        triangles: Sequence[tuple[int, int, int]],
        allow_bound: bool = False,
    ) -> dict[str, object]:
        """Surgically replace geometry and UVs for *mesh_info* using Raster pixel coordinates."""
        if mesh_info.binding_guard.is_bound and not allow_bound:
            raise BoundMeshError(
                f"Refusing to replace bound ArtMesh {mesh_info.name!r} ({mesh_info.drawable_id}): "
                f"{', '.join(mesh_info.binding_guard.reasons)}"
            )
        if mesh_info.uv_frame is None:
            raise Cmo3XmlError(
                f"ArtMesh {mesh_info.name!r} ({mesh_info.drawable_id}) lacks a resolved UvFrameInfo"
            )
        n_verts = len(raster_px_points)
        if n_verts < 3:
            raise Cmo3XmlError(f"Need at least 3 vertices, got {n_verts}")
        if n_verts > 32767:
            raise Cmo3XmlError(
                f"Vertex count {n_verts} exceeds Cubism GEditableMesh2 short-array limit (32767)"
            )
        if not triangles:
            raise Cmo3XmlError("Replacement mesh must contain at least 1 triangle")

        uvf = mesh_info.uv_frame
        canvas_positions: list[tuple[float, float]] = []
        stored_uvs: list[tuple[float, float]] = []
        for px, py in raster_px_points:
            cx, cy = uvf.raster_px_to_canvas_pt(px, py)
            su, sv = uvf.raster_px_to_stored_uv(px, py)
            canvas_positions.append((_f32(cx), _f32(cy)))
            stored_uvs.append((_f32(su), _f32(sv)))

        # Validate indices and enforce positive winding in canvas coordinates
        validated_tris: list[tuple[int, int, int]] = []
        flat_indices: list[int] = []
        for tri in triangles:
            if len(tri) != 3:
                raise Cmo3XmlError(f"Invalid triangle tuple: {tri}")
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            if not (0 <= i0 < n_verts and 0 <= i1 < n_verts and 0 <= i2 < n_verts):
                raise Cmo3XmlError(f"Triangle index out of range [0, {n_verts}): {tri}")
            if len({i0, i1, i2}) < 3:
                raise Cmo3XmlError(f"Degenerate repeated vertex index in triangle: {tri}")
            area2 = _triangle_signed_area2(
                canvas_positions[i0], canvas_positions[i1], canvas_positions[i2]
            )
            if abs(area2) <= 1e-8:
                raise Cmo3XmlError(f"Zero-area degenerate triangle {tri} in canvas space")
            if area2 < 0.0:
                i1, i2 = i2, i1
            validated_tris.append((i0, i1, i2))
            flat_indices.extend((i0, i1, i2))

        mesh_el = mesh_info.element

        pos_el = _find_child(mesh_el, "float-array", "positions")
        uv_el = _find_child(mesh_el, "float-array", "uvs")
        idx_el = _find_child(mesh_el, "int-array", "indices")
        if pos_el is None or uv_el is None or idx_el is None:
            raise Cmo3XmlError(f"Missing positions/uvs/indices on {mesh_info.drawable_id}")

        _set_float_pair_array(pos_el, canvas_positions)
        _set_float_pair_array(uv_el, stored_uvs)
        _set_int_array(idx_el, flat_indices)

        # Update base CArtMeshForm positions (and extra forms only if allow_bound=True)
        kf_list = _find_child(mesh_el, "carray_list", "keyforms")
        if kf_list is not None:
            for form_el in kf_list:
                if form_el.tag == "CArtMeshForm":
                    fpos_el = _find_child(form_el, "float-array", "positions")
                    if fpos_el is not None:
                        _set_float_pair_array(fpos_el, canvas_positions)

        # Synchronize GEditableMesh2 for Cubism 5.2.03 Mesh Edit Mode
        edges, edge_priorities = _extract_unique_edges(validated_tris)
        acd = _find_child(mesh_el, "ACDrawableSource", "super")
        acp = _find_child(acd, "ACParameterControllableSource", "super") if acd is not None else None
        ext_list = _find_child(acp, "carray_list", "_extensions") if acp is not None else None
        if ext_list is not None:
            for ext in ext_list:
                r_ext = _resolve_node(ext, self.by_id)
                if r_ext is None or r_ext.tag != "CEditableMeshExtension":
                    continue
                em = _find_child(r_ext, "GEditableMesh2", "editableMesh")
                if em is None:
                    continue
                em.set("nextPointUid", str(n_verts))
                em_pt = _find_child(em, "float-array", "point")
                em_pt_prio = _find_child(em, "byte-array", "pointPriority")
                em_edge = _find_child(em, "short-array", "edge")
                em_edge_prio = _find_child(em, "byte-array", "edgePriority")
                em_pt_uid = _find_child(em, "int-array", "pointUid")
                if em_pt is not None:
                    _set_float_pair_array(em_pt, canvas_positions)
                if em_pt_prio is not None:
                    _set_int_array(em_pt_prio, [20] * n_verts)
                if em_edge is not None:
                    flat_edges = [v for e in edges for v in e]
                    _set_int_array(em_edge, flat_edges)
                if em_edge_prio is not None:
                    _set_int_array(em_edge_prio, edge_priorities)
                if em_pt_uid is not None:
                    _set_int_array(em_pt_uid, list(range(n_verts)))
                break

        mesh_info.positions = canvas_positions
        mesh_info.uvs = stored_uvs
        mesh_info.indices = flat_indices
        self.modified = True

        return {
            "drawable_id": mesh_info.drawable_id,
            "name": mesh_info.name,
            "frame": uvf.frame.value,
            "image_size": (uvf.image_width, uvf.image_height),
            "vertex_count": n_verts,
            "triangle_count": len(validated_tris),
            "edge_count": len(edges),
            "boundary_edge_count": _count_boundary_edges(validated_tris),
            "u_range": (min(u for u, _ in stored_uvs), max(u for u, _ in stored_uvs)),
            "v_range": (min(v for _, v in stored_uvs), max(v for _, v in stored_uvs)),
        }

    def apply_raw_mesh_snapshot(
        self,
        mesh_info: ArtMeshInfo,
        positions: Sequence[tuple[float, float]],
        uvs: Sequence[tuple[float, float]],
        indices: Sequence[int],
        allow_bound: bool = False,
    ) -> None:
        """Write exact canvas *positions*, stored *uvs*, and *indices* back to XML (for Undo/Redo)."""
        if mesh_info.binding_guard.is_bound and not allow_bound:
            raise BoundMeshError(
                f"Refusing to restore bound ArtMesh {mesh_info.name!r} ({mesh_info.drawable_id}): "
                f"{', '.join(mesh_info.binding_guard.reasons)}"
            )
        n_verts = len(positions)
        if n_verts < 3 or n_verts != len(uvs) or len(indices) % 3 != 0 or not indices:
            raise Cmo3XmlError("Invalid raw mesh snapshot dimensions")

        canvas_positions = [(_f32(x), _f32(y)) for x, y in positions]
        stored_uvs = [(_f32(u), _f32(v)) for u, v in uvs]
        flat_indices = [int(i) for i in indices]
        tris = [
            (flat_indices[k], flat_indices[k + 1], flat_indices[k + 2])
            for k in range(0, len(flat_indices), 3)
        ]

        mesh_el = mesh_info.element
        pos_el = _find_child(mesh_el, "float-array", "positions")
        uv_el = _find_child(mesh_el, "float-array", "uvs")
        idx_el = _find_child(mesh_el, "int-array", "indices")
        if pos_el is None or uv_el is None or idx_el is None:
            raise Cmo3XmlError(f"Missing positions/uvs/indices on {mesh_info.drawable_id}")

        _set_float_pair_array(pos_el, canvas_positions)
        _set_float_pair_array(uv_el, stored_uvs)
        _set_int_array(idx_el, flat_indices)

        kf_list = _find_child(mesh_el, "carray_list", "keyforms")
        if kf_list is not None:
            for form_el in kf_list:
                if form_el.tag == "CArtMeshForm":
                    fpos_el = _find_child(form_el, "float-array", "positions")
                    if fpos_el is not None:
                        _set_float_pair_array(fpos_el, canvas_positions)

        edges, edge_priorities = _extract_unique_edges(tris)
        acd = _find_child(mesh_el, "ACDrawableSource", "super")
        acp = _find_child(acd, "ACParameterControllableSource", "super") if acd is not None else None
        ext_list = _find_child(acp, "carray_list", "_extensions") if acp is not None else None
        if ext_list is not None:
            for ext in ext_list:
                r_ext = _resolve_node(ext, self.by_id)
                if r_ext is None or r_ext.tag != "CEditableMeshExtension":
                    continue
                em = _find_child(r_ext, "GEditableMesh2", "editableMesh")
                if em is None:
                    continue
                em.set("nextPointUid", str(n_verts))
                em_pt = _find_child(em, "float-array", "point")
                em_pt_prio = _find_child(em, "byte-array", "pointPriority")
                em_edge = _find_child(em, "short-array", "edge")
                em_edge_prio = _find_child(em, "byte-array", "edgePriority")
                em_pt_uid = _find_child(em, "int-array", "pointUid")
                if em_pt is not None:
                    _set_float_pair_array(em_pt, canvas_positions)
                if em_pt_prio is not None:
                    _set_int_array(em_pt_prio, [20] * n_verts)
                if em_edge is not None:
                    _set_int_array(em_edge, [v for e in edges for v in e])
                if em_edge_prio is not None:
                    _set_int_array(em_edge_prio, edge_priorities)
                if em_pt_uid is not None:
                    _set_int_array(em_pt_uid, list(range(n_verts)))
                break

        mesh_info.positions = canvas_positions
        mesh_info.uvs = stored_uvs
        mesh_info.indices = flat_indices
        self.modified = True

    def get_render_order(self) -> list[ArtMeshInfo]:
        """Return ArtMeshes ordered back-to-front by Part DFS panel order and drawOrder."""
        part_by_guid = {p.guid_uuid: p for p in self.parts if p.guid_uuid}
        mesh_by_guid = {m.guid_uuid: m for m in self.art_meshes if m.guid_uuid}
        visited_parts: set[str] = set()
        visited_meshes: set[str] = set()
        front_to_back: list[ArtMeshInfo] = []

        def dfs(guid: str) -> None:
            if guid in mesh_by_guid and guid not in visited_meshes:
                visited_meshes.add(guid)
                front_to_back.append(mesh_by_guid[guid])
                return
            part = part_by_guid.get(guid)
            if part is None or guid in visited_parts:
                return
            visited_parts.add(guid)
            for cg in part.child_guids:
                dfs(cg)

        roots = [p for p in self.parts if not p.parent_guid_uuid or p.parent_guid_uuid not in part_by_guid]
        for root_part in roots:
            if root_part.guid_uuid:
                dfs(root_part.guid_uuid)
        for p in self.parts:
            if p.guid_uuid and p.guid_uuid not in visited_parts:
                dfs(p.guid_uuid)
        for m in self.art_meshes:
            if m.guid_uuid and m.guid_uuid not in visited_meshes:
                visited_meshes.add(m.guid_uuid)
                front_to_back.append(m)

        back_to_front = list(reversed(front_to_back))
        back_to_front.sort(key=lambda m: m.draw_order)
        return back_to_front

    def get_effective_visibility(self, mesh_info: ArtMeshInfo) -> bool:
        """Return True iff *mesh_info* and all ancestor Parts have is_visible=True."""
        if not mesh_info.is_visible:
            return False
        part_by_guid = {p.guid_uuid: p for p in self.parts if p.guid_uuid}
        cur_guid = mesh_info.parent_part_guid
        seen: set[str] = set()
        while cur_guid and cur_guid not in seen:
            seen.add(cur_guid)
            part = part_by_guid.get(cur_guid)
            if part is None:
                break
            if not part.is_visible:
                return False
            cur_guid = part.parent_guid_uuid
        return True

    def serialize_xml_bytes(self) -> bytes:
        """Serialize the lxml tree back to UTF-8 XML bytes preserving declaration and PIs."""
        out = ET.tostring(
            self.xml_tree,
            encoding="UTF-8",
            xml_declaration=True,
            pretty_print=False,
        )
        # Normalize XML declaration quotes to match Cubism's double-quoted header
        if out.startswith(b"<?xml version='1.0' encoding='UTF-8'?>"):
            out = b'<?xml version="1.0" encoding="UTF-8"?>' + out[len(b"<?xml version='1.0' encoding='UTF-8'?>"):]
        if self.uses_crlf:
            # Replace bare LF with CRLF without doubling existing CRLF
            out = out.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        return out

    def save(self, out_path: Union[str, Path], force_reencode_xml: bool = True) -> Path:
        """Write document to *out_path*, refusing to overwrite ``source_path``."""
        target = Path(out_path).resolve()
        if self.source_path is not None and target == self.source_path:
            raise SafetyOverwriteError(
                f"Refusing to overwrite read-only source .cmo3 file: {target}"
            )
        if self.modified or force_reencode_xml:
            xml_bytes = self.serialize_xml_bytes()
            self.archive.replace_entry_data(self.main_entry, xml_bytes)
        write_caff(self.archive, target)
        return target
