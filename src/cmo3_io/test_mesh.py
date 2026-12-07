"""Regular test-grid mesh generator and representative ArtMesh selector for Milestone 1."""

from __future__ import annotations

from .cmo3_xml import ArtMeshInfo, Cmo3Document


def generate_regular_grid_mesh(
    mesh_info: ArtMeshInfo,
    cols: int = 5,
    rows: int = 5,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate a regular ``cols x rows`` grid in Raster pixel space covering the original mesh."""
    if cols < 2 or rows < 2:
        raise ValueError(f"Grid dimensions must be >= 2x2, got {cols}x{rows}")
    if mesh_info.uv_frame is None:
        raise ValueError(f"ArtMesh {mesh_info.drawable_id} has no resolved uv_frame")

    uvf = mesh_info.uv_frame
    raster_pts = [uvf.stored_uv_to_raster_px(u, v) for u, v in mesh_info.uvs]
    px_min = min(x for x, _ in raster_pts)
    px_max = max(x for x, _ in raster_pts)
    py_min = min(y for _, y in raster_pts)
    py_max = max(y for _, y in raster_pts)

    if px_max - px_min < 1.0:
        px_min = 0.0
        px_max = float(uvf.image_width)
    if py_max - py_min < 1.0:
        py_min = 0.0
        py_max = float(uvf.image_height)

    points: list[tuple[float, float]] = []
    for r in range(rows):
        ty = r / (rows - 1)
        py = py_min + ty * (py_max - py_min)
        for c in range(cols):
            tx = c / (cols - 1)
            px = px_min + tx * (px_max - px_min)
            points.append((px, py))

    triangles: list[tuple[int, int, int]] = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i00 = r * cols + c
            i10 = i00 + 1
            i01 = (r + 1) * cols + c
            i11 = i01 + 1
            # Consistent alternating diagonal split
            if (r + c) % 2 == 0:
                triangles.append((i00, i10, i11))
                triangles.append((i00, i11, i01))
            else:
                triangles.append((i00, i10, i01))
                triangles.append((i10, i11, i01))

    return points, triangles


def select_representative_meshes(doc: Cmo3Document, count: int = 3) -> list[ArtMeshInfo]:
    """Select *count* unbound, visible ArtMeshes spanning small/medium/large dimensions."""
    candidates = [
        m
        for m in doc.art_meshes
        if not m.binding_guard.is_bound
        and m.is_visible
        and m.uv_frame is not None
        and m.uv_frame.image_width >= 32
        and m.uv_frame.image_height >= 32
    ]
    if not candidates:
        candidates = [
            m
            for m in doc.art_meshes
            if not m.binding_guard.is_bound and m.uv_frame is not None
        ]
    if len(candidates) <= count:
        return candidates

    candidates.sort(
        key=lambda m: (
            m.uv_frame.image_width * m.uv_frame.image_height,
            m.uv_frame.image_width,
            m.drawable_id,
        )
    )

    if count == 1:
        return [candidates[len(candidates) // 2]]
    if count == 2:
        idxs = [int(0.20 * (len(candidates) - 1)), int(0.85 * (len(candidates) - 1))]
    else:
        # 3 representative buckets: small (~20%), medium (~50%), large (~85%)
        fractions = [0.20 + 0.65 * i / (count - 1) for i in range(count)]
        idxs = [int(f * (len(candidates) - 1)) for f in fractions]

    selected: list[ArtMeshInfo] = []
    used_ids: set[str] = set()
    used_names: set[str] = set()
    for target_idx in idxs:
        best: ArtMeshInfo | None = None
        for offset in range(len(candidates)):
            for sign in (0, 1, -1):
                idx = target_idx + sign * offset
                if 0 <= idx < len(candidates):
                    cand = candidates[idx]
                    if cand.drawable_id not in used_ids and cand.name not in used_names:
                        best = cand
                        break
                if offset == 0:
                    break
            if best is not None:
                break
        if best is None:
            for cand in candidates:
                if cand.drawable_id not in used_ids:
                    best = cand
                    break
        if best is not None:
            selected.append(best)
            used_ids.add(best.drawable_id)
            used_names.add(best.name)

    return selected
