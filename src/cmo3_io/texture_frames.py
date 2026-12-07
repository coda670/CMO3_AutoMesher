"""Three-frame UV coordinate system & Raster <-> Canvas geometry mapping.

Implements the verified Cubism ``Cmo3TextureFrames`` model:
1. ``Page``: ``GTexture2D.srcImageResource`` points to ``CTextureAtlas.cachedAtlasImage``;
   stored ``uvs`` live in the texture atlas page ``[0, 1]`` space.
2. ``Raster``: ArtMesh has an active ``CTextureInput_TextureAtlasRegion`` and
   ``GTexture2D.srcImageResource`` points to ``CModelImage._filteredImage``;
   stored ``uvs`` live in the model image raster ``[0, 1]`` space.
3. ``Cache``: ArtMesh is unpacked (``CTextureInput_ModelImage``) or points to a
   64-aligned / downsampled ``CCachedImage._cachedImageResource``; stored ``uvs``
   live in the padded/logical cache ``[0, 1]`` space, related to Raster ``[0, 1]``
   by ``GTexture2D.transformImageResource01toLogical01``.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

import lxml.etree as ET

from .caff_codec import CaffArchive


class StoredUvFrame(str, Enum):
    PAGE = "Page"
    RASTER = "Raster"
    CACHE = "Cache"


class UvFrameError(ValueError):
    """Raised when UV frame detection or affine inversion cannot be resolved."""


@dataclass(frozen=True)
class Affine2D:
    """2D affine matrix: ``x' = m00*x + m01*y + m02``, ``y' = m10*x + m11*y + m12``."""

    m00: float = 1.0
    m01: float = 0.0
    m02: float = 0.0
    m10: float = 0.0
    m11: float = 1.0
    m12: float = 0.0

    @classmethod
    def identity(cls) -> "Affine2D":
        return cls(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    @classmethod
    def from_xml(cls, el: ET._Element | None) -> "Affine2D":
        if el is None:
            return cls.identity()
        return cls(
            m00=float(el.get("m00", "1.0")),
            m01=float(el.get("m01", "0.0")),
            m02=float(el.get("m02", "0.0")),
            m10=float(el.get("m10", "0.0")),
            m11=float(el.get("m11", "1.0")),
            m12=float(el.get("m12", "0.0")),
        )

    def apply(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.m00 * x + self.m01 * y + self.m02,
            self.m10 * x + self.m11 * y + self.m12,
        )

    def compose(self, other: "Affine2D") -> "Affine2D":
        """Return ``self(other(x, y))``."""
        return Affine2D(
            m00=self.m00 * other.m00 + self.m01 * other.m10,
            m01=self.m00 * other.m01 + self.m01 * other.m11,
            m02=self.m00 * other.m02 + self.m01 * other.m12 + self.m02,
            m10=self.m10 * other.m00 + self.m11 * other.m10,
            m11=self.m10 * other.m01 + self.m11 * other.m11,
            m12=self.m10 * other.m02 + self.m11 * other.m12 + self.m12,
        )

    def invert(self) -> "Affine2D":
        det = self.m00 * self.m11 - self.m01 * self.m10
        if abs(det) < 1e-12:
            raise UvFrameError(f"Singular Affine2D cannot be inverted (det={det})")
        inv_det = 1.0 / det
        a = self.m11 * inv_det
        b = -self.m01 * inv_det
        d = -self.m10 * inv_det
        e = self.m00 * inv_det
        c = -(a * self.m02 + b * self.m12)
        f = -(d * self.m02 + e * self.m12)
        return Affine2D(a, b, c, d, e, f)

    def is_identity(self, tol: float = 1e-6) -> bool:
        return (
            abs(self.m00 - 1.0) <= tol
            and abs(self.m01) <= tol
            and abs(self.m02) <= tol
            and abs(self.m10) <= tol
            and abs(self.m11 - 1.0) <= tol
            and abs(self.m12) <= tol
        )


def _solve_3x3(mat: list[list[float]], rhs: list[float]) -> tuple[float, float, float]:
    """Gaussian elimination with partial pivoting for a 3x3 linear system."""
    a = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise UvFrameError("Degenerate point set: cannot fit 2D affine transform")
        a[col], a[pivot] = a[pivot], a[col]
        div = a[col][col]
        for j in range(col, 4):
            a[col][j] /= div
        for r in range(3):
            if r != col and a[r][col] != 0.0:
                factor = a[r][col]
                for j in range(col, 4):
                    a[r][j] -= factor * a[col][j]
    return a[0][3], a[1][3], a[2][3]


def fit_affine(
    src_pts: Sequence[tuple[float, float]],
    dst_pts: Sequence[tuple[float, float]],
) -> Affine2D:
    """Fit least-squares 2D affine transform mapping *src_pts* -> *dst_pts*."""
    if len(src_pts) != len(dst_pts) or len(src_pts) < 3:
        raise UvFrameError("Need at least 3 paired points to fit Affine2D")

    sxx = sxy = sx = syy = sy = 0.0
    n = float(len(src_pts))
    bx_x = bx_y = bx_1 = 0.0
    by_x = by_y = by_1 = 0.0
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        sxx += x * x
        sxy += x * y
        sx += x
        syy += y * y
        sy += y
        bx_x += x * u
        bx_y += y * u
        bx_1 += u
        by_x += x * v
        by_y += y * v
        by_1 += v

    gram = [
        [sxx, sxy, sx],
        [sxy, syy, sy],
        [sx, sy, n],
    ]
    m00, m01, m02 = _solve_3x3(gram, [bx_x, bx_y, bx_1])
    m10, m11, m12 = _solve_3x3(gram, [by_x, by_y, by_1])
    return Affine2D(m00, m01, m02, m10, m11, m12)


def read_png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    """Read ``(width, height)`` directly from PNG IHDR header without full decode."""
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise UvFrameError("Invalid PNG header while reading dimensions")
    if png_bytes[12:16] != b"IHDR":
        raise UvFrameError("Missing PNG IHDR chunk")
    return struct.unpack(">II", png_bytes[16:24])


def extract_png_bytes(archive: CaffArchive, image_path: str) -> bytes | None:
    """Lazily extract raw PNG bytes from *archive* by entry path."""
    entry = archive.find_by_path(image_path)
    if entry is None:
        return None
    return archive.decode_entry(entry)


@dataclass
class UvFrameInfo:
    """Complete bidirectional coordinate conversions for a single ArtMesh."""

    frame: StoredUvFrame
    image_width: int
    image_height: int
    image_path: str
    cache_affine: Affine2D
    raster_uv_to_stored_uv: Affine2D
    stored_uv_to_raster_uv: Affine2D
    raster_px_to_canvas: Affine2D
    canvas_to_raster_px: Affine2D
    max_fit_error_px: float
    atlas_input_to_canvas: Affine2D | None = None

    def stored_uv_to_raster_uv_pt(self, u: float, v: float) -> tuple[float, float]:
        return self.stored_uv_to_raster_uv.apply(u, v)

    def raster_uv_to_stored_uv_pt(self, u: float, v: float) -> tuple[float, float]:
        return self.raster_uv_to_stored_uv.apply(u, v)

    def stored_uv_to_raster_px(self, u: float, v: float) -> tuple[float, float]:
        ru, rv = self.stored_uv_to_raster_uv.apply(u, v)
        return ru * self.image_width, rv * self.image_height

    def raster_px_to_stored_uv(self, px: float, py: float) -> tuple[float, float]:
        ru = px / self.image_width
        rv = py / self.image_height
        return self.raster_uv_to_stored_uv.apply(ru, rv)

    def raster_px_to_canvas_pt(self, px: float, py: float) -> tuple[float, float]:
        return self.raster_px_to_canvas.apply(px, py)

    def canvas_to_raster_px_pt(self, cx: float, cy: float) -> tuple[float, float]:
        return self.canvas_to_raster_px.apply(cx, cy)

    def canvas_to_stored_uv_pt(self, cx: float, cy: float) -> tuple[float, float]:
        px, py = self.canvas_to_raster_px.apply(cx, cy)
        return self.raster_px_to_stored_uv(px, py)


def _resolve_node(el: ET._Element | None, by_id: dict[str, ET._Element]) -> ET._Element | None:
    if el is None:
        return None
    ref = el.get("xs.ref")
    if ref and ref in by_id:
        return by_id[ref]
    return el


def _find_child(el: ET._Element, tag: str, xs_n: str | None = None) -> ET._Element | None:
    for child in el:
        if child.tag == tag and (xs_n is None or child.get("xs.n") == xs_n):
            return child
    return None


def _max_residual(
    src: Sequence[tuple[float, float]],
    dst: Sequence[tuple[float, float]],
    xf: Affine2D,
) -> float:
    worst = 0.0
    for (x, y), (tx, ty) in zip(src, dst):
        px, py = xf.apply(x, y)
        err = math.hypot(px - tx, py - ty)
        if err > worst:
            worst = err
    return worst


def detect_uv_frame(
    mesh_el: ET._Element,
    by_id: dict[str, ET._Element],
    positions: Sequence[tuple[float, float]],
    uvs: Sequence[tuple[float, float]],
    atlas_image_ids: set[str],
    filtered_image_to_model_image: dict[str, ET._Element],
    model_image_by_guid: dict[str, ET._Element],
    cached_image_ids: set[str],
    archive: CaffArchive | None = None,
) -> UvFrameInfo | None:
    """Detect whether *mesh_el* stores UVs in Page, Raster, or Cache space and build mappings."""
    tex_node = _resolve_node(_find_child(mesh_el, "GTexture2D", "texture"), by_id)
    if tex_node is None:
        return None

    src_img_res = _resolve_node(_find_child(tex_node, "CImageResource", "srcImageResource"), by_id)
    if src_img_res is None:
        return None

    src_img_id = src_img_res.get("xs.id", "")
    width = int(src_img_res.get("width", "0"))
    height = int(src_img_res.get("height", "0"))
    file_el = _find_child(src_img_res, "file", "imageFileBuf")
    image_path = file_el.get("path", "") if file_el is not None else ""

    if (width <= 0 or height <= 0) and archive is not None and image_path:
        png = extract_png_bytes(archive, image_path)
        if png:
            width, height = read_png_dimensions(png)

    if width <= 0 or height <= 0:
        return None

    cache_affine = Affine2D.from_xml(
        _find_child(tex_node, "CAffine", "transformImageResource01toLogical01")
    )

    # Inspect CTextureInputExtension to locate currentTextureInputData & model image
    ext_list = mesh_el.xpath("./ACDrawableSource/ACParameterControllableSource/carray_list[@xs.n='_extensions']")
    tex_ext = None
    if ext_list:
        for ext in ext_list[0]:
            resolved = _resolve_node(ext, by_id)
            if resolved is not None and resolved.tag == "CTextureInputExtension":
                tex_ext = resolved
                break

    current_input = None
    if tex_ext is not None:
        for ch in tex_ext:
            if ch.get("xs.n") == "currentTextureInputData":
                current_input = _resolve_node(ch, by_id)
                break

    atlas_input_to_canvas: Affine2D | None = None
    model_img_el: ET._Element | None = filtered_image_to_model_image.get(src_img_id)

    if current_input is not None and current_input.tag == "CTextureInput_TextureAtlasRegion":
        xform_el = _find_child(current_input, "CAffine", "inputImageLocalToCanvasTransform")
        if xform_el is not None:
            atlas_input_to_canvas = Affine2D.from_xml(xform_el)
        mi_guid_el = _find_child(current_input, "CModelImageGuid", "_modelImageGuid")
        if mi_guid_el is not None:
            resolved_guid = _resolve_node(mi_guid_el, by_id)
            uuid_str = resolved_guid.get("uuid", "") if resolved_guid is not None else ""
            if uuid_str in model_image_by_guid:
                model_img_el = model_image_by_guid[uuid_str]
    elif current_input is not None and current_input.tag == "CTextureInput_ModelImage":
        mi_guid_el = _find_child(current_input, "CModelImageGuid", "_modelImageGuid")
        if mi_guid_el is not None:
            resolved_guid = _resolve_node(mi_guid_el, by_id)
            uuid_str = resolved_guid.get("uuid", "") if resolved_guid is not None else ""
            if uuid_str in model_image_by_guid:
                model_img_el = model_image_by_guid[uuid_str]

    # Determine StoredUvFrame according to Cmo3TextureFrames rules
    if src_img_id in atlas_image_ids:
        frame = StoredUvFrame.PAGE
    elif (
        current_input is not None
        and current_input.tag == "CTextureInput_TextureAtlasRegion"
        and src_img_id in filtered_image_to_model_image
        and src_img_id not in cached_image_ids
    ):
        frame = StoredUvFrame.RASTER
    else:
        frame = StoredUvFrame.CACHE

    # If PAGE frame, obtain true Raster dimensions from linked CModelImage if available
    if frame == StoredUvFrame.PAGE and model_img_el is not None:
        filt_el = _resolve_node(_find_child(model_img_el, "CImageResource", "_filteredImage"), by_id)
        if filt_el is not None:
            fw = int(filt_el.get("width", "0"))
            fh = int(filt_el.get("height", "0"))
            if fw > 0 and fh > 0:
                width, height = fw, fh
                ffile = _find_child(filt_el, "file", "imageFileBuf")
                if ffile is not None and ffile.get("path"):
                    image_path = ffile.get("path", image_path)

    if frame == StoredUvFrame.CACHE:
        # stored_uv = cache_affine(raster_uv) -> raster_uv = cache_affine.invert()(stored_uv)
        raster_uv_to_stored_uv = cache_affine
        stored_uv_to_raster_uv = cache_affine.invert()
        raster_pts = [
            (
                stored_uv_to_raster_uv.apply(u, v)[0] * width,
                stored_uv_to_raster_uv.apply(u, v)[1] * height,
            )
            for u, v in uvs
        ]
        raster_px_to_canvas = fit_affine(raster_pts, positions)
        canvas_to_raster_px = raster_px_to_canvas.invert()
    elif frame == StoredUvFrame.RASTER:
        raster_uv_to_stored_uv = Affine2D.identity()
        stored_uv_to_raster_uv = Affine2D.identity()
        raster_pts = [(u * width, v * height) for u, v in uvs]
        raster_px_to_canvas = fit_affine(raster_pts, positions)
        canvas_to_raster_px = raster_px_to_canvas.invert()
    else:
        # PAGE frame: canvas <-> raster comes from inputImageLocalToCanvasTransform (or materialLocalToCanvas)
        if atlas_input_to_canvas is not None:
            raster_px_to_canvas = atlas_input_to_canvas
        elif model_img_el is not None:
            mat_xform = _find_child(model_img_el, "CAffine", "_materialLocalToCanvasTransform")
            raster_px_to_canvas = Affine2D.from_xml(mat_xform)
        else:
            raster_px_to_canvas = Affine2D.identity()
        canvas_to_raster_px = raster_px_to_canvas.invert()
        raster_pts = [canvas_to_raster_px.apply(cx, cy) for cx, cy in positions]
        raster_uv_pts = [(px / width, py / height) for px, py in raster_pts]
        raster_uv_to_stored_uv = fit_affine(raster_uv_pts, uvs)
        stored_uv_to_raster_uv = raster_uv_to_stored_uv.invert()

    err = _max_residual(raster_pts, positions, raster_px_to_canvas)
    return UvFrameInfo(
        frame=frame,
        image_width=width,
        image_height=height,
        image_path=image_path,
        cache_affine=cache_affine,
        raster_uv_to_stored_uv=raster_uv_to_stored_uv,
        stored_uv_to_raster_uv=stored_uv_to_raster_uv,
        raster_px_to_canvas=raster_px_to_canvas,
        canvas_to_raster_px=canvas_to_raster_px,
        max_fit_error_px=err,
        atlas_input_to_canvas=atlas_input_to_canvas,
    )
