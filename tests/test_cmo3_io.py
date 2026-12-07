"""Unit and integration tests for Milestone 1 ``src/cmo3_io``."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import lxml.etree as ET

from cmo3_io.caff_codec import (
    COMPRESSION_NONE,
    COMPRESSION_ZIP,
    CaffArchive,
    CaffEntry,
    CaffHeader,
    is_caff,
    read_caff,
    write_caff,
)
from cmo3_io.caff_zip import has_central_directory_or_eocd, unzip_single, zip_single
from cmo3_io.cli import verify_partial_replace, verify_roundtrip
from cmo3_io.cmo3_xml import BoundMeshError, Cmo3Document, SafetyOverwriteError
from cmo3_io.texture_frames import Affine2D, StoredUvFrame

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DATA_DIR = REPO_ROOT / "_test_data"


def _make_synthetic_cmo3(
    key: int,
    frame_mode: str = "Cache",
    keyform_count: int = 1,
    morph_count: int = 0,
    include_mesh_point_ref: bool = False,
) -> bytes:
    """Build a minimal synthetic .cmo3 CAFF archive covering Cache/Raster/Page and guards."""
    assert frame_mode in ("Cache", "Raster", "Page")

    extra_kf = ""
    if keyform_count > 1:
        extra_kf = """
<CArtMeshForm>
<ACDrawableForm xs.n="super">
<ACForm xs.n="super"><CFormGuid xs.n="guid" uuid="kf-2"/><b xs.n="isAnimatedForm">false</b></ACForm>
</ACDrawableForm>
<float-array xs.n="positions" count="8">100.0 200.0 300.0 200.0 100.0 300.0 300.0 300.0</float-array>
</CArtMeshForm>"""

    morph_xml = (
        '<carray_list xs.n="_morphTargets" count="1"><MorphTarget/></carray_list>'
        if morph_count > 0
        else '<carray_list xs.n="_morphTargets" count="0"/>'
    )

    mpr_xml = (
        '<MeshPointRef><CDrawableGuid xs.n="artMeshGuid" xs.ref="#guid0"/></MeshPointRef>'
        if include_mesh_point_ref
        else ""
    )

    if frame_mode == "Cache":
        # 200x100 raster padded to 256x128 -> scale=(0.78125, 0.78125)
        cache_m00, cache_m11 = 200.0 / 256.0, 100.0 / 128.0
        src_ref = "#img_filt"
        tex_input = '<CTextureInput_ModelImage xs.id="#tin" xs.n="currentTextureInputData"><CModelImageGuid xs.n="_modelImageGuid" xs.ref="#mi_guid"/></CTextureInput_ModelImage>'
        stored_uvs = f"0.0 0.0 {cache_m00} 0.0 0.0 {cache_m11} {cache_m00} {cache_m11}"
        atlas_xml = ""
    elif frame_mode == "Raster":
        cache_m00, cache_m11 = 1.0, 1.0
        src_ref = "#img_filt"
        tex_input = (
            '<CTextureInput_TextureAtlasRegion xs.id="#tin" xs.n="currentTextureInputData">'
            '<CAffine xs.n="inputImageLocalToCanvasTransform" m00="1.0" m01="0.0" m02="100.0" m10="0.0" m11="1.0" m12="200.0"/>'
            '<CModelImageGuid xs.n="_modelImageGuid" xs.ref="#mi_guid"/>'
            "</CTextureInput_TextureAtlasRegion>"
        )
        stored_uvs = "0.0 0.0 1.0 0.0 0.0 1.0 1.0 1.0"
        atlas_xml = ""
    else:  # Page
        cache_m00, cache_m11 = 1.0, 1.0
        src_ref = "#img_atlas"
        tex_input = (
            '<CTextureInput_TextureAtlasRegion xs.id="#tin" xs.n="currentTextureInputData">'
            '<CAffine xs.n="inputImageLocalToCanvasTransform" m00="1.0" m01="0.0" m02="100.0" m10="0.0" m11="1.0" m12="200.0"/>'
            '<CModelImageGuid xs.n="_modelImageGuid" xs.ref="#mi_guid"/>'
            "</CTextureInput_TextureAtlasRegion>"
        )
        # Atlas page 1024x1024 placing 200x100 image at (0.25, 0.5) .. (0.45, 0.6)
        stored_uvs = "0.25 0.5 0.45 0.5 0.25 0.6 0.45 0.6"
        atlas_xml = '<CTextureAtlas xs.id="#atlas"><CImageResource xs.n="cachedAtlasImage" xs.ref="#img_atlas"/></CTextureAtlas>'

    xml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<?version CArtMeshSource:4?>
<?import com.live2d.cubism.doc.model.source.CArtMeshSource?>
<root fileFormatVersion="502030002">
<shared>
<CDrawableGuid xs.id="#guid0" uuid="artmesh-uuid-0"/>
<CModelImageGuid xs.id="#mi_guid" uuid="mi-uuid-0"/>
<CImageResource width="200" height="100" xs.id="#img_filt"><file xs.n="imageFileBuf" path="filt.png"/></CImageResource>
<CImageResource width="1024" height="1024" xs.id="#img_atlas"><file xs.n="imageFileBuf" path="atlas.png"/></CImageResource>
<CModelImage xs.id="#mi0">
<CModelImageGuid xs.n="guid" xs.ref="#mi_guid"/>
<CImageResource xs.n="_filteredImage" xs.ref="#img_filt"/>
<CAffine xs.n="_materialLocalToCanvasTransform" m00="1.0" m01="0.0" m02="100.0" m10="0.0" m11="1.0" m12="200.0"/>
</CModelImage>
<GTexture2D xs.id="#tex0">
<CImageResource xs.n="srcImageResource" xs.ref="{src_ref}"/>
<CAffine xs.n="transformImageResource01toLogical01" m00="{cache_m00}" m01="0.0" m02="0.0" m10="0.0" m11="{cache_m11}" m12="0.0"/>
</GTexture2D>
{atlas_xml}
</shared>
<main>
<CModelSource>
<CArtMeshSource xs.id="#mesh0">
<ACDrawableSource xs.n="super">
<ACParameterControllableSource xs.n="super">
<s xs.n="localName">TestPart</s>
<b xs.n="isVisible">true</b>
<KeyFormMorphTargetSet xs.n="keyformMorphTargetSet">{morph_xml}</KeyFormMorphTargetSet>
<carray_list xs.n="_extensions" count="2">
<CEditableMeshExtension>
<GEditableMesh2 xs.n="editableMesh" nextPointUid="4" useDelaunayTriangulation="true">
<float-array xs.n="point" count="8">100.0 200.0 300.0 200.0 100.0 300.0 300.0 300.0</float-array>
<byte-array xs.n="pointPriority" count="4">20 20 20 20</byte-array>
<short-array xs.n="edge" count="10">0 1 0 2 1 3 2 3 1 2</short-array>
<byte-array xs.n="edgePriority" count="5">30 30 30 30 10</byte-array>
<int-array xs.n="pointUid" count="4">0 1 2 3</int-array>
</GEditableMesh2>
</CEditableMeshExtension>
<CTextureInputExtension xs.id="#tex_ext">
{tex_input}
</CTextureInputExtension>
</carray_list>
</ACParameterControllableSource>
<CDrawableId xs.n="id" idstr="ArtMesh0"/>
<CDrawableGuid xs.n="guid" xs.ref="#guid0"/>
</ACDrawableSource>
<int-array xs.n="indices" count="6">0 1 2 1 3 2</int-array>
<carray_list xs.n="keyforms" count="{keyform_count}">
<CArtMeshForm>
<ACDrawableForm xs.n="super"><ACForm xs.n="super"><CFormGuid xs.n="guid" uuid="kf-1"/></ACForm></ACDrawableForm>
<float-array xs.n="positions" count="8">100.0 200.0 300.0 200.0 100.0 300.0 300.0 300.0</float-array>
</CArtMeshForm>{extra_kf}
</carray_list>
<float-array xs.n="positions" count="8">100.0 200.0 300.0 200.0 100.0 300.0 300.0 300.0</float-array>
<float-array xs.n="uvs" count="8">{stored_uvs}</float-array>
<GTexture2D xs.n="texture" xs.ref="#tex0"/>
</CArtMeshSource>
{mpr_xml}
</CModelSource>
</main>
</root>
""".encode("utf-8")

    hdr = CaffHeader(
        archive_version=(0, 0, 0),
        format_id=b"----",
        format_version=(0, 0, 0),
        obfuscate_key=key,
        header_reserved=b"\x00" * 8,
        preview_image_type=127,
        preview_color_type=127,
        preview_reserved_1=b"\x00\x00",
        preview_width=0,
        preview_height=0,
        preview_start_pos=0,
        preview_file_size=0,
        preview_reserved_2=b"\x00" * 8,
    )
    png_entry = CaffEntry(
        path="filt.png",
        tag="",
        start_pos=0,
        file_size=0,
        obfuscated=True,
        compression=COMPRESSION_NONE,
        reserved=b"\x00" * 8,
        raw_blob=b"",
    )
    png_entry.replace_data(b"\x89PNG\r\n\x1a\nDUMMYPNG", key, compress=False)

    xml_entry = CaffEntry(
        path="main.xml",
        tag="main_xml",
        start_pos=0,
        file_size=0,
        obfuscated=True,
        compression=COMPRESSION_ZIP,
        reserved=b"\x00" * 8,
        raw_blob=b"",
    )
    xml_entry.replace_data(xml_text, key, compress=True)

    return write_caff(CaffArchive(header=hdr, entries=[png_entry, xml_entry]))


class Cmo3IoUnitTests(unittest.TestCase):
    def test_caff_zip_partial_stream_roundtrip_and_no_cd_eocd(self) -> None:
        payload = (b"<root><item>Hello Cubism 5.2.03</item></root>" * 200) + os.urandom(128)
        blob = zip_single(payload)
        self.assertTrue(blob.startswith(b"PK\x03\x04"))
        self.assertFalse(has_central_directory_or_eocd(blob))
        self.assertEqual(blob[-16:-12], b"PK\x07\x08")
        self.assertEqual(unzip_single(blob), payload)

    def test_caff_codec_negative_zero_positive_keys(self) -> None:
        for key in (0, 874749863, -159223673):
            raw = _make_synthetic_cmo3(key=key)
            self.assertTrue(is_caff(raw))
            arch = read_caff(raw)
            self.assertEqual(arch.header.obfuscate_key, key)
            self.assertEqual(arch.guard_bytes, b"bc")
            repacked = write_caff(arch)
            arch2 = read_caff(repacked)
            self.assertEqual(
                arch2.decode_entry(arch2.find_first_by_tag("main_xml")),
                arch.decode_entry(arch.find_first_by_tag("main_xml")),
            )

    def test_uv_three_frames_roundtrip(self) -> None:
        cases = [
            ("Cache", StoredUvFrame.CACHE, (0.0, 0.0), (200.0 / 256.0, 100.0 / 128.0)),
            ("Raster", StoredUvFrame.RASTER, (0.0, 0.0), (1.0, 1.0)),
            ("Page", StoredUvFrame.PAGE, (0.25, 0.5), (0.45, 0.6)),
        ]
        for mode, expected_frame, expected_min_uv, expected_max_uv in cases:
            with self.subTest(mode=mode):
                raw = _make_synthetic_cmo3(key=-159223673, frame_mode=mode)
                doc = Cmo3Document.from_caff(read_caff(raw))
                self.assertEqual(len(doc.art_meshes), 1)
                mesh = doc.art_meshes[0]
                self.assertIsNotNone(mesh.uv_frame)
                self.assertEqual(mesh.uv_frame.frame, expected_frame)
                self.assertLess(mesh.uv_frame.max_fit_error_px, 1e-5)

                # Replace with a 3x3 raster grid covering [0, 200] x [0, 100]
                pts = [
                    (0.0, 0.0), (100.0, 0.0), (200.0, 0.0),
                    (0.0, 50.0), (100.0, 50.0), (200.0, 50.0),
                    (0.0, 100.0), (100.0, 100.0), (200.0, 100.0),
                ]
                tris = [
                    (0, 1, 4), (0, 4, 3),
                    (1, 2, 5), (1, 5, 4),
                    (3, 4, 7), (3, 7, 6),
                    (4, 5, 8), (4, 8, 7),
                ]
                res = doc.replace_art_mesh(mesh, pts, tris)
                self.assertAlmostEqual(res["u_range"][0], expected_min_uv[0], places=5)
                self.assertAlmostEqual(res["v_range"][0], expected_min_uv[1], places=5)
                self.assertAlmostEqual(res["u_range"][1], expected_max_uv[0], places=5)
                self.assertAlmostEqual(res["v_range"][1], expected_max_uv[1], places=5)

                # Verify GEditableMesh2 edge synchronization (8 boundary + 8 interior = 16 edges)
                em = mesh.element.xpath(".//GEditableMesh2")[0]
                self.assertEqual(em.get("nextPointUid"), "9")
                edge_prios = [int(x) for x in em.find("byte-array[@xs.n='edgePriority']").text.split()]
                self.assertEqual(len(edge_prios), 16)
                # Cubism "auto connect" native format: ALL edges priority 30 (red dashed)
                self.assertEqual(edge_prios.count(30), 16)
                self.assertEqual(edge_prios.count(10), 0)
                self.assertEqual(res["boundary_edge_count"], 8)
                flat = [int(x) for x in em.find("short-array[@xs.n='edge']").text.split()]
                got = {tuple(sorted(flat[k:k + 2])) for k in range(0, len(flat), 2)}
                want = {tuple(sorted(p)) for t in tris for p in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
                self.assertEqual(len(flat) // 2, len(got))
                self.assertEqual(got, want)

    def test_binding_guard_blocks_bound_meshes(self) -> None:
        for kwargs in (
            {"keyform_count": 2},
            {"morph_count": 1},
            {"include_mesh_point_ref": True},
        ):
            raw = _make_synthetic_cmo3(key=12345, **kwargs)
            doc = Cmo3Document.from_caff(read_caff(raw))
            mesh = doc.art_meshes[0]
            self.assertTrue(mesh.binding_guard.is_bound)
            with self.assertRaises(BoundMeshError):
                doc.replace_art_mesh(mesh, [(0, 0), (10, 0), (0, 10)], [(0, 1, 2)])

    def test_refuses_to_overwrite_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "sample.cmo3"
            src.write_bytes(_make_synthetic_cmo3(key=777))
            doc = Cmo3Document.load(src)
            with self.assertRaises(SafetyOverwriteError):
                doc.save(src)


class RealTestDataIntegrationTests(unittest.TestCase):
    def test_real_cmo3_roundtrip_and_partial_replace(self) -> None:
        files = sorted(TEST_DATA_DIR.glob("*.cmo3"))
        self.assertGreaterEqual(len(files), 1)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for src in files:
                with self.subTest(file=src.name):
                    rt_res = verify_roundtrip(src, out_dir / f"{src.stem}_roundtrip.cmo3")
                    self.assertEqual(rt_res["entries"], rt_res["non_xml_exact"] + 1)
                    rp_res = verify_partial_replace(src, out_dir / f"{src.stem}_replaced.cmo3")
                    self.assertGreaterEqual(len(rp_res["replaced"]), 2)


if __name__ == "__main__":
    unittest.main()
