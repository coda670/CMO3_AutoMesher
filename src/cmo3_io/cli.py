"""Command-line verification runner for Milestone 1 (cmo3_io)."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

from .caff_codec import read_caff
from .caff_zip import has_central_directory_or_eocd
from .cmo3_xml import ArtMeshInfo, Cmo3Document
from .test_mesh import generate_regular_grid_mesh, select_representative_meshes


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_roundtrip(src_path: Path, out_path: Path) -> dict[str, object]:
    """Perform zero-modification round-trip and verify binary/XML invariants."""
    src_arch = read_caff(src_path)
    doc = Cmo3Document.from_caff(src_arch, source_path=src_path)
    src_pis = doc.get_processing_instructions()
    src_art_count = len(doc.art_meshes)
    src_part_count = len(doc.parts)
    src_fmt_ver = doc.root.get("fileFormatVersion", "")
    src_non_xml_hashes = [
        (e.path, e.tag, _sha256_bytes(e.raw_blob))
        for e in src_arch.entries
        if e.tag != "main_xml"
    ]

    doc.save(out_path, force_reencode_xml=True)

    dst_arch = read_caff(out_path)
    dst_doc = Cmo3Document.from_caff(dst_arch, source_path=out_path)
    dst_main = dst_arch.find_first_by_tag("main_xml")
    assert dst_main is not None
    dst_main_plain = (
        bytes(b ^ (dst_arch.header.obfuscate_key & 0xFF) for b in dst_main.raw_blob)
        if dst_main.obfuscated
        else dst_main.raw_blob
    )
    if has_central_directory_or_eocd(dst_main_plain):
        raise AssertionError("main_xml ZIP stream contains forbidden Central Directory or EOCD")

    if dst_arch.guard_bytes != b"bc":
        raise AssertionError(f"Invalid guard bytes: {dst_arch.guard_bytes!r}")

    if len(dst_arch.entries) != len(src_arch.entries):
        raise AssertionError(
            f"Entry count mismatch: {len(dst_arch.entries)} != {len(src_arch.entries)}"
        )

    dst_non_xml_hashes = [
        (e.path, e.tag, _sha256_bytes(e.raw_blob))
        for e in dst_arch.entries
        if e.tag != "main_xml"
    ]
    if dst_non_xml_hashes != src_non_xml_hashes:
        raise AssertionError("Non-main_xml entry bytes changed during round-trip")

    dst_pis = dst_doc.get_processing_instructions()
    if dst_pis != src_pis:
        raise AssertionError(f"XML PIs mismatch: {len(dst_pis)} vs {len(src_pis)}")
    if dst_doc.root.get("fileFormatVersion", "") != src_fmt_ver:
        raise AssertionError("fileFormatVersion changed")
    if len(dst_doc.art_meshes) != src_art_count or len(dst_doc.parts) != src_part_count:
        raise AssertionError("ArtMesh or Part count changed during round-trip")

    return {
        "output": str(out_path),
        "entries": len(dst_arch.entries),
        "non_xml_exact": len(dst_non_xml_hashes),
        "pis": len(dst_pis),
        "art_meshes": len(dst_doc.art_meshes),
        "parts": len(dst_doc.parts),
    }


def verify_partial_replace(
    src_path: Path,
    out_path: Path,
    mesh_selectors: list[str] | None = None,
    cols: int = 5,
    rows: int = 5,
) -> dict[str, object]:
    """Replace 2-3 representative ArtMeshes and verify UV, winding, and untouched passthrough."""
    doc = Cmo3Document.load(src_path)
    orig_snapshots = {
        m.drawable_id: (list(m.positions), list(m.uvs), list(m.indices))
        for m in doc.art_meshes
    }

    targets: list[ArtMeshInfo] = []
    if mesh_selectors:
        for sel in mesh_selectors:
            found = doc.find_art_mesh(sel)
            if found is None:
                raise ValueError(f"ArtMesh selector {sel!r} not found in {src_path.name}")
            targets.append(found)
    else:
        targets = select_representative_meshes(doc, count=3)

    if not targets:
        raise RuntimeError(f"No replaceable ArtMesh found in {src_path.name}")

    replaced_reports: list[dict[str, object]] = []
    for target in targets:
        pts, tris = generate_regular_grid_mesh(target, cols=cols, rows=rows)
        info = doc.replace_art_mesh(target, pts, tris)
        replaced_reports.append(info)

    doc.save(out_path)

    # Re-read output and run structural + geometric audit
    reloaded = Cmo3Document.load(out_path)
    if len(reloaded.art_meshes) != len(orig_snapshots):
        raise AssertionError("ArtMesh count changed after partial replacement")

    replaced_ids = {t.drawable_id for t in targets}
    for m in reloaded.art_meshes:
        if m.drawable_id not in replaced_ids:
            orig_pos, orig_uv, orig_idx = orig_snapshots[m.drawable_id]
            if m.positions != orig_pos or m.uvs != orig_uv or m.indices != orig_idx:
                raise AssertionError(f"Untouched ArtMesh {m.drawable_id} was modified!")
            continue

        expected_v = cols * rows
        expected_t = (cols - 1) * (rows - 1) * 2
        if m.vertex_count != expected_v or m.triangle_count != expected_t:
            raise AssertionError(
                f"Replaced mesh {m.drawable_id} count mismatch: V={m.vertex_count}, T={m.triangle_count}"
            )
        if not m.has_editable_mesh:
            raise AssertionError(f"Replaced mesh {m.drawable_id} lost GEditableMesh2")
        if m.uv_frame is None:
            raise AssertionError(f"Replaced mesh {m.drawable_id} lost UV frame mapping")

        # Validate positive winding and Raster <-> Canvas consistency
        for t_idx in range(0, len(m.indices), 3):
            i0, i1, i2 = m.indices[t_idx], m.indices[t_idx + 1], m.indices[t_idx + 2]
            p0, p1, p2 = m.positions[i0], m.positions[i1], m.positions[i2]
            area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if area2 <= 0.0:
                raise AssertionError(f"Non-positive winding on {m.drawable_id} tri {t_idx // 3}")

        max_roundtrip_px = 0.0
        for (cx, cy), (su, sv) in zip(m.positions, m.uvs):
            if not (math.isfinite(su) and math.isfinite(sv)):
                raise AssertionError(f"Non-finite UV on {m.drawable_id}")
            if not (-0.5 <= su <= 1.5 and -0.5 <= sv <= 1.5):
                raise AssertionError(f"UV out of safe bounds on {m.drawable_id}: {(su, sv)}")
            px_from_uv = m.uv_frame.stored_uv_to_raster_px(su, sv)
            px_from_canvas = m.uv_frame.canvas_to_raster_px_pt(cx, cy)
            err = math.hypot(px_from_uv[0] - px_from_canvas[0], px_from_uv[1] - px_from_canvas[1])
            if err > max_roundtrip_px:
                max_roundtrip_px = err
        if max_roundtrip_px > 0.01:
            raise AssertionError(
                f"Raster<->Canvas round-trip residual {max_roundtrip_px:.4f}px too high on {m.drawable_id}"
            )

    return {
        "output": str(out_path),
        "untouched_verified": len(reloaded.art_meshes) - len(replaced_ids),
        "replaced": replaced_reports,
    }


def _parse_grid(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid --grid {spec!r}; expected COLSxROWS like 5x5")
    return int(parts[0]), int(parts[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CMO3 Auto-Mesher Milestone 1 IO verifier")
    parser.add_argument("--input", type=Path, help="Single source .cmo3 file path")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("_test_data"),
        help="Directory of read-only source .cmo3 files (default: _test_data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("_test_data/out"),
        help="Output directory for exported .cmo3 files (default: _test_data/out)",
    )
    parser.add_argument(
        "--mode",
        choices=["roundtrip", "replace", "both"],
        default="both",
        help="Verification mode (default: both)",
    )
    parser.add_argument(
        "--meshes",
        type=str,
        default="",
        help="Optional comma-separated ArtMesh names/drawable_ids to replace",
    )
    parser.add_argument(
        "--grid",
        type=_parse_grid,
        default=(5, 5),
        help="Test grid resolution COLSxROWS (default: 5x5)",
    )

    args = parser.parse_args(argv)
    if args.input is not None:
        files = [args.input]
    else:
        files = sorted(args.input_dir.glob("*.cmo3"))

    if not files:
        print("No .cmo3 files found to process.", file=sys.stderr)
        return 1

    mesh_selectors = [s.strip() for s in args.meshes.split(",") if s.strip()] or None
    cols, rows = args.grid
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for src in files:
        print(f"\n=== Processing {src} ===")
        if args.mode in ("roundtrip", "both"):
            rt_out = args.output_dir / f"{src.stem}_roundtrip.cmo3"
            rt_res = verify_roundtrip(src, rt_out)
            print(
                f"  [ROUNDTRIP OK] -> {rt_res['output']} | "
                f"entries={rt_res['entries']} (non-xml exact={rt_res['non_xml_exact']}) | "
                f"PIs={rt_res['pis']} | ArtMeshes={rt_res['art_meshes']} | Parts={rt_res['parts']}"
            )
        if args.mode in ("replace", "both"):
            rp_out = args.output_dir / f"{src.stem}_replaced.cmo3"
            rp_res = verify_partial_replace(
                src, rp_out, mesh_selectors=mesh_selectors, cols=cols, rows=rows
            )
            print(
                f"  [REPLACE OK]   -> {rp_res['output']} | "
                f"untouched={rp_res['untouched_verified']}"
            )
            for item in rp_res["replaced"]:
                w, h = item["image_size"]
                u0, u1 = item["u_range"]
                v0, v1 = item["v_range"]
                print(
                    f"    - {item['drawable_id']} ({item['name']}) | {w}x{h}px | "
                    f"frame={item['frame']} | V={item['vertex_count']} T={item['triangle_count']} "
                    f"E={item['edge_count']} (boundary={item['boundary_edge_count']}) | "
                    f"U=[{u0:.4f}, {u1:.4f}] V=[{v0:.4f}, {v1:.4f}]"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
