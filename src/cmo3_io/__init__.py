"""Milestone 1 lossless ``.cmo3`` container I/O and three-frame UV safety module."""

from .caff_codec import CaffArchive, CaffEntry, CaffFormatError, CaffHeader, is_caff, read_caff, write_caff
from .caff_zip import CaffZipError, has_central_directory_or_eocd, unzip_single, zip_single
from .cmo3_xml import ArtMeshInfo, BindingGuardInfo, BoundMeshError, Cmo3Document, Cmo3XmlError, PartInfo, SafetyOverwriteError
from .texture_frames import Affine2D, StoredUvFrame, UvFrameError, UvFrameInfo, extract_png_bytes, fit_affine, read_png_dimensions

__all__ = [
    "Affine2D",
    "ArtMeshInfo",
    "BindingGuardInfo",
    "BoundMeshError",
    "CaffArchive",
    "CaffEntry",
    "CaffFormatError",
    "CaffHeader",
    "CaffZipError",
    "Cmo3Document",
    "Cmo3XmlError",
    "PartInfo",
    "SafetyOverwriteError",
    "StoredUvFrame",
    "UvFrameError",
    "UvFrameInfo",
    "extract_png_bytes",
    "fit_affine",
    "has_central_directory_or_eocd",
    "is_caff",
    "read_caff",
    "read_png_dimensions",
    "unzip_single",
    "write_caff",
    "zip_single",
]
