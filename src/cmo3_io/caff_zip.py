"""Partial single-entry ZIP stream codec used inside CAFF archives.

Cubism CAFF compressed entries use a partial ZIP stream containing a single
entry named ``contents``:
1. Local File Header (``PK\\x03\\x04``, flags ``0x0808``, zero sizes/CRC)
2. Raw DEFLATE stream (no zlib/gzip wrapper)
3. Data Descriptor (``PK\\x07\\x08``, CRC32, compressed size, uncompressed size)
No Central Directory and no End of Central Directory (EOCD) are written.
"""

from __future__ import annotations

import struct
import zlib

LOCAL_FILE_HEADER_SIG = b"PK\x03\x04"
DATA_DESCRIPTOR_SIG = b"PK\x07\x08"
CENTRAL_DIR_SIG = b"PK\x01\x02"
EOCD_SIG = b"PK\x05\x06"

FLAG_DATA_DESCRIPTOR = 0x0008
FLAG_UTF8_NAME = 0x0800
PARTIAL_ZIP_FLAGS = FLAG_DATA_DESCRIPTOR | FLAG_UTF8_NAME
ENTRY_NAME = b"contents"


class CaffZipError(ValueError):
    """Raised when a CAFF partial ZIP stream is malformed or exceeds limits."""


def has_central_directory_or_eocd(blob: bytes) -> bool:
    """Return True if *blob* contains ZIP Central Directory or EOCD records."""
    return CENTRAL_DIR_SIG in blob or EOCD_SIG in blob


def parse_data_descriptor(blob: bytes) -> tuple[int, int, int] | None:
    """Parse trailing 16-byte ZIP Data Descriptor ``(crc32, comp_size, uncomp_size)``."""
    if len(blob) >= 16 and blob[-16:-12] == DATA_DESCRIPTOR_SIG:
        return struct.unpack("<III", blob[-12:])
    return None


def unzip_single(blob: bytes, max_uncompressed: int = 256 * 1024 * 1024) -> bytes:
    """Decompress a CAFF partial single-entry ZIP stream into raw bytes."""
    if len(blob) < 30 or blob[:4] != LOCAL_FILE_HEADER_SIG:
        raise CaffZipError("Missing PK\\x03\\x04 local file header signature")

    flags, method = struct.unpack("<HH", blob[6:10])
    if method != 8:
        raise CaffZipError(f"Unsupported compression method {method}; expected DEFLATE (8)")

    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    payload_start = 30 + name_len + extra_len
    if payload_start > len(blob):
        raise CaffZipError("Truncated local file header in partial ZIP stream")

    descriptor = parse_data_descriptor(blob)
    if descriptor is not None:
        expected_crc, expected_comp, expected_uncomp = descriptor
        if expected_uncomp > max_uncompressed:
            raise CaffZipError(
                f"Declared uncompressed size {expected_uncomp} exceeds safety cap {max_uncompressed}"
            )
        compressed_slice = blob[payload_start:-16]
    else:
        expected_crc = None
        expected_comp = None
        expected_uncomp = None
        compressed_slice = blob[payload_start:]

    decomp = zlib.decompressobj(-15)
    chunks: list[bytes] = []
    total_out = 0
    chunk_size = 65536
    offset = 0
    while offset < len(compressed_slice) and not decomp.eof:
        part = compressed_slice[offset : offset + chunk_size]
        offset += chunk_size
        out = decomp.decompress(part, max_uncompressed - total_out + 1)
        total_out += len(out)
        if total_out > max_uncompressed:
            raise CaffZipError(f"Decompressed output exceeds safety cap {max_uncompressed}")
        chunks.append(out)

    tail = decomp.flush()
    total_out += len(tail)
    if total_out > max_uncompressed:
        raise CaffZipError(f"Decompressed output exceeds safety cap {max_uncompressed}")
    chunks.append(tail)

    if not decomp.eof:
        raise CaffZipError("Incomplete raw DEFLATE stream in partial ZIP entry")

    result = b"".join(chunks)

    if descriptor is not None:
        actual_crc = zlib.crc32(result) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise CaffZipError(
                f"CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )
        if len(result) != expected_uncomp:
            raise CaffZipError(
                f"Uncompressed size mismatch: expected {expected_uncomp}, got {len(result)}"
            )
        consumed_comp = len(compressed_slice) - len(decomp.unused_data)
        if consumed_comp != expected_comp:
            raise CaffZipError(
                f"Compressed size mismatch: expected {expected_comp}, got {consumed_comp}"
            )
    elif flags & FLAG_DATA_DESCRIPTOR:
        # Fallback if descriptor was located immediately after unused_data
        unused = decomp.unused_data
        if len(unused) >= 16 and unused[:4] == DATA_DESCRIPTOR_SIG:
            crc, _, uncomp = struct.unpack("<III", unused[4:16])
            if (zlib.crc32(result) & 0xFFFFFFFF) != crc or len(result) != uncomp:
                raise CaffZipError("Trailing data descriptor validation failed")

    return result


def zip_single(payload: bytes, level: int = 6) -> bytes:
    """Compress *payload* into a CAFF partial single-entry ZIP stream (no CD/EOCD)."""
    comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=-15)
    compressed = comp.compress(payload) + comp.flush()

    crc = zlib.crc32(payload) & 0xFFFFFFFF
    uncomp_size = len(payload)
    comp_size = len(compressed)

    # Local File Header (30 bytes): sizes & CRC are explicitly zeroed when bit 3 is set.
    local_header = struct.pack(
        "<4sHHHHHIIIHH",
        LOCAL_FILE_HEADER_SIG,
        20,  # version needed to extract (2.0)
        PARTIAL_ZIP_FLAGS,
        8,  # DEFLATE
        0,  # mod time
        0,  # mod date
        0,  # crc32 (in data descriptor)
        0,  # compressed size (in data descriptor)
        0,  # uncompressed size (in data descriptor)
        len(ENTRY_NAME),
        0,  # extra field length
    )
    data_descriptor = struct.pack(
        "<4sIII",
        DATA_DESCRIPTOR_SIG,
        crc,
        comp_size & 0xFFFFFFFF,
        uncomp_size & 0xFFFFFFFF,
    )
    return local_header + ENTRY_NAME + compressed + data_descriptor
