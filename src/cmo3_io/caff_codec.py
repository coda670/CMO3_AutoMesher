"""CAFF binary container codec for Live2D Cubism ``.cmo3`` files.

Implements exact binary layout:
- 26-byte un-obfuscated Header (``CAFF``, archiveVersion, formatId, formatVersion,
  signed int32 obfuscateKey, 8-byte reserved bytes)
- 28-byte un-obfuscated Preview block
- XOR-obfuscated File Table (count + entries with 7-bit MSB-first varint UTF-8 strings,
  sign-extended 64-bit XOR startPos masked to 32-bit, int32 fileSize, bool obfuscated,
  u8 compression, 8-byte reserved)
- Contiguous raw blobs (per-entry XOR obfuscation and optional CaffZip compression)
- 2-byte un-obfuscated trailing guard bytes ``b'bc'``
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from .caff_zip import unzip_single, zip_single

CAFF_MAGIC = b"CAFF"
HEADER_BYTES = 26
PREVIEW_BYTES = 28
HEADER_AND_PREVIEW_BYTES = HEADER_BYTES + PREVIEW_BYTES  # 54
GUARD_BYTES = b"bc"

COMPRESSION_NONE_ZERO = 0
COMPRESSION_NONE = 16
COMPRESSION_ZIP = 33


class CaffFormatError(ValueError):
    """Raised when a CAFF container violates format invariants."""


def is_compressed_code(code: int) -> bool:
    """Return True if *code* indicates a compressed CAFF entry."""
    return code not in (COMPRESSION_NONE_ZERO, COMPRESSION_NONE)


def _xor_key64(key: int) -> int:
    """Replicate Cubism/Umamo int32 -> int64 sign-extended mask ``(key << 32) | key``."""
    # Python ints are arbitrary precision; keep signed 32-bit semantics explicitly.
    signed32 = ((key + 0x80000000) & 0xFFFFFFFF) - 0x80000000
    k64 = signed32 & 0xFFFFFFFFFFFFFFFF
    return (((k64 << 32) & 0xFFFFFFFFFFFFFFFF) | k64) & 0xFFFFFFFFFFFFFFFF


def _xor_bytes(data: bytes, key8: int) -> bytes:
    if not key8:
        return data
    table = bytes(i ^ key8 for i in range(256))
    return data.translate(table)


class _BinaryReader:
    def __init__(self, data: bytes, pos: int = 0, key: int = 0) -> None:
        self.data = data
        self.pos = pos
        self.key = key
        self.k8 = key & 0xFF
        self.k32 = key & 0xFFFFFFFF
        self.k64 = _xor_key64(key)

    def _take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise CaffFormatError(f"Unexpected EOF reading {n} bytes at offset {self.pos}")
        chunk = self.data[self.pos : end]
        self.pos = end
        return chunk

    def read_u8(self) -> int:
        return self._take(1)[0] ^ self.k8

    def read_bool(self) -> bool:
        return self.read_u8() != 0

    def read_int16(self) -> int:
        raw = struct.unpack(">H", self._take(2))[0]
        v = raw ^ (self.key & 0xFFFF)
        return v - 0x10000 if v >= 0x8000 else v

    def read_int32(self) -> int:
        raw = struct.unpack(">I", self._take(4))[0]
        v = raw ^ self.k32
        return v - 0x100000000 if v >= 0x80000000 else v

    def read_int64(self) -> int:
        raw = struct.unpack(">Q", self._take(8))[0]
        v = raw ^ self.k64
        return v - 0x10000000000000000 if v >= 0x8000000000000000 else v

    def read_varint(self) -> int:
        value = 0
        for _ in range(4):
            b = self.read_u8()
            value = (value << 7) | (b & 0x7F)
            if (b & 0x80) == 0:
                return value
        raise CaffFormatError(f"Malformed 7-bit varint exceeding 4 bytes near offset {self.pos}")

    def read_string(self) -> str:
        length = self.read_varint()
        raw = _xor_bytes(self._take(length), self.k8)
        return raw.decode("utf-8")

    def read_raw(self, n: int) -> bytes:
        return self._take(n)


class _BinaryWriter:
    def __init__(self, key: int = 0) -> None:
        self.buf = bytearray()
        self.key = key
        self.k8 = key & 0xFF
        self.k32 = key & 0xFFFFFFFF
        self.k64 = _xor_key64(key)

    def write_u8(self, value: int) -> None:
        self.buf.append((value & 0xFF) ^ self.k8)

    def write_bool(self, value: bool) -> None:
        self.write_u8(1 if value else 0)

    def write_int16(self, value: int) -> None:
        masked = (value & 0xFFFF) ^ (self.key & 0xFFFF)
        self.buf.extend(struct.pack(">H", masked))

    def write_int32(self, value: int) -> None:
        masked = (value & 0xFFFFFFFF) ^ self.k32
        self.buf.extend(struct.pack(">I", masked))

    def write_int64(self, value: int) -> None:
        masked = (value & 0xFFFFFFFFFFFFFFFF) ^ self.k64
        self.buf.extend(struct.pack(">Q", masked))

    def write_varint(self, value: int) -> None:
        if value < 0 or value >= (1 << 28):
            raise CaffFormatError(f"Varint out of 28-bit range: {value}")
        parts = [value & 0x7F]
        value >>= 7
        while value > 0:
            parts.append((value & 0x7F) | 0x80)
            value >>= 7
        for b in reversed(parts):
            self.write_u8(b)

    def write_string(self, text: str) -> None:
        raw = text.encode("utf-8")
        self.write_varint(len(raw))
        self.buf.extend(_xor_bytes(raw, self.k8))

    def write_raw(self, data: bytes) -> None:
        self.buf.extend(data)


@dataclass
class CaffHeader:
    archive_version: tuple[int, int, int]
    format_id: bytes
    format_version: tuple[int, int, int]
    obfuscate_key: int
    header_reserved: bytes  # 8 bytes
    preview_image_type: int
    preview_color_type: int
    preview_reserved_1: bytes  # 2 bytes
    preview_width: int
    preview_height: int
    preview_start_pos: int
    preview_file_size: int
    preview_reserved_2: bytes  # 8 bytes


@dataclass
class CaffEntry:
    path: str
    tag: str
    start_pos: int
    file_size: int
    obfuscated: bool
    compression: int
    reserved: bytes  # 8 bytes (un-obfuscated skip bytes in table)
    raw_blob: bytes  # stored bytes in file (still obfuscated/compressed if flags set)

    def decode_data(self, obfuscate_key: int) -> bytes:
        """Return de-obfuscated and decompressed payload bytes."""
        data = _xor_bytes(self.raw_blob, obfuscate_key & 0xFF) if self.obfuscated else self.raw_blob
        if is_compressed_code(self.compression):
            return unzip_single(data)
        return data

    def replace_data(self, plain_bytes: bytes, obfuscate_key: int, compress: bool | None = None) -> None:
        """Encode *plain_bytes* back into ``raw_blob`` and update ``file_size``."""
        use_zip = is_compressed_code(self.compression) if compress is None else compress
        if use_zip:
            if not is_compressed_code(self.compression):
                self.compression = COMPRESSION_ZIP
            encoded = zip_single(plain_bytes)
        else:
            encoded = plain_bytes
        if self.obfuscated:
            encoded = _xor_bytes(encoded, obfuscate_key & 0xFF)
        self.raw_blob = encoded
        self.file_size = len(encoded)


@dataclass
class CaffArchive:
    header: CaffHeader
    entries: list[CaffEntry] = field(default_factory=list)
    guard_bytes: bytes = GUARD_BYTES

    def find_first_by_tag(self, tag: str) -> CaffEntry | None:
        for entry in self.entries:
            if entry.tag == tag:
                return entry
        return None

    def find_by_path(self, path: str) -> CaffEntry | None:
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def decode_entry(self, entry: CaffEntry) -> bytes:
        return entry.decode_data(self.header.obfuscate_key)

    def replace_entry_data(self, entry: CaffEntry, plain_bytes: bytes, compress: bool | None = None) -> None:
        entry.replace_data(plain_bytes, self.header.obfuscate_key, compress=compress)


def is_caff(data_or_path: Union[bytes, Path, str]) -> bool:
    """Check whether bytes or file starts with the ``CAFF`` magic header."""
    if isinstance(data_or_path, (bytes, bytearray, memoryview)):
        return bytes(data_or_path[:4]) == CAFF_MAGIC
    with open(data_or_path, "rb") as f:
        return f.read(4) == CAFF_MAGIC


def read_caff(source: Union[bytes, Path, str]) -> CaffArchive:
    """Parse a CAFF container from file path or raw bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        data = Path(source).read_bytes()

    if len(data) < HEADER_AND_PREVIEW_BYTES + 2:
        raise CaffFormatError(f"File too small to be CAFF: {len(data)} bytes")
    if data[:4] != CAFF_MAGIC:
        raise CaffFormatError(f"Invalid CAFF magic: {data[:4]!r}")

    hdr_reader = _BinaryReader(data, pos=4, key=0)
    archive_version = (hdr_reader.read_u8(), hdr_reader.read_u8(), hdr_reader.read_u8())
    format_id = hdr_reader.read_raw(4)
    format_version = (hdr_reader.read_u8(), hdr_reader.read_u8(), hdr_reader.read_u8())
    obfuscate_key = hdr_reader.read_int32()
    header_reserved = hdr_reader.read_raw(8)

    preview_image_type = hdr_reader.read_u8()
    preview_color_type = hdr_reader.read_u8()
    preview_reserved_1 = hdr_reader.read_raw(2)
    preview_width = hdr_reader.read_int16()
    preview_height = hdr_reader.read_int16()
    preview_start_pos = hdr_reader.read_int64() & 0xFFFFFFFF
    preview_file_size = hdr_reader.read_int32()
    preview_reserved_2 = hdr_reader.read_raw(8)

    header = CaffHeader(
        archive_version=archive_version,
        format_id=format_id,
        format_version=format_version,
        obfuscate_key=obfuscate_key,
        header_reserved=header_reserved,
        preview_image_type=preview_image_type,
        preview_color_type=preview_color_type,
        preview_reserved_1=preview_reserved_1,
        preview_width=preview_width,
        preview_height=preview_height,
        preview_start_pos=preview_start_pos,
        preview_file_size=preview_file_size,
        preview_reserved_2=preview_reserved_2,
    )

    tbl_reader = _BinaryReader(data, pos=HEADER_AND_PREVIEW_BYTES, key=obfuscate_key)
    count = tbl_reader.read_int32()
    if count < 0 or count > 1_000_000:
        raise CaffFormatError(f"Invalid CAFF entry count: {count}")

    entries: list[CaffEntry] = []
    for _ in range(count):
        epath = tbl_reader.read_string()
        etag = tbl_reader.read_string()
        start_pos = tbl_reader.read_int64() & 0xFFFFFFFF
        file_size = tbl_reader.read_int32()
        obfuscated = tbl_reader.read_bool()
        compression = tbl_reader.read_u8()
        reserved = tbl_reader.read_raw(8)
        if file_size < 0 or start_pos + file_size > len(data):
            raise CaffFormatError(
                f"Entry {epath!r} slice [{start_pos}, {start_pos + file_size}) out of bounds ({len(data)})"
            )
        raw_blob = data[start_pos : start_pos + file_size]
        entries.append(
            CaffEntry(
                path=epath,
                tag=etag,
                start_pos=start_pos,
                file_size=file_size,
                obfuscated=obfuscated,
                compression=compression,
                reserved=reserved,
                raw_blob=raw_blob,
            )
        )

    guard = data[-2:]
    if guard != GUARD_BYTES:
        raise CaffFormatError(f"Missing trailing CAFF guard bytes b'bc'; found {guard!r}")

    return CaffArchive(header=header, entries=entries, guard_bytes=guard)


def write_caff(archive: CaffArchive, out_path: Union[Path, str, None] = None) -> bytes:
    """Serialize *archive* into CAFF binary format, optionally writing to *out_path*."""
    hdr = archive.header
    key = hdr.obfuscate_key

    # Measure exact obfuscated file table byte length first so start_pos values are exact.
    dummy_tbl = _BinaryWriter(key=key)
    dummy_tbl.write_int32(len(archive.entries))
    for entry in archive.entries:
        dummy_tbl.write_string(entry.path)
        dummy_tbl.write_string(entry.tag)
        dummy_tbl.write_int64(0)
        dummy_tbl.write_int32(len(entry.raw_blob))
        dummy_tbl.write_bool(entry.obfuscated)
        dummy_tbl.write_u8(entry.compression)
        dummy_tbl.write_raw(entry.reserved if len(entry.reserved) == 8 else b"\x00" * 8)

    table_size = len(dummy_tbl.buf)
    cursor = HEADER_AND_PREVIEW_BYTES + table_size

    # Recompute contiguous start_pos for all entries
    tbl = _BinaryWriter(key=key)
    tbl.write_int32(len(archive.entries))
    preview_start = hdr.preview_start_pos
    for entry in archive.entries:
        entry.start_pos = cursor
        entry.file_size = len(entry.raw_blob)
        if entry.tag == "preview" and hdr.preview_file_size > 0:
            preview_start = cursor
        tbl.write_string(entry.path)
        tbl.write_string(entry.tag)
        tbl.write_int64(cursor)
        tbl.write_int32(entry.file_size)
        tbl.write_bool(entry.obfuscated)
        tbl.write_u8(entry.compression)
        tbl.write_raw(entry.reserved if len(entry.reserved) == 8 else b"\x00" * 8)
        cursor += entry.file_size

    hw = _BinaryWriter(key=0)
    hw.write_raw(CAFF_MAGIC)
    for b in hdr.archive_version:
        hw.write_u8(b)
    hw.write_raw(hdr.format_id[:4].ljust(4, b"-"))
    for b in hdr.format_version:
        hw.write_u8(b)
    hw.write_int32(key)
    hw.write_raw(hdr.header_reserved[:8].ljust(8, b"\x00"))

    hw.write_u8(hdr.preview_image_type)
    hw.write_u8(hdr.preview_color_type)
    hw.write_raw(hdr.preview_reserved_1[:2].ljust(2, b"\x00"))
    hw.write_int16(hdr.preview_width)
    hw.write_int16(hdr.preview_height)
    hw.write_int64(preview_start)
    hw.write_int32(hdr.preview_file_size)
    hw.write_raw(hdr.preview_reserved_2[:8].ljust(8, b"\x00"))

    out = bytearray(hw.buf)
    out.extend(tbl.buf)
    for entry in archive.entries:
        out.extend(entry.raw_blob)
    out.extend(archive.guard_bytes if len(archive.guard_bytes) == 2 else GUARD_BYTES)

    result = bytes(out)
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result)
    return result
