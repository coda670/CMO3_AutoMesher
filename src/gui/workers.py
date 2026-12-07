"""Background thread workers, LRU PNG decode cache, and generation_id preemption."""

from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict
from typing import Callable, Sequence

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Signal

from cmo3_io import ArtMeshInfo, CaffArchive, extract_png_bytes
from mesher import MeshResult, MesherParams, generate_mesh


class PreviewGenerationTracker:
    """Thread-safe monotonic generation counter for preemptive preview cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gen_id = 0

    def next_id(self) -> int:
        with self._lock:
            self._gen_id += 1
            return self._gen_id

    def current_id(self) -> int:
        with self._lock:
            return self._gen_id

    def is_current(self, gen_id: int) -> bool:
        with self._lock:
            return gen_id == self._gen_id

    def invalidate(self) -> int:
        return self.next_id()


class TextureLruCache:
    """Thread-safe LRU cache storing decoded RGBA numpy arrays keyed by image path."""

    def __init__(self, max_bytes: int = 512 * 1024 * 1024) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[int, int, np.ndarray]] = OrderedDict()
        self._current_bytes = 0

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def get(self, image_path: str) -> tuple[int, int, np.ndarray] | None:
        with self._lock:
            item = self._entries.get(image_path)
            if item is not None:
                self._entries.move_to_end(image_path)
            return item

    def put(self, image_path: str, width: int, height: int, rgba: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgba, dtype=np.uint8)
        nbytes = int(arr.nbytes)
        with self._lock:
            old = self._entries.pop(image_path, None)
            if old is not None:
                self._current_bytes -= int(old[2].nbytes)
            self._entries[image_path] = (int(width), int(height), arr)
            self._current_bytes += nbytes
            while self._current_bytes > self.max_bytes and len(self._entries) > 1:
                _k, (_w, _h, evicted) = self._entries.popitem(last=False)
                self._current_bytes -= int(evicted.nbytes)

    def get_or_decode(
        self,
        archive: CaffArchive,
        image_path: str,
    ) -> tuple[int, int, np.ndarray] | None:
        cached = self.get(image_path)
        if cached is not None:
            return cached
        raw = extract_png_bytes(archive, image_path)
        if raw is None:
            return None
        with Image.open(io.BytesIO(raw)) as im:
            rgba = np.ascontiguousarray(im.convert("RGBA"), dtype=np.uint8)
        h, w = rgba.shape[:2]
        self.put(image_path, w, h, rgba)
        return (w, h, rgba)


class TextureDecodeSignals(QObject):
    texture_ready = Signal(int, str, int, int, bytes)
    progress = Signal(int, int, int)
    finished = Signal(int)


def _safe_emit(sig, *args) -> None:
    try:
        sig.emit(*args)
    except RuntimeError:
        pass


class TextureDecodeWorker(QRunnable):
    """Lazily decode embedded PNG entries on a background thread for GPU upload."""

    def __init__(
        self,
        archive: CaffArchive,
        image_paths: Sequence[str],
        cache: TextureLruCache,
        epoch: int,
        is_epoch_active: Callable[[int], bool],
        should_yield: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__()
        self.archive = archive
        self.image_paths = list(image_paths)
        self.cache = cache
        self.epoch = epoch
        self.is_epoch_active = is_epoch_active
        self.should_yield = should_yield
        self.signals = TextureDecodeSignals()

    def run(self) -> None:
        try:
            total = len(self.image_paths)
            for idx, img_path in enumerate(self.image_paths, start=1):
                if not self.is_epoch_active(self.epoch):
                    return
                if self.should_yield is not None and self.should_yield():
                    time.sleep(0.008)
                    if not self.is_epoch_active(self.epoch):
                        return
                try:
                    decoded = self.cache.get_or_decode(self.archive, img_path)
                    if decoded is not None and self.is_epoch_active(self.epoch):
                        w, h, rgba = decoded
                        _safe_emit(self.signals.texture_ready, self.epoch, img_path, w, h, rgba.tobytes())
                except Exception:
                    pass
                if idx == total or idx % 8 == 0:
                    if self.is_epoch_active(self.epoch):
                        _safe_emit(self.signals.progress, self.epoch, idx, total)
        finally:
            _safe_emit(self.signals.finished, self.epoch)


class MeshPreviewSignals(QObject):
    result_ready = Signal(int, str, object)
    result_failed = Signal(int, str, str, object)
    finished = Signal(int, str)


class MeshPreviewWorker(QRunnable):
    """Compute a live preview mesh in a background worker with generation_id preemption."""

    def __init__(
        self,
        gen_id: int,
        guid: str,
        rgba: np.ndarray,
        params: MesherParams,
        guide_lines: Sequence[Sequence[tuple[float, float]]],
        tracker: PreviewGenerationTracker,
        excluded_feature_ids: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.gen_id = gen_id
        self.guid = guid
        self.rgba = rgba
        self.params = params.with_overrides()
        self.guide_lines = [list(poly) for poly in guide_lines]
        self.tracker = tracker
        self.excluded_feature_ids = list(excluded_feature_ids or ())
        self.signals = MeshPreviewSignals()

    def run(self) -> None:
        try:
            if not self.tracker.is_current(self.gen_id):
                return
            try:
                result = generate_mesh(
                    rgba=self.rgba,
                    params=self.params,
                    guide_lines=self.guide_lines,
                    raise_on_failure=False,
                    excluded_feature_ids=self.excluded_feature_ids,
                )
            except Exception as exc:
                _safe_emit(
                    self.signals.result_failed,
                    self.gen_id,
                    self.guid,
                    f"{type(exc).__name__}: {exc}",
                    None,
                )
                return

            if not self.tracker.is_current(self.gen_id):
                return

            if result.metrics.is_geometrically_valid and result.points and result.triangles:
                _safe_emit(self.signals.result_ready, self.gen_id, self.guid, result)
            else:
                msg = "; ".join(result.metrics.contract_failures) or "网格几何校验未通过"
                _safe_emit(self.signals.result_failed, self.gen_id, self.guid, msg, result)
        finally:
            _safe_emit(self.signals.finished, self.gen_id, self.guid)


class BatchMeshSignals(QObject):
    progress = Signal(int, int, str)
    finished = Signal(list, list, list)


class BatchMeshWorker(QRunnable):
    """Run meshing over multiple ArtMeshes on a worker thread before committing on main thread."""

    def __init__(
        self,
        tasks: Sequence[tuple[ArtMeshInfo, list[list[tuple[float, float]]], set[str]]],
        params: MesherParams,
        archive: CaffArchive,
        texture_cache: TextureLruCache,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self.tasks = list(tasks)
        self.archive = archive
        self.texture_cache = texture_cache
        self.params = params.with_overrides()
        self.cancel_event = cancel_event or threading.Event()
        self.signals = BatchMeshSignals()

    def run(self) -> None:
        succeeded: list[tuple[ArtMeshInfo, MeshResult]] = []
        review_items: list[tuple[str, str, str]] = []
        failed: list[tuple[str, str, str]] = []
        total = len(self.tasks)
        try:
            self._run_tasks(total, succeeded, review_items, failed)
        finally:
            _safe_emit(self.signals.finished, succeeded, review_items, failed)

    def _run_tasks(self, total: int, succeeded: list, review_items: list, failed: list) -> None:
        for idx, (mesh_info, guides, excl) in enumerate(self.tasks, start=1):
            if self.cancel_event.is_set():
                break
            label = mesh_info.name or mesh_info.drawable_id
            _safe_emit(self.signals.progress, idx, total, label)
            rgba = None
            try:
                assert mesh_info.uv_frame is not None
                decoded = self.texture_cache.get_or_decode(self.archive, mesh_info.uv_frame.image_path)
                if decoded is None:
                    failed.append((mesh_info.guid_uuid, label, "贴图解码失败"))
                    continue
                rgba = decoded[2]
                del decoded
                res = generate_mesh(
                    rgba=rgba,
                    params=self.params,
                    guide_lines=guides,
                    raise_on_failure=False,
                    excluded_feature_ids=excl,
                )
                if res.metrics.is_geometrically_valid and res.points and res.triangles:
                    succeeded.append((mesh_info, res))
                    if not res.metrics.passed_contract or res.metrics.has_low_soft_coverage:
                        soft_pct = res.metrics.soft_alpha_coverage_ratio * 100.0
                        if res.metrics.alpha_coverage_ratio < 0.985:
                            reason = f"硬覆盖 {res.metrics.alpha_coverage_ratio * 100.0:.1f}% / 柔边 {soft_pct:.1f}%"
                        else:
                            reason = f"柔边覆盖 {soft_pct:.1f}%"
                        review_items.append((mesh_info.guid_uuid, label, reason))
                else:
                    msg = "; ".join(res.metrics.contract_failures) or "几何校验失败"
                    failed.append((mesh_info.guid_uuid, label, msg))
            except Exception as exc:
                failed.append((mesh_info.guid_uuid, label, str(exc)))
            finally:
                rgba = None
