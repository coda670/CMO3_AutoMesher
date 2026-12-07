"""QUndoCommand implementations for single, batch, and restore mesh operations."""

from __future__ import annotations

from typing import Callable, Sequence

from PySide6.QtGui import QUndoCommand

from cmo3_io import ArtMeshInfo

from .state import MeshSnapshot, ProjectState


class ReplaceMeshCommand(QUndoCommand):
    """Undoable single-ArtMesh replacement."""

    def __init__(
        self,
        state: ProjectState,
        mesh_info: ArtMeshInfo,
        before: MeshSnapshot,
        after: MeshSnapshot,
        allow_bound: bool = True,
        already_applied: bool = True,
        on_changed: Callable[[list[str]], None] | None = None,
    ) -> None:
        super().__init__(f"重布点: {mesh_info.name or mesh_info.drawable_id}")
        self.state = state
        self.mesh_info = mesh_info
        self.before = before
        self.after = after
        self.allow_bound = allow_bound
        self._skip_first_redo = already_applied
        self.on_changed = on_changed

    def undo(self) -> None:
        self.state.restore_snapshot(self.mesh_info, self.before, allow_bound=self.allow_bound)
        if self.on_changed is not None:
            self.on_changed([self.mesh_info.guid_uuid])

    def redo(self) -> None:
        if self._skip_first_redo:
            self._skip_first_redo = False
            if self.on_changed is not None:
                self.on_changed([self.mesh_info.guid_uuid])
            return
        self.state.restore_snapshot(self.mesh_info, self.after, allow_bound=self.allow_bound)
        if self.on_changed is not None:
            self.on_changed([self.mesh_info.guid_uuid])


class BatchReplaceMeshCommand(QUndoCommand):
    """Undoable atomic batch replacement across multiple ArtMeshes."""

    def __init__(
        self,
        state: ProjectState,
        entries: Sequence[tuple[ArtMeshInfo, MeshSnapshot, MeshSnapshot]],
        allow_bound: bool = True,
        already_applied: bool = True,
        on_changed: Callable[[list[str]], None] | None = None,
    ) -> None:
        super().__init__(f"批量重布点 ({len(entries)} 部件)")
        self.state = state
        self.entries = list(entries)
        self.allow_bound = allow_bound
        self._skip_first_redo = already_applied
        self.on_changed = on_changed

    def undo(self) -> None:
        guids: list[str] = []
        for mesh_info, before, _after in reversed(self.entries):
            self.state.restore_snapshot(mesh_info, before, allow_bound=self.allow_bound)
            guids.append(mesh_info.guid_uuid)
        if self.on_changed is not None:
            self.on_changed(guids)

    def redo(self) -> None:
        guids = [m.guid_uuid for m, _, _ in self.entries]
        if self._skip_first_redo:
            self._skip_first_redo = False
            if self.on_changed is not None:
                self.on_changed(guids)
            return
        for mesh_info, _before, after in self.entries:
            self.state.restore_snapshot(mesh_info, after, allow_bound=self.allow_bound)
        if self.on_changed is not None:
            self.on_changed(guids)


class RestoreOriginalMeshCommand(QUndoCommand):
    """Undoable restoration of a part's original mesh snapshot."""

    def __init__(
        self,
        state: ProjectState,
        mesh_info: ArtMeshInfo,
        before: MeshSnapshot,
        original: MeshSnapshot,
        on_changed: Callable[[list[str]], None] | None = None,
    ) -> None:
        super().__init__(f"还原原始网格: {mesh_info.name or mesh_info.drawable_id}")
        self.state = state
        self.mesh_info = mesh_info
        self.before = before
        self.original = original
        self.on_changed = on_changed

    def undo(self) -> None:
        self.state.restore_snapshot(self.mesh_info, self.before, allow_bound=True)
        if self.on_changed is not None:
            self.on_changed([self.mesh_info.guid_uuid])

    def redo(self) -> None:
        self.state.restore_snapshot(self.mesh_info, self.original, allow_bound=True)
        if self.on_changed is not None:
            self.on_changed([self.mesh_info.guid_uuid])
