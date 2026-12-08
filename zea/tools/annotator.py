"""Paint multi-class annotations on a zea sequence in napari, and interpolate them.

This is the window behind ``zea tools annotate``. It needs napari, which is an optional
dependency: ``pip install "zea[annotate]"``.

The frames of the annotated map are shown as a stack with a frame slider, under a napari
labels layer to paint on. napari provides the drawing itself:

======================  ==============================================
Paint / erase           ``2`` or ``P`` / ``1`` or ``E``
Brush size              ``[`` and ``]``, or the slider in the layer controls
Fill / polygon          ``4`` or ``F`` / ``3`` (``Enter`` closes the polygon)
Previous / next label   ``-`` / ``=``
Don't paint over others ``B`` (preserve labels)
Undo / redo             ``Ctrl+Z`` / ``Ctrl+Shift+Z``
Pan and zoom            ``6`` or ``Z``, or hold ``Space`` while painting
Previous / next frame   ``Left`` / ``Right``, or the frame slider
======================  ==============================================

The *zea annotate* panel on the right adds what makes it work for sequences: every frame
a label is painted on becomes a key frame of that label, and **Interpolate** (``I``)
fills in the other frames from the key frames (see
:func:`zea.tools.annotation.interpolate_labels`). Scrub through the result, correct a
frame that is off (it becomes a key frame too) and interpolate again. ``K`` marks or
unmarks the current frame as a key frame of the selected label, e.g. to accept an
interpolated frame as it is or to let one be interpolated again.

**Save** writes the segmentation and key frames into the zea file (see
:mod:`zea.tools.annotation`); closing the window with unsaved changes asks whether to save.
"""

from __future__ import annotations

from importlib.util import find_spec

import numpy as np

from zea import log
from zea.tools.annotation import (
    DEFAULT_KEY,
    Annotations,
    interpolate_labels,
    load_annotations,
    save_annotations,
)

if find_spec("napari") is None:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        'zea tools annotate needs napari. Install it with: pip install "zea[annotate]"'
    )

# Imported unguarded, so a broken Qt install (e.g. missing system libraries) reports
# its own cause instead of being mistaken for a missing napari.
import napari  # noqa: E402
from app_model.types import KeyCode, KeyMod  # noqa: E402
from napari.components import ViewerModel  # noqa: E402
from napari.layers import Labels  # noqa: E402
from qtpy.QtCore import Qt, QTimer  # noqa: E402
from qtpy.QtGui import QColor, QIcon, QPixmap  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


#: Brush size (in pixels) the labels layer starts with.
DEFAULT_BRUSH_SIZE = 10


def _swatch(color) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor.fromRgbF(*np.clip(np.asarray(color, dtype=float), 0, 1)))
    return QIcon(pixmap)


class AnnotatorWidget(QWidget):
    """Side panel tying a napari labels layer to :class:`~zea.tools.annotation.Annotations`.

    Args:
        viewer (napari.components.ViewerModel): The viewer to annotate in, usually a
            :class:`napari.Viewer`; its window is not used.
        annotations (Annotations): The sequence and its annotations so far.
        dynamic_range (tuple[float, float], optional): Display range of the images.
            Defaults to :meth:`Annotations.default_dynamic_range`.
    """

    def __init__(
        self,
        viewer: ViewerModel,
        annotations: Annotations,
        dynamic_range: tuple[float, float] | None = None,
    ):
        super().__init__()
        self.viewer = viewer
        self.annotations = annotations
        self.dirty = False

        contrast = dynamic_range or annotations.default_dynamic_range()
        scale = (1.0, *annotations.pixel_aspect())  # frames, z, x
        self.image_layer = viewer.add_image(
            annotations.images,
            name=annotations.map_name,
            colormap="gray",
            contrast_limits=list(contrast),
            scale=scale,
        )
        self.layer = Labels(annotations.labels, name="annotations", opacity=0.5, scale=scale)
        viewer.add_layer(self.layer)
        self.layer.brush_size = DEFAULT_BRUSH_SIZE
        self.layer.selected_label = 1
        self.layer.mode = "paint"
        # What the labels looked like after the last stroke, to see what a stroke changed.
        self._snapshot = np.array(self.layer.data, copy=True)

        self._build_ui()

        self.layer.events.paint.connect(self._on_paint)
        self.layer.events.selected_label.connect(self._on_selected_label)
        self.viewer.dims.events.current_step.connect(self._refresh_status)
        self.layer.bind_key("i", lambda _layer: self.interpolate(), overwrite=True)
        self.layer.bind_key("k", lambda _layer: self.toggle_key_frame(), overwrite=True)
        undo, redo = KeyMod.CtrlCmd | KeyCode.KeyZ, KeyMod.CtrlCmd | KeyMod.Shift | KeyCode.KeyZ
        self.layer.bind_key(undo, lambda _layer: self.undo(), overwrite=True)
        self.layer.bind_key(redo, lambda _layer: self.redo(), overwrite=True)

        self._refresh_labels()
        self._refresh_status()

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("<b>Labels</b>"))
        self.label_list = QListWidget()
        self.label_list.currentRowChanged.connect(self._on_label_row)
        layout.addWidget(self.label_list)

        add_row = QHBoxLayout()
        self.new_label = QLineEdit()
        self.new_label.setPlaceholderText("new label, e.g. plaque")
        self.new_label.returnPressed.connect(self._on_add_label)
        add_button = QPushButton("Add")
        add_button.clicked.connect(self._on_add_label)
        add_row.addWidget(self.new_label)
        add_row.addWidget(add_button)
        layout.addLayout(add_row)

        self.key_frame_title = QLabel()
        layout.addWidget(self.key_frame_title)
        self.key_frame_list = QListWidget()
        self.key_frame_list.itemClicked.connect(self._on_key_frame_clicked)
        layout.addWidget(self.key_frame_list)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.toggle_button = QPushButton("Mark key frame (K)")
        self.toggle_button.clicked.connect(self.toggle_key_frame)
        interpolate_button = QPushButton("Interpolate (I)")
        interpolate_button.clicked.connect(self.interpolate)
        save_button = QPushButton("Save")
        save_button.clicked.connect(self.save)
        for button in (self.toggle_button, interpolate_button, save_button):
            layout.addWidget(button)

        help_text = QLabel(
            "Paint 2/P · erase 1/E · brush size [ ] · fill F · polygon 3 · "
            "label - = · preserve others B · undo Ctrl+Z · pan/zoom Z or Space · "
            "frames Left/Right"
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        layout.addStretch()

    @property
    def current_frame(self) -> int:
        return int(self.viewer.dims.current_step[0])

    @property
    def current_label(self) -> int:
        """1-based label selected in the layer, 0 when background is selected."""
        label = int(self.layer.selected_label)
        return label if 0 < label <= len(self.annotations.label_names) else 0

    def _refresh_labels(self) -> None:
        self.label_list.blockSignals(True)
        self.label_list.clear()
        for value, name in enumerate(self.annotations.label_names, start=1):
            item = QListWidgetItem(_swatch(self.layer.get_color(value)), f"{value}  {name}")
            self.label_list.addItem(item)
        if self.current_label:
            self.label_list.setCurrentRow(self.current_label - 1)
        self.label_list.blockSignals(False)

    def _refresh_status(self, *_) -> None:
        frame, label = self.current_frame, self.current_label
        n_frames = len(self.annotations.images)
        self.key_frame_list.clear()
        if not label:
            self.key_frame_title.setText("<b>Key frames</b>")
            self.status.setText(f"Frame {frame} of {n_frames - 1}. Select a label to paint.")
            self.toggle_button.setEnabled(False)
            return
        name = self.annotations.label_names[label - 1]
        frames = np.flatnonzero(self.annotations.key_frames[:, label - 1])
        self.key_frame_title.setText(f"<b>Key frames of {name}</b> ({len(frames)})")
        for key_frame in frames:
            item = QListWidgetItem(f"frame {key_frame}")
            item.setData(Qt.ItemDataRole.UserRole, int(key_frame))
            self.key_frame_list.addItem(item)
        is_key = bool(self.annotations.key_frames[frame, label - 1])
        self.toggle_button.setEnabled(True)
        self.toggle_button.setText("Unmark key frame (K)" if is_key else "Mark key frame (K)")
        kind = "a key frame" if is_key else "not a key frame (interpolated)"
        unsaved = " Unsaved changes." if self.dirty else ""
        self.status.setText(f"Frame {frame} of {n_frames - 1} is {kind} of {name}.{unsaved}")

    # ── Events ────────────────────────────────────────────────────────────

    def _on_label_row(self, row: int) -> None:
        if row >= 0:
            self.layer.selected_label = row + 1

    def _on_selected_label(self, *_) -> None:
        self._refresh_labels()
        self._refresh_status()

    def _on_key_frame_clicked(self, item: QListWidgetItem) -> None:
        self.viewer.dims.set_current_step(0, item.data(Qt.ItemDataRole.UserRole))

    def _on_add_label(self) -> None:
        from zea.tools.selection_tool import normalize_title

        text = self.new_label.text()
        try:
            name = normalize_title(text)
        except ValueError:
            return
        self._sync_from_layer()
        dtype = self.annotations.labels.dtype
        value = self.annotations.add_label(name)
        if self.annotations.labels.dtype != dtype:  # outgrew the label dtype
            self.layer.data = self.annotations.labels  # ty: ignore[invalid-assignment] - napari types ndarray as not LayerDataProtocol
            self._snapshot = np.array(self.annotations.labels, copy=True)
        self.new_label.clear()
        self.dirty = True
        self.layer.selected_label = value
        self._refresh_labels()
        self._refresh_status()

    def _on_paint(self, *_) -> None:
        # napari emits `paint` before writing the pixels when a stroke is not part of a
        # mouse drag, so look at the labels once the current event has been handled.
        QTimer.singleShot(0, self._record_strokes)

    def _record_strokes(self) -> None:
        """Mark every label a stroke changed as drawn by hand on the frame it was drawn on.

        Compares against the labels before the stroke rather than reading the event,
        whose contents napari keeps private. This covers painting, erasing (the label
        erased becomes a key frame), filling, polygons and painting over another label.
        """
        data = np.asarray(self.layer.data)
        frame = self.current_frame
        changed_frames = [frame] if np.any(data[frame] != self._snapshot[frame]) else []
        if not changed_frames:  # painted elsewhere than the shown frame, e.g. axes rolled
            changed_frames = np.flatnonzero(np.any(data != self._snapshot, axis=(1, 2)))
        n_labels = len(self.annotations.label_names)
        for f in changed_frames:
            changed = data[f] != self._snapshot[f]
            touched = np.union1d(data[f][changed], self._snapshot[f][changed])
            touched = touched[(touched > 0) & (touched <= n_labels)].astype(int)
            self.annotations.key_frames[f, touched - 1] = True
            self._snapshot[f] = data[f]
        if len(changed_frames):
            self.dirty = True
            self._refresh_status()

    # ── Actions ───────────────────────────────────────────────────────────

    def _sync_from_layer(self) -> None:
        self.annotations.labels = np.asarray(self.layer.data)

    def toggle_key_frame(self) -> None:
        """Mark or unmark the current frame as a key frame of the selected label."""
        label = self.current_label
        if not label:
            return
        key_frames = self.annotations.key_frames
        key_frames[self.current_frame, label - 1] ^= True
        self.dirty = True
        self._refresh_status()

    def interpolate(self) -> None:
        """Fill in every frame that is not a key frame, label by label."""
        if not self.annotations.key_frames.any():
            self.viewer.status = "Paint a label on a frame first, then interpolate."
            return
        self._sync_from_layer()
        self.viewer.status = "Interpolating..."
        current = self.annotations.labels
        result = interpolate_labels(current, self.annotations.key_frames)
        changed = np.nonzero(current != result)
        # Write through the layer's edit history, as one step, so Ctrl+Z undoes it.
        with self.layer.block_history():
            self.layer.data_setitem(changed, result[changed])
        # The history emits `paint`; with the snapshot up to date, no key frames get marked.
        self._snapshot = np.array(self.layer.data, copy=True)
        self._sync_from_layer()
        self.dirty = True
        self.viewer.status = "Interpolated."
        self._refresh_status()

    def undo(self) -> None:
        """Undo the last stroke or interpolation."""
        self.layer.undo()
        self._after_history_change()

    def redo(self) -> None:
        """Redo the last undone stroke or interpolation."""
        self.layer.redo()
        self._after_history_change()

    def _after_history_change(self) -> None:
        # Undo and redo do not emit `paint`, so the strokes after them would otherwise be
        # compared against labels the layer no longer has.
        self._snapshot = np.array(self.layer.data, copy=True)
        self._sync_from_layer()
        self.dirty = True
        self._refresh_status()

    def save(self) -> bool:
        """Write the annotations into the zea file. Returns whether they were saved."""
        self._sync_from_layer()
        try:
            save_annotations(self.annotations)
        except RuntimeError as e:
            answer = QMessageBox.question(self, "File changed", f"{e}\n\nOverwrite anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                return False
            save_annotations(self.annotations, force=True)
        self.dirty = False
        self.viewer.status = f"Saved to {self.annotations.path}"
        self._refresh_status()
        return True


def _ask_to_save(widget: AnnotatorWidget) -> None:
    """After the window closed with unsaved changes, offer to save them on the terminal."""
    answer = input(f"Save the unsaved annotations to {widget.annotations.path}? [Y/n] ")
    if answer.strip().lower() in ("", "y", "yes"):
        widget._sync_from_layer()
        save_annotations(widget.annotations, force=True)
    else:
        log.warning("Discarded the unsaved annotations.")


def run_annotator(
    path: str,
    key: str = DEFAULT_KEY,
    track: str | int | None = None,
    labels: list[str] | None = None,
    output: str | None = None,
    dynamic_range: tuple[float, float] | None = None,
) -> Annotations:
    """Open a zea file in napari to paint, interpolate and save annotations.

    This is the entry point behind ``zea tools annotate``; see the module docstring for
    how to use the window.

    Args:
        path (str): The zea file to annotate. Its annotations are saved into it, unless
            ``output`` is given.
        key (str, optional): Data key of the map to annotate. Defaults to ``data/image``.
        track (str | int, optional): Label or index of the track, for multi-track files.
        labels (list[str], optional): Labels to annotate, added after those already in
            the file.
        output (str, optional): Save to this file instead (created with a copy of the
            annotated map). Required for ``hf://`` inputs.
        dynamic_range (tuple[float, float], optional): Display range of the images.
            Defaults to -60 to 0 dB for float images.

    Returns:
        Annotations: The annotations as they were when the window closed.
    """
    annotations = load_annotations(path, key, track, labels or (), output)
    log.info(
        f"Annotating {len(annotations.images)} frames with labels "
        f"{annotations.label_names}; saving to {log.yellow(annotations.path)}."
    )
    viewer = napari.Viewer(title=f"zea annotate - {path}")
    widget = AnnotatorWidget(viewer, annotations, dynamic_range)
    viewer.window.add_dock_widget(widget, name="zea annotate", area="right")
    napari.run()

    if widget.dirty:
        _ask_to_save(widget)
    return widget.annotations
