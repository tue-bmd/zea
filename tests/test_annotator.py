"""Tests for the napari side of ``zea tools annotate`` (:mod:`zea.tools.annotator`).

Skipped unless napari is installed (``pip install "zea[annotate]"``). The panel is
driven on a :class:`napari.components.ViewerModel`, the viewer without its OpenGL
canvas, so the tests run headless (Qt's offscreen platform) and are not hit by the
canvas crashing once TensorFlow is loaded, as it is in the test session.
"""

import os
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("napari")
annotator = pytest.importorskip("zea.tools.annotator")

from napari.components import ViewerModel  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from zea import File  # noqa: E402
from zea.tools.annotation import load_annotations  # noqa: E402

N_FRAMES, H, W = 9, 64, 64


@pytest.fixture
def widget(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    values = (np.random.default_rng(0).random((N_FRAMES, H, W)) * -60).astype(np.float32)
    File.create(
        path,
        data={"image": {"values": values, "coordinates": np.zeros((H, W, 3), np.float32)}},
        ignore_warnings=True,
    )
    app = QApplication.instance() or QApplication([])  # noqa: F841 - widgets need one
    annotations = load_annotations(path, label_names=["lumen", "wall"])
    widget = annotator.AnnotatorWidget(ViewerModel(), annotations)
    yield widget
    widget.deleteLater()


def go_to(widget, frame):
    widget.viewer.dims.set_current_step(0, frame)


def stroke(widget, coord, label):
    """Paint like a mouse stroke would, and let the widget see it."""
    widget.layer.paint(coord, label)
    QApplication.processEvents()


def test_strokes_mark_key_frames(widget):
    layer, key_frames = widget.layer, widget.annotations.key_frames
    assert layer.mode == "paint" and layer.brush_size == annotator.DEFAULT_BRUSH_SIZE
    assert tuple(widget.image_layer.contrast_limits) == (-60.0, 0.0)

    go_to(widget, 0)
    layer.selected_label = 2
    stroke(widget, (0, 20, 20), 2)
    layer.selected_label = 1
    stroke(widget, (0, 20, 20), 1)  # painting over 'wall' changes it too
    assert np.argwhere(key_frames).tolist() == [[0, 0], [0, 1]]

    go_to(widget, 8)
    stroke(widget, (8, 40, 40), 1)
    stroke(widget, (8, 40, 40), 0)  # erasing is drawing by hand as well
    stroke(widget, (8, 42, 42), 1)
    assert np.argwhere(key_frames).tolist() == [[0, 0], [0, 1], [8, 0]]
    assert widget.dirty
    assert "key frame of lumen" in widget.status.text()


def test_interpolate_toggle_add_label_and_save(widget):
    layer = widget.layer
    go_to(widget, 0)
    stroke(widget, (0, 20, 20), 1)
    go_to(widget, 8)
    stroke(widget, (8, 40, 40), 1)

    widget.interpolate()
    areas = [(layer.data[f] == 1).sum() for f in range(N_FRAMES)]
    assert all(area > 0 for area in areas)

    go_to(widget, 4)
    widget.toggle_key_frame()
    assert widget.annotations.key_frames[4, 0]
    assert "Unmark" in widget.toggle_button.text()

    widget.new_label.setText("Plaque")
    widget._on_add_label()
    assert widget.annotations.label_names == ["lumen", "wall", "plaque"]
    assert layer.selected_label == 3 and widget.label_list.count() == 3

    assert widget.save() and not widget.dirty
    again = load_annotations(widget.annotations.path)
    assert again.label_names == ["lumen", "wall", "plaque"]
    assert np.array_equal(again.labels, layer.data)
    assert np.argwhere(again.key_frames).tolist() == [[0, 0], [4, 0], [8, 0]]


def test_interpolate_stays_between_key_frames_and_undoes(widget):
    layer = widget.layer
    go_to(widget, 1)
    stroke(widget, (1, 20, 20), 1)
    go_to(widget, 5)
    stroke(widget, (5, 40, 40), 1)
    before = np.array(layer.data, copy=True)

    widget.interpolate()
    areas = [(layer.data[f] == 1).sum() for f in range(N_FRAMES)]
    assert areas[0] == 0 and all(areas[1:6]) and not any(areas[6:])

    widget.undo()
    assert np.array_equal(layer.data, before)
    assert np.array_equal(widget.annotations.labels, before)
    widget.redo()
    assert all((layer.data[f] == 1).any() for f in range(1, 6))

    widget.undo()
    go_to(widget, 7)
    stroke(widget, (7, 30, 30), 1)  # the undone frames must not become key frames
    assert np.argwhere(widget.annotations.key_frames).tolist() == [[1, 0], [5, 0], [7, 0]]


def test_interpolate_without_key_frames_does_nothing(widget):
    widget.interpolate()
    assert not widget.dirty
    assert not widget.layer.data.any()
