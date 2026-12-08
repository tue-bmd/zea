"""Tests for :mod:`zea.tools.annotation`, the GUI-free part of ``zea tools annotate``."""

import os

import h5py
import numpy as np
import pytest

from zea import File
from zea.data.file import validate_file
from zea.tools.annotation import (
    DEFAULT_LABEL,
    KEY_FRAMES_NAME,
    _custom_group,
    interpolate_labels,
    labels_to_masks,
    load_annotations,
    masks_to_labels,
    save_annotations,
    signed_distance,
)

N_FRAMES, H, W = 9, 64, 64
YY, XX = np.mgrid[:H, :W]


def disk(cy, cx, r):
    return np.hypot(YY - cy, XX - cx) < r


def ring(cy, cx, r_out, r_in):
    d = np.hypot(YY - cy, XX - cx)
    return (d < r_out) & (d >= r_in)


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def sequence(n_labels=1, key_frames=()):
    labels = np.zeros((N_FRAMES, H, W), dtype=np.uint8)
    keys = np.zeros((N_FRAMES, n_labels), dtype=bool)
    for frame, label in key_frames:
        keys[frame, label - 1] = True
    return labels, keys


# ── Interpolation ─────────────────────────────────────────────────────────────


def test_signed_distance_thresholds_back_to_the_mask():
    mask = ring(32, 32, 20, 10)
    assert np.array_equal(signed_distance(mask) < 0, mask)
    assert (signed_distance(np.ones((4, 4), bool)) < 0).all()
    assert (signed_distance(np.zeros((4, 4), bool)) > 0).all()


def test_interpolate_keeps_holes_of_a_moving_ring():
    labels, keys = sequence(key_frames=[(0, 1), (8, 1)])
    labels[0][ring(24, 24, 14, 8)] = 1
    labels[8][ring(40, 36, 18, 12)] = 1
    result = interpolate_labels(labels, keys)
    assert iou(result[4] == 1, ring(32, 30, 16, 10)) > 0.85
    assert result[4][32, 30] == 0, "the hole of the ring must stay empty"


def test_interpolate_follows_a_shape_that_moves_beyond_its_size():
    labels, keys = sequence(key_frames=[(0, 1), (8, 1)])
    labels[0][disk(32, 8, 5)] = 1
    labels[8][disk(32, 56, 5)] = 1
    result = interpolate_labels(labels, keys)
    assert iou(result[4] == 1, disk(32, 32, 5)) > 0.9


def test_interpolate_keeps_several_blobs_of_one_label():
    labels, keys = sequence(key_frames=[(0, 1), (8, 1)])
    labels[0][disk(20, 16, 6) | disk(20, 48, 6)] = 1
    labels[8][disk(40, 16, 8) | disk(40, 48, 8)] = 1
    result = interpolate_labels(labels, keys)
    assert iou(result[4] == 1, disk(30, 16, 7) | disk(30, 48, 7)) > 0.85


def test_interpolate_never_changes_key_frames_and_leaves_frames_outside_them():
    labels, keys = sequence(key_frames=[(2, 1), (6, 1)])
    labels[2][disk(20, 20, 6)] = 1
    labels[6][disk(40, 40, 6)] = 1
    labels[4][disk(10, 50, 3)] = 1  # stale pixels on a frame that gets recomputed
    labels[8][disk(50, 10, 3)] = 1  # pixels after the last key frame stay as they are
    result = interpolate_labels(labels, keys)
    assert np.array_equal(result[2], labels[2])
    assert np.array_equal(result[6], labels[6])
    assert result[4][10, 50] == 0
    for frame in (0, 1, 7, 8):
        assert np.array_equal(result[frame], labels[frame])


def test_interpolate_leaves_a_label_with_one_key_frame_alone():
    labels, keys = sequence(key_frames=[(4, 1)])
    labels[4][disk(32, 32, 8)] = 1
    assert np.array_equal(interpolate_labels(labels, keys), labels)


def test_interpolate_shrinks_a_label_that_disappears():
    labels, keys = sequence(key_frames=[(0, 1), (8, 1)])  # key frame 8 is empty on purpose
    labels[0][disk(32, 32, 12)] = 1
    result = interpolate_labels(labels, keys)
    areas = [(frame == 1).sum() for frame in result]
    assert areas[0] > areas[2] > 0
    assert areas[4] == areas[8] == 0


def test_interpolate_resolves_labels_without_overlap_and_respects_hand_drawn_pixels():
    labels, keys = sequence(n_labels=2, key_frames=[(0, 1), (8, 1), (0, 2), (4, 2), (8, 2)])
    labels[0][disk(32, 32, 10)] = 1
    labels[8][disk(32, 32, 10)] = 1
    labels[0][ring(32, 32, 16, 10)] = 2
    labels[8][ring(32, 32, 16, 10)] = 2
    labels[4][disk(32, 32, 16)] = 2  # label 2 drawn over label 1's area on frame 4
    result = interpolate_labels(labels, keys)
    assert np.array_equal(result[4], labels[4]), "label 1 must not paint over label 2"
    assert (result[2] == 1).sum() > 0 and (result[2] == 2).sum() > 0


def test_interpolate_leaves_labels_without_key_frames_alone():
    labels, keys = sequence(n_labels=2, key_frames=[(0, 1), (8, 1)])
    labels[0][disk(20, 20, 5)] = 1
    labels[8][disk(20, 20, 5)] = 1
    labels[3][disk(50, 50, 5)] = 2  # label 2 has no key frames at all
    result = interpolate_labels(labels, keys)
    assert np.array_equal(result[3] == 2, disk(50, 50, 5))


def test_interpolate_checks_shapes():
    labels, keys = sequence()
    with pytest.raises(ValueError, match="frames"):
        interpolate_labels(labels, keys[:-1])
    with pytest.raises(ValueError, match="shape"):
        interpolate_labels(labels[0], keys)


# ── Label images <-> masks ────────────────────────────────────────────────────


def test_labels_masks_round_trip_and_overlap():
    labels = np.zeros((2, 4, 4), np.uint8)
    labels[0, 0] = 1
    labels[1, 1] = 2
    masks = labels_to_masks(labels, 3)
    assert masks.shape == (2, 4, 4, 3) and not masks[..., 2].any()
    assert np.array_equal(masks_to_labels(masks), labels)
    masks[0, 0, 0, 1] = True
    with pytest.raises(ValueError, match="more than one label"):
        masks_to_labels(masks)


# ── zea files ─────────────────────────────────────────────────────────────────


def make_file(path, segmentation=None, dtype=np.float32):
    values = (np.random.default_rng(0).random((N_FRAMES, H, W)) * -60).astype(dtype)
    data = {
        "image": {"values": values, "coordinates": np.zeros((H, W, 3), dtype=np.float32)},
    }
    if segmentation is not None:
        data["segmentation"] = segmentation
    File.create(path, data=data, ignore_warnings=True, overwrite=True)
    return values


def paint_two_key_frames(annotations, label=1):
    annotations.labels[0][disk(20, 20, 6)] = label
    annotations.labels[8][disk(40, 40, 6)] = label
    annotations.key_frames[[0, 8], label - 1] = True
    annotations.labels = interpolate_labels(annotations.labels, annotations.key_frames)


def test_load_new_file_defaults(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    images = make_file(path)
    annotations = load_annotations(path)
    assert np.array_equal(annotations.images, images)
    assert annotations.label_names == [DEFAULT_LABEL]
    assert annotations.labels.shape == images.shape and not annotations.labels.any()
    assert annotations.key_frames.shape == (N_FRAMES, 1)
    assert annotations.data_group == "tracks/track_0/data"
    assert annotations.custom_group == "custom/track_0"
    assert annotations.default_dynamic_range() == (-60.0, 0.0)


def test_save_in_place_and_carry_on(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    make_file(path)
    annotations = load_annotations(path, label_names=["Lumen", "wall"])
    assert annotations.label_names == ["lumen", "wall"]
    paint_two_key_frames(annotations)
    save_annotations(annotations)
    validate_file(path)

    with File(path) as file:
        segmentation = file.data.segmentation
        assert segmentation.values.shape == (N_FRAMES, H, W, 2)
        assert list(segmentation.labels[:]) == ["lumen", "wall"]
        assert segmentation.coordinates.shape == (H, W, 3)
    with h5py.File(path) as file:
        assert file[f"custom/track_0/{KEY_FRAMES_NAME}"].shape == (N_FRAMES, 2)
        assert file[f"custom/track_0/{KEY_FRAMES_NAME}"].attrs["description"]

    again = load_annotations(path, label_names=["wall", "plaque"])
    assert again.label_names == ["lumen", "wall", "plaque"]
    assert np.array_equal(again.labels, annotations.labels)
    assert np.array_equal(np.flatnonzero(again.key_frames[:, 0]), [0, 8])
    assert not again.key_frames[:, 1:].any()


def test_saving_again_does_not_grow_the_file(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    make_file(path)
    annotations = load_annotations(path, label_names=["lumen"])
    paint_two_key_frames(annotations)
    # HDF5 may allocate a fresh metadata block once (64 KiB), so settle in first; from
    # then on saving again, also after adding labels, must not grow the file.
    for _ in range(3):
        save_annotations(annotations)
    size = os.path.getsize(path)
    for name in [None, "wall", "plaque"]:  # growing the label axis resizes in place
        if name is not None:
            annotations.add_label(name)
        for _ in range(4):
            save_annotations(annotations)
            assert os.path.getsize(path) == size
    with File(path) as file:
        assert file.data.segmentation.values.shape[-1] == 3
        assert file.data.segmentation.values.maxshape[-1] is None


def test_save_refuses_a_file_changed_since_reading(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    make_file(path)
    annotations = load_annotations(path)
    os.utime(path, ns=(0, 0))
    with pytest.raises(RuntimeError, match="changed on disk"):
        save_annotations(annotations)
    save_annotations(annotations, force=True)


def test_existing_segmentation_without_key_frames(tmp_path):
    """A segmentation made elsewhere counts as hand-drawn wherever it has pixels."""
    path = str(tmp_path / "scan.hdf5")
    values = np.zeros((N_FRAMES, H, W, 1), dtype=bool)
    values[3, 10:20, 10:20, 0] = True
    make_file(path, {"values": values, "labels": np.array(["lv"])})
    annotations = load_annotations(path)
    assert annotations.label_names == ["lv"]
    assert np.array_equal(np.flatnonzero(annotations.key_frames[:, 0]), [3])
    assert (annotations.labels[3] == 1).sum() == 100


def test_existing_segmentation_that_cannot_be_edited(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    values = np.zeros((N_FRAMES, H, W, 2), dtype=bool)
    values[0, 0, 0] = True  # one pixel with both labels
    make_file(path, {"values": values, "labels": np.array(["a", "b"])})
    with pytest.raises(ValueError, match="more than one label"):
        load_annotations(path)


def test_output_file_is_created_and_reopened(tmp_path):
    source = str(tmp_path / "scan.hdf5")
    output = str(tmp_path / "out" / "annotations.hdf5")
    os.makedirs(os.path.dirname(output))
    images = make_file(source)
    mtime = os.path.getmtime(source)

    annotations = load_annotations(source, label_names=["lumen"], output=output)
    paint_two_key_frames(annotations)
    save_annotations(annotations)
    assert os.path.getmtime(source) == mtime, "the source must not be written to"
    validate_file(output)

    again = load_annotations("does-not-matter.hdf5", output=output)
    assert again.path == output
    assert np.array_equal(again.images, images)
    assert np.array_equal(again.labels, annotations.labels)


def test_remote_file_needs_an_output():
    with pytest.raises(ValueError, match="--output"):
        load_annotations("hf://zeahub/some/file.hdf5")


def test_uint8_images_and_missing_map(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    make_file(path, dtype=np.uint8)
    assert load_annotations(path).default_dynamic_range() == (0.0, 255.0)
    with pytest.raises(ValueError, match="no 'data/image_sc' map"):
        load_annotations(path, key="data/image_sc")


def test_custom_group_per_track():
    assert _custom_group("tracks/track_2/data") == "custom/track_2"
    assert _custom_group("data") == "custom"


def test_pixel_aspect_from_coordinates(tmp_path):
    path = str(tmp_path / "scan.hdf5")
    make_file(path)
    annotations = load_annotations(path)
    assert annotations.pixel_aspect() == (1.0, 1.0)  # all-zero coordinates: no grid

    z, x = np.meshgrid(np.arange(H) * 2e-4, np.arange(W) * 1e-4, indexing="ij")
    annotations.coordinates = np.stack([x, np.zeros_like(x), z], axis=-1)
    assert annotations.pixel_aspect() == pytest.approx((2.0, 1.0))

    annotations.coordinates = np.stack([x, np.zeros_like(x), z**2], axis=-1)  # irregular
    assert annotations.pixel_aspect() == (1.0, 1.0)
