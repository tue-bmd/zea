"""Multi-class annotation of zea image sequences, without any GUI.

The parts of :mod:`zea.tools.annotator` (``zea tools annotate``) that do not need a
window: interpolating hand-drawn key frames over a sequence, converting between label
images and :class:`~zea.data.spec.Segmentation` masks, and reading and writing the
annotations in a zea file. Being free of GUI imports, it can be used in scripts and
batch jobs as well.

Label images and key frames
---------------------------

An annotation is held as a label image per frame, shape ``(n_frames, z, x)``, where
``0`` is background and ``i`` is the ``i``-th label (1-based), so every pixel belongs to
at most one label. Next to it, ``key_frames`` of shape ``(n_frames, n_labels)`` records
which frames of each label were drawn by hand. :func:`interpolate_labels` fills in the
other frames from those, and never changes a hand-drawn one.

Storage
-------

The annotations are written into the zea file itself, next to the map that was
annotated::

    tracks/track_0/data/segmentation/values       (n_frames, z, x, n_labels) bool
    tracks/track_0/data/segmentation/labels       (n_labels,) str
    tracks/track_0/data/segmentation/coordinates  copied from the annotated map
    custom/track_0/segmentation_key_frames        (n_frames, n_labels) bool

``values`` is resizable along the label axis and overwritten in place, so saving again
or adding a label does not make the file grow (HDF5 does not reclaim the space of a
deleted dataset).

Example
-------

.. doctest::

    >>> import numpy as np
    >>> from zea.tools.annotation import interpolate_labels
    >>> labels = np.zeros((5, 32, 32), dtype=np.uint8)
    >>> labels[0, 4:12, 4:12] = 1  # a square in the first frame ...
    >>> labels[4, 20:28, 20:28] = 1  # ... that moved in the last
    >>> key_frames = np.zeros((5, 1), dtype=bool)
    >>> key_frames[[0, 4], 0] = True
    >>> interpolated = interpolate_labels(labels, key_frames)
    >>> [int((frame == 1).sum()) for frame in interpolated]
    [64, 64, 64, 64, 64]
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

import h5py
import numpy as np
from scipy import ndimage

from zea import log
from zea.internal.preset_utils import HF_PREFIX

#: Data key annotated in a zea file when none is given.
DEFAULT_KEY = "data/image"

#: Name of the segmentation map written next to the annotated map.
SEGMENTATION_NAME = "segmentation"

#: Name of the custom dataset recording which frames were drawn by hand.
KEY_FRAMES_NAME = "segmentation_key_frames"

#: Label used when neither the file nor the caller names one.
DEFAULT_LABEL = "roi"

#: Display range (in dB) for float images, which zea stores as dB at or below 0.
DEFAULT_DYNAMIC_RANGE = (-60.0, 0.0)


# ── Interpolation ─────────────────────────────────────────────────────────────


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance to the edge of a mask: negative inside, positive outside.

    Thresholding the result at 0 (``< 0``) gives back ``mask`` exactly.

    Args:
        mask (np.ndarray): 2D boolean mask.

    Returns:
        np.ndarray: float32 array of the same shape as ``mask``.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.all():  # no outside to measure from
        return np.full(mask.shape, -float(sum(mask.shape)), dtype=np.float32)
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return (outside - inside).astype(np.float32)


@dataclass
class _KeyShape:
    """A key frame of one label, prepared for interpolation."""

    sdf: np.ndarray
    #: (row, col) centre of mass, None for an empty mask.
    centroid: np.ndarray | None
    #: Largest distance from the edge inside the mask (0 when empty).
    depth: float


def _key_shape(mask: np.ndarray) -> _KeyShape:
    if not mask.any():
        return _KeyShape(np.empty(0, np.float32), None, 0.0)
    sdf = signed_distance(mask)
    return _KeyShape(sdf, np.array(ndimage.center_of_mass(mask)), float(-sdf.min()))


def _blend(a: _KeyShape, b: _KeyShape, t: float, shape: tuple) -> np.ndarray:
    """Signed distance of the shape a fraction ``t`` of the way from ``a`` to ``b``.

    Both shapes are moved onto the interpolated centre of mass before their signed
    distances are blended, so a structure that moves further than its own size between
    the key frames travels along instead of fading out in one place and in at the other.
    A label that is empty on one side shrinks away, gone half way.
    """
    if a.centroid is None and b.centroid is None:
        return np.full(shape, np.inf, dtype=np.float32)
    if a.centroid is None:
        a = _KeyShape(np.full(shape, b.depth, np.float32), None, 0.0)
    if b.centroid is None:
        b = _KeyShape(np.full(shape, a.depth, np.float32), None, 0.0)

    sdf_a, sdf_b = a.sdf, b.sdf
    if a.centroid is not None and b.centroid is not None:
        centroid = (1 - t) * a.centroid + t * b.centroid
        sdf_a = ndimage.shift(sdf_a, centroid - a.centroid, order=1, mode="nearest")
        sdf_b = ndimage.shift(sdf_b, centroid - b.centroid, order=1, mode="nearest")
    return (1 - t) * sdf_a + t * sdf_b


def interpolate_labels(labels: np.ndarray, key_frames: np.ndarray) -> np.ndarray:
    """Fill in the frames of a label sequence that were not drawn by hand.

    Each label is interpolated on its own, between the two key frames around a frame,
    by blending the signed distance maps of the key frame masks after aligning their
    centres of mass. This copes with holes (a vessel wall), several blobs per label, and
    structures that move further than their own size. Frames before the first or after
    the last key frame of a label hold that key frame's mask.

    Hand-drawn pixels always win: on a frame, the pixels of every label that is a key
    frame there are kept as they are, and so are the pixels of labels without any key
    frame. The remaining pixels go to the interpolated label with the most negative
    signed distance, so interpolated labels never overlap.

    Args:
        labels (np.ndarray): Label images of shape ``(n_frames, z, x)``, with ``0`` for
            background and ``i`` for the ``i``-th label.
        key_frames (np.ndarray): Boolean array of shape ``(n_frames, n_labels)``, True
            where a label was drawn by hand on that frame.

    Returns:
        np.ndarray: The interpolated label images, same shape and dtype as ``labels``.
    """
    labels = np.asarray(labels)
    key_frames = np.asarray(key_frames, dtype=bool)
    if labels.ndim != 3:
        raise ValueError(f"Expected labels of shape (n_frames, z, x), got {labels.shape}.")
    n_frames, n_labels = key_frames.shape
    if n_frames != len(labels):
        raise ValueError(
            f"key_frames covers {n_frames} frames, but there are {len(labels)} label images."
        )

    frame_shape = labels.shape[1:]
    keys = {c: np.flatnonzero(key_frames[:, c]) for c in range(n_labels)}
    shapes: dict[tuple[int, int], _KeyShape] = {}

    def key_shape(c: int, frame: int) -> _KeyShape:
        if (c, frame) not in shapes:
            shapes[c, frame] = _key_shape(labels[frame] == c + 1)
        return shapes[c, frame]

    result = labels.copy()
    for frame in range(n_frames):
        to_fill = [c for c in range(n_labels) if len(keys[c]) and not key_frames[frame, c]]
        if not to_fill:
            continue
        # Clear only the labels that are recomputed here; the rest stay as drawn.
        recomputed = np.isin(labels[frame], np.array(to_fill) + 1)
        out = np.where(recomputed, 0, labels[frame])

        best = np.full(frame_shape, np.inf, dtype=np.float32)
        winner = np.zeros(frame_shape, dtype=labels.dtype)
        for c in to_fill:
            k = keys[c]
            after = np.searchsorted(k, frame)
            if after == 0 or after == len(k):  # outside the key frames: hold the nearest
                nearest = k[0] if after == 0 else k[-1]
                sdf = np.where(labels[nearest] == c + 1, -1.0, 1.0).astype(np.float32)
            else:
                start, end = k[after - 1], k[after]
                t = (frame - start) / (end - start)
                sdf = _blend(key_shape(c, start), key_shape(c, end), t, frame_shape)
            closer = sdf < best
            best = np.where(closer, sdf, best)
            winner = np.where(closer, c + 1, winner)

        result[frame] = np.where((out == 0) & (best < 0), winner, out)
    return result


# ── Label images <-> segmentation masks ───────────────────────────────────────


def label_dtype(n_labels: int) -> np.dtype:
    """Smallest unsigned integer dtype that holds ``n_labels`` labels and background."""
    return np.dtype(np.uint8 if n_labels < np.iinfo(np.uint8).max else np.uint16)


def labels_to_masks(labels: np.ndarray, n_labels: int) -> np.ndarray:
    """One boolean channel per label, ``(n_frames, z, x)`` -> ``(n_frames, z, x, n_labels)``."""
    labels = np.asarray(labels)
    return labels[..., None] == np.arange(1, n_labels + 1, dtype=labels.dtype)


def masks_to_labels(masks: np.ndarray) -> np.ndarray:
    """Collapse boolean channels into label images, ``(..., n_labels)`` -> ``(...)``.

    Raises:
        ValueError: If a pixel belongs to more than one label, which a label image cannot
            represent.
    """
    masks = np.asarray(masks, dtype=bool)
    overlap = masks.sum(axis=-1) > 1
    if overlap.any():
        frames = np.unique(np.nonzero(overlap)[0])
        raise ValueError(
            f"The segmentation has pixels with more than one label (e.g. in frame "
            f"{int(frames[0])}, {len(frames)} frames in total). The annotator draws every "
            "pixel with at most one label, so it cannot edit this segmentation."
        )
    n_labels = masks.shape[-1]
    labels = np.zeros(masks.shape[:-1], dtype=label_dtype(n_labels))
    for c in range(n_labels):
        labels[masks[..., c]] = c + 1
    return labels


# ── zea files ─────────────────────────────────────────────────────────────────


@dataclass
class Annotations:
    """A sequence to annotate, with its annotations so far and where they are saved.

    Built by :func:`load_annotations` and written back by :func:`save_annotations`.
    """

    #: The frames to annotate, ``(n_frames, z, x)``.
    images: np.ndarray
    #: Label images, ``(n_frames, z, x)``: 0 is background, ``i`` is ``label_names[i - 1]``.
    labels: np.ndarray
    #: Names of the labels.
    label_names: list[str]
    #: True where a label was drawn by hand on a frame, ``(n_frames, n_labels)``.
    key_frames: np.ndarray
    #: The zea file the annotations are saved in.
    path: str
    #: HDF5 path of the data group holding the annotated map, e.g. ``tracks/track_0/data``.
    data_group: str
    #: Name of the annotated map in ``data_group``, e.g. ``image``.
    map_name: str
    #: Per-pixel coordinates of the annotated map, copied into the segmentation.
    coordinates: np.ndarray | None
    #: Where the images were read from: ``path``, or the source of a new output file.
    source: str
    #: Track to read from ``source`` when the output file still has to be created.
    track: str | int | None = None
    #: ``st_mtime_ns`` of ``path`` when it was read or last saved, None if it does not
    #: exist yet. Saving refuses when the file changed since.
    mtime_ns: int | None = None

    @property
    def custom_group(self) -> str:
        """Custom group holding the key frames, per track for track-based files."""
        return _custom_group(self.data_group)

    def add_label(self, name: str) -> int:
        """Add a label (if new) and return its 1-based value in :attr:`labels`."""
        if name in self.label_names:
            return self.label_names.index(name) + 1
        self.label_names.append(name)
        self.key_frames = np.concatenate(
            [self.key_frames, np.zeros((len(self.key_frames), 1), dtype=bool)], axis=1
        )
        dtype = label_dtype(len(self.label_names))
        if self.labels.dtype != dtype:
            self.labels = self.labels.astype(dtype)
        return len(self.label_names)

    def pixel_aspect(self) -> tuple[float, float]:
        """Relative pixel size along (z, x), from the coordinates, for an undistorted view.

        ``(1, 1)`` when the coordinates are missing or not a regular grid (e.g. polar).
        """
        coordinates = self.coordinates
        if coordinates is None or coordinates.ndim != 3 or min(coordinates.shape[:2]) < 2:
            return (1.0, 1.0)
        steps = []
        for axis in (0, 1):
            diffs = np.diff(coordinates, axis=axis)
            step = diffs.reshape(-1, 3)[0]
            if not np.allclose(diffs, step, rtol=1e-3, atol=1e-9):
                return (1.0, 1.0)
            steps.append(float(np.linalg.norm(step)))
        if min(steps) <= 0:
            return (1.0, 1.0)
        return (steps[0] / min(steps), steps[1] / min(steps))

    def default_dynamic_range(self) -> tuple[float, float]:
        """A display range for the images: 0-255 for uint8, the dB range for floats."""
        if self.images.dtype == np.uint8:
            return (0.0, 255.0)
        return DEFAULT_DYNAMIC_RANGE


def _custom_group(data_group: str) -> str:
    """Custom group for the key frames of ``data_group``: ``custom/track_0`` or ``custom``."""
    parts = PurePosixPath(data_group).parts
    return f"custom/{parts[1]}" if parts[0] == "tracks" else "custom"


def _mtime_ns(path: str) -> int | None:
    return os.stat(path).st_mtime_ns if os.path.exists(path) else None


def _data_group_path(file, track: str | int | None) -> str:
    """HDF5 path of the data group to annotate, for single-, multi-track and flat files."""
    from zea.tools.selection_tool import _select_track

    _select_track(file, track)  # validates the track choice with a helpful message
    if "tracks" not in file:
        return "data"
    resolved = file.tracks[0] if len(file.track_labels) <= 1 else file.get_track(track)
    return resolved._group.name.lstrip("/") + "/data"


def load_annotations(
    path: str,
    key: str = DEFAULT_KEY,
    track: str | int | None = None,
    label_names: Sequence[str] = (),
    output: str | None = None,
) -> Annotations:
    """Read a map of a zea file to annotate, with any annotations it already holds.

    Args:
        path (str): The zea file to annotate. Also accepts an ``hf://`` URI, which needs
            ``output`` as remote files cannot be written to.
        key (str, optional): Data key of the map to annotate. Defaults to
            :data:`DEFAULT_KEY`.
        track (str | int, optional): Label or index of the track, for multi-track files.
        label_names (Sequence[str], optional): Labels to annotate. Labels already in the
            file come first; these are added after them. Defaults to the file's labels,
            or :data:`DEFAULT_LABEL` when it has none.
        output (str, optional): Write the annotations to this file instead of ``path``.
            Created on the first save, with a copy of the annotated map; when it exists
            already, it is opened to carry on annotating and ``path`` is not read.

    Returns:
        Annotations: The images, existing annotations, and where to save them.

    Raises:
        ValueError: If ``path`` is remote and no ``output`` is given, if the map is not a
            2D sequence, or if the file's segmentation cannot be edited (other grid, or
            overlapping labels).
    """
    from zea.data.file import File
    from zea.tools.selection_tool import _map_name, normalize_title

    path = str(path)
    output = str(output) if output is not None else None
    if output is None and path.startswith(HF_PREFIX):
        raise ValueError(
            f"{path} is on the Hugging Face Hub and cannot be written to. Pass an output "
            "file (--output) to save the annotations to."
        )
    source = path
    if output is not None and os.path.exists(output):
        log.info(f"Carrying on with the annotations in {log.yellow(output)}.")
        path, track = output, None
    target = output if output is not None else path
    map_name = _map_name(key)

    with File(path) as file:
        data_group = _data_group_path(file, track)
        data = file[data_group]
        if map_name not in data:
            raise ValueError(
                f"{path} has no '{key}' map; its data group holds {sorted(data.keys())}."
            )
        images = data[map_name]["values"][()]
        coordinates = data[map_name]["coordinates"][()] if "coordinates" in data[map_name] else None
        if images.ndim != 3:
            raise ValueError(
                f"Expected 2D images of shape (n_frames, z, x) in {path}, got shape "
                f"{images.shape}. Volumetric data is not supported."
            )

        names: list[str] = []
        masks = None
        key_frames = None
        if map_name != SEGMENTATION_NAME and SEGMENTATION_NAME in data:
            segmentation = data[SEGMENTATION_NAME]
            masks = segmentation["values"][()]
            names = [
                n.decode() if isinstance(n, bytes) else str(n) for n in segmentation["labels"][()]
            ]
            if masks.shape[:-1] != images.shape:
                raise ValueError(
                    f"The segmentation in {path} has shape {masks.shape}, which does not "
                    f"line up with the '{key}' frames {images.shape}. It was probably drawn "
                    "on another map; annotate that one instead."
                )
            custom_path = f"{_custom_group(data_group)}/{KEY_FRAMES_NAME}"
            if custom_path in file:
                key_frames = file[custom_path][()].astype(bool)
                if key_frames.shape != (len(images), len(names)):
                    log.warning(
                        f"Ignoring {custom_path} of shape {key_frames.shape}, which does not "
                        f"match the segmentation {(len(images), len(names))}."
                    )
                    key_frames = None

    if masks is not None:
        labels = masks_to_labels(masks)
        if key_frames is None:
            # Without a record, treat every frame holding a label as drawn by hand, so
            # interpolating never overwrites annotations made elsewhere.
            key_frames = masks.any(axis=(1, 2))
    else:
        labels = np.zeros(images.shape, dtype=np.uint8)
        key_frames = np.zeros((len(images), 0), dtype=bool)

    annotations = Annotations(
        images=images,
        labels=labels,
        label_names=names,
        key_frames=key_frames,
        path=target,
        data_group=data_group,
        map_name=map_name,
        coordinates=coordinates,
        source=source,
        track=track,
        mtime_ns=_mtime_ns(target),
    )
    for name in label_names:
        annotations.add_label(normalize_title(name))
    if not annotations.label_names:
        annotations.add_label(DEFAULT_LABEL)
    return annotations


def _write_dataset(group: h5py.Group, name: str, value, meta: dict, **kwargs) -> None:
    """(Re)create a small dataset with the unit and description zea files carry."""
    if name in group:
        del group[name]
    if isinstance(value, np.ndarray) and value.dtype.kind == "U":
        value = np.asarray(value, dtype=object)
        kwargs["dtype"] = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=value, **kwargs)
    group[name].attrs["unit"] = meta.get("unit", "–")
    group[name].attrs["description"] = meta.get("description", "")


def _write_values(group: h5py.Group, masks: np.ndarray, meta: dict) -> None:
    """Write the masks, in place when the existing dataset allows it."""
    from zea.data.spec import DEFAULT_COMPRESSION

    if "values" in group:
        dataset = group["values"]
        fits = dataset.shape[:-1] == masks.shape[:-1] and dataset.dtype == np.bool_
        if fits and (dataset.shape == masks.shape or dataset.maxshape[-1] is None):
            if dataset.shape != masks.shape:
                dataset.resize(masks.shape)
            dataset[...] = masks
            return
        del group["values"]
    group.create_dataset(
        "values",
        data=masks,
        chunks=(1, *masks.shape[1:]),
        maxshape=(*masks.shape[:-1], None),
        **dict(DEFAULT_COMPRESSION),
    )
    group["values"].attrs["unit"] = meta.get("unit", "–")
    group["values"].attrs["description"] = meta.get("description", "")


def _create_output(annotations: Annotations) -> None:
    """Create the output file with a copy of the annotated map and the source metadata."""
    from zea.data.file import File
    from zea.tools.selection_tool import _load_zea_file

    values, source = _load_zea_file(
        annotations.source, annotations.track, f"data/{annotations.map_name}"
    )
    track_note = f" (track {source.track_label!r})" if source.track_label is not None else ""
    File.create(
        path=annotations.path,
        data={annotations.map_name: {"values": values, **source.map_fields}},
        description=(
            f"Annotations of {PurePosixPath(annotations.source).name}{track_note}, "
            "made with zea tools annotate."
        ),
        ignore_warnings=True,
        **source.file_fields,
    )
    with File(annotations.path) as file:
        annotations.data_group = _data_group_path(file, None)


def save_annotations(annotations: Annotations, force: bool = False) -> str:
    """Write the annotations into their zea file, next to the annotated map.

    Only the ``segmentation`` map and the key frames are written; the rest of the file
    is left as it was. Labels without a single annotated pixel or key frame are still
    stored, so they come back when annotating again.

    Args:
        annotations (Annotations): The annotations, as returned by
            :func:`load_annotations` and edited since.
        force (bool, optional): Write even if the file changed since it was read.
            Defaults to False.

    Returns:
        str: The path written to.

    Raises:
        RuntimeError: If the file changed since it was read and ``force`` is False.
    """
    from zea.data.spec import Segmentation

    path = annotations.path
    if not os.path.exists(path):
        _create_output(annotations)
    elif not force and _mtime_ns(path) != annotations.mtime_ns:
        raise RuntimeError(
            f"{path} changed on disk since it was read, so saving would overwrite those "
            "changes. Reopen the file to see them, or save with force=True to overwrite."
        )

    n_labels = len(annotations.label_names)
    masks = labels_to_masks(annotations.labels, n_labels)
    label_names = np.array(annotations.label_names, dtype=np.str_)
    # Validate against the spec before touching the file.
    Segmentation(values=masks, labels=label_names, coordinates=annotations.coordinates)
    meta = Segmentation.FIELD_METADATA

    with h5py.File(path, "r+") as file:
        group = file[annotations.data_group].require_group(SEGMENTATION_NAME)
        _write_values(group, masks, meta["values"])
        _write_dataset(group, "labels", label_names, meta["labels"])
        if annotations.coordinates is not None:
            _write_dataset(group, "coordinates", annotations.coordinates, meta["coordinates"])

        custom = file.require_group(annotations.custom_group)
        if "description" not in file["custom"].attrs:
            file["custom"].attrs["description"] = (
                "This group contains custom elements not in the zea format, added by the user."
            )
        _write_dataset(
            custom,
            KEY_FRAMES_NAME,
            annotations.key_frames.astype(bool),
            {
                "unit": "-",
                "description": (
                    f"True where a label of {annotations.data_group}/{SEGMENTATION_NAME} was "
                    "drawn by hand on a frame, False where it was interpolated. Shape "
                    "(n_frames, n_labels), in the order of its labels."
                ),
            },
        )

    annotations.mtime_ns = _mtime_ns(path)
    log.info(f"Saved {n_labels} label(s) to {log.yellow(path)}")
    return path
