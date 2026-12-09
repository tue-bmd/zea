"""Convert the EchoXFlow dataset to the zea format.

`EchoXFlow <https://github.com/Ahus-AIM/EchoXFlow>`_ is a public echocardiography
dataset from Akershus University Hospital: 666 routine-care examinations
stored in the scanner's native beamspace (polar / spherical) grid before scan
conversion. It covers 2-D and 3-D B-mode, biplane and triplane B-mode, 2-D
color and tissue Doppler, 1-D pulsed-wave Doppler, continuous-wave Doppler and
M-mode, co-registered ECG, and dense and sparse clinical annotations (2-D strain
contours/curves, 3-D LV meshes, spectral/M-mode traces, calipers and QRS
triggers).

This converter reads ``croissant.json`` and the Zarr v2 stores directly using
``numcodecs`` (no external ``echoxflow`` package required) and writes one zea
HDF5 file per self-contained recording at
``<dst>/data/<exam_id>/<recording_id>.hdf5``. Linked-only recordings (2-D LV/LA
strain analyses and linked 3-D mesh records) are merged onto their target
B-mode recording's HDF5 file.

Layout per HDF5 file:

* **Spatial streams (native beamspace under ``image_polar``)**:
  Single-stream recordings (2-D or 3-D B-mode, optionally with 1-D signals) use
  the single-track layout stored at HDF5 path ``tracks/track_0/data/image_polar``
  (accessed in ``zea.File`` via the shorthand ``f.data.image_polar``).
  Multi-stream recordings (B-mode + Color/Tissue Doppler, biplane/triplane, or
  dual-sector) use labeled tracks under ``tracks/track_<i>/data/...`` (e.g.
  ``bmode``, ``color_doppler``, ``tissue_doppler``, ``bmode_0``, ``bmode_1``,
  ``bmode_2``).
* **3-D B-mode**: Losslessly transposed and azimuth-flipped from raw
  ``(n_frames, n_el, n_az, n_r)`` to ``(n_frames, n_r, n_lateral, n_elevation)``
  with ``[x, y, z]`` spherical sector coordinates in metres.
* **Doppler**: Color Doppler velocity is stored in ``m/s`` under
  ``color_doppler`` alongside ``color_doppler_power`` on the ``color_doppler``
  track; Tissue Doppler ``uint8`` codes are decoded to physical ``m/s`` under
  ``tissue_doppler`` on the ``tissue_doppler`` track.
* **ECG and 1-D signals**: Stored under ``metadata/`` (``ecg`` as
  :class:`~zea.data.spec.Signal1D`; ``pulsed_wave_doppler``,
  ``continuous_wave_doppler``, ``motion_mode``, and ``line_cf_gate`` as
  :class:`~zea.data.spec.SignalND`), anchored at ``t = 0`` on frame 0 of the
  primary B-mode track.
* **Annotations and geometry**: Stored under ``custom/`` (``polar_geometry``,
  ``overlays``, ``spectral_annotations``, deduplicated ``lv_mesh``, ``strain``,
  ``qrs_trigger_times``, ``heart_rate_bpm``, Doppler/M-mode gate & scale
  metadata), with spatial coordinates converted to zea's ``[x, y, z]`` metres
  convention.

The exam ID is stored as ``metadata/subject/id``; one patient may have multiple
exams, so always use ``splits.csv`` (copied to ``<dst>/splits.csv`` and joined
into ``<dst>/recordings.csv``) for patient-disjoint folds.

.. admonition:: License

   CC BY-NC-SA 4.0 - https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode

   Non-commercial use only. Converted data must be shared under the same
   license, with credit to the EchoXFlow authors.

.. citation:: stenhede2026echoxflow

.. rubric:: Links

* `Original dataset on Hugging Face <https://huggingface.co/datasets/Ahus-AIM/EchoXFlow>`_
* `EchoXFlow code <https://github.com/Ahus-AIM/EchoXFlow>`_
* `Converted dataset on Hugging Face <https://huggingface.co/datasets/zeahub/echoxflow>`_

.. rubric:: Usage

Download and extract EchoXFlow as described on its
`dataset page <https://huggingface.co/datasets/Ahus-AIM/EchoXFlow>`_. Then point
the converter at the data root, which is the folder containing ``croissant.json``.

.. code-block:: console

   zea convert echoxflow /data/EchoXFlow/data ./output
   zea convert echoxflow /data/EchoXFlow/data ./output --limit 10
   zea convert echoxflow /data/EchoXFlow/data ./output --modalities 3d_brightness_mode
   zea convert echoxflow /data/EchoXFlow/data ./output --workers 32

Conversion runs purely on CPU and automatically selects Keras's NumPy backend
without claiming a GPU.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numcodecs
import numpy as np

from zea import log
from zea.beamform.pixelgrid import polar_pixel_grid
from zea.data.convert.utils import (
    check_output_dir_ownership,
    require_output_dir_ownership,
    run_conversion_tasks,
    upload_dataset_to_hf,
    write_dataset_card,
)
from zea.data.file import CustomElement, File

_ECHOXFLOW_HF_REPO_ID = "zeahub/echoxflow"

ECHOXFLOW_CITATION = (
    "E. Stenhede, J. Sulkowska, E. B. Orstad, H. Schirmer, and A. Ranjbar, "
    '"EchoXFlow: A Beamspace Echocardiography Dataset for Cardiac Motion, Flow, and Function", '
    "NeurIPS Datasets and Benchmarks Track, 2026. https://arxiv.org/abs/2605.05447"
)

ECHOXFLOW_LICENSE = "CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode)"

_SPATIAL_BMODE_ARRAY_PATHS = frozenset(
    {
        "data/2d_brightness_mode",
        "data/2d_brightness_mode_0",
        "data/3d_brightness_mode",
        "data/sector_1_b_mode_1",
    }
)

_PRIMARY_BMODE_CONTENT_TYPES = (
    "2d_brightness_mode",
    "2d_biplane_brightness_mode",
    "2d_triplane_brightness_mode",
    "3d_brightness_mode",
)

_TRACK_SEMANTIC_TO_METADATA_KEY = {
    "pw_doppler": "pulsed_wave_doppler",
    "continuous_wave": "continuous_wave_doppler",
    "mmode": "motion_mode",
}

_SNAKE_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")


def _sanitize_snake_case(name: str, prefix: str = "item_") -> str:
    """Normalize an identifier so it satisfies zea's ``^[a-z_][a-z0-9_]*$`` rule."""
    cleaned = _SNAKE_SANITIZE_RE.sub("_", name.lower()).strip("_")
    if not cleaned:
        return f"{prefix}unnamed"
    if cleaned[0].isdigit():
        cleaned = f"{prefix}{cleaned}"
    return cleaned


# ---------------------------------------------------------------------------
# Pure Zarr v2 reader (using numcodecs, no third-party zarr/echoxflow needed)
# ---------------------------------------------------------------------------


def read_zarr_attrs(group_or_array_dir: Path) -> dict[str, Any]:
    """Read ``.zattrs`` JSON metadata from a Zarr v2 group or array directory.

    Args:
        group_or_array_dir: Path to the Zarr v2 directory.

    Returns:
        Parsed JSON dictionary, or ``{}`` if ``.zattrs`` does not exist.
    """
    attrs_path = group_or_array_dir / ".zattrs"
    if not attrs_path.exists():
        return {}
    return json.loads(attrs_path.read_text())


def read_zarr_array(array_dir: Path) -> np.ndarray:
    """Read a Zarr v2 array directory directly using ``numcodecs``.

    Args:
        array_dir: Path to the Zarr v2 array directory containing ``.zarray``.

    Returns:
        NumPy array decoded from the Zarr chunks.

    Raises:
        FileNotFoundError: If ``.zarray`` metadata is missing.
    """
    zarray_path = array_dir / ".zarray"
    if not zarray_path.exists():
        raise FileNotFoundError(f"Missing .zarray metadata at {zarray_path}")

    meta = json.loads(zarray_path.read_text())
    shape = tuple(int(s) for s in meta["shape"])
    chunks = tuple(int(c) for c in meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    order = meta.get("order", "C")
    sep = meta.get("dimension_separator") or "."
    fill_value = meta.get("fill_value")

    if fill_value is None:
        fill_scalar: Any = "" if dtype.kind in ("U", "S") else 0
    else:
        fill_scalar = fill_value

    if len(shape) == 0:
        chunk_file = array_dir / "0"
        if not chunk_file.exists():
            return np.array(fill_scalar, dtype=dtype)
        raw = chunk_file.read_bytes()
        raw = _decode_zarr_chunk(raw, meta)
        return np.frombuffer(raw, dtype=dtype, count=1).reshape(()).copy()

    out = np.full(shape, fill_scalar, dtype=dtype, order=order)
    if out.size == 0:
        return out

    compressor = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
    filters = [numcodecs.get_codec(f) for f in (meta.get("filters") or [])]

    grid = [math.ceil(s / c) for s, c in zip(shape, chunks)]
    for idx in np.ndindex(*grid):
        chunk_file = array_dir / sep.join(map(str, idx))
        if not chunk_file.exists():
            continue
        raw = chunk_file.read_bytes()
        if compressor is not None:
            raw = compressor.decode(raw)
        for flt in reversed(filters):
            raw = flt.decode(raw)
        chunk_arr = np.frombuffer(raw, dtype=dtype).reshape(chunks, order=order)
        dst_slice = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, chunks, shape))
        src_slice = tuple(slice(0, sl.stop - sl.start) for sl in dst_slice)
        out[dst_slice] = chunk_arr[src_slice]

    return out


def _decode_zarr_chunk(raw: bytes, meta: dict[str, Any]) -> bytes:
    """Apply Zarr v2 compressor and filters in spec decode order."""
    if meta.get("compressor"):
        raw = numcodecs.get_codec(meta["compressor"]).decode(raw)
    filters = [numcodecs.get_codec(f) for f in (meta.get("filters") or [])]
    for flt in reversed(filters):
        raw = flt.decode(raw)
    return raw


# ---------------------------------------------------------------------------
# Croissant catalog & splits.csv loading
# ---------------------------------------------------------------------------


def _strip_prefix(row: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Strip ``'<recordSet>/'`` prefix from Croissant inline row keys."""
    return {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in row.items()}


def load_croissant_catalog(croissant_path: Path) -> dict[str, Any]:
    """Parse EchoXFlow's ``croissant.json`` into recording, SHA-256, and link indices.

    Args:
        croissant_path: Path to ``croissant.json``.

    Returns:
        Dictionary with keys ``recordings``, ``recordings_by_id``,
        ``array_sha256``, and ``links_by_target``.
    """
    raw = json.loads(croissant_path.read_text())
    record_sets = {rs.get("name"): rs.get("data", []) for rs in raw.get("recordSet", [])}

    recordings = [_strip_prefix(r, "recordings/") for r in record_sets.get("recordings", [])]
    recordings_by_id = {r["recording_id"]: r for r in recordings}

    array_sha256: dict[tuple[str, str], str] = {}
    for row in record_sets.get("arrays", []):
        norm = _strip_prefix(row, "arrays/")
        rec_id = norm.get("recording_id")
        arr_path = norm.get("array_path")
        sha = norm.get("data_sha256")
        if rec_id and arr_path and sha:
            array_sha256[(rec_id, arr_path)] = sha

    links_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in record_sets.get("recording_links", []):
        norm = _strip_prefix(row, "recording_links/")
        target_id = norm.get("linked_recording_id")
        if target_id:
            links_by_target[target_id].append(norm)

    return {
        "recordings": recordings,
        "recordings_by_id": recordings_by_id,
        "array_sha256": array_sha256,
        "links_by_target": dict(links_by_target),
    }


def _parse_splits_csv(csv_path: Path) -> dict[str, int]:
    """Parse ``splits.csv`` into ``{exam_id: five_fold_split}``."""
    splits: dict[str, int] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            exam_id = row.get("exam_id")
            fold = row.get("five_fold_split")
            if exam_id and fold is not None and fold != "":
                splits[exam_id] = int(fold)
    return splits


def load_splits(src_root: Path, croissant_path: Path) -> tuple[dict[str, int], Path | None]:
    """Locate and parse ``splits.csv`` into ``{exam_id: five_fold_split}``.

    Args:
        src_root: EchoXFlow data root directory.
        croissant_path: Path to ``croissant.json``.

    Returns:
        Tuple of ``(splits_dict, splits_csv_path)``. If no ``splits.csv`` is
        found, returns ``({}, None)``.
    """
    candidates = [
        src_root / "splits.csv",
        src_root.parent / "splits.csv",
        croissant_path.parent / "splits.csv",
        croissant_path.parent.parent / "splits.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return _parse_splits_csv(candidate), candidate
    return {}, None


def _is_self_contained_recording(rec: dict[str, Any]) -> bool:
    """Return True if the recording holds its own 2-D or 3-D spatial B-mode frames."""
    array_paths = set(rec.get("array_paths") or [])
    return bool(array_paths & _SPATIAL_BMODE_ARRAY_PATHS)


def _primary_bmode_stats(rec: dict[str, Any]) -> tuple[int, float]:
    """Return ``(frame_count, fps)`` for a recording's primary B-mode modality."""
    fc_map = rec.get("frame_counts_by_content_type") or {}
    dt_map = rec.get("median_delta_time_by_content_type") or {}
    for ct in _PRIMARY_BMODE_CONTENT_TYPES:
        if ct in fc_map:
            n_frames = int(fc_map[ct] or 0)
            dt = dt_map.get(ct)
            fps = (1.0 / float(dt)) if dt and float(dt) > 0 else 0.0
            return n_frames, fps
    max_fc = max((int(v) for v in fc_map.values() if v is not None), default=0)
    return max_fc, 0.0


# ---------------------------------------------------------------------------
# Coordinate & timestamp helpers
# ---------------------------------------------------------------------------


def sector_coordinates_2d(geometry: dict | None, height: int, width: int) -> np.ndarray | None:
    """Build a zea ``(H, W, 3)`` Cartesian grid from 2-D EchoXFlow sector geometry.

    Args:
        geometry: EchoXFlow 2-D sector geometry dictionary, or ``None``.
        height: Number of radial depth pixels.
        width: Number of polar angle pixels.

    Returns:
        Array of shape ``(height, width, 3)`` and dtype ``float32`` with
        ``[x, y=0, z]`` coordinates in metres, or ``None`` if *geometry* is empty.
    """
    if not geometry:
        return None
    depth_start = float(geometry["depth_start_m"])
    depth_end = float(geometry["depth_end_m"])
    tilt = float(geometry.get("tilt_rad", 0.0))
    width_rad = float(geometry["width_rad"])
    angle_start = tilt - 0.5 * width_rad
    angle_end = tilt + 0.5 * width_rad
    grid = polar_pixel_grid(
        lateral_angle_limits=(angle_start, angle_end),
        zlims=(depth_start, depth_end),
        num_radial_pixels=height,
        num_polar_pixels=width,
    )
    return np.asarray(grid, dtype=np.float32)


def sector_coordinates_3d(
    geometry: dict | None, n_r: int, n_lat: int, n_el: int
) -> np.ndarray | None:
    """Build a zea ``(n_r, n_lat, n_el, 3)`` Cartesian grid from ``spherical_sector_3d``.

    EchoXFlow stores 3-D spherical coordinates with radius ``r``, lateral angle
    (azimuth) ``theta`` spanning ``[-Width/2, Width/2]``, and elevation angle
    ``phi`` spanning ``[-ElevationWidth/2, ElevationWidth/2]`` defined such that
    ``theta = atan2(x, sqrt(y^2 + z^2))`` and ``phi = atan2(y, z)``, whose
    exact inverse is:

    * ``x = r * sin(theta)``
    * ``y = r * cos(theta) * sin(phi)``
    * ``z = r * cos(theta) * cos(phi)``

    Args:
        geometry: EchoXFlow 3-D sector geometry dictionary, or ``None``.
        n_r: Number of radial depth samples.
        n_lat: Number of lateral angle samples.
        n_el: Number of elevation angle samples.

    Returns:
        Array of shape ``(n_r, n_lat, n_el, 3)`` and dtype ``float32`` in
        metres, or ``None`` if *geometry* is empty.
    """
    if not geometry:
        return None
    r_start = float(geometry["DepthStart"])
    r_end = float(geometry["DepthEnd"])
    w_lat = float(geometry["Width"])
    w_el = float(geometry["ElevationWidth"])

    r = np.linspace(r_start, r_end, n_r, dtype=np.float64)[:, None, None]
    lat = np.linspace(-0.5 * w_lat, 0.5 * w_lat, n_lat, dtype=np.float64)[None, :, None]
    el = np.linspace(-0.5 * w_el, 0.5 * w_el, n_el, dtype=np.float64)[None, None, :]

    cos_lat = np.cos(lat)
    coords = np.empty((n_r, n_lat, n_el, 3), dtype=np.float32)
    coords[..., 0] = r * np.sin(lat)
    coords[..., 1] = r * cos_lat * np.sin(el)
    coords[..., 2] = r * cos_lat * np.cos(el)
    return coords


def _points_2d_to_zea_xyz(points: np.ndarray) -> np.ndarray:
    """Map EchoXFlow 2-D ``[x, depth]`` points to zea ``[x, 0.0, z]`` in metres."""
    pts = np.asarray(points, dtype=np.float32)
    out = np.zeros((*pts.shape[:-1], 3), dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 2] = pts[..., 1]
    return out


def _points_3d_to_zea_xyz(points: np.ndarray) -> np.ndarray:
    """Map EchoXFlow 3-D ``[x, depth, elevation]`` points to zea ``[x, y_elev, z_depth]``."""
    pts = np.asarray(points, dtype=np.float32)
    return np.ascontiguousarray(pts[..., [0, 2, 1]])


def _strictly_increasing_rel_timestamps(ts: np.ndarray) -> np.ndarray:
    """Compute float32 timestamps starting at 0.0 that are strictly increasing."""
    ts64 = np.asarray(ts, dtype=np.float64).reshape(-1)
    if ts64.size == 0:
        return np.empty((0,), dtype=np.float32)
    rel = (ts64 - ts64[0]).astype(np.float32)
    rel[0] = np.float32(0.0)
    for i in range(1, rel.size):
        if rel[i] <= rel[i - 1]:
            rel[i] = np.nextafter(rel[i - 1], np.float32(np.inf))
    return rel


def _relative_map_timing(ts: np.ndarray | None, t_origin: float) -> dict[str, Any]:
    """Build ``timestamps`` and ``start_time_offset`` fields for a zea ``Map``."""
    if ts is None or len(ts) == 0:
        return {}
    ts64 = np.asarray(ts, dtype=np.float64).reshape(-1)
    return {
        "timestamps": _strictly_increasing_rel_timestamps(ts64),
        "start_time_offset": np.float32(ts64[0] - t_origin),
    }


def _build_signal_dict(
    samples: np.ndarray,
    ts: np.ndarray | None,
    t_origin: float,
    relative_shift: float | None = None,
) -> dict[str, Any] | None:
    """Build a zea ``Signal1D`` / ``SignalND`` dict anchored to ``t_origin``.

    When *relative_shift* is provided, ``ts`` is already relative to a local
    reference origin whose offset from ``t_origin`` is *relative_shift*
    (used for 3-D recordings with ``basis == "relative_to_volume_origin"``).
    """
    if ts is None or len(ts) == 0 or samples.shape[0] == 0:
        return None
    ts64 = np.asarray(ts, dtype=np.float64).reshape(-1)
    if ts64.shape[0] != samples.shape[0]:
        return None

    offset = (
        float(ts64[0] + relative_shift) if relative_shift is not None else float(ts64[0] - t_origin)
    )
    signal: dict[str, Any] = {
        "samples": samples,
        "start_time_offset": np.float32(offset),
    }

    if ts64.size >= 2:
        diffs = np.diff(ts64)
        median_dt = float(np.median(diffs))
        if (
            median_dt > 0
            and np.all(diffs > 0)
            and np.max(np.abs(diffs - median_dt)) <= 1e-3 * median_dt
        ):
            signal["sampling_frequency"] = np.float32(1.0 / median_dt)
            return signal

    signal["timestamps"] = _strictly_increasing_rel_timestamps(ts64)
    return signal


# ---------------------------------------------------------------------------
# CustomElement builders for geometry, 1-D metadata, overlays, meshes, strain
# ---------------------------------------------------------------------------


def _polar_geometry_custom(
    geometry: dict | None,
    group_name: str,
    is_3d: bool,
) -> list[CustomElement]:
    """Create ``CustomElement`` entries describing a track's polar/spherical sector."""
    if not geometry:
        return []
    elements: list[CustomElement] = []
    if is_3d:
        rlims = np.array([geometry["DepthStart"], geometry["DepthEnd"]], dtype=np.float32)
        w_lat = float(geometry["Width"])
        w_el = float(geometry["ElevationWidth"])
        lat_lims = np.array([-0.5 * w_lat, 0.5 * w_lat], dtype=np.float32)
        el_lims = np.array([-0.5 * w_el, 0.5 * w_el], dtype=np.float32)
        elements.extend(
            [
                CustomElement("rlims", rlims, "Radial limits from the apex.", "m", group_name),
                CustomElement(
                    "lateral_angle_limits",
                    lat_lims,
                    "Lateral angle limits (azimuth) around +z.",
                    "rad",
                    group_name,
                ),
                CustomElement(
                    "elevation_angle_limits",
                    el_lims,
                    "Elevation angle limits around the x-z plane.",
                    "rad",
                    group_name,
                ),
                CustomElement(
                    "coordinate_system",
                    str(geometry.get("coordinate_system", "spherical_sector_3d")),
                    "Native 3-D beamspace coordinate system.",
                    "-",
                    group_name,
                ),
            ]
        )
    else:
        rlims = np.array([geometry["depth_start_m"], geometry["depth_end_m"]], dtype=np.float32)
        tilt = float(geometry.get("tilt_rad", 0.0))
        width_rad = float(geometry["width_rad"])
        lat_lims = np.array([tilt - 0.5 * width_rad, tilt + 0.5 * width_rad], dtype=np.float32)
        elements.extend(
            [
                CustomElement(
                    "rlims", rlims, "Radial depth limits from the apex.", "m", group_name
                ),
                CustomElement(
                    "lateral_angle_limits",
                    lat_lims,
                    "Lateral polar angle limits atan(x / z).",
                    "rad",
                    group_name,
                ),
                CustomElement(
                    "tilt_rad",
                    np.float32(tilt),
                    "Sector steering tilt angle.",
                    "rad",
                    group_name,
                ),
                CustomElement(
                    "width_rad",
                    np.float32(width_rad),
                    "Sector angular width.",
                    "rad",
                    group_name,
                ),
                CustomElement(
                    "coordinate_system",
                    "polar_sector_2d",
                    "Native 2-D beamspace polar grid.",
                    "-",
                    group_name,
                ),
            ]
        )
        if geometry.get("origo") is not None:
            elements.append(
                CustomElement(
                    "origo",
                    np.asarray(geometry["origo"], dtype=np.float32),
                    "Raw scanner sector origin metadata.",
                    "-",
                    group_name,
                )
            )
    return elements


def _collect_overlay_elements(manifest: dict[str, Any]) -> list[CustomElement]:
    """Extract deduplicated 2-D physical overlays into ``custom/overlays``."""
    raw_items: list[tuple[str, dict[str, Any]]] = []
    sources = [manifest.get("overlays") or {}]
    for sec in manifest.get("sectors") or []:
        if sec.get("overlays"):
            sources.append(sec["overlays"])

    kind_map = {
        "physical_polygons": "polygon",
        "physical_lines": "line",
        "physical_points": "points",
    }
    seen: set[tuple[str, str, bytes]] = set()
    for src in sources:
        for src_key, short_kind in kind_map.items():
            for entry in src.get(src_key) or []:
                pts = entry.get("points")
                if not pts:
                    continue
                pts_arr = np.asarray(pts, dtype=np.float32)
                if pts_arr.ndim != 2 or pts_arr.shape[1] != 2:
                    continue
                label = str(entry.get("label") or "")
                sig = (short_kind, label, pts_arr.tobytes())
                if sig in seen:
                    continue
                seen.add(sig)
                raw_items.append((short_kind, {"label": label, "points": pts_arr}))

    elements: list[CustomElement] = []
    counters: dict[str, int] = defaultdict(int)
    for short_kind, item in raw_items:
        idx = counters[short_kind]
        counters[short_kind] += 1
        grp = f"overlays/{short_kind}_{idx}"
        elements.append(
            CustomElement(
                name="points",
                data=_points_2d_to_zea_xyz(item["points"]),
                description=f"2-D overlay {short_kind} vertices in [x, y=0, z] metres.",
                unit="m",
                group_name=grp,
            )
        )
        elements.append(
            CustomElement(
                name="label",
                data=item["label"],
                description="Overlay label.",
                unit="-",
                group_name=grp,
            )
        )
    return elements


def _collect_spectral_annotation_elements(
    manifest: dict[str, Any],
    t_origin: float,
) -> list[CustomElement]:
    """Extract 1-D Doppler / M-mode spectral and depth-time annotations."""
    elements: list[CustomElement] = []
    idx = 0
    for track in manifest.get("tracks") or []:
        sem_id = str(track.get("semantic_id") or "")
        target_name = _TRACK_SEMANTIC_TO_METADATA_KEY.get(sem_id, _sanitize_snake_case(sem_id))
        for ann in track.get("spectral_annotations") or []:
            pts = ann.get("points") or []
            if not pts:
                continue
            coord_sys = str(ann.get("coordinate_system") or "")
            is_depth = coord_sys == "time_depth"
            arr = np.empty((len(pts), 2), dtype=np.float32)
            for j, pt in enumerate(pts):
                arr[j, 0] = np.float32(float(pt["time_s"]) - t_origin)
                val = float(pt["velocity_mps"])
                # EchoXFlow stores M-mode time_depth points in cm inside the "velocity_mps" key.
                arr[j, 1] = np.float32(val * 0.01 if is_depth else val)

            grp = f"spectral_annotations/item_{idx}"
            idx += 1
            elements.extend(
                [
                    CustomElement(
                        "points",
                        arr,
                        "Annotation points [relative_time_s, value] (m/s or m).",
                        "s_m" if is_depth else "s_mps",
                        grp,
                    ),
                    CustomElement(
                        "label", str(ann.get("label") or ""), "Annotation label.", "-", grp
                    ),
                    CustomElement(
                        "geometry_kind",
                        str(ann.get("geometry_kind") or ""),
                        "Annotation geometry kind (points or polyline).",
                        "-",
                        grp,
                    ),
                    CustomElement(
                        "coordinate_system",
                        coord_sys,
                        "Original annotation coordinate system.",
                        "-",
                        grp,
                    ),
                    CustomElement(
                        "target_stream",
                        target_name,
                        "Target 1-D metadata stream name.",
                        "-",
                        grp,
                    ),
                ]
            )
    return elements


def _collect_lv_mesh_elements(
    rec: dict[str, Any],
    manifest: dict[str, Any],
    store_dir: Path,
    t_origin: float,
    data_root: Path,
    recordings_by_id: dict[str, dict[str, Any]],
    array_sha256: dict[tuple[str, str], str],
    links: list[dict[str, Any]],
) -> tuple[list[CustomElement], int]:
    """Collect and deduplicate 3-D LV meshes (own + linked 3-D records) into ``custom/lv_mesh``."""
    candidates: list[tuple[str, Path, dict[str, Any], str]] = []
    if "data/3d_left_ventricle_mesh/point_values" in (rec.get("array_paths") or []):
        label = "LV_Volume_Endo"
        for ann in manifest.get("annotations") or []:
            if ann.get("kind") == "aps_mesh_sequence" and ann.get("label"):
                label = str(ann["label"])
                break
        candidates.append((rec["recording_id"], store_dir, manifest, label))

    for link in links:
        if link.get("panel_role_id") != "3d_brightness_mode":
            continue
        src_id = link["source_recording_id"]
        src_rec = recordings_by_id.get(src_id)
        if not src_rec or "data/3d_left_ventricle_mesh/point_values" not in (
            src_rec.get("array_paths") or []
        ):
            continue
        src_dir = data_root / src_rec["zarr_path"]
        src_manifest = read_zarr_attrs(src_dir).get("recording_manifest", {})
        label = "LV_Volume_Endo"
        for ann in src_manifest.get("annotations") or []:
            if ann.get("kind") == "aps_mesh_sequence" and ann.get("label"):
                label = str(ann["label"])
                break
        candidates.append((src_id, src_dir, src_manifest, label))

    seen_hashes: set[str] = set()
    elements: list[CustomElement] = []
    mesh_count = 0

    for src_id, mesh_store_dir, src_manifest, label in candidates:
        mesh_dir = mesh_store_dir / "data" / "3d_left_ventricle_mesh"
        if not (mesh_dir / "point_values").exists():
            continue

        sha = array_sha256.get((src_id, "data/3d_left_ventricle_mesh/point_values"))
        pts_raw = read_zarr_array(mesh_dir / "point_values")
        if sha is None:
            sha = hashlib.sha256(pts_raw.tobytes()).hexdigest()
        if sha in seen_hashes:
            continue
        seen_hashes.add(sha)

        grp = f"lv_mesh/mesh_{mesh_count}"
        mesh_count += 1
        elements.append(
            CustomElement(
                "point_values",
                _points_3d_to_zea_xyz(pts_raw),
                "3-D LV mesh vertex coordinates [x, y, z] in metres.",
                "m",
                grp,
            )
        )
        for arr_name, unit, desc in (
            ("face_values", "-", "Triangle vertex index triplets."),
            ("point_frame_offsets", "-", "CSR frame offsets into point_values."),
            ("face_frame_offsets", "-", "CSR frame offsets into face_values."),
            ("point_component_offsets", "-", "CSR component offsets into point_values."),
            ("face_component_offsets", "-", "CSR component offsets into face_values."),
            ("component_names", "-", "Names of mesh components."),
        ):
            arr_dir = mesh_dir / arr_name
            if arr_dir.exists():
                arr = read_zarr_array(arr_dir)
                if arr.dtype.kind == "U":
                    arr = arr.astype(str)
                elements.append(CustomElement(arr_name, arr, desc, unit, grp))

        ts_dir = mesh_store_dir / "timestamps" / "3d_left_ventricle_mesh"
        if ts_dir.exists():
            ts = read_zarr_array(ts_dir).astype(np.float64)
            time_ref = (src_manifest.get("metadata") or {}).get("time_reference") or {}
            if time_ref.get("basis") == "relative_to_volume_origin":
                shift = float(time_ref.get("origin_s", t_origin)) - t_origin
                rel_ts = (ts + shift).astype(np.float32)
            else:
                rel_ts = (ts - t_origin).astype(np.float32)
            elements.append(
                CustomElement(
                    "timestamps",
                    rel_ts,
                    "Mesh frame timestamps relative to primary B-mode frame 0.",
                    "s",
                    grp,
                )
            )

        elements.extend(
            [
                CustomElement(
                    "source_recording_id", src_id, "Originating EchoXFlow recording ID.", "-", grp
                ),
                CustomElement("label", label, "Mesh annotation label.", "-", grp),
            ]
        )

    return elements, mesh_count


def _collect_strain_elements(
    rec: dict[str, Any],
    manifest: dict[str, Any],
    store_dir: Path,
    t_origin: float,
    data_root: Path,
    recordings_by_id: dict[str, dict[str, Any]],
    links: list[dict[str, Any]],
) -> tuple[list[CustomElement], int]:
    """Collect self-contained RV strain and linked LV/LA strain analyses into ``custom/strain``."""
    analyses: list[tuple[str, str, Path, dict[str, Any]]] = []

    seen_analyses: set[tuple[str, str]] = set()
    if "data/rv_contour" in (rec.get("array_paths") or []):
        analyses.append((rec["recording_id"], "rv", store_dir, manifest))
        seen_analyses.add((rec["recording_id"], "rv"))

    for link in links:
        panel_role = str(link.get("panel_role_id") or "")
        if panel_role == "3d_brightness_mode":
            continue
        src_id = link["source_recording_id"]
        if (src_id, panel_role) in seen_analyses:
            continue
        seen_analyses.add((src_id, panel_role))
        src_rec = recordings_by_id.get(src_id)
        if not src_rec:
            continue
        src_dir = data_root / src_rec["zarr_path"]
        src_manifest = read_zarr_attrs(src_dir).get("recording_manifest", {})
        analyses.append((src_id, panel_role, src_dir, src_manifest))

    elements: list[CustomElement] = []
    count = 0
    for src_id, panel_role, src_dir, src_manifest in analyses:
        prefix = _sanitize_snake_case(panel_role, prefix="p_")
        contour_dir = src_dir / "data" / f"{panel_role}_contour"
        if not contour_dir.exists():
            continue

        grp = f"strain/analysis_{count}"
        count += 1

        contour = read_zarr_array(contour_dir)
        elements.append(
            CustomElement(
                "contour",
                _points_2d_to_zea_xyz(contour),
                "Tracked 2-D contour points [x, y=0, z] in metres.",
                "m",
                grp,
            )
        )
        elements.append(
            CustomElement(
                "source_recording_id",
                src_id,
                "Originating EchoXFlow strain recording ID.",
                "-",
                grp,
            )
        )
        elements.append(
            CustomElement(
                "panel_role", panel_role, "Panel/view role ID (e.g. 4ch, 2ch, 3ch, rv).", "-", grp
            )
        )
        if src_manifest.get("annotation_type"):
            elements.append(
                CustomElement(
                    "annotation_type",
                    str(src_manifest["annotation_type"]),
                    "EchoXFlow strain annotation type.",
                    "-",
                    grp,
                )
            )
        out_fps = (src_manifest.get("output_timeline") or {}).get("output_fps")
        if out_fps is not None:
            elements.append(
                CustomElement(
                    "output_fps",
                    np.float32(out_fps),
                    "Strain analysis output frame rate.",
                    "Hz",
                    grp,
                )
            )

        contour_ts_dir = src_dir / "timestamps" / f"{panel_role}_contour"
        if contour_ts_dir.exists():
            ts = read_zarr_array(contour_ts_dir).astype(np.float64)
            elements.append(
                CustomElement(
                    "contour_timestamps",
                    (ts - t_origin).astype(np.float32),
                    "Contour timestamps relative to primary B-mode frame 0.",
                    "s",
                    grp,
                )
            )

        curve_dir = src_dir / "data" / f"{panel_role}_curve"
        if curve_dir.exists():
            elements.append(
                CustomElement(
                    "curve",
                    read_zarr_array(curve_dir).astype(np.float32),
                    "Extracted longitudinal strain / volume curve.",
                    "-",
                    grp,
                )
            )
        curve_ts_dir = src_dir / "timestamps" / f"{panel_role}_curve"
        if curve_ts_dir.exists():
            ts = read_zarr_array(curve_ts_dir).astype(np.float64)
            elements.append(
                CustomElement(
                    "curve_timestamps",
                    (ts - t_origin).astype(np.float32),
                    "Curve timestamps relative to primary B-mode frame 0.",
                    "s",
                    grp,
                )
            )

        qrs_ts_dir = src_dir / "timestamps" / f"{panel_role}_ecg_qrs"
        if qrs_ts_dir.exists():
            ts = read_zarr_array(qrs_ts_dir).astype(np.float64)
            elements.append(
                CustomElement(
                    "ecg_qrs_times",
                    (ts - t_origin).astype(np.float32),
                    f"QRS trigger times for panel {prefix} relative to primary B-mode frame 0.",
                    "s",
                    grp,
                )
            )

    return elements, count


# ---------------------------------------------------------------------------
# Single-recording conversion
# ---------------------------------------------------------------------------


def _load_sector_entries(manifest: dict[str, Any], store_dir: Path) -> list[dict[str, Any]]:
    """Return sector definitions from the manifest, synthesizing a fallback if absent."""
    sectors = list(manifest.get("sectors") or [])
    if sectors:
        return sectors
    if (store_dir / "data" / "2d_brightness_mode").exists():
        geom = (manifest.get("metadata") or {}).get("bmode_geometry")
        entry: dict[str, Any] = {
            "semantic_id": "bmode",
            "frames": {"zarr_path": "data/2d_brightness_mode"},
            "geometry": geom,
        }
        if (store_dir / "timestamps" / "2d_brightness_mode").exists():
            entry["timestamps"] = {"zarr_path": "timestamps/2d_brightness_mode"}
        return [entry]
    if (store_dir / "data" / "3d_brightness_mode").exists():
        entry = {
            "semantic_id": "bmode",
            "frames": {"zarr_path": "data/3d_brightness_mode"},
        }
        if (store_dir / "timestamps" / "3d_brightness_mode").exists():
            entry["timestamps"] = {"zarr_path": "timestamps/3d_brightness_mode"}
        return [entry]
    return []


def convert_recording(
    rec: dict[str, Any],
    data_root: Path,
    out_path: Path,
    recordings_by_id: dict[str, dict[str, Any]],
    array_sha256: dict[tuple[str, str], str],
    links_by_target: dict[str, list[dict[str, Any]]],
    splits: dict[str, int],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert one self-contained EchoXFlow recording (plus linked annotations) to a zea HDF5."""
    exam_id = rec["exam_id"]
    rec_id = rec["recording_id"]
    store_dir = data_root / rec["zarr_path"]
    manifest = read_zarr_attrs(store_dir).get("recording_manifest", {})
    sector_entries = _load_sector_entries(manifest, store_dir)

    bmode_entries: list[dict[str, Any]] = []
    color_vel_entry: dict[str, Any] | None = None
    color_pwr_entry: dict[str, Any] | None = None
    tdi_entry: dict[str, Any] | None = None

    for sec in sector_entries:
        fpath = (sec.get("frames") or {}).get("zarr_path", "")
        if fpath == "data/2d_color_doppler_velocity":
            color_vel_entry = sec
        elif fpath == "data/2d_color_doppler_power":
            color_pwr_entry = sec
        elif fpath == "data/tissue_doppler":
            tdi_entry = sec
        elif fpath:
            bmode_entries.append(sec)

    if not bmode_entries:
        raise ValueError(f"No spatial B-mode stream found in {store_dir}")

    # Determine primary t_origin from the first B-mode stream's timestamp[0].
    primary_ts_path = (bmode_entries[0].get("timestamps") or {}).get("zarr_path")
    primary_ts = (
        read_zarr_array(store_dir / primary_ts_path).astype(np.float64) if primary_ts_path else None
    )
    t_origin = float(primary_ts[0]) if primary_ts is not None and primary_ts.size > 0 else 0.0

    rm_meta = manifest.get("metadata") or {}
    time_ref = rm_meta.get("time_reference") or {}
    is_vol_relative = time_ref.get("basis") == "relative_to_volume_origin"
    vol_rel_shift = (
        (float(time_ref.get("origin_s", t_origin)) - t_origin) if is_vol_relative else None
    )

    tracks: list[dict[str, Any]] = []
    custom: list[CustomElement] = []
    polar_geom_entries: list[tuple[str, dict | None, bool]] = []
    is_3d_recording = False

    # 1. B-mode track(s)
    for idx, sec in enumerate(bmode_entries):
        fpath = sec["frames"]["zarr_path"]
        ts_path = (sec.get("timestamps") or {}).get("zarr_path")
        ts = read_zarr_array(store_dir / ts_path).astype(np.float64) if ts_path else None
        raw_frames = read_zarr_array(store_dir / fpath)
        geom = sec.get("geometry")

        if fpath == "data/3d_brightness_mode" or raw_frames.ndim == 4:
            is_3d_recording = True
            # Raw 3-D axis order is (n_frames, n_el, n_az, n_r) with azimuth reversed vs +x.
            frames = np.ascontiguousarray(np.transpose(raw_frames, (0, 3, 2, 1))[:, :, ::-1, :])
            if frames.dtype != np.uint8:
                frames = frames.astype(np.uint8)
            coords = sector_coordinates_3d(geom, frames.shape[1], frames.shape[2], frames.shape[3])
            label = "bmode" if len(bmode_entries) == 1 else f"bmode_{idx}"
            is_3d_track = True
        else:
            if raw_frames.ndim == 2:
                raw_frames = raw_frames[np.newaxis, ...]
            frames = raw_frames if raw_frames.dtype == np.uint8 else raw_frames.astype(np.uint8)
            coords = sector_coordinates_2d(geom, frames.shape[1], frames.shape[2])
            sem_id = str(sec.get("semantic_id") or "")
            if len(bmode_entries) == 1:
                label = "bmode"
            elif sem_id:
                label = _sanitize_snake_case(sem_id, prefix="bmode_")
            else:
                label = f"bmode_{idx}"
            is_3d_track = False

        image_polar: dict[str, Any] = {"values": frames, "unit": "-"}
        if coords is not None:
            image_polar["coordinates"] = coords
        image_polar.update(_relative_map_timing(ts, t_origin))

        tracks.append({"label": label, "data": {"image_polar": image_polar}})
        polar_geom_entries.append((label, geom, is_3d_track))

    # 2. Color Doppler track (velocity in m/s + optional power map)
    if color_vel_entry is not None or color_pwr_entry is not None:
        dop_data: dict[str, Any] = {}
        vel_frames_n: int | None = None
        pwr_frames_n: int | None = None
        dop_geom = (color_vel_entry or color_pwr_entry or {}).get("geometry")

        if color_vel_entry is not None:
            vel_arr = read_zarr_array(store_dir / color_vel_entry["frames"]["zarr_path"]).astype(
                np.float32, copy=False
            )
            vel_ts_path = (color_vel_entry.get("timestamps") or {}).get("zarr_path")
            vel_ts = (
                read_zarr_array(store_dir / vel_ts_path).astype(np.float64) if vel_ts_path else None
            )
            vel_coords = sector_coordinates_2d(
                color_vel_entry.get("geometry"), vel_arr.shape[1], vel_arr.shape[2]
            )
            vel_map: dict[str, Any] = {"values": vel_arr, "unit": "m/s"}
            if vel_coords is not None:
                vel_map["coordinates"] = vel_coords
            vel_map.update(_relative_map_timing(vel_ts, t_origin))
            dop_data["color_doppler"] = vel_map
            vel_frames_n = int(vel_arr.shape[0])

        if color_pwr_entry is not None:
            pwr_arr = read_zarr_array(store_dir / color_pwr_entry["frames"]["zarr_path"]).astype(
                np.float32, copy=False
            )
            pwr_ts_path = (color_pwr_entry.get("timestamps") or {}).get("zarr_path")
            pwr_ts = (
                read_zarr_array(store_dir / pwr_ts_path).astype(np.float64) if pwr_ts_path else None
            )
            pwr_coords = sector_coordinates_2d(
                color_pwr_entry.get("geometry"), pwr_arr.shape[1], pwr_arr.shape[2]
            )
            pwr_map: dict[str, Any] = {"values": pwr_arr, "unit": "-"}
            if pwr_coords is not None:
                pwr_map["coordinates"] = pwr_coords
            pwr_map.update(_relative_map_timing(pwr_ts, t_origin))
            pwr_frames_n = int(pwr_arr.shape[0])

            if vel_frames_n is None or pwr_frames_n == vel_frames_n:
                dop_data["color_doppler_power"] = pwr_map
            else:
                tracks.append(
                    {"label": "color_doppler_power", "data": {"color_doppler_power": pwr_map}}
                )
                polar_geom_entries.append(
                    ("color_doppler_power", color_pwr_entry.get("geometry"), False)
                )

        if dop_data:
            tracks.append({"label": "color_doppler", "data": dop_data})
            polar_geom_entries.append(("color_doppler", dop_geom, False))

        v_lim = (color_vel_entry or color_pwr_entry or {}).get("velocity_limit_mps")
        if v_lim is not None:
            custom.append(
                CustomElement(
                    "velocity_limit_mps",
                    np.float32(v_lim),
                    "Color Doppler Nyquist velocity limit.",
                    "m/s",
                    "color_doppler",
                )
            )
        for cmap_key, dst_name in (
            ("2d_color_doppler_velocity_colormap", "velocity_colormap"),
            ("2d_color_doppler_power_colormap", "power_colormap"),
        ):
            cmap_dir = store_dir / "data" / cmap_key
            if cmap_dir.exists():
                custom.append(
                    CustomElement(
                        dst_name,
                        read_zarr_array(cmap_dir),
                        f"EchoXFlow {dst_name.replace('_', ' ')} RGB lookup table.",
                        "-",
                        "color_doppler",
                    )
                )

    # 3. Tissue Doppler track (decode uint8 code -> float32 m/s)
    if tdi_entry is not None:
        raw_tdi = read_zarr_array(store_dir / tdi_entry["frames"]["zarr_path"])
        scale = tdi_entry.get("velocity_scale_mps")
        if scale is None:
            scale = (tdi_entry.get("velocity_code_mapping") or {}).get("velocity_scale_mps")
        if scale is None:
            scale = tdi_entry.get("velocity_limit_mps")
        if scale is not None:
            # EchoXFlow-1 stores TDI as uint8 codes with low codes = toward the probe, but
            # the formula in EchoXFlow metadata maps code 0 to -velocity_scale_mps, which
            # inverts the sign. Decode with the opposite sign so positive = toward the probe,
            # matching Color Doppler and PW tissue Doppler (verified against the PW trace at
            # the sampling gate, r ~ -0.98 with the metadata formula, and the stored TDI
            # colormap which puts warm colours at low codes).
            tdi_vel = (
                np.float32(1.0) - (raw_tdi.astype(np.float32) / np.float32(255.0)) * np.float32(2.0)
            ) * np.float32(scale)
            tdi_map_key = "tissue_doppler"
            tdi_unit = "m/s"
        else:
            log.warning(
                f"No Tissue Doppler velocity scale for {rec_id}; "
                "storing raw uint8 codes under tissue_doppler_code."
            )
            tdi_vel = raw_tdi
            tdi_map_key = "tissue_doppler_code"
            tdi_unit = "-"

        tdi_ts_path = (tdi_entry.get("timestamps") or {}).get("zarr_path")
        tdi_ts = (
            read_zarr_array(store_dir / tdi_ts_path).astype(np.float64) if tdi_ts_path else None
        )
        tdi_geom = tdi_entry.get("geometry")
        tdi_coords = sector_coordinates_2d(tdi_geom, tdi_vel.shape[1], tdi_vel.shape[2])
        tdi_map: dict[str, Any] = {"values": tdi_vel, "unit": tdi_unit}
        if tdi_coords is not None:
            tdi_map["coordinates"] = tdi_coords
        tdi_map.update(_relative_map_timing(tdi_ts, t_origin))

        tracks.append({"label": "tissue_doppler", "data": {tdi_map_key: tdi_map}})
        polar_geom_entries.append(("tissue_doppler", tdi_geom, False))

        if scale is not None:
            custom.append(
                CustomElement(
                    "velocity_scale_mps",
                    np.float32(scale),
                    "Tissue Doppler velocity scale (Nyquist limit).",
                    "m/s",
                    "tissue_doppler",
                )
            )
        tdi_cmap_dir = store_dir / "data" / "tissue_doppler_colormap"
        if tdi_cmap_dir.exists():
            custom.append(
                CustomElement(
                    "colormap",
                    read_zarr_array(tdi_cmap_dir),
                    "Tissue Doppler RGB lookup table.",
                    "-",
                    "tissue_doppler",
                )
            )

    # Polar geometry custom elements
    is_multi_track = len(tracks) > 1
    for t_label, geom, is_3d_t in polar_geom_entries:
        grp = f"polar_geometry/{t_label}" if is_multi_track else "polar_geometry"
        custom.extend(_polar_geometry_custom(geom, grp, is_3d=is_3d_t))

    # 4. Metadata (subject, ECG, 1-D tracks)
    metadata: dict[str, Any] = {
        "subject": {"id": exam_id, "type": "human"},
        "credit": ECHOXFLOW_CITATION,
        "annotations": {"anatomy": "heart"},
    }

    ecg_info = manifest.get("ecg") or {}
    ecg_sig_path = (ecg_info.get("signal") or {}).get("zarr_path")
    ecg_ts_path = (ecg_info.get("timestamps") or {}).get("zarr_path")
    if not ecg_sig_path and (store_dir / "data" / "ecg").exists():
        ecg_sig_path = "data/ecg"
        ecg_ts_path = "timestamps/ecg"
    if (
        ecg_sig_path
        and ecg_ts_path
        and (store_dir / ecg_sig_path).exists()
        and (store_dir / ecg_ts_path).exists()
    ):
        try:
            ecg_samples = read_zarr_array(store_dir / ecg_sig_path).astype(np.float32).reshape(-1)
            ecg_ts = read_zarr_array(store_dir / ecg_ts_path).astype(np.float64)
            ecg_dict = _build_signal_dict(
                ecg_samples, ecg_ts, t_origin, relative_shift=vol_rel_shift
            )
            if ecg_dict is not None:
                metadata["ecg"] = ecg_dict
        except Exception as exc:
            log.warning(f"Skipping unreadable optional ECG for {rec_id}: {exc}")

    # 1-D signals from manifest["tracks"] (PW Doppler, CW Doppler, M-mode)
    has_1d = False
    for t_entry in manifest.get("tracks") or []:
        t_data_path = (
            (t_entry.get("data") or {}).get("zarr_path")
            if isinstance(t_entry.get("data"), dict)
            else None
        )
        t_ts_path = (
            (t_entry.get("timestamps") or {}).get("zarr_path")
            if isinstance(t_entry.get("timestamps"), dict)
            else None
        )
        if not t_data_path or not t_ts_path:
            continue
        if not ((store_dir / t_data_path).exists() and (store_dir / t_ts_path).exists()):
            continue

        sem_id = str(t_entry.get("semantic_id") or "")
        meta_key = _TRACK_SEMANTIC_TO_METADATA_KEY.get(
            sem_id, _sanitize_snake_case(sem_id, prefix="sig_")
        )
        samples = read_zarr_array(store_dir / t_data_path).astype(np.float32, copy=False)
        ts = read_zarr_array(store_dir / t_ts_path).astype(np.float64)
        sig_dict = _build_signal_dict(samples, ts, t_origin)
        if sig_dict is not None:
            metadata[meta_key] = sig_dict
            has_1d = True

        # Store 1-D track parameters in custom/<meta_key>
        for param_name, unit, desc in (
            ("nyquist_mps", "m/s", "Spectral Doppler Nyquist velocity limit."),
            ("baseline_frac", "-", "Baseline fraction on spectral display."),
            ("spectral_row_baseline_frac", "-", "Row baseline fraction."),
        ):
            if t_entry.get(param_name) is not None:
                custom.append(
                    CustomElement(param_name, np.float32(t_entry[param_name]), desc, unit, meta_key)
                )
        if t_entry.get("y_range") is not None:
            # EchoXFlow M-mode y_range is in cm -> convert to metres.
            y_range_m = np.asarray(t_entry["y_range"], dtype=np.float32) * np.float32(0.01)
            custom.append(
                CustomElement(
                    "y_range_m", y_range_m, "M-mode depth range in metres.", "m", meta_key
                )
            )
        if meta_key in ("pulsed_wave_doppler", "continuous_wave_doppler"):
            gate = manifest.get("sampling_gate_metadata") or {}
            for g_key, g_unit, g_desc in (
                ("gate_center_depth_m", "m", "Doppler sampling gate center depth."),
                ("gate_tilt_rad", "rad", "Doppler sampling gate steering angle."),
                ("gate_sample_volume_m", "m", "Doppler sampling gate length."),
            ):
                if gate.get(g_key) is not None:
                    custom.append(
                        CustomElement(g_key, np.float32(gate[g_key]), g_desc, g_unit, meta_key)
                    )

    # Optional line_cf_gate 1-D signal
    if (store_dir / "data" / "line_cf_gate").exists() and (
        store_dir / "timestamps" / "line_cf_gate"
    ).exists():
        lcf_samples = (
            read_zarr_array(store_dir / "data" / "line_cf_gate").astype(np.float32).reshape(-1)
        )
        lcf_ts = read_zarr_array(store_dir / "timestamps" / "line_cf_gate").astype(np.float64)
        lcf_dict = _build_signal_dict(lcf_samples, lcf_ts, t_origin)
        if lcf_dict is not None:
            metadata["line_cf_gate"] = lcf_dict
            has_1d = True

    # 5. Top-level recording metadata & clinical annotations in custom/
    content_types = list(rec.get("content_types") or [])
    custom.extend(
        [
            CustomElement("recording_id", rec_id, "EchoXFlow recording identifier.", "-"),
            CustomElement(
                "time_origin_s",
                np.float64(t_origin),
                "Raw scanner clock origin of primary B-mode frame 0.",
                "s",
            ),
            CustomElement(
                "content_types",
                np.array(content_types, dtype=str),
                "EchoXFlow content type labels for this recording.",
                "-",
            ),
        ]
    )
    if exam_id in splits:
        custom.append(
            CustomElement(
                "five_fold_split",
                np.int32(splits[exam_id]),
                "Patient-disjoint 5-fold split index from splits.csv.",
                "-",
            )
        )
    if rm_meta.get("heart_rate_bpm") is not None:
        custom.append(
            CustomElement(
                "heart_rate_bpm",
                np.float32(rm_meta["heart_rate_bpm"]),
                "Estimated heart rate.",
                "bpm",
            )
        )
    if rec.get("stitch_beat_count") is not None:
        custom.append(
            CustomElement(
                "stitch_beat_count",
                np.int32(rec["stitch_beat_count"]),
                "Number of stitched cardiac cycles (3-D).",
                "#",
            )
        )

    qrs_times = (
        rm_meta.get("qrs_trigger_times") if is_vol_relative else ecg_info.get("qrs_trigger_times")
    )
    if qrs_times is None:
        qrs_times = ecg_info.get("qrs_trigger_times")
    if qrs_times:
        qrs_arr = np.asarray(qrs_times, dtype=np.float64)
        qrs_shifted = (
            (qrs_arr + (vol_rel_shift or 0.0)) if is_vol_relative else (qrs_arr - t_origin)
        )
        custom.append(
            CustomElement(
                "qrs_trigger_times",
                qrs_shifted.astype(np.float32),
                "ECG QRS trigger times relative to primary B-mode frame 0.",
                "s",
            )
        )

    custom.extend(_collect_overlay_elements(manifest))
    custom.extend(_collect_spectral_annotation_elements(manifest, t_origin))

    links = links_by_target.get(rec_id, [])
    mesh_elements, n_meshes = _collect_lv_mesh_elements(
        rec, manifest, store_dir, t_origin, data_root, recordings_by_id, array_sha256, links
    )
    custom.extend(mesh_elements)

    strain_elements, n_strain = _collect_strain_elements(
        rec, manifest, store_dir, t_origin, data_root, recordings_by_id, links
    )
    custom.extend(strain_elements)

    # 6. Write HDF5 via File.create
    out_path.parent.mkdir(parents=True, exist_ok=True)
    desc = f"EchoXFlow {', '.join(content_types)} ({rec_id}) converted to zea format"
    if len(tracks) == 1:
        File.create(
            path=out_path,
            data=tracks[0]["data"],
            metadata=metadata,
            probe={"name": "generic"},
            description=desc,
            custom=custom,
            overwrite=overwrite,
            ignore_warnings=True,
        )
    else:
        File.create(
            path=out_path,
            tracks=tracks,
            metadata=metadata,
            probe={"name": "generic"},
            description=desc,
            custom=custom,
            overwrite=overwrite,
            ignore_warnings=True,
        )

    n_frames, fps = _primary_bmode_stats(rec)
    return {
        "exam_id": exam_id,
        "recording_id": rec_id,
        "file_path": f"data/{exam_id}/{rec_id}.hdf5",
        "five_fold_split": splits.get(exam_id, ""),
        "modes": ";".join(rec.get("modes") or []),
        "content_types": ";".join(content_types),
        "track_labels": ";".join(t["label"] for t in tracks),
        "is_3d": is_3d_recording,
        "n_primary_frames": n_frames,
        "primary_fps": f"{fps:.3f}" if fps > 0 else "",
        "has_ecg": "ecg" in metadata,
        "has_doppler_map": color_vel_entry is not None or tdi_entry is not None,
        "has_1d": has_1d,
        "n_lv_meshes": n_meshes,
        "n_strain_analyses": n_strain,
    }


_MESH_POINT_PATH = "data/3d_left_ventricle_mesh/point_values"


def _scope_task_context(
    rec: dict[str, Any],
    recordings_by_id: dict[str, dict[str, Any]],
    array_sha256: dict[tuple[str, str], str],
    links_by_target: dict[str, list[dict[str, Any]]],
    splits: dict[str, int],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], str],
    dict[str, list[dict[str, Any]]],
    dict[str, int],
]:
    """Slice catalog dicts down to only the entries needed by *rec*.

    Avoids pickling the full 37k-recording catalog across every worker task.
    """
    rec_id = rec["recording_id"]
    exam_id = rec["exam_id"]
    rec_links = links_by_target.get(rec_id, [])

    scoped_recs_by_id: dict[str, dict[str, Any]] = {}
    for link in rec_links:
        sid = link.get("source_recording_id")
        if sid and sid in recordings_by_id:
            scoped_recs_by_id[sid] = recordings_by_id[sid]

    relevant_ids = {rec_id, *scoped_recs_by_id}
    scoped_sha = {
        (rid, _MESH_POINT_PATH): array_sha256[(rid, _MESH_POINT_PATH)]
        for rid in relevant_ids
        if (rid, _MESH_POINT_PATH) in array_sha256
    }
    scoped_links = {rec_id: rec_links} if rec_links else {}
    scoped_splits = {exam_id: splits[exam_id]} if exam_id in splits else {}
    return scoped_recs_by_id, scoped_sha, scoped_links, scoped_splits


def _convert_task(task: tuple) -> None:
    """Worker wrapper for :func:`run_conversion_tasks`."""
    (
        _source_key,
        rec,
        data_root,
        out_path,
        recordings_by_id,
        array_sha256,
        links_by_target,
        splits,
        overwrite,
        single_thread_blosc,
    ) = task
    if single_thread_blosc:
        os.environ["BLOSC_NTHREADS"] = "1"
    convert_recording(
        rec=rec,
        data_root=data_root,
        out_path=out_path,
        recordings_by_id=recordings_by_id,
        array_sha256=array_sha256,
        links_by_target=links_by_target,
        splits=splits,
        overwrite=overwrite,
    )


def _safe_output_path(data_dir: Path, exam_id: str, recording_id: str) -> Path:
    """Validate catalog IDs and return a target HDF5 path confined inside *data_dir*."""
    for field_name, value in (("exam_id", exam_id), ("recording_id", recording_id)):
        if not value or value in (".", "..") or "/" in value or "\\" in value:
            raise ValueError(f"Unsafe {field_name} in catalog: {value!r}")
    out_path = data_dir / exam_id / f"{recording_id}.hdf5"
    if not out_path.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError(f"Resolved output path escapes {data_dir}: {out_path}")
    return out_path


def _is_compatible_output(h5_path: Path) -> bool:
    """Return True if *h5_path* already uses the current ``image_polar`` layout."""
    try:
        with h5py.File(h5_path, "r") as h5:
            return "tracks/track_0/data/image_polar" in h5
    except OSError:
        return False


def _catalog_row_from_hdf5(
    rec: dict[str, Any],
    h5_path: Path,
    splits: dict[str, int],
) -> dict[str, Any]:
    """Build a ``recordings.csv`` summary row from the actual HDF5 contents on disk."""
    exam_id = rec["exam_id"]
    rec_id = rec["recording_id"]
    cts = list(rec.get("content_types") or [])
    n_frames, fps = _primary_bmode_stats(rec)

    track_labels: list[str] = []
    is_3d = False
    has_doppler_map = False
    has_ecg = False
    has_1d = False
    n_lv_meshes = 0
    n_strain = 0
    five_fold_split: int | str = splits.get(exam_id, "")

    with h5py.File(h5_path, "r") as h5:
        if "tracks" in h5:
            tracks_grp = h5["tracks"]
            idx = 0
            while f"track_{idx}" in tracks_grp:
                tg = tracks_grp[f"track_{idx}"]
                if "label" in tg:
                    raw_label = tg["label"][()]
                    label = (
                        raw_label.decode("utf-8")
                        if isinstance(raw_label, (bytes, np.bytes_))
                        else str(raw_label)
                    )
                else:
                    label = "bmode"
                track_labels.append(label)
                if "data" in tg:
                    d_grp = tg["data"]
                    if "image_polar" in d_grp and d_grp["image_polar"]["values"].ndim == 4:
                        is_3d = True
                    if any(
                        k in d_grp
                        for k in ("color_doppler", "tissue_doppler", "tissue_doppler_code")
                    ):
                        has_doppler_map = True
                idx += 1

        if "metadata" in h5:
            meta_keys = set(h5["metadata"].keys())
            has_ecg = "ecg" in meta_keys
            has_1d = bool(
                meta_keys
                & {
                    "pulsed_wave_doppler",
                    "continuous_wave_doppler",
                    "motion_mode",
                    "line_cf_gate",
                }
            )

        if "custom" in h5:
            custom_grp = h5["custom"]
            if "lv_mesh" in custom_grp:
                n_lv_meshes = len(custom_grp["lv_mesh"])
            if "strain" in custom_grp:
                n_strain = len(custom_grp["strain"])
            if "five_fold_split" in custom_grp:
                five_fold_split = int(custom_grp["five_fold_split"][()])

    return {
        "exam_id": exam_id,
        "recording_id": rec_id,
        "file_path": f"data/{exam_id}/{rec_id}.hdf5",
        "five_fold_split": five_fold_split,
        "modes": ";".join(rec.get("modes") or []),
        "content_types": ";".join(cts),
        "track_labels": ";".join(track_labels),
        "is_3d": is_3d,
        "n_primary_frames": n_frames,
        "primary_fps": f"{fps:.3f}" if fps > 0 else "",
        "has_ecg": has_ecg,
        "has_doppler_map": has_doppler_map,
        "has_1d": has_1d,
        "n_lv_meshes": n_lv_meshes,
        "n_strain_analyses": n_strain,
    }


def _write_recordings_catalog(dest_root: Path, rows: list[dict[str, Any]]) -> Path:
    """Write ``<dst>/recordings.csv`` summarizing every converted HDF5 file."""
    out_csv = dest_root / "recordings.csv"
    fieldnames = [
        "exam_id",
        "recording_id",
        "file_path",
        "five_fold_split",
        "modes",
        "content_types",
        "track_labels",
        "is_3d",
        "n_primary_frames",
        "primary_fps",
        "has_ecg",
        "has_doppler_map",
        "has_1d",
        "n_lv_meshes",
        "n_strain_analyses",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


# ---------------------------------------------------------------------------
# Dataset card, license, and main entrypoint
# ---------------------------------------------------------------------------


def make_dataset_card(
    repo_id: str,
    min_frames: int,
    min_fps: float,
    num_recordings: int,
    num_exams: int,
    size_gb: float,
    *,
    modalities: list[str] | set[str] | None = None,
    exams: list[str] | set[str] | None = None,
    limit: int | None = None,
) -> str:
    """Build a HuggingFace dataset card (``README.md``) for the converted dataset."""
    filters: list[str] = []
    if min_fps > 0.0:
        filters.append(f"frame rate > {min_fps:g} Hz")
    if min_frames > 0:
        filters.append(f">= {min_frames} frames")
    if modalities:
        filters.append(f"modalities in {{{', '.join(sorted(modalities))}}}")
    if exams:
        filters.append(f"{len(set(exams))} exam(s)")
    if limit is not None:
        filters.append(f"limit {limit}")
    selection = (
        "; ".join(filters)
        if filters
        else (
            "All self-contained recordings "
            "(linked-only strain & 3-D mesh records merged onto targets)"
        )
    )
    return f"""\
---
license: cc-by-nc-sa-4.0
zea_repo_id: {repo_id}
pretty_name: "EchoXFlow (zea format)"
tags:
  - ultrasound
  - echocardiography
  - cardiac
  - medical-imaging
  - beamspace
  - doppler
  - 3d-ultrasound
  - ecg
  - zea
size_categories:
  - 10K<n<100K
source_datasets:
  - Ahus-AIM/EchoXFlow
---

# EchoXFlow (zea format)

> **This is a format-converted copy of [EchoXFlow](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow)
> by Stenhede et al. (Akershus University Hospital).** All credit for the data goes to the original
> authors. Please cite their [paper](https://arxiv.org/abs/2605.05447) (see [Citation](#citation)).

- **Paper:** [EchoXFlow: A Beamspace Echocardiography Dataset for Cardiac Motion, Flow, and Function](https://arxiv.org/abs/2605.05447) (NeurIPS 2026 Datasets and Benchmarks)
- **Original dataset:** [Ahus-AIM/EchoXFlow](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow)
- **Code:** [github.com/Ahus-AIM/EchoXFlow](https://github.com/Ahus-AIM/EchoXFlow)
- **License:** [CC BY-NC-SA 4.0](LICENSE), inherited from the original dataset

EchoXFlow contains 666 routine-care echocardiographic examinations stored in the scanner's native
beamspace (polar / spherical) grid, covering 2-D and 3-D B-mode, biplane/triplane B-mode, 2-D
color and tissue Doppler, 1-D pulsed-wave / continuous-wave Doppler and M-mode, co-registered ECG,
and dense/sparse annotations. This repository packages the dataset into the
[zea](https://github.com/tue-bmd/zea) HDF5 format.

## What is included

| | |
|---|---|
| **Recordings** | {num_recordings:,} HDF5 files |
| **Examinations** | {num_exams:,} |
| **Selection** | {selection} |
| **Modalities** | 2-D & 3-D B-mode (`data/image_polar`), Color Doppler (`color_doppler` + `color_doppler_power`), Tissue Doppler (`tissue_doppler`), Biplane/Triplane (`bmode_0/1/2`), 1-D PW/CW Doppler & M-mode (`metadata/`), ECG (`metadata/ecg`) |
| **Annotations** | 2-D strain contours & curves, deduplicated 3-D LV meshes, spectral/M-mode traces, caliper/ROI overlays, QRS triggers (`custom/`) |
| **Index & splits** | `recordings.csv` (recording catalog) and `splits.csv` (5-fold patient-disjoint split) |
| **Size** | ~{size_gb:.1f} GB |

```
data/
  <exam_id>/
    <recording_id>.hdf5
recordings.csv
splits.csv
```

The exam id is stored as `metadata/subject/id`, which identifies an **examination, not a patient**:
one patient can have several exams. Use `splits.csv` for patient-disjoint splits.

## Usage

```python
import zea

path = "hf://{repo_id}/data/<exam_id>/<recording_id>.hdf5"
with zea.File(path) as f:
    polar = f.tracks[0].data.image_polar
    frames = polar.values[:]       # uint8 native beamspace (2-D or 3-D)
    coords = polar.coordinates[:]  # Cartesian [x, y, z] in metres
    ecg = f.metadata.ecg.samples[:]
```

The files were created with the zea converter:

```bash
zea convert echoxflow <echoxflow_data_root> <dst>
```

## License

[CC BY-NC-SA 4.0](LICENSE), the same license as the original EchoXFlow dataset.

## Citation

```bibtex
@inproceedings{{stenhede_2026_echoxflow,
  title = {{EchoXFlow: A Beamspace Echocardiography Dataset for Cardiac Motion, Flow, and Function}},
  author = {{Stenhede, Elias and Sulkowska, Joanna and Orstad, Eivind Bj{{\\o}}rkan and Schirmer, Henrik and Ranjbar, Arian}},
  booktitle = {{Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track}},
  year = {{2026}},
  eprint = {{2605.05447}},
  doi = {{10.48550/arXiv.2605.05447}},
  url = {{https://arxiv.org/abs/2605.05447}}
}}
```
"""  # noqa: E501


def _copy_license(src: str | Path, dest_root: Path) -> bool:
    """Copy the EchoXFlow ``LICENSE`` next to the converted data."""
    for candidate in (Path(src) / "LICENSE", Path(src).parent / "LICENSE"):
        if candidate.exists():
            shutil.copy2(candidate, dest_root / "LICENSE")
            return True
    log.warning(
        "EchoXFlow LICENSE not found in the data root or its parent; add it to "
        f"{dest_root} before uploading (CC BY-NC-SA 4.0 requires it)."
    )
    return False


def convert_echoxflow(args):
    """Convert EchoXFlow recordings (all modalities and annotations) into zea HDF5 files.

    Each self-contained recording is written to ``<dst>/data/<exam_id>/<recording_id>.hdf5``.
    Linked-only strain and 3-D mesh records are merged onto their target recording files.
    A catalog (``recordings.csv``), ``splits.csv`` (when found), dataset card (``README.md``),
    and ``LICENSE`` are written to ``<dst>``.

    Usage::

        zea convert echoxflow <src> <dst>
        zea convert echoxflow <src> <dst> --limit 10
        zea convert echoxflow <src> <dst> --modalities 3d_brightness_mode --workers 32

    Args:
        args (argparse.Namespace): Parsed CLI options with attributes:

            - src (str | Path): EchoXFlow data root containing ``croissant.json``.
            - dst (str | Path): Destination directory for zea HDF5 files.
            - croissant (str | None): Path to ``croissant.json``
              (default: ``<src>/croissant.json``).
            - min_frames (int): Minimum primary B-mode frame count (default ``0``).
            - min_fps (float): Minimum primary B-mode frame rate in Hz (default ``0.0``).
            - modalities (list[str] | None): Optional EchoXFlow content-type filter.
            - exams (list[str] | None): Optional exam ID filter.
            - limit (int | None): Convert at most N recordings.
            - workers (int | None): Worker process count for parallel conversion.
            - no_hyperthreading (bool): Run serially instead of using a process pool.
            - overwrite (bool): Overwrite existing output HDF5 files.
            - upload (bool): Upload the converted dataset to HuggingFace Hub.
            - revision (str | None): Target branch on the Hub (required with ``upload``;
              uploading to ``main`` is blocked).
            - hf_repo_id (str): HuggingFace repo ID for ownership checks and optional
              upload (defaults to ``zeahub/echoxflow``).

    Raises:
        FileExistsError: If ``dst`` belongs to another dataset.
        RuntimeError: If legacy HDF5 files exist outside ``<dst>/data``.
        FileNotFoundError: If ``--upload`` is set without an accompanying ``LICENSE``.
    """
    data_root = Path(args.src)
    croissant_path = Path(args.croissant) if args.croissant else data_root / "croissant.json"
    dest_root = Path(args.dst)
    hf_repo_id = getattr(args, "hf_repo_id", "") or _ECHOXFLOW_HF_REPO_ID

    check_output_dir_ownership(dest_root, hf_repo_id)

    data_dir = dest_root / "data"
    if dest_root.exists():
        stray = [p for p in dest_root.rglob("*.hdf5") if data_dir not in p.parents]
        if stray:
            raise RuntimeError(
                f"Found {len(stray)} HDF5 files outside {data_dir} (e.g. {stray[0]}), from an "
                "older converter layout. Move them under data/ or use a fresh output folder."
            )

    catalog = load_croissant_catalog(croissant_path)
    recordings = catalog["recordings"]
    recordings_by_id = catalog["recordings_by_id"]
    array_sha256 = catalog["array_sha256"]
    links_by_target = catalog["links_by_target"]
    splits, splits_path = load_splits(data_root, croissant_path)
    log.info(f"Catalog loaded: {len(recordings)} total recordings, {len(splits)} exam splits")

    modalities_filter = set(getattr(args, "modalities", None) or [])
    exams_filter = set(getattr(args, "exams", None) or [])
    min_frames = int(getattr(args, "min_frames", 0))
    min_fps = float(getattr(args, "min_fps", 0.0))

    selected: list[dict[str, Any]] = []
    for rec in recordings:
        if not _is_self_contained_recording(rec):
            continue
        if exams_filter and rec["exam_id"] not in exams_filter:
            continue
        if modalities_filter and not (set(rec.get("content_types") or []) & modalities_filter):
            continue
        n_frames, fps = _primary_bmode_stats(rec)
        if min_frames > 0 and n_frames < min_frames:
            continue
        if min_fps > 0.0 and fps <= min_fps:
            continue
        selected.append(rec)

    limit = getattr(args, "limit", None)
    if limit is not None:
        selected = selected[:limit]
    log.info(f"Selected {len(selected)} self-contained recordings to convert")

    overwrite = bool(getattr(args, "overwrite", False))
    no_hyperthreading = bool(getattr(args, "no_hyperthreading", False))
    workers_arg = getattr(args, "workers", None)
    max_workers = workers_arg if workers_arg is not None else min(32, os.cpu_count() or 1)
    single_thread_blosc = not no_hyperthreading

    dst_splits = dest_root / "splits.csv"
    existing_hdf5s = sorted(data_dir.rglob("*.hdf5")) if data_dir.exists() else []
    selected_keys = {(rec["exam_id"], rec["recording_id"]) for rec in selected}
    if splits_path is not None and dst_splits.exists():
        existing_splits = _parse_splits_csv(dst_splits)
        if existing_splits != splits:
            has_unupdated_files = not overwrite or any(
                (p.parent.name, p.stem) not in selected_keys for p in existing_hdf5s
            )
            if has_unupdated_files:
                raise RuntimeError(
                    f"Destination {dst_splits} differs from source {splits_path}; "
                    "pass --overwrite on the unfiltered dataset or use a fresh output directory."
                )

    tasks = []
    skipped = 0
    for rec in selected:
        out_path = _safe_output_path(data_dir, rec["exam_id"], rec["recording_id"])
        if out_path.exists() and not overwrite:
            if not _is_compatible_output(out_path):
                raise RuntimeError(
                    f"Existing output {out_path} does not match the current image_polar layout "
                    "(likely from an older converter). Pass --overwrite or use a fresh output "
                    "directory."
                )
            skipped += 1
            continue
        scoped_recs, scoped_sha, scoped_links, scoped_splits = _scope_task_context(
            rec, recordings_by_id, array_sha256, links_by_target, splits
        )
        tasks.append(
            (
                f"{rec['exam_id']}/{rec['recording_id']}",
                rec,
                data_root,
                out_path,
                scoped_recs,
                scoped_sha,
                scoped_links,
                scoped_splits,
                overwrite,
                single_thread_blosc,
            )
        )

    failures = (
        run_conversion_tasks(
            _convert_task,
            tasks,
            no_hyperthreading=no_hyperthreading,
            max_workers=max_workers,
        )
        if tasks
        else {}
    )
    converted = len(tasks) - len(failures)
    failed = len(failures)
    log.info(f"Done. converted={converted} skipped={skipped} failed={failed}")

    if converted == 0 and skipped == 0:
        if getattr(args, "upload", False):
            log.error("No converted files exist; skipping upload.")
        return

    dest_root.mkdir(parents=True, exist_ok=True)
    if splits_path is not None and (not dst_splits.exists() or overwrite):
        shutil.copy2(splits_path, dst_splits)

    hdf5_files = sorted(data_dir.rglob("*.hdf5"))
    catalog_rows = [
        _catalog_row_from_hdf5(rec, f, splits)
        for f in hdf5_files
        if (rec := recordings_by_id.get(f.stem)) is not None and rec["exam_id"] == f.parent.name
    ]
    _write_recordings_catalog(dest_root, catalog_rows)

    card = make_dataset_card(
        hf_repo_id,
        min_frames=min_frames,
        min_fps=min_fps,
        num_recordings=len(hdf5_files),
        num_exams=len({f.parent.name for f in hdf5_files}),
        size_gb=sum(f.stat().st_size for f in hdf5_files) / 1e9,
        modalities=modalities_filter or None,
        exams=exams_filter or None,
        limit=limit,
    )
    write_dataset_card(dest_root, card)
    has_license = _copy_license(data_root, dest_root) or (dest_root / "LICENSE").exists()

    if getattr(args, "upload", False):
        assert args.revision, "revision must be provided when --upload is set."
        if not has_license:
            raise FileNotFoundError(
                f"Refusing to upload without the EchoXFlow LICENSE in {dest_root}; "
                "CC BY-NC-SA 4.0 requires it to accompany the data."
            )
        upload_echoxflow(dest_root, revision=args.revision, repo_id=hf_repo_id)


def upload_echoxflow(
    output_folder: str | Path, revision: str, repo_id: str
) -> None:  # pragma: no cover
    """Upload a converted EchoXFlow dataset to a HuggingFace Hub revision branch.

    Only for zea maintainers with push access to the repository. Upload to
    ``main`` is blocked; merge the revision branch into ``main`` manually after
    verifying the upload.

    Args:
        output_folder: Directory containing the converted HDF5 files.
        revision: Target branch name on the Hub (must not be ``"main"``).
        repo_id: Target HuggingFace repository ID.
    """
    require_output_dir_ownership(output_folder, repo_id)
    upload_dataset_to_hf(
        folder=output_folder,
        repo_id=repo_id,
        revision=revision,
        commit_message=f"Upload EchoXFlow dataset (zea format) to {revision}",
    )
