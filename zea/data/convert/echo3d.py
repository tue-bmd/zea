"""Convert the EchoNet 3D-echo dataset to the zea format.

.. note::

   Requires pydicom: ``pip install pydicom``.

The `EchoNet 3D-echo <https://github.com/echonet/3d-echo>`_ dataset, released with EchoSlicer,
holds 29 transthoracic 3-D+t echocardiography recordings of four people (15 of person A and
5, 5 and 4 of persons B, C and D), recorded with a Philips EPIQ CVx and an X5-1 matrix probe.
Every recording is a DICOM file named ``<person>_<index>.dcm``. Split train and test data
by person, not by file, because one person's recordings are strongly correlated.

The scanner stores each volume *before* scan conversion, in private DICOM tags: a uint8 grid on
``(rho, phi, theta, t)``, with ``rho`` in mm and the angles in rad. The converter reads that
grid directly, so it does not start from scan-converted videos. It still resamples the
volumes, because the scanner's angles are not zea's. The scanner places a sample at
``depth = rho cos(theta) cos(phi)``, ``lateral = rho cos(theta) sin(phi)`` and
``elevation = rho sin(theta)``. So ``phi`` is zea's lateral angle ``atan(x / z)``, but zea's
elevation angle ``atan(y / z)`` is ``atan(tan(theta) / cos(phi))``. Without resampling,
:func:`zea.display.scan_convert_3d` would distort the sector corners by about 8 degrees.
The volumes are resampled with linear interpolation, as for CETUS and MITEA.

By default (``--grid frustum``) every file gets the smallest zea frustum that encloses its own
sector, sampled on one fixed ``--polar-shape``, as :mod:`~zea.data.convert.cetus` and
:mod:`~zea.data.convert.mitea` do. Nothing is cropped. Grid samples outside the recorded
sector are -60 dB and False in ``custom/polar_geometry/valid_mask`` (5 to 23 % of the grid,
because the elevation edges of the scanner's sector are curved on zea's grid). As a result, an
array index points in a different direction in every file: use ``rlims`` and the angle limits
in ``custom/polar_geometry``, or ``coordinates``, whenever geometry matters. ``--grid common``
instead puts every file on one fixed grid, set by ``--depth-mm``, ``--lateral-deg`` and
``--elevation-deg``, so an index means the same direction in every file. By default that
grid encloses every recording of the dataset; with smaller values, the parts of a sector
outside the grid are cropped.

Orientation: every DICOM also holds the scanner's own 2-D display planes. Planes cut from the
converted volume match them only after a rotation of 180 degrees about the beam axis
(``x -> -x``, ``y -> -y``; a rotation, not a mirror), which the converter applies by default.
``--native-orientation`` keeps the orientation of the DICOM.

Values: the stored uint8 values use the full 0-255 range, and are mapped linearly to
[-60, 0] dB, as for CETUS and MITEA. The scanner's dB scale is not recorded, so this is a
convention, not a calibration. The scanner applies an extra gray curve for display, which is
not applied here.

Time: every volume header holds its acquisition time in microseconds, on the same clock as
the ECG. These times are stored as ``timestamps``, instead of the DICOM ``FrameTime``, which is
wrong for ``D_0``. The ECG (1 kHz, scanner units) is stored in ``metadata/ecg``, aligned with
the volumes, and the scanner's R-wave triggers, where present, in
``custom/physio/ecg_r_wave_times``.

The converter only reads ZLib-compressed volumes, which is what this dataset holds.
It was only tested on this dataset.

The output folder gets a ``README.md`` that marks it as a local EchoNet 3D-echo folder
(``zea_repo_id: local/echo3d``), so other converters refuse to write into it or upload it.

.. admonition:: License

   The EchoNet 3D-echo repository and its dataset state no license. Use them for research,
   cite the paper below, and do not redistribute the converted files.

.. citation:: vukadinovic2025echoslicer

.. rubric:: Links

* `EchoNet 3D-echo / EchoSlicer on GitHub <https://github.com/echonet/3d-echo>`_
* `Paper <https://arxiv.org/abs/2511.15946>`_

.. rubric:: Usage

.. code-block:: console

   zea convert echo3d ./echo3d ./output --download

"""

from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np

from zea import log
from zea.data.convert.utils import (
    check_output_dir_ownership,
    download_file,
    run_conversion_tasks,
    unzip_beside,
    write_dataset_card,
)
from zea.data.file import CustomElement, File

DATASET_URL = "https://github.com/echonet/3d-echo/releases/download/v1.0/dataset.zip"

# Default shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes. The
# scanner's grids have 404 radial samples (0.40 to 0.45 mm apart) and an angular pitch of about
# 1.07 deg lateral and 1.73 deg elevation, so this samples radius at 0.63 to 0.71 mm and the
# angles at least as finely as the native grids.
DEFAULT_POLAR_SHAPE = (256, 96, 72)

# Default --grid common: maximum radius (mm) and half-spans (zea angles, deg). The smallest
# grid that encloses all 29 recordings (at most 181.0 mm, 53.2 deg lateral, 61.4 deg
# elevation), so the default common grid crops nothing.
DEFAULT_COMMON_GRID = {"depth_mm": 182.0, "lateral_deg": 54.0, "elevation_deg": 62.0}

ECHO3D_CITATION = (
    "M. Vukadinovic, H. Ieki, Y. Sahashi, D. Ouyang, B. He. Automated Interpretable 2D Video "
    "Extraction from 3D Echocardiography. arXiv:2511.15946, 2025. "
    "https://arxiv.org/abs/2511.15946"
)
ECHO3D_LICENSE = (
    "no license stated by the data owners (https://github.com/echonet/3d-echo); research use "
    "with citation, do not redistribute"
)

# Ownership marker of converted folders. Not a Hub repository: the data has no license.
ECHO3D_OWNER_ID = "local/echo3d"
_OUTPUT_README = f"""\
---
zea_repo_id: {ECHO3D_OWNER_ID}
---

# EchoNet 3D-echo (converted with zea)

Converted with `zea convert echo3d`. License: {ECHO3D_LICENSE}.
Citation: {ECHO3D_CITATION}

Split train and test data by person (the letter in the file name), not by file.
"""

_NAME_PATTERN = re.compile(r"^([A-Z])_(\d+)$")

# Private DICOM tags of the scanner (group 0x200D)
_GROUP = 0x200D
_TAG_DATA_SEQUENCE = (_GROUP, 0x3CF5)
_TAG_ITEM_DATA = (_GROUP, 0x3CF1)
_TAG_RAW = (_GROUP, 0x3CF3)
_TAG_COMPRESSION = (_GROUP, 0x3CFA)
_TAG_FRAME_HEADERS = (_GROUP, 0x3CFB)
_TAG_DATA_TYPE = (_GROUP, 0x300D)
_TAG_SHAPE = (_GROUP, 0x3315)
_TAG_STRIDE = (_GROUP, 0x3316)
# rho min/max (mm), phi min/max (rad), theta min/max (rad)
_TAG_BOUNDS = (0x3102, 0x3103, 0x3104, 0x3105, 0x3203, 0x3204)
_PHYSIO_TYPE = "UDM_USD_DATATYPE_DIN_PHYSIO"
_FRAME_HEADER_SIZE = 32
_R_WAVE_FLAG = 192


def _import_pydicom():
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError(
            "pydicom is not installed. Install it with `pip install pydicom` to convert the "
            "EchoNet 3D-echo dataset."
        ) from exc
    return pydicom


def parse_name(name):
    """Split an EchoNet 3D-echo file name into person and recording index.

    Args:
        name (str): File name or stem, such as ``"A_12.dcm"``.

    Returns:
        tuple: ``(person, index)``, e.g. ``("A", 12)``.

    Raises:
        ValueError: If the name does not follow the ``<person>_<index>`` pattern.
    """
    match = _NAME_PATTERN.match(Path(name).stem if name.endswith(".dcm") else name)
    if match is None:
        raise ValueError(f"Not an EchoNet 3D-echo file name: {name}")
    return match.group(1), int(match.group(2))


def _packets(raw):
    """Start offsets of the packets of a data block in the DICOM (count, then one offset each)."""
    _, n = struct.unpack("<II", raw[:8])
    return struct.unpack("<" + "I" * n, raw[8 : 8 + 4 * n])


def read_echo3d_dicom(path):
    """Read the 3-D+t volume from an EchoNet 3D-echo DICOM, before scan conversion.

    Args:
        path (str or Path): Path to the DICOM file.

    Returns:
        tuple:
            - ``volume``: uint8 array of shape ``(T, n_rho, n_phi, n_theta)``.
            - ``bounds``: float64 array ``[[rho_min, rho_max], [phi_min, phi_max],
              [theta_min, theta_max]]``, rho in metres and angles in rad, of the first and
              last sample along each axis.
            - ``times_us``: int64 acquisition time of every volume in microseconds, on the
              same clock as the ECG.
            - ``dcm``: the pydicom dataset.

    Raises:
        NotImplementedError: If the volumes are not ZLib compressed.
        ValueError: If a frame header does not match the scanner's header table.
    """
    pydicom = _import_pydicom()
    dcm = pydicom.dcmread(path)
    block = dcm[_TAG_DATA_SEQUENCE][1][_TAG_ITEM_DATA][0]
    compression = str(block[_TAG_COMPRESSION].value).strip()
    if compression != "ZLib":
        raise NotImplementedError(
            f"{Path(path).name}: only ZLib-compressed volumes are supported, got {compression!r}."
        )
    raw = block[_TAG_RAW].value
    headers = block[_TAG_FRAME_HEADERS].value
    starts = _packets(raw)

    def _grid_shape(tag):
        a = np.array([int(x) for x in dcm[tag].value])
        a = a ^ a[-1]  # the tag is XOR-obfuscated with its last entry
        return tuple(int(v) for v in a[2::-1])  # (theta, phi, rho)

    shape, stride = _grid_shape(_TAG_SHAPE), _grid_shape(_TAG_STRIDE)
    n_stride = int(np.prod(stride))
    frames = []
    for i, start in enumerate(starts):
        header = raw[start : start + _FRAME_HEADER_SIZE]
        # The DICOM also stores every frame header in a separate table. Matching both checks
        # that we read at the right offset; zlib checks the pixel data itself.
        if headers[i * _FRAME_HEADER_SIZE : (i + 1) * _FRAME_HEADER_SIZE] != header:
            raise ValueError(f"{Path(path).name}: frame header mismatch in frame {i}")
        frame = np.frombuffer(zlib.decompress(raw[start + _FRAME_HEADER_SIZE :]), dtype=np.uint8)
        frame = frame[:n_stride].reshape(stride)
        frames.append(frame[: shape[0], : shape[1], : shape[2]])
    # (T, theta, phi, rho) -> (T, rho, phi, theta)
    volume = np.ascontiguousarray(np.stack(frames).transpose(0, 3, 2, 1))

    bounds = np.array([float(dcm[(_GROUP, tag)].value) for tag in _TAG_BOUNDS]).reshape(3, 2)
    bounds[0] *= 1e-3  # rho: mm -> m

    # Word 0 of every frame header is the acquisition time in microseconds.
    times_us = np.array([struct.unpack("<I", raw[s : s + 4])[0] for s in starts], dtype=np.int64)
    return volume, bounds, times_us, dcm


def read_echo3d_ecg(dcm):
    """Read the ECG from the physio block of an EchoNet 3D-echo DICOM.

    The block holds one 128-byte packet per ECG sample (1 kHz). Word 0 of its 32-byte header
    is the time in microseconds, on the same clock as the volumes; header byte 14 is 192 at the
    scanner's R-wave triggers (not set by every scanner); the payload starts with the ECG
    sample (int16, scanner units).

    Args:
        dcm: pydicom dataset, as returned by :func:`read_echo3d_dicom`.

    Returns:
        tuple or None: ``(times_us, samples, r_wave_times_us)``, or None if the file holds no
        ECG.
    """
    item = next(
        (
            it
            for it in dcm[_TAG_DATA_SEQUENCE]
            if _TAG_DATA_TYPE in it and str(it[_TAG_DATA_TYPE].value).strip() == _PHYSIO_TYPE
        ),
        None,
    )
    if item is None:
        return None
    raw = item[_TAG_ITEM_DATA][0][_TAG_RAW].value
    if not raw:
        return None
    starts = _packets(raw)
    if not starts:
        return None
    header = _FRAME_HEADER_SIZE
    times = np.array([struct.unpack("<I", raw[s : s + 4])[0] for s in starts], dtype=np.int64)
    samples = np.array(
        [struct.unpack("<h", raw[s + header : s + header + 2])[0] for s in starts],
        dtype=np.int16,
    )
    r_wave = times[np.array([raw[s + 14] == _R_WAVE_FLAG for s in starts], dtype=bool)]
    return times, samples, r_wave


def scan_frustum(bounds, scanner_orientation=True):
    """Smallest zea frustum that encloses the scanner's sector.

    The radius and lateral limits are the scanner's own (``phi`` is zea's lateral angle). The
    elevation limits are not: zea's elevation angle ``atan(tan(theta) / cos(phi))`` grows with
    ``|phi|``, so along the sector's ``theta`` edges its extremes lie at the lateral edges, or
    at ``phi = 0`` where ``|tan(theta) / cos(phi)|`` is smallest.

    Args:
        bounds (np.ndarray): Scanner grid bounds, as returned by :func:`read_echo3d_dicom`.
        scanner_orientation (bool, optional): Rotate 180 degrees about the beam axis, as
            :func:`echo3d_indices`. Defaults to True.

    Returns:
        tuple: ``(rlims, lateral_angle_limits, elevation_angle_limits)``.
    """
    sign = -1.0 if scanner_orientation else 1.0
    phi = np.array([bounds[1, 0], bounds[1, 1], np.clip(0.0, *bounds[1])])
    lateral = np.sort(sign * bounds[1])
    elevation = np.concatenate(
        [np.arctan(sign * np.tan(theta) / np.cos(phi)) for theta in bounds[2]]
    )
    return (
        (float(bounds[0, 0]), float(bounds[0, 1])),
        (float(lateral[0]), float(lateral[1])),
        (float(elevation.min()), float(elevation.max())),
    )


def echo3d_indices(xyz, bounds, source_shape, scanner_orientation=True):
    """Fractional ``(rho, phi, theta)`` indices of positions in the scanner's grid.

    Args:
        xyz (np.ndarray): Positions ``[x, y, z]`` in metres, of shape ``(..., 3)``.
        bounds (np.ndarray): Scanner grid bounds, as returned by :func:`read_echo3d_dicom`.
        source_shape (tuple): ``(n_rho, n_phi, n_theta)`` of the scanner's grid.
        scanner_orientation (bool, optional): If True, ``+x`` and ``+y`` are ``-phi`` and
            ``-theta``: a rotation of 180 degrees about the beam axis (not a mirror), after which
            zea renders match the scanner's own display planes. Defaults to True.

    Returns:
        tuple:
            - ``indices``: float64 array of shape ``(3, ...)``, clipped to the grid, for
              :func:`scipy.ndimage.map_coordinates`.
            - ``valid``: bool array of shape ``(...)``, True within half a sample of the grid.
    """
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    if scanner_orientation:
        x, y = -x, -y
    rho = np.sqrt(x**2 + y**2 + z**2)
    phi = np.arctan2(x, z)
    theta = np.arcsin(np.clip(y / np.maximum(rho, 1e-12), -1.0, 1.0))
    indices = np.empty((3, *rho.shape))
    valid = np.ones(rho.shape, dtype=bool)
    for axis, (q, (lo, hi), n) in enumerate(zip((rho, phi, theta), bounds, source_shape)):
        i = (q - lo) / (hi - lo) * (n - 1)
        valid &= (i >= -0.5) & (i <= n - 0.5)
        indices[axis] = np.clip(i, 0, n - 1)
    return indices, valid


def _scalar(dcm, keyword):
    """First value of a DICOM element as a string, or None."""
    value = dcm.get(keyword)  # the value itself, for a keyword
    if not isinstance(value, (str, bytes)) and hasattr(value, "__getitem__"):
        value = value[0] if len(value) else None
    return None if value in (None, "") else str(value).strip()


def validate_existing_output(output_path, polar_shape, grid, scanner_orientation):
    """Raise if an existing output was written with other settings than requested."""
    orientation = "scanner" if scanner_orientation else "native"
    try:
        with File(output_path, "r") as existing:
            for key in ("data/image_polar/values", "custom/polar_geometry/valid_mask"):
                if key not in existing:
                    raise ValueError(f"{key} is missing")
            if tuple(existing["data/image_polar/values"].shape[1:]) != tuple(polar_shape):
                raise ValueError(f"image_polar does not have the requested shape {polar_shape}")
            for name, expected in (("grid", grid), ("orientation", orientation)):
                key = f"custom/polar_geometry/{name}"
                value = existing[key][()] if key in existing else None
                value = value.decode() if isinstance(value, bytes) else value
                if value != expected:
                    raise ValueError(f"{key} is {value!r}, not the requested {expected!r}")
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(
            f"Existing output {output_path} is incompatible: {exc}. "
            "Use a new output directory or explicitly regenerate this file."
        ) from exc


def process_echo3d(
    source_path,
    output_path,
    polar_shape=DEFAULT_POLAR_SHAPE,
    grid="frustum",
    common_grid=None,
    scanner_orientation=True,
    overwrite=False,
):
    """Convert one EchoNet 3D-echo DICOM to a zea HDF5 file.

    The file stores the volumes in dB as ``image_polar`` with shape ``(T, *polar_shape)``,
    their ``[x, y, z]`` positions in metres (apex at the origin), and the volume times in
    seconds since the first volume. ``custom/polar_geometry`` holds ``rlims``,
    ``lateral_angle_limits`` and ``elevation_angle_limits`` for
    :func:`zea.display.scan_convert_3d`, the ``valid_mask`` of samples inside the recorded
    sector, and the scanner's original grid.

    Args:
        source_path (str or Path): Path to ``<person>_<index>.dcm``.
        output_path (str or Path): Path to the output ``.hdf5`` file.
        polar_shape (tuple, optional): ``(n_r, n_lateral_angles, n_elevation_angles)``.
            Defaults to :data:`DEFAULT_POLAR_SHAPE`.
        grid (str, optional): ``"frustum"`` for the frustum of the file's own sector, or
            ``"common"`` for the grid set by ``common_grid``. Defaults to ``"frustum"``.
        common_grid (dict, optional): ``depth_mm``, ``lateral_deg`` and ``elevation_deg`` of
            the common grid. Defaults to :data:`DEFAULT_COMMON_GRID`.
        scanner_orientation (bool, optional): Rotate 180 degrees about the beam axis to match
            the scanner display (see :func:`echo3d_indices`). Defaults to True.
        overwrite (bool, optional): Overwrite an existing output file. Defaults to False.

    Raises:
        ValueError: If ``grid`` is unknown, the file is not a valid EchoNet 3D-echo DICOM, or an
            existing output does not match the requested settings.
        NotImplementedError: If the volumes are not ZLib compressed.
    """
    from scipy.ndimage import map_coordinates

    source_path, output_path = Path(source_path), Path(output_path)
    if grid not in ("frustum", "common"):
        raise ValueError(f"grid must be 'frustum' or 'common', got {grid!r}")
    polar_shape = tuple(int(n) for n in polar_shape)

    if output_path.exists() and not overwrite:
        validate_existing_output(output_path, polar_shape, grid, scanner_orientation)
        log.info("Output file %s already exists. Skipping.", log.yellow(output_path))
        return

    person, _ = parse_name(source_path.name)
    volume, bounds, times_us, dcm = read_echo3d_dicom(source_path)
    n_frames, *source_shape = volume.shape
    t0 = times_us[0]

    if grid == "frustum":
        rlims, lateral_limits, elevation_limits = scan_frustum(bounds, scanner_orientation)
    else:
        common = {**DEFAULT_COMMON_GRID, **(common_grid or {})}
        rlims = (0.0, common["depth_mm"] * 1e-3)
        lateral_limits = tuple(np.radians([-common["lateral_deg"], common["lateral_deg"]]))
        elevation_limits = tuple(np.radians([-common["elevation_deg"], common["elevation_deg"]]))
    # The convention of zea.display.frustum_to_xyz, in NumPy: the Keras backend (e.g. JAX) can
    # hang in the forked worker processes of run_conversion_tasks.
    radius = np.linspace(*rlims, polar_shape[0])[:, None, None]
    tan_lateral = np.tan(np.linspace(*lateral_limits, polar_shape[1]))[None, :, None]
    tan_elevation = np.tan(np.linspace(*elevation_limits, polar_shape[2]))[None, None, :]
    z = radius / np.sqrt(1 + tan_lateral**2 + tan_elevation**2)
    xyz = np.stack(np.broadcast_arrays(z * tan_lateral, z * tan_elevation, z), axis=-1)
    indices, valid = echo3d_indices(xyz, bounds, source_shape, scanner_orientation)

    values = np.empty((n_frames, *polar_shape), dtype=np.float32)
    for t in range(n_frames):
        # Display intensities [0, 255] to dB [-60, 0], as for CETUS and MITEA.
        volume_db = volume[t].astype(np.float32) * np.float32(60.0 / 255.0) - np.float32(60.0)
        map_coordinates(volume_db, indices, output=values[t], order=1, mode="nearest")
    values[:, ~valid] = -60.0
    np.clip(values, -60.0, 0.0, out=values)
    del volume, indices

    image_polar = {
        "values": values,
        "coordinates": xyz.astype(np.float32),
        "timestamps": ((times_us - t0) * 1e-6).astype(np.float32),
        "start_time_offset": np.float32(0.0),
    }

    metadata = {
        "subject": {"id": person, "type": "human"},
        "credit": ECHO3D_CITATION,
        "annotations": {"anatomy": "heart"},
    }
    ecg = read_echo3d_ecg(dcm)
    if ecg is not None:
        ecg_times, ecg_samples, _ = ecg
        steps = np.unique(np.diff(ecg_times))
        if len(steps) != 1 or steps[0] <= 0:
            raise ValueError(f"{source_path.name}: the ECG is not sampled at a constant rate.")
        metadata["ecg"] = {
            "samples": ecg_samples,
            "sampling_frequency": np.float32(1e6 / float(steps[0])),
            "start_time_offset": np.float32((ecg_times[0] - t0) * 1e-6),
        }
    else:
        log.warning("%s holds no ECG.", source_path.name)

    orientation = "scanner" if scanner_orientation else "native"
    source_axes = (
        "x = -rho cos(theta) sin(phi), y = -rho sin(theta) (rotated 180 deg about z to match "
        "the scanner display)"
        if scanner_orientation
        else "x = rho cos(theta) sin(phi), y = rho sin(theta)"
    )
    group = "polar_geometry"
    custom = [
        CustomElement(
            "rlims",
            np.asarray(rlims, np.float32),
            "Radius of the first and last sample of image_polar, from the apex.",
            "m",
            group,
        ),
        CustomElement(
            "lateral_angle_limits",
            np.asarray(lateral_limits, np.float32),
            "Lateral angle atan(x / z) of the first and last sample of image_polar along its "
            "second axis.",
            "rad",
            group,
        ),
        CustomElement(
            "elevation_angle_limits",
            np.asarray(elevation_limits, np.float32),
            "Elevation angle atan(y / z) of the first and last sample of image_polar along its "
            "third axis.",
            "rad",
            group,
        ),
        CustomElement(
            "valid_mask",
            valid,
            "True where the recording imaged this sample of image_polar; elsewhere the values "
            "are -60 dB.",
            "",
            group,
        ),
        CustomElement(
            "grid",
            np.asarray(grid, dtype=object),
            "'frustum': the frustum of this recording's sector; 'common': one fixed grid for "
            "all files.",
            "",
            group,
        ),
        CustomElement(
            "orientation",
            np.asarray(orientation, dtype=object),
            "'scanner': rotated 180 deg about the beam axis to match the scanner display; "
            "'native': the orientation of the DICOM.",
            "",
            group,
        ),
        CustomElement(
            "source_bounds",
            bounds.astype(np.float32),
            "Scanner grid [[rho_min, rho_max] (m), [phi_min, phi_max] (rad), "
            "[theta_min, theta_max] (rad)] of its first and last samples. "
            f"z = rho cos(theta) cos(phi), {source_axes}.",
            "",
            group,
        ),
        CustomElement(
            "source_shape",
            np.asarray(source_shape, np.int32),
            "(n_rho, n_phi, n_theta) of the scanner's grid.",
            "",
            group,
        ),
    ]
    if ecg is not None and len(ecg[2]):
        custom.append(
            CustomElement(
                "ecg_r_wave_times",
                ((ecg[2] - t0) * 1e-6).astype(np.float32),
                "The scanner's R-wave triggers, on the time axis of image_polar/timestamps.",
                "s",
                "physio",
            )
        )

    probe = _scalar(dcm, "TransducerData")
    machine = " ".join(
        v for v in (_scalar(dcm, "Manufacturer"), _scalar(dcm, "ManufacturerModelName")) if v
    )
    heart_rate = _scalar(dcm, "HeartRate")
    description = (
        f"EchoNet 3D-echo {source_path.stem}: 3-D+t transthoracic echocardiography of person "
        f"{person}, resampled from the scanner's (rho, phi, theta) grid onto a zea polar grid "
        f"({grid} grid, {orientation} orientation) as image_polar. Values are the scanner's "
        "stored uint8 values mapped linearly to [-60, 0] dB; a convention, not a calibrated dB "
        "scale."
        + (f" Heart rate {heart_rate} bpm (DICOM)." if heart_rate else "")
        + (" ECG in metadata/ecg, in scanner units." if ecg is not None else "")
        + f" License: {ECHO3D_LICENSE}. Citation: {ECHO3D_CITATION}"
    )
    File.create(
        path=output_path,
        data={"image_polar": image_polar},
        metadata=metadata,
        probe={"name": probe or "unknown", "type": "matrix"},
        us_machine=machine or "unknown",
        description=description,
        custom=custom,
        overwrite=overwrite,
        # image_polar is not a built-in data field, which File.create warns about.
        ignore_warnings=True,
    )
    log.info(
        "%s: %d volumes, scanner grid %s -> %s, %.0f%% of the grid inside the sector.",
        source_path.name,
        n_frames,
        tuple(source_shape),
        polar_shape,
        100 * valid.mean(),
    )


def find_dicoms(src):
    """EchoNet 3D-echo DICOMs in ``src`` or its subfolders, by name, skipping ``__MACOSX``.

    Args:
        src (str or Path): Folder that holds the DICOMs, e.g. the extracted ``dataset``
            folder or a folder above it.

    Returns:
        list[Path]: The DICOMs, sorted by person and index.

    Raises:
        ValueError: If two DICOMs have the same name.
    """
    found = {}
    for path in Path(src).rglob("*.dcm"):
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        try:
            parse_name(path.name)
        except ValueError:
            continue
        if path.name in found:
            raise ValueError(f"{path.name} is in both {found[path.name].parent} and {path.parent}.")
        found[path.name] = path
    return sorted(found.values(), key=lambda p: parse_name(p.name))


def download_echo3d(destination):  # pragma: no cover
    """Download ``dataset.zip`` (1.1 GB) from the 3d-echo v1.0 release and extract it.

    Args:
        destination (str or Path): Folder to download into. Existing downloads are reused.

    Returns:
        Path: The extracted folder.
    """
    archive = download_file(DATASET_URL, Path(destination) / "dataset.zip")
    return unzip_beside(archive)


def _process_task(task):
    """Unpack a task tuple and invoke :func:`process_echo3d` in a worker process."""
    source, output, polar_shape, grid, common_grid, scanner_orientation = task
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    process_echo3d(
        source, output, polar_shape, grid, common_grid, scanner_orientation, overwrite=False
    )


def convert_echo3d(args):
    """Convert the EchoNet 3D-echo dataset into zea HDF5 files, one folder per person.

    Usage::

        zea convert echo3d <source_folder> <destination_folder> [--download]

    Args:
        args: An object with attributes:

            - src (str | Path): Folder that holds the DICOMs (also searched in subfolders),
              or the folder to download into with ``download``.
            - dst (str | Path): Destination folder.
            - download (bool, optional): Download and extract ``dataset.zip`` into ``src``
              first.
            - persons (list[str], optional): Only convert these persons, e.g. ``["A", "C"]``.
              Defaults to all.
            - no_hyperthreading (bool, optional): Run serially instead of in a process pool.
            - polar_shape (tuple, optional): ``(n_r, n_lateral_angles, n_elevation_angles)``.
              Defaults to :data:`DEFAULT_POLAR_SHAPE`.
            - grid (str, optional): ``"frustum"`` (default) or ``"common"``.
            - depth_mm, lateral_deg, elevation_deg (float, optional): The common grid.
            - native_orientation (bool, optional): Keep the orientation of the DICOM instead of
              matching the scanner display.

    Raises:
        FileExistsError: If ``dst`` holds another dataset.
        FileNotFoundError: If ``src`` holds no EchoNet 3D-echo DICOMs.
        ValueError: If ``polar_shape`` or ``grid`` is invalid.
        RuntimeError: If any file failed to convert, after the other files are written.
    """
    src, dst = Path(args.src), Path(args.dst)
    polar_shape = tuple(getattr(args, "polar_shape", None) or DEFAULT_POLAR_SHAPE)
    if len(polar_shape) != 3 or min(polar_shape) < 2:
        raise ValueError(f"polar_shape must be three sizes of at least 2, got {polar_shape}")
    grid = getattr(args, "grid", None) or "frustum"
    if grid not in ("frustum", "common"):
        raise ValueError(f"grid must be 'frustum' or 'common', got {grid!r}")
    common_grid = {
        key: float(getattr(args, key, None) or default)
        for key, default in DEFAULT_COMMON_GRID.items()
    }
    scanner_orientation = not getattr(args, "native_orientation", False)
    _import_pydicom()  # fail early, before any work

    # Refuse folders of other datasets.
    check_output_dir_ownership(dst, ECHO3D_OWNER_ID)

    if getattr(args, "download", False):
        download_echo3d(src)

    sources = find_dicoms(src)
    if not sources:
        raise FileNotFoundError(
            f"No EchoNet 3D-echo DICOMs (<person>_<index>.dcm) in {src} or its subfolders. "
            "Use --download to download the dataset."
        )
    persons = getattr(args, "persons", None)
    persons = {p.upper() for p in persons} if persons else None
    tasks = []
    for source in sources:
        person, _ = parse_name(source.name)
        if persons is not None and person not in persons:
            continue
        output = dst / person / f"{source.stem}.hdf5"
        tasks.append(
            (str(source), str(output), polar_shape, grid, common_grid, scanner_orientation)
        )
    if persons is not None:
        missing = persons - {parse_name(Path(t[0]).name)[0] for t in tasks}
        if missing:
            log.warning("No recordings found for persons: %s", ", ".join(sorted(missing)))
    if not tasks:
        log.info("No EchoNet 3D-echo files found to process.")
        return
    log.info(f"Found {len(tasks)} files to convert.")

    failures = run_conversion_tasks(
        _process_task, tasks, no_hyperthreading=getattr(args, "no_hyperthreading", False)
    )
    log.info(
        "Conversion complete. %d of %d files converted or already present in %s.",
        len(tasks) - len(failures),
        len(tasks),
        log.yellow(dst),
    )
    # Written even after failures, so that a rerun into this folder passes the ownership check.
    dst.mkdir(parents=True, exist_ok=True)
    write_dataset_card(dst, _OUTPUT_README)
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(tasks)} EchoNet 3D-echo files failed to convert: "
            f"{', '.join(Path(source).name for source in sorted(failures))}. "
            "See the errors above."
        )
