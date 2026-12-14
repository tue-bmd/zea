"""Convert the 3-D ultrasound of the STACOM 2011 motion tracking challenge to the zea format.

The `STACOM 2011 motion tracking challenge
<https://www.cardiacatlas.org/motion-tracking-2011-challenge/>`_ (MICCAI 2011) provides
cardiac MRI and 3-D ultrasound of a dynamic phantom and 15 healthy volunteers, with
MRI-derived landmarks for myocardial motion tracking. The ultrasound was recorded with a
Philips iE33 and an X3-1 matrix array as apical full volumes, each stitched from sub-volumes
over several heartbeats during a breath-hold.

This converter only takes the **3-D ultrasound**, one heartbeat per case, and writes each
case to its own zea HDF5 file. Each file holds:

* the volumes in dB with their frame timestamps (``image``),
* the same volumes resampled onto an estimated polar grid (``image_polar``),
* if ``cMAC.zip`` is extracted, the landmarks of two observers and an end-diastolic
  left-ventricle mesh (``custom/landmarks``, ``custom/mesh``).

.. admonition:: Limitations

   * The MRI sequences are not converted.
   * The landmarks come from MRI, so only three of their frames match an ultrasound
     frame (the first, end-systole and the last); ``landmarks/image_frame`` gives the
     pairing.
   * The mesh is registered from MRI, so its upper part can extend beyond the narrow
     top of the ultrasound sector.
   * The landmarks and mesh of ``v8`` are mirrored in the source data (anterior and inferior
     are swapped).

.. admonition:: License

   Open access by attribution: cite the paper below when you publish results with the data.

.. citation:: tobongomez2013benchmarking

.. rubric:: Links

* `Challenge data on the Cardiac Atlas Project
  <https://www.cardiacatlas.org/motion-tracking-2011-challenge/>`_

.. rubric:: Usage

Pass ``--download`` to download and extract the data (about 7.4 GB) into the source folder,
or extract the zips from the `challenge page
<https://www.cardiacatlas.org/motion-tracking-2011-challenge/>`_ there yourself:

.. code-block:: text

   stacom2011/            <- source folder
     phantom/3DUS/
     v1/3DUS/
     ...
     v16/3DUS/            (there is no v3)
     cMAC/GT/3DUS/        (optional: landmarks and meshes)

The output is one ``<case>.hdf5`` per case. Use ``--cases`` to download and convert only
some cases.

.. code-block:: console

   zea convert stacom2011 ./stacom2011 ./output --download
   zea convert stacom2011 ./stacom2011 ./output --download --cases v1 phantom

.. note::

   Reading the DICOM files needs ``pydicom``: ``pip install 'zea[convert]'``.
"""

from __future__ import annotations

import shutil
import tempfile
import urllib.error
import zipfile
from pathlib import Path

import numpy as np

from zea import log
from zea.data.convert.frustum import cartesian_coordinates, polar_volume, validate_existing_output
from zea.data.convert.utils import (
    check_output_dir_ownership,
    download_file,
    import_pydicom,
    run_conversion_tasks,
    unzip,
    write_dataset_card,
)
from zea.data.file import CustomElement, File
from zea.tools.fit_scan_cone import detect_frustum_parameters

# Default shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes. The
# volunteer sectors are about 125 mm deep with 0.58 mm slices, so the radial step is close to
# the slice spacing.
DEFAULT_POLAR_SHAPE = (224, 128, 128)

STACOM2011_CITATION = (
    'C. Tobon-Gomez, et al. "Benchmarking framework for myocardial tracking and deformation '
    'algorithms: An open access database" in Medical Image Analysis, vol. 17, no. 6, '
    "pp. 632-648, 2013. https://doi.org/10.1016/j.media.2013.03.008"
)

STACOM2011_LICENSE = (
    "Open access by attribution: cite Tobon-Gomez et al. 2013 "
    "(https://www.cardiacatlas.org/motion-tracking-2011-challenge/)"
)

# Ownership marker of converted folders. Not a Hub repository.
STACOM2011_OWNER_ID = "local/stacom2011"
_OUTPUT_README = f"""\
---
zea_repo_id: {STACOM2011_OWNER_ID}
---

# STACOM 2011 motion tracking challenge, 3-D ultrasound (converted with zea)

Converted with `zea convert stacom2011`. License: {STACOM2011_LICENSE}.
"""

# End-systolic frames from the challenge readme (cMAC/instructions.pdf), per case:
# (landmark frame, image frame). The data does not mark end-systole. The landmarks follow the
# 3-D tagged MRI frames, so the two numbers differ. The final frames are taken from the data.
ES_FRAMES = {
    "phantom": (10, 5),
    "v1": (10, 6),
    "v2": (10, 8),
    "v4": (10, 6),
    "v5": (10, 7),
    "v6": (10, 5),
    "v7": (11, 6),
    "v8": (10, 5),
    "v9": (10, 5),
    "v10": (10, 6),
    "v11": (11, 6),
    "v12": (10, 5),
    "v13": (10, 6),
    "v14": (11, 7),
    "v15": (8, 6),
    "v16": (9, 5),
}
CASES = tuple(ES_FRAMES)

OBSERVERS = ("obs1", "obs2")

# Landmarks excluded from evaluation, per case, as (observer index, landmark index), both
# zero-based, from the table in the challenge readme. Only observer 2 has exclusions.
EXCLUDED_LANDMARKS = {
    "v7": [(1, 1)],
    "v10": [(1, 5), (1, 9)],
    "v11": [(1, 5)],
    "v12": [(1, 5), (1, 8)],
    "v13": [(1, 5), (1, 10)],
}

# Private Philips3D tags of the 3DDCM files: number of slices and slice spacing (cm).
_PHILIPS3D_CREATOR = "Philips3D"
_TAG_NUM_SLICES = (0x3001, 0x1001)
_TAG_SLICE_SPACING = (0x3001, 0x1003)
_DICOM_UNIT_CM = 3

CHALLENGE_URL = "https://www.cardiacatlas.org/motion-tracking-2011-challenge/"
DOWNLOAD_URL = "https://www.cardiacatlas.org/share/download.php?id={id}&token={token}&download"
GROUND_TRUTH = "cMAC"

# Download links of the challenge page, per extracted folder: (zip name, file id, token).
DOWNLOADS = {
    "phantom": ("phantom.zip", 117, "RDlkUdkouRhKKlWoEJqOFa74NqISh1pp"),
    "v1": ("v1.zip", 118, "90lrFqyfrsJ3xPSntyL9wnMCL76NrhZW"),
    "v2": ("v2.zip", 119, "dtuvGvKmCD1PdIMoc07qbIkCnQUXKbx5"),
    "v4": ("v4.zip", 120, "NiH2rYuGBUPOSLTF0eSJp8PCwzIi0zpE"),
    "v5": ("v5.zip", 121, "a2XtYXJRBFclRPzP4gjj1lyzZVCwmVMT"),
    "v6": ("v6.zip", 122, "ri6AHNotYbdMQARBFQpS9FLbCS7IESV7"),
    "v7": ("v7.zip", 123, "4BCAmsaWlwouxndQvovP4cyH2t8xV3Qk"),
    "v8": ("v8.zip", 124, "H4XCAlC7oXIuPCu8q2xOa3BDCjWFrghX"),
    "v9": ("v9.zip", 125, "2vojC7hH44ujHDSd6vBsA58otSWgMHQY"),
    "v10": ("v10.zip", 126, "Kf7V5f88LSKBf0aIOPgwRQl7rJtZRqzv"),
    "v11": ("v11.zip", 127, "gYNSU1MdJm9rLYVK2JEJOok7nlgoqx63"),
    "v12": ("v12.zip", 128, "ZKcY42rDUsbnCGQsNDKphR0FPiSHb6uj"),
    "v13": ("v13.zip", 129, "7Aob1ZlcXLpT7eKJFeHuJV4dZsJhbome"),
    "v14": ("v14.zip", 130, "IrXJQUVm15x4LiJ2pI0Wet8QuYGH725l"),
    "v15": ("v15.zip", 131, "yO5EojCxAYkSIBXb9Y0nryBb2Ux3UEWp"),
    "v16": ("v16.zip", 132, "VXUg7uGf1OSoUsUevmM7B4HUaFODypo2"),
    GROUND_TRUTH: ("cMAC.zip", 116, "v16p2vUzFJeqOpTAoHaTswnvykG6gomm"),
}
# The server answers a link with an outdated id or token with 403 Forbidden.
_STALE_LINK_STATUS = (403, 404, 410)


class StaleDownloadLinkError(RuntimeError):
    """A download link of :data:`DOWNLOADS` no longer serves its zip and needs updating."""


def download_url(folder):
    """Return the download URL of the zip that extracts to ``folder`` (a case or ``cMAC``)."""
    _, file_id, token = DOWNLOADS[folder]
    return DOWNLOAD_URL.format(id=file_id, token=token)


def _stale_link_error(folder, reason):
    zip_name, file_id, _ = DOWNLOADS[folder]
    return StaleDownloadLinkError(
        f"The download link of {zip_name} (id={file_id}) needs updating: {reason}. The "
        f"organisers have probably uploaded the file again. Copy its new id and token from "
        f"{CHALLENGE_URL} into zea.data.convert.stacom2011.DOWNLOADS, or download and extract "
        "the zip yourself."
    )


def _is_extracted(src, folder):
    if folder == GROUND_TRUTH:
        return (Path(src) / GROUND_TRUTH / "GT" / "3DUS").is_dir()
    return (Path(src) / folder / "3DUS").is_dir()


def download_stacom2011(destination, cases=None, ground_truth=True):
    """Download and extract the STACOM 2011 zips into ``destination``.

    Each zip extracts to its own folder (``v1/``, ``cMAC/``, ...). Folders that already
    exist are not downloaded again, and each zip is deleted once it is extracted. A link that
    no longer serves its zip raises :class:`StaleDownloadLinkError`, which says that the link
    in :data:`DOWNLOADS` needs updating.

    Args:
        destination (str or Path): Source folder of the conversion.
        cases (list[str], optional): Cases to download. Defaults to all of :data:`CASES`.
        ground_truth (bool, optional): Also download the ground truth (``cMAC.zip``).
            Defaults to True.

    Returns:
        Path: ``destination``.

    Raises:
        StaleDownloadLinkError: If a link answers with 403, 404 or 410, or serves something
            other than a zip.
        FileExistsError: If a folder to download already exists but is incomplete.
    """
    destination = Path(destination)
    folders = list(cases or CASES) + ([GROUND_TRUTH] if ground_truth else [])
    for folder in folders:
        if _is_extracted(destination, folder):
            log.info("%s is already extracted in %s. Skipping download.", folder, destination)
            continue
        if (destination / folder).exists():
            raise FileExistsError(
                f"{destination / folder} exists but is incomplete. Move or delete it and run "
                "--download again, or extract the missing files yourself."
            )
        archive = destination / DOWNLOADS[folder][0]
        try:
            download_file(download_url(folder), archive)
        except urllib.error.HTTPError as exc:
            if exc.code in _STALE_LINK_STATUS:
                raise _stale_link_error(folder, f"the server answered {exc.code}") from exc
            raise
        if not zipfile.is_zipfile(archive):
            archive.unlink()
            raise _stale_link_error(folder, "the server did not send a zip file")
        try:
            _extract(archive, destination, folder)
        except StaleDownloadLinkError:
            archive.unlink()  # the zip of another file
            raise
        archive.unlink()
    return destination


def _extract(archive, destination, folder):
    """Extract ``archive`` into ``destination/<folder>``, through a temporary folder so that
    an interrupted extraction leaves no partial case folder. Skips the ``__MACOSX`` folder."""
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{folder}_", dir=destination))
    try:
        unzip(archive, tmp_dir)
        extracted = tmp_dir / folder
        if not extracted.is_dir():
            ignored = ("__MACOSX", ".fully_unzipped")  # the latter is written by unzip
            found = sorted(p.name for p in tmp_dir.iterdir() if p.name not in ignored)
            raise _stale_link_error(folder, f"the zip holds {found}, not a {folder} folder")
        extracted.rename(destination / folder)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_download_links(folders=None, timeout=60):
    """Check that the links of :data:`DOWNLOADS` still serve their zips.

    Reads only the first bytes of each file.

    Args:
        folders (list[str], optional): Entries of :data:`DOWNLOADS` to check. Defaults to all.
        timeout (float, optional): Timeout per request in seconds.

    Raises:
        StaleDownloadLinkError: For the first link that needs updating.
    """
    import urllib.request

    for folder in folders or DOWNLOADS:
        zip_name = DOWNLOADS[folder][0]
        request = urllib.request.Request(
            download_url(folder), headers={"Range": "bytes=0-3", "User-Agent": "zea"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                disposition = response.headers.get("Content-Disposition", "")
                magic = response.read(4)
        except urllib.error.HTTPError as exc:
            if exc.code in _STALE_LINK_STATUS:
                raise _stale_link_error(folder, f"the server answered {exc.code}") from exc
            raise
        if magic != b"PK\x03\x04" or zip_name.lower() not in disposition.lower():
            raise _stale_link_error(folder, f"the server did not send {zip_name}")


def to_zea_orientation(volumes, spacing):
    """Reorder DICOM volumes ``(frame, slice, row, column)`` to ``(frame, z, x, y)``.

    ``x`` runs along the DICOM columns and ``y`` along the rows. Keeping the rows as ``x``
    would mirror the heart.

    Args:
        volumes (np.ndarray): ``(n_frames, n_slices, n_rows, n_columns)`` volumes.
        spacing: Voxel size along ``(slice, row, column)``.

    Returns:
        tuple: ``(volumes, spacing)``, the volumes ``(n_frames, z, x, y)`` and the voxel size
        along ``(z, x, y)``.
    """
    volumes = np.ascontiguousarray(np.swapaxes(volumes, 2, 3))
    spacing = np.asarray(spacing)[[0, 2, 1]]
    return volumes, spacing


def find_us_dicom(case_dir):
    """Return the 3DUS DICOM file of a case folder.

    The file name differs per case (``IM_0001`` for the volunteers, ``IM_0016`` for the
    phantom), so this takes the only file in ``<case>/3DUS`` that is not hidden.

    Args:
        case_dir (str or Path): Case folder, e.g. ``stacom2011/v1``.

    Returns:
        Path: The DICOM file.

    Raises:
        FileNotFoundError: If there is not exactly one candidate file.
    """
    us_dir = Path(case_dir) / "3DUS"
    candidates = sorted(p for p in us_dir.glob("*") if p.is_file() and not p.name.startswith("."))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one 3DUS DICOM file in {us_dir}, found {[p.name for p in candidates]}."
        )
    return candidates[0]


def read_us_dicom(path):
    """Read a Philips iE33 3DDCM sequence.

    The file holds uncompressed 8-bit Cartesian volumes stored ``(frame, slice, row,
    column)``, with the probe apex towards slice 0. The slice count and slice spacing are in
    the private ``Philips3D`` tags ``(3001,1001)`` and ``(3001,1003)``, and all spacings are
    in cm.

    Args:
        path (str or Path): Path to the DICOM file.

    Returns:
        tuple: ``(volumes, spacing, frame_time)``, where

        - ``volumes``: uint8 array ``(n_frames, n_slices, n_rows, n_columns)``, with the
          probe apex towards slice 0.
        - ``spacing``: voxel size along ``(slice, row, column)`` in metres.
        - ``frame_time``: time between frames in seconds.

    Raises:
        ValueError: If the file is not an 8-bit Philips 3D sequence with spacings in cm.
    """
    pydicom = import_pydicom("STACOM 2011")
    ds = pydicom.dcmread(str(path))

    block = ds.private_block(_TAG_NUM_SLICES[0], _PHILIPS3D_CREATOR)
    n_slices = int(block[_TAG_NUM_SLICES[1] & 0xFF].value)
    slice_spacing_cm = float(block[_TAG_SLICE_SPACING[1] & 0xFF].value)
    if int(ds.BitsAllocated) != 8 or int(ds.SamplesPerPixel) != 1:
        raise ValueError(f"{path}: expected 8-bit grayscale volumes.")
    units = (int(ds.PhysicalUnitsXDirection), int(ds.PhysicalUnitsYDirection))
    if units != (_DICOM_UNIT_CM, _DICOM_UNIT_CM):
        raise ValueError(f"{path}: expected pixel spacing in cm, got DICOM unit codes {units}.")

    shape = (int(ds.NumberOfFrames), n_slices, int(ds.Rows), int(ds.Columns))
    # The pixel data is uncompressed and holds whole volumes, so pydicom's pixel_array
    # (which would read the slices as frames) is not used.
    pixels = np.frombuffer(ds.PixelData, dtype=np.uint8)
    if pixels.size != np.prod(shape):
        raise ValueError(
            f"{path}: pixel data has {pixels.size} bytes, expected {np.prod(shape)} for "
            f"{shape} (frames, slices, rows, columns)."
        )
    spacing_cm = (slice_spacing_cm, float(ds.PhysicalDeltaY), float(ds.PhysicalDeltaX))
    spacing = np.array(spacing_cm, dtype=np.float64) * 1e-2
    frame_time = float(ds.FrameTime) * 1e-3  # ms -> s
    return pixels.reshape(shape), spacing, frame_time


def read_vtk_points(path):
    """Read the points (and triangles, if any) of an ASCII legacy VTK POLYDATA file.

    Args:
        path (str or Path): Path to the ``.vtk`` file.

    Returns:
        Tuple of the ``(n, 3)`` float64 points and the ``(m, 3)`` int32 triangles, or None
        if the file has no polygons.

    Raises:
        ValueError: If the file is not ASCII or has polygons that are not triangles.
    """
    tokens = Path(path).read_text().split()
    if "ASCII" not in tokens[:12]:
        raise ValueError(f"{path}: only ASCII VTK files are supported.")
    i = tokens.index("POINTS")
    n_points = int(tokens[i + 1])
    points = np.array(tokens[i + 3 : i + 3 + 3 * n_points], dtype=np.float64).reshape(-1, 3)

    if "POLYGONS" not in tokens:
        return points, None
    i = tokens.index("POLYGONS")
    n_polygons, size = int(tokens[i + 1]), int(tokens[i + 2])
    cells = np.array(tokens[i + 3 : i + 3 + size], dtype=np.int64)
    if size != 4 * n_polygons or np.any(cells[::4] != 3):
        raise ValueError(f"{path}: only triangle meshes are supported.")
    faces = cells.reshape(n_polygons, 4)[:, 1:].astype(np.int32)
    return points, faces


def vtk_mm_to_zea(points_mm, n_slices, apex, spacing):
    """Map ground-truth points from the challenge VTK frame to the zea frame of ``image``.

    The VTK copies of the volumes have ``x`` along the DICOM rows, ``y`` along the columns
    and ``z`` along the slices in reverse, with the origin at the first voxel and units of mm.
    ``image`` has ``x`` along the columns and ``y`` along the rows
    (:func:`to_zea_orientation`).

    Args:
        points_mm (np.ndarray): ``(..., 3)`` VTK positions in mm.
        n_slices (int): Number of DICOM slices.
        apex: Apex as a fractional ``(z, x, y)`` voxel index into ``image``.
        spacing: Voxel size along ``(z, x, y)`` in metres.

    Returns:
        np.ndarray: ``(..., 3)`` float32 ``[x, y, z]`` positions in metres with the apex at
        the origin.
    """
    points = np.asarray(points_mm, dtype=np.float64) * 1e-3
    apex = np.asarray(apex, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    x = points[..., 1] - apex[1] * spacing[1]
    y = points[..., 0] - apex[2] * spacing[2]
    z = (n_slices - 1 - apex[0]) * spacing[0] - points[..., 2]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def find_ground_truth(src):
    """Return the ``GT/3DUS`` folder under ``src``, or None.

    Looks for ``src/cMAC/GT/3DUS`` (the extracted ``cMAC.zip``) and ``src/GT/3DUS``.
    """
    for candidate in (Path(src) / "cMAC" / "GT" / "3DUS", Path(src) / "GT" / "3DUS"):
        if candidate.is_dir():
            return candidate
    return None


def validate_existing_ground_truth(output_path, gt_case_dir):
    """Raise if an existing output lacks ground truth that ``gt_case_dir`` now provides.

    Without this, extracting ``cMAC.zip`` after a first conversion and rerunning would skip
    every case and silently add no landmarks or mesh.
    """
    available = []
    if (gt_case_dir / "LMKS" / "VTK_COORDINATES").is_dir():
        available.append("landmarks")
    if len(list((gt_case_dir / "MESH" / "VTK_COORDINATES").glob("*.vtk"))) == 1:
        available.append("mesh")
    with File(output_path, "r") as existing:
        missing = [group for group in available if f"custom/{group}" not in existing]
    if missing:
        raise ValueError(
            f"Existing output {output_path} has no {' or '.join(missing)}, but ground truth "
            f"for it is now available in {gt_case_dir}. Delete the file or use a new output "
            "directory to convert it with the ground truth."
        )


def ground_truth_elements(gt_case_dir, case, n_slices, apex, spacing, n_image_frames):
    """Read the 3DUS landmarks and mesh of one case into custom elements.

    The ground truth was not drawn on the ultrasound. Two observers tracked 12 landmarks
    (8 in the phantom), one per wall (anterior, lateral, posterior, septal) at three levels
    (basal, mid, apical), through the 3-D tagged MRI, and a left-ventricle mesh was segmented
    on the end-diastolic SSFP MRI. Both were registered to the ultrasound with a point-based
    similarity transform. The landmarks therefore follow the tagged MRI time axis (e.g. 23
    frames for ``v1``, against 14 ultrasound frames); the challenge only compared them with
    the ultrasound at the first frame, end-systole and the final frame
    (:data:`ES_FRAMES`; the final frames are the last of each sequence).

    The points are read from ``VTK_COORDINATES``: millimetres in the frame of the VTK copies
    of the volumes (``3DUS/VTK``), which store the slice axis reversed. They are mapped to the
    frame of ``image`` with :func:`vtk_mm_to_zea`. The elements are:

    * ``landmarks/positions``: ``(observer, landmark frame, landmark, 3)`` positions.
    * ``landmarks/image_frame``: the matching ``image`` frame of every landmark frame, or -1.
    * ``landmarks/excluded``: ``(observer, landmark)`` flags of the landmarks the challenge
      excluded for inter-observer disagreement.
    * ``landmarks/observers``: the observer names.
    * ``mesh/vertices`` and ``mesh/faces``: the end-diastolic left-ventricle mesh.

    Args:
        gt_case_dir (Path): ``GT/3DUS/<case>`` folder.
        case (str): Case name, e.g. ``"v1"``.
        n_slices (int): Number of DICOM slices.
        apex: Apex as a fractional ``(z, x, y)`` voxel index into ``image``.
        spacing: Voxel size along ``(z, x, y)`` in metres.
        n_image_frames (int): Number of ``image`` frames.

    Returns:
        list[CustomElement]: The ``landmarks`` and ``mesh`` elements (empty if neither exists).
    """
    custom = []
    landmark_dir = gt_case_dir / "LMKS" / "VTK_COORDINATES"
    if landmark_dir.is_dir():
        per_observer = []
        for observer in OBSERVERS:
            files = sorted(landmark_dir.glob(f"{observer}_groundTruth*.vtk"))
            if not files:
                raise FileNotFoundError(f"No {observer} landmarks in {landmark_dir}.")
            per_observer.append(np.stack([read_vtk_points(f)[0] for f in files]))
        if len({p.shape for p in per_observer}) != 1:
            raise ValueError(
                f"{landmark_dir}: the observers have different landmark frame counts or "
                f"landmark numbers: {[p.shape for p in per_observer]}."
            )
        positions = vtk_mm_to_zea(np.stack(per_observer), n_slices, apex, spacing)
        _, n_landmark_frames, n_landmarks, _ = positions.shape

        landmark_es, image_es = ES_FRAMES[case]
        image_frame = np.full(n_landmark_frames, -1, dtype=np.int32)
        # First, end-systolic and final frames, as compared in the challenge
        pairs = ((0, 0), (landmark_es, image_es), (n_landmark_frames - 1, n_image_frames - 1))
        for landmark_frame, frame in pairs:
            if landmark_frame < n_landmark_frames and frame < n_image_frames:
                image_frame[landmark_frame] = frame

        excluded = np.zeros((len(OBSERVERS), n_landmarks), dtype=bool)
        for observer, landmark in EXCLUDED_LANDMARKS.get(case, []):
            if landmark < n_landmarks:
                excluded[observer, landmark] = True

        custom += [
            CustomElement(
                name="positions",
                data=positions,
                description=(
                    "Landmark positions [x, y, z] in the frame of image, shape (observer, "
                    "landmark frame, landmark, 3). Tracked by two observers in 3-D tagged MRI "
                    "and registered to this sequence, so the landmark frames follow the tagged "
                    "MRI, not image. See image_frame."
                ),
                unit="m",
                group_name="landmarks",
            ),
            CustomElement(
                name="image_frame",
                data=image_frame,
                description=(
                    "For every landmark frame, the image frame it was compared with in the "
                    "challenge (first frame, end-systole, final frame), or -1."
                ),
                unit="",
                group_name="landmarks",
            ),
            CustomElement(
                name="excluded",
                data=excluded,
                description=(
                    "(observer, landmark) flags of landmarks excluded from the challenge "
                    "evaluation because the observers disagreed."
                ),
                unit="",
                group_name="landmarks",
            ),
            CustomElement(
                name="observers",
                data=np.array(OBSERVERS),
                description="Observer names, along the first axis of positions.",
                unit="",
                group_name="landmarks",
            ),
        ]
    else:
        log.warning("No 3DUS landmarks for %s in %s", case, gt_case_dir)

    mesh_files = sorted((gt_case_dir / "MESH" / "VTK_COORDINATES").glob("*.vtk"))
    if len(mesh_files) == 1:
        vertices, faces = read_vtk_points(mesh_files[0])
        if faces is None:
            raise ValueError(f"{mesh_files[0]}: mesh has no triangles.")
        custom += [
            CustomElement(
                name="vertices",
                data=vtk_mm_to_zea(vertices, n_slices, apex, spacing),
                description=(
                    "Vertices [x, y, z] of the end-diastolic left-ventricle mesh, in the frame "
                    "of image. Segmented in SSFP MRI and registered to this sequence; it "
                    "matches image frame 0."
                ),
                unit="m",
                group_name="mesh",
            ),
            CustomElement(
                name="faces",
                data=faces,
                description="Triangles of the mesh, as indices into vertices.",
                unit="",
                group_name="mesh",
            ),
        ]
    else:
        log.warning("No 3DUS mesh for %s in %s", case, gt_case_dir)
    return custom


def process_stacom2011(
    case_dir,
    output_path,
    gt_dir=None,
    overwrite=False,
    polar_shape=DEFAULT_POLAR_SHAPE,
):
    """Convert the 3DUS sequence of one STACOM 2011 case to a zea HDF5 file.

    The file stores the sequence in dB as ``image`` with shape ``(n_frames, z, x, y)`` and
    frame timestamps, and, unless ``polar_shape`` is None, every frame resampled onto the
    polar grid of the estimated scan frustum as ``image_polar``, with the frustum under
    ``custom/polar_geometry``. With
    ``gt_dir``, the ground truth is added under ``custom/landmarks`` and ``custom/mesh``.
    All coordinates are ``[x, y, z]`` positions in metres with the estimated apex at the
    origin.

    Args:
        case_dir (str or Path): Case folder holding ``3DUS/``, e.g. ``stacom2011/v1``.
        output_path (str or Path): Path to the output ``.hdf5`` file.
        gt_dir (str or Path, optional): ``GT/3DUS`` folder of the extracted ``cMAC.zip``.
        overwrite (bool, optional): Whether to overwrite an existing output file.
            Defaults to False.
        polar_shape (tuple or None, optional): Shape
            ``(n_r, n_lateral_angles, n_elevation_angles)`` of the polar volumes, or None to
            store only the Cartesian volumes.

    Raises:
        ValueError: If the DICOM is not as expected, the scan frustum cannot be detected, or
            an existing output does not match the requested polar mode and shape or lacks
            ground truth that ``gt_dir`` provides.
    """
    case_dir = Path(case_dir)
    output_path = Path(output_path)
    case = case_dir.name

    # With overwrite, File.create replaces the existing file only once the new one is written.
    if output_path.exists() and not overwrite:
        validate_existing_output(output_path, polar_shape)
        if gt_dir is not None and (Path(gt_dir) / case).is_dir():
            validate_existing_ground_truth(output_path, Path(gt_dir) / case)
        log.info("Output file %s already exists. Skipping.", log.yellow(output_path))
        return

    volumes, spacing, frame_time = read_us_dicom(find_us_dicom(case_dir))
    volumes, spacing = to_zea_orientation(volumes, spacing)
    n_frames, n_slices = volumes.shape[:2]
    # The sector is the same in every frame; the union is robust to dark frames.
    frustum = detect_frustum_parameters((volumes > 0).any(axis=0), spacing=spacing)
    log.debug("%s: detected scan frustum %s", case, frustum)

    # Display intensities [0, 255] to dB [-60, 0]. The background is 0, so it maps to -60 dB.
    volumes_db = volumes.astype(np.float32) * np.float32(60.0 / 255.0) - np.float32(60.0)

    coordinates = cartesian_coordinates(volumes.shape[1:], frustum["apex"], spacing)
    timestamps = (np.arange(n_frames) * frame_time).astype(np.float32)
    data = {
        "image": {
            "values": volumes_db,
            "coordinates": coordinates,
            "timestamps": timestamps,
            "start_time_offset": np.float32(0.0),
        }
    }

    custom = []
    if polar_shape is not None:
        polar_frames = []
        for frame in volumes_db:
            image_polar, custom = polar_volume(frame, frustum, polar_shape, spacing, case)
            polar_frames.append(image_polar["values"][0])
        image_polar["values"] = np.stack(polar_frames)
        data["image_polar"] = image_polar
    del volumes_db

    labels = np.full(n_frames, "", dtype="<U2")
    labels[0] = "ED"
    image_es = ES_FRAMES[case][1]
    if image_es < n_frames:
        labels[image_es] = "ES"
    if gt_dir is not None and (Path(gt_dir) / case).is_dir():
        custom += ground_truth_elements(
            Path(gt_dir) / case, case, n_slices, frustum["apex"], spacing, n_frames
        )
    elif gt_dir is not None:
        log.warning("No 3DUS ground truth for %s in %s", case, gt_dir)

    is_phantom = case == "phantom"
    polar_note = ", with a polar resampling on an estimated scan frustum" if polar_shape else ""
    File.create(
        path=output_path,
        data=data,
        metadata={
            "subject": {"id": case, "type": "phantom" if is_phantom else "human"},
            "credit": STACOM2011_CITATION,
            "annotations": {"anatomy": "heart", "label": labels},
        },
        probe={"name": "Philips X3-1", "type": "matrix"},
        us_machine="Philips iE33",
        description=(
            f"STACOM 2011 motion tracking challenge - {case} - 3-D echocardiographic sequence "
            f"converted to zea format{polar_note}. Voxel spacing: {spacing.tolist()} m. "
            f"License: {STACOM2011_LICENSE}. Citation: {STACOM2011_CITATION}"
        ),
        custom=custom,
        overwrite=overwrite,
        # image_polar is not a built-in data field, which File.create warns about.
        ignore_warnings=polar_shape is not None,
    )


def _process_task(task):
    """Unpack a task tuple and invoke :func:`process_stacom2011` in a worker process."""
    case_dir, output, gt_dir, polar_shape = task
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    process_stacom2011(case_dir, output, gt_dir, overwrite=False, polar_shape=polar_shape)


def convert_stacom2011(args):
    """Convert the STACOM 2011 3DUS sequences into zea HDF5 files, one per case.

    Usage::

        zea convert stacom2011 <stacom2011_folder> <destination_folder> [--download]

    Args:
        args: An object with attributes:

            - src (str | Path): Folder with the extracted case folders (``phantom``, ``v1``,
              ...) and, optionally, the extracted ``cMAC`` ground-truth folder, or the
              folder to download into with ``download``.
            - dst (str | Path): Destination folder. Files are written as ``<dst>/<case>.hdf5``.
            - download (bool, optional): Download and extract the zips into ``src`` first
              (:func:`download_stacom2011`): the requested cases, or all, and the ground
              truth.
            - cases (list[str], optional): Only convert these cases, e.g. ``["v1",
              "phantom"]``. Defaults to all found.
            - no_hyperthreading (bool, optional): Run serially instead of in a process pool.
            - polar_shape (tuple, optional): Shape
              ``(n_r, n_lateral_angles, n_elevation_angles)`` of the polar volumes. Defaults
              to :data:`DEFAULT_POLAR_SHAPE`.
            - no_polar (bool, optional): Store only the Cartesian volumes.

    Raises:
        FileExistsError: If ``dst`` holds another dataset.
        FileNotFoundError: If ``src`` holds no case folders, or none of the requested cases.
        StaleDownloadLinkError: If a download link needs updating.
        ValueError: If ``polar_shape`` is invalid or a requested case is unknown.
        RuntimeError: If any case failed to convert, after the other cases are written.
    """
    src = Path(args.src)
    dst = Path(args.dst)
    if getattr(args, "no_polar", False):
        polar_shape = None
    else:
        polar_shape = tuple(getattr(args, "polar_shape", DEFAULT_POLAR_SHAPE))
        if len(polar_shape) != 3 or min(polar_shape) < 2:
            raise ValueError(f"polar_shape must be three sizes of at least 2, got {polar_shape}")

    requested = getattr(args, "cases", None)
    if requested:
        unknown = sorted(set(requested) - set(CASES))
        if unknown:
            raise ValueError(f"Unknown cases {unknown}; the cases are {', '.join(CASES)}.")

    check_output_dir_ownership(dst, STACOM2011_OWNER_ID)

    if getattr(args, "download", False):
        src.mkdir(parents=True, exist_ok=True)
        download_stacom2011(src, cases=requested)

    found = [case for case in CASES if (src / case / "3DUS").is_dir()]
    cases = [case for case in found if not requested or case in requested]
    if not cases:
        wanted = f" for the requested cases ({', '.join(requested)})" if requested else ""
        raise FileNotFoundError(
            f"No case folders with a 3DUS folder in {src}{wanted}. Use --download, or extract "
            "phantom.zip and v*.zip into it, so that it holds e.g. v1/3DUS/IM_0001."
        )
    missing = sorted(set(requested or []) - set(found))
    if missing:
        log.warning("No 3DUS folder found for cases: %s", ", ".join(missing))

    gt_dir = find_ground_truth(src)
    if gt_dir is None:
        log.warning(
            "No ground truth in %s (cMAC/GT/3DUS). Extract cMAC.zip into it to add the "
            "landmarks and meshes; converting the images only.",
            src,
        )

    tasks = [
        (str(src / case), str(dst / f"{case}.hdf5"), gt_dir and str(gt_dir), polar_shape)
        for case in cases
    ]
    log.info(f"Found {len(tasks)} cases to convert.")

    failures = run_conversion_tasks(
        _process_task, tasks, no_hyperthreading=getattr(args, "no_hyperthreading", False)
    )
    log.info(
        "Conversion complete. %d of %d cases converted or already present in %s.",
        len(tasks) - len(failures),
        len(tasks),
        log.yellow(dst),
    )
    # Written even after failures, so that a rerun into this folder passes the ownership check.
    dst.mkdir(parents=True, exist_ok=True)
    write_dataset_card(dst, _OUTPUT_README)
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(tasks)} STACOM 2011 cases failed to convert: "
            f"{', '.join(Path(source).name for source in sorted(failures))}. "
            "See the errors above."
        )
