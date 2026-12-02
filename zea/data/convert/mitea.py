"""Convert the MITEA dataset to the zea format.

.. note::

   Requires SimpleITK: ``pip install SimpleITK``.

MITEA contains 3-D transthoracic echocardiography volumes of 134 subjects (82 controls and
52 patients), with left-ventricle labels derived from cardiac magnetic resonance imaging of
the same subjects. Every subject has two scans (scan and rescan), each at end-diastole (ED)
and end-systole (ES), so the dataset holds 536 volumes. All volumes were acquired with a
Siemens ACUSON SC2000 and a 4Z1c matrix array, and reconstructed by the data contributors
into Cartesian volumes with 1 mm isotropic voxels and zeros outside the pyramidal sector.

The data is not downloaded by this script. Request access on the
`MITEA page <https://www.cardiacatlas.org/mitea/>`_ of the Cardiac Atlas Project, extract
the archive and point ``src`` to the ``mitea`` folder that holds ``images/``, ``labels/``
and ``demographics.csv``.

Each converted file holds the Cartesian volume (``image``) and the same volume resampled
onto a polar ``(radius, lateral angle, elevation angle)`` grid (``image_polar``), which can be
scan converted back with :func:`zea.display.scan_convert_3d`. MITEA does not include the acquisition geometry,
so the scan frustum is estimated from every volume with
:func:`zea.tools.fit_scan_cone.detect_frustum_parameters`, as for CETUS
(:mod:`zea.data.convert.cetus`). All MITEA sectors are pyramids. Pass ``--no-polar`` to store
only the Cartesian volumes.

The output folder gets a ``README.md`` that marks it as a local MITEA folder
(``zea_repo_id: local/mitea``), so other converters refuse to write into it or upload it.

The raw volumes are stored with the depth axis last. The converter moves it to the front, so
``image`` is indexed ``(z, x, y)`` like the other 3-D zea datasets. The labels
(1 = myocardium, 2 = cavity) are stored as a multi-label segmentation with channels
``["myocardium", "cavity"]``. They come from CMR and are not clipped to the imaging sector,
so part of a label can lie in the background outside the sector.

MITEA does not publish the subject IDs of its train/test split, so the converted files are
not split: each subject gets its own folder.

.. admonition:: License

   The MITEA dataset is provided by the University of Auckland under a non-commercial license
   (CC BY-NC-SA 4.0) for research purposes, after registration. It may not be redistributed
   without consent of the data contributors, so do not share the converted files publicly.

.. citation:: zhao2023mitea

.. rubric:: Links

* `MITEA on the Cardiac Atlas Project <https://www.cardiacatlas.org/mitea/>`_
* `Paper <https://doi.org/10.3389/fcvm.2022.1016703>`_

.. rubric:: Usage

.. code-block:: console

   zea convert mitea ./mitea ./output

"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from zea import log
from zea.data.convert.frustum import cartesian_coordinates, polar_volume, validate_existing_output
from zea.data.convert.utils import (
    check_output_dir_ownership,
    run_conversion_tasks,
    sitk_load,
    write_dataset_card,
)
from zea.data.file import File
from zea.tools.fit_scan_cone import detect_frustum_parameters

# Default shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volume. The sectors
# are 100 to 160 mm deep, so the radial step is 0.6 to 1 mm, close to the 1 mm voxel size.
DEFAULT_POLAR_SHAPE = (160, 128, 128)

MITEA_CITATION = (
    'D. Zhao, et al. "MITEA: A dataset for machine learning segmentation of the left '
    "ventricle in 3D echocardiography using subject-specific labels from cardiac magnetic "
    'resonance imaging" in Frontiers in Cardiovascular Medicine, vol. 9, 1016703, 2023. '
    "https://doi.org/10.3389/fcvm.2022.1016703"
)

MITEA_LICENSE = (
    "CC BY-NC-SA 4.0, research use only, no redistribution without consent of the data "
    "contributors (https://www.cardiacatlas.org/mitea/)"
)

# Label values in the MITEA label volumes, in the order of the segmentation channels.
MITEA_SEG_LABELS = {"myocardium": 1, "cavity": 2}

# Ownership marker of converted MITEA folders. Not a Hub repository: MITEA may not be uploaded.
MITEA_OWNER_ID = "local/mitea"
_OUTPUT_README = f"""\
---
zea_repo_id: {MITEA_OWNER_ID}
---

# MITEA (converted with zea)

Converted with `zea convert mitea`. License: {MITEA_LICENSE}.
Do not upload or share these files publicly.
"""

# The raw volumes are stored (x, y, depth) in NumPy order; this moves depth to the front.
_DEPTH_FIRST = (2, 0, 1)


def parse_name(name):
    """Split a MITEA file name into subject, scan and time point.

    Args:
        name (str): File name such as ``"MITEA_001_scan1_ED.nii.gz"``.

    Returns:
        tuple: ``(subject, scan, time_point)``, e.g. ``("MITEA_001", "scan1", "ED")``.

    Raises:
        ValueError: If the name does not follow the MITEA pattern.
    """
    stem = name.removesuffix(".nii.gz")
    parts = stem.split("_")
    if len(parts) != 4 or parts[0] != "MITEA" or parts[3] not in ("ED", "ES"):
        raise ValueError(f"Not a MITEA volume name: {name}")
    return f"{parts[0]}_{parts[1]}", parts[2], parts[3]


def read_demographics(path):
    """Read ``demographics.csv`` into a dict keyed by MITEA subject ID.

    Args:
        path (str or Path): Path to ``demographics.csv``.

    Returns:
        dict: Subject ID -> row (dict of column name -> string). Empty if the file is missing.
    """
    path = Path(path)
    if not path.exists():
        log.warning("No demographics file at %s; subject metadata is left out.", path)
        return {}
    with open(path, newline="") as f:
        return {row["mitea_id"]: row for row in csv.DictReader(f)}


def _subject_metadata(subject, demographics):
    """``metadata/subject`` and the text report for one subject."""
    row = demographics.get(subject, {})
    meta = {"id": subject, "type": "human"}
    if row.get("sex"):
        meta["sex"] = row["sex"]
    if row.get("age"):
        meta["age"] = np.uint8(min(int(float(row["age"])), 255))
    if row.get("weight_kg"):
        meta["weight"] = np.float32(row["weight_kg"])
    report = ", ".join(
        f"{key}: {row[key]}" for key in ("category", "image_quality", "height_cm") if row.get(key)
    )
    return meta, row.get("image_quality"), report


def process_mitea(
    source_path,
    output_path,
    demographics=None,
    overwrite=False,
    polar_shape=DEFAULT_POLAR_SHAPE,
):
    """Convert a single MITEA volume and its label to a zea HDF5 file.

    The file stores the B-mode volume in dB as ``image`` with shape ``(1, z, x, y)``, the
    labels as ``segmentation`` with shape ``(1, z, x, y, 2)`` and, unless ``polar_shape`` is
    None, the volume resampled onto the polar grid of its estimated scan frustum as
    ``image_polar``, with the frustum under ``custom/polar_geometry`` (see
    :func:`zea.data.convert.cetus.process_cetus`). All coordinates are ``[x, y, z]``
    positions in metres with the estimated apex at the origin.

    Args:
        source_path (str or Path): Path to ``images/<name>.nii.gz``. The label is read from
            ``labels/<name>.nii.gz`` next to the ``images`` folder, if it exists.
        output_path (str or Path): Path to the output ``.hdf5`` file.
        demographics (dict, optional): Output of :func:`read_demographics`.
        overwrite (bool, optional): Whether to overwrite an existing output file.
            Defaults to False.
        polar_shape (tuple or None, optional): Shape
            ``(n_r, n_lateral_angles, n_elevation_angles)`` of the polar volume, or None to
            store only the Cartesian volume.

    Raises:
        ValueError: If the scan frustum cannot be detected, the label does not match the
            volume, or an existing output does not match the requested polar mode and shape.
    """
    source_path = Path(source_path)
    output_path = Path(output_path)
    demographics = demographics or {}

    # With overwrite, File.create replaces the existing file only once the new one is written.
    if output_path.exists() and not overwrite:
        validate_existing_output(output_path, polar_shape)
        log.info("Output file %s already exists. Skipping.", log.yellow(output_path))
        return

    subject, scan, time_point = parse_name(source_path.name)

    volume, metadata = sitk_load(source_path)
    volume = np.ascontiguousarray(np.transpose(volume, _DEPTH_FIRST))
    # SimpleITK reports NIfTI spacing in mm, in image (x, y, z) order: the reverse of the
    # NumPy axes before the transpose.
    spacing_mm = np.array(metadata["spacing"][::-1], dtype=np.float64)[list(_DEPTH_FIRST)]
    voxel_spacing = spacing_mm * 1e-3

    # Display intensities [0, 255] to dB [-60, 0], as for CETUS. The background is 0, so it
    # maps to -60 dB.
    volume_db = volume.astype(np.float32) * np.float32(60.0 / 255.0) - np.float32(60.0)

    frustum = detect_frustum_parameters(volume > 0, spacing=voxel_spacing)
    log.debug("%s: detected scan frustum %s", source_path.name, frustum)

    coordinates = cartesian_coordinates(volume.shape, frustum["apex"], voxel_spacing)
    data = {"image": {"values": volume_db[np.newaxis], "coordinates": coordinates}}

    custom = []
    if polar_shape is not None:
        data["image_polar"], custom = polar_volume(
            volume_db, frustum, polar_shape, voxel_spacing, source_path.name
        )

    label_path = source_path.parent.parent / "labels" / source_path.name
    if label_path.exists():
        label, _ = sitk_load(label_path)
        label = np.transpose(label, _DEPTH_FIRST)
        if label.shape != volume.shape:
            raise ValueError(
                f"{label_path.name}: label shape {label.shape} does not match the volume "
                f"shape {volume.shape}."
            )
        seg = np.stack([label == value for value in MITEA_SEG_LABELS.values()], axis=-1)
        data["segmentation"] = {
            "values": seg[np.newaxis],
            "coordinates": coordinates,
            "labels": np.array(list(MITEA_SEG_LABELS)),
        }
    else:
        log.warning("No label for %s", source_path.name)

    subject_meta, image_quality, report = _subject_metadata(subject, demographics)
    annotations = {"anatomy": "heart", "label": np.array([time_point])}
    if image_quality:
        annotations["image_quality"] = image_quality
    file_metadata = {
        "subject": subject_meta,
        "credit": MITEA_CITATION,
        "annotations": annotations,
    }
    if report:
        file_metadata["text_report"] = report

    polar_note = ", with a polar resampling on an estimated scan frustum" if custom else ""
    File.create(
        path=output_path,
        data=data,
        metadata=file_metadata,
        probe={"name": "Siemens 4Z1c", "type": "matrix"},
        us_machine="Siemens ACUSON SC2000",
        description=(
            f"MITEA dataset - {subject} {scan} {time_point} - 3D echocardiographic volume "
            f"converted to zea format{polar_note}. Voxel spacing: {voxel_spacing.tolist()} m. "
            f"License: {MITEA_LICENSE}. Citation: {MITEA_CITATION}"
        ),
        custom=custom,
        overwrite=overwrite,
        # image_polar is not a built-in data field, which File.create warns about.
        ignore_warnings=polar_shape is not None,
    )


def _process_task(task):
    """Unpack a task tuple and invoke :func:`process_mitea` in a worker process."""
    source, output, demographics, polar_shape = task
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    process_mitea(source, output, demographics, overwrite=False, polar_shape=polar_shape)


def convert_mitea(args):
    """Convert the MITEA dataset into zea HDF5 files, one folder per subject.

    Usage::

        zea convert mitea <mitea_folder> <destination_folder>

    Args:
        args: An object with attributes:

            - src (str | Path): The extracted ``mitea`` folder, with ``images/``,
              ``labels/`` and ``demographics.csv``.
            - dst (str | Path): Destination folder.
            - subjects (list[str], optional): Only convert these subjects, e.g.
              ``["MITEA_001", "MITEA_050"]``. Defaults to all.
            - no_hyperthreading (bool, optional): Run serially instead of in a process pool.
            - polar_shape (tuple, optional): Shape
              ``(n_r, n_lateral_angles, n_elevation_angles)`` of the polar volumes. Defaults
              to :data:`DEFAULT_POLAR_SHAPE`.
            - no_polar (bool, optional): Store only the Cartesian volumes.

    Raises:
        FileExistsError: If ``dst`` holds another dataset.
        FileNotFoundError: If ``src`` has no ``images`` folder.
        ValueError: If ``polar_shape`` is invalid.
        RuntimeError: If any file failed to convert, after the other files are written.
    """
    src = Path(args.src)
    dst = Path(args.dst)
    if getattr(args, "no_polar", False):
        polar_shape = None
    else:
        polar_shape = tuple(getattr(args, "polar_shape", DEFAULT_POLAR_SHAPE))
        if len(polar_shape) != 3 or min(polar_shape) < 2:
            raise ValueError(f"polar_shape must be three sizes of at least 2, got {polar_shape}")

    # Refuse folders of other datasets, so that e.g. a CETUS upload cannot pick up MITEA files.
    check_output_dir_ownership(dst, MITEA_OWNER_ID)

    images = src / "images"
    if not images.is_dir():
        raise FileNotFoundError(
            f"No images folder in {src}. Point src to the extracted 'mitea' folder, which "
            "holds images/, labels/ and demographics.csv."
        )
    demographics = read_demographics(src / "demographics.csv")

    subjects = getattr(args, "subjects", None)
    subjects = set(subjects) if subjects else None
    tasks = []
    for source in sorted(images.glob("MITEA_*.nii.gz")):
        subject, _, _ = parse_name(source.name)
        if subjects is not None and subject not in subjects:
            continue
        output = dst / subject / source.name.replace(".nii.gz", ".hdf5")
        # Only this subject's row, so workers are not sent the whole table
        subject_demographics = {subject: demographics[subject]} if subject in demographics else {}
        tasks.append((str(source), str(output), subject_demographics, polar_shape))

    if subjects is not None:
        missing = subjects - {parse_name(Path(t[0]).name)[0] for t in tasks}
        if missing:
            log.warning("No volumes found for subjects: %s", ", ".join(sorted(missing)))
    if not tasks:
        log.info("No MITEA files found to process.")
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
            f"{len(failures)} of {len(tasks)} MITEA files failed to convert: "
            f"{', '.join(Path(source).name for source in sorted(failures))}. "
            "See the errors above."
        )
