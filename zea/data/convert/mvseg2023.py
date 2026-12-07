"""Convert the MVSeg2023 dataset to the zea format.

.. note::

   Requires SimpleITK: ``pip install SimpleITK``.

MVSeg2023 is a MICCAI 2023 challenge dataset containing 175 single-frame 3-D transesophageal
echocardiography (TEE) volumes at end-diastole (105 train, 30 validation, 40 test), acquired
with Philips EPIQ systems at King's College Hospital and exported via Philips QLab to Cartesian
NIfTI (``.nii.gz``) volumes with anisotropic voxel spacing. Each volume includes expert
segmentations of the mitral valve leaflets (``1`` = posterior leaflet, ``2`` = anterior leaflet).

The raw volumes are already stored with the depth axis first ``(z, x, y)``, with the probe apex
at the top (``z < 0``). Each converted file stores the B-mode volume in dB as ``image`` with
shape ``(1, z, x, y)``, the multi-label mitral valve mask as ``segmentation`` with shape
``(1, z, x, y, 2)`` and channels ``["posterior_leaflet", "anterior_leaflet"]``, and, unless
``--no-polar`` or ``--tte-orientation`` is passed, the volume resampled onto a polar
``(radius, lateral angle, elevation angle)`` grid as ``image_polar``, with the estimated scan
frustum under ``custom/polar_geometry``. All MVSeg2023 sectors are pyramids; two strongly
tilted cases (``train_077`` and ``test_018``) require ``min_edge_points=5`` for frustum fitting.

.. admonition:: TEE vs. TTE Orientation

   Because MVSeg2023 is acquired via **transesophageal echocardiography (TEE)** from a
   mid-esophageal view, the probe sits behind the left atrium looking down toward the left
   ventricle. In the default **probe-centric** orientation, the left atrium is near the top
   (small ``z``) and the left ventricle is at the bottom (large ``z``) — anatomically 180°
   inverted along depth compared to apical transthoracic echocardiography (TTE) datasets such
   as :mod:`~zea.data.convert.cetus`, :mod:`~zea.data.convert.mitea`, and
   :mod:`~zea.data.convert.echoxflow`. This keeps the scan-cone apex at the top so
   ``image_polar`` and :func:`zea.display.scan_convert_3d` remain valid.

   Pass ``--tte-orientation`` to apply a proper 180° rotation around the ``y`` axis
   (``volume[::-1, ::-1, :]``, determinant +1) to both ``image`` and ``segmentation`` (and
   their coordinates), placing the left ventricle at the top and the mitral valve / left atrium
   at the bottom to match TTE orientation. Because the rotated frustum apex then lies at the
   bottom, ``--tte-orientation`` stores Cartesian-only volumes without ``image_polar``.

The data is hosted as a gated dataset on
`Hugging Face <https://huggingface.co/datasets/pcarnahan/MVSeg2023>`_. Accept the license terms
on the dataset page and log in with ``hf auth login`` before passing ``--download``, or download
and extract ``train.zip``, ``val.zip``, and ``test.zip`` manually and point ``src`` at the folder
containing them.

The output folder gets a ``README.md`` that marks it as a local MVSeg2023 folder
(``zea_repo_id: local/mvseg2023``), so other converters refuse to write into it or upload it.

.. admonition:: License

   CC BY-NC-ND 4.0 - https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode

   The MVSeg2023 dataset is licensed for non-commercial use only with no derivatives. Do not
   redistribute or upload the converted files publicly.

.. citation:: carnahan2021deepmitral

.. rubric:: Links

* `MVSeg2023 on Hugging Face <https://huggingface.co/datasets/pcarnahan/MVSeg2023>`_
* `MVSeg2023 Challenge on Synapse <https://www.synapse.org/MVSeg2023>`_
* `DeepMitral paper (MICCAI 2021) <https://doi.org/10.1007/978-3-030-87240-3_44>`_

.. rubric:: Usage

.. code-block:: console

   zea convert mvseg2023 ./mvseg2023 ./output --download
   zea convert mvseg2023 ./mvseg2023 ./output --tte-orientation

"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from zea import log
from zea.data.convert.frustum import cartesian_coordinates, polar_volume, validate_existing_output
from zea.data.convert.utils import (
    check_output_dir_ownership,
    run_conversion_tasks,
    sitk_load,
    unzip_beside,
    write_dataset_card,
)
from zea.data.file import File
from zea.tools.fit_scan_cone import detect_frustum_parameters

# Default shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volume. Raw volumes
# have 208 axial voxels (~0.23 mm median spacing), matching ~0.24 mm median radial step at n_r=208.
DEFAULT_POLAR_SHAPE = (208, 128, 128)

# Two strongly tilted volumes (train_077 and test_018) hit the y_max border after 5 depth rows.
MIN_EDGE_POINTS = 5

MVSEG2023_SPLITS = ("train", "val", "test")
MVSEG2023_HF_REPO_ID = "pcarnahan/MVSeg2023"

# Label values in the MVSeg2023 label volumes, in the order of the segmentation channels.
MVSEG2023_SEG_LABELS = {"posterior_leaflet": 1, "anterior_leaflet": 2}

_NATIVE_VIEW = "mid_esophageal_tee"
_TTE_VIEW = "mid_esophageal_tee_tte_oriented"

MVSEG2023_CITATION = (
    'P. Carnahan, et al. "DeepMitral: Fully Automatic 3D Echocardiography Segmentation for '
    'Patient Specific Mitral Valve Modelling" in Medical Image Computing and Computer Assisted '
    "Intervention - MICCAI 2021, LNCS vol. 12905, pp. 459-468, 2021. "
    "https://doi.org/10.1007/978-3-030-87240-3_44"
)

MVSEG2023_LICENSE = (
    "CC BY-NC-ND 4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode); "
    "non-commercial use only, do not redistribute converted derivatives"
)

# Ownership marker of converted MVSeg2023 folders. Not a Hub repo: CC BY-NC-ND 4.0 forbids upload.
MVSEG2023_OWNER_ID = "local/mvseg2023"
_OUTPUT_README = f"""\
---
zea_repo_id: {MVSEG2023_OWNER_ID}
---

# MVSeg2023 (converted with zea)

Converted with `zea convert mvseg2023`. License: {MVSEG2023_LICENSE}.
Do not upload or redistribute these files publicly.
"""


def parse_name(name: str) -> tuple[str, str]:
    """Split an MVSeg2023 ultrasound file name into case ID and NIfTI suffix.

    Args:
        name: File name such as ``"train_001-US.nii.gz"`` or ``"val_001-US.nii"``.

    Returns:
        Tuple ``(case_id, suffix)``, e.g. ``("train_001", ".nii.gz")``.

    Raises:
        ValueError: If the file name does not end with ``-US.nii.gz`` or ``-US.nii``,
            or has an empty case ID.
    """
    for suffix in (".nii.gz", ".nii"):
        marker = f"-US{suffix}"
        if name.endswith(marker):
            case_id = name[: -len(marker)]
            if not case_id:
                raise ValueError(f"Not a valid MVSeg2023 ultrasound filename: {name}")
            return case_id, suffix
    raise ValueError(f"Not an MVSeg2023 ultrasound filename (expected *-US.nii[.gz]): {name}")


def download_mvseg2023(  # pragma: no cover
    destination: str | Path, splits: tuple[str, ...] = MVSEG2023_SPLITS
) -> Path:
    """Download the gated MVSeg2023 archives from Hugging Face Hub.

    Args:
        destination: Directory where ``train.zip``, ``val.zip``, and ``test.zip`` are saved.
        splits: Split archives to download. Defaults to ``("train", "val", "test")``.

    Returns:
        Path to *destination*.

    Raises:
        PermissionError: If the dataset is gated and the user has not accepted its terms
            or is not logged in to Hugging Face.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    for split in splits:
        if split not in MVSEG2023_SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {MVSEG2023_SPLITS}.")
        zip_name = f"{split}.zip"
        target = destination / zip_name
        if target.exists():
            log.info("Archive %s already exists. Skipping download.", target)
            continue
        log.info("Downloading %s from %s ...", zip_name, MVSEG2023_HF_REPO_ID)
        try:
            hf_hub_download(
                repo_id=MVSEG2023_HF_REPO_ID,
                filename=zip_name,
                repo_type="dataset",
                local_dir=destination,
            )
        except (GatedRepoError, HfHubHTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(exc, GatedRepoError) or status in (401, 403):
                raise PermissionError(
                    f"Access to '{MVSEG2023_HF_REPO_ID}' was denied. Accept the dataset terms at "
                    f"https://huggingface.co/datasets/{MVSEG2023_HF_REPO_ID} and log in with "
                    "`hf auth login` before running with --download."
                ) from exc
            raise

    return destination


def _resolve_split_dir(src: Path, split: str) -> Path | None:
    """Locate an extracted split folder or unzip ``<split>.zip`` under *src*."""
    # Prefer the zip archive when present so unzip_beside enforces the .fully_unzipped check
    # instead of silently reusing an incomplete extraction directory.
    zip_path = src / f"{split}.zip"
    if zip_path.is_file():
        return unzip_beside(zip_path)

    split_dir = src / split
    if split_dir.is_dir() and any(split_dir.rglob("*-US.nii*")):
        return split_dir

    return None


def _validate_existing_output(
    output_path: Path, polar_shape: tuple[int, int, int] | None, tte_orientation: bool
) -> None:
    """Reject incompatible existing files (polar shape or orientation mismatch)."""
    validate_existing_output(output_path, polar_shape)
    expected_view = _TTE_VIEW if tte_orientation else _NATIVE_VIEW
    try:
        with File(output_path, "r") as existing:
            annotations = existing.metadata.annotations
            if isinstance(annotations, dict):
                existing_view = annotations.get("view")
            else:
                existing_view = getattr(annotations, "view", None)
            if isinstance(existing_view, bytes):
                existing_view = existing_view.decode()
    except (OSError, AttributeError, KeyError) as exc:
        raise ValueError(
            f"Existing output {output_path} is incompatible: could not read orientation "
            f"metadata ({exc}). Use a new output directory or explicitly regenerate this file."
        ) from exc
    if existing_view != expected_view:
        raise ValueError(
            f"Existing output {output_path} is incompatible: orientation is {existing_view!r}, "
            f"expected {expected_view!r}. Use a new output directory or explicitly regenerate "
            "this file."
        )


def process_mvseg2023(
    source_path: str | Path,
    output_path: str | Path,
    overwrite: bool = False,
    polar_shape: tuple[int, int, int] | None = DEFAULT_POLAR_SHAPE,
    tte_orientation: bool = False,
) -> None:
    """Convert a single MVSeg2023 volume and its label to a zea HDF5 file.

    By default, volumes are kept in their native probe-centric TEE orientation (depth axis
    ``z`` first, probe apex at the top), storing ``image`` with shape ``(1, z, x, y)``,
    ``segmentation`` with shape ``(1, z, x, y, 2)`` (``posterior_leaflet`` and
    ``anterior_leaflet``), and ``image_polar`` resampled onto the estimated pyramidal scan
    frustum when ``polar_shape`` is not None.

    When ``tte_orientation=True``, a proper 180° rotation around the ``y`` axis
    (``[::-1, ::-1, :]``) is applied to ``image``, ``segmentation``, and the voxel coordinates
    so the heart matches apical TTE orientation (left ventricle toward the top, mitral valve
    and left atrium toward the bottom). Because the scan-cone apex is then at the bottom,
    ``polar_shape`` must be ``None``.

    Args:
        source_path: Path to ``<case_id>-US.nii.gz`` (or ``.nii``). The label is read from
            ``<case_id>-label.nii.gz`` (or ``.nii``) in the same folder, if it exists.
        output_path: Path to the output ``.hdf5`` file.
        overwrite: Whether to overwrite an existing output file. Defaults to False.
        polar_shape: Shape ``(n_r, n_lateral_angles, n_elevation_angles)`` of the polar
            volume, or None to store only the Cartesian volume. Defaults to
            :data:`DEFAULT_POLAR_SHAPE`.
        tte_orientation: If True, rotate Cartesian ``image`` and ``segmentation`` 180° around
            the ``y`` axis to match apical TTE heart orientation. Must be paired with
            ``polar_shape=None``. Defaults to False.

    Raises:
        ValueError: If ``tte_orientation=True`` with ``polar_shape`` set, if the scan frustum
            cannot be detected, if the label shape does not match the volume, or if an existing
            output does not match the requested polar mode, shape, or orientation.
    """
    if tte_orientation and polar_shape is not None:
        raise ValueError(
            "tte_orientation=True cannot be combined with polar_shape; set polar_shape=None."
        )

    source_path = Path(source_path)
    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        _validate_existing_output(output_path, polar_shape, tte_orientation)
        log.info("Output file %s already exists. Skipping.", log.yellow(output_path))
        return

    case_id, suffix = parse_name(source_path.name)

    volume, metadata = sitk_load(source_path)
    volume = np.ascontiguousarray(volume)
    # SimpleITK reports spacing in mm in (x, y, z) order: reverse to match NumPy (z, x, y).
    voxel_spacing = np.array(metadata["spacing"][::-1], dtype=np.float64) * 1e-3

    # Map uint8 intensities [0, 255] to dB [-60, 0]; background outside the sector is 0 -> -60 dB.
    volume_db = volume.astype(np.float32) * np.float32(60.0 / 255.0) - np.float32(60.0)

    frustum = detect_frustum_parameters(
        volume > 0, spacing=voxel_spacing, min_edge_points=MIN_EDGE_POINTS
    )
    log.debug("%s: detected scan frustum %s", source_path.name, frustum)

    if tte_orientation:
        # Proper 180-degree rotation around y (axis 2): det=+1, reverses z and x.
        volume_db = np.ascontiguousarray(volume_db[::-1, ::-1, :])
        n_z, n_x, _ = volume_db.shape
        az, ax, ay = frustum["apex"]
        apex = (n_z - 1 - az, n_x - 1 - ax, ay)
    else:
        apex = frustum["apex"]

    coordinates = cartesian_coordinates(volume_db.shape, apex, voxel_spacing)
    data: dict = {"image": {"values": volume_db[np.newaxis], "coordinates": coordinates}}

    custom = []
    if polar_shape is not None:
        data["image_polar"], custom = polar_volume(
            volume_db, frustum, polar_shape, voxel_spacing, source_path.name
        )

    label_path = source_path.with_name(f"{case_id}-label{suffix}")
    if label_path.exists():
        label, _ = sitk_load(label_path)
        if label.shape != volume.shape:
            raise ValueError(
                f"{label_path.name}: label shape {label.shape} does not match the volume "
                f"shape {volume.shape}."
            )
        if tte_orientation:
            label = np.ascontiguousarray(label[::-1, ::-1, :])
        seg = np.stack([label == value for value in MVSEG2023_SEG_LABELS.values()], axis=-1)
        data["segmentation"] = {
            "values": seg[np.newaxis],
            "coordinates": coordinates,
            "labels": np.array(list(MVSEG2023_SEG_LABELS)),
        }
    else:
        log.warning("No label for %s", source_path.name)

    orientation_note = (
        "180-deg rotated around y to TTE heart orientation"
        if tte_orientation
        else "native probe-centric TEE orientation"
    )
    polar_note = ", with a polar resampling on an estimated scan frustum" if custom else ""
    File.create(
        path=output_path,
        data=data,
        metadata={
            "subject": {"id": case_id, "type": "human"},
            "credit": MVSEG2023_CITATION,
            "annotations": {
                "anatomy": "heart",
                "view": _TTE_VIEW if tte_orientation else _NATIVE_VIEW,
                "label": np.array(["ED"]),
            },
        },
        probe={"name": "Philips TEE", "type": "matrix"},
        us_machine="Philips EPIQ",
        description=(
            f"MVSeg2023 dataset - {case_id} ED - 3D TEE mitral valve volume "
            f"({orientation_note}) converted to zea format{polar_note}. "
            f"Voxel spacing: {voxel_spacing.tolist()} m. "
            f"License: {MVSEG2023_LICENSE}. Citation: {MVSEG2023_CITATION}"
        ),
        custom=custom,
        overwrite=overwrite,
        # image_polar is not a built-in data field, which File.create warns about.
        ignore_warnings=polar_shape is not None,
    )


def _process_task(task: tuple[str, str, tuple[int, int, int] | None, bool]) -> None:
    """Unpack a task tuple and invoke :func:`process_mvseg2023` in a worker process."""
    source, output, polar_shape, tte_orientation = task
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    process_mvseg2023(
        source,
        output,
        overwrite=False,
        polar_shape=polar_shape,
        tte_orientation=tte_orientation,
    )


def convert_mvseg2023(args) -> None:
    """Convert the MVSeg2023 dataset into zea HDF5 files, grouped by split.

    Usage::

        zea convert mvseg2023 <mvseg2023_folder> <destination_folder> [--download]

    Args:
        args: An object with attributes:

            - src (str | Path): Folder containing extracted ``train/``, ``val/``, ``test/``
              subfolders and/or ``train.zip``, ``val.zip``, ``test.zip``, or the target
              directory when ``--download`` is set.
            - dst (str | Path): Destination folder; ``train/``, ``val/``, ``test/`` subfolders
              will be created for the converted HDF5 files.
            - download (bool, optional): Download ``<split>.zip`` archives from Hugging Face
              (``pcarnahan/MVSeg2023``) before converting.
            - splits (list[str], optional): Subset of ``("train", "val", "test")`` to convert.
              Defaults to all three splits.
            - no_hyperthreading (bool, optional): Run serially instead of in a process pool.
            - polar_shape (tuple, optional): Shape
              ``(n_r, n_lateral_angles, n_elevation_angles)`` of the polar volumes. Defaults
              to :data:`DEFAULT_POLAR_SHAPE`.
            - no_polar (bool, optional): Store only the Cartesian volumes.
            - tte_orientation (bool, optional): Rotate Cartesian ``image`` and ``segmentation``
              180° around the ``y`` axis to align heart anatomy with apical TTE datasets
              (automatically disables ``image_polar``).

    Raises:
        FileExistsError: If ``dst`` holds another dataset.
        FileNotFoundError: If ``src`` or none of the requested split folders/archives exist.
        ValueError: If ``splits`` or ``polar_shape`` is invalid.
        RuntimeError: If any file failed to convert, after the other files are written.
    """
    src = Path(args.src)
    dst = Path(args.dst)

    requested_splits = tuple(getattr(args, "splits", None) or MVSEG2023_SPLITS)
    invalid_splits = [s for s in requested_splits if s not in MVSEG2023_SPLITS]
    if invalid_splits:
        raise ValueError(
            f"Invalid split(s) {invalid_splits}; expected subset of {MVSEG2023_SPLITS}."
        )

    tte_orientation = bool(getattr(args, "tte_orientation", False))
    no_polar = bool(getattr(args, "no_polar", False))
    if tte_orientation:
        if not no_polar:
            log.info("--tte-orientation stores Cartesian-only volumes (disabling image_polar).")
        polar_shape = None
    elif no_polar:
        polar_shape = None
    else:
        polar_shape = tuple(getattr(args, "polar_shape", DEFAULT_POLAR_SHAPE))
        if len(polar_shape) != 3 or min(polar_shape) < 2:
            raise ValueError(f"polar_shape must be three sizes of at least 2, got {polar_shape}")

    check_output_dir_ownership(dst, MVSEG2023_OWNER_ID)

    if getattr(args, "download", False):
        download_mvseg2023(src, splits=requested_splits)

    if not src.exists():
        raise FileNotFoundError(
            f"Source folder does not exist: {src}. Use --download (after accepting gated "
            f"access at https://huggingface.co/datasets/{MVSEG2023_HF_REPO_ID}) or point src "
            "to the folder holding train/val/test folders or zip archives."
        )

    tasks = []
    found_splits = 0
    for split in requested_splits:
        split_dir = _resolve_split_dir(src, split)
        if split_dir is None:
            log.warning(
                "Split %r not found under %s (neither folder nor .zip); skipping.", split, src
            )
            continue
        found_splits += 1
        for source in sorted(split_dir.rglob("*-US.nii*")):
            try:
                case_id, _ = parse_name(source.name)
            except ValueError:
                continue
            output = dst / split / f"{case_id}.hdf5"
            tasks.append((str(source), str(output), polar_shape, tte_orientation))

    if found_splits == 0:
        raise FileNotFoundError(
            f"No MVSeg2023 split folders or archives found in {src} for splits {requested_splits}."
        )
    if not tasks:
        log.info("No MVSeg2023 files found to process.")
        return
    log.info("Found %d files to convert.", len(tasks))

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
            f"{len(failures)} of {len(tasks)} MVSeg2023 files failed to convert: "
            f"{', '.join(Path(source).name for source in sorted(failures))}. "
            "See the errors above."
        )
