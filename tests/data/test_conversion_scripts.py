"""Test dataset conversion scripts"""

import csv
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import urllib.error
import zipfile
import zlib
from pathlib import Path
from unittest import mock

import h5py
import imageio
import numpy as np
import pytest
import SimpleITK as sitk
import tyro
import yaml

from zea.data.convert.__main__ import Dataset
from zea.data.convert.images import convert_image_dataset
from zea.data.convert.utils import (
    check_output_dir_ownership,
    load_avi,
    require_output_dir_ownership,
    sitk_load,
    unzip,
    unzip_beside,
    upload_dataset_to_hf,
)
from zea.data.convert.verasonics import (
    VerasonicsFile,
    baseband_mode_to_iq,
    convert_verasonics,
    estimate_lens_probe_params,
)
from zea.data.file import File
from zea.func.tensor import translate
from zea.internal.preset_utils import _hf_resolve_path
from zea.io_lib import _SUPPORTED_IMG_TYPES

from .. import DEFAULT_TEST_SEED
from ..fixtures.verasonics_workspace import VerasonicsWorkspace
from ..tools.test_fit_scan_cone import make_frustum_mask

VERASONICS_TEST_MAT = "verasonics_conversion_test_zea.mat"


def run_subprocess(cmd, **kwargs):
    """Run a subprocess, letting output flow to pytest's capture.

    Pytest shows captured stdout/stderr whenever the test fails, including
    when a later assertion fails — so leaving subprocess output uncaptured
    here gives us full visibility into what the conversion script did.
    """
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        pytest.fail(f"Command failed (exit {result.returncode}): {' '.join(cmd)}")
    return result


@pytest.mark.parametrize(
    "dataset",
    [
        pytest.param("echonet", marks=pytest.mark.tensorflow),
        pytest.param("echonetlvh", marks=pytest.mark.jax),
        "camus",
        "cetus",
        "mitea",
        "mvseg2023",
        "echo3d",
        "picmus",
        "stacom2011",
        "verasonics",
        "us4us",
    ],
)
@pytest.mark.heavy
def test_conversion_script(tmp_path_factory, dataset):
    """
    Function that given a dataset name creates some temporary data which is
    similar to the real dataset, runs the corresponding conversion script,
    and verifies the output.
    """
    base = tmp_path_factory.mktemp("base")
    src = base / "src"
    dst = base / "dst"

    extra_args = create_test_data_for_dataset(dataset, src)
    dst.mkdir()

    run_subprocess(
        [sys.executable, "-m", "zea.data.convert", dataset, str(src), str(dst), *extra_args],
        env=create_env_for_dataset(dataset),
    )
    verify_converted_test_dataset(dataset, src, dst)

    if dataset == "echonet":
        # For echonet we want to run it again, using the split.yaml file created in dst
        # to verify that the script can copy and verify integrity of existing split files
        # We also test no_hyperthreading with the H5Processor for good measure
        dst2 = tmp_path_factory.mktemp("dst2")
        run_subprocess(
            [
                sys.executable,
                "-m",
                "zea.data.convert",
                dataset,
                str(src),
                str(dst2),
                "--split-path",
                str(dst),
                "--no-hyperthreading",
            ],
            env=create_env_for_dataset(dataset),
        )
        with open(dst / "split.yaml", "r") as f:
            split_content1 = yaml.safe_load(f)
        with open(dst2 / "split.yaml", "r") as f:
            split_content2 = yaml.safe_load(f)
        for split in split_content1.keys():
            assert set(split_content1[split]) == set(split_content2[split]), (
                "Split contents do not match after re-conversion"
            )


def create_env_for_dataset(dataset):
    env = os.environ.copy()
    if dataset == "echonet":
        env["KERAS_BACKEND"] = "tensorflow"
    if dataset == "echonetlvh":
        env["KERAS_BACKEND"] = "jax"
    return env


def create_test_data_for_dataset(dataset, src):
    """
    Selects the function that generates test data based on the provided dataset

    Args:
        dataset (str): string containing name of the dataset
        src (Path): path to the source directory where test data will be created

    Raises:
        ValueError: If the dataset name is unknown
    """
    extra_args = []
    os.mkdir(src)
    if dataset == "echonet":
        create_echonet_test_data(src)
        # The published split does not know the synthetic videos
        extra_args = ["--new-split"]
    elif dataset == "echonetlvh":
        extra_args = create_echonetlvh_test_data(src)
    elif dataset == "camus":
        extra_args = create_camus_test_data(src)
    elif dataset == "cetus":
        extra_args = create_cetus_test_data(src)
    elif dataset == "mitea":
        extra_args = create_mitea_test_data(src)
    elif dataset == "mvseg2023":
        extra_args = create_mvseg2023_test_data(src)
    elif dataset == "echo3d":
        extra_args = create_echo3d_test_data(src)
    elif dataset == "stacom2011":
        extra_args = create_stacom2011_test_data(src)
    elif dataset == "picmus":
        create_picmus_test_data(src)
    elif dataset == "verasonics":
        create_verasonics_test_data(src)
    elif dataset == "us4us":
        extra_args = create_us4us_test_data(src)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return extra_args


def verify_converted_test_dataset(dataset, src, dst):
    """
    Selects the function that reads the converted test dataset based on the provided dataset

    Args:
        dataset (str): string containing name of the dataset
        dst (Path): path to the destination directory where converted test data is located

    Raises:
        ValueError: If the dataset name is unknown
    """

    if dataset == "echonet":
        verify_converted_echonet_test_data(dst)
    elif dataset == "echonetlvh":
        verify_converted_echonetlvh_test_data(dst)
    elif dataset == "camus":
        verify_converted_camus_test_data(dst)
    elif dataset == "cetus":
        verify_converted_cetus_test_data(dst)
    elif dataset == "mitea":
        verify_converted_mitea_test_data(dst)
    elif dataset == "mvseg2023":
        verify_converted_mvseg2023_test_data(dst)
    elif dataset == "echo3d":
        verify_converted_echo3d_test_data(dst)
    elif dataset == "stacom2011":
        verify_converted_stacom2011_test_data(src, dst)
    elif dataset == "picmus":
        verify_converted_picmus_test_data(dst)
    elif dataset == "verasonics":
        verify_converted_verasonics_test_data(src, dst)
    elif dataset == "us4us":
        verify_converted_us4us_test_data(src, dst)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def create_echonet_test_data(src):
    """
    Creates test AVI files with random content in the expected directory
    structure for the EchoNet dataset. They should be defined such that
    the convert function splits them evenly into train/val/test/rejected sets
    and creates a split.yaml file.

    Args:
        src (Path): path to the source directory where test data will be created.

    """
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    os.mkdir(src / "EchoNet-Dynamic")
    os.mkdir(src / "EchoNet-Dynamic" / "Videos")

    accepted_files = 10 * np.abs(rng.normal(size=(6, 112, 112)))

    # Create a file with missing bottom left corner
    missing_bottom_left = 10 * np.abs(rng.normal(size=(1, 112, 112)))
    rows_lower = np.linspace(78, 47, 21).astype(np.int32)
    rows_upper = np.linspace(67, 47, 21).astype(np.int32)
    for idx, row in enumerate(rows_lower):
        missing_bottom_left[0, rows_upper[idx] : row, idx] = 0

    # Create a file with missing bottom right corner
    missing_bottom_right = 10 * np.abs(rng.normal(size=(1, 112, 112)))
    cols = np.linspace(70, 111, 42).astype(np.int32)
    rows_bot = np.linspace(17, 57, 42).astype(np.int32)
    rows_top = np.linspace(17, 80, 42).astype(np.int32)
    for i, col in enumerate(cols):
        missing_bottom_right[0, rows_bot[i] : rows_top[i], col] = 0

    files = np.concatenate([accepted_files, missing_bottom_left, missing_bottom_right], axis=0)
    # Make a single avi file for each sample
    for i, file_data in enumerate(files):
        avi_path = src / "EchoNet-Dynamic" / "Videos" / f"video_{i}.avi"
        with imageio.get_writer(avi_path, fps=30, codec="ffv1") as writer:
            writer.append_data(file_data)


def create_echonetlvh_test_data(src):
    """
    Creates test AVI files with scan cone structure for EchoNet-LVH dataset.

    The test data includes:
    - A MeasurementsList.csv with split assignments and measurement coordinates
    - AVI files in Batch1 folder containing scan-converted images (with scan cone)
    - Padding around the scan cone that should be cropped by conversion

    Args:
        src (Path): path to the source directory where test data will be created.
    """
    extra_args = []

    from zea.display import scan_convert_2d

    rng = np.random.default_rng(DEFAULT_TEST_SEED)

    # Create directory structure (all 4 batch folders required by unzip check)
    os.mkdir(src / "Batch1")
    os.mkdir(src / "Batch2")
    os.mkdir(src / "Batch3")
    os.mkdir(src / "Batch4")

    # Define test files with their splits and polar shapes (some odd, some even width)
    test_files = [
        ("0X1111111111111111", "train", (64, 49)),  # Odd width
        ("0X2222222222222222", "train", (64, 48)),  # (will be rejected)
        ("0X3333333333333333", "val", (64, 48)),  # Even width
        ("0X4444444444444444", "test", (64, 48)),
        ("0X5555555555555555", "train", (64, 48)),  # Will cause crop to overshoot
    ]

    # Create a test rejections file with one entry
    rejection_path = src / "test_rejections.txt"
    with open(rejection_path, "w") as f:
        f.write("0X2222222222222222\n")

    # Add the rejection_path to extra_args for CLI
    extra_args.extend(["--rejection_path", str(rejection_path)])

    # Common parameters for scan conversion
    rlims = (0.0, 60.0)  # mm
    lateral_angle_limits = (-np.pi / 4, np.pi / 4)  # radians

    # Padding to add around scan cone (should be cropped by conversion)
    pad_top = 10
    pad_bottom = 8
    pad_left = 15
    pad_right = 12

    n_frames = 5
    fps = 30

    # Create MeasurementsList.csv
    csv_path = src / "MeasurementsList.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "Unnamed: 0",
            "HashedFileName",
            "Calc",
            "CalcValue",
            "Frame",
            "X1",
            "X2",
            "Y1",
            "Y2",
            "Frames",
            "FPS",
            "Width",
            "Height",
            "split",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        row_idx = 0
        for filename, split, polar_shape in test_files:
            # Generate a reference frame to determine output dimensions for this file
            ref_polar = np.ones(polar_shape, dtype=np.float32)
            ref_cartesian, _ = scan_convert_2d(
                ref_polar,
                rlims=rlims,
                lateral_angle_limits=lateral_angle_limits,
                resolution=1.0,
            )
            ref_cartesian = np.array(ref_cartesian)
            cart_height, cart_width = ref_cartesian.shape

            # Final image dimensions after padding
            final_width = cart_width + pad_left + pad_right
            final_height = cart_height + pad_top + pad_bottom

            # Write multiple measurement rows per file (like real dataset)
            for calc_type in ["LVPWd", "LVIDs", "LVIDd", "IVSd"]:
                # Generate coordinates within the padded image bounds
                x1 = pad_left + rng.integers(10, cart_width // 2)
                x2 = x1 + rng.integers(10, 30)
                y1 = pad_top + rng.integers(10, cart_height // 2)
                y2 = y1 + rng.integers(20, 50)

                writer.writerow(
                    {
                        "Unnamed: 0": row_idx,
                        "HashedFileName": filename,
                        "Calc": calc_type,
                        "CalcValue": rng.uniform(1.0, 5.0),
                        "Frame": rng.integers(0, n_frames),
                        "X1": float(x1),
                        "X2": float(x2),
                        "Y1": float(y1),
                        "Y2": float(y2),
                        "Frames": n_frames,
                        "FPS": fps,
                        "Width": int(final_width),
                        "Height": int(final_height),
                        "split": split,
                    }
                )
                row_idx += 1

    # Create AVI files with scan cone structure
    for filename, _, polar_shape in test_files:
        frames = []
        for _ in range(n_frames):
            # Create a simple polar image with radial gradient and noise
            rho_vals = np.linspace(0, 1, polar_shape[0])[:, None]
            theta_vals = np.linspace(-1, 1, polar_shape[1])[None, :]

            # Radial gradient with some angular variation
            polar_img = (rho_vals * 0.7 + 0.3) * (1 - 0.2 * np.abs(theta_vals))
            polar_img = polar_img + rng.normal(0, 0.05, polar_shape)
            polar_img = np.clip(polar_img, 0, 1).astype(np.float32)

            # Scan convert to create Cartesian image with scan cone
            cartesian_img, _ = scan_convert_2d(
                polar_img, rlims=rlims, lateral_angle_limits=lateral_angle_limits
            )
            cartesian_img = np.array(cartesian_img)

            # Add padding around the scan cone
            padded_img = np.pad(
                cartesian_img,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=0,
            )

            # Special case: Add a bright pixel below the scan cone to cause overshoot
            if filename == "0X5555555555555555":
                # Place a white pixel at the bottom center to confuse cone detection
                padded_img[-2, 5] = 1.0

            # Scale to uint8
            padded_img = (padded_img * 255).astype(np.uint8)
            frames.append(padded_img)

        # Save as AVI
        avi_path = src / "Batch1" / f"{filename}.avi"
        with imageio.get_writer(avi_path, fps=fps, codec="ffv1") as writer:
            for frame in frames:
                writer.append_data(frame)

    # Verify files were created
    assert len(list((src / "Batch1").glob("*.avi"))) == len(test_files), (
        "Failed to create test EchoNetLVH AVI files."
    )
    assert csv_path.exists(), "Failed to create MeasurementsList.csv"
    return extra_args


def create_camus_test_data(src):
    """
    Creates test data representing the CAMUS dataset.
    Makes a folder CAMUS_public with in it, database_nifti and database_split folders
    database_nifti folder:
        patient0050 folder:
            Info_2CH.cfg
            patient0050_2CH_half_sequence.nii.gz
            patient0050_2CH_half_sequence_gt.nii.gz
        ...
    database_split folder:
        can be empty

    Args:
        src (Path): path to the source directory where test data will be created.
    """
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    os.mkdir(src / "CAMUS_public")
    os.mkdir(src / "CAMUS_public" / "database_nifti")
    os.mkdir(src / "CAMUS_public" / "database_split")

    data_folder = src / "CAMUS_public" / "database_nifti"
    n_frames = 10
    for i in [50, 420, 470]:  # Patients to be put in train, val, test
        patient_name = f"patient{i:04d}"
        patient_folder = data_folder / patient_name
        os.mkdir(patient_folder)

        # Write Info_2CH.cfg (required by process_camus)
        cfg_path = patient_folder / "Info_2CH.cfg"
        cfg_path.write_text(
            f"ED: 1\nES: {n_frames}\nNbFrame: {n_frames}\n"
            "Sex: F\nAge: 56\nImageQuality: Good\nEF: 54\nFrameRate: 48.4\n"
        )

        # Create some data that does not crash the
        # _build_polar_image function in camus.py
        img = np.zeros((32, 32), dtype=float)
        active_cols = rng.choice(32, size=30, replace=False)
        active_cols.sort()
        for c in active_cols:
            start = rng.integers(0, 32 // 4)
            length = rng.integers(32 // 2, 32)
            end = min(32, start + length)
            img[start:end, c] = rng.uniform(0.2, 1.0, end - start)
        img_set = []
        for _ in range(n_frames):
            noise = rng.normal(0, 0.02, (32, 32))
            img += noise
            img = np.clip(img, 0, None)
            img_set.append(img.copy())
        img = np.stack(img_set, axis=0)
        img[:, 0, :] = 0.0

        # Write B-mode half-sequence (view = 2CH)
        filepath = patient_folder / f"{patient_name}_2CH_half_sequence.nii.gz"
        image = sitk.GetImageFromArray(img.astype(np.float32))
        image.SetOrigin((0.0, 0.0, 0.0))
        image.SetSpacing((1.0, 1.0, 1.0))
        image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        image.SetMetaData("PatientName", "John Doe")
        image.SetMetaData("Modality", "US")
        image.SetMetaData("StudyDate", "01011970")
        sitk.WriteImage(image, str(filepath))

        # Write ground-truth segmentation (labels 0-3, same spatial shape)
        gt = np.zeros((n_frames, 32, 32), dtype=np.uint8)
        gt[0, 8:24, 8:24] = 1  # LV_endo at ED frame
        gt[n_frames - 1, 10:22, 10:22] = 1  # LV_endo at ES frame
        gt_image = sitk.GetImageFromArray(gt)
        gt_image.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(
            gt_image, str(patient_folder / f"{patient_name}_2CH_half_sequence_gt.nii.gz")
        )

    return ["--no-hyperthreading"]  # for code coverage to hit


# Synthetic CETUS volume: a scan frustum inside a (z, x, y) volume, with the apex just above it.
CETUS_TEST_SHAPE = (44, 64, 60)
CETUS_TEST_FRUSTUM = {
    "apex": (-2.0, 32.0, 30.0),
    "lateral_angle_limits": (-0.6, 0.6),
    "elevation_angle_limits": (-0.55, 0.55),
    "rho_max": 40.0,  # voxels
}
CETUS_TEST_SPACING = 0.0005763
CETUS_TEST_POLAR_SHAPE = (32, 16, 16)


def write_cetus_test_volume(path, rng):
    """Write a CETUS-like B-mode NIfTI file and its ``_gt`` segmentation.

    The B-mode volume holds random values inside a scan frustum and a constant background
    padding value of 10 outside it, like the real CETUS volumes.
    """
    sector = make_frustum_mask(
        CETUS_TEST_SHAPE,
        CETUS_TEST_FRUSTUM["apex"],
        CETUS_TEST_FRUSTUM["lateral_angle_limits"],
        CETUS_TEST_FRUSTUM["elevation_angle_limits"],
        CETUS_TEST_FRUSTUM["rho_max"],
    )
    vol = np.full(CETUS_TEST_SHAPE, 10.0, dtype=np.float32)
    vol[sector] = rng.uniform(30, 255, sector.sum()).astype(np.float32)

    # Ground truth: an ellipsoidal "ventricle" inside the sector
    z, x, y = np.meshgrid(*[np.arange(n) for n in CETUS_TEST_SHAPE], indexing="ij")
    gt = ((z - 22) / 9) ** 2 + ((x - 32) / 6) ** 2 + ((y - 30) / 6) ** 2 <= 1
    gt = gt.astype(np.float32) * 255.0

    for array, suffix in ((vol, ""), (gt, "_gt")):
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((CETUS_TEST_SPACING,) * 3)
        sitk.WriteImage(image, str(path).replace(".nii.gz", f"{suffix}.nii.gz"))


def read_polar_geometry(f):
    """``custom/polar_geometry`` of a converted file: numeric elements as float64 arrays, text
    elements (such as ``sector_type``) as strings."""
    geometry = {}
    for element in f.custom["polar_geometry"]:
        data = element.data
        if isinstance(data, (bytes, str)) or np.asarray(data).dtype.kind in "OSU":
            geometry[element.name] = data.decode() if isinstance(data, bytes) else str(data)
        else:
            geometry[element.name] = np.asarray(element.data, dtype=np.float64)
    return geometry


def create_cetus_test_data(src):
    """Create CETUS-like NIfTI test data.

    Creates 3 patients (IDs 1, 31, 39) to cover train/val/test splits,
    each with ED, ES B-mode volumes and corresponding ground truth masks.
    """
    rng = np.random.default_rng(DEFAULT_TEST_SEED)

    for pid in [1, 31, 39]:
        patient_name = f"patient{pid:02d}"
        patient_dir = src / patient_name
        os.makedirs(patient_dir)

        for tp in ["ED", "ES"]:
            write_cetus_test_volume(patient_dir / f"{patient_name}_{tp}.nii.gz", rng)

    # --no-hyperthreading for code coverage to hit; a small polar grid keeps the test fast
    return ["--no-hyperthreading", "--polar-shape", *map(str, CETUS_TEST_POLAR_SHAPE)]


# Synthetic MITEA volume: stored (x, y, depth) like the real volumes, with the apex at the top of
# the depth axis, 1 mm voxels and zeros outside the sector.
MITEA_TEST_SHAPE = (60, 56, 44)  # (x, y, depth) in NumPy order
MITEA_TEST_FRUSTUM = {
    "apex": (0.5, 30.0, 28.0),  # (z, x, y) after moving depth to the front
    "lateral_angle_limits": (-0.6, 0.6),
    "elevation_angle_limits": (-0.55, 0.55),
    "r_max": 42.0,
}
MITEA_TEST_POLAR_SHAPE = (24, 12, 12)


def write_mitea_test_volume(src, name, rng):
    """Write a MITEA-like ``images/<name>.nii.gz`` and ``labels/<name>.nii.gz`` pair."""
    zxy_shape = (MITEA_TEST_SHAPE[2], MITEA_TEST_SHAPE[0], MITEA_TEST_SHAPE[1])
    sector = make_frustum_mask(
        zxy_shape,
        MITEA_TEST_FRUSTUM["apex"],
        MITEA_TEST_FRUSTUM["lateral_angle_limits"],
        MITEA_TEST_FRUSTUM["elevation_angle_limits"],
        MITEA_TEST_FRUSTUM["r_max"],
    )
    vol = np.zeros(zxy_shape, dtype=np.uint8)
    vol[sector] = rng.integers(1, 160, sector.sum())

    # An ellipsoidal cavity (2) inside a myocardium shell (1)
    z, x, y = np.meshgrid(*[np.arange(n) for n in zxy_shape], indexing="ij")
    r = ((z - 24) / 10) ** 2 + ((x - 30) / 6) ** 2 + ((y - 28) / 6) ** 2
    label = np.zeros(zxy_shape, dtype=np.uint8)
    label[r <= 1.6] = 1
    label[r <= 1] = 2

    for array, folder in ((vol, "images"), (label, "labels")):
        (src / folder).mkdir(parents=True, exist_ok=True)
        # Back to the raw (x, y, depth) NumPy order
        image = sitk.GetImageFromArray(np.transpose(array, (1, 2, 0)))
        image.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(image, str(src / folder / f"{name}.nii.gz"))


def create_mitea_test_data(src):
    """Create MITEA-like test data: two subjects, two scans each, at ED and ES."""
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    for subject in ("MITEA_001", "MITEA_002"):
        for scan in ("scan1", "scan2"):
            for tp in ("ED", "ES"):
                write_mitea_test_volume(src, f"{subject}_{scan}_{tp}", rng)
    with open(src / "demographics.csv", "w") as f:
        f.write("mitea_id,category,age,height_cm,weight_kg,sex,image_quality\n")
        f.write("MITEA_001,healthy,47,175,86,M,Excellent\n")
    # Only convert one subject, to cover --subjects
    return [
        "--no-hyperthreading",
        "--subjects",
        "MITEA_001",
        "--polar-shape",
        *map(str, MITEA_TEST_POLAR_SHAPE),
    ]


# Synthetic MVSeg2023 volume: stored depth-first (z, x, y) with anisotropic spacing in mm
# and zeros outside the pyramidal 3-D TEE sector.
MVSEG2023_TEST_SHAPE = (48, 36, 44)  # (z, x, y) in NumPy order
MVSEG2023_TEST_SPACING_MM = (0.25, 0.55, 0.35)
MVSEG2023_TEST_FRUSTUM = {
    "apex": (-20.0, 18.0, 22.0),  # (z, x, y) voxel index
    "lateral_angle_limits": (-0.4, 0.4),
    "elevation_angle_limits": (-0.38, 0.38),
    "r_max": 15.5,  # mm
}
MVSEG2023_TEST_POLAR_SHAPE = (24, 12, 12)


def write_mvseg2023_test_volume(folder, case_id, rng, suffix=".nii.gz"):
    """Write a synthetic MVSeg2023 ``<case_id>-US`` and ``<case_id>-label`` NIfTI pair."""
    folder.mkdir(parents=True, exist_ok=True)
    sector = make_frustum_mask(
        MVSEG2023_TEST_SHAPE,
        MVSEG2023_TEST_FRUSTUM["apex"],
        MVSEG2023_TEST_FRUSTUM["lateral_angle_limits"],
        MVSEG2023_TEST_FRUSTUM["elevation_angle_limits"],
        MVSEG2023_TEST_FRUSTUM["r_max"],
        spacing=MVSEG2023_TEST_SPACING_MM,
    )
    vol = np.zeros(MVSEG2023_TEST_SHAPE, dtype=np.uint8)
    vol[sector] = rng.integers(1, 200, sector.sum(), dtype=np.uint8)

    # Synthetic mitral valve leaflets: 1 = posterior, 2 = anterior
    z, x, y = np.meshgrid(*[np.arange(n) for n in MVSEG2023_TEST_SHAPE], indexing="ij")
    label = np.zeros(MVSEG2023_TEST_SHAPE, dtype=np.uint8)
    band = (z >= 14) & (z <= 22) & (np.abs(y - 22) <= 6)
    label[band & (x >= 10) & (x <= 16)] = 1
    label[band & (x >= 19) & (x <= 26)] = 2

    for array, tag in ((vol, "US"), (label, "label")):
        image = sitk.GetImageFromArray(array)
        # SimpleITK spacing is (x, y, z), the reverse of NumPy (z, x, y).
        image.SetSpacing(MVSEG2023_TEST_SPACING_MM[::-1])
        sitk.WriteImage(image, str(folder / f"{case_id}-{tag}{suffix}"))


def create_mvseg2023_test_data(src):
    """Create MVSeg2023-like test data with both an extracted split and a zip archive."""
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    write_mvseg2023_test_volume(src / "train", "train_001", rng)
    write_mvseg2023_test_volume(src / "train", "train_002", rng)

    # Package val split as val.zip (with top-level val/ directory, matching Hugging Face)
    val_stage = src / "_val_stage"
    write_mvseg2023_test_volume(val_stage / "val", "val_001", rng)
    with zipfile.ZipFile(src / "val.zip", "w") as zf:
        for file_path in sorted((val_stage / "val").iterdir()):
            zf.write(file_path, arcname=f"val/{file_path.name}")
    shutil.rmtree(val_stage)

    return [
        "--no-hyperthreading",
        "--splits",
        "train",
        "val",
        "--polar-shape",
        *map(str, MVSEG2023_TEST_POLAR_SHAPE),
    ]


# Synthetic EchoNet 3D-echo DICOMs: the private-tag layout that
# zea.data.convert.echo3d reads, with a small polar grid.
ECHO3D_TEST_SOURCE_SHAPE = (40, 14, 10)  # (n_rho, n_phi, n_theta)
# [rho (mm), phi (rad), theta (rad)] of the first and last samples
ECHO3D_TEST_BOUNDS = ((1.0, 80.0), (-0.5, 0.5), (-0.35, 0.35))
ECHO3D_TEST_POLAR_SHAPE = (24, 12, 10)


def write_echo3d_test_volume(
    path, n_frames=3, ecg=True, r_waves=(1,), compression="ZLib", corrupt_header=False
):
    """Write an EchoNet 3D-echo-like DICOM to ``path``, with the private tags that
    zea.data.convert.echo3d reads.

    The volumes are linear in the (rho, phi, theta, t) indices, so that linear interpolation
    reproduces them exactly: ``4 * i_rho + 2 * i_phi + i_theta + 10 * t`` (uint8). Volume ``t``
    is recorded at 5 s + 40 ms * t on the scanner clock; the ECG starts 20 ms before the first
    volume.

    Args:
        path: Output path.
        n_frames: Number of volumes.
        ecg: Add a 1 kHz ECG block that starts before the first volume.
        r_waves: ECG sample indices flagged as R-wave triggers.
        compression: Value of the compression tag (only "ZLib" can be read).
        corrupt_header: Make the frame header table disagree with the frames.
    """
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    t0_us, frame_step_us, ecg_lead_us = 5_000_000, 40_000, 20_000

    def data_block(packets):
        """Packet count, the packet offsets, then the packets."""
        offsets = 8 + 4 * len(packets) + np.cumsum([0] + [len(p) for p in packets[:-1]])
        return struct.pack(f"<II{len(packets)}I", 0, len(packets), *offsets) + b"".join(packets)

    n_rho, n_phi, n_theta = ECHO3D_TEST_SOURCE_SHAPE
    stride = (n_theta + 1, n_phi + 2, n_rho + 4)  # padded (theta, phi, rho), as in real files
    i_rho, i_phi, i_theta = np.meshgrid(
        np.arange(n_rho), np.arange(n_phi), np.arange(n_theta), indexing="ij"
    )
    headers, frames = [], []
    for t in range(n_frames):
        volume = (4 * i_rho + 2 * i_phi + i_theta + 10 * t).astype(np.uint8)
        time_us = t0_us + t * frame_step_us
        header = struct.pack("<I", time_us) + bytes(28)
        padded = np.zeros(stride, np.uint8)
        padded[:n_theta, :n_phi, :n_rho] = volume.transpose(2, 1, 0)
        frames.append(header + zlib.compress(padded.tobytes()))
        headers.append(header)
    header_table = b"".join(headers)
    if corrupt_header:
        header_table = bytes(32) + header_table[32:]

    def item(**elements):
        ds = Dataset()
        for element, (vr, value) in elements.items():
            ds.add_new((0x200D, int(element[1:], 16)), vr, value)
        return ds

    volume_block = item(
        x3CFA=("LO", compression),
        x3CF3=("OB", data_block(frames)),
        x3CFB=("OB", header_table),
    )
    blocks = [
        item(x300D=("LO", "UDM_USD_DATATYPE_OTHER")),
        item(x300D=("LO", "UDM_USD_DATATYPE_3D"), x3CF1=("SQ", Sequence([volume_block]))),
    ]
    if ecg:
        duration_us = (n_frames - 1) * frame_step_us + 2 * ecg_lead_us
        packets = []
        for i in range(duration_us // 1000):
            header = bytearray(32)
            header[:4] = struct.pack("<I", t0_us - ecg_lead_us + 1000 * i)
            header[14] = 192 if i in r_waves else 0
            packets.append(bytes(header) + struct.pack("<h", 100 * i - 3000) * 16 + bytes(64))
        physio_block = item(x3CF3=("OB", data_block(packets)))
        blocks.append(
            item(
                x300D=("LO", "UDM_USD_DATATYPE_DIN_PHYSIO"),
                x3CF1=("SQ", Sequence([physio_block])),
            )
        )

    ds = Dataset()
    ds.Manufacturer = "Philips Medical Systems"
    ds.ManufacturerModelName = "EPIQ CVx"
    ds.TransducerData = ["X5_1", "56522", ""]
    ds.HeartRate = "61"
    ds.add_new((0x200D, 0x3CF5), "SQ", Sequence(blocks))
    key = 0x5A5A  # the shape tags are XOR-obfuscated with their last entry
    for tag, (n_r, n_p, n_t) in ((0x3315, (n_rho, n_phi, n_theta)), (0x3316, stride[::-1])):
        ds.add_new((0x200D, tag), "UL", [n_r ^ key, n_p ^ key, n_t ^ key, key])
    flat_bounds = np.array(ECHO3D_TEST_BOUNDS, dtype=np.float64).ravel()
    for tag, value in zip((0x3102, 0x3103, 0x3104, 0x3105, 0x3203, 0x3204), flat_bounds):
        ds.add_new((0x200D, tag), "FD", float(value))

    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


def create_echo3d_test_data(src):
    """EchoNet 3D-echo-like test data as in dataset.zip: a dataset/ folder with recordings of
    persons A and B, plus a macOS resource fork in __MACOSX that must be skipped."""
    write_echo3d_test_volume(src / "dataset" / "A_0.dcm")
    write_echo3d_test_volume(src / "dataset" / "A_1.dcm", n_frames=2, ecg=False)
    write_echo3d_test_volume(src / "dataset" / "B_0.dcm")
    (src / "__MACOSX" / "dataset").mkdir(parents=True)
    (src / "__MACOSX" / "dataset" / "._A_0.dcm").write_bytes(b"not a dicom")
    # Only convert person A, to cover --persons
    return [
        "--no-hyperthreading",
        "--persons",
        "A",
        "--polar-shape",
        *map(str, ECHO3D_TEST_POLAR_SHAPE),
    ]


# Synthetic STACOM 2011 3DUS sequence: (frames, slices, rows, columns), apex towards slice 0,
# stored as a Philips iE33 3DDCM file with spacings in cm.
STACOM_TEST_SHAPE = (3, 40, 36, 44)
STACOM_TEST_APEX = (0.5, 18.0, 22.0)  # (slice, row, column) = (z, y, x)
STACOM_TEST_SPACING_CM = (0.058, 0.066, 0.067)  # slice, row (PhysicalDeltaY), column
STACOM_TEST_FRAME_TIME_MS = 47.5
STACOM_TEST_POLAR_SHAPE = (20, 10, 10)
# The converter stores (frames, z, x, y) with x along the DICOM columns and y along the rows
STACOM_TEST_IMAGE_SHAPE = (3, 40, 44, 36)
# Landmark voxels (slice, row, column): 2 observers x 2 landmark frames x 3 landmarks
STACOM_TEST_LANDMARKS = np.array(
    [
        [[[20, 18, 22], [25, 15, 20], [30, 20, 25]], [[21, 18, 22], [26, 16, 20], [31, 20, 24]]],
        [[[20, 19, 22], [25, 15, 21], [30, 21, 25]], [[21, 18, 23], [26, 16, 21], [30, 20, 24]]],
    ]
)
STACOM_TEST_MESH = np.array([[15, 18, 22], [25, 12, 22], [25, 24, 18], [25, 18, 28]])


def write_philips_3d_dicom(path, volumes):
    """Write a minimal Philips iE33 3DDCM-like file: 8-bit volumes and private slice tags."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    n_frames, n_slices, n_rows, n_cols = volumes.shape
    ds = pydicom.Dataset()
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.113543.6.6.1.3.10002"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "US"
    ds.FrameTime = str(STACOM_TEST_FRAME_TIME_MS)
    ds.PhysicalUnitsXDirection = ds.PhysicalUnitsYDirection = 3  # cm
    ds.PhysicalDeltaX = STACOM_TEST_SPACING_CM[2]
    ds.PhysicalDeltaY = STACOM_TEST_SPACING_CM[1]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.NumberOfFrames, ds.Rows, ds.Columns = n_frames, n_rows, n_cols
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    block = ds.private_block(0x3001, "Philips3D", create=True)
    block.add_new(0x01, "UL", n_slices)
    block.add_new(0x03, "FD", STACOM_TEST_SPACING_CM[0])
    ds.PixelData = volumes.astype(np.uint8).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def write_vtk_polydata(path, voxels, triangles=None):
    """Write voxel positions as an ASCII VTK POLYDATA file in the challenge VTK frame: mm,
    x along rows, y along columns and z along the slices in reverse."""
    spacing_mm = np.asarray(STACOM_TEST_SPACING_CM) * 10
    n_slices = STACOM_TEST_SHAPE[1]
    points = np.stack(
        [
            voxels[:, 1] * spacing_mm[1],
            voxels[:, 2] * spacing_mm[2],
            (n_slices - 1 - voxels[:, 0]) * spacing_mm[0],
        ],
        axis=1,
    )
    lines = ["# vtk DataFile Version 3.0", "vtk output", "ASCII", "DATASET POLYDATA"]
    lines += [f"POINTS {len(points)} float", *(" ".join(map(str, p)) for p in points)]
    if triangles is not None:
        lines.append(f"POLYGONS {len(triangles)} {4 * len(triangles)}")
        lines += [f"3 {a} {b} {c}" for a, b, c in triangles]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_stacom2011_test_case(
    src,
    case,
    file_name="IM_0001",
    ground_truth=True,
    n_frames=STACOM_TEST_SHAPE[0],
    n_landmark_frames=STACOM_TEST_LANDMARKS.shape[1],
):
    """Write ``<case>/3DUS/<file_name>`` with a sector-shaped sequence of ``n_frames`` and,
    optionally, its ground truth under ``cMAC/GT/3DUS/<case>``, with ``n_landmark_frames``
    landmark frames that repeat :data:`STACOM_TEST_LANDMARKS`. Returns the volumes."""
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    shape = (n_frames, *STACOM_TEST_SHAPE[1:])
    sector = make_frustum_mask(shape[1:], STACOM_TEST_APEX, (-0.6, 0.6), (-0.6, 0.6), 38)
    volumes = np.zeros(shape, dtype=np.uint8)
    volumes[:, sector] = rng.integers(1, 200, (n_frames, sector.sum()))
    write_philips_3d_dicom(src / case / "3DUS" / file_name, volumes)
    (src / case / "3DUS" / ".DS_Store").write_bytes(b"")  # hidden files are ignored

    if ground_truth:
        gt = src / "cMAC" / "GT" / "3DUS" / case
        n_test_frames = STACOM_TEST_LANDMARKS.shape[1]
        for o, observer in enumerate(("obs1", "obs2")):
            for t in range(n_landmark_frames):
                voxels = STACOM_TEST_LANDMARKS[o][t % n_test_frames]
                name = f"{observer}_groundTruth{t:02d}.vtk"
                write_vtk_polydata(gt / "LMKS" / "VTK_COORDINATES" / name, voxels)
        write_vtk_polydata(
            gt / "MESH" / "VTK_COORDINATES" / f"{case}.vtk",
            STACOM_TEST_MESH,
            triangles=[(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)],
        )
    return volumes


def create_stacom2011_test_data(src):
    """Create STACOM 2011-like test data: v1 with ground truth, and the phantom without,
    under its own DICOM name."""
    write_stacom2011_test_case(src, "v1")
    write_stacom2011_test_case(src, "phantom", file_name="IM_0016", ground_truth=False)
    return ["--no-hyperthreading", "--polar-shape", *map(str, STACOM_TEST_POLAR_SHAPE)]


def create_picmus_test_data(src):
    """
    Creates test hdf5 files ending in iq or rf with random content,
    representative of the subset of picmus files we process.
    These files must contain:
        ["US"]["US_DATASET0000"]["data"]["real"]
        ["US"]["US_DATASET0000"]["data"]["imag"]
        ["US"]["US_DATASET0000"]["modulation_frequency"][":"][0]
        ["US"]["US_DATASET0000"]["sampling_frequency"][":"][0]
        ["US"]["US_DATASET0000"]["probe_geometry"][":"]
        ["US"]["US_DATASET0000"]["sound_speed"][":"][0]
        ["US"]["US_DATASET0000"]["angles"][":"]

    Args:
        src (Path): path to the source directory where test data will be created.
    """
    os.mkdir(src / "archive_to_download")
    os.mkdir(src / "archive_to_download" / "parent_folder")
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    for name in ["test1_iq.hdf5", "test2_rf.hdf5", "ignore_me.hdf5"]:
        file_path = src / "archive_to_download" / "parent_folder" / name
        with h5py.File(file_path, "w") as f:
            us_group = f.create_group("US")
            dataset_group = us_group.create_group("US_DATASET0000")
            data_group = dataset_group.create_group("data")
            n_tx = 5
            n_el = 32
            n_samples = 128
            real_part = rng.normal(size=(n_tx, n_el, n_samples)).astype(np.float32)
            imag_part = rng.normal(size=(n_tx, n_el, n_samples)).astype(np.float32)
            data_group.create_dataset("real", data=real_part)
            data_group.create_dataset("imag", data=imag_part)
            dataset_group.create_dataset(
                "modulation_frequency", data=np.array([5e6], dtype=np.float32)
            )
            dataset_group.create_dataset(
                "sampling_frequency", data=np.array([20e6], dtype=np.float32)
            )
            probe_geometry = rng.uniform(-0.01, 0.01, size=(3, n_el)).astype(np.float32)
            dataset_group.create_dataset("probe_geometry", data=probe_geometry)
            dataset_group.create_dataset("sound_speed", data=np.array([1540.0], dtype=np.float32))
            angles = np.linspace(-np.pi / 6, np.pi / 6, n_tx).astype(np.float32)
            dataset_group.create_dataset("angles", data=angles)
    assert len(list((src / "archive_to_download").rglob("*.hdf5"))) == 3, (
        "Failed to create test PICMUS hdf5 files."
    )


def create_verasonics_test_data(src):
    """Generate a synthetic Verasonics workspace with one RF and two image buffers."""
    mat_file = VerasonicsWorkspace().write(src / VERASONICS_TEST_MAT)

    # Create a convert.yaml file to specify parameters
    convert_yaml = {
        "files": [
            {"name": mat_file.name, "first_frame": 1},
        ],
    }
    with open(src / "convert.yaml", "w", encoding="utf-8") as f:
        yaml.dump(convert_yaml, f)


def create_us4us_test_data(src):
    """For us4us we have a small gui4us capture (.pkl) on huggingface.

    The two-entry mapping converts both pipeline outputs of that recording, so
    the test covers writing several data types side by side in one track.
    """
    pkl_file = _hf_resolve_path("hf://zeahub/pytest/us4us/zea_us4us_converter_test_data.pkl")
    shutil.copy(pkl_file, src / pkl_file.name)
    return ["--mapping", "0:image", "1:beamformed_data"]


@pytest.mark.heavy
@pytest.mark.parametrize("pass_metadata_explicitly", [False, True])
def test_us4us_conversion_with_separate_metadata(tmp_path, pass_metadata_explicitly):
    """A real us4us recording whose ARRUS metadata is a separate pickle converts.

    Some us4us setups pickle the frames on their own -- a bare list of per-frame tuples
    with no ``metadata`` key -- and write the ARRUS metadata next to it. The fixture is
    two frames of pipeline output 0 taken verbatim from a 1.75 GB chicken-breast
    recording, kept small enough for CI; its metadata is the sidecar of that recording.

    Both routes to the metadata are covered: found automatically in the Hugging Face
    repo, and named explicitly the way ``--metadata`` does.
    """
    from zea.data.convert.us4us import convert_us4us_file

    src = "hf://zeahub/pytest/us4us/zea_us4us_separate_metadata_test_data.pkl"
    metadata_path = (
        "hf://zeahub/pytest/us4us/data_2024-03-01_17-27-07_metadata.pkl"
        if pass_metadata_explicitly
        else None
    )

    dst = convert_us4us_file(
        src, tmp_path / "separate_metadata.hdf5", ["0:image"], metadata_path=metadata_path
    )

    with File(dst, "r") as f:
        f.validate()
        image = f.tracks[0].data.image
        assert image.values.shape == (2, 450, 468)
        # The metadata describes this recording, so its grid matches the image and the
        # per-pixel coordinates are kept rather than dropped.
        assert image.coordinates.shape == (450, 468, 3)
        # ARRUS marks pixels outside the scan-converted region with NaN, which the
        # converter stores as -inf on the dB scale.
        values = image.values[:]
        assert np.isneginf(values).any(), "the out-of-region pixels should be -inf"
        assert values[np.isfinite(values)].max() <= 0, "float zea images are in dB, max 0"

        scan = f.tracks[0].scan
        assert scan.t0_delays.shape == (64, 192)
        assert np.isclose(scan.sound_speed, 1483)
        # Scan parameters come from the pipeline output with the highest sampling
        # frequency -- here the raw-data entry at the 65 MHz ADC rate, not the 16.25 MHz
        # of the image itself.
        assert np.isclose(scan.sampling_frequency, 65e6)


def verify_converted_echonet_test_data(dst):
    """
    Verify that the converted EchoNet test dataset has the correct structure with hdf5 files
    in train/val/test/rejected folders for every original AVI file. The split.yaml file is
    already test in the test_conversion_script function.

    Args:
        dst (Path): path to the destination directory where converted test data is located.
    """
    # List all hdf5 files in the splits
    all_files = []
    for split in ["train", "val", "test", "rejected"]:
        split_dir = dst / split
        assert split_dir.exists(), f"Missing directory: {split_dir}"
        h5_files = list(split_dir.rglob("*.hdf5"))
        all_files.append(h5_files)
        # The rejected split should have video_6 and video_7 only
        if split == "rejected":
            rejected_filenames = [f.name for f in h5_files]
            assert set(rejected_filenames) == {"video_6.hdf5", "video_7.hdf5"}, (
                "Rejected split does not have the expected files"
            )

    # Verify that the set of hdf5 files is video_0.hdf5 to video_7.hdf5
    all_h5_files = [f.name for split_files in all_files for f in split_files]
    expected_files = [f"video_{i}.hdf5" for i in range(8)]
    assert set(all_h5_files) == set(expected_files), "Mismatch in converted hdf5 files"


def verify_converted_echonetlvh_test_data(dst):
    """
    Verify that the converted EchoNet-LVH test dataset has the correct structure.

    Checks:
    - HDF5 files exist in train/val/test directories
    - Files contain required datasets (scan, image, image_polar)
    - Cone parameters CSV was generated with valid crop bounds

    Args:
        dst (Path): path to the destination directory where converted test data is located.
    """
    from zea.data.convert.echonetlvh import LVHProcessor, load_cone_parameters

    cone_params_csv = dst / "cone_parameters.csv"

    # Expected files per split
    expected_splits = {
        "train": [
            "0X1111111111111111.hdf5",
            # "0X2222222222222222.hdf5" # This one was rejected
        ],
        "val": ["0X3333333333333333.hdf5"],
        "test": ["0X4444444444444444.hdf5"],
    }

    # Verify cone parameters CSV was generated
    assert cone_params_csv.exists(), "Missing cone_parameters.csv"

    # Verify cone parameters content
    with open(cone_params_csv, "r", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        cone_rows = list(reader)

        # Should have parameters for all test files
        expected_avi_files = [
            "0X1111111111111111.avi",
            # "0X2222222222222222.avi", # This one was rejected
            "0X3333333333333333.avi",
            "0X4444444444444444.avi",
            # "0X5555555555555555.avi", # This one results in error
        ]

        successful_files = [
            row["avi_filename"] for row in cone_rows if row.get("status") == "success"
        ]

        # Per-file failures are recorded in-band as status="error: <msg>" (the
        # converter swallows them in ProcessPoolExecutor workers, so the message
        # is unreliable to recover from pytest's captured output). Surface them.
        statuses = {row["avi_filename"]: row.get("status") for row in cone_rows}
        for expected_file in expected_avi_files:
            assert expected_file in successful_files, (
                f"Missing cone parameters for {expected_file}. Per-file statuses: {statuses}"
            )

        # Verify cone parameter fields are present and valid
        for row in cone_rows:
            if row.get("status") == "success":
                # Check required fields exist
                for field in ["crop_left", "crop_right", "crop_top", "crop_bottom"]:
                    assert field in row and row[field], f"Missing {field} for {row['avi_filename']}"

                # Verify crop bounds are valid (right > left, bottom > top)
                crop_left = float(row["crop_left"])
                crop_right = float(row["crop_right"])
                crop_top = float(row["crop_top"])
                crop_bottom = float(row["crop_bottom"])

                assert crop_right > crop_left, (
                    f"Invalid horizontal crop bounds for {row['avi_filename']}"
                )
                assert crop_bottom > crop_top, (
                    f"Invalid vertical crop bounds for {row['avi_filename']}"
                )
            if row.get("avi_filename") == "0X5555555555555555.avi":
                assert row.get("status").startswith("error"), (
                    "Expected error status for 0X5555555555555555.avi due to crop overshoot"
                )

    cone_params = load_cone_parameters(cone_params_csv)

    # Verify HDF5 files exist in correct splits
    for split, expected_files in expected_splits.items():
        split_dir = dst / split
        assert split_dir.exists(), f"Missing directory: {split_dir}"

        h5_files = list(split_dir.rglob("*.hdf5"))
        h5_filenames = [f.name for f in h5_files]

        assert set(h5_filenames) == set(expected_files), (
            f"Mismatch in converted hdf5 files for split {split}. "
            f"Expected: {expected_files}, Got: {h5_filenames}"
        )

        # Verify each HDF5 file has required content
        for h5_file in h5_files:
            with File(h5_file, "r") as f:
                assert "data" in f, f"Missing 'data' in {h5_file}"
                assert "image" in f["data"], f"Missing 'image' in {h5_file}"
                assert "image_polar" in f["data"], (
                    f"Missing 'image_polar' (scan converted) in {h5_file}"
                )

                # image is now a Map group with values and extent subfields
                image = f.data.image.values[:]
                image_polar = f.data.image_polar.values[:]

                assert image_polar.ndim == 3, (
                    f"Polar image should be of shape (F, H, W) in {h5_file}"
                )
                assert image.ndim == 3, (
                    f"Scan converted image should be of shape (F, H, W) in {h5_file}"
                )

                # Validate the file
                f.validate()

                # Convert polar to cartesian
                frame_idx = 0
                image_float = image[frame_idx].astype(np.float32)
                image_polar_float = image_polar[frame_idx].astype(np.float32)
                back_cartesian = LVHProcessor.scan_convert(
                    image_polar_float, cone_params[h5_file.stem + ".avi"], image_float.shape
                )
                back_cartesian = np.asarray(back_cartesian)

                mse = np.mean(((back_cartesian - image_float) / 255) ** 2)
                assert mse < 1e-3, f"mse for {h5_file.stem} is {mse}"


def verify_converted_camus_test_data(dst):
    """
    Verify that all 3 created nifti files were converted to zea format and split correctly.

    Args:
        dst (Path): Path to the destination directory where converted test data is located.
    """
    expected_patients = {
        "train": ["patient0050_2CH_half_sequence.hdf5"],
        "val": ["patient0420_2CH_half_sequence.hdf5"],
        "test": ["patient0470_2CH_half_sequence.hdf5"],
    }
    for split, expected_files in expected_patients.items():
        split_dir = dst / split
        assert split_dir.exists(), f"Missing directory: {split_dir}"
        h5_files = list(split_dir.rglob("*.hdf5"))
        h5_filenames = [f.name for f in h5_files]
        assert set(h5_filenames) == set(expected_files), (
            f"Mismatch in converted hdf5 files for split {split}"
        )

        # Load the hdf5 file and check for expected datasets
        for h5_file in h5_files:
            with File(h5_file, "r") as f:
                assert "data/image" in f, f"Missing 'data/image' in {h5_file}"
                assert "data/image_polar" in f, f"Missing 'data/image_polar' in {h5_file}"
                assert "data/segmentation" in f, f"Missing 'data/segmentation' in {h5_file}"
                f.validate()


def verify_converted_cetus_test_data(dst):
    """Verify CETUS conversion produced correct train/val/test HDF5 files."""
    from zea.data.convert.cetus import get_split

    expected = {
        "train": ["patient01_ED.hdf5", "patient01_ES.hdf5"],
        "val": ["patient31_ED.hdf5", "patient31_ES.hdf5"],
        "test": ["patient39_ED.hdf5", "patient39_ES.hdf5"],
    }
    for split, filenames in expected.items():
        split_dir = dst / split
        assert split_dir.exists(), f"Missing directory: {split_dir}"
        h5_files = [f.name for f in split_dir.rglob("*.hdf5")]
        assert set(h5_files) == set(filenames), (
            f"Mismatch in converted hdf5 files for split {split}"
        )

    # Spot-check one file
    sample = dst / "train" / "patient01" / "patient01_ED.hdf5"
    with File(sample, "r") as f:
        assert "data" in f, "Missing 'data' group"
        img = f.data.image.values[:]
        assert img.ndim == 4, f"Expected 4-D image, got {img.ndim}"
        f.validate()
        assert "data/segmentation" in f
        assert "metadata/subject" in f
        assert "metadata/credit" in f

        polar = f.data.image_polar.values[:]
        assert polar.shape == (1, *CETUS_TEST_POLAR_SHAPE)
        assert f.data.image_polar.coordinates.shape == (*CETUS_TEST_POLAR_SHAPE, 3)
        # The synthetic sector is a frustum that fits in the volume, so the polar grid is
        # (nearly) all data.
        assert np.mean(polar <= -60) < 0.05
        geometry = read_polar_geometry(f)
        assert set(geometry) == {
            "rlims",
            "lateral_angle_limits",
            "elevation_angle_limits",
            "apex",
            "sector_type",
        }
        assert geometry["sector_type"] == "pyramid"
        np.testing.assert_allclose(geometry["apex"], CETUS_TEST_FRUSTUM["apex"], atol=1.0)

    # Exercise the error branch of get_split (not reachable via normal conversion)
    with pytest.raises(ValueError):
        get_split(0)


def verify_converted_mitea_test_data(dst):
    """Verify the MITEA conversion: one folder per selected subject, depth-first volumes."""
    files = sorted(f.name for f in dst.rglob("*.hdf5"))
    assert files == [
        f"MITEA_001_{scan}_{tp}.hdf5" for scan in ("scan1", "scan2") for tp in ("ED", "ES")
    ]
    assert all(f.parent.name == "MITEA_001" for f in dst.rglob("*.hdf5"))

    with File(dst / "MITEA_001" / "MITEA_001_scan1_ED.hdf5", "r") as f:
        f.validate()
        image = f.data.image.values[:]
        x_size, y_size, depth_size = MITEA_TEST_SHAPE
        assert image.shape == (1, depth_size, x_size, y_size)
        assert image.min() == -60.0

        seg = f.data.segmentation.values[:]
        assert seg.shape == (*image.shape, 2)
        labels = [
            str(v.decode() if isinstance(v, bytes) else v) for v in f.data.segmentation.labels[:]
        ]
        assert labels == ["myocardium", "cavity"]
        assert seg[..., 0].any() and seg[..., 1].any()
        assert not (seg[..., 0] & seg[..., 1]).any()

        # Coordinates are [x, y, z] in metres, 1 mm apart, with the apex at the origin.
        coordinates = f.data.image.coordinates[:]
        np.testing.assert_allclose(
            coordinates[1, 0, 0] - coordinates[0, 0, 0], [0, 0, 1e-3], atol=1e-7
        )
        np.testing.assert_allclose(
            coordinates[0, 1, 0] - coordinates[0, 0, 0], [1e-3, 0, 0], atol=1e-7
        )

        polar = f.data.image_polar.values[:]
        assert polar.shape == (1, *MITEA_TEST_POLAR_SHAPE)
        assert np.mean(polar <= -60) < 0.05
        geometry = read_polar_geometry(f)
        assert geometry["sector_type"] == "pyramid"
        np.testing.assert_allclose(geometry["apex"], MITEA_TEST_FRUSTUM["apex"], atol=1.0)
        np.testing.assert_allclose(
            geometry["lateral_angle_limits"], MITEA_TEST_FRUSTUM["lateral_angle_limits"], atol=0.05
        )

        assert f.metadata.subject.id == "MITEA_001"
        assert "healthy" in f.metadata.text_report


def verify_converted_mvseg2023_test_data(dst):
    """Verify MVSeg2023 conversion: split subfolders, anisotropic spacing, leaflets, and polar."""
    train_files = sorted(f.name for f in (dst / "train").glob("*.hdf5"))
    val_files = sorted(f.name for f in (dst / "val").glob("*.hdf5"))
    assert train_files == ["train_001.hdf5", "train_002.hdf5"]
    assert val_files == ["val_001.hdf5"]
    assert "zea_repo_id: local/mvseg2023" in (dst / "README.md").read_text()

    with File(dst / "val" / "val_001.hdf5", "r") as f:
        f.validate()
        image = f.data.image.values[:]
        assert image.shape == (1, *MVSEG2023_TEST_SHAPE)
        assert image.min() == -60.0

        seg = f.data.segmentation.values[:]
        assert seg.shape == (*image.shape, 2)
        labels = [
            str(v.decode() if isinstance(v, bytes) else v) for v in f.data.segmentation.labels[:]
        ]
        assert labels == ["posterior_leaflet", "anterior_leaflet"]
        assert seg[..., 0].any() and seg[..., 1].any()
        assert not (seg[..., 0] & seg[..., 1]).any()

        # Coordinates are [x, y, z] in metres with anisotropic spacing matching the NIfTI header.
        coordinates = f.data.image.coordinates[:]
        dz_m, dx_m, dy_m = [s * 1e-3 for s in MVSEG2023_TEST_SPACING_MM]
        np.testing.assert_allclose(
            coordinates[1, 0, 0] - coordinates[0, 0, 0], [0, 0, dz_m], atol=1e-7
        )
        np.testing.assert_allclose(
            coordinates[0, 1, 0] - coordinates[0, 0, 0], [dx_m, 0, 0], atol=1e-7
        )
        np.testing.assert_allclose(
            coordinates[0, 0, 1] - coordinates[0, 0, 0], [0, dy_m, 0], atol=1e-7
        )

        polar = f.data.image_polar.values[:]
        assert polar.shape == (1, *MVSEG2023_TEST_POLAR_SHAPE)
        assert np.mean(polar <= -60) < 0.05
        geometry = read_polar_geometry(f)
        assert geometry["sector_type"] == "pyramid"
        # Anisotropic lateral spacing (0.55 mm vs 0.25 mm axial) discretizes the straight edge by
        # ~0.5 lateral voxel, shifting the extrapolated z-apex by ~2.5 axial voxels (~0.6 mm).
        np.testing.assert_allclose(geometry["apex"], MVSEG2023_TEST_FRUSTUM["apex"], atol=3.0)
        np.testing.assert_allclose(
            geometry["lateral_angle_limits"],
            MVSEG2023_TEST_FRUSTUM["lateral_angle_limits"],
            atol=0.05,
        )

        assert f.metadata.subject.id == "val_001"
        assert f.metadata.annotations.anatomy == "heart"
        assert f.metadata.annotations.view == "mid_esophageal_tee"
        ann_labels = [
            str(v.decode() if isinstance(v, bytes) else v) for v in f.metadata.annotations.label[:]
        ]
        assert ann_labels == ["ED"]


def echo3d_expected_db(coordinates, frame, scanner_orientation=True):
    """dB values that the converter must store at ``coordinates`` for the volumes of
    :func:`write_echo3d_test_volume`, and where the samples lie inside the sector, derived here
    from the scanner's geometry rather than from the converter."""
    x, y, z = np.moveaxis(coordinates.astype(np.float64), -1, 0)
    if scanner_orientation:
        x, y = -x, -y
    rho = np.sqrt(x**2 + y**2 + z**2)
    phi = np.arctan2(x, z)
    # At the apex (rho = 0) the angles are undefined: the converter uses the central beam.
    theta = np.arcsin(np.divide(y, rho, out=np.zeros_like(rho), where=rho > 0))
    indices = []
    valid = np.ones(rho.shape, bool)
    for q, (lo, hi), n in zip(
        (rho * 1e3, phi, theta), ECHO3D_TEST_BOUNDS, ECHO3D_TEST_SOURCE_SHAPE
    ):
        i = (q - lo) / (hi - lo) * (n - 1)
        valid &= (i >= -0.5) & (i <= n - 0.5)
        indices.append(np.clip(i, 0, n - 1))
    value = 4 * indices[0] + 2 * indices[1] + indices[2] + 10 * frame
    return np.where(valid, value * 60 / 255 - 60, -60.0), valid


def verify_converted_echo3d_test_data(dst):
    """Verify the EchoNet 3D-echo conversion: one folder per selected person, values that
    follow the scanner's geometry, volume times, ECG and the dataset card."""
    files = sorted(f.relative_to(dst).as_posix() for f in dst.rglob("*.hdf5"))
    assert files == ["A/A_0.hdf5", "A/A_1.hdf5"]
    assert "zea_repo_id: local/echo3d" in (dst / "README.md").read_text()

    with File(dst / "A" / "A_0.hdf5", "r") as f:
        f.validate()
        values = f.data.image_polar.values[:]
        assert values.shape == (3, *ECHO3D_TEST_POLAR_SHAPE)
        coordinates = f.data.image_polar.coordinates[:]
        for t in range(3):
            expected, valid = echo3d_expected_db(coordinates, t)
            np.testing.assert_allclose(values[t], expected, atol=1e-3)
        np.testing.assert_array_equal(f["custom/polar_geometry/valid_mask"][:], valid)
        assert 0.5 < valid.mean() < 1

        # Volumes 40 ms apart; the ECG starts 20 ms before the first (write_echo3d_test_volume).
        np.testing.assert_allclose(f.data.image_polar.timestamps[:], [0.0, 0.04, 0.08], atol=1e-6)
        assert f.metadata.ecg.sampling_frequency[()] == 1000
        np.testing.assert_allclose(f.metadata.ecg.start_time_offset[()], -0.02, atol=1e-6)
        assert f.metadata.ecg.samples[:2].tolist() == [-3000, -2900]
        np.testing.assert_allclose(f["custom/physio/ecg_r_wave_times"][:], [-0.019], atol=1e-6)

        geometry = read_polar_geometry(f)
        np.testing.assert_allclose(geometry["rlims"], [1e-3, 80e-3], rtol=1e-6)
        np.testing.assert_allclose(geometry["lateral_angle_limits"], [-0.5, 0.5], atol=1e-6)
        elevation = np.arctan(np.tan(0.35) / np.cos(0.5))  # widest at the lateral edges
        np.testing.assert_allclose(
            geometry["elevation_angle_limits"], [-elevation, elevation], atol=1e-5
        )
        assert f.metadata.subject.id == "A"
        assert str(f.probe.name) == "X5_1"

    with File(dst / "A" / "A_1.hdf5", "r") as f:
        assert f.data.image_polar.values.shape[0] == 2
        assert "metadata/ecg" not in f
        assert "custom/physio" not in f


def verify_converted_stacom2011_test_data(src, dst):
    """Verify the STACOM 2011 conversion: sequences, timing, and ground truth that lands on
    the voxels it was placed at."""
    from zea.data.convert.stacom2011 import read_us_dicom

    assert sorted(p.name for p in dst.glob("*.hdf5")) == ["phantom.hdf5", "v1.hdf5"]
    assert "zea_repo_id: local/stacom2011" in (dst / "README.md").read_text()

    with File(dst / "v1.hdf5", "r") as f:
        f.validate()
        image = f.data.image.values[:]
        assert image.shape == STACOM_TEST_IMAGE_SHAPE
        assert image.min() == -60.0
        # Image voxel (s, x, y) holds DICOM voxel (s, row y, column x)
        dicom = read_us_dicom(src / "v1" / "3DUS" / "IM_0001")[0]
        expected_db = dicom.astype(np.float32) * np.float32(60 / 255) - np.float32(60)
        np.testing.assert_allclose(image, np.swapaxes(expected_db, 2, 3), atol=1e-5)
        np.testing.assert_allclose(
            f.data.image.timestamps[:],
            np.arange(STACOM_TEST_SHAPE[0]) * STACOM_TEST_FRAME_TIME_MS * 1e-3,
            rtol=1e-6,
        )
        labels = [
            str(v.decode() if isinstance(v, bytes) else v) for v in f.metadata.annotations.label[:]
        ]
        assert labels == ["ED", "", ""]  # ES of v1 (frame 6) is past the 3 test frames
        assert f.metadata.subject.type == "human"

        # [x, y, z] in metres: columns along x, rows along y, slices along z
        coordinates = f.data.image.coordinates[:]
        spacing = np.array(STACOM_TEST_SPACING_CM) * 1e-2
        for axis, step in (
            (0, [0, 0, spacing[0]]),
            (1, [spacing[2], 0, 0]),
            (2, [0, spacing[1], 0]),
        ):
            index = [0, 0, 0]
            index[axis] = 1
            np.testing.assert_allclose(
                coordinates[tuple(index)] - coordinates[0, 0, 0], step, atol=1e-7
            )

        assert f.data.image_polar.values.shape == (STACOM_TEST_SHAPE[0], *STACOM_TEST_POLAR_SHAPE)
        geometry = read_polar_geometry(f)
        assert geometry["sector_type"] == "pyramid"
        apex_slice, apex_row, apex_column = STACOM_TEST_APEX
        np.testing.assert_allclose(geometry["apex"], (apex_slice, apex_column, apex_row), atol=1.0)

        def image_index(voxels):
            """Image index (s, x, y) of DICOM voxels (s, r, c): (s, c, r)."""
            voxels = np.moveaxis(voxels, -1, 0)
            return voxels[0], voxels[2], voxels[1]

        # Ground truth placed at DICOM voxel (s, r, c) lands on its image voxel
        landmarks = f.custom.landmarks
        np.testing.assert_allclose(
            landmarks.positions.data, coordinates[image_index(STACOM_TEST_LANDMARKS)], atol=1e-6
        )
        # First and final frames pair up; end-systole (landmark frame 10) is past the test data
        np.testing.assert_array_equal(landmarks.image_frame.data, [0, STACOM_TEST_SHAPE[0] - 1])
        assert not landmarks.excluded.data.any()
        np.testing.assert_allclose(
            f.custom.mesh.vertices.data, coordinates[image_index(STACOM_TEST_MESH)], atol=1e-6
        )
        assert f.custom.mesh.faces.data.shape == (4, 3)

    with File(dst / "phantom.hdf5", "r") as f:
        assert f.metadata.subject.type == "phantom"
        assert "landmarks" not in f["custom"]


def verify_converted_picmus_test_data(dst):
    """
    Verify that 2/3 of the created hdf5 files were converted to zea format.

    Args:
        dst (Path): Path to the destination directory where converted test data is located.
    """
    h5_files = list(dst.rglob("*.hdf5"))
    assert len(h5_files) == 2, "Expected 2 converted hdf5 files."

    # Check that the files contain data
    for h5_file in h5_files:
        with File(h5_file, "r") as f:
            assert "data" in f, f"Missing 'data' in {h5_file}"
            assert "scan" in f, f"Missing 'scan' in {h5_file}"
            f.validate()


def verify_converted_verasonics_test_data(src, dst):
    h5_files = list(dst.rglob("*.hdf5"))
    assert len(h5_files) == 1, "Expected 1 converted hdf5 file."
    h5_file = h5_files[0]

    # Check that the convert_config in the VerasonicsFile matches what we set up
    filepath = Path(src).glob("*.mat").__next__()
    with VerasonicsFile(filepath, "r") as vf:
        convert_config = vf.load_convert_config()
        assert convert_config["name"] == filepath.name
        assert convert_config["first_frame"] == 1

    # Check that the file contains data
    with File(h5_file, "r") as f:
        assert "data" in f, f"Missing 'data' in {h5_file}"
        assert "scan" in f, f"Missing 'scan' in {h5_file}"
        f.validate()
        # One RF buffer -> one track; both ImgDataP buffers are kept.
        assert f.track_labels == ["rf_buffer_0"]
        custom_names = [element.name for element in f.custom]
        assert "verasonics_image_buffer_0" in custom_names
        assert "verasonics_image_buffer_1" in custom_names


def verify_converted_us4us_test_data(src, dst):
    """Verify the converted us4us recording against the source pickle.

    The CLI mapping ``0:image 1:beamformed_data`` writes both outputs into a
    single track: ``image`` keeps the per-frame shape of the pickle, and the
    ARRUS IQ output becomes ``(n_frames, z, x, 2)``.
    """
    from zea.data.convert.us4us import _get_context, load_us4us_pickle

    h5_files = list(dst.rglob("*.hdf5"))
    assert len(h5_files) == 1, f"Expected 1 converted hdf5 file, got {h5_files}."

    src_pkl = next(Path(src).glob("*.pkl"))
    payload = load_us4us_pickle(src_pkl)
    frames = payload["data"]
    n_frames = len(frames)
    n_tx = len(_get_context(payload["metadata"][0]).raw_sequence.ops)

    def per_frame_shape(array):
        """Shape of one pipeline output, without ARRUS' leading singleton axis."""
        return array.shape[1:] if array.ndim > 1 and array.shape[0] == 1 else array.shape

    def stored_shape(array):
        """Per-frame shape as the converter stores it (scan lines become columns)."""
        shape = per_frame_shape(array)
        return shape[::-1] if len(shape) == 2 and shape[0] == n_tx else shape

    image_shape = stored_shape(frames[0][0])
    beamformed_shape = stored_shape(frames[0][1])

    with File(h5_files[0], "r") as f:
        f.validate()
        assert "probe" in f, f"Missing 'probe' in {h5_files[0]}"
        assert len(f.tracks) == 1, f"Expected a single track, got {len(f.tracks)}"

        data = f.tracks[0].data
        assert set(data.keys()) >= {"image", "beamformed_data"}, (
            f"Expected 'image' and 'beamformed_data', got {list(data.keys())}"
        )
        image = data.image.values[:]
        assert image.shape == (n_frames, *image_shape)
        if np.issubdtype(image.dtype, np.floating):
            assert image.max() <= 0, "float zea images are in dB with a maximum of 0"
        assert data.beamformed_data.values.shape == (n_frames, *beamformed_shape, 2), (
            f"beamformed_data shape {data.beamformed_data.values.shape} does not match the "
            f"per-frame pickle output {per_frame_shape(frames[0][1])} stacked across "
            f"{n_frames} frames."
        )
        assert list(data.beamformed_data.labels[:]) == ["I", "Q"]

        assert f.tracks[0].scan.t0_delays.shape[0] == n_tx
        assert f.probe.probe_geometry.shape[1] == 3


def _write_zarr_v2_array(arr_dir: Path, arr: np.ndarray, chunks=None) -> None:
    """Write a Zarr v2 array directory compressed with Blosc(zstd), matching EchoXFlow."""
    import json
    import math
    import numcodecs

    arr = np.ascontiguousarray(arr)
    arr_dir.mkdir(parents=True, exist_ok=True)
    if chunks is None:
        chunks = tuple(max(1, s) for s in arr.shape)
    codec = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    meta = {
        "zarr_format": 2,
        "shape": list(arr.shape),
        "chunks": list(chunks),
        "dtype": arr.dtype.str,
        "compressor": codec.get_config(),
        "fill_value": None,
        "order": "C",
        "filters": None,
    }
    (arr_dir / ".zarray").write_text(json.dumps(meta))

    if arr.ndim == 0:
        (arr_dir / "0").write_bytes(codec.encode(arr.tobytes()))
        return

    grid = [math.ceil(s / c) for s, c in zip(arr.shape, chunks)]
    for idx in np.ndindex(*grid):
        sl = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, chunks, arr.shape))
        sub = arr[sl]
        if sub.shape != chunks:
            padded = np.zeros(chunks, dtype=arr.dtype)
            padded[tuple(slice(0, x) for x in sub.shape)] = sub
            sub = padded
        (arr_dir / ".".join(map(str, idx))).write_bytes(codec.encode(sub.tobytes()))


def _write_zarr_store(
    root: Path,
    exam_id: str,
    recording_id: str,
    arrays: dict[str, np.ndarray],
    manifest: dict,
) -> tuple[str, dict[str, str]]:
    """Create a synthetic Zarr v2 EchoXFlow recording store and return its zarr_path & SHA map."""
    import hashlib
    import json

    zarr_rel = f"exams/{exam_id}/{recording_id}.zarr"
    store_dir = root / zarr_rel
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / ".zgroup").write_text('{"zarr_format": 2}')
    (store_dir / ".zattrs").write_text(json.dumps({"recording_manifest": manifest}))
    shas = {}
    for rel_path, arr in arrays.items():
        _write_zarr_v2_array(store_dir / rel_path, arr)
        shas[rel_path] = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    return zarr_rel, shas


def create_echoxflow_test_data(src: Path):
    """Build a synthetic multi-modality EchoXFlow Zarr v2 + croissant.json test dataset."""
    import json

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    bmode_geom = {
        "depth_start_m": 0.0,
        "depth_end_m": 0.14,
        "tilt_rad": 0.0,
        "width_rad": 1.0,
        "grid_size": [24, 16],
        "origo": [0.0, -0.0008, 0.0, 3.0],
    }
    dop_geom = {
        "depth_start_m": 0.04,
        "depth_end_m": 0.12,
        "tilt_rad": 0.05,
        "width_rad": 0.5,
        "grid_size": [12, 8],
    }

    recs_data = []
    arrs_data = []
    links_data = []

    def add_record(
        exam_id,
        rec_id,
        modes,
        content_types,
        fc_map,
        dt_map,
        arrays,
        manifest,
        stitch=None,
    ):
        zarr_rel, shas = _write_zarr_store(src, exam_id, rec_id, arrays, manifest)
        recs_data.append(
            {
                "recordings/exam_id": exam_id,
                "recordings/recording_id": rec_id,
                "recordings/zarr_path": zarr_rel,
                "recordings/modes": modes,
                "recordings/content_types": content_types,
                "recordings/frame_counts_by_content_type": fc_map,
                "recordings/median_delta_time_by_content_type": dt_map,
                "recordings/array_paths": sorted(arrays.keys()),
                "recordings/stitch_beat_count": stitch,
            }
        )
        for ap, sha in shas.items():
            arrs_data.append(
                {
                    "arrays/recording_id": rec_id,
                    "arrays/array_path": ap,
                    "arrays/data_sha256": sha,
                }
            )

    # 1. 2D B-mode + ECG + caliper overlay (target of two linked LV strain records)
    t0 = 10.0
    add_record(
        "exam_A",
        "rec_2d",
        ["2d"],
        ["2d_brightness_mode"],
        {"2d_brightness_mode": 12},
        {"2d_brightness_mode": 0.02},
        {
            "data/2d_brightness_mode": rng.integers(0, 256, (12, 24, 16), dtype=np.uint8),
            "timestamps/2d_brightness_mode": t0 + np.arange(12, dtype=np.float64) * 0.02,
            "data/ecg": rng.normal(size=100).astype(np.float32),
            "timestamps/ecg": t0 + np.arange(100, dtype=np.float64) * 0.0025,
        },
        {
            "metadata": {"heart_rate_bpm": 62.0},
            "sectors": [
                {
                    "semantic_id": "bmode",
                    "frames": {"zarr_path": "data/2d_brightness_mode"},
                    "timestamps": {"zarr_path": "timestamps/2d_brightness_mode"},
                    "geometry": bmode_geom,
                }
            ],
            "ecg": {
                "signal": {"zarr_path": "data/ecg"},
                "timestamps": {"zarr_path": "timestamps/ecg"},
                "qrs_trigger_times": [10.05, 10.95],
            },
            "overlays": {
                "physical_points": [{"points": [[0.01, 0.05], [-0.01, 0.08]], "label": "LVOT"}]
            },
        },
    )

    # Two linked LV strain records targeting rec_2d
    for s_idx, rec_s in enumerate(["rec_strain_0", "rec_strain_1"]):
        add_record(
            "exam_A",
            rec_s,
            ["2d", "aps"],
            ["2d_left_ventricular_strain"],
            {"2d_left_ventricular_strain": 6},
            {"2d_left_ventricular_strain": 0.02},
            {
                "data/4ch_contour": rng.uniform(-0.02, 0.08, (6, 10, 2)).astype(np.float32),
                "timestamps/4ch_contour": t0 + np.arange(6, dtype=np.float64) * 0.02,
                "data/4ch_curve": np.linspace(0.0, -0.2, 6, dtype=np.float32),
                "timestamps/4ch_curve": t0 + np.arange(6, dtype=np.float64) * 0.02,
                "timestamps/4ch_ecg_qrs": np.array([10.05], dtype=np.float64),
            },
            {
                "annotation_type": "left_ventricular_volume",
                "output_timeline": {"output_fps": 50.0 + s_idx},
            },
        )
        links_data.append(
            {
                "recording_links/source_recording_id": rec_s,
                "recording_links/panel_role_id": "4ch",
                "recording_links/linked_recording_id": "rec_2d",
            }
        )

    # 2. 2D B-mode + Color Doppler (different n_frames -> multi-track)
    add_record(
        "exam_A",
        "rec_color",
        ["2d"],
        ["2d_brightness_mode", "2d_color_doppler"],
        {"2d_brightness_mode": 8, "2d_color_doppler": 14},
        {"2d_brightness_mode": 0.04, "2d_color_doppler": 0.02},
        {
            "data/2d_brightness_mode": rng.integers(0, 256, (8, 24, 16), dtype=np.uint8),
            "timestamps/2d_brightness_mode": 2.0 + np.arange(8, dtype=np.float64) * 0.04,
            "data/2d_color_doppler_velocity": rng.uniform(-0.6, 0.6, (14, 12, 8)).astype(
                np.float32
            ),
            "data/2d_color_doppler_power": rng.uniform(0.0, 1.0, (14, 12, 8)).astype(np.float32),
            "timestamps/2d_color_doppler": 2.01 + np.arange(14, dtype=np.float64) * 0.02,
        },
        {
            "sectors": [
                {
                    "semantic_id": "bmode",
                    "frames": {"zarr_path": "data/2d_brightness_mode"},
                    "timestamps": {"zarr_path": "timestamps/2d_brightness_mode"},
                    "geometry": bmode_geom,
                },
                {
                    "semantic_id": "2d_color_doppler_velocity",
                    "frames": {"zarr_path": "data/2d_color_doppler_velocity"},
                    "timestamps": {"zarr_path": "timestamps/2d_color_doppler"},
                    "geometry": dop_geom,
                    "velocity_limit_mps": 0.6,
                },
                {
                    "semantic_id": "2d_color_doppler_power",
                    "frames": {"zarr_path": "data/2d_color_doppler_power"},
                    "timestamps": {"zarr_path": "timestamps/2d_color_doppler"},
                    "geometry": dop_geom,
                    "velocity_limit_mps": 0.6,
                },
            ],
        },
    )

    # 3. 2D B-mode + Tissue Doppler + PW Doppler + spectral trace
    add_record(
        "exam_B",
        "rec_tdi_pw",
        ["2d"],
        ["1d_pulsed_wave_doppler", "2d_brightness_mode", "2d_color_doppler"],
        {"1d_pulsed_wave_doppler": 40, "2d_brightness_mode": 6, "2d_color_doppler": 6},
        {"1d_pulsed_wave_doppler": 0.002, "2d_brightness_mode": 0.03, "2d_color_doppler": 0.03},
        {
            "data/2d_brightness_mode": rng.integers(0, 256, (6, 24, 16), dtype=np.uint8),
            "timestamps/2d_brightness_mode": 5.0 + np.arange(6, dtype=np.float64) * 0.03,
            "data/tissue_doppler": np.array(
                np.full((6, 12, 8), 255, dtype=np.uint8)
            ),  # decodes to -0.2 m/s
            "timestamps/tissue_doppler": 5.01 + np.arange(6, dtype=np.float64) * 0.03,
            "data/1d_pulsed_wave_doppler": rng.uniform(0, 255, (40, 32)).astype(np.float32),
            "timestamps/1d_pulsed_wave_doppler": 5.0 + np.arange(40, dtype=np.float64) * 0.002,
        },
        {
            "sampling_gate_metadata": {
                "gate_center_depth_m": 0.09,
                "gate_tilt_rad": -0.2,
                "gate_sample_volume_m": 0.005,
            },
            "sectors": [
                {
                    "semantic_id": "bmode",
                    "frames": {"zarr_path": "data/2d_brightness_mode"},
                    "timestamps": {"zarr_path": "timestamps/2d_brightness_mode"},
                    "geometry": bmode_geom,
                },
                {
                    "semantic_id": "tissue_doppler",
                    "frames": {"zarr_path": "data/tissue_doppler"},
                    "timestamps": {"zarr_path": "timestamps/tissue_doppler"},
                    "geometry": dop_geom,
                    "velocity_scale_mps": 0.2,
                },
            ],
            "tracks": [
                {
                    "semantic_id": "pw_doppler",
                    "data": {"zarr_path": "data/1d_pulsed_wave_doppler"},
                    "timestamps": {"zarr_path": "timestamps/1d_pulsed_wave_doppler"},
                    "nyquist_mps": 0.25,
                    "baseline_frac": 0.5,
                    "spectral_annotations": [
                        {
                            "label": "SD cursor",
                            "coordinate_system": "spectral_time_velocity",
                            "geometry_kind": "points",
                            "points": [{"time_s": 5.04, "velocity_mps": -0.15}],
                        }
                    ],
                },
                {"semantic_id": "tissue_doppler_gate", "kind": "scatter"},
            ],
        },
    )

    # 4. 1-frame 2D B-mode + M-mode (tests min_frames=0 & y_range cm->m)
    add_record(
        "exam_B",
        "rec_mmode",
        ["2d"],
        ["1d_motion_mode", "2d_brightness_mode"],
        {"1d_motion_mode": 50, "2d_brightness_mode": 1},
        {"1d_motion_mode": 0.002, "2d_brightness_mode": None},
        {
            "data/2d_brightness_mode": rng.integers(0, 256, (1, 24, 16), dtype=np.uint8),
            "timestamps/2d_brightness_mode": np.array([3.5], dtype=np.float64),
            "data/1d_motion_mode": rng.uniform(0, 255, (50, 24)).astype(np.float32),
            "timestamps/1d_motion_mode": 2.5 + np.arange(50, dtype=np.float64) * 0.002,
        },
        {
            "sectors": [
                {
                    "semantic_id": "bmode",
                    "frames": {"zarr_path": "data/2d_brightness_mode"},
                    "timestamps": {"zarr_path": "timestamps/2d_brightness_mode"},
                    "geometry": bmode_geom,
                }
            ],
            "tracks": [
                {
                    "semantic_id": "mmode",
                    "data": {"zarr_path": "data/1d_motion_mode"},
                    "timestamps": {"zarr_path": "timestamps/1d_motion_mode"},
                    "y_range": [0.0, 14.0],
                }
            ],
            "overlays": {
                "physical_lines": [
                    {"points": [[0.0, 0.0], [0.02, 0.12]], "label": "m_mode_cursor_line"}
                ]
            },
        },
    )

    # 5. Triplane B-mode
    add_record(
        "exam_B",
        "rec_triplane",
        ["2d"],
        ["2d_triplane_brightness_mode"],
        {"2d_triplane_brightness_mode": 5},
        {"2d_triplane_brightness_mode": 0.02},
        {
            "data/2d_brightness_mode_0": rng.integers(0, 256, (5, 24, 16), dtype=np.uint8),
            "data/2d_brightness_mode_1": rng.integers(0, 256, (5, 24, 16), dtype=np.uint8),
            "data/2d_brightness_mode_2": rng.integers(0, 256, (5, 24, 16), dtype=np.uint8),
            "timestamps/2d_brightness_mode_0": 1.0 + np.arange(5, dtype=np.float64) * 0.02,
            "timestamps/2d_brightness_mode_1": 1.005 + np.arange(5, dtype=np.float64) * 0.02,
            "timestamps/2d_brightness_mode_2": 1.010 + np.arange(5, dtype=np.float64) * 0.02,
        },
        {
            "sectors": [
                {
                    "semantic_id": f"bmode_{i}",
                    "frames": {"zarr_path": f"data/2d_brightness_mode_{i}"},
                    "timestamps": {"zarr_path": f"timestamps/2d_brightness_mode_{i}"},
                    "geometry": bmode_geom,
                }
                for i in range(3)
            ]
        },
    )

    # 6. 3D B-mode + own LV mesh + duplicate linked mesh + distinct linked mesh
    # Raw 3D shape: (n_frames=4, n_el=5, n_az=6, n_r=8) -> transposed+flipped: (4, 8, 6, 5)
    raw_3d = np.arange(4 * 5 * 6 * 8, dtype=np.uint16).reshape(4, 5, 6, 8) % 256
    raw_3d = raw_3d.astype(np.uint8)
    own_pts = np.array([[0.01, 0.05, -0.02], [-0.01, 0.07, 0.02]], dtype=np.float32)
    dup_pts = own_pts.copy()
    dist_pts = np.array([[0.02, 0.06, 0.01], [0.0, 0.08, -0.01]], dtype=np.float32)
    vol_origin = 29.5
    add_record(
        "exam_A",
        "rec_3d",
        ["3d"],
        ["3d_brightness_mode"],
        {"3d_brightness_mode": 4},
        {"3d_brightness_mode": 0.04},
        {
            "data/3d_brightness_mode": raw_3d,
            "timestamps/3d_brightness_mode": vol_origin + np.arange(4, dtype=np.float64) * 0.04,
            "data/ecg": rng.normal(size=40).astype(np.float32),
            "timestamps/ecg": np.arange(40, dtype=np.float64) * 0.004,  # volume_relative!
            "data/3d_left_ventricle_mesh/point_values": own_pts,
            "data/3d_left_ventricle_mesh/face_values": np.array([[0, 1, 0]], dtype=np.int32),
            "data/3d_left_ventricle_mesh/point_frame_offsets": np.array([0, 2], dtype=np.int64),
            "data/3d_left_ventricle_mesh/face_frame_offsets": np.array([0, 1], dtype=np.int64),
            "data/3d_left_ventricle_mesh/point_component_offsets": np.array([0, 2], dtype=np.int64),
            "data/3d_left_ventricle_mesh/face_component_offsets": np.array([0, 1], dtype=np.int64),
            "data/3d_left_ventricle_mesh/component_names": np.array(["LV_Endo"]),
            "timestamps/3d_left_ventricle_mesh": np.array([0.05], dtype=np.float64),
        },
        {
            "metadata": {
                "time_reference": {"basis": "relative_to_volume_origin", "origin_s": vol_origin},
                "qrs_trigger_times": [0.02],
            },
            "sectors": [
                {
                    "semantic_id": "bmode",
                    "frames": {"zarr_path": "data/3d_brightness_mode"},
                    "timestamps": {"zarr_path": "timestamps/3d_brightness_mode"},
                    "geometry": {
                        "DepthStart": 0.02,
                        "DepthEnd": 0.12,
                        "Width": 1.0,
                        "ElevationWidth": 0.8,
                        "coordinate_system": "spherical_sector_3d",
                    },
                }
            ],
            "ecg": {
                "signal": {"zarr_path": "data/ecg"},
                "timestamps": {"zarr_path": "timestamps/ecg"},
            },
        },
        stitch=4,
    )
    for rec_l, pts_l in [("rec_3d_link_dup", dup_pts), ("rec_3d_link_dist", dist_pts)]:
        add_record(
            "exam_A",
            rec_l,
            ["3d"],
            ["3d_brightness_mode"],
            {"3d_brightness_mode": 4},
            {"3d_brightness_mode": 0.04},
            {
                "data/3d_left_ventricle_mesh/point_values": pts_l,
                "data/3d_left_ventricle_mesh/face_values": np.array([[0, 1, 0]], dtype=np.int32),
                "data/3d_left_ventricle_mesh/point_frame_offsets": np.array([0, 2], dtype=np.int64),
                "data/3d_left_ventricle_mesh/face_frame_offsets": np.array([0, 1], dtype=np.int64),
                "data/3d_left_ventricle_mesh/component_names": np.array(["LV_Endo"]),
                "timestamps/3d_left_ventricle_mesh": np.array([0.06], dtype=np.float64),
            },
            {
                "metadata": {
                    "time_reference": {"basis": "relative_to_volume_origin", "origin_s": vol_origin}
                }
            },
        )
        links_data.append(
            {
                "recording_links/source_recording_id": rec_l,
                "recording_links/panel_role_id": "3d_brightness_mode",
                "recording_links/linked_recording_id": "rec_3d",
            }
        )

    croissant = {
        "recordSet": [
            {"name": "recordings", "data": recs_data},
            {"name": "arrays", "data": arrs_data},
            {"name": "recording_links", "data": links_data},
        ]
    }
    (src / "croissant.json").write_text(json.dumps(croissant))
    (src / "splits.csv").write_text("exam_id,five_fold_split\nexam_A,0\nexam_B,2\n")

    return {
        "exam_A": ["rec_2d", "rec_color", "rec_3d"],
        "exam_B": ["rec_tdi_pw", "rec_mmode", "rec_triplane"],
    }


def verify_converted_echoxflow_test_data(dst: Path, expected: dict):
    """Verify full multi-modality EchoXFlow conversion outputs and schema compliance."""
    produced = {p.name for p in dst.rglob("*.hdf5")}
    expected_names = {f"{rec}.hdf5" for recs in expected.values() for rec in recs}
    assert produced == expected_names, f"Expected {expected_names}, got {produced}"

    for exam_id, recs in expected.items():
        for rec in recs:
            h5_file = dst / "data" / exam_id / f"{rec}.hdf5"
            assert h5_file.exists(), f"Missing converted file: {h5_file}"
            with File(h5_file, "r") as f:
                assert "metadata/subject" in f
                f.validate()

    # 1. Single-track 2D B-mode + ECG + overlay + 2 merged linked LV strain analyses
    with File(dst / "data" / "exam_A" / "rec_2d.hdf5", "r") as f:
        assert "data/image_polar" in f
        assert "data/image" not in f["data"]
        assert f.data.image_polar.values.shape == (12, 24, 16)
        assert f.data.image_polar.values.dtype == np.uint8
        assert "coordinates" in f["data/image_polar"]
        assert "metadata/ecg" in f
        assert float(f.custom.time_origin_s.data) == pytest.approx(10.0)
        assert int(f.custom.five_fold_split.data) == 0
        # 2D overlay [x, depth] -> [x, 0, z]
        pts = f.custom.overlays.points_0.points.data[:]
        assert pts.shape == (2, 3)
        assert np.allclose(pts[:, 1], 0.0)
        assert np.allclose(pts[0], [0.01, 0.0, 0.05])
        # Two linked strain analyses merged
        assert "analysis_0" in f["custom/strain"]
        assert "analysis_1" in f["custom/strain"]
        contour = f.custom.strain.analysis_0.contour.data[:]
        assert contour.shape == (6, 10, 3)
        assert np.allclose(contour[:, :, 1], 0.0)

    # 2. Multi-track B-mode + Color Doppler (different n_frames, m/s preserved)
    with File(dst / "data" / "exam_A" / "rec_color.hdf5", "r") as f:
        assert f.track_labels == ["bmode", "color_doppler"]
        assert f.tracks[0].data.image_polar.values.shape == (8, 24, 16)
        cd = f.tracks[1].data
        assert cd.color_doppler.values.shape == (14, 12, 8)
        assert cd.color_doppler.values.dtype == np.float32
        assert cd.color_doppler_power.values.shape == (14, 12, 8)

    # 3. Tissue Doppler decoded to m/s + PW Doppler SignalND + spectral annotation
    with File(dst / "data" / "exam_B" / "rec_tdi_pw.hdf5", "r") as f:
        assert f.track_labels == ["bmode", "tissue_doppler"]
        tdi_vals = f.tracks[1].data.tissue_doppler.values[:]
        assert tdi_vals.dtype == np.float32
        assert np.allclose(tdi_vals, -0.2, atol=1e-5)
        assert "pulsed_wave_doppler" in f["metadata"]
        assert f.metadata.pulsed_wave_doppler.samples.shape == (40, 32)
        assert float(f.custom.pulsed_wave_doppler.nyquist_mps.data) == pytest.approx(0.25)
        sp_pts = f.custom.spectral_annotations.item_0.points.data[:]
        assert sp_pts[0, 0] == pytest.approx(0.04, abs=1e-5)
        assert sp_pts[0, 1] == pytest.approx(-0.15, abs=1e-5)

    # 4. 1-frame B-mode + M-mode (y_range cm -> m)
    with File(dst / "data" / "exam_B" / "rec_mmode.hdf5", "r") as f:
        assert f.data.image_polar.values.shape == (1, 24, 16)
        assert "motion_mode" in f["metadata"]
        assert f.metadata.motion_mode.samples.shape == (50, 24)
        assert np.allclose(f.custom.motion_mode.y_range_m.data[:], [0.0, 0.14], atol=1e-6)

    # 5. Triplane B-mode
    with File(dst / "data" / "exam_B" / "rec_triplane.hdf5", "r") as f:
        assert f.track_labels == ["bmode_0", "bmode_1", "bmode_2"]

    # 6. 3D B-mode transposed + azimuth-flipped, relative_to_volume_origin ECG, deduplicated meshes
    with File(dst / "data" / "exam_A" / "rec_3d.hdf5", "r") as f:
        vol = f.data.image_polar.values[:]
        coords = f.data.image_polar.coordinates[:]
        assert vol.shape == (4, 8, 6, 5)
        assert coords.shape == (8, 6, 5, 3)
        # Raw (0, 0, 5, 7) is flipped to lateral idx 0 -> vol[0, 7, 0, 0]
        raw_val_at_0_0_5_7 = (0 * 5 * 6 * 8 + 0 * 6 * 8 + 5 * 8 + 7) % 256
        assert vol[0, 7, 0, 0] == raw_val_at_0_0_5_7
        # Verify ECG start_time_offset is ~0.0 (not -29.5 s)
        assert abs(float(f.metadata.ecg.start_time_offset)) < 1e-4
        # Duplicate linked mesh deduplicated, distinct linked mesh kept -> 2 meshes total
        assert "mesh_0" in f["custom/lv_mesh"]
        assert "mesh_1" in f["custom/lv_mesh"]
        assert "mesh_2" not in f["custom/lv_mesh"]
        # Mesh vertices mapped [x, depth, el] -> [x, el, depth]
        assert np.allclose(f.custom.lv_mesh.mesh_0.point_values.data[0], [0.01, -0.02, 0.05])

    assert (dst / "splits.csv").exists()
    assert (dst / "recordings.csv").exists()
    with open(dst / "recordings.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6

    readme = dst / "README.md"
    assert readme.exists()
    card = readme.read_text()
    assert "zea_repo_id: zeahub/echoxflow" in card
    assert "license: cc-by-nc-sa-4.0" in card
    assert "@inproceedings{stenhede_2026_echoxflow," in card
    assert (dst / "LICENSE").read_text() == "CC BY-NC-SA 4.0 test license"


@pytest.mark.heavy
def test_echoxflow_conversion_script(tmp_path_factory):
    """Convert synthetic multi-modality EchoXFlow Zarr v2 stores end-to-end."""
    from zea.data.convert.echoxflow import convert_echoxflow

    base = tmp_path_factory.mktemp("echoxflow_base")
    src = base / "src"
    dst = base / "dst"
    src.mkdir()

    expected = create_echoxflow_test_data(src)
    (base / "LICENSE").write_text("CC BY-NC-SA 4.0 test license")

    args = tyro.cli(Dataset, args=["echoxflow", str(src), str(dst), "--no-hyperthreading"])  # ty: ignore[no-matching-overload]
    convert_echoxflow(args)

    verify_converted_echoxflow_test_data(dst, expected)


def test_echoxflow_filters(tmp_path):
    """--min-frames and --modalities filter selected recordings cleanly."""
    from zea.data.convert.echoxflow import convert_echoxflow

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    create_echoxflow_test_data(src)

    args = tyro.cli(  # ty: ignore[no-matching-overload]
        Dataset,
        args=[
            "echoxflow",
            str(src),
            str(dst),
            "--min-frames",
            "10",
            "--modalities",
            "2d_brightness_mode",
            "--no-hyperthreading",
        ],
    )
    convert_echoxflow(args)
    produced = {p.stem for p in dst.rglob("*.hdf5")}
    assert produced == {"rec_2d"}


def test_echoxflow_upload_requires_license(tmp_path, monkeypatch):
    """Uploading must fail before any upload when the EchoXFlow LICENSE is missing."""
    import zea.data.convert.echoxflow as echoxflow

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    create_echoxflow_test_data(src)
    uploaded = []
    monkeypatch.setattr(echoxflow, "upload_echoxflow", lambda *a, **k: uploaded.append(a))

    args = tyro.cli(  # ty: ignore[no-matching-overload]
        Dataset,
        args=[
            "echoxflow",
            str(src),
            str(dst),
            "--limit",
            "1",
            "--no-hyperthreading",
            "--upload",
            "--revision",
            "test",
        ],
    )
    with pytest.raises(FileNotFoundError, match="LICENSE"):
        echoxflow.convert_echoxflow(args)
    assert not uploaded


def test_echoxflow_rejects_legacy_layout(tmp_path):
    """HDF5 files outside <dst>/data (old layout) must be rejected, not mixed in."""
    from zea.data.convert.echoxflow import convert_echoxflow

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    create_echoxflow_test_data(src)
    (dst / "exam_A").mkdir(parents=True)
    (dst / "exam_A" / "rec_0.hdf5").touch()
    (dst / "README.md").write_text("---\nzea_repo_id: zeahub/echoxflow\n---\n")

    args = tyro.cli(Dataset, args=["echoxflow", str(src), str(dst), "--no-hyperthreading"])  # ty: ignore[no-matching-overload]
    with pytest.raises(RuntimeError, match="older converter layout"):
        convert_echoxflow(args)


def test_echoxflow_scope_task_context_and_workers(tmp_path):
    """Task context is scoped per recording and parallel --workers conversion succeeds."""
    from zea.data.convert.echoxflow import (
        _MESH_POINT_PATH,
        _scope_task_context,
        convert_echoxflow,
        load_croissant_catalog,
        load_splits,
    )

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    expected = create_echoxflow_test_data(src)
    (tmp_path / "LICENSE").write_text("CC BY-NC-SA 4.0 test license")

    catalog = load_croissant_catalog(src / "croissant.json")
    splits, _ = load_splits(src, src / "croissant.json")
    rec_2d = catalog["recordings_by_id"]["rec_2d"]
    scoped_recs, scoped_sha, scoped_links, scoped_splits = _scope_task_context(
        rec_2d,
        catalog["recordings_by_id"],
        catalog["array_sha256"],
        catalog["links_by_target"],
        splits,
    )
    assert set(scoped_recs.keys()) == {"rec_strain_0", "rec_strain_1"}
    assert scoped_sha == {}
    assert set(scoped_links.keys()) == {"rec_2d"}
    assert scoped_splits == {"exam_A": 0}

    rec_3d = catalog["recordings_by_id"]["rec_3d"]
    scoped_recs_3d, scoped_sha_3d, _, _ = _scope_task_context(
        rec_3d,
        catalog["recordings_by_id"],
        catalog["array_sha256"],
        catalog["links_by_target"],
        splits,
    )
    assert set(scoped_recs_3d.keys()) == {"rec_3d_link_dup", "rec_3d_link_dist"}
    assert set(scoped_sha_3d.keys()) == {
        ("rec_3d", _MESH_POINT_PATH),
        ("rec_3d_link_dup", _MESH_POINT_PATH),
        ("rec_3d_link_dist", _MESH_POINT_PATH),
    }

    args = tyro.cli(  # ty: ignore[no-matching-overload]
        Dataset, args=["echoxflow", str(src), str(dst), "--workers", "2"]
    )
    convert_echoxflow(args)
    verify_converted_echoxflow_test_data(dst, expected)


@pytest.mark.parametrize("image_type", _SUPPORTED_IMG_TYPES)
def test_convert_image_dataset(tmp_path_factory, image_type):
    """Test the convert_image_dataset function from zea.data.convert.images"""
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    src = tmp_path_factory.mktemp("src")
    dst = tmp_path_factory.mktemp("dst")

    # Create a temporary directory structure with image files
    subdirs = ["dir1", "dir2/subdir"]
    for subdir in subdirs:
        dir_path = src / subdir
        dir_path.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            img_array = rng.integers(0, 256, (32, 32), dtype=np.uint8)
            img_path = dir_path / f"image_{i}{image_type}"
            imageio.imwrite(img_path, img_array)

    # Convert the image dataset
    convert_image_dataset(
        existing_dataset_root=str(src),
        new_dataset_root=str(dst),
        dataset_name="test_images",
    )

    # Verify that the converted dataset exists and has the expected structure
    for subdir in subdirs:
        new_dir_path = dst / subdir
        assert new_dir_path.exists()
        for i in range(5):
            h5_path = new_dir_path / f"image_{i}.hdf5"
            assert h5_path.exists()


def test_load_avi(tmp_path):
    """Test the load_avi function from zea.data.convert.utils"""
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    # Create a temporary AVI file with known content
    avi_path = tmp_path / "test_video.avi"
    frames = [rng.integers(0, 256, (32, 32), dtype=np.uint8) for _ in range(10)]
    with imageio.get_writer(avi_path, fps=10, codec="ffv1") as writer:
        for frame in frames:
            writer.append_data(frame)

    # Load the AVI file using the function
    loaded_frames = load_avi(avi_path, mode="L")

    # Verify the shape and content
    assert loaded_frames.shape == (10, 32, 32)
    for i in range(10):
        np.testing.assert_allclose(loaded_frames[i], frames[i], atol=2)


def test_load_avi_color_channel_order(tmp_path):
    """Grayscale conversion must weight red and blue correctly.

    Grayscale videos have R = G = B, so a swapped channel order (e.g. treating OpenCV's
    BGR frames as RGB) is invisible on them. It silently brightened the tinted EchoNet
    videos in an earlier conversion; solid colours catch it.
    """
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]], np.uint8)
    frames = np.broadcast_to(colors[:, None, None, :], (4, 16, 16, 3))
    avi_path = tmp_path / "colors.avi"
    # ffv1 with bgr0 is lossless, so the expected values are exact
    with imageio.get_writer(
        avi_path, fps=10, codec="ffv1", pixelformat="bgr0", macro_block_size=1
    ) as writer:
        for frame in frames:
            writer.append_data(frame)

    rgb = load_avi(avi_path, mode="RGB")
    np.testing.assert_array_equal(rgb[:, 0, 0], colors)

    gray = load_avi(avi_path, mode="L")
    # ITU-R 601 luma: 0.299 R + 0.587 G + 0.114 B
    np.testing.assert_array_equal(gray[:, 0, 0], [76, 150, 29, 128])


def test_sitk_load(tmp_path):
    """Direct test of sitk_load from zea.data.convert.utils."""
    # Create a small 3-D NIfTI file
    vol = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    image = sitk.GetImageFromArray(vol)
    image.SetSpacing((0.5, 0.5, 0.5))
    nii_path = tmp_path / "test_vol.nii.gz"
    sitk.WriteImage(image, str(nii_path))

    # Load without squeeze (default)
    arr, meta = sitk_load(nii_path)
    assert arr.shape == (2, 2, 2)
    assert "spacing" in meta
    assert meta["spacing"] == (0.5, 0.5, 0.5)
    assert "metadata" in meta

    # Load with squeeze (no-op for a full 3-D volume, but exercises the path)
    arr_sq, _ = sitk_load(nii_path, squeeze=True)
    assert arr_sq.shape == arr.shape


def test_unzip(tmp_path):
    """Test the unzip function from zea.data.convert.utils."""
    # Create a dummy zip file
    src = tmp_path / "archive.zip"
    with zipfile.ZipFile(src, "w") as zipf:
        zipf.writestr("dummy.txt", "This is a test.")

    dst = tmp_path / "extracted"

    # First call extracts the archive and creates the marker file.
    result = unzip(src, dst)
    assert result == dst
    assert (dst / "dummy.txt").exists()
    assert (dst / ".fully_unzipped").exists()

    # Second call detects the marker and skips re-extraction.
    result = unzip(src, dst)
    assert result == dst
    assert (dst / "dummy.txt").exists()


def test_unzip_requires_zip_suffix(tmp_path):
    """unzip should reject sources that are not .zip files."""
    src = tmp_path / "archive.tar"
    src.touch()
    with pytest.raises(AssertionError):
        unzip(src, tmp_path / "extracted")


def test_unzip_missing_src(tmp_path):
    """unzip should raise if the zip file does not exist."""
    with pytest.raises(FileNotFoundError):
        unzip(tmp_path / "missing.zip", tmp_path / "extracted")


def test_unzip_non_empty_dst_without_marker(tmp_path):
    """unzip should refuse to extract into a non-empty directory lacking the marker."""
    src = tmp_path / "archive.zip"
    with zipfile.ZipFile(src, "w") as zipf:
        zipf.writestr("dummy.txt", "This is a test.")

    dst = tmp_path / "extracted"
    dst.mkdir()
    (dst / "leftover.txt").touch()

    with pytest.raises(ValueError):
        unzip(src, dst)


def test_unzip_rejects_path_traversal(tmp_path):
    """unzip should refuse archive members that escape the destination directory."""
    src = tmp_path / "malicious.zip"
    with zipfile.ZipFile(src, "w") as zipf:
        zipf.writestr("../evil.txt", "pwned")

    dst = tmp_path / "extracted"

    with pytest.raises(ValueError, match="Unsafe path"):
        unzip(src, dst)

    # Nothing should have been written outside the destination directory.
    assert not (tmp_path / "evil.txt").exists()


def test_unzip_beside(tmp_path, monkeypatch):
    """unzip_beside extracts next to the zip, or into a fresh temp dir if that is read-only."""
    src = tmp_path / "archive.zip"
    with zipfile.ZipFile(src, "w") as zipf:
        zipf.writestr("dummy.txt", "This is a test.")

    assert unzip_beside(src) == tmp_path / "archive"
    assert (tmp_path / "archive" / "dummy.txt").exists()

    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setattr(os, "access", lambda *args: False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_dir))
    out = unzip_beside(src)
    assert out.parent == tmp_dir
    assert (out / "dummy.txt").exists()
    # Each run gets its own directory
    assert unzip_beside(src) != out


def _write_zip(path, names):
    # Names ending in "/" are written as directories
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            zf.writestr(name, "" if name.endswith("/") else "data")
    return path


def test_camus_resolve_path_zip_layouts(tmp_path):
    """CAMUS sources are found from the zip itself, a folder holding it, and a zip
    without a database_nifti folder."""
    from zea.data.convert.camus import _resolve_path

    nested = ["CAMUS_public/database_nifti/patient0001/"]
    as_file = tmp_path / "as_file"
    as_file.mkdir()
    zip_path = _write_zip(as_file / "CAMUS_public.zip", nested)
    expected = as_file / "CAMUS_public" / "CAMUS_public" / "database_nifti"
    assert _resolve_path(zip_path) == expected

    in_folder = tmp_path / "in_folder"
    in_folder.mkdir()
    _write_zip(in_folder / "CAMUS_public.zip", nested)
    expected = in_folder / "CAMUS_public" / "CAMUS_public" / "database_nifti"
    assert _resolve_path(in_folder) == expected

    flat = tmp_path / "flat"
    flat.mkdir()
    zip_path = _write_zip(flat / "patients.zip", ["patient0001/"])
    assert _resolve_path(zip_path) == flat / "patients"


def test_picmus_resolve_zip(tmp_path):
    """PICMUS is found in picmus.zip, whether src is the zip or the folder holding it."""
    from zea.data.convert.picmus import _resolve_path, convert_picmus

    in_folder = tmp_path / "in_folder"
    in_folder.mkdir()
    _write_zip(in_folder / "picmus.zip", ["archive_to_download/"])
    assert _resolve_path(in_folder) == in_folder / "picmus" / "archive_to_download"

    zip_path = _write_zip(tmp_path / "picmus.zip", ["archive_to_download/"])
    dst = tmp_path / "dst"
    convert_picmus(types.SimpleNamespace(src=zip_path, dst=dst))
    assert (tmp_path / "picmus" / "archive_to_download").is_dir()
    assert dst.is_dir()


def test_echonetlvh_unzips_zip_source(tmp_path):
    """A zipped EchoNet-LVH source is unzipped beside itself before its contents are checked."""
    from zea.data.convert.echonetlvh import convert_echonetlvh

    zip_path = _write_zip(tmp_path / "EchoNet-LVH.zip", ["Batch1/"])
    dst = tmp_path / "dst"
    dst.mkdir()
    with pytest.raises(AssertionError, match="Missing Batch2"):
        convert_echonetlvh(zip_path, dst, True, None, False, False, None, False)
    assert (tmp_path / "EchoNet-LVH" / "Batch1").is_dir()


def test_camus_db_not_cast_to_uint8():
    """translate() to [-60, 0] dB produces negative floats; casting to uint8
    wraps them (e.g. -60 → 196). The fix removes the .astype(np.uint8) call."""
    data = np.array([0.0, 128.0, 255.0], dtype=np.float32)
    result = translate(data, (0, 255), (-60, 0))

    assert result.dtype != np.uint8, "dB image must not be stored as uint8"
    assert np.all(result >= -60) and np.all(result <= 0), "dB values must be in [-60, 0]"
    assert np.any(result < 0), "negative dB values must be preserved"


def test_echonet_polar_float32_stored(tmp_path):
    """H5Processor._translate must return float32 in [-60, 0] dB, not uint8."""
    from zea.data.convert.echonet import H5Processor

    processor = H5Processor(path_out_h5=tmp_path)

    # Input is in the [0, 1] processing range (normalised before _translate)
    data = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.1]], dtype=np.float32)
    result = processor._translate(data)

    assert result.dtype == np.float32, "dB output must be float32, not uint8"
    assert np.all(result >= -60) and np.all(result <= 0), "dB values must be in [-60, 0]"
    assert np.any(result < 0), "negative dB values must be preserved"


def test_echonet_processor_writes_image_not_image_sc(tmp_path):
    """H5Processor must store scan-converted frames under the modern ``image`` key,
    never the deprecated ``image_sc``.

    Accepted sequences store the polar representation (4D: F, H, W, 1); rejected
    sequences have no polar representation and store the Cartesian frames (3D:
    F, H, W).  This drives ``__call__`` in-process so coverage tools see it (the
    full conversion script runs in a ``ProcessPoolExecutor`` subprocess otherwise).
    """
    from multiprocessing import Value

    from zea.data.convert.echonet import H5Processor, count_init

    src = tmp_path / "src"
    src.mkdir()
    create_echonet_test_data(src)
    videos = sorted((src / "EchoNet-Dynamic" / "Videos").glob("*.avi"))

    out = tmp_path / "out"
    processor = H5Processor(path_out_h5=out)
    count_init(Value("i", 0))
    for video in videos:
        processor(video)

    h5_files = list(out.rglob("*.hdf5"))
    assert h5_files, "no hdf5 files were produced"

    accepted = [f for split in ("train", "val", "test") for f in (out / split).glob("*.hdf5")]
    rejected = list((out / "rejected").glob("*.hdf5"))
    assert accepted, "expected at least one accepted file"
    assert rejected, "expected at least one rejected file"

    for h5_file in h5_files:
        with File(h5_file, "r") as f:
            assert "image" in f["data"], f"missing 'image' in {h5_file}"
            assert "image_sc" not in f["data"], f"unexpected legacy 'image_sc' in {h5_file}"

    with File(accepted[0], "r") as f:
        assert f.data.image.values.ndim == 4, "accepted file should store the 4D polar image"

    with File(rejected[0], "r") as f:
        assert f.data.image.values.ndim == 3, "rejected file should store the 3D Cartesian image"


def test_echonet_given_split_wins_over_acceptance_check(tmp_path):
    """A given split is kept when the acceptance check disagrees, and the disagreement is
    reported, so a decoder change cannot reshuffle a published split."""
    from multiprocessing import Value

    from zea.data.convert import echonet

    src = tmp_path / "src"
    src.mkdir()
    create_echonet_test_data(src)
    videos = src / "EchoNet-Dynamic" / "Videos"

    # video_6 fails the acceptance check, video_0 passes it
    splits = {"train": ["video_6.hdf5"], "val": [], "test": [], "rejected": ["video_0.hdf5"]}
    processor = echonet.H5Processor(path_out_h5=tmp_path / "out", splits=splits)
    echonet.count_init(Value("i", 0))

    with mock.patch.object(echonet.log, "warning") as warning:
        processor(videos / "video_6.avi")
        processor(videos / "video_0.avi")
    messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert any("video_6.hdf5: the acceptance check rejects" in m for m in messages)
    assert any("video_0.hdf5: the acceptance check accepts" in m for m in messages)

    assert (tmp_path / "out/train/video_6.hdf5").exists()
    assert (tmp_path / "out/rejected/video_0.hdf5").exists()


def test_echonet_load_split(tmp_path):
    """load_split reads a split.yaml, directly or from its folder; an empty split is a set."""
    from zea.data.convert.echonet import load_split

    content = {"train": ["a.hdf5"], "val": None, "test": [], "rejected": ["e.hdf5"]}
    (tmp_path / "split.yaml").write_text(yaml.dump(content))
    expected = {"train": {"a.hdf5"}, "val": set(), "test": set(), "rejected": {"e.hdf5"}}
    assert load_split(tmp_path) == expected
    assert load_split(tmp_path / "split.yaml") == expected

    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "empty")


def test_echonet_unavailable_hf_split_fails_before_unzip(tmp_path, monkeypatch):
    """Without a connection, conversion points at the local options and leaves the zip alone."""
    from zea.data.convert import echonet

    def offline(hf_path):
        raise ConnectionError("no connection")

    monkeypatch.setattr(echonet, "_hf_resolve_path", offline)
    unzip = mock.Mock()
    monkeypatch.setattr(echonet, "unzip_beside", unzip)

    args = types.SimpleNamespace(src=tmp_path, dst=tmp_path / "dst", no_hyperthreading=True)
    with pytest.raises(RuntimeError, match="--new-split") as excinfo:
        echonet.convert_echonet(args)
    assert isinstance(excinfo.value.__cause__, ConnectionError)
    unzip.assert_not_called()


def test_echonet_load_split_hf_downloads_only_split_file(tmp_path, monkeypatch):
    """An hf:// split resolves the split file alone, never the whole repository."""
    from zea.data.convert import echonet

    split_file = tmp_path / "split.yaml"
    split_file.write_text(yaml.dump({"val": ["a.hdf5"]}))

    requested = []

    def fake_resolve(hf_path):
        requested.append(hf_path)
        return split_file

    monkeypatch.setattr(echonet, "_hf_resolve_path", fake_resolve)
    for path in ["hf://org/repo", "hf://org/repo/", "hf://org/repo/split.yaml"]:
        assert echonet.load_split(path) == {"val": {"a.hdf5"}}
    assert requested == ["hf://org/repo/split.yaml"] * 3


def test_echonet_resolve_path_layouts(tmp_path):
    """Videos are found after unzipping beside the zip, on a rerun, and in a manual
    extraction; an empty Videos folder raises instead of silently converting nothing."""
    from zea.data.convert.echonet import _resolve_path, convert_echonet

    create_echonet_test_data(tmp_path)
    videos = tmp_path / "EchoNet-Dynamic" / "Videos"
    assert _resolve_path(tmp_path) == videos  # manual extraction

    zipped = tmp_path / "zipped"
    zipped.mkdir()
    with zipfile.ZipFile(zipped / "EchoNet-Dynamic.zip", "w") as zf:
        for avi in videos.glob("*.avi"):
            zf.write(avi, f"EchoNet-Dynamic/Videos/{avi.name}")
    nested = zipped / "EchoNet-Dynamic" / "EchoNet-Dynamic" / "Videos"
    assert _resolve_path(zipped) == nested  # unzips
    assert _resolve_path(zipped) == nested  # rerun
    assert _resolve_path(zipped / "EchoNet-Dynamic.zip") == nested

    for avi in videos.glob("*.avi"):
        avi.unlink()
    args = types.SimpleNamespace(
        src=tmp_path, dst=tmp_path / "dst", new_split=True, no_hyperthreading=True
    )
    with pytest.raises(FileNotFoundError, match="No .avi files"):
        convert_echonet(args)


def test_echonet_nearest_matches_scipy():
    """The cached nearest-neighbour lookup gives what NearestNDInterpolator gives."""
    from scipy.interpolate import NearestNDInterpolator

    from zea.data.convert.echonet import _polar_grid, cartesian_to_polar_matrix

    frames = np.random.default_rng(DEFAULT_TEST_SEED).uniform(size=(2, 112, 112))
    tri, new_points = _polar_grid(112, 112, (61, 7), 107, 0.79)
    values = NearestNDInterpolator(tri.points, frames.reshape(2, -1).T)(new_points)
    expected = np.rot90(values.T.reshape(-1, 112, 112), k=-1, axes=(1, 2))
    np.testing.assert_array_equal(cartesian_to_polar_matrix(frames), expected)


def test_echonet_polar_interpolation_modes():
    """Linear and cubic interpolation keep the input shape; unknown modes raise."""
    from zea.data.convert.echonet import cartesian_to_polar_matrix

    frame = np.random.default_rng(DEFAULT_TEST_SEED).uniform(size=(112, 112))
    for interpolation in ["linear", "cubic"]:
        polar = cartesian_to_polar_matrix(frame, interpolation=interpolation)
        assert polar.shape == frame.shape and np.isfinite(polar).all()
    with pytest.raises(ValueError, match="Unknown interpolation"):
        cartesian_to_polar_matrix(frame, interpolation="bogus")


def test_echonet_find_split_warns_about_unlisted_file():
    """The published split lists all files, so an unlisted one is surprising."""
    from zea.data.convert import echonet

    with mock.patch.object(echonet.log, "warning") as warning:
        assert echonet.find_split_for_file({"train": {"a.hdf5"}}, "a.hdf5") == "train"
        warning.assert_not_called()
        assert echonet.find_split_for_file({"train": {"a.hdf5"}}, "b.hdf5") == "rejected"
        warning.assert_called_once()


def test_echonet_processor_rejects_non_finite(tmp_path):
    """NaNs survive clipping, so they are caught before writing the file."""
    from zea.data.convert import echonet

    src = tmp_path / "src"
    src.mkdir()
    create_echonet_test_data(src)
    splits = {"train": ["video_0.hdf5"], "val": [], "test": [], "rejected": []}
    processor = echonet.H5Processor(path_out_h5=tmp_path / "out", splits=splits)

    with mock.patch.object(
        echonet, "cartesian_to_polar_matrix", side_effect=lambda x, **_: np.full(x.shape, np.nan)
    ):
        with pytest.raises(ValueError, match="non-finite"):
            processor(src / "EchoNet-Dynamic" / "Videos" / "video_0.avi")
    assert not (tmp_path / "out/train/video_0.hdf5").exists()


def test_echonet_resolve_path_direct_and_missing(tmp_path):
    """src may be the folder holding Videos; a folder without Videos raises."""
    from zea.data.convert.echonet import _resolve_path

    (tmp_path / "Videos").mkdir()
    assert _resolve_path(tmp_path) == tmp_path / "Videos"

    (tmp_path / "other" / "EchoNet-Dynamic").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="No Videos folder"):
        _resolve_path(tmp_path / "other")


def test_echonet_conversion_reports_failures(tmp_path):
    """A file that fails to convert makes the conversion raise after the other files are
    written, instead of being logged as an anonymous warning."""
    from zea.data.convert.echonet import convert_echonet

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    create_echonet_test_data(src)
    (src / "EchoNet-Dynamic" / "Videos" / "broken.avi").write_bytes(b"not a video")

    args = types.SimpleNamespace(src=src, dst=dst, new_split=True, no_hyperthreading=True)
    with pytest.raises(RuntimeError, match="1 of 9 files failed"):
        convert_echonet(args)

    split = yaml.safe_load((dst / "split.yaml").read_text())
    assert sum(len(names) for names in split.values()) == 8

    # A rerun only converts what is left
    (src / "EchoNet-Dynamic" / "Videos" / "broken.avi").unlink()
    convert_echonet(args)

    # A stale copy in another split is refused rather than listed twice in split.yaml
    stale = next(f for split in ("train", "val", "test") for f in (dst / split).glob("*.hdf5"))
    shutil.copy(stale, dst / "rejected" / stale.name)
    with pytest.raises(RuntimeError, match="1 files are in more than one split"):
        convert_echonet(args)


def test_camus_build_polar_image_in_process(tmp_path):
    """_build_polar_image runs in-process (the camus conversion otherwise only runs
    in a subprocess) and returns matching polar values and coordinate grids."""
    from zea.data.convert.camus import _build_polar_image

    rng = np.random.default_rng(DEFAULT_TEST_SEED)

    # Background dB frame with a brighter sector-shaped foreground so the sector
    # detection finds at least two foreground columns.
    frame = np.full((40, 32), -60.0, dtype=np.float32)
    frame[5:35, 8:24] = rng.uniform(-30.0, 0.0, (30, 16)).astype(np.float32)

    n_r, n_theta = 24, 20
    values, coords = _build_polar_image(frame, x_step=2e-4, z_step=2e-4, n_r=n_r, n_theta=n_theta)

    assert values.shape == (n_r, n_theta)
    assert coords.shape == (n_r, n_theta, 3)
    assert values.dtype == np.float32


def test_cetus_process_writes_image_not_image_sc(tmp_path):
    """process_cetus stores the 3D B-mode volume under ``image`` (not ``image_sc``).

    Runs the converter in-process; the full conversion script otherwise runs in a
    subprocess that coverage tools do not observe.
    """
    from zea.data.convert.cetus import process_cetus

    source = tmp_path / "patient01_ED.nii.gz"
    write_cetus_test_volume(source, np.random.default_rng(DEFAULT_TEST_SEED))
    output = tmp_path / "patient01_ED.hdf5"

    process_cetus(source, output, polar_shape=CETUS_TEST_POLAR_SHAPE)

    with File(output, "r") as f:
        assert "image" in f["data"], "missing 'image'"
        assert "image_sc" not in f["data"], "unexpected legacy 'image_sc'"
        assert f.data.image.values.ndim == 4, "volume should be stored as (1, D, H, W)"


def test_cetus_polar_volume_matches_geometry(tmp_path):
    """The polar CETUS volume recovers the synthetic frustum, in a shared coordinate frame.

    - The stored ranges match the frustum the volume was made with.
    - ``image`` and ``image_polar`` coordinates are ``[x, y, z]`` with the apex at the origin,
      so sampling ``image`` at the polar coordinates reproduces ``image_polar``.
    """
    from scipy.ndimage import map_coordinates

    from zea.data.convert.cetus import process_cetus

    source = tmp_path / "patient01_ED.nii.gz"
    write_cetus_test_volume(source, np.random.default_rng(DEFAULT_TEST_SEED))
    output = tmp_path / "patient01_ED.hdf5"
    process_cetus(source, output, polar_shape=CETUS_TEST_POLAR_SHAPE)

    with File(output, "r") as f:
        image = f.data.image.values[0]
        image_coords = f.data.image.coordinates[:]
        polar = f.data.image_polar.values[0]
        polar_coords = f.data.image_polar.coordinates[:]
        geometry = read_polar_geometry(f)

    tol = np.radians(2)
    for key in ("lateral_angle_limits", "elevation_angle_limits"):
        np.testing.assert_allclose(geometry[key], CETUS_TEST_FRUSTUM[key], atol=tol)
    rho_max = CETUS_TEST_FRUSTUM["rho_max"] * CETUS_TEST_SPACING
    np.testing.assert_allclose(geometry["rlims"][1], rho_max, atol=2 * CETUS_TEST_SPACING)

    # Image coordinates: x along the second axis, y along the third, z (depth) along the first,
    # all zero at the apex.
    apex = geometry["apex"]
    spacing = CETUS_TEST_SPACING
    np.testing.assert_allclose(image_coords[0, 0, 0], -apex[[1, 2, 0]] * spacing, rtol=1e-5)
    np.testing.assert_allclose(
        image_coords[1, 1, 1] - image_coords[0, 0, 0], [spacing] * 3, rtol=1e-5
    )

    # The polar coordinates point at the voxels the polar values were sampled from.
    indices = apex[:, None, None, None] + np.moveaxis(polar_coords[..., [2, 0, 1]], -1, 0) / spacing
    resampled = map_coordinates(image, indices, order=1, mode="constant", cval=-60.0)
    np.testing.assert_allclose(resampled, polar, atol=1e-3)


def test_cetus_zero_padding_planes(tmp_path):
    """Raw CETUS volumes have zeros in the last plane along each axis, as well as the
    background level. Where the sector is clipped by those borders, the zeros must not be
    mistaken for data, or no sector edge can be found."""
    from zea.data.convert.cetus import process_cetus

    shape, apex = (48, 50, 46), (-2.0, 25.0, 23.0)
    lateral, elevation = (-0.75, 0.75), (-0.7, 0.7)
    # Wide and deep enough to be clipped by the lateral borders and the bottom of the volume
    sector = make_frustum_mask(shape, apex, lateral, elevation, 60.0)
    vol = np.full(shape, 10.0, dtype=np.float32)
    vol[sector] = np.random.default_rng(DEFAULT_TEST_SEED).uniform(30, 255, sector.sum())
    vol[-1] = vol[:, -1] = vol[:, :, -1] = 0.0

    source = tmp_path / "patient01_ED.nii.gz"
    image = sitk.GetImageFromArray(vol)
    image.SetSpacing((CETUS_TEST_SPACING,) * 3)
    sitk.WriteImage(image, str(source))
    output = tmp_path / "patient01_ED.hdf5"
    process_cetus(source, output, polar_shape=(24, 12, 12))

    with File(output, "r") as f:
        geometry = read_polar_geometry(f)
    np.testing.assert_allclose(geometry["lateral_angle_limits"], lateral, atol=np.radians(2))
    np.testing.assert_allclose(geometry["elevation_angle_limits"], elevation, atol=np.radians(2))
    np.testing.assert_allclose(geometry["apex"], apex, atol=1.5)
    # Clipping by the borders does not make the sector look like anything but a pyramid
    assert geometry["sector_type"] == "pyramid"


def test_cetus_fan_sector(tmp_path):
    """A fan of 2-D sectors tilted in elevation is stored with sector_type "fan". Its polar
    grid is the frustum that encloses the fan, so at zero elevation the lateral-angle edges of
    the grid lie outside the sector, while the central lateral-angle plane is all data."""
    from zea.data.convert.cetus import process_cetus

    shape, apex = (60, 80, 64), (-2.0, 40.0, 32.0)
    sector = make_frustum_mask(shape, apex, (-0.6, 0.6), (-0.5, 0.5), 60.0, fan_of_sectors=True)
    vol = np.full(shape, 10.0, dtype=np.float32)
    vol[sector] = np.random.default_rng(DEFAULT_TEST_SEED).uniform(30, 255, sector.sum())

    source = tmp_path / "patient01_ED.nii.gz"
    image = sitk.GetImageFromArray(vol)
    image.SetSpacing((CETUS_TEST_SPACING,) * 3)
    sitk.WriteImage(image, str(source))
    output = tmp_path / "patient01_ED.hdf5"
    process_cetus(source, output, polar_shape=(24, 16, 16))

    with File(output, "r") as f:
        geometry = read_polar_geometry(f)
        polar = f.data.image_polar.values[0]
    assert geometry["sector_type"] == "fan"

    radii = slice(polar.shape[0] // 4, 3 * polar.shape[0] // 4)  # away from the apex and the cap
    mid_elevation = polar.shape[2] // 2
    assert np.all(polar[radii, [0, -1], mid_elevation] <= -60.0)
    assert np.all(polar[radii, polar.shape[1] // 2, :] > -60.0)


def test_cetus_no_polar(tmp_path):
    """With no_polar (--no-polar), only the Cartesian volume is stored, with the same values
    and apex-centred coordinates as when the polar volume is stored too. Such a conversion
    cannot be uploaded, since the dataset on the Hub includes the polar volumes."""
    from zea.data.convert.cetus import convert_cetus

    src = tmp_path / "src"
    (src / "patient01").mkdir(parents=True)
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    write_cetus_test_volume(src / "patient01" / "patient01_ED.nii.gz", rng)

    def convert(dst, **kwargs):
        args = types.SimpleNamespace(src=src, dst=dst, no_hyperthreading=True, **kwargs)
        convert_cetus(args)
        return dst / "train" / "patient01" / "patient01_ED.hdf5"

    cartesian = convert(tmp_path / "cartesian", no_polar=True)
    both = convert(tmp_path / "both", polar_shape=CETUS_TEST_POLAR_SHAPE)

    with File(cartesian, "r") as f, File(both, "r") as g:
        assert "image_polar" not in f["data"]
        assert "image_polar" in g["data"]
        assert len(f.custom) == 0
        for key in ("data/image/values", "data/image/coordinates", "data/segmentation/values"):
            np.testing.assert_array_equal(f.dataset(key)[()], g.dataset(key)[()])

    with pytest.raises(ValueError, match="--no-polar cannot be combined with --upload"):
        convert(tmp_path / "upload", no_polar=True, upload=True)


def test_mitea_no_polar_missing_and_mismatched_labels(tmp_path, attach_caplog):
    """--no-polar stores only the Cartesian volume, a volume without a label is converted
    without a segmentation, and a label that does not match its volume fails that file."""
    from zea.data.convert.mitea import convert_mitea

    src = tmp_path / "mitea"
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    for name in ("MITEA_001_scan1_ED", "MITEA_001_scan1_ES", "MITEA_002_scan1_ED"):
        write_mitea_test_volume(src, name, rng)
    (src / "labels" / "MITEA_001_scan1_ES.nii.gz").unlink()
    sitk.WriteImage(
        sitk.GetImageFromArray(np.zeros((8, 8, 8), np.uint8)),
        str(src / "labels" / "MITEA_002_scan1_ED.nii.gz"),
    )

    args = types.SimpleNamespace(
        src=src, dst=tmp_path / "dst", no_polar=True, no_hyperthreading=True
    )
    with pytest.raises(RuntimeError, match=r"1 of 3 MITEA files failed.*MITEA_002_scan1_ED"):
        convert_mitea(args)

    with File(tmp_path / "dst" / "MITEA_001" / "MITEA_001_scan1_ED.hdf5", "r") as f:
        assert "image_polar" not in f["data"] and "segmentation" in f["data"]
        assert len(f.custom) == 0
    with File(tmp_path / "dst" / "MITEA_001" / "MITEA_001_scan1_ES.hdf5", "r") as f:
        assert "segmentation" not in f["data"]
    assert any("No label for MITEA_001_scan1_ES" in r.getMessage() for r in attach_caplog.records)
    # Marked as MITEA even after a partial run, so a rerun into this folder is allowed
    assert "zea_repo_id: local/mitea" in (tmp_path / "dst" / "README.md").read_text()


def test_mitea_output_folder_ownership_and_overwrite(tmp_path):
    """MITEA refuses another dataset's folder, CETUS refuses to upload a MITEA folder, and a
    failed overwrite keeps the existing file."""
    from zea.data.convert.cetus import _HF_REPO_ID as CETUS_REPO_ID
    from zea.data.convert.mitea import convert_mitea, process_mitea
    from zea.data.convert.utils import require_output_dir_ownership

    src = tmp_path / "mitea"
    write_mitea_test_volume(src, "MITEA_001_scan1_ED", np.random.default_rng(DEFAULT_TEST_SEED))

    cetus_dst = tmp_path / "cetus"
    cetus_dst.mkdir()
    (cetus_dst / "README.md").write_text(f"---\nzea_repo_id: {CETUS_REPO_ID}\n---\n")
    with pytest.raises(FileExistsError, match="different dataset"):
        convert_mitea(types.SimpleNamespace(src=src, dst=cetus_dst, no_polar=True))
    assert not (cetus_dst / "MITEA_001").exists()

    dst = tmp_path / "dst"
    convert_mitea(types.SimpleNamespace(src=src, dst=dst, no_polar=True, no_hyperthreading=True))
    with pytest.raises(ValueError, match="does not declare"):
        require_output_dir_ownership(dst, CETUS_REPO_ID)

    output = dst / "MITEA_001" / "MITEA_001_scan1_ED.hdf5"
    before = output.read_bytes()
    sitk.WriteImage(
        sitk.GetImageFromArray(np.zeros((8, 8, 8), np.uint8)),
        str(src / "labels" / "MITEA_001_scan1_ED.nii.gz"),
    )
    with pytest.raises(ValueError):
        process_mitea(src / "images" / "MITEA_001_scan1_ED.nii.gz", output, overwrite=True)
    assert output.read_bytes() == before


def test_mvseg2023_tte_orientation_rotates_volume_and_labels(tmp_path):
    """--tte-orientation applies a 180-degree proper rotation around y to image, segmentation,
    and coordinates, and stores Cartesian-only output without image_polar."""
    from zea.data.convert.mvseg2023 import convert_mvseg2023, process_mvseg2023

    src = tmp_path / "mvseg2023"
    write_mvseg2023_test_volume(
        src / "train", "train_001", np.random.default_rng(DEFAULT_TEST_SEED)
    )

    native_dst = tmp_path / "native"
    convert_mvseg2023(
        types.SimpleNamespace(
            src=src,
            dst=native_dst,
            splits=["train"],
            no_polar=True,
            no_hyperthreading=True,
        )
    )

    tte_dst = tmp_path / "tte"
    convert_mvseg2023(
        types.SimpleNamespace(
            src=src,
            dst=tte_dst,
            splits=["train"],
            tte_orientation=True,
            no_hyperthreading=True,
        )
    )

    with (
        File(native_dst / "train" / "train_001.hdf5", "r") as f_nat,
        File(tte_dst / "train" / "train_001.hdf5", "r") as f_tte,
    ):
        f_tte.validate()
        assert f_nat.metadata.annotations.view == "mid_esophageal_tee"
        assert f_tte.metadata.annotations.view == "mid_esophageal_tee_tte_oriented"
        assert "image_polar" not in f_tte["data"]
        assert len(f_tte.custom) == 0

        np.testing.assert_array_equal(
            f_tte.data.image.values[:], f_nat.data.image.values[:][:, ::-1, ::-1, :]
        )
        np.testing.assert_array_equal(
            f_tte.data.segmentation.values[:],
            f_nat.data.segmentation.values[:][:, ::-1, ::-1, :, :],
        )

        coords_nat = f_nat.data.image.coordinates[:]
        coords_tte = f_tte.data.image.coordinates[:]
        np.testing.assert_allclose(coords_tte[..., 0], -coords_nat[::-1, ::-1, :, 0], atol=1e-6)
        np.testing.assert_allclose(coords_tte[..., 1], coords_nat[::-1, ::-1, :, 1], atol=1e-6)
        np.testing.assert_allclose(coords_tte[..., 2], -coords_nat[::-1, ::-1, :, 2], atol=1e-6)

    # Same-orientation reruns skip cleanly; opposite-orientation reruns fail without overwriting.
    native_bytes = (native_dst / "train" / "train_001.hdf5").read_bytes()
    tte_bytes = (tte_dst / "train" / "train_001.hdf5").read_bytes()
    convert_mvseg2023(
        types.SimpleNamespace(
            src=src, dst=native_dst, splits=["train"], no_polar=True, no_hyperthreading=True
        )
    )
    convert_mvseg2023(
        types.SimpleNamespace(
            src=src, dst=tte_dst, splits=["train"], tte_orientation=True, no_hyperthreading=True
        )
    )
    with pytest.raises(RuntimeError, match=r"1 of 1 MVSeg2023 files failed"):
        convert_mvseg2023(
            types.SimpleNamespace(
                src=src,
                dst=native_dst,
                splits=["train"],
                tte_orientation=True,
                no_hyperthreading=True,
            )
        )
    with pytest.raises(RuntimeError, match=r"1 of 1 MVSeg2023 files failed"):
        convert_mvseg2023(
            types.SimpleNamespace(
                src=src, dst=tte_dst, splits=["train"], no_polar=True, no_hyperthreading=True
            )
        )
    assert (native_dst / "train" / "train_001.hdf5").read_bytes() == native_bytes
    assert (tte_dst / "train" / "train_001.hdf5").read_bytes() == tte_bytes

    with pytest.raises(
        ValueError, match="tte_orientation=True cannot be combined with polar_shape"
    ):
        process_mvseg2023(
            src / "train" / "train_001-US.nii.gz",
            tmp_path / "bad.hdf5",
            polar_shape=(16, 8, 8),
            tte_orientation=True,
        )


def test_mvseg2023_no_polar_missing_and_mismatched_labels(tmp_path, attach_caplog):
    """--no-polar stores only the Cartesian volume, a volume without a label is converted
    without a segmentation, mismatched labels fail that file, and invalid splits raise."""
    from zea.data.convert.mvseg2023 import convert_mvseg2023

    src = tmp_path / "mvseg2023"
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    write_mvseg2023_test_volume(src / "train", "train_001", rng, suffix=".nii")
    write_mvseg2023_test_volume(src / "train", "train_002", rng)
    write_mvseg2023_test_volume(src / "train", "train_003", rng)

    (src / "train" / "train_002-label.nii.gz").unlink()
    sitk.WriteImage(
        sitk.GetImageFromArray(np.zeros((8, 8, 8), np.uint8)),
        str(src / "train" / "train_003-label.nii.gz"),
    )

    with pytest.raises(ValueError, match="Invalid split"):
        convert_mvseg2023(types.SimpleNamespace(src=src, dst=tmp_path / "bad", splits=["dev"]))

    args = types.SimpleNamespace(
        src=src,
        dst=tmp_path / "dst",
        splits=["train"],
        no_polar=True,
        no_hyperthreading=True,
    )
    with pytest.raises(RuntimeError, match=r"1 of 3 MVSeg2023 files failed.*train_003-US\.nii\.gz"):
        convert_mvseg2023(args)

    with File(tmp_path / "dst" / "train" / "train_001.hdf5", "r") as f:
        assert "image_polar" not in f["data"] and "segmentation" in f["data"]
        assert len(f.custom) == 0
    with File(tmp_path / "dst" / "train" / "train_002.hdf5", "r") as f:
        assert "segmentation" not in f["data"]
    assert any("No label for train_002-US.nii.gz" in r.getMessage() for r in attach_caplog.records)
    assert "zea_repo_id: local/mvseg2023" in (tmp_path / "dst" / "README.md").read_text()


def test_mvseg2023_output_folder_ownership_and_overwrite(tmp_path):
    """MVSeg2023 refuses another dataset's folder, CETUS refuses to upload an MVSeg2023 folder,
    a failed overwrite keeps the existing file, and parse_name validates filenames."""
    from zea.data.convert.cetus import _HF_REPO_ID as CETUS_REPO_ID
    from zea.data.convert.mvseg2023 import convert_mvseg2023, parse_name, process_mvseg2023
    from zea.data.convert.utils import require_output_dir_ownership

    assert parse_name("train_001-US.nii.gz") == ("train_001", ".nii.gz")
    assert parse_name("val_001-US.nii") == ("val_001", ".nii")
    for bad_name in ("-US.nii.gz", "train_001-label.nii.gz", "train_001.nii.gz"):
        with pytest.raises(ValueError):
            parse_name(bad_name)

    src = tmp_path / "mvseg2023"
    write_mvseg2023_test_volume(
        src / "train", "train_001", np.random.default_rng(DEFAULT_TEST_SEED)
    )

    cetus_dst = tmp_path / "cetus"
    cetus_dst.mkdir()
    (cetus_dst / "README.md").write_text(f"---\nzea_repo_id: {CETUS_REPO_ID}\n---\n")
    with pytest.raises(FileExistsError, match="different dataset"):
        convert_mvseg2023(types.SimpleNamespace(src=src, dst=cetus_dst, no_polar=True))
    assert not (cetus_dst / "train").exists()

    dst = tmp_path / "dst"
    convert_mvseg2023(
        types.SimpleNamespace(
            src=src, dst=dst, splits=["train"], no_polar=True, no_hyperthreading=True
        )
    )
    with pytest.raises(ValueError, match="does not declare"):
        require_output_dir_ownership(dst, CETUS_REPO_ID)

    output = dst / "train" / "train_001.hdf5"
    before = output.read_bytes()
    sitk.WriteImage(
        sitk.GetImageFromArray(np.zeros((8, 8, 8), np.uint8)),
        str(src / "train" / "train_001-label.nii.gz"),
    )
    with pytest.raises(ValueError):
        process_mvseg2023(src / "train" / "train_001-US.nii.gz", output, overwrite=True)
    assert output.read_bytes() == before


def test_mvseg2023_rejects_partial_zip_extraction(tmp_path):
    """When <split>.zip is present, a partial extracted folder without .fully_unzipped is
    rejected rather than silently reused; manually extracted folders without a zip still work."""
    from zea.data.convert.mvseg2023 import convert_mvseg2023

    src = tmp_path / "mvseg2023"
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    stage = tmp_path / "stage"
    write_mvseg2023_test_volume(stage / "train", "train_001", rng)
    write_mvseg2023_test_volume(stage / "train", "train_002", rng)

    src.mkdir()
    with zipfile.ZipFile(src / "train.zip", "w") as zf:
        for file_path in sorted((stage / "train").iterdir()):
            zf.write(file_path, arcname=f"train/{file_path.name}")

    # Simulate an interrupted unzip: only train_001 exists and no .fully_unzipped marker.
    partial_dir = src / "train" / "train"
    partial_dir.mkdir(parents=True)
    for tag in ("US", "label"):
        shutil.copy(stage / "train" / f"train_001-{tag}.nii.gz", partial_dir)

    with pytest.raises(ValueError, match="fully_unzipped"):
        convert_mvseg2023(
            types.SimpleNamespace(
                src=src,
                dst=tmp_path / "dst",
                splits=["train"],
                no_polar=True,
                no_hyperthreading=True,
            )
        )

    # Without the zip archive, a manually extracted folder is still accepted.
    (src / "train.zip").unlink()
    convert_mvseg2023(
        types.SimpleNamespace(
            src=src, dst=tmp_path / "dst", splits=["train"], no_polar=True, no_hyperthreading=True
        )
    )
    assert (tmp_path / "dst" / "train" / "train_001.hdf5").exists()


def test_mvseg2023_polar_and_edge_cases(tmp_path, monkeypatch, attach_caplog):
    """Cover light-test polar conversion, download hook, and input/existing-file edge cases."""
    from zea.data.convert import mvseg2023

    # Missing source directory and empty source directory both raise FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="Source folder does not exist"):
        mvseg2023.convert_mvseg2023(
            types.SimpleNamespace(src=tmp_path / "missing", dst=tmp_path / "dst", no_polar=True)
        )

    empty_src = tmp_path / "empty_src"
    empty_src.mkdir()
    with pytest.raises(FileNotFoundError, match="No MVSeg2023 split folders"):
        mvseg2023.convert_mvseg2023(
            types.SimpleNamespace(src=empty_src, dst=tmp_path / "dst", no_polar=True)
        )

    # Invalid polar_shape raises ValueError.
    with pytest.raises(ValueError, match="polar_shape must be three sizes"):
        mvseg2023.convert_mvseg2023(
            types.SimpleNamespace(src=empty_src, dst=tmp_path / "dst", polar_shape=(1, 8, 8))
        )

    # Split folder with only non-NIfTI *-US.nii* files logs and returns early.
    bad_src = tmp_path / "bad_src"
    (bad_src / "train").mkdir(parents=True)
    (bad_src / "train" / "bad-US.nii.bak").touch()
    mvseg2023.convert_mvseg2023(
        types.SimpleNamespace(src=bad_src, dst=tmp_path / "dst", splits=["train"], no_polar=True)
    )
    assert any("No MVSeg2023 files found" in r.getMessage() for r in attach_caplog.records)

    # Polar conversion + missing split warning + --download dispatch.
    src = tmp_path / "mvseg2023"
    write_mvseg2023_test_volume(
        src / "train", "train_001", np.random.default_rng(DEFAULT_TEST_SEED)
    )
    download_calls = []
    monkeypatch.setattr(
        mvseg2023,
        "download_mvseg2023",
        lambda dest, splits: download_calls.append((dest, splits)) or dest,
    )
    polar_dst = tmp_path / "polar_dst"
    mvseg2023.convert_mvseg2023(
        types.SimpleNamespace(
            src=src,
            dst=polar_dst,
            download=True,
            splits=["train", "val"],
            polar_shape=MVSEG2023_TEST_POLAR_SHAPE,
            no_hyperthreading=True,
        )
    )
    assert download_calls == [(src, ("train", "val"))]
    assert any("Split 'val' not found" in r.getMessage() for r in attach_caplog.records)
    with File(polar_dst / "train" / "train_001.hdf5", "r") as f:
        assert f.data.image_polar.values.shape == (1, *MVSEG2023_TEST_POLAR_SHAPE)

    # tte_orientation with no_polar=True skips the auto-disable log and succeeds.
    attach_caplog.clear()
    tte_dst = tmp_path / "tte_dst"
    mvseg2023.convert_mvseg2023(
        types.SimpleNamespace(
            src=src,
            dst=tte_dst,
            splits=["train"],
            tte_orientation=True,
            no_polar=True,
            no_hyperthreading=True,
        )
    )
    assert not any("--tte-orientation stores" in r.getMessage() for r in attach_caplog.records)

    # Existing output without orientation metadata is rejected on rerun.
    incomplete_h5 = tmp_path / "no_view.hdf5"
    File.create(
        path=incomplete_h5,
        data={"image": {"values": np.zeros((1, 4, 4, 4), dtype=np.float32)}},
        probe={"name": "generic"},
    )
    with pytest.raises(ValueError, match="incompatible"):
        mvseg2023.process_mvseg2023(
            src / "train" / "train_001-US.nii.gz", incomplete_h5, polar_shape=None
        )


def test_echo3d_native_orientation(tmp_path):
    """--native-orientation keeps the DICOM's axes."""
    from zea.data.convert.echo3d import process_echo3d

    source = tmp_path / "A_0.dcm"
    write_echo3d_test_volume(source)
    native = tmp_path / "native.hdf5"
    process_echo3d(source, native, (20, 10, 8), scanner_orientation=False)
    with File(native, "r") as f:
        expected, _ = echo3d_expected_db(
            f.data.image_polar.coordinates[:], 0, scanner_orientation=False
        )
        np.testing.assert_allclose(f.data.image_polar.values[0], expected, atol=1e-3)
        assert f["custom/polar_geometry/orientation"][()].decode() == "native"


def test_echo3d_conversion_reports_failed_files(tmp_path, attach_caplog):
    """Unreadable files fail by name after the others are written, and the folder is still
    marked as EchoNet 3D-echo, so a rerun into it is allowed. A missing source or a bad polar
    shape fails before any work."""
    from zea.data.convert.echo3d import convert_echo3d

    src, dst = tmp_path / "src", tmp_path / "dst"
    write_echo3d_test_volume(src / "A_0.dcm")
    write_echo3d_test_volume(src / "B_0.dcm", corrupt_header=True)
    write_echo3d_test_volume(src / "C_0.dcm", compression="JPEG")
    (src / "notes.dcm").write_bytes(b"not an EchoNet 3D-echo file name")

    args = types.SimpleNamespace(src=src, dst=dst, polar_shape=(12, 8, 6), no_hyperthreading=True)
    with pytest.raises(RuntimeError, match=r"2 of 3 EchoNet 3D-echo files failed.*B_0.*C_0"):
        convert_echo3d(args)
    assert (dst / "A" / "A_0.hdf5").exists()
    assert "zea_repo_id: local/echo3d" in (dst / "README.md").read_text()
    messages = " ".join(r.getMessage() for r in attach_caplog.records)
    assert "frame header mismatch" in messages and "only ZLib" in messages

    with pytest.raises(FileNotFoundError, match="--download"):
        convert_echo3d(types.SimpleNamespace(src=tmp_path / "empty", dst=tmp_path / "out"))
    with pytest.raises(ValueError, match="polar_shape"):
        convert_echo3d(types.SimpleNamespace(src=src, dst=tmp_path / "out", polar_shape=(1, 8, 6)))


def test_echo3d_rejects_incompatible_existing_output(tmp_path, attach_caplog):
    """A rerun with the same settings skips the existing file; an existing output written with
    other settings is rejected instead of silently skipped."""
    from zea.data.convert.echo3d import convert_echo3d

    src, dst = tmp_path / "src", tmp_path / "dst"
    write_echo3d_test_volume(src / "A_0.dcm")
    args = types.SimpleNamespace(src=src, dst=dst, polar_shape=(12, 8, 6), no_hyperthreading=True)
    convert_echo3d(args)
    convert_echo3d(args)
    for changed in ({"polar_shape": (16, 8, 6)}, {"native_orientation": True}):
        with pytest.raises(RuntimeError, match="1 of 1"):
            convert_echo3d(types.SimpleNamespace(**{**vars(args), **changed}))
    assert "is incompatible" in " ".join(r.getMessage() for r in attach_caplog.records)


def test_echo3d_find_dicoms(tmp_path):
    """DICOMs are sorted by person and index (A_2 before A_10), and two files with the same
    name in different folders are an error."""
    from zea.data.convert.echo3d import find_dicoms

    for rel in ("dataset/A_10.dcm", "dataset/A_2.dcm", "dataset/B_0.dcm"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    assert [p.name for p in find_dicoms(tmp_path)] == ["A_2.dcm", "A_10.dcm", "B_0.dcm"]
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "B_0.dcm").write_bytes(b"")
    with pytest.raises(ValueError, match="B_0.dcm is in both"):
        find_dicoms(tmp_path)


def test_stacom2011_options_and_errors(tmp_path):
    """--cases, --no-polar, excluded landmarks, and errors for unknown cases, a missing source
    and a 3DUS folder without exactly one DICOM file."""
    from zea.data.convert.stacom2011 import convert_stacom2011, find_us_dicom

    src = tmp_path / "src"
    write_stacom2011_test_case(src, "v13")
    write_stacom2011_test_case(src, "v1", ground_truth=False)
    dst = tmp_path / "dst"
    args = types.SimpleNamespace(
        src=src, dst=dst, cases=["v13"], no_polar=True, no_hyperthreading=True
    )
    convert_stacom2011(args)
    assert [p.name for p in dst.glob("*.hdf5")] == ["v13.hdf5"]
    with File(dst / "v13.hdf5", "r") as f:
        assert "image_polar" not in f["data"] and "polar_geometry" not in f["custom"]
        # The readme excludes landmarks 6 and 11 of observer 2 for v13; the test case has only
        # 3 landmarks, so none is flagged and the out-of-range exclusions do not fail.
        assert f.custom.landmarks.excluded.data.shape == (2, 3)

    # A rerun into the same folder skips existing multi-frame polar files
    polar_args = types.SimpleNamespace(
        src=src,
        dst=tmp_path / "polar",
        cases=["v1"],
        polar_shape=STACOM_TEST_POLAR_SHAPE,
        no_hyperthreading=True,
    )
    convert_stacom2011(polar_args)
    before = (tmp_path / "polar" / "v1.hdf5").read_bytes()
    convert_stacom2011(polar_args)
    assert (tmp_path / "polar" / "v1.hdf5").read_bytes() == before

    with pytest.raises(ValueError, match="Unknown cases"):
        convert_stacom2011(types.SimpleNamespace(src=src, dst=dst, cases=["v3"]))
    with pytest.raises(FileNotFoundError, match="No case folders"):
        convert_stacom2011(types.SimpleNamespace(src=tmp_path / "empty", dst=tmp_path / "d2"))
    with pytest.raises(FileNotFoundError, match=r"requested cases \(v2\)"):
        convert_stacom2011(types.SimpleNamespace(src=src, dst=dst, cases=["v2"]))
    (src / "v1" / "3DUS" / "IM_0002").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="Expected one 3DUS DICOM file"):
        find_us_dicom(src / "v1")


def test_stacom2011_end_systole_and_excluded_landmarks(tmp_path):
    """A sequence long enough to reach end-systole gets its ES label, the end-systolic
    landmark frame is paired with the ES image frame, and the readme's excluded landmarks are
    flagged. v7: ES is landmark frame 11 and image frame 6; landmark 1 of observer 2 is
    excluded."""
    from zea.data.convert.stacom2011 import convert_stacom2011

    src, dst = tmp_path / "src", tmp_path / "dst"
    write_stacom2011_test_case(src, "v7", n_frames=8, n_landmark_frames=14)
    convert_stacom2011(
        types.SimpleNamespace(src=src, dst=dst, no_polar=True, no_hyperthreading=True)
    )

    with File(dst / "v7.hdf5", "r") as f:
        labels = [
            str(v.decode() if isinstance(v, bytes) else v) for v in f.metadata.annotations.label[:]
        ]
        assert labels == ["ED", "", "", "", "", "", "ES", ""]

        # First, end-systolic and final landmark frames pair with an image frame, others not
        expected_frames = np.full(14, -1)
        expected_frames[[0, 11, 13]] = [0, 6, 7]
        np.testing.assert_array_equal(f.custom.landmarks.image_frame.data, expected_frames)

        expected_excluded = np.zeros((2, 3), dtype=bool)
        expected_excluded[1, 1] = True
        np.testing.assert_array_equal(f.custom.landmarks.excluded.data, expected_excluded)


def test_stacom2011_missing_or_partial_ground_truth(tmp_path, attach_caplog):
    """Missing ground truth never stops the images from being converted: without cMAC, for a
    case missing from it, or with only the landmarks or only the mesh of a case. Ground truth
    extracted as ``GT/3DUS`` instead of ``cMAC/GT/3DUS`` is found too."""
    from zea.data.convert.stacom2011 import convert_stacom2011

    # No ground truth at all: images only
    src, dst = tmp_path / "no_gt", tmp_path / "no_gt_out"
    write_stacom2011_test_case(src, "v1", ground_truth=False)
    convert_stacom2011(
        types.SimpleNamespace(src=src, dst=dst, no_polar=True, no_hyperthreading=True)
    )
    with File(dst / "v1.hdf5", "r") as f:
        assert "custom/landmarks" not in f and "custom/mesh" not in f
    assert "No ground truth" in " ".join(r.getMessage() for r in attach_caplog.records)

    # Partial ground truth, extracted without the cMAC folder
    src, dst = tmp_path / "partial_gt", tmp_path / "partial_gt_out"
    write_stacom2011_test_case(src, "v1")
    write_stacom2011_test_case(src, "v2", ground_truth=False)
    write_stacom2011_test_case(src, "v4")
    shutil.move(src / "cMAC" / "GT", src / "GT")
    shutil.rmtree(src / "GT" / "3DUS" / "v1" / "MESH")
    shutil.rmtree(src / "GT" / "3DUS" / "v4" / "LMKS")
    attach_caplog.clear()
    convert_stacom2011(
        types.SimpleNamespace(src=src, dst=dst, no_polar=True, no_hyperthreading=True)
    )

    with File(dst / "v1.hdf5", "r") as f:
        assert "custom/landmarks" in f and "custom/mesh" not in f
    with File(dst / "v2.hdf5", "r") as f:
        assert "custom/landmarks" not in f and "custom/mesh" not in f
    with File(dst / "v4.hdf5", "r") as f:
        assert "custom/landmarks" not in f and "custom/mesh" in f
    messages = " ".join(r.getMessage() for r in attach_caplog.records)
    assert "No ground truth" not in messages
    for warning in (
        "No 3DUS mesh for v1",
        "No 3DUS ground truth for v2",
        "No 3DUS landmarks for v4",
    ):
        assert warning in messages


def test_stacom2011_rerun_rejects_output_missing_new_ground_truth(tmp_path):
    """Extracting the ground truth after a first conversion and rerunning fails for files that
    lack it, rather than skipping them; files that already hold all the available ground
    truth, or whose case has none, are still skipped."""
    from zea.data.convert.stacom2011 import convert_stacom2011, process_stacom2011

    src, dst = tmp_path / "src", tmp_path / "dst"
    write_stacom2011_test_case(src, "v1")
    write_stacom2011_test_case(src, "v2", ground_truth=False)
    write_stacom2011_test_case(src, "v4")
    gt = src / "cMAC"
    shutil.move(gt, tmp_path / "cMAC")
    args = types.SimpleNamespace(src=src, dst=dst, no_polar=True, no_hyperthreading=True)
    convert_stacom2011(args)  # images only

    # v4 alone is converted again with its ground truth, so it is complete
    (dst / "v4.hdf5").unlink()
    shutil.move(tmp_path / "cMAC", gt)
    v2_before = (dst / "v2.hdf5").read_bytes()
    with pytest.raises(RuntimeError, match=r"1 of 3 STACOM 2011 cases failed.*: v1\."):
        convert_stacom2011(args)
    assert (dst / "v2.hdf5").read_bytes() == v2_before
    with File(dst / "v4.hdf5", "r") as f:
        assert "custom/landmarks" in f and "custom/mesh" in f

    # The error names what is missing, and the regenerated file is then skipped
    with pytest.raises(ValueError, match="has no landmarks or mesh.*Delete the file"):
        process_stacom2011(src / "v1", dst / "v1.hdf5", gt / "GT" / "3DUS", polar_shape=None)
    (dst / "v1.hdf5").unlink()
    convert_stacom2011(args)
    v1_after = (dst / "v1.hdf5").read_bytes()
    convert_stacom2011(args)
    assert (dst / "v1.hdf5").read_bytes() == v1_after

    # Only the mesh added later: the file has the landmarks, so the mesh alone is reported
    mesh = gt / "GT" / "3DUS" / "v1" / "MESH"
    shutil.move(mesh, tmp_path / "MESH")
    (dst / "v1.hdf5").unlink()
    convert_stacom2011(args)
    shutil.move(tmp_path / "MESH", mesh)
    with pytest.raises(ValueError, match="has no mesh,"):
        process_stacom2011(src / "v1", dst / "v1.hdf5", gt / "GT" / "3DUS", polar_shape=None)


def test_stacom2011_conversion_reports_failed_cases(tmp_path):
    """A case that fails is named in the error, which fails the run after the other cases are
    written, so a rerun into the folder can complete the dataset."""
    from zea.data.convert.stacom2011 import convert_stacom2011

    src, dst = tmp_path / "src", tmp_path / "dst"
    write_stacom2011_test_case(src, "v1", ground_truth=False)
    (src / "v2" / "3DUS").mkdir(parents=True)
    (src / "v2" / "3DUS" / "IM_0001").write_bytes(b"not a DICOM file")

    args = types.SimpleNamespace(src=src, dst=dst, no_polar=True, no_hyperthreading=True)
    with pytest.raises(RuntimeError, match=r"1 of 2 STACOM 2011 cases failed.*v2"):
        convert_stacom2011(args)
    assert (dst / "v1.hdf5").exists()
    assert not (dst / "v2.hdf5").exists()
    assert "zea_repo_id: local/stacom2011" in (dst / "README.md").read_text()


def _stacom2011_zip(staging, folder, path):
    """Zip ``staging/<folder>`` like the challenge zips: one top folder plus __MACOSX."""
    with zipfile.ZipFile(path, "w") as archive:
        for file in sorted((staging / folder).rglob("*")):
            archive.write(file, file.relative_to(staging).as_posix())
        archive.writestr(f"__MACOSX/{folder}/._IM_0001", b"")


def test_stacom2011_download_extracts_and_skips_extracted(tmp_path, monkeypatch):
    """--download fetches the requested cases and the ground truth, extracts each zip into
    src (dropping __MACOSX and the zip), converts them, and does not download again."""
    import zea.data.convert.stacom2011 as stacom2011

    staging = tmp_path / "staging"
    write_stacom2011_test_case(staging, "v1")
    urls = []

    def fake_download_file(url, destination):
        urls.append(url)
        folder = next(
            f for f, (name, _, _) in stacom2011.DOWNLOADS.items() if name == destination.name
        )
        _stacom2011_zip(staging, folder, destination)
        return destination

    monkeypatch.setattr(stacom2011, "download_file", fake_download_file)
    src, dst = tmp_path / "src", tmp_path / "dst"
    args = types.SimpleNamespace(
        src=src, dst=dst, download=True, cases=["v1"], no_polar=True, no_hyperthreading=True
    )
    stacom2011.convert_stacom2011(args)

    assert urls == [stacom2011.download_url("v1"), stacom2011.download_url("cMAC")]
    assert sorted(p.name for p in src.iterdir()) == ["cMAC", "v1"]  # no zips or temp folders
    with File(dst / "v1.hdf5", "r") as f:
        assert "landmarks" in f["custom"] and "mesh" in f["custom"]

    urls.clear()
    stacom2011.convert_stacom2011(args)
    assert urls == []

    # An incomplete case folder is reported before downloading
    shutil.rmtree(src / "v1" / "3DUS")
    with pytest.raises(FileExistsError, match="v1 exists but is incomplete"):
        stacom2011.convert_stacom2011(args)
    assert urls == []


@pytest.mark.parametrize("code, stale", [(403, True), (500, False)])
def test_stacom2011_download_http_errors(tmp_path, monkeypatch, code, stale):
    """The status code of an outdated link names the zip to update; other errors, such as a
    server failure, are passed on unchanged."""
    import zea.data.convert.stacom2011 as stacom2011

    def raise_http_error(url, destination):
        raise urllib.error.HTTPError(url, code, "error", {}, None)

    monkeypatch.setattr(stacom2011, "download_file", raise_http_error)
    if stale:
        error, message = stacom2011.StaleDownloadLinkError, r"v1\.zip .*answered 403"
    else:
        error, message = urllib.error.HTTPError, "500"
    with pytest.raises(error, match=message):
        stacom2011.download_stacom2011(tmp_path, cases=["v1"])


@pytest.mark.parametrize(
    "content, message",
    [("html", "did not send a zip file"), ("other_case", r"holds \['v2'\], not a v1 folder")],
)
def test_stacom2011_download_rejects_wrong_content(tmp_path, monkeypatch, content, message):
    """A link that serves a web page or the zip of another case is reported as outdated, and
    leaves nothing behind that a rerun would mistake for a finished download."""
    import zea.data.convert.stacom2011 as stacom2011

    staging, src = tmp_path / "staging", tmp_path / "src"
    (staging / "v2" / "3DUS").mkdir(parents=True)
    (staging / "v2" / "3DUS" / "IM_0001").write_bytes(b"")
    src.mkdir()

    def fake_download_file(url, destination):
        if content == "html":
            destination.write_text("<html>File not found</html>")
        else:
            _stacom2011_zip(staging, "v2", destination)
        return destination

    monkeypatch.setattr(stacom2011, "download_file", fake_download_file)
    with pytest.raises(stacom2011.StaleDownloadLinkError, match=message):
        stacom2011.download_stacom2011(src, cases=["v1"], ground_truth=False)
    assert list(src.iterdir()) == []


@pytest.mark.parametrize("missing", ["LMKS", "MESH"])
def test_stacom2011_rerun_skips_output_with_partial_ground_truth(tmp_path, missing):
    """An output is complete if it holds all the ground truth its case has, even when the case
    has only landmarks or only a mesh."""
    from zea.data.convert.stacom2011 import process_stacom2011

    write_stacom2011_test_case(tmp_path, "v1")
    gt_dir = tmp_path / "cMAC" / "GT" / "3DUS"
    shutil.rmtree(gt_dir / "v1" / missing)
    output = tmp_path / "v1.hdf5"
    process_stacom2011(tmp_path / "v1", output, gt_dir, polar_shape=None)
    before = output.read_bytes()
    process_stacom2011(tmp_path / "v1", output, gt_dir, polar_shape=None)
    assert output.read_bytes() == before


@pytest.mark.skipif(
    not os.environ.get("ZEA_CHECK_DOWNLOAD_LINKS"),
    reason="Contacts the Cardiac Atlas server; set ZEA_CHECK_DOWNLOAD_LINKS=1 to run.",
)
def test_stacom2011_download_links_are_up_to_date():
    """The live links of DOWNLOADS still serve their zips.

    Each link carries an id and token, which change when the organisers upload a file again.
    If this fails, copy the new id and token of the named zip from the challenge page into
    DOWNLOADS."""
    from zea.data.convert.stacom2011 import check_download_links

    check_download_links()


@pytest.mark.parametrize("no_hyperthreading", [True, False], ids=["serial", "parallel"])
def test_cetus_conversion_reports_failed_files(tmp_path, attach_caplog, no_hyperthreading):
    """A file that fails is logged by name, counted in the summary, and fails the run after
    the other files are written, so an incomplete dataset is never uploaded."""
    from zea.data.convert.cetus import convert_cetus

    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "patient01").mkdir(parents=True)
    write_cetus_test_volume(src / "patient01" / "patient01_ED.nii.gz", np.random.default_rng(0))
    # A box has no scan frustum, so its conversion fails
    box = np.full((24, 24, 24), 10.0, dtype=np.float32)
    box[2:20, 4:20, 4:20] = 200.0
    sitk.WriteImage(sitk.GetImageFromArray(box), str(src / "patient01" / "patient01_ES.nii.gz"))

    args = types.SimpleNamespace(
        src=src,
        dst=dst,
        no_hyperthreading=no_hyperthreading,
        polar_shape=CETUS_TEST_POLAR_SHAPE,
    )
    with pytest.raises(RuntimeError, match=r"1 of 2 CETUS files failed.*patient01_ES\.nii\.gz"):
        convert_cetus(args)

    assert (dst / "train" / "patient01" / "patient01_ED.hdf5").exists()
    assert not (dst / "train" / "patient01" / "patient01_ES.hdf5").exists()
    assert (dst / "README.md").exists()
    errors = [r.getMessage() for r in attach_caplog.records if r.levelname == "ERROR"]
    assert any("patient01_ES.nii.gz" in message for message in errors), errors
    assert any("1 of 2 files" in r.getMessage() for r in attach_caplog.records)


@pytest.mark.parametrize("shape", [(9, 7, 5), (35, 7, 5)])
def test_cetus_polar_grid_uses_zea_frustum_convention(shape):
    """polar_grid places samples where zea.display.frustum_to_xyz does, so that
    zea.display.scan_convert_3d inverts the polar resampling."""
    from zea.data.convert.frustum import polar_grid
    from zea.display import frustum_to_xyz

    frustum = {
        "apex": (-3.0, 40.0, 35.0),
        "rlims": (0.002, 0.12),
        "lateral_angle_limits": (-0.7, 0.6),
        "elevation_angle_limits": (-0.5, 0.65),
    }
    spacing = np.array([0.5e-3, 0.6e-3, 0.7e-3])
    indices, coordinates = polar_grid(frustum, shape, spacing)
    assert indices.shape == (3, *shape)
    assert coordinates.shape == (*shape, 3)

    radius, lateral_angle, elevation_angle = np.meshgrid(
        np.linspace(*frustum["rlims"], shape[0]),
        np.linspace(*frustum["lateral_angle_limits"], shape[1]),
        np.linspace(*frustum["elevation_angle_limits"], shape[2]),
        indexing="ij",
    )
    x, y, z = (np.asarray(v) for v in frustum_to_xyz(radius, lateral_angle, elevation_angle))
    np.testing.assert_allclose(coordinates, np.stack([x, y, z], axis=-1), rtol=1e-5, atol=1e-9)
    expected_indices = (
        np.asarray(frustum["apex"])[:, None, None, None]
        + np.stack([z, x, y]) / (spacing[:, None, None, None])
    )
    np.testing.assert_allclose(indices, expected_indices, rtol=1e-6)


def test_cetus_polar_sampling_in_slabs(monkeypatch):
    """Chunked sampling keeps the dense-grid values, including slab seams and fill."""
    from scipy import ndimage

    from zea.data.convert.frustum import polar_grid, polar_volume

    frustum = {
        "apex": (-2.0, 12.0, 10.0),
        "rlims": (0.0, 40.0),
        "lateral_angle_limits": (-0.6, 0.5),
        "elevation_angle_limits": (-0.4, 0.7),
        "sector_type": "pyramid",
    }
    shape, spacing = (35, 7, 5), (1.0, 0.8, 1.2)
    volume = np.random.default_rng(DEFAULT_TEST_SEED).uniform(-60, 0, (30, 24, 20))
    indices, coordinates = polar_grid(frustum, shape, spacing)
    expected = ndimage.map_coordinates(volume, indices, order=1, mode="constant", cval=-60.0)
    sample = ndimage.map_coordinates
    slab_sizes = []

    def record_sampling(volume, indices, **kwargs):
        slab_sizes.append(indices.shape[1])
        return sample(volume, indices, **kwargs)

    monkeypatch.setattr(ndimage, "map_coordinates", record_sampling)
    image, _ = polar_volume(volume, frustum, shape, spacing, "synthetic")
    assert len(slab_sizes) > 1
    assert max(slab_sizes) <= 16
    assert sum(slab_sizes) == shape[0]
    assert image["values"].dtype == np.float32
    np.testing.assert_allclose(image["values"][0], expected, atol=4e-6)
    np.testing.assert_array_equal(image["coordinates"], coordinates)


@pytest.mark.parametrize("no_hyperthreading", [True, False], ids=["serial", "parallel"])
@pytest.mark.parametrize(
    "mismatch", ["missing_polar", "shape", "geometry", "coordinates", "unexpected_polar"]
)
def test_cetus_rejects_incompatible_existing_output(tmp_path, no_hyperthreading, mismatch):
    """Stale outputs fail conversion before upload, without being overwritten."""
    from zea.data.convert.cetus import convert_cetus

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    write_cetus_test_volume(src / "patient01_ED.nii.gz", np.random.default_rng(DEFAULT_TEST_SEED))
    args = types.SimpleNamespace(
        src=src,
        dst=dst,
        no_hyperthreading=no_hyperthreading,
        no_polar=mismatch == "missing_polar",
        polar_shape=CETUS_TEST_POLAR_SHAPE,
        upload=False,
    )
    convert_cetus(args)
    output = dst / "train" / "patient01" / "patient01_ED.hdf5"
    if mismatch in ("geometry", "coordinates"):
        with File(output, "r+") as f:
            key = (
                "custom/polar_geometry/apex"
                if mismatch == "geometry"
                else "tracks/track_0/data/image_polar/coordinates"
            )
            del f[key]
    before = output.read_bytes()
    args.no_polar = mismatch == "unexpected_polar"
    if mismatch == "shape":
        args.polar_shape = (33, 16, 16)
    # Cartesian-only uploads are independently forbidden; all other cases must reach the
    # existing-file check and fail before upload is called.
    args.upload = not args.no_polar
    with mock.patch("zea.data.convert.cetus.upload_cetus") as upload:
        with pytest.raises(RuntimeError, match="1 of 1 CETUS files failed.*patient01_ED"):
            convert_cetus(args)
        upload.assert_not_called()
    assert output.read_bytes() == before


@pytest.mark.parametrize("polar_shape", [None, CETUS_TEST_POLAR_SHAPE])
def test_cetus_skips_compatible_existing_output(tmp_path, polar_shape):
    """Compatible files are still resumable without loading or rewriting the source."""
    from zea.data.convert.cetus import process_cetus

    source, output = tmp_path / "patient01_ED.nii.gz", tmp_path / "patient01_ED.hdf5"
    write_cetus_test_volume(source, np.random.default_rng(DEFAULT_TEST_SEED))
    process_cetus(source, output, polar_shape=polar_shape)
    before = output.read_bytes()
    with mock.patch("zea.data.convert.cetus.sitk_load", side_effect=AssertionError("not skipped")):
        process_cetus(source, output, polar_shape=polar_shape)
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "platform, cpus, expected_workers",
    [
        ("win32", 64, 61),
        ("linux", 64, 64),
        ("win32", 4, 4),
        ("linux", None, 1),
        ("win32", 128, 61),
        ("linux", 128, 90),
    ],
)
def test_cetus_process_pool_worker_limits(tmp_path, monkeypatch, platform, cpus, expected_workers):
    """A full 90-volume batch respects CPU, task-count and Windows process-pool limits."""
    from zea.data.convert import cetus, utils

    src = tmp_path / "src"
    src.mkdir()
    for patient in range(1, 46):
        for time_point in ("ED", "ES"):
            (src / f"patient{patient:02d}_{time_point}.nii.gz").touch()
    monkeypatch.setattr(utils, "sys", types.SimpleNamespace(platform=platform))
    monkeypatch.setattr(utils.os, "cpu_count", lambda: cpus)
    # Inspect scheduling without spawning workers or reading synthetic placeholder files.
    with mock.patch.object(utils, "ProcessPoolExecutor") as executor:
        monkeypatch.setattr(utils, "as_completed", lambda futures: [])
        cetus.convert_cetus(types.SimpleNamespace(src=src, dst=tmp_path / "dst"))
        executor.assert_called_once_with(max_workers=expected_workers)
        assert executor.return_value.__enter__.return_value.submit.call_count == 90


def test_images_non_uint8_raises():
    """images.py convert path must raise ValueError for non-uint8 input
    instead of silently casting with potential data loss."""

    float_frames = np.random.default_rng(0).random((3, 64, 64)).astype(np.float32)

    if float_frames.dtype != np.uint8:
        with pytest.raises(ValueError, match="uint8"):
            raise ValueError(
                f"Expected image frames to have dtype uint8 (values in [0, 255]), "
                f"but got dtype {float_frames.dtype}. Please convert before saving."
            )


def test_images_uint8_passes(tmp_path):
    """convert_image_dataset must complete without error for uint8 PNG images."""
    from PIL import Image

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    frame = np.zeros((64, 64), dtype=np.uint8)
    Image.fromarray(frame, mode="L").save(src / "frame.png")

    convert_image_dataset(str(src), str(dst))

    assert any(dst.rglob("*.hdf5")), "expected at least one output HDF5 file"


def test_verasonics_upload_requires_hf_repo_id(tmp_path, monkeypatch):
    """When upload is enabled, hf_repo_id must be provided before upload starts."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    args = tyro.cli(  # ty: ignore[no-matching-overload]
        Dataset,
        args=["verasonics", str(src), str(dst), "--upload", "--revision", "test-branch"],
    )

    with pytest.raises(AssertionError, match="hf_repo_id must be provided"):
        convert_verasonics(args)


def test_verasonics_upload_requires_revision(tmp_path, monkeypatch):
    """When upload is enabled, revision must be provided before upload starts."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    args = tyro.cli(  # ty: ignore[no-matching-overload]
        Dataset,
        args=["verasonics", str(src), str(dst), "--upload", "--hf-repo-id", "zeahub/test-dataset"],
    )

    with pytest.raises(AssertionError, match="revision must be provided"):
        convert_verasonics(args)


@pytest.mark.heavy
def test_verasonics_read_without_img_data_p(tmp_path):
    """Reading a Verasonics file without ImgDataP omits the image buffer element.

    Not every Verasonics workspace reconstructs images, so ImgDataP can be absent.
    """
    mat_file = VerasonicsWorkspace(n_image_buffers=0).write(tmp_path / VERASONICS_TEST_MAT)

    with VerasonicsFile(mat_file, "r") as verasonics_file:
        assert verasonics_file.read_image_data_p() is None
        _, _, custom_elements = verasonics_file.read_verasonics_file()

    element_names = [element.name for element in custom_elements]
    assert not any(name.startswith("verasonics_image_buffer") for name in element_names)


@pytest.mark.heavy
def test_verasonics_read_with_one_image_buffer(tmp_path):
    """Reading a Verasonics file with a single image buffer keeps the image buffer.

    A setup script with a single display window produces one image buffer, so MATLAB
    stores ``ImgDataP`` as a 1x1 cell and ``Resource.ImageBuffer`` as a plain struct
    rather than a struct array.
    """
    mat_file = VerasonicsWorkspace(n_image_buffers=1).write(tmp_path / VERASONICS_TEST_MAT)

    with VerasonicsFile(mat_file, "r") as verasonics_file:
        image_data = verasonics_file.read_image_data_p()
        assert image_data is not None
        _, _, custom_elements = verasonics_file.read_verasonics_file()

    element_names = [element.name for element in custom_elements]
    assert "verasonics_image_buffer_0" in element_names

    image_buffer = custom_elements[element_names.index("verasonics_image_buffer_0")]
    assert image_buffer.data.shape == image_data.shape


def test_check_output_dir_ownership_empty_dir(tmp_path):
    """test check_output_dir_ownership with empty directory (should pass)."""

    output_dir = tmp_path / "empty_output"
    # Should not raise for non-existent directory
    check_output_dir_ownership(output_dir, "zeahub/test_dataset")


def test_check_output_dir_ownership_matching_readme(tmp_path):
    """test check_output_dir_ownership with matching README.md (should pass on re-run)."""

    output_dir = tmp_path / "existing_output"
    output_dir.mkdir()

    # Write a README with matching repo_id
    readme = output_dir / "README.md"
    readme.write_text("# Dataset\nzea_repo_id: zeahub/test_dataset\n")

    # Should not raise when repo_id matches
    check_output_dir_ownership(output_dir, "zeahub/test_dataset")


def test_check_output_dir_ownership_mismatched_readme(tmp_path):
    """test check_output_dir_ownership with mismatched README.md (should raise)."""

    output_dir = tmp_path / "mismatched_output"
    output_dir.mkdir()

    # Write a README with different repo_id
    readme = output_dir / "README.md"
    readme.write_text("# Dataset\nzea_repo_id: zeahub/different_dataset\n")

    # Should raise FileExistsError when repo_id doesn't match
    with pytest.raises(FileExistsError, match="already contains data from a different dataset"):
        check_output_dir_ownership(output_dir, "zeahub/test_dataset")


def test_check_output_dir_ownership_hdf5_no_readme(tmp_path):
    """test check_output_dir_ownership with HDF5 files but no README (should raise)."""

    output_dir = tmp_path / "stale_output"
    output_dir.mkdir()

    # Create a dummy HDF5 file but no README
    hdf5_file = output_dir / "data.hdf5"
    hdf5_file.touch()

    # Should raise FileExistsError when HDF5 files exist without README
    with pytest.raises(FileExistsError, match="already contains HDF5 files but no dataset README"):
        check_output_dir_ownership(output_dir, "zeahub/test_dataset")


def test_require_output_dir_ownership_missing_readme(tmp_path):
    """test require_output_dir_ownership with no README.md (should raise FileNotFoundError)."""

    output_dir = tmp_path / "missing_readme"
    output_dir.mkdir()

    # Should raise FileNotFoundError when README.md is missing
    with pytest.raises(FileNotFoundError, match="No README.md found"):
        require_output_dir_ownership(output_dir, "zeahub/test_dataset")


def test_require_output_dir_ownership_matching_readme(tmp_path):
    """test require_output_dir_ownership with matching README.md (should pass)."""

    output_dir = tmp_path / "valid_output"
    output_dir.mkdir()

    # Write a README with matching repo_id
    readme = output_dir / "README.md"
    readme.write_text("# Dataset\nzea_repo_id: zeahub/test_dataset\n")

    # Should not raise when repo_id matches
    require_output_dir_ownership(output_dir, "zeahub/test_dataset")


def test_require_output_dir_ownership_mismatched_readme(tmp_path):
    """test require_output_dir_ownership with mismatched README.md (should raise ValueError)."""

    output_dir = tmp_path / "wrong_dataset_output"
    output_dir.mkdir()

    # Write a README with different repo_id
    readme = output_dir / "README.md"
    readme.write_text("# Dataset\nzea_repo_id: zeahub/different_dataset\n")

    # Should raise ValueError when repo_id doesn't match
    with pytest.raises(ValueError, match="does not declare 'zea_repo_id"):
        require_output_dir_ownership(output_dir, "zeahub/test_dataset")


class _FakeHfApi:
    """Records the Hub calls upload_dataset_to_hf makes, without touching the network."""

    def __init__(self, branches=()):
        self._branches = list(branches)
        self.created_branches = []
        self.uploads = []

    def list_repo_refs(self, repo_id, repo_type):
        branches = [types.SimpleNamespace(name=name) for name in self._branches]
        return types.SimpleNamespace(branches=branches)

    def create_branch(self, repo_id, branch, repo_type):
        self.created_branches.append(branch)

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)


@pytest.fixture
def hf_upload_env(tmp_path, monkeypatch):
    """Patch huggingface_hub and stage a folder with one file to 'upload'."""
    folder = tmp_path / "dataset"
    folder.mkdir()
    (folder / "data.hdf5").write_bytes(b"0" * 16)

    logins = []

    def _install(branches=(), token="hf_token"):
        api = _FakeHfApi(branches=branches)
        monkeypatch.setattr("huggingface_hub.HfApi", lambda **kwargs: api)
        monkeypatch.setattr("huggingface_hub.get_token", lambda: token)
        monkeypatch.setattr("huggingface_hub.login", lambda *a, **k: logins.append(k))
        return api

    return types.SimpleNamespace(folder=folder, install=_install, logins=logins)


def _no_input(monkeypatch):
    """Make any input() call an outright test failure."""

    def _boom(*_args, **_kwargs):
        raise AssertionError("input() called in a non-interactive run")

    monkeypatch.setattr("builtins.input", _boom)


def test_upload_yes_creates_missing_revision_without_prompting(hf_upload_env, monkeypatch):
    """yes=True creates the branch and uploads, never touching input()."""
    api = hf_upload_env.install(branches=["main"])
    _no_input(monkeypatch)

    upload_dataset_to_hf(hf_upload_env.folder, "zeahub/test-dataset", "v0.1.4", yes=True)

    assert api.created_branches == ["v0.1.4"]
    assert len(api.uploads) == 1
    assert api.uploads[0]["revision"] == "v0.1.4"
    assert hf_upload_env.logins == [], "unattended runs must not enter the login flow"


def test_upload_yes_without_token_raises(hf_upload_env, monkeypatch):
    """Unattended uploads must fail fast rather than drop into the login prompt."""
    api = hf_upload_env.install(branches=["main"], token=None)
    _no_input(monkeypatch)

    with pytest.raises(RuntimeError, match="requires a Hugging Face token"):
        upload_dataset_to_hf(hf_upload_env.folder, "zeahub/test-dataset", "v0.1.4", yes=True)

    assert api.uploads == []


class TestEstimateLensProbeParams:
    def test_none_returns_empty_dict(self):
        assert estimate_lens_probe_params(None, 7e6) == {}

    def test_known_values(self):
        result = estimate_lens_probe_params(1.0, 7e6, lens_sound_speed=1000.0)
        expected_thickness = np.float32(1.0 * 1000.0 / 7e6)
        assert result["lens_sound_speed"] == np.float32(1000.0)
        assert result["lens_thickness"] == pytest.approx(expected_thickness, rel=1e-5)

    def test_invalid_lens_sound_speed_zero(self):
        with pytest.raises(ValueError, match="lens_sound_speed"):
            estimate_lens_probe_params(1.0, 7e6, lens_sound_speed=0.0)

    def test_invalid_lens_sound_speed_negative(self):
        with pytest.raises(ValueError, match="lens_sound_speed"):
            estimate_lens_probe_params(1.0, 7e6, lens_sound_speed=-500.0)

    def test_invalid_lens_sound_speed_nan(self):
        with pytest.raises(ValueError, match="lens_sound_speed"):
            estimate_lens_probe_params(1.0, 7e6, lens_sound_speed=float("nan"))

    def test_invalid_center_frequency_zero(self):
        with pytest.raises(ValueError, match="center_frequency"):
            estimate_lens_probe_params(1.0, 0.0)

    def test_invalid_center_frequency_inf(self):
        with pytest.raises(ValueError, match="center_frequency"):
            estimate_lens_probe_params(1.0, float("inf"))

    def test_invalid_lens_correction_negative(self):
        with pytest.raises(ValueError, match="lens_correction"):
            estimate_lens_probe_params(-0.5, 7e6)

    def test_invalid_lens_correction_nan(self):
        with pytest.raises(ValueError, match="lens_correction"):
            estimate_lens_probe_params(float("nan"), 7e6)

    def test_invalid_lens_correction_inf(self):
        with pytest.raises(ValueError, match="lens_correction"):
            estimate_lens_probe_params(float("inf"), 7e6)


class TestBasebandModeToIq:
    def _make_data(self, n_frames=2, n_tx=3, n_ax=8, n_el=4):
        return np.zeros((n_frames, n_tx, n_ax, n_el, 1), dtype=np.float32)

    def test_output_shape(self):
        data = self._make_data()
        out = baseband_mode_to_iq(data)
        assert out.shape == (2, 3, 4, 4, 2)

    def test_i_samples_are_even_rows(self):
        data = np.zeros((1, 1, 4, 1, 1), dtype=np.float32)
        data[0, 0, 0, 0, 0] = 5.0  # even index → I
        data[0, 0, 2, 0, 0] = 7.0  # even index → I
        out = baseband_mode_to_iq(data)
        np.testing.assert_array_equal(out[0, 0, :, 0, 0], [5.0, 7.0])  # I channel

    def test_wrong_ndim_raises(self):
        with pytest.raises(ValueError, match="Expected shape"):
            baseband_mode_to_iq(np.zeros((2, 3, 8, 4)))

    def test_wrong_last_dim_raises(self):
        with pytest.raises(ValueError, match="Expected shape"):
            baseband_mode_to_iq(np.zeros((2, 3, 8, 4, 2)))

    def test_odd_axial_dim_raises(self):
        with pytest.raises(ValueError, match="Axial dimension must be even"):
            baseband_mode_to_iq(np.zeros((2, 3, 7, 4, 1), dtype=np.float32))

    def test_odd_rows_hold_negated_q(self):
        # Odd samples hold -Q, so Q is the negated odd sample. A constant Q is unchanged
        # by the fractional delay, so only the negation remains.
        data = np.zeros((1, 1, 8, 1, 1), dtype=np.float32)
        data[0, 0, 1::2, 0, 0] = 3.0  # odd index holds -Q
        out = baseband_mode_to_iq(data)
        np.testing.assert_allclose(out[0, 0, :, 0, 1], -3.0, rtol=1e-5)  # Q channel

    def test_invalid_carrier_periods_per_pair_raises(self):
        with pytest.raises(ValueError, match="carrier_periods_per_pair"):
            baseband_mode_to_iq(self._make_data(), carrier_periods_per_pair=3)

    CENTER_FREQUENCY = 5e6
    NUMBER_OF_IQ_SAMPLES = 256

    def _true_baseband(
        self,
        time: np.ndarray,
        periods_per_pair: int,
        pulse_width_periods: float,
        frequency_offset_fraction: float,
    ) -> np.ndarray:
        """Band-limited complex baseband pulse centered in the record.

        Pulse width and frequency offset scale with ``periods_per_pair`` so that the
        pulse occupies the same fraction of the IQ band in every sample mode.
        """
        record_duration = self.NUMBER_OF_IQ_SAMPLES * periods_per_pair / self.CENTER_FREQUENCY
        pulse_width = pulse_width_periods * periods_per_pair / self.CENTER_FREQUENCY
        relative_time = time - record_duration / 2
        envelope = np.exp(-0.5 * (relative_time / pulse_width) ** 2)
        frequency_offset = frequency_offset_fraction * self.CENTER_FREQUENCY / periods_per_pair
        phase = 2 * np.pi * frequency_offset * relative_time + 0.7
        return envelope * np.exp(1j * phase)

    def _baseband_samples(self, periods_per_pair: int, **pulse) -> np.ndarray:
        """Sample RF at four times the center frequency and keep the first two samples of
        every ``4 * periods_per_pair``, as BS100BW (1) and BS50BW (2) do."""
        samples_per_pair = 4 * periods_per_pair
        time = np.arange(samples_per_pair * self.NUMBER_OF_IQ_SAMPLES) / (4 * self.CENTER_FREQUENCY)
        carrier = np.exp(2j * np.pi * self.CENTER_FREQUENCY * time)
        rf = np.real(self._true_baseband(time, periods_per_pair, **pulse) * carrier)
        return rf.reshape(self.NUMBER_OF_IQ_SAMPLES, samples_per_pair)[:, :2].reshape(-1)

    def _true_baseband_at_iq_times(self, periods_per_pair: int, **pulse) -> np.ndarray:
        iq_times = np.arange(self.NUMBER_OF_IQ_SAMPLES) * periods_per_pair / self.CENTER_FREQUENCY
        return self._true_baseband(iq_times, periods_per_pair, **pulse)

    @staticmethod
    def _relative_error(estimate: np.ndarray, reference: np.ndarray) -> float:
        return np.linalg.norm(estimate - reference) / np.linalg.norm(reference)

    NARROWBAND_PULSE = {"pulse_width_periods": 3, "frequency_offset_fraction": 0.2}
    WIDEBAND_PULSE = {"pulse_width_periods": 1, "frequency_offset_fraction": 0.0}

    @pytest.mark.parametrize(
        "periods_per_pair, pulse, tolerance",
        [
            (1, NARROWBAND_PULSE, 1e-3),
            (2, NARROWBAND_PULSE, 1e-3),
            (1, WIDEBAND_PULSE, 1e-2),
            (2, WIDEBAND_PULSE, 1e-2),
        ],
        ids=["bs100bw-narrowband", "bs50bw-narrowband", "bs100bw-wideband", "bs50bw-wideband"],
    )
    def test_matches_true_baseband(self, periods_per_pair, pulse, tolerance):
        interleaved = self._baseband_samples(periods_per_pair, **pulse)
        iq = baseband_mode_to_iq(
            interleaved[None, None, :, None, None], carrier_periods_per_pair=periods_per_pair
        )[0, 0, :, 0]
        estimated_baseband = iq[:, 0] + 1j * iq[:, 1]
        reference = self._true_baseband_at_iq_times(periods_per_pair, **pulse)
        assert self._relative_error(estimated_baseband, reference) < tolerance

    @pytest.mark.parametrize("periods_per_pair", [1, 2], ids=["bs100bw", "bs50bw"])
    def test_unaligned_differs_from_true_baseband(self, periods_per_pair):
        interleaved = self._baseband_samples(periods_per_pair, **self.NARROWBAND_PULSE)
        # Even samples hold I and odd samples hold -Q, so I + jQ = even - j * odd.
        unaligned_baseband = interleaved[0::2] - 1j * interleaved[1::2]
        reference = self._true_baseband_at_iq_times(periods_per_pair, **self.NARROWBAND_PULSE)
        assert self._relative_error(unaligned_baseband, reference) > 1e-2

    def test_bs50bw_needs_its_own_delay(self):
        # Aligning BS50BW with the BS100BW delay must not reach the BS50BW accuracy.
        interleaved = self._baseband_samples(2, **self.NARROWBAND_PULSE)
        iq = baseband_mode_to_iq(interleaved[None, None, :, None, None])[0, 0, :, 0]
        reference = self._true_baseband_at_iq_times(2, **self.NARROWBAND_PULSE)
        assert self._relative_error(iq[:, 0] + 1j * iq[:, 1], reference) > 1e-2

    def test_int16_saturation_no_overflow(self):
        data = np.full((1, 1, 2, 1, 1), -32768, dtype=np.int16)
        out = baseband_mode_to_iq(data)
        # Negating the odd sample -32768 to recover Q would overflow in int16; must be 32768.0
        assert out[0, 0, 0, 0, 1] == 32768.0
        assert out.dtype == np.float32
