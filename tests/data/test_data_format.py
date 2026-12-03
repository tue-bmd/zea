"""Test generating and validating zea data format."""

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Generator

import h5py
import numpy as np
import pytest

from zea.data.file import File, validate_file
from zea.data.spec import (
    BLOSC_NTHREADS,
    MAX_CHUNK_BYTES,
    PAGED_LAYOUT,
    SINGLE_CHUNK_BYTES,
    ScanSpec,
)

from . import generate_example_dataset

n_frames = 2
n_tx = 4
n_el = 16
n_ax = 128
n_ch = 1

_REQUIRED_SCAN_KEYS = ScanSpec.required_fields()

# Data dict for File.create
DATA = {
    "raw_data": np.zeros((n_frames, n_tx, n_ax, n_el, n_ch), dtype=np.float32),
}

# The same acquisition with enough samples to exceed SINGLE_CHUNK_BYTES, so tests about
# the chunk *shape* are not answered by the small-array rule (which stores anything under
# that size as one chunk). Only n_ax grows — SCAN and PROBE are sized by n_tx/n_el.
SPLITTABLE_DATA = {
    "raw_data": np.zeros((n_frames, n_tx, 4096, n_el, n_ch), dtype=np.float32),
}

# Scan dict for File.create
SCAN = {
    "sampling_frequency": np.float32(30e6),
    "center_frequency": np.float32(6e6),
    "demodulation_frequency": np.float32(6e6),
    "initial_times": np.zeros((n_tx), dtype=np.float32),
    "t0_delays": np.zeros((n_tx, n_el), dtype=np.float32),
    "sound_speed": np.float32(1540.0),
    "focus_distances": np.zeros((n_tx,), dtype=np.float32),
    "polar_angles": np.linspace(-np.pi / 2, np.pi / 2, n_tx, dtype=np.float32),
    "azimuth_angles": np.zeros((n_tx), np.float32),
    "tx_apodizations": np.ones((n_tx, n_el), dtype=np.float32),
    "time_to_next_transmit": np.ones((n_frames, n_tx), dtype=np.float32),
    "transmit_origins": np.zeros((n_tx, 3), dtype=np.float32),
}

# Probe dict for File.create (probe_geometry is required when raw_data is present)
PROBE = {
    "name": "generic",
    "probe_geometry": np.zeros((n_el, 3), dtype=np.float32),
}


@pytest.fixture
def tmp_hdf5_path(tmp_path) -> Generator[Path, None, None]:
    """Fixture to create a temporary HDF5 file."""
    yield Path(tmp_path, "test_case_dataset.hdf5")


@pytest.fixture
def example_dataset_path(tmp_hdf5_path):
    """Fixture to create a temporary dataset for testing."""
    generate_example_dataset(tmp_hdf5_path)
    yield tmp_hdf5_path


def test_example_dataset(example_dataset_path):
    """Tests the generate_example_dataset function by calling it and then
    validating it using the validate_file function.
    """
    # Validate the dataset
    validate_file(example_dataset_path)

    # Check if the dataset can be loaded correctly
    with File(example_dataset_path) as dataset:
        raw_data = dataset.data.raw_data[0]
        assert raw_data is not None, "Dataset not loaded correctly"


def test_create_basic(tmp_hdf5_path):
    """Tests basic File.create with data and scan dicts."""
    File.create(
        tmp_hdf5_path,
        data=DATA,
        scan=SCAN,
        probe=PROBE,
        description="Dataset parameters for testing",
        overwrite=True,
    )
    validate_file(tmp_hdf5_path)


@pytest.mark.parametrize(
    "key",
    list(SCAN.keys()),
)
def test_wrong_scan_shape(key, tmp_hdf5_path):
    """Tests if passing a scan parameter with the wrong shape raises an error.

    Args:
        key (str): The key to change in the scan dictionary.
    """
    wrong_scan = SCAN.copy()
    wrong_scan[key] = np.zeros((n_frames, n_tx + 7, n_el + 1), dtype=np.float32)
    with pytest.raises((AssertionError, ValueError, TypeError)):
        File.create(
            tmp_hdf5_path,
            data=DATA,
            scan=wrong_scan,
            probe=PROBE,
            description="Dataset parameters for testing",
            overwrite=True,
        )


@pytest.mark.parametrize(
    "key",
    [k for k in SCAN.keys() if k not in _REQUIRED_SCAN_KEYS],
)
def test_omit_optional_scan_key(key, tmp_hdf5_path):
    """Tests that omitting an optional scan key does not raise an error.

    Args:
        key (str): The optional key to omit from the scan dictionary.
    """
    reduced_scan = {k: v for k, v in SCAN.items() if k != key}
    File.create(
        tmp_hdf5_path,
        data=DATA,
        scan=reduced_scan,
        probe=PROBE,
        overwrite=True,
    )
    validate_file(tmp_hdf5_path)


@pytest.mark.parametrize(
    "key",
    _REQUIRED_SCAN_KEYS,
)
def test_omit_required_scan_key(key, tmp_hdf5_path):
    """Tests that omitting a required scan key raises a TypeError.

    Args:
        key (str): The required key to omit from the scan dictionary.
    """
    reduced_scan = {k: v for k, v in SCAN.items() if k != key}
    with pytest.raises(TypeError, match="missing"):
        File.create(
            tmp_hdf5_path,
            data=DATA,
            scan=reduced_scan,
            overwrite=True,
        )


@pytest.mark.parametrize(
    "chunk_axes, expected",
    [
        # One chunk per (frame, transmit) plane, full n_ax/n_el/n_ch.
        (("n_frames", "n_tx"), lambda s: (1, 1) + s[2:]),
        # One full frame per chunk (the current default).
        (("n_frames",), lambda s: (1,) + s[1:]),
        # Disabled: contiguous storage (no chunking) — needs compression off.
        (None, lambda s: None),
        ((), lambda s: None),
    ],
)
def test_chunk_axes(chunk_axes, expected, tmp_hdf5_path):
    """chunk_axes controls which dimensions get HDF5 chunk size 1."""
    # Contiguous storage is only possible without compression.
    compression = None if not chunk_axes else "lzf"

    File.create(
        path=tmp_hdf5_path,
        chunk_axes=chunk_axes,
        compression=compression,
        data=SPLITTABLE_DATA,
        scan=SCAN,
        probe=PROBE,
    )

    validate_file(tmp_hdf5_path)

    with File(tmp_hdf5_path) as file:
        raw_data = file["data/raw_data"]
        assert raw_data.chunks == expected(raw_data.shape)
        # Data must still be readable regardless of chunking.
        assert np.array_equal(raw_data[:], SPLITTABLE_DATA["raw_data"])


def test_blosc_nthreads_is_set_for_writes():
    """Blosc threads within a chunk, which is ~4x of the write throughput.

    A regression here would be silent: the files stay correct, just slow to produce.
    """
    assert os.environ.get("BLOSC_NTHREADS") == str(BLOSC_NTHREADS)
    # Lower bound is 1 (a single-core host is a valid config); above 8 measured *slower*
    # (memory-bound).
    assert 1 <= BLOSC_NTHREADS <= 8, "more threads than this measured *slower* (memory-bound)"


def test_blosc_nthreads_does_not_override_the_user():
    """An explicit BLOSC_NTHREADS wins — zea only supplies a default.

    Run in a subprocess because the behaviour happens at import: reloading the module in-process
    rebuilds zea's dataclasses and breaks isinstance checks across the rest of the suite.
    """
    env = {**os.environ, "BLOSC_NTHREADS": "3"}
    proc = subprocess.run(
        [sys.executable, "-c", "import os, zea.data.spec; print(os.environ['BLOSC_NTHREADS'])"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.strip().splitlines()[-1] == "3"  # last line: zea logs a backend banner


def test_default_write_is_blosc_and_per_frame(tmp_hdf5_path):
    """Default File.create uses Blosc(zstd) compression and one-frame-per-chunk."""
    import hdf5plugin

    File.create(path=tmp_hdf5_path, data=SPLITTABLE_DATA, scan=SCAN, probe=PROBE)  # all defaults

    with File(tmp_hdf5_path) as file:
        raw_data = file["data/raw_data"]
        # per-frame default: chunk size 1 on n_frames, full on the rest
        assert raw_data.chunks == (1,) + raw_data.shape[1:]
        # Blosc filter is applied (h5py doesn't name external filters, so check id)
        dcpl = raw_data.id.get_create_plist()
        filter_ids = {dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())}
        assert hdf5plugin.Blosc.filter_id in filter_ids
        assert np.array_equal(raw_data[:], SPLITTABLE_DATA["raw_data"])


def test_large_frames_are_split_into_capped_chunks(tmp_hdf5_path):
    """A frame bigger than MAX_CHUNK_BYTES is split along n_tx, not stored as one chunk.

    A chunk decodes in a single thread, so a whole-frame chunk of a high-transmit scan has
    nothing to parallelise (~7x slower to read). The split must fall on ``n_tx``, leaving
    ``n_ax``/``n_el`` whole so each chunk stays a contiguous run of the array.
    """
    big_frames, big_tx, big_ax, big_el = 2, 64, 2048, 64
    raw = np.zeros((big_frames, big_tx, big_ax, big_el, 1), dtype=np.float32)
    assert raw[0].nbytes > MAX_CHUNK_BYTES, "the frame must exceed the cap to test the cap"

    scan = {
        **SCAN,
        "initial_times": np.zeros(big_tx, dtype=np.float32),
        "t0_delays": np.zeros((big_tx, big_el), dtype=np.float32),
        "focus_distances": np.zeros(big_tx, dtype=np.float32),
        "polar_angles": np.linspace(-np.pi / 2, np.pi / 2, big_tx, dtype=np.float32),
        "azimuth_angles": np.zeros(big_tx, dtype=np.float32),
        "tx_apodizations": np.ones((big_tx, big_el), dtype=np.float32),
        "time_to_next_transmit": np.ones((big_frames, big_tx), dtype=np.float32),
        "transmit_origins": np.zeros((big_tx, 3), dtype=np.float32),
    }
    probe = {**PROBE, "probe_geometry": np.zeros((big_el, 3), dtype=np.float32)}
    File.create(
        path=tmp_hdf5_path,
        data={"raw_data": raw},
        scan=scan,
        probe=probe,
        overwrite=True,
    )

    with File(tmp_hdf5_path) as file:
        raw_data = file["data/raw_data"]
        chunks = raw_data.chunks
        chunk_bytes = np.prod(chunks) * raw.dtype.itemsize

        assert chunk_bytes <= MAX_CHUNK_BYTES
        assert chunks[0] == 1  # still one frame per chunk
        assert 1 <= chunks[1] < big_tx  # split along n_tx ...
        assert chunks[2:] == (big_ax, big_el, 1)  # ... and only along n_tx
        assert np.array_equal(raw_data[:], raw)


def test_images_and_maps_are_chunked_per_frame(tmp_hdf5_path):
    """Image/map values chunk on n_frames like raw_data, instead of h5py's auto-guess.

    Their schema lists several alternative shapes (2-D and 3-D, with and without a
    channel axis) rather than one flat tuple of dimension names. When that goes
    unresolved the fields fall back to h5py's guess of ~40 KB — dozens of tiny chunks
    per frame, so a single-frame read fetches many small pieces.
    """
    frames, z, x = 3, 768, 512
    values = -np.abs(np.random.randn(frames, z, x).astype(np.float32))
    labels = np.array(["background", "lumen"], dtype=np.str_)
    segmentation = np.zeros((frames, z, x, len(labels)), dtype=bool)
    assert values[0].nbytes > SINGLE_CHUNK_BYTES, "must exceed the single-chunk floor"

    File.create(
        path=tmp_hdf5_path,
        data={
            "image": {"values": values},
            "segmentation": {"values": segmentation, "labels": labels},
        },
        overwrite=True,
    )

    validate_file(tmp_hdf5_path)

    with File(tmp_hdf5_path) as file:
        assert file["data/image/values"].chunks == (1, z, x)
        assert file["data/segmentation/values"].chunks == (1, z, x, len(labels))
        assert np.array_equal(file["data/image/values"][:], values)


@pytest.mark.parametrize("per_frame", [True, False])
def test_coordinates_are_never_split_across_the_xyz_axis(per_frame, tmp_hdf5_path):
    """Coordinates stay contiguous slabs, whether or not they carry a frame axis.

    ``coordinates`` is typed only as ``("...", 3)``, so no axis can be named and none is
    a chunk axis — the array is one chunk, capped. What must never happen is h5py's
    guess, which splits the trailing ``[x, y, z]`` axis and scatters each position
    across chunks.
    """
    frames, z, x = 3, 768, 512
    values = -np.abs(np.random.randn(frames, z, x).astype(np.float32))
    shape = (frames, z, x, 3) if per_frame else (z, x, 3)
    coordinates = np.zeros(shape, dtype=np.float32)

    File.create(
        path=tmp_hdf5_path,
        data={"image": {"values": values, "coordinates": coordinates}},
        overwrite=True,
    )

    with File(tmp_hdf5_path) as file:
        stored = file["data/image/coordinates"]
        chunks = stored.chunks
        assert chunks[-1] == 3, "an [x, y, z] position must never straddle two chunks"
        assert chunks[1:] == shape[1:], "only the outermost axis may be split"
        assert np.prod(chunks) * coordinates.dtype.itemsize <= MAX_CHUNK_BYTES
        assert np.array_equal(stored[:], coordinates)


def test_small_arrays_are_stored_as_a_single_chunk(tmp_hdf5_path):
    """Scan/probe/pose arrays are read whole, so they are one chunk each.

    h5py's guess splits them into 8-16 pieces of a few KB — it cuts a (T, 3) probe pose
    across x/y/z, and per-frame chunking would cut (n_frames, n_tx) timing into 384-byte
    chunks. Neither buys anything: one range request fetches any of these whole.
    """
    samples = 5000
    metadata = {
        "probe_pose": {
            "translation": np.zeros((samples, 3), dtype=np.float32),
            "rotation": np.zeros((samples, 4), dtype=np.float32),
            "rotation_representation": "quaternion_wxyz",
            "start_time_offset": np.float32(0.0),
            "sampling_frequency": np.float32(100.0),
        }
    }
    File.create(
        path=tmp_hdf5_path,
        data=DATA,
        scan=SCAN,
        probe=PROBE,
        metadata=metadata,
        overwrite=True,
    )

    with h5py.File(tmp_hdf5_path, "r") as file:
        for key in [
            "tracks/track_0/scan/t0_delays",
            "tracks/track_0/scan/tx_apodizations",
            "tracks/track_0/scan/time_to_next_transmit",
            "tracks/track_0/scan/transmit_origins",
            "probe/probe_geometry",
            "metadata/probe_pose/translation",
            "metadata/probe_pose/rotation",
            "tracks/track_0/data/raw_data",  # small enough here to be one chunk too
        ]:
            dataset = file[key]
            assert dataset.nbytes <= SINGLE_CHUNK_BYTES, key
            assert dataset.chunks == dataset.shape, key


def test_large_image_frames_are_split_into_capped_chunks(tmp_hdf5_path):
    """A volume frame bigger than MAX_CHUNK_BYTES is split along z, leaving x/y whole.

    Same reasoning as for raw_data: a chunk decodes in one thread, so a whole-frame
    chunk of a large volume has nothing to parallelise. The split falls on the outermost
    full axis so each chunk stays a contiguous run of the array.
    """
    frames, z, x, y = 2, 160, 128, 128
    values = -np.abs(np.random.randn(frames, z, x, y).astype(np.float32))
    assert values[0].nbytes > MAX_CHUNK_BYTES, "the frame must exceed the cap to test the cap"

    File.create(
        path=tmp_hdf5_path,
        data={"image": {"values": values}},
        overwrite=True,
    )

    with File(tmp_hdf5_path) as file:
        image = file["data/image/values"]
        chunks = image.chunks
        assert np.prod(chunks) * values.dtype.itemsize <= MAX_CHUNK_BYTES
        assert chunks[0] == 1  # still one frame per chunk
        assert 1 <= chunks[1] < z  # split along z ...
        assert chunks[2:] == (x, y)  # ... and only along z
        assert np.array_equal(image[:], values)


def test_default_write_is_paged(tmp_hdf5_path):
    """Files are written with a paged file space, which speeds up streamed opens.

    Paging collects the metadata a reader walks on open into few adjacent pages, so a
    cold open over HTTP costs fewer round trips. It must not change what is stored: the
    file stays a plain HDF5 file, readable by h5py without any special handling.
    """
    File.create(path=tmp_hdf5_path, data=DATA, scan=SCAN, probe=PROBE)  # all defaults

    with h5py.File(tmp_hdf5_path, "r") as file:
        plist = file.id.get_create_plist()
        strategy = plist.get_file_space_strategy()[0]
        assert strategy == h5py.h5f.FSPACE_STRATEGY_PAGE
        assert plist.get_file_space_page_size() == PAGED_LAYOUT["fs_page_size"]
        # plain h5py (no zea key remapping): the file is an ordinary HDF5 file
        assert np.array_equal(file["tracks/track_0/data/raw_data"][:], DATA["raw_data"])


@pytest.mark.heavy
def test_paged_file_readable_by_oldest_supported_h5py(tmp_hdf5_path, tmp_path_factory):
    """A file written with the currently installed h5py opens under the oldest one we support.

    PAGED_LAYOUT caps ``libver`` at "v114" instead of "latest" precisely so that files
    stay portable across h5py/HDF5 releases: "latest" resolves to whatever HDF5 the
    *writer's* h5py bundles, and h5py 3.16 jumped to bundling HDF5 2.0, which writes
    object-header message versions that HDF5 1.14.x (h5py's own floor, ``h5py >=3.11``
    in pyproject.toml) can't parse -- surfacing as "bad version number for datatype/layout
    message" on read. Regression-tested here by installing h5py 3.11.0 into a throwaway
    venv (never touches the environment running the test suite) and reading the file back
    with it in a subprocess.
    """
    File.create(path=tmp_hdf5_path, data=DATA, scan=SCAN, probe=PROBE)

    # uv brings its own interpreter and installer, so it works where `python -m venv`
    # does not: that path goes through ensurepip, which is missing from some base Pythons
    # (the CI runners among them) and fails the venv creation outright. uv is part of
    # zea's dev setup and of every CI job, so requiring it costs nothing here.
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required to provision the oldest-supported-h5py venv")

    venv_dir = tmp_path_factory.mktemp("old_h5py_venv")
    venv_python = venv_dir / "bin" / "python"
    # 3.12 is the newest Python h5py 3.11.0 ships wheels for -- ask for it explicitly so
    # the test does not try to build h5py from source on a newer interpreter.
    create_cmd = [uv, "venv", "--python", "3.12", str(venv_dir)]
    install_cmd = [
        uv,
        "pip",
        "install",
        "--python",
        str(venv_python),
        "-q",
        "h5py==3.11.0",
        "hdf5plugin",
    ]

    create_venv = subprocess.run(create_cmd, capture_output=True, text=True, timeout=300)
    assert create_venv.returncode == 0, (
        f"could not create oldest-supported-h5py venv with {create_cmd}: {create_venv.stderr}"
    )
    pip_install = subprocess.run(install_cmd, capture_output=True, text=True, timeout=300)
    assert pip_install.returncode == 0, (
        f"could not provision oldest-supported-h5py venv (no network access?): {pip_install.stderr}"
    )

    read_script = (
        "import hdf5plugin, h5py, sys\n"
        "def walk(g):\n"
        "    for key in g.keys():\n"
        "        item = g[key]\n"
        "        if isinstance(item, h5py.Group):\n"
        "            walk(item)\n"
        "        else:\n"
        "            item[()] if item.shape == () else item[...]\n"
        f"with h5py.File({str(tmp_hdf5_path)!r}, 'r') as f:\n"
        "    walk(f)\n"
        "print('h5py', h5py.__version__)\n"
    )
    read_result = subprocess.run(
        [str(venv_python), "-c", read_script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert read_result.returncode == 0, (
        f"h5py 3.11 (HDF5 1.14.x) could not read a file written by the current "
        f"h5py: {read_result.stderr}"
    )
    assert "h5py 3.11.0" in read_result.stdout


def test_existing_path(tmp_hdf5_path):
    """Tests if passing a path that already exists raises an error."""
    # Ensure that the file exists
    tmp_hdf5_path.touch()

    with pytest.raises(FileExistsError):
        File.create(
            tmp_hdf5_path,
            data=DATA,
            scan=SCAN,
            probe=PROBE,
            description="Dataset parameters for testing",
        )


def test_overwrite(tmp_hdf5_path):
    """Tests that overwrite=True allows replacing an existing file."""
    tmp_hdf5_path.touch()

    File.create(
        tmp_hdf5_path,
        data=DATA,
        scan=SCAN,
        probe=PROBE,
        description="Dataset parameters for testing",
        overwrite=True,
    )
    validate_file(tmp_hdf5_path)


def test_image_only(tmp_hdf5_path):
    """Tests creating a file with only image data (no scan)."""
    image = {
        "values": np.zeros((n_frames, 256, 256), dtype=np.uint8),
        "coordinates": np.zeros((n_frames, 256, 256, 3), dtype=np.float32),
    }
    File.create(
        tmp_hdf5_path,
        data={"image": image},
        probe=PROBE,
        description="Image-only dataset",
        overwrite=True,
    )

    with File(tmp_hdf5_path) as dataset:
        assert dataset.data.image.values.shape == (n_frames, 256, 256)


def test_custom_map(tmp_hdf5_path):
    """Tests creating a file with a custom map element in the data group."""
    import warnings

    custom_values = np.zeros((n_frames, 64, 64, 1), dtype=np.uint8)
    custom_coordinates = np.zeros((n_frames, 64, 64, 3), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        File.create(
            tmp_hdf5_path,
            data={
                "raw_data": DATA["raw_data"],
                "my_custom_overlay": {
                    "values": custom_values,
                    "coordinates": custom_coordinates,
                    "description": "custom overlay map",
                    "unit": "a.u.",
                },
            },
            scan=SCAN,
            probe=PROBE,
            overwrite=True,
        )

    with File(tmp_hdf5_path) as f:
        assert "my_custom_overlay" in f["data"]
        np.testing.assert_array_equal(f.data.my_custom_overlay.values[:], custom_values)
        np.testing.assert_array_equal(f.data.my_custom_overlay.coordinates[:], custom_coordinates)


@pytest.fixture
def _parameters(tmp_path):
    """Return a Parameters object loaded via File.load_parameters()."""
    path = tmp_path / "_parameters_helper.hdf5"
    generate_example_dataset(path, n_frames=n_frames, n_tx=n_tx, n_el=n_el, n_ax=n_ax)
    with File(path) as f:
        parameters = f.load_parameters()
    return parameters


def test_save_file_custom_maps(tmp_hdf5_path, _parameters):
    """Tests that saving correctly stores custom spatial maps in the data group."""
    import warnings

    custom_values = np.zeros((n_frames, 32, 32, 1), dtype=np.uint8)
    custom_coordinates = np.zeros((n_frames, 32, 32, 3), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        File.create(
            path=tmp_hdf5_path,
            data={
                "raw_data": np.zeros((n_frames, n_tx, n_ax, n_el, n_ch), dtype=np.float32),
                "my_overlay": {
                    "values": custom_values,
                    "coordinates": custom_coordinates,
                },
            },
            scan=_parameters.to_scan_dict(),
            probe=_parameters.to_probe_dict(),
            overwrite=True,
        )

    with File(tmp_hdf5_path) as f:
        assert "my_overlay" in f["data"]
        np.testing.assert_array_equal(f.data.my_overlay.values[:], custom_values)
        np.testing.assert_array_equal(f.data.my_overlay.coordinates[:], custom_coordinates)


def test_save_file_custom_metadata(tmp_hdf5_path, _parameters):
    """Tests that saving correctly stores metadata in the metadata group."""
    File.create(
        path=tmp_hdf5_path,
        data={"raw_data": np.zeros((n_frames, n_tx, n_ax, n_el, n_ch), dtype=np.float32)},
        scan=_parameters.to_scan_dict(),
        probe=_parameters.to_probe_dict(),
        overwrite=True,
        metadata={
            "credit": "Test Lab, 2024",
            "text_report": "Normal acquisition.",
            "annotations": {
                "label": np.array(["healthy", "healthy"]),
            },
        },
    )

    with File(tmp_hdf5_path) as f:
        assert "metadata" in f
        assert f["metadata/credit"][()] == b"Test Lab, 2024"


class _ReadExtent(io.RawIOBase):
    """A read-only file object that records how far into the file h5py reads."""

    def __init__(self, path):
        super().__init__()
        self._file = open(path, "rb")
        self.max_end = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, buffer):
        start = self._file.tell()
        n = self._file.readinto(buffer)
        self.max_end = max(self.max_end, start + n)
        return n

    def seek(self, offset, whence=0):
        return self._file.seek(offset, whence)

    def tell(self):
        return self._file.tell()

    def close(self):
        self._file.close()
        super().close()


@pytest.mark.parametrize("lazy", [False, True])
def test_metadata_is_written_before_the_data(tmp_hdf5_path, tmp_path, lazy):
    """All headers and attributes sit at the start of the file, ahead of the array data.

    Otherwise a header that grows after a large array was written (a dataset's attributes,
    a group's later links) continues past the data, and opening the file over hf:// has to
    fetch that far block too. Many chunks make the chunk index fill the first metadata page
    while the data is written, which is when it used to happen.
    """
    frames = 1500
    # Random, so it does not compress away and the data really lies between the metadata
    # pages; zeros would make the whole file smaller than the bound below.
    values = np.random.default_rng(0).standard_normal((frames, n_tx, n_ax, n_el, n_ch))
    values = values.astype(np.float32)
    if lazy:  # a file-backed array takes the slab-by-slab write path
        mapped = np.memmap(tmp_path / "raw.bin", dtype=np.float32, mode="w+", shape=values.shape)
        mapped[:] = values
        mapped.flush()
        values = mapped
    scan = {**SCAN, "time_to_next_transmit": np.ones((frames, n_tx), dtype=np.float32)}
    File.create(path=tmp_hdf5_path, data={"raw_data": values}, scan=scan, probe=PROBE)

    with h5py.File(tmp_hdf5_path, "r") as file:
        assert file["tracks/track_0/data/raw_data"].id.get_num_chunks() >= 1000

    # Open and walk every header and attribute, as a reader does, without touching the
    # chunk index of the large array (that lives with its data, by design). A plain walk over
    # the group keys: h5py's visit and visititems also read every chunk index.
    def walk(group):
        dict(group.attrs)
        for name in group:
            obj = group[name]
            if isinstance(obj, h5py.Group):
                walk(obj)
            else:
                obj.shape, dict(obj.attrs)

    extent = _ReadExtent(tmp_hdf5_path)
    with h5py.File(extent, "r") as file:
        walk(file)
        headers_end = extent.max_end
        # The small arrays are written first, so the scan parameters sit near the start too.
        scan = file["tracks/track_0/scan"]
        for name in scan:
            scan[name][()]
    extent.close()
    page = PAGED_LAYOUT["fs_page_size"]
    assert os.path.getsize(tmp_hdf5_path) > 10 * 2**20  # the data is far larger
    assert headers_end <= 2 * page
    assert extent.max_end <= 4 * page
    with File(tmp_hdf5_path) as file:  # and the data is all there
        assert np.array_equal(file["data/raw_data"][:], values)
