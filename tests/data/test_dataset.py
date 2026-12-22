"""Testing for `zea.data.datasets` module."""

import re
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from zea.config import Config, check_config
from zea.data.datasets import (
    Dataset,
    Folder,
    H5FileHandleCache,
    split_files_by_directory,
)
from zea.data.file import InvalidZeaFileError
from zea.internal.cache import is_cache_disabled
from zea.internal.checks import _IMAGE_DATA_TYPES, _NON_IMAGE_DATA_TYPES

from .. import DUMMY_DATASET_GRID_SIZE_X, DUMMY_DATASET_GRID_SIZE_Z, DUMMY_DATASET_N_FRAMES
from . import generate_example_dataset

_ALL_DATA_TYPES = _IMAGE_DATA_TYPES + _NON_IMAGE_DATA_TYPES


@pytest.mark.parametrize(
    "file_idx, idx, expected_shape",
    [
        (
            0,
            slice(None),
            (DUMMY_DATASET_N_FRAMES, DUMMY_DATASET_GRID_SIZE_Z, DUMMY_DATASET_GRID_SIZE_X),
        ),
        (
            -1,
            (1, 2, 3),
            (),
        ),
        (
            0,
            [1, 2, 3],
            (3, DUMMY_DATASET_GRID_SIZE_Z, DUMMY_DATASET_GRID_SIZE_X),
        ),
        (
            -1,
            np.array([1, 2, 3]),
            (3, DUMMY_DATASET_GRID_SIZE_Z, DUMMY_DATASET_GRID_SIZE_X),
        ),
        (
            0,
            slice(1, 3),
            (2, DUMMY_DATASET_GRID_SIZE_Z, DUMMY_DATASET_GRID_SIZE_X),
        ),
        (
            -1,
            (0, list(range(5))),
            (5, DUMMY_DATASET_GRID_SIZE_X),
        ),
        (
            0,
            (np.array([1, 2]), slice(10)),
            (2, 10, DUMMY_DATASET_GRID_SIZE_X),
        ),
        (
            0,
            (slice(None), np.arange(10)),
            (DUMMY_DATASET_N_FRAMES, 10, DUMMY_DATASET_GRID_SIZE_X),
        ),
    ],
)
def test_dataset_indexing(file_idx, idx, expected_shape, dummy_dataset_path):
    """Test ui initialization function"""
    config = {"data": {"path": str(dummy_dataset_path)}}
    config = check_config(Config(config))
    dataset = Dataset.from_config(**config.data)

    file = dataset[file_idx]
    data = file[file.format_key("image")]["values"][idx]

    assert data.shape == expected_shape, (
        f"Data shape {data.shape} does not match expected shape {expected_shape}"
    )


def test_folder_copy_key_by_key(dummy_dataset_path, tmp_path):
    """Test copying a `zea.Folder` key by key."""

    _copied_keys = []

    for key in _ALL_DATA_TYPES:
        _copied_keys.append(key)
        _other_keys = [k for k in _ALL_DATA_TYPES if k not in _copied_keys]

        # Copy the folder with the specified key
        folder = Folder(dummy_dataset_path, validate=False)
        folder.copy(tmp_path / "copy", key)

        # Check required keys in the copied folder
        with Dataset(tmp_path / "copy", validate=False) as copied_folder:
            for file in iter(copied_folder):
                for key in _copied_keys:
                    assert key in file["data"], f"Copied folder does not contain {key} key"
                assert "scan" in file, "Copied folder does not contain 'scan' key"

            # Check that the copied folder does not contain other keys
            for file in iter(copied_folder):
                for other_key in _other_keys:
                    assert other_key not in file["data"], (
                        f"Copied folder should not contain {other_key} key"
                    )


def test_folder_copy_all_keys(dummy_dataset_path, tmp_path):
    """Test copying a `zea.Folder` with all keys."""

    # Copy the folder
    folder = Folder(dummy_dataset_path, validate=False)
    folder.copy(tmp_path / "copy", key="all")

    # Check required keys in the copied folder
    with Dataset(tmp_path / "copy", validate=False) as copied_folder:
        for file in iter(copied_folder):
            for key in _ALL_DATA_TYPES:
                assert key in file["data"], f"Copied folder does not contain {key} key"
            assert "scan" in file, "Copied folder does not contain 'scan' key"


@pytest.mark.parametrize(
    "dir_sizes, splits, expected_counts",
    [
        # full split returns all files from both directories
        ([10, 20], [1.0, 1.0], [10, 20]),
        # half split from each directory
        ([10, 20], [0.5, 0.5], [5, 10]),
        # zero split from first directory, all from second
        ([10, 20], [0.0, 1.0], [0, 20]),
        # all from first, none from second
        ([10, 20], [1.0, 0.0], [10, 0]),
        # three directories, full split
        ([5, 5, 5], [1.0, 1.0, 1.0], [5, 5, 5]),
        # three directories, partial split (int truncation: int(0.6*5)=3)
        ([5, 5, 5], [0.6, 0.6, 0.6], [3, 3, 3]),
        # single directory
        ([8], [0.25], [2]),
    ],
)
def test_split_files_by_directory(dir_sizes, splits, expected_counts, tmp_path):
    """Test that split_files_by_directory returns the correct number of files per directory."""

    # Build fake file paths (no real files needed)
    directories = [str(tmp_path / f"dir{i}") for i in range(len(dir_sizes))]
    file_names = []
    for dir_path, n_files in zip(directories, dir_sizes):
        for j in range(n_files):
            file_names.append(str(Path(dir_path) / f"file{j:04d}.hdf5"))

    result = split_files_by_directory(file_names, directories, splits)

    assert len(result) == sum(expected_counts), (
        f"Expected {sum(expected_counts)} files, got {len(result)}"
    )

    # Verify the correct number of files was taken from each directory
    for dir_path, expected in zip(directories, expected_counts):
        count = sum(1 for f in result if f.startswith(dir_path))
        assert count == expected, f"Expected {expected} files from '{dir_path}', got {count}"


def test_find_h5_files_finds_only_h5(tmp_path):
    """Folder.find_h5_files returns only .hdf5 / .h5 files, ignoring others."""

    # Create two HDF5 files and one unrelated file
    generate_example_dataset(tmp_path / "a.hdf5")
    generate_example_dataset(tmp_path / "b.h5")
    (tmp_path / "notes.txt").write_text("ignore me")

    folder = Folder(tmp_path, validate=False)
    found = folder.find_h5_files()

    assert len(found) == 2
    assert all(f.endswith((".hdf5", ".h5")) for f in found)
    assert not any(f.endswith(".txt") for f in found)


def test_find_h5_files_recurses_subdirectories(tmp_path):
    """find_h5_files discovers files in nested sub-directories."""

    (tmp_path / "sub").mkdir()
    generate_example_dataset(tmp_path / "root.hdf5")
    generate_example_dataset(tmp_path / "sub" / "nested.hdf5")

    folder = Folder(tmp_path, validate=False)
    found = folder.find_h5_files()

    assert len(found) == 2


def test_folder_properties(dummy_dataset_path):
    """Folder exposes correct n_files, __len__, __repr__ and __str__."""
    folder = Folder(dummy_dataset_path, validate=False)

    assert folder.n_files == 2
    assert len(folder) == 2
    assert repr(folder) == f"Folder(n_files=2, folder='{dummy_dataset_path}')"
    assert str(dummy_dataset_path) in repr(folder)
    assert str(folder) == f"Folder with 2 files in '{dummy_dataset_path}'"


def test_dataset_properties(dummy_dataset_path):
    """Dataset exposes correct n_files, __len__, __repr__ and __str__."""
    with Dataset(dummy_dataset_path, validate=False) as dataset:
        assert dataset.n_files == 2
        assert len(dataset) == 2
        assert repr(dataset) == "Dataset(n_files=2)"
        assert str(dataset) == "Dataset with 2 files"


def test_folder_rejects_invalid_type():
    """Folder raises ValueError when given a non-string/Path argument."""
    with pytest.raises(ValueError, match="Invalid folder path"):
        Folder(12345, validate=False)


def test_folder_rejects_single_file(dummy_dataset_path):
    """Folder raises ValueError when given a path to a single file."""
    file_path = next(Path(dummy_dataset_path).glob("*.hdf5"))
    with pytest.raises(ValueError, match="Use File class instead"):
        Folder(file_path, validate=False)


def test_dataset_lazy_hf_streams_on_access():
    """lazy=True stores hf:// pointers at init and streams each file on first access.

    Access must not resolve (download) the file via ``_hf_resolve_path``; instead the
    ``hf://`` URI is passed straight to ``File``, which streams it (stream=True default).
    """
    hf_files = [("file1.hdf5", 1024), ("file2.hdf5", 2048)]

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=hf_files),
        patch("zea.data.datasets._hf_resolve_path") as mock_resolve,
        patch("zea.data.datasets.File") as mock_file,
    ):
        ds = Dataset("hf://org/myrepo", lazy=True)

        # No download/resolution at init
        mock_resolve.assert_not_called()
        assert len(ds) == 2
        assert ds.file_paths[0] == "hf://org/myrepo/file1.hdf5"
        assert ds.file_paths[1] == "hf://org/myrepo/file2.hdf5"
        # __len__ and file_paths must not trigger resolution
        mock_resolve.assert_not_called()

        # First access streams the file (opens the hf:// URI directly), never downloads it
        _ = ds[0]
        mock_resolve.assert_not_called()
        mock_file.assert_called_once_with(
            "hf://org/myrepo/file1.hdf5", "r", progress=False, revision=None, validate=True
        )
        # Pointer preserved as the hf:// URI so it keeps streaming, not swapped for a local path
        assert ds.file_paths[0] == "hf://org/myrepo/file1.hdf5"
        assert ds.file_paths[1] == "hf://org/myrepo/file2.hdf5"

        # Second access to the same index reuses the cached handle, no re-open
        mock_file.reset_mock()
        _ = ds[0]
        mock_file.assert_not_called()
        mock_resolve.assert_not_called()

        ds.close()


def test_dataset_lazy_hf_streams_at_requested_revision():
    """A non-default revision must reach ``File`` so the stream targets that branch/tag."""
    hf_files = [("file1.hdf5", 1024)]

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=hf_files),
        patch("zea.data.datasets._hf_resolve_path"),
        patch("zea.data.datasets.File") as mock_file,
    ):
        ds = Dataset("hf://org/myrepo", lazy=True, revision="v0.1.0")
        _ = ds[0]
        mock_file.assert_called_once_with(
            "hf://org/myrepo/file1.hdf5", "r", progress=False, revision="v0.1.0", validate=True
        )
        ds.close()


def test_validator_hash_tracks_zea_data_sources():
    """Cached validation verdicts must not outlive the rules that produced them.

    ``_validator_hash`` keys those verdicts on the source of ``zea.data``, where the
    validators and the schema live, so any change there invalidates the cache. Probed
    with a temporary module rather than by editing a real one.
    """
    import zea.data
    from zea.data.datasets import _validator_hash

    def fresh():
        _validator_hash.cache_clear()
        return _validator_hash()

    baseline = fresh()
    assert fresh() == baseline  # deterministic

    probe = Path(zea.data.__file__).parent / "_validator_hash_probe.py"
    try:
        probe.write_text("# probe\n")
        assert fresh() != baseline
    finally:
        probe.unlink(missing_ok=True)

    assert fresh() == baseline


def test_file_hash_follows_remote_content(tmp_path):
    """A lazy ``hf://`` path has no size or mtime locally, so the hash must key on the
    content id -- otherwise a re-upload keeps serving shapes from the superseded file."""
    from zea.data.datasets import _file_hash

    remote = ["hf://org/myrepo/file1.hdf5"]
    with patch("zea.data.datasets._hf_content_id", return_value="sha-a") as content_id:
        baseline = _file_hash(remote)
        assert _file_hash(remote) == baseline
        # The revision reaches the hub lookup, so two revisions of one path differ.
        _file_hash(remote, revision="v0.1.0")
    assert content_id.call_args.kwargs == {"revision": "v0.1.0"}

    with patch("zea.data.datasets._hf_content_id", return_value="sha-b"):
        assert _file_hash(remote) != baseline

    # A path the listing cannot identify still hashes stably, just not per version.
    with patch("zea.data.datasets._hf_content_id", return_value=None):
        assert _file_hash(remote) == _file_hash(remote)


def test_dataset_lazy_hf_validates_each_file_once():
    """Validation on open is per path, not per open: a reopened handle skips it.

    Local paths are validated once at discovery (with a cached verdict), so a lazy
    ``hf://`` pointer should not pay to re-stream its structure every time the LRU
    evicts and reopens its handle.
    """
    hf_files = [("file1.hdf5", 1024), ("file2.hdf5", 2048)]

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=hf_files),
        patch("zea.data.datasets._hf_resolve_path"),
        patch("zea.data.datasets.File") as mock_file,
    ):
        # Capacity of one, so opening file2 evicts file1's handle.
        ds = Dataset("hf://org/myrepo", lazy=True, file_handle_cache_capacity=1)
        _ = ds[0]
        assert mock_file.call_args.kwargs["validate"] is True

        mock_file.reset_mock()
        _ = ds[1]  # evicts file1
        _ = ds[0]  # reopens file1: already validated, so not re-validated
        assert [c.kwargs["validate"] for c in mock_file.call_args_list] == [True, False]
        ds.close()


def test_dataset_lazy_hf_revalidates_after_a_failed_open():
    """A validation failure must not mark the path validated: the next open retries."""
    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=[("file1.hdf5", 1024)]),
        patch("zea.data.datasets._hf_resolve_path"),
        patch(
            "zea.data.datasets.File", side_effect=InvalidZeaFileError("not a zea file")
        ) as mock_file,
    ):
        ds = Dataset("hf://org/myrepo", lazy=True)
        for _ in range(2):
            with pytest.raises(InvalidZeaFileError):
                _ = ds[0]
        assert [c.kwargs["validate"] for c in mock_file.call_args_list] == [True, True]


def test_file_handle_cache_never_validates():
    """A plain handle cache does not know where its paths came from, so it never validates."""
    with patch("zea.data.datasets.File") as mock_file:
        H5FileHandleCache().get_file("hf://org/myrepo/file1.hdf5")

    mock_file.assert_called_once_with(
        "hf://org/myrepo/file1.hdf5", "r", progress=False, revision=None, validate=False
    )


def test_copy_downloads_hf_source_instead_of_streaming(tmp_path):
    """``_copy_h5_files`` must never hand a streamed ``hf://`` source to h5py.copy(): it opens
    the source with ``stream=False`` (a full local download) at the requested revision."""
    from zea.data.datasets import _copy_h5_files

    with patch("zea.data.datasets.File") as mock_file:
        _copy_h5_files(
            ["hf://org/myrepo/file1.hdf5"],
            base_path="hf://org/myrepo",
            to_path=tmp_path / "out",
            key="all",
            mode="w",
            revision="v0.1.0",
        )
        # The source File (first open) forces a download at the requested revision.
        src_call = mock_file.call_args_list[0]
        assert src_call.args[0] == "hf://org/myrepo/file1.hdf5"
        assert src_call.kwargs == {"stream": False, "revision": "v0.1.0", "validate": False}


#: Stands in for the shape sweep, which would otherwise open every (streamed) file.
_FAKE_SHAPES = ([(4, 32, 32)], {}, {})


@pytest.mark.parametrize("lazy", [True, False])
def test_dataloader_forwards_lazy(tmp_path, lazy):
    """``lazy`` reaches the Dataset, so a lazy source streams and an eager one downloads."""
    from zea.data.dataloader import H5DataSource

    f = tmp_path / "file1.hdf5"
    generate_example_dataset(f)

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=[("file1.hdf5", 1024)]),
        patch("zea.data.datasets._hf_resolve_path", return_value=tmp_path),
        patch("zea.data.datasets.search_file_tree", return_value=[f]),
        patch("zea.data.datasets.Dataset.load_file_shapes", return_value=_FAKE_SHAPES),
    ):
        source = H5DataSource("hf://org/myrepo", key="data/image", lazy=lazy)

    streamed = [str(p).startswith("hf://") for p in source.file_paths]
    assert all(streamed) if lazy else not any(streamed)


def test_dataloader_lazy_hf_reads_the_requested_revision(tmp_path):
    """A pinned revision must survive every open a lazy source makes.

    Two revisions of one ``hf://`` path hold different data here, so reading the wrong
    one is visible rather than silently equivalent: the shape sweep at init opens the
    files itself, and the per-thread handle cache reopens them long after the ``Dataset``
    that discovered them is closed.
    """
    from zea.data import datasets as datasets_module
    from zea.data.dataloader import H5DataSource

    revisions = {"v0.1.0": tmp_path / "old.hdf5", "v0.2.0": tmp_path / "new.hdf5"}
    for n_frames, path in zip((2, 3), revisions.values()):
        generate_example_dataset(path, n_frames=n_frames, n_ax=16, n_el=4, n_tx=2)

    real_file = datasets_module.File

    def open_at_revision(file_path, *args, revision=None, **kwargs):
        """Stand in for the hub: resolve the one remote path to the asked-for revision."""
        assert str(file_path).startswith("hf://"), f"expected a lazy pointer, got {file_path}"
        return real_file(revisions[revision], *args, **kwargs)

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=[("file1.hdf5", 1024)]),
        # Unique per run, so the cached shape sweep of an earlier run cannot answer this one.
        patch(
            "zea.data.datasets._hf_content_id",
            side_effect=lambda fp, **kw: f"{fp}@{kw.get('revision')}@{tmp_path}",
        ),
        patch("zea.data.datasets.File", side_effect=open_at_revision),
    ):
        source = H5DataSource(
            "hf://org/myrepo", key="data/raw_data", lazy=True, revision="v0.2.0", validate=False
        )
        try:
            # The shape sweep read the pinned revision, not the repo default.
            assert source.file_shapes[0][0] == 3
            # ... and so did the handle cache that serves the sample itself.
            sample = np.asarray(source[0])
        finally:
            source.close()

    with real_file(revisions["v0.2.0"], "r") as file:
        expected = file["data/raw_data"][0]
    np.testing.assert_array_equal(sample, expected)


def test_dataloader_notes_when_stream_exceeds_chunk_cache():
    """Streaming more than the chunk cache holds re-downloads every epoch, so it says so."""
    from zea.data import dataloader as dataloader_module
    from zea.data.dataloader import H5DataSource

    oversized = dataloader_module.chunk_cache.MAX_BYTES + 1

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=[("file1.hdf5", oversized)]),
        patch("zea.data.datasets.Dataset.load_file_shapes", return_value=_FAKE_SHAPES),
        patch.object(dataloader_module, "_noted_streaming", False),
        patch.object(dataloader_module.chunk_cache, "ENABLED", True),
        patch("zea.data.dataloader.log") as mock_log,
    ):
        H5DataSource("hf://org/myrepo", key="data/image", lazy=True)
        # Only the first loader notes it: the message is about the data, not the loader.
        H5DataSource("hf://org/myrepo", key="data/image", lazy=True)

    mock_log.warning.assert_not_called()
    assert mock_log.info.call_count == 1
    assert "chunk cache" in mock_log.info.call_args[0][0]


def test_dataloader_does_not_note_when_stream_fits_chunk_cache():
    """A dataset the cache can hold streams without comment."""
    from zea.data import dataloader as dataloader_module
    from zea.data.dataloader import H5DataSource

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=[("file1.hdf5", 1024)]),
        patch("zea.data.datasets.Dataset.load_file_shapes", return_value=_FAKE_SHAPES),
        patch.object(dataloader_module, "_noted_streaming", False),
        patch("zea.data.dataloader.log") as mock_log,
    ):
        H5DataSource("hf://org/myrepo", key="data/image", lazy=True)

    mock_log.info.assert_not_called()


def test_dataloader_does_not_note_when_chunk_cache_is_off():
    """Without a chunk cache there is nothing to exceed."""
    from zea.data import dataloader as dataloader_module
    from zea.data.dataloader import H5DataSource

    oversized = dataloader_module.chunk_cache.MAX_BYTES + 1

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=[("file1.hdf5", oversized)]),
        patch("zea.data.datasets.Dataset.load_file_shapes", return_value=_FAKE_SHAPES),
        patch.object(dataloader_module, "_noted_streaming", False),
        patch.object(dataloader_module.chunk_cache, "ENABLED", False),
        patch("zea.data.dataloader.log") as mock_log,
    ):
        H5DataSource("hf://org/myrepo", key="data/image", lazy=True)

    mock_log.info.assert_not_called()


def test_dataset_hf_large_warns_about_gb_size(tmp_path):
    """_find_hf_files logs a warning with GB size when >10 non-lazy files are found."""
    f = tmp_path / "file00.hdf5"
    generate_example_dataset(f)

    # 12 files × 100 MB each = 1.2 GB
    hf_files = [(f"file{i:02d}.hdf5", 100_000_000) for i in range(12)]

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=hf_files),
        patch("zea.data.datasets._hf_resolve_path", return_value=tmp_path),
        patch("zea.data.datasets.search_file_tree", return_value=[f]),
        patch("zea.data.datasets.log") as mock_log,
    ):
        ds = Dataset("hf://org/myrepo", lazy=False, _suggest_lazy=True)

    msgs = [str(c.args[0]) for c in mock_log.warning.call_args_list]
    assert any("GB" in m for m in msgs), "expected GB size in warning"
    assert any("lazy=True" in m for m in msgs), "expected lazy suggestion in warning"
    ds.close()


def test_dataset_hf_large_no_lazy_suggestion(tmp_path):
    """_find_hf_files omits the lazy hint when _suggest_lazy=False."""
    f = tmp_path / "file00.hdf5"
    generate_example_dataset(f)

    hf_files = [(f"file{i:02d}.hdf5", 50_000_000) for i in range(12)]  # 12 × 50 MB

    with (
        patch("zea.data.datasets._hf_list_h5_files", return_value=hf_files),
        patch("zea.data.datasets._hf_resolve_path", return_value=tmp_path),
        patch("zea.data.datasets.search_file_tree", return_value=[f]),
        patch("zea.data.datasets.log") as mock_log,
    ):
        ds = Dataset("hf://org/myrepo", lazy=False, _suggest_lazy=False)

    msgs = [str(c.args[0]) for c in mock_log.warning.call_args_list]
    assert any("GB" in m for m in msgs)
    assert not any("lazy=True" in m for m in msgs)
    ds.close()


class TestValidation:
    """``Dataset``/``Folder`` validate their files in one cached pass (no flag file)."""

    @staticmethod
    def _broken_file(path):
        """Write an hdf5 file that is not a zea file."""
        with h5py.File(path, "w") as f:
            f.create_dataset("data", data=np.zeros((2, 4), dtype=np.float32))

    def test_invalid_file_raises_and_names_it(self, dummy_dataset_path, tmp_path):
        """A bad file in the folder fails construction, naming the file and the escape hatch."""
        folder = Path(dummy_dataset_path)
        self._broken_file(folder / "broken.hdf5")

        with pytest.raises(ValueError) as excinfo:
            Dataset(folder)

        message = str(excinfo.value)
        assert "broken.hdf5" in message
        assert "validate=False" in message

    def test_invalid_file_accepted_with_validate_false(self, dummy_dataset_path):
        """``validate=False`` still opens a folder containing a non-zea file."""
        folder = Path(dummy_dataset_path)
        self._broken_file(folder / "broken.hdf5")

        with Dataset(folder, validate=False) as dataset:
            assert dataset.n_files == 3

    def test_validation_writes_nothing_to_the_data_folder(self, dummy_dataset_path):
        """Validation must not leave flag or log files next to the data."""
        folder = Path(dummy_dataset_path)
        before = sorted(p.name for p in folder.iterdir())

        with Dataset(folder):
            pass

        assert sorted(p.name for p in folder.iterdir()) == before

    def test_second_pass_is_served_from_cache(self, dummy_dataset_path):
        """Validating an unchanged dataset again does not reopen its files."""
        if is_cache_disabled():
            pytest.skip("ZEA_DISABLE_CACHE is set, so every pass revalidates by design")

        with Dataset(dummy_dataset_path):
            pass  # first pass populates the cache

        with patch("zea.data.datasets._validate_h5_file") as mock_validate:
            with Dataset(dummy_dataset_path):
                pass
        mock_validate.assert_not_called()

    def test_cache_invalidated_when_a_file_changes(self, dummy_dataset_path):
        """A file edited in place after a clean pass is caught, not served from cache."""
        folder = Path(dummy_dataset_path)
        with Dataset(folder):
            pass

        victim = sorted(folder.glob("*.hdf5"))[0]
        self._broken_file(victim)

        with pytest.raises(ValueError, match=victim.name):
            Dataset(folder)

    def test_lazy_hf_files_are_not_validated_at_discovery(self, tmp_path):
        """Streaming every remote file at init would defeat lazy=True."""
        hf_files = [(f"file{i:02d}.hdf5", 1024) for i in range(3)]

        with (
            patch("zea.data.datasets._hf_list_h5_files", return_value=hf_files),
            patch("zea.data.datasets._validate_h5_file") as mock_validate,
        ):
            ds = Dataset("hf://org/myrepo", lazy=True, validate=True)

        mock_validate.assert_not_called()
        ds.close()

    def test_folder_validate_raises(self, dummy_dataset_path):
        """``Folder(validate=True)`` reports invalid files the same way."""
        folder = Path(dummy_dataset_path)
        self._broken_file(folder / "broken.hdf5")

        with pytest.raises(ValueError, match="broken.hdf5"):
            Folder(folder, validate=True)


class TestSweepWorkers:
    """The parallel per-file sweeps use a bounded, configurable number of workers."""

    def test_default_is_bounded(self, monkeypatch):
        from zea.data import datasets

        monkeypatch.delenv("ZEA_FIND_H5_SHAPES_WORKERS", raising=False)
        monkeypatch.setattr(datasets.os, "cpu_count", lambda: 256)
        assert datasets._sweep_workers(10_000) == datasets._DEFAULT_SWEEP_WORKERS

    def test_environment_variable(self, monkeypatch):
        from zea.data import datasets

        monkeypatch.setenv("ZEA_FIND_H5_SHAPES_WORKERS", "5")
        monkeypatch.setattr(datasets.os, "cpu_count", lambda: 256)
        assert datasets._sweep_workers(10_000) == 5

    def test_never_more_than_cores_or_files(self, monkeypatch):
        from zea.data import datasets

        monkeypatch.setenv("ZEA_FIND_H5_SHAPES_WORKERS", "64")
        monkeypatch.setattr(datasets.os, "cpu_count", lambda: 8)
        assert datasets._sweep_workers(10_000) == 8
        assert datasets._sweep_workers(3) == 3

    def test_bad_value_falls_back(self, monkeypatch):
        from zea.data import datasets

        monkeypatch.setenv("ZEA_FIND_H5_SHAPES_WORKERS", "lots")
        monkeypatch.setattr(datasets.os, "cpu_count", lambda: 256)
        assert datasets._sweep_workers(10_000) == datasets._DEFAULT_SWEEP_WORKERS


class TestParallelSweep:
    """Remote files are swept in a thread pool; local files in forked processes on Linux, and
    serially elsewhere unless ``ZEA_FIND_H5_SHAPES_PARALLEL=processes``."""

    @pytest.mark.parametrize(
        "fork, setting, start_method",
        [
            (False, "1", "serial"),
            (True, "1", "fork"),
            (False, "processes", None),  # the platform's default start method
            (False, "0", "serial"),
        ],
    )
    def test_local_files(self, dummy_dataset_path, monkeypatch, fork, setting, start_method):
        """Local files never use the thread pool, and results keep file order."""
        import sys

        from zea.data import datasets

        if fork and not sys.platform.startswith("linux"):
            pytest.skip("local sweeps fork on Linux only")
        folder = Path(dummy_dataset_path)
        TestValidation._broken_file(folder / "broken.hdf5")
        files = sorted(str(p) for p in folder.glob("*.hdf5")) * 4
        monkeypatch.setattr(datasets, "_PARALLEL_MIN_FILES", 2)
        monkeypatch.setattr(datasets, "_FORK_LOCAL_SWEEPS", fork)
        monkeypatch.setenv("ZEA_FIND_H5_SHAPES_PARALLEL", setting)
        # Spawned workers each import zea, so keep the pool small.
        monkeypatch.setenv("ZEA_FIND_H5_SHAPES_WORKERS", "2")
        with (
            patch.object(datasets, "ThreadPoolExecutor", wraps=datasets.ThreadPoolExecutor) as pool,
            patch.object(
                datasets.multiprocessing, "get_context", wraps=datasets.multiprocessing.get_context
            ) as get_context,
        ):
            results = datasets._map_over_files(datasets._validate_h5_file, files, "sweep")

        pool.assert_not_called()
        if start_method == "serial":
            get_context.assert_not_called()
        else:
            get_context.assert_called_once_with(start_method)
        assert [error is None for error in results] == [
            not f.endswith("broken.hdf5") for f in files
        ]

    def test_remote_files_use_the_pool_in_order(self, monkeypatch):
        """hf:// paths go through the pool, wrapped to fetch blocks outside h5py."""
        from zea.data import datasets

        files = [f"hf://org/repo/f{i}.hdf5" for i in range(8)]
        monkeypatch.setattr(datasets, "_PARALLEL_MIN_FILES", 2)
        monkeypatch.setenv("ZEA_FIND_H5_SHAPES_PARALLEL", "1")
        with patch.object(
            datasets, "ThreadPoolExecutor", wraps=datasets.ThreadPoolExecutor
        ) as pool:
            results = datasets._map_over_files(str.upper, files, "sweep")

        pool.assert_called_once()
        assert results == [f.upper() for f in files]


@pytest.mark.parametrize(
    "hf_path, message",
    [
        (
            "hf://org/myrepo/data/missing.hdf5",
            "File not found on Hugging Face: hf://org/myrepo/data/missing.hdf5",
        ),
        (
            "hf://org/myrepo/empty_folder",
            "No HDF5 files found in Hugging Face folder: hf://org/myrepo/empty_folder",
        ),
        (  # a repo whose name ends in .h5 is still a repo
            "hf://org/repo.h5",
            "No HDF5 files found in Hugging Face folder: hf://org/repo.h5",
        ),
        (  # a trailing slash does not make a file a folder
            "hf://org/myrepo/data/missing.h5/",
            "File not found on Hugging Face: hf://org/myrepo/data/missing.h5/",
        ),
    ],
)
def test_dataset_hf_path_not_found(hf_path, message):
    """A missing hf:// file is reported as a missing file, not as an empty folder."""
    with patch("zea.data.datasets._hf_list_h5_files", return_value=[]):
        with pytest.raises(FileNotFoundError, match=re.escape(message)):
            Dataset(hf_path, lazy=True)


@pytest.mark.parametrize("name, kind", [("missing.hdf5", "File"), ("missing_folder", "Folder")])
def test_dataset_local_path_not_found(tmp_path, name, kind):
    """A local path that does not exist is named in the error, not silently skipped."""
    path = tmp_path / name
    with pytest.raises(FileNotFoundError, match=re.escape(f"{kind} not found: {path}")):
        Dataset(path)
