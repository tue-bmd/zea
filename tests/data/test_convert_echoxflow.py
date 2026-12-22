"""Fast unit tests for the EchoXFlow conversion module (``zea.data.convert.echoxflow``).

Covers Zarr v2 decoding edge cases, Croissant/split parsing, polar/spherical
geometry and timing helpers, annotation collectors (overlays, spectral/M-mode,
3-D LV meshes, RV/LV/LA strain), multi-track Doppler/dual-sector conversion,
resuming/filtering/upload logic in ``convert_echoxflow``, and worker validation.
"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numcodecs
import numpy as np
import pytest

from zea.data.convert import echoxflow
from zea.data.convert.utils import run_conversion_tasks
from zea.data.file import File


def _write_zarr_array(
    array_dir: Path,
    arr: np.ndarray,
    *,
    chunks: tuple[int, ...] | None = None,
    compressor: dict | None = None,
    filters: list[dict] | None = None,
    order: str = "C",
    dimension_separator: str = ".",
    fill_value=None,
    skip_chunks: set[str] = frozenset(),
) -> None:
    """Write a Zarr v2 array directory with configurable codecs, order, and missing chunks."""
    array_dir.mkdir(parents=True, exist_ok=True)
    if chunks is None:
        chunks = arr.shape
    meta = {
        "zarr_format": 2,
        "shape": list(arr.shape),
        "chunks": list(chunks),
        "dtype": arr.dtype.str,
        "compressor": compressor,
        "filters": filters,
        "order": order,
        "dimension_separator": dimension_separator,
        "fill_value": fill_value,
    }
    (array_dir / ".zarray").write_text(json.dumps(meta))

    comp_codec = numcodecs.get_codec(compressor) if compressor else None
    flt_codecs = [numcodecs.get_codec(f) for f in (filters or [])]

    def _encode(buf: bytes) -> bytes:
        # Zarr v2 encodes filters first, then compressor.
        out = buf
        for flt in flt_codecs:
            out = flt.encode(out)
        if comp_codec is not None:
            out = comp_codec.encode(out)
        return out

    if arr.ndim == 0:
        if "0" not in skip_chunks:
            (array_dir / "0").write_bytes(_encode(arr.tobytes()))
        return

    if arr.size == 0:
        return

    grid = [int(np.ceil(s / c)) for s, c in zip(arr.shape, chunks)]
    for idx in np.ndindex(*grid):
        name = dimension_separator.join(map(str, idx))
        if name in skip_chunks:
            continue
        sl = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, chunks, arr.shape))
        sub = arr[sl]
        if sub.shape != chunks:
            padded = np.zeros(chunks, dtype=arr.dtype)
            padded[tuple(slice(0, x) for x in sub.shape)] = sub
            sub = padded
        chunk_path = array_dir / name
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(_encode(sub.tobytes(order=order)))


def _write_store(
    root: Path,
    exam_id: str,
    rec_id: str,
    arrays: dict[str, np.ndarray],
    manifest: dict | None = None,
) -> tuple[str, Path]:
    """Create a synthetic Zarr v2 store and return ``(zarr_rel_path, store_dir)``."""
    zarr_rel = f"exams/{exam_id}/{rec_id}.zarr"
    store_dir = root / zarr_rel
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / ".zgroup").write_text('{"zarr_format": 2}')
    if manifest is not None:
        (store_dir / ".zattrs").write_text(json.dumps({"recording_manifest": manifest}))
    for rel_path, arr in arrays.items():
        _write_zarr_array(store_dir / rel_path, arr)
    return zarr_rel, store_dir


def _minimal_bmode_geom() -> dict:
    return {
        "depth_start_m": 0.01,
        "depth_end_m": 0.12,
        "tilt_rad": 0.0,
        "width_rad": 0.8,
        "origo": [0.0, 0.0, 0.0],
    }


def _minimal_3d_geom() -> dict:
    return {
        "DepthStart": 0.01,
        "DepthEnd": 0.12,
        "Width": 0.8,
        "ElevationWidth": 0.6,
        "coordinate_system": "spherical_sector_3d",
    }


# ---------------------------------------------------------------------------
# Pure Zarr v2 reader & low-level helpers
# ---------------------------------------------------------------------------


def test_zarr_v2_reader_edge_cases(tmp_path):
    """Cover missing attrs/.zarray, 0-D scalars, empty arrays, filters, F-order, fill_value."""
    # Missing .zattrs -> {}
    empty_dir = tmp_path / "empty_group"
    empty_dir.mkdir()
    assert echoxflow.read_zarr_attrs(empty_dir) == {}

    # Missing .zarray -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match=r"Missing \.zarray"):
        echoxflow.read_zarr_array(empty_dir / "does_not_exist")

    # 0-D scalar with missing chunk '0' uses fill_value
    scalar_missing = tmp_path / "scalar_missing"
    _write_zarr_array(
        scalar_missing,
        np.array(3.5, dtype=np.float32),
        fill_value=7.25,
        skip_chunks={"0"},
    )
    out = echoxflow.read_zarr_array(scalar_missing)
    assert out.shape == ()
    assert out.dtype == np.float32
    assert np.isclose(out.item(), 7.25)

    # 0-D scalar with present chunk + filters + compressor
    scalar_encoded = tmp_path / "scalar_encoded"
    _write_zarr_array(
        scalar_encoded,
        np.array(9.5, dtype=np.float32),
        compressor={"id": "zlib", "level": 1},
        filters=[{"id": "shuffle", "elementsize": 4}],
    )
    out_enc = echoxflow.read_zarr_array(scalar_encoded)
    assert out_enc.shape == ()
    assert np.isclose(out_enc.item(), 9.5)

    # Empty array -> early return
    empty_arr_dir = tmp_path / "empty_arr"
    _write_zarr_array(empty_arr_dir, np.empty((0, 4), dtype=np.float32), chunks=(1, 4))
    out_empty = echoxflow.read_zarr_array(empty_arr_dir)
    assert out_empty.shape == (0, 4)
    assert out_empty.dtype == np.float32

    # Multi-chunk Fortran-order array with edge chunk, filter, no compressor, and missing chunk
    multi = np.arange(15, dtype=np.int32).reshape((3, 5), order="F")
    multi_dir = tmp_path / "multi_f"
    _write_zarr_array(
        multi_dir,
        multi,
        chunks=(2, 3),
        compressor=None,
        filters=[{"id": "shuffle", "elementsize": 4}],
        order="F",
        fill_value=-9,
        skip_chunks={"1.1"},
    )
    out_multi = echoxflow.read_zarr_array(multi_dir)
    expected = multi.copy()
    expected[2:, 3:] = -9
    np.testing.assert_array_equal(out_multi, expected)

    # Nested dimension_separator='/' with Shuffle filter + zlib compressor together
    nested_arr = np.arange(12, dtype=np.int32).reshape(3, 4)
    nested_dir = tmp_path / "nested_sep"
    _write_zarr_array(
        nested_dir,
        nested_arr,
        chunks=(2, 2),
        compressor={"id": "zlib", "level": 1},
        filters=[{"id": "shuffle", "elementsize": 4}],
        dimension_separator="/",
    )
    np.testing.assert_array_equal(echoxflow.read_zarr_array(nested_dir), nested_arr)

    # String array with fill_value=None and missing chunk defaults to ""
    str_arr = np.array(["aa", "bb"], dtype="<U4")
    str_dir = tmp_path / "str_arr"
    _write_zarr_array(str_dir, str_arr, chunks=(1,), fill_value=None, skip_chunks={"1"})
    out_str = echoxflow.read_zarr_array(str_dir)
    assert list(out_str) == ["aa", ""]


def test_sanitize_and_catalog_helpers(tmp_path):
    """Cover _sanitize_snake_case, load_croissant_catalog, load_splits, and stats fallback."""
    assert echoxflow._sanitize_snake_case("!!!") == "item_unnamed"
    assert echoxflow._sanitize_snake_case("4ch", prefix="p_") == "p_4ch"
    assert echoxflow._sanitize_snake_case("LV-Endo 2D") == "lv_endo_2d"

    # load_croissant_catalog skips incomplete array / link rows
    croissant_path = tmp_path / "sub" / "croissant.json"
    croissant_path.parent.mkdir(parents=True)
    croissant_path.write_text(
        json.dumps(
            {
                "recordSet": [
                    {
                        "name": "recordings",
                        "data": [
                            {
                                "recordings/recording_id": "r1",
                                "recordings/exam_id": "e1",
                                "recordings/frame_counts_by_content_type": {"custom_mode": 7},
                                "recordings/median_delta_time_by_content_type": {},
                            }
                        ],
                    },
                    {
                        "name": "arrays",
                        "data": [
                            {"arrays/recording_id": "r1", "arrays/array_path": "a"},
                            {
                                "arrays/recording_id": "r1",
                                "arrays/array_path": "b",
                                "arrays/data_sha256": "abc",
                            },
                        ],
                    },
                    {
                        "name": "recording_links",
                        "data": [
                            {"recording_links/source_recording_id": "s1"},
                            {
                                "recording_links/source_recording_id": "s2",
                                "recording_links/linked_recording_id": "r1",
                            },
                        ],
                    },
                ]
            }
        )
    )
    cat = echoxflow.load_croissant_catalog(croissant_path)
    assert cat["array_sha256"] == {("r1", "b"): "abc"}
    assert list(cat["links_by_target"].keys()) == ["r1"]
    assert echoxflow._primary_bmode_stats(cat["recordings_by_id"]["r1"]) == (7, 0.0)
    assert echoxflow._primary_bmode_stats(
        {
            "frame_counts_by_content_type": {"2d_brightness_mode": 5},
            "median_delta_time_by_content_type": {"2d_brightness_mode": 0.0},
        }
    ) == (5, 0.0)

    # Missing splits.csv -> ({}, None)
    assert echoxflow.load_splits(croissant_path.parent, croissant_path) == ({}, None)

    # splits.csv found in src_root.parent, skipping blank five_fold_split rows
    splits_csv = tmp_path / "splits.csv"
    with open(splits_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["exam_id", "five_fold_split"])
        writer.writerow(["e1", "2"])
        writer.writerow(["e2", ""])
    splits, found_path = echoxflow.load_splits(croissant_path.parent, croissant_path)
    assert splits == {"e1": 2}
    assert found_path == splits_csv


def test_geometry_timing_and_signal_helpers():
    """Cover None/empty/non-uniform/mismatch paths for coordinate and signal helpers."""
    assert echoxflow.sector_coordinates_2d(None, 4, 4) is None
    assert echoxflow.sector_coordinates_2d({}, 4, 4) is None
    assert echoxflow.sector_coordinates_3d(None, 4, 4, 4) is None
    assert echoxflow._polar_geometry_custom(None, "polar_geometry", is_3d=False) == []

    # Strictly increasing timestamps: empty and duplicate/non-monotonic
    empty_rel = echoxflow._strictly_increasing_rel_timestamps(np.array([], dtype=np.float64))
    assert empty_rel.shape == (0,)
    assert empty_rel.dtype == np.float32

    non_mono = np.array([10.0, 10.0, 9.5, 10.01], dtype=np.float64)
    rel = echoxflow._strictly_increasing_rel_timestamps(non_mono)
    assert rel[0] == 0.0
    assert np.all(np.diff(rel) > 0)

    assert echoxflow._relative_map_timing(None, 0.0) == {}
    assert echoxflow._relative_map_timing(np.array([]), 0.0) == {}

    # _build_signal_dict edge cases
    assert echoxflow._build_signal_dict(np.ones(4), None, 0.0) is None
    assert echoxflow._build_signal_dict(np.empty(0), np.empty(0), 0.0) is None
    assert echoxflow._build_signal_dict(np.ones(4), np.arange(3, dtype=np.float64), 0.0) is None

    # Non-uniform timestamps fall back to explicit timestamps
    non_uniform_sig = echoxflow._build_signal_dict(
        np.ones(3, dtype=np.float32), np.array([1.0, 1.01, 1.05]), t_origin=1.0
    )
    assert non_uniform_sig is not None
    assert "timestamps" in non_uniform_sig
    assert "sampling_frequency" not in non_uniform_sig

    # Single-sample signal falls back to explicit timestamps
    single_sig = echoxflow._build_signal_dict(
        np.ones(1, dtype=np.float32), np.array([2.5]), t_origin=2.0
    )
    assert single_sig is not None
    assert single_sig["timestamps"].tolist() == [0.0]
    assert np.isclose(single_sig["start_time_offset"], 0.5)


def test_sector_coordinates_3d_round_trips_echoxflow_mapping():
    """Verify sector_coordinates_3d inverts EchoXFlow's spherical _cartesian_to_index angles."""
    geom = {
        "DepthStart": 0.02,
        "DepthEnd": 0.14,
        "Width": 1.0,
        "ElevationWidth": 0.8,
        "coordinate_system": "spherical_sector_3d",
    }
    n_r, n_lat, n_el = 4, 5, 7
    coords = echoxflow.sector_coordinates_3d(geom, n_r, n_lat, n_el)
    assert coords is not None
    assert coords.shape == (n_r, n_lat, n_el, 3)

    x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    az = np.arctan2(x, np.sqrt(y * y + z * z))
    el = np.arctan2(y, z)

    expected_r = np.linspace(0.02, 0.14, n_r)[:, None, None]
    expected_az = np.linspace(-0.5, 0.5, n_lat)[None, :, None]
    expected_el = np.linspace(-0.4, 0.4, n_el)[None, None, :]
    np.testing.assert_allclose(np.broadcast_to(expected_r, r.shape), r, atol=1e-6)
    np.testing.assert_allclose(np.broadcast_to(expected_az, az.shape), az, atol=1e-6)
    np.testing.assert_allclose(np.broadcast_to(expected_el, el.shape), el, atol=1e-6)

    # Check off-axis corner values directly match x = r*sin(az), y = r*cos(az)*sin(el)
    assert np.isclose(x[-1, -1, -1], 0.14 * np.sin(0.5), atol=1e-6)
    assert np.isclose(y[-1, -1, -1], 0.14 * np.cos(0.5) * np.sin(0.4), atol=1e-6)
    assert np.isclose(z[-1, -1, -1], 0.14 * np.cos(0.5) * np.cos(0.4), atol=1e-6)


# ---------------------------------------------------------------------------
# Annotation collectors (overlays, spectral, meshes, strain)
# ---------------------------------------------------------------------------


def test_annotation_collectors_edge_cases(tmp_path):
    """Cover overlays dedup/malformed, M-mode spectral annotations, LV meshes, and strain."""
    # Overlays: top-level + sector-level, empty points, malformed shape, and duplicate
    poly = [[0.01, 0.02], [0.02, 0.04], [0.0, 0.05]]
    manifest = {
        "overlays": {
            "physical_polygons": [
                {"label": "lv", "points": poly},
                {"label": "empty", "points": []},
                {"label": "bad_shape", "points": [[1.0, 2.0, 3.0]]},
            ],
            "physical_lines": [{"label": "line1", "points": [[0.0, 0.01], [0.01, 0.05]]}],
        },
        "sectors": [
            {
                "overlays": {
                    # Duplicate of top-level polygon should be ignored
                    "physical_polygons": [{"label": "lv", "points": poly}],
                    "physical_points": [{"label": "pt", "points": [[0.0, 0.03]]}],
                }
            }
        ],
    }
    overlay_els = echoxflow._collect_overlay_elements(manifest)
    groups = {e.group_name for e in overlay_els}
    assert groups == {"overlays/polygon_0", "overlays/line_0", "overlays/points_0"}

    # Spectral & M-mode annotations: empty points skipped, time_depth converts cm -> m
    spec_manifest = {
        "tracks": [
            {
                "semantic_id": "mmode",
                "spectral_annotations": [
                    {"points": []},
                    {
                        "label": "IVSd",
                        "geometry_kind": "polyline",
                        "coordinate_system": "time_depth",
                        "points": [
                            {"time_s": 10.5, "velocity_mps": 4.0},
                            {"time_s": 11.0, "velocity_mps": 5.0},
                        ],
                    },
                ],
            }
        ]
    }
    spec_els = echoxflow._collect_spectral_annotation_elements(spec_manifest, t_origin=10.0)
    by_name = {e.name: e for e in spec_els}
    assert by_name["points"].unit == "s_m"
    np.testing.assert_allclose(by_name["points"].data, [[0.5, 0.04], [1.0, 0.05]], rtol=1e-5)
    assert by_name["target_stream"].data == "motion_mode"

    # LV meshes: own mesh with aps_mesh_sequence label + linked mesh without timestamps + dedup
    data_root = tmp_path / "data"
    own_pts = np.array([[0.01, 0.04, 0.02], [0.02, 0.05, 0.03]], dtype=np.float32)
    _, own_dir = _write_store(
        data_root,
        "ex1",
        "rec_own",
        {
            "data/3d_left_ventricle_mesh/point_values": own_pts,
            "timestamps/3d_left_ventricle_mesh": np.array([10.0, 10.1], dtype=np.float64),
        },
        manifest={"annotations": [{"kind": "aps_mesh_sequence", "label": "Own_LV"}]},
    )
    linked_pts = np.array([[0.03, 0.06, 0.01], [0.04, 0.07, 0.02]], dtype=np.float32)
    _write_store(
        data_root,
        "ex1",
        "rec_linked",
        {"data/3d_left_ventricle_mesh/point_values": linked_pts},
        manifest={"annotations": [{"kind": "aps_mesh_sequence", "label": "Linked_LV"}]},
    )
    _write_store(
        data_root,
        "ex1",
        "rec_missing_on_disk",
        {},
        manifest={},
    )
    recs_by_id = {
        "rec_own": {
            "recording_id": "rec_own",
            "zarr_path": "exams/ex1/rec_own.zarr",
            "array_paths": ["data/3d_left_ventricle_mesh/point_values"],
        },
        "rec_linked": {
            "recording_id": "rec_linked",
            "zarr_path": "exams/ex1/rec_linked.zarr",
            "array_paths": ["data/3d_left_ventricle_mesh/point_values"],
        },
        "rec_no_mesh_ap": {
            "recording_id": "rec_no_mesh_ap",
            "zarr_path": "exams/ex1/rec_no_mesh.zarr",
            "array_paths": [],
        },
        "rec_missing_on_disk": {
            "recording_id": "rec_missing_on_disk",
            "zarr_path": "exams/ex1/rec_missing_on_disk.zarr",
            "array_paths": ["data/3d_left_ventricle_mesh/point_values"],
        },
    }
    links = [
        {"panel_role_id": "4ch", "source_recording_id": "rec_linked"},
        {"panel_role_id": "3d_brightness_mode", "source_recording_id": "rec_no_mesh_ap"},
        {"panel_role_id": "3d_brightness_mode", "source_recording_id": "rec_missing_on_disk"},
        {"panel_role_id": "3d_brightness_mode", "source_recording_id": "rec_linked"},
        # Duplicate mesh link should be deduplicated by SHA-256
        {"panel_role_id": "3d_brightness_mode", "source_recording_id": "rec_linked"},
    ]
    mesh_els, n_meshes = echoxflow._collect_lv_mesh_elements(
        recs_by_id["rec_own"],
        {"annotations": [{"kind": "aps_mesh_sequence", "label": "Own_LV"}]},
        own_dir,
        t_origin=10.0,
        data_root=data_root,
        recordings_by_id=recs_by_id,
        array_sha256={},  # Forces hashlib.sha256 fallback
        links=links,
    )
    assert n_meshes == 2
    mesh_labels = {e.group_name: e.data for e in mesh_els if e.name == "label"}
    assert mesh_labels == {"lv_mesh/mesh_0": "Own_LV", "lv_mesh/mesh_1": "Linked_LV"}
    mesh0_ts = [e for e in mesh_els if e.group_name == "lv_mesh/mesh_0" and e.name == "timestamps"]
    np.testing.assert_allclose(mesh0_ts[0].data, [0.0, 0.1], rtol=1e-5)

    # Strain: self-contained RV + duplicate self-link + missing rec + missing dir + minimal LA
    _, rv_dir = _write_store(
        data_root,
        "ex1",
        "rec_rv",
        {"data/rv_contour": np.zeros((2, 5, 2), dtype=np.float32)},
        manifest={},
    )
    _write_store(
        data_root,
        "ex1",
        "rec_la",
        {"data/la_contour": np.zeros((2, 5, 2), dtype=np.float32)},
        manifest={},
    )
    _write_store(data_root, "ex1", "rec_no_contour_dir", {}, manifest={})
    strain_recs = {
        "rec_rv": {
            "recording_id": "rec_rv",
            "zarr_path": "exams/ex1/rec_rv.zarr",
            "array_paths": ["data/rv_contour"],
        },
        "rec_la": {"recording_id": "rec_la", "zarr_path": "exams/ex1/rec_la.zarr"},
        "rec_no_contour_dir": {
            "recording_id": "rec_no_contour_dir",
            "zarr_path": "exams/ex1/rec_no_contour_dir.zarr",
        },
    }
    strain_links = [
        {"panel_role_id": "3d_brightness_mode", "source_recording_id": "rec_rv"},
        {"panel_role_id": "rv", "source_recording_id": "rec_rv"},  # self-link deduped
        {"panel_role_id": "4ch", "source_recording_id": "missing_rec"},
        {"panel_role_id": "2ch", "source_recording_id": "rec_no_contour_dir"},
        {"panel_role_id": "la", "source_recording_id": "rec_la"},
    ]
    strain_els, n_strain = echoxflow._collect_strain_elements(
        strain_recs["rec_rv"],
        {},
        rv_dir,
        t_origin=0.0,
        data_root=data_root,
        recordings_by_id=strain_recs,
        links=strain_links,
    )
    assert n_strain == 2
    roles = {e.group_name: e.data for e in strain_els if e.name == "panel_role"}
    assert roles == {"strain/analysis_0": "rv", "strain/analysis_1": "la"}


# ---------------------------------------------------------------------------
# _load_sector_entries & convert_recording edge cases
# ---------------------------------------------------------------------------


def test_load_sector_entries_fallbacks(tmp_path):
    """Cover 2-D, 3-D, and empty fallback branches of _load_sector_entries."""
    _, dir_2d = _write_store(
        tmp_path,
        "ex",
        "r2d",
        {
            "data/2d_brightness_mode": np.zeros((2, 4, 4), dtype=np.uint8),
            "timestamps/2d_brightness_mode": np.array([0.0, 0.1], dtype=np.float64),
        },
    )
    s2 = echoxflow._load_sector_entries(
        {"metadata": {"bmode_geometry": _minimal_bmode_geom()}}, dir_2d
    )
    assert len(s2) == 1
    assert s2[0]["frames"]["zarr_path"] == "data/2d_brightness_mode"
    assert s2[0]["timestamps"]["zarr_path"] == "timestamps/2d_brightness_mode"

    # Without timestamps
    _, dir_2d_nots = _write_store(
        tmp_path, "ex", "r2d_nots", {"data/2d_brightness_mode": np.zeros((2, 4, 4), dtype=np.uint8)}
    )
    s2_nots = echoxflow._load_sector_entries({}, dir_2d_nots)
    assert "timestamps" not in s2_nots[0]

    # 3-D with and without timestamps
    _, dir_3d = _write_store(
        tmp_path,
        "ex",
        "r3d",
        {
            "data/3d_brightness_mode": np.zeros((2, 3, 4, 5), dtype=np.uint8),
            "timestamps/3d_brightness_mode": np.array([0.0, 0.2], dtype=np.float64),
        },
    )
    s3 = echoxflow._load_sector_entries({}, dir_3d)
    assert len(s3) == 1 and s3[0]["timestamps"]["zarr_path"] == "timestamps/3d_brightness_mode"

    _, dir_3d_nots = _write_store(
        tmp_path,
        "ex",
        "r3d_nots",
        {"data/3d_brightness_mode": np.zeros((2, 3, 4, 5), dtype=np.uint8)},
    )
    assert "timestamps" not in echoxflow._load_sector_entries({}, dir_3d_nots)[0]

    # Neither 2-D nor 3-D -> []
    _, dir_empty = _write_store(tmp_path, "ex", "rempty", {})
    assert echoxflow._load_sector_entries({}, dir_empty) == []


def test_convert_recording_raises_without_bmode(tmp_path):
    """Recording without a spatial B-mode stream raises ValueError."""
    zarr_rel, _ = _write_store(
        tmp_path,
        "ex1",
        "no_bmode",
        {},
        manifest={"sectors": [{"semantic_id": "broken", "frames": {}}]},
    )
    rec = {"exam_id": "ex1", "recording_id": "no_bmode", "zarr_path": zarr_rel}
    with pytest.raises(ValueError, match="No spatial B-mode stream"):
        echoxflow.convert_recording(
            rec=rec,
            data_root=tmp_path,
            out_path=tmp_path / "out.hdf5",
            recordings_by_id={},
            array_sha256={},
            links_by_target={},
            splits={},
        )


def test_convert_recording_dual_sector_mismatched_doppler_tdi_and_1d(tmp_path):
    """Cover 2-D squeezing, mismatched Color Doppler power track, TDI, ECG, and 1-D gate."""
    data_root = tmp_path / "raw"
    # Multi-stream recording with:
    # - two B-mode sectors (2-D single frame squeezed to (1, H, W), one with empty semantic_id)
    # - Color Doppler velocity (2 frames, no limit) + power (3 frames -> split) + colormaps
    # - Tissue Doppler with velocity_code_mapping fallback + colormap
    # - Fallback ECG at data/ecg (without manifest["ecg"])
    # - CW Doppler track with partial sampling_gate_metadata + line_cf_gate + bad 1-D tracks
    zarr_rel, _ = _write_store(
        data_root,
        "examA",
        "rec_multi",
        {
            "data/sector_1_b_mode_1": np.full((6, 5), 100.0, dtype=np.float32),
            "timestamps/sector_1_b_mode_1": np.array([10.0], dtype=np.float64),
            "data/sector_2_b_mode_2": np.zeros((2, 6, 5), dtype=np.uint8),
            "data/2d_color_doppler_velocity": np.full((2, 4, 4), 0.3, dtype=np.float32),
            "timestamps/2d_color_doppler_velocity": np.array([10.0, 10.1], dtype=np.float64),
            "data/2d_color_doppler_power": np.full((3, 4, 4), 0.7, dtype=np.float32),
            "data/2d_color_doppler_velocity_colormap": np.zeros((256, 3), dtype=np.uint8),
            "data/2d_color_doppler_power_colormap": np.ones((256, 3), dtype=np.uint8),
            "data/tissue_doppler": np.full((2, 4, 4), 255, dtype=np.uint8),
            "data/tissue_doppler_colormap": np.full((256, 3), 2, dtype=np.uint8),
            "data/ecg": np.linspace(-1.0, 1.0, 10, dtype=np.float32),
            "timestamps/ecg": np.linspace(10.0, 10.09, 10, dtype=np.float64),
            "data/1d_continuous_wave_doppler": np.ones((8, 6), dtype=np.float32),
            "timestamps/1d_continuous_wave_doppler": np.linspace(10.0, 10.07, 8, dtype=np.float64),
            "data/1d_bad_len": np.ones((4, 3), dtype=np.float32),
            "timestamps/1d_bad_len": np.linspace(10.0, 10.02, 2, dtype=np.float64),
            "data/line_cf_gate": np.arange(5, dtype=np.float32),
            "timestamps/line_cf_gate": np.linspace(10.0, 10.04, 5, dtype=np.float64),
        },
        manifest={
            "sectors": [
                {
                    "semantic_id": "sector_1_b_mode_1",
                    "frames": {"zarr_path": "data/sector_1_b_mode_1"},
                    "timestamps": {"zarr_path": "timestamps/sector_1_b_mode_1"},
                    "geometry": _minimal_bmode_geom(),
                },
                {
                    # Empty semantic_id + no geometry -> track label bmode_1
                    "semantic_id": "",
                    "frames": {"zarr_path": "data/sector_2_b_mode_2"},
                },
                {
                    "semantic_id": "color_doppler_velocity",
                    "frames": {"zarr_path": "data/2d_color_doppler_velocity"},
                    "timestamps": {"zarr_path": "timestamps/2d_color_doppler_velocity"},
                },
                {
                    "semantic_id": "color_doppler_power",
                    "frames": {"zarr_path": "data/2d_color_doppler_power"},
                },
                {
                    "semantic_id": "tissue_doppler",
                    "frames": {"zarr_path": "data/tissue_doppler"},
                    "velocity_code_mapping": {"velocity_scale_mps": 0.16},
                },
            ],
            "tracks": [
                {
                    "semantic_id": "continuous_wave",
                    "data": {"zarr_path": "data/1d_continuous_wave_doppler"},
                    "timestamps": {"zarr_path": "timestamps/1d_continuous_wave_doppler"},
                    "nyquist_mps": 4.0,
                },
                {
                    "semantic_id": "missing_files",
                    "data": {"zarr_path": "data/does_not_exist"},
                    "timestamps": {"zarr_path": "timestamps/does_not_exist"},
                },
                {
                    "semantic_id": "bad_len_track",
                    "data": {"zarr_path": "data/1d_bad_len"},
                    "timestamps": {"zarr_path": "timestamps/1d_bad_len"},
                },
                {"semantic_id": "no_paths", "data": "invalid", "timestamps": None},
            ],
            "sampling_gate_metadata": {"gate_center_depth_m": 0.08},
        },
    )

    rec = {
        "exam_id": "examA",
        "recording_id": "rec_multi",
        "zarr_path": zarr_rel,
        "modes": ["2d", "doppler"],
        "content_types": ["2d_brightness_mode", "2d_color_doppler_velocity"],
        "frame_counts_by_content_type": {"2d_brightness_mode": 1},
        "median_delta_time_by_content_type": {"2d_brightness_mode": 0.05},
    }
    out_path = tmp_path / "out" / "examA" / "rec_multi.hdf5"
    row = echoxflow.convert_recording(
        rec=rec,
        data_root=data_root,
        out_path=out_path,
        recordings_by_id={rec["recording_id"]: rec},
        array_sha256={},
        links_by_target={},
        splits={},  # examA absent -> no five_fold_split custom element
    )
    assert (
        row["track_labels"]
        == "sector_1_b_mode_1;bmode_1;color_doppler_power;color_doppler;tissue_doppler"
    )
    assert row["has_ecg"] is True
    assert row["has_1d"] is True

    with File(out_path, "r") as f:
        assert f.tracks[0].data.image_polar.values.shape == (1, 6, 5)
        assert f.tracks[0].data.image_polar.values.dtype == np.uint8
        assert "color_doppler_power" in f["tracks/track_2/data"]
        assert "color_doppler" in f["tracks/track_3/data"]
        assert "velocity_colormap" in f["custom/color_doppler"]
        assert "power_colormap" in f["custom/color_doppler"]
        assert "velocity_limit_mps" not in f["custom/color_doppler"]
        assert "colormap" in f["custom/tissue_doppler"]
        np.testing.assert_allclose(f.tracks[4].data.tissue_doppler.values[:], -0.16, rtol=1e-5)
        assert "ecg" in f["metadata"]
        assert "continuous_wave_doppler" in f["metadata"]
        assert "line_cf_gate" in f["metadata"]
        assert "five_fold_split" not in f["custom"]


def test_convert_recording_tdi_variants_power_only_and_3d_cast(tmp_path):
    """Cover TDI velocity_limit_mps, scale=None, power-only color Doppler, and 3-D uint8 cast."""
    data_root = tmp_path / "raw"

    # Case 1: 3-D float32 + power-only Color Doppler + TDI velocity_limit_mps + mismatched ECG
    zarr_1, _ = _write_store(
        data_root,
        "examB",
        "rec_v1",
        {
            "data/3d_brightness_mode": np.full((2, 2, 3, 4), 12.0, dtype=np.float32),
            "data/2d_color_doppler_power": np.ones((2, 4, 4), dtype=np.float32),
            "data/tissue_doppler": np.zeros((2, 4, 4), dtype=np.uint8),
            "data/ecg": np.ones(4, dtype=np.float32),
            "timestamps/ecg": np.ones(2, dtype=np.float64),
        },
        manifest={
            "sectors": [
                {"semantic_id": "3d", "frames": {"zarr_path": "data/3d_brightness_mode"}},
                {"semantic_id": "pwr", "frames": {"zarr_path": "data/2d_color_doppler_power"}},
                {
                    "semantic_id": "tdi",
                    "frames": {"zarr_path": "data/tissue_doppler"},
                    "velocity_limit_mps": 0.2,
                },
            ]
        },
    )
    out_1 = tmp_path / "out" / "rec_v1.hdf5"
    echoxflow.convert_recording(
        rec={"exam_id": "examB", "recording_id": "rec_v1", "zarr_path": zarr_1},
        data_root=data_root,
        out_path=out_1,
        recordings_by_id={},
        array_sha256={},
        links_by_target={},
        splits={},
    )
    with File(out_1, "r") as f:
        assert f.tracks[0].data.image_polar.values.dtype == np.uint8
        assert f.tracks[0].data.image_polar.values.shape == (2, 4, 3, 2)
        assert "color_doppler_power" in f["tracks/track_1/data"]
        np.testing.assert_allclose(f.tracks[2].data.tissue_doppler.values[:], 0.2, rtol=1e-5)
        assert "ecg" not in f["metadata"]

    # Case 2: TDI without scale -> raw uint8 codes under tissue_doppler_code with unit '-'
    # Plus corrupt optional ECG directory (missing .zarray) should log warning & retain B-mode
    zarr_2, store_2 = _write_store(
        data_root,
        "examB",
        "rec_v2",
        {
            "data/2d_brightness_mode": np.ones((2, 4, 4), dtype=np.uint8),
            "data/tissue_doppler": np.full((2, 4, 4), 17, dtype=np.uint8),
        },
        manifest={
            "sectors": [
                {"semantic_id": "b", "frames": {"zarr_path": "data/2d_brightness_mode"}},
                {"semantic_id": "tdi", "frames": {"zarr_path": "data/tissue_doppler"}},
            ]
        },
    )
    (store_2 / "data" / "ecg").mkdir(parents=True)
    (store_2 / "timestamps" / "ecg").mkdir(parents=True)

    out_2 = tmp_path / "out" / "rec_v2.hdf5"
    echoxflow.convert_recording(
        rec={"exam_id": "examB", "recording_id": "rec_v2", "zarr_path": zarr_2},
        data_root=data_root,
        out_path=out_2,
        recordings_by_id={},
        array_sha256={},
        links_by_target={},
        splits={},
    )
    with File(out_2, "r") as f:
        f.validate()
        assert "tissue_doppler" not in f["tracks/track_1/data"]
        tdi_code = f.tracks[1].data.tissue_doppler_code
        assert tdi_code.values.dtype == np.uint8
        assert tdi_code.unit[()] == "-"
        np.testing.assert_array_equal(tdi_code.values[:], 17)
        assert "tissue_doppler" not in f["custom"]
        assert "ecg" not in f["metadata"]


# ---------------------------------------------------------------------------
# Catalog rows, scoping, dataset card, filtering, resume, upload & workers
# ---------------------------------------------------------------------------


def test_scope_catalog_row_and_dataset_card(tmp_path):
    """Cover _scope_task_context, _catalog_row_from_hdf5, _safe_output_path, and dataset card."""
    recs_by_id = {
        "r_dual": {
            "exam_id": "ex1",
            "recording_id": "r_dual",
            "modes": ["2d"],
            "content_types": ["2d_brightness_mode"],
            "frame_counts_by_content_type": {"2d_brightness_mode": 4},
            "median_delta_time_by_content_type": {"2d_brightness_mode": 0.02},
        },
        "r_mesh": {
            "exam_id": "ex1",
            "recording_id": "r_mesh",
            "array_paths": ["data/3d_left_ventricle_mesh/point_values"],
        },
    }
    links = {
        "r_dual": [
            {"source_recording_id": "r_dual", "panel_role_id": "rv"},
            {"source_recording_id": "not_in_catalog", "panel_role_id": "4ch"},
            {"source_recording_id": "r_mesh", "panel_role_id": "3d_brightness_mode"},
        ]
    }
    scoped_recs, scoped_sha, scoped_links, scoped_splits = echoxflow._scope_task_context(
        recs_by_id["r_dual"],
        recs_by_id,
        {("r_dual", echoxflow._MESH_POINT_PATH): "sha1"},
        links,
        {},
    )
    assert set(scoped_recs.keys()) == {"r_dual", "r_mesh"}
    assert set(scoped_sha.keys()) == {("r_dual", echoxflow._MESH_POINT_PATH)}
    assert "r_dual" in scoped_links
    assert scoped_splits == {}

    # Build a synthetic HDF5 with 2 meshes, 2 strain groups, 3D image_polar, ECG, 1D, and split=1
    h5_path = tmp_path / "r_dual.hdf5"
    with h5py.File(h5_path, "w") as h5:
        t0 = h5.create_group("tracks/track_0")
        t0["label"] = "bmode"
        t0.create_group("data/image_polar")["values"] = np.zeros((2, 2, 2, 2), dtype=np.uint8)
        t1 = h5.create_group("tracks/track_1")
        t1["label"] = b"color_doppler_power"
        t1.create_group("data/color_doppler_power")["values"] = np.zeros(
            (2, 2, 2), dtype=np.float32
        )
        h5.create_group("tracks/track_2/data/tissue_doppler_code")["values"] = np.zeros(
            (2, 2, 2), dtype=np.uint8
        )
        meta = h5.create_group("metadata")
        meta.create_group("ecg")
        meta.create_group("line_cf_gate")
        cust = h5.create_group("custom")
        cust.create_group("lv_mesh/mesh_0")
        cust.create_group("lv_mesh/mesh_1")
        cust.create_group("strain/analysis_0")
        cust.create_group("strain/analysis_1")
        cust["five_fold_split"] = 1

    row = echoxflow._catalog_row_from_hdf5(recs_by_id["r_dual"], h5_path, {"ex1": 0})
    assert row["track_labels"] == "bmode;color_doppler_power;bmode"
    assert row["is_3d"] is True
    assert row["has_ecg"] is True
    assert row["has_1d"] is True
    assert row["has_doppler_map"] is True
    assert row["n_lv_meshes"] == 2
    assert row["n_strain_analyses"] == 2
    assert row["five_fold_split"] == 1

    # Path traversal checks
    data_dir = tmp_path / "data"
    assert echoxflow._safe_output_path(data_dir, "ex1", "rec1") == data_dir / "ex1" / "rec1.hdf5"
    for bad_exam, bad_rec in (
        ("", "rec1"),
        ("ex1", ".."),
        (".", "rec1"),
        ("../ex1", "rec1"),
        ("ex1", "sub/rec1"),
        ("ex1", "sub\\rec1"),
    ):
        with pytest.raises(ValueError, match="Unsafe"):
            echoxflow._safe_output_path(data_dir, bad_exam, bad_rec)

    card = echoxflow.make_dataset_card(
        "zeahub/echoxflow",
        min_frames=10,
        min_fps=30.0,
        num_recordings=5,
        num_exams=2,
        size_gb=0.1,
        modalities={"3d_brightness_mode"},
        exams={"ex1"},
        limit=1,
    )
    assert "frame rate > 30 Hz" in card
    assert ">= 10 frames" in card
    assert "limit 1" in card
    assert "All self-contained recordings" not in card


def test_convert_echoxflow_resume_filters_empty_and_upload(tmp_path, monkeypatch):
    """Cover resume skip, existing splits.csv, --exams/--min-fps, empty selection, and --upload."""
    data_root = tmp_path / "src"
    data_root.mkdir()
    (data_root / "LICENSE").write_text("CC BY-NC-SA 4.0")
    with open(data_root / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exam_id", "five_fold_split"])
        w.writerow(["ex1", "0"])
        w.writerow(["ex2", "1"])

    z1, _ = _write_store(
        data_root,
        "ex1",
        "rec1",
        {
            "data/2d_brightness_mode": np.zeros((4, 4, 4), dtype=np.uint8),
            "timestamps/2d_brightness_mode": np.linspace(0.0, 0.06, 4, dtype=np.float64),
        },
        manifest={
            "sectors": [
                {
                    "semantic_id": "bmode",
                    "frames": {"zarr_path": "data/2d_brightness_mode"},
                    "timestamps": {"zarr_path": "timestamps/2d_brightness_mode"},
                    "geometry": _minimal_bmode_geom(),
                }
            ]
        },
    )
    z2, _ = _write_store(
        data_root,
        "ex2",
        "rec2",
        {
            "data/3d_brightness_mode": np.zeros((2, 2, 3, 4), dtype=np.uint8),
        },
        manifest={
            "sectors": [
                {
                    "semantic_id": "3d",
                    "frames": {"zarr_path": "data/3d_brightness_mode"},
                    "geometry": _minimal_3d_geom(),
                }
            ]
        },
    )
    croissant = data_root / "croissant.json"
    croissant.write_text(
        json.dumps(
            {
                "recordSet": [
                    {
                        "name": "recordings",
                        "data": [
                            {
                                "recordings/exam_id": "ex1",
                                "recordings/recording_id": "rec1",
                                "recordings/zarr_path": z1,
                                "recordings/modes": ["2d"],
                                "recordings/content_types": ["2d_brightness_mode"],
                                "recordings/array_paths": ["data/2d_brightness_mode"],
                                "recordings/frame_counts_by_content_type": {
                                    "2d_brightness_mode": 4
                                },
                                "recordings/median_delta_time_by_content_type": {
                                    "2d_brightness_mode": 0.02
                                },
                            },
                            {
                                "recordings/exam_id": "ex2",
                                "recordings/recording_id": "rec2",
                                "recordings/zarr_path": z2,
                                "recordings/modes": ["3d"],
                                "recordings/content_types": ["3d_brightness_mode"],
                                "recordings/array_paths": ["data/3d_brightness_mode"],
                                "recordings/frame_counts_by_content_type": {
                                    "3d_brightness_mode": 2
                                },
                                "recordings/median_delta_time_by_content_type": {
                                    "3d_brightness_mode": 0.5
                                },
                            },
                        ],
                    },
                    {"name": "arrays", "data": []},
                    {"name": "recording_links", "data": []},
                ]
            }
        )
    )

    dst = tmp_path / "dst"
    uploaded = []
    monkeypatch.setattr(
        echoxflow, "upload_echoxflow", lambda folder, revision, repo_id: uploaded.append(revision)
    )

    # First run: filter by --exams ex1 --min-fps 10.0 and upload=True with LICENSE present
    echoxflow.convert_echoxflow(
        SimpleNamespace(
            src=str(data_root),
            dst=str(dst),
            croissant=None,
            min_frames=0,
            min_fps=10.0,
            modalities=None,
            exams=["ex1"],
            limit=None,
            workers=1,
            no_hyperthreading=True,
            overwrite=False,
            upload=True,
            revision="v2",
            hf_repo_id="zeahub/echoxflow",
        )
    )
    assert uploaded == ["v2"]
    assert (dst / "data" / "ex1" / "rec1.hdf5").exists()
    assert not (dst / "data" / "ex2" / "rec2.hdf5").exists()

    # Second run into existing dst with overwrite=False skips rec1 and keeps splits.csv
    echoxflow.convert_echoxflow(
        SimpleNamespace(
            src=str(data_root),
            dst=str(dst),
            croissant=None,
            min_frames=0,
            min_fps=10.0,
            modalities=None,
            exams=["ex1"],
            limit=None,
            workers=1,
            no_hyperthreading=True,
            overwrite=False,
            upload=False,
            revision=None,
            hf_repo_id="zeahub/echoxflow",
        )
    )
    assert (dst / "recordings.csv").exists()

    # Empty selection with upload=False and upload=True exits cleanly without uploading
    empty_dst = tmp_path / "empty_dst"
    for do_upload in (False, True):
        echoxflow.convert_echoxflow(
            SimpleNamespace(
                src=str(data_root),
                dst=str(empty_dst),
                croissant=None,
                min_frames=0,
                min_fps=1000.0,  # filters everything out
                modalities=None,
                exams=None,
                limit=None,
                workers=1,
                no_hyperthreading=True,
                overwrite=False,
                upload=do_upload,
                revision="v2" if do_upload else None,
                hf_repo_id="zeahub/echoxflow",
            )
        )
    assert uploaded == ["v2"]

    # Incompatible existing HDF5 (e.g. legacy 'data/image' without 'image_polar') blocks resume
    legacy_dst = tmp_path / "legacy_dst"
    legacy_h5 = legacy_dst / "data" / "ex1" / "rec1.hdf5"
    legacy_h5.parent.mkdir(parents=True)
    (legacy_dst / "README.md").write_text("---\nzea_repo_id: zeahub/echoxflow\n---\n")
    with h5py.File(legacy_h5, "w") as h5:
        h5.create_group("tracks/track_0/data/image")
    with pytest.raises(RuntimeError, match="does not match the current image_polar layout"):
        echoxflow.convert_echoxflow(
            SimpleNamespace(
                src=str(data_root),
                dst=str(legacy_dst),
                croissant=None,
                min_frames=0,
                min_fps=0.0,
                modalities=None,
                exams=["ex1"],
                limit=None,
                workers=1,
                no_hyperthreading=True,
                overwrite=False,
                upload=False,
                revision=None,
                hf_repo_id="zeahub/echoxflow",
            )
        )

    # Mismatched splits.csv in dst raises when overwrite=False, and updates on full overwrite
    with open(data_root / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exam_id", "five_fold_split"])
        w.writerow(["ex1", "3"])
        w.writerow(["ex2", "4"])
    with pytest.raises(RuntimeError, match="splits.csv differs"):
        echoxflow.convert_echoxflow(
            SimpleNamespace(
                src=str(data_root),
                dst=str(dst),
                croissant=None,
                min_frames=0,
                min_fps=0.0,
                modalities=None,
                exams=None,
                limit=None,
                workers=1,
                no_hyperthreading=True,
                overwrite=False,
                upload=False,
                revision=None,
                hf_repo_id="zeahub/echoxflow",
            )
        )
    echoxflow.convert_echoxflow(
        SimpleNamespace(
            src=str(data_root),
            dst=str(dst),
            croissant=None,
            min_frames=0,
            min_fps=0.0,
            modalities=None,
            exams=None,
            limit=None,
            workers=1,
            no_hyperthreading=True,
            overwrite=True,
            upload=False,
            revision=None,
            hf_repo_id="zeahub/echoxflow",
        )
    )
    assert echoxflow._parse_splits_csv(dst / "splits.csv") == {"ex1": 3, "ex2": 4}
    with h5py.File(dst / "data" / "ex1" / "rec1.hdf5", "r") as h5:
        assert int(h5["custom/five_fold_split"][()]) == 3


def test_run_conversion_tasks_rejects_nonpositive_workers():
    """run_conversion_tasks raises ValueError when max_workers < 1."""
    with pytest.raises(ValueError, match="max_workers must be at least 1"):
        run_conversion_tasks(lambda t: t, [("x",)], no_hyperthreading=False, max_workers=0)
