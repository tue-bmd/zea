"""Lightweight tests for the ``python -m zea.data.convert`` CLI (zea.data.convert.__main__)."""

import contextlib
import io
from pathlib import Path
from unittest.mock import patch

import pytest
import tyro

from zea.data.convert.__main__ import (
    Dataset,
    _Camus,
    _Cetus,
    _Mitea,
    _Mvseg2023,
    _Echonet,
    _Echo3D,
    _EchonetLVH,
    _EchoXFlow,
    _Picmus,
    _Stacom2011,
    _Verasonics,
)
from zea.data.convert.echonet import ECHONET_SPLIT_PATH


def parse_args(argv):
    return tyro.cli(Dataset, args=argv)  # ty: ignore[no-matching-overload]


# ── parser structure ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("subcommand", "cls"),
    [
        ("echonet", _Echonet),
        ("echonetlvh", _EchonetLVH),
        ("camus", _Camus),
        ("cetus", _Cetus),
        ("mitea", _Mitea),
        ("mvseg2023", _Mvseg2023),
        ("echo3d", _Echo3D),
        ("stacom2011", _Stacom2011),
        ("picmus", _Picmus),
        ("verasonics", _Verasonics),
        ("echoxflow", _EchoXFlow),
    ],
)
def test_all_subcommands_exist(subcommand, cls):
    """Every dataset must be registered as a subcommand and parse to its dataclass."""
    args = parse_args([subcommand, "src", "dst"])
    assert isinstance(args, cls)


def test_no_subcommand_exits_nonzero():
    with pytest.raises(SystemExit) as exc_info:
        parse_args([])
    assert exc_info.value.code != 0


def test_unknown_subcommand_exits_nonzero():
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["not-a-dataset", "src", "dst"])
    assert exc_info.value.code != 0


def test_top_level_help_exits_zero():
    buf = io.StringIO()
    with pytest.raises(SystemExit) as exc_info, contextlib.redirect_stdout(buf):
        parse_args(["--help"])
    assert exc_info.value.code == 0
    assert "echonet" in buf.getvalue()


# ── positional src/dst (shared across all datasets) ────────────────────────────


def test_positional_src_dst_required():
    with pytest.raises(SystemExit):
        parse_args(["camus"])


def test_cetus_polar_volumes_on_by_default():
    """CETUS stores the polar volumes unless --no-polar is given."""
    args = parse_args(["cetus", "src", "dst"])
    assert args.no_polar is False
    assert args.polar_shape == (256, 128, 128)
    assert parse_args(["cetus", "src", "dst", "--no-polar"]).no_polar is True


def test_positional_src_dst_parsed_as_path():
    args = parse_args(["camus", "raw/", "output/"])
    assert args.src == Path("raw/")
    assert args.dst == Path("output/")


# ── echonet ──────────────────────────────────────────────────────────────────


def test_echonet_defaults():
    args = parse_args(["echonet", "src", "dst"])
    assert args.split_path == ECHONET_SPLIT_PATH
    assert args.new_split is False
    assert args.no_hyperthreading is False


def test_echonet_flags():
    args = parse_args(
        ["echonet", "src", "dst", "--split-path", "split.yaml", "--no-hyperthreading"]
    )
    assert args.split_path == "split.yaml"
    assert args.no_hyperthreading is True


# ── camus ────────────────────────────────────────────────────────────────────


def test_camus_defaults():
    args = parse_args(["camus", "src", "dst"])
    assert args.download is False
    assert args.no_hyperthreading is False
    assert args.upload is False
    assert args.revision is None
    assert args.reduced_dataset is False


def test_camus_flags():
    args = parse_args(
        ["camus", "src", "dst", "--download", "--upload", "--revision", "v1", "--reduced-dataset"]
    )
    assert args.download is True
    assert args.upload is True
    assert args.revision == "v1"
    assert args.reduced_dataset is True


# ── verasonics ───────────────────────────────────────────────────────────────


def test_verasonics_defaults():
    args = parse_args(["verasonics", "src", "dst"])
    assert args.frames is None
    assert args.allow_accumulate is False
    assert args.buffers is None
    assert args.upload is False
    assert args.revision is None
    assert args.hf_repo_id == ""


def test_verasonics_flags():
    args = parse_args(
        [
            "verasonics",
            "src",
            "dst",
            "--frames",
            "0-3",
            "7",
            "--allow-accumulate",
            "--buffers",
            "0",
            "1",
            "--upload",
            "--revision",
            "v1",
            "--hf-repo-id",
            "zeahub/test",
        ]
    )
    assert args.frames == ["0-3", "7"]
    assert args.allow_accumulate is True
    assert args.buffers == [0, 1]
    assert args.hf_repo_id == "zeahub/test"


# ── echoxflow ────────────────────────────────────────────────────────────────


def test_echoxflow_defaults():
    args = parse_args(["echoxflow", "src", "dst"])
    assert args.croissant is None
    assert args.min_frames == 0
    assert args.min_fps == 0.0
    assert args.modalities is None
    assert args.exams is None
    assert args.limit is None
    assert args.workers is None
    assert args.no_hyperthreading is False
    assert args.overwrite is False
    assert args.hf_repo_id == ""


def test_echoxflow_flags():
    args = parse_args(
        [
            "echoxflow",
            "src",
            "dst",
            "--min-frames",
            "5",
            "--min-fps",
            "15",
            "--modalities",
            "2d_brightness_mode",
            "3d_brightness_mode",
            "--exams",
            "exam_001",
            "--limit",
            "2",
            "--workers",
            "8",
            "--no-hyperthreading",
            "--overwrite",
        ]
    )
    assert args.min_frames == 5
    assert args.min_fps == 15
    assert args.modalities == ["2d_brightness_mode", "3d_brightness_mode"]
    assert args.exams == ["exam_001"]
    assert args.limit == 2
    assert args.workers == 8
    assert args.no_hyperthreading is True
    assert args.overwrite is True


# ── mvseg2023 ────────────────────────────────────────────────────────────────


def test_mvseg2023_defaults():
    args = parse_args(["mvseg2023", "src", "dst"])
    assert args.download is False
    assert args.splits is None
    assert args.no_hyperthreading is False
    assert args.polar_shape == (208, 128, 128)
    assert args.no_polar is False
    assert args.tte_orientation is False


def test_mvseg2023_flags():
    args = parse_args(
        [
            "mvseg2023",
            "src",
            "dst",
            "--download",
            "--splits",
            "train",
            "val",
            "--no-hyperthreading",
            "--polar-shape",
            "64",
            "32",
            "32",
            "--no-polar",
            "--tte-orientation",
        ]
    )
    assert args.download is True
    assert args.splits == ["train", "val"]
    assert args.no_hyperthreading is True
    assert args.polar_shape == (64, 32, 32)
    assert args.no_polar is True
    assert args.tte_orientation is True


# ── dispatch (.run() forwards the parsed args to the right converter) ──────────


@pytest.mark.parametrize(
    ("subcommand", "converter_path", "cls"),
    [
        ("echonet", "zea.data.convert.echonet.convert_echonet", _Echonet),
        ("camus", "zea.data.convert.camus.convert_camus", _Camus),
        ("cetus", "zea.data.convert.cetus.convert_cetus", _Cetus),
        ("mitea", "zea.data.convert.mitea.convert_mitea", _Mitea),
        ("mvseg2023", "zea.data.convert.mvseg2023.convert_mvseg2023", _Mvseg2023),
        ("echo3d", "zea.data.convert.echo3d.convert_echo3d", _Echo3D),
        ("stacom2011", "zea.data.convert.stacom2011.convert_stacom2011", _Stacom2011),
        ("picmus", "zea.data.convert.picmus.convert_picmus", _Picmus),
        ("verasonics", "zea.data.convert.verasonics.convert_verasonics", _Verasonics),
        ("echoxflow", "zea.data.convert.echoxflow.convert_echoxflow", _EchoXFlow),
    ],
)
def test_run_dispatches_to_converter(subcommand, converter_path, cls):
    """Each dataclass's run() imports and calls its converter with itself."""
    args = parse_args([subcommand, "src", "dst"])
    with patch(converter_path) as mock_convert:
        args.run()
    assert mock_convert.call_count == 1
    (called_args,), _ = mock_convert.call_args
    assert called_args is args
    assert isinstance(called_args, cls)


def test_echonetlvh_run_forwards_positional_args():
    """EchonetLVH's run() forwards individual fields (not the dataclass) to its converter."""
    args = parse_args(["echonetlvh", "src", "dst", "--max-workers", "2"])
    with patch("zea.data.convert.echonetlvh.convert_echonetlvh") as mock_convert:
        args.run()
    assert mock_convert.call_count == 1
    call_args, _ = mock_convert.call_args
    assert call_args[0] == args.src
    assert call_args[1] == args.dst
    assert call_args[-1] == 2  # max_workers


def test_main_dispatches_to_run(monkeypatch):
    """zea.data.convert.__main__.main() parses argv and calls .run() on the result."""
    monkeypatch.setattr("sys.argv", ["zea-convert", "camus", "src", "dst", "--download"])

    with patch("zea.data.convert.camus.convert_camus") as mock_convert:
        from zea.data.convert.__main__ import main

        main()

    assert mock_convert.call_count == 1
    (called_args,), _ = mock_convert.call_args
    assert isinstance(called_args, _Camus)
    assert called_args.download is True


def test_echoxflow_run_sets_numpy_backend_and_hides_gpu(monkeypatch):
    """_EchoXFlow.run() enforces CUDA_VISIBLE_DEVICES='' and KERAS_BACKEND='numpy'."""
    import os
    import sys

    monkeypatch.delitem(sys.modules, "keras", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name: object() if name == "jax" else None
    )

    args = parse_args(["echoxflow", "src", "dst"])
    with patch("zea.data.convert.echoxflow.convert_echoxflow") as mock_convert:
        args.run()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["KERAS_BACKEND"] == "numpy"
    assert mock_convert.call_count == 1


def test_main_init_device_if_needed_calls_init_device_for_other_datasets(monkeypatch):
    """main(init_device_if_needed=True) initializes a device for non-EchoXFlow datasets."""
    from zea.cli_args import DEFAULT_DEVICE

    monkeypatch.setattr("sys.argv", ["zea-convert", "camus", "src", "dst"])

    with (
        patch("zea.internal.device.init_device") as mock_init_device,
        patch("zea.data.convert.camus.convert_camus") as mock_convert,
    ):
        from zea.data.convert.__main__ import main

        main(init_device_if_needed=True)

    mock_init_device.assert_called_once_with(DEFAULT_DEVICE, allow_preallocate=False)
    assert mock_convert.call_count == 1


def _preserve_device_env(monkeypatch):
    """Ensure monkeypatch restores CUDA_VISIBLE_DEVICES and KERAS_BACKEND after the test."""
    import os

    for var in ("CUDA_VISIBLE_DEVICES", "KERAS_BACKEND"):
        if var in os.environ:
            monkeypatch.setenv(var, os.environ[var])
        else:
            monkeypatch.delenv(var, raising=False)


def test_main_init_device_if_needed_skips_init_device_for_echoxflow(monkeypatch):
    """main(init_device_if_needed=True) skips init_device for EchoXFlow."""
    _preserve_device_env(monkeypatch)
    monkeypatch.setattr("sys.argv", ["zea-convert", "echoxflow", "src", "dst"])

    with (
        patch("zea.internal.device.init_device") as mock_init_device,
        patch("zea.data.convert.echoxflow.convert_echoxflow") as mock_convert,
    ):
        from zea.data.convert.__main__ import main

        main(init_device_if_needed=True)

    mock_init_device.assert_not_called()
    assert mock_convert.call_count == 1


def test_echoxflow_run_skips_backend_override_when_keras_loaded_or_no_jax(monkeypatch):
    """_EchoXFlow.run() leaves KERAS_BACKEND untouched when keras is imported or jax missing."""
    import os
    import sys

    _preserve_device_env(monkeypatch)

    # Case 1: jax spec not found -> KERAS_BACKEND left untouched
    monkeypatch.delitem(sys.modules, "keras", raising=False)
    monkeypatch.setenv("KERAS_BACKEND", "torch")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    args = parse_args(["echoxflow", "src", "dst"])
    with patch("zea.data.convert.echoxflow.convert_echoxflow"):
        args.run()
    assert os.environ["KERAS_BACKEND"] == "torch"

    # Case 2: keras already in sys.modules -> env left untouched
    monkeypatch.setitem(sys.modules, "keras", object())
    monkeypatch.setenv("KERAS_BACKEND", "tensorflow")
    with patch("zea.data.convert.echoxflow.convert_echoxflow"):
        args.run()
    assert os.environ["KERAS_BACKEND"] == "tensorflow"
