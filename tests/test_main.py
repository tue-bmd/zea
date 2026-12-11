"""Lightweight tests for the ``zea`` CLI entry point (zea.__main__)."""

import contextlib
import io
import typing
from unittest.mock import patch

import pytest
import tyro
from tyro.conf._confstruct import _SubcommandConfig

from zea.__main__ import CLI
from zea.cli_args import AppArgs, DataPathsArgs, ProcessArgs


def parse_args(argv):
    return tyro.cli(CLI, args=argv)  # ty: ignore[no-matching-overload]


# ── parser structure ──────────────────────────────────────────────────────────


def test_subcommands_exist():
    """Both 'process' and 'app' subcommands must be registered."""
    assert isinstance(
        parse_args(["process", "-d", "data/", "-c", "cfg.yaml"]).subcommand, ProcessArgs
    )
    assert isinstance(parse_args(["app"]).subcommand, AppArgs)


def _subcommand_paths(cls, prefix=()):
    """Yield the name path of every (nested) subcommand below the dataclass ``cls``."""
    hints = typing.get_type_hints(cls, include_extras=True)
    if "subcommand" not in hints:
        return
    union = hints["subcommand"]
    while typing.get_origin(union) is typing.Annotated:
        union = typing.get_args(union)[0]
    for option in typing.get_args(union):
        sub_cls, *metadata = typing.get_args(option)
        names = [m.name for m in metadata if isinstance(m, _SubcommandConfig)]
        if not names:  # e.g. a suppressed ``None`` option
            continue
        path = (*prefix, names[0])
        yield path
        yield from _subcommand_paths(sub_cls, path)


@pytest.mark.parametrize("path", list(_subcommand_paths(CLI)), ids=" ".join)
def test_every_subcommand_help_exits_zero(path):
    """``zea <subcommand ...> --help`` renders for every subcommand.

    tyro builds the whole parser for a subcommand only when it is reached, so a broken
    subcommand (e.g. an option clashing with the cascading top-level ``--device``)
    fails here even though the other subcommands work.
    """
    buf = io.StringIO()
    with pytest.raises(SystemExit) as exc_info, contextlib.redirect_stdout(buf):
        parse_args([*path, "--help"])
    assert exc_info.value.code == 0
    assert "usage" in buf.getvalue().lower()


def test_no_subcommand_exits_nonzero():
    """Invoking zea with no subcommand should exit with a non-zero status."""
    with pytest.raises(SystemExit) as exc_info:
        parse_args([])
    assert exc_info.value.code != 0


# ── process subcommand ────────────────────────────────────────────────────────


def test_process_help_exits_zero():
    """zea process --help should print usage and exit 0."""
    buf = io.StringIO()
    with pytest.raises(SystemExit) as exc_info, contextlib.redirect_stdout(buf):
        parse_args(["process", "--help"])
    assert exc_info.value.code == 0
    assert "dataset" in buf.getvalue()


def test_process_parses_required_flags():
    cli_args = parse_args(["process", "--dataset", "hf://zeahub/data", "--config", "cfg.yaml"])
    args = cli_args.subcommand
    assert isinstance(args, ProcessArgs)
    assert args.dataset == "hf://zeahub/data"
    assert args.config == "cfg.yaml"
    assert str(args.save_dir) == "output"  # default


def test_process_short_flags():
    cli_args = parse_args(
        [
            "process",
            "-d",
            "hf://zeahub/data",
            "-c",
            "cfg.yaml",
        ]
    )
    args = cli_args.subcommand
    assert args.dataset == "hf://zeahub/data"
    assert args.config == "cfg.yaml"


def test_process_optional_args():
    cli_args = parse_args(
        [
            "process",
            "--dataset",
            "hf://zeahub/data",
            "--config",
            "config.yaml",
            "--save-dir",
            "/tmp/out",
            "--revision",
            "v0.1.0",
            "--config-revision",
            "v0.2.0",
            "--save-as",
            "mp4",
        ]
    )
    args = cli_args.subcommand
    assert args.config == "config.yaml"
    assert str(args.save_dir) == "/tmp/out"
    assert args.revision == "v0.1.0"
    assert args.config_revision == "v0.2.0"
    assert args.save_as == "mp4"


def test_process_defaults():
    cli_args = parse_args(["process", "--dataset", "data/", "--config", "cfg.yaml"])
    args = cli_args.subcommand
    assert args.key == "data/raw_data"
    assert args.n_frames is None
    assert args.save_as is None  # resolved from the frame count at save time
    assert args.overwrite is False
    assert args.keep_dynamic_range is False
    assert args.revision is None
    assert args.config_revision is None
    assert str(args.save_dir) == "output"


def test_process_boolean_flags():
    cli_args = parse_args(
        ["process", "-d", "data/", "-c", "cfg.yaml", "--overwrite", "--keep-dynamic-range"]
    )
    args = cli_args.subcommand
    assert args.overwrite is True
    assert args.keep_dynamic_range is True


def test_process_custom_op_imports():
    """--imports takes several modules and --trust-remote-code gates remote ones."""
    args = parse_args(
        [
            "process",
            "-d",
            "data/",
            "-c",
            "cfg.yaml",
            "--imports",
            "my_project.my_ops",
            "./local_ops.py",
            "hf://org/repo/remote_ops.py",
            "--trust-remote-code",
        ]
    ).subcommand
    assert args.imports == ["my_project.my_ops", "./local_ops.py", "hf://org/repo/remote_ops.py"]
    assert args.trust_remote_code is True


@pytest.mark.parametrize("flag", ["-i", "--import", "--imports"])
def test_process_import_flag_spellings(flag):
    """``--import`` reads naturally for one module; the other two are aliases of it."""
    args = parse_args(["process", "-d", "data/", "-c", "cfg.yaml", flag, "my_ops.py"]).subcommand
    assert args.imports == ["my_ops.py"]


def test_process_imports_default_to_nothing():
    """Configs that need no custom modules are unaffected."""
    args = parse_args(["process", "-d", "data/", "-c", "cfg.yaml"]).subcommand
    assert args.imports == []
    assert args.trust_remote_code is False


def test_process_forwards_imports_to_run_processing(monkeypatch):
    """The two new flags reach zea.data.process.run_processing."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "zea",
            "process",
            "-d",
            "data/",
            "-c",
            "cfg.yaml",
            "-i",
            "my_ops.py",
            "--trust-remote-code",
        ],
    )

    with (
        patch("zea.internal.device.init_device"),
        patch("zea.data.process.run_processing") as mock_run,
    ):
        from zea.__main__ import main

        main()

    _, kwargs = mock_run.call_args
    assert kwargs["imports"] == ["my_ops.py"]
    assert kwargs["trust_remote_code"] is True


# ── app subcommand ────────────────────────────────────────────────────────────


def test_app_help_exits_zero():
    """zea app --help should exit 0 without importing gradio."""
    with pytest.raises(SystemExit) as exc_info, contextlib.redirect_stdout(io.StringIO()):
        parse_args(["app", "--help"])
    assert exc_info.value.code == 0


def test_app_defaults():
    cli_args = parse_args(["app"])
    args = cli_args.subcommand
    assert isinstance(args, AppArgs)
    assert args.share is False
    assert args.server_port is None


def test_app_flags():
    cli_args = parse_args(["app", "--share", "--server-port", "7861"])
    args = cli_args.subcommand
    assert args.share is True
    assert args.server_port == 7861


# ── convert subcommand ────────────────────────────────────────────────────────


def test_convert_subcommand_exists():
    """The 'convert' subcommand parses to ConvertArgs wrapping the dataset dataclass."""
    from zea.cli_args import ConvertArgs, _Camus

    cli_args = parse_args(["convert", "camus", "raw/", "out/"])
    assert isinstance(cli_args.subcommand, ConvertArgs)
    assert isinstance(cli_args.subcommand.subcommand, _Camus)
    assert cli_args.subcommand.subcommand.download is False


def test_convert_help_lists_datasets():
    """zea convert --help should print the dataset subcommands and exit 0."""
    buf = io.StringIO()
    with pytest.raises(SystemExit) as exc_info, contextlib.redirect_stdout(buf):
        parse_args(["convert", "--help"])
    assert exc_info.value.code == 0
    assert "echonet" in buf.getvalue()


def test_convert_main_dispatches_without_preallocating(monkeypatch):
    """zea.__main__.main() routes 'convert' to the converter with allow_preallocate=False."""
    monkeypatch.setattr("sys.argv", ["zea", "convert", "camus", "raw/", "out/", "--download"])

    captured = {}

    def fake_init_device(device="auto:1", **kwargs):
        captured["allow_preallocate"] = kwargs.get("allow_preallocate", True)

    with (
        patch("zea.internal.device.init_device", side_effect=fake_init_device),
        patch("zea.data.convert.camus.convert_camus") as mock_convert,
    ):
        from zea.__main__ import main

        main()

    # Conversion must not preallocate the full GPU (mirrors the standalone entry point).
    assert captured["allow_preallocate"] is False
    assert mock_convert.call_count == 1
    (called_args,), _ = mock_convert.call_args
    from zea.cli_args import _Camus

    assert isinstance(called_args, _Camus)
    assert called_args.download is True


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["convert", "verasonics", "raw/", "out/"], "cpu"),
        (["convert", "verasonics", "raw/", "out/", "--device", "auto:1"], "auto:1"),
        (["convert", "camus", "raw/", "out/"], "auto:1"),
    ],
)
def test_convert_device_defaults_per_dataset(monkeypatch, argv, expected):
    """Verasonics conversion defaults to the CPU; an explicit --device still wins."""
    monkeypatch.setattr("sys.argv", ["zea", *argv])

    with (
        patch("zea.internal.device.init_device") as mock_init_device,
        patch("zea.data.convert.verasonics.convert_verasonics"),
        patch("zea.data.convert.camus.convert_camus"),
    ):
        from zea.__main__ import main

        main()

    (device,), _ = mock_init_device.call_args
    assert device == expected


def test_convert_echoxflow_dispatches_without_a_device(monkeypatch):
    """'convert echoxflow' runs purely on CPU and must not call init_device."""
    import os

    for var in ("CUDA_VISIBLE_DEVICES", "KERAS_BACKEND"):
        if var in os.environ:
            monkeypatch.setenv(var, os.environ[var])
        else:
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("sys.argv", ["zea", "convert", "echoxflow", "raw/", "out/"])

    with (
        patch("zea.internal.device.init_device") as mock_init_device,
        patch("zea.data.convert.echoxflow.convert_echoxflow") as mock_convert,
    ):
        from zea.__main__ import main

        main()

    mock_init_device.assert_not_called()
    assert mock_convert.call_count == 1
    (called_args,), _ = mock_convert.call_args
    from zea.cli_args import _EchoXFlow

    assert isinstance(called_args, _EchoXFlow)


# ── datapaths subcommand ──────────────────────────────────────────────────────


def test_datapaths_subcommand_exists():
    """`zea datapaths` is registered and takes the users.yaml to write."""
    args = parse_args(["datapaths", "--user-config", "users.yaml"]).subcommand
    assert isinstance(args, DataPathsArgs)
    assert str(args.user_config) == "users.yaml"
    assert args.local is None


def test_datapaths_main_dispatches_without_a_device(monkeypatch):
    """Setting up data paths has no use for a compute device, so none is initialised."""
    monkeypatch.setattr("sys.argv", ["zea", "datapaths", "--user-config", "users.yaml"])

    with (
        patch("zea.internal.device.init_device") as mock_init_device,
        patch("zea.datapaths.create_new_user") as mock_create,
    ):
        from zea.__main__ import main

        main()

    mock_init_device.assert_not_called()
    assert mock_create.call_count == 1
    (called_path,), kwargs = mock_create.call_args
    assert str(called_path) == "users.yaml"
    assert kwargs == {"local": None}


# ── tools subcommand ──────────────────────────────────────────────────────────


def test_tools_select_subcommand_exists():
    """'select' sits behind 'tools' rather than being inlined into it."""
    from zea.cli_args import ToolsArgs, _Select

    cli_args = parse_args(["tools", "select", "a.png", "b.png"])
    assert isinstance(cli_args.subcommand, ToolsArgs)
    args = cli_args.subcommand.subcommand
    assert isinstance(args, _Select)
    assert args.files == ["a.png", "b.png"]
    # defaults
    assert args.selector is None
    assert args.metric == "gcnr"
    assert args.key == "data/image"
    assert args.animation is True
    assert args.confirm is True
    assert args.overwrite is False


def test_tools_select_flags():
    cli_args = parse_args(
        [
            "tools",
            "select",
            "clip.mp4",
            "--selector",
            "lasso",
            "--title",
            "LV endo",
            "--num-selections",
            "3",
            "--fps",
            "20",
            "--output-dir",
            "/tmp/out",
            "--no-animation",
            "--no-confirm",
            "--overwrite",
        ]
    )
    args = cli_args.subcommand.subcommand
    assert args.selector == "lasso"
    assert args.title == "LV endo"
    assert args.num_selections == 3
    assert args.fps == 20
    assert str(args.output_dir) == "/tmp/out"
    assert args.animation is False
    assert args.confirm is False
    assert args.overwrite is True


def test_tools_select_preserves_hf_paths():
    """Like the data subcommands, 'hf://' inputs must survive tyro parsing as strings."""
    uri = "hf://zeahub/camus/val/patient0409/patient0409_4CH.hdf5"
    args = parse_args(["tools", "select", uri]).subcommand.subcommand
    assert args.files == [uri]


def test_tools_help_lists_select():
    buf = io.StringIO()
    with pytest.raises(SystemExit) as exc_info, contextlib.redirect_stdout(buf):
        parse_args(["tools", "--help"])
    assert exc_info.value.code == 0
    assert "select" in buf.getvalue()


def test_tools_main_dispatches_without_a_device(monkeypatch):
    """'tools select' reaches run_selection_tool, and claims no compute device:
    it is interactive matplotlib work, so it must not grab (or wait for) a GPU."""
    monkeypatch.setattr("sys.argv", ["zea", "tools", "select", "clip.mp4", "--no-confirm"])

    with (
        patch("zea.internal.device.init_device") as mock_init_device,
        patch("zea.tools.selection_tool.run_selection_tool") as mock_run,
    ):
        from zea.__main__ import main

        main()

    assert mock_init_device.call_count == 0
    assert mock_run.call_count == 1
    _, kwargs = mock_run.call_args
    assert kwargs["files"] == ["clip.mp4"]
    assert kwargs["confirm_selection"] is False


@pytest.mark.parametrize(
    "argv,attr",
    [
        (["data", "resave", "hf://zeahub/data/file.h5", "out.hdf5"], "input_path"),
        (["data", "compound_frames", "hf://zeahub/data/", "out/"], "input_path"),
        (["data", "compound_transmits", "hf://zeahub/data/file.h5", "out.hdf5"], "input_path"),
        (["data", "extract", "hf://zeahub/data/file.h5", "out.hdf5"], "input_path"),
        (["data", "summary", "hf://zeahub/data/file.h5"], "input_path"),
        (["data", "copy", "hf://zeahub/data/", "out/", "--key", "all"], "src"),
    ],
)
def test_data_subcommands_preserve_hf_paths(argv, attr):
    """'hf://' URIs must survive tyro parsing unchanged: as a `Path`, the double slash
    collapses to `PosixPath('hf:/org/repo')`, breaking the 'hf://' prefix checks used to
    resolve Hugging Face paths. These fields are parsed as `str` to avoid that."""
    args = parse_args(argv).subcommand.subcommand
    assert getattr(args, attr) == argv[2]


def test_data_sum_preserves_hf_paths():
    """`sum`'s variadic input_paths must also survive as unmangled 'hf://' strings."""
    cli_args = parse_args(
        ["data", "sum", "hf://zeahub/a", "hf://zeahub/b", "--output-path", "out.hdf5"]
    )
    args = cli_args.subcommand.subcommand
    assert args.input_paths == ["hf://zeahub/a", "hf://zeahub/b"]


def test_data_output_path_rejects_hf():
    """CLI-level guard: 'hf://' is read-only and cannot be used as an output_path."""
    from zea.cli_args import _run_data_command

    cli_args = parse_args(["data", "resave", "in.hdf5", "hf://zeahub/out.hdf5"])
    with pytest.raises(SystemExit) as exc_info:
        _run_data_command(cli_args.subcommand.subcommand)
    assert exc_info.value.code != 0


def test_data_copy_dst_rejects_hf():
    """CLI-level guard also applies to `copy`'s dst, which uses a different field name."""
    from zea.cli_args import _run_data_command

    cli_args = parse_args(["data", "copy", "in.hdf5", "hf://zeahub/out/", "--key", "all"])
    with pytest.raises(SystemExit) as exc_info:
        _run_data_command(cli_args.subcommand.subcommand)
    assert exc_info.value.code != 0


def test_data_output_path_local_runs_and_overwrites(tmp_path):
    """A local (non-'hf://') output_path is unaffected by the 'hf://' guard and,
    with --overwrite, replaces an existing output file."""
    from zea.cli_args import _run_data_command
    from zea.data.file import validate_file

    from .data import generate_example_dataset

    input_path = tmp_path / "in.hdf5"
    output_path = tmp_path / "out.hdf5"
    generate_example_dataset(input_path)
    output_path.write_bytes(b"stale")

    cli_args = parse_args(["data", "resave", str(input_path), str(output_path), "--overwrite"])
    _run_data_command(cli_args.subcommand.subcommand)

    validate_file(output_path)
