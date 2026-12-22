"""Lightweight CLI argument definitions for the ``zea`` command line tool.

Kept free of heavy imports (keras, ``zea.data``, …) so that ``zea --help`` and
``zea process --help`` can be rendered without loading an ML backend. This
module lives at the top level of the package (rather than under ``zea.data``)
because importing ``zea.data`` eagerly pulls in keras. The actual processing
code lives in :mod:`zea.data.process`.

Every subcommand dataclass exposes a ``run()`` method that imports its implementation
lazily and dispatches to it, so :mod:`zea.__main__` only has to parse and call ``run()``,
and each module's own ``python -m`` entry point can reuse the same dispatch.
"""

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Union

import numpy as np
import tyro

SUPPORTED_FORMATS = ["gif", "mp4", "png", "hdf5"]
sitk = importlib.util.find_spec("SimpleITK")
if sitk is not None:
    SUPPORTED_FORMATS += ["nii.gz"]

#: Shared between the top-level ``--device`` flag (``zea/__main__.py``) and the standalone
#: ``python -m zea.data.process`` entry point, so the two can't drift apart.
DEFAULT_DEVICE = "auto:1"
DEVICE_HELP = "Compute device passed to init_device (e.g. 'cpu', 'auto:1')."


def resolve_device(args, device: str | None = None) -> str:
    """Return ``device``, or the default device for the (nested) subcommand ``args``.

    A subcommand dataclass can set a ``default_device`` class variable (e.g. ``'cpu'`` for
    converters that barely touch the backend), which is used when no device was given.
    Otherwise falls back to :data:`DEFAULT_DEVICE`.
    """
    if device is not None:
        return device
    while args is not None:
        if hasattr(args, "default_device"):
            return args.default_device
        args = getattr(args, "subcommand", None)
    return DEFAULT_DEVICE


@dataclass
class AppArgs:
    """Arguments for the interactive Gradio dataset visualizer."""

    share: Annotated[
        bool,
        tyro.conf.arg(help="Create a public Gradio share link."),
    ] = False
    server_port: Annotated[
        int | None,
        tyro.conf.arg(
            help="Port for the Gradio server to listen on. If None, will search for an available "
            "port starting at 7860. Defaults to None."
        ),
    ] = None
    presets: Annotated[
        str,
        tyro.conf.arg(
            help="Presets YAML file (local or hf:// path) for the example dropdown. Defaults to "
            "the presets maintained on hf://zeahub/app, so they update without a zea release."
        ),
    ] = "hf://zeahub/app/presets.yaml"
    presets_revision: Annotated[
        str,
        tyro.conf.arg(
            help="Branch, tag or PR ref of an hf:// presets file: 'latest' (= 'main'), a "
            "release snapshot such as 'v0.1.8', or e.g. 'refs/pr/1' to preview a change."
        ),
    ] = "latest"
    inbrowser: Annotated[
        bool,
        tyro.conf.arg(
            help="Open the app in the default browser once it is running. Use --no-inbrowser "
            "on a machine without a browser, or to open the link yourself."
        ),
    ] = True
    server_name: Annotated[
        str | None,
        tyro.conf.arg(
            help="Host to bind to. Defaults to 127.0.0.1 (or $GRADIO_SERVER_NAME); use 0.0.0.0 "
            "to accept connections from other machines."
        ),
    ] = None
    ssl_certfile: Annotated[
        str | None,
        tyro.conf.arg(help="Certificate file for app https."),
    ] = None
    ssl_keyfile: Annotated[
        str | None,
        tyro.conf.arg(help="Private key matching --ssl-certfile."),
    ] = None

    def run(self) -> None:
        """Launch the Gradio dataset visualizer."""
        try:
            import gradio  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "gradio is required for the zea app. Install with: pip install 'zea[app]'"
            ) from exc

        from zea.data.app import CSS, JS, build_interface, build_theme, load_presets

        presets = load_presets(self.presets, self.presets_revision)
        build_interface(presets).launch(
            share=self.share,
            server_name=self.server_name,
            server_port=self.server_port,
            inbrowser=self.inbrowser,
            ssl_certfile=self.ssl_certfile,
            ssl_keyfile=self.ssl_keyfile,
            # don't crash out with a self-signed certificate.
            ssl_verify=False,
            theme=build_theme(),
            css=CSS,
            js=JS,
        )


@dataclass
class DataPathsArgs:
    """Set up the local data paths in a ``users.yaml`` file.

    Walks you through pointing zea at your data directory, and writes the answers to a
    ``users.yaml`` so paths in configs can stay relative and portable. Running it again
    on a machine that already has a profile just prints the paths it resolved.
    """

    user_config: Annotated[
        Path | None,
        tyro.conf.arg(
            aliases=["-u"],
            help="users.yaml to create or update. Defaults to ./users.yaml.",
        ),
    ] = None
    local: Annotated[
        bool | None,
        tyro.conf.arg(
            help="Record the data root under a 'local' or 'remote' sub key. "
            "Leave unset for a single path shared by both.",
        ),
    ] = None

    def run(self) -> None:
        from zea.datapaths import create_new_user

        create_new_user(self.user_config, local=self.local)


@dataclass
class ProcessArgs:
    """Arguments for beamforming a zea dataset."""

    dataset: Annotated[
        str,
        tyro.conf.arg(
            aliases=["-d"],
            help="Path/URI to the zea dataset (folder of HDF5 files or a single HDF5 file).",
        ),
    ]
    config: Annotated[
        str,
        tyro.conf.arg(
            aliases=["-c"],
            help="Path to config.yaml for the beamforming pipeline.",
        ),
    ]
    save_dir: Annotated[
        Path,
        tyro.conf.arg(
            aliases=["-o"],
            help="Directory where output files are written. Default: output/",
        ),
    ] = Path("output")
    key: Annotated[
        str,
        tyro.conf.arg(
            help="Data key to load from each file (e.g. data/raw_data, data/image/values).",
        ),
    ] = "data/raw_data"
    track: Annotated[
        str | None,
        tyro.conf.arg(
            help="Which track to process in a multi-track file: a label (e.g. 'doppler') or "
            "an index (e.g. '1'). Required for multi-track files, ignored for single-track ones.",
        ),
    ] = None
    n_frames: Annotated[
        int | None,
        tyro.conf.arg(
            help="Maximum number of frames to process per file (all frames when omitted).",
        ),
    ] = None
    save_as: Annotated[
        Literal[tuple(SUPPORTED_FORMATS)] | None,  # ty: ignore[invalid-type-form]
        tyro.conf.arg(
            help=f"Output format. One of: {', '.join(SUPPORTED_FORMATS)}. "
            "png writes one image per frame. Omitted, the format follows the data: "
            "png for a single frame, gif for a sequence.",
        ),
    ] = None
    keep_keys: Annotated[
        list[str],
        tyro.conf.arg(
            help="List of pipeline output keys to forward to the next frame iteration.",
        ),
    ] = field(default_factory=lambda: ["maxval"])
    timings: Annotated[
        bool,
        tyro.conf.arg(
            help="Record dataloader and pipeline timings and save to YAML files in save_dir.",
        ),
    ] = False
    num_threads: Annotated[
        int,
        tyro.conf.arg(
            help="Number of threads for the dataloader. Default: 16.",
        ),
    ] = 16
    revision: Annotated[
        str | None,
        tyro.conf.arg(
            help="HuggingFace revision for the dataset (branch, tag, or commit hash). "
            "Only used for hf:// paths."
        ),
    ] = None
    config_revision: Annotated[
        str | None,
        tyro.conf.arg(
            help="HuggingFace revision for the config (branch, tag, or commit hash). "
            "Defaults to --revision if omitted."
        ),
    ] = None
    overwrite: Annotated[
        bool,
        tyro.conf.arg(
            help="Overwrite existing output files. Default: False.",
        ),
    ] = False
    keep_dynamic_range: Annotated[
        bool,
        tyro.conf.arg(
            help="Store pipeline output as-is (float32 dB) instead of converting to uint8. "
            "Only valid when --save-as hdf5."
        ),
    ] = False
    imports: Annotated[
        list[str],
        tyro.conf.arg(
            aliases=["-i", "--import"],
            help="Modules defining custom operations, imported before the pipeline is built. "
            "Each is a dotted module path, a path to a .py file, or an hf:// URI. "
            "Configs can declare these themselves under 'pipeline: imports:'.",
        ),
    ] = field(default_factory=list)
    trust_remote_code: Annotated[
        bool,
        tyro.conf.arg(
            help="Allow imports fetched from a remote location (hf://) to be executed. "
            "Off by default because that runs code from the repo on your machine.",
        ),
    ] = False

    def run(self) -> None:
        """Beamform the dataset with the configured pipeline."""
        from zea.data.process import run_processing

        run_processing(
            dataset_path=self.dataset,
            config_path=self.config,
            key=self.key,
            n_frames=self.n_frames,
            save_dir=self.save_dir,
            save_as=self.save_as,
            keep_keys=self.keep_keys,
            timings=self.timings,
            num_threads=self.num_threads,
            overwrite=self.overwrite,
            keep_dynamic_range=self.keep_dynamic_range,
            revision=self.revision,
            config_revision=self.config_revision,
            track=self.track,
            imports=self.imports,
            trust_remote_code=self.trust_remote_code,
        )


# ── Data file manipulation subcommands (``zea data …``) ───────────────────────
#
# Each dataclass's fields become CLI arguments; its ``run`` method dispatches to
# the matching operation in :mod:`zea.data.file_operations`. That module is
# imported lazily inside ``run`` so that parsing ``zea --help`` / ``zea data
# --help`` stays free of heavy imports (keras, ``zea.data`` …).


@dataclass
class _Sum:
    """Sum the raw data of multiple files or folders."""

    input_paths: tyro.conf.Positional[list[str]]
    """Paths to the input files or folders. Also accepts 'hf://' paths."""
    output_path: str
    """Output HDF5 file. Passed as ``--output-path`` because the inputs are variadic."""
    overwrite: bool = False
    """Overwrite existing output file."""

    def run(self):
        from zea.data.file_operations import sum_data

        sum_data(
            input_paths=self.input_paths, output_path=self.output_path, overwrite=self.overwrite
        )


@dataclass
class _CompoundFrames:
    """Compound frames to increase SNR."""

    input_path: tyro.conf.Positional[str]
    """Input HDF5 file or folder. Also accepts an 'hf://' path."""
    output_path: tyro.conf.Positional[str]
    """Output HDF5 file or folder."""
    overwrite: bool = False
    """Overwrite existing output file."""

    def run(self):
        from zea.data.file_operations import compound_frames

        compound_frames(
            input_path=self.input_path, output_path=self.output_path, overwrite=self.overwrite
        )


@dataclass
class _CompoundTransmits:
    """Compound transmits to increase SNR."""

    input_path: tyro.conf.Positional[str]
    """Input HDF5 file or folder. Also accepts an 'hf://' path."""
    output_path: tyro.conf.Positional[str]
    """Output HDF5 file or folder."""
    overwrite: bool = False
    """Overwrite existing output file."""

    def run(self):
        from zea.data.file_operations import compound_transmits

        compound_transmits(
            input_path=self.input_path, output_path=self.output_path, overwrite=self.overwrite
        )


@dataclass
class _Resave:
    """Resave a file to change format version.

    The data is copied one slab at a time and never held whole in memory, so a file
    larger than RAM can be resaved.
    """

    input_path: tyro.conf.Positional[str]
    """Input HDF5 file or folder. Also accepts an 'hf://' path."""
    output_path: tyro.conf.Positional[str]
    """Output HDF5 file or folder."""
    overwrite: bool = False
    """Overwrite existing output file."""
    chunk_axes: tuple[str, ...] = ("n_frames",)
    """Dimension names to chunk with HDF5 chunk size 1 (others stored at full extent),
    so partial/streamed reads fetch only the requested frames. Defaults to one chunk per
    frame, mirroring zea.data.spec.DEFAULT_CHUNK_AXES
    """

    def run(self):
        from zea.data.file_operations import resave

        resave(
            input_path=self.input_path,
            output_path=self.output_path,
            overwrite=self.overwrite,
            chunk_axes=self.chunk_axes,
        )


@dataclass
class _Extract:
    """Extract subset of frames or transmits."""

    input_path: tyro.conf.Positional[str]
    """Input HDF5 file or folder. Also accepts an 'hf://' path."""
    output_path: tyro.conf.Positional[str]
    """Output HDF5 file or folder."""
    transmits: list[str] = field(default_factory=lambda: ["all"])
    """Target transmits. Can be a list of integers or ranges (e.g. 0-3 7)."""
    frames: list[str] = field(default_factory=lambda: ["all"])
    """Target frames. Can be a list of integers or ranges (e.g. 0-3 7)."""
    overwrite: bool = False
    """Overwrite existing output file."""

    def run(self):
        from zea.data.file_operations import _interpret_indices, extract_frames_transmits

        extract_frames_transmits(
            input_path=self.input_path,
            output_path=self.output_path,
            frame_indices=_interpret_indices(self.frames),
            transmit_indices=_interpret_indices(self.transmits),
            overwrite=self.overwrite,
        )


@dataclass
class _Summary:
    """Print a summary of a zea data file to the console."""

    input_path: tyro.conf.Positional[str]
    """Input HDF5 file. Also accepts an 'hf://' path."""

    def run(self):
        from zea.data.file_operations import summary

        summary(input_path=self.input_path)


@dataclass
class _Copy:
    """Copy zea files or folders to a new location.

    You can specify a data key to copy only a subset of the data.
    If the destination file already exists, you can specify a mode to control
    how the data is written (append, overwrite, etc.).
    """

    src: tyro.conf.Positional[str]
    """Source file or folder path. Also accepts an 'hf://' path."""
    dst: tyro.conf.Positional[str]
    """Destination folder path."""
    key: str
    """Key to access in the HDF5 files."""
    mode: Literal["a", "w", "r+", "x"] | None = None
    """HDF5 file mode for the destination files. Defaults to auto-selection."""

    def run(self):
        from zea.data.file_operations import copy

        copy(src=self.src, dst=self.dst, key=self.key, mode=self.mode)


@dataclass
class _DecodeHadamard:
    """Decode Hadamard-encoded data in a zea file or folder."""

    input_path: tyro.conf.Positional[Path]
    """Input HDF5 file or folder."""
    output_path: tyro.conf.Positional[Path]
    """Output HDF5 file or folder."""
    overwrite: bool = False
    """Overwrite existing output file."""

    def run(self):
        from zea.data.file_operations import decode_hadamard_file_operation

        decode_hadamard_file_operation(
            input_path=self.input_path,
            output_path=self.output_path,
            overwrite=self.overwrite,
        )


@dataclass
class _SAToVirtualFocus:
    """Convert a synthetic aperture dataset to a virtual focus dataset."""

    input_path: tyro.conf.Positional[Path]
    """Input HDF5 file or folder."""
    output_path: tyro.conf.Positional[Path]
    """Output HDF5 file or folder."""
    polar_angle_deg: float = 0.0
    """Polar angle theta for the virtual focus, from +z (signed, positive toward +x)."""
    azimuth_angle_deg: float = 0.0
    """Azimuth angle phi for the virtual focus: the spherical azimuth around z, from +x."""
    focus_distance: float = float("inf")
    """Focus distance for the virtual focus."""
    transmit_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Origin of the transmit."""
    tx_apodization: str = "kaiser"
    """Type of transmit apodization to apply."""
    overwrite: bool = False
    """Overwrite existing output file."""

    def run(self):
        from zea.data.file_operations import sa_to_virtual_focus

        sa_to_virtual_focus(
            polar_angle=np.deg2rad(self.polar_angle_deg),
            azimuth_angle=np.deg2rad(self.azimuth_angle_deg),
            focus_distance=self.focus_distance,
            transmit_origin=self.transmit_origin,
            tx_apodization=self.tx_apodization,
            input_path=self.input_path,
            output_path=self.output_path,
            overwrite=self.overwrite,
        )


DataCommand = Union[
    Annotated[_Sum, tyro.conf.subcommand("sum")],
    Annotated[_CompoundFrames, tyro.conf.subcommand("compound_frames")],
    Annotated[_CompoundTransmits, tyro.conf.subcommand("compound_transmits")],
    Annotated[_Resave, tyro.conf.subcommand("resave")],
    Annotated[_Extract, tyro.conf.subcommand("extract")],
    Annotated[_Summary, tyro.conf.subcommand("summary")],
    Annotated[_Copy, tyro.conf.subcommand("copy")],
    Annotated[_DecodeHadamard, tyro.conf.subcommand("decode_hadamard")],
    Annotated[_SAToVirtualFocus, tyro.conf.subcommand("sa_to_virtual_focus")],
]


def _run_data_command(command) -> None:
    """Guard the output path (unless ``--overwrite``) and run a data subcommand.

    Read-only operations such as ``summary`` have no ``output_path`` and are never
    blocked. For folder operations the output is a directory; per-file outputs are
    still guarded inside the operation itself, so only an existing output *file* is
    blocked here.
    """
    from zea.data.file_operations import output_blocked
    from zea.log import logger

    output_path = getattr(command, "output_path", None)
    dst = getattr(command, "dst", None)
    if (output_path is not None and str(output_path).startswith("hf://")) or (
        dst is not None and str(dst).startswith("hf://")
    ):
        logger.error("Output path cannot be an 'hf://' path; 'hf://' is only supported for inputs.")
        raise SystemExit(1)
    if (
        output_path is not None
        and Path(output_path).is_file()
        and output_blocked(output_path, getattr(command, "overwrite", False))
    ):
        logger.error(f"Output file {output_path} already exists. Use --overwrite to overwrite it.")
        raise SystemExit(1)
    command.run()


@dataclass
class DataArgs:
    """Manipulate zea data files (sum, compound, resave, extract, summary, copy).

    All operations accept files; folder inputs are also supported. For file-to-file
    operations, each zea file in the input folder is processed and written to a
    mirrored path in the output folder. Inputs also accept ``hf://`` paths (a single
    file or a folder in a Hugging Face dataset repo); outputs must be local paths.
    """

    subcommand: tyro.conf.OmitSubcommandPrefixes[DataCommand]

    def run(self) -> None:
        _run_data_command(self.subcommand)


# ── Interactive tooling subcommands (``zea tools …``) ─────────────────────────
#
# Only the tools in :mod:`zea.tools` meant to be driven from a terminal are exposed
# here; the rest of the package stays a library.


@dataclass
class _Select:
    """Interactively select regions of interest in images or a sequence.

    With one or more images, two regions are selected in the first image and compared
    across all of them with ``--metric``. With a single video, gif or zea file, a number
    of key frames are annotated, the masks are interpolated over all frames and written
    next to the input as a zea HDF5 file (image + segmentation), together with a preview
    animation.

    Any option that is omitted is asked for interactively, so ``zea tools select``
    without arguments walks you through the whole process.
    """

    files: tyro.conf.Positional[list[str]] = field(default_factory=list)
    """Input images (png/jpg), or a single video / gif or zea HDF5 file. A zea file is
    annotated on the map named by --key, and also accepts an 'hf://' path (parsed as a
    str so the '//' is not collapsed). Omit to be asked for the paths on the terminal."""
    key: str = "data/image"
    """Data key of the map to annotate in a zea file (e.g. data/image, data/image_sc).
    Its 'values' are the frames; its grid and timing are carried into the annotations."""
    selector: Literal["rectangle", "lasso"] | None = None
    """Shape of the selection tool. Asked for interactively when omitted."""
    title: str | None = None
    """Name of what is being selected. Used as the segmentation label and in the output
    filenames (sequence mode only). Asked for interactively when omitted."""
    num_selections: int | None = None
    """Number of key frames to annotate before interpolating (sequence mode only). Asked
    for interactively when omitted."""
    fps: int | None = None
    """Frame rate of the saved preview animation (sequence mode only). Asked for
    interactively when omitted."""
    metric: str | None = "gcnr"
    """Metric from ``zea.metrics`` computed between the two selections (image mode
    only). Pass ``None`` to skip the metric."""
    output_dir: Path | None = None
    """Directory the annotations and animation are written to. Defaults to the folder of
    the input file, or the working directory for 'hf://' inputs."""
    animation: bool = True
    """Save a preview gif of the interpolated masks (sequence mode only)."""
    confirm: bool = True
    """Ask to confirm each selection before moving on, with a keypress in the plot
    window."""
    overwrite: bool = False
    """Overwrite existing output files."""
    track: str | None = None
    """Which track to annotate in a multi-track zea file: a label (e.g. 'doppler') or an
    index (e.g. '1'). Required for multi-track files, ignored for single-track ones."""

    def run(self):
        from zea.tools.selection_tool import run_selection_tool

        run_selection_tool(
            files=self.files,
            selector=self.selector,
            title=self.title,
            num_selections=self.num_selections,
            fps=self.fps,
            metric=self.metric,
            output_dir=self.output_dir,
            save_animation=self.animation,
            confirm_selection=self.confirm,
            overwrite=self.overwrite,
            track=self.track,
            key=self.key,
        )


ToolsCommand = Union[
    Annotated[_Select, tyro.conf.subcommand("select")],
    # A one-element Union collapses to the element itself, inlining the tool's arguments
    # into `zea tools`. The suppressed None keeps it a subcommand union; drop it once a
    # second tool is added.
    Annotated[None, tyro.conf.Suppress],
]


@dataclass
class ToolsArgs:
    """Interactive tools from :mod:`zea.tools`.

    These are GUI-driven helpers rather than batch operations; they open matplotlib
    windows, so they need a display::

        zea tools select                  # ask for the file paths on the terminal
        zea tools select a.png b.png      # compare two images with gCNR
        zea tools select clip.mp4         # annotate a video
        zea tools select scan.hdf5        # annotate a zea file

    Run ``zea tools <tool> --help`` for the per-tool options.
    """

    subcommand: tyro.conf.OmitSubcommandPrefixes[ToolsCommand]

    def run(self) -> None:
        # The `None` padding in ToolsCommand is suppressed, so tyro never selects it.
        assert self.subcommand is not None, "No tool selected."
        self.subcommand.run()


# ── Dataset conversion subcommands (``zea convert …``) ────────────────────────
#
# Thin CLI dataclasses for converting raw open-source ultrasound datasets to the
# zea format. Each dataset's fields become CLI arguments; its ``run`` method
# imports the heavy converter from :mod:`zea.data.convert` lazily and dispatches to
# it. They live here (rather than under ``zea.data.convert``) so that ``zea
# --help`` / ``zea convert --help`` render without importing an ML backend —
# importing ``zea.data`` eagerly pulls in keras.


@dataclass
class _Echonet:
    """Convert Echonet dataset."""

    src: tyro.conf.Positional[Path]
    """Source folder path."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    split_path: str = "hf://zeahub/echonet-dynamic"
    """Split to reproduce: a split.yaml file, a folder with one, or an hf:// path to either.
    Defaults to the published split."""
    new_split: bool = False
    """Create a new random train/val/test split instead of reproducing one."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""

    def run(self):
        from zea.data.convert.echonet import convert_echonet

        convert_echonet(self)


@dataclass
class _EchonetLVH:
    """Convert EchonetLVH dataset."""

    src: tyro.conf.Positional[Path]
    """Source folder path."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    no_rejection: bool = False
    """Do not reject sequences in `manual_rejections.txt`."""
    rejection_path: Path | None = None
    """Path to custom rejection txt file (defaults to `manual_rejections.txt` from zea)."""
    convert_measurements: bool = False
    """Only convert measurements CSV file."""
    convert_images: bool = False
    """Only convert image files."""
    max_files: int | None = None
    """Maximum number of files to process (for testing)."""
    force: bool = False
    """Force recomputation even if parameters already exist."""
    max_workers: int = 4
    """Maximum number of workers to use for precomputing cone parameters and dataloading."""

    def run(self):
        from zea.data.convert.echonetlvh import convert_echonetlvh

        convert_echonetlvh(
            self.src,
            self.dst,
            self.no_rejection,
            self.rejection_path,
            self.convert_measurements,
            self.convert_images,
            self.max_files,
            self.force,
            self.max_workers,
        )


@dataclass
class _Camus:
    """Convert CAMUS dataset."""

    src: tyro.conf.Positional[Path]
    """Source folder path, should contain either manually downloaded dataset or will be
    target location for automated download with the --download flag."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    download: bool = False
    """Download the CAMUS dataset from the server, will be saved to the --src path."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""
    upload: bool = False
    """Upload the converted dataset to HuggingFace Hub (zeahub/camus or zeahub/camus-sample)."""
    revision: str | None = None
    """Revision branch to upload to on HuggingFace Hub. Required when --upload is set.
    Upload to 'main' is not allowed."""
    reduced_dataset: bool = False
    """Only convert and upload a small hardcoded sample subset (camus-sample)."""

    def run(self):
        from zea.data.convert.camus import convert_camus

        convert_camus(self)


@dataclass
class _Cetus:
    """Convert CETUS dataset."""

    src: tyro.conf.Positional[Path]
    """Source folder path, should contain either manually downloaded dataset or will be
    target location for automated download with the --download flag."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    download: bool = False
    """Download the CETUS dataset from the server, will be saved to the --src path."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""
    polar_shape: tuple[int, int, int] = (256, 128, 128)
    """Shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes stored as
    image_polar."""
    no_polar: bool = False
    """Store only the Cartesian volumes, without the polar volumes (image_polar)."""
    upload: bool = False
    """Upload the converted dataset to HuggingFace Hub (zeahub/cetus-miccai-2014)."""
    revision: str | None = None
    """Revision branch to upload to on HuggingFace Hub. Required when --upload is set.
    Upload to 'main' is not allowed."""

    def run(self):
        from zea.data.convert.cetus import convert_cetus

        convert_cetus(self)


@dataclass
class _Mitea:
    """Convert MITEA dataset (3-D echocardiography with CMR-derived LV labels)."""

    src: tyro.conf.Positional[Path]
    """The extracted 'mitea' folder, with images/, labels/ and demographics.csv. MITEA must be
    requested from the Cardiac Atlas Project; it is not downloaded automatically."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    subjects: list[str] | None = None
    """Only convert these subjects, e.g. MITEA_001 MITEA_050. Defaults to all 134."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""
    polar_shape: tuple[int, int, int] = (160, 128, 128)
    """Shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes stored as
    image_polar."""
    no_polar: bool = False
    """Store only the Cartesian volumes, without the polar volumes (image_polar)."""

    def run(self):
        from zea.data.convert.mitea import convert_mitea

        convert_mitea(self)


@dataclass
class _Mvseg2023:
    """Convert MVSeg2023 dataset (3-D TEE mitral valve segmentation)."""

    src: tyro.conf.Positional[Path]
    """Folder holding extracted train/val/test subfolders and/or zip archives, or the download
    target directory when --download is set."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    download: bool = False
    """Download train.zip, val.zip, and test.zip from Hugging Face (pcarnahan/MVSeg2023).
    Requires accepting the dataset's gated terms and logging in with `hf auth login`."""
    splits: list[str] | None = None
    """Subset of splits to convert (e.g. train val). Defaults to all (train, val, test)."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""
    polar_shape: tuple[int, int, int] = (208, 128, 128)
    """Shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes stored as
    image_polar."""
    no_polar: bool = False
    """Store only the Cartesian volumes, without the polar volumes (image_polar)."""
    tte_orientation: bool = False
    """Rotate Cartesian image and segmentation 180 degrees around the y axis so the heart
    matches apical TTE orientation (automatically disables image_polar)."""

    def run(self):
        from zea.data.convert.mvseg2023 import convert_mvseg2023

        convert_mvseg2023(self)


@dataclass
class _Echo3D:
    """Convert EchoNet 3D-echo dataset (3-D+t echocardiography DICOMs with ECG)."""

    src: tyro.conf.Positional[Path]
    """Folder that holds the <person>_<index>.dcm files (subfolders are searched too), or the
    folder to download into with --download."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    download: bool = False
    """Download dataset.zip (1.1 GB) from the echonet/3d-echo v1.0 release into --src first."""
    persons: list[str] | None = None
    """Only convert these persons, e.g. A C. Defaults to all four (A-D)."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""
    polar_shape: tuple[int, int, int] = (256, 96, 72)
    """Shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes stored as
    image_polar."""
    native_orientation: bool = False
    """Keep the orientation of the DICOM instead of rotating 180 degrees about the beam axis
    to match the scanner display."""

    def run(self):
        from zea.data.convert.echo3d import convert_echo3d

        convert_echo3d(self)


@dataclass
class _Stacom2011:
    """Convert the 3-D ultrasound of the STACOM 2011 motion tracking challenge."""

    src: tyro.conf.Positional[Path]
    """Folder with the extracted case folders (phantom, v1, ..., v16) and, optionally, the
    extracted cMAC ground-truth folder, or the folder to download into with --download."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    download: bool = False
    """Download and extract the zips (about 7.4 GB, or only the --cases and the ground truth)
    from the Cardiac Atlas Project into src first."""
    cases: list[str] | None = None
    """Only convert these cases, e.g. v1 phantom. Defaults to all found."""
    no_hyperthreading: bool = False
    """Disable hyperthreading for multiprocessing."""
    polar_shape: tuple[int, int, int] = (224, 128, 128)
    """Shape (n_r, n_lateral_angles, n_elevation_angles) of the polar volumes stored as
    image_polar."""
    no_polar: bool = False
    """Store only the Cartesian volumes, without the polar volumes (image_polar)."""

    def run(self):
        from zea.data.convert.stacom2011 import convert_stacom2011

        convert_stacom2011(self)


@dataclass
class _Picmus:
    """Convert PICMUS dataset."""

    src: tyro.conf.Positional[Path]
    """Source folder path. Should contain either a manually downloaded and extracted
    archive (archive_to_download/ or picmus.zip) or will be used as the download target
    when --download is given. An 'in_vivo/' sub-directory, if present, is automatically
    included."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    download: bool = False
    """Download both the main PICMUS dataset and the in-vivo partition from the PICMUS
    challenge website before converting."""
    upload: bool = False
    """Upload the converted dataset to HuggingFace Hub (zeahub/picmus)."""
    revision: str | None = None
    """Revision branch to upload to on HuggingFace Hub. Required when --upload is set.
    Upload to 'main' is not allowed."""

    def run(self):
        from zea.data.convert.picmus import convert_picmus

        convert_picmus(self)


@dataclass
class _Verasonics:
    """Convert Verasonics data to zea dataset."""

    # Conversion is h5py/numpy work; a GPU only adds startup cost.
    default_device: ClassVar[str] = "cpu"

    src: tyro.conf.Positional[Path]
    """Source folder path."""
    dst: tyro.conf.Positional[Path]
    """Destination folder path."""
    frames: list[str] | None = None
    """The frames to add to the file. This can be a list of integers, a range of integers
    (e.g. 4-8), or 'all'. Defaults to 'all', unless specified in a convert.yaml file."""
    buffers: list[int] | None = None
    """The RF buffers to convert, counted from 0 like the frames: 0 is MATLAB's
    RcvData{1} and becomes the track rf_buffer_0. Defaults to every buffer, unless
    specified in a convert.yaml file. Selecting frames needs a single buffer."""
    allow_accumulate: bool = False
    """Sometimes, some transmits are already accumulated on the Verasonics system (e.g.
    harmonic imaging through pulse inversion). In this case, the mode in the Receive
    structure is set to 1 (accumulate). If this flag is set, such files will be processed.
    Otherwise, an error is raised when such a mode is detected."""
    connector_applied: bool | None = None
    """Whether the raw data was already reordered with Trans.ConnectorES before saving.
    Required for files that have as many channels as probe elements and no
    save_raw_version, unless specified in a convert.yaml file."""
    upload: bool = False
    """Upload the converted dataset to HuggingFace Hub after conversion. Only for zea
    maintainers with push access to the repository."""
    revision: str | None = None
    """Required when --upload is set. Upload to 'main' is not allowed."""
    hf_repo_id: str = ""
    """HuggingFace repo ID for ownership checks and optional upload. Required if --upload
    is set."""

    def run(self):
        from zea.data.convert.verasonics import convert_verasonics

        convert_verasonics(self)


@dataclass
class _EchoXFlow:
    """Convert EchoXFlow dataset (all 2-D, 3-D, Doppler, 1-D, ECG, and annotation data)."""

    src: tyro.conf.Positional[str]
    """EchoXFlow data root, e.g. /data/EchoXFlow/data"""
    dst: tyro.conf.Positional[str]
    """Destination folder path."""
    croissant: str | None = None
    """Path to croissant.json (default: <src>/croissant.json)."""
    min_frames: int = 0
    """Minimum primary B-mode frame count (default 0 keeps all recordings)."""
    min_fps: float = 0.0
    """Minimum primary B-mode frame rate in Hz (default 0.0 keeps all recordings)."""
    modalities: list[str] | None = None
    """Only convert recordings containing at least one of these EchoXFlow content types."""
    exams: list[str] | None = None
    """Only convert recordings belonging to these exam IDs."""
    limit: int | None = None
    """Convert at most N recordings."""
    workers: int | None = None
    """Number of worker processes for parallel conversion. Defaults to min(32, cpu_count).
    Ignored when --no-hyperthreading is set."""
    no_hyperthreading: bool = False
    """Run conversion serially instead of in a process pool."""
    overwrite: bool = False
    """Overwrite existing output files."""
    upload: bool = False
    """Upload the converted dataset to HuggingFace Hub (zeahub/echoxflow)."""
    revision: str | None = None
    """Target branch on the Hub. Required when --upload is set; upload to 'main' is
    blocked."""
    hf_repo_id: str = ""
    """HuggingFace repo id for ownership checks and optional upload (default:
    zeahub/echoxflow)."""

    def run(self):
        # EchoXFlow conversion runs purely on CPU; enforce NumPy backend before keras imports.
        if "keras" not in sys.modules:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
            if importlib.util.find_spec("jax") is not None:
                os.environ["KERAS_BACKEND"] = "numpy"
        from zea.data.convert.echoxflow import convert_echoxflow

        convert_echoxflow(self)


@dataclass
class _Us4us:
    """Convert us4us (ARRUS + gui4us) recordings to zea format."""

    src: tyro.conf.Positional[str]
    """Source path: a single .pkl recording, or a directory holding one or more .pkl files.
    An hf:// path is downloaded first (e.g. hf://zeahub/pytest/us4us/recording.pkl)."""
    dst: tyro.conf.Positional[Path]
    """Destination path: a .hdf5 file when src is a file, or a directory when src is a
    directory (each <name>.pkl is written as <dst>/<name>.hdf5)."""
    mapping: list[str] = field(default_factory=lambda: ["0:image"])
    """Which pipeline output becomes which zea data type, as '<index>:<data type>' entries
    (e.g. --mapping 0:image 1:beamformed_data). A JSON object is also accepted. Supported
    data types: raw_data, beamformed_data, envelope_data, image."""
    metadata: str | None = None
    """Pickle holding the ARRUS metadata, for recordings that store data and metadata
    separately (local or hf://). A sibling '<name>_metadata.pkl' is picked up
    automatically, from the same repo for an hf:// recording."""
    separate_tracks: bool = False
    """Write every mapped output to its own zea track instead of storing them side by side
    in a single track."""
    overwrite: bool = False
    """Overwrite existing destination .hdf5 files."""

    def run(self):
        from zea.data.convert.us4us import convert_us4us

        convert_us4us(self)


ConvertDataset = Union[
    Annotated[_Echonet, tyro.conf.subcommand("echonet")],
    Annotated[_EchonetLVH, tyro.conf.subcommand("echonetlvh")],
    Annotated[_Camus, tyro.conf.subcommand("camus")],
    Annotated[_Cetus, tyro.conf.subcommand("cetus")],
    Annotated[_Mitea, tyro.conf.subcommand("mitea")],
    Annotated[_Mvseg2023, tyro.conf.subcommand("mvseg2023")],
    Annotated[_Echo3D, tyro.conf.subcommand("echo3d")],
    Annotated[_Stacom2011, tyro.conf.subcommand("stacom2011")],
    Annotated[_Picmus, tyro.conf.subcommand("picmus")],
    Annotated[_Verasonics, tyro.conf.subcommand("verasonics")],
    Annotated[_EchoXFlow, tyro.conf.subcommand("echoxflow")],
    Annotated[_Us4us, tyro.conf.subcommand("us4us")],
]


@dataclass
class ConvertArgs:
    """Convert raw open-source ultrasound datasets to the zea format.

    Pick a dataset subcommand and provide the source and destination folders::

        zea convert camus ./raw ./output --download
        zea convert echonet ./raw ./output
        zea convert echoxflow ./raw ./output

    Run ``zea convert <dataset> --help`` for the per-dataset options.
    """

    subcommand: tyro.conf.OmitSubcommandPrefixes[ConvertDataset]

    def run(self) -> None:
        self.subcommand.run()
