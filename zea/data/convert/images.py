"""Convert directory trees of grayscale images or frame sequences to zea HDF5.

See :func:`convert_image_dataset` for filename grouping and a frame sequence example.
"""

import os
import re
from itertools import groupby
from pathlib import Path

import numpy as np

from zea import log
from zea.data.file import File
from zea.io_lib import _SUPPORTED_IMG_TYPES, load_image


def _img_dir_to_h5_dir(
    existing_dataset_root,
    new_dataset_root,
    current_dir,
    files,
    dataset_name,
    group_pattern=re.compile(r"(.*)\..*"),
    sort_pattern=None,
):
    """Internal function to convert a directory of images to hdf5 format.
    This function is intended to be used as a subroutine by ``convert_image_dataset``,
    see below for details.

    Args:
        existing_dataset_root (str): Path to the root directory of your image dataset.
        new_dataset_root (str): Path to the directory which will be the root of your new dataset.
        current_dir (str): Path to directory containing ``files``.
        files (list[str]): List of file paths in ``current_dir``.
        dataset_name (str, optional): Dataset name for hdf5 description attribute.
        group_pattern (re.Pattern, optional): Regex pattern to group images into the same hdf5 file.
        sort_pattern (re.Pattern, optional): Regex pattern to extract index for sorting frames in a
            group of images.

    Returns:
        None
    """
    # Make a new directory in new_dataset_root to match the directory tree in existing_dataset_root
    relative_dir = os.path.relpath(current_dir, existing_dataset_root)
    new_dir_path = Path(new_dataset_root) / Path(relative_dir)
    if not os.path.exists(new_dir_path):
        os.makedirs(new_dir_path)

    # Select only image files
    img_files = list(
        filter(
            lambda path: any(path.lower().endswith(ext) for ext in _SUPPORTED_IMG_TYPES),
            files,
        )
    )

    # Group and sort the frames, if patterns are present
    def get_group(path: str) -> str:
        m = group_pattern.match(path)
        if m is None:
            raise ValueError(
                f"File path {path!r} did not match group_pattern {group_pattern.pattern!r}"
            )
        return m[1]

    def get_rank(path: str) -> int:
        if sort_pattern is None:
            return 0
        m = sort_pattern.match(path)
        if m is None:
            raise ValueError(
                f"File path {path!r} did not match sort_pattern {sort_pattern.pattern!r}"
            )
        return int(m[1])

    grouped_sorted_files = [
        (parent, sorted(child, key=get_rank)) for parent, child in groupby(img_files, key=get_group)
    ]

    # Convert each group of images to a stacked np array and save as hdf5
    for group_id, imgs_in_group in grouped_sorted_files:
        frames = np.vstack(
            [load_image(Path(current_dir) / img_file)[None, ...] for img_file in imgs_in_group]
        )

        new_h5_file_path = new_dir_path / f"{group_id}.hdf5"
        if frames.dtype != np.uint8:
            raise ValueError(
                f"Expected image frames to have dtype uint8 (values in [0, 255]), "
                f"but got dtype {frames.dtype}. Please convert before saving."
            )
        if frames.ndim == 3:
            values = np.expand_dims(frames, axis=-1)  # (n_frames, H, W) → (n_frames, H, W, 1)
        elif frames.ndim == 4:
            values = frames  # already (n_frames, H, W, C) — e.g. RGB
        else:
            raise ValueError(
                f"Unexpected frames shape {frames.shape}; expected 3-D (grayscale) or 4-D (color)."
            )
        File.create(
            path=new_h5_file_path,
            data={"image": {"values": values}},
            probe={"name": "generic"},
            description=f"{dataset_name or 'image'} dataset converted to zea format",
        )


def convert_image_dataset(
    existing_dataset_root,
    new_dataset_root,
    dataset_name=None,
    group_pattern=re.compile(r"(.*)\..*"),
    sort_pattern=None,
):
    r"""Convert image files or frame sequences to zea HDF5 files.

    The converter preserves the source directory tree. It loads images as grayscale
    and stores them with shape ``(n_frames, height, width, 1)``. By default, the
    output filename stem comes from the input filename stem.

    Args:
        existing_dataset_root (str): Root directory of the source images.
        new_dataset_root (str): Root directory for the converted HDF5 files.
        dataset_name (str, optional): Name included in the HDF5 description.
        group_pattern (re.Pattern, optional): The first capture group provides
            the output filename stem for consecutive images in the same directory.
            The pattern must match every supported image filename in the input tree.
        sort_pattern (re.Pattern, optional): The first capture group provides the
            integer frame index within a group. Without this pattern, the converter
            uses the order returned by the filesystem.

    Note:
        Grouping follows directory listing order, before any frame sorting.
        If files with the same output stem are not adjacent in that listing,
        a later group can raise ``FileExistsError`` after earlier files have been
        written. Keep each image sequence in its own directory to avoid this.

    Example:
        To convert ``raw/scan/cine_2.png`` and ``raw/scan/cine_10.png`` into
        ``converted/scan/cine.hdf5`` in numeric frame order:

        .. code-block:: python

            import re

            from zea.data.convert.images import convert_image_dataset

            convert_image_dataset(
                "raw",
                "converted",
                group_pattern=re.compile(r"(cine)_\d+\.png$"),
                sort_pattern=re.compile(r"cine_(\d+)\.png$"),
            )
    """
    assert os.path.exists(existing_dataset_root), (
        f"The directory '{existing_dataset_root}' does not exist."
    )

    for current_dir, _, files in os.walk(existing_dataset_root):
        log.info(f"Mapping {current_dir}")
        _img_dir_to_h5_dir(
            existing_dataset_root,
            new_dataset_root,
            current_dir,
            files,
            dataset_name,
            group_pattern=group_pattern,
            sort_pattern=sort_pattern,
        )
