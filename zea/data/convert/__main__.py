"""CLI for converting common open-source ultrasound datasets to the zea format.

Use the ``zea convert`` subcommand::

    zea convert <dataset> <src> <dst> [options]

Examples::

    zea convert camus ./raw ./output --download
    zea convert cetus ./raw ./output --download
    zea convert echonet ./raw ./output
    zea convert echoxflow ./raw ./output
    zea convert mitea ./mitea ./output
    zea convert echo3d ./echo3d ./output --download
    zea convert stacom2011 ./stacom2011 ./output --download
    zea convert mvseg2023 ./mvseg2023 ./output
    zea convert us4us ./recording.pkl ./recording.hdf5 --mapping 0:image 1:raw_data

Run ``zea convert --help`` for all options.

Running this module directly (``python -m zea.data.convert ...``) remains supported
for backwards compatibility. The CLI dataclasses live in :mod:`zea.cli_args` (kept
free of heavy imports so ``zea --help`` renders without loading an ML backend) and
are re-exported here.
"""

import tyro

from zea.cli_args import (
    ConvertArgs,
    _Camus,
    _Cetus,
    _Echonet,
    _Echo3D,
    _EchonetLVH,
    _EchoXFlow,
    _Mitea,
    _Mvseg2023,
    _Picmus,
    _Stacom2011,
    _Us4us,
    _Verasonics,
)
from zea.cli_args import ConvertDataset as Dataset
from zea.cli_args import resolve_device

__all__ = [
    "ConvertArgs",
    "Dataset",
    "_Camus",
    "_Cetus",
    "_Echonet",
    "_Echo3D",
    "_EchonetLVH",
    "_EchoXFlow",
    "_Mitea",
    "_Mvseg2023",
    "_Picmus",
    "_Stacom2011",
    "_Us4us",
    "_Verasonics",
    "main",
]


def main(init_device_if_needed: bool = False):
    """Parse command-line arguments and dispatch to the selected dataset conversion routine."""
    args = tyro.cli(Dataset)
    if init_device_if_needed and not isinstance(args, _EchoXFlow):
        from zea.internal.device import init_device

        init_device(resolve_device(args), allow_preallocate=False)
    args.run()


if __name__ == "__main__":
    main(init_device_if_needed=True)
