"""``zea``: *A Toolbox for Cognitive Ultrasound Imaging.*"""

import importlib
import importlib.util
import json
import multiprocessing
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from . import log

if TYPE_CHECKING:
    # Lets IDEs and type checkers resolve the lazily loaded public API
    from . import (
        agent,
        beamform,
        data,
        display,
        func,
        io_lib,
        metrics,
        models,
        ops,
        simulator,
        simulator_time_domain,
        utils,
        visualize,
    )
    from .backend import device
    from .config import Config
    from .data.dataloader import Dataloader
    from .data.datasets import EXISTS, Dataset
    from .data.file import File, load_file
    from .datapaths import set_data_paths
    from .internal.device import init_device
    from .internal.setup_zea import setup, setup_config
    from .ops import Pipeline
    from .parameters import Parameters
    from .probes import Probe

try:
    __version__ = version("zea")
except PackageNotFoundError:
    __version__ = "dev"


def _bootstrap_backend():
    """Resolve, validate and announce the Keras backend, without importing keras.

    If keras was already imported, its backend is fixed and zea defers to it.
    """

    KERAS_DEFAULT_BACKEND = "tensorflow"
    ML_BACKENDS = ["tensorflow", "jax", "torch"]  # in order of preference
    SUPPORTED_BACKENDS = ML_BACKENDS + ["numpy"]

    INSTALL_URLS = {
        "torch": "https://pytorch.org/get-started/locally/",
        "tensorflow": "https://www.tensorflow.org/install",
        "jax": "https://docs.jax.dev/en/latest/installation.html",
    }
    DOCS_URL = "https://zea.readthedocs.io/en/stable/installation.html"

    installed_backends = [
        backend for backend in ML_BACKENDS if importlib.util.find_spec(backend) is not None
    ]
    # Keras' numpy backend needs jax
    usable_backends = [*installed_backends, *(["numpy"] if "jax" in installed_backends else [])]

    def _backend_from_keras_config():
        """The backend named in ``keras.json``, or None."""
        keras_home = os.environ.get("KERAS_HOME") or os.path.join("~", ".keras")
        config_path = os.path.expanduser(os.path.join(keras_home, "keras.json"))
        try:
            with open(config_path, encoding="utf-8") as file:
                config = json.load(file)
        except (OSError, ValueError):
            return None
        return config.get("backend") if isinstance(config, dict) else None

    def _select_backend():
        """Return ``(backend, origin, source)``, with origin one of ``"env"``,
        ``"keras.json"`` or ``"auto"`` and source a description for error messages."""
        backend_env = os.environ.get("KERAS_BACKEND") or None
        if backend_env:
            return backend_env, "env", f"KERAS_BACKEND is set to '{backend_env}'"

        # Keras writes keras.json itself, so a backend there that is not installed is
        # likely stale: fall through to automatic selection instead of erroring.
        config_backend = _backend_from_keras_config()
        stale = config_backend in SUPPORTED_BACKENDS and config_backend not in usable_backends
        if config_backend and not stale:
            return (
                config_backend,
                "keras.json",
                f"keras.json selects backend '{config_backend}'",
            )

        backend = installed_backends[0] if installed_backends else KERAS_DEFAULT_BACKEND
        source = f"KERAS_BACKEND is not set (Keras defaults to '{KERAS_DEFAULT_BACKEND}')"
        return backend, "auto", source

    def _check_backend(backend, source):
        """Raise ImportError if ``backend`` cannot be used in this environment."""
        if backend not in SUPPORTED_BACKENDS:
            raise ImportError(
                f"{source}, which {__package__} does not support. "
                f"Supported backends: {', '.join(SUPPORTED_BACKENDS)}. Please set "
                f"KERAS_BACKEND to one of them. For more information, see: {DOCS_URL}"
            )

        if backend == "numpy" and "jax" not in installed_backends:
            backend_status = (
                f"Installed backends: {', '.join(installed_backends)}."
                if installed_backends
                else "No ML backend (torch, tensorflow, jax) installed in current environment."
            )
            raise ImportError(
                f"{backend_status} {source}, but Keras' numpy "
                f"backend is not standalone: jax must be installed as well. Install it with "
                f"`pip install {__package__}[jax]` (GPU) or `pip install 'jax[cpu]'` "
                f"(CPU-only). For more information, see: {DOCS_URL}"
            )

        install_url = INSTALL_URLS.get(backend, "https://keras.io/getting_started/")

        if not installed_backends:
            raise ImportError(
                f"No ML backend (torch, tensorflow, jax) installed in current "
                f"environment. Please install at least one ML backend before importing "
                f"{__package__}. {source}, please install it first, see: "
                f"{install_url}. One simple alternative is to install with default "
                f"backend: `pip install {__package__}[jax]`. For more information, "
                f"see: {DOCS_URL}"
            )

        if backend not in usable_backends:
            raise ImportError(
                f"{source}, but this backend is not installed. "
                f"Installed backends: {', '.join(installed_backends)}. "
                f"Please either install '{backend}' (see: {install_url}) "
                f"or set KERAS_BACKEND to one of the installed backends "
                f"(e.g., export KERAS_BACKEND={installed_backends[0]}). "
                f"For more information, see: {DOCS_URL}"
            )

    def _active_keras_backend():
        """The backend of an already imported keras, or None."""
        keras = sys.modules.get("keras")
        if keras is None:
            return None
        try:
            return keras.backend.backend()
        except AttributeError:  # keras is still initialising
            return None

    def _export_backend(backend):
        """Export the backend so keras and subprocesses use the same one."""
        os.environ["KERAS_BACKEND"] = backend

    backend, origin, source = _select_backend()

    silence_help = "-h" in sys.argv[1:] or "--help" in sys.argv[1:]
    # Spawned workers re-import zea; parent_process() is not yet set at import time.
    # They inherit the exported backend, so a mismatch there is new and still warned.
    is_worker = multiprocessing.current_process().name != "MainProcess"

    # If keras was imported first, its backend is fixed: validate that one instead.
    active_backend = _active_keras_backend()
    if active_backend is None:
        _check_backend(backend, source)
    elif active_backend not in SUPPORTED_BACKENDS:
        raise ImportError(
            f"keras was imported before {__package__} and is using the "
            f"{active_backend!r} backend, which {__package__} does not support. "
            f"Supported backends: {', '.join(SUPPORTED_BACKENDS)}. For more "
            f"information, see: {DOCS_URL}"
        )
    elif active_backend != backend:
        _export_backend(active_backend)
        if not silence_help:
            log.warning(
                f"keras was imported before zea and is using the {active_backend!r} backend, "
                f"not {backend!r}. Continuing with {active_backend!r}; import zea, or set "
                f"KERAS_BACKEND, before importing keras."
            )
        return

    _export_backend(backend)

    if silence_help or is_worker:
        return

    # Warn when an unpinned choice could differ on another machine
    if origin != "env" and len(installed_backends) > 1:
        alternatives = ", ".join(b for b in installed_backends if b != backend)
        picked_by = " (from keras.json)" if origin == "keras.json" else ""
        log.warning(
            f"Using backend {backend!r}{picked_by}, but {alternatives} also installed. "
            f"Set KERAS_BACKEND to pin it."
        )
    else:
        log.info(f"Using backend {backend!r}")


if os.environ.get("READTHEDOCS") != "True":
    _bootstrap_backend()

del _bootstrap_backend

# Lazy public API, so ``import zea`` does not import keras and ``zea.init_device``
# can still set device env vars before the backend initialises.
# TODO: replace with ``lazy from ... import ...`` (PEP 810) once Python 3.15 is the minimum.
_LAZY_SUBMODULES = (
    "agent",
    "beamform",
    "data",
    "display",
    "func",
    "io_lib",
    "metrics",
    "models",
    "ops",
    "simulator",
    "simulator_time_domain",
    "utils",
    "visualize",
)

_LAZY_ATTRS = {
    "device": ("zea.backend", "device"),
    "Config": ("zea.config", "Config"),
    "Dataloader": ("zea.data.dataloader", "Dataloader"),
    "Dataset": ("zea.data.datasets", "Dataset"),
    "EXISTS": ("zea.data.datasets", "EXISTS"),
    "File": ("zea.data.file", "File"),
    "load_file": ("zea.data.file", "load_file"),
    "set_data_paths": ("zea.datapaths", "set_data_paths"),
    "init_device": ("zea.internal.device", "init_device"),
    "setup": ("zea.internal.setup_zea", "setup"),
    "setup_config": ("zea.internal.setup_zea", "setup_config"),
    "Pipeline": ("zea.ops", "Pipeline"),
    "Probe": ("zea.probes", "Probe"),
    "Parameters": ("zea.parameters", "Parameters"),
    # Deprecated alias for Parameters
    "Scan": ("zea.parameters", "Scan"),
}


def __getattr__(name):
    if name in _LAZY_ATTRS:
        module_name, attr_name = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_name), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRS) | set(_LAZY_SUBMODULES))
