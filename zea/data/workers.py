"""Run a Grain data pipeline in worker processes.

:class:`zea.Dataloader` does this for you with ``num_workers``. Use
:func:`prefetch_in_workers` directly for a pipeline you put together yourself, such as a
mix of several dataloaders.
"""

import functools
import multiprocessing
import os
import shutil
import signal
import threading
import time
from contextlib import contextmanager

import cloudpickle
import grain
import keras
import numpy as np
from keras import ops

from zea import log

#: Read threads and buffered elements per worker. Every worker has its own, and h5py
#: reads one chunk at a time per process, so these are much lower than without workers.
WORKER_NUM_THREADS = 2
WORKER_PREFETCH_BUFFER_SIZE = 4

#: How long to wait for the workers to start.
_START_TIMEOUT_S = 60

#: Index of this worker process, or None outside of :func:`prefetch_in_workers` workers.
_worker_index: int | None = None

#: ``os.environ`` belongs to the whole process, so only one iterator may change it at a time.
_environment_lock = threading.Lock()


def worker_index() -> int | None:
    """Index of the current worker process, or None if this is not a worker."""
    return _worker_index


def _init_worker(index: int, count: int, *, backend: str) -> None:
    """Remember which worker this is. Grain calls this before unpickling the pipeline."""
    global _worker_index
    _worker_index = index
    if index == 0 and keras.backend.backend() != backend:
        log.warning(
            f"Data loading workers use the {keras.backend.backend()!r} backend instead of "
            f"{backend!r}, because your script sets it on import. Move that line under "
            'if __name__ == "__main__": to let the workers use their own.'
        )


@contextmanager
def _worker_environment(backend: str):
    """Temporarily set the environment variables that spawned workers inherit.

    They have to be set before the process starts: a worker first imports the main
    script, which often imports keras and thereby fixes the backend.
    """
    env = {
        "KERAS_BACKEND": backend,
        # The main process holds the GPU; workers would run out of memory claiming it too.
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        # The workers are the parallelism, so more threads each only oversubscribes the CPU.
        "OMP_NUM_THREADS": "1",
        "TF_NUM_INTRAOP_THREADS": "1",
        "TF_NUM_INTEROP_THREADS": "1",
    }
    with _environment_lock:
        original = {name: os.environ.get(name) for name in env}
        os.environ.update(env)
        try:
            yield
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _tensors_to_numpy(element):
    """Turn the tensors of ``element`` into arrays, which can go through shared memory."""
    return keras.tree.map_structure(
        lambda leaf: ops.convert_to_numpy(leaf) if ops.is_tensor(leaf) else leaf, element
    )


def _release_shared_memory(element):
    """Copy the arrays of ``element`` out of shared memory, which frees it.

    Tensors made from these arrays can refer to the same memory, so keeping a few batches
    around would otherwise fill the shared memory and crash the workers.
    """
    return keras.tree.map_structure(
        lambda leaf: np.array(leaf) if isinstance(leaf, np.ndarray) else leaf, element
    )


def _grain_workers() -> set[int | None]:
    """Process ids of the Grain workers that this process has started."""
    return {
        process.pid
        for process in multiprocessing.active_children()
        if process.name.startswith("grain-process-prefetch")
    }


class _WorkerIterator(grain.DatasetIterator):
    """Restart workers in their own environment, and explain it when shared memory is full."""

    def __init__(self, parent: grain.DatasetIterator, num_workers: int, backend: str):
        super().__init__(parent)
        self._num_workers = num_workers
        self._backend = backend
        self._may_start_workers = 0

    def _next(self):
        if not self._may_start_workers:
            return next(self._parent)
        # Returns once the worker whose turn it is has started and yielded an element.
        with _worker_environment(self._backend):
            element = next(self._parent)
        self._may_start_workers -= 1
        return element

    def __next__(self):
        try:
            return self._next()
        except RuntimeError as error:
            # Writing to full shared memory kills the worker, so it cannot raise an error itself.
            if f"exit code {-signal.SIGBUS}." not in str(error):
                raise
            size = shutil.disk_usage("/dev/shm").total / 2**20
            raise RuntimeError(
                "A data loading worker was killed (SIGBUS), most likely because shared memory "
                f"is full: /dev/shm is {size:.0f} MB. In Docker, raise the limit with "
                "`docker run --shm-size=8g`, or add that option to `runArgs` in "
                "devcontainer.json. Otherwise use fewer workers, smaller batches, or "
                "num_workers=0."
            ) from error

    def get_state(self):
        return self._parent.get_state()

    def set_state(self, state):
        self._parent.set_state(state)
        # Grain now starts missing workers when it is their turn, one per element.
        self._may_start_workers = self._num_workers


class _WorkerIterDataset(grain.IterDataset):
    """Start the workers of an ``mp_prefetch`` dataset in their own environment."""

    def __init__(self, parent: grain.IterDataset, num_workers: int, backend: str):
        super().__init__(parent)
        self._num_workers = num_workers
        self._backend = backend

    def __iter__(self) -> grain.DatasetIterator:
        # Grain pickles in a background thread, where an error would only show up later.
        cloudpickle.dumps(self._parent)

        iterator = self._parent.__iter__()
        with _worker_environment(self._backend):
            running = _grain_workers()
            iterator.start_prefetch()
            # Grain starts the workers from background threads too, so wait for them before
            # restoring the environment. Count workers that already stopped as started:
            # iterating raises their error.
            started = set()
            deadline = time.monotonic() + _START_TIMEOUT_S
            while len(started := started | (_grain_workers() - running)) < self._num_workers:
                if time.monotonic() > deadline:
                    # A worker that starts later would not get the right environment.
                    iterator.close()
                    raise RuntimeError(
                        f"Only {len(started)} of {self._num_workers} data loading workers "
                        f"started within {_START_TIMEOUT_S} s. Look for errors of the workers "
                        "in the output above, or use fewer workers."
                    )
                time.sleep(0.01)
        return _WorkerIterator(iterator, self._num_workers, self._backend)


def prefetch_in_workers(
    dataset: grain.MapDataset | grain.IterDataset,
    num_workers: int,
    *,
    worker_backend: str | None = None,
    num_threads: int = WORKER_NUM_THREADS,
    prefetch_buffer_size: int = WORKER_PREFETCH_BUFFER_SIZE,
) -> grain.IterDataset:
    """Run a Grain pipeline in worker processes.

    The elements of a ``grain.MapDataset`` keep their order.

    Threads share Python's interpreter lock and h5py's read lock, processes do not. This
    helps when loading is slower than the training step and takes CPU time (decompressing,
    resizing, augmenting). Starting the workers takes several seconds, every time the
    result is iterated.

    Workers run on the CPU, with one compute thread each. They yield numpy arrays, also if
    ``dataset`` yields tensors. Convert those to tensors afterwards, in the main process.

    .. important::

        Workers import your main script again, so put the code that starts them under
        ``if __name__ == "__main__":``. That includes lines that set ``KERAS_BACKEND`` or
        ``CUDA_VISIBLE_DEVICES``, which would otherwise override the environment of the workers.

    .. note::

        Batches travel through shared memory, up to about four per worker at a time. Docker
        limits that to 64 MB, and iterating raises an error when it is full. Raise the limit
        with ``docker run --shm-size=8g``.

    .. note::

        Workers divide the elements of the last ``grain.MapDataset`` in the pipeline. Batching
        or filtering a ``grain.IterDataset`` happens per worker, so the result then depends on
        ``num_workers``. Do that on the ``grain.MapDataset``, or after this function, instead.

    .. note::

        Each worker has its own copy of the pipeline, so a Keras layer with a fixed ``seed``
        that you map yourself draws the same random numbers in every worker. The
        ``augmentation`` of a :class:`zea.Dataloader` does not have this problem.

    Args:
        dataset: The pipeline to run in the workers. It must be picklable.
        num_workers: Number of worker processes. ``0`` runs the pipeline in this process.
        worker_backend: Keras backend of the workers. Default is ``None``: the current
            backend, or ``"numpy"`` if that is ``"jax"``, which is slow in workers.
        num_threads: Read threads per worker. Only used if ``dataset`` is a
            ``grain.MapDataset``.
        prefetch_buffer_size: Elements that each worker buffers. Only used if ``dataset`` is
            a ``grain.MapDataset``.

    Returns:
        grain.IterDataset: Yields the elements of ``dataset``, see the note on batching.

    Example:
        .. code-block:: python

            import grain
            from zea import Dataloader
            from zea.data import prefetch_in_workers

            if __name__ == "__main__":
                kwargs = dict(key="data/image/values", batch_size=None, convert_to_tensor=False)
                mixed = grain.MapDataset.mix(
                    [Dataloader(path, **kwargs).dataset for path in ("/data/a", "/data/b")]
                )
                for batch in prefetch_in_workers(mixed.batch(16), num_workers=4):
                    ...
    """
    if num_workers < 0:
        raise ValueError(f"num_workers must be 0 or more, got {num_workers}.")
    if isinstance(dataset, grain.MapDataset):
        dataset = dataset.to_iter_dataset(
            grain.ReadOptions(num_threads=num_threads, prefetch_buffer_size=prefetch_buffer_size)
        )
    if num_workers == 0:
        return dataset

    if worker_backend is None:
        backend = keras.backend.backend()
        worker_backend = "numpy" if backend == "jax" else backend

    dataset = dataset.map(_tensors_to_numpy)
    dataset = dataset.mp_prefetch(
        grain.MultiprocessingOptions(num_workers=num_workers),
        worker_init_fn=functools.partial(_init_worker, backend=worker_backend),
    )
    dataset = _WorkerIterDataset(dataset, num_workers, worker_backend)
    return dataset.map(_release_shared_memory)
