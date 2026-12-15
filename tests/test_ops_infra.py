"""Tests for the Operation and Pipeline classes in ops.py"""

import copy
import inspect
import json
import pickle
import subprocess
import sys
import textwrap

import keras
import numpy as np
import pytest

from zea import beamform, func, ops
from zea.beamform import compute_t0_delays_planewave
from zea.config import Config
from zea.internal.core import DEFAULT_DYNAMIC_RANGE, DataTypes
from zea.internal.registry import ops_registry
from zea.ops.keras_ops import Squeeze
from zea.ops.pipeline import (
    DEFAULT_PATCH_SIZE,
    MAX_SAFE_PATCH_SIZE,
    Beamform,
    Map,
    PatchedGrid,
    Pipeline,
    pipeline_from_config,
    pipeline_from_json,
    pipeline_to_yaml,
)
from zea.parameters import Parameters
from zea.probes import Probe

from . import DEFAULT_TEST_SEED, run_in_backend
from .backend_utils import format_backend_skip_reason, missing_required_backends

"""Some operations for testing"""


@ops_registry("multiply")
class MultiplyOperation(ops.Operation):
    """Multiply Operation for testing purposes."""

    def __init__(self, useless_parameter: int = None, **kwargs):
        super().__init__(**kwargs)
        self.useless_parameter = useless_parameter

    def call(self, x, y):
        """
        Multiplies the input x by the specified factor.
        """

        return {"x": keras.ops.multiply(x, y)}


@ops_registry("add")
class AddOperation(ops.Operation):
    """Add Operation for testing purposes."""

    def call(self, x, y):
        """
        Adds the result from MultiplyOperation with y.
        """
        # print(f"Processing AddOperation: result={result}, y={y}")
        return {"z": keras.ops.add(x, y)}


@ops_registry("add_transmits")
class AddTransmitsOperation(ops.Operation):
    """Add Transmits Operation for testing purposes."""

    def call(self, x, n_tx):
        return {"z": keras.ops.add(x, n_tx)}


@ops_registry("sum_flatgrid")
class SumFlatgridOperation(ops.Operation):
    """Reduces `flatgrid` per pixel, so PatchedGrid has something to map over."""

    def call(self, flatgrid):
        return {"data": keras.ops.sum(flatgrid, axis=-1)}


@ops_registry("large_matrix_multiplication")
class LargeMatrixMultiplicationOperation(ops.Operation):
    """Large Matrix Multiplication Operation for testing purposes."""

    def call(self, matrix_a, matrix_b):
        """
        Performs large matrix multiplication using Keras ops.
        """
        # print("Processing LargeMatrixMultiplicationOperation...")
        # Perform matrix multiplication
        result = keras.ops.matmul(matrix_a, matrix_b)
        result2 = keras.ops.matmul(result, matrix_a)
        result3 = keras.ops.matmul(result2, matrix_b)
        return {"matrix_result": result3}


@ops_registry("elementwise_matrix_operation")
class ElementwiseMatrixOperation(ops.Operation):
    """Elementwise Matrix Operation for testing purposes."""

    def call(self, matrix, scalar):
        """
        Performs elementwise operations on a matrix (adds and multiplies by scalar).
        """
        # print("Processing ElementwiseMatrixOperation...")
        # Perform elementwise addition and multiplication
        result = keras.ops.add(matrix, scalar)
        result = keras.ops.multiply(result, scalar)
        return {"elementwise_result": result}


@pytest.fixture
def test_operation():
    """Returns a MultiplyOperation instance."""
    return AddOperation(cache_inputs=True, cache_outputs=True, jit_compile=False)


@pytest.fixture
def pipeline_config():
    """Returns a test pipeline configuration."""
    return {
        "pipeline": {
            "operations": [
                {"name": "multiply", "params": {}},
                {"name": "add", "params": {}},
            ]
        }
    }


@pytest.fixture
def pipeline_config_with_params():
    """Returns a test pipeline configuration with parameters."""
    return {
        "pipeline": {
            "operations": [
                {"name": "multiply", "params": {"useless_parameter": 10}},
                {"name": "add"},
            ]
        }
    }


@pytest.fixture
def default_pipeline_config():
    """Config for default pipeline"""
    return {
        "pipeline": {
            "operations": [
                {"name": "simulate_rf"},
                {"name": "demodulate"},
                {"name": "tof_correction"},
                {"name": "pfield_weighting"},
                {"name": "delay_and_sum"},
                {"name": "reshape_grid"},
                {"name": "envelope_detect"},
                {"name": "normalize"},
                {"name": "log_compress"},
            ]
        }
    }


@pytest.fixture
def patched_pipeline_config():
    """Config for patch-wise default pipeline"""
    return {
        "pipeline": {
            "operations": [
                {"name": "simulate_rf"},
                {"name": "demodulate"},
                {
                    "name": "beamform",
                    "params": {
                        "beamformer": "delay_and_sum",
                        "num_patches": 15,
                        "enable_pfield": True,
                    },
                },
                {"name": "envelope_detect"},
                {"name": "normalize"},
                {"name": "log_compress"},
            ]
        }
    }


@pytest.fixture
def default_pipeline():
    """Returns a default pipeline for ultrasound simulation."""
    pipeline = ops.Pipeline.from_default(num_patches=1, jit_options=None)
    pipeline.prepend(ops.Simulate())
    pipeline.append(ops.Normalize(input_range=DEFAULT_DYNAMIC_RANGE, output_range=(0, 255)))
    return pipeline


@pytest.fixture
def patched_pipeline():
    """Returns a pipeline for ultrasound simulation where the beamforming happens patch-wise."""
    pipeline = ops.Pipeline.from_default(jit_options=None)
    pipeline.prepend(ops.Simulate())
    pipeline.append(ops.Normalize(input_range=DEFAULT_DYNAMIC_RANGE, output_range=(0, 255)))
    return pipeline


def test_pipeline_modification():
    """Tests if modifying the pipeline updates callable layers correctly."""
    # set timed to True to ensure _callable_layers is used
    # basically this makes sure that the pipeline is reinitialized
    pipeline = ops.Pipeline.from_default(jit_options=None, with_batch_dim=False, timed=True)
    pipeline.prepend(ops.Simulate())
    assert len(pipeline._callable_layers) == len(pipeline.operations)
    pipeline.append(ops.Normalize())
    assert len(pipeline._callable_layers) == len(pipeline.operations)
    pipeline.insert(2, ops.Identity())
    assert len(pipeline._callable_layers) == len(pipeline.operations)


def test_operation_initialization(test_operation):
    """Tests initialization of an Operation."""
    assert test_operation.cache_inputs is True
    assert test_operation.cache_outputs is True
    assert test_operation._jit_compile is False
    assert test_operation._input_cache == {}
    assert test_operation._output_cache == {}


@pytest.mark.parametrize("jit_compile", [True, False])
def test_operation_input_validation(test_operation, jit_compile):
    """Tests input validation and handling of unexpected keys."""
    test_operation.set_jit(jit_compile)
    outputs = test_operation(x=5, y=3, other=10)
    assert outputs["other"] == 10
    assert outputs["z"] == 8


@pytest.mark.parametrize("jit_compile", [True, False])
def test_operation_output_caching(test_operation, jit_compile):
    """Tests output caching behavior."""
    test_operation.set_jit(jit_compile)
    output1 = test_operation(x=5, y=3)
    output2 = test_operation(x=5, y=3)
    assert output1 == output2
    output3 = test_operation(x=5, y=4)
    assert output1 != output3


@pytest.mark.parametrize("jit_compile", [True, False])
def test_operation_input_caching(test_operation, jit_compile):
    """Tests input caching behavior."""
    test_operation.set_jit(jit_compile)
    test_operation.set_input_cache(input_cache={"x": 10})
    result = test_operation(y=5)
    assert result["z"] == 15


def test_operation_jit_compilation():
    """Ensures JIT compilation works."""
    op = AddOperation(jit_compile=True)
    assert callable(op.call)


def test_operation_cache_persistence():
    """Tests persistence of output cache."""
    op = AddOperation(cache_outputs=True)
    result1 = op(x=5, y=3)
    assert result1["z"] == 8
    assert len(op._output_cache) == 1
    result2 = op(x=5, y=3)
    assert result2 == result1
    assert len(op._output_cache) == 1


def test_string_representation(verbose=False):
    """Print the string representation of the Pipeline"""
    operations = [MultiplyOperation(), AddOperation()]
    pipeline = ops.Pipeline(operations=operations)
    if verbose:
        print(str(pipeline))
    assert str(pipeline) == "MultiplyOperation -> AddOperation"


"""Pipeline Class Tests"""


def test_pipeline_operations_int_indexing_unchanged():
    """Existing integer indexing on pipeline.operations is unaffected."""
    m_op = MultiplyOperation()
    a_op = AddOperation()
    pipeline = ops.Pipeline(operations=[m_op, a_op], jit_options=None)

    assert pipeline.operations[0] is m_op
    assert pipeline.operations[-1] is a_op


def test_pipeline_operations_is_plain_list():
    """pipeline.operations is a plain list; string lookup goes via pipeline[key]."""
    from zea.internal.ops_list import OperationList

    pipeline = ops.Pipeline(operations=[MultiplyOperation()], jit_options=None)
    assert isinstance(pipeline.operations, list)
    assert not isinstance(pipeline.operations, OperationList)


def test_pipeline_getitem_by_name():
    """pipeline[name] looks up an operation by registry name."""
    m_op = MultiplyOperation()
    a_op = AddOperation()
    pipeline = ops.Pipeline(operations=[m_op, a_op], jit_options=None)

    assert pipeline["multiply"] is m_op
    assert pipeline["add"] is a_op


def test_pipeline_getitem_not_found():
    """KeyError lists available names when the name is not found."""
    pipeline = ops.Pipeline(operations=[MultiplyOperation()], jit_options=None)

    with pytest.raises(KeyError, match="Available"):
        pipeline["nonexistent"]


def test_pipeline_getitem_close_match():
    """KeyError suggests a close match when the name is slightly wrong."""
    pipeline = ops.Pipeline(operations=[MultiplyOperation()], jit_options=None)

    with pytest.raises(KeyError, match="multiply"):
        pipeline["multipy"]  # intentional typo


def test_pipeline_getitem_duplicate_raises():
    """Ambiguous bare name raises with numbered hints when duplicates exist."""
    pipeline = ops.Pipeline(
        operations=[MultiplyOperation(), MultiplyOperation()],
        jit_options=None,
        validate=False,
    )

    with pytest.raises(KeyError, match="multiply_0"):
        pipeline["multiply"]


def test_pipeline_getitem_numbered_suffix():
    """Numbered suffix 'name_N' resolves to the Nth duplicate."""
    m0 = MultiplyOperation()
    m1 = MultiplyOperation()
    pipeline = ops.Pipeline(operations=[m0, m1], jit_options=None, validate=False)

    assert pipeline["multiply_0"] is m0
    assert pipeline["multiply_1"] is m1


def test_pipeline_getitem_numbered_out_of_range():
    """Numbered index beyond available matches raises a KeyError."""
    pipeline = ops.Pipeline(operations=[MultiplyOperation()], jit_options=None)

    with pytest.raises(KeyError, match="out of range"):
        pipeline["multiply_5"]


def test_pipeline_keys():
    """pipeline.keys() returns the list of indexable string names."""
    pipeline = ops.Pipeline(operations=[MultiplyOperation(), AddOperation()], jit_options=None)

    assert pipeline.keys() == ["multiply", "add"]


def test_pipeline_dotted_registry_name():
    """Operations with dotted registry names (e.g. keras built-ins) are reachable
    by their short last-component name."""
    from zea.ops.keras_ops import Cast
    from zea.ops.pipeline import Pipeline

    pipeline = Pipeline([Cast(dtype="float32")])
    # Cast is registered as "keras.ops.cast" but must be addressable as "cast"
    assert isinstance(pipeline["cast"], Cast)
    assert "cast" in pipeline.keys()


def test_pipeline_initialization():
    """Tests initialization of a Pipeline."""
    operations = [MultiplyOperation(), AddOperation()]
    pipeline = ops.Pipeline(operations=operations)
    assert len(pipeline.operations) == 2
    assert isinstance(pipeline.operations[0], MultiplyOperation)
    assert isinstance(pipeline.operations[1], AddOperation)


def test_pipeline_call():
    """Tests the call method of the Pipeline."""
    operations = [MultiplyOperation(), AddOperation()]
    pipeline = ops.Pipeline(operations=operations)
    result = pipeline(x=2, y=3)
    assert result["z"] == 9  # (2 * 3) + 3


def test_pipeline_with_large_matrix_multiplication():
    """Tests the Pipeline with a large matrix multiplication operation."""
    operations = [LargeMatrixMultiplicationOperation()]
    pipeline = ops.Pipeline(operations=operations)
    matrix_a = keras.random.normal(shape=(512, 512))
    matrix_b = keras.random.normal(shape=(512, 512))
    result = pipeline(matrix_a=matrix_a, matrix_b=matrix_b)
    assert result["matrix_result"].shape == (512, 512)


def test_pipeline_with_elementwise_operation():
    """Tests the Pipeline with an elementwise matrix operation."""
    operations = [ElementwiseMatrixOperation()]
    pipeline = ops.Pipeline(operations=operations)
    matrix = keras.random.normal(shape=(512, 512))
    scalar = 2
    result = pipeline(matrix=matrix, scalar=scalar)
    assert result["elementwise_result"].shape == (512, 512)


def test_pipeline_jit_options():
    """Tests the JIT options for the Pipeline."""
    operations = [MultiplyOperation(), AddOperation()]

    pipeline = ops.Pipeline(operations=operations, jit_options="pipeline")
    # Pipeline itself is JIT-compiled; individual ops are not (they run inside the outer JIT)
    assert pipeline._call_pipeline is not pipeline.call
    for operation in pipeline.operations:
        assert operation._jit_compile is False

    pipeline = ops.Pipeline(operations=operations, jit_options="ops")
    # Pipeline itself is not JIT-compiled; each op is
    assert pipeline._call_pipeline.__func__ is pipeline.call.__func__
    for operation in pipeline.operations:
        assert operation._jit_compile is True

    pipeline = ops.Pipeline(operations=operations, jit_options=None)
    # Nothing is JIT-compiled
    assert pipeline._call_pipeline.__func__ is pipeline.call.__func__
    for operation in pipeline.operations:
        assert operation._jit_compile is False


def test_pipeline_jit_options_pipeline_does_not_jit_nested_map():
    """jit_options='pipeline' should JIT only the parent pipeline, not nested pipelines like Map."""
    inner_map = Map(
        operations=[AddOperation()],
        argnames="x",
        jit_options=None,
    )
    pipeline = ops.Pipeline(
        operations=[MultiplyOperation(), inner_map],
        jit_options="pipeline",
    )

    # Parent pipeline should be JIT-compiled (its call wrapper is replaced by a jitted function)
    assert pipeline._call_pipeline is not pipeline.call

    # Nested Map should NOT be independently JIT-compiled; its jit_options must remain None
    assert inner_map.jit_options is None
    # _jittable_call must be the unwrapped method, not a jit-compiled callable
    assert inner_map._jittable_call.__func__ is inner_map.jittable_call.__func__


def _subprocess_map_without_jit_loops(backend):  # pragma: no cover
    """Check that a jit_options=None Map loops eagerly, and never unrolls inside an outer jit."""
    import logging
    import os

    os.environ["KERAS_BACKEND"] = backend

    import keras
    import numpy as np

    from zea import ops
    from zea.ops import Map

    class CountCalls(ops.Operation):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.calls = 0

        def call(self, data):
            self.calls += 1
            return {"data": keras.ops.multiply(data, 2.0)}

    if backend == "jax":
        import jax

        outer_jits = {
            "jit": lambda fn, data: jax.jit(fn)(data),
            # The data is a constant inside the trace, not a tracer
            "jit, closed over": lambda fn, data: jax.jit(lambda: fn(jax.numpy.asarray(data)))(),
        }
    else:
        import tensorflow as tf

        outer_jits = {
            "tf.function": lambda fn, data: tf.function(fn)(data),
            "tf.function, closed over": lambda fn, data: tf.function(
                lambda: fn(tf.constant(data))
            )(),
        }

    def run(outer_jit, n, with_batch_dim, calls=1):
        counter = CountCalls()
        mapped = Map(
            operations=[counter],
            argnames="data",
            batch_size=2,
            jit_options=None,
            with_batch_dim=with_batch_dim,
        )
        data = np.arange(n * 2 * n, dtype="float32").reshape(n, 2 * n)  # n frames of n patches
        if not with_batch_dim:
            data = data[0]
        fn = lambda x: mapped(data=x)["data"]  # noqa: E731
        for _ in range(calls):
            out = outer_jit(fn, data) if outer_jit else fn(data)
            np.testing.assert_allclose(keras.ops.convert_to_numpy(out), 2 * data)
        return counter.calls

    for with_batch_dim in (True, False):
        frames = 3 if with_batch_dim else 1
        # Eager: called once per frame and patch (plus TensorFlow's one call per map to infer
        # the output signature)
        assert run(None, 3, with_batch_dim) >= frames * 3, with_batch_dim
        for name, outer_jit in outer_jits.items():
            # Traced once (twice per loop on TensorFlow), however many frames and patches
            calls = [run(outer_jit, n, with_batch_dim) for n in (3, 5)]
            assert calls[0] == calls[1] <= 4, (name, with_batch_dim, calls)

    if backend == "jax":
        # Outside a jit, the eager loops compile nothing after the first call
        compiles = []

        class CountCompiles(logging.Handler):
            def emit(self, record):
                if "Compiling" in record.getMessage():
                    compiles.append(record.getMessage())

        jax.config.update("jax_log_compiles", True)
        logger = logging.getLogger("jax")
        logger.addHandler(CountCompiles())
        logger.setLevel(logging.WARNING)
        run(None, 3, True)
        compiles.clear()
        run(None, 3, True, calls=2)
        assert not compiles, compiles


@pytest.mark.parametrize("backend", ["jax", "tensorflow"])
def test_map_without_jit_loops_eagerly_unless_traced(backend):
    """A Map with jit_options=None loops in Python, but not inside a jit set up elsewhere.

    Runs in a subprocess, as `run_in_backend` disables jit.
    """
    missing = missing_required_backends([backend])
    if missing:
        pytest.skip(format_backend_skip_reason(missing))

    code = textwrap.dedent(inspect.getsource(_subprocess_map_without_jit_loops))
    code += f"\n_subprocess_map_without_jit_loops({backend!r})\n"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, (
        f"The Map looped wrongly on {backend}.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_inside_outer_jit_propagates_transitively():
    """jit_options='pipeline' must mark every descendant (any depth) as inside the outer JIT."""
    leaf_op = AddOperation()
    deep_map = Map(operations=[leaf_op], argnames="x", chunks=2, jit_options=None)
    middle = ops.Pipeline(operations=[deep_map], jit_options=None)
    root = ops.Pipeline(operations=[MultiplyOperation(), middle], jit_options="pipeline")

    # The nested pipeline, the Map two levels down, and the Map's inner op must all
    # know they run inside the root's JIT trace.
    assert root.jit_options == "pipeline"
    assert middle._inside_outer_jit is True
    assert middle.jit_options is None  # forced off: it must not self-JIT inside the outer trace
    assert deep_map._inside_outer_jit is True
    assert leaf_op._inside_outer_jit is True
    assert leaf_op._is_jitted is True


@pytest.mark.parametrize("jit_options", [None, "ops", "pipeline"])
@pytest.mark.parametrize(
    "copy_fn",
    [copy.deepcopy, lambda pipeline: pickle.loads(pickle.dumps(pipeline))],
    ids=["deepcopy", "pickle"],
)
def test_pipeline_copy(jit_options, copy_fn):
    """Copied pipelines keep their JIT settings and have their own operations."""
    pipeline = ops.Pipeline([MultiplyOperation(), AddOperation()], jit_options=jit_options)
    copied = copy_fn(pipeline)

    assert copied(x=2, y=3)["z"] == 9
    assert copied.jit_options == jit_options
    for operation, copied_operation in zip(pipeline.operations, copied.operations):
        assert copied_operation is not operation
        assert copied_operation.jit_compile == operation.jit_compile


@pytest.mark.parametrize(
    "jit_options, num_patches, timed",
    [("ops", 4, False), ("pipeline", 4, False), ("ops", 1, True), (None, 4, True)],
    ids=["ops", "pipeline", "timed-ops-1-patch", "timed-nojit"],
)
@pytest.mark.parametrize(
    "copy_fn",
    [copy.deepcopy, lambda pipeline: pickle.loads(pickle.dumps(pipeline))],
    ids=["deepcopy", "pickle"],
)
def test_patched_grid_pipeline_copy(jit_options, num_patches, timed, copy_fn):
    """Copies of a used pipeline holding a PatchedGrid (a Map) give the same output
    and run their own callables, not the original's."""
    patched_grid = PatchedGrid(
        operations=[SumFlatgridOperation()], num_patches=num_patches, with_batch_dim=False
    )
    pipeline = ops.Pipeline(
        [patched_grid], jit_options=jit_options, timed=timed, with_batch_dim=False
    )
    flatgrid = np.arange(64 * 3, dtype="float32").reshape(64, 3)

    def n_timings(p):
        return sum(len(times) for times in p.timer.timings.values())

    expected = pipeline(flatgrid=flatgrid)["data"]  # compiled callables exist now
    copied = copy_fn(pipeline)
    original_timings = n_timings(pipeline) if timed else None

    np.testing.assert_allclose(copied(flatgrid=flatgrid)["data"], expected)
    assert copied.jit_options == jit_options
    copied_grid = copied.operations[0]
    assert copied_grid.jit_options == patched_grid.jit_options

    # The output alone cannot tell, so check that the (compiled) callables are bound to
    # the copy: calling the original's would give the same result.
    def owner(fn):
        return getattr(getattr(fn, "__wrapped__", fn), "__self__", None)

    assert owner(copied._call_pipeline) is copied
    assert owner(copied_grid._jittable_call) is copied_grid
    if timed:
        # The copy keeps the original's timings and adds its own run, in its own timer
        assert n_timings(pipeline) == original_timings
        assert n_timings(copied) == 2 * original_timings
    else:
        assert copied._callable_layers[0] is copied_grid
    if timed:
        assert copied.timer is not pipeline.timer
        assert copied.timer.timings


def test_admire_pickle_drops_fit_cache():
    """ADMIRE pickles after a call, although its fit cache holds a compiled closure."""
    operation = ops.ADMIRE(n_elements=8)

    def fit(data):
        return data

    operation._fit_cache = {"key": lambda data: fit(data)}
    copied = pickle.loads(pickle.dumps(operation))
    assert copied._fit_cache == {}
    assert copied.n_elements == 8


def test_invalid_jit_options_raises():
    """Invalid jit_options must raise ValueError in Pipeline and Map, at init and on set."""
    with pytest.raises(ValueError, match="jit_options must be"):
        ops.Pipeline([AddOperation()], jit_options="bogus")

    with pytest.raises(ValueError, match="jit_options must be"):
        Map([AddOperation()], argnames="x", jit_options="bogus")

    pipeline = ops.Pipeline([AddOperation()], jit_options=None)
    with pytest.raises(ValueError, match="jit_options must be"):
        pipeline.jit_options = "bogus"

    mapped = Map([AddOperation()], argnames="x", jit_options=None)
    with pytest.raises(ValueError, match="jit_options must be"):
        mapped.jit_options = "bogus"


def test_map_configures_jit_on_nested_pipeline():
    """A nested Pipeline inside a Map must be forced to None and marked inside the outer JIT."""
    inner = ops.Pipeline([AddOperation()], jit_options="ops")
    Map([inner], argnames="x", jit_options="ops")

    # Map owns the JIT scope: its nested pipeline must not self-JIT and runs inside Map's trace.
    assert inner.jit_options is None
    assert inner._inside_outer_jit is True


@pytest.fixture
def jit_kwargs_of(monkeypatch):
    """Record the kwargs ops and pipelines pass to ``jit``; returns a lookup by owner."""
    import zea.ops.base
    import zea.ops.pipeline

    recorded = {}

    def record(func, **kwargs):
        recorded[id(func.__self__)] = kwargs  # operations are unhashable
        return func

    monkeypatch.setattr(zea.ops.base, "jit", record)
    monkeypatch.setattr(zea.ops.pipeline, "jit", record)
    return lambda owner: recorded[id(owner)]


def test_tof_correction_compiler_options_reach_enclosing_jit(jit_kwargs_of):
    """TOFCorrection's compiler options apply to every function compiled around it,
    and to nothing else."""
    flag = "xla_gpu_experimental_enable_fusion_autotuner"

    pipeline = ops.Pipeline.from_default(jit_options="ops")
    patched_grid = pipeline["beamform"].operations[0]
    assert isinstance(patched_grid, PatchedGrid)
    assert jit_kwargs_of(patched_grid)["default_compiler_options"] == {flag: False}
    assert jit_kwargs_of(pipeline["envelope_detect"])["default_compiler_options"] == {}
    assert pipeline.compiler_options == {flag: False}

    whole = ops.Pipeline.from_default(jit_options="pipeline")
    assert jit_kwargs_of(whole)["default_compiler_options"] == {flag: False}

    unpatched = ops.Pipeline.from_default(num_patches=1, jit_options="ops")
    tof = unpatched["beamform"].operations[0]
    assert isinstance(tof, ops.TOFCorrection)
    assert jit_kwargs_of(tof)["default_compiler_options"] == {flag: False}

    assert ops.Pipeline([AddOperation()]).compiler_options == {}


def test_prepare_parameters_rejects_non_parameters():
    """prepare_parameters must reject anything that is not a zea.Parameters instance."""
    pipeline = ops.Pipeline([AddOperation()], jit_options=None)
    with pytest.raises(TypeError, match="Expected an instance of"):
        pipeline.prepare_parameters({"not": "parameters"})


def test_make_operation_chain_passthrough_and_bad_type():
    """make_operation_chain keeps pre-built instances as-is and rejects unsupported types."""
    from zea.ops.pipeline import make_operation_chain

    op = AddOperation()
    inner_pipeline = ops.Pipeline([MultiplyOperation()], jit_options=None)

    # Pre-instantiated Operation and Pipeline objects are passed through unchanged.
    chain = make_operation_chain([op, inner_pipeline, "add"])
    assert chain[0] is op
    assert chain[1] is inner_pipeline
    assert isinstance(chain[2], AddOperation)

    # An unsupported entry type raises TypeError.
    with pytest.raises(TypeError, match="should be a string"):
        make_operation_chain([12345])


def test_scan_convert_guard_fires_inside_outer_jit():
    """ScanConvert must demand explicit coordinates whenever it runs inside a JIT trace."""
    img = keras.ops.ones((4, 8), dtype="float32")

    # jit_options='pipeline': the op does not self-JIT but runs inside the outer trace.
    scan_op = ops.ScanConvert(order=1, with_batch_dim=False)
    ops.Pipeline(operations=[scan_op], jit_options="pipeline", validate=False)
    assert scan_op._is_jitted is True
    with pytest.raises(ValueError, match="coordinates must be provided"):
        scan_op(data=img, rlims=(0.0, 1.0), lateral_angle_limits=(-0.5, 0.5))

    # Eager (no JIT anywhere): coordinates are computed on the fly, no error.
    eager_op = ops.ScanConvert(order=1, jit_compile=False, with_batch_dim=False)
    assert eager_op._is_jitted is False
    out = eager_op(data=img, rlims=(0.0, 1.0), lateral_angle_limits=(-0.5, 0.5))
    assert "data" in out


@pytest.mark.parametrize("old", ["theta_range", "polar_limits"])
def test_scan_convert_deprecated_inputs_override_the_current_names(old):
    """A deprecated input (old config) overrides the derived current name."""
    img = keras.ops.ones((4, 8), dtype="float32")
    scan_op = ops.ScanConvert(order=1, jit_compile=False, with_batch_dim=False)
    out = scan_op(
        data=img, rlims=(0.0, 1.0), lateral_angle_limits=(-0.3, 0.3), **{old: (-0.5, 0.5)}
    )
    np.testing.assert_allclose(out["lateral_angle_limits"], (-0.5, 0.5))


def test_pipeline_set_params():
    """Tests setting parameters for the Pipeline."""
    operations = [MultiplyOperation(), AddOperation()]
    pipeline = ops.Pipeline(operations=operations)
    pipeline.set_params(x=5, y=3)
    params = pipeline.get_params()
    assert params["x"] == 5
    assert params["y"] == 3


def test_pipeline_get_params_per_operation():
    """Tests getting parameters per operation in the Pipeline."""
    operations = [MultiplyOperation(), AddOperation()]
    pipeline = ops.Pipeline(operations=operations)
    pipeline.set_params(x=5, y=3)
    params = pipeline.get_params(per_operation=True)
    assert params[0]["x"] == 5
    assert params[1]["y"] == 3


def test_nested_pipeline_set_params():
    """set_params must propagate into nested Pipeline operations."""
    inner = ops.Pipeline([MultiplyOperation(), AddOperation()], jit_options=None)
    outer = ops.Pipeline([inner, AddTransmitsOperation()], jit_options=None)

    outer.set_params(x=5, y=3, n_tx=10)

    # Inner operations must have received their params
    assert inner.operations[0]._input_cache.get("x") == 5
    assert inner.operations[1]._input_cache.get("y") == 3
    # Outer-level operation must have received its param
    assert outer.operations[1]._input_cache.get("n_tx") == 10


def test_nested_pipeline_get_params():
    """get_params must collect parameters from nested Pipeline operations."""
    inner = ops.Pipeline([MultiplyOperation(), AddOperation()], jit_options=None)
    outer = ops.Pipeline([inner, AddTransmitsOperation()], jit_options=None)

    outer.set_params(x=5, y=3, n_tx=10)

    flat = outer.get_params()
    assert flat["x"] == 5
    assert flat["y"] == 3
    assert flat["n_tx"] == 10

    per_op = outer.get_params(per_operation=True)
    # inner contributes 2 dicts (one per inner operation), outer adds 1
    assert len(per_op) == 3
    assert per_op[0].get("x") == 5
    assert per_op[1].get("y") == 3
    assert per_op[2].get("n_tx") == 10


def test_pipeline_validation():
    """Tests the validation of the Pipeline."""
    operations = [
        MultiplyOperation(output_data_type=DataTypes.RAW_DATA),
        AddOperation(input_data_type=DataTypes.RAW_DATA),
    ]
    _ = ops.Pipeline(operations=operations)

    operations = [
        MultiplyOperation(output_data_type=DataTypes.RAW_DATA),
        AddOperation(input_data_type=DataTypes.IMAGE),
    ]
    with pytest.raises(ValueError):
        _ = ops.Pipeline(operations=operations)


def test_beamform_pfield_and_aligned_apodization_mutually_exclusive():
    """Beamform should reject enabling both pfield weighting and aligned (compounding)
    apodization, since both weight the transmit axis."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        Beamform(enable_pfield=True, enable_aligned_apodization=True)

    # Either one alone (or neither) is fine.
    Beamform(enable_pfield=True, enable_aligned_apodization=False)
    Beamform(enable_pfield=False, enable_aligned_apodization=True)
    Beamform(enable_pfield=False, enable_aligned_apodization=False)


def test_beamform_receive_apodization_is_independent():
    """The custom (per-element) receive apodization is orthogonal to pfield /
    aligned apodization and can be combined with either."""
    Beamform(enable_pfield=True, enable_receive_apodization=True)
    Beamform(enable_aligned_apodization=True, enable_receive_apodization=True)
    Beamform(enable_receive_apodization=True)


def test_pipeline_with_parameters():
    """Tests the Pipeline with a Parameters object as input.

    ``prepare_parameters`` only converts the keys a pipeline ``needs`` (plus any
    manually supplied params), so parameters that no operation requires are not
    forwarded.
    """

    parameters = Parameters(
        n_tx=128,
        n_ax=256,
        n_el=128,
        n_ch=2,
        center_frequency=5.0,
        sampling_frequency=5.0,
        xlims=(-2e-3, 2e-3),
        probe_geometry=np.zeros((128, 3)),
    )

    operations = [MultiplyOperation(), AddOperation()]
    pipeline = ops.Pipeline(operations=operations)

    inputs = pipeline.prepare_parameters(parameters)
    result = pipeline(**inputs, x=2, y=3)

    assert "z" in result
    # n_tx and probe_geometry are not needed by these operations, so they are
    # not forwarded by prepare_parameters.
    assert "n_tx" not in result
    assert "probe_geometry" not in result

    # Now let's use n_tx, such that it has to be in the pipeline
    pipeline.append(AddTransmitsOperation())
    inputs = pipeline.prepare_parameters(parameters)
    result = pipeline(**inputs, x=2, y=3)

    assert "z" in result
    assert "n_tx" in result  # now we actually need to have n_tx in the result


"""Pipeline build from config / json tests"""


def validate_basic_pipeline(pipeline, with_params=False):
    """Validates a basic pipeline."""
    assert len(pipeline.operations) == 2
    assert isinstance(pipeline.operations[0], MultiplyOperation)
    assert isinstance(pipeline.operations[1], AddOperation)
    if with_params:
        assert pipeline.operations[0].useless_parameter == 10

    result = pipeline(x=2, y=3)
    assert result["z"] == 9  # (2 * 3) + 3


def validate_default_pipeline(pipeline, patched=False):
    """Validates the default pipeline."""
    assert isinstance(pipeline.operations[0], ops.Simulate)
    assert isinstance(pipeline.operations[1], ops.Demodulate)

    if not patched:
        assert isinstance(pipeline.operations[2], ops.TOFCorrection)
        assert isinstance(pipeline.operations[3], ops.PfieldWeighting)
        assert isinstance(pipeline.operations[4], ops.DelayAndSum)
        assert isinstance(pipeline.operations[5], ops.ReshapeGrid)
        assert isinstance(pipeline.operations[6], ops.EnvelopeDetect)
        assert isinstance(pipeline.operations[7], ops.Normalize)
        assert isinstance(pipeline.operations[8], ops.LogCompress)
    else:
        beamform = pipeline.operations[2]
        assert hasattr(beamform, "operations")
        assert isinstance(beamform.operations[0].operations[0], ops.TOFCorrection)
        assert isinstance(beamform.operations[0].operations[1], ops.PfieldWeighting)
        assert isinstance(beamform.operations[0].operations[2], ops.DelayAndSum)
        assert isinstance(pipeline.operations[3], ops.EnvelopeDetect)
        assert isinstance(pipeline.operations[4], ops.Normalize)
        assert isinstance(pipeline.operations[5], ops.LogCompress)


@pytest.mark.parametrize(
    "config_fixture",
    ["default_pipeline_config", "patched_pipeline_config"],
)
def test_default_pipeline_from_json(config_fixture, request):
    """Tests building a default pipeline from a JSON string."""
    config = request.getfixturevalue(config_fixture)
    json_string = json.dumps(config)
    pipeline = pipeline_from_json(json_string, jit_options=None)

    validate_default_pipeline(pipeline, patched=config_fixture == "patched_pipeline_config")


@pytest.mark.parametrize("config_fixture", ["pipeline_config", "pipeline_config_with_params"])
def test_pipeline_from_config(config_fixture, request):
    """Tests building a dummy pipeline from a Config object."""
    config_dict = request.getfixturevalue(config_fixture)
    config = Config(**config_dict)
    pipeline = pipeline_from_config(config, jit_options=None)

    validate_basic_pipeline(pipeline, with_params=config_fixture == "pipeline_config_with_params")


@pytest.mark.parametrize(
    "config_fixture",
    ["default_pipeline_config", "patched_pipeline_config"],
)
def test_default_pipeline_from_config(config_fixture, request):
    """Tests building a default pipeline from a Config object."""
    config_dict = request.getfixturevalue(config_fixture)
    config = Config(**config_dict)
    pipeline = pipeline_from_config(config, jit_options=None)

    validate_default_pipeline(pipeline, patched=config_fixture == "patched_pipeline_config")


@pytest.mark.parametrize(
    "config_fixture",
    ["default_pipeline_config", "patched_pipeline_config"],
)
def test_pipeline_to_config(config_fixture, request):
    """Tests converting a pipeline to a Config object."""
    config_dict = request.getfixturevalue(config_fixture)
    config = Config(**config_dict)
    pipeline = pipeline_from_config(config, jit_options=None)

    # Convert the pipeline back to a Config object
    new_config = pipeline.to_config()

    # Create a new pipeline from the new Config object
    new_pipeline = pipeline_from_config(new_config, jit_options=None)

    validate_default_pipeline(new_pipeline, patched=config_fixture == "patched_pipeline_config")


@pytest.mark.parametrize(
    "config_fixture",
    ["default_pipeline_config", "patched_pipeline_config"],
)
def test_pipeline_to_json(config_fixture, request):
    """Tests converting a pipeline to a JSON string."""
    config_dict = request.getfixturevalue(config_fixture)
    config = Config(**config_dict)
    pipeline = pipeline_from_config(config, jit_options=None)

    # Convert the pipeline to a JSON string
    json_string = pipeline.to_json()

    # Create a new pipeline from the JSON string
    new_pipeline = pipeline_from_json(json_string, jit_options=None)

    validate_default_pipeline(new_pipeline, patched=config_fixture == "patched_pipeline_config")


@pytest.mark.parametrize(
    "config_fixture",
    ["default_pipeline_config", "patched_pipeline_config"],
)
def test_pipeline_to_yaml(config_fixture, request, tmp_path):
    """Tests converting a pipeline to a YAML file (in tmp directory), and then loading it back."""
    config_dict = request.getfixturevalue(config_fixture)
    config = Config(**config_dict)
    pipeline = pipeline_from_config(config, jit_options=None)

    # Write pipeline to a YAML file in the temporary directory
    path = tmp_path / "tmp_pipeline.yaml"
    pipeline.to_yaml(path)

    # Load the pipeline from the YAML file
    new_pipeline = Pipeline.from_path(path, jit_options=None)

    validate_default_pipeline(new_pipeline, patched=config_fixture == "patched_pipeline_config")


# ---- Round-trip tests for config saving/loading ----

BEAMFORM_CONFIG = {
    "pipeline": {
        "operations": [
            {
                "name": "beamform",
                "params": {
                    "beamformer": "delay_and_sum",
                    "enable_pfield": False,
                    "num_patches": 200,
                },
            },
            {"name": "envelope_detect"},
            {"name": "normalize"},
            {"name": "log_compress"},
        ]
    }
}


@pytest.mark.parametrize("compact", [True, False])
def test_beamform_config_roundtrip(compact, tmp_path):
    """Test that a beamform pipeline round-trips through config without expanding internals."""
    import yaml

    config = Config(BEAMFORM_CONFIG)
    pipeline = pipeline_from_config(config, jit_options=None)

    # Config round-trip
    new_config = pipeline.to_config(compact=compact)
    new_pipeline = pipeline_from_config(new_config, jit_options=None)
    assert isinstance(new_pipeline.operations[0], ops.Beamform)
    assert new_pipeline.operations[0].beamformer_type == "delay_and_sum"
    assert new_pipeline.operations[0].num_patches == 200
    assert new_pipeline.operations[0].enable_pfield is False
    assert len(new_pipeline.operations) == 4

    # JSON round-trip
    json_str = pipeline.to_json(compact=compact)
    json_pipeline = pipeline_from_json(json_str, jit_options=None)
    assert isinstance(json_pipeline.operations[0], ops.Beamform)
    assert json_pipeline.operations[0].num_patches == 200

    # YAML round-trip
    yaml_path = tmp_path / "beamform.yaml"
    pipeline.to_yaml(yaml_path, compact=compact)
    yaml_pipeline = Pipeline.from_path(yaml_path, jit_options=None)
    assert isinstance(yaml_pipeline.operations[0], ops.Beamform)
    assert yaml_pipeline.operations[0].num_patches == 200

    # Verify YAML does NOT contain expanded operations
    with open(yaml_path) as f:
        yaml_content = yaml.safe_load(f)
    beamform_entry = yaml_content["pipeline"]["operations"][0]
    assert "operations" not in beamform_entry, "Beamform should not serialize internal operations"


@pytest.mark.parametrize("compact", [True, False])
def test_yaml_roundtrip_via_config_from_path(compact, tmp_path):
    """Test loading a saved YAML via Config.from_path → Pipeline.from_config."""
    config = Config(BEAMFORM_CONFIG)
    pipeline = pipeline_from_config(config, jit_options=None)

    yaml_path = tmp_path / "pipeline.yaml"
    pipeline_to_yaml(pipeline, str(yaml_path), compact=compact)

    # Load through Config.from_path (the path that was previously broken)
    loaded_config = Config.from_path(str(yaml_path))
    loaded_pipeline = pipeline_from_config(loaded_config, jit_options=None)

    assert len(loaded_pipeline.operations) == 4
    assert isinstance(loaded_pipeline.operations[0], ops.Beamform)
    assert loaded_pipeline.operations[0].num_patches == 200


def test_compact_output_omits_defaults():
    """Test that compact mode omits default parameters."""
    config = Config(
        {
            "pipeline": {
                "operations": [
                    {"name": "beamform"},
                    {"name": "envelope_detect"},
                ]
            }
        }
    )
    pipeline = pipeline_from_config(config)

    compact = pipeline.to_config()
    # With all params at their defaults the operation compacts to a bare name
    # string (name-only operations are not kept as dicts/Config objects).
    beamform_op = compact["pipeline"]["operations"][0]
    assert beamform_op == "beamform"

    full = pipeline.to_config(compact=False)
    beamform_dict = full["pipeline"]["operations"][0]
    assert "params" in beamform_dict
    assert beamform_dict["params"]["beamformer"] == "delay_and_sum"
    # Patches are sized, not counted, by default.
    assert beamform_dict["params"]["patch_size"] == DEFAULT_PATCH_SIZE
    assert "num_patches" not in beamform_dict["params"]
    assert beamform_dict["params"]["enable_pfield"] is False


def test_compact_output_includes_nondefaults():
    """Test that compact mode includes non-default parameters."""
    config = Config(
        {
            "pipeline": {
                "operations": [
                    {
                        "name": "beamform",
                        "params": {"num_patches": 50, "beamformer": "delay_multiply_and_sum"},
                    },
                    {"name": "normalize"},
                ]
            }
        }
    )
    pipeline = pipeline_from_config(config, jit_options=None)

    compact = pipeline.to_config()
    beamform_dict = compact["pipeline"]["operations"][0]
    assert beamform_dict["params"]["num_patches"] == 50
    assert beamform_dict["params"]["beamformer"] == "delay_multiply_and_sum"


def test_operation_subclass_params_serialized():
    """Test that subclass-specific __init__ params are included in get_dict()."""
    from zea.ops import (
        Demodulate,
        Downsample,
        EnvelopeDetect,
        LogCompress,
        Normalize,
    )

    # Non-default params should appear in compact mode
    ds = Downsample(factor=4, phase=2)
    d = ds.get_dict()
    assert d["params"]["factor"] == 4
    assert d["params"]["phase"] == 2

    # Default params should be omitted in compact mode
    ds_default = Downsample()
    d_default = ds_default.get_dict()
    assert "params" not in d_default

    # Verbose mode should include all params
    d_verbose = ds_default.get_dict(compact=False)
    assert d_verbose["params"]["factor"] == 1
    assert d_verbose["params"]["phase"] == 0
    assert d_verbose["params"]["axis"] == -3

    # Operations with no custom params should still work
    ed = EnvelopeDetect()
    assert ed.get_dict() == {"name": "envelope_detect"}

    # LogCompress with non-default clip
    lc = LogCompress(clip=-40)
    d_lc = lc.get_dict()
    assert d_lc["params"]["clip"] == -40

    # LogCompress with default clip should omit params
    lc_default = LogCompress()
    assert "params" not in lc_default.get_dict()

    # Round-trip: pipeline with subclass params survives save/load
    pipeline = Pipeline(
        operations=[
            Demodulate(),
            Downsample(factor=4),
            Normalize(output_range=(0, 255)),
            EnvelopeDetect(),
            LogCompress(clip=-60),
        ],
        jit_options=None,
    )

    config = pipeline.to_config()
    op_dicts = config["pipeline"]["operations"]

    # Verify non-default params are present
    assert op_dicts[1]["params"]["factor"] == 4
    assert op_dicts[2]["params"]["output_range"] == [0, 255]
    assert op_dicts[4]["params"]["clip"] == -60

    # Rebuild and verify equality
    pipeline2 = pipeline_from_config(config, jit_options=None)
    assert str(pipeline) == str(pipeline2)


def get_probe():
    """Returns a probe for ultrasound simulation tests."""
    n_el = 128
    aperture = 30e-3
    probe_geometry = np.stack(
        [
            np.linspace(-aperture / 2, aperture / 2, n_el),
            np.zeros(n_el),
            np.zeros(n_el),
        ],
        axis=1,
    )

    return Probe(
        probe_geometry=probe_geometry,
        probe_center_frequency=3.125e6,
    )


@pytest.fixture
def ultrasound_probe():
    """Returns a probe for ultrasound simulation tests."""
    return get_probe()


def get_parameters(ultrasound_probe, grid_size_x=None, grid_size_z=None):
    """Returns a Parameters object for ultrasound simulation tests.

    Note these parameters are not really realistic, but are used for testing purposes.
    """
    n_el = ultrasound_probe.n_el
    n_tx = 2
    n_ax = 100

    tx_apodizations = np.ones((n_tx, n_el)) * np.hanning(n_el)[None]
    probe_geometry = ultrasound_probe.probe_geometry

    angles = np.linspace(10, -10, n_tx) * np.pi / 180
    sound_speed = 1540.0
    focus_distances = np.ones(n_tx) * np.inf
    t0_delays = compute_t0_delays_planewave(
        probe_geometry=probe_geometry, polar_angles=angles, sound_speed=sound_speed
    )

    return Parameters(
        grid_size_x=grid_size_x,
        grid_size_z=grid_size_z,
        n_tx=n_tx,
        n_ax=n_ax,
        n_el=n_el,
        center_frequency=ultrasound_probe.probe_center_frequency / 100,
        sampling_frequency=12.5e6 / 100,
        probe_geometry=probe_geometry,
        t0_delays=t0_delays,
        tx_apodizations=tx_apodizations,
        element_width=np.linalg.norm(probe_geometry[1] - probe_geometry[0]),
        apply_lens_correction=False,
        sound_speed=sound_speed,
        lens_sound_speed=1000.0,
        lens_thickness=1e-3,
        initial_times=np.ones((n_tx,)) * 1e-6,
        attenuation_coef=0.2,
        n_ch=1,
        selected_transmits="all",
        focus_distances=focus_distances,
        polar_angles=angles,
        xlims=(-15e-3, 15e-3),
        zlims=(0, 35e-3),
    )


@pytest.fixture
def ultrasound_parameters(ultrasound_probe):
    """Returns a Parameters object for ultrasound simulation tests."""
    return get_parameters(ultrasound_probe, grid_size_x=20, grid_size_z=20)


def get_scatterers():
    """Returns scatterer positions and magnitudes for ultrasound simulation tests.
    Has a batch dimension of 1."""
    scat_x, scat_z = np.meshgrid(
        np.linspace(-10e-3, 10e-3, 5),
        np.linspace(10e-3, 30e-3, 5),
        indexing="ij",
    )
    scat_x, scat_z = np.ravel(scat_x), np.ravel(scat_z)
    # scat_x, scat_z = np.array([-10e-3, 0e-3]), np.array([10e-3, 20e-3])
    n_scat = len(scat_x)
    scat_positions = np.stack(
        [
            scat_x,
            np.zeros_like(scat_x),
            scat_z,
        ],
        axis=1,
    )
    scat_positions = np.expand_dims(scat_positions, axis=0)  # add batch dimension

    return {
        "positions": scat_positions.astype(np.float32),
        "magnitudes": np.ones((1, n_scat), dtype=np.float32),
        "n_scat": n_scat,
    }


@pytest.fixture
def ultrasound_scatterers():
    """Returns scatterer positions and magnitudes for ultrasound simulation tests."""
    return get_scatterers()


@pytest.mark.parametrize(
    "with_batch_dim",
    [False, True],
)
def test_simulator(ultrasound_probe, ultrasound_parameters, ultrasound_scatterers, with_batch_dim):
    """Tests the simulator operation."""
    pipeline = ops.Pipeline([ops.Simulate()], with_batch_dim=with_batch_dim)
    inputs = pipeline.prepare_parameters(ultrasound_parameters)

    if not with_batch_dim:
        # remove batch_dim of scatterers for pipeline without batch dimension
        ultrasound_scatterers["positions"] = ultrasound_scatterers["positions"][0]
        ultrasound_scatterers["magnitudes"] = ultrasound_scatterers["magnitudes"][0]

    output = pipeline(
        **inputs,
        scatterer_positions=ultrasound_scatterers["positions"],
        scatterer_magnitudes=ultrasound_scatterers["magnitudes"],
    )
    # assert output shape with batch dimension if with_batch_dim else without
    expected_shape = (
        ultrasound_parameters.n_tx,
        ultrasound_parameters.n_ax,
        ultrasound_parameters.n_el,
        1,
    )
    expected_shape = (1,) + expected_shape if with_batch_dim else expected_shape
    assert output["data"].shape == expected_shape


def _subprocess_simulate_elevation_lens_under_jit():  # pragma: no cover
    """`elevation_lens` is branched on with a Python `if` in `simulate_rf`, so it must be in
    `Simulate.STATIC_PARAMS` or it raises `TracerBoolConversionError` under jit."""
    import os

    os.environ["KERAS_BACKEND"] = "jax"

    import numpy as np

    from zea import ops
    from zea.beamform import compute_t0_delays_planewave
    from zea.ops.pipeline import Pipeline
    from zea.parameters import Parameters

    n_el = 16
    probe_geometry = np.stack(
        [np.linspace(-8e-3, 8e-3, n_el), np.zeros(n_el), np.zeros(n_el)], axis=1
    ).astype(np.float32)
    angles = np.zeros(1)
    parameters = Parameters(
        n_tx=1,
        n_ax=128,
        n_el=n_el,
        center_frequency=3e6,
        sampling_frequency=12e6,
        probe_geometry=probe_geometry,
        t0_delays=compute_t0_delays_planewave(
            probe_geometry=probe_geometry, polar_angles=angles, sound_speed=1540.0
        ),
        tx_apodizations=np.ones((1, n_el), dtype=np.float32),
        element_width=np.linalg.norm(probe_geometry[1] - probe_geometry[0]),
        apply_lens_correction=False,
        sound_speed=1540.0,
        lens_sound_speed=1000.0,
        lens_thickness=1e-3,
        initial_times=np.ones((1,)) * 1e-6,
        attenuation_coef=0.2,
        n_ch=1,
        selected_transmits="all",
        focus_distances=np.ones(1) * np.inf,
        polar_angles=angles,
        xlims=(-15e-3, 15e-3),
        zlims=(0, 35e-3),
    )

    pipeline = Pipeline([ops.Simulate(jit_compile=True)], with_batch_dim=False)
    inputs = pipeline.prepare_parameters(parameters)
    pipeline(
        **inputs,
        scatterer_positions=np.array([[0.0, 0.0, 20e-3]], dtype=np.float32),
        scatterer_magnitudes=np.ones(1, dtype=np.float32),
        elevation_lens=True,
        element_height=5e-3,
    )


def test_simulate_elevation_lens_under_jax_jit():
    """Needs a subprocess, as `run_in_backend` disables jit."""
    missing = missing_required_backends(["jax"])
    if missing:
        pytest.skip(format_backend_skip_reason(missing))

    code = textwrap.dedent(inspect.getsource(_subprocess_simulate_elevation_lens_under_jit))
    code += "\n_subprocess_simulate_elevation_lens_under_jit()\n"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, (
        f"Simulation with elevation_lens crashed with jax jit.\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def _subprocess_simulate_elevation_bucket_compile_counts():  # pragma: no cover
    """XLA compiles per call to check `elevation_slab_bucket` caches correctly."""
    import os

    os.environ["KERAS_BACKEND"] = "jax"

    import jax
    import numpy as np

    from zea import ops

    n_el, element_height = 16, 5e-3
    probe_geometry = np.stack(
        [np.linspace(-8e-3, 8e-3, n_el), np.zeros(n_el), np.zeros(n_el)], axis=1
    ).astype(np.float32)

    def cloud(n_inside, n_total, seed):
        rng = np.random.default_rng(seed)
        y = np.concatenate(
            [
                rng.uniform(-0.4, 0.4, n_inside) * element_height,
                rng.uniform(1.5, 3.0, n_total - n_inside) * element_height,
            ]
        )
        positions = np.stack(
            [
                rng.uniform(-5e-3, 5e-3, n_total),
                y,
                rng.uniform(15e-3, 30e-3, n_total),
            ],
            axis=1,
        ).astype(np.float32)
        return positions, rng.uniform(0.5, 1.5, n_total).astype(np.float32)

    op = ops.Simulate(jit_compile=True, with_batch_dim=False)
    args = {
        "probe_geometry": probe_geometry,
        "apply_lens_correction": False,
        "lens_thickness": 1e-3,
        "lens_sound_speed": 1000.0,
        "sound_speed": 1540.0,
        "n_ax": 256,
        "center_frequency": 3e6,
        "sampling_frequency": 12e6,
        "t0_delays": np.zeros((1, n_el), dtype=np.float32),
        "initial_times": np.zeros(1, dtype=np.float32),
        "element_width": 1e-3,
        "attenuation_coef": 0.0,
        "tx_apodizations": np.ones((1, n_el), dtype=np.float32),
        "t_peak": np.full(1, 1 / 3e6, dtype=np.float32),
        "elevation_lens": True,
        "element_height": element_height,
    }

    compile_count = 0

    def _on_compile(event, duration_secs, **kwargs):
        nonlocal compile_count
        if event == "/jax/core/compile/backend_compile_duration":
            compile_count += 1

    jax.monitoring.register_event_duration_secs_listener(_on_compile)

    n_compiles = {}
    for n_inside in (300, 400, 500, 900):
        before = compile_count
        positions, magnitudes = cloud(n_inside, 2000, seed=n_inside)
        op(scatterer_positions=positions, scatterer_magnitudes=magnitudes, **args)
        n_compiles[n_inside] = compile_count - before

    print(f"compiles per call: {n_compiles}")
    if n_compiles[300] == 0:
        raise AssertionError("The first call should compile.")
    if n_compiles[400] or n_compiles[500]:
        raise AssertionError(f"clouds in the same bucket should reuse: {n_compiles}")
    if n_compiles[900] == 0:
        raise AssertionError(f"clouds in different buckets should recompile: {n_compiles}")


def test_simulate_elevation_bucket_reuses_compiled_shapes():
    """Neighbouring in-slab counts must hit one compiled shape, or bucketing buys nothing."""
    missing = missing_required_backends(["jax"])
    if missing:
        pytest.skip(format_backend_skip_reason(missing))

    code = textwrap.dedent(inspect.getsource(_subprocess_simulate_elevation_bucket_compile_counts))
    code += "\n_subprocess_simulate_elevation_bucket_compile_counts()\n"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, (
        f"elevation slab bucketing did not reuse compiled shapes.\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


@pytest.mark.heavy
def test_default_ultrasound_pipeline(
    default_pipeline,
    patched_pipeline,
    ultrasound_probe,
    ultrasound_parameters,
    ultrasound_scatterers,
):
    """Tests the default ultrasound pipeline."""
    # all dynamic parameters are set in the call method of the operations
    # or equivalently in the pipeline call (which is passed to the operations)
    inputs = default_pipeline.prepare_parameters(ultrasound_parameters)
    output_default = default_pipeline(
        **inputs,
        scatterer_positions=ultrasound_scatterers["positions"],
        scatterer_magnitudes=ultrasound_scatterers["magnitudes"],
    )

    inputs = patched_pipeline.prepare_parameters(ultrasound_parameters)

    output_patched = patched_pipeline(
        **inputs,
        scatterer_positions=ultrasound_scatterers["positions"],
        scatterer_magnitudes=ultrasound_scatterers["magnitudes"],
    )

    for output in [output_default, output_patched]:
        # Check that the pipeline produced the expected outputs
        assert "data" in output
        assert output["data"].shape[0] == 1  # Batch dimension
        # Verify the normalized image has values between 0 and 255
        assert np.nanmin(output["data"]) >= 0.0
        assert np.nanmax(output["data"]) <= 255.0

    np.testing.assert_allclose(
        output_default["data"] / np.max(output_default["data"]),
        output_patched["data"] / np.max(output_patched["data"]),
        rtol=1e-3,
        atol=1e-3,
    )


def test_pipeline_parameter_tracing(ultrasound_parameters: Parameters):
    """Tests that the pipeline can run without parameters that are not needed as input because they
    are computed inside the pipeline."""

    pipeline = ops.Pipeline([ops.Demodulate(), ops.TOFCorrection()])
    ultrasound_parameters._params.pop("n_ch", None)  # remove a parameter that is not needed
    ultrasound_parameters._params.pop("demodulation_frequency", None)
    inputs = pipeline.prepare_parameters(ultrasound_parameters)
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    data = rng.standard_normal(
        (1, ultrasound_parameters.n_tx, ultrasound_parameters.n_ax, ultrasound_parameters.n_el, 1)
    )
    output = pipeline(data=data, **inputs)
    assert "demodulation_frequency" in output


def test_ops_pass_positional_arg():
    """Test that passing positional arguments to Operation raises a custom error."""
    op = AddOperation()
    with pytest.raises(TypeError) as excinfo:
        op(1, 2)
    assert "Positional arguments are not allowed." in str(excinfo.value)
    op = ops.Lambda(lambda x: x + 1)
    with pytest.raises(TypeError) as excinfo:
        op(1)
    assert "Positional arguments are not allowed." in str(excinfo.value)


def test_registry():
    """Test that all Operations are registered in ops_registry."""

    classes = inspect.getmembers(ops, inspect.isclass)
    for _, _class in classes:
        if _class.__module__.startswith("zea.ops."):
            # Skip abstract base classes and base Operation classes
            if inspect.isabstract(_class) or _class.__name__ in [
                "Operation",
                "MissingKerasOps",
            ]:
                continue
            ops_registry.get_name(_class)  # this raises an error if the class is not registered


def _get_defined_names_from_submodules(parent_module, submodule_names, exclude_private=True):
    """Get all function and class names defined in specific submodules.

    This inspects the actual submodule files, not what's imported into the parent,
    so it will catch items that should be exported but aren't imported yet.

    Args:
        parent_module: The parent module object
        submodule_names: List of submodule names to inspect (e.g., ['tensor', 'ultrasound'])
        exclude_private: Whether to exclude names starting with underscore

    Returns:
        set: Set of names defined in the submodules
    """
    import importlib

    defined_names = set()
    parent_name = parent_module.__name__

    for submodule_name in submodule_names:
        # Import the submodule directly
        full_module_name = f"{parent_name}.{submodule_name}"
        submodule = importlib.import_module(full_module_name)

        # Get all members defined in this specific submodule
        for name, obj in inspect.getmembers(submodule):
            # Skip private names if requested
            if exclude_private and name.startswith("_"):
                continue

            # Check if it's a function or class
            if inspect.isfunction(obj) or inspect.isclass(obj):
                # Only include if it's defined in this specific submodule
                if hasattr(obj, "__module__") and obj.__module__ == full_module_name:
                    defined_names.add(name)

    return defined_names


def _check_exports(module, module_name, defined_names, exported_names, file_path):
    """Check that all defined names are both importable and exported in __all__.

    Args:
        module: The module object to check imports from
        module_name: Name of the module for error messages
        defined_names: Set of names that should be exported
        exported_names: Set of names in __all__
        file_path: Path to the __init__.py file for error messages
    """
    # Check if items are in __all__
    missing_in_all = defined_names - exported_names

    # Check if items are actually importable from the module
    missing_imports = []
    for name in defined_names:
        if not hasattr(module, name):
            missing_imports.append(name)

    # Report errors
    errors = []
    if missing_in_all:
        errors.append(f"Not in __all__: {sorted(missing_in_all)}")
    if missing_imports:
        errors.append(f"Not imported: {sorted(missing_imports)}")

    if errors:
        error_msg = (
            f"The following items are not properly exported from {module_name}:\n"
            + "\n".join(f"  - {err}" for err in errors)
            + f"\nPlease add them to both the imports and __all__ list in {file_path}"
        )
        pytest.fail(error_msg)


def test_all_operations_exported():
    """Test that all registered Operation classes are exported in zea.ops.__all__."""
    # Get all registered operation classes from the registry
    registered_ops = set()
    for name in ops_registry.registry:
        op_class = ops_registry[name]
        # Only check Operation subclasses that are defined in zea.ops
        # Skip keras_ops (they're exported via the keras_ops module)
        if (
            inspect.isclass(op_class)
            and issubclass(op_class, ops.Operation)
            and op_class.__module__.startswith("zea.ops.")
            and op_class.__module__ != "zea.ops.keras_ops"
            and op_class.__name__ not in ["Operation", "ImageOperation", "MissingKerasOps"]
        ):
            registered_ops.add(op_class.__name__)

    # Check that all registered operations are both imported and in __all__
    _check_exports(
        module=ops,
        module_name="zea.ops",
        defined_names=registered_ops,
        exported_names=set(ops.__all__),
        file_path="zea/ops/__init__.py",
    )


def test_all_functions_exported():
    """Test that all functions defined in zea.func submodules are exported in zea.func.__all__."""
    # Get all functions defined in the actual submodule files (tensor.py, ultrasound.py)
    # This will catch functions that should be exported but aren't imported yet
    defined_funcs = _get_defined_names_from_submodules(
        parent_module=func, submodule_names=["tensor", "ultrasound"], exclude_private=True
    )

    # Check that all defined functions are both imported and in __all__
    _check_exports(
        module=func,
        module_name="zea.func",
        defined_names=defined_funcs,
        exported_names=set(func.__all__),
        file_path="zea/func/__init__.py",
    )


# Public names in zea.beamform submodules that are deliberately not re-exported.
_BEAMFORM_NOT_EXPORTED = {
    "elastic_net_ccd",
    "compute_xl",
    "dxl",
    "compute_travel_time",
    "shape_pressure_field",
    "normalize_pressure_field",
}


def test_all_beamform_functions_exported():
    """Test that public zea.beamform functions are exported in zea.beamform.__all__."""
    defined = _get_defined_names_from_submodules(
        parent_module=beamform,
        submodule_names=[
            "admire",
            "beamformer",
            "delays",
            "geometry",
            "lens_correction",
            "pfield",
            "pixelgrid",
        ],
        exclude_private=True,
    )
    assert _BEAMFORM_NOT_EXPORTED <= defined, "Stale names in _BEAMFORM_NOT_EXPORTED"
    _check_exports(
        module=beamform,
        module_name="zea.beamform",
        defined_names=defined - _BEAMFORM_NOT_EXPORTED,
        exported_names=set(beamform.__all__),
        file_path="zea/beamform/__init__.py",
    )


def test_pipeline_repr():
    """Pipeline repr is constructor-style with no angle brackets."""
    pipeline = ops.Pipeline([MultiplyOperation(), AddOperation()], name="test_pipe")
    r = repr(pipeline)
    assert r.startswith("Pipeline(")
    assert r.endswith(")")
    assert "<" not in r
    assert "name='test_pipe'" in r
    assert "operations=[" in r
    assert "MultiplyOperation" in r
    assert "AddOperation" in r

    # Nested pipeline repr
    inner = ops.Pipeline([AddOperation()], name="inner")
    outer = ops.Pipeline([MultiplyOperation(), inner], name="outer")
    r2 = repr(outer)
    assert "Pipeline(" in r2
    assert "inner" in r2


def test_pipeline_eq():
    """Test Pipeline.__eq__ for equal and non-equal cases."""
    p1 = ops.Pipeline([MultiplyOperation(), AddOperation()], jit_options=None)
    p2 = ops.Pipeline([MultiplyOperation(), AddOperation()], jit_options=None)
    assert p1 == p2

    p3 = ops.Pipeline([AddOperation()], jit_options=None)
    assert p1 != p3

    # Also checks arguments to operations etc...
    p4 = ops.Pipeline([MultiplyOperation(), AddOperation(output_key="test")], jit_options=None)
    assert p1 != p4

    # Non-Pipeline comparison
    assert p1 != "not a pipeline"


def test_pipeline_get_dict_verbose_and_compact():
    """Test Pipeline.get_dict() in both verbose and compact modes."""
    pipeline = ops.Pipeline(
        [MultiplyOperation(), AddOperation()],
        jit_options=None,
        name="mypipe",
    )
    compact = pipeline.get_dict(compact=True)
    assert compact["name"] == "pipeline"
    assert "operations" in compact
    # jit_options=None is non-default → should appear in compact
    assert compact["params"]["jit_options"] is None

    full = pipeline.get_dict(compact=False)
    assert full["params"]["with_batch_dim"] is True
    assert full["params"]["jit_options"] is None


def test_pipeline_load_from_yaml(tmp_path):
    """Test Pipeline.load() with a YAML file delegates to from_path."""
    config = Config(
        {
            "pipeline": {
                "operations": [
                    {"name": "multiply"},
                    {"name": "add"},
                ]
            }
        }
    )
    path = str(tmp_path / "pipe.yaml")
    config.to_yaml(path)

    pipeline = Pipeline.load(path, jit_options=None)
    assert isinstance(pipeline.operations[0], MultiplyOperation)
    assert isinstance(pipeline.operations[1], AddOperation)


def test_pipeline_load_from_json(tmp_path):
    """Test Pipeline.load() with a JSON file."""

    config_dict = {
        "pipeline": {
            "operations": [
                {"name": "multiply"},
                {"name": "add"},
            ]
        }
    }
    path = str(tmp_path / "pipe.json")
    with open(path, "w") as f:
        json.dump(config_dict, f)

    pipeline = Pipeline.load(path, jit_options=None)
    assert isinstance(pipeline.operations[0], MultiplyOperation)

    # Bad extension
    with pytest.raises(ValueError, match="extension"):
        Pipeline.load(str(tmp_path / "pipe.txt"))


def test_pipeline_call_keyerror():
    """Test that a missing key inside pipeline.call raises a plain KeyError with a helpful msg."""

    @ops_registry("needs_missing_key")
    class NeedsMissingKey(ops.Operation):
        def call(self, **kwargs):
            return {"result": kwargs["nonexistent_key"]}

    pipeline = ops.Pipeline([NeedsMissingKey()], jit_options=None, validate=False)
    with pytest.raises(KeyError, match="nonexistent_key"):
        pipeline(data=None)


def test_pipeline_call_runtime_error():
    """Test that a generic exception in pipeline.call is wrapped in RuntimeError."""

    @ops_registry("always_crashes")
    class AlwaysCrashes(ops.Operation):
        def call(self, **kwargs):
            raise ValueError("boom")

    pipeline = ops.Pipeline([AlwaysCrashes()], jit_options=None, validate=False)
    with pytest.raises(RuntimeError, match="boom"):
        pipeline(data=None)


def test_pipeline_operation_error_summarizes_inputs():
    """A generic operation failure reports the op name and input shapes/dtypes."""
    import numpy as np

    @ops_registry("crashes_with_data")
    class CrashesWithData(ops.Operation):
        def call(self, **kwargs):
            raise ValueError("boom")

    pipeline = ops.Pipeline([CrashesWithData()], jit_options=None, validate=False)
    with pytest.raises(RuntimeError) as excinfo:
        pipeline(data=np.zeros((4, 8), dtype="float32"))
    msg = str(excinfo.value)
    assert "CrashesWithData" in msg
    assert "(4, 8)" in msg  # shape summary of the offending input
    assert "float32" in msg


def test_pipeline_missing_key_suggests_typo():
    """A missing required key suggests a close match among the provided keys."""

    @ops_registry("needs_gain")
    class NeedsGain(ops.Operation):
        def call(self, **kwargs):
            return {"result": kwargs["gain"]}

    pipeline = ops.Pipeline([NeedsGain()], jit_options=None, validate=False)
    # 'gian' is a typo for the required 'gain' key.
    with pytest.raises(KeyError, match="did you mean 'gain'"):
        pipeline(data=None, gian=1.0)


def test_pipeline_unused_key_typo_warns(monkeypatch):
    """A provided key close to a valid key is flagged as a likely typo (warning)."""
    import numpy as np

    from zea.ops import pipeline as pipeline_module

    messages = []
    monkeypatch.setattr(pipeline_module.log, "warning", lambda msg, *a, **k: messages.append(msg))

    pipeline = ops.Pipeline(
        [ops.LogCompress()], with_batch_dim=False, jit_options=None, validate=False
    )
    pipeline(data=np.zeros((4, 4), dtype="float32"), dynamic_rang=(-50, 0))
    assert any("dynamic_range" in m and "typo" in m for m in messages)


def test_pipeline_valid_parameter_not_flagged_as_typo(monkeypatch):
    """A real ``zea.Parameters`` field, or a deprecated alias of one, is never reported
    as a typo.

    ``polar_limits`` (deprecated, now ``lateral_angle_limits``) fuzzy-matches the
    pipeline's ``polar_angles``, but it is a legitimate parameter that shapes *derived*
    inputs (the beamforming grid), so it belongs in the benign debug list rather than the
    typo warning.
    """
    import numpy as np

    from zea.ops import pipeline as pipeline_module

    warnings_, debugs = [], []
    monkeypatch.setattr(pipeline_module.log, "warning", lambda msg, *a, **k: warnings_.append(msg))
    monkeypatch.setattr(pipeline_module.log, "debug", lambda msg, *a, **k: debugs.append(msg))

    @ops_registry("needs_polar_angles")
    class NeedsPolarAngles(ops.Operation):
        def call(self, polar_angles=None, **kwargs):
            return {"data": kwargs["data"]}

    pipeline = ops.Pipeline(
        [NeedsPolarAngles()], with_batch_dim=False, jit_options=None, validate=False
    )
    pipeline(data=np.zeros((4, 4), dtype="float32"), polar_limits=(-0.5, 0.5))

    assert not any("typo" in m for m in warnings_)
    assert any("polar_limits" in m for m in debugs)


def test_pipeline_missing_key_does_not_blame_valid_parameter():
    """A missing key is not blamed on a real ``zea.Parameters`` name.

    ``polar_limits`` (deprecated alias of ``lateral_angle_limits``) fuzzy-matches the
    missing ``polar_angles``, but suggesting it as
    the typo would send the user to rename a parameter that is legitimately theirs.
    """
    import numpy as np

    @ops_registry("needs_polar_angles_strict")
    class NeedsPolarAnglesStrict(ops.Operation):
        def call(self, **kwargs):
            return {"data": kwargs["polar_angles"]}

    pipeline = ops.Pipeline(
        [NeedsPolarAnglesStrict()], with_batch_dim=False, jit_options=None, validate=False
    )
    with pytest.raises(KeyError) as excinfo:
        pipeline(data=np.zeros((4, 4), dtype="float32"), polar_limits=(-0.5, 0.5))

    msg = str(excinfo.value)
    assert "polar_angles" in msg
    assert "did you mean" not in msg, "polar_limits is a known (deprecated) parameter, not a typo"


def test_pipeline_nested_error_not_double_wrapped():
    """An error from a nested pipeline is annotated once, not wrapped twice."""
    import numpy as np

    @ops_registry("nested_crash")
    class NestedCrash(ops.Operation):
        def call(self, **kwargs):
            raise ValueError("kaboom")

    inner = ops.Pipeline([NestedCrash()], jit_options=None, validate=False)
    outer = ops.Pipeline([inner], jit_options=None, validate=False)
    with pytest.raises(RuntimeError) as excinfo:
        outer(data=np.zeros((2, 2), dtype="float32"))
    # "failed with" appears exactly once -> the inner annotation is reused.
    assert str(excinfo.value).count("failed with") == 1


def test_map_get_dict():
    """Test Map.get_dict() serialises argnames and non-default params."""

    m = Map(
        operations=[AddOperation()],
        argnames="x",
        in_axes=1,
        chunks=4,
        jit_options=None,
    )
    d = m.get_dict(compact=True)
    assert d["name"] == "map"
    assert d["params"]["argnames"] == ["x"]
    assert d["params"]["in_axes"] == 1
    assert d["params"]["chunks"] == 4

    d_v = m.get_dict(compact=False)
    assert d_v["params"]["out_axes"] == 0
    assert d_v["params"]["batch_size"] is None


def test_patched_grid_get_dict():
    """Test PatchedGrid.get_dict() uses num_patches and hides argnames/chunks."""

    pg = PatchedGrid(
        operations=[AddOperation()],
        num_patches=20,
        jit_options=None,
    )
    d = pg.get_dict(compact=True)
    assert d["name"] == "patched_grid"
    assert d["params"]["num_patches"] == 20
    assert "argnames" not in d["params"]
    assert "chunks" not in d["params"]
    assert "batch_size" not in d["params"]
    # A grid split by count has no fixed patch size to report.
    assert "patch_size" not in d["params"]


def test_patched_grid_defaults_to_patch_size():
    """Without arguments PatchedGrid sizes its patches instead of counting them."""

    pg = PatchedGrid(operations=[AddOperation()], jit_options=None)
    assert pg.num_patches is None
    assert pg.patch_size == DEFAULT_PATCH_SIZE
    assert pg.chunks is None
    assert pg.batch_size == DEFAULT_PATCH_SIZE


def test_patched_grid_get_dict_patch_size():
    """The default patch size is implied in a compact dict and spelled out in a full one."""

    default = PatchedGrid(operations=[AddOperation()], jit_options=None)
    assert "patch_size" not in default.get_dict(compact=True)["params"]
    assert default.get_dict(compact=False)["params"]["patch_size"] == DEFAULT_PATCH_SIZE

    custom = PatchedGrid(operations=[AddOperation()], patch_size=64, jit_options=None)
    assert custom.get_dict(compact=True)["params"]["patch_size"] == 64
    assert "num_patches" not in custom.get_dict(compact=True)["params"]


def test_beamform_get_dict_patch_size():
    """Beamform reports whichever of the two patching knobs is actually in play."""

    default = Beamform(jit_options=None)
    assert "patch_size" not in default.get_dict(compact=True)["params"]
    assert default.get_dict(compact=False)["params"]["patch_size"] == DEFAULT_PATCH_SIZE

    sized = Beamform(patch_size=256, jit_options=None)
    assert sized.get_dict(compact=True)["params"]["patch_size"] == 256
    assert "num_patches" not in sized.get_dict(compact=True)["params"]

    counted = Beamform(num_patches=50, jit_options=None)
    assert counted.get_dict(compact=False)["params"]["num_patches"] == 50
    assert "patch_size" not in counted.get_dict(compact=False)["params"]


def test_pipeline_from_default_forwards_patch_size():
    """`Pipeline.from_default` hands its patching arguments to the Beamform op."""

    def get_beamform(**kwargs):
        pipeline = Pipeline.from_default(jit_options=None, **kwargs)
        return next(op for op in pipeline.operations if isinstance(op, Beamform))

    beamform = get_beamform(patch_size=256)
    assert beamform.patch_size == 256
    assert beamform.num_patches is None

    beamform = get_beamform(num_patches=50)
    assert beamform.num_patches == 50
    assert beamform.patch_size is None


@pytest.mark.parametrize("make", [Pipeline.from_default, Beamform])
def test_deprecated_beamformer_name_warns_at_caller(make):
    """A deprecated beamformer name is reported at the user's line, also via from_default."""
    with pytest.warns(DeprecationWarning, match="'das' is deprecated") as record:
        pipeline = make(beamformer="das", jit_options=None)
    assert record[0].filename == __file__
    beamform = (
        pipeline
        if isinstance(pipeline, Beamform)
        else next(op for op in pipeline.operations if isinstance(op, Beamform))
    )
    assert beamform.beamformer_type == "delay_and_sum"


@pytest.mark.parametrize("cls", [PatchedGrid, Beamform])
def test_num_patches_and_patch_size_are_mutually_exclusive(cls):
    """Sizing and counting patches at once is ambiguous, so it is rejected."""

    with pytest.raises(ValueError, match="mutually exclusive"):
        cls(num_patches=10, patch_size=256, jit_options=None)


def _run_patched_grid(n_pix=8192, **kwargs):
    """Run a minimal PatchedGrid over a grid of ``n_pix`` pixels."""
    pg = PatchedGrid(
        operations=[SumFlatgridOperation()],
        jit_options=None,
        with_batch_dim=False,
        **kwargs,
    )
    return pg, pg(flatgrid=np.ones((n_pix, 3), dtype="float32"))


def test_patched_grid_warns_when_num_patches_makes_patches_too_large(attach_caplog_warnings):
    """A pinned num_patches lets patches grow with the grid, which compiles slowly."""

    n_pix = 8 * MAX_SAFE_PATCH_SIZE
    pg, out = _run_patched_grid(n_pix=n_pix, num_patches=2)

    assert out["data"].shape == (n_pix,)
    messages = [record.message for record in attach_caplog_warnings.records]
    assert sum("PatchedGrid" in message for message in messages) == 1
    (warning,) = [message for message in messages if "PatchedGrid" in message]
    assert f"{n_pix // 2} pixels" in warning
    assert str(MAX_SAFE_PATCH_SIZE) in warning

    # Warning is emitted once per operation, not once per patch or per call.
    attach_caplog_warnings.clear()
    pg(flatgrid=np.ones((n_pix, 3), dtype="float32"))
    assert not [r for r in attach_caplog_warnings.records if "PatchedGrid" in r.message]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"num_patches": 8}, id="small_patches"),
        pytest.param({"patch_size": 512}, id="sized_patches"),
        pytest.param({}, id="default"),
    ],
)
def test_patched_grid_does_not_warn_for_safe_patches(kwargs, attach_caplog_warnings):
    """Patches at or below the safe size compile fine, so they warn about nothing."""

    _run_patched_grid(n_pix=4096, **kwargs)
    assert not [r for r in attach_caplog_warnings.records if "PatchedGrid" in r.message]


def test_patched_grid_does_not_warn_on_dynamic_shape(attach_caplog_warnings):
    """With an unknown pixel count there is no patch size to compare against."""

    pg = PatchedGrid(operations=[SumFlatgridOperation()], num_patches=2, jit_options=None)
    pg._warn_if_patch_too_large(keras.KerasTensor((None, 3)))

    assert not [r for r in attach_caplog_warnings.records if "PatchedGrid" in r.message]


def test_patched_grid_warns_on_unsafe_patch_size(attach_caplog_warnings):
    """An explicit patch_size above the safe size compiles slowly too."""

    patch_size = 2 * MAX_SAFE_PATCH_SIZE
    _run_patched_grid(n_pix=4 * patch_size, patch_size=patch_size)

    messages = [r.message for r in attach_caplog_warnings.records if "PatchedGrid" in r.message]
    assert len(messages) == 1
    assert f"patch_size={patch_size}" in messages[0]
    assert str(MAX_SAFE_PATCH_SIZE) in messages[0]


def test_patched_grid_warns_after_dynamic_shape_call(attach_caplog_warnings):
    """A skipped check must not consume the one-time warning."""

    n_pix = 8 * MAX_SAFE_PATCH_SIZE
    pg = PatchedGrid(operations=[SumFlatgridOperation()], num_patches=2, jit_options=None)
    pg._warn_if_patch_too_large(keras.KerasTensor((None, 3)))
    pg._warn_if_patch_too_large(np.ones((n_pix, 3), dtype="float32"))

    messages = [r.message for r in attach_caplog_warnings.records if "PatchedGrid" in r.message]
    assert len(messages) == 1
    assert f"{n_pix // 2} pixels" in messages[0]


def test_beamform_repr():
    """Test Beamform.__repr__ returns constructor-style format."""

    b = Beamform(num_patches=1, jit_options=None)
    r = repr(b)
    assert r.startswith("Beamform(")
    assert r.endswith(")")
    assert "<" not in r
    assert "TOFCorrection" in r


def test_get_dict_callable_param_raises():
    """Generic Lambda with arbitrary callable should fail with a clear message."""
    lam = ops.Lambda(lambda x: {"data": x + 1})
    with pytest.raises(TypeError, match="generic 'lambda' operation"):
        lam.get_dict()


def test_wrapped_keras_op_get_dict_serializes_func_kwargs():
    """Keras-wrapped Lambda ops should serialize op kwargs and skip callable internals."""
    squeeze = Squeeze(axis=0)

    d = squeeze.get_dict()
    assert d["name"] == "keras.ops.squeeze"
    assert d["params"]["axis"] == 0
    assert "with_batch_dim" not in d["params"]

    d_full = squeeze.get_dict(compact=False)
    assert d_full["params"]["axis"] == 0


def test_pipeline_with_wrapped_keras_op_roundtrip():
    """Pipelines with wrapped keras ops should serialize and round-trip via config."""
    pipeline = Pipeline(
        operations=[Squeeze(axis=0)],
        jit_options=None,
    )

    config = pipeline.to_config()
    op_cfg = config["pipeline"]["operations"][0]
    assert op_cfg["name"] == "keras.ops.squeeze"
    assert op_cfg["params"]["axis"] == 0

    rebuilt = Pipeline.from_config(config, jit_options=None)
    out = rebuilt(data=np.arange(6).reshape(2, 1, 3))
    assert out["data"].shape == (2, 3)

    assert pipeline == rebuilt, "Pipeline should be equal after round-trip"


def test_add_output_keys_class_level_behavior():
    """ADD_OUTPUT_KEYS should be read from class and not serialized as params."""
    norm = ops.Normalize()
    assert norm.additional_output_keys == ["minval", "maxval"]
    assert norm.output_keys == [norm.output_key, "minval", "maxval"]

    # internal class-level output metadata should not appear in serialized params
    d = norm.get_dict(compact=False)
    assert "additional_output_keys" not in d.get("params", {})


def test_pipeline_roundtrip_preserves_pipeline_kwargs(tmp_path):
    """Pipeline YAML round-trip should preserve top-level Pipeline settings."""
    pipeline = Pipeline(
        operations=[ops.Identity()],
        with_batch_dim=False,
        jit_options=None,
        jit_kwargs={"my_flag": 1},
        name="my_pipeline",
    )

    path = tmp_path / "pipeline.yaml"
    pipeline.to_yaml(path)
    loaded = Pipeline.from_path(path)

    assert pipeline == loaded
    assert loaded.with_batch_dim is False
    assert loaded.jit_options is None
    assert loaded.jit_kwargs["my_flag"] == 1
    assert loaded.name == "my_pipeline"


def test_pipeline_from_config_rejects_with_batch_dims_typo():
    """Only `with_batch_dim` is accepted; typo `with_batch_dims` should fail."""
    config = Config(
        {
            "pipeline": {
                "operations": ["identity"],
                "with_batch_dims": False,
            },
        }
    )
    with pytest.raises(TypeError, match="with_batch_dims"):
        Pipeline.from_config(config)


def test_pipeline_from_config_requires_pipeline_key():
    """Top-level operations without a pipeline key should be rejected."""
    config = Config({"operations": ["identity"]})
    with pytest.raises(ValueError, match="missing top-level 'pipeline' key"):
        Pipeline.from_config(config)


def test_pipeline_yaml_is_portable_no_python_tuple_tag(tmp_path):
    """pipeline.to_yaml should not emit Python-specific YAML tags."""
    pipeline = Pipeline(
        operations=[ops.Normalize(output_range=(0, 255))],
        jit_options=None,
    )
    path = tmp_path / "portable.yaml"
    pipeline.to_yaml(path)

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "!!python/tuple" not in content


@run_in_backend("jax")
def test_pipeline_jax_jit_kwargs_merge_preserves_user_keys():
    """When backend is JAX, static_argnames should merge with existing jit_kwargs."""

    @ops_registry("static_param_test_op")
    class StaticParamTestOp(ops.Operation):
        STATIC_PARAMS = ["my_static"]

        def call(self, **kwargs):
            return {}

    pipeline = Pipeline(
        operations=[StaticParamTestOp()],
        jit_options=None,
        jit_kwargs={"donate_argnums": (0,), "static_argnames": "user_static"},
    )

    assert pipeline.jit_kwargs["donate_argnums"] == (0,)
    assert set(pipeline.jit_kwargs["static_argnames"]) == {"user_static", "my_static"}


def test_default_pipeline_jit_options_none():
    """Default pipeline jit_options should be None."""
    pipeline = ops.Pipeline.from_default(jit_options=None)

    assert pipeline.jit_options is None, "Default pipeline jit_options should be None"

    def _assert_not_jitted(pipeline):
        """Assert that the pipeline is not JIT compiled."""
        for operation in pipeline.operations:
            if isinstance(operation, Pipeline):
                assert operation.jit_options is None, "Nested pipeline should not have jit_options"
                _assert_not_jitted(operation)
            else:
                assert operation.jit_compile is False

    _assert_not_jitted(pipeline)
