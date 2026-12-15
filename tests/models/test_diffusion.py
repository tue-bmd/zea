"""Unit tests for the pieces a :class:`~zea.models.diffusion.DiffusionModel` is made of.

End-to-end behaviour (fitting, sampling and posterior sampling) is covered in
``test_generative.py``; this module sticks to the individually testable parts:
how a measurement model and a guidance strategy are wired up, the noise schedules, the
reverse-diffusion step, and the rank penalties used for dehazing.
"""

import math

import keras
import numpy as np
import pytest
from keras import ops

from zea.models.diffusion import DPS, DiffusionModel, NuclearDiffusion
from zea.models.measurement import IdentityMeasurement, InpaintingMeasurement

TINY_DENSE = dict(
    input_shape=(2,),
    network_name="dense_time_conditional",
    network_kwargs={"widths": [8], "output_dim": 2},
)


@pytest.fixture
def model():
    """A tiny 2D diffusion model, without guidance."""
    return DiffusionModel(**TINY_DENSE, measurement_model=None, guidance=None)


class TestNetworkSelection:
    """The backbone is picked by name."""

    def test_dense_network(self, model):
        assert model.network.name == "dense_time_conditional_net"

    def test_dit_network(self):
        diffusion = DiffusionModel(
            input_shape=(16, 16, 1),
            network_name="dit_time_conditional",
            network_kwargs=dict(patch_size=4, hidden_size=16, depth=1, num_heads=2),
            measurement_model=None,
            guidance=None,
        )

        assert diffusion.network.name == "diffusion_transformer"

    def test_dense_network_needs_a_1d_input_shape(self):
        with pytest.raises(AssertionError, match="only supports 1D"):
            DiffusionModel(
                input_shape=(8, 8, 1),
                network_name="dense_time_conditional",
                measurement_model=None,
                guidance=None,
            )

    def test_unknown_network_name(self):
        with pytest.raises(ValueError, match="Invalid network name"):
            DiffusionModel(input_shape=(2,), network_name="not-a-network")


class TestMeasurementModelAndGuidanceWiring:
    """Measurement model and guidance can be given as a name, a config dict, or an object."""

    def test_by_name(self):
        diffusion = DiffusionModel(**TINY_DENSE, measurement_model="inpainting", guidance="dps")

        assert isinstance(diffusion.measurement_model, InpaintingMeasurement)
        assert isinstance(diffusion.guidance_fn, DPS)
        assert diffusion.guidance_fn.diffusion_model is diffusion
        assert diffusion.guidance_fn.measurement_model is diffusion.measurement_model

    def test_by_object(self):
        measurement_model = InpaintingMeasurement()
        diffusion = DiffusionModel(**TINY_DENSE, measurement_model=measurement_model, guidance=None)

        assert diffusion.measurement_model is measurement_model

    def test_by_config_dict(self):
        diffusion = DiffusionModel(
            **TINY_DENSE,
            measurement_model={"name": "inpainting"},
            guidance={"name": "dps", "params": {"disable_jit": True}},
        )

        assert isinstance(diffusion.measurement_model, InpaintingMeasurement)
        assert isinstance(diffusion.guidance_fn, DPS)
        assert diffusion.guidance_fn.disable_jit is True

    def test_guidance_object_is_bound_to_the_model(self):
        """A guidance object needs no model to be built: the model binds itself to it."""
        measurement_model = IdentityMeasurement()
        guidance = DPS(measurement_model, disable_jit=True)

        diffusion = DiffusionModel(**TINY_DENSE, guidance=guidance)

        assert diffusion.guidance_fn is guidance
        assert guidance.diffusion_model is diffusion
        assert diffusion.measurement_model is measurement_model

    def test_guidance_object_takes_the_model_measurement_model(self):
        measurement_model = InpaintingMeasurement()
        guidance = DPS(disable_jit=True)

        DiffusionModel(**TINY_DENSE, measurement_model=measurement_model, guidance=guidance)

        assert guidance.measurement_model is measurement_model

    def test_set_guidance(self, model):
        model.set_guidance("dps", "inpainting")

        assert isinstance(model.guidance_fn, DPS)
        assert model.guidance_fn.diffusion_model is model

        model.set_guidance(None)
        assert model.guidance_fn is None

    def test_set_guidance_keeps_the_model_measurement_model(self):
        diffusion = DiffusionModel(**TINY_DENSE, measurement_model="inpainting", guidance=None)

        diffusion.set_guidance("dds")

        assert isinstance(diffusion.guidance_fn.measurement_model, InpaintingMeasurement)

    def test_rebind_replaces_an_inherited_measurement_model(self, model):
        guidance = DPS(disable_jit=True)
        model.set_guidance(guidance, "inpainting")
        model.set_guidance(guidance, IdentityMeasurement())

        assert isinstance(guidance.measurement_model, IdentityMeasurement)

    def test_assigned_measurement_model_survives_binding(self, model):
        guidance = DPS(InpaintingMeasurement(), disable_jit=True)
        guidance.measurement_model = IdentityMeasurement()
        model.set_guidance(guidance)

        assert isinstance(model.measurement_model, IdentityMeasurement)

    def test_guidance_cannot_move_to_another_model(self, model):
        guidance = DPS(InpaintingMeasurement(), disable_jit=True)
        model.set_guidance(guidance)
        model.set_guidance(guidance)  # rebinding the same model is fine

        with pytest.raises(ValueError, match="already bound"):
            DiffusionModel(**TINY_DENSE, guidance=guidance)

    def test_guidance_rejects_the_diffusion_model(self, model):
        """The old DPS(model, operator) form points to the new one."""
        with pytest.raises(TypeError, match="no longer takes the diffusion model"):
            DPS(model, InpaintingMeasurement())

    def test_guidance_rejects_a_non_measurement_model(self):
        with pytest.raises(TypeError, match="must be a MeasurementModel"):
            DPS("inpainting")

    def test_guidance_without_a_measurement_model_is_rejected(self):
        """There is nothing to guide towards without a measurement model."""
        with pytest.raises(ValueError, match="measurement model must be provided"):
            DiffusionModel(**TINY_DENSE, measurement_model=None, guidance="dps")

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"measurement_model": 42}, "Invalid measurement_model"),
            ({"measurement_model": "inpainting", "guidance": 42}, "Invalid guidance"),
        ],
    )
    def test_rejects_anything_else(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DiffusionModel(**TINY_DENSE, **{"guidance": None, **kwargs})

    def test_config_roundtrip(self, model):
        config = model.get_config()
        restored = DiffusionModel.from_config(config)

        assert restored.get_config() == config
        assert config["network_name"] == "dense_time_conditional"


class TestDeprecatedOperatorNames:
    """The old operator names keep working, with a deprecation warning."""

    def test_operator_kwarg(self):
        with pytest.warns(DeprecationWarning, match="measurement_model"):
            diffusion = DiffusionModel(**TINY_DENSE, operator="inpainting", guidance="dps")

        assert isinstance(diffusion.measurement_model, InpaintingMeasurement)

    def test_operator_attribute(self):
        diffusion = DiffusionModel(**TINY_DENSE, measurement_model="inpainting", guidance="dps")

        with pytest.warns(DeprecationWarning, match="DiffusionModel.operator is deprecated"):
            assert diffusion.operator is diffusion.measurement_model
        with pytest.warns(DeprecationWarning, match="DiffusionGuidance.operator is deprecated"):
            assert diffusion.guidance_fn.operator is diffusion.measurement_model

        identity = IdentityMeasurement()
        with pytest.warns(DeprecationWarning):
            diffusion.operator = identity
            diffusion.guidance_fn.operator = identity
        assert diffusion.measurement_model is identity
        assert diffusion.guidance_fn.measurement_model is identity

    def test_old_module(self):
        import importlib
        import sys

        sys.modules.pop("zea.internal.operators", None)
        with pytest.warns(DeprecationWarning, match="zea.models.measurement"):
            operators = importlib.import_module("zea.internal.operators")

        assert operators.InpaintingOperator is InpaintingMeasurement


@pytest.mark.parametrize("schedule", ["diffusion_schedule", "linear_diffusion_schedule"])
class TestSchedules:
    """The noise schedules map a diffusion time onto signal and noise rates.

    Both are interchangeable, so they are held to the same contract.
    """

    def test_rates_are_variance_preserving(self, model, schedule):
        times = ops.convert_to_tensor(np.linspace(0.0, 1.0, 5, dtype="float32"))

        noise_rates, signal_rates = getattr(model, schedule)(times)

        np.testing.assert_allclose(
            ops.convert_to_numpy(noise_rates**2 + signal_rates**2), 1.0, rtol=1e-5
        )

    def test_starts_at_max_signal_and_ends_at_min(self, model, schedule):
        times = ops.convert_to_tensor(np.array([0.0, 1.0], dtype="float32"))

        _, signal_rates = getattr(model, schedule)(times)

        signal_rates = ops.convert_to_numpy(signal_rates)
        np.testing.assert_allclose(signal_rates[0], model.max_signal_rate, atol=1e-6)
        np.testing.assert_allclose(signal_rates[1], model.min_signal_rate, atol=1e-6)

    def test_signal_decays_monotonically(self, model, schedule):
        times = ops.convert_to_tensor(np.linspace(0.0, 1.0, 8, dtype="float32"))

        _, signal_rates = getattr(model, schedule)(times)

        assert np.all(np.diff(ops.convert_to_numpy(signal_rates)) < 0)

    def test_works_on_the_shapes_sampling_uses(self, model, schedule, rng):
        """Sampling broadcasts a per-image time over the image dimensions."""
        times = ops.convert_to_tensor(rng.random((3, 1, 1, 1)).astype("float32"))

        noise_rates, signal_rates = getattr(model, schedule)(times)

        assert noise_rates.shape == signal_rates.shape == (3, 1, 1, 1)


class TestReverseDiffusionStep:
    """One step of the reverse process, deterministic (DDIM) or stochastic (DDPM)."""

    @pytest.fixture
    def step_inputs(self, rng):
        shape = (2, 2)
        return dict(
            pred_images=rng.standard_normal(shape).astype("float32"),
            pred_noises=rng.standard_normal(shape).astype("float32"),
            signal_rates=np.float32(0.9),
            next_signal_rates=np.float32(0.95),
            next_noise_rates=np.float32(np.sqrt(1 - 0.95**2)),
            shape=shape,
        )

    def test_deterministic_step_recombines_the_prediction(self, model, step_inputs):
        out = model.reverse_diffusion_step(**step_inputs, stochastic_sampling=False)

        expected = (
            step_inputs["next_signal_rates"] * step_inputs["pred_images"]
            + step_inputs["next_noise_rates"] * step_inputs["pred_noises"]
        )
        np.testing.assert_allclose(ops.convert_to_numpy(out), expected, rtol=1e-5)

    def test_stochastic_step_adds_noise(self, model, step_inputs):
        """The DDPM step differs from the DDIM one by an injected noise term."""
        deterministic = model.reverse_diffusion_step(**step_inputs, stochastic_sampling=False)
        stochastic = model.reverse_diffusion_step(**step_inputs, stochastic_sampling=True)

        assert stochastic.shape == deterministic.shape
        assert not np.allclose(
            ops.convert_to_numpy(stochastic), ops.convert_to_numpy(deterministic)
        )


class TestNuclearPenalties:
    """The rank penalties that keep the estimated haze low-rank."""

    @pytest.fixture
    def frames(self, rng):
        return rng.standard_normal((2, 3, 4, 4, 1)).astype("float32")

    def test_nuclear_norm_penalty_is_lower_for_a_rank_one_stack(self):
        """Identical frames span a single direction, so the penalty is smaller."""
        frames = np.tile(np.ones((1, 1, 4, 4, 1), dtype="float32"), (1, 3, 1, 1, 1))

        rank_one = float(NuclearDiffusion.nuclear_norm_penalty(frames))
        full_rank = float(
            NuclearDiffusion.nuclear_norm_penalty(
                np.random.default_rng(0).standard_normal((1, 3, 4, 4, 1)).astype("float32")
            )
        )

        assert rank_one < full_rank

    def test_weighted_penalty_leans_on_the_tail_of_the_spectrum(self, frames):
        """Weighting the smaller singular values more gives a larger penalty."""
        plain = float(NuclearDiffusion.nuclear_norm_penalty(frames))
        weighted = float(NuclearDiffusion.weighted_nuclear_norm_penalty(frames))

        assert weighted > plain

    def test_weight_factor_scales_the_penalty(self, frames):
        light = float(NuclearDiffusion.weighted_nuclear_norm_penalty(frames, weight_factor=1.0))
        heavy = float(NuclearDiffusion.weighted_nuclear_norm_penalty(frames, weight_factor=4.0))

        assert heavy > light


def test_test_step_reports_both_losses(model, rng):
    """``model.evaluate`` runs the custom test step and tracks noise and image loss."""
    import keras

    model.compile(optimizer=keras.optimizers.Adam(), loss=keras.losses.MeanSquaredError())
    data = rng.standard_normal((8, 2)).astype("float32")

    results = model.evaluate(data, batch_size=4, verbose=0, return_dict=True)

    assert {"n_loss", "i_loss"} <= set(results)
    assert all(np.isfinite(value) for value in results.values())


@pytest.mark.parametrize(
    ("network_name", "input_shape", "network_kwargs", "time_shape"),
    [
        ("dense_time_conditional", (2,), {"widths": [8], "output_dim": 2}, (1, 1)),
        (
            "unet_time_conditional",
            (16, 16, 1),
            {"widths": [8, 16], "block_depth": 1},
            (1, 1, 1, 1),
        ),
        (
            "dit_time_conditional",
            (16, 16, 1),
            {"patch_size": 4, "hidden_size": 16, "depth": 1, "num_heads": 2, "embedding_dims": 8},
            (1, 1, 1, 1),
        ),
    ],
)
def test_mixed_precision_keeps_time_embedding_in_float32(
    network_name, input_shape, network_kwargs, time_shape
):
    """Under mixed_float16, the time embedding runs in float32 while the body runs in float16."""
    previous_policy = keras.mixed_precision.dtype_policy().name
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        diffusion = DiffusionModel(
            input_shape=input_shape,
            network_name=network_name,
            network_kwargs=network_kwargs,
            measurement_model=None,
            guidance=None,
        )
        for net in (diffusion.network, diffusion.ema_network):
            emb_layer = next(
                layer for layer in net.layers if isinstance(layer, keras.layers.Lambda)
            )
            assert keras.backend.standardize_dtype(emb_layer.compute_dtype) == "float32"

        x = ops.ones((1, *input_shape), dtype="float32")
        # 0.5678 loses ~0.44 rad at freq=1000 if quantized to float16 before embedding
        t_val = 0.5678
        t = ops.full(time_shape, t_val, dtype="float32")

        assert keras.backend.standardize_dtype(diffusion.network([x, t]).dtype) == "float16"
        assert keras.backend.standardize_dtype(diffusion([x, t]).dtype) == "float32"

        emb_layer = next(
            layer for layer in diffusion.network.layers if isinstance(layer, keras.layers.Lambda)
        )
        emb_probe = keras.Model(diffusion.network.inputs, emb_layer.output, autocast=False)
        emb = emb_probe([x, t])
        assert keras.backend.standardize_dtype(emb.dtype) == "float32"

        dims = emb.shape[-1]
        frequencies = np.exp(np.linspace(np.log(1.0), np.log(1000.0), dims // 2))
        angular_speeds = 2.0 * math.pi * frequencies * t_val
        expected = np.concatenate([np.sin(angular_speeds), np.cos(angular_speeds)])
        np.testing.assert_allclose(
            ops.convert_to_numpy(emb).ravel(), expected, rtol=1e-3, atol=1e-3
        )
    finally:
        keras.mixed_precision.set_global_policy(previous_policy)
