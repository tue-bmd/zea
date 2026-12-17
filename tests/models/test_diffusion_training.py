"""Tests for training diffusion and flow matching models with ``fit``.

Each test runs on both backends that implement the train step (TensorFlow and
JAX), in a worker process for that backend.
"""

import keras
import numpy as np
import pytest

from .. import DEFAULT_TEST_SEED, run_in_backend

MODEL_NAMES = ["diffusion", "flow_matching"]
LEARNING_RATE = 0.1


def _make_model(model_name):
    from zea.models.diffusion import DiffusionModel
    from zea.models.flow_matching import FlowMatchingModel

    model_class = {"diffusion": DiffusionModel, "flow_matching": FlowMatchingModel}[model_name]
    return model_class(
        input_shape=(2,),
        network_name="dense_time_conditional",
        network_kwargs={"widths": [8], "output_dim": 2},
    )


def _data():
    return np.random.default_rng(DEFAULT_TEST_SEED).standard_normal((8, 2)).astype("float32")


def _fit_one_step(model):
    """Fit ``model`` on one batch, and return its network weights before and after."""
    before = model.network.get_weights()
    history = model.fit(_data(), batch_size=8, epochs=1, shuffle=False, verbose=0)
    assert all(np.isfinite(values).all() for values in history.history.values())
    return before, model.network.get_weights()


def _check_ema_tracks_the_network(model_name):
    keras.utils.set_random_seed(DEFAULT_TEST_SEED)
    model = _make_model(model_name)
    model.compile(
        optimizer=keras.optimizers.SGD(LEARNING_RATE), loss=keras.losses.MeanSquaredError()
    )

    # The EMA network starts as a copy of the network, not with its own random weights
    for weight, ema_weight in zip(model.network.get_weights(), model.ema_network.get_weights()):
        np.testing.assert_array_equal(weight, ema_weight)

    before, after = _fit_one_step(model)

    assert any(not np.allclose(b, a) for b, a in zip(before, after)), "network did not train"
    for b, a, ema in zip(before, after, model.ema_network.get_weights()):
        np.testing.assert_allclose(ema, model.ema_val * b + (1 - model.ema_val) * a, atol=1e-6)


def _check_regularizers_affect_training(model_name):
    keras.utils.set_random_seed(DEFAULT_TEST_SEED)
    plain = _make_model(model_name)
    regularized = _make_model(model_name)
    regularized.set_weights(plain.get_weights())

    # L2(0.5) adds exactly the kernel itself to its gradient
    index, kernel = next(
        (i, v) for i, v in enumerate(regularized.network.trainable_variables) if "kernel" in v.path
    )
    kernel.regularizer = keras.regularizers.L2(0.5)

    for model in (plain, regularized):
        model.compile(
            optimizer=keras.optimizers.SGD(LEARNING_RATE), loss=keras.losses.MeanSquaredError()
        )
    before, plain_after = _fit_one_step(plain)
    _, regularized_after = _fit_one_step(regularized)

    trainable_index = [id(v) for v in plain.network.weights].index(
        id(plain.network.trainable_variables[index])
    )
    np.testing.assert_allclose(
        regularized_after[trainable_index] - plain_after[trainable_index],
        -LEARNING_RATE * before[trainable_index],
        atol=1e-5,
    )


def _check_mixed_precision_scales_the_loss(model_name):
    keras.utils.set_random_seed(DEFAULT_TEST_SEED)
    full = _make_model(model_name)
    full.compile(
        optimizer=keras.optimizers.SGD(LEARNING_RATE), loss=keras.losses.MeanSquaredError()
    )

    previous_policy = keras.mixed_precision.dtype_policy().name
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        mixed = _make_model(model_name)
        mixed.set_weights(full.get_weights())
        # Same noise and diffusion times in both steps
        # (a NumPy copy: under JAX, `fit` donates the buffers of the state it trains)
        seed_state = keras.ops.convert_to_numpy(full.train_seed_generator.state)
        mixed.train_seed_generator.state.assign(seed_state)
        # A small initial scale, so the first step cannot overflow and get skipped
        optimizer = keras.optimizers.LossScaleOptimizer(
            keras.optimizers.SGD(LEARNING_RATE), initial_scale=256.0
        )
        mixed.compile(optimizer=optimizer, loss=keras.losses.MeanSquaredError())

        before, full_after = _fit_one_step(full)
        _, mixed_after = _fit_one_step(mixed)
    finally:
        keras.mixed_precision.set_global_policy(previous_policy)

    # The optimizer divides the gradients by the loss scale. Without scaling the
    # loss first, the mixed-precision step would be 256 times too small. The
    # sinusoidal time embedding stays in float32, so only float16 rounding in
    # the rest of the network remains.
    full_step = np.concatenate([(a - b).ravel() for a, b in zip(full_after, before)])
    mixed_step = np.concatenate([(a - b).ravel() for a, b in zip(mixed_after, before)])
    np.testing.assert_allclose(mixed_step, full_step, rtol=1e-2, atol=1e-3)


def _check_per_sample_loss_trains(model_name):
    model = _make_model(model_name)
    model.compile(
        optimizer=keras.optimizers.SGD(LEARNING_RATE), loss=keras.losses.mean_squared_error
    )
    before, after = _fit_one_step(model)
    assert any(not np.allclose(b, a) for b, a in zip(before, after)), "network did not train"


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("tensorflow")
def test_ema_tracks_the_network_tensorflow(model_name):
    _check_ema_tracks_the_network(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_ema_tracks_the_network_jax(model_name):
    _check_ema_tracks_the_network(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("tensorflow")
def test_regularizers_affect_training_tensorflow(model_name):
    _check_regularizers_affect_training(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_regularizers_affect_training_jax(model_name):
    _check_regularizers_affect_training(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("tensorflow")
def test_mixed_precision_scales_the_loss_tensorflow(model_name):
    _check_mixed_precision_scales_the_loss(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_mixed_precision_scales_the_loss_jax(model_name):
    _check_mixed_precision_scales_the_loss(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("tensorflow")
def test_per_sample_loss_trains_tensorflow(model_name):
    _check_per_sample_loss_trains(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_per_sample_loss_trains_jax(model_name):
    _check_per_sample_loss_trains(model_name)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_compiled_metrics_are_rejected(model_name):
    model = _make_model(model_name)
    loss = keras.losses.MeanSquaredError()
    with pytest.raises(ValueError, match="compiled metrics"):
        model.compile(optimizer="sgd", loss=loss, metrics=["mse"])
    with pytest.raises(ValueError, match="compiled metrics"):
        model.compile("sgd", loss, None, ["mse"])


def _check_empty_metrics_train(model_name):
    model = _make_model(model_name)
    model.compile(
        optimizer="sgd", loss=keras.losses.MeanSquaredError(), metrics=[], weighted_metrics=[]
    )
    _fit_one_step(model)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_empty_metrics_train_jax(model_name):
    _check_empty_metrics_train(model_name)


def _custom_network(conditional, name="custom"):
    """A functional time-conditional network on 2-vectors, with a 1-vector condition."""
    inputs = [keras.Input((2,)), keras.Input((1,))] + ([keras.Input((1,))] if conditional else [])
    hidden = keras.layers.Dense(8, activation="relu", name="hidden")(
        keras.layers.Concatenate()(inputs)
    )
    return keras.Model(inputs, keras.layers.Dense(2)(hidden), name=name)


def _make_custom_model(model_name, conditional, ema=False):
    from zea.models.diffusion import DiffusionModel
    from zea.models.flow_matching import FlowMatchingModel

    model_class = {"diffusion": DiffusionModel, "flow_matching": FlowMatchingModel}[model_name]
    network = _custom_network(conditional)
    ema_network = None
    if ema:
        ema_network = _custom_network(conditional, name="custom_ema")
        ema_network.set_weights(network.get_weights())
    return model_class(
        input_shape=(2,), network=network, ema_network=ema_network, conditional=conditional
    )


def _check_custom_network_trains(model_name, conditional, ema):
    keras.utils.set_random_seed(DEFAULT_TEST_SEED)
    model = _make_custom_model(model_name, conditional, ema)
    model.compile(
        optimizer=keras.optimizers.SGD(LEARNING_RATE), loss=keras.losses.MeanSquaredError()
    )
    assert model.network.name == "custom"
    assert model.ema_network.name == ("custom_ema" if ema else "custom")
    variables = {id(v) for v in model.trainable_variables}
    assert variables == {id(v) for v in model.network.trainable_variables}

    x = _data()
    condition = np.linspace(-1, 1, len(x), dtype="float32")[:, None]
    before = model.network.get_weights()
    if conditional:
        model.fit(x, condition, batch_size=8, shuffle=False, verbose=0)
    else:
        model.fit(x, batch_size=8, shuffle=False, verbose=0)
    after = model.network.get_weights()

    # The kernel of the hidden layer has a row per input feature: x (2), time (1), condition (1)
    rows_trained = ~np.isclose(before[0], after[0]).all(axis=1)
    assert rows_trained[:3].all()
    if conditional:
        assert rows_trained[3], "the condition did not reach the network"
    for b, a, ema_weight in zip(before, after, model.ema_network.get_weights()):
        np.testing.assert_allclose(
            ema_weight, model.ema_val * b + (1 - model.ema_val) * a, atol=1e-6
        )


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("conditional, ema", [(False, False), (True, True)])
@run_in_backend("tensorflow")
def test_custom_network_trains_tensorflow(model_name, conditional, ema):
    _check_custom_network_trains(model_name, conditional, ema)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("conditional, ema", [(False, False), (True, True)])
@run_in_backend("jax")
def test_custom_network_trains_jax(model_name, conditional, ema):
    _check_custom_network_trains(model_name, conditional, ema)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_custom_network_round_trips_through_config(model_name):
    model = _make_custom_model(model_name, conditional=False)
    config = model.get_config()
    assert config["network_name"] is None
    restored = type(model).from_config(config)
    assert [w.shape for w in restored.network.weights] == [w.shape for w in model.network.weights]
    assert restored.network is not model.network
    assert restored.sample(n_samples=2, n_steps=2, seed=DEFAULT_TEST_SEED).shape == (2, 2)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_default_config_is_unchanged(model_name):
    config = _make_model(model_name).get_config()
    assert config["network_name"] == "dense_time_conditional"
    assert "network" not in config and "conditional" not in config


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_unconditional_model_ignores_targets(model_name):
    model = _make_model(model_name)
    model.compile(optimizer="sgd", loss=keras.losses.MeanSquaredError())
    x = _data()
    # Targets of any shape are ignored, as before conditioning existed
    model.fit(x, np.zeros((len(x), 5), "float32"), batch_size=8, verbose=0)


def test_ema_network_must_match_the_network():
    from zea.models.flow_matching import FlowMatchingModel

    with pytest.raises(ValueError, match="ema_network"):
        FlowMatchingModel(
            input_shape=(2,),
            network=_custom_network(conditional=False),
            ema_network=_custom_network(conditional=True),
        )


def test_conditional_model_needs_a_condition():
    model = _make_custom_model("flow_matching", conditional=True)
    with pytest.raises(ValueError, match="condition"):
        model._unpack_training_batch((_data(),))


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@run_in_backend("jax")
def test_subclass_without_condition_argument_trains(model_name):
    """A subclass that overrides ``denoise`` as before conditioning existed still trains."""
    base = type(_make_model(model_name))

    class OldStyleModel(base):
        def denoise(self, noisy_images, noise_rates, signal_rates, training, network=None):
            return super().denoise(noisy_images, noise_rates, signal_rates, training, network)

    model = OldStyleModel(
        input_shape=(2,),
        network_name="dense_time_conditional",
        network_kwargs={"widths": [8], "output_dim": 2},
    )
    model.compile(optimizer="sgd", loss=keras.losses.MeanSquaredError())
    _fit_one_step(model)
    assert model.sample(n_samples=2, n_steps=2, seed=DEFAULT_TEST_SEED).shape == (2, 2)


@pytest.mark.parametrize(
    "build_kwargs",
    [{"network_name": "unet_time_conditional"}, {"network_kwargs": {"widths": [8]}}],
)
def test_network_and_network_name_are_exclusive(build_kwargs):
    from zea.models.flow_matching import FlowMatchingModel

    with pytest.raises(ValueError, match="not both"):
        FlowMatchingModel(
            input_shape=(2,), network=_custom_network(conditional=False), **build_kwargs
        )


def test_network_name_defaults_to_the_unet():
    from zea.models.flow_matching import FlowMatchingModel

    model = FlowMatchingModel(input_shape=(8, 8, 1), network_kwargs={"widths": [8, 16]})
    assert model.network_name == "unet_time_conditional"
    assert model.get_config()["network_name"] == "unet_time_conditional"
