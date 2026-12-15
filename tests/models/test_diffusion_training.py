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
