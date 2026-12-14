"""Tests for the measurement models in :mod:`zea.models.measurement`."""

import numpy as np
import pytest
from keras import ops

from zea.models.measurement import (
    FourierBlurMeasurement,
    IdentityMeasurement,
    InpaintingMeasurement,
    LinearInterpMeasurement,
)

SHAPE = (2, 8, 8, 1)
MASK = np.random.default_rng(0).random(SHAPE) > 0.5


@pytest.mark.parametrize(
    ("measurement_model", "kwargs"),
    [
        (IdentityMeasurement(), {}),
        (InpaintingMeasurement(), {"mask": MASK}),
        (FourierBlurMeasurement(shape=SHAPE), {}),
        (FourierBlurMeasurement(shape=SHAPE[1:3], cutoff_freq=0.2, smooth=False), {}),
        (LinearInterpMeasurement(), {"blend_level": 0.3}),
    ],
)
def test_transpose_is_adjoint(measurement_model, kwargs):
    """<A x, y> == <x, A^T y>, which DDS relies on."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(SHAPE).astype("float32")
    y = rng.standard_normal(SHAPE).astype("float32")

    if isinstance(measurement_model, LinearInterpMeasurement):
        # forward(x, other) is affine in x; its linear part is (1 - alpha) x.
        Ax = measurement_model.forward(x, np.zeros_like(x), **kwargs)
    else:
        Ax = measurement_model.forward(x, **kwargs)
    ATy = measurement_model.transpose(y, **kwargs)

    lhs = np.sum(ops.convert_to_numpy(Ax) * y)
    rhs = np.sum(x * ops.convert_to_numpy(ATy))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-4, atol=1e-4)
    assert str(measurement_model).startswith("y =")


def test_fourier_blur_removes_high_frequencies():
    measurement_model = FourierBlurMeasurement(shape=SHAPE, cutoff_freq=0.1)
    checkerboard = 2.0 * (np.indices(SHAPE[1:3]).sum(axis=0) % 2) - 1  # zero mean
    data = np.broadcast_to(checkerboard[None, ..., None], SHAPE).astype("float32")

    blurred = ops.convert_to_numpy(measurement_model.forward(data))

    np.testing.assert_allclose(blurred, 0.0, atol=1e-3)


def test_fourier_blur_rejects_1d_shape():
    with pytest.raises(ValueError, match="Invalid shape"):
        FourierBlurMeasurement(shape=(8,))
