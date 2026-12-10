"""Layers used in zea.models"""

import math

import keras
from keras import layers, ops


@keras.saving.register_keras_serializable()
def sinusoidal_embedding(x, embedding_min_frequency, embedding_max_frequency, embedding_dims):
    """Sinusoidal embedding layer.

    Computes frequencies, phase angles, and ``sin``/``cos`` in at least
    ``float32`` (preserving ``float64``) and casts back to ``x.dtype``.
    Running the phase math in ``float16``/``bfloat16`` overflows or loses
    phase precision at high frequencies (e.g. ``embedding_max_frequency=1000``).
    """
    input_dtype = keras.backend.standardize_dtype(x.dtype)
    compute_dtype = "float64" if input_dtype == "float64" else "float32"
    x = ops.cast(x, compute_dtype)
    min_freq = ops.convert_to_tensor(embedding_min_frequency, dtype=compute_dtype)
    max_freq = ops.convert_to_tensor(embedding_max_frequency, dtype=compute_dtype)
    frequencies = ops.exp(
        ops.linspace(
            ops.log(min_freq),
            ops.log(max_freq),
            embedding_dims // 2,
            dtype=compute_dtype,
        )
    )
    angular_speeds = ops.cast(2.0 * math.pi * frequencies, compute_dtype)
    embeddings = ops.concatenate(
        [ops.sin(angular_speeds * x), ops.cos(angular_speeds * x)], axis=-1
    )
    return ops.cast(embeddings, input_dtype)


def ResidualBlock(width, normalization="batch_norm"):
    """Residual block with swish activation.

    Args:
        width: Number of filters.
        normalization: Normalization type. One of ``"batch_norm"`` or
            ``"group_norm"``. Defaults to ``"batch_norm"``.
    """

    def apply(x):
        input_width = ops.shape(x)[3]
        if input_width == width:
            residual = x
        else:
            residual = layers.Conv2D(width, kernel_size=1)(x)
        if normalization == "group_norm":
            x = layers.GroupNormalization(groups=min(32, width))(x)
        else:
            x = layers.BatchNormalization(center=False, scale=False)(x)
        x = layers.Conv2D(width, kernel_size=3, padding="same", activation="swish")(x)
        x = layers.Conv2D(width, kernel_size=3, padding="same")(x)
        x = layers.Add()([x, residual])
        return x

    return apply


def DownBlock(width, block_depth, normalization="batch_norm"):
    """Downsampling block with residual connections."""

    def apply(x):
        x, skips = x
        for _ in range(block_depth):
            x = ResidualBlock(width, normalization=normalization)(x)
            skips.append(x)
        x = layers.AveragePooling2D(pool_size=2)(x)
        return x

    return apply


def UpBlock(width, block_depth, normalization="batch_norm"):
    """Upsampling block with residual connections."""

    def apply(x):
        x, skips = x
        x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
        for _ in range(block_depth):
            x = layers.Concatenate()([x, skips.pop()])
            x = ResidualBlock(width, normalization=normalization)(x)
        return x

    return apply
