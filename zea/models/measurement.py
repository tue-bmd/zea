"""Measurement models for inverse problems.

A measurement model describes how a clean signal :math:`x` is observed, :math:`y = A(x) + n`.
Guidance methods such as :class:`~zea.models.diffusion.DPS` use it to steer a generative
model towards samples that match the measurement.

.. doctest::

    >>> from zea.models.diffusion import DiffusionModel
    >>> from zea.models.measurement import InpaintingMeasurement

    >>> model = DiffusionModel(
    ...     input_shape=(32, 32, 1),
    ...     network_name="unet_time_conditional",
    ...     guidance="dps",
    ...     measurement_model=InpaintingMeasurement(),
    ... )  # doctest: +SKIP

Write your own by subclassing :class:`MeasurementModel` and implementing
:meth:`~MeasurementModel.forward`, :meth:`~MeasurementModel.transpose` and ``__str__``.
"""

import abc

import numpy as np
from keras import ops

from zea.internal.registry import measurement_registry


class MeasurementModel(abc.ABC):
    """Base class for measurement models.

    Defines the forward model of a specific task.

    Examples are denoising, inpainting, deblurring, etc.

    One can derive linear and non-linear measurement models from this class.

    - Linear: y = Ax + n
    - Non-linear: y = f(x) + n

    """

    @abc.abstractmethod
    def forward(self, data, *args, **kwargs):
        """Implements the forward operator A: x -> y."""
        raise NotImplementedError

    @abc.abstractmethod
    def transpose(self, data, *args, **kwargs):
        """Implements the transpose (or adjoint) of the operator A^T: y -> x."""
        raise NotImplementedError

    @abc.abstractmethod
    def __str__(self):
        """String representation of the measurement model."""
        raise NotImplementedError


@measurement_registry(name="identity")
class IdentityMeasurement(MeasurementModel):
    """Identity measurement model."""

    def forward(self, data):
        return data

    def transpose(self, data):
        return data

    def __str__(self):
        return "y = x"


@measurement_registry(name="inpainting")
class InpaintingMeasurement(MeasurementModel):
    """Inpainting measurement model.

    Inpainting is a linear measurement that masks the data with a mask.

    Formally defined as:
        y = Ax + n, where A = I * M

    Note that this generally only is the case for min_val = 0.0.
    Since we implement the measurement using `ops.where`.

    where I is the identity operator, M is the mask, and n is the noise.
    """

    def __init__(self, min_val=0.0, **kwargs):
        """Initialize the inpainting measurement model.

        Args:
            min_val: Minimum value for the mask.
            **kwargs: Additional arguments.
        """
        super().__init__(**kwargs)
        self.min_val = min_val

    def forward(self, data, mask):
        # return self.mask * data
        return ops.where(mask, data, self.min_val)

    def transpose(self, data, mask):
        # masking operation is diagonal --> A.T = A
        return self.forward(data, mask)

    def __str__(self):
        return "y = Ax + n, where A = I * M"


@measurement_registry(name="fourier_blur")
class FourierBlurMeasurement(MeasurementModel):
    """Fourier-domain blurring measurement model.

    Applies blurring by masking high frequencies in the Fourier domain.

    Formally defined as:
        y = F^(-1)(M * F(x))

    where F is the FFT, F^(-1) is the inverse FFT and M is the frequency mask.
    """

    def __init__(self, shape, cutoff_freq=0.5, smooth=True, **kwargs):
        """Initialize the Fourier blur measurement model.

        Args:
            shape: Shape of the input data (H, W), (H, W, C), or (B, H, W, C).
            cutoff_freq: Cutoff frequency as fraction of Nyquist frequency (0.0 to 1.0).
            smooth: If True, use Gaussian rolloff; otherwise use hard cutoff.
            **kwargs: Additional arguments.
        """
        super().__init__(**kwargs)
        self.cutoff_freq = cutoff_freq
        self.shape = shape

        # Precompute frequency mask
        self.freq_mask = self.make_lowpass_mask(shape=shape, cutoff_freq=cutoff_freq, smooth=smooth)

    def make_lowpass_mask(self, shape, cutoff_freq=0.1, smooth=True):
        """
        Create a low-pass Fourier mask of given shape.
        cutoff: relative frequency radius (0 < cutoff < 0.5)
        smooth: if True, use Gaussian rolloff
        """
        # Accept (H, W), (H, W, C) or (B, H, W, C)
        if len(shape) == 2:
            H, W = shape
        elif len(shape) >= 3:
            H, W = shape[-3], shape[-2]
        else:
            raise ValueError(f"Invalid shape {shape}. Expected (H, W), (H, W, C), or (B, H, W, C).")
        fy = np.fft.fftfreq(H)
        fx = np.fft.fftfreq(W)
        FX, FY = np.meshgrid(fx, fy)
        R = np.sqrt(FX**2 + FY**2)

        if smooth:
            sigma = cutoff_freq / np.sqrt(2 * np.log(2))
            mask = np.exp(-(R**2) / (2 * sigma**2))
        else:
            mask = (R < cutoff_freq).astype(np.float32)

        # Shift DC to top-left to match fft2 conventions
        # mask = np.fft.ifftshift(mask)
        return ops.convert_to_tensor(mask, dtype="float32")

    def forward(self, data):
        """Apply Fourier-domain blurring.

        Args:
            data: Input tensor of shape (B, H, W, C)

        Returns:
            Blurred data tensor.
        """
        # Convert to float32 for FFT
        data_real = ops.cast(data, "float32")
        data_imag = ops.zeros_like(data_real)

        # fft2 calculates the 2D FFT on the last two dims, so we want
        # H, W to be at the end
        data_real = ops.transpose(data_real, (0, 3, 1, 2))
        data_imag = ops.transpose(data_imag, (0, 3, 1, 2))

        # Apply FFT - expects tuple (real, imag), returns tuple (real, imag)
        fft_real, fft_imag = ops.fft2((data_real, data_imag))

        # Apply frequency mask to both real and imaginary parts
        mask_real = ops.real(self.freq_mask)  # Extract real part of complex mask
        masked_fft_real = fft_real * mask_real
        masked_fft_imag = fft_imag * mask_real

        # Apply inverse FFT
        blurred_real, blurred_imag = ops.ifft2((masked_fft_real, masked_fft_imag))

        # transpose back to original shape
        blurred_real = ops.transpose(blurred_real, (0, 2, 3, 1))

        # Take real part (imaginary should be ~0 for real input)
        blurred_data = ops.cast(blurred_real, data.dtype)

        return blurred_data

    def transpose(self, data):
        """
        transpose = forward because A^* (F^{-1} M F)^* = (F^* M^* (F^{-1})^*) = F^{-1} M F = A
        i.e. this is a self-adjoint operator.
        """
        return self.forward(data)

    def __str__(self):
        return f"y = F^(-1)(M * F(x)) filter at {self.cutoff_freq}"


@measurement_registry(name="linear_interp")
class LinearInterpMeasurement(MeasurementModel):
    r"""Linear interpolation measurement model for ultrasound image degradation modeling.

    The linear interpolation measurement model models the forward process of blending
    two components (e.g., clean tissue and haze) to simulate the observed measurement that
    contains contributions from both.

    .. math::

        \mathbf{y} = (1 - \alpha) \mathbf{x} + \alpha \mathbf{h}

    where:

    - :math:`\mathbf{x}` is the first component
    - :math:`\mathbf{h}` is the second component
    - :math:`\alpha \in [0, 1]` is the blending factor controlling the mixing ratio
    - :math:`\mathbf{y}` is the observed (blended) measurement

    Note:
        Compared to other measurement models, a second component must be provided as an
        additional argument to both :meth:`forward` and :meth:`transpose` methods.

    See Also:
        - :class:`~zea.models.diffusion.NuclearDiffusion`: Uses this for posterior sampling
        - :doc:`../notebooks/models/nuclear_dehazing_example`: Example notebook

    Example:
        .. doctest::

            from zea.models.measurement import LinearInterpMeasurement
            import numpy as np

            measurement_model = LinearInterpMeasurement()
            tissue = np.random.randn(64, 64, 1)
            haze = np.random.randn(64, 64, 1)

            # Create hazy measurement
            measurement = measurement_model.forward(tissue, haze, blend_level=0.5)
    """

    def forward(self, data, other, blend_level: float = 0.5):
        r"""Apply linear interpolation to blend two components.

        Args:
            data: First component.
            other: Second component.
            blend_level: Blending factor :math:`\alpha \in [0, 1]`. Higher values
                mean more contribution from the second component. Default is 0.5.

        Returns:
            Blended measurement.
        """
        out = (1 - blend_level) * data + blend_level * other
        return out

    def transpose(self, data, blend_level: float = 0.5):
        """Transpose operator."""
        return (1 - blend_level) * data

    def __str__(self):
        return "y = (1-α)x + αh"
