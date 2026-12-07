import keras
import numpy as np
import scipy.signal
from keras import ops

from zea import log
from zea.func import split_seed
from zea.func.tensor import (
    extend_n_dims,
    split_into_windows,
)
from zea.internal.utils import deprecated
from zea.utils import ProgressBar


def demodulate_not_jitable(
    rf_data,
    sampling_frequency=None,
    demodulation_frequency=None,
    bandwidth=None,
    filter_coeff=None,
):
    """Demodulates an RF signal to complex base-band (IQ).

    Demodulates the radiofrequency (RF) bandpass signals and returns the
    Inphase/Quadrature (I/Q) components. IQ is a complex whose real (imaginary)
    part contains the in-phase (quadrature) component.

    This function operates (i.e. demodulates) on the RF signal over the
    (fast-) time axis which is assumed to be the last axis.

    Args:
        rf_data (ndarray): real valued input array of size [..., n_ax, n_el].
            second to last axis is fast-time axis.
        sampling_frequency (float): the sampling frequency of the RF signals (in Hz).
            Only not necessary when filter_coeff is provided.
        demodulation_frequency (float, optional): Modulation frequency (in Hz).
        bandwidth (float, optional): Bandwidth of RF signal in % of center
            frequency. Defaults to None.
            The bandwidth in % is defined by:
            B = Bandwidth_in_% = Bandwidth_in_Hz*(100/center_frequency).
            The cutoff frequency:
            Wn = Bandwidth_in_Hz/sampling_frequency, i.e:
            Wn = B*(center_frequency/100)/sampling_frequency.
        filter_coeff (list, optional): (b, a), numerator and denominator coefficients
            of FIR filter for quadratic band pass filter. All other parameters are ignored
            if filter_coeff are provided. Instead the given filter_coeff is directly used.
            If not provided, a filter is derived from the other params (sampling_frequency,
            center_frequency, bandwidth).
            see https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lfilter.html

    Returns:
        iq_data (ndarray): complex valued base-band signal.

    """
    rf_data = ops.convert_to_numpy(rf_data)
    assert np.isreal(rf_data).all(), f"RF must contain real RF signals, got {rf_data.dtype}"

    input_shape = rf_data.shape
    n_dim = len(input_shape)
    if n_dim > 2:
        *_, n_ax, n_el = input_shape
    else:
        n_ax, n_el = input_shape

    if filter_coeff is None:
        assert sampling_frequency is not None, "provide sampling_frequency when no filter is given."
        # Time vector
        t = np.arange(n_ax) / sampling_frequency
        t0 = 0
        t = t + t0

        # Estimate center frequency
        if demodulation_frequency is None:
            # Keep a maximum of 100 randomly selected scanlines
            idx = np.arange(n_el)
            if n_el > 100:
                idx = np.random.permutation(idx)[:100]
            # Power Spectrum
            P = np.sum(
                np.abs(np.fft.fft(np.take(rf_data, idx, axis=-1), axis=-2)) ** 2,
                axis=-1,
            )
            P = P[: n_ax // 2]
            # Carrier frequency
            idx = np.sum(np.arange(n_ax // 2) * P) / np.sum(P)
            demodulation_frequency = idx * sampling_frequency / n_ax

        # Normalized cut-off frequency
        if bandwidth is None:
            Wn = min(2 * demodulation_frequency / sampling_frequency, 0.5)
            bandwidth = demodulation_frequency * Wn
        else:
            assert np.isscalar(bandwidth), "The signal bandwidth (in %) must be a scalar."
            assert (bandwidth > 0) & (bandwidth <= 200), (  # ty: ignore[unsupported-operator]
                "The signal bandwidth (in %) must be within the interval of ]0,200]."
            )
            # bandwidth in Hz
            bandwidth = demodulation_frequency * bandwidth / 100
            Wn = bandwidth / sampling_frequency
        assert (Wn > 0) & (Wn <= 1), (
            "The normalized cutoff frequency is not within the interval of (0,1). "
            "Check the input parameters!"
        )

        # Down-mixing of the RF signals
        carrier = np.exp(-1j * 2 * np.pi * demodulation_frequency * t)
        # add the singleton dimensions
        carrier = np.reshape(carrier, (*[1] * (n_dim - 2), n_ax, 1))
        iq_data = rf_data * carrier

        # Low-pass filter
        N = 5
        b, a = scipy.signal.butter(N, Wn, "low")

        # factor 2: to preserve the envelope amplitude
        iq_data = scipy.signal.filtfilt(b, a, iq_data, axis=-2) * 2

        # Display a warning message if harmful aliasing is suspected
        # the RF signal is undersampled
        if sampling_frequency < (2 * demodulation_frequency + bandwidth):
            # lower and higher frequencies of the bandpass signal
            fL = demodulation_frequency - bandwidth / 2
            fH = demodulation_frequency + bandwidth / 2
            n = fH // (fH - fL)
            harmless_aliasing = any(
                (2 * fH / np.arange(1, n) <= sampling_frequency)
                & (sampling_frequency <= 2 * fL / np.arange(1, n))
            )
            if not harmless_aliasing:
                log.warning(
                    "rf2iq:harmful_aliasing Harmful aliasing is present: the aliases"
                    " are not mutually exclusive!"
                )
    else:
        b, a = filter_coeff
        iq_data = scipy.signal.lfilter(b, a, rf_data, axis=-2) * 2

    return iq_data


def _upsample_fft(x, upsampling_rate):
    """Upsample complex ``x`` along the last axis by zero-padding its spectrum.

    This is an ideal low-pass interpolator: the spectral copies at multiples of the input
    sampling frequency are removed entirely. The signal is treated as periodic, so a trace
    that does not decay to zero at its ends can ring slightly near the edges.
    """
    n = x.shape[-1]
    n_up = n * upsampling_rate
    real, imag = ops.fft((ops.real(x), ops.imag(x)))
    spectrum = ops.cast(real, "complex64") + 1j * ops.cast(imag, "complex64")

    n_pos = (n + 1) // 2  # DC and positive frequencies
    n_neg = n // 2  # negative frequencies (incl. Nyquist for even n)
    positive = spectrum[..., :n_pos]
    negative = spectrum[..., n - n_neg :]
    n_zeros = n_up - n
    if n % 2 == 0:
        # Split the Nyquist bin over both sides so the result stays symmetric.
        nyquist = negative[..., :1] / 2
        positive = ops.concatenate([positive, nyquist], axis=-1)
        negative = ops.concatenate([nyquist, negative[..., 1:]], axis=-1)
        n_zeros -= 1
    # Shaped from the data rather than spectrum.shape, which may hold None batch dims
    zeros = ops.repeat(ops.zeros_like(spectrum[..., :1]), n_zeros, axis=-1)
    spectrum = ops.concatenate([positive, zeros, negative], axis=-1)

    # keras.ops has no ifft: ifft(X) = conj(fft(conj(X))) / n_up
    real, imag = ops.fft((ops.real(spectrum), -ops.imag(spectrum)))
    upsampled = ops.cast(real, "complex64") - 1j * ops.cast(imag, "complex64")
    return upsampled * (upsampling_rate / n_up)


def _upsample_linear(x, upsampling_rate):
    """Upsample complex ``x`` along the last axis with linear interpolation.

    New sample ``k`` is taken at ``k / upsampling_rate`` input samples, the same time grid
    as the carrier in :func:`upmix`. The last ``upsampling_rate - 1`` samples lie past the
    final input sample and hold its value.
    """
    n = x.shape[-1]
    n_up = n * upsampling_rate
    position = ops.arange(n_up, dtype="float32") / upsampling_rate
    index = ops.cast(ops.floor(position), "int32")
    next_index = ops.minimum(index + 1, n - 1)
    weight = ops.cast(position - ops.cast(index, "float32"), "complex64")
    left = ops.take(x, index, axis=-1)
    right = ops.take(x, next_index, axis=-1)
    return left + weight * (right - left)


def upmix(iq_data, sampling_frequency, demodulation_frequency, upsampling_rate=6, method="fft"):
    """Upsamples and upmixes complex base-band signals (IQ) to RF.

    The IQ data is first upsampled by ``upsampling_rate`` and then multiplied with a
    carrier at ``demodulation_frequency``. Upsampling is a low-pass filter that has to
    remove the copies of the IQ spectrum at multiples of ``sampling_frequency``; whatever
    it leaves behind ends up next to the RF signal after mixing.

    Args:
        iq_data (ndarray): complex valued input array of size [..., n_ax, n_el]. second
            to last axis is fast-time axis.
        sampling_frequency (float): the sampling frequency of the input IQ signal (in Hz).
            resulting sampling_frequency of RF data is upsampling_rate times higher.
        demodulation_frequency (float, optional): modulation frequency (in Hz).
        upsampling_rate (int): integer upsampling factor. Defaults to 6.
        method (str): how to upsample the IQ data. ``"fft"`` (default) zero-pads the
            spectrum, an ideal low-pass filter that removes the spectral copies entirely.
            ``"linear"`` interpolates linearly, which is cheaper but only damps the copies
            (to roughly -25 dB for typical bandwidths).

    Returns:
        rf_data (ndarray): output real valued rf data.
    """
    assert ops.dtype(iq_data) in [
        "complex64",
        "complex128",
    ], "IQ must contain all complex signals."
    if method not in ("fft", "linear"):
        raise ValueError(f"method must be 'fft' or 'linear', got {method!r}.")

    input_shape = iq_data.shape
    n_dim = len(input_shape)
    if n_dim > 2:
        *_, n_ax, _ = input_shape
    else:
        n_ax, _ = input_shape

    # Time vector
    n_ax_up = n_ax * upsampling_rate
    sampling_frequency_up = sampling_frequency * upsampling_rate

    t = ops.arange(n_ax_up, dtype="float32") / sampling_frequency_up

    # Upsample along fast time, which is moved to the last axis for the FFT
    iq_data = ops.cast(iq_data, "complex64")
    if upsampling_rate == 1:
        iq_data_upsampled = iq_data
    else:
        iq_data_upsampled = ops.swapaxes(iq_data, -2, -1)
        if method == "fft":
            iq_data_upsampled = _upsample_fft(iq_data_upsampled, upsampling_rate)
        else:
            iq_data_upsampled = _upsample_linear(iq_data_upsampled, upsampling_rate)
        iq_data_upsampled = ops.swapaxes(iq_data_upsampled, -2, -1)

    # Up-mixing of the IQ signals
    t = ops.cast(t, dtype="complex64")
    demodulation_frequency = ops.cast(demodulation_frequency, dtype="complex64")
    carrier = ops.exp(1j * 2 * np.pi * demodulation_frequency * t)
    carrier = ops.reshape(carrier, (*[1] * (n_dim - 2), n_ax_up, 1))

    rf_data = iq_data_upsampled * carrier
    rf_data = ops.real(rf_data)

    return ops.cast(rf_data, "float32")


def get_band_pass_filter(num_taps, sampling_frequency, f1, f2, validate=True):
    """Band pass filter

    Compatible with ``jax.jit`` when ``numtaps`` is static. Based on ``scipy.signal.firwin`` with
    hamming window.

    Args:
        num_taps (int): number of taps in filter.
        sampling_frequency (float): sample frequency in Hz.
        f1 (float): cutoff frequency in Hz of left band edge.
        f2 (float): cutoff frequency in Hz of right band edge.
        validate (bool, optional): whether to validate the cutoff frequencies. Defaults to True.

    Returns:
        ndarray: band pass filter
    """
    sampling_frequency = ops.cast(sampling_frequency, "float32")
    f1 = ops.cast(f1, "float32")
    f2 = ops.cast(f2, "float32")

    nyq = 0.5 * sampling_frequency
    f1 = f1 / nyq
    f2 = f2 / nyq

    if validate:
        # float() raises on JAX traced values (inside jit) — skip validation then.
        try:
            f1c, f2c, nyqc = float(f1), float(f2), float(nyq)
        except Exception:
            pass  # traced values: inside a jit context, validation not possible
        else:
            if f1c <= 0 or f2c >= 1:
                raise ValueError(
                    "Invalid cutoff frequency: frequencies must be greater than 0 and "
                    f"less than fs/2. Got f1={f1c * nyqc:.1f} Hz, f2={f2c * nyqc:.1f} Hz."
                )
            if f1c >= f2c:
                raise ValueError(
                    "Invalid cutoff frequencies: must be strictly increasing. "
                    f"Got f1={f1c * nyqc:.1f} Hz, f2={f2c * nyqc:.1f} Hz."
                )

    # Build up the coefficients.
    alpha = 0.5 * (num_taps - 1)
    m = ops.arange(0, num_taps, dtype="float32") - alpha
    h = f2 * ops.sinc(f2 * m) - f1 * ops.sinc(f1 * m)

    # Get and apply the window function.
    win = np.hamming(num_taps)
    win = ops.convert_to_tensor(win, dtype=h.dtype)
    h *= win

    # Use center frequency for scaling: 0 for lowpass, 1 (Nyquist) for highpass, or band center
    scale_frequency = ops.where(f1 == 0, 0.0, ops.where(f2 == 1, 1.0, 0.5 * (f1 + f2)))
    c = ops.cos(np.pi * m * scale_frequency)
    s = ops.sum(h * c)
    h /= s

    return h


def get_low_pass_iq_filter(num_taps, sampling_frequency, center_frequency, bandwidth):
    """Design complex low-pass filter.

    The filter is a low-pass FIR filter for baseband (IQ) data, centered at 0 Hz.

    Args:
        num_taps (int): number of taps in filter.
        sampling_frequency (float): sample frequency.
        center_frequency (float): deprecated, pass 0. A non-zero value shifts the passband
            to that frequency and will be removed.
        bandwidth (float): bandwidth in Hz.

    Raises:
        ValueError: if cutoff frequency (bandwidth / 2) is not within (0, sampling_frequency / 2)

    Returns:
        ndarray: Complex-valued low-pass filter
    """
    cutoff = bandwidth / 2
    if not (0 < cutoff < sampling_frequency / 2):
        raise ValueError(
            f"Cutoff frequency must be within (0, sampling_frequency / 2), "
            f"got {cutoff} Hz, must be within (0, {sampling_frequency / 2}) Hz"
        )
    # Design real-valued low-pass filter
    lpf = scipy.signal.firwin(num_taps, cutoff, pass_zero=True, fs=sampling_frequency)
    if center_frequency:
        log.deprecated(
            "The `center_frequency` argument of get_low_pass_iq_filter is deprecated, pass 0. "
            "IQ data is baseband, so the passband should be centered at 0 Hz."
        )
    # Time relative to the middle tap
    time_points = (np.arange(num_taps) - (num_taps - 1) / 2) / sampling_frequency
    return lpf * np.exp(1j * 2 * np.pi * center_frequency * time_points)


@deprecated(replacement="keras.ops.view_as_real")
def complex_to_channels(complex_data, axis=-1):
    """Unroll complex data to separate channels.

    .. deprecated::
        Use :func:`keras.ops.view_as_real` instead. Note that ``keras.ops.view_as_real``
        always appends the real/imaginary components as the last axis.

    Args:
        complex_data (complex ndarray): complex input data.
        axis (int, optional): on which axis to extend. Defaults to -1.

    Returns:
        ndarray: real array with real and imaginary components
            unrolled over two channels at axis.
    """
    # assert ops.iscomplex(complex_data).any()
    q_data = ops.imag(complex_data)
    i_data = ops.real(complex_data)

    i_data = ops.expand_dims(i_data, axis=axis)
    q_data = ops.expand_dims(q_data, axis=axis)

    iq_data = ops.concatenate((i_data, q_data), axis=axis)
    return iq_data


@deprecated(replacement="keras.ops.view_as_complex")
def channels_to_complex(data):
    """Convert array with real and imaginary components at
    different channels to complex data array.

    .. deprecated::
        Use :func:`keras.ops.view_as_complex` instead.

    Args:
        data (ndarray): input data, with at 0 index of axis
            real component and 1 index of axis the imaginary.

    Returns:
        ndarray: complex array with real and imaginary components.
    """
    assert data.shape[-1] == 2, "Data must have two channels."
    data = ops.cast(data, "complex64")
    return data[..., 0] + 1j * data[..., 1]


def hilbert(x, N: int | None = None, axis=-1):
    """Implementation of the Hilbert transform function that computes the analytical signal.

    Operates in the Fourier domain by applying a filter that zeros out negative frequencies
    and doubles positive frequencies.

    .. note::
        This is NOT the mathematical Hilbert transform as defined in the
        `Wikipedia article <https://en.wikipedia.org/wiki/Hilbert_transform>`_,
        but instead computes the analytical signal. The implementation reproduces
        the behavior of the :func:`scipy.signal.hilbert` function.

    Args:
        x (ndarray): Input data of any shape.
        N (int, optional): Number of points to use for the FFT. If specified and greater
            than the length of the data along the specified axis, the data will be
            zero-padded. If None, uses the length of x along the specified axis.
            Defaults to None.
        axis (int, optional): Axis along which to compute the Hilbert transform.
            Defaults to -1 (last axis).

    Returns:
        ndarray: Complex analytical signal with the same shape as the input (or padded
            to length N if specified). The real part is the original signal and the
            imaginary part is the Hilbert transform of the signal.

    Raises:
        ValueError: If N is specified and is less than the length of x along the
            specified axis.

    Example:
        >>> import numpy as np
        >>> from zea.func import hilbert
        >>> x = np.array([1.0, 2.0, 3.0, 4.0])
        >>> analytical_signal = hilbert(x)
        >>> envelope = np.abs(analytical_signal)
    """

    input_shape = x.shape
    n_dim = len(input_shape)

    n_ax = input_shape[axis]

    if axis < 0:
        axis = n_dim + axis

    if N is not None:
        if N < n_ax:
            raise ValueError(f"N must be greater or equal to n_ax, got N={N}, n_ax={n_ax}")

        pad = np.maximum(N - n_ax, 0)

        pad_list = [[0, 0] for _ in range(n_dim)]
        pad_list[axis] = [0, pad]

        x = ops.pad(x, pad_list, mode="constant", constant_values=0.0)
    else:
        N = n_ax

    # Create filter to zero out negative frequencies
    # h[0] = 1, h[1:N//2] = 2, h[N//2] = 1 (if even), rest = 0
    indices = ops.arange(N, dtype="float32")
    h = ops.zeros(N, dtype="float32")

    h = ops.where(indices == 0, 1.0, h)
    h = ops.where((indices > 0) & (indices < N / 2.0), 2.0, h)
    h = ops.where((N % 2 == 0) & (indices == N / 2.0), 1.0, h)

    h = ops.cast(h, "complex64")

    idx = list(range(n_dim))
    # make sure axis gets to the end for fft (operates on last axis)
    idx.remove(axis)
    idx.append(axis)
    x = ops.transpose(x, idx)

    if x.ndim > 1:
        h = ops.reshape(h, [1] * (x.ndim - 1) + [-1])

    h = h + 1j * ops.zeros_like(h)

    Xf_r, Xf_i = ops.fft((x, ops.zeros_like(x)))

    Xf_r = ops.cast(Xf_r, "complex64")
    Xf_i = ops.cast(Xf_i, "complex64")

    Xf = Xf_r + 1j * Xf_i
    Xf = Xf * h

    # x = np.fft.ifft(Xf)
    # do manual ifft using fft
    Xf_r = ops.real(Xf)
    Xf_i = ops.imag(Xf)
    Xf_r_inv, Xf_i_inv = ops.fft((Xf_r, -Xf_i))

    Xf_i_inv = ops.cast(Xf_i_inv, "complex64")
    Xf_r_inv = ops.cast(Xf_r_inv, "complex64")
    N = ops.cast(N, "complex64")

    x = Xf_r_inv / N
    x = x + 1j * (-Xf_i_inv / N)

    # switch back to original shape
    idx = list(range(n_dim))
    idx.insert(axis, idx.pop(-1))
    x = ops.transpose(x, idx)
    return x


def _padded_analytic(x, axis):
    """Analytic signal of ``x`` along ``axis``, without circular wraparound.

    :func:`hilbert` is FFT-based and so treats the record as periodic: a strong
    near-field echo wraps onto the end of the record, where beamforming sums it into
    an unphysical brightness at depth. See
    https://github.com/tue-bmd/zea/discussions/147.

    Transforming at ``2 * n_ax``, the linear-convolution length, and cropping back
    keeps that wrapped copy out of the returned samples. The ideal Hilbert kernel
    decays as ``1 / t`` rather than terminating, so this bounds the leakage rather
    than removing it: the residual stays below ``0.64 / n_ax`` of the peak.

    Args:
        x (Tensor): Real-valued input.
        axis (int): Fast-time (axial) axis to transform along.

    Returns:
        Tensor: Complex analytic signal, with the same shape as ``x``.
    """
    n_ax = x.shape[axis]
    analytic = hilbert(x, N=2 * n_ax, axis=axis)
    return ops.take(analytic, ops.arange(n_ax), axis=axis)


def demodulate(data, demodulation_frequency, sampling_frequency, axis=-3, pad_fast_time=True):
    """Demodulates the input data to baseband. The function computes the analytical
    signal (the signal with negative frequencies removed) and then shifts the spectrum
    of the signal to baseband by multiplying with a complex exponential. Where the
    spectrum was centered around `center_frequency` before, it is now centered around
    0 Hz. The baseband IQ data are complex-valued. The real and imaginary parts
    are stored in two real-valued channels.

    Args:
        data (ops.Tensor): The input data to demodulate of shape `(..., axis, ..., 1)`.
        demodulation_frequency (float): The center frequency of the signal.
        sampling_frequency (float): The sampling frequency of the signal.
        axis (int, optional): The axis along which to demodulate. Defaults to -3.
        pad_fast_time (bool, optional): Avoid circular wraparound in the analytic-signal
            transform. See :func:`_padded_analytic`. Defaults to ``True``.

    Returns:
        ops.Tensor: The demodulated IQ data of shape `(..., axis, ..., 2)`.
    """
    # Compute the analytical signal
    if pad_fast_time:
        analytical_signal = _padded_analytic(data, axis)
    else:
        analytical_signal = hilbert(data, axis=axis)

    # Define frequency indices
    frequency_indices = ops.arange(analytical_signal.shape[axis])

    # Expand the frequency indices to match the shape of the RF data
    indexing = [None] * data.ndim
    indexing[axis] = slice(None)
    indexing = tuple(indexing)
    frequency_indices_shaped_like_rf = frequency_indices[indexing]

    # Cast to complex64
    demodulation_frequency = ops.cast(demodulation_frequency, dtype="complex64")
    sampling_frequency = ops.cast(sampling_frequency, dtype="complex64")
    frequency_indices_shaped_like_rf = ops.cast(frequency_indices_shaped_like_rf, dtype="complex64")

    # Shift to baseband
    phasor_exponent = (
        -1j
        * 2
        * np.pi
        * demodulation_frequency
        * frequency_indices_shaped_like_rf
        / sampling_frequency
    )
    iq_data_signal_complex = analytical_signal * ops.exp(phasor_exponent)

    # Split the complex signal into two channels
    iq_data_two_channel = ops.view_as_real(ops.squeeze(iq_data_signal_complex, axis=-1))

    return iq_data_two_channel


def compute_time_to_peak(waveform, center_frequency, waveform_sampling_frequency=250e6):
    """Compute the time of the peak of the envelope of a waveform or a stack of waveforms.

    Args:
        waveform (ndarray): The waveform of shape (n_samples), or a stack of them of
            shape (n_waveforms, n_samples).
        center_frequency (float or ndarray): The center frequency in Hz, either a scalar
            (or size-1 array) or, for a stack, one per waveform of shape (n_waveforms,).
        waveform_sampling_frequency (float): The sampling frequency of the waveform in Hz.

    Returns:
        float or ndarray: The time to peak in seconds, a scalar for a single waveform
            or of shape (n_waveforms,) for a stack.
    """
    waveform = ops.convert_to_tensor(waveform)
    n_samples = waveform.shape[-1]
    if n_samples == 0:
        raise ValueError("Waveform has zero samples.")

    center_frequency = ops.convert_to_tensor(center_frequency)
    batch_shape = tuple(waveform.shape[:-1])
    if ops.size(center_frequency) == 1:
        center_frequency = ops.reshape(center_frequency, ())
    elif tuple(center_frequency.shape) != batch_shape:
        raise ValueError(
            f"center_frequency must be a scalar or have shape {batch_shape} to match the "
            f"waveforms of shape {tuple(waveform.shape)}, got {tuple(center_frequency.shape)}."
        )
    # Trailing axes for the sample and channel axes of `waveform[..., None]`
    center_frequency = ops.reshape(center_frequency, tuple(center_frequency.shape) + (1, 1))

    waveforms_iq_complex_channels = demodulate(
        waveform[..., None], center_frequency, waveform_sampling_frequency, axis=-2
    )
    waveforms_iq_complex = ops.view_as_complex(waveforms_iq_complex_channels)
    envelope = ops.abs(waveforms_iq_complex)
    peak_idx = ops.argmax(envelope, axis=-1)
    t_peak = ops.cast(peak_idx, dtype="float32") / waveform_sampling_frequency
    return t_peak


@deprecated(replacement="zea.func.ultrasound.compute_time_to_peak")
def compute_time_to_peak_stack(waveforms, center_frequencies, waveform_sampling_frequency=250e6):
    """Compute the time of the peak of each waveform in a stack of waveforms.

    .. deprecated::
        Use :func:`compute_time_to_peak`, which also accepts a stack of waveforms.

    Args:
        waveforms (ndarray): The waveforms of shape (n_waveforms, n_samples).
        center_frequencies (ndarray): The center frequencies of the waveforms in Hz of shape
            (n_waveforms,) or a scalar if all waveforms have the same center frequency.
        waveform_sampling_frequency (float): The sampling frequency of the waveforms in Hz.

    Returns:
        ndarray: The time to peak for each waveform in seconds.
    """
    return compute_time_to_peak(waveforms, center_frequencies, waveform_sampling_frequency)


def channels_to_analytic(data, axis):
    """Return the analytic signal (complex) from RF (``n_ch == 1``) or from
    two-channel I/Q (``n_ch == 2``) data.

    Args:
        data (Tensor): Tensor of shape ``(..., n_ch)`` with ``n_ch in {1, 2}``. For RF
            the analytic signal is formed with a Hilbert transform along ``axis``; for
            I/Q the two channels are read as real/imaginary parts.
        axis (int): Fast-time (axial) axis along which to Hilbert-transform RF data.

    Returns:
        Tensor: Complex tensor with the channel axis removed.
    """
    n_ch = data.shape[-1]
    if n_ch == 2:
        return ops.view_as_complex(data)
    if n_ch == 1:
        return ops.squeeze(_padded_analytic(data, axis), axis=-1)
    raise ValueError(f"Expected data with n_ch in {{1, 2}} (last axis), got n_ch={n_ch}.")


def envelope_detect(data, axis=-3):
    """Envelope detection of RF signals.

    If the input data is real, it first applies the Hilbert transform along the specified axis
    and then computes the magnitude of the resulting complex signal.
    If the input data is complex, it computes the magnitude directly.

    Args:
        data (Tensor): The beamformed data of shape (..., grid_size_z, grid_size_x, n_ch).
        axis (int): Axis along which to apply the Hilbert transform. Defaults to -3.

    Returns:
        Tensor: The envelope detected data of shape (..., grid_size_z, grid_size_x).
    """
    return ops.abs(channels_to_analytic(data, axis))


def directivity(f, theta, element_width, sound_speed, rigid_baffle=True):
    """Computes the directivity of a single element.

    Args:
        f (array-like): The input frequencies [Hz].
        theta (array-like): The angles [rad].
        element_width (float): The width of the element [m].
        sound_speed (float): The speed of sound [m/s].
        rigid_baffle (bool): Whether the element is mounted on a rigid baffle,
            impacting the directivity.

    Returns:
        array-like: The directivity of the element.
    """

    if element_width is None:
        response = ops.ones_like(theta)
        return response

    # element_width / wavelength == element_width * f / sound_speed. Using the
    # latter avoids dividing by f, so the DC bin (f == 0) stays finite: the
    # argument is 0 and sinc(0) == 1 (isotropic directivity), the correct limit.
    response = ops.sinc(element_width * f / sound_speed * ops.sin(theta))
    if not rigid_baffle:
        response *= ops.cos(theta)
    return response


def square_wave_apodization(n_el: int, block_size: float):
    """Return a square wave apodization of alternating ``+1`` / ``-1`` blocks.

    Used for incoherent beamforming.

    Args:
        n_el (int): Total number of elements in the array.
        block_size (float): Number of elements that will be high/low. Can be a float.

    Returns:
        Tensor: Apodization of shape ``(n_el,)`` with values in ``{-1, +1}``.

    Example:
        .. code-block:: text

            +1 +1 +1 +1             +1 +1 +1 +1
                        -1 -1 -1 -1

            <----------> block_size = 4, n_el = 12
    """
    if not block_size > 0:  # also rejects NaN
        raise ValueError(f"block_size must be a positive number, got {block_size}.")

    # Which block each element falls in; even blocks are high, odd blocks are low.
    # Indexing the elements directly (rather than sampling a square wave over a
    # normalized axis) keeps every block exactly `block_size` wide, including a
    # partial trailing block when `n_el` is not a multiple of `block_size`.
    block_index = ops.floor(ops.arange(n_el, dtype="float32") / block_size)
    return ops.where(ops.mod(block_index, 2.0) == 0.0, 1.0, -1.0)


def apply_aligned_apodization(data, apodization, with_batch_dim):
    """Multiply aligned data by a per-pixel, per-transmit weight.

    Used by :class:`~zea.ops.PfieldWeighting` and
    :class:`~zea.ops.AlignedApodization` to scale or mask out a transmit's
    contribution to a pixel before the receive-aperture and transmit sums
    (e.g. compounding, or scanline/line-by-line imaging where only one
    transmit should contribute per pixel). This weights the *transmit* axis;
    for per-element (receive-channel) weighting see
    :func:`apply_receive_apodization`.

    Args:
        data (Tensor): Aligned data, ``((batch_size,) n_tx, n_pix, n_el, n_ch)``.
        apodization (Tensor): Weight of shape ``(n_pix, n_tx)``.
        with_batch_dim (bool): Whether `data` carries a leading batch dimension.

    Returns:
        Tensor: Weighted data, same shape as `data`.
    """
    # Swap (n_pix, n_tx) to (n_tx, n_pix)
    apodization = ops.swapaxes(apodization, 0, 1)

    # Add batch dimension if needed
    if with_batch_dim:
        apodization = ops.expand_dims(apodization, axis=0)

    append_n_dims = ops.ndim(data) - ops.ndim(apodization)
    apodization = extend_n_dims(apodization, axis=-1, n_dims=append_n_dims)

    # Match the signal dtype so a low-precision (bfloat16) signal is not up-cast.
    apodization = ops.cast(apodization, data.dtype)

    return data * apodization


def apply_receive_apodization(data, apodization, with_batch_dim):
    """Multiply aligned data by a per-pixel, per-element (receive-aperture) weight.

    Used by :class:`~zea.ops.ReceiveApodization` to apply a custom
    receive-aperture apodization: it weights each receive element's
    contribution to a pixel before the receive-channel sum. This is the
    element-wise counterpart of the built-in f-number mask
    (:func:`zea.beamform.beamformer.fnumber_mask`), and is orthogonal to
    :func:`apply_aligned_apodization`, which weights the *transmit* axis.

    Args:
        data (Tensor): Aligned data, ``((batch_size,) n_tx, n_pix, n_el, n_ch)``.
        apodization (Tensor): Weight of shape ``(n_pix, n_el)``.
        with_batch_dim (bool): Whether `data` carries a leading batch dimension.

    Returns:
        Tensor: Weighted data, same shape as `data`.
    """
    # (n_pix, n_el) -> insert the transmit axis in front of n_pix: (1, n_pix, n_el)
    apodization = ops.expand_dims(apodization, axis=0)

    # Add batch dimension if needed
    if with_batch_dim:
        apodization = ops.expand_dims(apodization, axis=0)

    # Append the trailing channel axis/axes so it broadcasts over n_ch
    append_n_dims = ops.ndim(data) - ops.ndim(apodization)
    apodization = extend_n_dims(apodization, axis=-1, n_dims=append_n_dims)

    # Match the signal dtype so a low-precision (bfloat16) signal is not up-cast.
    apodization = ops.cast(apodization, data.dtype)

    return data * apodization


def log_compress(data, eps=1e-16):
    """Apply logarithmic compression to data."""
    eps = ops.convert_to_tensor(eps, dtype=data.dtype)
    data = ops.where(data == 0, eps, data)  # Avoid log(0)
    return 20 * ops.log10(data)


def make_tgc_curve(n_ax, attenuation_coef, sampling_frequency, center_frequency, sound_speed=1540):
    """
    Create a Time Gain Compensation (TGC) curve to compensate for depth-dependent attenuation.

    Args:
        n_ax (int): Number of samples in the axial direction
        attenuation_coef (float): Attenuation coefficient in dB/cm/MHz.
            For example, typical value for soft tissue is around 0.5 to 0.75 dB/cm/MHz.
        sampling_frequency (float): Sampling frequency in Hz
        center_frequency (float): Center frequency in Hz
        sound_speed (float): Speed of sound in m/s (default: 1540)

    Returns:
        np.ndarray: TGC gain curve of shape (n_ax,) in linear scale
    """
    # Time vector for each sample
    t = np.arange(n_ax) / sampling_frequency  # seconds

    # Distance traveled (round trip, so divide by 2)
    dist = (t * sound_speed) / 2  # meters

    # Convert distance to cm
    dist_cm = dist * 100

    # Attenuation in dB (two-way: transmit + receive)
    attenuation_db = 2 * attenuation_coef * dist_cm * (center_frequency * 1e-6)

    # Convert dB to linear scale (TGC gain curve)
    tgc_gain_curve = 10 ** (attenuation_db / 20)

    return tgc_gain_curve.astype(np.float32)


def dehaze_nuclear_diffusion(
    hazy_video,
    diffusion_model,
    n_steps: int = 5000,
    initial_step: int = 4500,
    window_size: int = 7,
    window_stride: int | None = None,
    hard_project: bool = True,
    seed=None,
    verbose: bool = True,
    **guidance_kwargs,
):
    r"""Dehaze ultrasound videos using Nuclear Diffusion posterior sampling.

    This function performs video dehazing by combining diffusion posterior sampling
    with low-rank temporal modeling. It processes long video sequences by splitting
    them into overlapping windows, applying `Nuclear Diffusion <https://tue-bmd.github.io/nuclear-diffusion/>`_
    to each window, and averaging predictions across windows for smooth results.

    .. seealso::

        - :doc:`../../notebooks/models/nuclear_dehazing_example`: Detailed tutorial notebook
        - :class:`~zea.models.diffusion.NuclearDiffusion`: The guidance method used for dehazing
        - :func:`~zea.func.split_into_windows`: Window splitting utility

    The method performs posterior sampling to separate the video into:

    - **Tissue component** (:math:`\mathbf{X}`): Dynamic foreground signal with complex structure
    - **Haze component** (:math:`\mathbf{L}`): Low-rank background artifacts

    Nuclear Diffusion replaces the sparsity prior in RPCA with a learned diffusion prior
    while maintaining a nuclear norm penalty on the background component.
    Given video observations :math:`\mathbf{Y} \in \mathbb{R}^{n \times p}`,
    the method jointly samples:

    .. math::

        \mathbf{X}, \mathbf{L} \sim p_\theta(\mathbf{X}, \mathbf{L} \mid \mathbf{Y})

    where :math:`\mathbf{X}` is the dynamic foreground (tissue) and :math:`\mathbf{L}` is the
    low-rank background (haze). The posterior factorizes as:

    .. math::

        p(\mathbf{Y}, \mathbf{L}, \mathbf{X}) = p(\mathbf{Y} \mid \mathbf{L}, \mathbf{X}) \, p(\mathbf{L}) \, p_\theta(\mathbf{X})

    - **Likelihood**: :math:`p(\mathbf{Y} \mid \mathbf{L}, \mathbf{X}) = \mathcal{N}(\mathbf{Y}; \mathbf{L}+\mathbf{X}, \mu^{-1} \mathbf{I})`
    - **Low-rank prior**: :math:`p(\mathbf{L}) \propto \exp(-\gamma \|\mathbf{L}\|_*)` where :math:`\|\mathbf{L}\|_* = \sum_i \sigma_i(\mathbf{L})` is the nuclear norm
    - **Diffusion prior**: :math:`p_\theta(\mathbf{X})` learned from data, capturing complex signal structure

    The method operates by alternating between reverse diffusion and measurement-guided updates,
    minimizing both the data fidelity and the low-rank penalty. This allows it to effectively
    separate structured foreground dynamics from the low-rank haze,
    even when the foreground is not sparse.

    Args:
        hazy_video: Input hazy video as a tensor of shape ``(frames, height, width, channels)``.
        diffusion_model: Pre-trained diffusion model configured with Nuclear Diffusion guidance
            (``guidance="nuclear-dps"``) and haze operator (``operator="linear_interp"``).
        n_steps: Number of diffusion steps for posterior sampling. More steps generally
            produce better quality but take longer. Default is 5000.
        initial_step: Starting step for progressive blending in the diffusion process.
            Must be less than ``n_steps`` and non-negative. Passed to the NuclearDiffusion
            guidance function's ``compute_error`` method. Default is 4500.
        window_size: Number of frames to process together in each window. Larger windows
            capture more temporal context but require more memory. Default is 7.
        window_stride: Stride between consecutive windows. If ``None``, uses non-overlapping
            windows (stride = window_size). Smaller strides create more overlap and smoother
            results but increase computation time.
        hard_project: Whether to preserve bright speckle values from the input by projecting
            positive values from the hazy input. This helps preserve fine tissue texture.
            Default is ``True``.
        seed: Random seed for reproducibility. If ``None``, uses default random state.
        verbose: Whether to display progress information. Default is ``True``.
        **guidance_kwargs: Additional keyword arguments for Nuclear Diffusion guidance:

            - **omega** (float): Weight for measurement error term. Default is 1.0.
            - **gamma** (float): Weight for nuclear norm penalty. Default is 1.0.
            - **rank_weight_factor** (float, optional): Enhanced weighting for larger singular values.

    Returns:
        tuple: A tuple ``(tissue_frames, haze_frames)`` containing:

        - **tissue_frames**: Dehazed tissue component as a numpy array.
        - **haze_frames**: Estimated low-rank haze component as a numpy array.

    Raises:
        ValueError: If the model is not configured with Nuclear Diffusion guidance.

    .. note::
        This function requires a diffusion model with Nuclear Diffusion guidance.
        Initialize your model with ``guidance="nuclear-dps"`` and ``operator="linear_interp"``.

    .. citation:: stevens2026nuclear

    """  # noqa: E501

    assert initial_step < n_steps, "initial_step must be less than n_steps."
    assert initial_step >= 0, "initial_step must be non-negative."
    assert diffusion_model is not None, (
        "You must pass a diffusion model to `dehaze_nuclear_diffusion`. To see which models are "
        "available on zeahub, visit https://huggingface.co/zeahub/models or"
        "see the available presets: https://github.com/tue-bmd/zea/blob/main/zea/models/presets.py"
    )

    def _nuclear_diffusion_posterior_sample(
        diffusion_model,
        measurements,
        n_steps: int,
        seed=None,
        verbose: bool = True,
        initial_step: int = 100,
        **guidance_kwargs,
    ):
        """Internal method for Nuclear Diffusion posterior sampling.

        This method performs posterior sampling for a single batch/window of frames.
        It alternates between reverse diffusion on the tissue component and gradient updates
        that enforce measurement consistency and low-rank structure on the haze component.

        Args:
            diffusion_model: The diffusion model with Nuclear Diffusion guidance.
            measurements: Measurements of shape ``(batch, frames, H, W, C)``.
            n_steps: Number of diffusion steps.
            seed: Random seed.
            verbose: Whether to show progress.
            initial_step: Starting diffusion step.
            **guidance_kwargs: Guidance parameters (omega, gamma, etc.).

        Returns:
            tuple: ``(tissue_images, haze_images)`` as tensors.
        """

        measurements = ops.convert_to_tensor(measurements)
        image_shape = ops.shape(measurements)

        # Ensure 5D input: (batch, frames, height, width, channels)
        if len(image_shape) != 5:
            raise ValueError(f"Expected 5D input (batch, frames, H, W, C), got shape {image_shape}")

        n_batches, n_frames, image_height, image_width, n_channels = image_shape
        frame_shape = (n_batches, n_frames, image_height, image_width, n_channels)

        # Prepare diffusion: validates params, computes step size, sets up progress tracking
        step_size, progbar = diffusion_model.prepare_diffusion(n_steps, initial_step, verbose)

        # Seed splitting handles None gracefully across all backends
        seed, seed1 = split_seed(seed, 2)
        initial_noise_tissue = keras.random.normal(shape=frame_shape, seed=seed1)
        initial_noise_haze = ops.zeros(frame_shape)

        # Base diffusion times (same pattern as reverse_diffusion / reverse_conditional_diffusion)
        base_diffusion_times = ops.ones((n_batches, n_frames, 1, 1, 1)) * diffusion_model.max_t

        # Initialize noisy samples at the starting diffusion time
        start_diffusion_times = base_diffusion_times - initial_step * step_size
        noise_rates, signal_rates = diffusion_model.diffusion_schedule(start_diffusion_times)
        next_noisy_tissue = signal_rates * measurements + noise_rates * initial_noise_tissue
        next_noisy_haze = initial_noise_haze

        initial_step_t = ops.convert_to_tensor(initial_step, dtype=initial_noise_tissue.dtype)

        # Reverse diffusion loop
        for step in range(initial_step, n_steps):
            noisy_tissue = next_noisy_tissue
            noisy_haze = next_noisy_haze

            # Compute diffusion schedule for current and next step
            diffusion_times = base_diffusion_times - step * step_size
            noise_rates, signal_rates = diffusion_model.diffusion_schedule(diffusion_times)

            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = diffusion_model.diffusion_schedule(
                next_diffusion_times
            )

            # Compute gradients from guidance function
            (
                (gradients_tissue, gradients_haze),
                (
                    measurement_error,
                    (pred_noises_tissue, pred_tissue, pred_haze, l2_error, nuclear_penalty),
                ),
            ) = diffusion_model.guidance_fn(
                noisy_tissue,
                noisy_haze,
                measurements=measurements,
                noise_rates=noise_rates,
                signal_rates=signal_rates,
                initial_step=initial_step_t,
                step=step,
                total_steps=n_steps,
                **guidance_kwargs,
            )

            # DDIM step for tissue component (deterministic)
            next_noisy_tissue = diffusion_model.reverse_diffusion_step(
                shape=frame_shape,
                pred_images=pred_tissue,
                pred_noises=pred_noises_tissue,
                signal_rates=signal_rates,
                next_signal_rates=next_signal_rates,
                next_noise_rates=next_noise_rates,
            )
            next_noisy_haze = pred_haze

            # Apply guidance updates
            next_noisy_tissue = next_noisy_tissue - gradients_tissue
            next_noisy_haze = next_noisy_haze - gradients_haze

            if progbar is not None:
                progbar.update(
                    step + 1,
                    [
                        ("total_error", measurement_error),
                        ("l2_error", l2_error),
                        ("nuclear_penalty", nuclear_penalty),
                    ],
                )

        return pred_tissue, pred_haze

    # Validate configuration
    if diffusion_model.guidance_fn is None:
        raise ValueError(
            "Model must have guidance function set. Initialize with guidance='nuclear-dps'."
        )

    # Import here to avoid circular dependency
    from zea.models.diffusion import NuclearDiffusion

    if not isinstance(diffusion_model.guidance_fn, NuclearDiffusion):
        raise ValueError(
            f"dehaze_nuclear_diffusion() requires Nuclear Diffusion guidance, "
            f"but model has {type(diffusion_model.guidance_fn).__name__}. "
            "Initialize with guidance='nuclear-dps'."
        )

    # Get sequence length
    seq_len = ops.shape(hazy_video)[0]

    if verbose:
        log.info(f"[Nuclear Diffusion] Processing {seq_len} frames.")

    # Split video into windows
    windows, window_indices = split_into_windows(
        hazy_video, window_size=window_size, stride=window_stride
    )

    if verbose:
        log.info(
            f"[Nuclear Diffusion] Split into {len(windows)} windows with sizes:"
            f" {[len(w) for w in windows]}"
        )

    # Accumulate predictions for each frame
    frame_tissue_preds = [[] for _ in range(int(seq_len))]
    frame_haze_preds = [[] for _ in range(int(seq_len))]

    progbar = ProgressBar(len(windows), verbose=verbose, unit_name="window")

    # Process each window
    for window_idx, (window, frame_indices) in enumerate(zip(windows, window_indices)):
        window_batch = ops.expand_dims(window, axis=0)  # Add batch dimension
        seed, window_seed = split_seed(seed, 2)

        tissue_images, haze_images = _nuclear_diffusion_posterior_sample(
            diffusion_model,
            measurements=window_batch,
            n_steps=n_steps,
            initial_step=initial_step,
            seed=window_seed,
            verbose=False,  # Disable per-window progress
            **guidance_kwargs,
        )

        # Remove batch dimension
        tissue_frames_window = ops.squeeze(tissue_images, axis=0)
        haze_frames_window = ops.squeeze(haze_images, axis=0)

        # Accumulate predictions for overlapping frames
        for i, frame_idx in enumerate(frame_indices):
            frame_tissue_preds[frame_idx].append(tissue_frames_window[i])
            frame_haze_preds[frame_idx].append(haze_frames_window[i])

        progbar.add(1)

    # Average predictions across overlapping windows
    tissue_frames = []
    haze_frames = []

    for i in range(int(seq_len)):
        # Stack and average tissue predictions
        stacked_tissue = ops.stack(frame_tissue_preds[i], axis=0)
        tissue_frames.append(ops.mean(stacked_tissue, axis=0))

        # Stack and average haze predictions
        stacked_haze = ops.stack(frame_haze_preds[i], axis=0)
        haze_frames.append(ops.mean(stacked_haze, axis=0))

    # Stack frames into sequences
    tissue_frames = ops.stack(tissue_frames, axis=0)
    haze_frames = ops.stack(haze_frames, axis=0)

    # Apply hard projection if requested
    if hard_project:
        tissue_np = ops.convert_to_numpy(tissue_frames)
        hazy_np = ops.convert_to_numpy(hazy_video)

        # Preserve bright speckle values from hazy input
        proj = tissue_np.copy()
        proj[proj > 0] = hazy_np[proj > 0]
        tissue_frames = proj

        # Recompute haze from preserved tissue
        haze_frames = hazy_np - tissue_frames - 1
    else:
        # Convert to numpy
        tissue_frames = ops.convert_to_numpy(tissue_frames)
        haze_frames = ops.convert_to_numpy(haze_frames)
        hazy_np = ops.convert_to_numpy(hazy_video)
        haze_frames = hazy_np - haze_frames - 1

    return tissue_frames, haze_frames


def suppress_tissue(data, cutoff: int = 5, conjugate: bool = False):
    """
    Suppresses tissue using Direct SVD.

    Builds the Casorati matrix (frames x pixels), takes the SVD of its temporal
    Gram matrix, and projects the data onto the subspace orthogonal to the
    ``cutoff`` strongest (tissue) components.

    Args:
        data (ops.Tensor): Shape (n_frames, ...)
        cutoff (int): Number of principal components (tissue) to reject.
        conjugate (bool): Whether to use the conjugate (Hermitian) transpose when
            forming the Gram matrix and the projector. Leave ``False`` for
            real-valued input. Set to ``True`` for complex (baseband IQ) input:
            the plain transpose builds ``XᵀX`` rather than ``XᴴX``, which is not
            the temporal covariance of a complex signal and does not suppress the
            tissue. Ignored for real input, where the two are identical.
    """
    if cutoff <= 0:
        return data
    if cutoff >= data.shape[0]:
        raise ValueError(f"Cutoff must be between 0 and n_frames-1, got {cutoff}.")

    def _transpose(x):
        return ops.conj(ops.transpose(x)) if conjugate else ops.transpose(x)

    original_shape = data.shape
    n_frames = original_shape[0]
    data_2d = ops.reshape(data, (n_frames, -1))

    casorati_matrix = ops.matmul(data_2d, _transpose(data_2d))

    # We call the data X
    # X = U @ S @ Vh
    # Xh@X =  Vh @ Sh @ Uh @ U @ S @ Vh = V @ Sh @ S @ Vh

    # Compute the SVD of the grammian
    V, S, _ = ops.linalg.svd(casorati_matrix)

    # Remove the right singular vectors
    reconstructed = ops.matmul(_transpose(data_2d), V)

    # Reconstruct with only part of the vectors
    reconstructed = ops.matmul(reconstructed[:, cutoff:], _transpose(V[:, cutoff:]))

    return ops.reshape(_transpose(reconstructed), original_shape)


def decode_hadamard(raw_data, tx_apodizations):
    """
    Decode Hadamard-encoded raw data using the provided transmit apodizations.

    This function is compatible with partial Hadamard encoding, where some transmit channels may
    not be used. It finds the participating transmit channels (those with non-zero apodization in
    any transmit) and constructs the Hadamard matrix for those channels. The raw data is then
    decoded by multiplying with the transpose of the Hadamard matrix.

    Args:
        raw_data (ops.Tensor): The Hadamard-encoded raw data of shape (n_frames, n_tx, n_ax, n_el,
            n_ch).
        tx_apodizations (ops.Tensor): The transmit apodizations of shape (n_tx, n_el).

    Returns:
        tuple: The decoded raw data with the same shape as the input, and the decoded transmit
        apodizations of shape (n_tx, n_el). After decoding each transmit activates a single
        participating channel, so the decoded apodizations form an identity over the participating
        channels.
    """
    _validate_decode_hadamard_inputs(raw_data, tx_apodizations)
    participating_channels = _find_participating_channels(tx_apodizations)
    hadamard_matrix = _find_hadamard_matrix(tx_apodizations, participating_channels)
    _warn_if_hadamard_not_orthogonal(hadamard_matrix)
    raw_data_decoded = _apply_hadamard_decoding(raw_data, hadamard_matrix)
    tx_apodizations_decoded = _decode_tx_apodizations(tx_apodizations, participating_channels)
    return raw_data_decoded, tx_apodizations_decoded


def _validate_decode_hadamard_inputs(raw_data, tx_apodizations):
    if not raw_data.ndim == 5:
        raise ValueError(
            f"Expected raw_data with 5 dimensions (n_frames, n_tx, n_ax, n_el, n_ch), "
            f"got {raw_data.ndim} dimensions."
        )
    if not tx_apodizations.ndim == 2:
        raise ValueError(
            f"Expected tx_apodizations with 2 dimensions (n_tx, n_el), "
            f"got {tx_apodizations.ndim} dimensions."
        )


def _apply_hadamard_decoding(raw_data, hadamard_matrix):
    hadamard_matrix_t = ops.transpose(hadamard_matrix)
    raw_data = ops.moveaxis(raw_data, 1, -1)
    raw_data = ops.matmul(raw_data, hadamard_matrix_t)
    return ops.moveaxis(raw_data, -1, 1)


def _decode_tx_apodizations(tx_apodizations, participating_channels):
    n_el = tx_apodizations.shape[1]
    return ops.one_hot(participating_channels, n_el)


def _warn_if_hadamard_not_orthogonal(hadamard_matrix):
    gram = ops.matmul(hadamard_matrix, ops.transpose(hadamard_matrix))
    normalized = gram / ops.max(gram)
    identity = ops.eye(ops.shape(gram)[0])
    if not ops.all(ops.isclose(normalized, identity)):
        log.warning(
            "The Hadamard decoding may not be correct. The tx_apodizations matrix is not "
            "orthogonal."
        )


def _find_participating_channels(apodizations):
    apodizations = ops.sum(ops.abs(apodizations), axis=0)
    participating_channels = ops.where(apodizations > 0)[0]
    return participating_channels


def _find_hadamard_matrix(apodizations, participating_channels):
    n_tx = len(participating_channels)
    hadamard_matrix = ops.take(apodizations[:n_tx], participating_channels, axis=1)
    return hadamard_matrix


def construct_acquisition_from_synthetic_aperture(
    raw_data,
    probe_geometry,
    polar_angle: float,
    azimuth_angle: float,
    focus_distance: float,
    sampling_frequency: float,
    transmit_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sound_speed: float = 1540.0,
    tx_apodization=None,
    transmit_chunk_size: int = 32,
):
    """
    Construct a specific acquisition from synthetic aperture data by applying time delays to the
    raw data.

    Args:
        raw_data (ops.Tensor): The synthetic aperture raw data.
        probe_geometry (ops.Tensor): The probe geometry.
        polar_angle: The polar angle of the transmit.
        azimuth_angle: The azimuth angle of the transmit.
        focus_distance: The focus distance of the transmit. Set to np.inf for plane wave transmit.
        transmit_origin: The origin of the transmit in 3D space.
        sampling_frequency: The sampling frequency of the raw data.
        tx_apodization (ops.Tensor, optional): The transmit apodization to apply to the raw
            data. If None, no apodization is applied.
        transmit_chunk_size: Number of transmits to process per FFT chunk. Lower values reduce
            peak memory usage.

    Returns:
        raw_data (ops.Tensor): The constructed raw data of shape (n_frames, 1, n_ax, n_el, n_ch).
        t0_delays (ops.Tensor): t0 delays of shape (1, n_el).
    """
    # Imported here rather than at module level: zea.beamform imports from zea.func
    # (see zea.beamform.pfield), so a top-level import would be circular.
    from zea.beamform.delays import compute_t0_delays_focused, compute_t0_delays_planewave

    if not np.isinf(focus_distance):
        t0_delays = compute_t0_delays_focused(
            transmit_origins=np.array([transmit_origin]),
            focus_distances=np.array([focus_distance]),
            probe_geometry=probe_geometry,
            polar_angles=np.array([polar_angle]),
            azimuth_angles=np.array([azimuth_angle]),
            sound_speed=sound_speed,
        )
    else:
        t0_delays = compute_t0_delays_planewave(
            probe_geometry=probe_geometry,
            polar_angles=np.array([polar_angle]),
            azimuth_angles=np.array([azimuth_angle]),
            sound_speed=sound_speed,
        )

    if tx_apodization is None:
        tx_apodization = ops.ones((1, raw_data.shape[1]), dtype=raw_data.dtype)

    n_ax = raw_data.shape[2]
    n_tx = raw_data.shape[1]
    n_fft = n_ax + n_ax // 2

    # Delay phasors exp(-2j * pi * f * t0) per transmit, applied in the frequency domain
    frequencies = np.fft.fftfreq(n_fft, d=1 / sampling_frequency)
    phase = ops.convert_to_tensor(
        (-2 * np.pi * frequencies[None, :] * np.asarray(t0_delays)[0][:, None]).astype(np.float32)
    )

    # Process the transmits in chunks to bound peak memory during the FFT
    spectrum_real, spectrum_imag = 0.0, 0.0
    for start in range(0, n_tx, transmit_chunk_size):
        end = min(start + transmit_chunk_size, n_tx)
        chunk_real, chunk_imag = _delayed_transmit_spectrum(
            raw_data[:, start:end], phase[start:end], n_fft - n_ax
        )
        spectrum_real += chunk_real
        spectrum_imag += chunk_imag

    apodization = tx_apodization[0][None, None, :, None, None]
    spectrum_real = spectrum_real * apodization
    spectrum_imag = spectrum_imag * apodization

    # Inverse FFT via the conjugate trick: real(ifft(X)) = real(fft(conj(X))) / n_fft
    raw_data = ops.fft((spectrum_real, -spectrum_imag))[0] / n_fft

    # Restore the original axis order and remove the padding
    raw_data = ops.transpose(raw_data, (0, 1, 4, 2, 3))[:, :, :n_ax]
    return raw_data, t0_delays


def _delayed_transmit_spectrum(raw_data, phase, n_pad):
    """FFTs transmits along the axial axis, applies delay phasors, and sums over transmits.

    Args:
        raw_data (ops.Tensor): Raw data chunk of shape (n_frames, n_tx, n_ax, n_el, n_ch).
        phase (ops.Tensor): Delay phases of shape (n_tx, n_fft).
        n_pad: Number of zeros to pad the axial axis with to reach n_fft samples.

    Returns:
        Real and imaginary spectra of shape (n_frames, 1, n_el, n_ch, n_fft), where the
        axial axis has been moved to the end because ops.fft operates on the last axis.
    """
    raw_data = ops.pad(raw_data, ((0, 0), (0, 0), (0, n_pad), (0, 0), (0, 0)))
    raw_data = ops.transpose(raw_data, (0, 1, 3, 4, 2))
    fft_real, fft_imag = ops.fft((raw_data, ops.zeros_like(raw_data)))
    delay_real = ops.cos(phase)[None, :, None, None, :]
    delay_imag = ops.sin(phase)[None, :, None, None, :]
    delayed_real = fft_real * delay_real - fft_imag * delay_imag
    delayed_imag = fft_real * delay_imag + fft_imag * delay_real
    return (
        ops.sum(delayed_real, axis=1, keepdims=True),
        ops.sum(delayed_imag, axis=1, keepdims=True),
    )
