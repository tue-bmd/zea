"""
Diffusion models for ultrasound image generation and posterior sampling.

To try this model, simply load one of the available presets:

.. doctest::

    >>> from zea.models.diffusion import DiffusionModel

    >>> model = DiffusionModel.from_preset("diffusion-echonet-dynamic")  # doctest: +SKIP

.. seealso::
    A tutorial notebook where this model is used:
    :doc:`../notebooks/models/diffusion_model_example`.

"""

from __future__ import annotations

import abc
from typing import Literal

import keras
from keras import ops

from zea.backend import _import_tf, jit
from zea.backend.autograd import AutoGrad
from zea.func.tensor import L2, fold_seed, fori_loop, materialize_seed, split_seed
from zea.internal.registry import diffusion_guidance_registry, measurement_registry, model_registry
from zea.internal.utils import deprecated, fn_requires_argument, warn_deprecated
from zea.models.dense import get_time_conditional_dense_network
from zea.models.dit import get_time_conditional_dit_network
from zea.models.generative import DeepGenerativeModel
from zea.models.measurement import MeasurementModel
from zea.models.preset_utils import register_presets
from zea.models.presets import diffusion_model_presets
from zea.models.unet import get_time_conditional_unetwork
from zea.models.utils import LossTrackerWrapper
from zea.utils import ProgressBar

tf = _import_tf()


def _as_list(condition):
    """A condition as a list of network inputs."""
    return list(condition) if isinstance(condition, (list, tuple)) else [condition]


def _condition_kwargs(condition):
    """``condition`` as keyword arguments, empty without one.

    So subclasses that override ``denoise`` or ``call`` without a ``condition``
    argument keep working for unconditional models.
    """
    return {} if condition is None else {"condition": condition}


def _current_value(scope, variable, fallback):
    """The value ``variable`` holds in a ``StatelessScope``, or ``fallback`` if unassigned."""
    value = scope.get_current_value(variable)
    return fallback if value is None else value


@model_registry(name="diffusion")
class DiffusionModel(DeepGenerativeModel):
    """Implementation of a diffusion generative model.
    Heavily inspired from https://keras.io/examples/generative/ddim/
    """

    def __init__(
        self,
        input_shape,
        input_range=(0, 1),
        min_signal_rate=0.02,
        max_signal_rate=0.95,
        network_name=None,
        network_kwargs=None,
        name="diffusion_model",
        guidance="dps",
        measurement_model="inpainting",
        ema_val=0.999,
        min_t=0.0,
        max_t=1.0,
        network=None,
        ema_network=None,
        conditional=False,
        **kwargs,
    ):
        """Initialize a diffusion model.

        Args:
            input_shape: Shape of the input data. Typically of the form
                `(height, width, channels)` for images.
            input_range: Range of the input data.
            min_signal_rate: Minimum signal rate for the diffusion schedule.
            max_signal_rate: Maximum signal rate for the diffusion schedule.
            network_name: Name of the network architecture to use. Options are
                "unet_time_conditional", "dense_time_conditional", or
                "dit_time_conditional" (Diffusion Transformer). Default ``None``
                is "unet_time_conditional", unless ``network`` is given.
            network_kwargs: Additional keyword arguments for the network.
            name: Name of the model.
            guidance: Guidance method to use. Can be a string, a dict with
                ``"name"`` and ``"params"`` keys, or a :class:`DiffusionGuidance` object.
            measurement_model: Measurement model :math:`y = A(x) + n` used by the
                guidance. Same format as ``guidance``, or a
                :class:`~zea.models.measurement.MeasurementModel` object. Ignored when
                the guidance object already has its own measurement model.
            ema_val: Exponential moving average value for the network weights.
            min_t: Minimum diffusion time for sampling during training.
            max_t: Maximum diffusion time for sampling during training.
            network: Your own time-conditional network, a Keras model called as
                ``network([noisy_images, times])``, or as
                ``network([noisy_images, times, *condition])`` when ``conditional``.
                Use it instead of ``network_name`` and ``network_kwargs``. Default
                ``None`` builds the network from ``network_name``.
            ema_network: Network that holds the exponential moving average of the
                weights of ``network``, with the same weights in the same order. Its
                weights are used as given, so start it from those of ``network``.
                Only used with ``network``. Default ``None`` clones ``network`` with
                ``keras.models.clone_model`` and copies its weights; pass it for a
                network that ``clone_model`` cannot rebuild.
            conditional: If ``True``, training batches are ``(x, condition)`` and the
                condition (a tensor, or a tuple or list of tensors) is passed to the
                network as extra inputs after the time. Sampling does not take a
                condition, so a conditional network needs a default for it. Default
                ``False`` ignores anything after ``x`` in a batch, as before.
            **kwargs: Additional arguments.
        """
        if "operator" in kwargs:
            warn_deprecated(
                "DiffusionModel(operator=...) is deprecated, use measurement_model=...",
                stacklevel=2,
            )
            measurement_model = kwargs.pop("operator")

        # Keep the time input in float32 until it reaches the sinusoidal embedding;
        # inner layers of self.network and self.ema_network still cast to the
        # active mixed-precision compute dtype.
        kwargs.setdefault("autocast", False)
        super().__init__(name=name, **kwargs)

        self.input_shape = input_shape
        self.input_range = input_range
        self.min_signal_rate = min_signal_rate
        self.max_signal_rate = max_signal_rate
        if network is not None and (network_name is not None or network_kwargs):
            raise ValueError("Pass either network, or network_name and network_kwargs, not both.")
        if network is None and network_name is None:
            network_name = "unet_time_conditional"
        self.network_name = network_name
        self.network_kwargs = network_kwargs or {}
        self.conditional = conditional
        self.ema_val = ema_val

        # reverse diffusion (i.e. sampling) goes from t = max_t to t = min_t
        self.min_t = min_t
        self.max_t = max_t

        if network is not None:
            if isinstance(network, dict):  # from get_config
                network = keras.saving.deserialize_keras_object(network)
            self.network = network
        elif network_name == "unet_time_conditional":
            self.network = get_time_conditional_unetwork(
                image_shape=self.input_shape,
                **self.network_kwargs,
            )
        elif network_name == "dense_time_conditional":
            assert len(input_shape) == 1, "Dense network only supports 1D input"
            self.network = get_time_conditional_dense_network(
                input_dim=self.input_shape[0],
                **self.network_kwargs,
            )
        elif network_name == "dit_time_conditional":
            self.network = get_time_conditional_dit_network(
                image_shape=self.input_shape,
                **self.network_kwargs,
            )
        else:
            raise ValueError("Invalid network name provided.")

        # Also initialize the exponential moving average network. `clone_model`
        # creates fresh (random) weights, so copy them over from the network.
        if network is None or ema_network is None:
            ema_network = keras.models.clone_model(self.network)
            ema_network.set_weights(self.network.get_weights())
        elif [tuple(w.shape) for w in ema_network.weights] != [
            tuple(w.shape) for w in self.network.weights
        ]:
            raise ValueError("ema_network must have the weights of network, in the same order.")
        self.ema_network = ema_network
        self.ema_network.trainable = False

        self.image_loss_tracker = LossTrackerWrapper("i_loss")
        self.noise_loss_tracker = LossTrackerWrapper("n_loss")

        # Seeds the noise and diffusion times of the train and test steps, on every
        # backend (a jitted JAX step cannot use unseeded random ops). Its state is a
        # non-trainable variable, so it advances with the training state; layers do
        # not save it, so checkpoints are unchanged.
        self.train_seed_generator = keras.random.SeedGenerator()

        # for storing intermediate results (i.e. diffusion trajectory)
        self.track_progress_interval = 1
        self.track_progress = []

        # Build eagerly: torch.compile cannot trace Keras' lazy first-call build.
        self.build((None, *self.input_shape))

        # for guidance / conditional sampling
        self.guidance_fn = None
        self.measurement_model = None
        self.set_guidance(guidance, measurement_model)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "input_shape": self.input_shape,
                "input_range": self.input_range,
                "min_signal_rate": self.min_signal_rate,
                "max_signal_rate": self.max_signal_rate,
                "min_t": self.min_t,
                "max_t": self.max_t,
                "network_name": self.network_name,
                "network_kwargs": self.network_kwargs,
                "ema_val": self.ema_val,
            }
        )
        # Only written when used, so configs of built-in networks are unchanged.
        if self.network_name is None:
            config["network"] = keras.saving.serialize_keras_object(self.network)
        if self.conditional:
            config["conditional"] = True
        return config

    # Decorate the accessors, not the property, so type checkers flag reads and writes.
    @property
    @deprecated("Use measurement_model instead.")
    def operator(self):
        """Deprecated alias for :attr:`measurement_model`."""
        return self.measurement_model

    @operator.setter
    @deprecated("Use measurement_model instead.")
    def operator(self, value):
        self.measurement_model = value

    def _build_measurement_model(self, measurement_model):
        if measurement_model is None or isinstance(measurement_model, MeasurementModel):
            return measurement_model
        if isinstance(measurement_model, str):
            return measurement_registry[measurement_model]()
        if isinstance(measurement_model, dict):
            cls = measurement_registry[measurement_model["name"]]
            params = dict(measurement_model.get("params", {}))
            if fn_requires_argument(cls.__init__, "image_range") and "image_range" not in params:
                params["image_range"] = self.input_range
            return cls(**params)
        raise ValueError(
            "Invalid measurement_model provided, must be a string, dict or "
            f"MeasurementModel object, got {measurement_model}"
        )

    def set_guidance(self, guidance, measurement_model=None):
        """Set the guidance method and measurement model used by :meth:`posterior_sample`.

        A :class:`DiffusionGuidance` object can be built without the model; it is bound
        to this model here.

        .. code-block:: python

            model = DiffusionModel.from_preset("diffusion-echonet-dynamic")
            model.set_guidance(DPS(InpaintingMeasurement(), disable_jit=True))

        Args:
            guidance: A string, a dict with ``"name"`` and ``"params"`` keys, a
                :class:`DiffusionGuidance` object, or ``None`` to disable guidance.
            measurement_model: A string, a dict with ``"name"`` and ``"params"`` keys,
                or a :class:`~zea.models.measurement.MeasurementModel`. Used when the
                guidance does not have its own measurement model.
        """
        measurement_model = self._build_measurement_model(measurement_model)

        if guidance is None:
            self.guidance_fn = None
            if measurement_model is not None:
                self.measurement_model = measurement_model
            return

        if isinstance(guidance, str):
            guidance = diffusion_guidance_registry[guidance]()
        elif isinstance(guidance, dict):
            guidance_class = diffusion_guidance_registry[guidance["name"]]
            guidance = guidance_class(**guidance.get("params", {}))
        elif not isinstance(guidance, DiffusionGuidance):
            raise ValueError(
                f"Invalid guidance provided, must be a string, dict or "
                f"DiffusionGuidance object, got {guidance}"
            )

        if measurement_model is not None:
            self.measurement_model = measurement_model
        guidance.bind(self)
        self.guidance_fn = guidance
        self.measurement_model = guidance.measurement_model

    def call(self, inputs, training: bool = False, network=None, condition=None, **kwargs):
        """Call the score network.

        If network is not provided, will use the exponential moving
        average network if training is False, otherwise the regular network.

        Args:
            inputs: A list ``[noisy_images, noise_rates_squared]`` as
                expected by the underlying time-conditional network.
            training: Whether to run in training mode.  When ``False`` and
                ``network`` is ``None``, the EMA network is used.
            network: Explicit network to call.  If ``None``, the EMA network
                is used during inference and the online network during
                training.
            condition: Extra network inputs, appended to ``inputs``: a tensor, or
                a tuple or list of tensors. Default ``None`` adds none.
            **kwargs: Extra keyword arguments forwarded to the network.

        Returns:
            Predicted noise tensor of the same shape as the input images.
        """
        if network is None:
            network = self.network if training else self.ema_network
        if condition is not None:
            inputs = [*inputs, *_as_list(condition)]

        # Under mixed precision the network computes in float16, but the diffusion
        # maths around it (and the loss) must run in the variable dtype (float32).
        return ops.cast(network(inputs, training=training, **kwargs), self.variable_dtype)

    def sample(self, n_samples=1, n_steps=20, seed=None, **kwargs):
        """Sample from the model.

        Args:
            n_samples: Number of samples to generate.
            n_steps: Number of diffusion steps.
            seed: Random seed generator.
            **kwargs: Additional arguments.

        Returns:
            Generated samples of shape `(n_samples, *input_shape)`.
        """
        seed, seed1 = split_seed(seed, 2)

        # Generate random noise
        noise = keras.random.normal(
            shape=(n_samples, *self.input_shape),
            seed=seed1,
        )
        # Reverse diffusion process
        return self.reverse_diffusion(
            initial_noise=noise, diffusion_steps=n_steps, seed=seed, **kwargs
        )

    def posterior_sample(
        self,
        measurements,
        n_samples: int = 1,
        n_steps: int = 20,
        initial_step: int = 0,
        initial_samples=None,
        seed=None,
        **kwargs,
    ):
        """Sample from the posterior distribution given measurements.

        Args:
            measurements: Input measurements, typically of shape `(*self.input_shape)`, but can also
                be of shape `(n_samples, *self.input_shape)` if you want to provide different
                measurements for each sample.
            n_samples: Number of posterior samples to generate, and the leading
                dimension of the output. ``measurements`` is either a single
                measurement shared by every sample, or exactly one measurement
                per requested sample. Use :func:`zea.func.vmap` to sample from a
                batch of measurements.
            n_steps: Number of diffusion steps.
            initial_step: Step at which to begin the reverse diffusion loop.
                ``0`` runs all ``diffusion_steps`` steps from maximum noise.
                Higher values skip early (high-noise) steps and require
                ``initial_samples`` to be provided. Number of effective steps
                will be ``diffusion_steps - initial_step``.
            initial_samples: Optional initial samples to warm-start the
                diffusion process. The diffusion process now starts from a
                *noised* version of these samples. This can be used to speed
                up the diffusion process.
                When ``initial_step == 0``, samples are noised at the maximum
                noise level (``max_t``). When ``initial_step > 0``, samples
                are noised at the noise level corresponding to ``initial_step``.
                These ``initial_samples`` can be initial guesses such as solutions
                of previous frames (for sequences), see for instance
                `SeqDiff <https://arxiv.org/abs/2409.05399>`_.
                Must be of shape ``(n_samples, *input_shape)``.
            seed: Random seed generator.
            **kwargs: Additional arguments to pass to the guidance function and the
                measurement model.
                Examples are omega, mask, etc.

        Returns:
            Posterior samples p(x|y) of shape `(n_samples, *input_shape)`.

        """
        seed1, seed2 = split_seed(seed, 2)

        initial_noise = keras.random.normal(
            shape=(n_samples, *self.input_shape),
            seed=seed1,
        )

        measurements, _ = self._as_measurement_batch(
            measurements, n_samples, event_ndim=len(self.input_shape)
        )
        measurements = ops.broadcast_to(measurements, (n_samples, *self.input_shape))

        return self.reverse_conditional_diffusion(
            measurements=measurements,
            initial_noise=initial_noise,
            diffusion_steps=n_steps,
            initial_samples=initial_samples,
            initial_step=initial_step,
            seed=seed2,
            **kwargs,
        )

    def log_likelihood(self, data, **kwargs):
        """Approximate log-likelihood of the data under the model.

        Args:
            data: Data to compute log-likelihood for.
            **kwargs: Additional arguments.

        Returns:
            Approximate log-likelihood.
        """
        # This is a placeholder for likelihood estimation
        raise NotImplementedError("Likelihood computation for diffusion models not implemented yet")

    @property
    def metrics(self):
        """Metrics for training."""
        return [*self.noise_loss_tracker, *self.image_loss_tracker]

    @property
    def _loss_trackers(self):
        """Trackers for the losses of :meth:`_training_losses`, in the same order."""
        return (self.noise_loss_tracker, self.image_loss_tracker)

    def compile(self, *args, metrics=None, weighted_metrics=None, **kwargs):
        """Compile the model, and prepare its state for the JAX training step.

        The train and test steps call ``self.loss`` directly, never the
        ``CompileLoss`` Keras wraps it in. Keras-JAX builds that wrapper before
        ``fit`` by calling the model on a raw data batch, which this model cannot
        take, so it is marked built. The loss trackers create their metrics on first
        update, which a jitted step cannot do, so under JAX they are created here.
        Compiled metrics are not supported: the train and test steps report only the
        loss trackers.
        """
        error = ValueError(f"{type(self).__name__} does not support compiled metrics.")
        if metrics or weighted_metrics:
            raise error
        # Empty metrics are dropped: Keras would still build them on the raw batch
        super().compile(*args, **kwargs)
        # Metrics passed positionally
        if self._compile_metrics is not None:
            raise error
        if self._compile_loss is not None:
            self._compile_loss.built = True
        if keras.backend.backend() == "jax":
            for tracker in self._loss_trackers:
                tracker.build()

    def compile_from_config(self, config):
        """Compile the model from a saved compile config.

        Keras skips this, with a warning, for any model that overrides ``compile``.
        The optimizer is built so the weights file's optimizer state loads into it;
        an unbuilt one makes ``load_weights`` skip that state, with a warning.

        Args:
            config (dict): The serialized ``compile`` arguments, as returned by
                ``get_compile_config``.
        """
        self.compile(**keras.saving.deserialize_keras_object(config))
        if self.built:
            self.optimizer.build(self.trainable_variables)

    def _training_losses(self, data, training: bool, seed=None):
        """Noise and image loss of one batch at random diffusion times.

        The first loss is the one trained on.

        Args:
            data (Tensor | tuple): Clean batch of shape ``(batch, *input_shape)``,
                bare or as Keras' ``(x,)`` tuple.
            training (bool): Whether to call the network in training mode.
            seed (SeedGenerator, optional): Seeds the noise and times. Required
                under JAX; ``None`` keeps the backend's global random state.

        Returns:
            tuple: ``(noise_loss, image_loss)``.
        """
        data, condition = self._unpack_training_batch(data)
        batch_size, *input_shape = ops.shape(data)
        n_dims = len(input_shape)

        noises = keras.random.normal(shape=ops.shape(data), seed=seed)

        # Sample uniform random diffusion times in [min_t, max_t]
        diffusion_times = keras.random.uniform(
            # A tuple, not a stacked tensor: JAX needs a static shape
            shape=(batch_size, *([1] * n_dims)),
            minval=self.min_t,
            maxval=self.max_t,
            seed=seed,
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)

        # Mix data and noises
        noisy_data = signal_rates * data + noise_rates * noises

        pred_noises, pred_images = self.denoise(
            noisy_data, noise_rates, signal_rates, training=training, **_condition_kwargs(condition)
        )
        return self.loss(noises, pred_noises), self.loss(data, pred_images)

    def _unpack_training_batch(self, data):
        """Split a training batch into the clean data and the condition.

        The condition is the second element of a ``(x, condition)`` batch when
        :attr:`conditional`, else ``None`` (and anything after ``x`` is ignored).
        """
        data, condition, _ = keras.utils.unpack_x_y_sample_weight(data)
        if not self.conditional:
            return data, None
        if condition is None:
            raise ValueError("A conditional model trains on (x, condition) batches.")
        return data, condition

    def train_step(self, *args):
        """Custom train step so we can call model.fit() on the diffusion model.

        Keras calls it as ``train_step(data)`` on TensorFlow and as
        ``train_step(state, data)`` on JAX, which expects ``(logs, state)`` back.
        Other backends are not implemented.
        """
        if keras.backend.backend() == "jax":
            return self._train_step_jax(*args)
        if tf is None:
            raise NotImplementedError(
                "DiffusionModel.train_step is only implemented for the TensorFlow and JAX backends."
            )
        return self._train_step_tf(*args)

    def test_step(self, *args):
        """Custom test step so we can call model.fit() on the diffusion model.

        Called as :meth:`train_step` is, per backend.
        """
        if keras.backend.backend() == "jax":
            return self._test_step_jax(*args)
        return self._test_step_tf(*args)

    def _loss_to_train_on(self, losses):
        """The mean of the first of ``losses``, plus the losses of ``add_loss`` and regularizers.

        Must be called right after :meth:`_training_losses`, in the same scope,
        since ``self.losses`` holds the losses of the latest call of the model.
        """
        # Reduced, for a loss callable that returns per-sample values
        loss = ops.mean(losses[0])
        for extra_loss in self.losses:
            loss = loss + ops.cast(extra_loss, loss.dtype)
        return loss

    def _train_step_tf(self, data):
        trainable_variables = self.trainable_variables
        with tf.GradientTape() as tape:
            losses = self._training_losses(data, training=True, seed=self.train_seed_generator)
            # Scaled for mixed precision; `apply_gradients` unscales the gradients.
            loss = self.optimizer.scale_loss(self._loss_to_train_on(losses))

        gradients = tape.gradient(loss, trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, trainable_variables))

        for tracker, loss in zip(self._loss_trackers, losses):
            tracker.update_state(loss)

        # track the exponential moving averages of weights.
        # ema_network is used for inference / sampling
        for weight, ema_weight in zip(self.network.weights, self.ema_network.weights):
            ema_weight.assign(self.ema_val * ema_weight + (1 - self.ema_val) * weight)

        return {m.name: m.result() for m in self.metrics}

    def _test_step_tf(self, data):
        losses = self._training_losses(data, training=False, seed=self.train_seed_generator)
        for tracker, loss in zip(self._loss_trackers, losses):
            tracker.update_state(loss)
        return {m.name: m.result() for m in self.metrics}

    def _stateless_losses(
        self, trainable_values, non_trainable_values, optimizer_values, data, training
    ):
        """Run :meth:`_training_losses` on explicit variable values (JAX).

        Returns the loss to train on (see :meth:`_loss_to_train_on`), scaled for
        mixed precision when ``optimizer_values`` is given, and as auxiliary output
        all losses with the non-trainable values after the call (the seed
        generator advances).
        """
        state_mapping = [
            *zip(self.trainable_variables, trainable_values),
            *zip(self.non_trainable_variables, non_trainable_values),
        ]
        with keras.StatelessScope(state_mapping=state_mapping, collect_losses=True) as scope:
            losses = self._training_losses(data, training, seed=self.train_seed_generator)
            loss = self._loss_to_train_on(losses)
        non_trainable_values = [
            _current_value(scope, v, value)
            for v, value in zip(self.non_trainable_variables, non_trainable_values)
        ]
        if optimizer_values is not None:
            # The loss scale is an optimizer variable; `stateless_apply` unscales.
            mapping = list(zip(self.optimizer.variables, optimizer_values))
            with keras.StatelessScope(state_mapping=mapping):
                loss = self.optimizer.scale_loss(loss)
        return loss, (losses, non_trainable_values)

    def _update_loss_trackers(self, metrics_values, losses):
        """Update the loss trackers on explicit metric values (JAX)."""
        state_mapping = list(zip(self.metrics_variables, metrics_values))
        with keras.StatelessScope(state_mapping=state_mapping) as scope:
            for tracker, loss in zip(self._loss_trackers, losses):
                tracker.update_state(loss)
            logs = {m.name: m.result() for m in self.metrics}
        metrics_values = [
            _current_value(scope, v, value)
            for v, value in zip(self.metrics_variables, metrics_values)
        ]
        return logs, metrics_values

    def _train_step_jax(self, state, data):
        import jax

        trainable_values, non_trainable_values, optimizer_values, metrics_values = state
        grad_fn = jax.value_and_grad(self._stateless_losses, has_aux=True)
        (_, (losses, non_trainable_values)), grads = grad_fn(
            trainable_values, non_trainable_values, optimizer_values, data, True
        )
        trainable_values, optimizer_values = self.optimizer.stateless_apply(
            optimizer_values, grads, trainable_values
        )

        # EMA of the updated network weights, as in the TF step. The EMA network is
        # not trainable, so its weights live among the non-trainable values.
        values = {
            id(v): value
            for v, value in [
                *zip(self.trainable_variables, trainable_values),
                *zip(self.non_trainable_variables, non_trainable_values),
            ]
        }
        for weight, ema_weight in zip(self.network.weights, self.ema_network.weights):
            values[id(ema_weight)] = (
                self.ema_val * values[id(ema_weight)] + (1 - self.ema_val) * values[id(weight)]
            )
        non_trainable_values = [values[id(v)] for v in self.non_trainable_variables]

        logs, metrics_values = self._update_loss_trackers(metrics_values, losses)
        return logs, (trainable_values, non_trainable_values, optimizer_values, metrics_values)

    def _test_step_jax(self, state, data):
        trainable_values, non_trainable_values, metrics_values = state
        _, (losses, non_trainable_values) = self._stateless_losses(
            trainable_values, non_trainable_values, None, data, False
        )
        logs, metrics_values = self._update_loss_trackers(metrics_values, losses)
        return logs, (trainable_values, non_trainable_values, metrics_values)

    def diffusion_schedule(self, diffusion_times):
        """Cosine diffusion schedule.

        Implements the cosine schedule from `Nichol & Dhariwal (2021)
        <https://arxiv.org/abs/2102.09672>`_.

        The noisy image at time ``t`` is defined as:

        Args:
            diffusion_times: Tensor of diffusion times in ``[min_t, max_t]``.

        Returns:
            A ``(noise_rates, signal_rates)`` tuple of tensors with the
            same shape as ``diffusion_times``.
        """  # noqa: E501
        # diffusion times -> angles
        start_angle = ops.cast(ops.arccos(self.max_signal_rate), "float32")
        end_angle = ops.cast(ops.arccos(self.min_signal_rate), "float32")

        diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)

        # angles -> signal and noise rates
        signal_rates = ops.cos(diffusion_angles)
        noise_rates = ops.sin(diffusion_angles)
        # note that their squared sum is always: sin^2(x) + cos^2(x) = 1
        return noise_rates, signal_rates

    def linear_diffusion_schedule(self, diffusion_times):
        """Linear diffusion schedule.

        The counterpart of :meth:`diffusion_schedule`: where the cosine schedule
        interpolates the *angle* linearly from ``arccos(max_signal_rate)`` to
        ``arccos(min_signal_rate)``, this interpolates the signal rate itself.
        Both share those endpoints and stay variance preserving
        (``noise_rates ** 2 + signal_rates ** 2 == 1``), so the two are
        interchangeable.

        .. note::

            This is not the linear *beta* schedule of `Ho et al. (2020)
            <https://arxiv.org/abs/2006.11239>`_, which is a cumulative product
            over a discrete grid of timesteps. ``zea``'s schedules are continuous
            in ``t`` and parameterized by the signal rate at either end.

        Args:
            diffusion_times: Tensor of diffusion times in ``[min_t, max_t]``.

        Returns:
            A ``(noise_rates, signal_rates)`` tuple of tensors with the
            same shape as ``diffusion_times``.
        """
        signal_rates = self.max_signal_rate + diffusion_times * (
            self.min_signal_rate - self.max_signal_rate
        )
        noise_rates = ops.sqrt(1.0 - signal_rates**2)
        return noise_rates, signal_rates

    def denoise(
        self,
        noisy_images,
        noise_rates,
        signal_rates,
        training: bool,
        network=None,
        condition=None,
    ):
        """Predict the noise component and derive the clean-image estimate.

        Uses the score network to predict the noise ``ε`` in ``x_t``, then
        computes the Tweedie estimate of ``x_0``.

        Args:
            noisy_images: Noisy images ``x_t`` of shape
                ``(n_images, *input_shape)``.
            noise_rates: Noise rates at the current diffusion time, broadcastable
                to ``noisy_images``.
            signal_rates: Signal rates at the current diffusion time,
                broadcastable to ``noisy_images``.
            training: Whether to call the network in training mode.
            network: Explicit network to use.  If ``None``, chosen based on
                ``training`` (see :meth:`call`).
            condition: Extra network inputs of a conditional model (see
                :meth:`~DiffusionModel.call`). Default ``None``.

        Returns:
            A ``(pred_noises, pred_images)`` tuple where ``pred_noises`` is
            the predicted noise ``ε`` and ``pred_images`` is the Tweedie
            estimate of ``x_0``.
        """

        pred_noises = self(
            [noisy_images, noise_rates**2],
            training=training,
            network=network,
            **_condition_kwargs(condition),
        )
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates

        return pred_noises, pred_images

    def reverse_diffusion_step(
        self,
        shape,
        pred_images,
        pred_noises,
        signal_rates,
        next_signal_rates,
        next_noise_rates,
        seed=None,
        stochastic_sampling=False,
    ):
        """A single reverse diffusion step.

        Args:
            shape: Shape of the input tensor.
            pred_images: Predicted images.
            pred_noises: Predicted noises.
            signal_rates: Current signal rates.
            next_signal_rates: Next signal rates.
            next_noise_rates: Next noise rates.
            seed: Random seed generator.
            stochastic_sampling: Whether to use stochastic sampling (DDPM).

        Returns:
            next_noisy_images: Noisy images after the reverse diffusion step.
        """
        if not stochastic_sampling:
            next_noisy_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
            return next_noisy_images

        alpha_prev = signal_rates**2
        alpha = next_signal_rates**2

        sigma_t = ops.sqrt((1 - alpha) / (1 - alpha_prev)) * ops.sqrt(1 - alpha_prev / alpha)
        epsilon = keras.random.normal(shape=shape, seed=seed)

        next_noise_rates = ops.sqrt(1 - alpha - sigma_t**2)
        next_noisy_images = (
            next_signal_rates * pred_images + next_noise_rates * pred_noises + sigma_t * epsilon
        )
        return next_noisy_images

    def solver_step(
        self,
        noisy_images,
        noise_rates,
        signal_rates,
        next_noise_rates,
        next_signal_rates,
        shape,
        network=None,
        training: bool = False,
        seed=None,
        stochastic_sampling: bool = False,
    ):
        """Take a single solver step from ``x_t`` to ``x_{t-Δt}``.

        Denoises the current noisy images and applies one reverse-diffusion
        (DDIM / DDPM) update.  This is the integration step used by
        :meth:`reverse_diffusion`; subclasses may override it to implement
        higher-order ODE solvers (see
        :meth:`~zea.models.flow_matching.FlowMatchingModel.solver_step`).

        Args:
            noisy_images: Current noisy images ``x_t``.
            noise_rates: Noise rates at the current time.
            signal_rates: Signal rates at the current time.
            next_noise_rates: Noise rates at the next (lower) time.
            next_signal_rates: Signal rates at the next (lower) time.
            shape: Shape of the image tensor.
            network: Explicit network to use (``None`` selects based on
                ``training``).
            training: Whether to call the network in training mode.
            seed: Random seed generator (for stochastic sampling).
            stochastic_sampling: Whether to use stochastic (DDPM) sampling.

        Returns:
            A ``(next_noisy_images, pred_images)`` tuple where
            ``next_noisy_images`` is ``x_{t-Δt}`` and ``pred_images`` is the
            clean-image estimate ``x̂₀`` at the current step.
        """
        pred_noises, pred_images = self.denoise(
            noisy_images, noise_rates, signal_rates, training=training, network=network
        )
        next_noisy_images = self.reverse_diffusion_step(
            shape=shape,
            pred_images=pred_images,
            pred_noises=pred_noises,
            signal_rates=signal_rates,
            next_signal_rates=next_signal_rates,
            next_noise_rates=next_noise_rates,
            seed=seed,
            stochastic_sampling=stochastic_sampling,
        )
        return next_noisy_images, pred_images

    def reverse_diffusion(
        self,
        initial_noise,
        diffusion_steps: int,
        initial_samples=None,
        initial_step: int = 0,
        stochastic_sampling: bool = False,
        seed: keras.random.SeedGenerator | None = None,
        verbose: bool = True,
        track_progress_type: Literal[None, "x_0", "x_t"] = "x_0",
        disable_jit: bool = False,
        training: bool = False,
        network_type: Literal[None, "main", "ema"] = None,
    ):
        """Reverse diffusion process to generate images from noise.

        Args:
            initial_noise: Initial noise tensor of shape
                ``(n_images, *input_shape)``.
            diffusion_steps: Total number of diffusion steps.
            initial_samples: Optional initial samples to warm-start the
                diffusion process. The diffusion process now starts from a
                *noised* version of these samples.
                When ``initial_step == 0``, samples are noised at the maximum
                noise level (``max_t``). When ``initial_step > 0``, samples
                are noised at the noise level corresponding to ``initial_step``.
            initial_step: Step at which to begin the reverse diffusion loop.
                ``0`` runs all ``diffusion_steps`` steps from maximum noise.
                Higher values skip early (high-noise) steps and require
                ``initial_samples`` to be provided. Number of effective steps
                will be ``diffusion_steps - initial_step``.
            stochastic_sampling: Whether to use stochastic DDPM sampling
                instead of deterministic DDIM sampling.
            seed: Random seed generator.
            verbose: Whether to show a Keras progress bar.
            track_progress_type: Intermediate output to store at each step.
                ``"x_0"`` stores the Tweedie-denoised estimate; ``"x_t"``
                stores the noisy intermediate image; ``None`` disables
                tracking.
            disable_jit: Whether to disable JIT compilation.
            training: Whether to call the network in training mode.
            network_type: Which network weights to use. ``"main"`` uses the
                online network, ``"ema"`` uses the exponential-moving-average
                network. If ``None``, the choice is determined by the
                ``training`` argument.

        Returns:
            Generated images of shape ``(n_images, *input_shape)``.
        """
        num_images, *input_shape = ops.shape(initial_noise)
        step_size, progbar = self.prepare_diffusion(diffusion_steps, initial_step, verbose)

        n_dims = len(input_shape)

        base_diffusion_times = ops.ones((num_images, *[1] * n_dims)) * self.max_t

        next_noisy_images = self.prepare_schedule(
            base_diffusion_times,
            initial_noise,
            initial_samples,
            initial_step,
            step_size,
        )

        # Materialize outside the loop: a stateful seed generator cannot be advanced
        # from within a jitted loop body.
        seed = materialize_seed(seed)

        def step_fn(step, loop_state):
            noisy_images, pred_images = loop_state

            # `step` is an integer tensor once the loop is traced, and TF will not
            # implicitly promote it to the float dtype of the schedule.
            elapsed_time = ops.cast(step, base_diffusion_times.dtype) * step_size

            # separate the current noisy image to its components
            diffusion_times = base_diffusion_times - elapsed_time
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)

            # remix the predicted components using the next signal and noise rates
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(next_diffusion_times)

            # select the network used for sampling
            if network_type == "ema":
                network = self.ema_network
            elif network_type == "main":
                network = self.network
            else:
                network = None

            step_seed = fold_seed(seed, step)

            next_noisy_images, pred_images = self.solver_step(
                noisy_images=noisy_images,
                noise_rates=noise_rates,
                signal_rates=signal_rates,
                next_noise_rates=next_noise_rates,
                next_signal_rates=next_signal_rates,
                shape=(num_images, *input_shape),
                network=network,
                training=training,
                seed=step_seed,
                stochastic_sampling=stochastic_sampling,
            )

            # this new noisy image will be used in the next step
            if progbar is not None:
                progbar.update(step + 1)

            self.store_progress(step, track_progress_type, next_noisy_images, pred_images)

            loop_state = (next_noisy_images, pred_images)

            return loop_state

        _, pred_images = fori_loop(
            initial_step,
            diffusion_steps,
            step_fn,
            (
                next_noisy_images,
                ops.zeros_like(initial_noise),
            ),
            # can't jit this with progbar or tracking intermediate values
            disable_jit=verbose or track_progress_type or disable_jit,
        )

        return pred_images

    def reverse_conditional_diffusion(
        self,
        measurements,
        initial_noise,
        diffusion_steps: int,
        initial_samples=None,
        initial_step: int = 0,
        stochastic_sampling: bool = False,
        seed=None,
        verbose: bool = False,
        track_progress_type: Literal[None, "x_0", "x_t"] = None,
        disable_jit=False,
        **kwargs,
    ):
        """Reverse diffusion process conditioned on some measurement.

        Effectively performs diffusion posterior sampling ``p(x_0 | y)``
        by interleaving reverse diffusion steps with gradient-based guidance
        (e.g. DPS or DDS).

        Args:
            measurements: Conditioning observations of shape
                ``(n_images, *measurement_shape)``.
            initial_noise: Initial noise tensor of shape
                ``(n_images, *input_shape)``.
            diffusion_steps: Total number of diffusion steps.
            initial_samples: Optional initial samples to warm-start the
                diffusion process. The diffusion process now starts from a
                *noised* version of these samples.
                When ``initial_step == 0``, samples are noised at the maximum
                noise level (``max_t``). When ``initial_step > 0``, samples
                are noised at the noise level corresponding to ``initial_step``.
            initial_step: Step at which to begin the reverse diffusion loop.
                ``0`` runs all ``diffusion_steps`` steps from maximum noise.
                Higher values skip early (high-noise) steps and require
                ``initial_samples`` to be provided. Number of effective steps
                will be ``diffusion_steps - initial_step``.
            stochastic_sampling: Whether to use stochastic DDPM sampling
                instead of deterministic DDIM sampling.
            seed: Random seed generator.
            verbose: Whether to show a Keras progress bar with the guidance
                error at each step.
            track_progress_type: Intermediate output to store at each step.
                ``"x_0"`` stores the Tweedie-denoised estimate; ``"x_t"``
                stores the noisy intermediate image; ``None`` disables
                tracking.
            disable_jit: Whether to disable JIT compilation.
            **kwargs: Additional keyword arguments forwarded to the guidance
                function and measurement model (e.g. ``omega``, ``mask``).

        Returns:
            Generated images of shape ``(n_images, *input_shape)``.

        """
        num_images, *input_shape = ops.shape(initial_noise)

        step_size, progbar = self.prepare_diffusion(
            diffusion_steps,
            initial_step,
            verbose,
        )

        n_dims = len(input_shape)
        base_diffusion_times = ops.ones((num_images, *[1] * n_dims)) * self.max_t

        next_noisy_images = self.prepare_schedule(
            base_diffusion_times,
            initial_noise,
            initial_samples,
            initial_step,
            step_size,
        )

        # Materialize outside the loop: a stateful seed generator cannot be advanced
        # from within a jitted loop body.
        seed = materialize_seed(seed)

        def step_fn(step, loop_state):
            noisy_images, pred_images = loop_state

            # `step` is an integer tensor once the loop is traced, and TF will not
            # implicitly promote it to the float dtype of the schedule.
            elapsed_time = ops.cast(step, base_diffusion_times.dtype) * step_size

            diffusion_times = base_diffusion_times - elapsed_time
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)

            # remix the predicted components using the next signal and noise rates
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(next_diffusion_times)

            gradients, (error, (pred_noises, pred_images)) = self.guidance_fn(
                noisy_images,
                measurements=measurements,
                noise_rates=noise_rates,
                signal_rates=signal_rates,
                **kwargs,
            )

            step_seed = fold_seed(seed, step)
            next_noisy_images = self.reverse_diffusion_step(
                shape=(num_images, *input_shape),
                pred_images=pred_images,
                pred_noises=pred_noises,
                signal_rates=signal_rates,
                next_signal_rates=next_signal_rates,
                next_noise_rates=next_noise_rates,
                seed=step_seed,
                stochastic_sampling=stochastic_sampling,
            )

            next_noisy_images = next_noisy_images - gradients
            pred_images = pred_images - gradients

            # this new noisy image will be used in the next step
            if verbose:
                progbar.update(step + 1, [("error", error)])

            self.store_progress(step, track_progress_type, next_noisy_images, pred_images)

            loop_state = (next_noisy_images, pred_images)

            return loop_state

        _, pred_images = fori_loop(
            initial_step,
            diffusion_steps,
            step_fn,
            (
                next_noisy_images,
                ops.zeros_like(initial_noise),
            ),
            # can't jit this with progbar or tracking intermediate values
            disable_jit=verbose or track_progress_type or disable_jit,
        )

        return pred_images

    def prepare_diffusion(
        self,
        diffusion_steps: int,
        initial_step: int,
        verbose: bool,
        disable_jit: bool = False,
    ):
        """Prepare the diffusion process.

        Validates ``initial_step``, computes the step size, and optionally
        creates a Keras progress bar.

        Args:
            diffusion_steps: Total number of diffusion steps.
            initial_step: Step index at which reverse diffusion begins.
                Must satisfy ``0 <= initial_step < diffusion_steps``.
            verbose: Whether to create a Keras :class:`~keras.utils.Progbar`.
            disable_jit: When ``True``, skip the ``initial_step`` range
                assertions (required when values are runtime tensors).

        Returns:
            A ``(step_size, progbar)`` tuple where ``step_size`` is the
            uniform time increment per step and ``progbar`` is a
            :class:`~keras.utils.Progbar` instance or ``None``.
        """
        # Asserts
        if not disable_jit:
            assert initial_step >= 0, f"initial_step must be non-negative, got {initial_step}"
            assert initial_step < diffusion_steps, (
                f"initial_step must be less than diffusion_steps, got {initial_step}"
            )

        step_size = self.max_t / diffusion_steps

        if verbose:
            progbar = ProgressBar(diffusion_steps, verbose=verbose)
        else:
            progbar = None

        self.start_track_progress(diffusion_steps)

        return step_size, progbar

    def prepare_schedule(
        self,
        base_diffusion_times,
        initial_noise,
        initial_samples,
        initial_step: int,
        step_size: float,
    ):
        """Prepare the starting noisy images for the reverse diffusion loop.

        Constructs the initial ``x_t`` tensor that is fed into the first
        diffusion step.  Two cases are handled:

        - ``initial_samples`` provided: samples are mixed with noise at the
          level of ``initial_step``, skipping the highest-noise diffusion
          steps. With ``initial_step == 0`` that level is the maximum noise
          level (``max_t``) and the full diffusion process runs, from a
          noised version of the samples, weighted by ``min_signal_rate``.
        - ``initial_samples is None`` and ``initial_step == 0``:
          the starting point is pure noise (``initial_noise``).

        Args:
            base_diffusion_times: Tensor of shape
                ``(n_images, *[1]*n_dims)`` filled with ``max_t``.
            initial_noise: Pure noise tensor of shape
                ``(n_images, *input_shape)``.
            initial_samples: Optional samples of shape ``(n_images, *input_shape)``.
                The diffusion process always starts from a *noised*
                version of these samples.
            initial_step: Step index at which reverse diffusion begins.
            step_size: Uniform time increment per diffusion step.

        Returns:
            Noisy images tensor of shape ``(n_images, *input_shape)`` to
            use as the starting point ``x_t`` for the diffusion loop.
        """
        # We can optionally start with a set of samples that are partially noised
        if initial_samples is not None:
            starting_diffusion_times = base_diffusion_times - (initial_step * step_size)
            noise_rates, signal_rates = self.diffusion_schedule(starting_diffusion_times)
            next_noisy_images = signal_rates * initial_samples + noise_rates * initial_noise
        elif initial_step == 0:
            # important line:
            # at the first sampling step, the "noisy image" is pure noise
            # but its signal rate is assumed to be nonzero (min_signal_rate)
            next_noisy_images = initial_noise
        else:
            raise ValueError(
                "Why are you trying to do this? Initial samples should be provided "
                "if initial_step is greater than 0 (i.e. you want to start with "
                "a partially noised image)"
            )
        return next_noisy_images

    def start_track_progress(self, diffusion_steps: int, initial_step: int = 0):
        """Initialize progress tracking for the diffusion process.

        Resets :attr:`track_progress` and sets
        :attr:`track_progress_interval` so that at most 50 frames are
        stored during the diffusion trajectory (to keep memory usage
        bounded for large step counts).

        Args:
            diffusion_steps: Total number of diffusion steps.
            initial_step: Step index at which reverse diffusion begins.
        """
        self.track_progress = []
        remaining = max(1, diffusion_steps - int(initial_step))
        if remaining > 50:
            self.track_progress_interval = remaining // 50
        else:
            self.track_progress_interval = 1

    def store_progress(
        self,
        step: int,
        track_progress_type: Literal[None, "x_0", "x_t"],
        next_noisy_images,
        pred_images,
    ):
        """Store an intermediate diffusion frame in :attr:`track_progress`.

        Frames are stored every :attr:`track_progress_interval` steps.
        Does nothing when ``track_progress_type`` is ``None``.

        Args:
            step: Current diffusion step index.
            track_progress_type: Which tensor to store.  ``"x_0"`` stores
                the Tweedie-denoised estimate (predicted clean image);
                ``"x_t"`` stores the noisy intermediate image.
            next_noisy_images: Noisy images ``x_t`` after the current step.
            pred_images: Predicted clean images ``x_0`` at the current step.
        """
        if not track_progress_type:
            return
        if step % self.track_progress_interval == 0:
            if track_progress_type == "x_0":
                self.track_progress.append(ops.convert_to_numpy(pred_images))
            elif track_progress_type == "x_t":
                self.track_progress.append(ops.convert_to_numpy(next_noisy_images))
            else:
                raise ValueError("Invalid track_progress_type")


register_presets(diffusion_model_presets, DiffusionModel)


class DiffusionGuidance(abc.ABC):
    """Base class for diffusion guidance methods."""

    # Set by bind(), before setup() and any guidance call.
    diffusion_model: DiffusionModel

    def __init__(
        self,
        measurement_model: MeasurementModel | None = None,
        disable_jit: bool = False,
    ):
        """Initialize the diffusion guidance.

        The guidance is bound to a diffusion model when it is passed to
        :class:`DiffusionModel` (or :meth:`DiffusionModel.set_guidance`), which
        calls :meth:`bind`.

        Args:
            measurement_model: The measurement model :math:`y = A(x) + n`. If ``None``,
                the measurement model of the diffusion model is used.
            disable_jit: Whether to disable JIT compilation of the guidance
                function.
        """
        super().__init__()

        name = type(self).__name__
        if isinstance(measurement_model, DiffusionModel):
            raise TypeError(
                f"{name} no longer takes the diffusion model. Build it from a measurement "
                f"model and pass it to the model, e.g. "
                f"DiffusionModel(guidance={name}(InpaintingMeasurement())) or "
                f"model.set_guidance({name}(...))."
            )
        if measurement_model is not None and not isinstance(measurement_model, MeasurementModel):
            raise TypeError(
                f"measurement_model must be a MeasurementModel, "
                f"got {type(measurement_model).__name__}."
            )

        self._measurement_model = measurement_model
        self.disable_jit = disable_jit
        self.diffusion_model = None  # ty: ignore[invalid-assignment]

    @property
    def measurement_model(self) -> MeasurementModel:
        """Its own measurement model, else the one of the bound diffusion model."""
        if self._measurement_model is None and self.diffusion_model is not None:
            return self.diffusion_model.measurement_model
        return self._measurement_model  # ty: ignore[invalid-return-type]

    @measurement_model.setter
    def measurement_model(self, value):
        self._measurement_model = value

    # Decorate the accessors, not the property, so type checkers flag reads and writes.
    @property
    @deprecated("Use measurement_model instead.")
    def operator(self):
        """Deprecated alias for :attr:`measurement_model`."""
        return self.measurement_model

    @operator.setter
    @deprecated("Use measurement_model instead.")
    def operator(self, value):
        self.measurement_model = value

    def bind(self, diffusion_model: DiffusionModel):
        """Bind the guidance to a diffusion model and call :meth:`setup`.

        Args:
            diffusion_model: The diffusion model to guide. Its measurement model is
                used if the guidance has none of its own.

        Returns:
            The guidance itself.
        """
        if self.diffusion_model is not None and self.diffusion_model is not diffusion_model:
            raise ValueError(
                "This guidance is already bound to another diffusion model, create a new one."
            )
        if self._measurement_model is None and diffusion_model.measurement_model is None:
            raise ValueError("A measurement model must be provided for guidance.")
        self.diffusion_model = diffusion_model
        self.setup()
        return self

    @abc.abstractmethod
    def setup(self):
        """Setup the guidance function, after ``self.diffusion_model`` is set.

        Should be implemented by subclasses.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def __call__(self, *args, **kwargs):
        """Call the guidance function."""
        raise NotImplementedError


@diffusion_guidance_registry(name="dps")
class DPS(DiffusionGuidance):
    """Diffusion Posterior Sampling guidance."""

    def setup(self):
        """Setup the autograd function for DPS."""
        self.autograd = AutoGrad()
        self.autograd.set_function(self.compute_error)
        self.gradient_fn = self.autograd.get_gradient_and_value_jit_fn(
            has_aux=True,
            disable_jit=self.disable_jit,
        )

    def compute_error(
        self,
        noisy_images,
        measurements,
        noise_rates,
        signal_rates,
        omega: float,
        **kwargs,
    ):
        r"""Compute the DPS measurement error for gradient computation.

        Following the DPS implementation, the
        loss is a standard L2 norm.

        Args:
            noisy_images: Noisy images ``x_t`` of shape
                ``(n_images, *input_shape)``.
            measurements: Target observations ``y``.
            noise_rates: Noise rates at the current diffusion time.
            signal_rates: Signal rates at the current diffusion time.
            omega: Scalar step-size weight for the measurement gradient.
            **kwargs: Additional keyword arguments forwarded to the
                measurement model's ``forward`` method (e.g. ``mask``).

        Returns:
            A ``(measurement_error, (pred_noises, pred_images))`` tuple
            where ``measurement_error`` is the scalar loss and
            ``pred_noises`` / ``pred_images`` are the denoiser outputs.
        """
        pred_noises, pred_images = self.diffusion_model.denoise(
            noisy_images,
            noise_rates,
            signal_rates,
            training=False,
        )

        # See the original DPS implementation
        # https://github.com/DPS2022/diffusion-posterior-sampling/blob/effbde7325b22ce8dc3e2c06c160c021e743a12d/guided_diffusion/condition_methods.py#L31  # noqa: E501
        # As well as interesting discussion on the DPS loss:
        # https://github.com/DPS2022/diffusion-posterior-sampling/issues/20
        predicted_measurements = self.measurement_model.forward(pred_images, **kwargs)
        measurement_error = omega * L2(measurements - predicted_measurements)

        return measurement_error, (pred_noises, pred_images)

    def __call__(self, noisy_images, **kwargs):
        """Compute DPS gradients and denoiser outputs.

        Calls the JIT-compiled gradient function obtained from
        :meth:`setup`.

        Args:
            noisy_images: Noisy images ``x_t`` of shape
                ``(n_images, *input_shape)``.
            **kwargs: Keyword arguments forwarded to :meth:`compute_error`
                (``measurements``, ``noise_rates``, ``signal_rates``,
                ``omega``, and any measurement model kwargs such as ``mask``).

        Returns:
            A ``(gradients, (measurement_error, (pred_noises, pred_images)))``
            tuple.  ``gradients`` is the gradient of the measurement error
            w.r.t. ``noisy_images`` and can be subtracted directly from the
            reverse-diffusion update.
        """
        return self.gradient_fn(noisy_images, **kwargs)


@diffusion_guidance_registry(name="dds")
class DDS(DiffusionGuidance):
    """
    Decomposed Diffusion Sampling guidance.

    .. citation:: chung2024decomposed
    """

    def setup(self):
        """Setup DDS guidance function."""
        self._call = self.call if self.disable_jit else jit(self.call)

    def Acg(self, x, **op_kwargs):
        # we transform the operator from A(x) to A.T(A(x)) to get the normal equations,
        # so that it is suitable for conjugate gradient. (symmetric, positive definite)
        # Normal equations: A^T y = A^T A x
        A = self.measurement_model
        return A.transpose(A.forward(x, **op_kwargs), **op_kwargs)

    def conjugate_gradient_inner_loop(self, i, loop_state, eps=1e-5):
        """
        A single iteration of the conjugate gradient method.
        This involves minimizing the error of x along the current search
        vector p, and then choosing the next search vector.

        Reference code from: https://github.com/svi-diffusion/
        """
        p, rs_old, r, x, eps, op_kwargs = loop_state

        # compute alpha
        Ap = self.Acg(p, **op_kwargs)  # transform search vector p by A
        a = rs_old / ops.sum(p * Ap)  # minimize f along the line p

        x_new = x + a * p  # set new x at the minimum of f along line p
        r_new = r - a * Ap  # shortcut to compute next residual

        # compute Gram-Schmidt coefficient beta to choose next search vector
        # so that p_new is A-orthogonal to p_current.
        rs_new = ops.sum(r_new * r_new)
        p_new = r_new + (rs_new / rs_old) * p

        # this is like a jittable 'break' -- if the residual
        # is less than eps, then we just return the old
        # loop state rather than the updated one.
        next_loop_state = ops.cond(
            ops.abs(ops.sqrt(rs_old)) < eps,
            lambda: (p, rs_old, r, x, eps, op_kwargs),
            lambda: (p_new, rs_new, r_new, x_new, eps, op_kwargs),
        )

        return next_loop_state

    def call(
        self,
        noisy_images,
        measurements,
        noise_rates,
        signal_rates,
        n_inner: int,
        eps: float,
        verbose: bool,
        **op_kwargs,
    ):
        r"""Run one DDS guidance step via conjugate gradient.

        Denoises ``x_t`` to obtain an initial ``x_0`` estimate, then
        refines it by solving the normal equations
        :math:`A^\top A\, x = A^\top y` with ``n_inner`` conjugate
        gradient iterations.

        Args:
            noisy_images: Noisy images ``x_t`` of shape
                ``(n_images, *input_shape)``.
            measurements: Target observations ``y``.
            noise_rates: Noise rates at the current diffusion time.
            signal_rates: Signal rates at the current diffusion time.
            n_inner: Number of conjugate gradient iterations.
            eps: Convergence tolerance; CG stops early when the residual
                norm falls below this threshold.
            verbose: When ``True``, compute and return the measurement
                error ``‖y - A(x̂_0)‖``. When ``False``, the error is
                returned as ``0.0`` to avoid extra computation.
            **op_kwargs: Additional keyword arguments forwarded to the
                measurement model (e.g. ``mask``).

        Returns:
            A ``(gradients, (measurement_error, (pred_noises, pred_images)))``
            tuple.  ``gradients`` is a zero tensor because DDS performs
            guidance entirely inside the CG loop; the caller subtracts it
            as a no-op.
        """
        pred_noises, pred_images = self.diffusion_model.denoise(
            noisy_images,
            noise_rates,
            signal_rates,
            training=False,
        )
        measurements_cg = self.measurement_model.transpose(measurements, **op_kwargs)
        r = measurements_cg - self.Acg(pred_images, **op_kwargs)  # residual
        p = ops.copy(r)  # initial search vector = residual
        rs_old = ops.sum(r * r)  # residual dot product
        _, _, _, pred_images_updated_cg, _, _ = fori_loop(
            0,
            n_inner,
            self.conjugate_gradient_inner_loop,
            (p, rs_old, r, pred_images, eps, op_kwargs),
        )

        # Not strictly necessary, just for debugging
        error = ops.cond(
            verbose,
            lambda: L2(
                measurements - self.measurement_model.forward(pred_images_updated_cg, **op_kwargs)
            ),
            lambda: 0.0,
        )

        pred_images = pred_images_updated_cg
        # we have already performed the guidance steps in self.conjugate_gradient_method, so
        # we can set these gradients to zero.
        gradients = ops.zeros_like(pred_images)
        return gradients, (error, (pred_noises, pred_images))

    def __call__(
        self,
        noisy_images,
        measurements,
        noise_rates,
        signal_rates,
        n_inner: int = 5,
        eps: float = 1e-5,
        verbose: bool = False,
        **op_kwargs,
    ):
        """Run one DDS guidance step (public entry point).

        Delegates to :meth:`call`, which may be JIT-compiled depending on
        :attr:`disable_jit`.

        Args:
            noisy_images: Noisy images ``x_t`` of shape
                ``(n_images, *input_shape)``.
            measurements: Target observations ``y``.
            noise_rates: Noise rates at the current diffusion time.
            signal_rates: Signal rates at the current diffusion time.
            n_inner: Number of conjugate gradient iterations. Default: ``5``.
            eps: Convergence tolerance for the CG solver. Default: ``1e-5``.
            verbose: When ``True``, compute and return the measurement
                error for logging. Default: ``False``.
            **op_kwargs: Additional keyword arguments forwarded to the
                measurement model (e.g. ``mask``).

        Returns:
            A ``(gradients, (measurement_error, (pred_noises, pred_images)))``
            tuple (see :meth:`call`).
        """
        return self._call(
            noisy_images,
            measurements,
            noise_rates,
            signal_rates,
            n_inner,
            eps,
            verbose,
            **op_kwargs,
        )


@diffusion_guidance_registry(name="nuclear-dps")
class NuclearDiffusion(DPS):
    r"""Nuclear Diffusion posterior sampling guidance.

    A hybrid framework that combines diffusion posterior sampling (DPS) with low-rank
    temporal modeling for video restoration. This method replaces the sparsity assumption
    in Robust Principal Component Analysis (RPCA) with a learned diffusion prior while
    maintaining a nuclear norm penalty on the background component to encourage low-rank
    temporal structure.


    .. seealso::

        - :func:`~zea.func.dehaze_nuclear_diffusion`: The dehazing application of this method
        - :doc:`../notebooks/models/nuclear_dehazing_example`: Example notebook demonstrating
          the method on cardiac ultrasound dehazing
        - :class:`DPS`: Base diffusion posterior sampling guidance

    **Mathematical Formulation:**

    Given observations :math:`\mathbf{Y} \in \mathbb{R}^{n \times p}` (video frames),
    Nuclear Diffusion jointly samples the signal :math:`\mathbf{X}` and low-rank background
    :math:`\mathbf{L}` from the posterior:

    .. math::

        \mathbf{X}, \mathbf{L} \sim p_\theta(\mathbf{X}, \mathbf{L} \mid \mathbf{Y})

    The posterior is factorized as:

    .. math::

        p(\mathbf{Y}, \mathbf{L}, \mathbf{X}) = p(\mathbf{Y} \mid \mathbf{L}, \mathbf{X}) \, p(\mathbf{L}) \, p_\theta(\mathbf{X})

    where:

    - :math:`p(\mathbf{Y} \mid \mathbf{L}, \mathbf{X}) = \mathcal{N}(\mathbf{Y}; \mathbf{L}+\mathbf{X}, \mu^{-1} \mathbf{I})`
      is the likelihood (measurement model)
    - :math:`p(\mathbf{L}) \propto \exp(-\gamma \|\mathbf{L}\|_*)` enforces low-rank structure
      via the nuclear norm :math:`\|\mathbf{L}\|_* = \sum_i \sigma_i(\mathbf{L})`
    - :math:`p_\theta(\mathbf{X})` is a learned diffusion prior capturing complex signal structure

    The diffusion prior operates on individual frames :math:`\mathbf{x}^t \in \mathbb{R}^n`,
    while temporal dependencies are enforced through the nuclear norm on :math:`\mathbf{L}`.

    This guidance method alternates between reverse diffusion and measurement-guided updates,
    computing gradients from both the measurement error and the nuclear norm penalty:

    Args:
        measurement_model: The measurement model, e.g.
            :class:`~zea.models.measurement.LinearInterpMeasurement`.
        disable_jit: Whether to disable JIT compilation.

    .. citation:: stevens2026nuclear

    """  # noqa: E501

    @staticmethod
    def nuclear_norm_penalty(background_images):
        r"""Compute nuclear norm penalty for low-rank enforcement.

        The nuclear norm (sum of singular values) encourages low-rank structure in
        the background component across time. For a matrix :math:`\mathbf{L}`, it is
        defined as:

        .. math::

            \|\mathbf{L}\|_* = \sum_{i=1}^{r} \sigma_i(\mathbf{L})

        where :math:`\sigma_i` are the singular values and :math:`r` is the rank.

        Args:
            background_images: Background images of shape
                ``(batch, frames, height, width, channels)``.
                Each sequence is reshaped to a matrix of shape ``(frames, height x width x channels)``
                before computing the nuclear norm.

        Returns:
            Nuclear norm penalty summed across the batch and normalized by number of frames.

        Note:
            The input is reshaped from ``(batch, frames, H, W, C)`` to ``(batch, frames, HxWxC)``
            before computing the singular values.
        """  # noqa: E501
        n_batch, n_frames, height, width, channels = ops.shape(background_images)
        background_images_flattened = ops.reshape(
            background_images, (n_batch, n_frames, height * width * channels)
        )
        background_nuclear_penalty = ops.norm(background_images_flattened, axis=(1, 2), ord="nuc")

        # normalize nuclear penalty
        background_nuclear_penalty /= n_frames

        # sum across batches
        return ops.sum(background_nuclear_penalty)

    @staticmethod
    def weighted_nuclear_norm_penalty(background_images, weight_factor: float = 2.0):
        r"""Compute weighted nuclear norm penalty with enhanced rank control.

        This implements a WNNM-style (Weighted Nuclear Norm Minimization) penalty that
        penalizes smaller singular values more heavily than larger ones, suppressing the
        spectrum tail to enforce low-rank structure. The weighted penalty is:

        .. math::

            \|\mathbf{L}\|_{w,*} = \sum_{i=1}^{r} w_i \cdot \sigma_i(\mathbf{L})

        where :math:`w_i = 1 + \alpha \cdot \frac{i}{r}` increases linearly with the
        index :math:`i`, and :math:`\alpha` is the ``weight_factor``. Since ``ops.svd``
        returns singular values in descending order (:math:`\sigma_1 \geq \sigma_2 \geq \cdots`),
        higher indices correspond to smaller singular values, which receive larger weights.

        Args:
            background_images: Background images of shape ``(batch, frames, height, width, channels)``.
            weight_factor: Scaling factor :math:`\alpha` controlling how much more to penalize
                smaller singular values (the spectrum tail). Default is 2.0.

        Returns:
            Weighted nuclear norm penalty summed across the batch and normalized by number of frames.

        Note:
            This is a drop-in replacement for :meth:`nuclear_norm_penalty` that provides
            better rank control by more aggressively penalizing the tail of the singular value
            spectrum (smaller singular values) rather than the leading ones.
        """  # noqa: E501
        n_batch, n_frames, height, width, channels = ops.shape(background_images)
        background_images_flattened = ops.reshape(
            background_images, (n_batch, n_frames, height * width * channels)
        )

        def weighted_svd_penalty(matrix):
            """Compute weighted SVD penalty for a matrix"""
            _, s_vals, _ = ops.svd(matrix, full_matrices=False)
            n_sv = ops.shape(s_vals)[0]
            weights = 1.0 + weight_factor * ops.arange(n_sv, dtype="float32") / ops.cast(
                n_sv, "float32"
            )
            return ops.sum(weights * s_vals)

        # Apply weighted penalty to each batch element
        weighted_penalties = ops.vectorized_map(weighted_svd_penalty, background_images_flattened)

        # normalize by number of frames
        weighted_penalties /= n_frames

        # sum across batches (same as original)
        return ops.sum(weighted_penalties)

    def compute_error(
        self,
        combined_images,
        measurements,
        noise_rates,
        signal_rates,
        omega: float = 1.0,
        gamma: float = 1.0,
        rank_weight_factor: float | None = None,
        step: int | None = None,
        total_steps: int | None = None,
        initial_step: int = 100,
        max_alpha: float = 0.5,
        **kwargs,
    ):
        r"""Compute measurement error for joint diffusion posterior sampling.

        Args:
            combined_images: Concatenated noisy images, containing both foreground and background
                components, shape ``(batch, frames, H, W, 2C)``. In the context of cardiac
                ultrasound dehazing, the first C channels correspond to the tissue signal
                (foreground), and the next C channels correspond to the haze (background) component.
            measurements: Target measurements :math:`\mathbf{Y}`, shape ``(batch, frames, H, W, C)``.
            noise_rates: Current noise rates from the diffusion schedule, shape ``(batch, frames, 1, 1, 1)``.
            signal_rates: Current signal rates from the diffusion schedule, shape ``(batch, frames, 1, 1, 1)``.
            omega: Weight :math:`\omega` for the measurement error term (L2 reconstruction loss).
            gamma: Weight :math:`\gamma` for the nuclear norm penalty term.
            rank_weight_factor: Optional weight factor for :meth:`weighted_nuclear_norm_penalty`.
                If ``None``, uses standard :meth:`nuclear_norm_penalty`.
            step: Current diffusion step for progressive blending. Used to compute :math:`\alpha(t)`.
            total_steps: Total number of diffusion steps.
            initial_step: Step at which to start progressive blending.
            max_alpha: Maximum value for :math:`\alpha` at the final step. The alpha parameter mixes
                foreground and background predictions, but only after the initial_step to allow the
                diffusion model to first focus on generating the foreground signal before blending
                in the background component.
            **kwargs: Additional arguments (unused).

        Returns:
            A tuple containing:

            - **measurement_error** (float): Combined loss :math:`\mathcal{L}`.
            - **aux** (tuple): Auxiliary outputs:
              ``(pred_noises_foreground, pred_images_foreground, noisy_background_images, l2_error, nuclear_penalty)``

        .. note::
            The progressive blending factor :math:`\alpha(t)` linearly increases from 0
            at ``initial_step`` and plateaus at ``max_alpha`` once normalized progress
            reaches ``max_alpha``, allowing the background component to gradually influence
            the reconstruction and then saturate for the remainder of sampling.

        """  # noqa: E501
        channels = ops.shape(combined_images)[-1] // 2
        noisy_foreground_images = combined_images[..., :channels]
        noisy_background_images = combined_images[..., channels:]

        # Transpose for ops.map
        noisy_tissue_seq = ops.swapaxes(noisy_foreground_images, 0, 1)  # [S, B, H, W, C]
        # Signal and noise rates are the same throughout the sequence, so can just
        # grab the first batch and reuse that
        noise_rates_s = noise_rates[:, 0, ...]
        signal_rates_s = signal_rates[:, 0, ...]

        def denoise_step(x_s):
            pred_noises, pred_images = self.diffusion_model.denoise(
                x_s, noise_rates_s, signal_rates_s, training=False
            )
            return {"pred_noises": pred_noises, "pred_images": pred_images}

        denoised = ops.map(denoise_step, noisy_tissue_seq)
        pred_noises_foreground = ops.swapaxes(denoised["pred_noises"], 0, 1)  # [B, S, H, W, C]
        pred_images_foreground = ops.swapaxes(denoised["pred_images"], 0, 1)  # [B, S, H, W, C]

        assert step is not None and total_steps is not None
        alpha = ops.clip(
            (step - initial_step) / (total_steps - initial_step), 0.0, max_alpha
        )  # linear after initial_step
        pred_measurements = (1 - alpha) * pred_images_foreground + (alpha) * noisy_background_images

        l2_error = L2(measurements - pred_measurements)

        # Choose penalty function for nuclear norm
        if rank_weight_factor is not None:
            background_nuclear_penalty = self.weighted_nuclear_norm_penalty(
                noisy_background_images, rank_weight_factor
            )
        else:
            background_nuclear_penalty = self.nuclear_norm_penalty(noisy_background_images)

        # NOTE: we sum across batches for the nuclear norm here.
        # the gradient of sums = sum of gradients
        nuclear_penalty = ops.sum(background_nuclear_penalty)

        # Combine all penalty terms
        measurement_error = omega * l2_error + gamma * nuclear_penalty

        return measurement_error, (
            pred_noises_foreground,
            pred_images_foreground,
            noisy_background_images,
            l2_error,
            nuclear_penalty,
        )

    def __call__(
        self,
        noisy_images1,
        noisy_images2,
        measurements,
        noise_rates,
        signal_rates,
        omega: float = 1.0,
        gamma: float = 1.0,
        **kwargs,
    ):
        r"""Compute guidance gradients for posterior sampling.

        This method concatenates the noisy foreground and background images, computes the
        combined loss via :meth:`compute_error`, and returns separate gradients
        for each component.

        Args:
            noisy_images1: Noisy foreground images :math:`\mathbf{x}_t` from the diffusion model,
                shape ``(batch, frames, H, W, C)``.
            noisy_images2: Noisy background images :math:`\mathbf{L}_t`,
                shape ``(batch, frames, H, W, C)``.
            measurements: Target measurements :math:`\mathbf{Y}`, shape ``(batch, frames, H, W, C)``.
            noise_rates: Current noise rates from diffusion schedule.
            signal_rates: Current signal rates from diffusion schedule.
            omega: Weight for the measurement error term. Default is 1.0.
            gamma: Weight for the nuclear norm penalty term. Default is 1.0.
            **kwargs: Additional arguments passed to :meth:`compute_error` (e.g., ``gamma``,
                ``rank_weight_factor``, ``step``, ``total_steps``).

        Returns:
            A tuple containing:

            - **gradients** (tuple): ``(grad_foreground, grad_background)`` - gradients for foreground and background.
            - **loss_info** (tuple): ``(loss, aux)`` where:

              - **loss** (float): Combined loss value.
              - **aux** (tuple): Auxiliary outputs from :meth:`compute_error`.
        """  # noqa: E501

        combined_input = ops.concatenate([noisy_images1, noisy_images2], axis=-1)
        gradients, (loss, aux) = self.gradient_fn(
            combined_input,
            measurements=measurements,
            noise_rates=noise_rates,
            signal_rates=signal_rates,
            omega=omega,
            gamma=gamma,
            **kwargs,
        )
        channels = ops.shape(gradients)[-1] // 2
        grad1 = gradients[..., :channels]
        grad2 = gradients[..., channels:]
        return (grad1, grad2), (loss, aux)
