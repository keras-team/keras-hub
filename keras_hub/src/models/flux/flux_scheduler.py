import keras
from keras import ops


class FluxFlowMatchScheduler(keras.layers.Layer):
    """Flow-matching Euler schedule used by FLUX.1.

    Step `i` of `n` uses `t_i = 1 - i / n`, i.e.
    `np.linspace(1, 1 / n, n)[i]`, as built by diffusers' `FluxPipeline`.
    `t_i` is then shifted with one of the two time shifts of diffusers'
    `FlowMatchEulerDiscreteScheduler`:

    - `use_dynamic_shifting=False` (FLUX.1 [schnell]): the static shift
      `shift * t / (1 + (shift - 1) * t)`. With FLUX.1 [schnell]'s
      `shift=1.0` the schedule is not shifted.
    - `use_dynamic_shifting=True` (FLUX.1 [dev]): the exponential time shift
      `exp(mu) / (exp(mu) + (1 / t - 1))`, where `mu` is interpolated
      linearly in the image sequence length, from `base_shift` at
      `base_image_seq_len` tokens to `max_shift` at `max_image_seq_len`
      tokens (`calculate_shift` in diffusers' `FluxPipeline`).

    Step `n` is the terminal sigma, `0`.

    Sigmas are computed on the fly from `(step, num_steps)` rather than
    precomputed, so `num_steps` can stay a traced tensor inside a compiled
    generate function without baking a stale schedule into the trace.

    Args:
        image_seq_len: int. The number of packed latent tokens the schedule
            is shifted for, i.e. `(height // 16) * (width // 16)`.
        shift: float. The static time shift. Only used when
            `use_dynamic_shifting=False`. Defaults to `1.0`.
        use_dynamic_shifting: bool. Whether to shift the schedule with the
            resolution-dependent exponential time shift. Defaults to `False`.
        base_shift: float. `mu` at `base_image_seq_len` tokens. Defaults to
            `0.5`.
        max_shift: float. `mu` at `max_image_seq_len` tokens. Defaults to
            `1.15`.
        base_image_seq_len: int. Defaults to `256`.
        max_image_seq_len: int. Defaults to `4096`.
        **kwargs: other keyword arguments passed to `keras.layers.Layer`,
            including `name`, `dtype` etc.

    Call arguments:
        step: int scalar tensor. The current step, in `[0, n]`.
        num_steps: int scalar tensor. The total number of steps `n`.

    Returns:
        A float32 tensor of shape `(1,)`: the sigma (the noise level, which is
        also the flow-matching time passed to the transformer) of `step`.
    """

    def __init__(
        self,
        image_seq_len,
        shift=1.0,
        use_dynamic_shifting=False,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=4096,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_seq_len = int(image_seq_len)
        self.shift = float(shift)
        self.use_dynamic_shifting = bool(use_dynamic_shifting)
        self.base_shift = float(base_shift)
        self.max_shift = float(max_shift)
        self.base_image_seq_len = int(base_image_seq_len)
        self.max_image_seq_len = int(max_image_seq_len)

    @property
    def mu(self):
        """The exponential time shift for `image_seq_len` tokens."""
        slope = (self.max_shift - self.base_shift) / (
            self.max_image_seq_len - self.base_image_seq_len
        )
        intercept = self.base_shift - slope * self.base_image_seq_len
        return self.image_seq_len * slope + intercept

    def call(self, step, num_steps):
        step = ops.cast(step, "float32")
        n = ops.cast(num_steps, "float32")
        # `np.linspace(1, 1 / n, n)[i] == 1 - i / n`. Clamped so the terminal
        # step does not divide by zero; it is replaced by `0` below.
        t = ops.maximum(1.0 - step / n, 1e-12)
        if self.use_dynamic_shifting:
            exp_mu = ops.exp(ops.convert_to_tensor(self.mu, "float32"))
            sigma = exp_mu / (exp_mu + (1.0 / t - 1.0))
        else:
            sigma = self.shift * t / (1.0 + (self.shift - 1.0) * t)
        sigma = ops.where(step < n, sigma, ops.zeros_like(sigma))
        return ops.reshape(sigma, (1,))

    def compute_output_shape(self, step_shape, num_steps_shape):
        return (1,)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "image_seq_len": self.image_seq_len,
                "shift": self.shift,
                "use_dynamic_shifting": self.use_dynamic_shifting,
                "base_shift": self.base_shift,
                "max_shift": self.max_shift,
                "base_image_seq_len": self.base_image_seq_len,
                "max_image_seq_len": self.max_image_seq_len,
            }
        )
        return config
