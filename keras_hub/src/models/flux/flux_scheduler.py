import math

import keras
from keras import ops


def calculate_shift(
    image_seq_len,
    base_image_seq_len=256,
    max_image_seq_len=4096,
    base_shift=0.5,
    max_shift=1.15,
):
    """The FLUX.1 timestep shift `mu` for a resolution.

    `mu` is interpolated linearly between `base_shift` at
    `base_image_seq_len` latent tokens and `max_shift` at
    `max_image_seq_len`, as `calculate_shift` in diffusers' `FluxPipeline`
    and `get_lin_function` in the reference implementation.

    Args:
        image_seq_len: int. The number of packed latent tokens, i.e.
            `(height // 16) * (width // 16)`.
        base_image_seq_len: int. Defaults to `256`.
        max_image_seq_len: int. Defaults to `4096`.
        base_shift: float. Defaults to `0.5`.
        max_shift: float. Defaults to `1.15`.

    Returns:
        A float.
    """
    slope = (max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)
    intercept = base_shift - slope * base_image_seq_len
    return float(image_seq_len) * slope + intercept


class FluxFlowMatchScheduler(keras.layers.Layer):
    """Flow-matching Euler schedule used by FLUX.1.

    Step `i` of `n` uses `t_i = 1 - i / n`. FLUX.1 [dev] shifts it with the
    resolution-dependent exponential time shift
    `exp(mu) / (exp(mu) + (1 / t - 1))`, where `mu` comes from
    `calculate_shift`. FLUX.1 [schnell] uses a constant shift instead,
    `shift * t / (1 + (shift - 1) * t)`, with `shift=1`: no shift at all.
    Step `n` is the terminal sigma, `0`.

    This matches diffusers' `FlowMatchEulerDiscreteScheduler` as driven by
    `FluxPipeline` (`use_dynamic_shifting=True` for [dev] and `False` for
    [schnell]), and `get_schedule` in the reference implementation.

    Sigmas are computed on the fly from `(step, num_steps)` rather than
    precomputed, so `num_steps` can stay a traced tensor inside a compiled
    generate function without baking a stale schedule into the trace.

    Args:
        image_seq_len: int. The number of packed latent tokens the schedule
            is shifted for.
        use_dynamic_shifting: bool. Whether to use the resolution-dependent
            shift (FLUX.1 [dev]) instead of the constant `shift` (FLUX.1
            [schnell]). Defaults to `False`.
        shift: float. The constant shift, used when
            `use_dynamic_shifting=False`. Defaults to `1.0`.
        base_shift: float. Defaults to `0.5`.
        max_shift: float. Defaults to `1.15`.
        base_image_seq_len: int. Defaults to `256`.
        max_image_seq_len: int. Defaults to `4096`.
        **kwargs: other keyword arguments passed to `keras.layers.Layer`,
            including `name`, `dtype` etc.

    Call arguments:
        step: int or int scalar tensor. The current step, in `[0, n]`.
        num_steps: int or int scalar tensor. The total number of steps `n`.

    Returns:
        A float32 tensor of shape `(1,)`: the sigma (the noise level, which is
        also the flow-matching time passed to the transformer) of `step`.
    """

    def __init__(
        self,
        image_seq_len,
        use_dynamic_shifting=False,
        shift=1.0,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=4096,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_seq_len = int(image_seq_len)
        self.use_dynamic_shifting = bool(use_dynamic_shifting)
        self.shift = float(shift)
        self.base_shift = float(base_shift)
        self.max_shift = float(max_shift)
        self.base_image_seq_len = int(base_image_seq_len)
        self.max_image_seq_len = int(max_image_seq_len)
        self.mu = calculate_shift(
            self.image_seq_len,
            base_image_seq_len=self.base_image_seq_len,
            max_image_seq_len=self.max_image_seq_len,
            base_shift=self.base_shift,
            max_shift=self.max_shift,
        )

    def call(self, step, num_steps):
        step = ops.cast(step, "float32")
        n = ops.cast(num_steps, "float32")
        # `np.linspace(1, 1 / n, n)[i] == 1 - i / n`. Clamped so the terminal
        # step does not divide by zero; it is replaced by `0` below.
        t = ops.maximum(1.0 - step / n, 1e-12)
        if self.use_dynamic_shifting:
            exp_mu = math.exp(self.mu)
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
                "use_dynamic_shifting": self.use_dynamic_shifting,
                "shift": self.shift,
                "base_shift": self.base_shift,
                "max_shift": self.max_shift,
                "base_image_seq_len": self.base_image_seq_len,
                "max_image_seq_len": self.max_image_seq_len,
            }
        )
        return config
