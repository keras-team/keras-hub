import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.flux.flux_scheduler import FluxFlowMatchScheduler
from keras_hub.src.models.flux.flux_scheduler import calculate_shift
from keras_hub.src.tests.test_case import TestCase


def keras_sigmas(scheduler, num_steps):
    num_steps_tensor = ops.convert_to_tensor(num_steps)
    return np.concatenate(
        [
            ops.convert_to_numpy(
                scheduler(ops.convert_to_tensor(step), num_steps_tensor)
            )
            for step in range(num_steps + 1)
        ]
    )


class FluxFlowMatchSchedulerTest(TestCase):
    def test_calculate_shift(self):
        self.assertAllClose(calculate_shift(256), 0.5)
        self.assertAllClose(calculate_shift(4096), 1.15)
        # 1024x1024 images: 64 * 64 packed latent tokens.
        self.assertAllClose(
            calculate_shift(4096 // 2), 0.5 + 0.65 * 1792 / 3840
        )

    def test_schnell_schedule(self):
        # No shift: `1 - i / n`, then the terminal `0`.
        scheduler = FluxFlowMatchScheduler(1024)
        self.assertAllClose(
            keras_sigmas(scheduler, 4), [1.0, 0.75, 0.5, 0.25, 0.0]
        )

    def test_constant_shift(self):
        scheduler = FluxFlowMatchScheduler(1024, shift=3.0)
        t = np.array([1.0, 0.75, 0.5, 0.25])
        expected = 3.0 * t / (1.0 + 2.0 * t)
        self.assertAllClose(keras_sigmas(scheduler, 4), [*expected, 0.0])

    def test_dynamic_shift(self):
        scheduler = FluxFlowMatchScheduler(1024, use_dynamic_shifting=True)
        mu = calculate_shift(1024)
        t = np.array([1.0, 0.75, 0.5, 0.25])
        expected = np.exp(mu) / (np.exp(mu) + (1.0 / t - 1.0))
        self.assertAllClose(keras_sigmas(scheduler, 4), [*expected, 0.0])

    def test_matches_diffusers(self):
        diffusers = pytest.importorskip("diffusers")
        for use_dynamic_shifting in (False, True):
            for image_seq_len in (256, 1024, 4096):
                for num_steps in (1, 4, 28):
                    reference = diffusers.FlowMatchEulerDiscreteScheduler(
                        shift=1.0 if not use_dynamic_shifting else 3.0,
                        use_dynamic_shifting=use_dynamic_shifting,
                    )
                    # As `FluxPipeline` sets the schedule.
                    reference.set_timesteps(
                        sigmas=np.linspace(1.0, 1 / num_steps, num_steps),
                        mu=calculate_shift(image_seq_len),
                    )
                    scheduler = FluxFlowMatchScheduler(
                        image_seq_len,
                        use_dynamic_shifting=use_dynamic_shifting,
                    )
                    self.assertAllClose(
                        keras_sigmas(scheduler, num_steps),
                        reference.sigmas.numpy(),
                        atol=1e-6,
                        rtol=1e-6,
                    )

    def test_traced_num_steps(self):
        scheduler = FluxFlowMatchScheduler(1024)
        sigma = scheduler(ops.convert_to_tensor(1), ops.convert_to_tensor(4))
        self.assertAllClose(sigma, [0.75])

    def test_serialization(self):
        self.run_serialization_test(
            FluxFlowMatchScheduler(
                1024, use_dynamic_shifting=True, shift=2.0, max_shift=1.2
            )
        )
