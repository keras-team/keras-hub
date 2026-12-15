import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.flux.flux_scheduler import FluxFlowMatchScheduler
from keras_hub.src.tests.test_case import TestCase


def keras_sigmas(scheduler, num_steps):
    num_steps = ops.convert_to_tensor(num_steps, "int32")
    return np.concatenate(
        [
            ops.convert_to_numpy(
                scheduler(ops.convert_to_tensor(step, "int32"), num_steps)
            )
            for step in range(int(num_steps) + 1)
        ]
    )


def diffusers_sigmas(num_steps, image_seq_len, **config):
    """The sigmas diffusers' `FluxPipeline` steps through."""
    diffusers = pytest.importorskip("diffusers")
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift

    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(**config)
    sigmas = np.linspace(1.0, 1 / num_steps, num_steps)
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.base_image_seq_len,
        scheduler.config.max_image_seq_len,
        scheduler.config.base_shift,
        scheduler.config.max_shift,
    )
    scheduler.set_timesteps(sigmas=sigmas, mu=mu)
    return scheduler.sigmas.numpy()


class FluxFlowMatchSchedulerTest(TestCase):
    def test_schnell_schedule_is_unshifted(self):
        scheduler = FluxFlowMatchScheduler(1024)
        self.assertAllClose(
            keras_sigmas(scheduler, 4), [1.0, 0.75, 0.5, 0.25, 0.0]
        )

    def test_matches_diffusers_schnell(self):
        # `black-forest-labs/FLUX.1-schnell/scheduler/scheduler_config.json`.
        scheduler = FluxFlowMatchScheduler(1024)
        self.assertAllClose(
            keras_sigmas(scheduler, 4),
            diffusers_sigmas(4, 1024, shift=1.0, use_dynamic_shifting=False),
        )

    def test_matches_diffusers_static_shift(self):
        scheduler = FluxFlowMatchScheduler(1024, shift=3.0)
        self.assertAllClose(
            keras_sigmas(scheduler, 6),
            diffusers_sigmas(6, 1024, shift=3.0, use_dynamic_shifting=False),
        )

    def test_matches_diffusers_dev(self):
        # `black-forest-labs/FLUX.1-dev/scheduler/scheduler_config.json`.
        for image_seq_len in (256, 1024, 4096):
            scheduler = FluxFlowMatchScheduler(
                image_seq_len, shift=3.0, use_dynamic_shifting=True
            )
            self.assertAllClose(
                keras_sigmas(scheduler, 28),
                diffusers_sigmas(
                    28, image_seq_len, shift=3.0, use_dynamic_shifting=True
                ),
                atol=1e-6,
                rtol=1e-5,
            )

    def test_mu(self):
        # `calculate_shift`: `base_shift` and `max_shift` at the ends.
        self.assertAllClose(FluxFlowMatchScheduler(256).mu, 0.5)
        self.assertAllClose(FluxFlowMatchScheduler(4096).mu, 1.15)

    def test_serialization(self):
        self.run_serialization_test(
            FluxFlowMatchScheduler(
                1024, shift=3.0, use_dynamic_shifting=True, max_shift=1.2
            )
        )
