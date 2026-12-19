from unittest import mock

import numpy as np
import pytest

from keras_hub.src.models.glm_ocr.glm_ocr_image_converter import (
    GlmOcrImageConverter,
)
from keras_hub.src.models.qwen3_vl import qwen3_vl_image_converter
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.keras_utils import running_on_gpu
from keras_hub.src.utils.tensor_utils import tf

try:
    import torch
    import torchvision  # noqa: F401
    from transformers.models.glm46v.image_processing_glm46v import (
        Glm46VImageProcessor,
    )
except ImportError:
    torch = None


def _atol():
    return 5e-3 if running_on_gpu() else 1e-5


class GlmOcrImageConverterTest(TestCase):
    eager_tf = False

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(
            qwen3_vl_image_converter,
            "eager_tf_preprocessing",
            return_value=self.eager_tf,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.converter = GlmOcrImageConverter()

    def test_config_round_trip(self):
        self.run_serialization_test(
            GlmOcrImageConverter(
                patch_size=4,
                temporal_patch_size=3,
                spatial_merge_size=3,
                min_pixels=1024,
                max_pixels=4096,
                scale=[0.1, 0.2, 0.3],
                offset=0.5,
            )
        )

    def test_aspect_ratio(self):
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            self.converter(np.zeros((1, 250, 3), dtype="uint8"))

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_hf_parity(self):
        converter = GlmOcrImageConverter(max_pixels=32768)
        hf = Glm46VImageProcessor(
            size={"shortest_edge": 12544, "longest_edge": 32768},
            resample=3,
            do_resize=True,
            do_rescale=True,
            rescale_factor=1 / 255,
            do_normalize=True,
            image_mean=[0.48145466, 0.4578275, 0.40821073],
            image_std=[0.26862954, 0.26130258, 0.27577711],
            do_convert_rgb=True,
            patch_size=14,
            temporal_patch_size=2,
            merge_size=2,
        )
        rng = np.random.default_rng(42)
        for (height, width), grid in [
            ((231, 319), [1, 6, 10]),
            ((45, 51), [1, 6, 8]),
            ((103, 145), [1, 8, 10]),
            ((12, 135), [1, 2, 22]),
            ((11, 19), [1, 6, 8]),
            ((84, 112), [1, 6, 8]),
        ]:
            ys, xs = np.mgrid[:height, :width]
            smooth = np.stack(
                [255 * ys / height, 255 * xs / width, np.full_like(xs, 128)],
                axis=-1,
            ).astype("float32")
            noise = rng.uniform(0, 255, (height, width, 3)).astype("float32")
            for kind, image in (
                ("uint8", noise.astype("uint8")),
                ("smooth", smooth),
                ("noise", noise),
            ):
                with self.subTest(size=(height, width), kind=kind):
                    expected = hf(
                        images=torch.from_numpy(image).permute(2, 0, 1),
                        return_tensors="np",
                    )
                    patches = expected["pixel_values"].reshape(-1, 3, 2, 14, 14)
                    patches = patches.transpose(0, 2, 3, 4, 1)
                    outputs = converter(image)
                    self.assertAllEqual(expected["image_grid_thw"][0], grid)
                    self.assertAllEqual(outputs["grid_thw"], grid)
                    self.assertAllClose(
                        outputs["patches"],
                        patches,
                        atol=1e-6 if kind == "uint8" else _atol(),
                        rtol=0,
                    )


@pytest.mark.requires_tf
class GlmOcrImageConverterTFTest(GlmOcrImageConverterTest):
    eager_tf = True

    def test_tf_dataset_map(self):
        rng = np.random.default_rng(17)
        image = rng.uniform(0, 255, (17, 81, 3)).astype("float32")
        dataset = tf.data.Dataset.from_tensors(image).map(self.converter)
        outputs = dataset.get_single_element()
        with mock.patch.object(
            qwen3_vl_image_converter,
            "eager_tf_preprocessing",
            return_value=False,
        ):
            expected = self.converter(image)
        self.assertAllEqual(outputs["grid_thw"], [1, 4, 14])
        self.assertAllEqual(outputs["grid_thw"], expected["grid_thw"])
        self.assertAllClose(
            outputs["patches"], expected["patches"], atol=_atol(), rtol=0
        )

    def test_tf_dataset_aspect_ratio(self):
        image = np.zeros((1, 250, 3), dtype="uint8")
        dataset = tf.data.Dataset.from_tensors(image).map(self.converter)
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "aspect ratio"
        ):
            dataset.get_single_element()
