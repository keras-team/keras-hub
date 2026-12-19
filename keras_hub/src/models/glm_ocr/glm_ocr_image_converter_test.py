from unittest import mock

import grain
import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.glm_ocr.glm_ocr_image_converter import (
    GlmOcrImageConverter,
)
from keras_hub.src.models.qwen3_vl import qwen3_vl_image_converter
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import tf

try:
    import torch
    import torchvision  # noqa: F401
    from transformers.models.glm46v.image_processing_glm46v import (
        Glm46VImageProcessor,
    )
except ImportError:
    torch = None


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

    def test_defaults(self):
        self.assertEqual(self.converter.patch_size, 14)
        self.assertEqual(self.converter.temporal_patch_size, 2)
        self.assertEqual(self.converter.spatial_merge_size, 2)
        self.assertEqual(self.converter.min_pixels, 12544)
        self.assertEqual(self.converter.max_pixels, 9633792)
        self.assertEqual(self.converter.interpolation, "bicubic")
        self.assertTrue(self.converter.antialias)
        std = np.array([0.26862954, 0.26130258, 0.27577711])
        mean = np.array([0.48145466, 0.4578275, 0.40821073])
        self.assertAllClose(self.converter.scale, 1.0 / (255.0 * std))
        self.assertAllClose(self.converter.offset, -mean / std)

    def test_invalid_sizes_raise(self):
        for shape in ((0, 40, 3), (40, 0, 3), (0, 0, 3)):
            with self.assertRaisesRegex(ValueError, "must be positive"):
                self.converter(np.zeros(shape, dtype="float32"))
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            self.converter(np.zeros((1, 250, 3), dtype="uint8"))
        # Images smaller than the patch factor are upscaled.
        outputs = self.converter(np.zeros((4, 4, 3), dtype="uint8"))
        self.assertAllEqual(outputs["grid_thw"], [1, 6, 6])

    def test_float_resize_without_antialiased_bicubic(self):
        image = np.random.default_rng(42).uniform(0, 255, (16, 16, 3))
        image = image.astype("float32")
        resize = tf.image.resize if self.eager_tf else ops.image.resize
        method = "method" if self.eager_tf else "interpolation"
        for interpolation, antialias in (
            ("bilinear", True),
            ("nearest", False),
            ("bicubic", False),
        ):
            with self.subTest(interpolation=interpolation, antialias=antialias):
                # One 8x8 patch holds the whole resized image.
                converter = GlmOcrImageConverter(
                    patch_size=8,
                    temporal_patch_size=1,
                    spatial_merge_size=1,
                    min_pixels=64,
                    max_pixels=64,
                    scale=1.0,
                    offset=0.0,
                    interpolation=interpolation,
                    antialias=antialias,
                )
                expected = resize(
                    image[None],
                    (8, 8),
                    antialias=antialias,
                    **{method: interpolation},
                )
                outputs = converter(image)
                self.assertAllClose(
                    outputs["patches"][0, 0], expected[0], atol=1e-5
                )

    def test_grain_map(self):
        image = np.full((200, 100, 3), 7, dtype="uint8")
        expected = self.converter(image)
        dataset = grain.MapDataset.source([image, image]).map(self.converter)
        for element in dataset:
            assert_grain_safe_types(element)
            self.assertAllClose(element["patches"], expected["patches"])
            self.assertAllEqual(element["grid_thw"], [1, 14, 8])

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
                        atol=1e-6 if kind == "uint8" else 1e-5,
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
            outputs["patches"], expected["patches"], atol=1e-5, rtol=0
        )

    def test_tf_dataset_aspect_ratio(self):
        image = np.zeros((1, 250, 3), dtype="uint8")
        dataset = tf.data.Dataset.from_tensors(image).map(self.converter)
        with self.assertRaisesRegex(
            tf.errors.InvalidArgumentError, "aspect ratio"
        ):
            dataset.get_single_element()
