from unittest import mock

import grain
import numpy as np
import pytest
from keras import ops

from keras_hub.src.layers.preprocessing.image_converter import ImageConverter
from keras_hub.src.models.qwen3_vl import qwen3_vl_image_converter
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import (
    Qwen3VLImageConverter,
)
from keras_hub.src.models.qwen3_vl.qwen3_vl_image_converter import smart_resize
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tests.test_case import assert_grain_safe_types
from keras_hub.src.utils.tensor_utils import tf

try:
    import torch
    import torchvision  # noqa: F401
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )
except ImportError:
    torch = None


def _smooth_image(height, width):
    ys, xs = np.mgrid[:height, :width]
    channels = [
        40 + 150 * ys / height,
        40 + 150 * xs / width,
        40 + 75 * (ys / height + xs / width),
    ]
    return np.stack(channels, axis=-1).astype("float32")


def _hf_processor(**kwargs):
    return Qwen2VLImageProcessor(
        size={"shortest_edge": 1024, "longest_edge": 4096},
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        **kwargs,
    )


class Qwen3VLImageConverterTest(TestCase):
    # Eager calls take the Keras ops path here. The subclass below takes the
    # TensorFlow path, which JAX uses when TensorFlow is installed.
    eager_tf = False

    def setUp(self):
        patcher = mock.patch.object(
            qwen3_vl_image_converter,
            "eager_tf_preprocessing",
            return_value=self.eager_tf,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.init_kwargs = {
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "min_pixels": 1024,
            "max_pixels": 4096,
        }
        self.converter = Qwen3VLImageConverter(**self.init_kwargs)

    def _assert_matches_hf(self, hf, image, converter=None, atol=1e-6):
        converter = converter or self.converter
        expected = hf(
            images=torch.from_numpy(image).permute(2, 0, 1),
            return_tensors="np",
        )
        outputs = converter(image)
        # HF flattens each patch as (channels, time, rows, cols).
        n = expected["pixel_values"].shape[0]
        hf_patches = expected["pixel_values"].reshape(n, 3, 2, 4, 4)
        hf_patches = hf_patches.transpose(0, 2, 3, 4, 1)
        self.assertAllEqual(outputs["grid_thw"], expected["image_grid_thw"][0])
        self.assertAllClose(outputs["patches"], hf_patches, atol=atol, rtol=0)

    def test_defaults(self):
        converter = Qwen3VLImageConverter()
        self.assertEqual(converter.interpolation, "bicubic")
        self.assertAllClose(converter.scale, 2.0 / 255.0)
        self.assertAllClose(converter.offset, -1.0)
        self.assertEqual(converter.min_pixels, 65536)
        self.assertEqual(converter.max_pixels, 16777216)

    def test_smart_resize(self):
        # Inside the budget: rounded to the factor.
        self.assertEqual(smart_resize(70, 50, 8, 1024, 4096), (72, 48))
        # Above the budget: shrunk, rounded down.
        self.assertEqual(smart_resize(200, 100, 8, 1024, 4096), (88, 40))
        # Below the budget: grown, rounded up.
        self.assertEqual(smart_resize(16, 16, 8, 1024, 4096), (32, 32))
        # Sides smaller than the factor are upscaled, not rejected, as in HF.
        self.assertEqual(smart_resize(4, 40, 8, 1024, 4096), (16, 104))
        with self.assertRaises(ValueError):
            smart_resize(10, 3000, 8, 1024, 4096)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            smart_resize(0, 40, 8, 1024, 4096)

    def test_output_shapes_and_grid(self):
        outputs = self.converter(np.ones((48, 64, 3), "float32") * 100)
        self.assertEqual(outputs["patches"].shape, (12 * 16 // 1, 2, 4, 4, 3))
        self.assertAllEqual(outputs["grid_thw"], [1, 12, 16])

    def test_invalid_shapes_raise(self):
        for shape in ((48, 64), (2, 48, 64, 3), (48, 64, 4)):
            with self.assertRaisesRegex(ValueError, "3 channels"):
                self.converter(np.ones(shape, "float32"))

    def test_invalid_sizes_raise(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.converter(np.ones((0, 40, 3), "float32"))
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            self.converter(np.ones((2, 500, 3), "float32"))
        # Images smaller than the patch factor are upscaled, as in HF.
        self.assertAllEqual(
            self.converter(np.ones((4, 4, 3), "float32"))["grid_thw"],
            [1, 8, 8],
        )

    @pytest.mark.requires_tf
    def test_tf_dataset_map_invalid_size_raises(self):
        ds = tf.data.Dataset.from_tensor_slices([np.ones((2, 500, 3))])
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError, "aspect"):
            next(iter(ds.map(self.converter)))

    def test_without_repeated_frames(self):
        image = _smooth_image(48, 64)
        repeated = self.converter(image)
        single = self.converter(image, repeat_frames=False)
        self.assertEqual(single["patches"].shape, (192, 1, 4, 4, 3))
        self.assertAllEqual(single["grid_thw"], [1, 12, 16])
        self.assertAllClose(single["patches"], repeated["patches"][:, :1])

    def test_resized_grid(self):
        outputs = self.converter(np.ones((200, 100, 3), "uint8"))
        self.assertAllEqual(outputs["grid_thw"], [1, 22, 10])
        self.assertEqual(outputs["patches"].shape, (220, 2, 4, 4, 3))

    def test_temporal_duplication_and_normalization(self):
        outputs = self.converter(np.full((48, 64, 3), 255, "uint8"))
        self.assertAllClose(outputs["patches"], np.ones((192, 2, 4, 4, 3)))
        outputs = self.converter(np.zeros((48, 64, 3), "uint8"))
        self.assertAllClose(outputs["patches"], -np.ones((192, 2, 4, 4, 3)))

    def test_float_resize_clips(self):
        image = np.zeros((16, 16, 3), dtype="float32")
        image[:, 8:] = 255
        patches = self.converter(image)["patches"]
        self.assertAllClose(ops.min(patches), -1.0, atol=1e-6, rtol=0)
        self.assertAllClose(ops.max(patches), 1.0, atol=1e-6, rtol=0)

    def test_merge_block_order(self):
        # Without resizing, each patch holds its raster index as its value.
        converter = Qwen3VLImageConverter(
            patch_size=1,
            spatial_merge_size=2,
            min_pixels=1,
            max_pixels=1000,
            scale=1.0,
            offset=0.0,
        )
        image = np.arange(16, dtype="float32").reshape(4, 4, 1)
        image = np.repeat(image, 3, axis=-1)
        patches = ops.convert_to_numpy(converter(image)["patches"])
        self.assertAllEqual(
            patches[:, 0, 0, 0, 0],
            [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15],
        )

    @pytest.mark.large
    def test_from_preset(self):
        converter = ImageConverter.from_preset(
            "hf://yujiepan/qwen3-vl-tiny-random"
        )
        self.assertIsInstance(converter, Qwen3VLImageConverter)
        # From the preset's `preprocessor_config.json`.
        self.assertEqual(converter.patch_size, 16)
        self.assertEqual(converter.temporal_patch_size, 2)
        self.assertEqual(converter.spatial_merge_size, 2)
        self.assertEqual(converter.min_pixels, 65536)
        self.assertEqual(converter.max_pixels, 16777216)
        self.assertEqual(converter.interpolation, "bicubic")
        self.assertAllClose(converter.scale, [2.0 / 255.0] * 3)
        self.assertAllClose(converter.offset, [-1.0] * 3)

    def test_get_config_round_trip(self):
        self.run_serialization_test(self.converter)
        config = self.converter.get_config()
        for key, value in self.init_kwargs.items():
            self.assertEqual(config[key], value)

    def test_grain_map(self):
        image = np.ones((200, 100, 3), "uint8") * 7
        expected = self.converter(image)
        ds = grain.MapDataset.source([image, image]).map(self.converter)
        for element in ds:
            assert_grain_safe_types(element)
            self.assertAllClose(element["patches"], expected["patches"])
            self.assertAllEqual(element["grid_thw"], [1, 22, 10])

    @pytest.mark.requires_tf
    def test_tf_dataset_map(self):
        image = np.random.RandomState(0).randint(
            0, 256, (200, 100, 3), dtype="uint8"
        )
        ds = tf.data.Dataset.from_tensor_slices([image])
        outputs = next(iter(ds.map(self.converter)))
        eager = self.converter(image)
        self.assertAllEqual(outputs["grid_thw"], [1, 22, 10])
        self.assertEqual(outputs["patches"].shape, (220, 2, 4, 4, 3))
        # Both paths run the same integer resize, so the pixels match.
        self.assertAllClose(
            outputs["patches"], eager["patches"], atol=1e-6, rtol=0
        )

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_matches_hf_image_processor(self):
        hf = _hf_processor()
        # Aligned (no resize), downscaled, and upscaled inputs.
        for height, width in [(48, 64), (200, 100), (20, 36)]:
            self._assert_matches_hf(hf, _smooth_image(height, width), atol=1e-4)

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_uint8_matches_hf_image_processor(self):
        hf = _hf_processor()
        rng = np.random.default_rng(0)
        # Every size below is resized. HF hands uint8 images to torchvision's
        # integer resize, which the converter reproduces exactly.
        for height, width in [(200, 100), (130, 170), (20, 36)]:
            image = rng.integers(0, 256, (height, width, 3)).astype("uint8")
            self._assert_matches_hf(hf, image)

    @pytest.mark.skipif(
        torch is None, reason="Requires torch, torchvision and transformers."
    )
    def test_uint8_non_bicubic_matches_hf_image_processor(self):
        rng = np.random.default_rng(0)
        images = [
            rng.integers(0, 256, (height, width, 3)).astype("uint8")
            for height, width in [(200, 100), (20, 36)]
        ]
        # Nearest copies pixels, so it matches exactly.
        hf = _hf_processor(resample=0)
        converter = Qwen3VLImageConverter(
            interpolation="nearest", **self.init_kwargs
        )
        for image in images:
            self._assert_matches_hf(hf, image, converter)
        # Bilinear resizes in float and rounds after each pass, within two
        # `uint8` levels of torchvision's fixed-point kernel.
        hf = _hf_processor(resample=2)
        converter = Qwen3VLImageConverter(
            interpolation="bilinear", **self.init_kwargs
        )
        for image in images:
            self._assert_matches_hf(hf, image, converter, atol=4 / 255 + 1e-6)


@pytest.mark.requires_tf
class Qwen3VLImageConverterTFTest(Qwen3VLImageConverterTest):
    """Run the eager calls through TensorFlow."""

    eager_tf = True
